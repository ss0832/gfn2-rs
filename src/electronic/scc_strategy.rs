// SPDX-License-Identifier: GPL-3.0-or-later
//! Reading an SCC iteration while it runs, and deciding what to do about it.
//!
//! There is no accelerator that works everywhere. A gapped molecule and a
//! metallic slab fail in different ways and want opposite remedies: DIIS on a
//! well-conditioned insulator converges superlinearly, and the same DIIS on a
//! metal amplifies the long-wavelength charge sloshing it is supposed to damp.
//! So instead of one strategy, this module supplies the two things a
//! multi-stage pipeline needs — a way to tell which regime the iteration is in,
//! and a way to tell whether it is working.
//!
//! # The three verdicts
//!
//! Each iteration produces one residual (the largest change in any charge,
//! shell charge or multipole). The ratio of consecutive residuals says
//! everything:
//!
//! * **[`ResidualVerdict::Converging`]** — the ratios sit comfortably below
//!   one. Nothing to do; the accelerator is working.
//! * **[`ResidualVerdict::Sloshing`]** — the residual rises as often as it
//!   falls, or has climbed far above the best value seen. This is charge
//!   sloshing: the update is over-correcting a long-wavelength mode. The
//!   remedy is to damp that mode specifically ([`kerker_precondition`]),
//!   lower the mixing, and throw away the extrapolation history that produced
//!   the bad step.
//! * **[`ResidualVerdict::Stiff`]** — the ratios sit just under one and stay
//!   there. This is not instability, it is a nearly singular linear response:
//!   the iteration is converging, at a rate that will not arrive. Damping
//!   makes it worse. The remedy is to change the problem — raise the
//!   electronic temperature until the response is well conditioned, then anneal
//!   back down.
//!
//! Telling the last two apart matters because their remedies are opposites.
//! A pipeline that responds to every failure by damping harder will damp a
//! stiff iteration into never finishing.
//!
//! # The Kerker preconditioner
//!
//! In a plane-wave code, Kerker mixing multiplies the residual by
//! `q^2 / (q^2 + q0^2)`: the Coulomb kernel `4 pi / q^2` makes the linear
//! response diverge as `q -> 0`, so the long-wavelength modes are exactly the
//! ones that overshoot, and the filter suppresses them while leaving short
//! wavelengths alone.
//!
//! This crate iterates on atom- and shell-resolved charges, not plane waves,
//! but the same structure is there: the Coulomb coupling matrix `J` between
//! those charges has its largest eigenvalues on the most delocalized charge
//! rearrangements. Damping by `(I + beta J~)^-1`, with `J~` the off-diagonal
//! (inter-site) part, reproduces Kerker's behaviour without a reciprocal-space
//! grid: mode `k` of the kernel is scaled by `1 / (1 + beta lambda_k)`, so the
//! delocalized modes are strongly damped and the on-site ones pass through
//! nearly unchanged. [`kerker_precondition`] does exactly that, and
//! `kerker_damps_each_coulomb_eigenmode_by_one_over_one_plus_beta_lambda`
//! checks it eigenmode by eigenmode rather than by whether some system
//! converged faster.

use crate::electronic::{ElectronicOptions, ElectronicResult, FrontierOrbitals};
use crate::error::{Gfn2Error, Result};
use crate::linalg::Matrix;
use crate::model::Gfn2PbcModel;
use crate::system::PeriodicSystem;

/// How many recent ratios the monotone test averages over.
const WINDOW: usize = 5;
/// Geometric mean of the recent ratios below which the iteration counts as
/// converging.
const CONVERGING_RATIO: f64 = 0.9;
/// How many of the last [`WINDOW`] ratios may exceed one before the iteration
/// counts as sloshing.
const SLOSHING_RISES: usize = 2;
/// How far above its own best residual an iteration may climb before it counts
/// as sloshing regardless of the ratios.
const SLOSHING_BLOWUP: f64 = 10.0;
/// Ratio at or above which an iteration counts as making no progress.
const STIFF_RATIO: f64 = 0.99;
/// How many consecutive stalled iterations before the stiff verdict.
const STIFF_RUN: usize = 10;
/// Residuals below this are treated as converged, not as data about the rate.
const NOISE_FLOOR: f64 = 1.0e-14;

/// What the residual history says about an SCC iteration.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResidualVerdict {
    /// Not enough iterations yet to say anything.
    TooEarly,
    /// Verdict A: converging steadily. Leave it alone.
    Converging,
    /// Verdict B: oscillating or growing. Damp the long-wavelength modes,
    /// lower the mixing, and reset the extrapolation history.
    Sloshing,
    /// Verdict C: decreasing too slowly to arrive. Damping makes this worse;
    /// raise the electronic temperature and anneal back down.
    Stiff,
}

impl ResidualVerdict {
    pub fn label(self) -> &'static str {
        match self {
            Self::TooEarly => "too-early",
            Self::Converging => "converging",
            Self::Sloshing => "sloshing",
            Self::Stiff => "stiff",
        }
    }
}

/// Reads a residual sequence and returns a verdict.
///
/// Stateless apart from the sequence itself, so the same judgement can be
/// applied inside a running SCC loop and, afterwards, to
/// [`crate::electronic::ElectronicResult::scc_residual_history`].
#[derive(Clone, Debug, Default)]
pub struct ResidualMonitor {
    residuals: Vec<f64>,
}

impl ResidualMonitor {
    pub fn new() -> Self {
        Self::default()
    }

    /// Judge a residual sequence that has already been recorded.
    pub fn from_history(history: &[f64]) -> Self {
        Self {
            residuals: history.to_vec(),
        }
    }

    pub fn push(&mut self, residual: f64) {
        self.residuals.push(residual);
    }

    pub fn len(&self) -> usize {
        self.residuals.len()
    }

    pub fn is_empty(&self) -> bool {
        self.residuals.is_empty()
    }

    /// The best (smallest) residual seen.
    pub fn best(&self) -> f64 {
        self.residuals
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min)
    }

    /// Consecutive residual ratios `r[n+1] / r[n]`.
    ///
    /// A ratio is only meaningful when the denominator is above the noise
    /// floor; below it the iteration has converged and the "rate" is
    /// arithmetic noise.
    fn ratios(&self) -> Vec<f64> {
        self.residuals
            .windows(2)
            .filter(|w| w[0] > NOISE_FLOOR)
            .map(|w| w[1] / w[0])
            .collect()
    }

    /// The verdict on the sequence so far.
    ///
    /// Order matters: sloshing is checked before stiffness, because a sequence
    /// that both rises and creeps is unstable first and slow second, and the
    /// remedies conflict.
    pub fn verdict(&self) -> ResidualVerdict {
        let ratios = self.ratios();
        if ratios.len() < WINDOW {
            return ResidualVerdict::TooEarly;
        }
        let recent = &ratios[ratios.len() - WINDOW..];

        // B, first half: rising more than occasionally.
        let rises = recent.iter().filter(|&&r| r > 1.0).count();
        if rises >= SLOSHING_RISES {
            return ResidualVerdict::Sloshing;
        }
        // B, second half: far above the best iterate, however it got there.
        let best = self.best();
        if let Some(&last) = self.residuals.last() {
            if best > NOISE_FLOOR && last > SLOSHING_BLOWUP * best {
                return ResidualVerdict::Sloshing;
            }
        }

        // C: a long run of ratios that are not quite one but might as well be.
        if ratios.len() >= STIFF_RUN
            && ratios[ratios.len() - STIFF_RUN..]
                .iter()
                .all(|&r| r >= STIFF_RATIO)
        {
            return ResidualVerdict::Stiff;
        }

        // A: the geometric mean of the recent ratios is safely below one.
        // Geometric, not arithmetic: these are multiplicative rates, and one
        // bad step among four good ones should not dominate the average.
        let log_mean = recent
            .iter()
            .map(|&r| r.max(1.0e-300).ln())
            .sum::<f64>()
            / WINDOW as f64;
        if log_mean.exp() < CONVERGING_RATIO {
            ResidualVerdict::Converging
        } else {
            // Neither clearly unstable nor clearly stalled: not yet a case for
            // intervening.
            ResidualVerdict::TooEarly
        }
    }
}

// ---------------------------------------------------------------------------
// Which regime is this system in
// ---------------------------------------------------------------------------

/// Frontier gap below which a system is treated as metallic for SCC purposes.
///
/// Not a claim about the physics: 0.02 hartree is about 2 k_B T at the default
/// 300 K electronic temperature, which is the point at which the occupations
/// stop being integers and the linear response starts to look like a metal's
/// whatever the band structure says.
pub const METALLIC_GAP_HARTREE: f64 = 0.02;

/// Which convergence regime a solution belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SccClass {
    /// An open frontier gap and integer occupations. DIIS works here.
    Insulator,
    /// A collapsed or absent gap, or fractional occupations. The long-
    /// wavelength charge response is stiff and DIIS alone tends to slosh.
    Metallic,
}

impl SccClass {
    pub fn label(self) -> &'static str {
        match self {
            Self::Insulator => "insulator",
            Self::Metallic => "metallic",
        }
    }
}

/// Classify a converged solution from its frontier.
///
/// Two independent signals, either of which is enough: a gap narrower than
/// [`METALLIC_GAP_HARTREE`], or occupations that came out fractional. The
/// second catches the case the first misses — a solution whose gap has
/// collapsed onto the Fermi level has no meaningful gap to measure.
///
/// On a k-point run the gap is the fundamental one, taken across the whole
/// Brillouin zone, so a metal that is gapped at every individual k-point but
/// has its valence and conduction bands crossing between them is classified
/// correctly.
pub fn classify_from_frontier(frontier: &FrontierOrbitals) -> SccClass {
    let integral = frontier.alpha.integral_occupations && frontier.beta.integral_occupations;
    if !integral {
        return SccClass::Metallic;
    }
    match frontier.gap_hartree() {
        Some(gap) if gap >= METALLIC_GAP_HARTREE => SccClass::Insulator,
        // No gap at all means every level is occupied or every level is empty,
        // which is a closed shell with nothing above it: not a metal.
        None => SccClass::Insulator,
        Some(_) => SccClass::Metallic,
    }
}

/// Which set of SCC settings to start from.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SccPreset {
    /// Start from the insulator settings and switch to the metal ones only if
    /// the first attempt fails AND the solution classifies as metallic.
    #[default]
    Auto,
    /// Fock-space ADIIS -> CDIIS at the shipped mixing. Fastest where it works,
    /// which is every gapped system measured (see `docs/measurements.md`).
    Insulator,
    /// Damped charge-space mixing, and a warning if the electronic temperature
    /// is zero.
    ///
    /// The warning is the substantive part. Measured on a half-filled hydrogen
    /// chain, a metal at zero electronic temperature does not converge at all,
    /// and the reason is not that the iteration is badly damped: the occupation
    /// function is a step, so a level crossing the chemical potential changes
    /// the density discontinuously and the SCC map has no fixed-point iteration
    /// that can find it. Smearing is not a convergence trick there, it is what
    /// makes the problem well posed.
    Metal,
}

impl SccPreset {
    pub fn label(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Insulator => "insulator",
            Self::Metal => "metal",
        }
    }

    pub fn parse(text: &str) -> Result<Self> {
        match text.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "insulator" | "gapped" | "molecule" => Ok(Self::Insulator),
            "metal" | "metallic" => Ok(Self::Metal),
            other => Err(Gfn2Error::InvalidInput(format!(
                "--scc-preset expects auto|insulator|metal, got {other:?}"
            ))),
        }
    }

    /// The preset matching a classified solution.
    pub fn for_class(class: SccClass) -> Self {
        match class {
            SccClass::Insulator => Self::Insulator,
            SccClass::Metallic => Self::Metal,
        }
    }

    /// Apply this preset's settings. [`SccPreset::Auto`] changes nothing: it is
    /// resolved by measuring, not by guessing ahead of the first solve.
    pub fn apply(self, options: &mut ElectronicOptions) {
        match self {
            Self::Auto => {}
            Self::Insulator => {
                options.scf_accelerator = crate::scc_accel::SccAccelerator::FockAdiisCdiis;
            }
            Self::Metal => {
                options.scf_accelerator = crate::scc_accel::SccAccelerator::ChargeSpace;
                options.mixing = options.mixing.min(0.15);
                options.scf_broyden = true;
            }
        }
    }

    /// What a caller should be told before running under this preset, if
    /// anything.
    pub fn warning(self, options: &ElectronicOptions) -> Option<String> {
        if self == Self::Metal && options.electronic_temperature <= 0.0 {
            return Some(
                "a metallic system at zero electronic temperature has a DISCONTINUOUS SCC map: \
                 a level crossing the chemical potential changes the density by a finite \
                 amount, so no amount of damping or preconditioning will converge it. Measured \
                 on a half-filled hydrogen chain, --etemp 0 fails at every k-mesh while the \
                 default 300 K converges in under ten iterations. Set --etemp to a positive \
                 value."
                    .to_string(),
            );
        }
        None
    }
}

// ---------------------------------------------------------------------------
// The remedy for a stiff iteration
// ---------------------------------------------------------------------------

/// How the electronic temperature is raised and brought back.
#[derive(Clone, Copy, Debug)]
pub struct AnnealingSchedule {
    /// Multiplier on the target temperature for the first, hot solve.
    pub start_factor: f64,
    /// Ceiling on the raised temperature, in kelvin. Past this the smearing
    /// is so broad that the hot solution says nothing about the cold one.
    pub max_temperature: f64,
    /// The hot temperature to use when the target is zero, in kelvin.
    pub zero_target_start: f64,
    /// Divisor applied at each step back down.
    pub cool_factor: f64,
}

impl Default for AnnealingSchedule {
    fn default() -> Self {
        Self {
            start_factor: 4.0,
            max_temperature: 3000.0,
            zero_target_start: 1000.0,
            cool_factor: 2.0,
        }
    }
}

/// What the annealing actually did.
#[derive(Clone, Debug)]
pub struct AnnealingReport {
    /// Every temperature solved at, hottest first, ending at the target.
    pub temperatures: Vec<f64>,
    /// Whether the final solve at the target temperature converged.
    pub converged: bool,
}

/// Converge at a raised electronic temperature, then walk back down to the
/// requested one.
///
/// This is the remedy for [`ResidualVerdict::Stiff`]. An iteration that creeps
/// is not unstable — damping it further only makes it creep more slowly. What
/// it has is a nearly singular charge response, which broader occupations
/// regularize: at a higher electronic temperature the same system converges
/// quickly, and its converged charges are close enough to the colder solution
/// to serve as a starting point one step down.
///
/// **The answer is always the target temperature's answer.** The last solve in
/// the schedule is at exactly `options.electronic_temperature`; the hot ones
/// only supply a starting guess. That is what makes this a convergence aid and
/// not a change of method, and
/// `annealing_reaches_the_same_answer_as_a_direct_solve` pins it.
pub fn anneal_electronic_temperature(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    options: &ElectronicOptions,
    schedule: AnnealingSchedule,
) -> Result<(ElectronicResult, AnnealingReport)> {
    if !(schedule.cool_factor > 1.0) || !schedule.cool_factor.is_finite() {
        return Err(Gfn2Error::InvalidInput(format!(
            "annealing cool_factor must be finite and greater than 1, got {}",
            schedule.cool_factor
        )));
    }
    if !(schedule.start_factor >= 1.0) || !schedule.start_factor.is_finite() {
        return Err(Gfn2Error::InvalidInput(format!(
            "annealing start_factor must be finite and at least 1, got {}",
            schedule.start_factor
        )));
    }
    let target = options.electronic_temperature;
    if !target.is_finite() || target < 0.0 {
        return Err(Gfn2Error::InvalidInput(format!(
            "annealing needs a finite non-negative target temperature, got {target}"
        )));
    }
    let hot = if target > 0.0 {
        (target * schedule.start_factor).min(schedule.max_temperature)
    } else {
        schedule.zero_target_start.min(schedule.max_temperature)
    };

    // The descending ladder, ending on the target exactly.
    let mut temperatures = Vec::new();
    let mut t = hot;
    while t > target * schedule.cool_factor && t > target {
        temperatures.push(t);
        t /= schedule.cool_factor;
        // A zero target would loop forever dividing; stop once the smearing is
        // narrow enough that the next step is the target itself.
        if target == 0.0 && t < 1.0 {
            break;
        }
    }
    temperatures.push(target);

    let mut working = options.clone();
    let mut last: Option<ElectronicResult> = None;
    for &temperature in &temperatures {
        working.electronic_temperature = temperature;
        if let Some(previous) = last.as_ref() {
            working.initial_atomic_charges = Some(previous.atomic_charges.clone());
            working.initial_shell_charges = Some(previous.shell_charges.clone());
            working.initial_multipoles = Some(previous.multipoles.clone());
            working.initial_spin_shell_magnetizations =
                Some(previous.spin_shell_magnetizations.clone());
        }
        last = Some(crate::electronic::run_electronic_core(
            system,
            model,
            working.clone(),
        )?);
    }
    let result = last.expect("the schedule always ends with the target temperature");
    let converged = result.converged;
    Ok((
        result,
        AnnealingReport {
            temperatures,
            converged,
        },
    ))
}

/// Damp the long-wavelength part of a charge-space residual.
///
/// `kernel` is the Coulomb coupling matrix between the charge variables, and
/// `beta` sets how hard the damping bites. The residual is replaced by
/// `(I + beta J~)^-1 r`, where `J~` is `kernel` with its diagonal removed: the
/// diagonal is the on-site hardness, which is a local response and is not what
/// overshoots.
///
/// The result is the plane-wave Kerker filter in the basis this crate actually
/// iterates in. In the kernel's own eigenbasis the map is diagonal with
/// entries `1 / (1 + beta lambda_k)`, so a delocalized mode with a large
/// Coulomb eigenvalue is suppressed and a localized one passes through.
///
/// `beta = 0` is the identity, and is not an error: it is how a caller turns
/// the preconditioner off without a branch.
pub fn kerker_precondition(kernel: &Matrix, beta: f64, residual: &mut [f64]) -> Result<()> {
    let n = residual.len();
    if kernel.rows() != n || kernel.cols() != n {
        return Err(Gfn2Error::InvalidInput(format!(
            "Kerker preconditioner got a {}x{} kernel for a residual of length {n}",
            kernel.rows(),
            kernel.cols()
        )));
    }
    if !beta.is_finite() || beta < 0.0 {
        return Err(Gfn2Error::InvalidInput(format!(
            "Kerker beta must be finite and non-negative, got {beta}"
        )));
    }
    if beta == 0.0 || n == 0 {
        return Ok(());
    }
    // A = I + beta * (kernel - diag(kernel))
    let mut a = Matrix::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            a[(i, j)] = if i == j {
                1.0
            } else {
                beta * kernel[(i, j)]
            };
        }
    }
    let solved = solve_in_place(&mut a, residual)?;
    residual.copy_from_slice(&solved);
    Ok(())
}

/// The target charges a Kerker-preconditioned mixer should aim at.
///
/// Returns `(atomic, shell)` for `q_current + P (q_target - q_current)`, `P`
/// being [`kerker_precondition`] built from the shell Coulomb kernel. Feeding
/// this to the mixer instead of the raw target is what puts the filter where
/// VASP and Quantum ESPRESSO put it: *before* the extrapolation, so DIIS and
/// Broyden accelerate the preconditioned map rather than the raw one. Applying
/// it only in the undamped fallback branch would leave it switched off for
/// almost every iteration, because the extrapolation usually succeeds.
///
/// Two invariants this has to keep, and neither is automatic:
///
/// * **The total charge is not a degree of freedom.** `P` mixes the components
///   of the residual, and the sum of a mixed vector is not the mixed sum, so
///   the raw output changes the cell's total charge — measured, by 4.6e-2
///   electrons on a hydrogen chain, which the periodic Ewald then refuses
///   outright. Projecting the uniform component out afterwards is the exact
///   analogue of Kerker's `A(q = 0) = 0`: in a plane-wave code the `q = 0`
///   component *is* the total charge, and the filter zeroes it.
/// * **The atomic charges are the shell sums.** They are derived quantities
///   ([`crate::electronic::mulliken_analysis`]), so they are rebuilt from the
///   same preconditioned residual rather than mixed on their own; letting the
///   two representations of one charge distribution disagree would feed an
///   inconsistent pair of potentials into the next Fock build.
pub(crate) fn kerker_preconditioned_target(
    kernel: &Matrix,
    beta: f64,
    shell_atom: &[usize],
    current_atomic: &[f64],
    current_shell: &[f64],
    target_shell: &[f64],
) -> Result<(Vec<f64>, Vec<f64>)> {
    let n = current_shell.len();
    if target_shell.len() != n || shell_atom.len() != n {
        return Err(Gfn2Error::InvalidInput(format!(
            "Kerker mixing got {n} shell charges, {} targets and {} shell-to-atom entries",
            target_shell.len(),
            shell_atom.len()
        )));
    }
    let mut residual: Vec<f64> = target_shell
        .iter()
        .zip(current_shell.iter())
        .map(|(t, c)| t - c)
        .collect();
    kerker_precondition(kernel, beta, &mut residual)?;
    if n > 0 {
        let mean = residual.iter().sum::<f64>() / n as f64;
        for value in residual.iter_mut() {
            *value -= mean;
        }
    }
    let mut atomic = current_atomic.to_vec();
    let mut shell = current_shell.to_vec();
    for (index, delta) in residual.iter().enumerate() {
        shell[index] += delta;
        let atom = shell_atom[index];
        if atom >= atomic.len() {
            return Err(Gfn2Error::InvalidInput(format!(
                "Kerker mixing: shell {index} names atom {atom}, beyond the {} atoms",
                atomic.len()
            )));
        }
        atomic[atom] += delta;
    }
    Ok((atomic, shell))
}

/// Gaussian elimination with partial pivoting, for the small dense system the
/// preconditioner solves.
///
/// Written out here rather than routed through a factorization helper because
/// the matrix is `I` plus a small off-diagonal perturbation: it is
/// well-conditioned by construction, and a singular one means the caller's
/// `beta` is far outside the range where the preconditioner means anything,
/// which is worth an error rather than a silently damped answer.
fn solve_in_place(a: &mut Matrix, rhs: &[f64]) -> Result<Vec<f64>> {
    let n = rhs.len();
    let mut x = rhs.to_vec();
    for col in 0..n {
        let mut pivot = col;
        let mut best = a[(col, col)].abs();
        for row in col + 1..n {
            let value = a[(row, col)].abs();
            if value > best {
                best = value;
                pivot = row;
            }
        }
        if !(best > 1.0e-13) {
            return Err(Gfn2Error::InvalidInput(format!(
                "Kerker preconditioner matrix is singular at column {col} (pivot {best:.3e}); \
                 the damping parameter is too large for this Coulomb kernel"
            )));
        }
        if pivot != col {
            for k in 0..n {
                let tmp = a[(col, k)];
                a[(col, k)] = a[(pivot, k)];
                a[(pivot, k)] = tmp;
            }
            x.swap(col, pivot);
        }
        let diagonal = a[(col, col)];
        for row in col + 1..n {
            let factor = a[(row, col)] / diagonal;
            if factor == 0.0 {
                continue;
            }
            for k in col..n {
                a[(row, k)] -= factor * a[(col, k)];
            }
            x[row] -= factor * x[col];
        }
    }
    for col in (0..n).rev() {
        let mut sum = x[col];
        for k in col + 1..n {
            sum -= a[(col, k)] * x[k];
        }
        x[col] = sum / a[(col, col)];
    }
    Ok(x)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn monitor(values: &[f64]) -> ResidualMonitor {
        ResidualMonitor::from_history(values)
    }

    /// A geometric decay is the textbook healthy iteration.
    #[test]
    fn a_steadily_falling_residual_is_converging() {
        let values: Vec<f64> = (0..12).map(|k| 1.0e-2 * 0.5_f64.powi(k)).collect();
        assert_eq!(monitor(&values).verdict(), ResidualVerdict::Converging);
        // Even a decay that only just beats the threshold.
        let values: Vec<f64> = (0..12).map(|k| 1.0e-2 * 0.85_f64.powi(k)).collect();
        assert_eq!(monitor(&values).verdict(), ResidualVerdict::Converging);
    }

    /// Alternating up and down is sloshing, even when the amplitude is not
    /// growing: the update is over-correcting.
    #[test]
    fn an_oscillating_residual_is_sloshing() {
        let values = [1e-2, 3e-3, 8e-3, 2e-3, 7e-3, 1.5e-3, 6e-3, 1e-3];
        assert_eq!(monitor(&values).verdict(), ResidualVerdict::Sloshing);
    }

    /// A residual that climbs far above the best value seen is sloshing
    /// however smoothly it got there.
    #[test]
    fn a_residual_far_above_its_own_best_is_sloshing() {
        // Monotone growth: every ratio exceeds one, so the rise count catches
        // it too.
        let values = [1e-6, 2e-6, 4e-6, 8e-6, 1.6e-5, 3.2e-5, 6.4e-5];
        assert_eq!(monitor(&values).verdict(), ResidualVerdict::Sloshing);
        // One jump after a long healthy stretch: no run of rises, but the
        // blow-up test fires.
        let mut values: Vec<f64> = (0..10).map(|k| 1.0e-2 * 0.5_f64.powi(k)).collect();
        values.push(values[values.len() - 1] * 1000.0);
        assert_eq!(monitor(&values).verdict(), ResidualVerdict::Sloshing);
    }

    /// Ratios that sit just under one are the stiff case, and must NOT be read
    /// as sloshing: the remedies are opposites.
    #[test]
    fn a_creeping_residual_is_stiff_and_not_sloshing() {
        let values: Vec<f64> = (0..14).map(|k| 1.0e-3 * 0.995_f64.powi(k)).collect();
        assert_eq!(monitor(&values).verdict(), ResidualVerdict::Stiff);
        // Comfortably faster than the threshold: progress, not a stall.
        let values: Vec<f64> = (0..14).map(|k| 1.0e-3 * 0.80_f64.powi(k)).collect();
        assert_eq!(monitor(&values).verdict(), ResidualVerdict::Converging);
        // Between the two thresholds the answer is "no verdict yet" rather
        // than a guess: an iteration falling by 5% a step is neither healthy
        // enough to leave alone nor stalled enough to intervene on.
        let values: Vec<f64> = (0..14).map(|k| 1.0e-3 * 0.95_f64.powi(k)).collect();
        assert_eq!(monitor(&values).verdict(), ResidualVerdict::TooEarly);
    }

    /// A sequence that both rises and creeps is called unstable, because
    /// raising the temperature on an oscillating iteration does not help.
    #[test]
    fn instability_outranks_stiffness() {
        let mut values: Vec<f64> = (0..12).map(|k| 1.0e-3 * 0.995_f64.powi(k)).collect();
        let last = values.len() - 1;
        values[last] *= 1.05;
        values[last - 2] *= 1.05;
        assert_eq!(monitor(&values).verdict(), ResidualVerdict::Sloshing);
    }

    /// Too few iterations is its own answer, not a guess.
    #[test]
    fn a_short_history_says_too_early() {
        assert_eq!(monitor(&[]).verdict(), ResidualVerdict::TooEarly);
        assert_eq!(monitor(&[1e-2]).verdict(), ResidualVerdict::TooEarly);
        assert_eq!(
            monitor(&[1e-2, 5e-3, 2e-3, 1e-3]).verdict(),
            ResidualVerdict::TooEarly
        );
    }

    /// Residuals at the noise floor are converged, not slow: their ratios say
    /// nothing and must not be read as a stall.
    #[test]
    fn the_noise_floor_is_not_mistaken_for_a_stall() {
        let values = vec![1.0e-15; 20];
        assert_eq!(monitor(&values).verdict(), ResidualVerdict::TooEarly);
        // A real decay that ends at the floor is still converging.
        let mut values: Vec<f64> = (0..10).map(|k| 1.0e-4 * 0.3_f64.powi(k)).collect();
        values.extend(std::iter::repeat_n(1.0e-16, 6));
        assert_eq!(monitor(&values).verdict(), ResidualVerdict::Converging);
    }

    // -----------------------------------------------------------------------
    // Kerker
    // -----------------------------------------------------------------------

    /// The preconditioner damps each eigenmode of the Coulomb kernel by
    /// exactly `1 / (1 + beta lambda)`.
    ///
    /// This is the whole claim, checked term by term rather than through
    /// whether some calculation converged faster: a preconditioner that
    /// merely scaled everything down would also speed things up, and would be
    /// a different (and wrong) thing.
    #[test]
    fn kerker_damps_each_coulomb_eigenmode_by_one_over_one_plus_beta_lambda() {
        // A symmetric off-diagonal kernel with a zero diagonal, so `J~ == J`
        // and its eigenvalues are the damping factors under test.
        let n = 4;
        let mut kernel = Matrix::zeros(n, n);
        let couplings = [
            (0, 1, 0.62),
            (0, 2, 0.31),
            (0, 3, 0.17),
            (1, 2, 0.44),
            (1, 3, 0.23),
            (2, 3, 0.55),
        ];
        for (i, j, value) in couplings {
            kernel[(i, j)] = value;
            kernel[(j, i)] = value;
        }
        let eigen = crate::linalg::symmetric_eigen_jacobi(&kernel, 1.0e-13, 200).expect("eigen");
        for beta in [0.25, 1.0, 3.0] {
            for (mode, &lambda) in eigen.values.iter().enumerate() {
                let mut residual: Vec<f64> =
                    (0..n).map(|row| eigen.vectors[(row, mode)]).collect();
                let before = residual.clone();
                kerker_precondition(&kernel, beta, &mut residual).expect("precondition");
                let expected = 1.0 / (1.0 + beta * lambda);
                for (after, start) in residual.iter().zip(before.iter()) {
                    assert!(
                        (after - expected * start).abs() < 1.0e-10,
                        "beta {beta}, mode {mode} (lambda {lambda:.6}): got {after:.12}, \
                         expected {:.12}",
                        expected * start
                    );
                }
            }
        }
    }

    /// The on-site hardness is not part of what the filter damps, so the
    /// diagonal of the kernel does not change the answer.
    #[test]
    fn the_kernel_diagonal_is_ignored() {
        let n = 3;
        let mut bare = Matrix::zeros(n, n);
        for (i, j, value) in [(0, 1, 0.4), (0, 2, 0.2), (1, 2, 0.3)] {
            bare[(i, j)] = value;
            bare[(j, i)] = value;
        }
        let mut with_diagonal = bare.clone();
        for i in 0..n {
            with_diagonal[(i, i)] = 7.0 + i as f64;
        }
        let mut a = vec![1.0, -2.0, 0.5];
        let mut b = a.clone();
        kerker_precondition(&bare, 0.8, &mut a).unwrap();
        kerker_precondition(&with_diagonal, 0.8, &mut b).unwrap();
        for (x, y) in a.iter().zip(b.iter()) {
            assert!((x - y).abs() < 1.0e-12, "{x} vs {y}");
        }
    }

    /// The preconditioned target must not change the cell's total charge.
    ///
    /// This is the invariant the first implementation missed: `P` mixes the
    /// components of the residual and the raw output moved 4.6e-2 electrons
    /// into the cell, which the 3D shell Ewald refuses outright.
    #[test]
    fn the_preconditioned_target_conserves_the_total_charge() {
        let n = 5;
        let mut kernel = Matrix::zeros(n, n);
        for i in 0..n {
            kernel[(i, i)] = 0.4 + 0.05 * i as f64;
            for j in 0..i {
                let value = 0.3 / (1.0 + (i - j) as f64);
                kernel[(i, j)] = value;
                kernel[(j, i)] = value;
            }
        }
        // Two shells on atom 0, three on atom 1.
        let shell_atom = [0, 0, 1, 1, 1];
        let current_shell = [-0.21, 0.05, 0.11, -0.02, 0.07];
        let target_shell = [-0.33, 0.09, 0.18, -0.05, 0.11];
        let current_atomic = [
            current_shell[0] + current_shell[1],
            current_shell[2] + current_shell[3] + current_shell[4],
        ];
        // Both distributions are neutral, as the SCC's always are.
        assert!(current_shell.iter().sum::<f64>().abs() < 1.0e-12);
        assert!(target_shell.iter().sum::<f64>().abs() < 1.0e-12);

        for beta in [0.5, 2.0, 8.0] {
            let (atomic, shell) = kerker_preconditioned_target(
                &kernel,
                beta,
                &shell_atom,
                &current_atomic,
                &current_shell,
                &target_shell,
            )
            .unwrap();
            let total: f64 = shell.iter().sum();
            assert!(
                total.abs() < 1.0e-12,
                "beta {beta}: the preconditioned target carries {total:.3e} net charge"
            );
            // The atomic charges stay the per-atom shell sums.
            assert!((atomic[0] - (shell[0] + shell[1])).abs() < 1.0e-12);
            assert!((atomic[1] - (shell[2] + shell[3] + shell[4])).abs() < 1.0e-12);
            assert!((atomic.iter().sum::<f64>()).abs() < 1.0e-12);
            // The filter did something: the target it hands the mixer is not
            // the raw one. (How much it damps each MODE is the separate,
            // sharper claim of the eigenmode test above; the max norm of the
            // whole residual need not shrink, because an off-diagonal kernel
            // has negative eigenvalues too and those modes are amplified.)
            let changed: f64 = shell
                .iter()
                .zip(target_shell.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0, f64::max);
            assert!(
                changed > 1.0e-6,
                "beta {beta}: the preconditioned target is indistinguishable from the raw one"
            );
        }
    }

    /// A damping parameter large enough to make `I + beta J~` singular is an
    /// error rather than a silently wrong step.
    ///
    /// `J~` is the kernel without its on-site diagonal, so it has negative
    /// eigenvalues as well as positive ones, and `1 + beta lambda` passes
    /// through zero at `beta = -1 / lambda_min`. That is the ceiling on a
    /// usable `beta`, and it depends on the system.
    #[test]
    fn a_beta_that_makes_the_filter_singular_is_refused() {
        let mut kernel = Matrix::zeros(2, 2);
        kernel[(0, 1)] = 0.5;
        kernel[(1, 0)] = 0.5;
        // Eigenvalues of the off-diagonal part are +/- 0.5, so beta = 2 puts
        // 1 + beta * (-0.5) exactly at zero.
        let mut residual = vec![1.0, -1.0];
        assert!(kerker_precondition(&kernel, 2.0, &mut residual).is_err());
        // Just below it still works.
        let mut residual = vec![1.0, -1.0];
        assert!(kerker_precondition(&kernel, 1.5, &mut residual).is_ok());
    }

    /// `beta = 0` is the identity, so a caller can switch the filter off
    /// without branching.
    #[test]
    fn zero_beta_is_the_identity() {
        let mut kernel = Matrix::zeros(2, 2);
        kernel[(0, 1)] = 0.9;
        kernel[(1, 0)] = 0.9;
        let mut residual = vec![0.3, -0.7];
        kerker_precondition(&kernel, 0.0, &mut residual).unwrap();
        assert_eq!(residual, vec![0.3, -0.7]);
    }

    // -----------------------------------------------------------------------
    // Classification and annealing
    // -----------------------------------------------------------------------

    use crate::math::Vec3;
    use crate::params::Gfn2Parameters;
    use crate::system::{Atom, PeriodicSystem, ANGSTROM_TO_BOHR};

    fn model() -> crate::model::Gfn2PbcModel {
        crate::model::Gfn2PbcModel::new(Gfn2Parameters::bundled_gfn2().expect("parameters"))
    }

    fn water() -> PeriodicSystem {
        let a = ANGSTROM_TO_BOHR;
        PeriodicSystem::new(
            vec![
                Atom {
                    z: 8,
                    position: Vec3::zero(),
                },
                Atom {
                    z: 1,
                    position: Vec3::new(0.757 * a, 0.586 * a, 0.0),
                },
                Atom {
                    z: 1,
                    position: Vec3::new(-0.757 * a, 0.586 * a, 0.0),
                },
            ],
            None,
        )
    }

    fn tight(temperature: f64) -> ElectronicOptions {
        ElectronicOptions {
            charge_tolerance: 1.0e-11,
            max_scf: 400,
            final_polish_iterations: 30,
            electronic_temperature: temperature,
            ..ElectronicOptions::default()
        }
    }

    /// Water is an insulator by both signals; a solution with fractional
    /// occupations is metallic whatever its nominal gap.
    #[test]
    fn a_gapped_closed_shell_is_classified_as_an_insulator() {
        let result =
            crate::electronic::run_electronic_core(&water(), &model(), tight(300.0)).unwrap();
        assert!(result.converged);
        let frontier = result.frontier_orbitals().unwrap();
        assert_eq!(classify_from_frontier(&frontier), SccClass::Insulator);
        assert!(frontier.gap_hartree().unwrap() > METALLIC_GAP_HARTREE);
    }

    /// A very high electronic temperature smears the occupations of the same
    /// molecule until the classification flips, which is the behaviour the
    /// threshold exists to produce.
    #[test]
    fn fractional_occupations_are_classified_as_metallic() {
        let result = crate::electronic::run_electronic_core(&water(), &model(), tight(50_000.0))
            .expect("hot water");
        let frontier = result.frontier_orbitals().unwrap();
        assert!(
            !frontier.alpha.integral_occupations,
            "50000 K must smear the occupations"
        );
        assert_eq!(classify_from_frontier(&frontier), SccClass::Metallic);
    }

    /// The annealed answer IS the target temperature's answer.
    ///
    /// The hot solves only supply a starting guess, so on a system that
    /// converges directly the two routes must agree to the SCC tolerance. If
    /// they did not, annealing would be a change of method rather than a
    /// convergence aid.
    #[test]
    fn annealing_reaches_the_same_answer_as_a_direct_solve() {
        let system = water();
        let m = model();
        for target in [300.0, 1000.0] {
            let direct =
                crate::electronic::run_electronic_core(&system, &m, tight(target)).unwrap();
            assert!(direct.converged);
            let (annealed, report) = anneal_electronic_temperature(
                &system,
                &m,
                &tight(target),
                AnnealingSchedule::default(),
            )
            .unwrap();
            assert!(report.converged);
            assert_eq!(
                *report.temperatures.last().expect("non-empty schedule"),
                target,
                "the schedule must end at the target temperature"
            );
            assert!(
                report.temperatures.len() >= 2,
                "the schedule must actually detour: {:?}",
                report.temperatures
            );
            assert!(
                report.temperatures[0] > target,
                "the first solve must be hotter than the target"
            );
            let difference = (annealed.total_energy - direct.total_energy).abs();
            println!(
                "[anneal] target {target} K via {:?}: dE {difference:.3e} Eh",
                report.temperatures
            );
            assert!(
                difference < 1.0e-8,
                "annealed and direct energies must agree at {target} K, differ by \
                 {difference:.3e} Eh"
            );
        }
    }

    /// A zero target temperature is a valid destination, and the schedule
    /// still terminates.
    #[test]
    fn annealing_terminates_for_a_zero_target_temperature() {
        let (_, report) = anneal_electronic_temperature(
            &water(),
            &model(),
            &tight(0.0),
            AnnealingSchedule::default(),
        )
        .unwrap();
        assert_eq!(*report.temperatures.last().unwrap(), 0.0);
        assert!(report.temperatures.len() > 2, "{:?}", report.temperatures);
        assert!(report.temperatures.windows(2).all(|w| w[0] > w[1]));
    }

    /// A schedule that could not terminate is refused rather than run.
    #[test]
    fn a_degenerate_annealing_schedule_is_refused() {
        for schedule in [
            AnnealingSchedule {
                cool_factor: 1.0,
                ..AnnealingSchedule::default()
            },
            AnnealingSchedule {
                cool_factor: 0.5,
                ..AnnealingSchedule::default()
            },
            AnnealingSchedule {
                start_factor: 0.5,
                ..AnnealingSchedule::default()
            },
        ] {
            assert!(
                anneal_electronic_temperature(&water(), &model(), &tight(300.0), schedule)
                    .is_err(),
                "{schedule:?}"
            );
        }
    }

    /// Shape mismatches and impossible damping parameters are refused.
    #[test]
    fn malformed_preconditioner_input_is_refused() {
        let kernel = Matrix::zeros(3, 3);
        let mut residual = vec![1.0, 2.0];
        assert!(kerker_precondition(&kernel, 1.0, &mut residual).is_err());
        let mut residual = vec![1.0, 2.0, 3.0];
        assert!(kerker_precondition(&kernel, -1.0, &mut residual).is_err());
        assert!(kerker_precondition(&kernel, f64::NAN, &mut residual).is_err());
    }
}
