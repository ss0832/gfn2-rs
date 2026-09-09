// SPDX-License-Identifier: GPL-3.0-or-later
//! Stability analysis of a converged SCC solution.
//!
//! An SCC iteration reports convergence when its residual vanishes, and every
//! residual in use here vanishes at a stationary point regardless of whether
//! that point is a minimum. Fock-space ADIIS→CDIIS drives the commutator
//! `FPS - SPF` to zero, which is a stationarity condition, not a minimality
//! one. So "converged" and "correct" are different claims, and this module
//! makes the second one testable.
//!
//! Three questions, cheapest first:
//!
//! 1. **Is the solution a minimum in the CHARGES?** The on-site curvature of
//!    the SCC energy is `eta_s + 2 gamma3_s q_s` per shell. The second-order
//!    term contributes the shell hardness `eta_s > 0`; the third-order term
//!    contributes `2 gamma3_s q_s`, which is negative wherever a shell has
//!    gained charge and unbounded as `q_s` grows, because `E3` goes as `q^3`.
//!    A negative entry means the iteration has settled on a maximum along that
//!    coordinate. This costs one multiply per shell.
//! 2. **Is the frontier gap open?** A closed-shell reference at 300 K should
//!    have integer occupations. Fractional ones mean levels have collapsed
//!    onto the Fermi level, which is what a spurious solution looks like from
//!    the outside, and it is also what stops the orbital test below from
//!    running at all.
//! 3. **Is the solution a minimum in the ORBITAL rotations?** This is the
//!    DFT/HF stability analysis proper: the lowest eigenvalue of the
//!    electronic Hessian. In the Tamm-Dancoff form the crate already carries,
//!    that is the lowest TDA excitation energy. The singlet channel tests
//!    INTERNAL stability (is there a lower solution of the same symmetry); the
//!    triplet channel tests EXTERNAL stability (would a spin-polarized
//!    solution be lower, the restricted-to-unrestricted test). A negative
//!    eigenvalue in either channel means the reference is a saddle point.
//!
//! The first two are cheap enough to run after every SCC. The third costs a
//! Davidson solve and is opt-in.

use crate::electronic::{ElectronicResult, FrontierOrbitals};
use crate::error::Result;
use crate::model::Gfn2PbcModel;
use crate::system::PeriodicSystem;
use crate::tda::{solve_tda_from_electronic, TdaOptions, TdaSpinAdaptation};

/// Outcome of one stability channel that may legitimately not apply.
#[derive(Clone, Debug, PartialEq)]
pub enum Channel {
    /// The lowest eigenvalue of this channel, in Hartree. Negative is unstable.
    Value(f64),
    /// The channel could not run, with the reason. This is a finding, not an
    /// error: a reference whose frontier gap has collapsed cannot be given a
    /// Tamm-Dancoff spectrum, and that fact is itself evidence about it.
    Unavailable(String),
}

impl Channel {
    /// `Some(false)` when this channel proves instability, `Some(true)` when it
    /// proves stability, `None` when it did not run.
    pub fn is_stable(&self) -> Option<bool> {
        match self {
            Self::Value(v) => Some(*v > 0.0),
            Self::Unavailable(_) => None,
        }
    }
}

/// What [`analyze_stability`] found.
#[derive(Clone, Debug)]
pub struct StabilityReport {
    /// Smallest on-site charge curvature over all shells, `Eh/e^2`.
    pub charge_curvature_min: f64,
    /// Which shell it belongs to, and that shell's charge.
    pub charge_curvature_shell: usize,
    pub charge_curvature_shell_charge: f64,
    /// Whether the occupations are integer (an open frontier gap).
    ///
    /// Judged per spin channel, so a doublet's singly occupied orbital counts
    /// as integral: it holds exactly one alpha electron and no beta one. The
    /// spin-summed value of one electron in a two-electron level is not the
    /// question being asked.
    pub integer_occupations: bool,
    /// The frontier levels of the converged solution. `None` when they are not
    /// defined, which today means the divide-and-conquer path: its levels are
    /// pooled from independent subsystem diagonalizations.
    pub frontier: Option<FrontierOrbitals>,
    /// The frontier gap in hartree, when there is a HOMO-LUMO pair to take it
    /// between.
    pub gap_hartree: Option<f64>,
    /// Lowest singlet TDA eigenvalue: internal (orbital) stability.
    pub singlet: Channel,
    /// Lowest triplet TDA eigenvalue: external (spin) stability, i.e. whether
    /// a spin-polarized solution would be lower.
    pub triplet: Channel,
}

impl StabilityReport {
    /// Whether nothing found says the solution is not a minimum.
    ///
    /// A channel that could not run does not make the answer unstable by
    /// itself; the fractional-occupation flag covers that case explicitly.
    pub fn is_stable(&self) -> bool {
        self.charge_curvature_min > 0.0
            && self.integer_occupations
            && self.singlet.is_stable() != Some(false)
            && self.triplet.is_stable() != Some(false)
    }

    /// One line per finding, for a report or a warning.
    pub fn findings(&self) -> Vec<String> {
        let mut out = Vec::new();
        if !(self.charge_curvature_min > 0.0) {
            out.push(format!(
                "the SCC energy is CONCAVE in the charge of shell {} (q = {:.4} e, curvature \
                 {:.3e} Eh/e^2): that shell sits at a maximum, not a minimum, and the q^3 \
                 third-order term has stopped being a small correction",
                self.charge_curvature_shell,
                self.charge_curvature_shell_charge,
                self.charge_curvature_min
            ));
        }
        if !self.integer_occupations {
            let where_ = match self.gap_hartree {
                Some(gap) => format!(", and the frontier gap is {gap:.3e} Eh"),
                None => String::new(),
            };
            out.push(format!(
                "the occupations are fractional at the requested electronic temperature, so \
                 the frontier gap has collapsed onto the Fermi level{where_}"
            ));
        }
        if let Channel::Value(v) = self.singlet {
            if v <= 0.0 {
                out.push(format!(
                    "the lowest singlet TDA eigenvalue is {v:.6e} Eh: the reference is a saddle \
                     point in the orbital rotations (internal instability)"
                ));
            }
        }
        if let Channel::Value(v) = self.triplet {
            if v <= 0.0 {
                out.push(format!(
                    "the lowest triplet TDA eigenvalue is {v:.6e} Eh: a spin-polarized solution \
                     lies lower (external instability); re-run with --spinpol"
                ));
            }
        }
        out
    }
}

/// Run the stability analysis on a converged result.
///
/// `orbital_channels` selects whether the two Tamm-Dancoff solves run; they
/// cost a Davidson iteration each and are worth skipping when only the cheap
/// charge test is wanted. Nothing here returns `Err` for an unstable or
/// awkward reference: a channel that cannot run reports why, because "this
/// system has no frontier gap" is an answer, not a failure.
pub fn analyze_stability(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    electronic: &ElectronicResult,
    orbital_channels: bool,
) -> Result<StabilityReport> {
    let curvature = crate::electronic::scc_charge_curvature(
        &model.params,
        &electronic.basis,
        &electronic.shell_charges,
    )?;
    let (shell, &min) = curvature
        .iter()
        .enumerate()
        .min_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
        .unwrap_or((0, &f64::INFINITY));
    // The frontier is asked for per spin channel: an open-shell doublet has
    // integral alpha and beta occupations even though its spin-summed frontier
    // level holds one electron out of two, and calling that a collapsed gap
    // would raise a finding on every radical.
    let frontier = electronic.frontier_orbitals().ok();
    let integer_occupations = match frontier.as_ref() {
        Some(f) => f.alpha.integral_occupations && f.beta.integral_occupations,
        // No frontier analysis means no evidence either way; the charge and
        // orbital channels still speak.
        None => true,
    };
    let gap_hartree = frontier.as_ref().and_then(|f| f.gap_hartree());

    let mut singlet = Channel::Unavailable("not requested".to_string());
    let mut triplet = Channel::Unavailable("not requested".to_string());
    if orbital_channels {
        for (adaptation, slot) in [
            (TdaSpinAdaptation::Singlet, &mut singlet),
            (TdaSpinAdaptation::Triplet, &mut triplet),
        ] {
            let options = TdaOptions {
                n_states: 1,
                spin_adaptation: adaptation,
                ..TdaOptions::default()
            };
            *slot = match solve_tda_from_electronic(system, model, electronic, options) {
                Ok(result) => match result.states.first() {
                    Some(state) => Channel::Value(state.excitation_energy),
                    None => Channel::Unavailable("the solver returned no state".to_string()),
                },
                Err(err) => Channel::Unavailable(err.to_string()),
            };
        }
    }

    Ok(StabilityReport {
        charge_curvature_min: min,
        charge_curvature_shell: shell,
        charge_curvature_shell_charge: electronic
            .shell_charges
            .get(shell)
            .copied()
            .unwrap_or(0.0),
        integer_occupations,
        frontier,
        gap_hartree,
        singlet,
        triplet,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::electronic::{run_electronic_core, ElectronicOptions};
    use crate::math::Vec3;
    use crate::params::Gfn2Parameters;
    use crate::scc_accel::SccAccelerator;
    use crate::system::Atom;

    fn tetrahedral(centre: u8, ligand: u8, r: f64) -> PeriodicSystem {
        let s = r / 3.0_f64.sqrt() * 1.8897259886;
        let dirs = [
            (1.0, 1.0, 1.0),
            (1.0, -1.0, -1.0),
            (-1.0, 1.0, -1.0),
            (-1.0, -1.0, 1.0),
        ];
        let mut atoms = vec![Atom {
            z: centre,
            position: Vec3::zero(),
        }];
        for (x, y, z) in dirs {
            atoms.push(Atom {
                z: ligand,
                position: Vec3::new(s * x, s * y, s * z),
            });
        }
        PeriodicSystem::new(atoms, None)
    }

    fn converge(system: &PeriodicSystem, accelerator: SccAccelerator) -> ElectronicResult {
        let params = Gfn2Parameters::bundled_gfn2().unwrap();
        let model = Gfn2PbcModel::new(params);
        run_electronic_core(
            system,
            &model,
            ElectronicOptions {
                charge_tolerance: 1.0e-10,
                max_scf: 400,
                scf_accelerator: accelerator,
                ..ElectronicOptions::default()
            },
        )
        .unwrap()
    }

    /// TiCl4 is the case this module was written for: the default accelerator
    /// converges onto a solution the charge test rejects, and the charge-space
    /// accelerator finds one it accepts. Both are "converged"; only one is a
    /// minimum.
    #[test]
    fn the_charge_test_separates_the_two_titanium_tetrachloride_solutions() {
        let system = tetrahedral(22, 17, 2.170);
        let params = Gfn2Parameters::bundled_gfn2().unwrap();
        let model = Gfn2PbcModel::new(params);

        let spurious = converge(&system, SccAccelerator::FockAdiisCdiis);
        let physical = converge(&system, SccAccelerator::ChargeSpace);
        assert!(spurious.converged && physical.converged, "both must converge");
        assert!(
            (spurious.total_energy - physical.total_energy).abs() > 1.0,
            "the two accelerators are expected to land on different solutions"
        );

        let bad = analyze_stability(&system, &model, &spurious, false).unwrap();
        let good = analyze_stability(&system, &model, &physical, false).unwrap();
        println!(
            "TiCl4: spurious curvature {:.4e} (q = {:.3}), physical {:.4e}",
            bad.charge_curvature_min, bad.charge_curvature_shell_charge, good.charge_curvature_min
        );
        assert!(
            bad.charge_curvature_min < 0.0,
            "the spurious solution must be flagged, curvature {:.3e}",
            bad.charge_curvature_min
        );
        assert!(!bad.is_stable() && !bad.findings().is_empty());
        assert!(
            good.charge_curvature_min > 0.0,
            "the physical solution must pass, curvature {:.3e}",
            good.charge_curvature_min
        );
        assert!(good.is_stable(), "{:?}", good.findings());
    }

    /// Water is a minimum in every channel, and the orbital solves run.
    #[test]
    fn water_is_stable_in_every_channel() {
        let b = 1.8897259886_f64;
        let system = PeriodicSystem::new(
            vec![
                Atom {
                    z: 8,
                    position: Vec3::new(0.0, -0.0024138852 * b, 0.0),
                },
                Atom {
                    z: 1,
                    position: Vec3::new(0.7620624543 * b, 0.5872069426 * b, 0.0),
                },
                Atom {
                    z: 1,
                    position: Vec3::new(-0.7620624543 * b, 0.5872069426 * b, 0.0),
                },
            ],
            None,
        );
        let params = Gfn2Parameters::bundled_gfn2().unwrap();
        let model = Gfn2PbcModel::new(params);
        let electronic = converge(&system, SccAccelerator::default());
        let report = analyze_stability(&system, &model, &electronic, true).unwrap();
        println!(
            "water: curvature {:.4e}, singlet {:?}, triplet {:?}",
            report.charge_curvature_min, report.singlet, report.triplet
        );
        assert!(report.integer_occupations);
        assert!(report.charge_curvature_min > 0.0);
        assert_eq!(report.singlet.is_stable(), Some(true));
        assert_eq!(report.triplet.is_stable(), Some(true));
        assert!(report.is_stable(), "{:?}", report.findings());
    }
}
