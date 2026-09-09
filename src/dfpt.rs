// SPDX-License-Identifier: GPL-3.0-or-later
//! Self-consistent linear response: the dynamical matrix at a wavevector `q`.
//!
//! # The name, since GFN2 has no density functional in it
//!
//! What this computes is **periodic CPHF** — coupled-perturbed self-consistent
//! field at a wavevector. The module is called `dfpt` because that is the name
//! the *method* goes by; the name points at the technique, not at the
//! reference. The equations are the same for any self-consistent mean field and
//! only the kernel `G(dP) = dF/dP · dP` differs. GFN2's kernel is the isotropic
//! IES `gamma`, the third-order onsite term, the anisotropic (AES) multipole
//! interaction and the D4 charge response — all of them CHARGE-channel and
//! local in the shell/multipole index. There is no exact exchange, so the two
//! complications a Hartree–Fock or hybrid DFPT has to carry — a non-local
//! `J - K` kernel, and `sum_T |T|^-1` diverging at Gamma — do not arise here.
//!
//! # Why it exists next to the supercell route
//!
//! Fourier-transforming force constants read off a supercell's Gamma Hessian is
//! exact, but only at the `q` the supercell can represent, and reaching a finer
//! `q` costs a supercell that grows as the cube of the refinement. The response
//! at one `q` can instead be computed directly, at the cost of a primitive
//! cell, for any `q`.
//!
//! # What makes `q != 0` different from the Hessian this crate already has
//!
//! Displace atom `b` in every cell `L` by `u e^{iq·L}`. That perturbation is
//! not lattice periodic, so it does not leave `k` alone: writing the
//! cell-periodic part of the first-order Hamiltonian as `h^(1)(T)`,
//! translational covariance gives
//!
//! ```text
//! <mu k'| H^(1) |nu k> = delta_{k', k+q} sum_T e^{ik·T} h^(1)(T)
//! ```
//!
//! so the perturbation couples `k` to `k + q` and to nothing else. Every
//! response object therefore carries TWO k indices, and the existing
//! `cphf::bloch` machinery — which is the `q = 0` case, where `k + q = k` and
//! the response is diagonal — is a special case rather than a starting point
//! that generalises for free.
//!
//! # Where `q` actually enters the bare perturbation (surveyed, not guessed)
//!
//! `cphf::bloch::accumulate_bloch_ao_derivative_task` calls
//! `add_bloch_derivative_center` TWICE for each AO pair `(mu at cell 0,
//! nu at cell T)`: once for the BRA atom and once for the KET atom. Displacing
//! atom `b` in every cell by `u e^{iq.L}` puts a different displacement phase
//! on each of those two calls, because the two centres sit in different cells:
//!
//! | contribution | displacement phase | Bloch phase | product |
//! |---|---|---|---|
//! | bra centre, in cell `0` | `e^{iq.0} = 1` | `e^{ik.T}` | `e^{ik.T}` — unchanged |
//! | ket centre, in cell `T` | `e^{iq.T}` | `e^{ik.T}` | `e^{i(k+q).T}` |
//!
//! So the `q`-dependent bare perturbation is the SAME code with one phase
//! changed: `bloch_phase(k, offset)` becomes `bloch_phase(k + q, offset)` on
//! the ket-centre call alone. The derivative integrals, the `h_pref`
//! coordination-number chain and the AES projections are all `q`-independent,
//! and `q = 0` reduces to the existing builder trivially.
//!
//! What is NOT free, and is what the non-zero-`q` path still needs:
//!
//! 1. **Bands at `k + q`.** The SCF converges on a k-mesh; `k + q` generally is
//!    not on it, so the converged Fock has to be diagonalised there.
//! 2. **The kernel at `q`.** The charge-channel coupling is a lattice sum,
//!    `gamma(q)_{st} = sum_T gamma_{st}(T) e^{iq.T}`, which needs the Ewald sum
//!    over `G + q` rather than `G`. At `q != 0` there is no `G = 0` divergence
//!    to regularise; as `q -> 0` that term is what carries the non-analytic
//!    (LO-TO) behaviour, which is why it deserves its own switch.
//! 3. **The `(k, k+q)` response objects and the force-constant contraction.**
//!
//! # Scope today
//!
//! `q = 0` is implemented by the route that is already validated: the relaxed
//! analytic Hessian, whose `q = 0` force constants ARE `C(0)`. That is not a
//! placeholder result — frequencies of a periodic cell at Gamma are the common
//! case, and routing them here gives them the same API, mass weighting and
//! acoustic-sum-rule reporting the general-`q` answer has.
//!
//! A non-zero `q` runs the periodic CPHF of the submodules below on the
//! PRIMITIVE cell: bands at `k` and `k + q`, the bare perturbation with the
//! one changed phase, the IES kernel Ewald-summed over `G + q`, a dense
//! shell-space solve, and the fixed-density skeleton phased term by term. Its
//! decisive acceptance is [`force_constants_at_commensurate_q`], the exact
//! supercell fold, which it reproduces at `q = 1/2` and `q = 1/3` (see
//! `q_tests`). The route is closed-shell, fully periodic (3D) and
//! isotropic-electrostatics-only: D4, AES, spin polarization and 1D/2D cells
//! are refused BY NAME rather than answered with a number that is missing a
//! term.
//!
//! **Metals are supported since v0.6.1.** A Fermi-smeared reference takes the
//! Mermin filling: both point sets are filled at the SCF's own chemical
//! potential and the band-pair quotients take their `df/deps` limits, so a
//! gapless frontier is well posed instead of refused (see [`bands`] and
//! [`response`]). At `q != 0` no chemical-potential shift accompanies it, and
//! that is exact rather than an approximation: a displacement wave of
//! wavevector `q != 0` has no `(k, k)` matrix element, so the first-order
//! eigenvalue shift `eps^x` vanishes, and with it the occupation response
//! `f^x = f'(eps^x - mu^x)` and the particle-number condition that would fix
//! `mu^x`. The Fermi-surface physics enters entirely through the `df/deps`
//! limit of the interband quotient. At `q = 0` the force constants ARE the
//! relaxed Hessian, which routes smeared references to the crate's Mermin
//! CPHF on its own.

use crate::error::{Gfn2Error, Result};
use crate::hessian::{compute_hessian, HessianMode, HessianOptions};
use crate::kpoints::KPoint;
use crate::linalg::Matrix;
use crate::system::PeriodicSystem;

mod bands;
mod cn;
mod complex;
mod kernel;
mod perturbation;
mod response;
mod skeleton;
mod solver;
#[cfg(test)]
mod q_tests;

/// `cm^-1` per `sqrt(Eh / (bohr^2 amu))`: the crate-wide constant from
/// [`crate::vibrations`], re-exported so callers of this module need not know
/// where the vibrational conventions live.
pub use crate::vibrations::CM_PER_SQRT_AU;

/// Whether [`frequencies_from_force_constants`] projects the rigid-body
/// (acoustic) subspace out of the Gamma-point force constants.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum AcousticProjection {
    /// Diagonalise all `3N` branches as they are (valid at every `q`; at
    /// Gamma the three acoustic branches come out as numerically vanishing
    /// values, positive or negative by roundoff).
    #[default]
    None,
    /// At Gamma only: diagonalise inside the orthogonal complement of the
    /// rigid-body subspace of the cell (3 translations for a slab or a
    /// crystal, plus the rotation about the axis of a 1D wire), returning
    /// exactly `3N - n` values through the same
    /// [`crate::vibrations::internal_modes_mass_weighted`] the molecular
    /// `--freq` and the NN trainer use. An error at `q != 0`, where the
    /// translations are not zero modes.
    AtGamma,
}

/// Harmonic frequencies (`cm^-1`, signed) from a [`DfptResult`], optionally
/// with the Gamma-point acoustic projection.
pub fn frequencies_from_force_constants(
    system: &PeriodicSystem,
    result: &DfptResult,
    projection: AcousticProjection,
) -> Result<Vec<f64>> {
    match projection {
        AcousticProjection::None => {
            let d_re = mass_weight(system, &result.force_constants_re)?;
            let d_im = mass_weight(system, &result.force_constants_im)?;
            frequencies_from_dynamical_matrix(&d_re, &d_im)
        }
        AcousticProjection::AtGamma => {
            if result.q.fractional.iter().any(|f| frac_is_nonzero(*f)) {
                return Err(Gfn2Error::InvalidInput(format!(
                    "acoustic projection is defined at Gamma only; these force constants are at \
                     q = {:?}, where a uniform translation is not a zero mode",
                    result.q.fractional
                )));
            }
            let max_im = result
                .force_constants_im
                .as_slice()
                .iter()
                .fold(0.0_f64, |acc, v| acc.max(v.abs()));
            if max_im > 1.0e-14 {
                return Err(Gfn2Error::InvalidInput(format!(
                    "acoustic projection at Gamma expects real force constants; largest \
                     imaginary element {max_im:.3e}"
                )));
            }
            let masses = crate::vibrations::atomic_masses(system)?;
            let hmw = crate::vibrations::mass_weighted_hessian(&result.force_constants_re, &masses)?;
            let subspace = crate::vibrations::rigid_body_subspace(system, &masses)?;
            let modes = crate::vibrations::internal_modes_mass_weighted(&hmw, &masses, &subspace)?;
            Ok(modes.frequencies_cm)
        }
    }
}

/// What [`enforce_acoustic_sum_rule`] did, and how far the input was from a
/// force-constant matrix to begin with.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct AcousticSumRuleReport {
    /// Largest `|element after - element before|`. On converged analytic force
    /// constants this is roundoff; a large value means the input was not a
    /// converged second derivative.
    pub max_change: f64,
    /// Acoustic residual afterwards, `max_{row, beta} |sum_b C[row, 3b+beta]|`.
    /// Zero to roundoff by construction.
    pub residual: f64,
    /// Largest `|C - C^T|` afterwards. Zero to roundoff whenever the input's
    /// row-sum block was symmetric; see the note on why that is not automatic.
    pub asymmetry: f64,
}

/// Impose the acoustic sum rule `sum_b C_{a alpha, b beta} = 0` on Gamma-point
/// force constants: symmetrise, then subtract each atom's row sum from its own
/// on-site `3 x 3` block, `C_aa <- C_aa - sum_b C_ab`.
///
/// # What this guarantees, and what it cannot
///
/// The row sums come out exactly zero — that projection is idempotent and is
/// applied last. Symmetry is a separate matter: the correction subtracts
/// `R[a][alpha][beta] = sum_b C[3a+alpha][3b+beta]` at `(3a+alpha, 3a+beta)`
/// and `R[a][beta][alpha]` at `(3a+beta, 3a+alpha)`, and those two are equal
/// only when the row-sum block is itself symmetric in its Cartesian indices.
/// So a single pass cannot in general deliver both, and neither can iterating:
/// re-symmetrising reinstates half the row-sum violation, and a symmetrised
/// correction leaves the antisymmetric part of `R` untouched forever. Rather
/// than iterate towards a fixed point that does not exist, this returns the
/// leftover [`AcousticSumRuleReport::asymmetry`] — which IS the antisymmetric
/// part of the input's row-sum defect, i.e. a measurement of how far the input
/// was from a real force-constant matrix, not an artefact of the method.
///
/// Nothing in the crate applies this automatically. The analytic force
/// constants satisfy the rule to roundoff already (`acoustic_sum_rule_max_abs`
/// in the CLI, the `hessian_acoustic_sum_rule` tests), so on them every field
/// of the report is roundoff; the function exists for force constants that
/// arrived from somewhere else.
pub fn enforce_acoustic_sum_rule(force_constants: &mut Matrix) -> Result<AcousticSumRuleReport> {
    let ndim = force_constants.rows();
    if force_constants.cols() != ndim || ndim % 3 != 0 {
        return Err(Gfn2Error::InvalidInput(
            "acoustic sum rule: force constants must be a square 3N x 3N matrix".to_string(),
        ));
    }
    let nat = ndim / 3;
    let original = force_constants.clone();
    for i in 0..ndim {
        for j in (i + 1)..ndim {
            let s = 0.5 * (force_constants[(i, j)] + force_constants[(j, i)]);
            force_constants[(i, j)] = s;
            force_constants[(j, i)] = s;
        }
    }
    for a in 0..nat {
        for alpha in 0..3 {
            for beta in 0..3 {
                let mut row_sum = 0.0;
                for b in 0..nat {
                    row_sum += force_constants[(3 * a + alpha, 3 * b + beta)];
                }
                force_constants[(3 * a + alpha, 3 * a + beta)] -= row_sum;
            }
        }
    }
    let mut asymmetry = 0.0_f64;
    for i in 0..ndim {
        for j in (i + 1)..ndim {
            asymmetry = asymmetry.max((force_constants[(i, j)] - force_constants[(j, i)]).abs());
        }
    }
    Ok(AcousticSumRuleReport {
        max_change: force_constants.max_abs_diff(&original),
        residual: crate::vibrations::acoustic_sum_rule_residual(force_constants),
        asymmetry,
    })
}

/// Whether the long-range monopole (Ewald) channel enters the response.
///
/// At `q != 0` the channel is the `G = 0` member of the phased Ewald
/// reciprocal sums — `4 pi e^{-q^2/4a^2} / (V q^2)` for `1/r` and
/// `2 pi E1(q^2/4a^2) / V` for the `r^-3` tail — which is finite, needs no
/// regularisation, and carries the non-analytic (LO–TO) behaviour as
/// `q -> 0`. With it the kernel is independent of the Ewald splitting
/// parameter; without it the kernel is NOT (the term is what balances the
/// real-space sums), so [`LongRange::Off`] is a diagnostic quantity at the
/// shipped splitting rather than a second physical kernel. Both facts are
/// measured in `dfpt::q_tests`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LongRange {
    /// Include it wherever there is a lattice to sum over. The default.
    #[default]
    Auto,
    /// Require it. A reference with no lattice has no lattice sum at all, and
    /// asking for the term there is an error rather than a quiet difference.
    Require,
    /// Leave it out, so the term's effect can be measured rather than argued.
    Off,
}

/// Response controls, over and above the ground-state [`crate::electronic::ElectronicOptions`].
///
/// # The k-set is the SCF's k-set
///
/// There is deliberately no way to sample the response more finely than the
/// density it is built on. The coupled-perturbed equations assume the
/// zeroth-order state satisfies the SCF condition; diagonalising a Fock matrix
/// converged on a coarse mesh at some finer `k` gives exact eigenpairs OF THAT
/// MATRIX but not a self-consistent ground state, so the response would belong
/// to a different functional and the frozen-phonon identity would stop holding.
#[derive(Clone, Debug)]
pub struct DfptOptions {
    /// Whether the long-range monopole channel is included.
    pub long_range: LongRange,
    /// Convergence tolerance on the response density's change between
    /// iterations.
    pub cpscf_tol: f64,
    /// Iteration cap for the coupled-perturbed solve.
    pub cpscf_max_iter: usize,
    /// Mixing fraction on the response density: `mix * new + (1 - mix) * old`.
    pub cpscf_mixing: f64,
}

impl Default for DfptOptions {
    // Written out rather than derived: a derived `Default` would give
    // `cpscf_tol = 0.0` and `cpscf_max_iter = 0`, i.e. a solver that never
    // converges and never iterates.
    fn default() -> Self {
        Self {
            long_range: LongRange::Auto,
            cpscf_tol: 1.0e-10,
            cpscf_max_iter: 300,
            cpscf_mixing: 0.5,
        }
    }
}

/// Which computation produced a [`DfptResult`].
///
/// Reported rather than implied, because a diagnostic that compares two
/// routes is only meaningful if it can assert which one actually ran.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DfptRoute {
    /// `q = 0` through [`crate::hessian::compute_hessian`].
    RelaxedHessian,
    /// Non-zero `q` through the periodic CPHF on the primitive cell.
    PeriodicCphf,
    /// [`force_constants_at_commensurate_q`]: a supercell's Gamma Hessian, folded.
    Supercell,
}

/// Force constants at one `q`, plus what is needed to judge them.
#[derive(Clone, Debug)]
pub struct DfptResult {
    /// `C(q)_{a alpha, b beta} = sum_T Phi(T) e^{iq·T}`, in `Eh/bohr^2`, as a
    /// pair of real matrices holding the real and imaginary parts. Hermitian.
    ///
    /// Complex numbers are carried as two real matrices because that is how
    /// every Bloch object in this crate is carried (`cphf::bloch`'s
    /// `(re, im)` blocks); introducing a complex matrix type here alone would
    /// make this module the odd one out.
    pub force_constants_re: Matrix,
    pub force_constants_im: Matrix,
    /// The `q` this was evaluated at.
    pub q: KPoint,
    /// Whether the long-range monopole channel (the `G = 0` term of the
    /// phased Ewald sums at `q != 0`) was actually included.
    pub long_range_included: bool,
    /// The computation that produced this result.
    pub route: DfptRoute,
    /// The frontier gap (Hartree) over the `k` and `k + q` point sets, on the
    /// periodic CPHF route; `None` elsewhere.
    pub frontier_gap: Option<f64>,
    /// Largest `|C - C^H|` element before the final hermitization: a defect
    /// in the phase structure shows up here before it shows up anywhere else.
    /// Zero on the routes that are symmetric by construction.
    pub hermiticity_residual: f64,
    /// Largest self-consistency residual of the shell-space response solve
    /// (periodic CPHF route only).
    pub response_residual: f64,
}

/// Mass-weighted dynamical matrix `D(q)`, in `Eh / (bohr^2 amu)`.
pub fn dynamical_matrix_dfpt(
    system: &PeriodicSystem,
    model: &crate::model::Gfn2PbcModel,
    electronic: &crate::electronic::ElectronicResult,
    hessian_options: &HessianOptions,
    q: KPoint,
) -> Result<(Matrix, Matrix)> {
    dynamical_matrix_dfpt_with(
        system,
        model,
        electronic,
        hessian_options,
        &DfptOptions::default(),
        q,
    )
}

/// [`dynamical_matrix_dfpt`] with explicit response controls.
pub fn dynamical_matrix_dfpt_with(
    system: &PeriodicSystem,
    model: &crate::model::Gfn2PbcModel,
    electronic: &crate::electronic::ElectronicResult,
    hessian_options: &HessianOptions,
    dfpt: &DfptOptions,
    q: KPoint,
) -> Result<(Matrix, Matrix)> {
    let result = force_constants_at_q_with(system, model, electronic, hessian_options, dfpt, q)?;
    Ok((
        mass_weight(system, &result.force_constants_re)?,
        mass_weight(system, &result.force_constants_im)?,
    ))
}

/// Mass-weight force constants that were obtained some other way — in
/// particular [`force_constants_at_commensurate_q`], so that route reaches
/// frequencies through the same conversion the `q = 0` path uses rather than
/// through a second one that could drift from it.
pub fn dynamical_matrix_from_force_constants(
    system: &PeriodicSystem,
    result: &DfptResult,
) -> Result<(Matrix, Matrix)> {
    Ok((
        mass_weight(system, &result.force_constants_re)?,
        mass_weight(system, &result.force_constants_im)?,
    ))
}

/// Harmonic frequencies in `cm^-1` from a mass-weighted `D(q)`, signed by the
/// eigenvalue so an imaginary mode reads as a negative wavenumber — the same
/// convention `--freq` and the trainer's mode analysis use.
///
/// A complex Hermitian `D` is diagonalised through its realification
/// `[[Re, -Im], [Im, Re]]`, a real symmetric matrix whose spectrum is the
/// physical one doubled (each eigenvalue twice); every other entry of the
/// sorted doubled spectrum is the physical spectrum, exactly, whatever the
/// degeneracy pattern. This is the same construction the crate's Bloch
/// eigensolves use.
pub fn frequencies_from_dynamical_matrix(d_re: &Matrix, d_im: &Matrix) -> Result<Vec<f64>> {
    Ok(modes_from_dynamical_matrix(d_re, d_im)?.frequencies_cm)
}

/// Harmonic branches of a dynamical matrix: the signed wavenumbers of
/// [`frequencies_from_dynamical_matrix`] together with the eigenvectors they
/// belong to.
///
/// The eigenvectors are MASS-WEIGHTED and unit norm, column `k` holding branch
/// `k`; `e_re[(i, k)] + i e_im[(i, k)]` is component `i = 3a + alpha` of
/// branch `k`. The Cartesian displacement pattern of atom `a` is that divided
/// by `sqrt(m_a)`, which is what [`PhononModes::cartesian_displacements`]
/// returns. At `q = 0` the imaginary part is exactly zero and the eigenvectors
/// are the usual real normal-mode vectors; away from Gamma the phase is
/// physical (it is the relative phase between neighbouring cells) and only the
/// overall phase of each column is arbitrary.
#[derive(Clone, Debug)]
pub struct PhononModes {
    /// Signed wavenumbers in `cm^-1`, negative for an imaginary branch.
    pub frequencies_cm: Vec<f64>,
    /// Real part of the mass-weighted eigenvectors, `3N x nbranch`.
    pub eigenvectors_re: Matrix,
    /// Imaginary part, same shape. All zero for a real dynamical matrix.
    pub eigenvectors_im: Matrix,
}

impl PhononModes {
    /// Cartesian displacement pattern of each branch, `v = M^{-1/2} q`,
    /// normalised so the largest component of each branch has modulus 1.
    ///
    /// Returned as `(re, im)` with the same shape as the eigenvectors. The
    /// per-branch normalisation is for reading and plotting: the mass-weighted
    /// eigenvectors are the orthonormal objects, and dividing by `sqrt(m)`
    /// does not preserve that.
    pub fn cartesian_displacements(&self, system: &PeriodicSystem) -> Result<(Matrix, Matrix)> {
        let masses = crate::vibrations::atomic_masses(system)?;
        let ndim = 3 * masses.len();
        if self.eigenvectors_re.rows() != ndim {
            return Err(Gfn2Error::InvalidInput(
                "phonon modes: eigenvector length does not match the atom count".to_string(),
            ));
        }
        let nbranch = self.eigenvectors_re.cols();
        let mut re = Matrix::zeros(ndim, nbranch);
        let mut im = Matrix::zeros(ndim, nbranch);
        for k in 0..nbranch {
            let mut scale = 0.0_f64;
            for i in 0..ndim {
                let s = masses[i / 3].sqrt();
                let (a, b) = (
                    self.eigenvectors_re[(i, k)] / s,
                    self.eigenvectors_im[(i, k)] / s,
                );
                re[(i, k)] = a;
                im[(i, k)] = b;
                scale = scale.max((a * a + b * b).sqrt());
            }
            if scale > 0.0 {
                for i in 0..ndim {
                    re[(i, k)] /= scale;
                    im[(i, k)] /= scale;
                }
            }
        }
        Ok((re, im))
    }
}

/// Diagonalise a dynamical matrix, keeping the eigenvectors.
pub fn modes_from_dynamical_matrix(d_re: &Matrix, d_im: &Matrix) -> Result<PhononModes> {
    let n = d_re.rows();
    if d_re.cols() != n || d_im.rows() != n || d_im.cols() != n {
        return Err(Gfn2Error::InvalidInput(
            "dynamical matrix must be square and its parts the same shape".to_string(),
        ));
    }
    let max_im = d_im
        .as_slice()
        .iter()
        .fold(0.0_f64, |acc, v| acc.max(v.abs()));
    let mut hermiticity = 0.0_f64;
    for i in 0..n {
        for j in 0..n {
            hermiticity = hermiticity
                .max((d_re[(i, j)] - d_re[(j, i)]).abs())
                .max((d_im[(i, j)] + d_im[(j, i)]).abs());
        }
    }
    if hermiticity > 1.0e-8 {
        return Err(Gfn2Error::InvalidInput(format!(
            "the dynamical matrix is not Hermitian (largest |D - D^H| element {hermiticity:.3e}); \
             its frequencies would not be real"
        )));
    }
    let (values, eigenvectors_re, eigenvectors_im) = if max_im <= 1.0e-14 {
        let eig = crate::linalg::symmetric_eigen_jacobi(d_re, 1.0e-12, 200)?;
        (eig.values, eig.vectors, Matrix::zeros(n, n))
    } else {
        let mut realified = Matrix::zeros(2 * n, 2 * n);
        for i in 0..n {
            for j in 0..n {
                realified[(i, j)] = d_re[(i, j)];
                realified[(i, j + n)] = -d_im[(i, j)];
                realified[(i + n, j)] = d_im[(i, j)];
                realified[(i + n, j + n)] = d_re[(i, j)];
            }
        }
        let eig = crate::linalg::symmetric_eigen_jacobi(&realified, 1.0e-12, 200)?;
        // Sort by INDEX rather than by value, so the eigenvectors can follow
        // the same permutation; the resulting value order is identical.
        let mut order: Vec<usize> = (0..2 * n).collect();
        order.sort_by(|&a, &b| {
            eig.values[a]
                .partial_cmp(&eig.values[b])
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        // Each physical eigenvalue appears twice; adjacent entries of the
        // sorted doubled spectrum are the two copies (or two copies of a
        // degenerate pair, which is the same multiset). Check the pairing.
        for pair in order.chunks(2) {
            let (a, b) = (eig.values[pair[0]], eig.values[pair[1]]);
            let scale = a.abs().max(b.abs()).max(1.0e-12);
            if (a - b).abs() > 1.0e-7 * scale {
                return Err(Gfn2Error::InvalidInput(format!(
                    "realified Hermitian eigenproblem did not pair: {a} vs {b}"
                )));
            }
        }
        // The realification maps `z = a + i b` to `(a; b)`, so the upper half
        // of a real eigenvector is the real part of the complex one and the
        // lower half its imaginary part. Both members of a degenerate pair
        // describe the same complex eigenvector up to an overall phase, so
        // taking every other one loses nothing.
        let selected: Vec<usize> = order.iter().step_by(2).copied().collect();
        let m = selected.len();
        let mut re = Matrix::zeros(n, m);
        let mut im = Matrix::zeros(n, m);
        for (col, &k) in selected.iter().enumerate() {
            for i in 0..n {
                re[(i, col)] = eig.vectors[(i, k)];
                im[(i, col)] = eig.vectors[(i + n, k)];
            }
        }
        (
            selected.iter().map(|&k| eig.values[k]).collect::<Vec<f64>>(),
            re,
            im,
        )
    };
    Ok(PhononModes {
        frequencies_cm: values
            .iter()
            .map(|&lam| lam.signum() * lam.abs().sqrt() * CM_PER_SQRT_AU)
            .collect(),
        eigenvectors_re,
        eigenvectors_im,
    })
}

/// Harmonic branches and their eigenvectors at one `q`.
pub fn phonon_modes_dfpt(
    system: &PeriodicSystem,
    model: &crate::model::Gfn2PbcModel,
    electronic: &crate::electronic::ElectronicResult,
    hessian_options: &HessianOptions,
    q: KPoint,
) -> Result<PhononModes> {
    let (re, im) = dynamical_matrix_dfpt(system, model, electronic, hessian_options, q)?;
    modes_from_dynamical_matrix(&re, &im)
}

/// Harmonic frequencies in `cm^-1` at one `q`.
pub fn frequencies_dfpt(
    system: &PeriodicSystem,
    model: &crate::model::Gfn2PbcModel,
    electronic: &crate::electronic::ElectronicResult,
    hessian_options: &HessianOptions,
    q: KPoint,
) -> Result<Vec<f64>> {
    let (re, im) = dynamical_matrix_dfpt(system, model, electronic, hessian_options, q)?;
    frequencies_from_dynamical_matrix(&re, &im)
}

/// The force constants themselves, with the response controls exposed.
pub fn force_constants_at_q(
    system: &PeriodicSystem,
    model: &crate::model::Gfn2PbcModel,
    electronic: &crate::electronic::ElectronicResult,
    hessian_options: &HessianOptions,
    q: KPoint,
) -> Result<DfptResult> {
    force_constants_at_q_with(
        system,
        model,
        electronic,
        hessian_options,
        &DfptOptions::default(),
        q,
    )
}

/// [`force_constants_at_q`] with explicit response controls.
pub fn force_constants_at_q_with(
    system: &PeriodicSystem,
    model: &crate::model::Gfn2PbcModel,
    electronic: &crate::electronic::ElectronicResult,
    hessian_options: &HessianOptions,
    dfpt: &DfptOptions,
    q: KPoint,
) -> Result<DfptResult> {
    let lattice = system.lattice.as_ref().ok_or_else(|| {
        Gfn2Error::InvalidInput(
            "DFPT needs a lattice: a molecule has no wavevector to respond at. Use the molecular \
             Hessian instead."
                .to_string(),
        )
    })?;
    check_options(dfpt)?;
    check_q_against_periodicity(lattice, q)?;

    let nonzero = q.fractional.iter().any(|f| frac_is_nonzero(*f));
    if nonzero {
        if dfpt.long_range == LongRange::Require && !lattice.is_fully_periodic() {
            return Err(Gfn2Error::InvalidInput(
                "DfptOptions::long_range = Require needs a fully periodic (3D) lattice: only \
                 there is the phased Ewald G = 0 term defined"
                    .to_string(),
            ));
        }
        return solver::force_constants_at_q_dfpt(
            system,
            model,
            electronic,
            hessian_options,
            dfpt,
            q,
        );
    }

    // q = 0: the perturbation IS lattice periodic, `k + q = k`, and the force
    // constants are exactly the relaxed Hessian this crate already validates
    // against the analytic gradient's finite difference. Routing them through
    // here rather than reimplementing them is the point: a q = 0 answer that
    // disagreed with `compute_hessian` would be a bug in this module, so there
    // is nothing to gain by giving it a second implementation.
    let mut options = hessian_options.clone();
    if dfpt.long_range == LongRange::Off {
        return Err(Gfn2Error::InvalidInput(
            "DfptOptions::long_range = Off is not implementable at q = 0 through the relaxed \
             Hessian: the Ewald monopole channel is not a separable term there, it is summed \
             into the isotropic IES kernel. Measure its effect at non-zero q instead, once that \
             path exists."
                .to_string(),
        ));
    }
    options.mode = HessianMode::Analytic;
    let hessian = compute_hessian(system, model, electronic, options)?.hessian;
    let ndim = 3 * system.atoms.len();
    Ok(DfptResult {
        force_constants_re: hessian,
        force_constants_im: Matrix::zeros(ndim, ndim),
        q,
        long_range_included: true,
        route: DfptRoute::RelaxedHessian,
        frontier_gap: None,
        hermiticity_residual: 0.0,
        response_residual: 0.0,
    })
}

/// `1e-10` in fractional coordinates: below this a component is `q = 0` for
/// every purpose here, and the reduction to the lattice-periodic Hessian is
/// exact rather than approximate.
const Q_ZERO_TOL: f64 = 1.0e-10;

fn frac_is_nonzero(f: f64) -> bool {
    // A fractional coordinate is defined modulo 1, so `q = (1, 0, 0)` is Gamma.
    let wrapped = f - f.round();
    wrapped.abs() > Q_ZERO_TOL
}

fn check_options(dfpt: &DfptOptions) -> Result<()> {
    if !(dfpt.cpscf_tol > 0.0) {
        return Err(Gfn2Error::InvalidInput(
            "DfptOptions::cpscf_tol must be positive".to_string(),
        ));
    }
    if dfpt.cpscf_max_iter == 0 {
        return Err(Gfn2Error::InvalidInput(
            "DfptOptions::cpscf_max_iter must be at least 1".to_string(),
        ));
    }
    if !(dfpt.cpscf_mixing > 0.0 && dfpt.cpscf_mixing <= 1.0) {
        return Err(Gfn2Error::InvalidInput(
            "DfptOptions::cpscf_mixing must be in (0, 1]".to_string(),
        ));
    }
    Ok(())
}

/// A `q` component along a NON-periodic axis is refused rather than wrapped.
///
/// A slab or a wire has directions with no lattice translation to carry a
/// phase, so `e^{iq·L}` is meaningless there and any answer would be silently
/// about a different perturbation than the caller asked for.
fn check_q_against_periodicity(lattice: &crate::lattice::Lattice, q: KPoint) -> Result<()> {
    for (axis, (&frac, &periodic)) in q
        .fractional
        .iter()
        .zip(lattice.periodic.iter())
        .enumerate()
    {
        if !periodic && frac_is_nonzero(frac) {
            return Err(Gfn2Error::InvalidInput(format!(
                "DFPT: q has component {frac} along axis {axis}, which is NOT periodic. There is \
                 no lattice translation along it to carry the phase e^(iq.L), so this q does not \
                 name a perturbation of this system."
            )));
        }
    }
    Ok(())
}

/// Divide force constants by `sqrt(m_a m_b)`, giving `Eh / (bohr^2 amu)`.
fn mass_weight(system: &PeriodicSystem, c: &Matrix) -> Result<Matrix> {
    let nat = system.atoms.len();
    let ndim = 3 * nat;
    if c.rows() != ndim || c.cols() != ndim {
        return Err(Gfn2Error::InvalidInput(
            "DFPT mass weighting: force-constant shape does not match the atom count".to_string(),
        ));
    }
    let masses: Vec<f64> = system
        .atoms
        .iter()
        .map(|a| crate::data_tables::relative_atomic_mass(a.z))
        .collect();
    if let Some(bad) = masses.iter().position(|m| !(*m > 0.0)) {
        return Err(Gfn2Error::InvalidInput(format!(
            "DFPT mass weighting: atom {bad} (Z = {}) has no positive relative atomic mass",
            system.atoms[bad].z
        )));
    }
    let mut out = Matrix::zeros(ndim, ndim);
    for row in 0..ndim {
        for col in 0..ndim {
            out[(row, col)] = c[(row, col)] / (masses[row / 3] * masses[col / 3]).sqrt();
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::electronic::{run_electronic_core, ElectronicOptions};
    use crate::hessian::HESSIAN_CPHF_DEFAULTS;
    use crate::lattice::Lattice;
    use crate::math::{Mat3, Vec3};
    use crate::model::Gfn2PbcModel;
    use crate::params::Gfn2Parameters;
    use crate::system::{Atom, PeriodicSystem};

    fn param_path() -> std::path::PathBuf {
        std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("data/param_gfn2-xtb.txt")
    }

    fn gamma() -> KPoint {
        KPoint {
            fractional: [0.0, 0.0, 0.0],
            weight: 1.0,
        }
    }

    /// H2 in a 12-bohr cubic cell, the same reference the periodic Hessian
    /// acceptance tests use.
    fn h2_cell() -> PeriodicSystem {
        let lattice = Lattice::new(
            Mat3::from_columns(
                Vec3::new(12.0, 0.0, 0.0),
                Vec3::new(0.0, 12.0, 0.0),
                Vec3::new(0.0, 0.0, 12.0),
            ),
            [true, true, true],
        )
        .unwrap();
        PeriodicSystem::new(
            vec![
                Atom {
                    z: 1,
                    position: Vec3::new(0.0, 0.0, 0.1),
                },
                Atom {
                    z: 1,
                    position: Vec3::new(1.45, 0.0, 0.0),
                },
            ],
            Some(lattice),
        )
    }

    fn reference() -> (
        PeriodicSystem,
        Gfn2PbcModel,
        crate::electronic::ElectronicResult,
        HessianOptions,
    ) {
        let params = Gfn2Parameters::from_file(param_path()).unwrap();
        let mut model = Gfn2PbcModel::new(params);
        model.pbc_electrostatics.charged_cell =
            crate::model::ChargedCellTreatment::UniformNeutralizingBackground;
        let system = h2_cell();
        let mut eo = ElectronicOptions::default();
        eo.enable_d4 = false;
        eo.enable_d4_atm = false;
        eo.enable_aes_scf = false;
        eo.charge_tolerance = 1.0e-12;
        eo.final_polish_iterations = 40;
        let electronic = run_electronic_core(&system, &model, eo.clone()).unwrap();
        let options = HessianOptions {
            include_fixed_charge: true,
            include_d4: false,
            include_aes_frozen: false,
            include_cphf_response: true,
            include_direct_pulay: true,
            mode: HessianMode::Analytic,
            electronic_options: Some(eo),
            cphf: HESSIAN_CPHF_DEFAULTS,
            ..HessianOptions::default()
        };
        (system, model, electronic, options)
    }

    /// THE reduction pin: at `q = 0` the force constants ARE the relaxed
    /// Hessian, bit for bit, and the imaginary part is exactly zero.
    ///
    /// This is what makes the `q = 0` path worth having rather than a detour —
    /// it cannot disagree with `compute_hessian`, because it IS
    /// `compute_hessian`. When a general-`q` solver lands, this test becomes
    /// the boundary condition it has to meet.
    #[test]
    fn at_gamma_the_force_constants_are_the_relaxed_hessian() {
        let (system, model, electronic, options) = reference();
        let direct = crate::hessian::compute_hessian(&system, &model, &electronic, options.clone())
            .unwrap()
            .hessian;
        let result =
            force_constants_at_q(&system, &model, &electronic, &options, gamma()).unwrap();
        assert_eq!(result.force_constants_re.rows(), direct.rows());
        for (a, b) in result
            .force_constants_re
            .as_slice()
            .iter()
            .zip(direct.as_slice())
        {
            assert_eq!(a.to_bits(), b.to_bits(), "q = 0 must BE the Hessian");
        }
        assert!(result
            .force_constants_im
            .as_slice()
            .iter()
            .all(|v| *v == 0.0));
    }

    /// A fractional coordinate is defined modulo 1, so `q = (1, 0, 0)` is
    /// Gamma and must take the same path — not be rejected as "non-zero".
    #[test]
    fn a_reciprocal_lattice_vector_is_gamma() {
        let (system, model, electronic, options) = reference();
        let q = KPoint {
            fractional: [1.0, -2.0, 3.0],
            weight: 1.0,
        };
        assert!(force_constants_at_q(&system, &model, &electronic, &options, q).is_ok());
    }

    /// Frequencies at Gamma, and the acoustic sum rule they have to satisfy:
    /// three modes at zero, because translating the whole crystal costs no
    /// energy.
    #[test]
    fn gamma_frequencies_carry_three_acoustic_modes() {
        let (system, model, electronic, options) = reference();
        let freqs = frequencies_dfpt(&system, &model, &electronic, &options, gamma()).unwrap();
        assert_eq!(freqs.len(), 3 * system.atoms.len());
        let mut sorted: Vec<f64> = freqs.iter().map(|f| f.abs()).collect();
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
        println!("H2 cell Gamma frequencies (cm^-1): {freqs:?}");
        for (i, f) in sorted.iter().take(3).enumerate() {
            assert!(
                *f < 5.0,
                "acoustic mode {i} should be ~0 cm^-1, got {f:.3}"
            );
        }
    }

    /// Same reference settings as [`reference`] on an arbitrary structure.
    fn reference_with(
        system: PeriodicSystem,
    ) -> (
        PeriodicSystem,
        Gfn2PbcModel,
        crate::electronic::ElectronicResult,
        HessianOptions,
    ) {
        let params = Gfn2Parameters::from_file(param_path()).unwrap();
        let mut model = Gfn2PbcModel::new(params);
        model.pbc_electrostatics.charged_cell =
            crate::model::ChargedCellTreatment::UniformNeutralizingBackground;
        let mut eo = ElectronicOptions::default();
        eo.enable_d4 = false;
        eo.enable_d4_atm = false;
        eo.enable_aes_scf = false;
        eo.charge_tolerance = 1.0e-12;
        eo.final_polish_iterations = 40;
        let electronic = run_electronic_core(&system, &model, eo.clone()).unwrap();
        let options = HessianOptions {
            include_fixed_charge: true,
            include_d4: false,
            include_aes_frozen: false,
            include_cphf_response: true,
            include_direct_pulay: true,
            mode: HessianMode::Analytic,
            electronic_options: Some(eo),
            cphf: HESSIAN_CPHF_DEFAULTS,
            ..HessianOptions::default()
        };
        (system, model, electronic, options)
    }

    /// H2 in the 12-bohr cell with the bond along x at a chosen length.
    fn h2_cell_with_bond(bond: f64) -> PeriodicSystem {
        let lattice = Lattice::new(
            Mat3::from_columns(
                Vec3::new(12.0, 0.0, 0.0),
                Vec3::new(0.0, 12.0, 0.0),
                Vec3::new(0.0, 0.0, 12.0),
            ),
            [true, true, true],
        )
        .unwrap();
        PeriodicSystem::new(
            vec![
                Atom {
                    z: 1,
                    position: Vec3::new(6.0 - 0.5 * bond, 6.0, 6.0),
                },
                Atom {
                    z: 1,
                    position: Vec3::new(6.0 + 0.5 * bond, 6.0, 6.0),
                },
            ],
            Some(lattice),
        )
    }

    /// The Gamma-point projection returns exactly `3N - 3` values for a 3D
    /// cell (translations only: rotations are not lattice symmetries), and
    /// they are a subset of the unprojected spectrum. For H2 in a box the
    /// three survivors are the stretch and two librations; the librations
    /// are near zero because the cell is large, not because they were
    /// projected.
    #[test]
    fn gamma_projection_returns_three_n_minus_three_modes() {
        let (system, model, electronic, options) = reference();
        let result =
            force_constants_at_q(&system, &model, &electronic, &options, gamma()).unwrap();
        let all = frequencies_from_force_constants(&system, &result, AcousticProjection::None)
            .unwrap();
        let internal =
            frequencies_from_force_constants(&system, &result, AcousticProjection::AtGamma)
                .unwrap();
        assert_eq!(all.len(), 6);
        assert_eq!(internal.len(), 3);
        let stretch = internal.iter().cloned().fold(f64::MIN, f64::max);
        assert!(
            (3900.0..4200.0).contains(&stretch),
            "H2 stretch {stretch} cm^-1 out of range"
        );
        for f in &internal {
            let nearest = all
                .iter()
                .map(|a| (a - f).abs())
                .fold(f64::MAX, f64::min);
            assert!(nearest < 1.0e-4, "projected value {f} absent from the full spectrum");
        }
        // The unprojected route agrees with the legacy function exactly.
        let legacy = frequencies_dfpt(&system, &model, &electronic, &options, gamma()).unwrap();
        for (a, b) in all.iter().zip(&legacy) {
            assert!((a - b).abs() < 1.0e-9);
        }
    }

    /// The eigenvectors returned alongside the frequencies really do
    /// diagonalise the dynamical matrix, and adding them changed no frequency.
    #[test]
    fn phonon_eigenvectors_diagonalise_the_dynamical_matrix() {
        let (system, model, electronic, options) = reference();
        let result =
            force_constants_at_q(&system, &model, &electronic, &options, gamma()).unwrap();
        let (d_re, d_im) = dynamical_matrix_from_force_constants(&system, &result).unwrap();
        let modes = modes_from_dynamical_matrix(&d_re, &d_im).unwrap();
        // Adding the eigenvectors must not have perturbed the values.
        let values_only = frequencies_from_dynamical_matrix(&d_re, &d_im).unwrap();
        assert_eq!(modes.frequencies_cm.len(), values_only.len());
        for (a, b) in modes.frequencies_cm.iter().zip(&values_only) {
            assert_eq!(a.to_bits(), b.to_bits(), "frequency moved: {a} vs {b}");
        }
        let n = d_re.rows();
        assert_eq!(modes.eigenvectors_re.rows(), n);
        assert_eq!(modes.eigenvectors_re.cols(), n);
        // Orthonormal columns.
        for a in 0..n {
            for b in 0..n {
                let dot: f64 = (0..n)
                    .map(|i| modes.eigenvectors_re[(i, a)] * modes.eigenvectors_re[(i, b)])
                    .sum();
                let want = if a == b { 1.0 } else { 0.0 };
                assert!((dot - want).abs() < 1.0e-10, "V^T V [{a},{b}] = {dot}");
            }
        }
        // D v = lambda v, with lambda recovered from the signed wavenumber.
        for k in 0..n {
            let f = modes.frequencies_cm[k];
            let lambda = f.signum() * (f / CM_PER_SQRT_AU).powi(2);
            let mut worst = 0.0_f64;
            for i in 0..n {
                let mut dv = 0.0;
                for j in 0..n {
                    dv += d_re[(i, j)] * modes.eigenvectors_re[(j, k)];
                }
                worst = worst.max((dv - lambda * modes.eigenvectors_re[(i, k)]).abs());
            }
            assert!(
                worst < 1.0e-10,
                "branch {k} ({f:.3} cm^-1): |D v - lambda v| = {worst:.3e}"
            );
        }
    }

    #[test]
    fn projection_is_refused_away_from_gamma() {
        let (system, _model, _electronic, _options) = reference();
        let ndim = 3 * system.atoms.len();
        let fake = DfptResult {
            force_constants_re: Matrix::identity(ndim),
            force_constants_im: Matrix::zeros(ndim, ndim),
            q: KPoint {
                fractional: [0.5, 0.0, 0.0],
                weight: 1.0,
            },
            long_range_included: true,
            route: DfptRoute::PeriodicCphf,
            frontier_gap: None,
            hermiticity_residual: 0.0,
            response_residual: 0.0,
        };
        let err = frequencies_from_force_constants(&system, &fake, AcousticProjection::AtGamma)
            .unwrap_err()
            .to_string();
        assert!(err.contains("Gamma only"), "{err}");
        assert!(
            frequencies_from_force_constants(&system, &fake, AcousticProjection::None).is_ok()
        );
    }

    /// On a converged reference the sum rule already holds to roundoff, so
    /// enforcing it is a no-op at the 1e-7 level and leaves the projected
    /// frequencies where they were.
    #[test]
    fn enforce_acoustic_sum_rule_is_a_no_op_on_a_converged_cell() {
        let (system, model, electronic, options) = reference();
        let mut result =
            force_constants_at_q(&system, &model, &electronic, &options, gamma()).unwrap();
        let before =
            frequencies_from_force_constants(&system, &result, AcousticProjection::AtGamma)
                .unwrap();
        let report = enforce_acoustic_sum_rule(&mut result.force_constants_re).unwrap();
        assert!(
            report.max_change < 1.0e-7,
            "sum-rule enforcement moved a converged Hessian by {:.3e}",
            report.max_change
        );
        assert!(report.residual < 1.0e-12, "residual after enforcement {:.3e}", report.residual);
        assert!(
            report.asymmetry < 1.0e-12,
            "a converged Hessian's row-sum block is symmetric, so nothing should be left: {:.3e}",
            report.asymmetry
        );
        let after =
            frequencies_from_force_constants(&system, &result, AcousticProjection::AtGamma)
                .unwrap();
        for (a, b) in before.iter().zip(&after) {
            assert!((a - b).abs() < 1.0e-3, "frequency moved {a} -> {b}");
        }
    }

    /// The row sums come out exactly zero whatever the input, and a
    /// perturbation whose row-sum block stays SYMMETRIC is repaired
    /// completely — matrix symmetric, rule satisfied.
    #[test]
    fn enforce_acoustic_sum_rule_zeroes_the_row_sums_of_a_symmetric_defect() {
        let (system, model, electronic, options) = reference();
        let mut result =
            force_constants_at_q(&system, &model, &electronic, &options, gamma()).unwrap();
        // Break the rule on a diagonal Cartesian channel (alpha = beta = 0),
        // symmetrically: the row-sum defect it creates is symmetric in its
        // Cartesian indices, which is the case the on-site correction repairs
        // exactly.
        result.force_constants_re[(0, 3)] += 1.0e-3;
        result.force_constants_re[(3, 0)] += 1.0e-3;
        let report = enforce_acoustic_sum_rule(&mut result.force_constants_re).unwrap();
        assert!(
            report.max_change > 1.0e-4,
            "the perturbation should have required a visible correction, got {:.3e}",
            report.max_change
        );
        assert!(report.residual < 1.0e-12, "residual {:.3e}", report.residual);
        assert!(report.asymmetry < 1.0e-12, "asymmetry {:.3e}", report.asymmetry);
        let c = &result.force_constants_re;
        for i in 0..c.rows() {
            for j in 0..c.cols() {
                assert!((c[(i, j)] - c[(j, i)]).abs() < 1.0e-12, "asymmetric at ({i},{j})");
            }
        }
    }

    /// A defect whose row-sum block is ANTISYMMETRIC in the Cartesian indices
    /// cannot be repaired by on-site blocks without breaking symmetry. The
    /// function still delivers exact row sums and REPORTS what it could not
    /// remove, instead of iterating towards a fixed point that does not exist.
    #[test]
    fn enforce_acoustic_sum_rule_reports_the_asymmetry_it_cannot_remove() {
        let (system, model, electronic, options) = reference();
        let mut result =
            force_constants_at_q(&system, &model, &electronic, &options, gamma()).unwrap();
        // Off-diagonal Cartesian channel, symmetric in the matrix but with a
        // row-sum defect only in (alpha, beta) = (0, 1), not in (1, 0).
        result.force_constants_re[(0, 4)] += 1.0e-3;
        result.force_constants_re[(4, 0)] += 1.0e-3;
        let report = enforce_acoustic_sum_rule(&mut result.force_constants_re).unwrap();
        assert!(report.residual < 1.0e-12, "residual {:.3e}", report.residual);
        assert!(
            (report.asymmetry - 1.0e-3).abs() < 1.0e-9,
            "the leftover asymmetry should BE the antisymmetric part of the row-sum defect \
             (1.0e-3 here), got {:.6e}",
            report.asymmetry
        );
        // The report is self-consistent with the matrix it returned.
        let c = &result.force_constants_re;
        let mut worst = 0.0_f64;
        for i in 0..c.rows() {
            for j in 0..c.cols() {
                worst = worst.max((c[(i, j)] - c[(j, i)]).abs());
            }
        }
        assert!((worst - report.asymmetry).abs() < 1.0e-15);
    }

    /// Past the inflection of the H-H curve the stretch curvature is
    /// negative: the Gamma projection reports exactly one imaginary mode and
    /// it is the bond stretch.
    #[test]
    fn stretched_h2_cell_reports_one_imaginary_mode_at_gamma() {
        let (system, model, electronic, options) = reference_with(h2_cell_with_bond(2.6));
        let result =
            force_constants_at_q(&system, &model, &electronic, &options, gamma()).unwrap();
        let internal =
            frequencies_from_force_constants(&system, &result, AcousticProjection::AtGamma)
                .unwrap();
        assert_eq!(internal.len(), 3);
        let negative: Vec<f64> = internal.iter().cloned().filter(|f| *f < 0.0).collect();
        assert_eq!(negative.len(), 1, "expected exactly one imaginary mode, got {internal:?}");
        // The direction of the negative mode is the stretch along x.
        let masses = crate::vibrations::atomic_masses(&system).unwrap();
        let hmw =
            crate::vibrations::mass_weighted_hessian(&result.force_constants_re, &masses).unwrap();
        let subspace = crate::vibrations::rigid_body_subspace(&system, &masses).unwrap();
        let modes =
            crate::vibrations::internal_modes_mass_weighted(&hmw, &masses, &subspace).unwrap();
        let d = &modes.cart_directions[0];
        let stretch = [-1.0, 0.0, 0.0, 1.0, 0.0, 0.0].map(|x: f64| x / 2.0_f64.sqrt());
        let overlap: f64 = d.iter().zip(stretch.iter()).map(|(a, b)| a * b).sum();
        assert!(overlap.abs() > 0.99, "imaginary mode is not the stretch: overlap {overlap}");
        // And the same molecule without a lattice reports the same single
        // imaginary internal mode through the molecular route.
        let molecule = PeriodicSystem::new(system.atoms.clone(), None);
        let (molecule, model, electronic, options) = reference_with(molecule);
        let hessian = crate::hessian::compute_hessian(&molecule, &model, &electronic, options)
            .unwrap()
            .hessian;
        let modes = crate::vibrations::internal_modes(&molecule, &hessian).unwrap();
        assert_eq!(modes.frequencies_cm.len(), 1);
        assert!(modes.frequencies_cm[0] < 0.0);
    }

    /// Every out-of-scope request names what is wrong instead of returning a
    /// number that is quietly about a different problem.
    #[test]
    fn out_of_scope_requests_are_refused_with_a_reason() {
        let (system, model, electronic, options) = reference();

        // A non-zero q on this (D4-free, AES-free, closed-shell, 3D) reference
        // now RUNS through the periodic CPHF, and the result says so.
        let q = KPoint {
            fractional: [0.5, 0.0, 0.0],
            weight: 1.0,
        };
        let result = force_constants_at_q(&system, &model, &electronic, &options, q)
            .expect("a non-zero q on a supported reference runs");
        assert_eq!(result.route, DfptRoute::PeriodicCphf);

        // ... but a reference carrying a term with no phased kernel is refused
        // BY NAME, never answered with a number missing that term.
        let mut with_d4 = options.clone();
        with_d4.include_d4 = true;
        let err = force_constants_at_q(&system, &model, &electronic, &with_d4, q)
            .expect_err("D4 has no phased kernel yet");
        assert!(format!("{err}").contains("D4"), "{err}");
        let mut with_aes = options.clone();
        with_aes.include_aes_frozen = true;
        let err = force_constants_at_q(&system, &model, &electronic, &with_aes, q)
            .expect_err("AES has no phased kernel yet");
        assert!(format!("{err}").contains("AES"), "{err}");

        // A molecule has no wavevector at all.
        let molecule = PeriodicSystem::new(system.atoms.clone(), None);
        let err = force_constants_at_q(&molecule, &model, &electronic, &options, gamma())
            .expect_err("a molecule must be refused");
        assert!(format!("{err}").contains("needs a lattice"), "{err}");

        // Nonsense response controls are caught before any work is done.
        for bad in [
            DfptOptions {
                cpscf_tol: 0.0,
                ..DfptOptions::default()
            },
            DfptOptions {
                cpscf_max_iter: 0,
                ..DfptOptions::default()
            },
            DfptOptions {
                cpscf_mixing: 0.0,
                ..DfptOptions::default()
            },
            DfptOptions {
                cpscf_mixing: 1.5,
                ..DfptOptions::default()
            },
        ] {
            assert!(force_constants_at_q_with(
                &system,
                &model,
                &electronic,
                &options,
                &bad,
                gamma()
            )
            .is_err());
        }
    }

    /// THE reduction that catches an indexing mistake in the supercell route.
    ///
    /// `C(0) = sum_L Phi(L)`, and folding a 2x1x1 supercell's Gamma Hessian at
    /// `q = 0` must reproduce the primitive cell's force constants — but on the
    /// k-mesh the supercell actually samples, which is `[2,1,1]`, NOT Gamma. A
    /// 2x1x1 supercell at Gamma folds in the primitive `k = 1/2` point; that is
    /// the whole supercell/k-mesh equivalence. Comparing against the primitive
    /// GAMMA Hessian instead differs by `1.9e-5` here, which is the physical
    /// gap between the two samplings and not an error in the fold.
    ///
    /// With the right reference this only passes if the replication order, the
    /// home-cell row choice and the phase all agree — any permutation of the
    /// supercell atoms that still "looks right" fails.
    #[test]
    fn the_supercell_route_reduces_to_the_primitive_hessian_at_gamma() {
        let (system, model, _electronic, options) = reference();
        let mut eo = options.electronic_options.clone().unwrap();
        eo.kpoint_grid = Some([2, 1, 1]);
        let meshed = crate::electronic::run_electronic_core(&system, &model, eo.clone()).unwrap();
        let primitive = crate::hessian::compute_hessian(
            &system,
            &model,
            &meshed,
            HessianOptions {
                electronic_options: Some(eo.clone()),
                ..options.clone()
            },
        )
        .unwrap()
        .hessian;
        // The supercell route runs its own Gamma SCC, so it takes the ORIGINAL
        // (mesh-free) electronic options; the mesh above belongs to the
        // primitive reference it is being compared with.
        let eo = options.electronic_options.clone().unwrap();
        let folded = force_constants_at_commensurate_q(
            &system,
            &model,
            &eo,
            &options,
            [2, 1, 1],
            gamma(),
        )
        .unwrap();
        let ndim = primitive.rows();
        let mut worst = 0.0_f64;
        let mut scale = 0.0_f64;
        for i in 0..ndim {
            for j in 0..ndim {
                scale = scale.max(primitive[(i, j)].abs());
                worst = worst.max((folded.force_constants_re[(i, j)] - primitive[(i, j)]).abs());
            }
        }
        let worst_im = folded
            .force_constants_im
            .as_slice()
            .iter()
            .fold(0.0_f64, |m, v| m.max(v.abs()));
        println!(
            "2x1x1 supercell folded at q=0 vs primitive Gamma: max diff {worst:.3e} \
             (scale {scale:.3e}), max |imag| {worst_im:.3e}"
        );
        assert!(scale > 1.0e-3, "the primitive Hessian is too small to test");
        assert!(
            worst < 1.0e-6,
            "the supercell fold does not reduce to the primitive Gamma Hessian: {worst:.3e}"
        );
        assert!(worst_im < 1.0e-12, "q = 0 must be real: {worst_im:.3e}");
    }

    /// A `q` the supercell cannot represent is refused, not silently answered
    /// for the nearest one it can.
    #[test]
    fn an_incommensurate_q_is_refused_by_the_supercell_route() {
        let (system, model, _electronic, options) = reference();
        let eo = options.electronic_options.clone().unwrap();
        let q = KPoint {
            fractional: [1.0 / 3.0, 0.0, 0.0],
            weight: 1.0,
        };
        let err = force_constants_at_commensurate_q(&system, &model, &eo, &options, [2, 1, 1], q)
            .expect_err("1/3 is not commensurate with a 2x1x1 supercell");
        assert!(format!("{err}").contains("not commensurate"), "{err}");

        // ... and one it CAN represent is accepted.
        let half = KPoint {
            fractional: [0.5, 0.0, 0.0],
            weight: 1.0,
        };
        assert!(
            force_constants_at_commensurate_q(&system, &model, &eo, &options, [2, 1, 1], half)
                .is_ok()
        );
    }

    /// `C(q)` is Hermitian, and `C(-q) = C(q)*` because the real-space force
    /// constants are real.
    #[test]
    fn the_supercell_force_constants_are_hermitian_and_conjugate_symmetric() {
        let (system, model, _electronic, options) = reference();
        let eo = options.electronic_options.clone().unwrap();
        let plus = KPoint {
            fractional: [0.5, 0.0, 0.0],
            weight: 1.0,
        };
        let minus = KPoint {
            fractional: [-0.5, 0.0, 0.0],
            weight: 1.0,
        };
        let a = force_constants_at_commensurate_q(&system, &model, &eo, &options, [2, 1, 1], plus)
            .unwrap();
        let b = force_constants_at_commensurate_q(&system, &model, &eo, &options, [2, 1, 1], minus)
            .unwrap();
        let ndim = a.force_constants_re.rows();
        let mut herm = 0.0_f64;
        let mut conj = 0.0_f64;
        for i in 0..ndim {
            for j in 0..ndim {
                // Hermitian: C_ij = conj(C_ji).
                herm = herm
                    .max((a.force_constants_re[(i, j)] - a.force_constants_re[(j, i)]).abs())
                    .max((a.force_constants_im[(i, j)] + a.force_constants_im[(j, i)]).abs());
                // C(-q) = conj(C(q)).
                conj = conj
                    .max((a.force_constants_re[(i, j)] - b.force_constants_re[(i, j)]).abs())
                    .max((a.force_constants_im[(i, j)] + b.force_constants_im[(i, j)]).abs());
            }
        }
        println!("C(q) hermiticity {herm:.3e}, C(-q) = C(q)* {conj:.3e}");
        assert!(herm < 1.0e-10, "C(q) must be Hermitian: {herm:.3e}");
        assert!(conj < 1.0e-10, "C(-q) must be C(q)*: {conj:.3e}");
    }

    /// End to end at the ZONE BOUNDARY: force constants -> mass weighting ->
    /// frequencies.
    ///
    /// `q = 1/2` is the one non-zero commensurate point where `C(q)` is REAL,
    /// because `-q` and `q` differ by a reciprocal lattice vector there, so
    /// `C(q) = C(-q) = C(q)*`. That makes it the only `q != 0` this module can
    /// take all the way to wavenumbers today, and it exercises the whole chain
    /// without needing the Hermitian eigensolver the general case wants.
    ///
    /// It also pins the FLAT-DISPERSION limit, which is what this cell is.
    /// H2 sits in 12 bohr of vacuum, so `Phi(L) ~ 0` for `L != 0` and therefore
    /// `C(q) = Phi(0)` at every `q`: the zone-boundary frequencies must match
    /// the Gamma ones. (An earlier version of this test asserted the opposite —
    /// that no mode survives at zero away from Gamma — on the reasoning that
    /// the two cells move out of phase. That is true when the cells are
    /// COUPLED; here they are not, and the measurement said so.)
    ///
    /// The residual difference is then a physical quantity in its own right:
    /// the intercell coupling left at 12 bohr, which comes out at ~0.07 cm^-1
    /// against a 4004 cm^-1 stretch.
    #[test]
    fn zone_boundary_frequencies_are_real_and_carry_no_acoustic_modes() {
        let (system, model, _electronic, options) = reference();
        let eo = options.electronic_options.clone().unwrap();
        let q = KPoint {
            fractional: [0.5, 0.0, 0.0],
            weight: 1.0,
        };
        let fc =
            force_constants_at_commensurate_q(&system, &model, &eo, &options, [2, 1, 1], q).unwrap();
        let worst_im = fc
            .force_constants_im
            .as_slice()
            .iter()
            .fold(0.0_f64, |m, v| m.max(v.abs()));
        assert!(
            worst_im < 1.0e-12,
            "C(q) at the zone boundary must be real: {worst_im:.3e}"
        );
        let (re, im) = dynamical_matrix_from_force_constants(&system, &fc).unwrap();
        let freqs = frequencies_from_dynamical_matrix(&re, &im).unwrap();
        println!("H2 cell zone-boundary (q = 1/2) frequencies (cm^-1): {freqs:?}");
        assert_eq!(freqs.len(), 3 * system.atoms.len());
        assert!(freqs.iter().all(|f| f.is_finite()));
        // Flat dispersion: compare against Gamma, mode by mode after sorting.
        let gamma_freqs =
            frequencies_dfpt(&system, &model, &_electronic, &options, gamma()).unwrap();
        let mut a = freqs.clone();
        let mut b = gamma_freqs.clone();
        a.sort_by(|x, y| x.partial_cmp(y).unwrap());
        b.sort_by(|x, y| x.partial_cmp(y).unwrap());
        let worst = a
            .iter()
            .zip(b.iter())
            .fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()));
        println!(
            "zone boundary vs Gamma, largest shift {worst:.3e} cm^-1 - the intercell coupling \
             left at 12 bohr"
        );
        assert!(
            worst < 1.0,
            "an isolated molecule in a large cell must have FLAT dispersion; the zone boundary \
             moved by {worst:.3e} cm^-1"
        );
        assert!(
            worst > 1.0e-4,
            "the shift is below the numerical floor, so this test would pass on a C(q) that \
             ignored the phase entirely: {worst:.3e}"
        );
    }

    /// A `q` component along a NON-periodic axis is refused rather than
    /// wrapped to zero: a slab has no lattice translation along its normal to
    /// carry `e^(iq.L)`, so such a `q` does not name a perturbation of the
    /// system at all.
    #[test]
    fn a_q_along_a_non_periodic_axis_is_refused() {
        let params = Gfn2Parameters::from_file(param_path()).unwrap();
        let mut model = Gfn2PbcModel::new(params);
        model.pbc_electrostatics.charged_cell =
            crate::model::ChargedCellTreatment::UniformNeutralizingBackground;
        let slab = Lattice::new(
            Mat3::from_columns(
                Vec3::new(12.0, 0.0, 0.0),
                Vec3::new(0.0, 12.0, 0.0),
                Vec3::new(0.0, 0.0, 12.0),
            ),
            [true, true, false],
        )
        .unwrap();
        let system = PeriodicSystem::new(h2_cell().atoms.clone(), Some(slab));
        let mut eo = ElectronicOptions::default();
        eo.enable_d4 = false;
        eo.enable_d4_atm = false;
        eo.enable_aes_scf = false;
        let electronic = run_electronic_core(&system, &model, eo.clone()).unwrap();
        let options = HessianOptions {
            electronic_options: Some(eo),
            ..HessianOptions::default()
        };
        let q = KPoint {
            fractional: [0.0, 0.0, 0.25],
            weight: 1.0,
        };
        let err = force_constants_at_q(&system, &model, &electronic, &options, q)
            .expect_err("q along the non-periodic axis must be refused");
        assert!(format!("{err}").contains("NOT periodic"), "{err}");
    }
}

// ---------------------------------------------------------------------------
// The supercell route: exact at COMMENSURATE q, and the oracle for DFPT
// ---------------------------------------------------------------------------

/// Force constants at a `q` that a supercell can represent, by Fourier
/// transforming that supercell's Gamma force constants.
///
/// This is NOT DFPT and does not claim to be: it costs a supercell, which is
/// the cost DFPT exists to avoid. What it is, is exact, available now, and the
/// reference any `q != 0` DFPT has to reproduce — the same role it plays in
/// `am1-rs`'s test suite, where the commensurate-`q` supercell comparison is
/// the decisive acceptance.
///
/// # What "commensurate" means here
///
/// `q` must satisfy `q_i * multiple_i ∈ Z` for every axis. That is exactly the
/// condition for `e^{iq.L}` to be single-valued on the supercell's periodic
/// images: a `q` the supercell cannot represent would silently get the answer
/// for the nearest one it can, so it is refused instead.
///
/// # The transform
///
/// Writing the supercell atom `(L, b)` for primitive atom `b` in cell `L`, the
/// supercell's Gamma Hessian block `H[(0,a), (L,b)]` IS the real-space force
/// constant `Phi_ab(L)`, so
///
/// ```text
/// C(q)_{a alpha, b beta} = sum_L Phi_ab(L) e^{iq.L}
/// ```
///
/// At `q = 0` this collapses to `sum_L Phi(L)`, which is the PRIMITIVE cell's
/// Gamma force constant — a reduction the tests pin, because it is the one
/// identity that catches an indexing mistake in the replication order.
///
/// # Which primitive mesh this corresponds to
///
/// An `n1 x n2 x n3` supercell at Gamma samples the primitive points
/// `{0, 1/n, 2/n, ...}` on each axis, so a primitive-cell DFPT result that is
/// to match it must be built on THAT mesh. Since v0.6.1 the crate's default
/// (unshifted) mesh IS that set for every `n`, so nothing special is needed.
///
/// Until v0.6.1 the default was `i/n - 1/2`, which is that set for even `n`
/// but not for odd `n` (`n = 3` gave `{1/2, +-1/6}`, the fold of the
/// supercell's zone-boundary point rather than of its Gamma point), and the
/// advice here was to pass `ElectronicOptions::kpoint_shifted = true` for odd
/// `n`. That still works - for odd `n` the shifted mesh coincides with the
/// Gamma-centred one - but it is no longer needed.
///
/// Note that closure of the mesh under `k -> k + 1/n` is NOT the criterion -
/// every equispaced mesh is closed under its own spacing - the criterion is
/// that every mesh coordinate be a multiple of `1/n`. The `dfpt::q_tests`
/// Gamma-fold probe states this premise as a test.
pub fn force_constants_at_commensurate_q(
    system: &PeriodicSystem,
    model: &crate::model::Gfn2PbcModel,
    electronic_options: &crate::electronic::ElectronicOptions,
    hessian_options: &HessianOptions,
    multiple: [usize; 3],
    q: KPoint,
) -> Result<DfptResult> {
    let lattice = system.lattice.as_ref().ok_or_else(|| {
        Gfn2Error::InvalidInput(
            "the supercell route needs a lattice: a molecule has no wavevector".to_string(),
        )
    })?;
    check_q_against_periodicity(lattice, q)?;
    if multiple.contains(&0) {
        return Err(Gfn2Error::InvalidInput(
            "supercell multiples must be at least 1".to_string(),
        ));
    }
    for (axis, (&m, &periodic)) in multiple.iter().zip(lattice.periodic.iter()).enumerate() {
        if !periodic && m != 1 {
            return Err(Gfn2Error::InvalidInput(format!(
                "supercell multiple {m} along axis {axis}, which is NOT periodic: there is no \
                 lattice vector to repeat"
            )));
        }
        let folded = q.fractional[axis] * m as f64;
        if (folded - folded.round()).abs() > Q_ZERO_TOL {
            return Err(Gfn2Error::InvalidInput(format!(
                "q = {:?} is not commensurate with the {multiple:?} supercell: q[{axis}] * \
                 {m} = {folded} is not an integer, so e^(iq.L) is not single-valued on the \
                 supercell's images and this route cannot represent it",
                q.fractional
            )));
        }
    }

    let nat = system.atoms.len();
    let cells: Vec<[usize; 3]> = (0..multiple[0])
        .flat_map(|l1| {
            (0..multiple[1]).flat_map(move |l2| (0..multiple[2]).map(move |l3| [l1, l2, l3]))
        })
        .collect();
    let ncell = cells.len();

    // The supercell, ordered so that atom `(L, b)` is index `cell_index * nat + b`
    // and the HOME cell (L = 0) comes first.
    let mut atoms = Vec::with_capacity(ncell * nat);
    for cell in &cells {
        let shift = lattice.cell.col[0] * cell[0] as f64
            + lattice.cell.col[1] * cell[1] as f64
            + lattice.cell.col[2] * cell[2] as f64;
        for atom in &system.atoms {
            atoms.push(crate::system::Atom {
                z: atom.z,
                position: atom.position + shift,
            });
        }
    }
    let super_lattice = crate::lattice::Lattice::new(
        crate::math::Mat3::from_columns(
            lattice.cell.col[0] * multiple[0] as f64,
            lattice.cell.col[1] * multiple[1] as f64,
            lattice.cell.col[2] * multiple[2] as f64,
        ),
        lattice.periodic,
    )?;
    let supercell = PeriodicSystem::new(atoms, Some(super_lattice));

    // The supercell carries `ncell` times the electrons, so an explicit charge
    // or unpaired-electron count has to scale with it or the reference is a
    // different system.
    let mut super_options = electronic_options.clone();
    super_options.charge = electronic_options.charge * ncell as f64;
    super_options.unpaired_electrons = electronic_options
        .unpaired_electrons
        .map(|u| u * ncell);
    // Gamma on the supercell is what samples the primitive mesh this route can
    // represent; a mesh on top of it would double-count.
    super_options.kpoint_grid = Some([1, 1, 1]);

    let super_electronic = crate::electronic::run_electronic_core(
        &supercell,
        model,
        super_options.clone(),
    )?;
    let mut hopts = hessian_options.clone();
    hopts.electronic_options = Some(super_options);
    hopts.mode = HessianMode::Analytic;
    let big = compute_hessian(&supercell, model, &super_electronic, hopts)?.hessian;

    let ndim = 3 * nat;
    let mut re = Matrix::zeros(ndim, ndim);
    let mut im = Matrix::zeros(ndim, ndim);
    for (cell_index, cell) in cells.iter().enumerate() {
        let phase = 2.0
            * std::f64::consts::PI
            * (q.fractional[0] * cell[0] as f64
                + q.fractional[1] * cell[1] as f64
                + q.fractional[2] * cell[2] as f64);
        let (cp, sp) = (phase.cos(), phase.sin());
        for a in 0..nat {
            for b in 0..nat {
                for alpha in 0..3 {
                    for beta in 0..3 {
                        // Row from the HOME cell, column from cell `L`.
                        let value = big[(3 * a + alpha, 3 * (cell_index * nat + b) + beta)];
                        re[(3 * a + alpha, 3 * b + beta)] += value * cp;
                        im[(3 * a + alpha, 3 * b + beta)] += value * sp;
                    }
                }
            }
        }
    }
    Ok(DfptResult {
        force_constants_re: re,
        force_constants_im: im,
        q,
        long_range_included: true,
        route: DfptRoute::Supercell,
        frontier_gap: None,
        hermiticity_residual: 0.0,
        response_residual: 0.0,
    })
}
