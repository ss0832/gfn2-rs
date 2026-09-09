// SPDX-License-Identifier: GPL-3.0-or-later
//! **EXPERIMENTAL** spin-polarized (GFN2-spin) Gamma Cartesian CPHF response.
//!
//! Two coupled spin channels with per-channel orbital rotations
//! `U^sigma_{ai}`: the response operator carries the CHARGE kernel (gamma +
//! third-order + D4, coupling `dq = dq_alpha + dq_beta` into both channels
//! with the production `-1/2 (v_mu + v_nu) S` Fock fold) and the SPIN kernel
//! (the same-atom W_{ll'} magnetization coupling `dm = dm_alpha - dm_beta`
//! with the `+1/2 (V_mu + V_nu) S` fold entering the alpha Fock with `+` and
//! the beta Fock with `-`, exactly as `apply_spin_polarization_fock`). The
//! geometric right-hand side reuses the COMMON AO derivative matrices
//! (H0/CN/scalar shifts, and the AES blocks when wired) and adds the
//! spin-potential overlap-derivative fold `+/- 1/2 (V_mu + V_nu) dS`.
//!
//! The first consumer is the DIRECT open-shell TD-GFN2 gradient (per-channel
//! band-energy derivatives + the transition-charge response of the TDA
//! coupling); the same solve is the foundation for a future analytic
//! open-shell Hessian.

use crate::basis::BasisSet;
use crate::error::{Gfn2Error, Result};
use crate::linalg::{matrix_vector_product, Matrix};
use crate::params::Gfn2Parameters;
use crate::spin::SpinPolarizationParameters;
use crate::system::PeriodicSystem;

use super::rhs_gamma::gamma_cartesian_ao_derivative_matrices;
use super::solver::{
    add_occupied_metric_density_response, add_occupied_metric_energy_weighted_response,
    cphf_rhs_vector, solve_cphf_preconditioned, solve_dense_linear_system,
};
use super::{
    AoDerivativeMatrices, AoDerivativeOptions, CphfAesResponseOptions, CphfDerivativePotential,
    CphfOptions, CphfSolution, CphfSpace, OccupationScale,
};

/// Whether either channel carries a genuinely FRACTIONAL occupation, i.e.
/// whether this reference needs the Mermin solver rather than the
/// occupied-virtual amplitude one.
///
/// The `1e-6` tolerance is the one the callers' old hard guards used, so the
/// set of references that used to be REJECTED is exactly the set that now
/// routes to [`spin_gamma_finite_temperature_for_perturbations`] - no reference
/// changes which answer it gets, only whether it gets one at all.
pub(crate) fn spin_occupations_are_fractional(alpha: &[f64], beta: &[f64]) -> bool {
    alpha
        .iter()
        .chain(beta.iter())
        .any(|&f| (f - f.round()).abs() > 1.0e-6)
}

/// Channel occupations ready for the spin CPHF: integers SNAPPED, smears kept.
///
/// Snapping a gapped reference - integer to far below the `1e-6` tolerance -
/// keeps its answer bit-for-bit what it was before the Mermin path existed. A
/// genuinely smeared reference is passed through UNROUNDED, because the
/// fractional value is exactly the information the Mermin response needs;
/// rounding it away is what the old hard guard did instead of solving.
///
/// Either way an occupation outside `[0, 1]` is a broken reference rather than
/// a smear, and is rejected. Both channels are decided together: the solver
/// picks one route for the pair, so the two must not be prepared differently.
pub(crate) fn prepared_channel_occupations(
    alpha: &[f64],
    beta: &[f64],
) -> Result<(Vec<f64>, Vec<f64>)> {
    const BOUND_TOL: f64 = 1.0e-8;
    for &f in alpha.iter().chain(beta.iter()) {
        if !(-BOUND_TOL..=1.0 + BOUND_TOL).contains(&f) {
            return Err(Gfn2Error::InvalidInput(format!(
                "spin CPHF: channel occupation {f} is outside [0, 1]; that is a broken \
                 reference, not a Fermi smear"
            )));
        }
    }
    if spin_occupations_are_fractional(alpha, beta) {
        return Ok((alpha.to_vec(), beta.to_vec()));
    }
    let snap = |occ: &[f64]| occ.iter().map(|&f| f.round()).collect();
    Ok((snap(alpha), snap(beta)))
}

/// Resolve the electronic temperature a fractional reference needs, or say why
/// it cannot be resolved.
fn finite_temperature_or_error(electronic_temperature: Option<f64>) -> Result<f64> {
    electronic_temperature
        .filter(|t| *t > 0.0)
        .ok_or_else(|| {
            Gfn2Error::InvalidInput(
                "spin CPHF: the reference has fractional (Fermi-smeared) channel occupations, \
                 which need the Mermin response and therefore a positive electronic temperature; \
                 none was supplied"
                    .to_string(),
            )
        })
}

/// Occupied-virtual pair space that tolerates an EMPTY channel (a one-electron
/// beta channel has no pairs; `CphfSpace::from_occupations` may reject that).
fn space_allow_empty(occupations: &[f64]) -> CphfSpace {
    let occupied: Vec<usize> = (0..occupations.len())
        .filter(|&p| occupations[p] > 1.0e-8)
        .collect();
    let virtuals: Vec<usize> = (0..occupations.len())
        .filter(|&p| occupations[p] <= 1.0e-8)
        .collect();
    let mut pairs = Vec::with_capacity(occupied.len() * virtuals.len());
    for &i in &occupied {
        for &a in &virtuals {
            pairs.push((i, a));
        }
    }
    CphfSpace {
        occupied,
        virtuals,
        pairs,
    }
}

/// Ground AO density of one channel, `P = C f C^T`.
fn channel_ground_density(mos: &Matrix, occupations: &[f64]) -> Matrix {
    let n = mos.rows();
    let mut out = Matrix::zeros(n, n);
    for (p, &f) in occupations.iter().enumerate() {
        if f.abs() <= 1.0e-14 {
            continue;
        }
        for mu in 0..n {
            let c = f * mos[(mu, p)];
            if c == 0.0 {
                continue;
            }
            for nu in 0..n {
                out[(mu, nu)] += c * mos[(nu, p)];
            }
        }
    }
    out
}

/// One spin channel's converged reference data.
///
/// `pub` (rather than `pub(crate)`) because it is an argument of the public
/// [`solve_spin_gamma_parameter_cphf_relaxed_response`].
#[derive(Clone, Copy)]
pub struct SpinChannelRef<'a> {
    pub mos: &'a Matrix,
    pub orbital_energies: &'a [f64],
    pub occupations: &'a [f64],
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct SpinCphfLabel {
    pub(crate) alpha: bool,
    pub(crate) occupied: usize,
    pub(crate) virtual_orbital: usize,
}

pub(crate) struct SpinGammaCphfResult {
    pub(crate) labels: Vec<SpinCphfLabel>,
    /// Per-coordinate solutions in label space.
    pub(crate) solutions: Vec<CphfSolution>,
    /// Common (spin-independent) AO derivative matrices per coordinate.
    pub(crate) derivative_matrices: Vec<AoDerivativeMatrices>,
    /// FULL shell-charge responses `dq = d(P S) contraction` (orbital +
    /// metric + explicit `P dS`), per coordinate.
    pub(crate) charge_responses: Vec<Vec<f64>>,
    /// FULL shell-magnetization responses (alpha - beta), per coordinate.
    pub(crate) spin_responses: Vec<Vec<f64>>,
    /// TOTAL AO density responses (orbital + metric, both channels summed),
    /// per coordinate 窶・the explicit-density input of the AES multipole
    /// response reconstruction.
    pub(crate) total_density_responses: Vec<Matrix>,
    /// SPIN AO density responses (orbital + metric, alpha MINUS beta), per
    /// coordinate 窶・the spin-fold x response-density cross term of the
    /// spin-polarized Hessian contracts these against `1/2 (V+V) dS^y`.
    pub(crate) spin_density_responses: Vec<Matrix>,
    /// TOTAL energy-weighted density responses (both channels summed), per
    /// coordinate, built from the FULL per-channel perturbed Fock (common
    /// `h^x` + reference spin fold + charge/spin/AES response Fock folds) 窶・    /// ready for the production `Tr(dP h^y) - Tr(dW S^y)` relaxed-Hessian
    /// assembly.
    pub(crate) total_energy_weighted_responses: Vec<Matrix>,
    /// Ground TOTAL density (for the AES moment-derivative chain).
    pub(crate) ground_total_density: Matrix,
    pub(crate) converged: bool,
    pub(crate) max_residual_norm: f64,
}

/// Dense same-atom W kernel over shells (the spin analogue of the SCC shell
/// kernel): `K_W[a][b] = W_{l_a l_b}` for shells on the same atom, else 0.
pub(crate) fn spin_shell_kernel(
    basis: &BasisSet,
    params: &SpinPolarizationParameters,
) -> Result<Matrix> {
    let nshell = basis.shells.len();
    let mut out = Matrix::zeros(nshell, nshell);
    for a in 0..nshell {
        let sa = &basis.shells[a];
        for b in 0..nshell {
            let sb = &basis.shells[b];
            if sa.atom_index != sb.atom_index {
                continue;
            }
            out[(a, b)] = params.get_pair(sa.z, sa.angular, sb.angular)?;
        }
    }
    Ok(out)
}

/// Per-label transition shell charges `q^{ia}_sh = sum_{mu in sh} C_mu,i
/// (S C)_mu,a + (i <-> a)` for one channel (occupation difference 1).
fn channel_transition_shell_charges(
    basis: &BasisSet,
    mos: &Matrix,
    overlap: &Matrix,
    space: &CphfSpace,
) -> Result<Vec<Vec<f64>>> {
    let n = basis.len();
    if mos.rows() != n || overlap.rows() != n || overlap.cols() != n {
        return Err(Gfn2Error::InvalidInput(
            "spin CPHF transition charges: dimension mismatch".to_string(),
        ));
    }
    let sc = overlap.matmul(mos)?;
    let nshell = basis.shells.len();
    let mut out = Vec::with_capacity(space.len());
    for &(i, a) in &space.pairs {
        let mut q = vec![0.0_f64; nshell];
        for mu in 0..n {
            let shell = basis.aos[mu].shell_index;
            q[shell] += mos[(mu, i)] * sc[(mu, a)] + mos[(mu, a)] * sc[(mu, i)];
        }
        out.push(q);
    }
    Ok(out)
}

/// `+1/2 (V_mu + V_nu) * M_{mu,nu}` fold of a shell potential over an AO
/// matrix (the spin-polarization Fock convention; the CHARGE fold is the
/// NEGATIVE of this).
fn plus_half_potential_fold(basis: &BasisSet, matrix: &Matrix, potential: &[f64]) -> Matrix {
    let n = basis.len();
    let mut out = Matrix::zeros(n, n);
    for mu in 0..n {
        let v_mu = potential[basis.aos[mu].shell_index];
        for nu in 0..n {
            let v_nu = potential[basis.aos[nu].shell_index];
            out[(mu, nu)] = 0.5 * (v_mu + v_nu) * matrix[(mu, nu)];
        }
    }
    out
}

/// Mulliken shell populations of an AO matrix pair: `sum_{mu in sh, nu}
/// A_{mu,nu} B_{mu,nu}` (the `P . S` contraction pattern).
fn shell_contraction(basis: &BasisSet, a: &Matrix, b: &Matrix) -> Vec<f64> {
    let n = basis.len();
    let mut out = vec![0.0_f64; basis.shells.len()];
    for mu in 0..n {
        let shell = basis.aos[mu].shell_index;
        let mut acc = 0.0;
        for nu in 0..n {
            acc += a[(mu, nu)] * b[(mu, nu)];
        }
        out[shell] += acc;
    }
    out
}

/// Density response of one channel from its label amplitudes (occupation
/// difference 1): `dP = sum_(ia) u_(ia) (C_i C_a^T + C_a C_i^T)`.
fn channel_orbital_density_response(
    mos: &Matrix,
    space: &CphfSpace,
    amplitudes: &[f64],
) -> Result<Matrix> {
    let n = mos.rows();
    let mut out = Matrix::zeros(n, n);
    for (idx, &(i, a)) in space.pairs.iter().enumerate() {
        let u = amplitudes[idx];
        if u == 0.0 {
            continue;
        }
        for mu in 0..n {
            let ci = mos[(mu, i)];
            let ca = mos[(mu, a)];
            for nu in 0..n {
                out[(mu, nu)] += u * (ci * mos[(nu, a)] + ca * mos[(nu, i)]);
            }
        }
    }
    Ok(out)
}

/// Solve the spin-polarized Gamma Cartesian CPHF for every coordinate and
/// assemble the FULL charge/magnetization responses. `shell_scc_kernel` must
/// already include the third-order (and D4) response kernels; the reference
/// spin potentials `V = W m` supply the geometric spin fold.
#[allow(clippy::too_many_arguments)]
pub(crate) fn solve_spin_gamma_cartesian_cphf(
    system: &PeriodicSystem,
    params: &Gfn2Parameters,
    basis: &BasisSet,
    shell_scc_kernel: &Matrix,
    spin_kernel: &Matrix,
    alpha: SpinChannelRef<'_>,
    beta: SpinChannelRef<'_>,
    reference_spin_potentials: &[f64],
    reference_overlap: &Matrix,
    coordination_numbers: &[f64],
    ao_options: AoDerivativeOptions,
    cphf_options: CphfOptions,
    derivative_potential: CphfDerivativePotential<'_>,
    electronic_temperature: Option<f64>,
) -> Result<SpinGammaCphfResult> {
    let _profile = crate::profile::scope("cphf.spin_gamma.total");
    if system.lattice.is_some() {
        return Err(Gfn2Error::InvalidInput(
            "spin-polarized Cartesian CPHF is molecular-only for now".to_string(),
        ));
    }
    let ndim = 3 * system.atoms.len();
    derivative_potential.validate(system, basis)?;
    // Common (spin-independent) geometric derivative matrices.
    let derivative_matrices = gamma_cartesian_ao_derivative_matrices(
        system,
        params,
        basis,
        coordination_numbers,
        ao_options,
        derivative_potential,
    )?;
    if derivative_matrices.len() != ndim {
        return Err(Gfn2Error::InvalidInput(
            "spin CPHF derivative matrix coordinate count mismatch".to_string(),
        ));
    }
    // ONE dispatch point, here where the occupations are in hand: a caller
    // cannot accidentally drive a Fermi-smeared reference through the
    // amplitude solver, which would silently drop the diagonal occupation
    // response instead of failing.
    if spin_occupations_are_fractional(alpha.occupations, beta.occupations) {
        return spin_gamma_finite_temperature_for_perturbations(
            system,
            params,
            basis,
            shell_scc_kernel,
            spin_kernel,
            alpha,
            beta,
            reference_spin_potentials,
            reference_overlap,
            ao_options,
            cphf_options,
            derivative_potential.aes_response,
            &derivative_matrices,
            true,
            finite_temperature_or_error(electronic_temperature)?,
        );
    }
    spin_gamma_cphf_for_perturbations(
        system,
        params,
        basis,
        shell_scc_kernel,
        spin_kernel,
        alpha,
        beta,
        reference_spin_potentials,
        reference_overlap,
        ao_options,
        cphf_options,
        derivative_potential.aes_response,
        &derivative_matrices,
        true,
    )
}

/// PARAMETER-direction spin-polarized Gamma response, in the RELAXED form.
///
/// The open-shell counterpart of
/// [`crate::cphf::solve_gamma_parameter_cphf_relaxed_response`], and the reason
/// it has to exist: driving the CLOSED-shell parameter solver with an
/// open-shell reference silently mis-assembles the problem 窶・a singly occupied
/// orbital is counted as occupied, so the beta-channel doubly-to-singly
/// rotations are dropped entirely (measured: up to 25% relative error on CH).
///
/// Shares its whole body with [`solve_spin_gamma_cartesian_cphf`]: the CPHF
/// operator, the two-channel coupling, the metric feedback and the response
/// assembly are properties of the converged reference, not of what perturbs it.
/// Only the perturbation source differs 窶・here the caller supplies, per
/// direction, the pair
///
/// * `dH`: the explicit Fock derivative COMMON to both spin channels (the
///   channel-resolved reference spin fold `sigma * 1/2 (V+V) dS` is added
///   internally, exactly as on the Cartesian path), and
/// * `dS`: the overlap derivative, non-zero only for a basis-moving
///   perturbation (of the NN-xTB heads, only `shell.exp`).
///
/// RELAXED means the same four things the closed-shell relaxed entry point
/// supplies, which a `dS != 0` perturbation makes mandatory: the metric density
/// feeds the charge AND magnetization kernels in the RIGHT-HAND SIDE, the
/// returned `dP` carries its occupied-metric part, and the returned `dW`
/// carries both its occupied-metric part and the response-Fock half.
///
/// Returns `(total dP, total dW)` 窶・both channels SUMMED, which is what every
/// NN family block contracts against (they all couple to spin-summed
/// quantities).
///
/// LIMITATION, identical to the closed-shell case: the AES metric multipoles
/// built here are the `P^m . m` half only. A basis-moving perturbation's
/// explicit `P . dm/d theta` half is not derivable from `(dH, dS)` and must be
/// folded into the supplied `dH` by the caller.
#[allow(clippy::too_many_arguments)]
pub fn solve_spin_gamma_parameter_cphf_relaxed_response(
    system: &PeriodicSystem,
    params: &Gfn2Parameters,
    basis: &BasisSet,
    shell_scc_kernel: &Matrix,
    spin_kernel: &Matrix,
    alpha: SpinChannelRef<'_>,
    beta: SpinChannelRef<'_>,
    reference_spin_potentials: &[f64],
    reference_overlap: &Matrix,
    ao_options: AoDerivativeOptions,
    cphf_options: CphfOptions,
    aes_response: Option<CphfAesResponseOptions>,
    perturbations: &[(Matrix, Matrix)],
    electronic_temperature: Option<f64>,
) -> Result<(Vec<Matrix>, Vec<Matrix>)> {
    let _profile = crate::profile::scope("cphf.spin_gamma_parameter.total");
    if system.lattice.is_some() {
        return Err(Gfn2Error::InvalidInput(
            "spin-polarized parameter CPHF is molecular-only for now".to_string(),
        ));
    }
    let n = basis.len();
    for (h_deriv, s_deriv) in perturbations {
        if h_deriv.rows() != n || h_deriv.cols() != n || s_deriv.rows() != n || s_deriv.cols() != n
        {
            return Err(Gfn2Error::InvalidInput(
                "spin parameter CPHF perturbation must be square in the AO dimension".to_string(),
            ));
        }
    }
    let directions: Vec<AoDerivativeMatrices> = perturbations
        .iter()
        .map(|(h_deriv, s_deriv)| AoDerivativeMatrices {
            h0_deriv: h_deriv.clone(),
            overlap_deriv: s_deriv.clone(),
        })
        .collect();
    let result = if spin_occupations_are_fractional(alpha.occupations, beta.occupations) {
        spin_gamma_finite_temperature_for_perturbations(
            system,
            params,
            basis,
            shell_scc_kernel,
            spin_kernel,
            alpha,
            beta,
            reference_spin_potentials,
            reference_overlap,
            ao_options,
            cphf_options,
            aes_response,
            &directions,
            false,
            finite_temperature_or_error(electronic_temperature)?,
        )?
    } else {
        spin_gamma_cphf_for_perturbations(
            system,
            params,
            basis,
            shell_scc_kernel,
            spin_kernel,
            alpha,
            beta,
            reference_spin_potentials,
            reference_overlap,
            ao_options,
            cphf_options,
            aes_response,
            &directions,
            false,
        )?
    };
    if !result.converged {
        return Err(Gfn2Error::InvalidInput(format!(
            "spin parameter-direction CPHF did not converge; max residual {:.3e}",
            result.max_residual_norm
        )));
    }
    Ok((
        result.total_density_responses,
        result.total_energy_weighted_responses,
    ))
}

/// The direction-agnostic core shared by the Cartesian and parameter spin CPHF
/// entry points.
///
/// `perturbations` supplies, per direction, the common explicit Fock derivative
/// and the overlap derivative. `geometric_aes_moment_derivatives` says whether
/// those directions are CARTESIAN, in which case the AES metric multipoles also
/// carry the ground-density moment derivative `P . dm/dx` of the perturbed
/// coordinate; a parameter direction has no such coordinate and its own
/// `P . dm/d theta` term (only a basis-moving head has one) rides in `h0_deriv`.
#[allow(clippy::too_many_arguments)]
fn spin_gamma_cphf_for_perturbations(
    system: &PeriodicSystem,
    params: &Gfn2Parameters,
    basis: &BasisSet,
    shell_scc_kernel: &Matrix,
    spin_kernel: &Matrix,
    alpha: SpinChannelRef<'_>,
    beta: SpinChannelRef<'_>,
    reference_spin_potentials: &[f64],
    reference_overlap: &Matrix,
    ao_options: AoDerivativeOptions,
    cphf_options: CphfOptions,
    aes_response: Option<CphfAesResponseOptions>,
    derivative_matrices: &[AoDerivativeMatrices],
    geometric_aes_moment_derivatives: bool,
) -> Result<SpinGammaCphfResult> {
    let ndim = derivative_matrices.len();
    let nshell = basis.shells.len();
    let alpha_space = space_allow_empty(alpha.occupations);
    let beta_space = space_allow_empty(beta.occupations);
    let alpha_transitions =
        channel_transition_shell_charges(basis, alpha.mos, reference_overlap, &alpha_space)?;
    let beta_transitions =
        channel_transition_shell_charges(basis, beta.mos, reference_overlap, &beta_space)?;
    let mut labels = Vec::with_capacity(alpha_space.len() + beta_space.len());
    let mut gaps = Vec::with_capacity(alpha_space.len() + beta_space.len());
    for &(i, a) in &alpha_space.pairs {
        labels.push(SpinCphfLabel {
            alpha: true,
            occupied: i,
            virtual_orbital: a,
        });
        gaps.push(alpha.orbital_energies[a] - alpha.orbital_energies[i]);
    }
    for &(i, a) in &beta_space.pairs {
        labels.push(SpinCphfLabel {
            alpha: false,
            occupied: i,
            virtual_orbital: a,
        });
        gaps.push(beta.orbital_energies[a] - beta.orbital_energies[i]);
    }
    if labels.is_empty() {
        return Err(Gfn2Error::InvalidInput(
            "spin-polarized CPHF has no occupied-virtual pairs".to_string(),
        ));
    }
    let n_alpha_labels = alpha_space.len();

    // Ground densities per channel for the explicit P dS Mulliken chains.
    let zero_ground = Matrix::zeros(basis.len(), basis.len());
    let p_alpha = channel_ground_density(alpha.mos, alpha.occupations);
    let p_beta = channel_ground_density(beta.mos, beta.occupations);
    let mut ground_total = p_alpha.clone();
    for (dst, src) in ground_total
        .as_mut_slice()
        .iter_mut()
        .zip(p_beta.as_slice())
    {
        *dst += *src;
    }
    // AES response context (charge-channel multipole response; the AES Fock
    // is spin-independent and enters BOTH channel Focks identically).
    let aes = if let Some(opts) = aes_response {
        let pairs = super::build_aes_cphf_pairs(system, basis, ao_options)?;
        let trans_a = super::gamma_aes_transition_multipoles(
            system,
            &pairs,
            alpha.mos,
            alpha.occupations,
            &alpha_space,
        )?;
        let trans_b = super::gamma_aes_transition_multipoles(
            system,
            &pairs,
            beta.mos,
            beta.occupations,
            &beta_space,
        )?;
        let mut combined = trans_a;
        combined.extend(trans_b);
        Some((opts, pairs, combined))
    } else {
        None
    };

    // ---- RHS per coordinate ---------------------------------------------
    let mut rhs_vectors: Vec<Vec<f64>> = Vec::with_capacity(ndim);
    for deriv in derivative_matrices {
        // Spin-potential overlap-derivative fold: alpha +, beta -.
        let spin_fold = plus_half_potential_fold(basis, &deriv.overlap_deriv, reference_spin_potentials);
        let mut h_alpha = deriv.h0_deriv.clone();
        let mut h_beta = deriv.h0_deriv.clone();
        for idx in 0..h_alpha.as_slice().len() {
            h_alpha.as_mut_slice()[idx] += spin_fold.as_slice()[idx];
            h_beta.as_mut_slice()[idx] -= spin_fold.as_slice()[idx];
        }
        // Metric responses: occupied-metric densities per channel from S^x.
        let mut metric_alpha = Matrix::zeros(basis.len(), basis.len());
        add_occupied_metric_density_response(
            &mut metric_alpha,
            alpha.mos,
            alpha.occupations,
            &deriv.overlap_deriv,
        )?;
        let mut metric_beta = Matrix::zeros(basis.len(), basis.len());
        add_occupied_metric_density_response(
            &mut metric_beta,
            beta.mos,
            beta.occupations,
            &deriv.overlap_deriv,
        )?;
        // Explicit + metric shell responses (the P dS part is explicit; the
        // metric part is dP_metric S).
        let mut dq = vec![0.0_f64; nshell];
        let mut dm = vec![0.0_f64; nshell];
        let q_metric_a = shell_contraction(basis, &metric_alpha, reference_overlap);
        let q_metric_b = shell_contraction(basis, &metric_beta, reference_overlap);
        let q_expl_a = shell_contraction(basis, &p_alpha, &deriv.overlap_deriv);
        let q_expl_b = shell_contraction(basis, &p_beta, &deriv.overlap_deriv);
        for s in 0..nshell {
            let da = q_metric_a[s] + q_expl_a[s];
            let db = q_metric_b[s] + q_expl_b[s];
            // Shell CHARGES are reference MINUS population, so the charge
            // response is the NEGATIVE population response; magnetizations
            // are the population difference directly.
            dq[s] = -(da + db);
            dm[s] = da - db;
        }
        let v_c = matrix_vector_product(shell_scc_kernel, &dq)?;
        let v_s = matrix_vector_product(spin_kernel, &dm)?;
        // Charge fold is -1/2 (v+v) S; spin fold is +/- 1/2 (V+V) S.
        let charge_fock = {
            let mut f = plus_half_potential_fold(basis, reference_overlap, &v_c);
            for v in f.as_mut_slice() {
                *v = -*v;
            }
            f
        };
        let spin_fock = plus_half_potential_fold(basis, reference_overlap, &v_s);
        for idx in 0..h_alpha.as_slice().len() {
            h_alpha.as_mut_slice()[idx] +=
                charge_fock.as_slice()[idx] + spin_fock.as_slice()[idx];
            h_beta.as_mut_slice()[idx] +=
                charge_fock.as_slice()[idx] - spin_fock.as_slice()[idx];
        }
        // Metric-AES source: the multipole response of the metric density
        // (plus the explicit moment-derivative part), spin-independent.
        if let Some((opts, pairs, _)) = aes.as_ref() {
            let coord = rhs_vectors.len();
            let mut metric_total = metric_alpha.clone();
            for (dst, src) in metric_total
                .as_mut_slice()
                .iter_mut()
                .zip(metric_beta.as_slice())
            {
                *dst += *src;
            }
            // A parameter direction has no perturbed Cartesian coordinate, so
            // the ground-density moment-derivative branch must not fire; a zero
            // ground density suppresses it exactly (`accumulate_moments_on_atom`
            // returns early on a vanishing weight).
            let (aes_coord, aes_ground) = if geometric_aes_moment_derivatives {
                (coord, &ground_total)
            } else {
                (0, &zero_ground)
            };
            let multipoles = super::gamma::gamma_metric_aes_multipoles(
                system,
                basis,
                pairs,
                aes_coord,
                &metric_total,
                aes_ground,
            )?;
            let charged =
                super::gamma::aes_response_charged_cell(system, opts.charged_cell, &multipoles);
            let potential = crate::aes::ewald_aes_potentials(
                system,
                params,
                &multipoles,
                opts.ewald,
                charged,
                opts.damping_cutoff,
            )?;
            let fock = super::aes_response_fock_matrix(basis.len(), pairs, &potential)?;
            for idx in 0..h_alpha.as_slice().len() {
                h_alpha.as_mut_slice()[idx] += fock.as_slice()[idx];
                h_beta.as_mut_slice()[idx] += fock.as_slice()[idx];
            }
        }
        let rhs_alpha = if alpha_space.pairs.is_empty() {
            Vec::new()
        } else {
            cphf_rhs_vector(
                basis,
                alpha.mos,
                alpha.occupations,
                &h_alpha,
                &deriv.overlap_deriv,
                alpha.orbital_energies,
            )?
        };
        let rhs_beta = if beta_space.pairs.is_empty() {
            Vec::new()
        } else {
            cphf_rhs_vector(
                basis,
                beta.mos,
                beta.occupations,
                &h_beta,
                &deriv.overlap_deriv,
                beta.orbital_energies,
            )?
        };
        let mut rhs = Vec::with_capacity(labels.len());
        rhs.extend_from_slice(&rhs_alpha);
        rhs.extend_from_slice(&rhs_beta);
        rhs_vectors.push(rhs);
    }

    // ---- operator + solves ----------------------------------------------
    // Per-channel occupation difference is 1, so the orbital density response
    // is dpop_sh = sum_labels u * p_label (p = the POSITIVE population
    // projection from `channel_transition_shell_charges`); the charge feed is
    // dq = -dpop and the magnetization feed dm = +/- dpop. The Fock folds are
    // -1/2 (v_c + v_c) S (production charge convention) and
    // sigma * (+1/2)(v_s + v_s) S (`apply_spin_polarization_fock`), whose MO
    // projections are -1/2 p.v_c and sigma/2 p.v_s.
    let apply = |u: &[f64]| -> Result<Vec<f64>> {
        let mut dpop = vec![0.0_f64; nshell];
        let mut dm = vec![0.0_f64; nshell];
        for (idx, label) in labels.iter().enumerate() {
            let amp = u[idx];
            if amp == 0.0 {
                continue;
            }
            let p = if label.alpha {
                &alpha_transitions[idx]
            } else {
                &beta_transitions[idx - n_alpha_labels]
            };
            let sign = if label.alpha { 1.0 } else { -1.0 };
            for s in 0..nshell {
                dpop[s] += amp * p[s];
                dm[s] += sign * amp * p[s];
            }
        }
        let dq: Vec<f64> = dpop.iter().map(|&v| -v).collect();
        let v_c = matrix_vector_product(shell_scc_kernel, &dq)?;
        let v_s = matrix_vector_product(spin_kernel, &dm)?;
        let aes_fock = if let Some((opts, pairs, combined_trans)) = aes.as_ref() {
            let induced = super::induced_multipoles(system.atoms.len(), combined_trans, u)?;
            let charged =
                super::gamma::aes_response_charged_cell(system, opts.charged_cell, &induced);
            let potential = crate::aes::ewald_aes_potentials(
                system,
                params,
                &induced,
                opts.ewald,
                charged,
                opts.damping_cutoff,
            )?;
            Some(super::aes_response_fock_matrix(
                basis.len(),
                pairs,
                &potential,
            )?)
        } else {
            None
        };
        let mut out = vec![0.0_f64; labels.len()];
        for (idx, label) in labels.iter().enumerate() {
            let p = if label.alpha {
                &alpha_transitions[idx]
            } else {
                &beta_transitions[idx - n_alpha_labels]
            };
            let sign = if label.alpha { 1.0 } else { -1.0 };
            let mut coupling = 0.0;
            for s in 0..nshell {
                coupling += p[s] * (-0.5 * v_c[s] + sign * 0.5 * v_s[s]);
            }
            if let Some(fock) = aes_fock.as_ref() {
                let (mos_c, _) = if label.alpha {
                    (alpha.mos, alpha.orbital_energies)
                } else {
                    (beta.mos, beta.orbital_energies)
                };
                coupling += super::mo_matrix_element(
                    mos_c,
                    fock,
                    label.occupied,
                    label.virtual_orbital,
                );
            }
            out[idx] = gaps[idx] * u[idx] + coupling;
        }
        Ok(out)
    };

    let mut solutions = Vec::with_capacity(ndim);
    let mut converged = true;
    let mut max_residual_norm = 0.0_f64;
    for rhs in &rhs_vectors {
        let solution =
            solve_cphf_preconditioned(&apply, rhs, &gaps, cphf_options.tol, cphf_options.max_iter)?;
        converged &= solution.converged;
        max_residual_norm = max_residual_norm.max(solution.residual_norm);
        solutions.push(solution);
    }

    // ---- FULL responses per coordinate ----------------------------------
    let mut charge_responses = Vec::with_capacity(ndim);
    let mut spin_responses = Vec::with_capacity(ndim);
    let mut total_density_responses = Vec::with_capacity(ndim);
    let mut spin_density_responses = Vec::with_capacity(ndim);
    let mut total_energy_weighted_responses = Vec::with_capacity(ndim);
    for (coord, deriv) in derivative_matrices.iter().enumerate() {
        let u = &solutions[coord].amplitudes;
        let dp_alpha = channel_orbital_density_response(
            alpha.mos,
            &alpha_space,
            &u[..n_alpha_labels],
        )?;
        let dp_beta = channel_orbital_density_response(
            beta.mos,
            &beta_space,
            &u[n_alpha_labels..],
        )?;
        let mut metric_alpha = Matrix::zeros(basis.len(), basis.len());
        add_occupied_metric_density_response(
            &mut metric_alpha,
            alpha.mos,
            alpha.occupations,
            &deriv.overlap_deriv,
        )?;
        let mut metric_beta = Matrix::zeros(basis.len(), basis.len());
        add_occupied_metric_density_response(
            &mut metric_beta,
            beta.mos,
            beta.occupations,
            &deriv.overlap_deriv,
        )?;
        let mut da_full = vec![0.0_f64; nshell];
        let mut db_full = vec![0.0_f64; nshell];
        let parts_a = [
            shell_contraction(basis, &dp_alpha, reference_overlap),
            shell_contraction(basis, &metric_alpha, reference_overlap),
            shell_contraction(basis, &p_alpha, &deriv.overlap_deriv),
        ];
        let parts_b = [
            shell_contraction(basis, &dp_beta, reference_overlap),
            shell_contraction(basis, &metric_beta, reference_overlap),
            shell_contraction(basis, &p_beta, &deriv.overlap_deriv),
        ];
        for s in 0..nshell {
            da_full[s] = parts_a.iter().map(|p| p[s]).sum();
            db_full[s] = parts_b.iter().map(|p| p[s]).sum();
        }
        // Charge convention: dq = -(population response).
        let dq_full: Vec<f64> = (0..nshell).map(|s| -(da_full[s] + db_full[s])).collect();
        let dm_full: Vec<f64> = (0..nshell).map(|s| da_full[s] - db_full[s]).collect();
        let mut spin_resp = dp_alpha.clone();
        for (dst, src) in spin_resp.as_mut_slice().iter_mut().zip(dp_beta.as_slice()) {
            *dst -= *src;
        }
        for (dst, src) in spin_resp
            .as_mut_slice()
            .iter_mut()
            .zip(metric_alpha.as_slice())
        {
            *dst += *src;
        }
        for (dst, src) in spin_resp
            .as_mut_slice()
            .iter_mut()
            .zip(metric_beta.as_slice())
        {
            *dst -= *src;
        }
        let mut total = dp_alpha;
        for (dst, src) in total.as_mut_slice().iter_mut().zip(dp_beta.as_slice()) {
            *dst += *src;
        }
        for (dst, src) in total
            .as_mut_slice()
            .iter_mut()
            .zip(metric_alpha.as_slice())
        {
            *dst += *src;
        }
        for (dst, src) in total
            .as_mut_slice()
            .iter_mut()
            .zip(metric_beta.as_slice())
        {
            *dst += *src;
        }

        // ---- TOTAL energy-weighted response for the Hessian assembly -----
        // Mirrors the closed-shell recipe exactly, channel-resolved:
        // orbital part `sum_(ia) eps_i u_(ia) (C_i C_a^T + ..)`, the
        // occupied-metric fold with the GEOMETRIC per-channel Fock
        // derivative (common h^x plus the frozen spin-potential fold
        // `sigma * 1/2 (V+V) dS`), and the occupied fold of the RESPONSE
        // Fock (charge `-1/2 (v_c+v_c) S` from the FULL dq, spin
        // `sigma * 1/2 (v_s+v_s) S` from the FULL dm, and the AES response
        // Fock from the FULL density response).
        let v_c = matrix_vector_product(shell_scc_kernel, &dq_full)?;
        let v_s = matrix_vector_product(spin_kernel, &dm_full)?;
        let charge_fock = {
            let mut f = plus_half_potential_fold(basis, reference_overlap, &v_c);
            for v in f.as_mut_slice() {
                *v = -*v;
            }
            f
        };
        let spin_fock = plus_half_potential_fold(basis, reference_overlap, &v_s);
        let aes_fock = if let Some((opts, pairs, _)) = aes.as_ref() {
            // Same coordinate/parameter split as in the RHS loop above.
            let (aes_coord, aes_ground) = if geometric_aes_moment_derivatives {
                (coord, &ground_total)
            } else {
                (0, &zero_ground)
            };
            let multipoles = super::gamma::gamma_metric_aes_multipoles(
                system,
                basis,
                pairs,
                aes_coord,
                &total,
                aes_ground,
            )?;
            let charged =
                super::gamma::aes_response_charged_cell(system, opts.charged_cell, &multipoles);
            let potential = crate::aes::ewald_aes_potentials(
                system,
                params,
                &multipoles,
                opts.ewald,
                charged,
                opts.damping_cutoff,
            )?;
            Some(super::aes_response_fock_matrix(basis.len(), pairs, &potential)?)
        } else {
            None
        };
        let spin_ref_fold =
            plus_half_potential_fold(basis, &deriv.overlap_deriv, reference_spin_potentials);
        let zero_overlap = Matrix::zeros(basis.len(), basis.len());
        let mut w_total = Matrix::zeros(basis.len(), basis.len());
        for (sign, ch, space, u_slice) in [
            (1.0_f64, &alpha, &alpha_space, &u[..n_alpha_labels]),
            (-1.0_f64, &beta, &beta_space, &u[n_alpha_labels..]),
        ] {
            let mut w = channel_energy_weighted_orbital_response(
                ch.mos,
                space,
                ch.orbital_energies,
                u_slice,
            );
            let mut h_geo = deriv.h0_deriv.clone();
            for (d, s) in h_geo.as_mut_slice().iter_mut().zip(spin_ref_fold.as_slice()) {
                *d += sign * *s;
            }
            add_occupied_metric_energy_weighted_response(
                &mut w,
                ch.mos,
                ch.occupations,
                ch.orbital_energies,
                &h_geo,
                &deriv.overlap_deriv,
            )?;
            let mut f_resp = charge_fock.clone();
            for (d, s) in f_resp.as_mut_slice().iter_mut().zip(spin_fock.as_slice()) {
                *d += sign * *s;
            }
            if let Some(af) = aes_fock.as_ref() {
                for (d, s) in f_resp.as_mut_slice().iter_mut().zip(af.as_slice()) {
                    *d += *s;
                }
            }
            add_occupied_metric_energy_weighted_response(
                &mut w,
                ch.mos,
                ch.occupations,
                ch.orbital_energies,
                &f_resp,
                &zero_overlap,
            )?;
            for (d, s) in w_total.as_mut_slice().iter_mut().zip(w.as_slice()) {
                *d += *s;
            }
        }
        total_energy_weighted_responses.push(w_total);

        charge_responses.push(dq_full);
        spin_responses.push(dm_full);
        total_density_responses.push(total);
        spin_density_responses.push(spin_resp);
    }

    Ok(SpinGammaCphfResult {
        labels,
        solutions,
        derivative_matrices: derivative_matrices.to_vec(),
        charge_responses,
        spin_responses,
        total_density_responses,
        spin_density_responses,
        total_energy_weighted_responses,
        ground_total_density: ground_total,
        converged,
        max_residual_norm,
    })
}

/// Orbital part of one channel's energy-weighted density response
/// (occupation difference 1): `dW = sum_(ia) eps_i u_(ia)
/// (C_i C_a^T + C_a C_i^T)`.
fn channel_energy_weighted_orbital_response(
    mos: &Matrix,
    space: &CphfSpace,
    orbital_energies: &[f64],
    amplitudes: &[f64],
) -> Matrix {
    let n = mos.rows();
    let mut out = Matrix::zeros(n, n);
    for (idx, &(i, a)) in space.pairs.iter().enumerate() {
        let weight = orbital_energies[i] * amplitudes[idx];
        if weight == 0.0 {
            continue;
        }
        for mu in 0..n {
            let ci = mos[(mu, i)];
            let ca = mos[(mu, a)];
            for nu in 0..n {
                out[(mu, nu)] += weight * (ca * mos[(nu, i)] + ci * mos[(nu, a)]);
            }
        }
    }
    out
}

/// Per-channel band-energy derivatives for selected orbitals:
/// `d eps_p^sigma = <p| F^x_sigma |p> - eps_p S^x_pp` with the reconstructed
/// perturbed Fock (common h^x + reference spin fold + charge/spin response
/// folds from the FULL responses).
#[allow(clippy::too_many_arguments)]
pub(crate) fn spin_band_energy_gradient(
    system: &PeriodicSystem,
    params: &Gfn2Parameters,
    basis: &BasisSet,
    result: &SpinGammaCphfResult,
    shell_scc_kernel: &Matrix,
    spin_kernel: &Matrix,
    alpha: SpinChannelRef<'_>,
    beta: SpinChannelRef<'_>,
    reference_spin_potentials: &[f64],
    reference_overlap: &Matrix,
    aes: Option<(super::CphfAesResponseOptions, AoDerivativeOptions)>,
    coord: usize,
    alpha_channel: bool,
    orbital: usize,
) -> Result<f64> {
    let deriv = &result.derivative_matrices[coord];
    let v_c = matrix_vector_product(shell_scc_kernel, &result.charge_responses[coord])?;
    let v_s = matrix_vector_product(spin_kernel, &result.spin_responses[coord])?;
    let spin_ref_fold =
        plus_half_potential_fold(basis, &deriv.overlap_deriv, reference_spin_potentials);
    let charge_fock = {
        let mut f = plus_half_potential_fold(basis, reference_overlap, &v_c);
        for v in f.as_mut_slice() {
            *v = -*v;
        }
        f
    };
    let spin_fock = plus_half_potential_fold(basis, reference_overlap, &v_s);
    let sign = if alpha_channel { 1.0 } else { -1.0 };
    let (mos, energies) = if alpha_channel {
        (alpha.mos, alpha.orbital_energies)
    } else {
        (beta.mos, beta.orbital_energies)
    };
    let n = basis.len();
    let mut f_total = deriv.h0_deriv.clone();
    for idx in 0..f_total.as_slice().len() {
        f_total.as_mut_slice()[idx] += sign * spin_ref_fold.as_slice()[idx]
            + charge_fock.as_slice()[idx]
            + sign * spin_fock.as_slice()[idx];
    }
    // AES response Fock from the FULL multipole response
    // `M^x = dP_total . m + P_total . dm/dx` (spin-independent).
    if let Some((opts, ao_options)) = aes {
        let pairs = super::build_aes_cphf_pairs(system, basis, ao_options)?;
        let multipoles = super::gamma::gamma_metric_aes_multipoles(
            system,
            basis,
            &pairs,
            coord,
            &result.total_density_responses[coord],
            &result.ground_total_density,
        )?;
        let charged =
            super::gamma::aes_response_charged_cell(system, opts.charged_cell, &multipoles);
        let potential = crate::aes::ewald_aes_potentials(
            system,
            params,
            &multipoles,
            opts.ewald,
            charged,
            opts.damping_cutoff,
        )?;
        let fock = super::aes_response_fock_matrix(n, &pairs, &potential)?;
        for idx in 0..f_total.as_slice().len() {
            f_total.as_mut_slice()[idx] += fock.as_slice()[idx];
        }
    }
    let mut f_pp = 0.0;
    let mut s_pp = 0.0;
    for mu in 0..n {
        let c_mu = mos[(mu, orbital)];
        if c_mu == 0.0 {
            continue;
        }
        for nu in 0..n {
            f_pp += c_mu * f_total[(mu, nu)] * mos[(nu, orbital)];
            s_pp += c_mu * deriv.overlap_deriv[(mu, nu)] * mos[(nu, orbital)];
        }
    }
    Ok(f_pp - energies[orbital] * s_pp)
}

// ---------------------------------------------------------------------------
// Finite-temperature (Mermin) two-channel Gamma CPHF
// ---------------------------------------------------------------------------

/// AES self-consistency iteration cap and tolerance, mirroring the closed-shell
/// finite-temperature outer loop in `hessian::compute_hessian` so the two paths
/// converge the same coupling to the same place.
/// Iteration cap for the AES self-consistency.
///
/// Higher than the closed-shell loop's 60 because the tolerance below is four
/// decades tighter, and a damped fixed point at mixing 0.5 contracts by only
/// ~0.85 per iteration on these references — 60 is not enough to reach `1e-12`
/// and the spin-polarized smeared case ran out. The extra iterations are only
/// paid when the coupling is actually slow, and a reference that still fails to
/// converge gets an explicit error and the semi-numerical route.
const SPIN_FT_AES_MAX_ITER: usize = 300;
/// Convergence threshold on the induced AES Fock, in Hartree.
///
/// NOT the closed-shell loop's `1e-8`, and the difference was measured rather
/// than chosen. At `1e-8` the residual left in the parameter-direction response
/// is a REAL systematic error of `2.4e-8`: the NN force adjoint's
/// Richardson-extrapolated double-FD oracle put the smeared open-shell case
/// three decades above every other reference, and a step scan showed the gap
/// was flat from `5e-4` to `4e-3` — neither `1/h` noise nor `h^2` truncation,
/// so not the oracle's fault. Tightening to `1e-12` moved it to `1.3e-10`, in
/// line with the closed-shell (`5.7e-11`) and integer open-shell (`1.7e-11`)
/// cases, and restored the expected step scaling.
///
/// The closed-shell Hessian loop gets away with `1e-8` because its own FD
/// oracle floors out around there; this path is checked against a sharper one.
const SPIN_FT_AES_TOL: f64 = 1.0e-12;
const SPIN_FT_AES_MIX: f64 = 0.5;

/// One channel's converged Mermin reference, hoisted out of the per-perturbation
/// loop (the MO transpose and the occupation derivatives depend only on the
/// reference, not on what perturbs it).
struct ChannelMermin<'a> {
    mos: &'a Matrix,
    mos_t: Matrix,
    orbital_energies: &'a [f64],
    occupations: &'a [f64],
    focc_deriv: Vec<f64>,
    sum_focc_deriv: f64,
}

impl<'a> ChannelMermin<'a> {
    fn new(channel: &SpinChannelRef<'a>, kt: f64) -> Self {
        let focc_deriv: Vec<f64> = channel
            .occupations
            .iter()
            .map(|&f| OccupationScale::Channel.occupation_derivative(f, kt))
            .collect();
        let sum_focc_deriv = focc_deriv.iter().sum();
        Self {
            mos: channel.mos,
            mos_t: channel.mos.transpose(),
            orbital_energies: channel.orbital_energies,
            occupations: channel.occupations,
            focc_deriv,
            sum_focc_deriv,
        }
    }

    /// `(dP, dW)` for an AO Fock perturbation `g_ao` and overlap derivative
    /// `s_ao`, in this channel.
    ///
    /// Two conventions are load-bearing here and neither is a free choice:
    ///
    /// * [`OccupationScale::Channel`], because a spin channel holds
    ///   `f in [0, 1]`. The spatial scale is exactly twice this at the same
    ///   physical filling and would double every occupation response.
    /// * `sum_focc_deriv` is this channel's OWN. Alpha and beta each conserve
    ///   their own electron count - `occupations::spin_resolved_occupations`
    ///   fills them from two independent `finite_temperature_spin_channel`
    ///   calls and reports two Fermi levels - so the chemical-potential shift
    ///   enforcing `sum_p f_p^x = 0` is per channel. The channels couple
    ///   through the kernels below, never through a shared `mu^x`.
    ///
    /// The returned `dP` already carries its occupied-metric part (the `-f S~`
    /// terms of the Mermin matrix); only the EXPLICIT `P dS` Mulliken term is
    /// still the caller's to add. `dW` likewise carries the metric part and,
    /// when `g_ao` is the total perturbed Fock, the response-Fock fold.
    fn response(&self, g_ao: &Matrix, s_ao: &Matrix, kt: f64) -> Result<(Matrix, Matrix)> {
        super::gamma::finite_temperature_response_matrices(
            self.mos,
            &self.mos_t,
            g_ao,
            s_ao,
            self.orbital_energies,
            self.occupations,
            &self.focc_deriv,
            self.sum_focc_deriv,
            kt,
            OccupationScale::Channel,
        )
    }
}

/// Negated charge fold `-1/2 (v + v) S` of a shell potential (the production
/// isotropic-charge convention); the spin fold is the same object WITHOUT the
/// sign flip, applied with `+` on alpha and `-` on beta.
fn charge_potential_fock(basis: &BasisSet, overlap: &Matrix, potential: &[f64]) -> Matrix {
    let mut f = plus_half_potential_fold(basis, overlap, potential);
    for v in f.as_mut_slice() {
        *v = -*v;
    }
    f
}

/// Add `src` into `dst` scaled by `scale`.
fn accumulate_scaled(dst: &mut Matrix, src: &Matrix, scale: f64) {
    for (d, s) in dst.as_mut_slice().iter_mut().zip(src.as_slice()) {
        *d += scale * *s;
    }
}

/// Two-channel Mermin Gamma CPHF: the FRACTIONAL-occupation counterpart of
/// [`spin_gamma_cphf_for_perturbations`].
///
/// # Why a separate solver and not a generalisation of the integer one
///
/// The integer path is parameterised by occupied-virtual AMPLITUDES with a
/// fixed occupation difference of one. That parameterisation does not exist at
/// finite temperature: a level that is 0.63 occupied is neither occupied nor
/// virtual, and the response acquires a diagonal occupation part `f_p^x` that
/// no `u_(ia)` can carry. The closed-shell code made the same split
/// (`solve_gamma_cartesian_cphf_hessian_response` beside
/// `solve_gamma_finite_temperature_cphf_response`); this mirrors it so the
/// verified integer path is not disturbed.
///
/// # Structure
///
/// Self-consistency is solved DENSELY in shell space rather than iterated. The
/// unknown is the pair `(dq, dm)` - shell-charge and shell-magnetisation
/// responses, `2 nshell` numbers - and the geometry-fixed coupling matrix `A`
/// is built once by probing each unit shell perturbation through the kernels
/// and the two channel susceptibilities. Every perturbation then costs one
/// dense solve of `(I - A) x = source`. This is the closed-shell recipe with
/// the magnetisation channel added, and it is robust where a damped fixed point
/// diverges for a strongly polarisable reference.
///
/// AES is NOT in `A`: its coupling lives in multipole space and probing it
/// column by column would cost an Ewald sum per column. It is converged by the
/// same damped outer loop the closed-shell finite-temperature Hessian uses
/// (60 iterations, `1e-8` on the induced Fock, mixing 0.5, divergence guard).
#[allow(clippy::too_many_arguments)]
fn spin_gamma_finite_temperature_for_perturbations(
    system: &PeriodicSystem,
    params: &Gfn2Parameters,
    basis: &BasisSet,
    shell_scc_kernel: &Matrix,
    spin_kernel: &Matrix,
    alpha: SpinChannelRef<'_>,
    beta: SpinChannelRef<'_>,
    reference_spin_potentials: &[f64],
    reference_overlap: &Matrix,
    ao_options: AoDerivativeOptions,
    cphf_options: CphfOptions,
    aes_response: Option<CphfAesResponseOptions>,
    derivative_matrices: &[AoDerivativeMatrices],
    geometric_aes_moment_derivatives: bool,
    electronic_temperature: f64,
) -> Result<SpinGammaCphfResult> {
    let _profile = crate::profile::scope("cphf.spin_gamma_finite_temperature.total");
    let kt = electronic_temperature * crate::occupations::BOLTZMANN_HARTREE_PER_KELVIN;
    if !(kt > 0.0) {
        return Err(Gfn2Error::InvalidInput(
            "finite-temperature spin CPHF requires a positive electronic temperature".to_string(),
        ));
    }
    let n = basis.len();
    let nshell = basis.shells.len();
    let ndim = derivative_matrices.len();
    let dim = 2 * nshell;

    let mermin_a = ChannelMermin::new(&alpha, kt);
    let mermin_b = ChannelMermin::new(&beta, kt);

    let zero_ao = Matrix::zeros(n, n);
    let p_alpha = channel_ground_density(alpha.mos, alpha.occupations);
    let p_beta = channel_ground_density(beta.mos, beta.occupations);
    let mut ground_total = p_alpha.clone();
    accumulate_scaled(&mut ground_total, &p_beta, 1.0);
    let zero_ground = Matrix::zeros(n, n);

    // Shell population responses of a channel-resolved density pair, folded into
    // the production `(dq, dm)` convention: shell CHARGES are reference MINUS
    // population, so the charge feed is the NEGATIVE population response, while
    // the magnetisation is the population DIFFERENCE.
    let feeds = |dp_a: &Matrix, dp_b: &Matrix, s_deriv: Option<&Matrix>| -> (Vec<f64>, Vec<f64>) {
        let mut da = shell_contraction(basis, dp_a, reference_overlap);
        let mut db = shell_contraction(basis, dp_b, reference_overlap);
        if let Some(ds) = s_deriv {
            for (dst, src) in da.iter_mut().zip(shell_contraction(basis, &p_alpha, ds)) {
                *dst += src;
            }
            for (dst, src) in db.iter_mut().zip(shell_contraction(basis, &p_beta, ds)) {
                *dst += src;
            }
        }
        let dq = (0..nshell).map(|s| -(da[s] + db[s])).collect();
        let dm = (0..nshell).map(|s| da[s] - db[s]).collect();
        (dq, dm)
    };

    // ---- geometry-fixed coupling matrix ---------------------------------
    // Column j: the (dq, dm) INDUCED by a unit (dq, dm) fed through the
    // kernels and the two channel susceptibilities, at zero overlap
    // perturbation.
    let mut coupling = Matrix::zeros(dim, dim);
    for j in 0..dim {
        let mut unit = vec![0.0_f64; nshell];
        unit[j % nshell] = 1.0;
        let (fock_a, fock_b) = if j < nshell {
            // Charge probe: the induced potential is spin-independent.
            let v_c = matrix_vector_product(shell_scc_kernel, &unit)?;
            let f = charge_potential_fock(basis, reference_overlap, &v_c);
            (f.clone(), f)
        } else {
            // Magnetisation probe: `+1/2 (V+V) S` on alpha, `-` on beta.
            let v_s = matrix_vector_product(spin_kernel, &unit)?;
            let f = plus_half_potential_fold(basis, reference_overlap, &v_s);
            let mut minus = f.clone();
            for v in minus.as_mut_slice() {
                *v = -*v;
            }
            (f, minus)
        };
        let (dp_a, _) = mermin_a.response(&fock_a, &zero_ao, kt)?;
        let (dp_b, _) = mermin_b.response(&fock_b, &zero_ao, kt)?;
        let (dq, dm) = feeds(&dp_a, &dp_b, None);
        for s in 0..nshell {
            coupling[(s, j)] = dq[s];
            coupling[(nshell + s, j)] = dm[s];
        }
    }
    let mut system_matrix = Matrix::zeros(dim, dim);
    for i in 0..dim {
        for j in 0..dim {
            system_matrix[(i, j)] = if i == j { 1.0 } else { 0.0 } - coupling[(i, j)];
        }
    }

    // ---- AES self-consistency outer loop ---------------------------------
    let aes = if let Some(opts) = aes_response {
        Some((opts, super::build_aes_cphf_pairs(system, basis, ao_options)?))
    } else {
        None
    };
    let mut extra_fock: Vec<Matrix> = vec![Matrix::zeros(n, n); ndim];
    let mut best_change = f64::INFINITY;
    let mut solved = spin_ft_solve_all(
        &mermin_a,
        &mermin_b,
        basis,
        reference_overlap,
        reference_spin_potentials,
        shell_scc_kernel,
        spin_kernel,
        derivative_matrices,
        &extra_fock,
        &system_matrix,
        &feeds,
        kt,
    )?;
    let mut aes_converged = aes.is_none();
    if aes.is_some() {
        for _iter in 0..SPIN_FT_AES_MAX_ITER {
            let mut new_extra = Vec::with_capacity(ndim);
            let mut max_change = 0.0_f64;
            for coord in 0..ndim {
                let (opts, pairs) = aes.as_ref().expect("aes present");
                // A parameter direction has no perturbed Cartesian coordinate,
                // so the ground-density moment-derivative branch must not fire;
                // a zero ground density suppresses it exactly.
                let (aes_coord, aes_ground) = if geometric_aes_moment_derivatives {
                    (coord, &ground_total)
                } else {
                    (0, &zero_ground)
                };
                let multipoles = super::gamma::gamma_metric_aes_multipoles(
                    system,
                    basis,
                    pairs,
                    aes_coord,
                    &solved.total_density[coord],
                    aes_ground,
                )?;
                let charged =
                    super::gamma::aes_response_charged_cell(system, opts.charged_cell, &multipoles);
                let potential = crate::aes::ewald_aes_potentials(
                    system,
                    params,
                    &multipoles,
                    opts.ewald,
                    charged,
                    opts.damping_cutoff,
                )?;
                let fock = super::aes_response_fock_matrix(n, pairs, &potential)?;
                max_change = max_change.max(fock.max_abs_diff(&extra_fock[coord]));
                new_extra.push(fock);
            }
            if max_change < SPIN_FT_AES_TOL {
                aes_converged = true;
                crate::profile::event(
                    "cphf.spin_gamma_ft.aes_iterations",
                    (_iter + 1) as f64,
                );
                break;
            }
            if max_change > 2.0 * best_change {
                return Err(Gfn2Error::InvalidInput(format!(
                    "finite-temperature spin CPHF: the AES self-consistency diverged \
                     (change {max_change:.3e} against best {best_change:.3e}); use the \
                     semi-numerical route for this reference"
                )));
            }
            best_change = best_change.min(max_change);
            for coord in 0..ndim {
                for i in 0..n {
                    for j in 0..n {
                        extra_fock[coord][(i, j)] = SPIN_FT_AES_MIX * new_extra[coord][(i, j)]
                            + (1.0 - SPIN_FT_AES_MIX) * extra_fock[coord][(i, j)];
                    }
                }
            }
            solved = spin_ft_solve_all(
                &mermin_a,
                &mermin_b,
                basis,
                reference_overlap,
                reference_spin_potentials,
                shell_scc_kernel,
                spin_kernel,
                derivative_matrices,
                &extra_fock,
                &system_matrix,
                &feeds,
                kt,
            )?;
        }
    }

    // Running the loop out is NOT convergence. Reporting it as such would hand
    // back a response that silently carries the leftover AES coupling - the
    // exact failure the `1e-8` tolerance produced when it was merely loose, and
    // which took a step scan to find.
    if !aes_converged {
        return Err(Gfn2Error::InvalidInput(format!(
            "finite-temperature spin CPHF: the AES self-consistency did not converge in \
             {SPIN_FT_AES_MAX_ITER} iterations (last change against the tolerance \
             {SPIN_FT_AES_TOL:.1e}); use the semi-numerical route for this reference"
        )));
    }
    Ok(SpinGammaCphfResult {
        // The Mermin response has no occupied-virtual amplitude space, so there
        // is nothing to report here. Both fields are write-only for the Gamma
        // spin result (only the Bloch results' same-named fields are read), and
        // an empty vector is the honest value rather than a fabricated one.
        labels: Vec::new(),
        solutions: Vec::new(),
        derivative_matrices: derivative_matrices.to_vec(),
        charge_responses: solved.charge,
        spin_responses: solved.spin,
        total_density_responses: solved.total_density,
        spin_density_responses: solved.spin_density,
        total_energy_weighted_responses: solved.total_weighted,
        ground_total_density: ground_total,
        converged: solved.max_residual.is_finite()
            && solved.max_residual < cphf_options.tol.max(1.0e-6),
        max_residual_norm: solved.max_residual,
    })
}

/// Per-perturbation outputs of one pass of the dense shell-space solve.
struct SpinFtSolved {
    charge: Vec<Vec<f64>>,
    spin: Vec<Vec<f64>>,
    total_density: Vec<Matrix>,
    spin_density: Vec<Matrix>,
    total_weighted: Vec<Matrix>,
    max_residual: f64,
}

/// One pass over every perturbation at a FIXED AES-induced Fock.
#[allow(clippy::too_many_arguments)]
fn spin_ft_solve_all(
    mermin_a: &ChannelMermin<'_>,
    mermin_b: &ChannelMermin<'_>,
    basis: &BasisSet,
    reference_overlap: &Matrix,
    reference_spin_potentials: &[f64],
    shell_scc_kernel: &Matrix,
    spin_kernel: &Matrix,
    derivative_matrices: &[AoDerivativeMatrices],
    extra_fock: &[Matrix],
    system_matrix: &Matrix,
    feeds: &dyn Fn(&Matrix, &Matrix, Option<&Matrix>) -> (Vec<f64>, Vec<f64>),
    kt: f64,
) -> Result<SpinFtSolved> {
    let nshell = basis.shells.len();
    let ndim = derivative_matrices.len();
    let mut out = SpinFtSolved {
        charge: Vec::with_capacity(ndim),
        spin: Vec::with_capacity(ndim),
        total_density: Vec::with_capacity(ndim),
        spin_density: Vec::with_capacity(ndim),
        total_weighted: Vec::with_capacity(ndim),
        max_residual: 0.0,
    };
    for (coord, deriv) in derivative_matrices.iter().enumerate() {
        let s_deriv = &deriv.overlap_deriv;
        // Explicit per-channel perturbation: the common `h^x`, the AES-induced
        // Fock from the outer loop (spin-independent), and the reference
        // spin-potential fold on `S^x` (`+` on alpha, `-` on beta).
        let mut h_common = deriv.h0_deriv.clone();
        accumulate_scaled(&mut h_common, &extra_fock[coord], 1.0);
        let spin_ref_fold =
            plus_half_potential_fold(basis, s_deriv, reference_spin_potentials);
        let mut h_alpha = h_common.clone();
        accumulate_scaled(&mut h_alpha, &spin_ref_fold, 1.0);
        let mut h_beta = h_common;
        accumulate_scaled(&mut h_beta, &spin_ref_fold, -1.0);

        // Bare (uncoupled) response and the shell feeds it sources.
        let (bare_a, _) = mermin_a.response(&h_alpha, s_deriv, kt)?;
        let (bare_b, _) = mermin_b.response(&h_beta, s_deriv, kt)?;
        let (source_q, source_m) = feeds(&bare_a, &bare_b, Some(s_deriv));
        let mut source = Vec::with_capacity(2 * nshell);
        source.extend_from_slice(&source_q);
        source.extend_from_slice(&source_m);

        let x = solve_dense_linear_system(system_matrix, &source)?;
        let check = matrix_vector_product(system_matrix, &x)?;
        let resid = check
            .iter()
            .zip(source.iter())
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        out.max_residual = out.max_residual.max(resid);
        let dq = &x[..nshell];
        let dm = &x[nshell..];

        // Self-consistent total per-channel Fock, then the FINAL responses.
        let v_c = matrix_vector_product(shell_scc_kernel, dq)?;
        let v_s = matrix_vector_product(spin_kernel, dm)?;
        let charge_fock = charge_potential_fock(basis, reference_overlap, &v_c);
        let spin_fock = plus_half_potential_fold(basis, reference_overlap, &v_s);
        let mut total_a = h_alpha;
        accumulate_scaled(&mut total_a, &charge_fock, 1.0);
        accumulate_scaled(&mut total_a, &spin_fock, 1.0);
        let mut total_b = h_beta;
        accumulate_scaled(&mut total_b, &charge_fock, 1.0);
        accumulate_scaled(&mut total_b, &spin_fock, -1.0);
        let (dp_a, dw_a) = mermin_a.response(&total_a, s_deriv, kt)?;
        let (dp_b, dw_b) = mermin_b.response(&total_b, s_deriv, kt)?;

        let (dq_full, dm_full) = feeds(&dp_a, &dp_b, Some(s_deriv));
        let mut total_density = dp_a.clone();
        accumulate_scaled(&mut total_density, &dp_b, 1.0);
        let mut spin_density = dp_a;
        accumulate_scaled(&mut spin_density, &dp_b, -1.0);
        let mut total_weighted = dw_a;
        accumulate_scaled(&mut total_weighted, &dw_b, 1.0);

        out.charge.push(dq_full);
        out.spin.push(dm_full);
        out.total_density.push(total_density);
        out.spin_density.push(spin_density);
        out.total_weighted.push(total_weighted);
    }
    Ok(out)
}
