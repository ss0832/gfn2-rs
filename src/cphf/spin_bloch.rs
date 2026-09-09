// SPDX-License-Identifier: GPL-3.0-or-later
//! Spin-polarized (two-channel) Bloch Cartesian CPHF, and the DIRECT
//! band-gap derivatives the spin-polarized k-point TD-GFN2 gradient is built
//! on.
//!
//! This is the Bloch mirror of [`super::spin_gamma`] and the two-channel mirror
//! of [`super::bloch`]. The structure it inherits from each:
//!
//! * from the closed-shell Bloch path 窶・the per-k complex `(re, im)` blocks,
//!   the `sqrt(w_k)` amplitude scaling, the phase-folded pair sums, and the
//!   reconstruction of a perturbed Fock `F^x(k)` from the solved responses;
//! * from the Gamma spin path 窶・the `W` (spin) kernel alongside the charge
//!   kernel `K`, the per-channel reference spin fold `sigma/2 (V_mu + V_nu)`,
//!   and the rule that the CHARGE channel couples through the SUMMED response
//!   while the SPIN channel couples through the DIFFERENCE.
//!
//! # What makes the two channels one problem
//!
//! The spin-polarized k-point SCF gives the two channels the SAME
//! `KScfMatrices` (identical overlap and AO integrals) and differing Focks,
//! bands and occupations (see `electronic::bloch`'s spin branch). So the
//! geometry derivatives `S^x(k)` and the spin-INDEPENDENT part of `H^x(k)` are
//! built ONCE and shared; only the band data and the `sigma`-dependent folds
//! differ. The channels are coupled solely through
//!
//! * the charge kernel `K` acting on `dq = -(dpop_alpha + dpop_beta)`,
//! * the spin kernel `W` acting on `dm = dpop_alpha - dpop_beta`, and
//! * the AES induced response, which sees the SUMMED multipole response
//!   (AES is a charge-channel interaction and enters both channel Focks
//!   identically).
//!
//! # Occupation conventions
//!
//! Every response builder in `super::bloch` reads the band occupations
//! themselves (`bloch_response_density`, `bloch_response_shell_charges*`,
//! `add_bloch_occupied_metric_response`, `bloch_aes_transition_multipoles`), so
//! feeding it a channel whose filled bands carry occupation 1 rather than 2 is
//! already correct. The ONLY closed-shell assumption in the per-k build was the
//! integer-occupation guard, which `BlochCphfProblem::build_channel` now takes
//! as a parameter.
//!
//! The coupling convention is pinned by the closed-shell reduction: splitting a
//! closed-shell reference into two identical channels (with `W = 0` and zero
//! reference spin potentials) must reproduce the closed-shell operator exactly.
//! With the transition charges carrying occupation difference 1 per channel,
//! `coupling_idx = sum_s q_idx[s] (-1/2 v_c[s] + sigma/2 v_s[s])` does that:
//! the summed population response is twice the single-channel one, and the
//! factor `1/2` cancels it against the closed-shell
//! `apply_scc_coupling_matrix_from_transition`.

use crate::aes::{ewald_aes_potentials, AesPotentials};
use crate::basis::BasisSet;
use crate::electronic::{KPointAoResponse, KPointAoResponsePoint, KPointGradientBands};
use crate::error::{Gfn2Error, Result};
use crate::linalg::{matrix_vector_product, Matrix};
use crate::multipole::AtomicMultipole;
use crate::params::Gfn2Parameters;
use crate::system::PeriodicSystem;

use super::bloch::{
    add_bloch_aes_response_fock_energy_weighted, add_bloch_occupied_metric_response,
    add_bloch_shell_potential_energy_weighted, bloch_cartesian_ao_derivative_matrices,
    bloch_cartesian_cphf_rhs_vectors, bloch_complex_matvec, bloch_complex_mo_matrix_element,
    bloch_label_fock_projection, bloch_metric_aes_multipoles, bloch_phase, bloch_response_density,
    bloch_response_shell_charges_from_response, hermitize_complex_matrix_pair, BlochCphfProblem,
};
use super::gamma::aes_response_charged_cell;
use super::solver::solve_cphf_preconditioned;
use super::{
    add_multipole_vectors, bloch_aes_fock_pair_from_moments, build_aes_cphf_pairs, AesCphfPair,
    AoDerivativeOptions, BlochAesCphfKernel, BlochAoDerivativeMatrices, CphfDerivativePotential,
    CphfOptions, CphfSolution,
};

/// One occupied -> virtual amplitude of the two-channel Bloch CPHF.
#[derive(Clone, Copy, Debug)]
pub(crate) struct SpinBlochLabel {
    /// `true` for the alpha channel (`KPointGradientBands::closed_or_common`),
    /// `false` for beta.
    pub alpha: bool,
    /// Index into that channel's k-point list.
    pub point: usize,
    pub occupied: usize,
    pub virtual_orbital: usize,
    /// Which of the two real response directions of the `(i, a)` pair this
    /// amplitude spans; see [`super::bloch::BlochCphfLabel::imaginary`]. The
    /// per-channel problems come from `BlochCphfProblem::build_channel`, so the
    /// flat label space has to carry the channel discriminator too.
    pub imaginary: bool,
}

/// Solved two-channel Bloch Cartesian CPHF.
pub(crate) struct SpinBlochCphfResult {
    /// Flat label space: all alpha labels, then all beta labels.
    pub labels: Vec<SpinBlochLabel>,
    /// One solution per Cartesian coordinate, in the flat label space.
    pub solutions: Vec<CphfSolution>,
    /// FULL (orbital + metric + explicit `P dS`) shell-CHARGE response per
    /// coordinate, summed over both channels.
    pub charge_responses: Vec<Vec<f64>>,
    /// FULL shell-MAGNETIZATION response per coordinate (alpha minus beta).
    pub spin_responses: Vec<Vec<f64>>,
    /// TOTAL AES multipole response per coordinate (both channels summed,
    /// including the explicit `P dm/dx` moment-integral term). Empty when AES
    /// is off.
    pub aes_multipole_responses: Vec<Vec<AtomicMultipole>>,
    /// TOTAL per-k AO density and energy-weighted-density responses (both
    /// channels summed), per coordinate — what
    /// [`crate::hessian::cphf_bloch::bloch_cphf_response_hessian`] contracts.
    ///
    /// The density half is orbital + occupied metric. The energy-weighted half
    /// has to be assembled here piece by piece, because
    /// [`bloch_response_density`] leaves `energy_weighted` at ZERO on the
    /// integer-occupation path (only the Mermin builder fills it). Per channel:
    /// the occupied-metric fold (against that channel's own `h^x`, see below),
    /// the CHARGE response-Fock fold, the SPIN response-Fock fold at `+` on
    /// alpha and `-` on beta, and the AES response-Fock fold, which is
    /// spin-independent.
    pub ao_responses: Vec<KPointAoResponse>,
    pub converged: bool,
    pub max_residual_norm: f64,
}


/// An all-zero AO response shaped like `problem`.
fn zero_ao_response(problem: &BlochCphfProblem<'_>) -> KPointAoResponse {
    let n = problem.basis.len();
    KPointAoResponse {
        points: problem
            .points
            .iter()
            .map(|point| KPointAoResponsePoint {
                kpoint: point.point.kpoint,
                density_re: Matrix::zeros(n, n),
                density_im: Matrix::zeros(n, n),
                spin_density_re: Matrix::zeros(n, n),
                spin_density_im: Matrix::zeros(n, n),
                energy_weighted_re: Matrix::zeros(n, n),
                energy_weighted_im: Matrix::zeros(n, n),
            })
            .collect(),
    }
}

/// The occupied-metric AO response of one channel for one coordinate.
fn channel_metric_response(
    problem: &BlochCphfProblem<'_>,
    derivatives: &[BlochAoDerivativeMatrices],
) -> Result<KPointAoResponse> {
    let mut response = zero_ao_response(problem);
    add_bloch_occupied_metric_response(&mut response, problem, derivatives)?;
    Ok(response)
}

/// Fold a shell potential over the AES pair list into a per-k complex AO block,
/// `V(k)_{mu,nu} = c (v_mu + v_nu)/2 * <mu|nu> e^{ikT}`, hermitized.
///
/// This is the same pair/phase folding the production Bloch Fock and the
/// closed-shell direct gap gradient use; `pair.moments[0]` is the overlap
/// integral of the pair.
fn bloch_shell_potential_block(
    problem: &BlochCphfProblem<'_>,
    point_index: usize,
    pairs: &[AesCphfPair],
    shell_potential: &[f64],
    scale: f64,
    aes: Option<&AesPotentials>,
) -> Result<(Matrix, Matrix)> {
    let basis = problem.basis;
    let n = basis.len();
    let kpoint = problem.points[point_index].point.kpoint;
    let mut re = Matrix::zeros(n, n);
    let mut im = Matrix::zeros(n, n);
    for pair in pairs {
        let mut value = scale
            * 0.5
            * (shell_potential[basis.aos[pair.mu].shell_index]
                + shell_potential[basis.aos[pair.nu].shell_index])
            * pair.moments[0];
        if let Some(pot) = aes {
            value -= bloch_aes_fock_pair_from_moments(pot, pair);
        }
        if value.abs() <= 1.0e-30 {
            continue;
        }
        let phase = bloch_phase(kpoint, pair.offset);
        re[(pair.mu, pair.nu)] += value * phase.cos();
        im[(pair.mu, pair.nu)] += value * phase.sin();
    }
    hermitize_complex_matrix_pair(&mut re, &mut im)?;
    Ok((re, im))
}

/// Add the FROZEN reference spin fold `sigma/2 (V_mu + V_nu) S^x(k)_{mu,nu}`
/// into a per-k complex Fock derivative block.
///
/// This is the geometry derivative of the reference spin-polarization potential
/// at frozen magnetization 窶・the Bloch mirror of the Gamma path's
/// `spin_ref_fold`. It acts on `S^x`, not on `S`.
fn add_spin_reference_fold(
    basis: &BasisSet,
    f_re: &mut Matrix,
    f_im: &mut Matrix,
    overlap_deriv_re: &Matrix,
    overlap_deriv_im: &Matrix,
    reference_spin_potentials: &[f64],
    sign: f64,
) {
    let n = basis.len();
    for mu in 0..n {
        let v_mu = reference_spin_potentials[basis.aos[mu].shell_index];
        for nu in 0..n {
            let v_nu = reference_spin_potentials[basis.aos[nu].shell_index];
            let weight = sign * 0.5 * (v_mu + v_nu);
            if weight == 0.0 {
                continue;
            }
            f_re[(mu, nu)] += weight * overlap_deriv_re[(mu, nu)];
            f_im[(mu, nu)] += weight * overlap_deriv_im[(mu, nu)];
        }
    }
}

/// Add `-sqrt(w_k)` times the label's projection of `F` (`Re[C_i^dag F C_a]` on
/// the `R+` channel, `-Im[...]` on its `R-` partner) for every label of one
/// channel into that channel's slice of the flat RHS.
fn add_channel_rhs_from_fock(
    rhs: &mut [f64],
    problem: &BlochCphfProblem<'_>,
    offset: usize,
    blocks: &[(Matrix, Matrix)],
) -> Result<()> {
    for (idx, label) in problem.labels.iter().enumerate() {
        let point = &problem.points[label.point].point;
        let (re, im) = &blocks[label.point];
        let value = bloch_label_fock_projection(re, im, point, label)?;
        rhs[offset + idx] -= point.kpoint.weight.sqrt() * value;
    }
    Ok(())
}

/// Validate that the two channels describe the same k-point mesh.
fn validate_matching_channels(
    alpha: &BlochCphfProblem<'_>,
    beta: &BlochCphfProblem<'_>,
) -> Result<()> {
    if alpha.points.len() != beta.points.len() {
        return Err(Gfn2Error::InvalidInput(
            "spin-polarized Bloch CPHF: the two channels have different k-point counts".to_string(),
        ));
    }
    for (a, b) in alpha.points.iter().zip(beta.points.iter()) {
        let (ka, kb) = (a.point.kpoint, b.point.kpoint);
        if (ka.weight - kb.weight).abs() > 1.0e-12
            || ka.fractional
                .iter()
                .zip(kb.fractional.iter())
                .any(|(x, y)| (x - y).abs() > 1.0e-12)
        {
            return Err(Gfn2Error::InvalidInput(
                "spin-polarized Bloch CPHF: the two channels are on different k-points".to_string(),
            ));
        }
    }
    Ok(())
}

/// Solve the coupled two-channel Bloch Cartesian CPHF for every Cartesian
/// coordinate.
///
/// `bands.closed_or_common` is the ALPHA channel and `bands.beta` the BETA
/// channel, both with per-spin band occupations in `{0, 1}`.
/// `reference_spin_potentials` is `V = W m` of the converged reference, the
/// same object the spin-polarized SCF folded into the two channel Focks.
#[allow(clippy::too_many_arguments)]
pub(crate) fn solve_spin_bloch_cartesian_cphf(
    system: &PeriodicSystem,
    params: &Gfn2Parameters,
    basis: &BasisSet,
    shell_scc_kernel: &Matrix,
    spin_kernel: &Matrix,
    bands: KPointGradientBands,
    reference_spin_potentials: &[f64],
    coordination_numbers: &[f64],
    ao_options: AoDerivativeOptions,
    cphf_options: CphfOptions,
    derivative_potential: CphfDerivativePotential<'_>,
) -> Result<SpinBlochCphfResult> {
    let _profile = crate::profile::scope("cphf.spin_bloch_cartesian.total");
    let ndim = 3 * system.atoms.len();
    let nshell = basis.shells.len();
    derivative_potential.validate(system, basis)?;
    if reference_spin_potentials.len() != nshell {
        return Err(Gfn2Error::InvalidInput(
            "spin-polarized Bloch CPHF: reference spin potential shell count mismatch".to_string(),
        ));
    }
    if spin_kernel.rows() != nshell || spin_kernel.cols() != nshell {
        return Err(Gfn2Error::InvalidInput(
            "spin-polarized Bloch CPHF: spin kernel shape does not match basis shells".to_string(),
        ));
    }
    let KPointGradientBands {
        closed_or_common: alpha_points,
        beta,
    } = bands;
    let beta_points = beta.ok_or_else(|| {
        Gfn2Error::InvalidInput(
            "spin-polarized Bloch CPHF requires a beta channel; use the closed-shell solver"
                .to_string(),
        )
    })?;
    let problem_a = BlochCphfProblem::build_channel(basis, shell_scc_kernel, alpha_points, 1.0)?;
    let problem_b = BlochCphfProblem::build_channel(basis, shell_scc_kernel, beta_points, 1.0)?;
    validate_matching_channels(&problem_a, &problem_b)?;

    let na = problem_a.len();
    let nb = problem_b.len();
    let mut labels = Vec::with_capacity(na + nb);
    for label in &problem_a.labels {
        labels.push(SpinBlochLabel {
            alpha: true,
            point: label.point,
            occupied: label.occupied,
            virtual_orbital: label.virtual_orbital,
            imaginary: label.imaginary,
        });
    }
    for label in &problem_b.labels {
        labels.push(SpinBlochLabel {
            alpha: false,
            point: label.point,
            occupied: label.occupied,
            virtual_orbital: label.virtual_orbital,
            imaginary: label.imaginary,
        });
    }
    let mut diagonal = Vec::with_capacity(na + nb);
    diagonal.extend_from_slice(&problem_a.diagonal);
    diagonal.extend_from_slice(&problem_b.diagonal);

    // Geometry derivatives. The two channels share `KScfMatrices`, so `S^x(k)`
    // and the spin-independent part of `H^x(k)` are identical and built once.
    let h_matrices = {
        let _profile = crate::profile::scope("cphf.spin_bloch_cartesian.derivative_matrices");
        bloch_cartesian_ao_derivative_matrices(
            system,
            params,
            coordination_numbers,
            ao_options,
            derivative_potential,
            &problem_a,
        )?
    };
    let pairs = build_aes_cphf_pairs(system, basis, ao_options)?;
    let aes_options = derivative_potential.aes_response;
    let aes_kernel_a = aes_options
        .map(|opts| BlochAesCphfKernel::build(system, params, &problem_a, ao_options, opts))
        .transpose()?;
    let aes_kernel_b = aes_options
        .map(|opts| BlochAesCphfKernel::build(system, params, &problem_b, ao_options, opts))
        .transpose()?;

    // ---- right-hand sides ------------------------------------------------
    let mut rhs_vectors: Vec<Vec<f64>> = {
        let _profile = crate::profile::scope("cphf.spin_bloch_cartesian.derivative_rhs");
        let rhs_a = bloch_cartesian_cphf_rhs_vectors(
            system,
            params,
            coordination_numbers,
            ao_options,
            derivative_potential,
            &problem_a,
        )?;
        let rhs_b = bloch_cartesian_cphf_rhs_vectors(
            system,
            params,
            coordination_numbers,
            ao_options,
            derivative_potential,
            &problem_b,
        )?;
        rhs_a
            .into_iter()
            .zip(rhs_b)
            .map(|(a, b)| {
                let mut joined = a;
                joined.extend(b);
                joined
            })
            .collect()
    };
    if rhs_vectors.len() != ndim {
        return Err(Gfn2Error::InvalidInput(
            "spin-polarized Bloch CPHF RHS coordinate count mismatch".to_string(),
        ));
    }

    // Per-coordinate metric sources and the frozen spin fold.
    let mut metric_charges = Vec::with_capacity(ndim);
    let mut metric_spins = Vec::with_capacity(ndim);
    for coord in 0..ndim {
        let derivatives = &h_matrices[coord];
        let metric_a = channel_metric_response(&problem_a, derivatives)?;
        let metric_b = channel_metric_response(&problem_b, derivatives)?;
        // FULL metric shell populations of each channel (`dP_metric . S` plus
        // the explicit `P . S^x`); the charge response is their NEGATIVE sum and
        // the magnetization response their difference.
        let pop_a = bloch_response_shell_charges_from_response(&problem_a, &metric_a, derivatives)?;
        let pop_b = bloch_response_shell_charges_from_response(&problem_b, &metric_b, derivatives)?;
        // `bloch_response_shell_charges_from_response` already returns a CHARGE
        // (negated population), so the total charge is the plain sum and the
        // magnetization is the negated difference.
        let dq: Vec<f64> = (0..nshell).map(|s| pop_a[s] + pop_b[s]).collect();
        let dm: Vec<f64> = (0..nshell).map(|s| -(pop_a[s] - pop_b[s])).collect();
        let v_c = matrix_vector_product(shell_scc_kernel, &dq)?;
        let v_s = matrix_vector_product(spin_kernel, &dm)?;
        // AES source of the metric density: both channels' multipole responses
        // summed (each carries its own `P_sigma . dm/dx`, so the sum is the
        // total `P . dm/dx`).
        let aes_potential = if let Some(opts) = aes_options {
            let ma = bloch_metric_aes_multipoles(
                system,
                &problem_a,
                &pairs,
                coord,
                &metric_a,
                derivatives,
            )?;
            let mb = bloch_metric_aes_multipoles(
                system,
                &problem_b,
                &pairs,
                coord,
                &metric_b,
                derivatives,
            )?;
            let total = add_multipole_vectors(&ma, &mb)?;
            let charged = aes_response_charged_cell(system, opts.charged_cell, &total);
            Some(ewald_aes_potentials(
                system,
                params,
                &total,
                opts.ewald,
                charged,
                opts.damping_cutoff,
            )?)
        } else {
            None
        };
        for (channel_is_alpha, problem, offset) in
            [(true, &problem_a, 0usize), (false, &problem_b, na)]
        {
            let sign = if channel_is_alpha { 1.0 } else { -1.0 };
            let mut blocks = Vec::with_capacity(problem.points.len());
            for point_index in 0..problem.points.len() {
                // Charge fold `-1/2 (v_c + v_c) S`, spin fold
                // `sigma/2 (v_s + v_s) S`, and the AES induced potential.
                let (mut re, mut im) = bloch_shell_potential_block(
                    problem,
                    point_index,
                    &pairs,
                    &v_c,
                    -1.0,
                    aes_potential.as_ref(),
                )?;
                let (sre, sim) = bloch_shell_potential_block(
                    problem,
                    point_index,
                    &pairs,
                    &v_s,
                    sign,
                    None,
                )?;
                for idx in 0..re.as_slice().len() {
                    re.as_mut_slice()[idx] += sre.as_slice()[idx];
                    im.as_mut_slice()[idx] += sim.as_slice()[idx];
                }
                // Frozen reference spin fold against S^x.
                let mats = &derivatives[point_index];
                add_spin_reference_fold(
                    basis,
                    &mut re,
                    &mut im,
                    &mats.overlap_deriv_re,
                    &mats.overlap_deriv_im,
                    reference_spin_potentials,
                    sign,
                );
                blocks.push((re, im));
            }
            add_channel_rhs_from_fock(&mut rhs_vectors[coord], problem, offset, &blocks)?;
        }
        metric_charges.push(dq);
        metric_spins.push(dm);
    }

    // ---- the coupled operator -------------------------------------------
    let sigma = |u: &[f64]| -> Result<Vec<f64>> {
        let mut out: Vec<f64> = diagonal
            .iter()
            .zip(u.iter())
            .map(|(&gap, &amp)| gap * amp)
            .collect();
        // Population response of each channel from the transition charges. The
        // stored charges are NEGATED populations, so negate back.
        let mut dpop_a = vec![0.0_f64; nshell];
        let mut dpop_b = vec![0.0_f64; nshell];
        for (idx, q) in problem_a.transition_shell_charges.iter().enumerate() {
            let amp = u[idx];
            if amp == 0.0 {
                continue;
            }
            for s in 0..nshell {
                dpop_a[s] -= amp * q[s];
            }
        }
        for (idx, q) in problem_b.transition_shell_charges.iter().enumerate() {
            let amp = u[na + idx];
            if amp == 0.0 {
                continue;
            }
            for s in 0..nshell {
                dpop_b[s] -= amp * q[s];
            }
        }
        let dq: Vec<f64> = (0..nshell).map(|s| -(dpop_a[s] + dpop_b[s])).collect();
        let dm: Vec<f64> = (0..nshell).map(|s| dpop_a[s] - dpop_b[s]).collect();
        let v_c = matrix_vector_product(shell_scc_kernel, &dq)?;
        let v_s = matrix_vector_product(spin_kernel, &dm)?;
        for (channel_is_alpha, problem, offset) in
            [(true, &problem_a, 0usize), (false, &problem_b, na)]
        {
            let sign = if channel_is_alpha { 1.0 } else { -1.0 };
            for (idx, q) in problem.transition_shell_charges.iter().enumerate() {
                let mut coupling = 0.0;
                for s in 0..nshell {
                    // `q` is the negated population projection, so the sign of
                    // the charge fold flips with it.
                    coupling += -q[s] * (-0.5 * v_c[s] + sign * 0.5 * v_s[s]);
                }
                out[offset + idx] += coupling;
            }
        }
        // AES: the induced multipole response is the SUM over channels, and the
        // resulting potential enters both channel Focks identically.
        if let (Some(ka), Some(kb)) = (aes_kernel_a.as_ref(), aes_kernel_b.as_ref()) {
            let induced_a = ka.induced_response_multipoles(&u[..na])?;
            let induced_b = kb.induced_response_multipoles(&u[na..])?;
            let induced = add_multipole_vectors(&induced_a, &induced_b)?;
            let opts = aes_options.expect("AES kernels imply AES options");
            let charged = aes_response_charged_cell(system, opts.charged_cell, &induced);
            let potential = ewald_aes_potentials(
                system,
                params,
                &induced,
                opts.ewald,
                charged,
                opts.damping_cutoff,
            )?;
            for (problem, offset) in [(&problem_a, 0usize), (&problem_b, na)] {
                let mut blocks = Vec::with_capacity(problem.points.len());
                for point_index in 0..problem.points.len() {
                    blocks.push(bloch_shell_potential_block(
                        problem,
                        point_index,
                        &pairs,
                        &vec![0.0_f64; nshell],
                        0.0,
                        Some(&potential),
                    )?);
                }
                for (idx, label) in problem.labels.iter().enumerate() {
                    let point = &problem.points[label.point].point;
                    let (re, im) = &blocks[label.point];
                    let value = bloch_label_fock_projection(re, im, point, label)?;
                    out[offset + idx] += point.kpoint.weight.sqrt() * value;
                }
            }
        }
        Ok(out)
    };

    // ---- solve -----------------------------------------------------------
    let mut solutions = Vec::with_capacity(ndim);
    let mut converged = true;
    let mut max_residual_norm = 0.0_f64;
    {
        let _profile = crate::profile::scope("cphf.spin_bloch_cartesian.solve_columns");
        for rhs in &rhs_vectors {
            let solution =
                solve_cphf_preconditioned(&sigma, rhs, &diagonal, cphf_options.tol, cphf_options.max_iter)?;
            converged &= solution.converged;
            max_residual_norm = max_residual_norm.max(solution.residual_norm);
            solutions.push(solution);
        }
    }

    // ---- full responses --------------------------------------------------
    let mut charge_responses = Vec::with_capacity(ndim);
    let mut spin_responses = Vec::with_capacity(ndim);
    let mut aes_multipole_responses = Vec::with_capacity(if aes_options.is_some() { ndim } else { 0 });
    let mut ao_responses: Vec<KPointAoResponse> = Vec::with_capacity(ndim);
    for coord in 0..ndim {
        let derivatives = &h_matrices[coord];
        // PER-CHANNEL geometric perturbation. `add_bloch_occupied_metric_response`
        // folds `h^x` into the ENERGY-WEIGHTED half, and a channel's `h^x` is the
        // common one PLUS the frozen reference spin fold, `+` on alpha and `-` on
        // beta — the same term `cphf::spin_gamma` adds by hand before its metric
        // fold. Only the right-hand side carried it here before, which was
        // invisible while nothing read `energy_weighted`: the DENSITY half
        // depends on `S^x` alone and is untouched by it.
        let channel_derivatives = |sign: f64| -> Vec<BlochAoDerivativeMatrices> {
            derivatives
                .iter()
                .map(|m| {
                    let mut out = m.clone();
                    add_spin_reference_fold(
                        basis,
                        &mut out.h0_deriv_re,
                        &mut out.h0_deriv_im,
                        &m.overlap_deriv_re,
                        &m.overlap_deriv_im,
                        reference_spin_potentials,
                        sign,
                    );
                    out
                })
                .collect()
        };
        let derivatives_a = channel_derivatives(1.0);
        let derivatives_b = channel_derivatives(-1.0);
        let u = &solutions[coord].amplitudes;
        let mut response_a = bloch_response_density(&problem_a, &u[..na])?;
        add_bloch_occupied_metric_response(&mut response_a, &problem_a, &derivatives_a)?;
        let mut response_b = bloch_response_density(&problem_b, &u[na..])?;
        add_bloch_occupied_metric_response(&mut response_b, &problem_b, &derivatives_b)?;
        let q_a = bloch_response_shell_charges_from_response(&problem_a, &response_a, derivatives)?;
        let q_b = bloch_response_shell_charges_from_response(&problem_b, &response_b, derivatives)?;
        let dq: Vec<f64> = (0..nshell).map(|s| q_a[s] + q_b[s]).collect();
        let dm: Vec<f64> = (0..nshell).map(|s| -(q_a[s] - q_b[s])).collect();
        charge_responses.push(dq.clone());
        spin_responses.push(dm.clone());
        if aes_options.is_some() {
            let ma = bloch_metric_aes_multipoles(
                system,
                &problem_a,
                &pairs,
                coord,
                &response_a,
                derivatives,
            )?;
            let mb = bloch_metric_aes_multipoles(
                system,
                &problem_b,
                &pairs,
                coord,
                &response_b,
                derivatives,
            )?;
            aes_multipole_responses.push(add_multipole_vectors(&ma, &mb)?);
        }

        // ---- the energy-weighted response-Fock folds ---------------------
        // The occupied-metric half is already in `response_*` (the metric call
        // fills BOTH halves). What is left is the fold of the RESPONSE Fock:
        // charge `-1/2 (v_c+v_c) S` on both channels, spin `+/- 1/2 (v_s+v_s) S`
        // per channel, and the spin-INDEPENDENT AES response Fock.
        let v_charge = matrix_vector_product(shell_scc_kernel, &dq)?;
        let v_spin = matrix_vector_product(spin_kernel, &dm)?;
        for (problem, response, sign, aes_kernel) in [
            (&problem_a, &mut response_a, 1.0_f64, aes_kernel_a.as_ref()),
            (&problem_b, &mut response_b, -1.0_f64, aes_kernel_b.as_ref()),
        ] {
            add_bloch_shell_potential_energy_weighted(response, problem, &v_charge, -1.0)?;
            add_bloch_shell_potential_energy_weighted(response, problem, &v_spin, sign)?;
            if let Some(kernel) = aes_kernel {
                add_bloch_aes_response_fock_energy_weighted(
                    response,
                    problem,
                    kernel,
                    &aes_multipole_responses[coord],
                )?;
            }
        }
        // The SPIN density response, `dP_alpha - dP_beta`. Nothing filled it
        // before: `bloch_response_density` leaves it zero and the two channels
        // were only ever SUMMED, so `KPointAoResponse::pair_contraction`'s
        // `spin_density` came back identically zero for every open-shell
        // reference. It vanishes in the closed-shell limit (identical
        // channels), which is why the reduction pin cannot see it.
        // Built BEFORE the channels are summed, from each channel's own
        // density half.
        let spin_density: Vec<(Matrix, Matrix)> = response_a
            .points
            .iter()
            .zip(response_b.points.iter())
            .map(|(pa, pb)| {
                let sub = |x: &Matrix, y: &Matrix| {
                    let mut out = x.clone();
                    for (d, s) in out.as_mut_slice().iter_mut().zip(y.as_slice()) {
                        *d -= *s;
                    }
                    out
                };
                (
                    sub(&pa.density_re, &pb.density_re),
                    sub(&pa.density_im, &pb.density_im),
                )
            })
            .collect();
        let mut total = response_a;
        add_kpoint_ao_responses(&mut total, &response_b)?;
        for (p, (re, im)) in total.points.iter_mut().zip(spin_density) {
            p.spin_density_re = re;
            p.spin_density_im = im;
        }
        ao_responses.push(total);
    }

    Ok(SpinBlochCphfResult {
        labels,
        solutions,
        charge_responses,
        spin_responses,
        aes_multipole_responses,
        ao_responses,
        converged,
        max_residual_norm,
    })
}

/// `dst += src`, block by block, on every per-k piece of an AO response.
fn add_kpoint_ao_responses(dst: &mut KPointAoResponse, src: &KPointAoResponse) -> Result<()> {
    if dst.points.len() != src.points.len() {
        return Err(Gfn2Error::InvalidInput(
            "Bloch AO response point count mismatch while summing spin channels".to_string(),
        ));
    }
    for (d, s) in dst.points.iter_mut().zip(src.points.iter()) {
        for (a, b) in [
            (&mut d.density_re, &s.density_re),
            (&mut d.density_im, &s.density_im),
            (&mut d.spin_density_re, &s.spin_density_re),
            (&mut d.spin_density_im, &s.spin_density_im),
            (&mut d.energy_weighted_re, &s.energy_weighted_re),
            (&mut d.energy_weighted_im, &s.energy_weighted_im),
        ] {
            for (x, y) in a.as_mut_slice().iter_mut().zip(b.as_slice()) {
                *x += *y;
            }
        }
    }
    Ok(())
}

/// DIRECT per-channel band-gap derivatives `d(eps_a^sigma(k) - eps_i^sigma(k))/dR`
/// for a spin-polarized k-point reference 窶・the two-channel mirror of
/// `bloch_band_gap_gradients_for_labels`, and the AES-complete replacement for
/// the historical Z-vector assembly the spin-polarized k-point TD-GFN2 gradient
/// used to fall back to.
///
/// One coupled two-channel Bloch CPHF solve, then per coordinate the perturbed
/// per-channel Fock is reconstructed as
///
/// ```text
/// F^x_sigma(k) = h^x(k)                                (explicit, spin-independent)
///              + sigma/2 (V_mu + V_nu) S^x(k)          (frozen reference spin fold)
///              - 1/2 (v_c,mu + v_c,nu) S(k)            (charge response, v_c = K dq)
///              + sigma/2 (v_s,mu + v_s,nu) S(k)        (spin response,   v_s = W dm)
///              + F_aes[V(M^x)](k)                      (AES induced response)
/// ```
///
/// and `d eps_p^sigma = Re[C_p^dag F^x_sigma C_p] - eps_p Re[C_p^dag S^x C_p]`.
///
/// `labels` are `(is_alpha, k_index, occupied_band, virtual_band)`, where
/// `k_index` indexes the shared k-point list (both channels are on the same
/// mesh). `coupling`, when supplied, is `(tda_amplitudes over labels,
/// K . Q transition potential per shell)` and adds the per-coordinate
/// transition-charge RESPONSE `dQ . (K Q)`, assembled per channel from that
/// channel's CPHF orbital rotations.
#[allow(clippy::too_many_arguments)]
pub(crate) fn spin_bloch_band_gap_gradients_for_labels(
    system: &PeriodicSystem,
    params: &Gfn2Parameters,
    basis: &BasisSet,
    shell_scc_kernel: &Matrix,
    spin_kernel: &Matrix,
    bands: KPointGradientBands,
    reference_spin_potentials: &[f64],
    coordination_numbers: &[f64],
    ao_options: AoDerivativeOptions,
    cphf_options: CphfOptions,
    derivative_potential: CphfDerivativePotential<'_>,
    labels: &[(bool, usize, usize, usize)],
    coupling: Option<(&[f64], &[f64])>,
) -> Result<(Vec<Vec<f64>>, Vec<f64>)> {
    let _profile = crate::profile::scope("cphf.spin_bloch_band_gap_gradients.total");
    let ndim = 3 * system.atoms.len();
    let nshell = basis.shells.len();
    let problem_bands = bands.clone();
    let result = solve_spin_bloch_cartesian_cphf(
        system,
        params,
        basis,
        shell_scc_kernel,
        spin_kernel,
        bands,
        reference_spin_potentials,
        coordination_numbers,
        ao_options,
        cphf_options,
        derivative_potential,
    )?;
    if !result.converged {
        return Err(Gfn2Error::InvalidInput(format!(
            "spin-polarized Bloch band-gap CPHF did not converge; residual {:.3e}",
            result.max_residual_norm
        )));
    }
    let KPointGradientBands {
        closed_or_common: alpha_points,
        beta,
    } = problem_bands;
    let beta_points = beta.ok_or_else(|| {
        Gfn2Error::InvalidInput("spin-polarized Bloch band-gap gradients need a beta channel".to_string())
    })?;
    let problem_a = BlochCphfProblem::build_channel(basis, shell_scc_kernel, alpha_points, 1.0)?;
    let problem_b = BlochCphfProblem::build_channel(basis, shell_scc_kernel, beta_points, 1.0)?;
    let h_matrices = bloch_cartesian_ao_derivative_matrices(
        system,
        params,
        coordination_numbers,
        ao_options,
        derivative_potential,
        &problem_a,
    )?;
    let pairs = build_aes_cphf_pairs(system, basis, ao_options)?;
    for &(is_alpha, pt, occ, virt) in labels {
        let problem = if is_alpha { &problem_a } else { &problem_b };
        let Some(point) = problem.points.get(pt) else {
            return Err(Gfn2Error::InvalidInput(format!(
                "spin band-gap label references k-point {pt} but only {} exist",
                problem.points.len()
            )));
        };
        if occ >= point.point.bands.len() || virt >= point.point.bands.len() {
            return Err(Gfn2Error::InvalidInput(
                "spin band-gap label band index out of range".to_string(),
            ));
        }
    }
    if let Some((t, potential)) = coupling {
        if t.len() != labels.len() || potential.len() != nshell {
            return Err(Gfn2Error::InvalidInput(
                "spin band-gap coupling request dimension mismatch".to_string(),
            ));
        }
    }
    let mut out = Vec::with_capacity(ndim);
    let mut coupling_out = Vec::with_capacity(ndim);
    for coord in 0..ndim {
        let derivatives = &h_matrices[coord];
        let v_c = matrix_vector_product(shell_scc_kernel, &result.charge_responses[coord])?;
        let v_s = matrix_vector_product(spin_kernel, &result.spin_responses[coord])?;
        let aes_potential = if let Some(opts) = derivative_potential.aes_response {
            let multipoles = &result.aes_multipole_responses[coord];
            let charged = aes_response_charged_cell(system, opts.charged_cell, multipoles);
            Some(ewald_aes_potentials(
                system,
                params,
                multipoles,
                opts.ewald,
                charged,
                opts.damping_cutoff,
            )?)
        } else {
            None
        };
        let mut per_label = vec![0.0_f64; labels.len()];
        for (channel_is_alpha, problem) in [(true, &problem_a), (false, &problem_b)] {
            let sign = if channel_is_alpha { 1.0 } else { -1.0 };
            for (point_idx, point) in problem.points.iter().enumerate() {
                if !labels
                    .iter()
                    .any(|&(is_alpha, pt, _, _)| is_alpha == channel_is_alpha && pt == point_idx)
                {
                    continue;
                }
                let mats = &derivatives[point_idx];
                let (mut f_re, mut f_im) = bloch_shell_potential_block(
                    problem,
                    point_idx,
                    &pairs,
                    &v_c,
                    -1.0,
                    aes_potential.as_ref(),
                )?;
                let (sre, sim) =
                    bloch_shell_potential_block(problem, point_idx, &pairs, &v_s, sign, None)?;
                for idx in 0..f_re.as_slice().len() {
                    f_re.as_mut_slice()[idx] += sre.as_slice()[idx] + mats.h0_deriv_re.as_slice()[idx];
                    f_im.as_mut_slice()[idx] += sim.as_slice()[idx] + mats.h0_deriv_im.as_slice()[idx];
                }
                add_spin_reference_fold(
                    basis,
                    &mut f_re,
                    &mut f_im,
                    &mats.overlap_deriv_re,
                    &mats.overlap_deriv_im,
                    reference_spin_potentials,
                    sign,
                );
                for (label_idx, &(is_alpha, pt, occ, virt)) in labels.iter().enumerate() {
                    if is_alpha != channel_is_alpha || pt != point_idx {
                        continue;
                    }
                    let bands_at = &point.point.bands;
                    let (fa, _) = bloch_complex_mo_matrix_element(
                        &f_re,
                        &f_im,
                        &bands_at[virt],
                        &bands_at[virt],
                    )?;
                    let (fi, _) = bloch_complex_mo_matrix_element(
                        &f_re,
                        &f_im,
                        &bands_at[occ],
                        &bands_at[occ],
                    )?;
                    let (sa, _) = bloch_complex_mo_matrix_element(
                        &mats.overlap_deriv_re,
                        &mats.overlap_deriv_im,
                        &bands_at[virt],
                        &bands_at[virt],
                    )?;
                    let (si, _) = bloch_complex_mo_matrix_element(
                        &mats.overlap_deriv_re,
                        &mats.overlap_deriv_im,
                        &bands_at[occ],
                        &bands_at[occ],
                    )?;
                    let ea = bands_at[virt].energy;
                    let ei = bands_at[occ].energy;
                    per_label[label_idx] = (fa - ea * sa) - (fi - ei * si);
                }
            }
        }
        out.push(per_label);

        // ---- transition-charge response of the TDA coupling ---------------
        let Some((t_amplitudes, transition_potential)) = coupling else {
            coupling_out.push(0.0);
            continue;
        };
        let mut dq_total = vec![0.0_f64; nshell];
        for (channel_is_alpha, problem) in [(true, &problem_a), (false, &problem_b)] {
            for (point_idx, point) in problem.points.iter().enumerate() {
                if !labels
                    .iter()
                    .zip(t_amplitudes.iter())
                    .any(|(&(is_alpha, pt, _, _), &t)| {
                        is_alpha == channel_is_alpha && pt == point_idx && t != 0.0
                    })
                {
                    continue;
                }
                let bands_at = &point.point.bands;
                let nmo = bands_at.len();
                let mats = &derivatives[point_idx];
                let mut smo_re = Matrix::zeros(nmo, nmo);
                let mut smo_im = Matrix::zeros(nmo, nmo);
                for p in 0..nmo {
                    for q in 0..nmo {
                        let (re, im) = bloch_complex_mo_matrix_element(
                            &mats.overlap_deriv_re,
                            &mats.overlap_deriv_im,
                            &bands_at[p],
                            &bands_at[q],
                        )?;
                        smo_re[(p, q)] = re;
                        smo_im[(p, q)] = im;
                    }
                }
                let mut u_re = Matrix::zeros(nmo, nmo);
                let mut u_im = Matrix::zeros(nmo, nmo);
                for p in 0..nmo {
                    for q in 0..nmo {
                        u_re[(p, q)] = -0.5 * smo_re[(p, q)];
                        u_im[(p, q)] = -0.5 * smo_im[(p, q)];
                    }
                }
                let weight_sqrt = point.point.kpoint.weight.sqrt();
                // Index the FLAT solution by the result's own labels, so the
                // channel/point/band bookkeeping comes from one place instead of
                // being re-derived from the per-channel problem ordering. The
                // `R+`/`R-` pair of one `(i, a)` is the real and imaginary part
                // of ONE complex rotation `U_ai`, so the occ->virt block is
                // cleared, then filled by both labels, and only then is the
                // occ<-virt partner derived from it.
                for cphf_label in result.labels.iter() {
                    if cphf_label.alpha != channel_is_alpha || cphf_label.point != point_idx {
                        continue;
                    }
                    let (i, a) = (cphf_label.occupied, cphf_label.virtual_orbital);
                    u_re[(a, i)] = 0.0;
                    u_im[(a, i)] = 0.0;
                }
                for (flat_idx, cphf_label) in result.labels.iter().enumerate() {
                    if cphf_label.alpha != channel_is_alpha || cphf_label.point != point_idx {
                        continue;
                    }
                    let u_value =
                        result.solutions[coord].amplitudes[flat_idx] / weight_sqrt.max(1.0e-14);
                    let (i, a) = (cphf_label.occupied, cphf_label.virtual_orbital);
                    if cphf_label.imaginary {
                        u_im[(a, i)] = u_value;
                    } else {
                        u_re[(a, i)] = u_value;
                    }
                }
                // Differentiated orthonormality: U_ia = -conj(U_ai) - S^x_ia.
                for cphf_label in result.labels.iter() {
                    if cphf_label.alpha != channel_is_alpha || cphf_label.point != point_idx {
                        continue;
                    }
                    let (i, a) = (cphf_label.occupied, cphf_label.virtual_orbital);
                    u_re[(i, a)] = -u_re[(a, i)] - smo_re[(i, a)];
                    u_im[(i, a)] = u_im[(a, i)] - smo_im[(i, a)];
                }
                let mut needed: Vec<usize> = Vec::new();
                for (&(is_alpha, pt, occ, virt), &t) in labels.iter().zip(t_amplitudes.iter()) {
                    if is_alpha == channel_is_alpha && pt == point_idx && t != 0.0 {
                        if !needed.contains(&occ) {
                            needed.push(occ);
                        }
                        if !needed.contains(&virt) {
                            needed.push(virt);
                        }
                    }
                }
                let n = basis.len();
                let mut dc: std::collections::HashMap<usize, (Vec<f64>, Vec<f64>)> =
                    std::collections::HashMap::new();
                for &p in &needed {
                    let mut re = vec![0.0_f64; n];
                    let mut im = vec![0.0_f64; n];
                    for q in 0..nmo {
                        let (ur, ui) = (u_re[(q, p)], u_im[(q, p)]);
                        if ur == 0.0 && ui == 0.0 {
                            continue;
                        }
                        let cq = &bands_at[q];
                        for mu in 0..n {
                            re[mu] += cq.coeff_re[mu] * ur - cq.coeff_im[mu] * ui;
                            im[mu] += cq.coeff_re[mu] * ui + cq.coeff_im[mu] * ur;
                        }
                    }
                    dc.insert(p, (re, im));
                }
                let s_block = &point.point.matrices.overlap;
                for (&(is_alpha, pt, occ, virt), &t) in labels.iter().zip(t_amplitudes.iter()) {
                    if is_alpha != channel_is_alpha || pt != point_idx || t == 0.0 {
                        continue;
                    }
                    let ci = &bands_at[occ];
                    let ca = &bands_at[virt];
                    let (dci_re, dci_im) = dc.get(&occ).expect("dc occupied");
                    let (dca_re, dca_im) = dc.get(&virt).expect("dc virtual");
                    let (sca_re, sca_im) =
                        bloch_complex_matvec(&s_block.re, &s_block.im, &ca.coeff_re, &ca.coeff_im)?;
                    let (sci_re, sci_im) =
                        bloch_complex_matvec(&s_block.re, &s_block.im, &ci.coeff_re, &ci.coeff_im)?;
                    let (sdca_re, sdca_im) =
                        bloch_complex_matvec(&s_block.re, &s_block.im, dca_re, dca_im)?;
                    let (sdci_re, sdci_im) =
                        bloch_complex_matvec(&s_block.re, &s_block.im, dci_re, dci_im)?;
                    let (dsca_re, dsca_im) = bloch_complex_matvec(
                        &mats.overlap_deriv_re,
                        &mats.overlap_deriv_im,
                        &ca.coeff_re,
                        &ca.coeff_im,
                    )?;
                    let (dsci_re, dsci_im) = bloch_complex_matvec(
                        &mats.overlap_deriv_re,
                        &mats.overlap_deriv_im,
                        &ci.coeff_re,
                        &ci.coeff_im,
                    )?;
                    let scale = t * weight_sqrt;
                    for (shell_idx, shell) in basis.shells.iter().enumerate() {
                        let end = shell.first_ao + shell.nao;
                        let mut dq = 0.0;
                        for mu in shell.first_ao..end {
                            dq += dci_re[mu] * sca_re[mu] + dci_im[mu] * sca_im[mu];
                            dq += ci.coeff_re[mu] * (dsca_re[mu] + sdca_re[mu])
                                + ci.coeff_im[mu] * (dsca_im[mu] + sdca_im[mu]);
                            dq += dca_re[mu] * sci_re[mu] + dca_im[mu] * sci_im[mu];
                            dq += ca.coeff_re[mu] * (dsci_re[mu] + sdci_re[mu])
                                + ca.coeff_im[mu] * (dsci_im[mu] + sdci_im[mu]);
                        }
                        dq_total[shell_idx] += scale * dq;
                    }
                }
            }
        }
        let mut value = 0.0;
        for (shell_idx, &dq) in dq_total.iter().enumerate() {
            value += dq * transition_potential[shell_idx];
        }
        coupling_out.push(value);
    }
    Ok((out, coupling_out))
}
