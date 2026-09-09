// SPDX-License-Identifier: GPL-3.0-or-later
//! Gamma-point Cartesian CPHF response solves, for both integer occupations
//! and the self-consistent finite-temperature (Mermin) path.

use crate::aes::ewald_aes_potentials;
use crate::basis::BasisSet;
use crate::error::{Gfn2Error, Result};
use crate::integrals::contracted_pair_with_derivatives;
use crate::linalg::{matrix_vector_product, Matrix};
use crate::math::Vec3;
use crate::model::ChargedCellTreatment;
use crate::multipole::AtomicMultipole;
use crate::params::Gfn2Parameters;
use crate::system::PeriodicSystem;

use super::rhs_gamma::{
    cphf_column_worker_count, gamma_cartesian_ao_derivative_matrices,
    gamma_cartesian_cphf_rhs_vectors,
};
use super::solver::{
    add_occupied_metric_density_response, add_occupied_metric_energy_weighted_response,
    assemble_hessian_pulay_response, assemble_hessian_response_from_rhs, build_dense_cphf_operator,
    cphf_matvec_precomputed, cphf_rhs_vector, response_density, response_energy_weighted_density,
    solve_cphf_dense, solve_cphf_preconditioned, solve_dense_linear_system,
    transition_shell_charges,
};
use super::{
    aes_response_fock_matrix, component, finalize_transition_multipoles, symmetrize_real_matrix,
    weight_difference_quotient, weighted_energy_difference_quotient, zero_multipoles, AesCphfPair,
    AoDerivativeMatrices, AoDerivativeOptions, CphfAesResponseOptions, CphfDerivativePotential,
    CphfOptions, CphfSolution, CphfSpace, GammaAesCphfKernel, GammaCartesianCphfResult,
    OccupationScale,
};

#[allow(clippy::too_many_arguments)]
pub fn solve_gamma_cartesian_cphf_response(
    system: &PeriodicSystem,
    params: &Gfn2Parameters,
    basis: &BasisSet,
    shell_scc_kernel: &Matrix,
    mos: &Matrix,
    orbital_energies: &[f64],
    occupations: &[f64],
    overlap: &Matrix,
    coordination_numbers: &[f64],
    ao_derivative_options: AoDerivativeOptions,
    cphf_options: CphfOptions,
) -> Result<GammaCartesianCphfResult> {
    solve_gamma_cartesian_cphf_response_impl(
        system,
        params,
        basis,
        shell_scc_kernel,
        mos,
        orbital_energies,
        occupations,
        overlap,
        coordination_numbers,
        ao_derivative_options,
        cphf_options,
        CphfDerivativePotential::default(),
        true,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn solve_gamma_cartesian_cphf_hessian_response(
    system: &PeriodicSystem,
    params: &Gfn2Parameters,
    basis: &BasisSet,
    shell_scc_kernel: &Matrix,
    mos: &Matrix,
    orbital_energies: &[f64],
    occupations: &[f64],
    overlap: &Matrix,
    coordination_numbers: &[f64],
    ao_derivative_options: AoDerivativeOptions,
    cphf_options: CphfOptions,
    derivative_potential: CphfDerivativePotential<'_>,
) -> Result<GammaCartesianCphfResult> {
    solve_gamma_cartesian_cphf_response_impl(
        system,
        params,
        basis,
        shell_scc_kernel,
        mos,
        orbital_energies,
        occupations,
        overlap,
        coordination_numbers,
        ao_derivative_options,
        cphf_options,
        derivative_potential,
        true,
    )
}

/// Response densities for ARBITRARY (non-geometric) first-order
/// perturbations of the Gamma closed-shell SCF.
///
/// The CPHF operator is a property of the converged reference, not of what
/// perturbs it: this shares the orbital-gap diagonal, the transition
/// shell charges, the SCC/third-order/D4 kernel fold and the AES induced
/// response operator with
/// [`solve_gamma_cartesian_cphf_response_impl`], and differs ONLY in where
/// the right-hand side comes from — here the caller supplies the perturbed
/// one-electron operator `dH` and overlap derivative `dS` directly.
///
/// This is what a PARAMETER-direction response needs (the NN-xTB analytic
/// Hessian differentiates with respect to the network's parameter shifts):
/// for every head class except `shell.exp` the basis does not move, so
/// `dS = 0` and the perturbation is the pure `dH0/d theta` operator.
///
/// Returns `(density_responses, energy_weighted_density_responses)` in the
/// order the perturbations were supplied, with the SAME conventions the
/// geometric solver uses (`response_density` /
/// `response_energy_weighted_density`, i.e. the ORBITAL response only).
///
/// # This entry point is INCOMPLETE for a non-zero overlap perturbation
///
/// With `dS != 0` the occupied metric contributes a density of its own,
/// `P^m = -C_occ (C^T dS C)_oo C_occ^T`, and that density is NOT just something
/// to add to the answer afterwards:
///
/// 1. `P^m` changes the Mulliken shell charges (and, with AES on, the CAMM
///    multipoles), so the kernel's response to it is a CONSTANT of the linear
///    problem and belongs in the RIGHT-HAND SIDE. This function does not put it
///    there; the geometric path does, in [`add_gamma_metric_scc_rhs`] and
///    [`add_gamma_metric_aes_rhs`].
/// 2. The returned `dP` has no occupied-metric part, and the returned `dW` is
///    missing BOTH its occupied-metric part and its kernel response-Fock half
///    (the geometric path adds all three in `compute_response`).
///
/// Measured on the one NN-xTB head that moves the basis (`shell.exp`), leaving
/// these out costs `|dP - FD| = 3.5e-4` and `|dW - FD| = 2.1e-3`; supplying them
/// brings both to ~1e-10.
///
/// [`solve_gamma_parameter_cphf_relaxed_response`] is the complete version.
/// This one is kept unchanged because its current caller compensates for the
/// gap itself; a NEW caller with `dS != 0` should use the relaxed entry point.
#[allow(clippy::too_many_arguments)]
pub(crate) fn solve_gamma_parameter_cphf_response(
    system: &PeriodicSystem,
    params: &Gfn2Parameters,
    basis: &BasisSet,
    shell_scc_kernel: &Matrix,
    mos: &Matrix,
    orbital_energies: &[f64],
    occupations: &[f64],
    overlap: &Matrix,
    ao_derivative_options: AoDerivativeOptions,
    cphf_options: CphfOptions,
    aes_response: Option<CphfAesResponseOptions>,
    perturbations: &[(Matrix, Matrix)],
) -> Result<(Vec<Matrix>, Vec<Matrix>)> {
    let _profile = crate::profile::scope("cphf.gamma_parameter.total");
    let space = CphfSpace::from_occupations(occupations)?;
    let orbital_gaps = space
        .pairs
        .iter()
        .map(|&(i, a)| orbital_energies[a] - orbital_energies[i])
        .collect::<Vec<_>>();
    let transition = transition_shell_charges(basis, mos, occupations, overlap)?;
    let aes_kernel = if let Some(aes_options) = aes_response {
        Some(GammaAesCphfKernel::build(
            system,
            params,
            basis,
            mos,
            occupations,
            &space,
            ao_derivative_options,
            aes_options,
        )?)
    } else {
        None
    };
    let mut densities = Vec::with_capacity(perturbations.len());
    let mut weighted = Vec::with_capacity(perturbations.len());
    for (h_deriv, s_deriv) in perturbations {
        let rhs = cphf_rhs_vector(
            basis,
            mos,
            occupations,
            h_deriv,
            s_deriv,
            orbital_energies,
        )?;
        let solution = solve_cphf_preconditioned(
            |u| {
                cphf_matvec_precomputed(
                    shell_scc_kernel,
                    &orbital_gaps,
                    &transition,
                    aes_kernel.as_ref(),
                    u,
                )
            },
            &rhs,
            &orbital_gaps,
            cphf_options.tol,
            cphf_options.max_iter,
        )?;
        if !solution.converged {
            return Err(Gfn2Error::InvalidInput(format!(
                "parameter-direction CPHF did not converge; residual {:.3e}",
                solution.residual_norm
            )));
        }
        densities.push(response_density(mos, occupations, &solution.amplitudes)?);
        weighted.push(response_energy_weighted_density(
            mos,
            occupations,
            orbital_energies,
            &solution.amplitudes,
        )?);
    }
    Ok((densities, weighted))
}

/// Parameter-direction response with the FULL relaxation the geometric solver
/// performs — the complete counterpart of
/// [`solve_gamma_parameter_cphf_response`].
///
/// For each supplied perturbation `(dH, dS)` this reproduces, term for term,
/// what `solve_gamma_cartesian_cphf_response_impl` does for a Cartesian
/// direction:
///
/// * the explicit right-hand side from `(dH, dS)`;
/// * PLUS the metric-induced kernel response — the occupied-metric density
///   `P^m` from `dS` fed through the Mulliken shell charges and the SCC
///   (+third-order +D4) kernel, and, with AES active, through the induced
///   multipoles (`add_gamma_metric_scc_rhs` / `add_gamma_metric_aes_rhs`);
/// * a returned `dP` that carries its occupied-metric part;
/// * a returned `dW` that carries its occupied-metric part AND the kernel
///   response-Fock half.
///
/// `dW` deliberately EXCLUDES the AES induced-multipole response Fock, exactly
/// as the geometric solver's `dW` does — the Hessian assembly folds that in per
/// column via `hessian::add_gamma_response_fock_energy_weighted`, and a
/// parameter-direction consumer must do the same if it needs it.
///
/// LIMITATION, and the one thing the caller still owns: the AES metric
/// multipoles built here are only the `P^m . m` half. The explicit
/// `P . dm/d theta` half exists only for a perturbation that moves the BASIS
/// (of the NN-xTB heads, only `shell.exp`), and its moment-integral derivatives
/// are not derivable from `(dH, dS)`. Such a caller must fold that term into
/// the `dH` it supplies, which is what the geometric path's `coord`-indexed
/// `gamma_metric_aes_multipoles` branch does with `dm/dx`.
#[allow(clippy::too_many_arguments)]
pub fn solve_gamma_parameter_cphf_relaxed_response(
    system: &PeriodicSystem,
    params: &Gfn2Parameters,
    basis: &BasisSet,
    shell_scc_kernel: &Matrix,
    mos: &Matrix,
    orbital_energies: &[f64],
    occupations: &[f64],
    overlap: &Matrix,
    ao_derivative_options: AoDerivativeOptions,
    cphf_options: CphfOptions,
    aes_response: Option<CphfAesResponseOptions>,
    perturbations: &[(Matrix, Matrix)],
) -> Result<(Vec<Matrix>, Vec<Matrix>)> {
    let _profile = crate::profile::scope("cphf.gamma_parameter_relaxed.total");
    let n = basis.len();
    let space = CphfSpace::from_occupations(occupations)?;
    let orbital_gaps = space
        .pairs
        .iter()
        .map(|&(i, a)| orbital_energies[a] - orbital_energies[i])
        .collect::<Vec<_>>();
    let transition = transition_shell_charges(basis, mos, occupations, overlap)?;
    let aes_kernel = if let Some(aes_options) = aes_response {
        Some(GammaAesCphfKernel::build(
            system,
            params,
            basis,
            mos,
            occupations,
            &space,
            ao_derivative_options,
            aes_options,
        )?)
    } else {
        None
    };
    let ground_density = gamma_ground_density_from_mos(mos, occupations)?;
    let zero_ao = Matrix::zeros(n, n);
    let mut densities = Vec::with_capacity(perturbations.len());
    let mut weighted = Vec::with_capacity(perturbations.len());
    for (h_deriv, s_deriv) in perturbations {
        // Occupied-metric density of this perturbation. Zero when `dS = 0`, in
        // which case every metric term below vanishes and this reduces exactly
        // to `solve_gamma_parameter_cphf_response`.
        let mut metric_density = Matrix::zeros(n, n);
        add_occupied_metric_density_response(&mut metric_density, mos, occupations, s_deriv)?;
        let mut rhs = cphf_rhs_vector(
            basis,
            mos,
            occupations,
            h_deriv,
            s_deriv,
            orbital_energies,
        )?;
        // Metric-induced SCC (+third-order +D4) kernel response, as a constant
        // of the linear problem.
        {
            let metric_shell = gamma_response_shell_charges_from_density(
                basis,
                mos,
                occupations,
                overlap,
                &metric_density,
                s_deriv,
                Some(&ground_density),
            )?;
            let shell_potential = matrix_vector_product(shell_scc_kernel, &metric_shell)?;
            let response_fock = scalar_response_fock_matrix(basis, overlap, &shell_potential)?;
            let add = cphf_rhs_vector(
                basis,
                mos,
                occupations,
                &response_fock,
                &zero_ao,
                orbital_energies,
            )?;
            for (dst, value) in rhs.iter_mut().zip(add.iter()) {
                *dst += *value;
            }
        }
        // Metric-induced AES response (the `P^m . m` half; see the doc note).
        if let Some(kernel) = aes_kernel.as_ref() {
            // A zero ground density suppresses the `P . dm/dx` branch of
            // `gamma_metric_aes_multipoles`, which is the coordinate-specific
            // term a parameter direction cannot express; `coord` is then unused
            // beyond its range check.
            let multipoles = gamma_metric_aes_multipoles(
                system,
                basis,
                &kernel.pairs,
                0,
                &metric_density,
                &zero_ao,
            )?;
            let charged_cell =
                aes_response_charged_cell(system, kernel.options.charged_cell, &multipoles);
            let potential = ewald_aes_potentials(
                system,
                params,
                &multipoles,
                kernel.options.ewald,
                charged_cell,
                kernel.options.damping_cutoff,
            )?;
            let response_fock = aes_response_fock_matrix(n, &kernel.pairs, &potential)?;
            let add = cphf_rhs_vector(
                basis,
                mos,
                occupations,
                &response_fock,
                &zero_ao,
                orbital_energies,
            )?;
            for (dst, value) in rhs.iter_mut().zip(add.iter()) {
                *dst += *value;
            }
        }
        let solution = solve_cphf_preconditioned(
            |u| {
                cphf_matvec_precomputed(
                    shell_scc_kernel,
                    &orbital_gaps,
                    &transition,
                    aes_kernel.as_ref(),
                    u,
                )
            },
            &rhs,
            &orbital_gaps,
            cphf_options.tol,
            cphf_options.max_iter,
        )?;
        if !solution.converged {
            return Err(Gfn2Error::InvalidInput(format!(
                "relaxed parameter-direction CPHF did not converge; residual {:.3e}",
                solution.residual_norm
            )));
        }
        // Total density response: orbital + occupied metric.
        let mut density = response_density(mos, occupations, &solution.amplitudes)?;
        add_occupied_metric_density_response(&mut density, mos, occupations, s_deriv)?;
        // Total energy-weighted response: orbital + occupied metric + the
        // kernel response-Fock half, exactly as `compute_response` builds it.
        let mut w = response_energy_weighted_density(
            mos,
            occupations,
            orbital_energies,
            &solution.amplitudes,
        )?;
        add_occupied_metric_energy_weighted_response(
            &mut w,
            mos,
            occupations,
            orbital_energies,
            h_deriv,
            s_deriv,
        )?;
        let shell_response = gamma_response_shell_charges_from_density(
            basis,
            mos,
            occupations,
            overlap,
            &density,
            s_deriv,
            Some(&ground_density),
        )?;
        let shell_potential = matrix_vector_product(shell_scc_kernel, &shell_response)?;
        let response_fock = scalar_response_fock_matrix(basis, overlap, &shell_potential)?;
        add_occupied_metric_energy_weighted_response(
            &mut w,
            mos,
            occupations,
            orbital_energies,
            &response_fock,
            &zero_ao,
        )?;
        densities.push(density);
        weighted.push(w);
    }
    Ok((densities, weighted))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn solve_gamma_cartesian_cphf_response_impl(
    system: &PeriodicSystem,
    params: &Gfn2Parameters,
    basis: &BasisSet,
    shell_scc_kernel: &Matrix,
    mos: &Matrix,
    orbital_energies: &[f64],
    occupations: &[f64],
    overlap: &Matrix,
    coordination_numbers: &[f64],
    ao_derivative_options: AoDerivativeOptions,
    cphf_options: CphfOptions,
    derivative_potential: CphfDerivativePotential<'_>,
    store_response_densities: bool,
) -> Result<GammaCartesianCphfResult> {
    let _profile = crate::profile::scope("cphf.gamma_cartesian.total");
    let ndim = 3 * system.atoms.len();
    derivative_potential.validate(system, basis)?;
    let space = CphfSpace::from_occupations(occupations)?;
    let orbital_gaps = space
        .pairs
        .iter()
        .map(|&(i, a)| orbital_energies[a] - orbital_energies[i])
        .collect::<Vec<_>>();
    let transition = {
        let _profile = crate::profile::scope("cphf.gamma_cartesian.transition_charges");
        transition_shell_charges(basis, mos, occupations, overlap)?
    };
    let aes_kernel = if let Some(aes_options) = derivative_potential.aes_response {
        let _profile = crate::profile::scope("cphf.gamma_cartesian.aes_transition_kernel");
        Some(GammaAesCphfKernel::build(
            system,
            params,
            basis,
            mos,
            occupations,
            &space,
            ao_derivative_options,
            aes_options,
        )?)
    } else {
        None
    };
    let (derivative_matrices, mut rhs_vectors) = if store_response_densities {
        let _profile = crate::profile::scope("cphf.gamma_cartesian.derivative_matrices");
        let mut rhs_vectors = Vec::with_capacity(ndim);
        let matrices = gamma_cartesian_ao_derivative_matrices(
            system,
            params,
            basis,
            coordination_numbers,
            ao_derivative_options,
            derivative_potential,
        )?;
        for deriv in &matrices {
            let rhs = cphf_rhs_vector(
                basis,
                mos,
                occupations,
                &deriv.h0_deriv,
                &deriv.overlap_deriv,
                orbital_energies,
            )?;
            rhs_vectors.push(rhs);
        }
        (matrices, rhs_vectors)
    } else {
        let _profile = crate::profile::scope("cphf.gamma_cartesian.derivative_rhs");
        (
            Vec::new(),
            gamma_cartesian_cphf_rhs_vectors(
                system,
                params,
                basis,
                mos,
                orbital_energies,
                coordination_numbers,
                ao_derivative_options,
                derivative_potential,
                &space,
            )?,
        )
    };
    if store_response_densities {
        add_gamma_metric_scc_rhs(
            &mut rhs_vectors,
            basis,
            shell_scc_kernel,
            mos,
            occupations,
            overlap,
            orbital_energies,
            &derivative_matrices,
        )?;
        if let Some(kernel) = aes_kernel.as_ref() {
            add_gamma_metric_aes_rhs(
                &mut rhs_vectors,
                system,
                basis,
                mos,
                occupations,
                orbital_energies,
                &derivative_matrices,
                kernel,
            )?;
        }
    }
    let mut solutions = Vec::with_capacity(ndim);
    let mut density_responses = Vec::new();
    let mut w_responses = Vec::new();
    let mut converged = true;
    let mut max_residual_norm = 0.0_f64;
    {
        let _profile = crate::profile::scope("cphf.gamma_cartesian.solve_columns");
        let mut total_iterations = 0usize;
        let dense_operator =
            if aes_kernel.is_some() && std::env::var("GFN2_DIAG_GAMMA_CPHF_DENSE_SOLVE").is_ok() {
                Some(build_dense_cphf_operator(
                    rhs_vectors.first().map(|v| v.len()).unwrap_or(0),
                    |u| {
                        cphf_matvec_precomputed(
                            shell_scc_kernel,
                            &orbital_gaps,
                            &transition,
                            aes_kernel.as_ref(),
                            u,
                        )
                    },
                )?)
            } else {
                None
            };
        // Each perturbation column is an independent linear solve sharing the same
        // (read-only) CPHF operator, so solve them across cores. Jacobi-
        // preconditioned CG: the orbital-energy gaps are the dominant diagonal of
        // the CPHF operator, so using them as the preconditioner makes small-gap
        // periodic references converge robustly in far fewer matrix-vector products.
        let solve_one = |rhs: &[f64]| -> Result<CphfSolution> {
            if let Some(operator) = dense_operator.as_ref() {
                solve_cphf_dense(operator, rhs)
            } else {
                solve_cphf_preconditioned(
                    |u| {
                        cphf_matvec_precomputed(
                            shell_scc_kernel,
                            &orbital_gaps,
                            &transition,
                            aes_kernel.as_ref(),
                            u,
                        )
                    },
                    rhs,
                    &orbital_gaps,
                    cphf_options.tol,
                    cphf_options.max_iter,
                )
            }
        };
        let workers = cphf_column_worker_count(rhs_vectors.len());
        if workers <= 1 {
            for rhs in &rhs_vectors {
                solutions.push(solve_one(rhs)?);
            }
        } else {
            let chunk = (rhs_vectors.len() + workers - 1) / workers;
            let solve_ref = &solve_one;
            // rayon's persistent pool (see `defaults::map_chunks`): the old
            // `thread::scope` spawned OS threads per call. `map_chunks`
            // preserves input order, so the explicit base index and the sort
            // it fed are no longer needed.
            let partials =
                crate::defaults::map_chunks(&rhs_vectors, chunk, |chunk_slice| -> Result<Vec<CphfSolution>> {
                    let mut local = Vec::with_capacity(chunk_slice.len());
                    for rhs in chunk_slice {
                        local.push(solve_ref(rhs)?);
                    }
                    Ok(local)
                });
            for part in partials {
                solutions.extend(part?);
            }
        }
        for solution in &solutions {
            total_iterations += solution.iterations;
            converged &= solution.converged;
            max_residual_norm = max_residual_norm.max(solution.residual_norm);
        }
        crate::profile::event("cphf.gamma_cartesian_total_iterations", total_iterations);
    }
    if store_response_densities {
        let _profile = crate::profile::scope("cphf.gamma_cartesian.response_densities");
        density_responses.reserve(ndim);
        w_responses.reserve(ndim);
        // Column-independent ground density, built once instead of being
        // rebuilt element-by-element from the MOs inside every column's
        // Mulliken walk (see `gamma_response_shell_charges_from_density`).
        let ground_density = gamma_ground_density_from_mos(mos, occupations)?;
        // Each column's response density and energy-weighted response are
        // independent; reconstruct them across cores.
        let compute_response = |coord: usize| -> Result<(Matrix, Matrix)> {
            let solution = &solutions[coord];
            let mut density = response_density(mos, occupations, &solution.amplitudes)?;
            add_occupied_metric_density_response(
                &mut density,
                mos,
                occupations,
                &derivative_matrices[coord].overlap_deriv,
            )?;
            let mut weighted = response_energy_weighted_density(
                mos,
                occupations,
                orbital_energies,
                &solution.amplitudes,
            )?;
            add_occupied_metric_energy_weighted_response(
                &mut weighted,
                mos,
                occupations,
                orbital_energies,
                &derivative_matrices[coord].h0_deriv,
                &derivative_matrices[coord].overlap_deriv,
            )?;
            let shell_response = gamma_response_shell_charges_from_density(
                basis,
                mos,
                occupations,
                overlap,
                &density,
                &derivative_matrices[coord].overlap_deriv,
                Some(&ground_density),
            )?;
            let shell_potential = matrix_vector_product(shell_scc_kernel, &shell_response)?;
            let response_fock = scalar_response_fock_matrix(basis, overlap, &shell_potential)?;
            let zero_overlap = Matrix::zeros(overlap.rows(), overlap.cols());
            add_occupied_metric_energy_weighted_response(
                &mut weighted,
                mos,
                occupations,
                orbital_energies,
                &response_fock,
                &zero_overlap,
            )?;
            Ok((density, weighted))
        };
        let workers = cphf_column_worker_count(ndim);
        if workers <= 1 {
            for coord in 0..ndim {
                let (density, weighted) = compute_response(coord)?;
                density_responses.push(density);
                w_responses.push(weighted);
            }
        } else {
            let chunk = (ndim + workers - 1) / workers;
            let compute_ref = &compute_response;
            // rayon's persistent pool; `map_index_chunks` keeps the ranges in
            // order, so the start tag and the sort it fed are gone.
            let partials = crate::defaults::map_index_chunks(
                ndim,
                chunk,
                |start, end| -> Result<Vec<(Matrix, Matrix)>> {
                    let mut local = Vec::with_capacity(end - start);
                    for coord in start..end {
                        local.push(compute_ref(coord)?);
                    }
                    Ok(local)
                },
            );
            for part in partials {
                for (density, weighted) in part? {
                    density_responses.push(density);
                    w_responses.push(weighted);
                }
            }
        }
    }

    let hessian_response = {
        let _profile = crate::profile::scope("cphf.gamma_cartesian.assemble_hessian_response");
        if store_response_densities {
            let mut response = Matrix::zeros(ndim, ndim);
            for row in 0..ndim {
                for col in 0..ndim {
                    response[(row, col)] = assemble_hessian_pulay_response(
                        &density_responses[col],
                        &derivative_matrices[row].h0_deriv,
                        &derivative_matrices[row].overlap_deriv,
                        &w_responses[col],
                    )?;
                }
            }
            symmetrize_real_matrix(&mut response);
            response
        } else {
            assemble_hessian_response_from_rhs(&rhs_vectors, &solutions, &space, occupations)?
        }
    };
    Ok(GammaCartesianCphfResult {
        derivative_matrices,
        solutions,
        density_responses,
        energy_weighted_density_responses: w_responses,
        hessian_response,
        rhs_vectors,
        converged,
        max_residual_norm,
    })
}

#[allow(clippy::too_many_arguments)]
fn add_gamma_metric_scc_rhs(
    rhs_vectors: &mut [Vec<f64>],
    basis: &BasisSet,
    shell_scc_kernel: &Matrix,
    mos: &Matrix,
    occupations: &[f64],
    overlap: &Matrix,
    orbital_energies: &[f64],
    derivative_matrices: &[AoDerivativeMatrices],
) -> Result<()> {
    let _profile = crate::profile::scope("cphf.gamma_cartesian.metric_scc_rhs");
    if rhs_vectors.len() != derivative_matrices.len() {
        return Err(Gfn2Error::InvalidInput(
            "Gamma metric-SCC RHS coordinate count mismatch".to_string(),
        ));
    }
    use rayon::prelude::*;
    let n = basis.len();
    let zero_overlap = Matrix::zeros(n, n);
    // Column-independent ground density, hoisted out of the per-column Mulliken
    // walk (see `gamma_response_shell_charges_from_density`).
    let ground_density = gamma_ground_density_from_mos(mos, occupations)?;
    // Each column builds its own metric density and its own RHS addend from
    // read-only shared inputs, so the columns are independent — this loop was
    // the last serial per-column CPHF loop.
    let adds = derivative_matrices
        .par_iter()
        .map(|deriv| -> Result<Vec<f64>> {
            let mut metric_density = Matrix::zeros(n, n);
            add_occupied_metric_density_response(
                &mut metric_density,
                mos,
                occupations,
                &deriv.overlap_deriv,
            )?;
            let metric_shell = gamma_response_shell_charges_from_density(
                basis,
                mos,
                occupations,
                overlap,
                &metric_density,
                &deriv.overlap_deriv,
                Some(&ground_density),
            )?;
            let shell_potential = matrix_vector_product(shell_scc_kernel, &metric_shell)?;
            let response_fock = scalar_response_fock_matrix(basis, overlap, &shell_potential)?;
            cphf_rhs_vector(
                basis,
                mos,
                occupations,
                &response_fock,
                &zero_overlap,
                orbital_energies,
            )
        })
        .collect::<Result<Vec<Vec<f64>>>>()?;
    for (rhs, add) in rhs_vectors.iter_mut().zip(adds.iter()) {
        if add.len() != rhs.len() {
            return Err(Gfn2Error::InvalidInput(
                "Gamma metric-SCC RHS vector length mismatch".to_string(),
            ));
        }
        for (dst, value) in rhs.iter_mut().zip(add.iter()) {
            *dst += *value;
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn add_gamma_metric_aes_rhs(
    rhs_vectors: &mut [Vec<f64>],
    system: &PeriodicSystem,
    basis: &BasisSet,
    mos: &Matrix,
    occupations: &[f64],
    orbital_energies: &[f64],
    derivative_matrices: &[AoDerivativeMatrices],
    kernel: &GammaAesCphfKernel<'_>,
) -> Result<()> {
    let _profile = crate::profile::scope("cphf.gamma_cartesian.metric_aes_rhs");
    if rhs_vectors.len() != derivative_matrices.len() {
        return Err(Gfn2Error::InvalidInput(
            "Gamma metric-AES RHS coordinate count mismatch".to_string(),
        ));
    }
    let n = basis.len();
    let ground_density = gamma_ground_density_from_mos(mos, occupations)?;
    let zero_overlap = Matrix::zeros(n, n);
    let ndim = derivative_matrices.len();
    // The per-column metric-AES response build (multipoles -> potential -> Fock ->
    // RHS) is independent across columns, so evaluate them in parallel.
    let compute_add = |coord: usize| -> Result<Vec<f64>> {
        let mut metric_density = Matrix::zeros(n, n);
        add_occupied_metric_density_response(
            &mut metric_density,
            mos,
            occupations,
            &derivative_matrices[coord].overlap_deriv,
        )?;
        let multipoles = gamma_metric_aes_multipoles(
            system,
            basis,
            &kernel.pairs,
            coord,
            &metric_density,
            &ground_density,
        )?;
        let charged_cell =
            aes_response_charged_cell(system, kernel.options.charged_cell, &multipoles);
        let potential = ewald_aes_potentials(
            kernel.system,
            kernel.params,
            &multipoles,
            kernel.options.ewald,
            charged_cell,
            kernel.options.damping_cutoff,
        )?;
        let response_fock = aes_response_fock_matrix(n, &kernel.pairs, &potential)?;
        cphf_rhs_vector(
            basis,
            mos,
            occupations,
            &response_fock,
            &zero_overlap,
            orbital_energies,
        )
    };
    let workers = cphf_column_worker_count(ndim);
    let adds: Vec<Vec<f64>> = if workers <= 1 {
        (0..ndim).map(compute_add).collect::<Result<Vec<_>>>()?
    } else {
        let chunk = (ndim + workers - 1) / workers;
        let compute_ref = &compute_add;
        // rayon's persistent pool; ranges come back in order.
        let partials =
            crate::defaults::map_index_chunks(ndim, chunk, |start, end| -> Result<Vec<Vec<f64>>> {
                let mut local = Vec::with_capacity(end - start);
                for coord in start..end {
                    local.push(compute_ref(coord)?);
                }
                Ok(local)
            });
        let mut adds: Vec<Vec<f64>> = Vec::with_capacity(ndim);
        for part in partials {
            adds.extend(part?);
        }
        adds
    };
    for (coord, add) in adds.iter().enumerate() {
        if add.len() != rhs_vectors[coord].len() {
            return Err(Gfn2Error::InvalidInput(
                "Gamma metric-AES RHS vector length mismatch".to_string(),
            ));
        }
        for (dst, value) in rhs_vectors[coord].iter_mut().zip(add.iter()) {
            *dst += *value;
        }
    }
    Ok(())
}

/// Per-coordinate AES response Fock matrices for a SOLVED Gamma Cartesian
/// CPHF response: the induced-multipole Fock `F_AES[M^x]` with
/// `M^x = (P^x + P^metric,x) . m + P . dm/dx`, where `P^x` is the solver's
/// amplitude density response, the metric part comes from `S^x`, and the
/// moment-derivative part is the same integral-derivative block the RHS uses.
/// The TD-GFN2 direct gradient adds these to its reconstructed perturbed Fock
/// so orbital-energy derivatives include the AES density response (the same
/// physics the CPHF operator applied during the solve).
#[allow(clippy::too_many_arguments)]
pub(crate) fn gamma_aes_response_focks_for_coordinates(
    system: &PeriodicSystem,
    params: &Gfn2Parameters,
    basis: &BasisSet,
    mos: &Matrix,
    occupations: &[f64],
    ao_options: AoDerivativeOptions,
    aes_options: super::CphfAesResponseOptions,
    density_responses: &[Matrix],
    derivative_matrices: &[AoDerivativeMatrices],
) -> Result<Vec<Matrix>> {
    Ok(gamma_aes_response_multipoles_and_focks_for_coordinates(
        system,
        params,
        basis,
        mos,
        occupations,
        ao_options,
        aes_options,
        density_responses,
        derivative_matrices,
    )?
    .into_iter()
    .map(|(_, fock)| fock)
    .collect())
}

/// Like [`gamma_aes_response_focks_for_coordinates`], but also returns the
/// per-coordinate TOTAL AES multipole responses `M^x` each Fock was built
/// from.  The third-derivative CPHF context stores these `M^x` (they are the
/// analytic `d(multipoles)/dx` of the converged AES-enabled SCF) alongside the
/// Focks, and building both from one AES pair walk avoids doing the
/// `gamma_metric_aes_multipoles` moment-derivative pass twice.
#[allow(clippy::too_many_arguments)]
pub(crate) fn gamma_aes_response_multipoles_and_focks_for_coordinates(
    system: &PeriodicSystem,
    params: &Gfn2Parameters,
    basis: &BasisSet,
    mos: &Matrix,
    occupations: &[f64],
    ao_options: AoDerivativeOptions,
    aes_options: super::CphfAesResponseOptions,
    density_responses: &[Matrix],
    derivative_matrices: &[AoDerivativeMatrices],
) -> Result<Vec<(Vec<AtomicMultipole>, Matrix)>> {
    let _profile = crate::profile::scope("cphf.gamma_cartesian.aes_response_focks");
    if density_responses.len() != derivative_matrices.len() {
        return Err(Gfn2Error::InvalidInput(
            "AES response Fock coordinate count mismatch".to_string(),
        ));
    }
    let pairs = super::build_aes_cphf_pairs(system, basis, ao_options)?;
    let ground_density = gamma_ground_density_from_mos(mos, occupations)?;
    let n = basis.len();
    let ndim = density_responses.len();
    let compute = |coord: usize| -> Result<(Vec<AtomicMultipole>, Matrix)> {
        // `density_responses` from the solver already CONTAIN the
        // occupied-metric (S^x) part on top of the amplitude response (see
        // `compute_response` above), so the full multipole response is
        // `M^x = dP . m + P . dm/dx` - the moment-derivative part is what
        // `gamma_metric_aes_multipoles` adds from the ground density. Adding
        // another metric-density term here would double count it.
        let dp = &density_responses[coord];
        if dp.rows() != n || dp.cols() != n {
            return Err(Gfn2Error::InvalidInput(
                "AES response Fock density-response shape mismatch".to_string(),
            ));
        }
        let multipoles =
            gamma_metric_aes_multipoles(system, basis, &pairs, coord, dp, &ground_density)?;
        let charged_cell =
            aes_response_charged_cell(system, aes_options.charged_cell, &multipoles);
        let potential = ewald_aes_potentials(
            system,
            params,
            &multipoles,
            aes_options.ewald,
            charged_cell,
            aes_options.damping_cutoff,
        )?;
        let fock = aes_response_fock_matrix(n, &pairs, &potential)?;
        Ok((multipoles, fock))
    };
    let workers = cphf_column_worker_count(ndim);
    if workers <= 1 {
        return (0..ndim).map(compute).collect();
    }
    let chunk = (ndim + workers - 1) / workers;
    let compute_ref = &compute;
    // rayon's persistent pool; ranges come back in order.
    let partials = crate::defaults::map_index_chunks(
        ndim,
        chunk,
        |start, end| -> Result<Vec<(Vec<AtomicMultipole>, Matrix)>> {
            let mut local = Vec::with_capacity(end - start);
            for coord in start..end {
                local.push(compute_ref(coord)?);
            }
            Ok(local)
        },
    );
    let mut out: Vec<(Vec<AtomicMultipole>, Matrix)> = Vec::with_capacity(ndim);
    for part in partials {
        out.extend(part?);
    }
    Ok(out)
}

fn gamma_ground_density_from_mos(mos: &Matrix, occupations: &[f64]) -> Result<Matrix> {
    if mos.cols() != occupations.len() {
        return Err(Gfn2Error::InvalidInput(
            "Gamma ground density MO/occupation dimension mismatch".to_string(),
        ));
    }
    let n = mos.rows();
    let mut density = Matrix::zeros(n, n);
    for (i, &occ) in occupations.iter().enumerate() {
        if occ.abs() <= 1.0e-14 {
            continue;
        }
        for mu in 0..n {
            for nu in 0..n {
                density[(mu, nu)] += occ * mos[(mu, i)] * mos[(nu, i)];
            }
        }
    }
    Ok(density)
}

// pub(crate): shared with the spin-polarized CPHF (AES couples to the TOTAL
// density, so the same explicit-density + moment-derivative walker applies).
pub(crate) fn gamma_metric_aes_multipoles(
    system: &PeriodicSystem,
    basis: &BasisSet,
    pairs: &[AesCphfPair],
    coord: usize,
    metric_density: &Matrix,
    ground_density: &Matrix,
) -> Result<Vec<AtomicMultipole>> {
    let n = basis.len();
    if metric_density.rows() != n
        || metric_density.cols() != n
        || ground_density.rows() != n
        || ground_density.cols() != n
    {
        return Err(Gfn2Error::InvalidInput(
            "Gamma metric-AES density matrix shape mismatch".to_string(),
        ));
    }
    let nat = system.atoms.len();
    let atom = coord / 3;
    let axis = coord % 3;
    if atom >= nat || axis >= 3 {
        return Err(Gfn2Error::InvalidInput(
            "Gamma metric-AES coordinate out of range".to_string(),
        ));
    }
    let mut out = zero_multipoles(nat);
    for pair in pairs {
        if pair.mu >= n || pair.nu >= n || pair.ket_atom >= nat {
            return Err(Gfn2Error::InvalidInput(
                "Gamma metric-AES pair index mismatch".to_string(),
            ));
        }
        let rho_metric = metric_density[(pair.nu, pair.mu)];
        accumulate_moments_on_atom(&mut out, pair.ket_atom, rho_metric, &pair.moments)?;
        if pair.bra_atom == atom || pair.ket_atom == atom {
            let ao_mu = &basis.aos[pair.mu];
            let ao_nu = &basis.aos[pair.nu];
            let rmu = system.atoms[pair.bra_atom].position;
            let rnu = system.atoms[pair.ket_atom].position
                + system
                    .lattice
                    .as_ref()
                    .map(|lat| lat.translation(pair.offset))
                    .unwrap_or_else(Vec3::zero);
            let (_, d_bra, d_ket) = contracted_pair_with_derivatives(ao_mu, ao_nu, rmu, rnu);
            let mut moments = [0.0_f64; 10];
            if pair.bra_atom == atom {
                for idx in 0..10 {
                    moments[idx] += component(d_bra[idx], axis);
                }
            }
            if pair.ket_atom == atom {
                for idx in 0..10 {
                    moments[idx] += component(d_ket[idx], axis);
                }
            }
            let rho_ground = ground_density[(pair.nu, pair.mu)];
            accumulate_moments_on_atom(&mut out, pair.ket_atom, rho_ground, &moments)?;
        }
    }
    finalize_transition_multipoles(&mut out);
    Ok(out)
}

// pub(crate) for the module split
pub(crate) fn accumulate_moments_on_atom(
    multipoles: &mut [AtomicMultipole],
    atom: usize,
    rho: f64,
    moments: &[f64; 10],
) -> Result<()> {
    if rho.abs() <= 1.0e-30 {
        return Ok(());
    }
    if atom >= multipoles.len() {
        return Err(Gfn2Error::InvalidInput(
            "AES metric multipole atom index is out of range".to_string(),
        ));
    }
    multipoles[atom].charge -= rho * moments[0];
    multipoles[atom].dipole.x -= rho * moments[1];
    multipoles[atom].dipole.y -= rho * moments[2];
    multipoles[atom].dipole.z -= rho * moments[3];
    multipoles[atom].quadrupole.xx -= rho * moments[4];
    multipoles[atom].quadrupole.xy -= rho * moments[5];
    multipoles[atom].quadrupole.yy -= rho * moments[6];
    multipoles[atom].quadrupole.xz -= rho * moments[7];
    multipoles[atom].quadrupole.yz -= rho * moments[8];
    multipoles[atom].quadrupole.zz -= rho * moments[9];
    Ok(())
}

// pub(crate) for the module split
pub(crate) fn aes_response_charged_cell(
    system: &PeriodicSystem,
    charged_cell: ChargedCellTreatment,
    multipoles: &[AtomicMultipole],
) -> ChargedCellTreatment {
    if system.lattice.is_some()
        && charged_cell == ChargedCellTreatment::Reject
        && multipoles.iter().map(|m| m.charge).sum::<f64>().abs() > 1.0e-8
    {
        ChargedCellTreatment::UniformNeutralizingBackground
    } else {
        charged_cell
    }
}

/// Mulliken shell-charge response of one perturbation column.
///
/// `ground_density`, when supplied, must be exactly
/// [`gamma_ground_density_from_mos`] of the same `mos`/`occupations`; it is the
/// column-INDEPENDENT ground density this walk otherwise rebuilds from the MO
/// coefficients for every `(nu, kappa)` element, i.e. `O(nao^2 * nocc)` of
/// redundant work on every one of the `3N` columns (an `O(N^4)` term overall).
/// Passing it in makes the call `O(nao^2)`; the arithmetic is unchanged because
/// `gamma_ground_density_from_mos` accumulates over the occupied index in the
/// same order with the same products.
#[allow(clippy::too_many_arguments)]
fn gamma_response_shell_charges_from_density(
    basis: &BasisSet,
    mos: &Matrix,
    occupations: &[f64],
    overlap: &Matrix,
    density_response: &Matrix,
    overlap_deriv: &Matrix,
    ground_density: Option<&Matrix>,
) -> Result<Vec<f64>> {
    let n = basis.len();
    if overlap.rows() != n
        || overlap.cols() != n
        || mos.rows() != n
        || mos.cols() != occupations.len()
        || density_response.rows() != n
        || density_response.cols() != n
        || overlap_deriv.rows() != n
        || overlap_deriv.cols() != n
    {
        return Err(Gfn2Error::InvalidInput(
            "CPHF response shell-charge dimensions differ".to_string(),
        ));
    }
    let mut out = vec![0.0_f64; basis.shells.len()];
    for nu in 0..n {
        let mut population = 0.0;
        for kappa in 0..n {
            population += density_response[(nu, kappa)] * overlap[(kappa, nu)];
        }
        out[basis.aos[nu].shell_index] -= population;
    }
    if let Some(density) = ground_density {
        if density.rows() != n || density.cols() != n {
            return Err(Gfn2Error::InvalidInput(
                "CPHF response shell-charge ground-density shape mismatch".to_string(),
            ));
        }
    }
    for nu in 0..n {
        let mut population_deriv = 0.0;
        for kappa in 0..n {
            let p = match ground_density {
                Some(density) => density[(nu, kappa)],
                None => {
                    let mut p = 0.0;
                    for i in 0..occupations.len() {
                        if occupations[i].abs() > 1.0e-14 {
                            p += occupations[i] * mos[(nu, i)] * mos[(kappa, i)];
                        }
                    }
                    p
                }
            };
            population_deriv += p * overlap_deriv[(kappa, nu)];
        }
        out[basis.aos[nu].shell_index] -= population_deriv;
    }
    Ok(out)
}

fn scalar_response_fock_matrix(
    basis: &BasisSet,
    overlap: &Matrix,
    shell_potential: &[f64],
) -> Result<Matrix> {
    let n = basis.len();
    if overlap.rows() != n || overlap.cols() != n || shell_potential.len() != basis.shells.len() {
        return Err(Gfn2Error::InvalidInput(
            "CPHF response scalar-potential matrix dimensions differ".to_string(),
        ));
    }
    let mut out = Matrix::zeros(n, n);
    for mu in 0..n {
        let v_mu = shell_potential[basis.aos[mu].shell_index];
        for nu in 0..n {
            let v_nu = shell_potential[basis.aos[nu].shell_index];
            out[(mu, nu)] = -0.5 * (v_mu + v_nu) * overlap[(mu, nu)];
        }
    }
    Ok(out)
}

/// Self-consistent finite-temperature (Mermin) Gamma CPHF response.
///
/// Returns the per-coordinate AO derivative matrices together with the
/// fractional-occupation density and energy-weighted-density responses, ready to
/// be contracted by [`crate::hessian`]'s Gamma response assembly exactly like the
/// integer-occupation path.  Implements the non-orthogonal Mermin density-matrix
/// response
///   `D_rs = [(f_r - f_s) F~_rs - (f_r eps_r - f_s eps_s) S~_rs] / (eps_r - eps_s)`
/// for `r != s` (with the degenerate-limit guard), and the diagonal occupation
/// response `D_rr = f_r^x - f_r S~_rr`, `f_r^x = f'_r (eps_r^x - mu^x)`, where the
/// chemical-potential shift `mu^x` enforces particle-number conservation
/// `sum_r f_r^x = 0`.  The induced isotropic SCC (+ third-order + D4 charge)
/// potential is converged self-consistently.
pub(crate) struct GammaFiniteTemperatureCphfResult {
    pub(crate) derivative_matrices: Vec<AoDerivativeMatrices>,
    pub(crate) density_responses: Vec<Matrix>,
    pub(crate) energy_weighted_density_responses: Vec<Matrix>,
    pub(crate) converged: bool,
    pub(crate) max_residual_norm: f64,
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn solve_gamma_finite_temperature_cphf_response(
    system: &PeriodicSystem,
    params: &Gfn2Parameters,
    basis: &BasisSet,
    shell_scc_kernel: &Matrix,
    mos: &Matrix,
    orbital_energies: &[f64],
    occupations: &[f64],
    overlap: &Matrix,
    coordination_numbers: &[f64],
    electronic_temperature: f64,
    ao_derivative_options: AoDerivativeOptions,
    cphf_options: CphfOptions,
    derivative_potential: CphfDerivativePotential<'_>,
    // Optional per-coordinate extra explicit AO Fock derivative.  Used by the
    // AES self-consistency outer loop to inject the AES-induced potential as an
    // additional explicit perturbation; `None` gives the SCC(+3rd-order+D4)-only
    // self-consistent response.
    extra_explicit_fock: Option<&[Matrix]>,
) -> Result<GammaFiniteTemperatureCphfResult> {
    let _profile = crate::profile::scope("cphf.gamma_finite_temperature.total");
    let kt = electronic_temperature * crate::occupations::BOLTZMANN_HARTREE_PER_KELVIN;
    if !(kt > 0.0) {
        return Err(Gfn2Error::InvalidInput(
            "finite-temperature CPHF requires a positive electronic temperature".to_string(),
        ));
    }
    let n = basis.len();
    let norb = occupations.len();
    if mos.rows() != n || mos.cols() != norb || orbital_energies.len() != norb {
        return Err(Gfn2Error::InvalidInput(
            "finite-temperature CPHF MO/occupation dimensions differ".to_string(),
        ));
    }
    let ndim = 3 * system.atoms.len();
    derivative_potential.validate(system, basis)?;
    let derivative_matrices = gamma_cartesian_ao_derivative_matrices(
        system,
        params,
        basis,
        coordination_numbers,
        ao_derivative_options,
        derivative_potential,
    )?;
    let focc_deriv: Vec<f64> = occupations
        .iter()
        .map(|&f| OccupationScale::Spatial.occupation_derivative(f, kt))
        .collect();
    let sum_focc_deriv: f64 = focc_deriv.iter().sum();
    let mos_t = mos.transpose();
    let nshell = basis.shells.len();
    let zero_ao = Matrix::zeros(n, n);
    // Column-independent ground density, hoisted out of the per-column and
    // per-shell Mulliken walks below (see
    // `gamma_response_shell_charges_from_density`).
    let ft_ground_density = gamma_ground_density_from_mos(mos, occupations)?;
    // Geometry-fixed isotropic-charge coupling matrix A_q.  Column j is the
    // Mulliken shell-charge response generated by a unit shell-charge
    // perturbation fed through the SCC (+third-order +D4) kernel and the
    // overlap-free Mermin susceptibility.  The self-consistent response charge
    // then solves the small dense system (I - A_q) dq = source directly, which
    // is robust where a damped fixed-point iteration would diverge for strongly
    // polarizable references (e.g. C2's pi system).  The susceptibility is
    // geometry-fixed, so A_q is built once and reused for every coordinate.
    let mut coupling = Matrix::zeros(nshell, nshell);
    for j in 0..nshell {
        let mut unit = vec![0.0_f64; nshell];
        unit[j] = 1.0;
        let potential = matrix_vector_product(shell_scc_kernel, &unit)?;
        let induced_fock = scalar_response_fock_matrix(basis, overlap, &potential)?;
        let (dp_j, _) = finite_temperature_response_matrices(
            mos,
            &mos_t,
            &induced_fock,
            &zero_ao,
            orbital_energies,
            occupations,
            &focc_deriv,
            sum_focc_deriv,
            kt,
            OccupationScale::Spatial,
        )?;
        let col_charges = gamma_response_shell_charges_from_density(
            basis,
            mos,
            occupations,
            overlap,
            &dp_j,
            &zero_ao,
            Some(&ft_ground_density),
        )?;
        for s in 0..nshell {
            coupling[(s, j)] = col_charges[s];
        }
    }
    let mut system_matrix = Matrix::zeros(nshell, nshell);
    for i in 0..nshell {
        for j in 0..nshell {
            system_matrix[(i, j)] = if i == j { 1.0 } else { 0.0 } - coupling[(i, j)];
        }
    }
    if let Some(extra) = extra_explicit_fock {
        if extra.len() != ndim {
            return Err(Gfn2Error::InvalidInput(
                "finite-temperature CPHF extra explicit Fock count mismatch".to_string(),
            ));
        }
    }
    let mut density_responses = Vec::with_capacity(ndim);
    let mut energy_weighted_density_responses = Vec::with_capacity(ndim);
    let mut max_residual_norm = 0.0_f64;
    for col in 0..ndim {
        let s_deriv = &derivative_matrices[col].overlap_deriv;
        // Explicit AO Fock derivative for this coordinate, plus any injected
        // AES-induced Fock from the self-consistency outer loop.
        let mut h0_eff = derivative_matrices[col].h0_deriv.clone();
        if let Some(extra) = extra_explicit_fock {
            for i in 0..n {
                for j in 0..n {
                    h0_eff[(i, j)] += extra[col][(i, j)];
                }
            }
        }
        // Bare response with no induced isotropic potential.
        let (dp_bare, _) = finite_temperature_response_matrices(
            mos,
            &mos_t,
            &h0_eff,
            s_deriv,
            orbital_energies,
            occupations,
            &focc_deriv,
            sum_focc_deriv,
            kt,
            OccupationScale::Spatial,
        )?;
        // Source charge = full Mulliken response of the bare density response
        // (includes the fixed -P dS overlap-derivative term).
        let source = gamma_response_shell_charges_from_density(
            basis,
            mos,
            occupations,
            overlap,
            &dp_bare,
            s_deriv,
            Some(&ft_ground_density),
        )?;
        let dq = solve_dense_linear_system(&system_matrix, &source)?;
        let check = matrix_vector_product(&system_matrix, &dq)?;
        let resid = check
            .iter()
            .zip(source.iter())
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        max_residual_norm = max_residual_norm.max(resid);
        // Self-consistent total Fock response, then the final density and
        // energy-weighted density responses.
        let potential = matrix_vector_product(shell_scc_kernel, &dq)?;
        let induced_fock = scalar_response_fock_matrix(basis, overlap, &potential)?;
        let mut total_fock = h0_eff;
        for i in 0..n {
            for j in 0..n {
                total_fock[(i, j)] += induced_fock[(i, j)];
            }
        }
        let (density, weighted) = finite_temperature_response_matrices(
            mos,
            &mos_t,
            &total_fock,
            s_deriv,
            orbital_energies,
            occupations,
            &focc_deriv,
            sum_focc_deriv,
            kt,
            OccupationScale::Spatial,
        )?;
        density_responses.push(density);
        energy_weighted_density_responses.push(weighted);
    }
    Ok(GammaFiniteTemperatureCphfResult {
        derivative_matrices,
        density_responses,
        energy_weighted_density_responses,
        converged: max_residual_norm.is_finite()
            && max_residual_norm < cphf_options.tol.max(1.0e-6),
        max_residual_norm,
    })
}

/// AO-basis Mermin density (`dP`) and energy-weighted density (`dW`) responses
/// for an AO Fock response `g_ao` and AO overlap derivative `s_ao`.  Performs the
/// MO transform, the orbital-energy and chemical-potential responses, the
/// diagonal occupation response, and assembles `dP = C D C^T`, `dW = C DW C^T`.
#[allow(clippy::too_many_arguments)]
pub(super) fn finite_temperature_response_matrices(
    mos: &Matrix,
    mos_t: &Matrix,
    g_ao: &Matrix,
    s_ao: &Matrix,
    orbital_energies: &[f64],
    occupations: &[f64],
    focc_deriv: &[f64],
    sum_focc_deriv: f64,
    kt: f64,
    scale: OccupationScale,
) -> Result<(Matrix, Matrix)> {
    let norb = occupations.len();
    let f_mo = mos_t.matmul(g_ao)?.matmul(mos)?;
    let s_mo = mos_t.matmul(s_ao)?.matmul(mos)?;
    let mut eps_x = vec![0.0_f64; norb];
    for p in 0..norb {
        eps_x[p] = f_mo[(p, p)] - orbital_energies[p] * s_mo[(p, p)];
    }
    let mu_x = if sum_focc_deriv.abs() > 1.0e-300 {
        focc_deriv
            .iter()
            .zip(eps_x.iter())
            .map(|(&fp, &ex)| fp * ex)
            .sum::<f64>()
            / sum_focc_deriv
    } else {
        0.0
    };
    let focc_x: Vec<f64> = (0..norb)
        .map(|p| focc_deriv[p] * (eps_x[p] - mu_x))
        .collect();
    let d_mo = finite_temperature_response_matrix(
        occupations,
        orbital_energies,
        &focc_x,
        &f_mo,
        &s_mo,
        kt,
        scale,
    );
    let dw_mo = finite_temperature_energy_weighted_response_matrix(
        occupations,
        orbital_energies,
        &focc_x,
        &eps_x,
        &f_mo,
        &s_mo,
        kt,
        scale,
    );
    let density = mos.matmul(&d_mo)?.matmul(mos_t)?;
    let weighted = mos.matmul(&dw_mo)?.matmul(mos_t)?;
    Ok((density, weighted))
}

/// Build the MO-basis Mermin density-matrix response `D` (symmetric, `D_rs =
/// D_sr`).  Off-diagonal uses the occupation weight `f_p`:
///   `D_rs = q_f F~_rs - q_fe S~_rs`,
/// `q_f = (f_r - f_s)/(eps_r - eps_s)` (limit `f'`), `q_fe = (f_r eps_r - f_s
/// eps_s)/(eps_r - eps_s)` (limit `f' eps + f`); the diagonal occupation response
/// `D_rr = f_r^x - f_r S~_rr` is supplied via `focc_x`.
fn finite_temperature_response_matrix(
    occupations: &[f64],
    orbital_energies: &[f64],
    focc_x: &[f64],
    f_mo: &Matrix,
    s_mo: &Matrix,
    kt: f64,
    scale: OccupationScale,
) -> Matrix {
    let norb = occupations.len();
    let mut d = Matrix::zeros(norb, norb);
    for r in 0..norb {
        d[(r, r)] = focc_x[r] - occupations[r] * s_mo[(r, r)];
        for s in (r + 1)..norb {
            let (e_r, e_s) = (orbital_energies[r], orbital_energies[s]);
            let f_mid = 0.5 * (occupations[r] + occupations[s]);
            let e_mid = 0.5 * (e_r + e_s);
            let fprime_mid = scale.occupation_derivative(f_mid, kt);
            let q_f =
                weight_difference_quotient(occupations[r], occupations[s], e_r, e_s, fprime_mid);
            let q_fe = weighted_energy_difference_quotient(
                occupations[r],
                occupations[s],
                e_r,
                e_s,
                fprime_mid * e_mid + f_mid,
            );
            let value = q_f * f_mo[(r, s)] - q_fe * s_mo[(r, s)];
            d[(r, s)] = value;
            d[(s, r)] = value;
        }
    }
    d
}

/// Build the MO-basis Mermin energy-weighted-density response `DW` (weight
/// `g_p = f_p eps_p`).  Mirrors [`finite_temperature_response_matrix`] with
/// `q_g = (g_r - g_s)/(eps_r - eps_s)` (limit `d(f eps)/deps = f' eps + f`) and
/// `q_ge = (g_r eps_r - g_s eps_s)/(eps_r - eps_s)` (limit `d(f eps^2)/deps =
/// f' eps^2 + 2 f eps`); diagonal `DW_rr = (f_r eps_r)^x - g_r S~_rr`.
fn finite_temperature_energy_weighted_response_matrix(
    occupations: &[f64],
    orbital_energies: &[f64],
    focc_x: &[f64],
    eps_x: &[f64],
    f_mo: &Matrix,
    s_mo: &Matrix,
    kt: f64,
    scale: OccupationScale,
) -> Matrix {
    let norb = occupations.len();
    let mut dw = Matrix::zeros(norb, norb);
    for r in 0..norb {
        let g_r = occupations[r] * orbital_energies[r];
        let g_x_r = focc_x[r] * orbital_energies[r] + occupations[r] * eps_x[r];
        dw[(r, r)] = g_x_r - g_r * s_mo[(r, r)];
        for s in (r + 1)..norb {
            let (e_r, e_s) = (orbital_energies[r], orbital_energies[s]);
            let g_r = occupations[r] * e_r;
            let g_s = occupations[s] * e_s;
            let f_mid = 0.5 * (occupations[r] + occupations[s]);
            let e_mid = 0.5 * (e_r + e_s);
            let fprime_mid = scale.occupation_derivative(f_mid, kt);
            let q_g = weight_difference_quotient(g_r, g_s, e_r, e_s, fprime_mid * e_mid + f_mid);
            let q_ge = weighted_energy_difference_quotient(
                g_r,
                g_s,
                e_r,
                e_s,
                fprime_mid * e_mid * e_mid + 2.0 * f_mid * e_mid,
            );
            let value = q_g * f_mo[(r, s)] - q_ge * s_mo[(r, s)];
            dw[(r, s)] = value;
            dw[(s, r)] = value;
        }
    }
    dw
}
