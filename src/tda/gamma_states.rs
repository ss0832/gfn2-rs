// SPDX-License-Identifier: GPL-3.0-or-later
//! Gamma-point excited-state drivers that start from an [`ElectronicResult`]:
//! the closed-shell entry points, the spin-adaptation step that combines
//! alpha/beta channels, and the open-shell (spin-polarized) TDA problem with its
//! dense and Davidson solvers.

use std::collections::BTreeMap;
use std::f64::consts::FRAC_1_SQRT_2;

use crate::basis::BasisSet;
use crate::electronic::ElectronicResult;
use crate::error::{Gfn2Error, Result};
use crate::linalg::{
    lowdin_solve_generalized, matrix_vector_product, symmetric_eigen_jacobi, Matrix,
};
use crate::math::Vec3;
use crate::model::Gfn2PbcModel;
use crate::spin::{apply_spin_polarization_fock, spin_polarization_state, SpinPolarizationOptions};
use crate::system::PeriodicSystem;

use super::davidson::{
    combine_vectors, dense_tda_cutoff, orthonormalize_against, projected_matrix,
    solve_tda_davidson_with_amplitudes_impl,
};
use super::{
    axpy, cphf_space_allow_empty, mo_matrix_element, transition_shell_charges_for_space,
    validate_closed_shell_tda, validate_integer_spin_tda, validate_open_shell_channel, vector_norm,
    SpinChannel, TdaOptions, TdaResult, TdaResultWithAmplitudes, TdaSpinAdaptation, TdaState,
};

pub fn solve_spin_adapted_td_gfn2(
    alpha_result: &TdaResultWithAmplitudes,
    beta_result: &TdaResultWithAmplitudes,
    options: TdaOptions,
) -> Result<(TdaResultWithAmplitudes, TdaResultWithAmplitudes)> {
    validate_result_amplitudes(alpha_result, "alpha")?;
    validate_result_amplitudes(beta_result, "beta")?;
    let n_states = options
        .n_states
        .min(alpha_result.result.states.len())
        .min(beta_result.result.states.len());
    let mut singlet_states = Vec::with_capacity(n_states);
    let mut triplet_states = Vec::with_capacity(n_states);
    let mut singlet_amplitudes = Vec::with_capacity(n_states);
    let mut triplet_amplitudes = Vec::with_capacity(n_states);
    for state_idx in 0..n_states {
        let alpha_state = &alpha_result.result.states[state_idx];
        let beta_state = &beta_result.result.states[state_idx];
        let alpha_amplitudes = &alpha_result.amplitudes[state_idx];
        let beta_amplitudes = &beta_result.amplitudes[state_idx];
        if alpha_amplitudes.len() != beta_amplitudes.len() {
            return Err(Gfn2Error::InvalidInput(format!(
                "TD-GFN2 alpha/beta amplitude dimensions differ for state {state_idx}"
            )));
        }
        let singlet_amp = spin_adapt_amplitudes(alpha_amplitudes, beta_amplitudes, 1.0);
        let triplet_amp = spin_adapt_amplitudes(alpha_amplitudes, beta_amplitudes, -1.0);
        let omega = 0.5 * (alpha_state.excitation_energy + beta_state.excitation_energy);
        let singlet_mu =
            (alpha_state.transition_dipole + beta_state.transition_dipole) * FRAC_1_SQRT_2;
        let triplet_mu =
            (alpha_state.transition_dipole - beta_state.transition_dipole) * FRAC_1_SQRT_2;
        let singlet_oscillator = if omega > 0.0 {
            (2.0 / 3.0) * omega * singlet_mu.norm2()
        } else {
            0.0
        };
        singlet_states.push(TdaState {
            excitation_energy: omega,
            oscillator_strength: singlet_oscillator,
            transition_dipole: singlet_mu,
            dominant_excitations: spin_adapted_dominant_excitations(
                &alpha_state.dominant_excitations,
                &beta_state.dominant_excitations,
                1.0,
                8,
            ),
        });
        triplet_states.push(TdaState {
            excitation_energy: omega,
            oscillator_strength: 0.0,
            transition_dipole: triplet_mu,
            dominant_excitations: spin_adapted_dominant_excitations(
                &alpha_state.dominant_excitations,
                &beta_state.dominant_excitations,
                -1.0,
                8,
            ),
        });
        singlet_amplitudes.push(singlet_amp);
        triplet_amplitudes.push(triplet_amp);
    }
    let n_iterations = alpha_result
        .result
        .n_iterations
        .max(beta_result.result.n_iterations);
    let converged = alpha_result.result.converged && beta_result.result.converged;
    Ok((
        TdaResultWithAmplitudes {
            result: TdaResult {
                states: singlet_states,
                n_iterations,
                converged,
            },
            amplitudes: singlet_amplitudes,
        },
        TdaResultWithAmplitudes {
            result: TdaResult {
                states: triplet_states,
                n_iterations,
                converged,
            },
            amplitudes: triplet_amplitudes,
        },
    ))
}

pub fn solve_tda_from_electronic(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    electronic: &ElectronicResult,
    options: TdaOptions,
) -> Result<TdaResult> {
    Ok(solve_tda_from_electronic_with_amplitudes(system, model, electronic, options)?.result)
}

pub fn solve_tda_from_electronic_with_amplitudes(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    electronic: &ElectronicResult,
    options: TdaOptions,
) -> Result<TdaResultWithAmplitudes> {
    validate_closed_shell_tda(electronic)?;
    let eig = lowdin_solve_generalized(
        &electronic.fock,
        &electronic.integrals.overlap,
        options.davidson_tol.max(1.0e-12),
    )?;
    let shell_scc_kernel =
        crate::electronic::response_shell_scc_kernel_matrix(system, model, &electronic.basis)?;
    solve_tda_davidson_with_amplitudes_impl(
        &electronic.basis,
        &shell_scc_kernel,
        &eig.vectors,
        &eig.values,
        &electronic.occupations,
        &electronic.integrals.overlap,
        Some((
            &electronic.integrals.dipole_x,
            &electronic.integrals.dipole_y,
            &electronic.integrals.dipole_z,
        )),
        options,
    )
}

pub fn solve_spin_conserving_open_shell_tda_from_electronic(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    electronic: &ElectronicResult,
    spin_polarization: &SpinPolarizationOptions,
    options: TdaOptions,
) -> Result<TdaResult> {
    Ok(
        solve_spin_conserving_open_shell_td_gfn2_from_electronic_with_amplitudes(
            system,
            model,
            electronic,
            spin_polarization,
            options,
        )?
        .result,
    )
}

pub fn solve_spin_conserving_open_shell_td_gfn2_from_electronic_with_amplitudes(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    electronic: &ElectronicResult,
    spin_polarization: &SpinPolarizationOptions,
    options: TdaOptions,
) -> Result<TdaResultWithAmplitudes> {
    validate_integer_spin_tda(electronic)?;
    if electronic.unpaired_electrons == 0
        && electronic
            .alpha_occupations
            .iter()
            .zip(electronic.beta_occupations.iter())
            .all(|(&a, &b)| (a - b).abs() <= 1.0e-8)
    {
        return solve_tda_from_electronic_with_amplitudes(system, model, electronic, options);
    }
    if !spin_polarization.enabled {
        return Err(Gfn2Error::InvalidInput(
            "open-shell TD-GFN2 requires spin-polarization options used to build the UHF reference"
                .to_string(),
        ));
    }
    let spin_state = spin_polarization_state(
        &electronic.basis,
        &spin_polarization.parameters,
        &electronic.spin_shell_magnetizations,
    )?;
    let (fock_alpha, fock_beta) = apply_spin_polarization_fock(
        &electronic.basis,
        &electronic.integrals.overlap,
        &electronic.fock,
        &spin_state.shell_potentials,
    )?;
    let eig_alpha = lowdin_solve_generalized(
        &fock_alpha,
        &electronic.integrals.overlap,
        options.davidson_tol.max(1.0e-12),
    )?;
    let eig_beta = lowdin_solve_generalized(
        &fock_beta,
        &electronic.integrals.overlap,
        options.davidson_tol.max(1.0e-12),
    )?;
    let shell_scc_kernel =
        crate::electronic::response_shell_scc_kernel_matrix(system, model, &electronic.basis)?;
    solve_open_shell_tda_dense_impl(
        &electronic.basis,
        &shell_scc_kernel,
        &eig_alpha.vectors,
        &eig_alpha.values,
        &electronic.alpha_occupations,
        &eig_beta.vectors,
        &eig_beta.values,
        &electronic.beta_occupations,
        &electronic.integrals.overlap,
        Some((
            &electronic.integrals.dipole_x,
            &electronic.integrals.dipole_y,
            &electronic.integrals.dipole_z,
        )),
        options,
    )
}

#[allow(clippy::too_many_arguments)]
fn solve_open_shell_tda_dense_impl(
    basis: &BasisSet,
    shell_scc_kernel: &Matrix,
    alpha_mos: &Matrix,
    alpha_energies: &[f64],
    alpha_occupations: &[f64],
    beta_mos: &Matrix,
    beta_energies: &[f64],
    beta_occupations: &[f64],
    overlap: &Matrix,
    dipoles: Option<(&Matrix, &Matrix, &Matrix)>,
    options: TdaOptions,
) -> Result<TdaResultWithAmplitudes> {
    let _profile = crate::profile::scope("td_gfn2.open_shell.solve");
    let problem = OpenShellTdaProblem::build(
        basis,
        shell_scc_kernel,
        alpha_mos,
        alpha_energies,
        alpha_occupations,
        beta_mos,
        beta_energies,
        beta_occupations,
        overlap,
    )?;
    if options.spin_adaptation != TdaSpinAdaptation::SpinConserving {
        return solve_open_shell_spin_adapted_tda_problem_with_amplitudes(
            &problem, dipoles, options,
        );
    }
    solve_open_shell_tda_problem_with_amplitudes(&problem, dipoles, options)
}

fn solve_open_shell_tda_problem_with_amplitudes(
    problem: &OpenShellTdaProblem<'_>,
    dipoles: Option<(&Matrix, &Matrix, &Matrix)>,
    options: TdaOptions,
) -> Result<TdaResultWithAmplitudes> {
    if problem.len() <= dense_tda_cutoff(options) {
        return solve_open_shell_tda_problem_dense(problem, dipoles, options);
    }
    solve_open_shell_tda_problem_davidson(problem, dipoles, options)
}

fn solve_open_shell_tda_problem_dense(
    problem: &OpenShellTdaProblem<'_>,
    dipoles: Option<(&Matrix, &Matrix, &Matrix)>,
    options: TdaOptions,
) -> Result<TdaResultWithAmplitudes> {
    let _profile = crate::profile::scope("td_gfn2.open_shell.solve_dense_matrix");
    let n = problem.len();
    let mut a = Matrix::zeros(n, n);
    for col in 0..n {
        let mut unit = vec![0.0_f64; n];
        unit[col] = 1.0;
        let sigma = problem.sigma(&unit)?;
        for row in 0..n {
            a[(row, col)] = sigma[row];
        }
    }
    for i in 0..n {
        for j in 0..i {
            let avg = 0.5 * (a[(i, j)] + a[(j, i)]);
            a[(i, j)] = avg;
            a[(j, i)] = avg;
        }
    }
    let eig = symmetric_eigen_jacobi(&a, options.davidson_tol.max(1.0e-12), 100 * n.max(1))?;
    let n_states = options.n_states.min(n);
    let mut states = Vec::with_capacity(n_states);
    let mut state_amplitudes = Vec::with_capacity(n_states);
    for state in 0..n_states {
        let amplitudes = eig.vectors.column(state);
        let transition_dipole = if let Some((dx, dy, dz)) = dipoles {
            problem.transition_dipole(&amplitudes, dx, dy, dz)?
        } else {
            Vec3::zero()
        };
        let omega = eig.values[state];
        let oscillator_strength = if omega > 0.0 {
            (2.0 / 3.0) * omega * transition_dipole.norm2()
        } else {
            0.0
        };
        states.push(TdaState {
            excitation_energy: omega,
            oscillator_strength,
            transition_dipole,
            dominant_excitations: problem.dominant_excitations(&amplitudes, 8),
        });
        state_amplitudes.push(amplitudes);
    }
    Ok(TdaResultWithAmplitudes {
        result: TdaResult {
            states,
            n_iterations: 1,
            converged: true,
        },
        amplitudes: state_amplitudes,
    })
}

fn solve_open_shell_tda_problem_davidson(
    problem: &OpenShellTdaProblem<'_>,
    dipoles: Option<(&Matrix, &Matrix, &Matrix)>,
    options: TdaOptions,
) -> Result<TdaResultWithAmplitudes> {
    let _profile = crate::profile::scope("td_gfn2.open_shell.solve_davidson");
    let n = problem.len();
    if n == 0 || options.n_states == 0 {
        return Ok(TdaResultWithAmplitudes {
            result: TdaResult {
                states: Vec::new(),
                n_iterations: 0,
                converged: true,
            },
            amplitudes: Vec::new(),
        });
    }
    let n_states = options.n_states.min(n);
    let tol = options.davidson_tol.max(1.0e-12);
    let max_iter = options.max_davidson_iter.max(1);
    let diagonal = &problem.diagonal;

    let n_guess = (n_states * options.n_guess_multiplier.max(1))
        .max(n_states + 2)
        .min(n);
    let mut order = (0..n).collect::<Vec<_>>();
    order.sort_by(|&lhs, &rhs| {
        diagonal[lhs]
            .partial_cmp(&diagonal[rhs])
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    let mut basis_vectors = Vec::<Vec<f64>>::with_capacity(n_guess);
    for &idx in order.iter().take(n_guess) {
        let mut unit = vec![0.0; n];
        unit[idx] = 1.0;
        basis_vectors.push(unit);
    }
    let mut sigma_vectors = Vec::with_capacity(basis_vectors.len());
    for vector in &basis_vectors {
        sigma_vectors.push(problem.sigma(vector)?);
    }

    let max_subspace =
        n.min((n_states * options.n_guess_multiplier.max(4) * 4).max(n_guess + n_states + 4));
    let mut final_values = Vec::new();
    let mut final_vectors = Vec::new();
    let mut final_converged = false;
    let mut iterations = 0;

    for iter in 1..=max_iter {
        iterations = iter;
        let projected = {
            let _p = crate::profile::scope("td_gfn2.davidson.projected_matrix");
            projected_matrix(&basis_vectors, &sigma_vectors)?
        };
        let eig = {
            let _p = crate::profile::scope("td_gfn2.davidson.subspace_eigen");
            symmetric_eigen_jacobi(
                &projected,
                tol,
                100 * projected.rows().max(1) * projected.rows().max(1),
            )?
        };
        let take = n_states.min(eig.values.len());
        let mut ritz_values = Vec::with_capacity(take);
        let mut ritz_vectors = Vec::with_capacity(take);
        let mut residuals = Vec::with_capacity(take);
        let mut converged_count = 0;

        for state in 0..take {
            let sub = eig.vectors.column(state);
            let x = combine_vectors(&basis_vectors, &sub);
            let ax = combine_vectors(&sigma_vectors, &sub);
            let omega = eig.values[state];
            let mut residual = ax.clone();
            axpy(&mut residual, &x, -omega);
            let rnorm = vector_norm(&residual);
            if rnorm <= tol {
                converged_count += 1;
            }
            ritz_values.push(omega);
            ritz_vectors.push(x);
            residuals.push(residual);
        }

        if converged_count >= take {
            final_values = ritz_values;
            final_vectors = ritz_vectors;
            final_converged = true;
            break;
        }

        let mut corrections = Vec::new();
        for state in 0..take {
            if vector_norm(&residuals[state]) <= tol {
                continue;
            }
            let omega = ritz_values[state];
            let mut correction = residuals[state]
                .iter()
                .zip(diagonal.iter())
                .map(|(&r, &d)| {
                    let denom = omega - d;
                    if denom.abs() > 1.0e-8 {
                        r / denom
                    } else {
                        let safe = if denom >= 0.0 { 1.0e-8 } else { -1.0e-8 };
                        r / safe
                    }
                })
                .collect::<Vec<_>>();
            if orthonormalize_against(&mut correction, &basis_vectors, &corrections, 1.0e-10) {
                corrections.push(correction);
            }
        }

        if corrections.is_empty() || basis_vectors.len() + corrections.len() > max_subspace {
            final_values = ritz_values;
            final_vectors = ritz_vectors;
            final_converged = false;
            break;
        }

        let mut new_sigmas = Vec::with_capacity(corrections.len());
        for correction in &corrections {
            new_sigmas.push(problem.sigma(correction)?);
        }
        basis_vectors.extend(corrections);
        sigma_vectors.extend(new_sigmas);

        final_values = ritz_values;
        final_vectors = ritz_vectors;
    }

    let mut states = Vec::with_capacity(final_vectors.len());
    let mut state_amplitudes = Vec::with_capacity(final_vectors.len());
    for (omega, amplitudes) in final_values.into_iter().zip(final_vectors.into_iter()) {
        let transition_dipole = if let Some((dx, dy, dz)) = dipoles {
            problem.transition_dipole(&amplitudes, dx, dy, dz)?
        } else {
            Vec3::zero()
        };
        let oscillator_strength = if omega > 0.0 {
            (2.0 / 3.0) * omega * transition_dipole.norm2()
        } else {
            0.0
        };
        states.push(TdaState {
            excitation_energy: omega,
            oscillator_strength,
            transition_dipole,
            dominant_excitations: problem.dominant_excitations(&amplitudes, 8),
        });
        state_amplitudes.push(amplitudes);
    }
    Ok(TdaResultWithAmplitudes {
        result: TdaResult {
            states,
            n_iterations: iterations,
            converged: final_converged,
        },
        amplitudes: state_amplitudes,
    })
}

fn solve_open_shell_spin_adapted_tda_problem_with_amplitudes(
    problem: &OpenShellTdaProblem<'_>,
    dipoles: Option<(&Matrix, &Matrix, &Matrix)>,
    options: TdaOptions,
) -> Result<TdaResultWithAmplitudes> {
    let _profile = crate::profile::scope("td_gfn2.open_shell.solve_spin_adapted");
    let alpha_indices = problem.spin_channel_indices(SpinChannel::Alpha);
    let beta_indices = problem.spin_channel_indices(SpinChannel::Beta);
    if problem.spin_adapted_oscillator_allowed(options)? {
        let mut fallback = options;
        fallback.spin_adaptation = TdaSpinAdaptation::SpinConserving;
        return solve_open_shell_tda_problem_with_amplitudes(problem, dipoles, fallback);
    }
    validate_matching_open_shell_spin_pairs(problem, &alpha_indices, &beta_indices)?;
    let beta_sign = problem.spin_adapted_beta_sign(options)?;
    let n = alpha_indices.len();
    let mut a = Matrix::zeros(n, n);
    for col in 0..n {
        let mut unit = vec![0.0_f64; n];
        unit[col] = 1.0;
        let sigma = open_shell_spin_adapted_sigma(
            problem,
            &alpha_indices,
            &beta_indices,
            beta_sign,
            &unit,
        )?;
        for row in 0..n {
            a[(row, col)] = sigma[row];
        }
    }
    for i in 0..n {
        for j in 0..i {
            let avg = 0.5 * (a[(i, j)] + a[(j, i)]);
            a[(i, j)] = avg;
            a[(j, i)] = avg;
        }
    }
    let eig = symmetric_eigen_jacobi(&a, options.davidson_tol.max(1.0e-12), 100 * n.max(1))?;
    let n_states = options.n_states.min(n);
    let oscillator_allowed = problem.spin_adapted_oscillator_allowed(options)?;
    let mut states = Vec::with_capacity(n_states);
    let mut state_amplitudes = Vec::with_capacity(n_states);
    for state in 0..n_states {
        let reduced = eig.vectors.column(state);
        let full = open_shell_spin_adapted_full_amplitudes(
            problem.len(),
            &alpha_indices,
            &beta_indices,
            beta_sign,
            &reduced,
        )?;
        let transition_dipole = if oscillator_allowed {
            if let Some((dx, dy, dz)) = dipoles {
                problem.transition_dipole(&full, dx, dy, dz)?
            } else {
                Vec3::zero()
            }
        } else {
            Vec3::zero()
        };
        let omega = eig.values[state];
        let oscillator_strength = if oscillator_allowed && omega > 0.0 {
            (2.0 / 3.0) * omega * transition_dipole.norm2()
        } else {
            0.0
        };
        states.push(TdaState {
            excitation_energy: omega,
            oscillator_strength,
            transition_dipole,
            dominant_excitations: problem.dominant_excitations_from_indices(
                &reduced,
                Some(&alpha_indices),
                8,
                false,
            ),
        });
        state_amplitudes.push(full);
    }
    Ok(TdaResultWithAmplitudes {
        result: TdaResult {
            states,
            n_iterations: 1,
            converged: true,
        },
        amplitudes: state_amplitudes,
    })
}

fn validate_result_amplitudes(result: &TdaResultWithAmplitudes, name: &str) -> Result<()> {
    if result.result.states.len() != result.amplitudes.len() {
        return Err(Gfn2Error::InvalidInput(format!(
            "TD-GFN2 {name} result has {} states but {} amplitude vectors",
            result.result.states.len(),
            result.amplitudes.len()
        )));
    }
    Ok(())
}

fn spin_adapt_amplitudes(alpha: &[f64], beta: &[f64], beta_sign: f64) -> Vec<f64> {
    alpha
        .iter()
        .zip(beta.iter())
        .map(|(&a, &b)| (a + beta_sign * b) * FRAC_1_SQRT_2)
        .collect()
}

fn spin_adapted_dominant_excitations(
    alpha: &[(usize, usize, f64)],
    beta: &[(usize, usize, f64)],
    beta_sign: f64,
    max_items: usize,
) -> Vec<(usize, usize, f64)> {
    let mut by_pair = BTreeMap::<(usize, usize), f64>::new();
    for &(i, a, c) in alpha {
        *by_pair.entry((i, a)).or_insert(0.0) += c * FRAC_1_SQRT_2;
    }
    for &(i, a, c) in beta {
        *by_pair.entry((i, a)).or_insert(0.0) += beta_sign * c * FRAC_1_SQRT_2;
    }
    let mut items = by_pair
        .into_iter()
        .map(|((i, a), c)| (i, a, c))
        .collect::<Vec<_>>();
    items.sort_by(|lhs, rhs| {
        rhs.2
            .abs()
            .partial_cmp(&lhs.2.abs())
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    items.truncate(max_items);
    items
}

#[derive(Clone, Debug)]
// pub(crate) for the module split
pub(crate) struct OpenShellTdaProblem<'a> {
    shell_scc_kernel: &'a Matrix,
    pub(crate) alpha_mos: &'a Matrix,
    pub(crate) beta_mos: &'a Matrix,
    pub(crate) alpha_occupations: &'a [f64],
    pub(crate) beta_occupations: &'a [f64],
    diagonal: Vec<f64>,
    transition_shell_charges: Vec<Vec<f64>>,
    pub(crate) labels: Vec<OpenShellExcitation>,
}

#[derive(Clone, Copy, Debug)]
// pub(crate) for the module split
pub(crate) struct OpenShellExcitation {
    pub(crate) spin: SpinChannel,
    pub(crate) occupied: usize,
    pub(crate) virtual_orbital: usize,
}

impl<'a> OpenShellTdaProblem<'a> {
    #[allow(clippy::too_many_arguments)]
    // pub(crate) for the module split
    pub(crate) fn build(
        basis: &BasisSet,
        shell_scc_kernel: &'a Matrix,
        alpha_mos: &'a Matrix,
        alpha_energies: &[f64],
        alpha_occupations: &'a [f64],
        beta_mos: &'a Matrix,
        beta_energies: &[f64],
        beta_occupations: &'a [f64],
        overlap: &Matrix,
    ) -> Result<Self> {
        let alpha_space = cphf_space_allow_empty(alpha_occupations)?;
        let beta_space = cphf_space_allow_empty(beta_occupations)?;
        validate_open_shell_channel(alpha_mos, alpha_energies, alpha_occupations, "alpha")?;
        validate_open_shell_channel(beta_mos, beta_energies, beta_occupations, "beta")?;
        let alpha_transition =
            transition_shell_charges_for_space(basis, alpha_mos, &alpha_space, overlap)?;
        let beta_transition =
            transition_shell_charges_for_space(basis, beta_mos, &beta_space, overlap)?;
        let mut diagonal = Vec::with_capacity(alpha_space.len() + beta_space.len());
        let mut transitions = Vec::with_capacity(alpha_space.len() + beta_space.len());
        let mut labels = Vec::with_capacity(alpha_space.len() + beta_space.len());
        for (idx, &(i, a)) in alpha_space.pairs.iter().enumerate() {
            diagonal.push(alpha_energies[a] - alpha_energies[i]);
            transitions.push(alpha_transition[idx].clone());
            labels.push(OpenShellExcitation {
                spin: SpinChannel::Alpha,
                occupied: i,
                virtual_orbital: a,
            });
        }
        for (idx, &(i, a)) in beta_space.pairs.iter().enumerate() {
            diagonal.push(beta_energies[a] - beta_energies[i]);
            transitions.push(beta_transition[idx].clone());
            labels.push(OpenShellExcitation {
                spin: SpinChannel::Beta,
                occupied: i,
                virtual_orbital: a,
            });
        }
        if diagonal.is_empty() {
            return Err(Gfn2Error::InvalidInput(
                "open-shell TDA requires at least one spin-conserving occupied-virtual pair"
                    .to_string(),
            ));
        }
        Ok(Self {
            shell_scc_kernel,
            alpha_mos,
            beta_mos,
            alpha_occupations,
            beta_occupations,
            diagonal,
            transition_shell_charges: transitions,
            labels,
        })
    }

    // pub(crate) for the module split
    pub(crate) fn len(&self) -> usize {
        self.diagonal.len()
    }

    /// `Q = sum_labels t_label q_label` in the TDA transition-charge
    /// convention (one-sided `C_i (S C_a)` shell populations).
    pub(crate) fn contracted_transition_charges(&self, amplitudes: &[f64]) -> Result<Vec<f64>> {
        if amplitudes.len() != self.transition_shell_charges.len() {
            return Err(Gfn2Error::InvalidInput(
                "open-shell TDA amplitude/transition-charge length mismatch".to_string(),
            ));
        }
        let nshell = self.shell_scc_kernel.rows();
        let mut out = vec![0.0_f64; nshell];
        for (q, &t) in self.transition_shell_charges.iter().zip(amplitudes.iter()) {
            if t == 0.0 {
                continue;
            }
            for (dst, &src) in out.iter_mut().zip(q.iter()) {
                *dst += t * src;
            }
        }
        Ok(out)
    }

    /// The SCC kernel the TDA coupling uses.
    pub(crate) fn kernel(&self) -> &Matrix {
        self.shell_scc_kernel
    }

    fn spin_channel_indices(&self, spin: SpinChannel) -> Vec<usize> {
        self.labels
            .iter()
            .enumerate()
            .filter_map(|(idx, label)| (label.spin == spin).then_some(idx))
            .collect()
    }

    fn reference_multiplicity(&self) -> Result<usize> {
        let n_alpha = self.alpha_occupations.iter().sum::<f64>();
        let n_beta = self.beta_occupations.iter().sum::<f64>();
        let unpaired = (n_alpha - n_beta).abs().round();
        if ((n_alpha - n_beta).abs() - unpaired).abs() > 1.0e-8 {
            return Err(Gfn2Error::InvalidInput(
                "open-shell TD-GFN2 reference spin population is not integer".to_string(),
            ));
        }
        Ok(unpaired as usize + 1)
    }

    fn spin_adapted_beta_sign(&self, options: TdaOptions) -> Result<f64> {
        let Some(target_multiplicity) = options.spin_adaptation.target_multiplicity() else {
            return Ok(1.0);
        };
        let reference_multiplicity = self.reference_multiplicity()?;
        if target_multiplicity == reference_multiplicity {
            return Ok(1.0);
        }
        if target_multiplicity == reference_multiplicity + 2 {
            return Ok(-1.0);
        }
        if reference_multiplicity == 1 && target_multiplicity == 3 {
            return Ok(-1.0);
        }
        Err(Gfn2Error::InvalidInput(format!(
            "spin-pure open-shell TD-GFN2 target multiplicity {target_multiplicity} requires spin-flip CSF response from reference multiplicity {reference_multiplicity}; the current analytical-gradient contraction supports the spin-conserving spin-adapted sectors M and M+2"
        )))
    }

    fn spin_adapted_oscillator_allowed(&self, options: TdaOptions) -> Result<bool> {
        let Some(target_multiplicity) = options.spin_adaptation.target_multiplicity() else {
            return Ok(true);
        };
        Ok(target_multiplicity == self.reference_multiplicity()?)
    }

    // pub(crate) for the module split
    pub(crate) fn sigma(&self, amplitudes: &[f64]) -> Result<Vec<f64>> {
        if amplitudes.len() != self.len() {
            return Err(Gfn2Error::InvalidInput(format!(
                "open-shell TDA vector has length {}, expected {}",
                amplitudes.len(),
                self.len()
            )));
        }
        let nshell = self.shell_scc_kernel.rows();
        if self.shell_scc_kernel.cols() != nshell {
            return Err(Gfn2Error::InvalidInput(
                "open-shell TDA SCC kernel must be square".to_string(),
            ));
        }
        let mut induced = vec![0.0_f64; nshell];
        for (qia, &amp) in self.transition_shell_charges.iter().zip(amplitudes.iter()) {
            for shell in 0..nshell {
                induced[shell] += qia[shell] * amp;
            }
        }
        let potential = matrix_vector_product(self.shell_scc_kernel, &induced)?;
        let mut out = vec![0.0; self.len()];
        for idx in 0..self.len() {
            let coupling = self.transition_shell_charges[idx]
                .iter()
                .zip(potential.iter())
                .map(|(&q, &v)| q * v)
                .sum::<f64>();
            out[idx] = self.diagonal[idx] * amplitudes[idx] + coupling;
        }
        Ok(out)
    }

    fn transition_dipole(
        &self,
        amplitudes: &[f64],
        dipole_x: &Matrix,
        dipole_y: &Matrix,
        dipole_z: &Matrix,
    ) -> Result<Vec3> {
        if amplitudes.len() != self.len() {
            return Err(Gfn2Error::InvalidInput(
                "open-shell TDA transition-dipole amplitude length mismatch".to_string(),
            ));
        }
        let mut out = Vec3::zero();
        for (idx, label) in self.labels.iter().enumerate() {
            let (mos, occupations) = match label.spin {
                SpinChannel::Alpha => (self.alpha_mos, self.alpha_occupations),
                SpinChannel::Beta => (self.beta_mos, self.beta_occupations),
            };
            let weight = amplitudes[idx] * occupations[label.occupied].sqrt();
            out.x +=
                weight * mo_matrix_element(mos, dipole_x, label.occupied, label.virtual_orbital);
            out.y +=
                weight * mo_matrix_element(mos, dipole_y, label.occupied, label.virtual_orbital);
            out.z +=
                weight * mo_matrix_element(mos, dipole_z, label.occupied, label.virtual_orbital);
        }
        Ok(out)
    }

    fn dominant_excitations(
        &self,
        amplitudes: &[f64],
        max_items: usize,
    ) -> Vec<(usize, usize, f64)> {
        self.dominant_excitations_from_indices(amplitudes, None, max_items, true)
    }

    fn dominant_excitations_from_indices(
        &self,
        amplitudes: &[f64],
        indices: Option<&[usize]>,
        max_items: usize,
        include_spin_offset: bool,
    ) -> Vec<(usize, usize, f64)> {
        let beta_offset = self.alpha_occupations.len();
        let mut items = match indices {
            Some(indices) => indices
                .iter()
                .zip(amplitudes.iter())
                .map(|(&global_idx, &c)| {
                    let label = self.labels[global_idx];
                    match label.spin {
                        SpinChannel::Alpha => (label.occupied, label.virtual_orbital, c),
                        SpinChannel::Beta if include_spin_offset => (
                            label.occupied + beta_offset,
                            label.virtual_orbital + beta_offset,
                            c,
                        ),
                        SpinChannel::Beta => (label.occupied, label.virtual_orbital, c),
                    }
                })
                .collect::<Vec<_>>(),
            None => self
                .labels
                .iter()
                .zip(amplitudes.iter())
                .map(|(label, &c)| match label.spin {
                    SpinChannel::Alpha => (label.occupied, label.virtual_orbital, c),
                    SpinChannel::Beta if include_spin_offset => (
                        label.occupied + beta_offset,
                        label.virtual_orbital + beta_offset,
                        c,
                    ),
                    SpinChannel::Beta => (label.occupied, label.virtual_orbital, c),
                })
                .collect::<Vec<_>>(),
        };
        items.sort_by(|a, b| {
            b.2.abs()
                .partial_cmp(&a.2.abs())
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        items.truncate(max_items);
        items
    }
}

fn validate_matching_open_shell_spin_pairs(
    problem: &OpenShellTdaProblem<'_>,
    alpha_indices: &[usize],
    beta_indices: &[usize],
) -> Result<()> {
    if alpha_indices.is_empty() || beta_indices.is_empty() {
        return Err(Gfn2Error::InvalidInput(format!(
            "spin-adapted open-shell TD-GFN2 requires alpha and beta occupied-virtual pairs; alpha={}, beta={}",
            alpha_indices.len(),
            beta_indices.len()
        )));
    }
    if alpha_indices.len() != beta_indices.len() {
        return Err(Gfn2Error::InvalidInput(format!(
            "spin-adapted open-shell TD-GFN2 requires matching alpha/beta pair counts; alpha={}, beta={}",
            alpha_indices.len(),
            beta_indices.len()
        )));
    }
    for (pair_idx, (&alpha_idx, &beta_idx)) in
        alpha_indices.iter().zip(beta_indices.iter()).enumerate()
    {
        let alpha = problem.labels[alpha_idx];
        let beta = problem.labels[beta_idx];
        if alpha.occupied != beta.occupied || alpha.virtual_orbital != beta.virtual_orbital {
            return Err(Gfn2Error::InvalidInput(format!(
                "spin-adapted open-shell TD-GFN2 requires matching alpha/beta occupied-virtual labels; pair {pair_idx} differs"
            )));
        }
    }
    Ok(())
}

fn open_shell_spin_adapted_full_amplitudes(
    n_full: usize,
    alpha_indices: &[usize],
    beta_indices: &[usize],
    beta_sign: f64,
    amplitudes: &[f64],
) -> Result<Vec<f64>> {
    if alpha_indices.len() != beta_indices.len() || alpha_indices.len() != amplitudes.len() {
        return Err(Gfn2Error::InvalidInput(
            "open-shell spin-adapted TDA vector length mismatch".to_string(),
        ));
    }
    let mut full = vec![0.0_f64; n_full];
    for ((&alpha_idx, &beta_idx), &amp) in alpha_indices
        .iter()
        .zip(beta_indices.iter())
        .zip(amplitudes.iter())
    {
        if alpha_idx >= n_full || beta_idx >= n_full {
            return Err(Gfn2Error::InvalidInput(
                "open-shell spin-adapted TDA index is out of range".to_string(),
            ));
        }
        full[alpha_idx] = amp * FRAC_1_SQRT_2;
        full[beta_idx] = beta_sign * amp * FRAC_1_SQRT_2;
    }
    Ok(full)
}

fn open_shell_spin_adapted_sigma(
    problem: &OpenShellTdaProblem<'_>,
    alpha_indices: &[usize],
    beta_indices: &[usize],
    beta_sign: f64,
    amplitudes: &[f64],
) -> Result<Vec<f64>> {
    let full = open_shell_spin_adapted_full_amplitudes(
        problem.len(),
        alpha_indices,
        beta_indices,
        beta_sign,
        amplitudes,
    )?;
    let sigma = problem.sigma(&full)?;
    Ok(alpha_indices
        .iter()
        .zip(beta_indices.iter())
        .map(|(&alpha_idx, &beta_idx)| {
            (sigma[alpha_idx] + beta_sign * sigma[beta_idx]) * FRAC_1_SQRT_2
        })
        .collect())
}
