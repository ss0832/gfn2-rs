// SPDX-License-Identifier: GPL-3.0-or-later
//! Closed-shell TDA eigensolvers: the dense Jacobi path and the iterative
//! Davidson path, plus the subspace machinery (guess vectors, projected matrix,
//! orthonormalization) they share.

use crate::basis::BasisSet;
use crate::cphf::{transition_shell_charges, CphfSpace};
use crate::error::{Gfn2Error, Result};
use crate::linalg::{symmetric_eigen_jacobi, Matrix};
use crate::math::Vec3;

use super::sigma::closed_shell_tda_sigma_vectors_precomputed;
use super::{
    axpy, dominant_excitations, dot, orbital_gaps_for_space, precompute_weighted_mo_dipoles,
    transition_dipole_from_weighted, vector_norm, ClosedShellSpinChannel, TdaOptions, TdaResult,
    TdaResultWithAmplitudes, TdaState,
};

pub fn solve_tda_dense(
    basis: &BasisSet,
    shell_scc_kernel: &Matrix,
    mos: &Matrix,
    orbital_energies: &[f64],
    occupations: &[f64],
    overlap: &Matrix,
    options: TdaOptions,
) -> Result<TdaResult> {
    Ok(solve_tda_dense_with_amplitudes_impl(
        basis,
        shell_scc_kernel,
        mos,
        orbital_energies,
        occupations,
        overlap,
        None,
        options,
    )?
    .result)
}

pub fn solve_tda_davidson(
    basis: &BasisSet,
    shell_scc_kernel: &Matrix,
    mos: &Matrix,
    orbital_energies: &[f64],
    occupations: &[f64],
    overlap: &Matrix,
    options: TdaOptions,
) -> Result<TdaResult> {
    Ok(solve_tda_davidson_with_amplitudes_impl(
        basis,
        shell_scc_kernel,
        mos,
        orbital_energies,
        occupations,
        overlap,
        None,
        options,
    )?
    .result)
}

pub fn solve_tda_davidson_with_amplitudes(
    basis: &BasisSet,
    shell_scc_kernel: &Matrix,
    mos: &Matrix,
    orbital_energies: &[f64],
    occupations: &[f64],
    overlap: &Matrix,
    options: TdaOptions,
) -> Result<TdaResultWithAmplitudes> {
    solve_tda_davidson_with_amplitudes_impl(
        basis,
        shell_scc_kernel,
        mos,
        orbital_energies,
        occupations,
        overlap,
        None,
        options,
    )
}

fn solve_tda_dense_with_amplitudes_impl(
    basis: &BasisSet,
    shell_scc_kernel: &Matrix,
    mos: &Matrix,
    orbital_energies: &[f64],
    occupations: &[f64],
    overlap: &Matrix,
    dipoles: Option<(&Matrix, &Matrix, &Matrix)>,
    options: TdaOptions,
) -> Result<TdaResultWithAmplitudes> {
    let _profile = crate::profile::scope("td_gfn2.gamma.solve_dense");
    let space = CphfSpace::from_occupations(occupations)?;
    let spin_channel = options.spin_adaptation.closed_shell_channel()?;
    let n = space.len();
    let orbital_gaps = orbital_gaps_for_space(&space, orbital_energies)?;
    let transition = match spin_channel {
        ClosedShellSpinChannel::Singlet => {
            let _profile = crate::profile::scope("td_gfn2.gamma.precompute_transition_charges");
            Some(transition_shell_charges(basis, mos, occupations, overlap)?)
        }
        ClosedShellSpinChannel::Triplet => None,
    };
    let mut a = Matrix::zeros(n, n);
    for col in 0..n {
        let mut unit = vec![0.0_f64; n];
        unit[col] = 1.0;
        let sigma = match spin_channel {
            ClosedShellSpinChannel::Singlet => closed_shell_tda_sigma_vectors_precomputed(
                shell_scc_kernel,
                &orbital_gaps,
                transition.as_deref(),
                2.0,
                &[unit],
            )?
            .remove(0),
            ClosedShellSpinChannel::Triplet => closed_shell_tda_sigma_vectors_precomputed(
                shell_scc_kernel,
                &orbital_gaps,
                None,
                0.0,
                &[unit],
            )?
            .remove(0),
        };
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
    let weighted_dipoles = match (spin_channel, dipoles) {
        (ClosedShellSpinChannel::Singlet, Some((dx, dy, dz))) => Some(
            precompute_weighted_mo_dipoles(mos, occupations, &space, dx, dy, dz)?,
        ),
        _ => None,
    };
    let mut states = Vec::with_capacity(n_states);
    let mut state_amplitudes = Vec::with_capacity(n_states);
    for state in 0..n_states {
        let amplitudes = eig.vectors.column(state);
        let transition_dipole = match &weighted_dipoles {
            Some(d) => transition_dipole_from_weighted(&amplitudes, d),
            None => Vec3::zero(),
        };
        let mu2 = transition_dipole.norm2();
        let omega = eig.values[state];
        let oscillator_strength = if omega > 0.0 {
            (2.0 / 3.0) * omega * mu2
        } else {
            0.0
        };
        states.push(TdaState {
            excitation_energy: omega,
            oscillator_strength,
            transition_dipole,
            dominant_excitations: dominant_excitations(occupations, &amplitudes, 8)?,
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

// pub(crate) for the module split
pub(crate) fn solve_tda_davidson_with_amplitudes_impl(
    basis: &BasisSet,
    shell_scc_kernel: &Matrix,
    mos: &Matrix,
    orbital_energies: &[f64],
    occupations: &[f64],
    overlap: &Matrix,
    dipoles: Option<(&Matrix, &Matrix, &Matrix)>,
    options: TdaOptions,
) -> Result<TdaResultWithAmplitudes> {
    let _profile = crate::profile::scope("td_gfn2.gamma.solve_davidson");
    let space = CphfSpace::from_occupations(occupations)?;
    let spin_channel = options.spin_adaptation.closed_shell_channel()?;
    let n = space.len();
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
    if n <= dense_tda_cutoff(options) {
        return solve_tda_dense_with_amplitudes_impl(
            basis,
            shell_scc_kernel,
            mos,
            orbital_energies,
            occupations,
            overlap,
            dipoles,
            options,
        );
    }

    let tol = options.davidson_tol.max(1.0e-12);
    let max_iter = options.max_davidson_iter.max(1);
    let diagonal = orbital_gaps_for_space(&space, orbital_energies)?;
    let transition = match spin_channel {
        ClosedShellSpinChannel::Singlet => {
            let _profile = crate::profile::scope("td_gfn2.gamma.precompute_transition_charges");
            Some(transition_shell_charges(basis, mos, occupations, overlap)?)
        }
        ClosedShellSpinChannel::Triplet => None,
    };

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
    let mut sigma_vectors = match spin_channel {
        ClosedShellSpinChannel::Singlet => closed_shell_tda_sigma_vectors_precomputed(
            shell_scc_kernel,
            &diagonal,
            transition.as_deref(),
            2.0,
            &basis_vectors,
        )?,
        ClosedShellSpinChannel::Triplet => closed_shell_tda_sigma_vectors_precomputed(
            shell_scc_kernel,
            &diagonal,
            None,
            0.0,
            &basis_vectors,
        )?,
    };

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

        let new_sigmas = match spin_channel {
            ClosedShellSpinChannel::Singlet => closed_shell_tda_sigma_vectors_precomputed(
                shell_scc_kernel,
                &diagonal,
                transition.as_deref(),
                2.0,
                &corrections,
            )?,
            ClosedShellSpinChannel::Triplet => closed_shell_tda_sigma_vectors_precomputed(
                shell_scc_kernel,
                &diagonal,
                None,
                0.0,
                &corrections,
            )?,
        };
        basis_vectors.extend(corrections);
        sigma_vectors.extend(new_sigmas);

        final_values = ritz_values;
        final_vectors = ritz_vectors;
    }

    let _pfinal = crate::profile::scope("td_gfn2.davidson.final_states");
    let weighted_dipoles = match (spin_channel, dipoles) {
        (ClosedShellSpinChannel::Singlet, Some((dx, dy, dz))) => Some(
            precompute_weighted_mo_dipoles(mos, occupations, &space, dx, dy, dz)?,
        ),
        _ => None,
    };
    let mut states = Vec::with_capacity(final_vectors.len());
    let mut state_amplitudes = Vec::with_capacity(final_vectors.len());
    for (omega, amplitudes) in final_values.into_iter().zip(final_vectors.into_iter()) {
        let transition_dipole = match &weighted_dipoles {
            Some(d) => transition_dipole_from_weighted(&amplitudes, d),
            None => Vec3::zero(),
        };
        let mu2 = transition_dipole.norm2();
        let oscillator_strength = if omega > 0.0 {
            (2.0 / 3.0) * omega * mu2
        } else {
            0.0
        };
        states.push(TdaState {
            excitation_energy: omega,
            oscillator_strength,
            transition_dipole,
            dominant_excitations: dominant_excitations(occupations, &amplitudes, 8)?,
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

// pub(crate) for the module split
pub(crate) fn dense_tda_cutoff(options: TdaOptions) -> usize {
    (options.n_states * options.n_guess_multiplier.max(1) * 2).max(32)
}

// pub(crate) for the module split
pub(crate) fn projected_matrix(basis_vectors: &[Vec<f64>], sigma_vectors: &[Vec<f64>]) -> Result<Matrix> {
    if basis_vectors.len() != sigma_vectors.len() {
        return Err(Gfn2Error::InvalidInput(
            "Davidson projected-space basis/sigma length mismatch".to_string(),
        ));
    }
    let n = basis_vectors.len();
    let mut out = Matrix::zeros(n, n);
    // The Rayleigh-Ritz matrix P[i][j] = <b_i | A b_j> is symmetric for the
    // symmetric TDA operator A, so compute only the upper triangle and mirror it
    // (halves the O(m^2 * len) dot products that dominate many-state Davidson).
    for i in 0..n {
        for j in i..n {
            let value = dot(&basis_vectors[i], &sigma_vectors[j]);
            out[(i, j)] = value;
            out[(j, i)] = value;
        }
    }
    Ok(out)
}

// pub(crate) for the module split
pub(crate) fn combine_vectors(vectors: &[Vec<f64>], coefficients: &[f64]) -> Vec<f64> {
    let n = vectors.first().map_or(0, Vec::len);
    let mut out = vec![0.0; n];
    for (vector, &coeff) in vectors.iter().zip(coefficients.iter()) {
        axpy(&mut out, vector, coeff);
    }
    out
}

// pub(crate) for the module split
pub(crate) fn orthonormalize_against(
    vector: &mut [f64],
    basis_vectors: &[Vec<f64>],
    pending_vectors: &[Vec<f64>],
    threshold: f64,
) -> bool {
    for basis in basis_vectors.iter().chain(pending_vectors.iter()) {
        let overlap = dot(vector, basis);
        axpy(vector, basis, -overlap);
    }
    let norm = vector_norm(vector);
    if norm <= threshold {
        return false;
    }
    for value in vector.iter_mut() {
        *value /= norm;
    }
    true
}
