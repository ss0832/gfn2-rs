// SPDX-License-Identifier: GPL-3.0-or-later
//! Regression tests for the coupled-perturbed SCF helpers.

use super::bloch::{
    add_bloch_metric_aes_rhs, add_bloch_metric_scc_rhs, add_bloch_occupied_metric_response,
    bloch_aes_multipoles_from_response, bloch_cartesian_ao_derivative_matrices,
    bloch_cartesian_cphf_rhs_vectors, bloch_complex_matvec, bloch_complex_mo_matrix_element,
    bloch_metric_aes_multipoles, bloch_phase, bloch_response_density, bloch_response_shell_charges,
    bloch_response_shell_charges_from_response, hermitize_complex_matrix_pair, BlochCphfPoint,
    BlochCphfProblem,
};
use super::gamma::aes_response_charged_cell;
use super::rhs_gamma::zero_bloch_ao_derivative_matrices;
use super::solver::{
    apply_scc_coupling_matrix_from_transition, assemble_hessian_pulay_response,
    assemble_hessian_response_from_rhs, cphf_rhs_vector, response_density,
    response_energy_weighted_density, solve_cphf, solve_cphf_with_deflation,
    solve_cphf_with_options,
};
use super::*;
use crate::electronic::{
    precompute_ao_image_integral_pairs, reconstruct_kpoint_gradient_bands,
    response_shell_scc_kernel_matrix, run_electronic_core, ElectronicOptions,
};
use crate::electronic::{KPointAoResponsePoint, KPointGradientBands};
use crate::integrals::IntegralOptions;
use crate::lattice::Lattice;
use crate::linalg::lowdin_solve_generalized;
use crate::math::Mat3;
use crate::model::Gfn2PbcModel;
use crate::native_gradient::native_ao_scalar_potentials;
use crate::system::Atom;
use crate::Quadrupole;
use std::path::PathBuf;

/// A Cartesian direction IS a parameter direction: feeding the geometric
/// solver's own `(dH0/dx, dS/dx)` matrices into the parameter-direction entry
/// point poses literally the same linear problem, so the two must agree.
///
/// This pins the piece [`solve_gamma_parameter_cphf_response`] leaves out and
/// [`solve_gamma_parameter_cphf_relaxed_response`] supplies: with `dS != 0` the
/// occupied-metric density feeds the SCC kernel, that kernel response belongs
/// in the RIGHT-HAND SIDE, and the returned `dW` needs its metric and
/// response-Fock halves. Without them the parameter path is wrong by ~1e-4 in
/// `dP` and ~1e-3 in `dW` on the one NN-xTB head that moves the basis.
///
/// SCC-only reference: with AES active the geometric RHS additionally carries
/// the `P . dm/dx` moment-derivative term, which is coordinate-specific and by
/// contract stays the caller's (see the relaxed entry point's doc).
#[test]
fn relaxed_parameter_response_reproduces_the_geometric_response() {
    let params = crate::params::Gfn2Parameters::from_file(param_path()).unwrap();
    let model = Gfn2PbcModel::new(params);
    let b = 1.8897259886_f64;
    let system = crate::system::PeriodicSystem::new(
        vec![
            Atom {
                z: 8,
                position: crate::math::Vec3::new(0.0, -0.0024138852 * b, 0.0),
            },
            Atom {
                z: 1,
                position: crate::math::Vec3::new(0.7620624543 * b, 0.5872069426 * b, 0.0),
            },
            Atom {
                z: 1,
                position: crate::math::Vec3::new(-0.7620624543 * b, 0.5872069426 * b, 0.0),
            },
        ],
        None,
    );
    let mut electronic_options = ElectronicOptions::default();
    electronic_options.enable_d4 = false;
    electronic_options.enable_d4_atm = false;
    electronic_options.enable_aes_scf = false;
    electronic_options.charge_tolerance = 1.0e-12;
    electronic_options.final_polish_iterations = 40;
    let electronic = run_electronic_core(&system, &model, electronic_options).unwrap();

    let shell_scc_kernel =
        response_shell_scc_kernel_matrix(&system, &model, &electronic.basis).unwrap();
    let zero_atom_shift = vec![0.0; system.atoms.len()];
    let ao_scalar = native_ao_scalar_potentials(
        &system,
        &model,
        &electronic.basis,
        &electronic.shell_charges,
        Some(&electronic.shell_scc_potential),
        &zero_atom_shift,
        model.cutoffs.scc_short_range,
    )
    .unwrap();
    let eig =
        lowdin_solve_generalized(&electronic.fock, &electronic.integrals.overlap, 1.0e-10).unwrap();
    let ao_options = AoDerivativeOptions {
        cutoff: model.cutoffs.integral,
        screening_threshold: 0.0,
    };
    let cphf_options = CphfOptions {
        tol: 1.0e-12,
        max_iter: 400,
    };
    let geometric = solve_gamma_cartesian_cphf_hessian_response(
        &system,
        &model.params,
        &electronic.basis,
        &shell_scc_kernel,
        &eig.vectors,
        &eig.values,
        &electronic.occupations,
        &electronic.integrals.overlap,
        &electronic.coordination_numbers,
        ao_options,
        cphf_options,
        CphfDerivativePotential {
            ao_scalar_potential: Some(&ao_scalar),
            ..CphfDerivativePotential::default()
        },
    )
    .unwrap();
    assert!(geometric.converged);

    // The solver's `h0_deriv` is the COMPLETE explicit Fock derivative and
    // `overlap_deriv` the overlap perturbation 窶・exactly the `(dH, dS)` pair the
    // parameter entry point takes.
    let perturbations: Vec<(Matrix, Matrix)> = geometric
        .derivative_matrices
        .iter()
        .map(|m| (m.h0_deriv.clone(), m.overlap_deriv.clone()))
        .collect();
    let (dp, dw) = super::gamma::solve_gamma_parameter_cphf_relaxed_response(
        &system,
        &model.params,
        &electronic.basis,
        &shell_scc_kernel,
        &eig.vectors,
        &eig.values,
        &electronic.occupations,
        &electronic.integrals.overlap,
        ao_options,
        cphf_options,
        None,
        &perturbations,
    )
    .unwrap();

    let mut max_dp = 0.0_f64;
    let mut max_dw = 0.0_f64;
    let mut scale = 0.0_f64;
    for coord in 0..perturbations.len() {
        max_dp = max_dp.max(dp[coord].max_abs_diff(&geometric.density_responses[coord]));
        max_dw = max_dw.max(
            dw[coord].max_abs_diff(&geometric.energy_weighted_density_responses[coord]),
        );
        for &v in geometric.density_responses[coord].as_slice() {
            scale = scale.max(v.abs());
        }
    }
    assert!(scale > 1.0e-3, "response is too small to be a real test");
    assert!(
        max_dp < 1.0e-9,
        "relaxed parameter dP deviates from the geometric dP by {max_dp:.3e} (scale {scale:.3e})"
    );
    assert!(
        max_dw < 1.0e-9,
        "relaxed parameter dW deviates from the geometric dW by {max_dw:.3e} (scale {scale:.3e})"
    );

    // The plain entry point, by contrast, is missing exactly those pieces, so it
    // must NOT agree 窶・the guard that this test is testing something.
    let (plain_dp, _) = super::gamma::solve_gamma_parameter_cphf_response(
        &system,
        &model.params,
        &electronic.basis,
        &shell_scc_kernel,
        &eig.vectors,
        &eig.values,
        &electronic.occupations,
        &electronic.integrals.overlap,
        ao_options,
        cphf_options,
        None,
        &perturbations,
    )
    .unwrap();
    let mut max_plain = 0.0_f64;
    for coord in 0..perturbations.len() {
        max_plain =
            max_plain.max(plain_dp[coord].max_abs_diff(&geometric.density_responses[coord]));
    }
    assert!(
        max_plain > 1.0e-6,
        "the plain parameter entry point unexpectedly matches the geometric response \
         ({max_plain:.3e}); this test no longer proves the relaxed path adds anything"
    );
}

/// Periodic H2 chain in a cubic cell — the k-point reference the Bloch CPHF
/// tests use (5 bohr gives enough dispersion to separate the k = 0 and
/// k = 1/2 gaps cleanly).
fn h2_chain_in_cell(r_bohr: f64, a: f64) -> crate::system::PeriodicSystem {
    let lattice = Lattice::new(
        Mat3::from_columns(
            crate::math::Vec3::new(a, 0.0, 0.0),
            crate::math::Vec3::new(0.0, a, 0.0),
            crate::math::Vec3::new(0.0, 0.0, a),
        ),
        [true, true, true],
    )
    .unwrap();
    crate::system::PeriodicSystem::new(
        vec![
            Atom {
                z: 1,
                position: crate::math::Vec3::new(0.0, 0.0, 0.0),
            },
            Atom {
                z: 1,
                position: crate::math::Vec3::new(r_bohr, 0.0, 0.0),
            },
        ],
        Some(lattice),
    )
}

/// CLOSED-SHELL REDUCTION PIN for the two-channel Bloch CPHF.
///
/// Split a converged closed-shell k-point reference into two identical spin
/// channels (each band occupation halved), switch the spin kernel and the
/// reference spin potentials off, and the two-channel band-gap derivatives must
/// reproduce the closed-shell ones exactly.
///
/// This is the test that pins every convention the two-channel path could get
/// wrong on its own — the per-channel occupation difference, the `1/2` in the
/// charge fold, the `sqrt(w_k)` scaling, and the AES induced response acting on
/// the SUMMED multipole response. A single open-shell finite-difference check
/// cannot separate those; this can, because it has an exact expected value.
#[test]
fn spin_bloch_band_gaps_reduce_to_the_closed_shell_solver() {
    let params = crate::params::Gfn2Parameters::from_file(param_path()).unwrap();
    let model = Gfn2PbcModel::new(params);
    let system = h2_chain_in_cell(1.45, 5.0);
    let mut electronic_options = ElectronicOptions::default();
    electronic_options.kpoint_grid = Some([2, 1, 1]);
    electronic_options.enable_d4 = false;
    electronic_options.enable_d4_atm = false;
    electronic_options.enable_aes_scf = true;
    electronic_options.enable_cn_hamiltonian = false;
    electronic_options.charge_tolerance = 1.0e-11;
    electronic_options.final_polish_iterations = 4;
    electronic_options.max_scf = 200;
    let electronic = run_electronic_core(&system, &model, electronic_options.clone()).unwrap();
    let basis = &electronic.basis;
    let nshell = basis.shells.len();

    let mut kernel = response_shell_scc_kernel_matrix(&system, &model, basis).unwrap();
    crate::hessian::add_third_order_response_kernel(&mut kernel, &model, &electronic).unwrap();
    let zero_atom_shift = vec![0.0; system.atoms.len()];
    let ao_scalar = native_ao_scalar_potentials(
        &system,
        &model,
        basis,
        &electronic.shell_charges,
        Some(&electronic.shell_scc_potential),
        &zero_atom_shift,
        model.cutoffs.scc_short_range,
    )
    .unwrap();
    let ao_scalar_derivs =
        crate::hessian::cphf_ao_scalar_potential_derivatives(&system, &model, &electronic, false)
            .unwrap();
    let aes_derivs = crate::hessian::cphf_aes_potential_derivatives(
        &system,
        &model,
        &electronic.multipoles,
        1.0e-5,
    )
    .unwrap();
    let aes_response_options = CphfAesResponseOptions {
        ewald: model.ewald,
        charged_cell: model.pbc_electrostatics.charged_cell,
        damping_cutoff: model.cutoffs.aes,
    };
    let derivative_potential = CphfDerivativePotential {
        ao_scalar_potential: Some(&ao_scalar),
        ao_scalar_potential_derivatives: Some(&ao_scalar_derivs),
        aes_potential: Some(&electronic.aes_potential),
        aes_potential_derivatives: Some(&aes_derivs),
        aes_response: Some(aes_response_options),
        ..CphfDerivativePotential::default()
    };
    let ao_options = AoDerivativeOptions {
        cutoff: model.cutoffs.integral,
        screening_threshold: 0.0,
    };
    let cphf_options = CphfOptions {
        tol: 1.0e-12,
        max_iter: 400,
    };
    let bands =
        reconstruct_kpoint_gradient_bands(&system, &model, &electronic, &electronic_options)
            .unwrap();
    assert!(
        bands.beta.is_none(),
        "premise: this reference is closed shell"
    );

    // Requested labels: the highest occupied -> lowest virtual pair at each k.
    let mut labels_closed: Vec<(usize, usize, usize)> = Vec::new();
    for (k_index, point) in bands.closed_or_common.iter().enumerate() {
        let occ = point
            .bands
            .iter()
            .enumerate()
            .filter(|(_, b)| b.occupation > 1.0e-8)
            .map(|(i, _)| i)
            .next_back()
            .expect("an occupied band");
        let virt = point
            .bands
            .iter()
            .enumerate()
            .find(|(_, b)| b.occupation <= 1.0e-8)
            .map(|(i, _)| i)
            .expect("a virtual band");
        labels_closed.push((k_index, occ, virt));
    }
    let (closed_gaps, _) = crate::cphf::bloch_band_gap_gradients_for_labels(
        &system,
        &model.params,
        basis,
        &kernel,
        bands.clone(),
        &electronic.coordination_numbers,
        ao_options,
        cphf_options,
        derivative_potential,
        &labels_closed,
        None,
    )
    .unwrap();

    // Same reference, split into two identical half-occupied channels.
    let mut alpha_points = bands.closed_or_common.clone();
    for point in &mut alpha_points {
        for band in &mut point.bands {
            band.occupation *= 0.5;
        }
    }
    let beta_points = alpha_points.clone();
    let spin_bands = crate::electronic::KPointGradientBands {
        closed_or_common: alpha_points,
        beta: Some(beta_points),
    };
    let zero_spin_kernel = Matrix::zeros(nshell, nshell);
    let zero_spin_potentials = vec![0.0_f64; nshell];
    let labels_spin: Vec<(bool, usize, usize, usize)> = labels_closed
        .iter()
        .flat_map(|&(k, occ, virt)| [(true, k, occ, virt), (false, k, occ, virt)])
        .collect();
    let (spin_gaps, _) = crate::cphf::spin_bloch_band_gap_gradients_for_labels(
        &system,
        &model.params,
        basis,
        &kernel,
        &zero_spin_kernel,
        spin_bands,
        &zero_spin_potentials,
        &electronic.coordination_numbers,
        ao_options,
        cphf_options,
        derivative_potential,
        &labels_spin,
        None,
    )
    .unwrap();

    let mut worst = 0.0_f64;
    let mut scale = 0.0_f64;
    for (coord, closed) in closed_gaps.iter().enumerate() {
        for (idx, &value) in closed.iter().enumerate() {
            scale = scale.max(value.abs());
            // Both channels must independently reproduce the closed-shell gap.
            worst = worst.max((spin_gaps[coord][2 * idx] - value).abs());
            worst = worst.max((spin_gaps[coord][2 * idx + 1] - value).abs());
        }
    }
    println!(
        "spin Bloch closed-shell reduction: |d(gap) difference| {worst:.3e} (scale {scale:.3e})"
    );
    assert!(
        scale > 1.0e-3,
        "reduction test band-gap derivative is too small to mean anything ({scale:.3e})"
    );
    assert!(
        worst < 1.0e-8,
        "the two-channel Bloch band-gap derivatives do not reduce to the closed-shell \
         solver ({worst:.3e}, scale {scale:.3e})"
    );
}

/// Doublet hydrogen chain: a bonded H2 plus a lone H in a 6 bohr cell. Three
/// electrons make `uhf = 1` genuinely spin-polarized (alpha fills two bands per
/// k, beta one), and the dimerization opens a gap at both fillings so the
/// per-channel band occupations stay integer at 300 K. The cell is small enough
/// that the bands disperse, so the two k-points are not degenerate.
fn h3_spin_chain(r_bohr: f64) -> crate::system::PeriodicSystem {
    let a = 6.0_f64;
    let lattice = Lattice::new(
        Mat3::from_columns(
            crate::math::Vec3::new(a, 0.0, 0.0),
            crate::math::Vec3::new(0.0, a, 0.0),
            crate::math::Vec3::new(0.0, 0.0, a),
        ),
        [true, true, true],
    )
    .unwrap();
    crate::system::PeriodicSystem::new(
        vec![
            Atom {
                z: 1,
                position: crate::math::Vec3::new(0.0, 0.0, 0.0),
            },
            Atom {
                z: 1,
                position: crate::math::Vec3::new(r_bohr, 0.0, 0.0),
            },
            Atom {
                z: 1,
                position: crate::math::Vec3::new(3.7, 0.0, 0.0),
            },
        ],
        Some(lattice),
    )
}

/// Synthetic hydrogen `W` constant (xtb-like magnitude) for the spin-polarized
/// k-point tests.
fn h_spin_parameters() -> crate::spin::SpinPolarizationParameters {
    let mut spin = crate::spin::SpinPolarizationParameters::default();
    spin.set_pair(
        1,
        crate::params::AngularMomentum::S,
        crate::params::AngularMomentum::S,
        -0.072,
    )
    .unwrap();
    spin
}

fn spin_kpoint_options(enable_aes: bool) -> ElectronicOptions {
    let mut options = ElectronicOptions::default();
    options.kpoint_grid = Some([2, 1, 1]);
    options.unpaired_electrons = Some(1);
    options.spin_polarization = crate::spin::SpinPolarizationOptions {
        enabled: true,
        parameters: h_spin_parameters(),
    };
    options.enable_d4 = false;
    options.enable_d4_atm = false;
    options.enable_aes_scf = enable_aes;
    options.enable_cn_hamiltonian = false;
    options.charge_tolerance = 1.0e-12;
    options.final_polish_iterations = 6;
    options.max_scf = 400;
    options
}

/// ACCEPTANCE for the DIRECT spin-polarized k-point band-gap derivatives, with
/// AES OFF and ON.
///
/// The oracle is the FROZEN-AMPLITUDE gap functional
/// `G(R) = sum_p t_p^2 [eps_virt(p, R) - eps_occ(p, R)]` over a FIXED label set
/// and FIXED weights `t`. Freezing `t` is what makes this well posed: the
/// adiabatic excited state of a multi-k, two-channel manifold has avoided
/// crossings that a finite difference would step straight across, whereas `G`
/// is smooth and its derivative is exactly what
/// `spin_bloch_band_gap_gradients_for_labels` returns.
///
/// This is the test that exercises everything the closed-shell reduction pin
/// cannot: a non-zero spin kernel `W`, non-zero reference spin potentials, and
/// genuinely different alpha/beta occupations.
fn spin_bloch_gap_gradient_acceptance(enable_aes: bool) {
    let params = crate::params::Gfn2Parameters::from_file(param_path()).unwrap();
    let model = Gfn2PbcModel::new(params);
    let electronic_options = spin_kpoint_options(enable_aes);
    let ao_options = AoDerivativeOptions {
        cutoff: model.cutoffs.integral,
        screening_threshold: 0.0,
    };
    let cphf_options = CphfOptions {
        tol: 1.0e-12,
        max_iter: 400,
    };

    // Frozen label set and weights, fixed at the centre geometry: the highest
    // occupied -> lowest virtual pair of each channel at each k-point.
    let r0 = 1.45_f64;
    let reference = |r: f64| {
        let system = h3_spin_chain(r);
        let electronic =
            run_electronic_core(&system, &model, electronic_options.clone()).unwrap();
        let bands = reconstruct_kpoint_gradient_bands(
            &system,
            &model,
            &electronic,
            &electronic_options,
        )
        .unwrap();
        (system, electronic, bands)
    };
    let (system, electronic, bands) = reference(r0);
    assert!(
        bands.beta.is_some(),
        "premise: the reference must be spin polarized"
    );
    assert_ne!(
        electronic.unpaired_electrons, 0,
        "premise: the reference must be open shell"
    );
    let frontier = |points: &[crate::electronic::KScfPoint]| -> Vec<(usize, usize)> {
        points
            .iter()
            .map(|point| {
                let occ = point
                    .bands
                    .iter()
                    .enumerate()
                    .filter(|(_, b)| b.occupation > 1.0e-8)
                    .map(|(i, _)| i)
                    .next_back()
                    .expect("an occupied band");
                let virt = point
                    .bands
                    .iter()
                    .enumerate()
                    .find(|(_, b)| b.occupation <= 1.0e-8)
                    .map(|(i, _)| i)
                    .expect("a virtual band");
                (occ, virt)
            })
            .collect()
    };
    let alpha_frontier = frontier(&bands.closed_or_common);
    let beta_frontier = frontier(bands.beta.as_ref().unwrap());
    let mut labels: Vec<(bool, usize, usize, usize)> = Vec::new();
    for (k, &(occ, virt)) in alpha_frontier.iter().enumerate() {
        labels.push((true, k, occ, virt));
    }
    for (k, &(occ, virt)) in beta_frontier.iter().enumerate() {
        labels.push((false, k, occ, virt));
    }
    // Non-uniform weights so no label's contribution can hide.
    let weights: Vec<f64> = (0..labels.len())
        .map(|i| 0.9_f64.powi(i as i32) * if i % 2 == 0 { 1.0 } else { -1.0 })
        .collect();

    // ---- analytic -------------------------------------------------------
    let mut kernel = response_shell_scc_kernel_matrix(&system, &model, &electronic.basis).unwrap();
    crate::hessian::add_third_order_response_kernel(&mut kernel, &model, &electronic).unwrap();
    let spin_kernel =
        crate::cphf::spin_shell_kernel(&electronic.basis, &h_spin_parameters()).unwrap();
    let spin_state = crate::spin::spin_polarization_state(
        &electronic.basis,
        &h_spin_parameters(),
        &electronic.spin_shell_magnetizations,
    )
    .unwrap();
    let zero_atom_shift = vec![0.0; system.atoms.len()];
    let ao_scalar = native_ao_scalar_potentials(
        &system,
        &model,
        &electronic.basis,
        &electronic.shell_charges,
        Some(&electronic.shell_scc_potential),
        &zero_atom_shift,
        model.cutoffs.scc_short_range,
    )
    .unwrap();
    let ao_scalar_derivs =
        crate::hessian::cphf_ao_scalar_potential_derivatives(&system, &model, &electronic, false)
            .unwrap();
    let aes_derivs = enable_aes.then(|| {
        crate::hessian::cphf_aes_potential_derivatives(
            &system,
            &model,
            &electronic.multipoles,
            1.0e-5,
        )
        .unwrap()
    });
    let aes_response_options = CphfAesResponseOptions {
        ewald: model.ewald,
        charged_cell: model.pbc_electrostatics.charged_cell,
        damping_cutoff: model.cutoffs.aes,
    };
    let derivative_potential = CphfDerivativePotential {
        ao_scalar_potential: Some(&ao_scalar),
        ao_scalar_potential_derivatives: Some(&ao_scalar_derivs),
        aes_potential: enable_aes.then_some(&electronic.aes_potential),
        aes_potential_derivatives: aes_derivs.as_deref(),
        aes_response: enable_aes.then_some(aes_response_options),
        ..CphfDerivativePotential::default()
    };
    let (dgaps, _) = crate::cphf::spin_bloch_band_gap_gradients_for_labels(
        &system,
        &model.params,
        &electronic.basis,
        &kernel,
        &spin_kernel,
        bands.clone(),
        &spin_state.shell_potentials,
        &electronic.coordination_numbers,
        ao_options,
        cphf_options,
        derivative_potential,
        &labels,
        None,
    )
    .unwrap();
    // Atom 1 moves along x, so the functional depends on coordinate 3.
    let coord = 3usize;
    let analytic: f64 = weights
        .iter()
        .zip(dgaps[coord].iter())
        .map(|(&t, &d)| t * t * d)
        .sum();

    // ---- frozen-amplitude finite difference ------------------------------
    let functional = |r: f64| -> f64 {
        let (_, _, disp) = reference(r);
        let beta_points = disp.beta.as_ref().unwrap();
        let mut value = 0.0;
        for (&(is_alpha, k, occ, virt), &t) in labels.iter().zip(weights.iter()) {
            let points = if is_alpha {
                &disp.closed_or_common
            } else {
                beta_points
            };
            let bands_at = &points[k].bands;
            value += t * t * (bands_at[virt].energy - bands_at[occ].energy);
        }
        value
    };
    let step = 2.0e-4_f64;
    let five = |a: f64, b: f64, c: f64, d: f64| (-a + 8.0 * b - 8.0 * c + d) / (12.0 * step);
    let fd = five(
        functional(r0 + 2.0 * step),
        functional(r0 + step),
        functional(r0 - step),
        functional(r0 - 2.0 * step),
    );
    println!(
        "spin Bloch gap gradient (AES {}): analytic {analytic:.8e} vs frozen-amplitude FD \
         {fd:.8e} (diff {:.3e})",
        if enable_aes { "on" } else { "off" },
        (analytic - fd).abs()
    );
    assert!(
        analytic.abs() > 1.0e-3,
        "the gap gradient is too small for this test to mean anything ({analytic:.3e})"
    );
    assert!(
        (analytic - fd).abs() < 1.0e-6,
        "spin-polarized k-point band-gap gradient (AES {}): analytic {analytic:.8e} vs \
         FD {fd:.8e}",
        if enable_aes { "on" } else { "off" }
    );
}

#[test]
fn spin_bloch_gap_gradient_matches_frozen_amplitude_fd() {
    spin_bloch_gap_gradient_acceptance(false);
}

/// The case the historical spin-polarized k-point path refused outright.
#[test]
fn spin_bloch_gap_gradient_matches_frozen_amplitude_fd_with_aes() {
    spin_bloch_gap_gradient_acceptance(true);
}

/// Reference data the two-channel spin CPHF needs, assembled from a converged
/// open-shell `ElectronicResult` exactly as
/// `hessian::spin_response::open_shell_gamma_relaxed_response_hessian` does.
struct SpinReference {
    eig_a: crate::linalg::EigenDecomposition,
    eig_b: crate::linalg::EigenDecomposition,
    occ_a: Vec<f64>,
    occ_b: Vec<f64>,
    potentials: Vec<f64>,
    w_kernel: Matrix,
    shell_scc_kernel: Matrix,
    ao_scalar: Vec<f64>,
}

fn spin_reference(
    system: &crate::system::PeriodicSystem,
    model: &Gfn2PbcModel,
    electronic: &crate::electronic::ElectronicResult,
) -> SpinReference {
    let basis = &electronic.basis;
    let overlap = &electronic.integrals.overlap;
    // Prepared exactly as production does it: a gapped reference is snapped to
    // integers, a Fermi-smeared one keeps its fractional occupations and the
    // solver routes it to the Mermin response.
    let (occ_a, occ_b) = super::prepared_channel_occupations(
        &electronic.alpha_occupations,
        &electronic.beta_occupations,
    )
    .unwrap();
    let eig = lowdin_solve_generalized(&electronic.fock, overlap, 1.0e-10).unwrap();
    let nshell = basis.shells.len();
    // The CPHF charge kernel is `d^2 E / dq^2`, which in GFN2 is the isotropic
    // gamma PLUS the third-order onsite term (and the D4 charge response when
    // D4 is on, which these SCC-only references do not have). Leaving the
    // third-order block out makes the response wrong by a few percent — the
    // production Hessian always adds it.
    let mut shell_scc_kernel = response_shell_scc_kernel_matrix(system, model, basis).unwrap();
    crate::hessian::add_third_order_response_kernel(&mut shell_scc_kernel, model, electronic)
        .unwrap();
    let zero_atom_shift = vec![0.0; system.atoms.len()];
    let ao_scalar = native_ao_scalar_potentials(
        system,
        model,
        basis,
        &electronic.shell_charges,
        Some(&electronic.shell_scc_potential),
        &zero_atom_shift,
        model.cutoffs.scc_short_range,
    )
    .unwrap();
    SpinReference {
        eig_a: eig.clone(),
        eig_b: eig,
        occ_a,
        occ_b,
        potentials: vec![0.0_f64; nshell],
        w_kernel: Matrix::zeros(nshell, nshell),
        shell_scc_kernel,
        ao_scalar,
    }
}

/// Open-shell SCC-only reference (no D4, no AES). The coordination-number
/// Hamiltonian stays ON 窶・its chain is part of the production CPHF derivative
/// potential, and wiring it here is what makes an SCF finite difference an
/// apples-to-apples oracle for the analytic response.
fn open_shell_scc_options(charge: f64, uhf: usize) -> ElectronicOptions {
    let mut options = ElectronicOptions::default();
    options.charge = charge;
    options.unpaired_electrons = Some(uhf);
    options.enable_d4 = false;
    options.enable_d4_atm = false;
    options.enable_aes_scf = false;
    options.charge_tolerance = 1.0e-12;
    options.final_polish_iterations = 40;
    options.max_scf = 500;
    options
}

fn water_cation_system() -> crate::system::PeriodicSystem {
    let b = 1.8897259886_f64;
    crate::system::PeriodicSystem::new(
        vec![
            Atom {
                z: 8,
                position: crate::math::Vec3::new(0.0, -0.0024138852 * b, 0.0),
            },
            Atom {
                z: 1,
                position: crate::math::Vec3::new(0.7620624543 * b, 0.5872069426 * b, 0.0),
            },
            Atom {
                z: 1,
                position: crate::math::Vec3::new(-0.7620624543 * b, 0.5872069426 * b, 0.0),
            },
        ],
        None,
    )
}

/// Triplet methylene: the case where treating an open-shell reference with the
/// CLOSED-shell parameter solver is measurably wrong, because two singly
/// occupied orbitals make the alpha and beta occupied spaces differ.
fn methylene_system() -> crate::system::PeriodicSystem {
    crate::system::PeriodicSystem::new(
        vec![
            Atom {
                z: 6,
                position: crate::math::Vec3::new(0.0, 0.0, 0.0),
            },
            Atom {
                z: 1,
                position: crate::math::Vec3::new(1.70, 1.20, 0.0),
            },
            Atom {
                z: 1,
                position: crate::math::Vec3::new(-1.70, 1.20, 0.0),
            },
        ],
        None,
    )
}

/// Drive the spin parameter entry point with the Cartesian spin solver's own
/// `(dH, dS)` matrices and compare the returned TOTAL `dP` / `dW` against a
/// five-point finite difference of the converged open-shell SCF.
///
/// This is the end-to-end pin: a Cartesian direction IS a parameter direction,
/// so the analytic parameter response must reproduce the true derivative of the
/// SCF density. Dropping the beta-channel doubly-to-singly rotations (what the
/// closed-shell solver does to an open-shell reference) shows up here as a
/// percent-level error, decades above the tolerance.
fn assert_spin_parameter_response_matches_scf_fd(
    label: &str,
    system: crate::system::PeriodicSystem,
    charge: f64,
    uhf: usize,
    tol: f64,
) {
    let params = crate::params::Gfn2Parameters::from_file(param_path()).unwrap();
    let model = Gfn2PbcModel::new(params);
    let electronic_options = open_shell_scc_options(charge, uhf);
    let electronic = run_electronic_core(&system, &model, electronic_options.clone()).unwrap();
    if uhf > 0 {
        assert_ne!(
            electronic.unpaired_electrons, 0,
            "{label}: reference is not open-shell"
        );
    }
    let reference = spin_reference(&system, &model, &electronic);
    let ao_scalar_derivs =
        crate::hessian::cphf_ao_scalar_potential_derivatives(&system, &model, &electronic, false)
            .unwrap();
    // The CN chain of dH0/dx, wired exactly as the production Hessian wires it.
    let hessian_options = crate::hessian::HessianOptions {
        electronic_options: Some(electronic_options.clone()),
        ..crate::hessian::HessianOptions::default()
    };
    let cn_h0_gradients =
        crate::hessian::cphf_cn_h0_cartesian_derivatives(&system, &model, &hessian_options)
            .unwrap();
    let ao_options = AoDerivativeOptions {
        cutoff: model.cutoffs.integral,
        screening_threshold: 0.0,
    };
    let cphf_options = CphfOptions {
        tol: 1.0e-12,
        max_iter: 400,
    };
    let alpha = crate::cphf::SpinChannelRef {
        mos: &reference.eig_a.vectors,
        orbital_energies: &reference.eig_a.values,
        occupations: &reference.occ_a,
    };
    let beta = crate::cphf::SpinChannelRef {
        mos: &reference.eig_b.vectors,
        orbital_energies: &reference.eig_b.values,
        occupations: &reference.occ_b,
    };
    // The Cartesian solver supplies the geometric `(dH, dS)` pairs; only its
    // derivative matrices are used here, not its responses.
    let cartesian = super::spin_gamma::solve_spin_gamma_cartesian_cphf(
        &system,
        &model.params,
        &electronic.basis,
        &reference.shell_scc_kernel,
        &reference.w_kernel,
        alpha,
        beta,
        &reference.potentials,
        &electronic.integrals.overlap,
        &electronic.coordination_numbers,
        ao_options,
        cphf_options,
        CphfDerivativePotential {
            ao_scalar_potential: Some(&reference.ao_scalar),
            ao_scalar_potential_derivatives: Some(&ao_scalar_derivs),
            cn_h0_derivatives: Some(&cn_h0_gradients),
            ..CphfDerivativePotential::default()
        },
        // Integer-occupation reference: no temperature is needed, and None
        // makes a future smear an explicit error instead of a wrong answer.
        None,
    )
    .unwrap();
    assert!(cartesian.converged, "{label}: Cartesian spin CPHF diverged");
    let perturbations: Vec<(Matrix, Matrix)> = cartesian
        .derivative_matrices
        .iter()
        .map(|m| (m.h0_deriv.clone(), m.overlap_deriv.clone()))
        .collect();
    let (dp, dw) = crate::cphf::solve_spin_gamma_parameter_cphf_relaxed_response(
        &system,
        &model.params,
        &electronic.basis,
        &reference.shell_scc_kernel,
        &reference.w_kernel,
        alpha,
        beta,
        &reference.potentials,
        &electronic.integrals.overlap,
        ao_options,
        cphf_options,
        None,
        &perturbations,
        // Integer-occupation reference: no temperature is needed, and None
        // makes a future smear an explicit error instead of a wrong answer.
        None,
    )
    .unwrap();

    // Five-point SCF finite difference of the TOTAL density and
    // energy-weighted density.
    let step = 2.0e-3_f64;
    let displaced = |coord: usize, delta: f64| {
        let mut sys = system.clone();
        let atom = coord / 3;
        let axis = coord % 3;
        match axis {
            0 => sys.atoms[atom].position.x += delta,
            1 => sys.atoms[atom].position.y += delta,
            _ => sys.atoms[atom].position.z += delta,
        }
        run_electronic_core(&sys, &model, electronic_options.clone()).unwrap()
    };
    let mut worst_dp = 0.0_f64;
    let mut worst_dw = 0.0_f64;
    let mut scale_dp = 0.0_f64;
    // One coordinate per atom is enough to exercise both channels and keeps the
    // SCF count (4 per coordinate) affordable.
    for coord in (0..3 * system.atoms.len()).step_by(3) {
        let p2 = displaced(coord, 2.0 * step);
        let p1 = displaced(coord, step);
        let m1 = displaced(coord, -step);
        let m2 = displaced(coord, -2.0 * step);
        let five = |a: f64, b: f64, c: f64, d: f64| (-a + 8.0 * b - 8.0 * c + d) / (12.0 * step);
        for idx in 0..dp[coord].as_slice().len() {
            let fd = five(
                p2.density.as_slice()[idx],
                p1.density.as_slice()[idx],
                m1.density.as_slice()[idx],
                m2.density.as_slice()[idx],
            );
            worst_dp = worst_dp.max((dp[coord].as_slice()[idx] - fd).abs());
            scale_dp = scale_dp.max(fd.abs());
            let fdw = five(
                p2.energy_weighted_density.as_slice()[idx],
                p1.energy_weighted_density.as_slice()[idx],
                m1.energy_weighted_density.as_slice()[idx],
                m2.energy_weighted_density.as_slice()[idx],
            );
            worst_dw = worst_dw.max((dw[coord].as_slice()[idx] - fdw).abs());
        }
    }
    // Self-diagnosis: the parameter entry point and the Cartesian solver share
    // their whole core, so a disagreement HERE is a defect of the parameter
    // wrapper, while agreement here plus a finite-difference gap would point at
    // the shared solver or this test's reference wiring instead.
    let mut worst_vs_cartesian = 0.0_f64;
    for coord in 0..perturbations.len() {
        worst_vs_cartesian =
            worst_vs_cartesian.max(dp[coord].max_abs_diff(&cartesian.total_density_responses[coord]));
        worst_vs_cartesian = worst_vs_cartesian.max(
            dw[coord].max_abs_diff(&cartesian.total_energy_weighted_responses[coord]),
        );
    }
    println!(
        "{label}: |dP - SCF FD| {worst_dp:.3e}, |dW - SCF FD| {worst_dw:.3e} \
         (|dP| scale {scale_dp:.3e}); |parameter - Cartesian| {worst_vs_cartesian:.3e}"
    );
    assert!(
        worst_vs_cartesian < 1.0e-10,
        "{label}: the parameter entry point disagrees with the Cartesian spin solver on the \
         SAME perturbations by {worst_vs_cartesian:.3e} — the shared core was not reused faithfully"
    );
    assert!(
        scale_dp > 1.0e-2,
        "{label}: the response is too small for this test to mean anything ({scale_dp:.3e})"
    );
    assert!(
        worst_dp < tol,
        "{label}: spin parameter dP deviates from the five-point SCF FD by {worst_dp:.3e} \
         (scale {scale_dp:.3e})"
    );
    assert!(
        worst_dw < tol,
        "{label}: spin parameter dW deviates from the five-point SCF FD by {worst_dw:.3e}"
    );
}

/// H2O+ 窶・a doublet with non-degenerate frontier orbitals.
/// CONTROL for the two open-shell pins: the identical harness on a
/// CLOSED-shell reference, where the answer is independently known to be right
/// (the two-channel entry point reduces exactly to
/// `solve_gamma_parameter_cphf_relaxed_response`, which in turn reproduces the
/// validated geometric solver). If this control deviates by the same magnitude
/// as the open-shell cases, the gap is in this harness or its finite-difference
/// oracle, not in the two-channel machinery.
#[test]
fn spin_parameter_response_matches_scf_fd_closed_shell_control() {
    assert_spin_parameter_response_matches_scf_fd(
        "water (closed-shell control)",
        water_cation_system(),
        0.0,
        0,
        1.0e-6,
    );
}

#[test]
fn spin_parameter_response_matches_scf_fd_water_cation() {
    assert_spin_parameter_response_matches_scf_fd(
        "H2O+ (uhf=1)",
        water_cation_system(),
        1.0,
        1,
        1.0e-6,
    );
}

/// Triplet CH2 窶・two singly occupied orbitals, so the alpha and beta occupied
/// spaces genuinely differ and the beta doubly-to-singly rotations carry real
/// weight. This is the case a closed-shell parameter solve gets wrong by
/// percent-level amounts; passing here proves those rotations are carried.
#[test]
fn spin_parameter_response_matches_scf_fd_triplet_methylene() {
    assert_spin_parameter_response_matches_scf_fd(
        "CH2 triplet (uhf=2)",
        methylene_system(),
        0.0,
        2,
        1.0e-6,
    );
}

/// Closed-shell reduction: with equal channels, a zero spin kernel and zero
/// reference spin potentials, the two-channel entry point must reproduce the
/// closed-shell relaxed parameter response exactly.
#[test]
fn spin_parameter_response_reduces_to_the_closed_shell_solver() {
    let params = crate::params::Gfn2Parameters::from_file(param_path()).unwrap();
    let model = Gfn2PbcModel::new(params);
    let system = water_cation_system();
    let mut electronic_options = open_shell_scc_options(0.0, 0);
    electronic_options.unpaired_electrons = None;
    let electronic = run_electronic_core(&system, &model, electronic_options.clone()).unwrap();
    let reference = spin_reference(&system, &model, &electronic);
    let ao_scalar_derivs =
        crate::hessian::cphf_ao_scalar_potential_derivatives(&system, &model, &electronic, false)
            .unwrap();
    // The CN chain of dH0/dx, wired exactly as the production Hessian wires it.
    let hessian_options = crate::hessian::HessianOptions {
        electronic_options: Some(electronic_options.clone()),
        ..crate::hessian::HessianOptions::default()
    };
    let cn_h0_gradients =
        crate::hessian::cphf_cn_h0_cartesian_derivatives(&system, &model, &hessian_options)
            .unwrap();
    let ao_options = AoDerivativeOptions {
        cutoff: model.cutoffs.integral,
        screening_threshold: 0.0,
    };
    let cphf_options = CphfOptions {
        tol: 1.0e-12,
        max_iter: 400,
    };
    let alpha = crate::cphf::SpinChannelRef {
        mos: &reference.eig_a.vectors,
        orbital_energies: &reference.eig_a.values,
        occupations: &reference.occ_a,
    };
    let beta = crate::cphf::SpinChannelRef {
        mos: &reference.eig_b.vectors,
        orbital_energies: &reference.eig_b.values,
        occupations: &reference.occ_b,
    };
    let closed = solve_gamma_cartesian_cphf_hessian_response(
        &system,
        &model.params,
        &electronic.basis,
        &reference.shell_scc_kernel,
        &reference.eig_a.vectors,
        &reference.eig_a.values,
        &electronic.occupations,
        &electronic.integrals.overlap,
        &electronic.coordination_numbers,
        ao_options,
        cphf_options,
        CphfDerivativePotential {
            ao_scalar_potential: Some(&reference.ao_scalar),
            ao_scalar_potential_derivatives: Some(&ao_scalar_derivs),
            cn_h0_derivatives: Some(&cn_h0_gradients),
            ..CphfDerivativePotential::default()
        },
    )
    .unwrap();
    assert!(closed.converged);
    let perturbations: Vec<(Matrix, Matrix)> = closed
        .derivative_matrices
        .iter()
        .map(|m| (m.h0_deriv.clone(), m.overlap_deriv.clone()))
        .collect();
    let (dp, dw) = crate::cphf::solve_spin_gamma_parameter_cphf_relaxed_response(
        &system,
        &model.params,
        &electronic.basis,
        &reference.shell_scc_kernel,
        &reference.w_kernel,
        alpha,
        beta,
        &reference.potentials,
        &electronic.integrals.overlap,
        ao_options,
        cphf_options,
        None,
        &perturbations,
        // Integer-occupation reference: no temperature is needed, and None
        // makes a future smear an explicit error instead of a wrong answer.
        None,
    )
    .unwrap();
    let mut worst_dp = 0.0_f64;
    let mut worst_dw = 0.0_f64;
    let mut scale = 0.0_f64;
    for coord in 0..perturbations.len() {
        worst_dp = worst_dp.max(dp[coord].max_abs_diff(&closed.density_responses[coord]));
        worst_dw =
            worst_dw.max(dw[coord].max_abs_diff(&closed.energy_weighted_density_responses[coord]));
        for &v in closed.density_responses[coord].as_slice() {
            scale = scale.max(v.abs());
        }
    }
    println!(
        "closed-shell reduction: |dP| {worst_dp:.3e}, |dW| {worst_dw:.3e} (scale {scale:.3e})"
    );
    assert!(scale > 1.0e-2, "reduction test response is too small");
    assert!(
        worst_dp < 1.0e-9,
        "two-channel dP does not reduce to the closed-shell solver ({worst_dp:.3e})"
    );
    assert!(
        worst_dw < 1.0e-9,
        "two-channel dW does not reduce to the closed-shell solver ({worst_dw:.3e})"
    );
}

#[test]
fn cphf_cg_solves_diagonal_problem() {
    let rhs = vec![2.0, -3.0, 4.0];
    let diag = [2.0, 3.0, 4.0];
    let sol = solve_cphf(
        |x| Ok(x.iter().zip(diag.iter()).map(|(&v, &d)| d * v).collect()),
        &rhs,
        1.0e-12,
        16,
    )
    .unwrap();
    assert!(sol.converged);
    assert!((sol.amplitudes[0] - 1.0).abs() < 1.0e-12);
    assert!((sol.amplitudes[1] + 1.0).abs() < 1.0e-12);
    assert!((sol.amplitudes[2] - 1.0).abs() < 1.0e-12);
}

#[test]
fn deflated_cphf_projects_null_component() {
    let rhs = vec![3.0, 4.0];
    let null = vec![1.0, 0.0];
    let sol = solve_cphf_with_deflation(
        |x| Ok(x.to_vec()),
        &rhs,
        &null,
        CphfOptions {
            tol: 1.0e-12,
            max_iter: 8,
        },
    )
    .unwrap();
    assert!(sol.converged);
    assert!(sol.amplitudes[0].abs() < 1.0e-12);
    assert!((sol.amplitudes[1] - 4.0).abs() < 1.0e-12);
}

#[test]
fn hessian_response_from_rhs_uses_spin_factor_once() {
    let space = CphfSpace::from_occupations(&[2.0, 0.0]).unwrap();
    let rhs = vec![vec![0.25], vec![0.50]];
    let solutions = vec![
        CphfSolution {
            amplitudes: vec![2.0],
            iterations: 1,
            residual_norm: 0.0,
            converged: true,
        },
        CphfSolution {
            amplitudes: vec![-1.0],
            iterations: 1,
            residual_norm: 0.0,
            converged: true,
        },
    ];
    let h = assemble_hessian_response_from_rhs(&rhs, &solutions, &space, &[2.0, 0.0]).unwrap();
    assert!((h[(0, 0)] + 2.0).abs() < 1.0e-12);
    assert!((h[(0, 1)] + 1.5).abs() < 1.0e-12);
    assert!((h[(1, 0)] + 1.5).abs() < 1.0e-12);
    assert!((h[(1, 1)] - 2.0).abs() < 1.0e-12);
}

#[test]
fn density_response_path_matches_rhs_contraction_sign() {
    let mos = Matrix::from_vec(2, 2, vec![1.0, 0.0, 0.0, 1.0]).unwrap();
    let occupations = [2.0, 0.0];
    let orbital_energies = [-0.7, 0.2];
    let amplitudes = [0.4];
    let h0_deriv = Matrix::from_vec(2, 2, vec![0.0, 1.2, 1.2, 0.0]).unwrap();
    let overlap_deriv = Matrix::from_vec(2, 2, vec![0.0, 0.3, 0.3, 0.0]).unwrap();

    let density = response_density(&mos, &occupations, &amplitudes).unwrap();
    let weighted =
        response_energy_weighted_density(&mos, &occupations, &orbital_energies, &amplitudes)
            .unwrap();
    let from_density =
        assemble_hessian_pulay_response(&density, &h0_deriv, &overlap_deriv, &weighted).unwrap();
    let rhs = cphf_rhs_vector(
        &BasisSet {
            shells: Vec::new(),
            aos: Vec::new(),
            reference_electrons: Vec::new(),
            total_reference_electrons: 0.0,
        },
        &mos,
        &occupations,
        &h0_deriv,
        &overlap_deriv,
        &orbital_energies,
    )
    .unwrap();

    assert!((from_density + 4.0 * amplitudes[0] * rhs[0]).abs() < 1.0e-12);
}

#[test]
fn precomputed_scc_coupling_has_no_extra_closed_shell_factor() {
    let kernel = Matrix::from_vec(1, 1, vec![3.0]).unwrap();
    let transition = vec![vec![0.5]];
    let out = apply_scc_coupling_matrix_from_transition(&kernel, &transition, &[2.0]).unwrap();
    assert!((out[0] - 1.5).abs() < 1.0e-12);
}

#[test]
#[ignore]
fn water_bloch_overlap_derivative_matrices_match_fixed_fd() {
    let params = Gfn2Parameters::from_file(param_path()).unwrap();
    let model = Gfn2PbcModel::new(params);
    let system = water_pbc_system_bohr();
    let mut electronic_options = ElectronicOptions::default();
    electronic_options.enable_d4 = false;
    electronic_options.enable_d4_atm = false;
    electronic_options.enable_aes_scf = true;
    electronic_options.kpoint_grid = Some([2, 2, 2]);
    electronic_options.kpoint_shifted = true;
    electronic_options.charge_tolerance = 1.0e-11;
    electronic_options.final_polish_iterations = 20;
    electronic_options.max_scf = 300;
    let electronic = run_electronic_core(&system, &model, electronic_options.clone()).unwrap();
    let bands =
        reconstruct_kpoint_gradient_bands(&system, &model, &electronic, &electronic_options)
            .unwrap();
    let kernel = response_shell_scc_kernel_matrix(&system, &model, &electronic.basis).unwrap();
    let problem = BlochCphfProblem::build(&electronic.basis, &kernel, bands).unwrap();
    let zero_atom_shift = vec![0.0; system.atoms.len()];
    let ao_scalar = native_ao_scalar_potentials(
        &system,
        &model,
        &electronic.basis,
        &electronic.shell_charges,
        Some(&electronic.shell_scc_potential),
        &zero_atom_shift,
        model.cutoffs.scc_short_range,
    )
    .unwrap();
    let derivative_potential = CphfDerivativePotential {
        ao_scalar_potential: Some(&ao_scalar),
        ao_scalar_potential_derivatives: None,
        cn_h0_derivatives: None,
        aes_potential: Some(&electronic.aes_potential),
        aes_potential_derivatives: None,
        aes_response: None,
    };
    let derivatives = bloch_cartesian_ao_derivative_matrices(
        &system,
        &model.params,
        &electronic.coordination_numbers,
        AoDerivativeOptions {
            cutoff: model.cutoffs.integral,
            screening_threshold: 0.0,
        },
        derivative_potential,
        &problem,
    )
    .unwrap();
    let rhs = bloch_cartesian_cphf_rhs_vectors(
        &system,
        &model.params,
        &electronic.coordination_numbers,
        AoDerivativeOptions {
            cutoff: model.cutoffs.integral,
            screening_threshold: 0.0,
        },
        derivative_potential,
        &problem,
    )
    .unwrap();
    let step = 1.0e-4;
    for coord in [1usize, 2usize] {
        let mut plus = system.clone();
        add_axis(&mut plus.atoms[coord / 3].position, coord % 3, step);
        let mut minus = system.clone();
        add_axis(&mut minus.atoms[coord / 3].position, coord % 3, -step);
        let plus_bands =
            reconstruct_kpoint_gradient_bands(&plus, &model, &electronic, &electronic_options)
                .unwrap();
        let minus_bands =
            reconstruct_kpoint_gradient_bands(&minus, &model, &electronic, &electronic_options)
                .unwrap();
        let mut max_re = 0.0_f64;
        let mut max_im = 0.0_f64;
        let mut max_h_re = 0.0_f64;
        let mut max_h_im = 0.0_f64;
        let mut worst_re = (0usize, 0usize, 0usize, 0.0_f64, 0.0_f64);
        let mut worst_im = (0usize, 0usize, 0usize, 0.0_f64, 0.0_f64);
        let mut worst_h_re = (0usize, 0usize, 0usize, 0.0_f64, 0.0_f64);
        let mut worst_h_im = (0usize, 0usize, 0usize, 0.0_f64, 0.0_f64);
        for (point_idx, ((analytic, plus_point), minus_point)) in derivatives[coord]
            .iter()
            .zip(plus_bands.closed_or_common.iter())
            .zip(minus_bands.closed_or_common.iter())
            .enumerate()
        {
            for mu in 0..electronic.basis.len() {
                for nu in 0..electronic.basis.len() {
                    let fd_re = (plus_point.matrices.overlap.re[(mu, nu)]
                        - minus_point.matrices.overlap.re[(mu, nu)])
                        / (2.0 * step);
                    let fd_im = (plus_point.matrices.overlap.im[(mu, nu)]
                        - minus_point.matrices.overlap.im[(mu, nu)])
                        / (2.0 * step);
                    let fd_h_re = (plus_point.matrices.fock.re[(mu, nu)]
                        - minus_point.matrices.fock.re[(mu, nu)])
                        / (2.0 * step);
                    let fd_h_im = (plus_point.matrices.fock.im[(mu, nu)]
                        - minus_point.matrices.fock.im[(mu, nu)])
                        / (2.0 * step);
                    let diff_re = analytic.overlap_deriv_re[(mu, nu)] - fd_re;
                    let diff_im = analytic.overlap_deriv_im[(mu, nu)] - fd_im;
                    let diff_h_re = analytic.h0_deriv_re[(mu, nu)] - fd_h_re;
                    let diff_h_im = analytic.h0_deriv_im[(mu, nu)] - fd_h_im;
                    if diff_re.abs() > max_re {
                        max_re = diff_re.abs();
                        worst_re = (
                            point_idx,
                            mu,
                            nu,
                            analytic.overlap_deriv_re[(mu, nu)],
                            fd_re,
                        );
                    }
                    if diff_im.abs() > max_im {
                        max_im = diff_im.abs();
                        worst_im = (
                            point_idx,
                            mu,
                            nu,
                            analytic.overlap_deriv_im[(mu, nu)],
                            fd_im,
                        );
                    }
                    if diff_h_re.abs() > max_h_re {
                        max_h_re = diff_h_re.abs();
                        worst_h_re = (point_idx, mu, nu, analytic.h0_deriv_re[(mu, nu)], fd_h_re);
                    }
                    if diff_h_im.abs() > max_h_im {
                        max_h_im = diff_h_im.abs();
                        worst_h_im = (point_idx, mu, nu, analytic.h0_deriv_im[(mu, nu)], fd_h_im);
                    }
                }
            }
        }
        println!(
            "Bloch overlap derivative coord {coord}: max_re={max_re:.3e} worst_re={worst_re:?} max_im={max_im:.3e} worst_im={worst_im:?}"
        );
        println!(
            "Bloch fixed-Fock derivative coord {coord}: max_re={max_h_re:.3e} worst_re={worst_h_re:?} max_im={max_h_im:.3e} worst_im={worst_h_im:?}"
        );
        let mut max_rhs = 0.0_f64;
        let mut worst_rhs = (0usize, 0.0_f64, 0.0_f64);
        for (pair_idx, label) in problem.labels.iter().enumerate() {
            let point = &problem.points[label.point].point;
            let matrices = &derivatives[coord][label.point];
            let occupied = &point.bands[label.occupied];
            let virtual_orbital = &point.bands[label.virtual_orbital];
            let (f_ai, _) = bloch_complex_mo_matrix_element(
                &matrices.h0_deriv_re,
                &matrices.h0_deriv_im,
                occupied,
                virtual_orbital,
            )
            .unwrap();
            let (s_ai, _) = bloch_complex_mo_matrix_element(
                &matrices.overlap_deriv_re,
                &matrices.overlap_deriv_im,
                occupied,
                virtual_orbital,
            )
            .unwrap();
            let projected = point.kpoint.weight.sqrt() * (-f_ai + occupied.energy * s_ai);
            let diff = rhs[coord][pair_idx] - projected;
            if diff.abs() > max_rhs {
                max_rhs = diff.abs();
                worst_rhs = (pair_idx, rhs[coord][pair_idx], projected);
            }
        }
        println!("Bloch RHS projection coord {coord}: max={max_rhs:.3e} worst={worst_rhs:?}");
    }
    let zero_derivatives =
        zero_bloch_ao_derivative_matrices(1, problem.points.len(), electronic.basis.len())
            .pop()
            .unwrap();
    let mut max_transition_shell = 0.0_f64;
    let mut worst_transition_shell = (0usize, 0usize, 0.0_f64, 0.0_f64);
    for pair_idx in 0..problem.len() {
        let mut unit = vec![0.0_f64; problem.len()];
        unit[pair_idx] = 1.0;
        let density = bloch_response_density(&problem, &unit).unwrap();
        let from_density =
            bloch_response_shell_charges_from_response(&problem, &density, &zero_derivatives)
                .unwrap();
        let from_transition = bloch_response_shell_charges(&problem, &unit).unwrap();
        for shell in 0..from_density.len() {
            let diff = from_density[shell] - from_transition[shell];
            if diff.abs() > max_transition_shell {
                max_transition_shell = diff.abs();
                worst_transition_shell =
                    (pair_idx, shell, from_density[shell], from_transition[shell]);
            }
        }
    }
    println!(
        "Bloch transition shell convention: max={max_transition_shell:.3e} worst={worst_transition_shell:?}"
    );
}

#[test]
#[ignore]
fn water_bloch_aes_potential_derivative_matrices_match_fixed_density_fd() {
    let params = Gfn2Parameters::from_file(param_path()).unwrap();
    let model = Gfn2PbcModel::new(params);
    let system = water_pbc_system_bohr();
    let mut electronic_options = ElectronicOptions::default();
    electronic_options.enable_d4 = false;
    electronic_options.enable_d4_atm = false;
    electronic_options.enable_aes_scf = true;
    electronic_options.kpoint_grid = Some([2, 2, 2]);
    electronic_options.kpoint_shifted = true;
    electronic_options.charge_tolerance = 1.0e-11;
    electronic_options.final_polish_iterations = 20;
    electronic_options.max_scf = 300;
    let electronic = run_electronic_core(&system, &model, electronic_options.clone()).unwrap();
    let bands =
        reconstruct_kpoint_gradient_bands(&system, &model, &electronic, &electronic_options)
            .unwrap();
    let image_pairs = precompute_ao_image_integral_pairs(
        &system,
        &model.params,
        &electronic.basis,
        IntegralOptions {
            cutoff: model.cutoffs.integral,
            screening_threshold: 0.0,
        },
    )
    .unwrap();
    let nbasis = electronic.basis.len();
    let ndim = 3 * system.atoms.len();
    let step = 1.0e-5;
    let potential_at = |coord: usize, delta: f64| {
        let mut displaced = system.clone();
        add_axis(&mut displaced.atoms[coord / 3].position, coord % 3, delta);
        ewald_aes_potentials(
            &displaced,
            &model.params,
            &electronic.multipoles,
            model.ewald,
            model.pbc_electrostatics.charged_cell,
            model.cutoffs.aes,
        )
        .unwrap()
    };
    let potential_derivative = |coord: usize| {
        let p2 = potential_at(coord, 2.0 * step);
        let p1 = potential_at(coord, step);
        let m1 = potential_at(coord, -step);
        let m2 = potential_at(coord, -2.0 * step);
        let mut out = AesPotentials::zeros(system.atoms.len());
        let scale = 1.0 / (12.0 * step);
        for atom in 0..system.atoms.len() {
            out.scalar[atom] = (-p2.scalar[atom] + 8.0 * p1.scalar[atom] - 8.0 * m1.scalar[atom]
                + m2.scalar[atom])
                * scale;
            out.dipole[atom] = (p2.dipole[atom] * -1.0 + p1.dipole[atom] * 8.0
                - m1.dipole[atom] * 8.0
                + m2.dipole[atom])
                * scale;
            out.quadrupole[atom].xx = (-p2.quadrupole[atom].xx + 8.0 * p1.quadrupole[atom].xx
                - 8.0 * m1.quadrupole[atom].xx
                + m2.quadrupole[atom].xx)
                * scale;
            out.quadrupole[atom].xy = (-p2.quadrupole[atom].xy + 8.0 * p1.quadrupole[atom].xy
                - 8.0 * m1.quadrupole[atom].xy
                + m2.quadrupole[atom].xy)
                * scale;
            out.quadrupole[atom].yy = (-p2.quadrupole[atom].yy + 8.0 * p1.quadrupole[atom].yy
                - 8.0 * m1.quadrupole[atom].yy
                + m2.quadrupole[atom].yy)
                * scale;
            out.quadrupole[atom].xz = (-p2.quadrupole[atom].xz + 8.0 * p1.quadrupole[atom].xz
                - 8.0 * m1.quadrupole[atom].xz
                + m2.quadrupole[atom].xz)
                * scale;
            out.quadrupole[atom].yz = (-p2.quadrupole[atom].yz + 8.0 * p1.quadrupole[atom].yz
                - 8.0 * m1.quadrupole[atom].yz
                + m2.quadrupole[atom].yz)
                * scale;
            out.quadrupole[atom].zz = (-p2.quadrupole[atom].zz + 8.0 * p1.quadrupole[atom].zz
                - 8.0 * m1.quadrupole[atom].zz
                + m2.quadrupole[atom].zz)
                * scale;
        }
        out
    };
    let bands_with_potential = |sys: &PeriodicSystem, aes_potential: AesPotentials| {
        let mut fixed = electronic.clone();
        fixed.aes_potential = aes_potential;
        reconstruct_kpoint_gradient_bands(sys, &model, &fixed, &electronic_options).unwrap()
    };
    let mut global_max_re = 0.0_f64;
    let mut global_max_im = 0.0_f64;
    let mut global_worst_re = (0usize, 0usize, 0usize, 0usize, 0.0_f64, 0.0_f64);
    let mut global_worst_im = (0usize, 0usize, 0usize, 0usize, 0.0_f64, 0.0_f64);
    for coord in 0..ndim {
        let aes_deriv = potential_derivative(coord);
        let mut analytic = bands
            .closed_or_common
            .iter()
            .map(|point| {
                (
                    point.kpoint,
                    Matrix::zeros(nbasis, nbasis),
                    Matrix::zeros(nbasis, nbasis),
                )
            })
            .collect::<Vec<_>>();
        for pair in &image_pairs {
            let value = -bloch_aes_fock_pair_from_moments(
                &aes_deriv,
                &AesCphfPair {
                    mu: pair.mu,
                    nu: pair.nu,
                    bra_atom: pair.bra_atom,
                    ket_atom: pair.ket_atom,
                    offset: pair.offset,
                    moments: pair.moments,
                    reverse_moments: pair.reverse_moments,
                },
            );
            if value.abs() <= 1.0e-30 {
                continue;
            }
            for (kpoint, re, im) in &mut analytic {
                let phase = bloch_phase(*kpoint, pair.offset);
                re[(pair.mu, pair.nu)] += value * phase.cos();
                im[(pair.mu, pair.nu)] += value * phase.sin();
            }
        }
        for (_, re, im) in &mut analytic {
            hermitize_complex_matrix_pair(re, im).unwrap();
        }

        let mut plus = system.clone();
        add_axis(&mut plus.atoms[coord / 3].position, coord % 3, step);
        let plus_base = bands_with_potential(&plus, electronic.aes_potential.clone());
        let plus_shifted = bands_with_potential(&plus, potential_at(coord, step));
        let mut minus = system.clone();
        add_axis(&mut minus.atoms[coord / 3].position, coord % 3, -step);
        let minus_base = bands_with_potential(&minus, electronic.aes_potential.clone());
        let minus_shifted = bands_with_potential(&minus, potential_at(coord, -step));

        let mut coord_max_re = 0.0_f64;
        let mut coord_max_im = 0.0_f64;
        for (point_idx, ((((_, ana_re, ana_im), plus_s), plus_b), (minus_s, minus_b))) in analytic
            .iter()
            .zip(plus_shifted.closed_or_common.iter())
            .zip(plus_base.closed_or_common.iter())
            .zip(
                minus_shifted
                    .closed_or_common
                    .iter()
                    .zip(minus_base.closed_or_common.iter()),
            )
            .enumerate()
        {
            for mu in 0..nbasis {
                for nu in 0..nbasis {
                    let fd_re = ((plus_s.matrices.fock.re[(mu, nu)]
                        - plus_b.matrices.fock.re[(mu, nu)])
                        - (minus_s.matrices.fock.re[(mu, nu)]
                            - minus_b.matrices.fock.re[(mu, nu)]))
                        / (2.0 * step);
                    let fd_im = ((plus_s.matrices.fock.im[(mu, nu)]
                        - plus_b.matrices.fock.im[(mu, nu)])
                        - (minus_s.matrices.fock.im[(mu, nu)]
                            - minus_b.matrices.fock.im[(mu, nu)]))
                        / (2.0 * step);
                    let diff_re = ana_re[(mu, nu)] - fd_re;
                    let diff_im = ana_im[(mu, nu)] - fd_im;
                    if diff_re.abs() > coord_max_re {
                        coord_max_re = diff_re.abs();
                    }
                    if diff_im.abs() > coord_max_im {
                        coord_max_im = diff_im.abs();
                    }
                    if diff_re.abs() > global_max_re {
                        global_max_re = diff_re.abs();
                        global_worst_re = (coord, point_idx, mu, nu, ana_re[(mu, nu)], fd_re);
                    }
                    if diff_im.abs() > global_max_im {
                        global_max_im = diff_im.abs();
                        global_worst_im = (coord, point_idx, mu, nu, ana_im[(mu, nu)], fd_im);
                    }
                }
            }
        }
        println!(
            "Bloch AES VxM fixed-density coord {coord}: max_re={coord_max_re:.3e} max_im={coord_max_im:.3e}"
        );
    }
    println!(
        "Bloch AES VxM fixed-density global: max_re={global_max_re:.3e} worst_re={global_worst_re:?} max_im={global_max_im:.3e} worst_im={global_worst_im:?}"
    );
}

#[test]
#[ignore]
fn water_bloch_uncoupled_response_matches_fixed_fock_fd() {
    let params = Gfn2Parameters::from_file(param_path()).unwrap();
    let model = Gfn2PbcModel::new(params);
    let system = water_pbc_system_bohr();
    let mut electronic_options = ElectronicOptions::default();
    electronic_options.enable_d4 = false;
    electronic_options.enable_d4_atm = false;
    electronic_options.enable_aes_scf = false;
    electronic_options.kpoint_grid = Some([2, 2, 2]);
    electronic_options.kpoint_shifted = true;
    electronic_options.charge_tolerance = 1.0e-11;
    electronic_options.final_polish_iterations = 20;
    electronic_options.max_scf = 300;
    let electronic = run_electronic_core(&system, &model, electronic_options.clone()).unwrap();
    let bands =
        reconstruct_kpoint_gradient_bands(&system, &model, &electronic, &electronic_options)
            .unwrap();
    let zero_kernel = Matrix::zeros(electronic.basis.shells.len(), electronic.basis.shells.len());
    let problem = BlochCphfProblem::build(&electronic.basis, &zero_kernel, bands).unwrap();
    let zero_atom_shift = vec![0.0; system.atoms.len()];
    let ao_scalar = native_ao_scalar_potentials(
        &system,
        &model,
        &electronic.basis,
        &electronic.shell_charges,
        Some(&electronic.shell_scc_potential),
        &zero_atom_shift,
        model.cutoffs.scc_short_range,
    )
    .unwrap();
    let derivative_potential = CphfDerivativePotential {
        ao_scalar_potential: Some(&ao_scalar),
        ao_scalar_potential_derivatives: None,
        cn_h0_derivatives: None,
        aes_potential: None,
        aes_potential_derivatives: None,
        aes_response: None,
    };
    let rhs = bloch_cartesian_cphf_rhs_vectors(
        &system,
        &model.params,
        &electronic.coordination_numbers,
        AoDerivativeOptions {
            cutoff: model.cutoffs.integral,
            screening_threshold: 0.0,
        },
        derivative_potential,
        &problem,
    )
    .unwrap();
    let derivatives = bloch_cartesian_ao_derivative_matrices(
        &system,
        &model.params,
        &electronic.coordination_numbers,
        AoDerivativeOptions {
            cutoff: model.cutoffs.integral,
            screening_threshold: 0.0,
        },
        derivative_potential,
        &problem,
    )
    .unwrap();
    let step = 1.0e-4;
    for coord in [1usize, 2usize] {
        let solution = solve_cphf_with_options(
            CphfOptions {
                tol: 1.0e-12,
                max_iter: 64,
            },
            |u| problem.sigma(None, u),
            &rhs[coord],
        )
        .unwrap();
        let mut response = bloch_response_density(&problem, &solution.amplitudes).unwrap();
        add_bloch_occupied_metric_response(&mut response, &problem, &derivatives[coord]).unwrap();
        let (plus, minus) = {
            let mut plus = system.clone();
            add_axis(&mut plus.atoms[coord / 3].position, coord % 3, step);
            let mut minus = system.clone();
            add_axis(&mut minus.atoms[coord / 3].position, coord % 3, -step);
            (
                reconstruct_kpoint_gradient_bands(&plus, &model, &electronic, &electronic_options)
                    .unwrap(),
                reconstruct_kpoint_gradient_bands(&minus, &model, &electronic, &electronic_options)
                    .unwrap(),
            )
        };
        let fd = kpoint_response_fd_for_test(&plus, &minus, electronic.basis.len(), step);
        let (d_p, d_w) = max_kpoint_response_diff_for_test(&response, &fd);
        println!("Bloch uncoupled fixed-Fock response coord {coord}: dP={d_p:.3e} dW={d_w:.3e}");
    }
}

#[test]
#[ignore]
fn water_bloch_uncoupled_aes_response_matches_fixed_fock_fd() {
    let params = Gfn2Parameters::from_file(param_path()).unwrap();
    let model = Gfn2PbcModel::new(params);
    let system = water_pbc_system_bohr();
    let mut electronic_options = ElectronicOptions::default();
    electronic_options.enable_d4 = false;
    electronic_options.enable_d4_atm = false;
    electronic_options.enable_aes_scf = true;
    electronic_options.kpoint_grid = Some([2, 2, 2]);
    electronic_options.kpoint_shifted = true;
    electronic_options.charge_tolerance = 1.0e-11;
    electronic_options.final_polish_iterations = 20;
    electronic_options.max_scf = 300;
    let electronic = run_electronic_core(&system, &model, electronic_options.clone()).unwrap();
    let bands =
        reconstruct_kpoint_gradient_bands(&system, &model, &electronic, &electronic_options)
            .unwrap();
    let zero_kernel = Matrix::zeros(electronic.basis.shells.len(), electronic.basis.shells.len());
    let problem = BlochCphfProblem::build(&electronic.basis, &zero_kernel, bands).unwrap();
    let zero_atom_shift = vec![0.0; system.atoms.len()];
    let ao_scalar = native_ao_scalar_potentials(
        &system,
        &model,
        &electronic.basis,
        &electronic.shell_charges,
        Some(&electronic.shell_scc_potential),
        &zero_atom_shift,
        model.cutoffs.scc_short_range,
    )
    .unwrap();
    let derivative_potential = CphfDerivativePotential {
        ao_scalar_potential: Some(&ao_scalar),
        ao_scalar_potential_derivatives: None,
        cn_h0_derivatives: None,
        aes_potential: Some(&electronic.aes_potential),
        aes_potential_derivatives: None,
        aes_response: None,
    };
    let rhs = bloch_cartesian_cphf_rhs_vectors(
        &system,
        &model.params,
        &electronic.coordination_numbers,
        AoDerivativeOptions {
            cutoff: model.cutoffs.integral,
            screening_threshold: 0.0,
        },
        derivative_potential,
        &problem,
    )
    .unwrap();
    let derivatives = bloch_cartesian_ao_derivative_matrices(
        &system,
        &model.params,
        &electronic.coordination_numbers,
        AoDerivativeOptions {
            cutoff: model.cutoffs.integral,
            screening_threshold: 0.0,
        },
        derivative_potential,
        &problem,
    )
    .unwrap();
    let step = 1.0e-4;
    for coord in [0usize, 1usize, 2usize] {
        let solution = solve_cphf_with_options(
            CphfOptions {
                tol: 1.0e-12,
                max_iter: 64,
            },
            |u| problem.sigma(None, u),
            &rhs[coord],
        )
        .unwrap();
        let mut response = bloch_response_density(&problem, &solution.amplitudes).unwrap();
        add_bloch_occupied_metric_response(&mut response, &problem, &derivatives[coord]).unwrap();
        let (plus, minus) = {
            let mut plus = system.clone();
            add_axis(&mut plus.atoms[coord / 3].position, coord % 3, step);
            let mut minus = system.clone();
            add_axis(&mut minus.atoms[coord / 3].position, coord % 3, -step);
            (
                reconstruct_kpoint_gradient_bands(&plus, &model, &electronic, &electronic_options)
                    .unwrap(),
                reconstruct_kpoint_gradient_bands(&minus, &model, &electronic, &electronic_options)
                    .unwrap(),
            )
        };
        let fd = kpoint_response_fd_for_test(&plus, &minus, electronic.basis.len(), step);
        let (d_p, d_w) = max_kpoint_response_diff_for_test(&response, &fd);
        println!(
            "Bloch uncoupled AES fixed-Fock response coord {coord}: dP={d_p:.3e} dW={d_w:.3e}"
        );
    }
}

#[test]
#[ignore]
fn gamma_aes_kernel_matches_direct_density_response_fock() {
    let params = Gfn2Parameters::from_file(param_path()).unwrap();
    let model = Gfn2PbcModel::new(params);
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
    let mut electronic_options = ElectronicOptions::default();
    electronic_options.enable_d4 = false;
    electronic_options.enable_d4_atm = false;
    electronic_options.enable_aes_scf = true;
    electronic_options.charge_tolerance = 1.0e-12;
    electronic_options.final_polish_iterations = 40;
    electronic_options.max_scf = 500;
    let electronic = run_electronic_core(&system, &model, electronic_options).unwrap();
    let eig =
        lowdin_solve_generalized(&electronic.fock, &electronic.integrals.overlap, 1.0e-10).unwrap();
    let space = CphfSpace::from_occupations(&electronic.occupations).unwrap();
    let kernel = GammaAesCphfKernel::build(
        &system,
        &model.params,
        &electronic.basis,
        &eig.vectors,
        &electronic.occupations,
        &space,
        AoDerivativeOptions {
            cutoff: model.cutoffs.integral,
            screening_threshold: 0.0,
        },
        CphfAesResponseOptions {
            ewald: model.ewald,
            charged_cell: ChargedCellTreatment::UniformNeutralizingBackground,
            damping_cutoff: model.cutoffs.aes,
        },
    )
    .unwrap();
    let amplitudes = (0..space.len())
        .map(|idx| 0.01 * ((idx % 5) as f64 - 2.0))
        .collect::<Vec<_>>();
    let density = response_density(&eig.vectors, &electronic.occupations, &amplitudes).unwrap();
    let mut direct_multipoles = zero_multipoles(system.atoms.len());
    for pair in &kernel.pairs {
        let rho = density[(pair.nu, pair.mu)];
        accumulate_pair_multipoles_on_atom(&mut direct_multipoles, pair.ket_atom, pair, rho)
            .unwrap();
    }
    finalize_transition_multipoles(&mut direct_multipoles);
    let potential = ewald_aes_potentials(
        &system,
        &model.params,
        &direct_multipoles,
        model.ewald,
        ChargedCellTreatment::UniformNeutralizingBackground,
        model.cutoffs.aes,
    )
    .unwrap();
    let fock = aes_response_fock_matrix(electronic.basis.len(), &kernel.pairs, &potential).unwrap();
    let direct = space
        .pairs
        .iter()
        .map(|&(i, a)| mo_matrix_element(&eig.vectors, &fock, i, a))
        .collect::<Vec<_>>();
    let kernel_apply = kernel.apply(&amplitudes).unwrap();
    let max_direct = direct
        .iter()
        .zip(kernel_apply.iter())
        .map(|(&a, &b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    let max_half = direct
        .iter()
        .zip(kernel_apply.iter())
        .map(|(&a, &b)| (0.5 * a - b).abs())
        .fold(0.0_f64, f64::max);
    let max_minus = direct
        .iter()
        .zip(kernel_apply.iter())
        .map(|(&a, &b)| (a + b).abs())
        .fold(0.0_f64, f64::max);
    println!(
        "Gamma AES kernel direct comparison: direct={max_direct:.3e} half={max_half:.3e} minus={max_minus:.3e}"
    );
}

#[test]
#[ignore]
fn bloch_aes_transition_kernel_matches_density_and_rotation_fd() {
    let params = Gfn2Parameters::from_file(param_path()).unwrap();
    let model = Gfn2PbcModel::new(params);
    let system = water_pbc_system_bohr();
    let mut electronic_options = ElectronicOptions::default();
    electronic_options.enable_d4 = false;
    electronic_options.enable_d4_atm = false;
    electronic_options.enable_aes_scf = true;
    electronic_options.kpoint_grid = Some([2, 2, 2]);
    electronic_options.kpoint_shifted = true;
    electronic_options.charge_tolerance = 1.0e-11;
    electronic_options.final_polish_iterations = 20;
    electronic_options.max_scf = 300;
    let electronic = run_electronic_core(&system, &model, electronic_options.clone()).unwrap();
    let bands =
        reconstruct_kpoint_gradient_bands(&system, &model, &electronic, &electronic_options)
            .unwrap();
    let kernel_matrix =
        response_shell_scc_kernel_matrix(&system, &model, &electronic.basis).unwrap();
    let problem = BlochCphfProblem::build(&electronic.basis, &kernel_matrix, bands).unwrap();
    let kernel = BlochAesCphfKernel::build(
        &system,
        &model.params,
        &problem,
        AoDerivativeOptions {
            cutoff: model.cutoffs.integral,
            screening_threshold: 0.0,
        },
        CphfAesResponseOptions {
            ewald: model.ewald,
            charged_cell: model.pbc_electrostatics.charged_cell,
            damping_cutoff: model.cutoffs.aes,
        },
    )
    .unwrap();

    let amplitudes = (0..problem.len())
        .map(|idx| 0.01 * ((idx % 7) as f64 - 3.0))
        .collect::<Vec<_>>();
    let response = bloch_response_density(&problem, &amplitudes).unwrap();
    let direct_multipoles =
        bloch_aes_multipoles_from_response(&system, &kernel.pairs, &response).unwrap();
    let transition_multipoles = kernel.induced_response_multipoles(&amplitudes).unwrap();
    let max_multipoles =
        max_atomic_multipole_diff_for_test(&direct_multipoles, &transition_multipoles);

    let potential = ewald_aes_potentials(
        &system,
        &model.params,
        &direct_multipoles,
        model.ewald,
        model.pbc_electrostatics.charged_cell,
        model.cutoffs.aes,
    )
    .unwrap();
    let direct = bloch_aes_project_kernel_fock_for_test(&problem, &kernel.pairs, &potential);
    let applied = kernel.apply(&problem, &amplitudes).unwrap();
    let max_apply = direct
        .iter()
        .zip(applied.iter())
        .map(|(&a, &b)| (a - b).abs())
        .fold(0.0_f64, f64::max);

    let theta = 1.0e-5;
    let mut max_rotation_multipoles = 0.0_f64;
    let mut worst_rotation_multipoles = (0usize, 0.0_f64);
    let mut max_rotation_fock = 0.0_f64;
    let mut worst_rotation_fock = (0usize, 0usize, 0.0_f64, 0.0_f64);
    for label_idx in 0..problem.len() {
        let weight_sqrt = problem.points[problem.labels[label_idx].point]
            .point
            .kpoint
            .weight
            .sqrt();
        if weight_sqrt <= 1.0e-14 {
            continue;
        }
        let rotated_plus =
            rotated_bloch_problem_points_for_test(&problem, label_idx, theta).unwrap();
        let rotated_minus =
            rotated_bloch_problem_points_for_test(&problem, label_idx, -theta).unwrap();
        let multipoles_plus = bloch_aes_ground_multipoles_from_problem_points_for_test(
            &system,
            &kernel.pairs,
            &rotated_plus,
        )
        .unwrap();
        let multipoles_minus = bloch_aes_ground_multipoles_from_problem_points_for_test(
            &system,
            &kernel.pairs,
            &rotated_minus,
        )
        .unwrap();
        let fd_amp_multipoles = finite_difference_multipoles_for_test(
            &multipoles_plus,
            &multipoles_minus,
            2.0 * theta * weight_sqrt,
        );
        let unit = (0..problem.len())
            .map(|idx| if idx == label_idx { 1.0 } else { 0.0 })
            .collect::<Vec<_>>();
        let transition_unit = kernel.induced_response_multipoles(&unit).unwrap();
        let rotation_multipoles =
            max_atomic_multipole_diff_for_test(&fd_amp_multipoles, &transition_unit);
        if rotation_multipoles > max_rotation_multipoles {
            max_rotation_multipoles = rotation_multipoles;
            worst_rotation_multipoles = (label_idx, rotation_multipoles);
        }

        let potential_plus = ewald_aes_potentials(
            &system,
            &model.params,
            &multipoles_plus,
            model.ewald,
            ChargedCellTreatment::UniformNeutralizingBackground,
            model.cutoffs.aes,
        )
        .unwrap();
        let potential_minus = ewald_aes_potentials(
            &system,
            &model.params,
            &multipoles_minus,
            model.ewald,
            ChargedCellTreatment::UniformNeutralizingBackground,
            model.cutoffs.aes,
        )
        .unwrap();
        let fd_fock =
            bloch_aes_project_kernel_fock_for_test(&problem, &kernel.pairs, &potential_plus)
                .iter()
                .zip(
                    bloch_aes_project_kernel_fock_for_test(
                        &problem,
                        &kernel.pairs,
                        &potential_minus,
                    )
                    .iter(),
                )
                .map(|(&p, &m)| (p - m) / (2.0 * theta * weight_sqrt))
                .collect::<Vec<_>>();
        let unit_apply = kernel.apply(&problem, &unit).unwrap();
        for (row, (&fd, &applied)) in fd_fock.iter().zip(unit_apply.iter()).enumerate() {
            let diff = (fd - applied).abs();
            if diff > max_rotation_fock {
                max_rotation_fock = diff;
                worst_rotation_fock = (label_idx, row, fd, applied);
            }
        }
    }

    println!(
        "Bloch AES kernel comparison: multipoles={max_multipoles:.3e} apply={max_apply:.3e} rotation_multipoles={max_rotation_multipoles:.3e} worst_m={worst_rotation_multipoles:?} rotation_fock={max_rotation_fock:.3e} worst_f={worst_rotation_fock:?}"
    );
}

#[test]
#[ignore]
fn water_bloch_aes_fd_response_satisfies_cphf_equation() {
    let params = Gfn2Parameters::from_file(param_path()).unwrap();
    let model = Gfn2PbcModel::new(params);
    let system = water_pbc_system_bohr();
    let mut electronic_options = ElectronicOptions::default();
    electronic_options.enable_d4 = false;
    electronic_options.enable_d4_atm = false;
    electronic_options.enable_aes_scf = true;
    electronic_options.kpoint_grid = Some([2, 2, 2]);
    electronic_options.kpoint_shifted = true;
    electronic_options.charge_tolerance = 1.0e-12;
    electronic_options.final_polish_iterations = 40;
    electronic_options.max_scf = 500;
    let electronic = run_electronic_core(&system, &model, electronic_options.clone()).unwrap();
    let bands =
        reconstruct_kpoint_gradient_bands(&system, &model, &electronic, &electronic_options)
            .unwrap();
    let shell_kernel =
        response_shell_scc_kernel_matrix(&system, &model, &electronic.basis).unwrap();
    let problem = BlochCphfProblem::build(&electronic.basis, &shell_kernel, bands).unwrap();
    let trial = (0..problem.len())
        .map(|idx| 0.01 * ((idx % 5) as f64 - 2.0))
        .collect::<Vec<_>>();
    let trial_response = bloch_response_density(&problem, &trial).unwrap();
    let trial_projected = project_bloch_amplitudes_for_test(&problem, &trial_response).unwrap();
    let projection_roundtrip = trial
        .iter()
        .zip(trial_projected.iter())
        .map(|(&a, &b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    println!("Bloch amplitude projection roundtrip={projection_roundtrip:.3e}");
    let zero_atom_shift = vec![0.0; system.atoms.len()];
    let ao_scalar = native_ao_scalar_potentials(
        &system,
        &model,
        &electronic.basis,
        &electronic.shell_charges,
        Some(&electronic.shell_scc_potential),
        &zero_atom_shift,
        model.cutoffs.scc_short_range,
    )
    .unwrap();
    let aes_potential_derivs = crate::hessian::cphf_aes_potential_derivatives_fd(
        &system,
        &model,
        &electronic.multipoles,
        1.0e-5,
    )
    .unwrap();
    let derivative_potential = CphfDerivativePotential {
        ao_scalar_potential: Some(&ao_scalar),
        ao_scalar_potential_derivatives: None,
        cn_h0_derivatives: None,
        aes_potential: Some(&electronic.aes_potential),
        aes_potential_derivatives: Some(&aes_potential_derivs),
        aes_response: Some(CphfAesResponseOptions {
            ewald: model.ewald,
            charged_cell: model.pbc_electrostatics.charged_cell,
            damping_cutoff: model.cutoffs.aes,
        }),
    };
    let ao_options = AoDerivativeOptions {
        cutoff: model.cutoffs.integral,
        screening_threshold: 0.0,
    };
    let aes_kernel = BlochAesCphfKernel::build(
        &system,
        &model.params,
        &problem,
        ao_options,
        derivative_potential.aes_response.unwrap(),
    )
    .unwrap();
    let saved_dv = std::env::var_os("GFN2_DIAG_ENABLE_BLOCH_AES_DV");
    let saved_dv_rhs = std::env::var_os("GFN2_DIAG_ENABLE_BLOCH_AES_DV_RHS");
    let saved_dv_mat = std::env::var_os("GFN2_DIAG_ENABLE_BLOCH_AES_DV_MAT");
    std::env::remove_var("GFN2_DIAG_ENABLE_BLOCH_AES_DV");
    std::env::remove_var("GFN2_DIAG_ENABLE_BLOCH_AES_DV_RHS");
    std::env::remove_var("GFN2_DIAG_ENABLE_BLOCH_AES_DV_MAT");
    let derivative_matrices_no_dv = bloch_cartesian_ao_derivative_matrices(
        &system,
        &model.params,
        &electronic.coordination_numbers,
        ao_options,
        derivative_potential,
        &problem,
    )
    .unwrap();
    let mut rhs_no_dv = bloch_cartesian_cphf_rhs_vectors(
        &system,
        &model.params,
        &electronic.coordination_numbers,
        ao_options,
        derivative_potential,
        &problem,
    )
    .unwrap();
    let rhs_no_dv_base = rhs_no_dv.clone();
    add_bloch_metric_scc_rhs(&mut rhs_no_dv, &problem, &derivative_matrices_no_dv, 1.0).unwrap();
    let rhs_no_dv_no_metric_aes = rhs_no_dv.clone();
    add_bloch_metric_aes_rhs(
        &mut rhs_no_dv,
        &problem,
        &derivative_matrices_no_dv,
        &aes_kernel,
    )
    .unwrap();
    let rhs_no_dv_full = rhs_no_dv.clone();

    std::env::set_var("GFN2_DIAG_ENABLE_BLOCH_AES_DV", "1");
    let derivative_matrices_dv = bloch_cartesian_ao_derivative_matrices(
        &system,
        &model.params,
        &electronic.coordination_numbers,
        ao_options,
        derivative_potential,
        &problem,
    )
    .unwrap();
    let mut rhs_dv = bloch_cartesian_cphf_rhs_vectors(
        &system,
        &model.params,
        &electronic.coordination_numbers,
        ao_options,
        derivative_potential,
        &problem,
    )
    .unwrap();
    let rhs_dv_base = rhs_dv.clone();
    add_bloch_metric_scc_rhs(&mut rhs_dv, &problem, &derivative_matrices_dv, 1.0).unwrap();
    let rhs_dv_no_metric_aes = rhs_dv.clone();
    add_bloch_metric_aes_rhs(&mut rhs_dv, &problem, &derivative_matrices_dv, &aes_kernel).unwrap();
    let rhs_dv_full = rhs_dv.clone();
    match saved_dv {
        Some(value) => std::env::set_var("GFN2_DIAG_ENABLE_BLOCH_AES_DV", value),
        None => std::env::remove_var("GFN2_DIAG_ENABLE_BLOCH_AES_DV"),
    }
    match saved_dv_rhs {
        Some(value) => std::env::set_var("GFN2_DIAG_ENABLE_BLOCH_AES_DV_RHS", value),
        None => std::env::remove_var("GFN2_DIAG_ENABLE_BLOCH_AES_DV_RHS"),
    }
    match saved_dv_mat {
        Some(value) => std::env::set_var("GFN2_DIAG_ENABLE_BLOCH_AES_DV_MAT", value),
        None => std::env::remove_var("GFN2_DIAG_ENABLE_BLOCH_AES_DV_MAT"),
    }
    let derivative_matrices = derivative_matrices_no_dv;
    let rhs_no_metric_aes = rhs_no_dv_no_metric_aes.clone();
    let rhs_full = rhs_no_dv_full.clone();
    let mut rhs_metric_aes_flipped = rhs_no_metric_aes.clone();
    for coord in 0..rhs_metric_aes_flipped.len() {
        for idx in 0..rhs_metric_aes_flipped[coord].len() {
            rhs_metric_aes_flipped[coord][idx] =
                2.0 * rhs_no_metric_aes[coord][idx] - rhs_full[coord][idx];
        }
    }

    let step = 1.0e-5;
    let ground_aes_pairs = build_aes_cphf_pairs(&system, &electronic.basis, ao_options).unwrap();
    let ground_fixed_multipoles = bloch_aes_ground_multipoles_with_reference_for_test(
        &system,
        &electronic.basis,
        &ground_aes_pairs,
        &problem.points,
    )
    .unwrap();
    let fixed_charge = ground_fixed_multipoles
        .iter()
        .map(|m| m.charge)
        .sum::<f64>();
    let electronic_charge = electronic.multipoles.iter().map(|m| m.charge).sum::<f64>();
    println!(
        "Bloch fixed-density ground multipoles: max={:.3e} q_fixed={fixed_charge:.12e} q_electronic={electronic_charge:.12e}",
        max_atomic_multipole_diff_for_test(&ground_fixed_multipoles, &electronic.multipoles)
    );
    let fixed_density_bands = |coord: usize, delta: f64| {
        let mut displaced = system.clone();
        add_axis(&mut displaced.atoms[coord / 3].position, coord % 3, delta);
        let pairs = build_aes_cphf_pairs(&displaced, &electronic.basis, ao_options).unwrap();
        let multipoles = bloch_aes_ground_multipoles_with_reference_for_test(
            &displaced,
            &electronic.basis,
            &pairs,
            &problem.points,
        )
        .unwrap();
        let potential = ewald_aes_potentials(
            &displaced,
            &model.params,
            &multipoles,
            model.ewald,
            aes_response_charged_cell(
                &displaced,
                model.pbc_electrostatics.charged_cell,
                &multipoles,
            ),
            model.cutoffs.aes,
        )
        .unwrap();
        let mut fixed = electronic.clone();
        fixed.multipoles = multipoles;
        fixed.aes_potential = potential;
        reconstruct_kpoint_gradient_bands(&displaced, &model, &fixed, &electronic_options).unwrap()
    };
    let fixed_density_multipoles = |coord: usize, delta: f64| {
        let mut displaced = system.clone();
        add_axis(&mut displaced.atoms[coord / 3].position, coord % 3, delta);
        let pairs = build_aes_cphf_pairs(&displaced, &electronic.basis, ao_options).unwrap();
        bloch_aes_ground_multipoles_with_reference_for_test(
            &displaced,
            &electronic.basis,
            &pairs,
            &problem.points,
        )
        .unwrap()
    };
    for coord in [0usize, 1usize, 2usize] {
        let displaced_bands = |delta: f64| {
            let mut displaced = system.clone();
            add_axis(&mut displaced.atoms[coord / 3].position, coord % 3, delta);
            let scf = run_electronic_core(&displaced, &model, electronic_options.clone()).unwrap();
            reconstruct_kpoint_gradient_bands(&displaced, &model, &scf, &electronic_options)
                .unwrap()
        };
        let plus = displaced_bands(step);
        let minus = displaced_bands(-step);
        let plus_fixed_density = fixed_density_bands(coord, step);
        let minus_fixed_density = fixed_density_bands(coord, -step);
        let fixed_mp_plus = fixed_density_multipoles(coord, step);
        let fixed_mp_minus = fixed_density_multipoles(coord, -step);
        let mut fixed_mp_fd = zero_multipoles(system.atoms.len());
        for atom in 0..system.atoms.len() {
            fixed_mp_fd[atom].charge =
                (fixed_mp_plus[atom].charge - fixed_mp_minus[atom].charge) / (2.0 * step);
            fixed_mp_fd[atom].dipole =
                (fixed_mp_plus[atom].dipole - fixed_mp_minus[atom].dipole) * (0.5 / step);
            fixed_mp_fd[atom].quadrupole.xx = (fixed_mp_plus[atom].quadrupole.xx
                - fixed_mp_minus[atom].quadrupole.xx)
                / (2.0 * step);
            fixed_mp_fd[atom].quadrupole.xy = (fixed_mp_plus[atom].quadrupole.xy
                - fixed_mp_minus[atom].quadrupole.xy)
                / (2.0 * step);
            fixed_mp_fd[atom].quadrupole.yy = (fixed_mp_plus[atom].quadrupole.yy
                - fixed_mp_minus[atom].quadrupole.yy)
                / (2.0 * step);
            fixed_mp_fd[atom].quadrupole.xz = (fixed_mp_plus[atom].quadrupole.xz
                - fixed_mp_minus[atom].quadrupole.xz)
                / (2.0 * step);
            fixed_mp_fd[atom].quadrupole.yz = (fixed_mp_plus[atom].quadrupole.yz
                - fixed_mp_minus[atom].quadrupole.yz)
                / (2.0 * step);
            fixed_mp_fd[atom].quadrupole.zz = (fixed_mp_plus[atom].quadrupole.zz
                - fixed_mp_minus[atom].quadrupole.zz)
                / (2.0 * step);
        }
        let fd = kpoint_response_fd_for_test(&plus, &minus, electronic.basis.len(), step);
        let mut metric = KPointAoResponse {
            points: problem
                .points
                .iter()
                .map(|point| KPointAoResponsePoint {
                    kpoint: point.point.kpoint,
                    density_re: Matrix::zeros(electronic.basis.len(), electronic.basis.len()),
                    density_im: Matrix::zeros(electronic.basis.len(), electronic.basis.len()),
                    spin_density_re: Matrix::zeros(electronic.basis.len(), electronic.basis.len()),
                    spin_density_im: Matrix::zeros(electronic.basis.len(), electronic.basis.len()),
                    energy_weighted_re: Matrix::zeros(
                        electronic.basis.len(),
                        electronic.basis.len(),
                    ),
                    energy_weighted_im: Matrix::zeros(
                        electronic.basis.len(),
                        electronic.basis.len(),
                    ),
                })
                .collect(),
        };
        add_bloch_occupied_metric_response(&mut metric, &problem, &derivative_matrices[coord])
            .unwrap();
        let saved_no_density = std::env::var_os("GFN2_DIAG_BLOCH_AES_NO_METRIC_DENSITY");
        let saved_no_explicit = std::env::var_os("GFN2_DIAG_BLOCH_AES_NO_METRIC_EXPLICIT");
        std::env::remove_var("GFN2_DIAG_BLOCH_AES_NO_METRIC_DENSITY");
        std::env::remove_var("GFN2_DIAG_BLOCH_AES_NO_METRIC_EXPLICIT");
        let metric_mp = bloch_metric_aes_multipoles(
            &system,
            &problem,
            &aes_kernel.pairs,
            coord,
            &metric,
            &derivative_matrices[coord],
        )
        .unwrap();
        std::env::set_var("GFN2_DIAG_BLOCH_AES_NO_METRIC_DENSITY", "1");
        let metric_mp_explicit = bloch_metric_aes_multipoles(
            &system,
            &problem,
            &aes_kernel.pairs,
            coord,
            &metric,
            &derivative_matrices[coord],
        )
        .unwrap();
        std::env::remove_var("GFN2_DIAG_BLOCH_AES_NO_METRIC_DENSITY");
        std::env::set_var("GFN2_DIAG_BLOCH_AES_NO_METRIC_EXPLICIT", "1");
        let metric_mp_density = bloch_metric_aes_multipoles(
            &system,
            &problem,
            &aes_kernel.pairs,
            coord,
            &metric,
            &derivative_matrices[coord],
        )
        .unwrap();
        match saved_no_density {
            Some(value) => std::env::set_var("GFN2_DIAG_BLOCH_AES_NO_METRIC_DENSITY", value),
            None => std::env::remove_var("GFN2_DIAG_BLOCH_AES_NO_METRIC_DENSITY"),
        }
        match saved_no_explicit {
            Some(value) => std::env::set_var("GFN2_DIAG_BLOCH_AES_NO_METRIC_EXPLICIT", value),
            None => std::env::remove_var("GFN2_DIAG_BLOCH_AES_NO_METRIC_EXPLICIT"),
        }
        println!(
            "Bloch AES fixed-density multipole derivative coord {coord}: metric={:.3e} explicitOnly={:.3e} densityOnly={:.3e}",
            max_atomic_multipole_diff_for_test(&metric_mp, &fixed_mp_fd),
            max_atomic_multipole_diff_for_test(&metric_mp_explicit, &fixed_mp_fd),
            max_atomic_multipole_diff_for_test(&metric_mp_density, &fixed_mp_fd),
        );
        let mut fd_orbital = fd.clone();
        for (target, metric_point) in fd_orbital.points.iter_mut().zip(metric.points.iter()) {
            for idx in 0..target.density_re.as_slice().len() {
                target.density_re.as_mut_slice()[idx] -= metric_point.density_re.as_slice()[idx];
                target.density_im.as_mut_slice()[idx] -= metric_point.density_im.as_slice()[idx];
                target.energy_weighted_re.as_mut_slice()[idx] -=
                    metric_point.energy_weighted_re.as_slice()[idx];
                target.energy_weighted_im.as_mut_slice()[idx] -=
                    metric_point.energy_weighted_im.as_slice()[idx];
            }
        }
        let amplitudes = project_bloch_amplitudes_for_test(&problem, &fd_orbital).unwrap();
        let induced_kernel_mp = aes_kernel.induced_response_multipoles(&amplitudes).unwrap();
        let induced_density_mp =
            bloch_aes_multipoles_from_response(&system, &aes_kernel.pairs, &fd_orbital).unwrap();
        println!(
            "Bloch AES induced multipoles coord {coord}: kernelVsDensity={:.3e}",
            max_atomic_multipole_diff_for_test(&induced_kernel_mp, &induced_density_mp)
        );
        let full_sigma = problem.sigma(Some(&aes_kernel), &amplitudes).unwrap();
        let no_aes_sigma = problem.sigma(None, &amplitudes).unwrap();
        let mut max_fd_coupling_diff = 0.0_f64;
        let mut worst_fd_coupling = (0usize, 0.0_f64, 0.0_f64);
        let mut max_fd_coupling_diff_no_dv = 0.0_f64;
        let mut worst_fd_coupling_no_dv = (0usize, 0.0_f64, 0.0_f64);
        let mut max_fixed_density_rhs_diff_no_dv = 0.0_f64;
        let mut worst_fixed_density_rhs_no_dv = (0usize, 0.0_f64, 0.0_f64);
        let mut max_fixed_density_rhs_diff_dv = 0.0_f64;
        let mut worst_fixed_density_rhs_dv = (0usize, 0.0_f64, 0.0_f64);
        let mut fixed_rhs_stage_max = [0.0_f64; 6];
        let mut fixed_rhs_stage_worst = [(0usize, 0.0_f64, 0.0_f64); 6];
        for (idx, label) in problem.labels.iter().enumerate() {
            let point = &problem.points[label.point].point;
            let plus_point = &plus.closed_or_common[label.point];
            let minus_point = &minus.closed_or_common[label.point];
            let plus_fixed_point = &plus_fixed_density.closed_or_common[label.point];
            let minus_fixed_point = &minus_fixed_density.closed_or_common[label.point];
            let n = electronic.basis.len();
            let mut resp_re = Matrix::zeros(n, n);
            let mut resp_im = Matrix::zeros(n, n);
            let mut resp_re_no_dv = Matrix::zeros(n, n);
            let mut resp_im_no_dv = Matrix::zeros(n, n);
            let mut fixed_density_f_re = Matrix::zeros(n, n);
            let mut fixed_density_f_im = Matrix::zeros(n, n);
            let mut fixed_density_s_re = Matrix::zeros(n, n);
            let mut fixed_density_s_im = Matrix::zeros(n, n);
            for row in 0..n {
                for col in 0..n {
                    let fd_re = (plus_point.matrices.fock.re[(row, col)]
                        - minus_point.matrices.fock.re[(row, col)])
                        / (2.0 * step);
                    let fd_im = (plus_point.matrices.fock.im[(row, col)]
                        - minus_point.matrices.fock.im[(row, col)])
                        / (2.0 * step);
                    resp_re[(row, col)] =
                        fd_re - derivative_matrices_dv[coord][label.point].h0_deriv_re[(row, col)];
                    resp_im[(row, col)] =
                        fd_im - derivative_matrices_dv[coord][label.point].h0_deriv_im[(row, col)];
                    resp_re_no_dv[(row, col)] =
                        fd_re - derivative_matrices[coord][label.point].h0_deriv_re[(row, col)];
                    resp_im_no_dv[(row, col)] =
                        fd_im - derivative_matrices[coord][label.point].h0_deriv_im[(row, col)];
                    fixed_density_f_re[(row, col)] = (plus_fixed_point.matrices.fock.re
                        [(row, col)]
                        - minus_fixed_point.matrices.fock.re[(row, col)])
                        / (2.0 * step);
                    fixed_density_f_im[(row, col)] = (plus_fixed_point.matrices.fock.im
                        [(row, col)]
                        - minus_fixed_point.matrices.fock.im[(row, col)])
                        / (2.0 * step);
                    fixed_density_s_re[(row, col)] = (plus_fixed_point.matrices.overlap.re
                        [(row, col)]
                        - minus_fixed_point.matrices.overlap.re[(row, col)])
                        / (2.0 * step);
                    fixed_density_s_im[(row, col)] = (plus_fixed_point.matrices.overlap.im
                        [(row, col)]
                        - minus_fixed_point.matrices.overlap.im[(row, col)])
                        / (2.0 * step);
                }
            }
            let (fd_ai, _) = bloch_complex_mo_matrix_element(
                &resp_re,
                &resp_im,
                &point.bands[label.occupied],
                &point.bands[label.virtual_orbital],
            )
            .unwrap();
            let (fd_ai_no_dv, _) = bloch_complex_mo_matrix_element(
                &resp_re_no_dv,
                &resp_im_no_dv,
                &point.bands[label.occupied],
                &point.bands[label.virtual_orbital],
            )
            .unwrap();
            let (fixed_density_f_ai, _) = bloch_complex_mo_matrix_element(
                &fixed_density_f_re,
                &fixed_density_f_im,
                &point.bands[label.occupied],
                &point.bands[label.virtual_orbital],
            )
            .unwrap();
            let (fixed_density_s_ai, _) = bloch_complex_mo_matrix_element(
                &fixed_density_s_re,
                &fixed_density_s_im,
                &point.bands[label.occupied],
                &point.bands[label.virtual_orbital],
            )
            .unwrap();
            let fd_coupling = point.kpoint.weight.sqrt() * fd_ai;
            let fd_coupling_no_dv = point.kpoint.weight.sqrt() * fd_ai_no_dv;
            let fixed_density_rhs = point.kpoint.weight.sqrt()
                * (-fixed_density_f_ai + point.bands[label.occupied].energy * fixed_density_s_ai);
            let kernel_coupling = full_sigma[idx] - problem.diagonal[idx] * amplitudes[idx];
            let diff = (fd_coupling - kernel_coupling).abs();
            if diff > max_fd_coupling_diff {
                max_fd_coupling_diff = diff;
                worst_fd_coupling = (idx, fd_coupling, kernel_coupling);
            }
            let diff_no_dv = (fd_coupling_no_dv - kernel_coupling).abs();
            if diff_no_dv > max_fd_coupling_diff_no_dv {
                max_fd_coupling_diff_no_dv = diff_no_dv;
                worst_fd_coupling_no_dv = (idx, fd_coupling_no_dv, kernel_coupling);
            }
            let fixed_no_dv_diff = (rhs_no_dv_full[coord][idx] - fixed_density_rhs).abs();
            if fixed_no_dv_diff > max_fixed_density_rhs_diff_no_dv {
                max_fixed_density_rhs_diff_no_dv = fixed_no_dv_diff;
                worst_fixed_density_rhs_no_dv =
                    (idx, rhs_no_dv_full[coord][idx], fixed_density_rhs);
            }
            let fixed_dv_diff = (rhs_dv_full[coord][idx] - fixed_density_rhs).abs();
            if fixed_dv_diff > max_fixed_density_rhs_diff_dv {
                max_fixed_density_rhs_diff_dv = fixed_dv_diff;
                worst_fixed_density_rhs_dv = (idx, rhs_dv_full[coord][idx], fixed_density_rhs);
            }
            for (stage, value) in [
                rhs_no_dv_base[coord][idx],
                rhs_no_dv_no_metric_aes[coord][idx],
                rhs_no_dv_full[coord][idx],
                rhs_dv_base[coord][idx],
                rhs_dv_no_metric_aes[coord][idx],
                rhs_dv_full[coord][idx],
            ]
            .into_iter()
            .enumerate()
            {
                let stage_diff = (value - fixed_density_rhs).abs();
                if stage_diff > fixed_rhs_stage_max[stage] {
                    fixed_rhs_stage_max[stage] = stage_diff;
                    fixed_rhs_stage_worst[stage] = (idx, value, fixed_density_rhs);
                }
            }
        }
        let full_residual = full_sigma
            .iter()
            .zip(rhs_full[coord].iter())
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        let dv_residual = full_sigma
            .iter()
            .zip(rhs_dv_full[coord].iter())
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        let mut worst_full = (0usize, 0usize, 0usize, 0usize, 0.0_f64, 0.0_f64);
        let mut worst_dv = (0usize, 0usize, 0usize, 0usize, 0.0_f64, 0.0_f64);
        for (idx, (&sigma_value, &rhs_value)) in
            full_sigma.iter().zip(rhs_full[coord].iter()).enumerate()
        {
            let diff = (sigma_value - rhs_value).abs();
            if diff > (worst_full.4 - worst_full.5).abs() {
                let label = problem.labels[idx];
                worst_full = (
                    idx,
                    label.point,
                    label.occupied,
                    label.virtual_orbital,
                    sigma_value,
                    rhs_value,
                );
            }
        }
        for (idx, (&sigma_value, &rhs_value)) in
            full_sigma.iter().zip(rhs_dv_full[coord].iter()).enumerate()
        {
            let diff = (sigma_value - rhs_value).abs();
            if diff > (worst_dv.4 - worst_dv.5).abs() {
                let label = problem.labels[idx];
                worst_dv = (
                    idx,
                    label.point,
                    label.occupied,
                    label.virtual_orbital,
                    sigma_value,
                    rhs_value,
                );
            }
        }
        let no_aes_residual = no_aes_sigma
            .iter()
            .zip(rhs_full[coord].iter())
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        let no_metric_rhs_residual = full_sigma
            .iter()
            .zip(rhs_no_metric_aes[coord].iter())
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        let flipped_metric_rhs_residual = full_sigma
            .iter()
            .zip(rhs_metric_aes_flipped[coord].iter())
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        let rhs_norm = rhs_full[coord]
            .iter()
            .map(|v| v.abs())
            .fold(0.0_f64, f64::max);
        let reconstructed = bloch_response_density(&problem, &amplitudes).unwrap();
        let (d_p_orb, _) = max_kpoint_response_diff_for_test(&reconstructed, &fd_orbital);
        let mut reconstructed_full = reconstructed.clone();
        add_bloch_occupied_metric_response(
            &mut reconstructed_full,
            &problem,
            &derivative_matrices[coord],
        )
        .unwrap();
        let (d_p_full, _) = max_kpoint_response_diff_for_test(&reconstructed_full, &fd);
        println!(
            "Bloch AES FD CPHF residual coord {coord}: noDV={full_residual:.3e} withDV={dv_residual:.3e} noAESkernel={no_aes_residual:.3e} noMetricRhs={no_metric_rhs_residual:.3e} flipMetricRhs={flipped_metric_rhs_residual:.3e} rhs={rhs_norm:.3e} proj_dP_orb={d_p_orb:.3e} proj_dP_full={d_p_full:.3e} worst_no_dv={worst_full:?} worst_dv={worst_dv:?}"
        );
        println!(
            "Bloch AES FD coupling coord {coord}: fixedDV={max_fd_coupling_diff:.3e} worst={worst_fd_coupling:?} fixedNoDV={max_fd_coupling_diff_no_dv:.3e} worstNoDV={worst_fd_coupling_no_dv:?}"
        );
        println!(
            "Bloch AES fixed-density RHS coord {coord}: noDV={max_fixed_density_rhs_diff_no_dv:.3e} worstNoDV={worst_fixed_density_rhs_no_dv:?} withDV={max_fixed_density_rhs_diff_dv:.3e} worstDV={worst_fixed_density_rhs_dv:?}"
        );
        println!(
            "Bloch AES fixed-density RHS stages coord {coord}: base={:.3e} scc={:.3e} aes={:.3e} dvBase={:.3e} dvScc={:.3e} dvAes={:.3e} worst={fixed_rhs_stage_worst:?}",
            fixed_rhs_stage_max[0],
            fixed_rhs_stage_max[1],
            fixed_rhs_stage_max[2],
            fixed_rhs_stage_max[3],
            fixed_rhs_stage_max[4],
            fixed_rhs_stage_max[5],
        );
        for &(tag, idx) in &[
            ("coupling_dv", worst_fd_coupling.0),
            ("coupling_no_dv", worst_fd_coupling_no_dv.0),
        ] {
            let fd_dv = if tag == "coupling_dv" {
                worst_fd_coupling.1
            } else {
                worst_fd_coupling_no_dv.1
            };
            let kernel = if tag == "coupling_dv" {
                worst_fd_coupling.2
            } else {
                worst_fd_coupling_no_dv.2
            };
            let scc_kernel = no_aes_sigma[idx] - problem.diagonal[idx] * amplitudes[idx];
            let aes_kernel_part = full_sigma[idx] - no_aes_sigma[idx];
            let metric_scc_no_dv = rhs_no_dv_no_metric_aes[coord][idx] - rhs_no_dv_base[coord][idx];
            let metric_scc_dv = rhs_dv_no_metric_aes[coord][idx] - rhs_dv_base[coord][idx];
            let metric_aes_no_dv = rhs_no_dv_full[coord][idx] - rhs_no_dv_no_metric_aes[coord][idx];
            let metric_aes_dv = rhs_dv_full[coord][idx] - rhs_dv_no_metric_aes[coord][idx];
            let metric_no_dv = metric_scc_no_dv + metric_aes_no_dv;
            let metric_dv = metric_scc_dv + metric_aes_dv;
            println!(
                "Bloch AES coupling components coord {coord} {tag} idx={idx}: fd={fd_dv:.12e} kernel={kernel:.12e} sccKernel={scc_kernel:.12e} aesKernel={aes_kernel_part:.12e} kernelMinusMetricNoDV={:.12e} kernelMinusMetricDV={:.12e} metricSccNoDV={metric_scc_no_dv:.12e} metricAesNoDV={metric_aes_no_dv:.12e} metricNoDV={metric_no_dv:.12e} metricSccDV={metric_scc_dv:.12e} metricAesDV={metric_aes_dv:.12e} metricDV={metric_dv:.12e}",
                kernel - metric_no_dv,
                kernel - metric_dv,
            );
        }
        for &(tag, idx) in &[("no_dv", worst_full.0), ("dv", worst_dv.0)] {
            let target = full_sigma[idx];
            let no_dv = rhs_no_dv_full[coord][idx];
            let with_dv = rhs_dv_full[coord][idx];
            let metric_scc_no_dv = rhs_no_dv_no_metric_aes[coord][idx] - rhs_no_dv_base[coord][idx];
            let metric_scc_dv = rhs_dv_no_metric_aes[coord][idx] - rhs_dv_base[coord][idx];
            let metric_aes_no_dv = rhs_no_dv_full[coord][idx] - rhs_no_dv_no_metric_aes[coord][idx];
            let metric_aes_dv = rhs_dv_full[coord][idx] - rhs_dv_no_metric_aes[coord][idx];
            println!(
                "Bloch AES RHS components coord {coord} {tag} idx={idx}: target={target:.12e} noDV={no_dv:.12e} withDV={with_dv:.12e} dVdelta={:.12e} metricSccNoDV={metric_scc_no_dv:.12e} metricAesNoDV={metric_aes_no_dv:.12e} metricSccDV={metric_scc_dv:.12e} metricAesDV={metric_aes_dv:.12e}",
                with_dv - no_dv
            );
        }
    }
}

fn bloch_aes_project_kernel_fock_for_test(
    problem: &BlochCphfProblem<'_>,
    pairs: &[AesCphfPair],
    potential: &AesPotentials,
) -> Vec<f64> {
    let n = problem.basis.len();
    let mut fock_by_point = Vec::with_capacity(problem.points.len());
    for point in &problem.points {
        let mut re = Matrix::zeros(n, n);
        let mut im = Matrix::zeros(n, n);
        for pair in pairs {
            let value = -bloch_aes_fock_pair_from_moments(potential, pair);
            if value.abs() <= 1.0e-30 {
                continue;
            }
            let phase = bloch_phase(point.point.kpoint, pair.offset);
            re[(pair.mu, pair.nu)] += value * phase.cos();
            im[(pair.mu, pair.nu)] += value * phase.sin();
        }
        hermitize_complex_matrix_pair(&mut re, &mut im).unwrap();
        fock_by_point.push((re, im));
    }
    problem
        .labels
        .iter()
        .map(|label| {
            let point = &problem.points[label.point].point;
            let (re, im) = &fock_by_point[label.point];
            let (value_re, _) = bloch_complex_mo_matrix_element(
                re,
                im,
                &point.bands[label.occupied],
                &point.bands[label.virtual_orbital],
            )
            .unwrap();
            point.kpoint.weight.sqrt() * value_re
        })
        .collect()
}

fn rotated_bloch_problem_points_for_test(
    problem: &BlochCphfProblem<'_>,
    label_idx: usize,
    theta: f64,
) -> Result<Vec<BlochCphfPoint>> {
    let mut points = problem.points.clone();
    let label = problem.labels[label_idx];
    let point = &mut points[label.point].point;
    let occ = point.bands[label.occupied].clone();
    let virt = point.bands[label.virtual_orbital].clone();
    let c = theta.cos();
    let s = theta.sin();
    for mu in 0..occ.coeff_re.len() {
        point.bands[label.occupied].coeff_re[mu] = c * occ.coeff_re[mu] + s * virt.coeff_re[mu];
        point.bands[label.occupied].coeff_im[mu] = c * occ.coeff_im[mu] + s * virt.coeff_im[mu];
        point.bands[label.virtual_orbital].coeff_re[mu] =
            c * virt.coeff_re[mu] - s * occ.coeff_re[mu];
        point.bands[label.virtual_orbital].coeff_im[mu] =
            c * virt.coeff_im[mu] - s * occ.coeff_im[mu];
    }
    Ok(points)
}

fn bloch_aes_ground_multipoles_from_problem_points_for_test(
    system: &PeriodicSystem,
    pairs: &[AesCphfPair],
    points: &[BlochCphfPoint],
) -> Result<Vec<AtomicMultipole>> {
    let mut out = zero_multipoles(system.atoms.len());
    for point in points {
        for band in &point.point.bands {
            let wocc = point.point.kpoint.weight * band.occupation;
            if wocc.abs() <= 1.0e-14 {
                continue;
            }
            for pair in pairs {
                let phase = bloch_phase(point.point.kpoint, pair.offset);
                let (rho_re, rho_im) = complex_mo_outer_element(band, band, pair.mu, pair.nu);
                let rho = wocc * (rho_re * phase.cos() - rho_im * phase.sin());
                // Ket-referenced CAMM convention (matches the validated
                // `kpoint_mulliken_and_multipoles`); was bra_atom.
                accumulate_pair_multipoles_on_atom(&mut out, pair.ket_atom, pair, rho)?;
            }
        }
    }
    finalize_transition_multipoles(&mut out);
    Ok(out)
}

fn bloch_aes_ground_multipoles_with_reference_for_test(
    system: &PeriodicSystem,
    basis: &BasisSet,
    pairs: &[AesCphfPair],
    points: &[BlochCphfPoint],
) -> Result<Vec<AtomicMultipole>> {
    let nat = system.atoms.len();
    let mut atomic_populations = vec![0.0_f64; nat];
    let mut dip = vec![Vec3::zero(); nat];
    let mut quad = vec![Quadrupole::default(); nat];
    for point in points {
        for band in &point.point.bands {
            let wocc = point.point.kpoint.weight * band.occupation;
            if wocc.abs() <= 1.0e-14 {
                continue;
            }
            for pair in pairs {
                let phase = bloch_phase(point.point.kpoint, pair.offset);
                let (rho_re, rho_im) = complex_mo_outer_element(band, band, pair.mu, pair.nu);
                let rho = wocc * (rho_re * phase.cos() - rho_im * phase.sin());
                if rho.abs() <= 1.0e-30 {
                    continue;
                }
                // Ket-referenced CAMM convention (matches the validated
                // `kpoint_mulliken_and_multipoles`); was bra_atom.
                let atom = pair.ket_atom;
                let m = pair.moments;
                atomic_populations[atom] += rho * m[0];
                dip[atom].x -= rho * m[1];
                dip[atom].y -= rho * m[2];
                dip[atom].z -= rho * m[3];
                quad[atom].xx -= rho * m[4];
                quad[atom].xy -= rho * m[5];
                quad[atom].yy -= rho * m[6];
                quad[atom].xz -= rho * m[7];
                quad[atom].yz -= rho * m[8];
                quad[atom].zz -= rho * m[9];
            }
        }
    }
    Ok((0..nat)
        .map(|atom| {
            AtomicMultipole::new(
                basis.reference_electrons[atom] - atomic_populations[atom],
                dip[atom],
                quad[atom].gfn2_traceless(),
            )
        })
        .collect())
}

fn finite_difference_multipoles_for_test(
    plus: &[AtomicMultipole],
    minus: &[AtomicMultipole],
    denom: f64,
) -> Vec<AtomicMultipole> {
    plus.iter()
        .zip(minus.iter())
        .map(|(p, m)| AtomicMultipole {
            charge: (p.charge - m.charge) / denom,
            dipole: (p.dipole - m.dipole) / denom,
            quadrupole: Quadrupole {
                xx: (p.quadrupole.xx - m.quadrupole.xx) / denom,
                xy: (p.quadrupole.xy - m.quadrupole.xy) / denom,
                yy: (p.quadrupole.yy - m.quadrupole.yy) / denom,
                xz: (p.quadrupole.xz - m.quadrupole.xz) / denom,
                yz: (p.quadrupole.yz - m.quadrupole.yz) / denom,
                zz: (p.quadrupole.zz - m.quadrupole.zz) / denom,
            },
        })
        .collect()
}

fn max_atomic_multipole_diff_for_test(a: &[AtomicMultipole], b: &[AtomicMultipole]) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| {
            (x.charge - y.charge)
                .abs()
                .max((x.dipole - y.dipole).norm())
                .max((x.quadrupole.xx - y.quadrupole.xx).abs())
                .max((x.quadrupole.xy - y.quadrupole.xy).abs())
                .max((x.quadrupole.yy - y.quadrupole.yy).abs())
                .max((x.quadrupole.xz - y.quadrupole.xz).abs())
                .max((x.quadrupole.yz - y.quadrupole.yz).abs())
                .max((x.quadrupole.zz - y.quadrupole.zz).abs())
        })
        .fold(0.0_f64, f64::max)
}

fn water_pbc_system_bohr() -> PeriodicSystem {
    let b = 1.8897259886_f64;
    let lattice = Lattice::new(
        Mat3::from_columns(
            Vec3::new(14.0 * b, 0.0, 0.0),
            Vec3::new(0.0, 14.0 * b, 0.0),
            Vec3::new(0.0, 0.0, 14.0 * b),
        ),
        [true, true, true],
    )
    .unwrap();
    PeriodicSystem::new(
        vec![
            Atom {
                z: 8,
                position: Vec3::new(7.0 * b, 6.9946992696 * b, 7.0 * b),
            },
            Atom {
                z: 1,
                position: Vec3::new(7.7623785517 * b, 7.5886503652 * b, 7.0 * b),
            },
            Atom {
                z: 1,
                position: Vec3::new(6.2376214483 * b, 7.5886503652 * b, 7.0 * b),
            },
        ],
        Some(lattice),
    )
}

fn add_axis(position: &mut Vec3, axis: usize, delta: f64) {
    match axis {
        0 => position.x += delta,
        1 => position.y += delta,
        2 => position.z += delta,
        _ => unreachable!(),
    }
}

fn param_path() -> PathBuf {
    if let Ok(path) = std::env::var("GFN2_XTB_PARAM") {
        return PathBuf::from(path);
    }
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("data/param_gfn2-xtb.txt")
}

fn kpoint_response_fd_for_test(
    plus: &KPointGradientBands,
    minus: &KPointGradientBands,
    nbasis: usize,
    step: f64,
) -> KPointAoResponse {
    let plus = kpoint_bands_as_response_for_test(plus, nbasis);
    let minus = kpoint_bands_as_response_for_test(minus, nbasis);
    let mut points = Vec::with_capacity(plus.points.len());
    for (p, m) in plus.points.iter().zip(minus.points.iter()) {
        let mut point = KPointAoResponsePoint {
            kpoint: p.kpoint,
            density_re: p.density_re.clone(),
            density_im: p.density_im.clone(),
            spin_density_re: Matrix::zeros(nbasis, nbasis),
            spin_density_im: Matrix::zeros(nbasis, nbasis),
            energy_weighted_re: p.energy_weighted_re.clone(),
            energy_weighted_im: p.energy_weighted_im.clone(),
        };
        for idx in 0..point.density_re.as_slice().len() {
            point.density_re.as_mut_slice()[idx] =
                (p.density_re.as_slice()[idx] - m.density_re.as_slice()[idx]) / (2.0 * step);
            point.density_im.as_mut_slice()[idx] =
                (p.density_im.as_slice()[idx] - m.density_im.as_slice()[idx]) / (2.0 * step);
            point.energy_weighted_re.as_mut_slice()[idx] = (p.energy_weighted_re.as_slice()[idx]
                - m.energy_weighted_re.as_slice()[idx])
                / (2.0 * step);
            point.energy_weighted_im.as_mut_slice()[idx] = (p.energy_weighted_im.as_slice()[idx]
                - m.energy_weighted_im.as_slice()[idx])
                / (2.0 * step);
        }
        points.push(point);
    }
    KPointAoResponse { points }
}

fn kpoint_bands_as_response_for_test(
    bands: &KPointGradientBands,
    nbasis: usize,
) -> KPointAoResponse {
    let mut points = Vec::with_capacity(bands.closed_or_common.len());
    for point in &bands.closed_or_common {
        let mut density_re = Matrix::zeros(nbasis, nbasis);
        let mut density_im = Matrix::zeros(nbasis, nbasis);
        let mut energy_weighted_re = Matrix::zeros(nbasis, nbasis);
        let mut energy_weighted_im = Matrix::zeros(nbasis, nbasis);
        for band in &point.bands {
            if band.occupation.abs() <= 1.0e-14 {
                continue;
            }
            for mu in 0..nbasis {
                for nu in 0..nbasis {
                    let re = band.coeff_re[mu] * band.coeff_re[nu]
                        + band.coeff_im[mu] * band.coeff_im[nu];
                    let im = band.coeff_re[mu] * band.coeff_im[nu]
                        - band.coeff_im[mu] * band.coeff_re[nu];
                    density_re[(mu, nu)] += band.occupation * re;
                    density_im[(mu, nu)] += band.occupation * im;
                    energy_weighted_re[(mu, nu)] += band.occupation * band.energy * re;
                    energy_weighted_im[(mu, nu)] += band.occupation * band.energy * im;
                }
            }
        }
        points.push(KPointAoResponsePoint {
            kpoint: point.kpoint,
            density_re,
            density_im,
            spin_density_re: Matrix::zeros(nbasis, nbasis),
            spin_density_im: Matrix::zeros(nbasis, nbasis),
            energy_weighted_re,
            energy_weighted_im,
        });
    }
    KPointAoResponse { points }
}

fn project_bloch_amplitudes_for_test(
    problem: &BlochCphfProblem<'_>,
    response: &KPointAoResponse,
) -> Result<Vec<f64>> {
    if response.points.len() != problem.points.len() {
        return Err(Gfn2Error::InvalidInput(
            "Bloch test projection point count mismatch".to_string(),
        ));
    }
    let mut amplitudes = Vec::with_capacity(problem.len());
    let mut max_imag = 0.0_f64;
    for label in &problem.labels {
        let point = &problem.points[label.point].point;
        let resp = &response.points[label.point];
        let occupied = &point.bands[label.occupied];
        let virtual_orbital = &point.bands[label.virtual_orbital];
        let (s_occ_re, s_occ_im) = bloch_complex_matvec(
            &point.matrices.overlap.re,
            &point.matrices.overlap.im,
            &occupied.coeff_re,
            &occupied.coeff_im,
        )?;
        let (s_virt_re, s_virt_im) = bloch_complex_matvec(
            &point.matrices.overlap.re,
            &point.matrices.overlap.im,
            &virtual_orbital.coeff_re,
            &virtual_orbital.coeff_im,
        )?;
        let (d_s_occ_re, d_s_occ_im) =
            bloch_complex_matvec(&resp.density_re, &resp.density_im, &s_occ_re, &s_occ_im)?;
        let mut value_re = 0.0_f64;
        let mut value_im = 0.0_f64;
        for mu in 0..s_virt_re.len() {
            value_re += s_virt_re[mu] * d_s_occ_re[mu] + s_virt_im[mu] * d_s_occ_im[mu];
            value_im += s_virt_re[mu] * d_s_occ_im[mu] - s_virt_im[mu] * d_s_occ_re[mu];
        }
        max_imag = max_imag.max(value_im.abs());
        let occ_diff = occupied.occupation - virtual_orbital.occupation;
        amplitudes.push(point.kpoint.weight.sqrt() * value_re / occ_diff);
    }
    if max_imag > 1.0e-6 {
        println!("Bloch FD amplitude projection max_imag={max_imag:.3e}");
    }
    Ok(amplitudes)
}

fn max_kpoint_response_diff_for_test(a: &KPointAoResponse, b: &KPointAoResponse) -> (f64, f64) {
    let mut density = 0.0_f64;
    let mut weighted = 0.0_f64;
    for (pa, pb) in a.points.iter().zip(b.points.iter()) {
        density = density.max(pa.density_re.max_abs_diff(&pb.density_re));
        density = density.max(pa.density_im.max_abs_diff(&pb.density_im));
        weighted = weighted.max(pa.energy_weighted_re.max_abs_diff(&pb.energy_weighted_re));
        weighted = weighted.max(pa.energy_weighted_im.max_abs_diff(&pb.energy_weighted_im));
    }
    (density, weighted)
}

/// Spin-polarized Gamma CPHF acceptance: per-channel band-energy derivatives
/// `d eps_p^sigma / dx` from the coupled two-channel solve vs central FD of
/// the spin-resolved Lowdin eigenvalues of the re-converged spin Fock.
/// Synthetic W constants; H2O+ (all levels nondegenerate); CN + D4 on,
/// AES off (the spin CPHF AES block is staged).
#[test]
fn spin_gamma_cphf_band_energy_gradients_match_fd() {
    use crate::spin::{
        apply_spin_polarization_fock, spin_polarization_state, SpinPolarizationOptions,
        SpinPolarizationParameters,
    };

    let params = Gfn2Parameters::bundled_gfn2().unwrap();
    let model = Gfn2PbcModel::new(params);
    let mut w = SpinPolarizationParameters::default();
    w.set_pair(1, crate::params::AngularMomentum::S, crate::params::AngularMomentum::S, -0.072)
        .unwrap();
    w.set_pair(8, crate::params::AngularMomentum::S, crate::params::AngularMomentum::S, -0.031)
        .unwrap();
    w.set_pair(8, crate::params::AngularMomentum::S, crate::params::AngularMomentum::P, -0.025)
        .unwrap();
    w.set_pair(8, crate::params::AngularMomentum::P, crate::params::AngularMomentum::P, -0.028)
        .unwrap();

    let b = 1.8897259886_f64;
    let system_at = |shift: f64| -> PeriodicSystem {
        PeriodicSystem::new(
            vec![
                crate::system::Atom {
                    z: 8,
                    position: Vec3::new(0.0, -0.0024138852 * b, 0.0),
                },
                crate::system::Atom {
                    z: 1,
                    position: Vec3::new(0.7620624543 * b + shift, 0.5872069426 * b, 0.02 * b),
                },
                crate::system::Atom {
                    z: 1,
                    position: Vec3::new(-0.7620624543 * b, 0.5872069426 * b, 0.0),
                },
            ],
            None,
        )
    };
    let mut eo = ElectronicOptions::default();
    eo.charge = 1.0;
    eo.unpaired_electrons = Some(1);
    eo.spin_polarization = SpinPolarizationOptions {
        enabled: true,
        parameters: w,
    };
    eo.enable_aes_scf = false;
    eo.charge_tolerance = 1.0e-12;
    eo.final_polish_iterations = 20;

    // Spin-resolved eigenvalues of one converged reference.
    let spin_eigs = |shift: f64| -> (Vec<f64>, Vec<f64>) {
        let system = system_at(shift);
        let res = run_electronic_core(&system, &model, eo.clone()).unwrap();
        let state = spin_polarization_state(
            &res.basis,
            &eo.spin_polarization.parameters,
            &res.spin_shell_magnetizations,
        )
        .unwrap();
        let (fa, fb) = apply_spin_polarization_fock(
            &res.basis,
            &res.integrals.overlap,
            &res.fock,
            &state.shell_potentials,
        )
        .unwrap();
        let ea = lowdin_solve_generalized(&fa, &res.integrals.overlap, 1.0e-12).unwrap();
        let eb = lowdin_solve_generalized(&fb, &res.integrals.overlap, 1.0e-12).unwrap();
        (ea.values, eb.values)
    };

    let system = system_at(0.0);
    let reference = run_electronic_core(&system, &model, eo.clone()).unwrap();
    let state = spin_polarization_state(
        &reference.basis,
        &eo.spin_polarization.parameters,
        &reference.spin_shell_magnetizations,
    )
    .unwrap();
    let (fa, fb) = apply_spin_polarization_fock(
        &reference.basis,
        &reference.integrals.overlap,
        &reference.fock,
        &state.shell_potentials,
    )
    .unwrap();
    let eig_a = lowdin_solve_generalized(&fa, &reference.integrals.overlap, 1.0e-12).unwrap();
    let eig_b = lowdin_solve_generalized(&fb, &reference.integrals.overlap, 1.0e-12).unwrap();

    let mut kernel =
        response_shell_scc_kernel_matrix(&system, &model, &reference.basis).unwrap();
    crate::hessian::add_third_order_response_kernel(&mut kernel, &model, &reference).unwrap();
    crate::hessian::add_d4_charge_response_kernel(&mut kernel, &system, &model, &reference, true)
        .unwrap();
    let w_kernel = spin_shell_kernel(&reference.basis, &eo.spin_polarization.parameters).unwrap();
    let d4_shift =
        crate::hessian::cphf_d4_atomic_potential(&system, &model, &reference, true).unwrap();
    let ao_scalar = crate::native_gradient::native_ao_scalar_potentials(
        &system,
        &model,
        &reference.basis,
        &reference.shell_charges,
        Some(&reference.shell_scc_potential),
        &d4_shift,
        model.cutoffs.scc_short_range,
    )
    .unwrap();
    let ao_scalar_derivatives =
        crate::hessian::cphf_ao_scalar_potential_derivatives(&system, &model, &reference, true)
            .unwrap();
    let cn_h0 = crate::hessian::cphf_cn_h0_cartesian_derivatives(
        &system,
        &model,
        &crate::hessian::HessianOptions::default(),
    )
    .unwrap();
    let derivative_potential = CphfDerivativePotential {
        ao_scalar_potential: Some(&ao_scalar),
        ao_scalar_potential_derivatives: Some(&ao_scalar_derivatives),
        cn_h0_derivatives: Some(&cn_h0),
        aes_potential: None,
        aes_potential_derivatives: None,
        aes_response: None,
    };
    let ao_options = AoDerivativeOptions {
        cutoff: model.cutoffs.integral,
        screening_threshold: 0.0,
    };
    let cphf_options = CphfOptions {
        tol: 1.0e-11,
        max_iter: 300,
        ..CphfOptions::default()
    };
    let occ_a: Vec<f64> = reference.alpha_occupations.clone();
    let occ_b: Vec<f64> = reference.beta_occupations.clone();
    let result = solve_spin_gamma_cartesian_cphf(
        &system,
        &model.params,
        &reference.basis,
        &kernel,
        &w_kernel,
        SpinChannelRef {
            mos: &eig_a.vectors,
            orbital_energies: &eig_a.values,
            occupations: &occ_a,
        },
        SpinChannelRef {
            mos: &eig_b.vectors,
            orbital_energies: &eig_b.values,
            occupations: &occ_b,
        },
        &state.shell_potentials,
        &reference.integrals.overlap,
        &reference.coordination_numbers,
        ao_options,
        cphf_options,
        derivative_potential,
        // Integer-occupation reference: no temperature is needed, and None
        // makes a future smear an explicit error instead of a wrong answer.
        None,
    )
    .unwrap();
    assert!(result.converged);

    // FD along the probed coordinate (atom 1, x): H1 position shift.
    let h = 1.0e-4;
    let (ea_p, eb_p) = spin_eigs(h);
    let (ea_m, eb_m) = spin_eigs(-h);
    let coord = 3; // atom 1 (H), x
    let n_occ_a = occ_a.iter().filter(|&&f| f > 0.5).count();
    let n_occ_b = occ_b.iter().filter(|&&f| f > 0.5).count();
    let probes = [
        (true, n_occ_a - 1),  // alpha HOMO
        (true, n_occ_a),      // alpha LUMO
        (false, n_occ_b - 1), // beta HOMO
        (false, n_occ_b),     // beta LUMO
    ];
    for (alpha_channel, orbital) in probes {
        let analytic = spin_band_energy_gradient(
            &system,
            &model.params,
            &reference.basis,
            &result,
            &kernel,
            &w_kernel,
            SpinChannelRef {
                mos: &eig_a.vectors,
                orbital_energies: &eig_a.values,
                occupations: &occ_a,
            },
            SpinChannelRef {
                mos: &eig_b.vectors,
                orbital_energies: &eig_b.values,
                occupations: &occ_b,
            },
            &state.shell_potentials,
            &reference.integrals.overlap,
            None,
            coord,
            alpha_channel,
            orbital,
        )
        .unwrap();
        let fd = if alpha_channel {
            (ea_p[orbital] - ea_m[orbital]) / (2.0 * h)
        } else {
            (eb_p[orbital] - eb_m[orbital]) / (2.0 * h)
        };
        println!(
            "spin CPHF d(eps)/dx {} orbital {orbital}: analytic {analytic:.9e} vs FD {fd:.9e} \
             (diff {:.3e})",
            if alpha_channel { "alpha" } else { "beta" },
            (analytic - fd).abs()
        );
        assert!(
            (analytic - fd).abs() < 5.0e-7 * (1.0 + fd.abs()),
            "{} orbital {orbital}: analytic {analytic:.9e} vs FD {fd:.9e}",
            if alpha_channel { "alpha" } else { "beta" }
        );
    }
}

/// The two occupation scales are the SAME closed form at different fillings,
/// and the spatial one is exactly twice the channel one at the same physical
/// filling.
///
/// This is the trap the spin Mermin CPHF has to avoid: a spin channel holds
/// `f in [0, 1]`, so handing channel occupations to the spatial derivative
/// (written for `f in [0, 2]`) would double every occupation response - a
/// factor of two that no aggregate residual would identify.
#[test]
fn the_occupation_derivative_scales_pin_their_own_conventions() {
    let kt = 0.001_581_1_f64;

    // Spatial reproduces the historical closed form bit for bit, so routing it
    // through `OccupationScale` cannot have moved the closed-shell path.
    for &f in &[0.0, 0.25, 1.0, 1.5, 2.0] {
        let expected = -f * (2.0 - f) / (2.0 * kt);
        assert_eq!(
            OccupationScale::Spatial
                .occupation_derivative(f, kt)
                .to_bits(),
            expected.to_bits(),
            "spatial derivative at f={f} must be bit-identical to -f(2-f)/(2kT)"
        );
        assert_eq!(
            fermi_dirac_occupation_derivative(f, kt).to_bits(),
            expected.to_bits(),
            "the free function must stay an alias of the spatial scale"
        );
    }
    for &f in &[0.0, 0.125, 0.5, 0.75, 1.0] {
        let expected = -f * (1.0 - f) / kt;
        assert_eq!(
            OccupationScale::Channel
                .occupation_derivative(f, kt)
                .to_bits(),
            expected.to_bits(),
            "channel derivative at f={f} must be -f(1-f)/kT"
        );
    }

    // Same physical filling, factor of two.
    for &g in &[0.1, 0.3, 0.5, 0.9] {
        let spatial = OccupationScale::Spatial.occupation_derivative(2.0 * g, kt);
        let channel = OccupationScale::Channel.occupation_derivative(g, kt);
        assert!(
            (spatial - 2.0 * channel).abs() <= 1.0e-12 * channel.abs().max(1.0),
            "at filling {g} the spatial derivative {spatial:.9e} must be twice \
             the channel derivative {channel:.9e}"
        );
    }

    // Sign and endpoints: no occupation response for empty or full levels.
    for scale in [OccupationScale::Spatial, OccupationScale::Channel] {
        let full = scale.full_occupation();
        assert_eq!(scale.occupation_derivative(0.0, kt), 0.0);
        assert_eq!(scale.occupation_derivative(full, kt), 0.0);
        assert!(scale.occupation_derivative(0.5 * full, kt) < 0.0);
    }
}

/// Each scale really IS `df/deps` of ITS OWN Fermi distribution - checked
/// against a central finite difference of the distribution itself, not against
/// an algebraic rearrangement of the same expression.
#[test]
fn each_occupation_derivative_matches_the_finite_difference_of_its_fermi_function() {
    let kt = 0.001_581_1_f64;
    let h = 1.0e-6_f64;
    for scale in [OccupationScale::Spatial, OccupationScale::Channel] {
        let full = scale.full_occupation();
        let fermi = |eps: f64| full / (1.0 + ((eps - 0.0) / kt).exp());
        // Sample on both sides of the Fermi level, including near half filling
        // where the derivative is largest.
        for &eps in &[-3.0e-3, -1.0e-3, 0.0, 1.0e-3, 3.0e-3] {
            let fd = (fermi(eps + h) - fermi(eps - h)) / (2.0 * h);
            let analytic = scale.occupation_derivative(fermi(eps), kt);
            assert!(
                (analytic - fd).abs() <= 1.0e-6 * fd.abs().max(1.0),
                "{scale:?} at eps={eps}: analytic {analytic:.9e} vs FD {fd:.9e}"
            );
        }
    }
}

/// A hydroxyl radical: the degenerate beta pi levels smear at 300 K, so this is
/// a genuinely FRACTIONAL open-shell reference rather than a gapped one that
/// merely has an odd electron count.
fn hydroxyl_radical() -> crate::system::PeriodicSystem {
    let b = 1.8897259886_f64;
    crate::system::PeriodicSystem::new(
        vec![
            Atom {
                z: 8,
                position: crate::math::Vec3::new(0.0, 0.0, 0.0),
            },
            Atom {
                z: 1,
                position: crate::math::Vec3::new(0.9697 * b, 0.0, 0.0),
            },
        ],
        None,
    )
}

/// EACH spin channel conserves its OWN electron count through the Mermin spin
/// CPHF - which is the observable signature of the two channels carrying
/// SEPARATE chemical-potential shifts.
///
/// `occupations::spin_resolved_occupations` fills alpha and beta from two
/// independent `finite_temperature_spin_channel` calls with two Fermi levels,
/// so `N_alpha` and `N_beta` are each fixed and each channel's occupation
/// response must satisfy `sum_p f_p^x = 0` on its own. In shell space that
/// reads: the total population response of each channel vanishes, hence BOTH
/// the charge feed `dq = -(da + db)` and the magnetisation feed `dm = da - db`
/// sum to zero over shells.
///
/// `sum_s dm[s] = 0` is the discriminating half. A shared `mu^x` - the other
/// plausible convention, and the one a closed-shell reading of the formula
/// would produce - still conserves the TOTAL electron count, so `sum_s dq[s]`
/// would vanish either way; only the per-channel counts, and therefore the
/// magnetisation, tell the two conventions apart.
///
/// WHAT THIS TEST CANNOT SEE: the occupation SCALE. Using the spatial
/// derivative `-f(2-f)/(2kT)` on channel occupations doubles every `f'_p`, but
/// `mu^x = sum f' eps^x / sum f'` is a ratio and does not move, so `f^x_p`
/// doubles uniformly and still sums to zero. Conservation is blind to that
/// factor of two by construction. The magnitude is pinned instead by the
/// Hessian-vs-gradient-FD acceptance in `hessian::spin_response`, and the
/// formula itself by
/// [`the_occupation_derivative_scales_pin_their_own_conventions`].
#[test]
fn the_mermin_spin_cphf_conserves_each_channel_electron_count_separately() {
    let params = crate::params::Gfn2Parameters::from_file(param_path()).unwrap();
    let model = Gfn2PbcModel::new(params);
    let system = hydroxyl_radical();
    let electronic_options = open_shell_scc_options(0.0, 1);
    let electronic = run_electronic_core(&system, &model, electronic_options.clone()).unwrap();

    // The test is worthless unless the reference really is smeared: on integer
    // occupations this would silently exercise the amplitude solver instead.
    assert!(
        super::spin_occupations_are_fractional(
            &electronic.alpha_occupations,
            &electronic.beta_occupations,
        ),
        "OH must have fractional channel occupations for this test to reach the \
         Mermin path; got alpha {:?} beta {:?}",
        electronic.alpha_occupations,
        electronic.beta_occupations
    );

    let reference = spin_reference(&system, &model, &electronic);
    let ao_scalar_derivs =
        crate::hessian::cphf_ao_scalar_potential_derivatives(&system, &model, &electronic, false)
            .unwrap();
    let hessian_options = crate::hessian::HessianOptions {
        electronic_options: Some(electronic_options.clone()),
        ..crate::hessian::HessianOptions::default()
    };
    let cn_h0_gradients =
        crate::hessian::cphf_cn_h0_cartesian_derivatives(&system, &model, &hessian_options)
            .unwrap();
    let result = super::spin_gamma::solve_spin_gamma_cartesian_cphf(
        &system,
        &model.params,
        &electronic.basis,
        &reference.shell_scc_kernel,
        &reference.w_kernel,
        crate::cphf::SpinChannelRef {
            mos: &reference.eig_a.vectors,
            orbital_energies: &reference.eig_a.values,
            occupations: &reference.occ_a,
        },
        crate::cphf::SpinChannelRef {
            mos: &reference.eig_b.vectors,
            orbital_energies: &reference.eig_b.values,
            occupations: &reference.occ_b,
        },
        &reference.potentials,
        &electronic.integrals.overlap,
        &electronic.coordination_numbers,
        AoDerivativeOptions {
            cutoff: model.cutoffs.integral,
            screening_threshold: 0.0,
        },
        CphfOptions {
            tol: 1.0e-12,
            max_iter: 400,
        },
        CphfDerivativePotential {
            ao_scalar_potential: Some(&reference.ao_scalar),
            ao_scalar_potential_derivatives: Some(&ao_scalar_derivs),
            cn_h0_derivatives: Some(&cn_h0_gradients),
            ..CphfDerivativePotential::default()
        },
        Some(electronic_options.electronic_temperature),
    )
    .unwrap();
    assert!(result.converged, "Mermin spin CPHF diverged");
    // The Mermin route has no amplitude space; nothing may pretend otherwise.
    assert!(result.labels.is_empty() && result.solutions.is_empty());

    let mut worst_charge = 0.0_f64;
    let mut worst_spin = 0.0_f64;
    for coord in 0..3 * system.atoms.len() {
        let dq: f64 = result.charge_responses[coord].iter().sum();
        let dm: f64 = result.spin_responses[coord].iter().sum();
        worst_charge = worst_charge.max(dq.abs());
        worst_spin = worst_spin.max(dm.abs());
    }
    println!(
        "Mermin spin CPHF conservation: max |sum dq| = {worst_charge:.3e}, \
         max |sum dm| = {worst_spin:.3e}"
    );
    assert!(
        worst_charge < 1.0e-9,
        "total electron count must be conserved: {worst_charge:.3e}"
    );
    assert!(
        worst_spin < 1.0e-9,
        "EACH channel must conserve its own electron count (separate chemical \
         potentials): max |sum dm| = {worst_spin:.3e}"
    );
}

/// SOLVER or ASSEMBLY? The two-channel Bloch CPHF's shell-CHARGE response
/// against a central finite difference of the converged shell charges.
///
/// The open-shell k-point Hessian sits at `1.2e-3` against its gradient FD
/// while the CLOSED-shell control on the same cell reaches `7.0e-9`, so the
/// gap is spin-specific. Two candidates: the solver's response is wrong, or
/// the assembly that consumes it is. Nothing had ever tested the first — this
/// solver was built for the k-point TD gradient and is validated against band
/// GAPS, which depend on the amplitudes but not on the density response the
/// Hessian contracts.
///
/// Shell charges are the right probe: they are gauge invariant (unlike the
/// eigenvectors, whose phases are arbitrary at each displaced geometry), they
/// are exactly what `charge_responses` reports, and they are what
/// `bloch_cphf_response_hessian` is handed. If they match the finite
/// difference the solver is exonerated and the fault is downstream; if they do
/// not, the fault is here and the Hessian was only ever reporting it.
#[test]
fn spin_bloch_charge_response_matches_the_scf_finite_difference() {
    let params = crate::params::Gfn2Parameters::from_file(param_path()).unwrap();
    let model = Gfn2PbcModel::new(params);
    let electronic_options = spin_kpoint_options(false);
    let ao_options = AoDerivativeOptions {
        cutoff: model.cutoffs.integral,
        screening_threshold: 0.0,
    };
    let cphf_options = CphfOptions {
        tol: 1.0e-12,
        max_iter: 400,
    };
    let r0 = 1.45_f64;
    let converged = |r: f64| {
        let system = h3_spin_chain(r);
        let electronic =
            run_electronic_core(&system, &model, electronic_options.clone()).unwrap();
        (system, electronic)
    };
    let (system, electronic) = converged(r0);
    assert_ne!(
        electronic.unpaired_electrons, 0,
        "premise: the reference must be open shell"
    );
    let bands =
        reconstruct_kpoint_gradient_bands(&system, &model, &electronic, &electronic_options)
            .unwrap();
    assert!(
        bands.beta.is_some(),
        "premise: the bands must carry both channels"
    );

    let mut kernel = response_shell_scc_kernel_matrix(&system, &model, &electronic.basis).unwrap();
    crate::hessian::add_third_order_response_kernel(&mut kernel, &model, &electronic).unwrap();
    let spin_kernel =
        crate::cphf::spin_shell_kernel(&electronic.basis, &h_spin_parameters()).unwrap();
    let spin_state = crate::spin::spin_polarization_state(
        &electronic.basis,
        &h_spin_parameters(),
        &electronic.spin_shell_magnetizations,
    )
    .unwrap();
    let zero_atom_shift = vec![0.0; system.atoms.len()];
    let ao_scalar = native_ao_scalar_potentials(
        &system,
        &model,
        &electronic.basis,
        &electronic.shell_charges,
        Some(&electronic.shell_scc_potential),
        &zero_atom_shift,
        model.cutoffs.scc_short_range,
    )
    .unwrap();
    let ao_scalar_derivs =
        crate::hessian::cphf_ao_scalar_potential_derivatives(&system, &model, &electronic, false)
            .unwrap();
    let derivative_potential = CphfDerivativePotential {
        ao_scalar_potential: Some(&ao_scalar),
        ao_scalar_potential_derivatives: Some(&ao_scalar_derivs),
        ..CphfDerivativePotential::default()
    };
    let result = crate::cphf::solve_spin_bloch_cartesian_cphf(
        &system,
        &model.params,
        &electronic.basis,
        &kernel,
        &spin_kernel,
        bands,
        &spin_state.shell_potentials,
        &electronic.coordination_numbers,
        ao_options,
        cphf_options,
        derivative_potential,
    )
    .unwrap();
    assert!(result.converged, "the spin Bloch CPHF did not converge");

    // Atom 1 moves along x, so coordinate 3 is the one the chain's `r`
    // parameter drives.
    let coord = 3usize;
    let step = 2.0e-4_f64;
    let charges_at = |r: f64| -> Vec<f64> { converged(r).1.shell_charges };
    let plus = charges_at(r0 + step);
    let minus = charges_at(r0 - step);
    let nshell = electronic.basis.shells.len();
    let mut worst = 0.0_f64;
    let mut worst_shell = 0usize;
    let mut scale = 0.0_f64;
    for s in 0..nshell {
        let fd = (plus[s] - minus[s]) / (2.0 * step);
        let analytic = result.charge_responses[coord][s];
        scale = scale.max(fd.abs());
        let d = (analytic - fd).abs();
        if d > worst {
            worst = d;
            worst_shell = s;
        }
    }
    println!(
        "spin Bloch dq/dR vs SCF FD: max |analytic - FD| = {worst:.3e} at shell {worst_shell} \
         (|dq/dR| scale {scale:.3e})"
    );

    // The NET charge response, summed over shells, for EVERY coordinate.
    //
    // The cell is neutral and stays neutral under any displacement, so
    // `sum_s q_s` is a constant of the geometry and its derivative is exactly
    // zero. A non-zero value here is a spurious scalar degree of freedom in the
    // response - and one that would land in the Hessian as a RANK-ONE term,
    // because `bloch_cphf_response_hessian` feeds these charges through a
    // neutralising background whose energy is quadratic in the net charge.
    // That is the exact shape of the open-shell k-point Hessian's residual
    // (`hessian::tests::open_shell_kpoint_hessian_response_scale_scan`), so
    // this is the first place to look.
    let ndim = 3 * system.atoms.len();
    let mut worst_net = 0.0_f64;
    let mut nets = Vec::with_capacity(ndim);
    for c in 0..ndim {
        let net: f64 = result.charge_responses[c].iter().sum();
        worst_net = worst_net.max(net.abs());
        nets.push(net);
    }
    println!("spin Bloch net charge response per coordinate: {nets:?}");
    println!("spin Bloch max |sum_s dq_s| = {worst_net:.3e}");
    assert!(
        worst_net < 1.0e-8,
        "the response must conserve the cell's charge: max |sum_s dq_s| = {worst_net:.3e} - a \
         spurious net-charge response feeds the neutralising background and lands in the Hessian \
         as a rank-one term"
    );
    assert!(
        scale > 1.0e-3,
        "the charge response is too small for this comparison to prove anything: {scale:.3e}"
    );
    assert!(
        worst < 1.0e-6,
        "the two-channel Bloch CPHF's charge response disagrees with the SCF finite difference \
         by {worst:.3e} (scale {scale:.3e}) - the fault is in the SOLVER, not in the Hessian \
         assembly that consumes it"
    );
}

/// The spin Bloch solver's `ao_responses` against the CLOSED-shell solver's,
/// on a closed-shell reference split into two identical half-occupied channels.
///
/// This is the reduction pin for the piece the charge-response test cannot
/// reach. `spin_bloch_charge_response_matches_the_scf_finite_difference`
/// exonerates the DENSITY half (shell charges are built from it and match the
/// SCF finite difference to ~7e-8 relative), which leaves the ENERGY-WEIGHTED
/// half — the `-Tr(W dS)` Pulay channel — as the only untested part of the
/// open-shell k-point Hessian's inputs, and the open-shell Hessian is `1.2e-3`
/// out while the closed-shell control on the same cell reaches `7.0e-9`.
///
/// Splitting a closed-shell reference into two identical channels with `W = 0`
/// and zero reference spin potentials must reproduce the closed-shell answer
/// exactly, so any disagreement here is in the two-channel assembly and
/// nowhere else. Both halves are compared: a density-half discrepancy would
/// mean the charge-response test was measuring something narrower than it
/// looks.
#[test]
fn spin_bloch_ao_responses_reduce_to_the_closed_shell_solver() {
    let params = crate::params::Gfn2Parameters::from_file(param_path()).unwrap();
    let model = Gfn2PbcModel::new(params);
    let system = h2_chain_in_cell(1.45, 5.0);
    let mut electronic_options = ElectronicOptions::default();
    electronic_options.kpoint_grid = Some([2, 1, 1]);
    electronic_options.enable_d4 = false;
    electronic_options.enable_d4_atm = false;
    electronic_options.enable_aes_scf = false;
    electronic_options.enable_cn_hamiltonian = false;
    electronic_options.charge_tolerance = 1.0e-11;
    electronic_options.final_polish_iterations = 4;
    electronic_options.max_scf = 200;
    let electronic = run_electronic_core(&system, &model, electronic_options.clone()).unwrap();
    let basis = &electronic.basis;
    let nshell = basis.shells.len();

    let mut kernel = response_shell_scc_kernel_matrix(&system, &model, basis).unwrap();
    crate::hessian::add_third_order_response_kernel(&mut kernel, &model, &electronic).unwrap();
    let zero_atom_shift = vec![0.0; system.atoms.len()];
    let ao_scalar = native_ao_scalar_potentials(
        &system,
        &model,
        basis,
        &electronic.shell_charges,
        Some(&electronic.shell_scc_potential),
        &zero_atom_shift,
        model.cutoffs.scc_short_range,
    )
    .unwrap();
    let ao_scalar_derivs =
        crate::hessian::cphf_ao_scalar_potential_derivatives(&system, &model, &electronic, false)
            .unwrap();
    let derivative_potential = CphfDerivativePotential {
        ao_scalar_potential: Some(&ao_scalar),
        ao_scalar_potential_derivatives: Some(&ao_scalar_derivs),
        ..CphfDerivativePotential::default()
    };
    let ao_options = AoDerivativeOptions {
        cutoff: model.cutoffs.integral,
        screening_threshold: 0.0,
    };
    let cphf_options = CphfOptions {
        tol: 1.0e-12,
        max_iter: 400,
    };
    let bands =
        reconstruct_kpoint_gradient_bands(&system, &model, &electronic, &electronic_options)
            .unwrap();
    assert!(
        bands.beta.is_none(),
        "premise: this reference is closed shell"
    );

    let closed = crate::cphf::solve_bloch_cartesian_cphf_hessian_response(
        &system,
        &model.params,
        basis,
        &kernel,
        bands.clone(),
        &electronic.coordination_numbers,
        ao_options,
        cphf_options,
        derivative_potential,
    )
    .unwrap();
    assert!(closed.converged);

    // The same reference, split into two identical half-occupied channels.
    let mut alpha_points = bands.closed_or_common.clone();
    for point in &mut alpha_points {
        for band in &mut point.bands {
            band.occupation *= 0.5;
        }
    }
    let beta_points = alpha_points.clone();
    let spin_bands = crate::electronic::KPointGradientBands {
        closed_or_common: alpha_points,
        beta: Some(beta_points),
    };
    let spin = crate::cphf::solve_spin_bloch_cartesian_cphf(
        &system,
        &model.params,
        basis,
        &kernel,
        &Matrix::zeros(nshell, nshell),
        spin_bands,
        &vec![0.0_f64; nshell],
        &electronic.coordination_numbers,
        ao_options,
        cphf_options,
        derivative_potential,
    )
    .unwrap();
    assert!(spin.converged);

    let ndim = 3 * system.atoms.len();
    assert_eq!(spin.ao_responses.len(), ndim);
    let mut worst_density = 0.0_f64;
    let mut worst_weighted = 0.0_f64;
    let mut density_scale = 0.0_f64;
    let mut weighted_scale = 0.0_f64;
    for coord in 0..ndim {
        let a = &closed.ao_responses[coord];
        let b = &spin.ao_responses[coord];
        assert_eq!(a.points.len(), b.points.len());
        for (pa, pb) in a.points.iter().zip(b.points.iter()) {
            for (x, y) in [
                (&pa.density_re, &pb.density_re),
                (&pa.density_im, &pb.density_im),
            ] {
                density_scale = density_scale
                    .max(x.as_slice().iter().fold(0.0_f64, |m, v| m.max(v.abs())));
                worst_density = worst_density.max(x.max_abs_diff(y));
            }
            // The SPIN density response must be identically zero when the two
            // channels are identical - it is `dP_alpha - dP_beta`.
            for m in [&pb.spin_density_re, &pb.spin_density_im] {
                let worst = m.as_slice().iter().fold(0.0_f64, |acc, v| acc.max(v.abs()));
                assert!(
                    worst < 1.0e-14,
                    "the spin density response must vanish for identical channels: {worst:.3e}"
                );
            }
            for (x, y) in [
                (&pa.energy_weighted_re, &pb.energy_weighted_re),
                (&pa.energy_weighted_im, &pb.energy_weighted_im),
            ] {
                weighted_scale = weighted_scale
                    .max(x.as_slice().iter().fold(0.0_f64, |m, v| m.max(v.abs())));
                worst_weighted = worst_weighted.max(x.max_abs_diff(y));
            }
        }
    }
    println!(
        "spin Bloch ao_responses vs closed shell: density {worst_density:.3e} (scale \
         {density_scale:.3e}), energy-weighted {worst_weighted:.3e} (scale {weighted_scale:.3e})"
    );
    assert!(
        density_scale > 1.0e-3 && weighted_scale > 1.0e-3,
        "both halves must be large enough to test: {density_scale:.3e} / {weighted_scale:.3e}"
    );
    assert!(
        worst_density < 1.0e-9,
        "DENSITY half does not reduce: {worst_density:.3e}"
    );
    assert!(
        worst_weighted < 1.0e-9,
        "ENERGY-WEIGHTED half does not reduce: {worst_weighted:.3e} - this is the -Tr(W dS) \
         channel the open-shell k-point Hessian is missing"
    );
}
