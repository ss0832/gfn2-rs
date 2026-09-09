// SPDX-License-Identifier: GPL-3.0-or-later
//! Regression tests for the TD-GFN2 solvers and excited-state gradients.

use crate::model::Gfn2PbcModel;
use crate::system::PeriodicSystem;

use super::*;
use crate::lattice::Lattice;
use crate::math::Mat3;
use crate::params::Gfn2Parameters;
use crate::system::Atom;

fn param_path() -> String {
    if let Ok(path) = std::env::var("GFN2_XTB_PARAM") {
        return path;
    }
    format!("{}\\data\\param_gfn2-xtb.txt", env!("CARGO_MANIFEST_DIR"))
}

fn h2_periodic_system(r_bohr: f64) -> PeriodicSystem {
    h2_periodic_system_in_cell(r_bohr, 12.0)
}

/// H2 in a cubic cell of edge `a`. A LARGE cell isolates the molecule, which
/// makes the k = 0 and k = 1/2 band gaps DEGENERATE (no dispersion) 窶・an
/// avoided crossing of width ~1e-6 bohr that a 2e-4 finite-difference step
/// jumps straight across, so FD measures the diabatic slope while the
/// analytic gradient correctly gives the adiabatic one. Gradient acceptance
/// tests therefore use a SMALL cell, where genuine dispersion splits the
/// k-gaps and the lowest excited state is a clean adiabatic branch.
fn h2_periodic_system_in_cell(r_bohr: f64, a: f64) -> PeriodicSystem {
    let lattice = Lattice::new(
        Mat3::from_columns(
            Vec3::new(a, 0.0, 0.0),
            Vec3::new(0.0, a, 0.0),
            Vec3::new(0.0, 0.0, a),
        ),
        [true, true, true],
    )
    .unwrap();
    PeriodicSystem::new(
        vec![
            Atom {
                z: 1,
                position: Vec3::new(0.0, 0.0, 0.0),
            },
            Atom {
                z: 1,
                position: Vec3::new(r_bohr, 0.0, 0.0),
            },
        ],
        Some(lattice),
    )
}

fn kpoint_td_h2_options() -> TdGfn2GradientOptions {
    let mut options = TdGfn2GradientOptions::default();
    options.gradient.include_d4 = false;
    options.gradient.include_aes = false;
    options.gradient.compute_stress = false;
    options.gradient.electronic.enable_d4 = false;
    options.gradient.electronic.enable_d4_atm = false;
    options.gradient.electronic.enable_aes_scf = false;
    options.gradient.electronic.enable_cn_hamiltonian = false;
    options.gradient.electronic.kpoint_grid = Some([2, 1, 1]);
    options.gradient.electronic.max_scf = 80;
    options.gradient.electronic.charge_tolerance = 1.0e-8;
    options.gradient.electronic.final_polish_iterations = 2;
    options.tda.n_states = 1;
    options.cphf.tol = 1.0e-8;
    options.cphf.max_iter = 100;
    options
}

#[test]
fn dominant_excitations_sorts_by_amplitude() {
    let occ = [2.0, 0.0, 0.0];
    let amps = [0.2, -0.5];
    let got = dominant_excitations(&occ, &amps, 1).unwrap();
    assert_eq!(got, vec![(0, 2, -0.5)]);
}

#[test]
fn spin_adapted_td_gfn2_combines_alpha_beta_channels() {
    let alpha = TdaResultWithAmplitudes {
        result: TdaResult {
            states: vec![TdaState {
                excitation_energy: 1.0,
                oscillator_strength: 0.0,
                transition_dipole: Vec3::new(1.0, 0.0, 0.0),
                dominant_excitations: vec![(0, 1, 1.0)],
            }],
            n_iterations: 3,
            converged: true,
        },
        amplitudes: vec![vec![1.0]],
    };
    let beta = alpha.clone();
    let (singlets, triplets) =
        solve_spin_adapted_td_gfn2(&alpha, &beta, TdaOptions::default()).unwrap();
    assert_eq!(singlets.result.states.len(), 1);
    assert_eq!(triplets.result.states.len(), 1);
    assert!((singlets.amplitudes[0][0] - 2.0_f64.sqrt()).abs() < 1.0e-14);
    assert!(triplets.amplitudes[0][0].abs() < 1.0e-14);
    assert!((singlets.result.states[0].oscillator_strength - 4.0 / 3.0).abs() < 1.0e-14);
    assert_eq!(triplets.result.states[0].oscillator_strength, 0.0);
    assert!(triplets.result.states[0].transition_dipole.norm() < 1.0e-14);
}

#[test]
fn tda_spin_adaptation_parses_target_multiplicity() {
    assert_eq!(
        "multiplicity:4".parse::<TdaSpinAdaptation>().unwrap(),
        TdaSpinAdaptation::Multiplicity(4)
    );
    assert_eq!(
        "quartet".parse::<TdaSpinAdaptation>().unwrap(),
        TdaSpinAdaptation::Multiplicity(4)
    );
    assert_eq!(TdaSpinAdaptation::Multiplicity(2).label(), "multiplicity:2");
}

#[test]
fn closed_shell_triplet_sigma_uses_orbital_gaps_only() {
    let sigma = tda_triplet_sigma_vectors(&[-0.5, 0.25], &[2.0, 0.0], &[vec![2.0]]).unwrap();
    assert_eq!(sigma.len(), 1);
    assert!((sigma[0][0] - 1.5).abs() < 1.0e-14);
}

#[test]
fn tda_density_blocks_have_expected_signs() {
    let amps = [1.0, 2.0, 3.0, 4.0];
    let (hole, particle, transition) = tda_unrelaxed_density_blocks(&amps, 2, 2).unwrap();
    assert_eq!(transition, amps);
    assert_eq!(hole, vec![-5.0, -11.0, -11.0, -25.0]);
    assert_eq!(particle, vec![10.0, 14.0, 14.0, 20.0]);
}

#[test]
fn tda_unrelaxed_ao_density_is_symmetric() {
    let mos = Matrix::identity(2);
    let occupations = [2.0, 0.0];
    let density = tda_unrelaxed_ao_density(&mos, &occupations, &[0.5]).unwrap();
    assert!((density[(0, 0)] + 0.25).abs() < 1.0e-14);
    assert!((density[(1, 1)] - 0.25).abs() < 1.0e-14);
    assert!((density[(0, 1)] - 0.5).abs() < 1.0e-14);
    assert!((density[(1, 0)] - 0.5).abs() < 1.0e-14);
}

#[test]
fn tda_relaxed_density_adds_z_correction_and_weighted_density() {
    let mos = Matrix::identity(2);
    let occupations = [2.0, 0.0];
    let ground = Matrix::zeros(2, 2);
    let (density, weighted) = tda_relaxed_density_matrices(
        &mos,
        &[-1.0, 0.5],
        &occupations,
        &ground,
        &[0.5],
        &[0.25],
    )
    .unwrap();
    assert!((density[(0, 0)] + 0.25).abs() < 1.0e-14);
    assert!((density[(1, 1)] - 0.25).abs() < 1.0e-14);
    assert!((density[(0, 1)] - 0.25).abs() < 1.0e-14);
    assert!((density[(1, 0)] - 0.25).abs() < 1.0e-14);
    assert!((weighted[(0, 0)] - 0.25).abs() < 1.0e-14);
    assert!((weighted[(1, 1)] - 0.125).abs() < 1.0e-14);
    assert!((weighted[(0, 1)] + 0.375).abs() < 1.0e-14);
    assert!((weighted[(1, 0)] + 0.375).abs() < 1.0e-14);
}

fn water_system(positions: &[Vec3; 3]) -> PeriodicSystem {
    PeriodicSystem::new(
        vec![
            Atom {
                z: 8,
                position: positions[0],
            },
            Atom {
                z: 1,
                position: positions[1],
            },
            Atom {
                z: 1,
                position: positions[2],
            },
        ],
        None,
    )
}

fn water_positions() -> [Vec3; 3] {
    let b = 1.8897259886_f64;
    [
        Vec3::new(0.0, -0.0024138852 * b, 0.0),
        Vec3::new(0.7620624543 * b, 0.5872069426 * b, 0.02 * b),
        Vec3::new(-0.7620624543 * b, 0.5872069426 * b, 0.0),
    ]
}

/// Gamma molecular TD-GFN2 gradient acceptance with EVERY ground-state term
/// enabled, in particular AES: the analytic excited-state gradient must match
/// the central FD of the total (ground + omega) energy. Before v0.5.0 the
/// direct-CPHF derivative potential dropped the AES blocks entirely, which
/// made d(omega)/dR inconsistent with the AES-containing ground state.
#[test]
fn gamma_td_gradient_matches_energy_fd_with_aes() {
    let params = Gfn2Parameters::from_file(param_path()).unwrap();
    let model = Gfn2PbcModel::new(params);
    let mut options = TdGfn2GradientOptions::default();
    options.gradient.electronic.charge_tolerance = 1.0e-12;
    options.gradient.electronic.final_polish_iterations = 40;
    options.gradient.compute_stress = false;
    options.tda.n_states = 1;
    options.cphf.tol = 1.0e-10;
    options.cphf.max_iter = 200;
    assert!(
        options.gradient.electronic.enable_aes_scf && options.gradient.include_aes,
        "test premise: AES must be on by default"
    );
    let base = water_positions();
    let center =
        td_gfn2_excited_state_gradient(&water_system(&base), &model, options.clone()).unwrap();
    let step = 1.0e-4;
    // Spot-check one coordinate per atom (full 3N would triple the runtime
    // without adding physics; the coordinates cover O and both hydrogens).
    let probes: [(usize, usize); 3] = [(0, 0), (1, 1), (2, 2)];
    for &(atom, axis) in &probes {
        let mut plus = base;
        let mut minus = base;
        match axis {
            0 => {
                plus[atom].x += step;
                minus[atom].x -= step;
            }
            1 => {
                plus[atom].y += step;
                minus[atom].y -= step;
            }
            _ => {
                plus[atom].z += step;
                minus[atom].z -= step;
            }
        }
        let ep = td_gfn2_excited_state_gradient(&water_system(&plus), &model, options.clone())
            .unwrap()
            .total_energy;
        let em = td_gfn2_excited_state_gradient(&water_system(&minus), &model, options.clone())
            .unwrap()
            .total_energy;
        let fd = (ep - em) / (2.0 * step);
        let ana = match axis {
            0 => center.gradient[atom].x,
            1 => center.gradient[atom].y,
            _ => center.gradient[atom].z,
        };
        assert!(
            (ana - fd).abs() < 1.0e-6,
            "atom {atom} axis {axis}: analytic {ana:.9e} vs FD {fd:.9e} \
             (diff {:.3e})",
            (ana - fd).abs()
        );
    }
}

/// Open-shell (spin-polarized) TD gradient acceptance: water cation with
/// SYNTHETIC spin constants (any consistent values validate the functional's
/// derivative). D4/CN on; AES toggled by the two wrapper tests below. The
/// direct spin-CPHF assembly must match omega finite differences at
/// FD-truncation accuracy (the historical Z-vector assembly was 3.6e-2 off).
fn open_shell_td_gradient_acceptance(enable_aes: bool) {
    use crate::spin::{SpinPolarizationParameters, SpinPolarizationOptions};
    use crate::params::AngularMomentum;

    let params = Gfn2Parameters::from_file(param_path()).unwrap();
    let model = Gfn2PbcModel::new(params);
    let mut spin = SpinPolarizationParameters::default();
    // Synthetic W constants (Hartree), xtb-like magnitudes.
    spin.set_pair(1, AngularMomentum::S, AngularMomentum::S, -0.072).unwrap();
    spin.set_pair(8, AngularMomentum::S, AngularMomentum::S, -0.031).unwrap();
    spin.set_pair(8, AngularMomentum::S, AngularMomentum::P, -0.025).unwrap();
    spin.set_pair(8, AngularMomentum::P, AngularMomentum::P, -0.028).unwrap();

    // Water CATION (uhf = 1): every level is orbitally nondegenerate, so the
    // 300 K occupations are integer to well below 1e-8 (an OH radical's
    // half-filled degenerate pi pair would smear 0.5/0.5 and be rejected).
    let b = 1.8897259886_f64;
    let h2o_plus = |shift: f64| -> PeriodicSystem {
        PeriodicSystem::new(
            vec![
                Atom {
                    z: 8,
                    position: Vec3::new(0.0, -0.0024138852 * b, 0.0),
                },
                Atom {
                    z: 1,
                    position: Vec3::new(0.7620624543 * b + shift, 0.5872069426 * b, 0.02 * b),
                },
                Atom {
                    z: 1,
                    position: Vec3::new(-0.7620624543 * b, 0.5872069426 * b, 0.0),
                },
            ],
            None,
        )
    };
    let mut options = TdGfn2GradientOptions::default();
    options.gradient.compute_stress = false;
    options.gradient.include_aes = enable_aes;
    options.gradient.electronic.enable_aes_scf = enable_aes;
    options.gradient.electronic.charge = 1.0;
    options.gradient.electronic.unpaired_electrons = Some(1);
    options.gradient.electronic.spin_polarization = SpinPolarizationOptions {
        enabled: true,
        parameters: spin,
    };
    options.gradient.electronic.charge_tolerance = 1.0e-11;
    options.gradient.electronic.final_polish_iterations = 8;
    options.tda.n_states = 1;
    options.tda.spin_adaptation = TdaSpinAdaptation::SpinConserving;
    options.cphf.tol = 1.0e-10;
    options.cphf.max_iter = 200;
    let step = 1.0e-4;
    let center = td_gfn2_excited_state_gradient(&h2o_plus(0.0), &model, options.clone()).unwrap();
    let plus =
        td_gfn2_excited_state_gradient(&h2o_plus(step), &model, options.clone()).unwrap();
    let minus = td_gfn2_excited_state_gradient(&h2o_plus(-step), &model, options).unwrap();
    let fd = (plus.total_energy - minus.total_energy) / (2.0 * step);
    let analytic = center.gradient[1].x;
    let omega_fd = (plus.excitation_energy - minus.excitation_energy) / (2.0 * step);
    let omega_analytic = center.excitation_gradient[1].x;
    let ground_fd =
        (plus.ground_state.total_energy - minus.ground_state.total_energy) / (2.0 * step);
    let ground_analytic = center.ground_state.gradient[1].x;
    println!(
        "open-shell TD OH gradient: analytic {analytic:.8e} vs FD {fd:.8e} (diff {:.3e})",
        (analytic - fd).abs()
    );
    println!(
        "open-shell TD OH omega:    analytic {omega_analytic:.8e} vs FD {omega_fd:.8e} \
         (diff {:.3e})",
        (omega_analytic - omega_fd).abs()
    );
    println!(
        "open-shell TD OH ground:   analytic {ground_analytic:.8e} vs FD {ground_fd:.8e} \
         (diff {:.3e})",
        (ground_analytic - ground_fd).abs()
    );
    assert!(
        (analytic - fd).abs() < 1.0e-6,
        "open-shell TD gradient: analytic {analytic:.8e} vs FD {fd:.8e}"
    );
    assert!(
        (omega_analytic - omega_fd).abs() < 1.0e-6,
        "open-shell TD omega gradient: analytic {omega_analytic:.8e} vs FD {omega_fd:.8e}"
    );
}

#[test]
fn open_shell_td_gradient_matches_fd() {
    open_shell_td_gradient_acceptance(false);
}

#[test]
fn open_shell_td_gradient_matches_fd_with_aes() {
    open_shell_td_gradient_acceptance(true);
}

/// Triplet channel (`coupling_scale = 0`): omega is the PURE band-gap
/// functional, so the direct k-point gap gradient must match omega finite
/// differences at FD-truncation accuracy - INCLUDING the AES response (this
/// runs with every ground-state term enabled).
#[test]
fn kpoint_td_triplet_gap_gradient_is_exact_with_aes() {
    let params = Gfn2Parameters::from_file(param_path()).unwrap();
    let model = Gfn2PbcModel::new(params);
    let step = 2.0e-4;
    let r0 = 1.45;
    let mut options = TdGfn2GradientOptions::default();
    options.gradient.compute_stress = false;
    options.gradient.electronic.kpoint_grid = Some([2, 1, 1]);
    options.gradient.electronic.max_scf = 120;
    options.gradient.electronic.charge_tolerance = 1.0e-11;
    options.gradient.electronic.final_polish_iterations = 4;
    options.tda.n_states = 1;
    options.tda.spin_adaptation = "triplet".parse().unwrap();
    options.cphf.tol = 1.0e-10;
    options.cphf.max_iter = 200;
    assert!(
        options.gradient.electronic.enable_aes_scf && options.gradient.include_aes,
        "premise: AES on by default"
    );
    let center =
        td_gfn2_excited_state_gradient(&h2_periodic_system(r0), &model, options.clone()).unwrap();
    let plus =
        td_gfn2_excited_state_gradient(&h2_periodic_system(r0 + step), &model, options.clone())
            .unwrap();
    let minus =
        td_gfn2_excited_state_gradient(&h2_periodic_system(r0 - step), &model, options).unwrap();
    let fd = (plus.total_energy - minus.total_energy) / (2.0 * step);
    let analytic = center.gradient[1].x;
    println!(
        "kpoint TD H2 triplet+AES: analytic {analytic:.8e} vs FD {fd:.8e} (diff {:.3e})",
        (analytic - fd).abs()
    );
    assert!(
        (analytic - fd).abs() < 1.0e-6,
        "triplet k-point gap gradient: analytic {analytic:.8e} vs FD {fd:.8e}"
    );
}


#[test]
fn kpoint_td_gfn2_gradient_matches_finite_difference_for_h2() {
    let params = Gfn2Parameters::from_file(param_path()).unwrap();
    let model = Gfn2PbcModel::new(params);
    let step = 2.0e-4;
    let r0 = 1.45;
    // 5-bohr cell: strong dispersion splits the k = 0 / k = 1/2 gaps well
    // past the inter-label coupling, so the lowest singlet is a clean
    // adiabatic branch and FD is well-posed (see
    // `h2_periodic_system_in_cell`).
    let cell = 5.0;
    let options = kpoint_td_h2_options();
    let center = td_gfn2_excited_state_gradient(
        &h2_periodic_system_in_cell(r0, cell),
        &model,
        options.clone(),
    )
    .unwrap();
    let plus = td_gfn2_excited_state_gradient(
        &h2_periodic_system_in_cell(r0 + step, cell),
        &model,
        options.clone(),
    )
    .unwrap();
    let minus = td_gfn2_excited_state_gradient(
        &h2_periodic_system_in_cell(r0 - step, cell),
        &model,
        options,
    )
    .unwrap();
    let finite = (plus.total_energy - minus.total_energy) / (2.0 * step);
    let analytic = center.gradient[1].x;
    println!(
        "kpoint TD H2 gradient: analytic {analytic:.8e} vs FD {finite:.8e} \
         (diff {:.3e})",
        (analytic - finite).abs()
    );
    println!(
        "kpoint TD H2 singlet omega {:.9e}, amplitudes {:?}",
        center.excitation_energy,
        center.td_result.amplitudes[0]
    );
    // Decompose: the ground gradient is validated elsewhere, so compare the
    // omega parts directly too.
    let omega_fd = (plus.excitation_energy - minus.excitation_energy) / (2.0 * step);
    let omega_analytic = center.excitation_gradient[1].x;
    let ground_fd =
        (plus.ground_state.total_energy - minus.ground_state.total_energy) / (2.0 * step);
    let ground_analytic = center.ground_state.gradient[1].x;
    println!(
        "kpoint TD H2 omega:    analytic {omega_analytic:.8e} vs FD {omega_fd:.8e} \
         (diff {:.3e})",
        (omega_analytic - omega_fd).abs()
    );
    println!(
        "kpoint TD H2 ground:   analytic {ground_analytic:.8e} vs FD {ground_fd:.8e} \
         (diff {:.3e})",
        (ground_analytic - ground_fd).abs()
    );
    // Historical record: the v0.4.x Z-vector assembly was off by 7.5e-2 here;
    // the direct gap gradient (Bloch CPHF) + the transition-charge coupling
    // response + gating the CN-H0 chain on enable_cn_hamiltonian brought it
    // to FD-truncation accuracy.
    assert!(
        (analytic - finite).abs() < 1.0e-6,
        "analytic={analytic:.8e} finite={finite:.8e} diff={:.3e}",
        (analytic - finite).abs()
    );
}
