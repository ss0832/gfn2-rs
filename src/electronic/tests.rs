// SPDX-License-Identifier: GPL-3.0-or-later
//! Regression tests for the electronic-structure SCC drivers.

use crate::basis::BasisOptions;
use crate::math::Vec3;

use super::bloch::{canonicalize_kpoint_band_phase, scf_kpoint_list};
use super::scc_common::{fourth_order_shell_gamma, shell_hardness, third_order_shell_gamma};
use super::*;

#[test]
fn kpoint_band_phase_pivots_largest_coefficient_to_positive_real() {
    let inv = 1.0 / 2.0_f64.sqrt();
    let mut re = vec![0.0, -0.2 * inv, 0.8 * inv];
    let mut im = vec![0.0, -0.2 * inv, 0.8 * inv];

    canonicalize_kpoint_band_phase(&mut re, &mut im);

    assert!(im[2].abs() < 1.0e-14);
    assert!((re[2] - 0.8).abs() < 1.0e-14);
    assert!(re[2] > 0.0);
}

fn h2_periodic_cube(r_bohr: f64) -> PeriodicSystem {
    use crate::math::Mat3;
    let lattice = crate::lattice::Lattice::new(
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
            crate::system::Atom {
                z: 1,
                position: Vec3::new(0.0, 0.0, 0.0),
            },
            crate::system::Atom {
                z: 1,
                position: Vec3::new(r_bohr, 0.0, 0.0),
            },
        ],
        Some(lattice),
    )
}

#[test]
fn kpoint_time_reversal_folding_matches_full_mesh() {
    // [3,1,1] unshifted folds -1/6 with +1/6: 3 points -> 2, weights 1/3 + 2/3.
    // The SCC ground state is real, so the folded mesh must reproduce the
    // full-mesh energy and charges to numerical precision.
    let params = crate::params::Gfn2Parameters::bundled_gfn2().unwrap();
    let model = Gfn2PbcModel::new(params);
    let system = h2_periodic_cube(1.4);
    let mut full = ElectronicOptions {
        kpoint_grid: Some([3, 1, 1]),
        charge_tolerance: 1.0e-10,
        ..Default::default()
    };
    full.final_polish_iterations = 4;
    let mut folded = full.clone();
    folded.kpoint_time_reversal = true;

    let list_full = scf_kpoint_list([3, 1, 1], &full).unwrap();
    let list_folded = scf_kpoint_list([3, 1, 1], &folded).unwrap();
    assert_eq!(list_full.len(), 3);
    assert_eq!(list_folded.len(), 2);
    let weight_sum: f64 = list_folded.iter().map(|k| k.weight).sum();
    assert!((weight_sum - 1.0).abs() < 1.0e-12);

    let r_full = run_electronic_core(&system, &model, full).unwrap();
    let r_folded = run_electronic_core(&system, &model, folded).unwrap();
    assert!(
        (r_full.total_energy - r_folded.total_energy).abs() < 1.0e-9,
        "TRS-folded energy {} != full-mesh energy {}",
        r_folded.total_energy,
        r_full.total_energy
    );
    for (a, b) in r_full
        .atomic_charges
        .iter()
        .zip(r_folded.atomic_charges.iter())
    {
        assert!(
            (a - b).abs() < 1.0e-8,
            "TRS-folded charge {b} != full-mesh charge {a}"
        );
    }
}

#[test]
fn kpoint_fock_accelerator_matches_legacy_fixed_point() {
    // The Bloch Fock-space ADIIS->CDIIS must reach the same fixed point as
    // the legacy charge-space path, in no more iterations.
    let params = crate::params::Gfn2Parameters::bundled_gfn2().unwrap();
    let model = Gfn2PbcModel::new(params);
    let system = h2_periodic_cube(1.4);
    let mut legacy = ElectronicOptions {
        kpoint_grid: Some([3, 1, 1]),
        charge_tolerance: 1.0e-9,
        ..Default::default()
    };
    legacy.scf_accelerator = crate::scc_accel::SccAccelerator::ChargeSpace;
    let mut accel = legacy.clone();
    accel.scf_accelerator = crate::scc_accel::SccAccelerator::FockAdiisCdiis;
    let r_legacy = run_electronic_core(&system, &model, legacy).unwrap();
    let r_accel = run_electronic_core(&system, &model, accel).unwrap();
    assert!(r_legacy.converged && r_accel.converged);
    assert!(
        (r_legacy.total_free - r_accel.total_free).abs() < 1.0e-9,
        "fock-accel k-point energy {} != legacy {}",
        r_accel.total_free,
        r_legacy.total_free
    );
    for (a, b) in r_legacy
        .atomic_charges
        .iter()
        .zip(r_accel.atomic_charges.iter())
    {
        assert!((a - b).abs() < 1.0e-8);
    }
    assert!(
        r_accel.iterations <= r_legacy.iterations,
        "fock-accel took {} iterations vs legacy {}",
        r_accel.iterations,
        r_legacy.iterations
    );
}

#[test]
fn bundled_gfn2_lanthanide_block_converges_for_luf3() {
    // A D3h LuF3 at a round 2.0 A bond length. This used to be an Ln-xTB
    // overlay test at the SI-optimized geometry; the Ln-xTB parameters are no
    // longer redistributed by this project (see `params::LNXTB_PARAM_ENV`), so
    // what survives is the half that never needed them: the BUNDLED GFN2
    // lanthanide block has to reach a sensible self-consistent solution at all.
    // Lanthanides are the only elements whose block is `5d6s6p`, so this is the
    // one place the ordinary SCC path is exercised on that shell shape.
    //
    // The exact bond length is not a reference value and nothing here depends
    // on it - the assertions are convergence and charge SIGNS.
    let params = crate::params::Gfn2Parameters::bundled_gfn2().unwrap();
    let model = Gfn2PbcModel::new(params);
    let b = crate::system::ANGSTROM_TO_BOHR;
    let r = 2.0 * b;
    let (s, c) = (0.75_f64.sqrt(), -0.5);
    let system = PeriodicSystem::new(
        vec![
            crate::system::Atom {
                z: 71,
                position: Vec3::new(0.0, 0.0, 0.0),
            },
            crate::system::Atom {
                z: 9,
                position: Vec3::new(r, 0.0, 0.0),
            },
            crate::system::Atom {
                z: 9,
                position: Vec3::new(c * r, s * r, 0.0),
            },
            crate::system::Atom {
                z: 9,
                position: Vec3::new(c * r, -s * r, 0.0),
            },
        ],
        None,
    );
    let options = ElectronicOptions {
        charge_tolerance: 1.0e-9,
        ..Default::default()
    };
    let result = run_electronic_core(&system, &model, options).unwrap();
    assert!(result.total_energy.is_finite());
    assert!(
        result.total_energy < -10.0,
        "unexpectedly high LuF3 energy {}",
        result.total_energy
    );
    assert!(
        result.atomic_charges[0] > 0.3,
        "Lu should carry a positive Mulliken charge, got {}",
        result.atomic_charges[0]
    );
    for f in 1..4 {
        assert!(
            result.atomic_charges[f] < -0.1,
            "F{} should be negative, got {}",
            f,
            result.atomic_charges[f]
        );
    }
}

#[test]
fn fourth_order_shell_gamma_matches_dimensional_formula() {
    // The experimental quartic coefficient is fixed parameter-free as the
    // unique [Eh/e^4] combination of the GFN2 3rd-order (kappa, [Eh/e^3]) and
    // 2nd-order hardness (eta, [Eh/e^2]): gamma4 = C * kappa^2 / eta. Verify
    // the routine reproduces that exactly, is off at C=0, and is a
    // non-negative penalty for C>0 (kappa^2 >= 0, eta > 0). This is a pure
    // formula check (no process-global state), so it is parallel-safe.
    let params = crate::params::Gfn2Parameters::from_file(lc_param_path()).unwrap();
    let system = water_system();
    let basis = BasisSet::build(&system, &params, BasisOptions { nprim: AUTO_NPRIM }).unwrap();
    assert!(!basis.shells.is_empty());
    let c = 5.0;
    for shell in &basis.shells {
        let kappa =
            third_order_shell_gamma(&params, shell.atom_index, shell.z, shell.angular).unwrap();
        let eta = shell_hardness(&params, shell).unwrap();
        assert!(eta > 0.0, "shell hardness must be positive, got {eta}");
        let expected = c * kappa * kappa / eta;
        let got = fourth_order_shell_gamma(&params, shell, c).unwrap();
        assert!(
            (got - expected).abs() <= 1.0e-15 * (1.0 + expected.abs()),
            "gamma4 {got} != C*kappa^2/eta {expected}"
        );
        assert!(got >= 0.0, "quartic coefficient must be non-negative, got {got}");
        assert_eq!(
            fourth_order_shell_gamma(&params, shell, 0.0).unwrap(),
            0.0,
            "C=0 must disable the quartic exactly"
        );
    }
}

#[test]
fn ofx_d_only_excludes_light_element_sp_shells() {
    // OFX d-only must skip s/p shells: water (no d-shell) yields an inert
    // OFX context in d-only mode, while orbital-only acts on O's s/p shells.
    let params = crate::params::Gfn2Parameters::from_file(lc_param_path()).unwrap();
    let system = water_system();
    let basis = BasisSet::build(&system, &params, BasisOptions { nprim: AUTO_NPRIM }).unwrap();
    let full = crate::one_center_d::OneCenterDContext::build(&basis, 1.0, false).unwrap();
    let d_only = crate::one_center_d::OneCenterDContext::build(&basis, 1.0, true).unwrap();
    assert!(
        !full.is_empty(),
        "orbital-only OFX should act on water's s/p shells"
    );
    assert!(
        d_only.is_empty(),
        "d-only OFX should be inert for a molecule with no d shells"
    );
}

fn lc_param_path() -> std::path::PathBuf {
    if let Ok(path) = std::env::var("GFN2_XTB_PARAM") {
        return std::path::PathBuf::from(path);
    }
    std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("data/param_gfn2-xtb.txt")
}

fn water_system() -> PeriodicSystem {
    let b = crate::system::ANGSTROM_TO_BOHR;
    PeriodicSystem::new(
        vec![
            crate::system::Atom {
                z: 8,
                position: Vec3::new(0.0, -0.0024138852 * b, 0.0),
            },
            crate::system::Atom {
                z: 1,
                position: Vec3::new(0.7620624543 * b, 0.5872069426 * b, 0.0),
            },
            crate::system::Atom {
                z: 1,
                position: Vec3::new(-0.7620624543 * b, 0.5872069426 * b, 0.0),
            },
        ],
        None,
    )
}

fn lc_base_options() -> ElectronicOptions {
    ElectronicOptions {
        charge_tolerance: 1.0e-10,
        max_scf: 400,
        // The experimental LC path is T=0 only (rejects finite electronic
        // temperature); pin it here now that the default is 300 K.
        electronic_temperature: 0.0,
        ..ElectronicOptions::default()
    }
}

#[test]
fn with_experimental_corrections_sets_the_preset_stack() {
    use crate::range_separation::{experimental_corrections as ec, OneCenterDMode};
    let opts = ElectronicOptions::default().with_experimental_corrections();
    // EEQ-BC D4 charge source.
    assert_eq!(
        opts.d4_charge_source,
        crate::dispersion::D4ChargeSource::EeqBc
    );
    // LC range-separated exchange at the fitted (omega, c_SR, c_LR): enabled + active,
    // pure long-range channel.
    let rs = opts.range_separation.expect("preset enables range separation");
    assert!(rs.enabled && rs.has_exchange());
    assert!(rs.needs_long_range() && !rs.needs_short_range());
    assert_eq!(rs.omega, ec::OMEGA);
    assert_eq!(rs.exx_short_range, ec::EXX_SHORT_RANGE);
    assert_eq!(rs.exx_long_range, ec::EXX_LONG_RANGE);
    // d-only OFX active.
    assert!(opts.one_center_d.is_active());
    assert_eq!(opts.one_center_d.mode, OneCenterDMode::DOnlyJk);
    // 4th-order charge term.
    assert_eq!(opts.fourth_order_coefficient, ec::FOURTH_ORDER_C);
    // In-place form agrees with the builder form on the fields it sets.
    let mut inplace = ElectronicOptions::default();
    inplace.apply_experimental_corrections();
    assert_eq!(inplace.d4_charge_source, opts.d4_charge_source);
    assert_eq!(inplace.one_center_d.mode, opts.one_center_d.mode);
    assert_eq!(inplace.fourth_order_coefficient, opts.fourth_order_coefficient);
}

#[test]
fn d4_eeqbc_charge_source_runs_and_changes_dispersion() {
    let params = crate::params::Gfn2Parameters::from_file(lc_param_path()).unwrap();
    let model = Gfn2PbcModel::new(params);
    let system = water_system();
    let mut scf = lc_base_options();
    scf.d4_charge_source = crate::dispersion::D4ChargeSource::Scf;
    let r_scf = run_electronic_core(&system, &model, scf).unwrap();
    let mut eeqbc = lc_base_options();
    eeqbc.d4_charge_source = crate::dispersion::D4ChargeSource::EeqBc;
    let r_eeqbc = run_electronic_core(&system, &model, eeqbc).unwrap();
    assert!(r_scf.total_energy.is_finite() && r_eeqbc.total_energy.is_finite());
    // The dispersion term changes when the charge model changes (Mulliken vs EEQ-BC).
    assert!(
        (r_scf.d4_energy - r_eeqbc.d4_energy).abs() > 1.0e-9,
        "D4 energy unchanged by charge source: scf {} eeqbc {}",
        r_scf.d4_energy,
        r_eeqbc.d4_energy
    );
}

#[test]
fn d4_eeqbc_gradient_matches_finite_difference() {
    // Full analytic gradient with the EEQ-BC D4 charge source (GFN2 + D4
    // geometric force at q_eeqbc + explicit dq/dR charge response) vs FD.
    let params = crate::params::Gfn2Parameters::from_file(lc_param_path()).unwrap();
    let model = Gfn2PbcModel::new(params);
    let system = water_system();
    let mut elec = lc_base_options();
    elec.charge_tolerance = 1.0e-11;
    elec.d4_charge_source = crate::dispersion::D4ChargeSource::EeqBc;
    let grad_opts = crate::native_gradient::NativeAnalyticGradientOptions {
        electronic: elec.clone(),
        include_repulsion: true,
        include_scc: true,
        include_d4: true,
        include_aes: true,
        scf_tolerance_cap: 1.0e-11,
        compute_stress: false,
    };
    let ng =
        crate::native_gradient::native_analytic_gradient(&system, &model, grad_opts).unwrap();
    let h = 1.0e-4;
    let energy_at = |sys: &PeriodicSystem| {
        run_electronic_core(sys, &model, elec.clone())
            .unwrap()
            .total_energy
    };
    for a in 0..system.atoms.len() {
        for c in 0..3 {
            let mut sp = system.clone();
            let mut sm = system.clone();
            shift_component(&mut sp.atoms[a].position, c, h);
            shift_component(&mut sm.atoms[a].position, c, -h);
            let fd = (energy_at(&sp) - energy_at(&sm)) / (2.0 * h);
            let an = vec_component(ng.gradient[a], c);
            assert!(
                (an - fd).abs() < 1.0e-5,
                "EEQ-BC D4 atom {a} dir {c}: analytic {an} vs fd {fd}"
            );
        }
    }
}

fn alpha_trace(result: &ElectronicResult) -> f64 {
    let lc = result.lc.as_ref().unwrap();
    let s = &result.integrals.overlap;
    let n = result.basis.len();
    let mut tr = 0.0;
    for i in 0..n {
        for j in 0..n {
            tr += lc.alpha_density[(i, j)] * s[(j, i)];
        }
    }
    tr
}

#[test]
fn lc_omega_zero_reproduces_gfn2() {
    let params = crate::params::Gfn2Parameters::from_file(lc_param_path()).unwrap();
    let model = Gfn2PbcModel::new(params);
    let system = water_system();
    let base = lc_base_options();
    let gfn2 = run_electronic_core(&system, &model, base.clone()).unwrap();

    let mut lc = base;
    lc.range_separation = Some(RangeSeparationOptions {
        enabled: true,
        omega: 0.0,
        ..RangeSeparationOptions::default()
    });
    let lc_res = run_electronic_core(&system, &model, lc).unwrap();
    assert!(lc_res.converged);
    assert!(
        (lc_res.total_energy - gfn2.total_energy).abs() < 1.0e-7,
        "LC(omega=0) {} vs GFN2 {}",
        lc_res.total_energy,
        gfn2.total_energy
    );
    assert!(lc_res.lc.as_ref().unwrap().lr_exchange_energy.abs() < 1.0e-10);
}

#[test]
fn lc_omega_zero_reproduces_gfn2_finite_temperature() {
    // Finite-T (v0.4.0): the LC path with omega=0 and OFX off must reduce to
    // standard GFN2 at the SAME electronic temperature (Mermin free energy).
    let params = crate::params::Gfn2Parameters::from_file(lc_param_path()).unwrap();
    let model = Gfn2PbcModel::new(params);
    let system = water_system();
    let mut base = lc_base_options();
    base.electronic_temperature = 300.0;
    let gfn2 = run_electronic_core(&system, &model, base.clone()).unwrap();

    let mut lc = base;
    lc.range_separation = Some(RangeSeparationOptions {
        enabled: true,
        omega: 0.0,
        ..RangeSeparationOptions::default()
    });
    let lc_res = run_electronic_core(&system, &model, lc).unwrap();
    assert!(lc_res.converged);
    assert!(
        (lc_res.total_energy - gfn2.total_energy).abs() < 1.0e-7,
        "LC(omega=0,T=300) {} vs GFN2(T=300) {}",
        lc_res.total_energy,
        gfn2.total_energy
    );
    assert!(lc_res.lc.as_ref().unwrap().lr_exchange_energy.abs() < 1.0e-10);
}

#[test]
fn lc_scf_tight_tolerance_converges_consistently() {
    // Regression (v0.4.3): the gradient path runs the LC SCF at a *tight* tolerance
    // (1e-10) while the energy path uses a looser one. They must reach the SAME SCF
    // solution, and tightening must not blow up the iteration count -- the PR40
    // failure was the spin-resolved LC DIIS stalling on the raw AO commutator metric
    // (100 -> 2129 iters and a ~13 kcal/mol energy jump between 1e-6 and 1e-10). The
    // fix orthonormalises the DIIS error so it keeps converging to a tight tolerance.
    let params = crate::params::Gfn2Parameters::from_file(lc_param_path()).unwrap();
    let model = Gfn2PbcModel::new(params);
    let system = water_system();
    let lc_opts = |tol: f64| {
        let mut o = lc_base_options();
        o.charge_tolerance = tol;
        o.electronic_temperature = 300.0;
        o.max_scf = 2000;
        o.range_separation = Some(RangeSeparationOptions {
            enabled: true,
            omega: 0.3,
            ..RangeSeparationOptions::default()
        });
        o
    };
    let loose = run_electronic_core(&system, &model, lc_opts(1.0e-6)).unwrap();
    let tight = run_electronic_core(&system, &model, lc_opts(1.0e-10)).unwrap();
    assert!(loose.converged && tight.converged, "LC SCF did not converge");
    // 1e-4 cleanly separates normal loose-convergence noise (~1e-6 Eh) from a
    // different-solution inconsistency (PR40 jumped ~0.02 Eh = 13 kcal/mol).
    assert!(
        (loose.total_energy - tight.total_energy).abs() < 1.0e-4,
        "LC energy depends on SCF tolerance (energy/gradient inconsistency): loose {} tight {}",
        loose.total_energy,
        tight.total_energy
    );
    assert!(
        tight.iterations <= loose.iterations * 4 + 20,
        "tight LC SCF stalled: {} iters vs loose {} (DIIS not converging to tight tol)",
        tight.iterations,
        loose.iterations
    );
}

#[test]
fn lc_delta_lrx_converges_and_shifts_energy() {
    let params = crate::params::Gfn2Parameters::from_file(lc_param_path()).unwrap();
    let model = Gfn2PbcModel::new(params);
    let system = water_system();
    let base = lc_base_options();
    let gfn2 = run_electronic_core(&system, &model, base.clone()).unwrap();

    let mut lc = base;
    lc.range_separation = Some(RangeSeparationOptions {
        enabled: true,
        omega: 0.3,
        ..RangeSeparationOptions::default()
    });
    let res = run_electronic_core(&system, &model, lc).unwrap();
    assert!(res.converged);
    let lcd = res.lc.as_ref().unwrap();
    assert!(
        lcd.lr_exchange_energy.abs() > 1.0e-6,
        "LRX energy should be nonzero, got {}",
        lcd.lr_exchange_energy
    );
    assert!(
        (res.total_energy - gfn2.total_energy).abs() > 1.0e-6,
        "LC should shift the total energy"
    );
    assert!(
        (alpha_trace(&res) - res.n_alpha).abs() < 1.0e-6,
        "Tr[P_alpha S] {} should equal n_alpha {}",
        alpha_trace(&res),
        res.n_alpha
    );
}

#[test]
fn lc_rejects_unsupported_modes() {
    let params = crate::params::Gfn2Parameters::from_file(lc_param_path()).unwrap();
    let model = Gfn2PbcModel::new(params);
    let system = water_system();
    let rs = Some(RangeSeparationOptions {
        enabled: true,
        omega: 0.3,
        ..RangeSeparationOptions::default()
    });

    // Finite electronic temperature is now SUPPORTED on the LC path (v0.4.0):
    // the Mermin free-energy SCF must converge, not error.
    let mut etemp = lc_base_options();
    etemp.range_separation = rs;
    etemp.electronic_temperature = 300.0;
    let etemp_res = run_electronic_core(&system, &model, etemp).unwrap();
    assert!(etemp_res.converged);

    let mut kgrid = lc_base_options();
    kgrid.range_separation = rs;
    kgrid.kpoint_grid = Some([2, 1, 1]);
    assert!(run_electronic_core(&system, &model, kgrid).is_err());

    let mut big_omega = lc_base_options();
    big_omega.range_separation = Some(RangeSeparationOptions {
        enabled: true,
        omega: 5.0,
        ..RangeSeparationOptions::default()
    });
    assert!(run_electronic_core(&system, &model, big_omega).is_err());

    let mut periodic = lc_base_options();
    periodic.range_separation = rs;
    let mut periodic_system = water_system();
    periodic_system.lattice = Some(
        crate::lattice::Lattice::from_vectors(
            Vec3::new(20.0, 0.0, 0.0),
            Vec3::new(0.0, 20.0, 0.0),
            Vec3::new(0.0, 0.0, 20.0),
            [true, true, true],
        )
        .unwrap(),
    );
    assert!(run_electronic_core(&periodic_system, &model, periodic).is_err());
}

fn h2_system() -> PeriodicSystem {
    // Positions in bohr (constructed systems are not unit-converted).
    PeriodicSystem::new(
        vec![
            crate::system::Atom {
                z: 1,
                position: Vec3::new(0.0, 0.0, 0.0),
            },
            crate::system::Atom {
                z: 1,
                position: Vec3::new(0.0, 0.0, 1.4),
            },
        ],
        None,
    )
}

fn shift_component(p: &mut Vec3, c: usize, d: f64) {
    match c {
        0 => p.x += d,
        1 => p.y += d,
        _ => p.z += d,
    }
}

fn vec_component(v: Vec3, c: usize) -> f64 {
    match c {
        0 => v.x,
        1 => v.y,
        _ => v.z,
    }
}

#[test]
fn lc_analytic_gradient_matches_finite_difference() {
    let params = crate::params::Gfn2Parameters::from_file(lc_param_path()).unwrap();
    let model = Gfn2PbcModel::new(params);
    let system = water_system();
    let mut elec = lc_base_options();
    elec.charge_tolerance = 1.0e-11;
    elec.range_separation = Some(RangeSeparationOptions {
        enabled: true,
        omega: 0.3,
        ..RangeSeparationOptions::default()
    });
    let grad_opts = crate::native_gradient::NativeAnalyticGradientOptions {
        electronic: elec.clone(),
        include_repulsion: true,
        include_scc: true,
        include_d4: true,
        include_aes: true,
        scf_tolerance_cap: 1.0e-11,
        compute_stress: false,
    };
    let ng =
        crate::native_gradient::native_analytic_gradient(&system, &model, grad_opts).unwrap();

    let h = 1.0e-4;
    let energy_at = |sys: &PeriodicSystem| {
        run_electronic_core(sys, &model, elec.clone())
            .unwrap()
            .total_energy
    };
    for a in 0..system.atoms.len() {
        for c in 0..3 {
            let mut sp = system.clone();
            let mut sm = system.clone();
            shift_component(&mut sp.atoms[a].position, c, h);
            shift_component(&mut sm.atoms[a].position, c, -h);
            let fd = (energy_at(&sp) - energy_at(&sm)) / (2.0 * h);
            let an = vec_component(ng.gradient[a], c);
            assert!(
                (an - fd).abs() < 1.0e-5,
                "atom {a} dir {c}: analytic {an} vs fd {fd}"
            );
        }
    }
}

#[test]
fn lc_ofx_gradient_matches_finite_difference() {
    // Onsite Fock exchange (OFX) only (range separation off): validates the
    // dual-fluctuation dS/dR adjoint added to the analytic gradient. Water's
    // oxygen carries an active p-p onsite exchange.
    let params = crate::params::Gfn2Parameters::from_file(lc_param_path()).unwrap();
    let model = Gfn2PbcModel::new(params);
    let system = water_system();
    let mut elec = lc_base_options();
    elec.charge_tolerance = 1.0e-11;
    elec.range_separation = None;
    elec.one_center_d = crate::range_separation::OneCenterDOptions {
        enabled: true,
        mode: crate::range_separation::OneCenterDMode::OrbitalOnlyJK,
        diagnostics: false,
    };
    let grad_opts = crate::native_gradient::NativeAnalyticGradientOptions {
        electronic: elec.clone(),
        include_repulsion: true,
        include_scc: true,
        include_d4: true,
        include_aes: true,
        scf_tolerance_cap: 1.0e-11,
        compute_stress: false,
    };
    let ng =
        crate::native_gradient::native_analytic_gradient(&system, &model, grad_opts).unwrap();

    let h = 1.0e-4;
    let energy_at = |sys: &PeriodicSystem| {
        run_electronic_core(sys, &model, elec.clone())
            .unwrap()
            .total_energy
    };
    for a in 0..system.atoms.len() {
        for c in 0..3 {
            let mut sp = system.clone();
            let mut sm = system.clone();
            shift_component(&mut sp.atoms[a].position, c, h);
            shift_component(&mut sm.atoms[a].position, c, -h);
            let fd = (energy_at(&sp) - energy_at(&sm)) / (2.0 * h);
            let an = vec_component(ng.gradient[a], c);
            assert!(
                (an - fd).abs() < 1.0e-5,
                "OFX atom {a} dir {c}: analytic {an} vs fd {fd}"
            );
        }
    }
}

#[test]
fn lc_hessian_semi_numerical_is_physical() {
    let params = crate::params::Gfn2Parameters::from_file(lc_param_path()).unwrap();
    let model = Gfn2PbcModel::new(params);
    let system = h2_system();
    let mut elec = lc_base_options();
    elec.charge_tolerance = 1.0e-11;
    elec.range_separation = Some(RangeSeparationOptions {
        enabled: true,
        omega: 0.3,
        ..RangeSeparationOptions::default()
    });
    let electronic = run_electronic_core(&system, &model, elec.clone()).unwrap();
    let hess = crate::hessian::compute_hessian(
        &system,
        &model,
        &electronic,
        crate::hessian::HessianOptions {
            include_fixed_charge: true,
            include_d4: true,
            include_aes_frozen: true,
            include_cphf_response: true,
            include_direct_pulay: true,
            mode: crate::hessian::HessianMode::Analytic,
            finite_difference_step: 1.0e-3,
            electronic_options: Some(elec.clone()),
            cphf: crate::hessian::HESSIAN_CPHF_DEFAULTS,
        },
    )
    .unwrap()
    .hessian;
    let ndim = hess.rows();
    assert_eq!(ndim, 6);

    // Acoustic sum rule (translational invariance): column blocks summed
    // over atoms vanish.
    for c in 0..3 {
        for d in 0..3 {
            let mut s = 0.0;
            for a in 0..system.atoms.len() {
                for b in 0..system.atoms.len() {
                    s += hess[(3 * a + c, 3 * b + d)];
                }
            }
            // Gated at the MEASURED floor. This used to allow 1.0e-3, which is
            // nine orders looser than what the code delivers (the residual is
            // below 1e-12) and would have accepted almost any breakage of
            // translational invariance. Do not relax it back.
            assert!(s.abs() < 1.0e-10, "acoustic sum rule c={c} d={d}: {s}");
        }
    }

    // The bond-stretch diagonal matches the second finite difference of the
    // LC energy.
    let coord = 5; // atom 1, z
    let h = 1.0e-3;
    let energy_at = |sys: &PeriodicSystem| {
        run_electronic_core(sys, &model, elec.clone())
            .unwrap()
            .total_energy
    };
    let mut sp = system.clone();
    let mut sm = system.clone();
    shift_component(&mut sp.atoms[1].position, 2, h);
    shift_component(&mut sm.atoms[1].position, 2, -h);
    let fd2 = (energy_at(&sp) - 2.0 * electronic.total_energy + energy_at(&sm)) / (h * h);
    // Also gated at the measured floor: 4.9e-7 with h = 1e-3, which is the
    // O(h^2) truncation the two differences share. This used to allow 1.0e-3.
    assert!(
        (hess[(coord, coord)] - fd2).abs() < 2.0e-6,
        "H[5,5] {} vs energy 2nd-FD {fd2}",
        hess[(coord, coord)]
    );
}
