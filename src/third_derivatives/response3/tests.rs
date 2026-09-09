// SPDX-License-Identifier: GPL-3.0-or-later
//! Validation of the EXPERIMENTAL electronic third derivatives.
//!
//! The oracle is the central finite difference of the *analytic* fixed-density
//! Hessian blocks this tensor is the exact derivative of:
//!
//! ```text
//! hessian_pulay::direct_pulay_hessian(R)          (AO Pulay + H0 CN chain)
//! hessian::shell_resolved_ies_hessian(R)          (frozen-charge shell IES)
//! ```
//!
//! Both are evaluated with the density, energy-weighted density, shell charges
//! and SCC potential FROZEN at the reference SCF, which is exactly the
//! frozen-`(P, W, q)` energy whose third derivative is assembled. One thing has
//! to move with the geometry: `ElectronicResult::coordination_numbers`. The
//! analytic Hessian evaluates `hdiag(CN)` at the CN of the geometry it is
//! called at, so an FD that froze the CN VALUE would be differentiating a
//! different function and would come out non-symmetric under index permutation
//! by exactly the missing `P dh b^{xy} CN^z` term.
//!
//! The stencil is the five-point central rule; the three-point value is printed
//! next to it so the truncation floor stays visible, and both 1e-3 and 1e-4
//! steps are reported so an FD-truncation-limited claim can be checked by
//! halving the step.

use super::*;
use crate::coordination::CoordinationOptions;
use crate::third_derivatives::h0_pref3::cn_third_derivatives;
use crate::electronic::{run_electronic_core, ElectronicOptions};
use crate::hessian::{direct_pulay_hessian, shell_resolved_ies_hessian};
use crate::integrals::IntegralOptions;
use crate::lattice::Lattice;
use crate::linalg::Matrix;
use crate::math::Mat3;
use crate::model::klopman_ohno_gamma_derivatives;
use crate::params::Gfn2Parameters;
use crate::system::Atom;
use crate::third_derivatives::{
    compute_third_derivatives, third_index, ThirdDerivativeOptions, ThirdDerivativeRequest,
};
use std::path::PathBuf;

fn param_path() -> PathBuf {
    if let Ok(path) = std::env::var("GFN2_XTB_PARAM") {
        return PathBuf::from(path);
    }
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("data/param_gfn2-xtb.txt")
}

fn test_model() -> Gfn2PbcModel {
    Gfn2PbcModel::new(Gfn2Parameters::from_file(param_path()).unwrap())
}

/// Off-axis H2 so every Cartesian index is exercised by a two-atom system.
fn h2() -> PeriodicSystem {
    PeriodicSystem::new(
        vec![
            Atom {
                z: 1,
                position: Vec3::new(0.0, 0.0, 0.0),
            },
            Atom {
                z: 1,
                position: Vec3::new(1.20, 0.35, -0.22),
            },
        ],
        None,
    )
}

/// Bent water, deliberately off-axis (same geometry the classical
/// third-derivative tests use).
fn water() -> PeriodicSystem {
    PeriodicSystem::new(
        vec![
            Atom {
                z: 8,
                position: Vec3::new(0.0, 0.0, 0.0),
            },
            Atom {
                z: 1,
                position: Vec3::new(1.78, 0.10, -0.05),
            },
            Atom {
                z: 1,
                position: Vec3::new(-0.55, 1.70, 0.08),
            },
        ],
        None,
    )
}

/// SCC-only reference: no D4, no AES, CN Hamiltonian on. Milestone 1 of the
/// electronic third derivative is exactly this term selection.
fn scc_only_reference(system: &PeriodicSystem, model: &Gfn2PbcModel) -> ElectronicResult {
    let mut options = ElectronicOptions::default();
    options.enable_d4 = false;
    options.enable_d4_atm = false;
    options.enable_aes_scf = false;
    run_electronic_core(system, model, options).unwrap()
}

/// Six-atom hydrogen-bonded water dimer (`examples/water_dimer_distorted.xyz`,
/// converted to bohr). Two molecules exercise inter-fragment AO pairs, a real
/// charge separation, and a coordination-number network the monomers do not
/// have.
fn water_dimer() -> PeriodicSystem {
    const A: f64 = crate::system::ANGSTROM_TO_BOHR;
    PeriodicSystem::new(
        vec![
            Atom {
                z: 8,
                position: Vec3::new(0.0, 0.0, 0.0),
            },
            Atom {
                z: 1,
                position: Vec3::new(0.96 * A, 0.0, 0.05 * A),
            },
            Atom {
                z: 1,
                position: Vec3::new(-0.25 * A, 0.93 * A, -0.04 * A),
            },
            Atom {
                z: 8,
                position: Vec3::new(2.83 * A, 0.12 * A, 0.05 * A),
            },
            Atom {
                z: 1,
                position: Vec3::new(3.23 * A, -0.72 * A, 0.0),
            },
            Atom {
                z: 1,
                position: Vec3::new(2.01 * A, -0.18 * A, 0.05 * A),
            },
        ],
        None,
    )
}

fn displaced(system: &PeriodicSystem, slot: usize, delta: f64) -> PeriodicSystem {
    let mut out = system.clone();
    let atom = slot / 3;
    match slot % 3 {
        0 => out.atoms[atom].position.x += delta,
        1 => out.atoms[atom].position.y += delta,
        _ => out.atoms[atom].position.z += delta,
    }
    out
}

/// The analytic fixed-density Hessian at an arbitrary geometry, with the SCF
/// density frozen and only the coordination numbers following the geometry.
fn fixed_density_hessian(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    reference: &ElectronicResult,
) -> Matrix {
    let mut electronic = reference.clone();
    electronic.coordination_numbers = cn_third_derivatives(
        system,
        CoordinationOptions {
            cutoff: model.cutoffs.coordination,
            smooth_width: 0.0,
            steepness: CN_STEEPNESS,
        },
    )
    .unwrap()
    .cn;
    let mut hessian = direct_pulay_hessian(
        system,
        model,
        &electronic,
        false,
        false,
        IntegralOptions {
            cutoff: model.cutoffs.integral,
            screening_threshold: 0.0,
        },
    )
    .unwrap();
    let (_, ies) = shell_resolved_ies_hessian(
        system,
        model,
        &electronic.basis,
        &electronic.shell_charges,
    )
    .unwrap();
    for (dst, src) in hessian.as_mut_slice().iter_mut().zip(ies.as_slice()) {
        *dst += *src;
    }
    hessian
}

/// Dense `dH_ab / dx_c` from central differences of an analytic Hessian.
/// Returns `(five_point, three_point)`, both indexed `(a * ndim + b) * ndim + c`.
fn fd_third<F>(system: &PeriodicSystem, step: f64, hessian: F) -> (Vec<f64>, Vec<f64>)
where
    F: Fn(&PeriodicSystem) -> Matrix,
{
    let ndim = 3 * system.atoms.len();
    let mut five = vec![0.0_f64; ndim * ndim * ndim];
    let mut three = vec![0.0_f64; ndim * ndim * ndim];
    for c in 0..ndim {
        let m2 = hessian(&displaced(system, c, -2.0 * step));
        let m1 = hessian(&displaced(system, c, -step));
        let p1 = hessian(&displaced(system, c, step));
        let p2 = hessian(&displaced(system, c, 2.0 * step));
        for a in 0..ndim {
            for b in 0..ndim {
                let idx = (a * ndim + b) * ndim + c;
                five[idx] = (m2[(a, b)] - 8.0 * m1[(a, b)] + 8.0 * p1[(a, b)] - p2[(a, b)])
                    / (12.0 * step);
                three[idx] = (p1[(a, b)] - m1[(a, b)]) / (2.0 * step);
            }
        }
    }
    (five, three)
}

fn analytic_tensor(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    electronic: &ElectronicResult,
) -> Vec<f64> {
    compute_third_derivatives(
        system,
        model,
        electronic,
        ThirdDerivativeOptions::electronic_only(),
        &ThirdDerivativeRequest::FullTensor,
    )
    .unwrap()
    .tensor
    .unwrap()
}

fn max_diff(packed: &[f64], ndim: usize, dense: &[f64]) -> f64 {
    let mut worst = 0.0_f64;
    for a in 0..ndim {
        for b in 0..ndim {
            for c in 0..ndim {
                worst = worst.max(
                    (packed[third_index(ndim, a, b, c)] - dense[(a * ndim + b) * ndim + c]).abs(),
                );
            }
        }
    }
    worst
}

/// One system, both steps, printed so the FD-truncation claim is checkable.
fn check_fd(name: &str, system: &PeriodicSystem, gate: f64) {
    let model = test_model();
    let electronic = scc_only_reference(system, &model);
    assert!(electronic.converged, "{name}: reference SCF did not converge");
    let ndim = 3 * system.atoms.len();
    let analytic = analytic_tensor(system, &model, &electronic);
    let mut best = f64::INFINITY;
    for &step in &[1.0e-3_f64, 1.0e-4_f64] {
        let (five, three) = fd_third(system, step, |s| fixed_density_hessian(s, &model, &electronic));
        let e5 = max_diff(&analytic, ndim, &five);
        let e3 = max_diff(&analytic, ndim, &three);
        println!(
            "electronic fixed-density E^xyz {name} step {step:.1e}: 5pt {e5:.3e} 3pt {e3:.3e}"
        );
        best = best.min(e5);
    }
    assert!(
        best < gate,
        "{name}: fixed-density electronic third derivative vs FD of the analytic Hessian \
         is {best:.3e} (gate {gate:.1e})"
    );
}

// ---------------------------------------------------------------------------
// Kernel-level pins
// ---------------------------------------------------------------------------

/// The `Local3` Klopman-Ohno kernel must reproduce the production closed forms
/// bit-for-bit at orders 0..2, otherwise the third order is a derivative of a
/// different gamma than the Hessian differentiates.
#[test]
fn klopman_ohno_gamma_local3_reproduces_the_model_derivatives() {
    let mut worst = 0.0_f64;
    let mut worst_third = 0.0_f64;
    for &gexp in &[2.0_f64, 1.5, 3.0] {
        for &(eta_a, eta_b) in &[(0.47_f64, 0.47_f64), (0.40, 0.62), (0.31, 0.85)] {
            for &r in &[0.9_f64, 1.8, 2.7, 5.5, 11.0] {
                let jet = klopman_ohno_gamma_local3(eta_a, eta_b, r, gexp);
                let (g, d1, d2) = klopman_ohno_gamma_derivatives(eta_a, eta_b, r, gexp);
                worst = worst
                    .max((jet.value - g).abs())
                    .max((jet.grad[0] - d1).abs())
                    .max((jet.hess[0][0] - d2).abs());
                let h = 1.0e-5;
                let dp = klopman_ohno_gamma_derivatives(eta_a, eta_b, r + h, gexp).2;
                let dm = klopman_ohno_gamma_derivatives(eta_a, eta_b, r - h, gexp).2;
                let fd = (dp - dm) / (2.0 * h);
                worst_third = worst_third
                    .max((jet.third[0][0][0] - fd).abs() / (1.0 + jet.third[0][0][0].abs()));
            }
        }
    }
    println!("klopman-ohno local3 vs model closed forms: {worst:.3e}, third vs fd {worst_third:.3e}");
    assert!(worst < 1.0e-12, "orders 0..2 deviate by {worst:.3e}");
    assert!(worst_third < 1.0e-7, "third order deviates by {worst_third:.3e}");
}

/// The crate-wide eV -> Hartree constant for GFN2 parameters, spelled out as a
/// literal so this test pins the NUMBER and not merely agreement with whatever
/// `basis::EV_TO_HARTREE` happens to hold. Both the H0 level and its CN
/// self-energy shift use it, in the SCF and in every derivative path.
const H0_HARTREE_PER_EV: f64 = 27.211_385_05;

/// Pins every H0 convention this module rebuilds (shell scaling, Slater
/// exponent scale, shell polynomial, `hdiag(CN)`, the AO diagonal special case)
/// against the H0 the SCF actually built.
///
/// **Convention notes.**
///
/// 1. ONE eV -> Hartree constant converts the CN self-energy shift of `hdiag`,
///    everywhere:
///
///    ```text
///    electronic::scc_common::ao_hdiag_with_cn  base - 0.1 kcn CN * basis::EV_TO_HARTREE
///    hessian_pulay::ao_hdiag_with_cn           base - 0.1 kcn CN * basis::EV_TO_HARTREE
///                                              (= ... / 27.211_385_05)
///    ```
///
///    The SCF previously divided this shift by the CODATA `27.211_386_245_988`
///    while its own `base` came from `basis::hdiag_ha` on the legacy constant -
///    a 4.4e-8 RELATIVE difference in the CN slope, which made the Hessian and
///    this tensor differentiate a slightly different H0 than the SCF built. The
///    constants are unified on the legacy xtb/tblite value (see `src/basis.rs`);
///    `worst_scf` below is what would catch a re-divergence.
/// 2. The SCF's AO-diagonal `H0_mumu` carries the SELF-OVERLAP as its
///    prefactor: `h0_prefactor_for_image_pair` returns `(overlap, true)` for
///    `mu == nu`, so `H0_mumu = S_mumu hdiag(CN)`, and the contracted STO-nG
///    self-overlap is 1 only to about 5e-11. `hessian_pulay` (and therefore
///    this module) uses `b = 1` there instead. That has NO effect on any
///    derivative - `S_mumu` is a same-centre quantity and is exactly constant
///    under nuclear displacement - but it does shift the H0 VALUE.
///
/// With the eV constants unified, difference 2 is the ONLY thing separating the
/// reconstructed H0 from the SCF's, so `worst_hessian` must now sit at the
/// self-overlap scale (~1e-11) rather than the ~1e-10 the constant mismatch
/// used to dominate. The test asserts both: the SCF conventions reproduce the
/// SCF H0 exactly, and the Hessian conventions differ by the self-overlap term
/// alone.
#[test]
fn reconstructed_h0_matches_the_scf_h0() {
    let system = water();
    let model = test_model();
    let electronic = scc_only_reference(&system, &model);
    let basis = &electronic.basis;
    let cn = &electronic.coordination_numbers;
    let scf_hdiag = |ao: usize| -> f64 {
        let atom = basis.aos[ao].atom_index;
        basis.aos[ao].hdiag_ha
            - 0.1 * basis.aos[ao].kcn_raw.unwrap_or(0.0) * cn[atom] / H0_HARTREE_PER_EV
    };
    let mut worst_scf = 0.0_f64;
    let mut worst_hessian = 0.0_f64;
    // Separate the two places the `hessian_pulay` conventions could differ, so
    // the eV-constant unification is pinned independently of the AO-diagonal
    // self-overlap prefactor (difference 2 above). Off the diagonal there is no
    // self-overlap term, so any deviation there IS a constant divergence.
    let mut worst_hessian_offdiag = 0.0_f64;
    let mut worst_hessian_diag_restored = 0.0_f64;
    for mu in 0..basis.len() {
        for nu in 0..basis.len() {
            let a = basis.aos[mu].atom_index;
            let b = basis.aos[nu].atom_index;
            let (got_scf, got_hessian) = if mu == nu {
                (
                    electronic.integrals.overlap[(mu, mu)] * scf_hdiag(mu),
                    ao_hdiag_with_cn(basis, mu, cn).unwrap(),
                )
            } else {
                let rmu = system.atoms[a].position;
                let rnu = system.atoms[b].position;
                let (moments, _, _, _) = contracted_pair_with_third_derivatives(
                    &basis.aos[mu],
                    &basis.aos[nu],
                    rmu,
                    rnu,
                );
                let poly = shell_poly_local3(&model.params, basis, mu, nu, rnu - rmu).unwrap();
                let pref = h0_pair_prefactor(&model.params, basis, mu, nu).unwrap();
                let geometric = pref * poly.value * moments[0];
                (
                    geometric * (scf_hdiag(mu) + scf_hdiag(nu)),
                    geometric
                        * (ao_hdiag_with_cn(basis, mu, cn).unwrap()
                            + ao_hdiag_with_cn(basis, nu, cn).unwrap()),
                )
            };
            let _ = (a, b);
            worst_scf = worst_scf.max((got_scf - electronic.h0[(mu, nu)]).abs());
            let dev_hessian = (got_hessian - electronic.h0[(mu, nu)]).abs();
            worst_hessian = worst_hessian.max(dev_hessian);
            if mu == nu {
                // Restore the one expected difference (`b = 1` here vs `S_mumu`
                // in the SCF); what is left must be nothing.
                let restored = electronic.integrals.overlap[(mu, mu)] * got_hessian;
                worst_hessian_diag_restored = worst_hessian_diag_restored
                    .max((restored - electronic.h0[(mu, mu)]).abs());
            } else {
                worst_hessian_offdiag = worst_hessian_offdiag.max(dev_hessian);
            }
        }
    }
    // The stored CN must be the width-0 `dexp` CN this module differentiates.
    let recomputed = cn_third_derivatives(
        &system,
        CoordinationOptions {
            cutoff: model.cutoffs.coordination,
            smooth_width: 0.0,
            steepness: CN_STEEPNESS,
        },
    )
    .unwrap()
    .cn;
    let cn_drift = electronic
        .coordination_numbers
        .iter()
        .zip(recomputed.iter())
        .fold(0.0_f64, |acc, (x, y)| acc.max((x - y).abs()));
    println!(
        "reconstructed H0 vs SCF H0: SCF conventions {worst_scf:.3e}, \
         hessian_pulay conventions {worst_hessian:.3e} \
         (off-diagonal {worst_hessian_offdiag:.3e}, diagonal after restoring S_mumu \
         {worst_hessian_diag_restored:.3e}); CN drift {cn_drift:.3e}"
    );
    assert!(cn_drift < 1.0e-13, "stored vs recomputed CN differ by {cn_drift:.3e}");
    assert!(
        worst_scf < 1.0e-13,
        "H0 reconstruction with the SCF conventions deviates by {worst_scf:.3e}; \
         a prefactor/polynomial/scaling convention has drifted"
    );
    // The eV constants are unified, so away from the AO diagonal - where the
    // self-overlap prefactor is the only other difference - the reconstruction
    // must be exact. This is the assertion that catches a re-divergence of the
    // CN eV -> Hartree constant.
    assert!(
        worst_hessian_offdiag < 1.0e-13,
        "off-diagonal H0 rebuilt with the hessian_pulay conventions deviates by \
         {worst_hessian_offdiag:.3e}; the CN eV -> Hartree constants have diverged again - \
         every CN slope must use basis::EV_TO_HARTREE (see src/basis.rs)"
    );
    // And on the AO diagonal the self-overlap prefactor must be the ONLY thing
    // left: restoring it has to recover the SCF value exactly.
    assert!(
        worst_hessian_diag_restored < 1.0e-13,
        "AO-diagonal H0 still deviates by {worst_hessian_diag_restored:.3e} after restoring \
         the S_mumu prefactor; a convention beyond the self-overlap has drifted"
    );
    // The uncorrected diagonal offset that remains is harmless (`S_mumu` is
    // constant under displacement) and must stay at the ~5e-11 self-overlap
    // scale rather than the ~1e-10 the old constant mismatch dominated.
    assert!(
        worst_hessian < 1.0e-9,
        "the residual hessian_pulay convention offset is {worst_hessian:.3e}; with the eV \
         constants unified only the AO-diagonal self-overlap term should remain"
    );
}

/// The reported fixed-density energy must be the plain AO trace of the same
/// frozen quantities, so the pair enumeration is complete and not double
/// counted.
///
/// Run on the six-atom dimer as well as the monomers: this is the test that
/// establishes that the function this module differentiates really is the
/// SCF's own frozen-density electronic energy, which is what lets
/// `hessian_shadow_matches_the_frozen_density_energy_fd` be used as an arbiter
/// against `hessian_pulay::direct_pulay_hessian`.
#[test]
fn fixed_density_energy_matches_the_direct_trace() {
    for system in [h2(), water(), water_dimer()] {
        fixed_density_energy_matches_the_direct_trace_for(&system);
    }
}

fn fixed_density_energy_matches_the_direct_trace_for(system: &PeriodicSystem) {
    let system = system.clone();
    let model = test_model();
    let electronic = scc_only_reference(&system, &model);
    let nat = system.atoms.len();
    let basis = &electronic.basis;
    let potential = crate::native_gradient::native_ao_scalar_potentials(
        &system,
        &model,
        basis,
        &electronic.shell_charges,
        Some(&electronic.shell_scc_potential),
        &vec![0.0_f64; nat],
        model.cutoffs.scc_short_range,
    )
    .unwrap();
    let cn = &electronic.coordination_numbers;
    let mut reference = 0.0;
    for mu in 0..basis.len() {
        for nu in 0..basis.len() {
            let p = electronic.density[(mu, nu)];
            let w = electronic.energy_weighted_density[(mu, nu)];
            let s = electronic.integrals.overlap[(mu, nu)];
            let vbar = 0.5 * (potential[mu] + potential[nu]);
            // On the AO diagonal the SCF stores `S_mumu hdiag(CN)` while this
            // module (like `hessian_pulay`) uses `b = 1` - the documented
            // self-overlap convention in `reconstructed_h0_matches_the_scf_h0`,
            // difference 2, worth ~5e-11 per element and constant under
            // displacement. Build the reference in the module's own convention
            // so this test pins the PAIR ENUMERATION it is about, rather than
            // re-measuring a known prefactor difference.
            let h0 = if mu == nu {
                ao_hdiag_with_cn(basis, mu, cn).unwrap()
            } else {
                electronic.h0[(mu, nu)]
            };
            reference += p * h0 - (p * vbar + w) * s;
        }
    }
    let mut sink = crate::third_derivatives::classical::Sink::new(
        3 * nat,
        &ThirdDerivativeRequest::FullTensor,
    )
    .unwrap();
    let energies = electronic_third_derivatives(
        &system,
        &model,
        &electronic,
        ElectronicThirdDerivativeOptions::default(),
        &mut sink,
    )
    .unwrap();
    println!(
        "fixed-density energy {:.12} vs direct trace {reference:.12}",
        energies.fixed_density
    );
    assert!(
        (energies.fixed_density - reference).abs() < 1.0e-10,
        "fixed-density energy {} vs trace {reference}",
        energies.fixed_density
    );
    let ies_energy =
        shell_resolved_ies_hessian(&system, &model, basis, &electronic.shell_charges)
            .unwrap()
            .0;
    assert!(
        (energies.scc_gamma - ies_energy).abs() < 1.0e-10,
        "shell IES energy {} vs Hessian block {ies_energy}",
        energies.scc_gamma
    );
    assert!(
        (energies.scc_gamma - electronic.isotropic_scc_energy).abs() < 1.0e-8,
        "shell IES energy {} vs SCF isotropic SCC {}",
        energies.scc_gamma,
        electronic.isotropic_scc_energy
    );
}

// ---------------------------------------------------------------------------
// Finite-difference oracles
// ---------------------------------------------------------------------------

#[test]
fn h2_fixed_density_third_matches_fd_of_the_analytic_hessian() {
    check_fd("h2", &h2(), 1.0e-6);
}

#[test]
fn water_fixed_density_third_matches_fd_of_the_analytic_hessian() {
    check_fd("water", &water(), 1.0e-6);
}

/// End-to-end: the COMBINED classical + electronic tensor against the FD of the
/// public `compute_hessian` frozen block (`include_fixed_charge` +
/// `include_direct_pulay`, no D4, no AES, no CPHF response). This routes through
/// the shared sink and the crate's own public Hessian entry point instead of the
/// internal blocks, so a wiring mistake in `compute_third_derivatives` shows up
/// here even when both halves are individually right.
#[test]
fn combined_classical_and_electronic_third_matches_fd_of_compute_hessian() {
    for (name, system) in [("h2", h2()), ("water", water())] {
        let model = test_model();
        let electronic = scc_only_reference(&system, &model);
        let ndim = 3 * system.atoms.len();
        let analytic = compute_third_derivatives(
            &system,
            &model,
            &electronic,
            ThirdDerivativeOptions::all_available(),
            &ThirdDerivativeRequest::FullTensor,
        )
        .unwrap()
        .tensor
        .unwrap();
        let frozen_hessian = |s: &PeriodicSystem| -> Matrix {
            let mut frozen = electronic.clone();
            frozen.coordination_numbers = cn_third_derivatives(
                s,
                CoordinationOptions {
                    cutoff: model.cutoffs.coordination,
                    smooth_width: 0.0,
                    steepness: CN_STEEPNESS,
                },
            )
            .unwrap()
            .cn;
            crate::hessian::compute_hessian(
                s,
                &model,
                &frozen,
                crate::hessian::HessianOptions {
                    include_fixed_charge: true,
                    include_d4: false,
                    include_aes_frozen: false,
                    include_cphf_response: false,
                    include_direct_pulay: true,
                    mode: crate::hessian::HessianMode::Analytic,
                    ..Default::default()
                },
            )
            .unwrap()
            .hessian
        };
        let mut best = f64::INFINITY;
        for &step in &[1.0e-3_f64, 1.0e-4_f64] {
            let (five, three) = fd_third(&system, step, frozen_hessian);
            let e5 = max_diff(&analytic, ndim, &five);
            let e3 = max_diff(&analytic, ndim, &three);
            println!(
                "combined repulsion+electronic E^xyz {name} step {step:.1e}: \
                 5pt {e5:.3e} 3pt {e3:.3e}"
            );
            best = best.min(e5);
        }
        assert!(
            best < 1.0e-6,
            "{name}: combined third derivative vs FD of compute_hessian is {best:.3e}"
        );
    }
}

// ---------------------------------------------------------------------------
// Structural invariants
// ---------------------------------------------------------------------------

#[test]
fn electronic_third_obeys_the_translation_sum_rule() {
    for (name, system) in [("h2", h2()), ("water", water())] {
        let model = test_model();
        let electronic = scc_only_reference(&system, &model);
        let nat = system.atoms.len();
        let ndim = 3 * nat;
        let packed = analytic_tensor(&system, &model, &electronic);
        let mut worst = 0.0_f64;
        for axis in 0..3 {
            for b in 0..ndim {
                for c in 0..ndim {
                    let mut sum = 0.0;
                    for atom in 0..nat {
                        sum += packed[third_index(ndim, 3 * atom + axis, b, c)];
                    }
                    worst = worst.max(sum.abs());
                }
            }
        }
        println!("electronic translation sum rule {name}: {worst:.3e}");
        assert!(worst < 1.0e-9, "{name}: translation sum rule {worst:.3e}");
    }
}

#[test]
fn electronic_third_is_permutation_symmetric() {
    let system = water();
    let model = test_model();
    let electronic = scc_only_reference(&system, &model);
    let ndim = 3 * system.atoms.len();
    let packed = analytic_tensor(&system, &model, &electronic);
    let mut worst = 0.0_f64;
    for a in 0..ndim {
        for b in 0..ndim {
            for c in 0..ndim {
                let v = packed[third_index(ndim, a, b, c)];
                for p in [(a, c, b), (b, a, c), (b, c, a), (c, a, b), (c, b, a)] {
                    worst = worst.max((v - packed[third_index(ndim, p.0, p.1, p.2)]).abs());
                }
            }
        }
    }
    println!("electronic permutation symmetry: {worst:.3e}");
    assert!(worst < 1.0e-12, "permutation symmetry {worst:.3e}");
}

/// `ModeContractions` must reproduce the contraction of the full tensor
/// exactly, or the two sink paths have drifted apart.
#[test]
fn mode_contractions_match_the_full_tensor() {
    let system = water();
    let model = test_model();
    let electronic = scc_only_reference(&system, &model);
    let ndim = 3 * system.atoms.len();
    let packed = analytic_tensor(&system, &model, &electronic);
    let vectors = vec![
        (0..ndim).map(|i| 0.13 * (i as f64 + 1.0)).collect::<Vec<_>>(),
        (0..ndim)
            .map(|i| if i % 2 == 0 { 1.0 } else { -0.7 })
            .collect::<Vec<_>>(),
    ];
    let result = compute_third_derivatives(
        &system,
        &model,
        &electronic,
        ThirdDerivativeOptions::electronic_only(),
        &ThirdDerivativeRequest::ModeContractions {
            vectors: vectors.clone(),
        },
    )
    .unwrap();
    assert_eq!(result.mode_contractions.len(), vectors.len());
    let mut worst = 0.0_f64;
    for (m, vector) in vectors.iter().enumerate() {
        for a in 0..ndim {
            for b in 0..ndim {
                let mut acc = 0.0;
                for (c, &vc) in vector.iter().enumerate() {
                    acc += packed[third_index(ndim, a, b, c)] * vc;
                }
                worst = worst.max((acc - result.mode_contractions[m][(a, b)]).abs());
            }
        }
    }
    println!("electronic mode contraction vs full tensor: {worst:.3e}");
    assert!(worst < 1.0e-10, "mode contraction deviates by {worst:.3e}");
}

// ---------------------------------------------------------------------------
// Guards
// ---------------------------------------------------------------------------

#[test]
fn lattice_input_is_rejected() {
    let system = water();
    let model = test_model();
    let electronic = scc_only_reference(&system, &model);
    let mut periodic = system.clone();
    periodic.lattice = Some(
        Lattice::new(
            Mat3::from_columns(
                Vec3::new(12.0, 0.0, 0.0),
                Vec3::new(0.0, 12.0, 0.0),
                Vec3::new(0.0, 0.0, 12.0),
            ),
            [true, true, true],
        )
        .unwrap(),
    );
    let err = compute_third_derivatives(
        &periodic,
        &model,
        &electronic,
        ThirdDerivativeOptions::electronic_only(),
        &ThirdDerivativeRequest::FullTensor,
    )
    .unwrap_err();
    assert!(
        format!("{err}").contains("molecular only"),
        "unexpected lattice error: {err}"
    );
}

#[test]
fn staged_terms_are_rejected() {
    let system = h2();
    let model = test_model();
    let electronic = scc_only_reference(&system, &model);
    for (label, options, expect) in [
        (
            // The response block completes the fixed-density + frozen-gamma
            // blocks; asking for it WITHOUT them is a coherent-tensor error
            // (the combination would be the third derivative of nothing).
            "response without its base blocks",
            ElectronicThirdDerivativeOptions {
                include_response: true,
                include_fixed_density: false,
                ..ElectronicThirdDerivativeOptions::default()
            },
            "third derivative of nothing",
        ),
        (
            // include_aes (the frozen-multipole AES block) is implemented and
            // accepted separately in `aes3::tests`; only the D4 flag still
            // carries a coherence guard here.
            "D4",
            ElectronicThirdDerivativeOptions {
                include_d4: true,
                ..ElectronicThirdDerivativeOptions::default()
            },
            "the 2n+1 response assembly",
        ),
    ] {
        let err = compute_third_derivatives(
            &system,
            &model,
            &electronic,
            ThirdDerivativeOptions {
                include_classical: false,
                include_electronic: true,
                electronic: options,
                ..ThirdDerivativeOptions::all_available()
            },
            &ThirdDerivativeRequest::FullTensor,
        )
        .unwrap_err();
        assert!(
            format!("{err}").contains(expect),
            "{label}: unexpected staged-term error: {err}"
        );
    }
}

#[test]
fn fractional_occupations_are_rejected() {
    let system = h2();
    let model = test_model();
    let mut electronic = scc_only_reference(&system, &model);
    electronic.occupations[0] = 1.75;
    let err = compute_third_derivatives(
        &system,
        &model,
        &electronic,
        ThirdDerivativeOptions::electronic_only(),
        &ThirdDerivativeRequest::FullTensor,
    )
    .unwrap_err();
    assert!(
        format!("{err}").contains("integer occupations"),
        "unexpected occupation error: {err}"
    );
}

#[test]
fn open_shell_and_spin_polarized_references_are_rejected() {
    let system = h2();
    let model = test_model();
    let reference = scc_only_reference(&system, &model);
    for label in ["open shell", "spin polarized"] {
        let mut electronic = reference.clone();
        if label == "open shell" {
            electronic.unpaired_electrons = 1;
        } else {
            electronic.spin_polarization_energy = -1.0e-3;
        }
        let err = compute_third_derivatives(
            &system,
            &model,
            &electronic,
            ThirdDerivativeOptions::electronic_only(),
            &ThirdDerivativeRequest::FullTensor,
        )
        .unwrap_err();
        assert!(
            format!("{err}").contains("closed-shell only"),
            "{label}: unexpected error: {err}"
        );
    }
}

/// The SECOND derivative built from exactly the objects and the chain
/// decomposition the third derivative uses. If this reproduces
/// `direct_pulay_hessian`, every per-pair object and every chain family is
/// right and only the third-order emission can be wrong; if it does not, the
/// discrepancy is structural.
fn fixed_density_hessian_shadow(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    electronic: &ElectronicResult,
) -> Matrix {
    let basis = &electronic.basis;
    let nat = system.atoms.len();
    let ndim = 3 * nat;
    let cn_reference = &electronic.coordination_numbers;
    let potential = crate::native_gradient::native_ao_scalar_potentials(
        system,
        model,
        basis,
        &electronic.shell_charges,
        Some(&electronic.shell_scc_potential),
        &vec![0.0_f64; nat],
        model.cutoffs.scc_short_range,
    )
    .unwrap();
    let cn = cn_data(system, model).unwrap();
    let mut h = vec![0.0_f64; ndim * ndim];
    let mut w_cn = vec![0.0_f64; nat];
    let mut hw = vec![vec![0.0_f64; ndim]; nat];
    let ao_by_atom = ao_indices_by_atom(nat, basis).unwrap();
    for atom in 0..nat {
        for &mu in &ao_by_atom[atom] {
            for &nu in &ao_by_atom[atom] {
                let p = electronic.density[(mu, nu)];
                if p.abs() <= DENSITY_EPS {
                    continue;
                }
                if mu == nu {
                    w_cn[atom] += p * cn_hdiag_slope(basis, mu);
                    continue;
                }
                let s = electronic.integrals.overlap[(mu, nu)];
                let b_value = h0_pair_prefactor(&model.params, basis, mu, nu).unwrap() * s;
                w_cn[atom] +=
                    p * b_value * (cn_hdiag_slope(basis, mu) + cn_hdiag_slope(basis, nu));
            }
        }
    }
    for_each_directed_short_range_pair(system, model.cutoffs.integral, |atom_pair| {
        let a = atom_pair.i;
        let b = atom_pair.j;
        let rmu = system.atoms[a].position;
        let rnu = system.atoms[b].position;
        let slots = pair_slots(a, b);
        for &mu in &ao_by_atom[a] {
            for &nu in &ao_by_atom[b] {
                let p = electronic.density[(mu, nu)];
                let w = electronic.energy_weighted_density[(mu, nu)];
                if p.abs().max(w.abs()) <= DENSITY_EPS {
                    continue;
                }
                let (moments, d_bra, dd_bra, ddd_bra) =
                    contracted_pair_with_third_derivatives(&basis.aos[mu], &basis.aos[nu], rmu, rnu);
                let overlap = overlap_local3(&moments, &d_bra, &dd_bra, &ddd_bra);
                let poly = shell_poly_local3(&model.params, basis, mu, nu, rnu - rmu).unwrap();
                let pref = h0_pair_prefactor(&model.params, basis, mu, nu).unwrap();
                let hsum = ao_hdiag_with_cn(basis, mu, cn_reference).unwrap()
                    + ao_hdiag_with_cn(basis, nu, cn_reference).unwrap();
                let vbar = 0.5 * (potential[mu] + potential[nu]);
                let b_local = poly.mul(&overlap).scale(pref);
                let kernel = b_local.scale(p * hsum).sub(&overlap.scale(p * vbar + w));
                for q in 0..6 {
                    for r in 0..6 {
                        h[slots[q] * ndim + slots[r]] +=
                            slot_sign(q) * slot_sign(r) * kernel.hess[q % 3][r % 3];
                    }
                }
                for (atom, slope) in [(a, cn_hdiag_slope(basis, mu)), (b, cn_hdiag_slope(basis, nu))]
                {
                    if slope.abs() <= TINY {
                        continue;
                    }
                    w_cn[atom] += p * b_local.value * slope;
                    for q in 0..6 {
                        hw[atom][slots[q]] += p * slope * slot_sign(q) * b_local.grad[q % 3];
                    }
                }
            }
        }
        Ok(())
    })
    .unwrap();
    for atom in 0..nat {
        for x in 0..ndim {
            for y in 0..ndim {
                h[x * ndim + y] += hw[atom][x] * cn.grad[atom][y]
                    + cn.grad[atom][x] * hw[atom][y]
                    + w_cn[atom] * cn.hess[atom][x * ndim + y];
            }
        }
    }
    Matrix::from_vec(ndim, ndim, h).unwrap()
}

/// The frozen-density energy this module assembles, evaluated at an arbitrary
/// geometry with the CN following it. This is the function whose second and
/// third derivatives everything here claims to be.
fn frozen_density_energy(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    reference: &ElectronicResult,
) -> f64 {
    let ndim = 3 * system.atoms.len();
    let mut frozen = reference.clone();
    frozen.coordination_numbers = cn_third_derivatives(
        system,
        CoordinationOptions {
            cutoff: model.cutoffs.coordination,
            smooth_width: 0.0,
            steepness: CN_STEEPNESS,
        },
    )
    .unwrap()
    .cn;
    let mut sink =
        crate::third_derivatives::classical::Sink::new(ndim, &ThirdDerivativeRequest::FullTensor)
            .unwrap();
    electronic_third_derivatives(
        system,
        model,
        &frozen,
        ElectronicThirdDerivativeOptions {
            include_scc_gamma: false,
            ..ElectronicThirdDerivativeOptions::default()
        },
        &mut sink,
    )
    .unwrap()
    .fixed_density
}

/// Structural check: the shadow Hessian must reproduce the analytic
/// fixed-density Pulay Hessian.
///
/// **Restricted to H2 and water on purpose.** On the six-atom water dimer
/// `hessian_pulay::direct_pulay_hessian` deviates from the exact second
/// derivative of the very energy it differentiates by 3.3e-6 Eh/bohr^2, and the
/// deviation is `direct_pulay`'s, not this module's - see
/// `hessian_shadow_matches_the_frozen_density_energy_fd`, which arbitrates both
/// against a finite difference of the energy itself. Asserting agreement with
/// `direct_pulay` there would be asserting the bug.
///
/// **UPDATE — the upstream bug is fixed, and the dimer is back in.** The
/// deviation was `cn_h0_hessian_with_density` screening the whole pair on
/// `|S| <= 1e-18`, which also discarded the mixed `b_grad (x) grad CN` term —
/// a term proportional to the overlap GRADIENT, which is perfectly ordinary
/// for an s-p pair whose overlap vanishes by symmetry. The guard now requires
/// both `S` and `dS` to be negligible, and the `b_value` guard gates only its
/// own channel. The water dimer is therefore asserted here as the permanent
/// regression guard for that fix: it is the smallest system in this file that
/// actually contains such pairs (six of them).
#[test]
fn hessian_shadow_matches_the_analytic_direct_pulay_block() {
    for (name, system) in [("h2", h2()), ("water", water()), ("dimer", water_dimer())] {
        let model = test_model();
        let electronic = scc_only_reference(&system, &model);
        // Zeroing every `kcn_raw` makes `cn_h0_hessian_with_density` return
        // early for every pair, so `direct_pulay_hessian` reduces to the pure
        // AO/Pulay accumulation: this splits the AO block from the CN chain.
        let mut no_cn = electronic.clone();
        for ao in no_cn.basis.aos.iter_mut() {
            ao.kcn_raw = Some(0.0);
        }
        for (label, probe) in [("AO-only", &no_cn), ("AO+CN chain", &electronic)] {
            let shadow = fixed_density_hessian_shadow(&system, &model, probe);
            let reference = direct_pulay_hessian(
                &system,
                &model,
                probe,
                false,
                false,
                IntegralOptions {
                    cutoff: model.cutoffs.integral,
                    screening_threshold: 0.0,
                },
            )
            .unwrap();
            let ndim = 3 * system.atoms.len();
            let mut worst = 0.0_f64;
            for a in 0..ndim {
                for b in 0..ndim {
                    worst = worst.max((shadow[(a, b)] - reference[(a, b)]).abs());
                }
            }
            println!("{name} {label} shadow vs direct_pulay: {worst:.3e}");
            assert!(
                worst < 1.0e-10,
                "{name} {label}: shadow Hessian deviates by {worst:.3e}"
            );
        }
    }
}

/// Arbiter for the second derivative: the frozen-density ENERGY, finite
/// differenced twice. This is the only oracle in this file that does not go
/// through another analytic derivative, so it is what decides who is right when
/// the shadow and `direct_pulay_hessian` disagree.
///
/// **History, with root cause.** This test was written when the two disagreed.
/// On H2 and water the shadow, `direct_pulay_hessian` and the energy FD all
/// agreed (5.7e-9 / 6.8e-9, FD-limited), but on the six-atom water dimer the
/// shadow stayed FD-limited (1.2e-8) while `direct_pulay_hessian` was off by
/// 3.3e-6 Eh/bohr^2.
///
/// The deviation was entirely inside
/// `hessian_pulay::cn_h0_hessian_with_density` (zeroing every `kcn_raw` brought
/// the two to 2.9e-15) and sat in the `b_grad (x) grad(CN)` family: solving the
/// difference for the implied `b_grad` weight reproduced it to 2.8e-15 and the
/// implied weight was exactly one AO pair's gradient, antisymmetric between the
/// pair's two atoms.
///
/// The cause was the `if overlap.abs() <= 1.0e-18 { return }` gate in that
/// function. It is right for the `cn_hess_scale` term (proportional to
/// `b_value = pref poly S`) but it also discarded the `b_grad (x) grad(CN)`
/// term, which is proportional to the overlap GRADIENT. On this geometry six AO
/// pairs have `S = 0` by symmetry - an s-p pair whose separation has an
/// exactly-zero component along the p axis - with gradients up to 0.23; see
/// `vanishing_overlap_pairs_still_carry_a_cn_chain_gradient`. (One of them has
/// `|S| = 3.5e-19`, i.e. pure roundoff straddling the threshold, which is why
/// the per-atom pattern looked erratic.) The guard now requires BOTH `S` and
/// `dS` to be negligible, and the `b_value` guard gates only its own channel.
///
/// Both sides are asserted now. `direct_pulay`'s deviation used to be printed
/// rather than pinned precisely so that fixing it upstream would not turn this
/// test red; it is fixed, so pinning it is what keeps it fixed. The 1e-6
/// threshold is deliberately below the 3.3e-6 the bug produced and far above
/// the ~1e-8 FD floor at this step, so it discriminates the regression from
/// truncation.
#[test]
fn hessian_shadow_matches_the_frozen_density_energy_fd() {
    for (name, system) in [("h2", h2()), ("water", water()), ("dimer", water_dimer())] {
        let model = test_model();
        let electronic = scc_only_reference(&system, &model);
        let ndim = 3 * system.atoms.len();
        let shift = |x: usize, dx: f64, y: usize, dy: f64| -> PeriodicSystem {
            displaced(&displaced(&system, x, dx), y, dy)
        };
        let h = 2.0e-4;
        let shadow = fixed_density_hessian_shadow(&system, &model, &electronic);
        let reference = direct_pulay_hessian(
            &system,
            &model,
            &electronic,
            false,
            false,
            IntegralOptions {
                cutoff: model.cutoffs.integral,
                screening_threshold: 0.0,
            },
        )
        .unwrap();
        let mut worst_shadow = 0.0_f64;
        let mut worst_reference = 0.0_f64;
        for x in 0..ndim {
            for y in x..ndim {
                let fd = (frozen_density_energy(&shift(x, h, y, h), &model, &electronic)
                    - frozen_density_energy(&shift(x, h, y, -h), &model, &electronic)
                    - frozen_density_energy(&shift(x, -h, y, h), &model, &electronic)
                    + frozen_density_energy(&shift(x, -h, y, -h), &model, &electronic))
                    / (4.0 * h * h);
                worst_shadow = worst_shadow.max((shadow[(x, y)] - fd).abs());
                worst_reference = worst_reference.max((reference[(x, y)] - fd).abs());
            }
        }
        println!(
            "{name} energy-FD arbiter: shadow {worst_shadow:.3e}, \
             direct_pulay {worst_reference:.3e}"
        );
        assert!(
            worst_shadow < 1.0e-6,
            "{name}: the shadow Hessian is not the second derivative of the frozen-density \
             energy ({worst_shadow:.3e})"
        );
        assert!(
            worst_reference < 1.0e-6,
            "{name}: hessian_pulay::direct_pulay_hessian is not the second derivative of the \
             frozen-density energy ({worst_reference:.3e}) - see this test's doc comment for the \
             CN cross-term guard that produced exactly this signature at 3.3e-6"
        );
    }
}

/// The CN gradients/Hessians this module builds must be the very ones the
/// analytic Hessian's H0 CN chain differentiates.
#[test]
fn cn_chain_data_matches_the_hessian_jets() {
    for (name, system) in [("h2", h2()), ("water", water()), ("dimer", water_dimer())] {
        let model = test_model();
        let nat = system.atoms.len();
        let ndim = 3 * nat;
        let mine = cn_data(&system, &model).unwrap();
        let coords = crate::hessian::jet_positions_for_tests(&system);
        let jets = crate::hessian::cn_jets_for_tests(
            &model.params,
            &system,
            &coords,
            model.cutoffs.coordination,
            0.0,
            CN_STEEPNESS,
        )
        .unwrap();
        let mut worst_grad = 0.0_f64;
        let mut worst_hess = (0usize, 0usize, 0usize, 0.0_f64);
        for atom in 0..nat {
            for x in 0..ndim {
                worst_grad = worst_grad.max((mine.grad[atom][x] - jets[atom].grad[x]).abs());
                for y in 0..ndim {
                    let d = (mine.hess[atom][x * ndim + y] - jets[atom].hess[x * ndim + y]).abs();
                    if d > worst_hess.3 {
                        worst_hess = (atom, x, y, d);
                    }
                }
            }
        }
        println!(
            "{name} cn_data vs hessian jets: grad {worst_grad:.3e}, hess {:.3e} \
             at atom {} ({},{}) mine {:.9e} jet {:.9e}",
            worst_hess.3,
            worst_hess.0,
            worst_hess.1,
            worst_hess.2,
            mine.hess[worst_hess.0][worst_hess.1 * ndim + worst_hess.2],
            jets[worst_hess.0].hess[worst_hess.1 * ndim + worst_hess.2]
        );
        assert!(worst_grad < 1.0e-12, "{name}: CN gradient {worst_grad:.3e}");
        assert!(worst_hess.3 < 1.0e-12, "{name}: CN Hessian {:.3e}", worst_hess.3);
    }
}

/// Root-cause regression guard for the `direct_pulay_hessian` deviation that
/// `hessian_shadow_matches_the_frozen_density_energy_fd` once arbitrated.
///
/// `hessian_pulay::cn_h0_hessian_with_density` used to early-return on
/// `if overlap.abs() <= 1.0e-18`. That gate is right for its `cn_hess_scale`
/// term (which is proportional to `b_value = pref poly S`), but it also
/// discarded the `b_grad (x) grad(CN)` term, which is proportional to the
/// overlap GRADIENT. An s-p AO pair whose interatomic separation has an
/// exactly-zero component along the p axis has `S = 0` by symmetry and a
/// perfectly ordinary `dS`, so that pair's whole CN cross term was dropped.
/// The guard now requires BOTH `S` and `dS` to be negligible, and the
/// `b_value` guard gates only its own channel.
///
/// This module applies no such gate at all, which is why its shadow was the
/// exact second derivative of the energy while `direct_pulay_hessian` was not.
/// This test does not re-check the fix - its siblings do that numerically. It
/// asserts the CONFIGURATION still exists on the dimer, i.e. that those
/// siblings are still exercising the case at all, and prints the pairs. If this
/// ever fires, the dimer geometry has drifted and the FD tests above have
/// quietly stopped covering the bug they were written for.
#[test]
fn vanishing_overlap_pairs_still_carry_a_cn_chain_gradient() {
    use crate::integrals::contracted_pair_with_derivatives;
    let system = water_dimer();
    let model = test_model();
    let electronic = scc_only_reference(&system, &model);
    let basis = &electronic.basis;
    let mut found = Vec::new();
    for mu in 0..basis.len() {
        for nu in 0..basis.len() {
            let a = basis.aos[mu].atom_index;
            let b = basis.aos[nu].atom_index;
            if a == b {
                continue;
            }
            let (moments, d_bra, _) = contracted_pair_with_derivatives(
                &basis.aos[mu],
                &basis.aos[nu],
                system.atoms[a].position,
                system.atoms[b].position,
            );
            if moments[0].abs() <= 1.0e-18 && d_bra[0].norm() > 1.0e-10 {
                found.push(format!(
                    "AO({mu},{nu}) atoms({a},{b}) |S| {:.2e} |dS| {:.3e}",
                    moments[0].abs(),
                    d_bra[0].norm()
                ));
            }
        }
    }
    println!(
        "dimer AO pairs with a symmetry-vanishing overlap but a live gradient: {}",
        found.len()
    );
    for f in &found {
        println!("  {f}");
    }
    assert!(
        !found.is_empty(),
        "the water dimer geometry no longer produces a symmetry-vanishing overlap with a live \
         gradient, so the sibling FD tests no longer cover the case that separates this \
         module from hessian_pulay::cn_h0_hessian_with_density"
    );
}

/// The dense CN gradients and Hessians this module feeds the H0 chain must be
/// the derivatives of the energy-path coordination number, on every system.
#[test]
fn cn_chain_data_matches_the_energy_path() {
    use crate::coordination::coordination_with_derivatives;
    for (name, system) in [("h2", h2()), ("water", water()), ("dimer", water_dimer())] {
        let model = test_model();
        let nat = system.atoms.len();
        let ndim = 3 * nat;
        let options = CoordinationOptions {
            cutoff: model.cutoffs.coordination,
            smooth_width: 0.0,
            steepness: CN_STEEPNESS,
        };
        let mine = cn_data(&system, &model).unwrap();
        // Analytic energy-path gradient, assembled exactly as
        // `hessian::cphf_cn_h0_cartesian_derivatives` does.
        let energy_grad = |s: &PeriodicSystem| -> Vec<Vec<f64>> {
            let deriv = coordination_with_derivatives(s, options).unwrap();
            let mut out = vec![vec![0.0_f64; ndim]; nat];
            for pair in &deriv.pairs {
                if pair.i == pair.j {
                    continue;
                }
                let r = pair.r_ij.norm();
                if r <= 1.0e-12 {
                    continue;
                }
                let d = (pair.r_ij * (pair.dcn_dr / r)).to_array();
                for (axis, &c) in d.iter().enumerate() {
                    out[pair.i][3 * pair.i + axis] -= c;
                    out[pair.i][3 * pair.j + axis] += c;
                    out[pair.j][3 * pair.i + axis] -= c;
                    out[pair.j][3 * pair.j + axis] += c;
                }
            }
            out
        };
        let reference = energy_grad(&system);
        let mut worst_grad = 0.0_f64;
        for atom in 0..nat {
            for c in 0..ndim {
                worst_grad = worst_grad.max((mine.grad[atom][c] - reference[atom][c]).abs());
            }
        }
        let step = 1.0e-4;
        let mut worst_hess = (0usize, 0usize, 0usize, 0.0_f64);
        for c in 0..ndim {
            let plus = energy_grad(&displaced(&system, c, step));
            let minus = energy_grad(&displaced(&system, c, -step));
            for atom in 0..nat {
                for x in 0..ndim {
                    let fd = (plus[atom][x] - minus[atom][x]) / (2.0 * step);
                    let d = (mine.hess[atom][x * ndim + c] - fd).abs();
                    if d > worst_hess.3 {
                        worst_hess = (atom, x, c, d);
                    }
                }
            }
        }
        println!(
            "{name} CN chain: grad {worst_grad:.3e}, hess {:.3e} at atom {} ({},{})",
            worst_hess.3, worst_hess.0, worst_hess.1, worst_hess.2
        );
        assert!(worst_grad < 1.0e-12, "{name}: CN gradient {worst_grad:.3e}");
        assert!(worst_hess.3 < 1.0e-6, "{name}: CN Hessian {:.3e}", worst_hess.3);
    }
}

/// Per-block bisection on the six-atom water dimer: each block against its OWN
/// analytic Hessian, so a deviation is attributable to one term family instead
/// of the total.
///
/// The AO/Pulay block is differenced against `hessian_pulay::direct_pulay_hessian`
/// itself - the production object this module's tensor must be the derivative of.
///
/// That was not always possible. This oracle used to be the module's own shadow
/// Hessian, because on this system `direct_pulay_hessian` was itself off by
/// 3.3e-6 Eh/bohr^2 from the exact second derivative of the energy it
/// differentiates: `cn_h0_hessian_with_density` screened whole AO pairs on
/// `|S| <= 1e-18`, which also discarded the mixed `b_grad (x) grad CN` term - a
/// term proportional to the overlap GRADIENT, ordinary for an s-p pair whose
/// overlap vanishes by symmetry (six such pairs exist here). With that guard
/// split the two agree to 2.9e-15, so differencing the production object costs
/// nothing and puts it back under test. The shell-IES block keeps its own
/// independent analytic Hessian.
#[test]
fn water_dimer_blocks_match_their_own_fd_oracles() {
    let system = water_dimer();
    let model = test_model();
    let electronic = scc_only_reference(&system, &model);
    assert!(electronic.converged);
    let ndim = 3 * system.atoms.len();
    let refresh = |s: &PeriodicSystem| -> ElectronicResult {
        let mut frozen = electronic.clone();
        frozen.coordination_numbers = cn_third_derivatives(
            s,
            CoordinationOptions {
                cutoff: model.cutoffs.coordination,
                smooth_width: 0.0,
                steepness: CN_STEEPNESS,
            },
        )
        .unwrap()
        .cn;
        frozen
    };

    // Block 1: the AO Pulay + H0 CN chain.
    let pulay = block_tensor(
        &system,
        &model,
        &electronic,
        ElectronicThirdDerivativeOptions {
            include_scc_gamma: false,
            ..ElectronicThirdDerivativeOptions::default()
        },
    );
    let (five, three) = fd_third(&system, 1.0e-4, |s| {
        direct_pulay_hessian(
            s,
            &model,
            &refresh(s),
            false,
            false,
            IntegralOptions {
                cutoff: model.cutoffs.integral,
                screening_threshold: 0.0,
            },
        )
        .unwrap()
    });
    report_block("dimer AO/Pulay + CN chain", &pulay, ndim, &five, &three);

    // Block 2: the frozen-charge shell IES gamma.
    let ies = block_tensor(
        &system,
        &model,
        &electronic,
        ElectronicThirdDerivativeOptions {
            include_fixed_density: false,
            ..ElectronicThirdDerivativeOptions::default()
        },
    );
    let (five, three) = fd_third(&system, 1.0e-4, |s| {
        shell_resolved_ies_hessian(s, &model, &electronic.basis, &electronic.shell_charges)
            .unwrap()
            .1
    });
    report_block("dimer shell-IES", &ies, ndim, &five, &three);
}

fn block_tensor(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    electronic: &ElectronicResult,
    options: ElectronicThirdDerivativeOptions,
) -> Vec<f64> {
    compute_third_derivatives(
        system,
        model,
        electronic,
        ThirdDerivativeOptions {
            include_classical: false,
            include_electronic: true,
            electronic: options,
            ..ThirdDerivativeOptions::all_available()
        },
        &ThirdDerivativeRequest::FullTensor,
    )
    .unwrap()
    .tensor
    .unwrap()
}

fn report_block(name: &str, packed: &[f64], ndim: usize, five: &[f64], three: &[f64]) {
    let e5 = max_diff(packed, ndim, five);
    let e3 = max_diff(packed, ndim, three);
    let mut worst = (0usize, 0usize, 0usize, 0.0_f64);
    for a in 0..ndim {
        for b in 0..ndim {
            for c in 0..ndim {
                let d = (packed[third_index(ndim, a, b, c)] - five[(a * ndim + b) * ndim + c]).abs();
                if d > worst.3 {
                    worst = (a, b, c, d);
                }
            }
        }
    }
    println!(
        "{name}: 5pt {e5:.3e} 3pt {e3:.3e} worst at ({},{},{}) analytic {:.9e} fd {:.9e}",
        worst.0,
        worst.1,
        worst.2,
        packed[third_index(ndim, worst.0, worst.1, worst.2)],
        five[(worst.0 * ndim + worst.1) * ndim + worst.2]
    );
    assert!(e5 < 1.0e-6, "{name}: {e5:.3e}");
}

// ---------------------------------------------------------------------------
// 2n+1 response acceptance: the FULL electronic + repulsion E^xyz against the
// central FD of the FULL analytic (relaxed, CPHF-response) Hessian.
// ---------------------------------------------------------------------------

/// CPHF controls of every relaxed-Hessian FD oracle here. The Hessian's own
/// default (`HESSIAN_CPHF_DEFAULTS`, tol 1e-8) leaves amplitude residue that
/// the FD stencil AMPLIFIES by `1/h`, which on the soft intermolecular modes
/// of the water dimer dominates the truncation error: the SCC-only dimer
/// five-point residual MEASURES 2.155e-7 at tol 1e-8 and 9.604e-10 at tol
/// 1e-10 — same geometry, same stencil, same step, and the three-point value
/// is 5.362e-6 either way, so the stencil itself did not change. The
/// historically recorded "~2.2e-7 dimer FD floor" was therefore a
/// solver-convergence floor of the ORACLE, not an `h^4` truncation floor. The
/// analytic side runs its own CPHF at 1e-10 (`cphf3`), so matching it here is
/// what makes the two comparable.
const FD_ORACLE_CPHF: crate::cphf::CphfOptions = crate::cphf::CphfOptions {
    tol: 1.0e-10,
    max_iter: 300,
};

/// The full analytic Hessian (direct Pulay + fixed-charge SCC + CPHF
/// response, D4/AES off) at an arbitrary geometry, from a fresh SCF.
fn relaxed_hessian(system: &PeriodicSystem, model: &Gfn2PbcModel) -> Matrix {
    let mut options = ElectronicOptions::default();
    options.enable_d4 = false;
    options.enable_d4_atm = false;
    options.enable_aes_scf = false;
    options.charge_tolerance = 1.0e-12;
    let electronic = run_electronic_core(system, model, options.clone()).unwrap();
    let hessian_options = crate::hessian::HessianOptions {
        include_fixed_charge: true,
        include_d4: false,
        include_aes_frozen: false,
        include_cphf_response: true,
        include_direct_pulay: true,
        electronic_options: Some(options),
        cphf: FD_ORACLE_CPHF,
        ..crate::hessian::HessianOptions::default()
    };
    let result =
        crate::hessian::compute_hessian(system, model, &electronic, hessian_options).unwrap();
    assert!(matches!(
        result.mode_used,
        crate::hessian::HessianMode::Analytic
    ));
    result.hessian
}

/// CN-off bisect probe (run explicitly): with every `kcn` of the probe system
/// zeroed the whole H0 coordination-number machinery becomes a no-op, so a
/// residual that COLLAPSES pins the acceptance defect to the CN-coupled
/// response terms and a residual that SURVIVES proves a second, CN-free
/// defect. (`relaxed_hessian`/`compute_third_derivatives` both consume the
/// model, so one modified parameter set steers analytic and FD sides alike.)
#[test]
#[ignore = "defect-isolation diagnostic for the in-progress 2n+1 response assembly"]
fn response_third_cn_off_bisect_h2() {
    let mut params = Gfn2Parameters::from_file(param_path()).unwrap();
    params.set_element_value(1, "kcnS", 0, 0.0).unwrap();
    let model = Gfn2PbcModel::new(params);
    assert_response_third_matches_hessian_fd_with_model("h2-kcn0", &h2(), &model);
}

/// THE 2n+1 acceptance: `E^xyz` with the response cross terms enabled must be
/// the derivative of the full relaxed analytic Hessian (SCC-only terms) to
/// the FD truncation floor. Five-point central rule, with the three-point
/// value printed so the truncation floor stays visible.
fn assert_response_third_matches_hessian_fd(name: &str, system: &PeriodicSystem) {
    let model = test_model();
    assert_response_third_matches_hessian_fd_with_model(name, system, &model);
}

fn assert_response_third_matches_hessian_fd_with_model(
    name: &str,
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
) {
    let model = model.clone();
    let mut options = ElectronicOptions::default();
    options.enable_d4 = false;
    options.enable_d4_atm = false;
    options.enable_aes_scf = false;
    options.charge_tolerance = 1.0e-12;
    let electronic = run_electronic_core(system, &model, options).unwrap();
    let ndim = 3 * system.atoms.len();
    let mut third_options = ThirdDerivativeOptions::all_available();
    third_options.electronic.include_response = true;
    let result = compute_third_derivatives(
        system,
        &model,
        &electronic,
        third_options,
        &ThirdDerivativeRequest::FullTensor,
    )
    .unwrap();
    let packed = result.tensor.as_ref().unwrap();
    let step = 1.0e-3;
    let mut worst5 = 0.0_f64;
    let mut worst3 = 0.0_f64;
    let mut worst_at = (0usize, 0usize, 0usize);
    for z in 0..ndim {
        let h_p1 = relaxed_hessian(&displaced(system, z, step), &model);
        let h_m1 = relaxed_hessian(&displaced(system, z, -step), &model);
        let h_p2 = relaxed_hessian(&displaced(system, z, 2.0 * step), &model);
        let h_m2 = relaxed_hessian(&displaced(system, z, -2.0 * step), &model);
        for x in 0..ndim {
            for y in 0..ndim {
                let five = (8.0 * (h_p1[(x, y)] - h_m1[(x, y)])
                    - (h_p2[(x, y)] - h_m2[(x, y)]))
                    / (12.0 * step);
                let three = (h_p1[(x, y)] - h_m1[(x, y)]) / (2.0 * step);
                let analytic = packed[third_index(ndim, x, y, z)];
                let d5 = (analytic - five).abs();
                if d5 > worst5 {
                    worst5 = d5;
                    worst_at = (x, y, z);
                }
                worst3 = worst3.max((analytic - three).abs());
            }
        }
    }
    println!(
        "{name}: response E^xyz vs relaxed-Hessian FD: five-point {worst5:.3e} \
         (three-point {worst3:.3e}) at ({}, {}, {})",
        worst_at.0, worst_at.1, worst_at.2
    );
    assert!(worst5 < 1.0e-6, "{name}: {worst5:.3e}");
}

#[test]
fn response_third_matches_relaxed_hessian_fd_h2() {
    assert_response_third_matches_hessian_fd("h2", &h2());
}


#[test]
fn response_third_matches_relaxed_hessian_fd_water() {
    assert_response_third_matches_hessian_fd("water", &water());
}

/// D4 charge-response acceptance (pair-only stage): with D4 enabled in the
/// SCC (three-body ATM OFF — its charge response is staged), the tensor
/// [classical repulsion + frozen-q D4 + electronic fixed/gamma/response with
/// include_d4] must be the derivative of the full relaxed analytic Hessian
/// with D4.
fn assert_d4_response_third_matches_hessian_fd(name: &str, system: &PeriodicSystem) {
    assert_d4_response_third_matches_hessian_fd_with(name, system, &test_model(), false, 1.0e-6);
}

/// [`assert_d4_response_third_matches_hessian_fd`] with the three-body (ATM)
/// term selectable and the model injectable.
///
/// `atm` sets BOTH the reference SCF's `enable_d4_atm` and the classical
/// third-derivative block's `atm_enabled`. The analytic Hessian's own
/// frozen-charge D4 block always runs with `default_d4_options_from_system`
/// (three-body ON), and its CPHF kernel / D4 potential derivatives always
/// carry the three-body term as well, so `atm = true` is the term selection
/// that makes THIS tensor the exact derivative of THAT Hessian.
fn assert_d4_response_third_matches_hessian_fd_with(
    name: &str,
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    atm: bool,
    gate: f64,
) -> (f64, f64) {
    let model = model.clone();
    let mut options = ElectronicOptions::default();
    options.enable_d4 = true;
    options.enable_d4_atm = atm;
    options.enable_aes_scf = false;
    options.charge_tolerance = 1.0e-12;
    let electronic = run_electronic_core(system, &model, options.clone()).unwrap();
    assert!(electronic.converged, "{name}: reference SCF did not converge");
    let ndim = 3 * system.atoms.len();
    let mut third_options = ThirdDerivativeOptions::all_available();
    third_options.electronic.include_response = true;
    third_options.electronic.include_d4 = true;
    third_options.classical.include_d4 = true;
    third_options.classical.d4 = {
        let mut d4 = crate::dispersion::default_d4_options_from_system(system);
        d4.enabled = true;
        d4.native_reference_enabled = true;
        d4.atm_enabled = atm;
        d4
    };
    let result = compute_third_derivatives(
        system,
        &model,
        &electronic,
        third_options,
        &ThirdDerivativeRequest::FullTensor,
    )
    .unwrap();
    let packed = result.tensor.as_ref().unwrap();
    if atm {
        // How much three-body content this tensor carries at all: the same
        // assembly with the FROZEN-charge three-body block switched off, on
        // the SAME reference. It is the scale the residual below has to be
        // read against — with `s9` amplified it is what turns the gate into a
        // relative-error statement about the three-body classes.
        let mut frozen_off = third_options;
        frozen_off.classical.d4.atm_enabled = false;
        let other = compute_third_derivatives(
            system,
            &model,
            &electronic,
            frozen_off,
            &ThirdDerivativeRequest::FullTensor,
        )
        .unwrap();
        let reference = other.tensor.as_ref().unwrap();
        let content = packed
            .iter()
            .zip(reference.iter())
            .fold(0.0_f64, |acc, (a, b)| acc.max((a - b).abs()));
        println!("{name}: frozen three-body content of E^xyz: {content:.3e}");
    }
    let relaxed = |sys: &PeriodicSystem| -> Matrix {
        let electronic = run_electronic_core(sys, &model, options.clone()).unwrap();
        let hessian_options = crate::hessian::HessianOptions {
            include_fixed_charge: true,
            include_d4: true,
            include_aes_frozen: false,
            include_cphf_response: true,
            include_direct_pulay: true,
            electronic_options: Some(options.clone()),
            cphf: FD_ORACLE_CPHF,
            ..crate::hessian::HessianOptions::default()
        };
        crate::hessian::compute_hessian(sys, &model, &electronic, hessian_options)
            .unwrap()
            .hessian
    };
    let step = 1.0e-3;
    let mut worst5 = 0.0_f64;
    let mut worst3 = 0.0_f64;
    let mut worst_at = (0usize, 0usize, 0usize);
    for z in 0..ndim {
        let h_p1 = relaxed(&displaced(system, z, step));
        let h_m1 = relaxed(&displaced(system, z, -step));
        let h_p2 = relaxed(&displaced(system, z, 2.0 * step));
        let h_m2 = relaxed(&displaced(system, z, -2.0 * step));
        for x in 0..ndim {
            for y in 0..ndim {
                let five = (8.0 * (h_p1[(x, y)] - h_m1[(x, y)])
                    - (h_p2[(x, y)] - h_m2[(x, y)]))
                    / (12.0 * step);
                let three = (h_p1[(x, y)] - h_m1[(x, y)]) / (2.0 * step);
                let analytic = packed[third_index(ndim, x, y, z)];
                let d5 = (analytic - five).abs();
                if d5 > worst5 {
                    worst5 = d5;
                    worst_at = (x, y, z);
                }
                worst3 = worst3.max((analytic - three).abs());
            }
        }
    }
    println!(
        "{name}: D4 response E^xyz vs relaxed-Hessian FD: five-point {worst5:.3e} \
         (three-point {worst3:.3e}) at ({}, {}, {})",
        worst_at.0, worst_at.1, worst_at.2
    );
    assert!(worst5 < gate, "{name}: {worst5:.3e}");
    (worst5, worst3)
}

#[test]
fn d4_response_third_matches_relaxed_hessian_fd_water() {
    assert_d4_response_third_matches_hessian_fd("water-d4", &water());
}

/// Two fragments put the D4 pair term to real work (inter-fragment
/// dispersion, a genuine charge separation and a CN network).
#[test]
fn d4_response_third_matches_relaxed_hessian_fd_water_dimer() {
    assert_d4_response_third_matches_hessian_fd("water-dimer-d4", &water_dimer());
}

/// THE three-body acceptance: the SAME comparison with the DFT-D4 ATM term
/// enabled everywhere — reference SCF (`enable_d4_atm = true`), classical
/// frozen-charge block (`atm_enabled = true`) and, through `include_d4`, the
/// ATM CHARGE-RESPONSE classes (V-fold, K-fold, K'). Nothing about the D4
/// sector is staged any more, so this is the term selection the relaxed
/// analytic Hessian with D4 actually evaluates.
#[test]
fn d4_atm_response_third_matches_relaxed_hessian_fd_water() {
    assert_d4_response_third_matches_hessian_fd_with(
        "water-d4-atm",
        &water(),
        &test_model(),
        true,
        1.0e-6,
    );
}

/// The dimer version: two fragments, a real charge separation, and — unlike
/// water, whose single triple is deep inside the ATM damping — triples whose
/// three distances are long enough for the three-body term to survive.
#[test]
fn d4_atm_response_third_matches_relaxed_hessian_fd_water_dimer() {
    assert_d4_response_third_matches_hessian_fd_with(
        "water-dimer-d4-atm",
        &water_dimer(),
        &test_model(),
        true,
        1.0e-6,
    );
}

/// Sensitivity guard for the three-body charge response.
///
/// At the GFN2 value of `s9` the ATM term is small enough that the acceptance
/// tests above would stay green even if the charge-response classes were
/// missing entirely: the ATM damping `(r0_ij r0_ik r0_jk / r_ij r_ik r_jk)^alp3`
/// crushes every triple that contains a bonded distance. `s9` multiplies the
/// WHOLE three-body term linearly, so scaling it up scales the ATM classes —
/// and any error in them — while leaving the SCC/D4-pair FD floor where it is.
/// A missing or misrouted ATM class shows up as a residual that scales with
/// `s9`; a correct one keeps the residual at the FD floor.
///
/// [`d4_atm_response_third_scale_probe`] prints the residual at several
/// amplifications, which is how the gate below was set.
#[test]
fn d4_atm_response_third_survives_amplified_s9() {
    let mut params = Gfn2Parameters::from_file(param_path()).unwrap();
    let s9 = params.required_global("s9").unwrap();
    params.set_global("s9", 1.0e4 * s9);
    let model = Gfn2PbcModel::new(params);
    assert_d4_response_third_matches_hessian_fd_with(
        "water-dimer-d4-atm-s9x1e4",
        &water_dimer(),
        &model,
        true,
        1.0e-6,
    );
}

/// Run explicitly: the amplification sweep behind
/// [`d4_atm_response_third_survives_amplified_s9`]. A residual that grows
/// LINEARLY with the amplification is a missing/incorrect ATM class; one that
/// stays flat is the FD floor.
#[test]
#[ignore = "diagnostic sweep for the D4 three-body charge response"]
fn d4_atm_response_third_scale_probe() {
    for amp in [1.0_f64, 1.0e2, 1.0e4] {
        let mut params = Gfn2Parameters::from_file(param_path()).unwrap();
        let s9 = params.required_global("s9").unwrap();
        params.set_global("s9", amp * s9);
        let model = Gfn2PbcModel::new(params);
        let (five, three) = assert_d4_response_third_matches_hessian_fd_with(
            &format!("water-dimer-d4-atm-s9x{amp:.0e}"),
            &water_dimer(),
            &model,
            true,
            f64::INFINITY,
        );
        println!("s9 x {amp:.0e}: five-point {five:.3e} three-point {three:.3e}");
    }
}

/// SCC-only dimer baseline: pins the dimer's OWN five-point FD floor, so the
/// D4 and AES variants' residuals can be read against it instead of against
/// zero. MEASURED 9.604e-10 (three-point 5.362e-6) with the oracle CPHF at
/// `FD_ORACLE_CPHF`; the same comparison measures 2.155e-7 at the Hessian's
/// default 1e-8, which is where the historically recorded "~2.2e-7 dimer FD
/// floor" came from — see [`FD_ORACLE_CPHF`].
#[test]
fn response_third_matches_relaxed_hessian_fd_water_dimer() {
    assert_response_third_matches_hessian_fd("water-dimer", &water_dimer());
}

// ---------------------------------------------------------------------------
// AES moment-response acceptance (stage S2)
// ---------------------------------------------------------------------------

/// SCF settings of the AES-enabled reference: AES on, D4 off, tight charge
/// tolerance and the extra polish the analytic Hessian's own AES regression
/// fixtures use (`src/hessian/tests.rs`) — the CPHF context and the FD oracle
/// must both sit on a fully converged AES state.
fn aes_reference_options() -> ElectronicOptions {
    let mut options = ElectronicOptions::default();
    options.enable_d4 = false;
    options.enable_d4_atm = false;
    options.enable_aes_scf = true;
    options.charge_tolerance = 1.0e-12;
    options.final_polish_iterations = 40;
    options.max_scf = 500;
    options
}

/// THE AES acceptance: with AES ENABLED in the reference SCF, the full
/// `E^xyz` — classical repulsion + electronic fixed density + frozen gamma +
/// the `2n+1` response cross terms + `include_aes` (frozen multipole block
/// AND the moment-response cross terms of `aes_response3`) — must be the
/// derivative of the FULL relaxed analytic Hessian WITH AES.
///
/// Five-point central rule; the three-point value is printed next to it so the
/// FD truncation floor stays visible.
fn assert_aes_response_third_matches_hessian_fd(name: &str, system: &PeriodicSystem, gate: f64) {
    let model = test_model();
    let options = aes_reference_options();
    let electronic = run_electronic_core(system, &model, options.clone()).unwrap();
    assert!(electronic.converged, "{name}: reference SCF did not converge");
    assert_eq!(
        electronic.multipoles.len(),
        system.atoms.len(),
        "{name}: the reference SCF must carry converged CAMM multipoles"
    );
    let ndim = 3 * system.atoms.len();
    let mut third_options = ThirdDerivativeOptions::all_available();
    third_options.electronic.include_response = true;
    third_options.electronic.include_aes = true;
    let result = compute_third_derivatives(
        system,
        &model,
        &electronic,
        third_options,
        &ThirdDerivativeRequest::FullTensor,
    )
    .unwrap();
    let packed = result.tensor.as_ref().unwrap();
    let relaxed = |sys: &PeriodicSystem| -> Matrix {
        let electronic = run_electronic_core(sys, &model, options.clone()).unwrap();
        let hessian_options = crate::hessian::HessianOptions {
            include_fixed_charge: true,
            include_d4: false,
            include_aes_frozen: true,
            include_cphf_response: true,
            include_direct_pulay: true,
            electronic_options: Some(options.clone()),
            cphf: FD_ORACLE_CPHF,
            ..crate::hessian::HessianOptions::default()
        };
        let out = crate::hessian::compute_hessian(sys, &model, &electronic, hessian_options).unwrap();
        assert!(matches!(
            out.mode_used,
            crate::hessian::HessianMode::Analytic
        ));
        out.hessian
    };
    let step = 1.0e-3;
    let mut worst5 = 0.0_f64;
    let mut worst3 = 0.0_f64;
    let mut worst_at = (0usize, 0usize, 0usize);
    for z in 0..ndim {
        let h_p1 = relaxed(&displaced(system, z, step));
        let h_m1 = relaxed(&displaced(system, z, -step));
        let h_p2 = relaxed(&displaced(system, z, 2.0 * step));
        let h_m2 = relaxed(&displaced(system, z, -2.0 * step));
        for x in 0..ndim {
            for y in 0..ndim {
                let five = (8.0 * (h_p1[(x, y)] - h_m1[(x, y)]) - (h_p2[(x, y)] - h_m2[(x, y)]))
                    / (12.0 * step);
                let three = (h_p1[(x, y)] - h_m1[(x, y)]) / (2.0 * step);
                let analytic = packed[third_index(ndim, x, y, z)];
                let d5 = (analytic - five).abs();
                if d5 > worst5 {
                    worst5 = d5;
                    worst_at = (x, y, z);
                }
                worst3 = worst3.max((analytic - three).abs());
            }
        }
    }
    println!(
        "{name}: AES response E^xyz vs relaxed-Hessian FD: five-point {worst5:.3e} \
         (three-point {worst3:.3e}) at ({}, {}, {})",
        worst_at.0, worst_at.1, worst_at.2
    );
    assert!(worst5 < gate, "{name}: {worst5:.3e}");
}

#[test]
fn aes_response_third_matches_relaxed_hessian_fd_water() {
    assert_aes_response_third_matches_hessian_fd("water-aes", &water(), 1.0e-6);
}

/// A relaxed tensor built on an AES-enabled reference WITHOUT `include_aes`
/// would be missing the frozen-multipole block AND every moment-response cross
/// term, with nothing in the result to say so. That combination must be an
/// error, not a quietly truncated tensor.
#[test]
fn a_relaxed_tensor_on_an_aes_reference_requires_include_aes() {
    let system = water();
    let model = test_model();
    let electronic = run_electronic_core(&system, &model, aes_reference_options()).unwrap();
    assert!(electronic.aes_pair_energy != 0.0);
    let mut third_options = ThirdDerivativeOptions::all_available();
    third_options.electronic.include_response = true;
    third_options.electronic.include_aes = false;
    let err = compute_third_derivatives(
        &system,
        &model,
        &electronic,
        third_options,
        &ThirdDerivativeRequest::FullTensor,
    )
    .unwrap_err();
    assert!(
        format!("{err}").contains("incomplete without include_aes"),
        "unexpected error: {err}"
    );
}

/// Two fragments put the AES moment responses to real work: inter-fragment
/// multipole coupling, a genuine charge separation and a CN network feeding
/// the damping radii.
///
/// GATE NOTE: the dimer's residual must be read against the dimer's OWN FD
/// floor, not against zero. The SCC-only baseline
/// `response_third_matches_relaxed_hessian_fd_water_dimer` MEASURES that floor
/// on the SAME geometry with the SAME stencil, step and oracle settings:
/// five-point 9.604e-10 (three-point 5.362e-6). This test measures five-point
/// 3.334e-9 (three-point 5.349e-6) — the same floor to within a factor of
/// four, with an identical three-point value, so the AES moment-response
/// tensor is FD-floor-limited exactly like the SCC-only one. (Both numbers
/// were 2.2e-7-scale before `FD_ORACLE_CPHF` tightened the oracle's CPHF; see
/// its doc comment.)
#[test]
fn aes_response_third_matches_relaxed_hessian_fd_water_dimer() {
    assert_aes_response_third_matches_hessian_fd("water-dimer-aes", &water_dimer(), 1.0e-6);
}

// ---------------------------------------------------------------------------
// D4 three-body (ATM) charge response: the C9 jet
// ---------------------------------------------------------------------------

/// Every ATM charge-response class is a geometric factor times one entry of
/// [`atm_c9_jet`], so the jet is where all of the new physics lives. This pins
/// it two ways at once:
///
/// * its VALUE against the production `d4_c6_with_cn_derivatives3` route
///   (`C9 = sqrt(C6_ij C6_ik C6_jk)`), and
/// * every order against the central finite difference of the order below it
///   (`grad` of the value, `hess` of the gradient, `third` of the Hessian) in
///   all six variables `(q_i, q_j, q_k, covCN_i, covCN_j, covCN_k)`.
///
/// The all-covCN third derivatives are skipped on purpose — the reference
/// weights do not carry `d^3 gwk / dCN^3`, that chain belongs to the
/// frozen-charge block, and the jet leaves those entries NaN (which this test
/// also checks, so a class that starts reading them fails loudly).
#[test]
fn atm_c9_jet_matches_finite_differences() {
    let zs = [8_u8, 1, 1];
    let q0 = [-0.62_f64, 0.33, 0.29];
    let cn0 = [1.87_f64, 0.94, 0.98];
    let jet_at = |q: &[f64; 3], cn: &[f64; 3]| -> AtmC9Jet {
        let partials = d4_pair_c6_partials(&zs, q, cn).unwrap();
        atm_c9_jet([0, 1, 2], 3, &partials).unwrap()
    };
    let displaced = |v: usize, h: f64| -> ([f64; 3], [f64; 3]) {
        let (mut q, mut cn) = (q0, cn0);
        if v < 3 {
            q[v] += h;
        } else {
            cn[v - 3] += h;
        }
        (q, cn)
    };
    let jet = jet_at(&q0, &cn0);

    // Value against the production C6 route.
    let c6 = |a: usize, b: usize| {
        crate::d4_reference::d4_c6_with_cn_derivatives3(zs[a], zs[b], q0[a], q0[b], cn0[a], cn0[b])
            .unwrap()
            .c6
    };
    let reference = (c6(0, 1) * c6(0, 2) * c6(1, 2)).sqrt();
    assert!(reference > 0.0);
    let value_err = (jet.value - reference).abs() / reference;
    println!("C9 jet value relative error: {value_err:.3e}");
    assert!(value_err < 1.0e-14, "C9 value: {value_err:.3e}");

    let scale = reference.max(1.0);
    let errors = |h: f64| -> (f64, f64, f64) {
        let (mut worst1, mut worst2, mut worst3) = (0.0_f64, 0.0_f64, 0.0_f64);
        for v in 0..6 {
            let (qp, cnp) = displaced(v, h);
            let (qm, cnm) = displaced(v, -h);
            let plus = jet_at(&qp, &cnp);
            let minus = jet_at(&qm, &cnm);
            worst1 = worst1.max((jet.grad[v] - (plus.value - minus.value) / (2.0 * h)).abs());
            for w in 0..6 {
                let fd2 = (plus.grad[w] - minus.grad[w]) / (2.0 * h);
                worst2 = worst2.max((jet.hess[w][v] - fd2).abs());
                for u in 0..6 {
                    if v >= 3 && w >= 3 && u >= 3 {
                        assert!(
                            jet.third[v][w][u].is_nan(),
                            "the all-covCN third derivative ({v},{w},{u}) must stay NaN"
                        );
                        continue;
                    }
                    let fd3 = (plus.hess[w][u] - minus.hess[w][u]) / (2.0 * h);
                    worst3 = worst3.max((jet.third[w][u][v] - fd3).abs());
                }
            }
        }
        (worst1, worst2, worst3)
    };
    // Two steps: the analytic jet is the LIMIT of these differences, so
    // halving the step must divide every residual by ~4. A wrong analytic
    // entry would leave a step-independent offset instead.
    let coarse = errors(2.0e-4);
    let fine = errors(1.0e-4);
    println!(
        "C9 jet vs FD (scale {scale:.3e}): h=2e-4 grad {:.3e} hess {:.3e} third {:.3e} | \
         h=1e-4 grad {:.3e} hess {:.3e} third {:.3e}",
        coarse.0, coarse.1, coarse.2, fine.0, fine.1, fine.2
    );
    for (order, c, f, gate) in [
        ("grad", coarse.0, fine.0, 1.0e-7),
        ("hess", coarse.1, fine.1, 1.0e-6),
        ("third", coarse.2, fine.2, 1.0e-5),
    ] {
        assert!(f < gate * scale, "C9 {order}: {f:.3e}");
        assert!(
            f < 0.5 * c,
            "C9 {order} does not converge with the step: {c:.3e} -> {f:.3e}"
        );
    }
}

/// Cube of `n_waters` water molecules at ~2.9 A O-O spacing (4 -> 12 atoms,
/// 8 -> 24 atoms): the sizes the D4 three-body cost scaling is quoted at.
fn water_cluster(n_waters: usize) -> PeriodicSystem {
    const A: f64 = crate::system::ANGSTROM_TO_BOHR;
    let s = 2.9_f64;
    let centers = [
        (0.0, 0.0, 0.0),
        (s, 0.0, 0.0),
        (s, s, 0.0),
        (0.0, s, 0.0),
        (0.0, 0.0, s),
        (s, 0.0, s),
        (s, s, s),
        (0.0, s, s),
    ];
    let mut atoms = Vec::new();
    for (idx, &(cx, cy, cz)) in centers.iter().take(n_waters).enumerate() {
        let angle = 0.6 * idx as f64 + 0.17 * (idx * idx) as f64;
        let (sa, ca) = angle.sin_cos();
        for &(z, x, y) in &[
            (8_u8, 0.0_f64, 0.0_f64),
            (1, 0.757, 0.586),
            (1, -0.757, 0.586),
        ] {
            atoms.push(Atom {
                z,
                position: Vec3::new(
                    (cx + x * ca - y * sa) * A,
                    (cy + x * sa + y * ca) * A,
                    (cz + 0.11 * idx as f64) * A,
                ),
            });
        }
    }
    PeriodicSystem::new(atoms, None)
}

/// Run explicitly with `GFN2_PROFILE=1 --nocapture`: the cost of the D4
/// three-body CHARGE RESPONSE next to the frozen-charge three-body block, at
/// the 12- and 24-atom sizes the module's cost scaling is quoted at.
///
/// `cubic_check --d4-only` cannot measure this block — `--d4-only` turns the
/// electronic term off, and the `--form` path assembles the electronic block
/// with `ElectronicThirdDerivativeOptions::default()`, i.e. without
/// `include_response` / `include_d4`. The profile scopes
/// `third_derivatives.classical.d4` (frozen) and
/// `third_derivatives.electronic.response.d4_atm` (this work) are the two
/// numbers to compare.
#[test]
#[ignore = "cost probe; run with GFN2_PROFILE=1"]
fn d4_atm_charge_response_cost_probe() {
    for n_waters in [4_usize, 8] {
        let system = water_cluster(n_waters);
        let model = test_model();
        let mut options = ElectronicOptions::default();
        options.enable_d4 = true;
        options.enable_d4_atm = true;
        options.enable_aes_scf = false;
        let electronic = run_electronic_core(&system, &model, options).unwrap();
        assert!(electronic.converged);
        let ndim = 3 * system.atoms.len();
        let mut third_options = ThirdDerivativeOptions::all_available();
        third_options.electronic.include_response = true;
        third_options.electronic.include_d4 = true;
        third_options.classical.include_d4 = true;
        third_options.classical.d4 = {
            let mut d4 = crate::dispersion::default_d4_options_from_system(&system);
            d4.enabled = true;
            d4.native_reference_enabled = true;
            d4.atm_enabled = true;
            d4
        };
        crate::profile::reset();
        let start = std::time::Instant::now();
        compute_third_derivatives(
            &system,
            &model,
            &electronic,
            third_options,
            &ThirdDerivativeRequest::vec(vec![vec![1.0; ndim]]),
        )
        .unwrap();
        println!(
            "{} atoms: relaxed D4+ATM E^xyz (vec form) in {:.3} s",
            system.atoms.len(),
            start.elapsed().as_secs_f64()
        );
        crate::profile::report();
    }
}

/// The reference SCF used by every FD test above must actually be an
/// integer-occupation closed-shell state, otherwise the guard - not the
/// physics - is what the FD tests would be exercising.
#[test]
fn the_reference_scf_has_integer_occupations() {
    for (name, system) in [("h2", h2()), ("water", water())] {
        let model = test_model();
        let electronic = scc_only_reference(&system, &model);
        let worst = electronic
            .occupations
            .iter()
            .fold(0.0_f64, |acc, &f| acc.max((f - f.round()).abs()));
        println!("{name} reference occupation deviation: {worst:.3e}");
        assert!(worst <= OCCUPATION_TOLERANCE, "{name}: {worst:.3e}");
    }
}
