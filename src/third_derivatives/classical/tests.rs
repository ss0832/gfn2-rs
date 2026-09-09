// SPDX-License-Identifier: GPL-3.0-or-later
//! Validation of the EXPERIMENTAL classical third derivatives.
//!
//! The oracle is a central finite difference of the *analytic* classical
//! Hessian blocks (`hessian::classical::repulsion_hessian`,
//! `hessian::d4::d4_hessian_analytic`), so a convention mismatch between the
//! two orders shows up immediately instead of cancelling.
//!
//! The stencil is the five-point central rule at step 1e-4. Differencing an
//! analytic *second* derivative to validate a *third* leaves the three-point
//! truncation carrying the fifth derivative, which for the exponentially steep
//! repulsion kernel at bonding distances is the same order as the 1e-8 target;
//! the same reasoning is spelled out in `third_derivatives::h0_pref3`'s tests.
//! Both numbers are printed so the three-point truncation stays visible.

use super::*;
use crate::hessian::{d4_hessian_analytic, repulsion_hessian};
use crate::params::Gfn2Parameters;
use crate::system::Atom;
use crate::third_derivatives::compute_classical_third_derivatives_with_options;
use std::path::PathBuf;

const FD_STEP: f64 = 1.0e-4;

fn param_path() -> PathBuf {
    if let Ok(path) = std::env::var("GFN2_XTB_PARAM") {
        return PathBuf::from(path);
    }
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("data/param_gfn2-xtb.txt")
}

fn test_model() -> Gfn2PbcModel {
    Gfn2PbcModel::new(Gfn2Parameters::from_file(param_path()).unwrap())
}

/// Bent water, deliberately off-axis so every Cartesian index is exercised.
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

/// Formaldehyde-like four-atom system: three elements, no symmetry, and a
/// genuine three-body (ATM) network.
fn four_atom() -> PeriodicSystem {
    PeriodicSystem::new(
        vec![
            Atom {
                z: 6,
                position: Vec3::new(0.0, 0.0, 0.0),
            },
            Atom {
                z: 8,
                position: Vec3::new(2.30, 0.12, -0.07),
            },
            Atom {
                z: 1,
                position: Vec3::new(-1.05, 1.75, 0.09),
            },
            Atom {
                z: 1,
                position: Vec3::new(-1.10, -1.68, -0.11),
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

/// Dense `dH_ab / dx_c` from central differences of an analytic Hessian.
/// Returns `(five_point, three_point)`, both indexed `(a * ndim + b) * ndim + c`.
fn fd_third<F>(system: &PeriodicSystem, hessian: F) -> (Vec<f64>, Vec<f64>)
where
    F: Fn(&PeriodicSystem) -> Matrix,
{
    let ndim = 3 * system.atoms.len();
    let mut five = vec![0.0_f64; ndim * ndim * ndim];
    let mut three = vec![0.0_f64; ndim * ndim * ndim];
    let h = FD_STEP;
    for c in 0..ndim {
        let m2 = hessian(&displaced(system, c, -2.0 * h));
        let m1 = hessian(&displaced(system, c, -h));
        let p1 = hessian(&displaced(system, c, h));
        let p2 = hessian(&displaced(system, c, 2.0 * h));
        for a in 0..ndim {
            for b in 0..ndim {
                let idx = (a * ndim + b) * ndim + c;
                five[idx] =
                    (m2[(a, b)] - 8.0 * m1[(a, b)] + 8.0 * p1[(a, b)] - p2[(a, b)]) / (12.0 * h);
                three[idx] = (p1[(a, b)] - m1[(a, b)]) / (2.0 * h);
            }
        }
    }
    (five, three)
}

fn max_abs(packed: &[f64]) -> f64 {
    packed.iter().fold(0.0_f64, |acc, v| acc.max(v.abs()))
}

fn max_tensor_error(packed: &[f64], ndim: usize, dense: &[f64]) -> f64 {
    let mut worst = 0.0_f64;
    for a in 0..ndim {
        for b in 0..ndim {
            for c in 0..ndim {
                let analytic = packed[third_index(ndim, a, b, c)];
                let fd = dense[(a * ndim + b) * ndim + c];
                worst = worst.max((analytic - fd).abs());
            }
        }
    }
    worst
}

fn full_tensor(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    charges: Option<&[f64]>,
    options: ClassicalThirdDerivativeOptions,
) -> ThirdDerivativeResult {
    compute_classical_third_derivatives_with_options(
        system,
        model,
        charges,
        options,
        &ThirdDerivativeRequest::FullTensor,
    )
    .unwrap()
}

fn repulsion_only() -> ClassicalThirdDerivativeOptions {
    ClassicalThirdDerivativeOptions {
        include_repulsion: true,
        include_d4: false,
        d4: D4Options::default(),
    }
}

fn d4_only(d4: D4Options) -> ClassicalThirdDerivativeOptions {
    ClassicalThirdDerivativeOptions {
        include_repulsion: false,
        include_d4: true,
        d4,
    }
}

/// Frozen, chemically plausible charges; deliberately not pairwise balanced so
/// the charge scaling of the D4 reference weights is genuinely active.
fn charges_for(system: &PeriodicSystem) -> Vec<f64> {
    match system.atoms.len() {
        3 => vec![-0.62, 0.31, 0.31],
        _ => vec![0.21, -0.38, 0.09, 0.08],
    }
}

// --------------------------------------------------------------- repulsion

#[test]
fn repulsion_third_derivatives_match_fd_of_the_analytic_hessian() {
    let model = test_model();
    for (label, system) in [("water", water()), ("formaldehyde", four_atom())] {
        let result = full_tensor(&system, &model, None, repulsion_only());
        let packed = result.tensor.as_ref().unwrap();
        let (energy, _) = repulsion_hessian(&system, &model).unwrap();
        assert!(
            (result.repulsion_energy - energy).abs() < 1.0e-13,
            "{label}: repulsion energy {} vs Hessian path {energy}",
            result.repulsion_energy
        );
        let (five, three) = fd_third(&system, |s| repulsion_hessian(s, &model).unwrap().1);
        let err5 = max_tensor_error(packed, result.ndim, &five);
        let err3 = max_tensor_error(packed, result.ndim, &three);
        println!(
            "{label}: repulsion E^xyz max |value| {:.3e}; vs fd(analytic Hessian) \
             5pt {err5:.3e}, 3pt {err3:.3e}",
            max_abs(packed)
        );
        assert!(err5 < 1.0e-8, "{label}: repulsion E^xyz error {err5:.3e}");
    }
}

// ---------------------------------------------------------------------- D4

#[test]
fn d4_third_derivatives_match_fd_of_the_analytic_hessian() {
    let model = test_model();
    let pair_only = D4Options {
        atm_enabled: false,
        ..D4Options::default()
    };
    for (atm_label, d4) in [("pair", pair_only), ("pair+ATM", D4Options::default())] {
        for (label, system) in [("water", water()), ("formaldehyde", four_atom())] {
            let charges = charges_for(&system);
            let result = full_tensor(&system, &model, Some(&charges), d4_only(d4));
            let packed = result.tensor.as_ref().unwrap();
            let (energy, _) = d4_hessian_analytic(&system, &model, &charges, d4).unwrap();
            assert!(
                (result.d4_energy - energy).abs() < 1.0e-12 * (1.0 + energy.abs()),
                "{label}/{atm_label}: D4 energy {} vs Hessian path {energy}",
                result.d4_energy
            );
            let (five, three) = fd_third(&system, |s| {
                d4_hessian_analytic(s, &model, &charges, d4).unwrap().1
            });
            let err5 = max_tensor_error(packed, result.ndim, &five);
            let err3 = max_tensor_error(packed, result.ndim, &three);
            println!(
                "{label}/{atm_label}: D4 E^xyz max |value| {:.3e}; vs fd(analytic Hessian) \
                 5pt {err5:.3e}, 3pt {err3:.3e}",
                max_abs(packed)
            );
            assert!(
                err5 < 1.0e-7,
                "{label}/{atm_label}: D4 E^xyz error {err5:.3e}"
            );
        }
    }
}

/// The molecular "no cutoff" branch (`cutoff <= 0`) takes a different pair
/// enumeration and switches the smoothing off; it must land on the same tensor.
#[test]
fn d4_molecular_no_cutoff_branch_matches_fd_of_the_analytic_hessian() {
    let model = test_model();
    let d4 = D4Options {
        cutoff: 0.0,
        atm_cutoff: 0.0,
        cn_cutoff: 0.0,
        ..D4Options::default()
    };
    let system = four_atom();
    let charges = charges_for(&system);
    let result = full_tensor(&system, &model, Some(&charges), d4_only(d4));
    let packed = result.tensor.as_ref().unwrap();
    let (five, _) = fd_third(&system, |s| {
        d4_hessian_analytic(s, &model, &charges, d4).unwrap().1
    });
    let err = max_tensor_error(packed, result.ndim, &five);
    println!("formaldehyde (no cutoff): D4 E^xyz vs fd(analytic Hessian) {err:.3e}");
    assert!(err < 1.0e-7, "D4 no-cutoff E^xyz error {err:.3e}");
}

// -------------------------------------------------------------- sum rules

#[test]
fn translation_sum_rule_and_permutation_symmetry_hold() {
    let model = test_model();
    let options = ClassicalThirdDerivativeOptions {
        include_repulsion: true,
        include_d4: true,
        d4: D4Options::default(),
    };
    for (label, system) in [("water", water()), ("formaldehyde", four_atom())] {
        let charges = charges_for(&system);
        let result = full_tensor(&system, &model, Some(&charges), options);
        let packed = result.tensor.as_ref().unwrap();
        let ndim = result.ndim;
        let nat = system.atoms.len();

        let mut max_trans = 0.0_f64;
        for axis in 0..3 {
            for b in 0..ndim {
                for c in 0..ndim {
                    let mut sum = 0.0;
                    for atom in 0..nat {
                        sum += packed[third_index(ndim, 3 * atom + axis, b, c)];
                    }
                    max_trans = max_trans.max(sum.abs());
                }
            }
        }

        let mut max_sym = 0.0_f64;
        for a in 0..ndim {
            for b in 0..ndim {
                for c in 0..ndim {
                    let v = packed[third_index(ndim, a, b, c)];
                    for p in [(a, c, b), (b, a, c), (b, c, a), (c, a, b), (c, b, a)] {
                        let w = packed[third_index(ndim, p.0, p.1, p.2)];
                        max_sym = max_sym.max((v - w).abs());
                    }
                }
            }
        }
        println!(
            "{label}: classical E^xyz max |value| {:.3e}; translation sum rule {max_trans:.3e}, \
             permutation symmetry {max_sym:.3e}",
            max_abs(packed)
        );
        assert!(max_trans < 1.0e-9, "{label}: translation sum {max_trans:.3e}");
        assert!(
            max_sym < 1.0e-12,
            "{label}: permutation symmetry {max_sym:.3e}"
        );
    }
}

// ------------------------------------------------------- mode contractions

#[test]
fn mode_contractions_agree_with_the_full_tensor() {
    let model = test_model();
    let system = four_atom();
    let charges = charges_for(&system);
    let options = ClassicalThirdDerivativeOptions {
        include_repulsion: true,
        include_d4: true,
        d4: D4Options::default(),
    };
    let full = full_tensor(&system, &model, Some(&charges), options);
    let ndim = full.ndim;
    let mut seed = 0x1234_5678_u64;
    let mut lcg = || {
        seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        ((seed >> 11) as f64) / ((1u64 << 53) as f64) - 0.5
    };
    let vectors: Vec<Vec<f64>> = (0..3).map(|_| (0..ndim).map(|_| lcg()).collect()).collect();
    let contracted = compute_classical_third_derivatives_with_options(
        &system,
        &model,
        Some(&charges),
        options,
        &ThirdDerivativeRequest::ModeContractions {
            vectors: vectors.clone(),
        },
    )
    .unwrap();
    assert!(contracted.tensor.is_none());
    assert_eq!(contracted.mode_contractions.len(), vectors.len());

    let packed = full.tensor.as_ref().unwrap();
    let mut worst = 0.0_f64;
    for (v, got) in vectors.iter().zip(contracted.mode_contractions.iter()) {
        let want = contract_packed_third(packed, ndim, v);
        worst = worst.max(got.max_abs_diff(&want));
        for a in 0..ndim {
            for b in 0..ndim {
                assert!(
                    (got[(a, b)] - got[(b, a)]).abs() < 1.0e-12,
                    "mode contraction not symmetric at ({a},{b})"
                );
            }
        }
    }
    println!("mode contraction vs full tensor {worst:.3e}");
    assert!(worst < 1.0e-10, "mode contraction mismatch {worst:.3e}");
}

// ------------------------------------------------------------- API guards

#[test]
fn periodic_systems_and_oversized_full_tensors_are_rejected() {
    use crate::lattice::Lattice;
    use crate::math::Mat3;
    let model = test_model();
    let lattice = Lattice::new(
        Mat3::from_columns(
            Vec3::new(9.0, 0.0, 0.0),
            Vec3::new(0.0, 9.0, 0.0),
            Vec3::new(0.0, 0.0, 9.0),
        ),
        [true, true, true],
    )
    .unwrap();
    let periodic = PeriodicSystem::new(water().atoms, Some(lattice));
    assert!(
        compute_classical_third_derivatives_with_options(
            &periodic,
            &model,
            None,
            repulsion_only(),
            &ThirdDerivativeRequest::FullTensor,
        )
        .is_err(),
        "a lattice must be rejected"
    );

    let big = PeriodicSystem::new(
        (0..(MAX_FULL_TENSOR_NDIM / 3 + 1))
            .map(|i| Atom {
                z: 1,
                position: Vec3::new(4.0 * i as f64, 0.0, 0.0),
            })
            .collect(),
        None,
    );
    assert!(
        compute_classical_third_derivatives_with_options(
            &big,
            &model,
            None,
            repulsion_only(),
            &ThirdDerivativeRequest::FullTensor,
        )
        .is_err(),
        "3N above the cap must be rejected"
    );
}
