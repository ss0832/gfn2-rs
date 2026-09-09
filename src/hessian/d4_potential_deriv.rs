// SPDX-License-Identifier: GPL-3.0-or-later
//! Analytic Cartesian derivatives of the D4 atomic potential
//! (`d V_A / d R` with `V_A = dE_D4/dq_A` at fixed reference charges) — the
//! exact replacement of the historical five-point finite difference in the
//! CPHF derivative machinery.
//!
//! The quantity is the mixed second derivative `d^2 E_D4 / dq_A dR`. Every D4
//! term factorizes into a reference-interpolation factor `C6(q, covCN)` and a
//! purely geometric radial/angular factor, so the mixed derivative reuses the
//! existing building blocks:
//!
//! * `dV_A/dr_pair = (dC6/dq_A) x d(radial)/dr` — the charge-derivative factor
//!   times the existing radial derivative;
//! * `dV_A/dcovCN_B = d^2 C6/(dq_A dcovCN_B) x radial` — the MIXED
//!   reference-weight factor (`w = gwk(CN) zeta(q)`, so
//!   `d^2 w/dq dCN = gwk' zeta'`) times the same radial factor;
//! * chained through the covCN Cartesian derivatives from
//!   [`crate::coordination::d4_covcn_with_derivatives`], the same machinery the
//!   analytic D4 forces use.
//!
//! The three-body (ATM) term gets the same treatment over triples; see
//! [`crate::dispersion::D4SelfConsistent::atomic_potential_derivatives`] for the
//! per-triple algebra. Both terms are fully analytic — there is no
//! finite-difference remainder.
//!
//! Periodic image sums (self-image pairs, image triples, and the covCN
//! self-image terms that carry no Cartesian force) are handled by the same
//! code, so molecular and periodic systems both take the analytic path; the
//! tests below validate each against the five-point FD oracle
//! ([`super::response::d4_atomic_potential_derivatives_fd`]).

use crate::dispersion::{default_d4_options_from_system, D4SelfConsistent};
use crate::electronic::ElectronicResult;
use crate::error::{Gfn2Error, Result};
use crate::model::Gfn2PbcModel;
use crate::system::PeriodicSystem;

/// Production entry point: analytic `d V_D4 / d R` for molecular *and*
/// periodic systems (the image sums need no special casing).
pub(crate) fn d4_atomic_potential_derivatives(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    electronic: &ElectronicResult,
) -> Result<Vec<Vec<f64>>> {
    d4_atomic_potential_derivatives_analytic(system, model, electronic)
}

/// Analytic `d V_D4 / d R` at frozen atomic charges, covalent-CN chain included.
pub(crate) fn d4_atomic_potential_derivatives_analytic(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    electronic: &ElectronicResult,
) -> Result<Vec<Vec<f64>>> {
    let nat = system.atoms.len();
    if electronic.atomic_charges.len() != nat {
        return Err(Gfn2Error::InvalidInput(
            "D4 potential derivative charge count mismatch".to_string(),
        ));
    }
    // Same D4 settings the finite-difference oracle uses, so the two paths are
    // comparable term by term.
    let mut d4_opts = default_d4_options_from_system(system);
    d4_opts.enabled = true;
    d4_opts.native_reference_enabled = true;
    Ok(D4SelfConsistent::new(d4_opts)
        .atomic_potential_derivatives(system, &model.params, &electronic.atomic_charges)?
        .derivatives)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::electronic::{run_electronic_core, ElectronicOptions};
    use crate::math::Vec3;
    use crate::params::Gfn2Parameters;
    use crate::system::Atom;

    fn scc(system: &PeriodicSystem) -> (Gfn2PbcModel, ElectronicResult) {
        let params = Gfn2Parameters::bundled_gfn2().unwrap();
        let model = Gfn2PbcModel::new(params);
        let mut options = ElectronicOptions::default();
        options.enable_d4 = true;
        options.enable_d4_atm = true;
        options.allow_native_d4_reference = true;
        options.charge_tolerance = 1.0e-12;
        let electronic = run_electronic_core(system, &model, options).unwrap();
        (model, electronic)
    }

    /// The analytic decomposition must reproduce the production D4 atomic
    /// potential itself before its derivative can be trusted.
    fn check_potential(system: &PeriodicSystem, model: &Gfn2PbcModel, electronic: &ElectronicResult) {
        let mut d4_opts = default_d4_options_from_system(system);
        d4_opts.enabled = true;
        d4_opts.native_reference_enabled = true;
        let d4 = D4SelfConsistent::new(d4_opts);
        let analytic = d4
            .atomic_potential_derivatives(system, &model.params, &electronic.atomic_charges)
            .unwrap();
        let reference = d4
            .energy_and_potential(system, &model.params, &electronic.atomic_charges)
            .unwrap()
            .atomic_potential;
        let mut max_diff = 0.0_f64;
        for (a, b) in analytic.potential.iter().zip(reference.iter()) {
            max_diff = max_diff.max((a - b).abs());
        }
        assert!(
            max_diff < 1.0e-14,
            "analytic vs production D4 atomic potential: {max_diff:.3e}"
        );
    }

    fn check_system(system: PeriodicSystem) -> f64 {
        let (model, electronic) = scc(&system);
        check_potential(&system, &model, &electronic);
        let analytic =
            d4_atomic_potential_derivatives_analytic(&system, &model, &electronic).unwrap();
        let fd = super::super::response::d4_atomic_potential_derivatives_fd(
            &system,
            &model,
            &electronic,
        )
        .unwrap();
        assert_eq!(analytic.len(), fd.len());
        let mut max_diff = 0.0_f64;
        for (a, f) in analytic.iter().zip(fd.iter()) {
            assert_eq!(a.len(), f.len());
            for (x, y) in a.iter().zip(f.iter()) {
                max_diff = max_diff.max((x - y).abs());
            }
        }
        // Observed on the references below: ~1e-15, i.e. the five-point FD
        // roundoff floor. The 1e-10 bound keeps ample platform margin while
        // staying far tighter than the 1e-8 the CPHF response needs.
        assert!(
            max_diff < 1.0e-10,
            "analytic vs FD D4 potential derivatives: {max_diff:.3e}"
        );
        max_diff
    }

    fn water() -> PeriodicSystem {
        let b = 1.8897259886_f64;
        PeriodicSystem::new(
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
        )
    }

    fn co2() -> PeriodicSystem {
        let b = 1.8897259886_f64;
        PeriodicSystem::new(
            vec![
                Atom {
                    z: 6,
                    position: Vec3::new(0.0, 0.0, 0.0),
                },
                Atom {
                    z: 8,
                    position: Vec3::new(0.0, 0.0, 1.1621 * b),
                },
                Atom {
                    z: 8,
                    position: Vec3::new(0.0, 0.0, -1.1621 * b),
                },
            ],
            None,
        )
    }

    #[test]
    fn d4_potential_derivatives_match_fd_water() {
        check_system(water());
    }

    #[test]
    fn d4_potential_derivatives_match_fd_co2() {
        check_system(co2());
    }

    /// Ammonia exercises a four-atom ATM triple set (four distinct triples with
    /// three different element pairs), which the two three-atom references above
    /// cannot: with only three atoms there is exactly one triple.
    #[test]
    fn d4_potential_derivatives_match_fd_ammonia() {
        let b = 1.8897259886_f64;
        check_system(PeriodicSystem::new(
            vec![
                Atom {
                    z: 7,
                    position: Vec3::new(0.0, 0.0, 0.116 * b),
                },
                Atom {
                    z: 1,
                    position: Vec3::new(0.939 * b, 0.0, -0.271 * b),
                },
                Atom {
                    z: 1,
                    position: Vec3::new(-0.4695 * b, 0.8132 * b, -0.271 * b),
                },
                Atom {
                    z: 1,
                    position: Vec3::new(-0.4695 * b, -0.8132 * b, -0.271 * b),
                },
            ],
            None,
        ));
    }

    /// The pair and ATM blocks are both analytic; check that disabling the
    /// three-body term leaves the remaining (pair-only) analytic derivative
    /// matching its own FD oracle, so a regression in either block is localized.
    #[test]
    fn d4_pair_only_potential_derivatives_match_fd() {
        let system = water();
        let (model, electronic) = scc(&system);
        let mut d4_opts = default_d4_options_from_system(&system);
        d4_opts.enabled = true;
        d4_opts.native_reference_enabled = true;
        d4_opts.atm_enabled = false;
        let d4 = D4SelfConsistent::new(d4_opts);
        let analytic = d4
            .atomic_potential_derivatives(&system, &model.params, &electronic.atomic_charges)
            .unwrap()
            .derivatives;
        let step = 1.0e-4_f64;
        let nat = system.atoms.len();
        let mut max_diff = 0.0_f64;
        for coord in 0..3 * nat {
            let eval = |delta: f64| -> Vec<f64> {
                let mut displaced = system.clone();
                let p = &mut displaced.atoms[coord / 3].position;
                match coord % 3 {
                    0 => p.x += delta,
                    1 => p.y += delta,
                    _ => p.z += delta,
                }
                d4.energy_and_potential(&displaced, &model.params, &electronic.atomic_charges)
                    .unwrap()
                    .atomic_potential
            };
            let p2 = eval(2.0 * step);
            let p1 = eval(step);
            let m1 = eval(-step);
            let m2 = eval(-2.0 * step);
            for atom in 0..nat {
                let fd = (-p2[atom] + 8.0 * p1[atom] - 8.0 * m1[atom] + m2[atom]) / (12.0 * step);
                max_diff = max_diff.max((analytic[coord][atom] - fd).abs());
            }
        }
        assert!(
            max_diff < 1.0e-10,
            "pair-only analytic vs FD D4 potential derivatives: {max_diff:.3e}"
        );
    }

    /// Compare the analytic derivatives against the five-point FD of the same
    /// `energy_and_potential` entry point for arbitrary D4 options and fixed
    /// model charges (no SCF), so short cutoffs keep the FD oracle cheap.
    fn check_options_against_fd(
        system: &PeriodicSystem,
        params: &Gfn2Parameters,
        charges: &[f64],
        opts: crate::dispersion::D4Options,
        tol: f64,
    ) {
        let d4 = D4SelfConsistent::new(opts);
        let analytic = d4
            .atomic_potential_derivatives(system, params, charges)
            .unwrap();
        let reference = d4
            .energy_and_potential(system, params, charges)
            .unwrap()
            .atomic_potential;
        let mut pot_diff = 0.0_f64;
        for (a, b) in analytic.potential.iter().zip(reference.iter()) {
            pot_diff = pot_diff.max((a - b).abs());
        }
        assert!(
            pot_diff < 1.0e-14,
            "analytic vs production D4 potential: {pot_diff:.3e}"
        );
        let step = 1.0e-4_f64;
        let nat = system.atoms.len();
        let mut max_diff = 0.0_f64;
        for coord in 0..3 * nat {
            let eval = |delta: f64| -> Vec<f64> {
                let mut displaced = system.clone();
                let p = &mut displaced.atoms[coord / 3].position;
                match coord % 3 {
                    0 => p.x += delta,
                    1 => p.y += delta,
                    _ => p.z += delta,
                }
                d4.energy_and_potential(&displaced, params, charges)
                    .unwrap()
                    .atomic_potential
            };
            let p2 = eval(2.0 * step);
            let p1 = eval(step);
            let m1 = eval(-step);
            let m2 = eval(-2.0 * step);
            for atom in 0..nat {
                let fd = (-p2[atom] + 8.0 * p1[atom] - 8.0 * m1[atom] + m2[atom]) / (12.0 * step);
                max_diff = max_diff.max((analytic.derivatives[coord][atom] - fd).abs());
            }
        }
        assert!(
            max_diff < tol,
            "analytic vs FD D4 potential derivatives: {max_diff:.3e}"
        );
    }

    /// Smooth-cutoff switching derivatives. With the production settings every
    /// smoothing width is zero, so `dS/dr` never fires; here the pair, ATM and
    /// covCN switches are all put in their switching region so the
    /// `dS/dr x radial` and `dS/dr x angular` terms are actually exercised.
    #[test]
    fn d4_potential_derivatives_match_fd_with_smooth_cutoffs() {
        let params = Gfn2Parameters::bundled_gfn2().unwrap();
        let system = water();
        // O-H is ~1.8 bohr and H-H ~2.9 bohr, so a 3.0-bohr cutoff with a
        // 1.5-bohr width puts every pair strictly inside the switching region.
        let opts = crate::dispersion::D4Options {
            enabled: true,
            native_reference_enabled: true,
            atm_enabled: true,
            cutoff: 3.0,
            cutoff_smoothing: 1.5,
            atm_cutoff: 3.0,
            atm_smoothing: 1.5,
            cn_cutoff: 3.0,
            cn_smoothing: 1.0,
            ..crate::dispersion::D4Options::default()
        };
        check_options_against_fd(&system, &params, &[-0.6, 0.3, 0.3], opts, 1.0e-11);
    }

    /// Periodic image sums (self-image pairs and image triples) exercised with
    /// short cutoffs and fixed model charges, so the FD oracle stays cheap.
    #[test]
    fn d4_potential_derivatives_match_fd_periodic_images() {
        use crate::lattice::Lattice;
        use crate::math::Mat3;
        let params = Gfn2Parameters::bundled_gfn2().unwrap();
        let lattice = Lattice::new(
            Mat3::from_columns(
                Vec3::new(5.2, 0.0, 0.0),
                Vec3::new(0.0, 5.6, 0.0),
                Vec3::new(0.0, 0.0, 6.1),
            ),
            [true, true, true],
        )
        .unwrap();
        let system = PeriodicSystem::new(
            vec![
                Atom {
                    z: 6,
                    position: Vec3::new(0.1, 0.2, 0.15),
                },
                Atom {
                    z: 8,
                    position: Vec3::new(2.3, 1.1, 0.4),
                },
                Atom {
                    z: 1,
                    position: Vec3::new(1.0, 3.2, 2.7),
                },
            ],
            Some(lattice),
        );
        let charges = [0.21_f64, -0.35, 0.14];
        let mut opts = default_d4_options_from_system(&system);
        opts.enabled = true;
        opts.native_reference_enabled = true;
        opts.cutoff = 9.0;
        opts.cn_cutoff = 9.0;
        opts.atm_cutoff = 7.0;
        let d4 = D4SelfConsistent::new(opts);
        let analytic = d4
            .atomic_potential_derivatives(&system, &params, &charges)
            .unwrap();
        let reference = d4
            .energy_and_potential(&system, &params, &charges)
            .unwrap()
            .atomic_potential;
        let mut pot_diff = 0.0_f64;
        for (a, b) in analytic.potential.iter().zip(reference.iter()) {
            pot_diff = pot_diff.max((a - b).abs());
        }
        assert!(
            pot_diff < 1.0e-14,
            "periodic analytic vs production D4 potential: {pot_diff:.3e}"
        );
        let step = 1.0e-4_f64;
        let nat = system.atoms.len();
        let mut max_diff = 0.0_f64;
        for coord in 0..3 * nat {
            let eval = |delta: f64| -> Vec<f64> {
                let mut displaced = system.clone();
                let p = &mut displaced.atoms[coord / 3].position;
                match coord % 3 {
                    0 => p.x += delta,
                    1 => p.y += delta,
                    _ => p.z += delta,
                }
                d4.energy_and_potential(&displaced, &params, &charges)
                    .unwrap()
                    .atomic_potential
            };
            let p2 = eval(2.0 * step);
            let p1 = eval(step);
            let m1 = eval(-step);
            let m2 = eval(-2.0 * step);
            for atom in 0..nat {
                let fd = (-p2[atom] + 8.0 * p1[atom] - 8.0 * m1[atom] + m2[atom]) / (12.0 * step);
                max_diff = max_diff.max((analytic.derivatives[coord][atom] - fd).abs());
            }
        }
        assert!(
            max_diff < 1.0e-13,
            "periodic analytic vs FD D4 potential derivatives: {max_diff:.3e}"
        );
    }
}
