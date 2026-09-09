// SPDX-License-Identifier: GPL-3.0-or-later
//! **EXPERIMENTAL** (NN-xTB) Vibrational mode analysis for the frequency
//! (Hessian) training loss: mass-weighted, rigid-body-projected normal modes
//! WITH their Cartesian displacement vectors, so the trainer can form the
//! Hellmann-Feynman frequency parameter-derivatives
//! `d lambda_i / d theta = ||v_i||^2 d^2/dtau^2 [dE/dtheta](R + tau d_i)`
//! (eigenvectors fixed, three-point second difference along the unit mode
//! direction `d_i = v_i / ||v_i||`, `v_i = M^{-1/2} q_i`).
//!
//! Since v0.6.1 this is a thin wrapper over [`crate::vibrations`], the one
//! implementation shared with the CLI's `--freq` and the DFPT Gamma path.
//! The mass-weighted Hessian is diagonalised INSIDE the orthogonal complement
//! of the rigid-body subspace, so exactly `3N - n` modes come out and there
//! is no "discard the n smallest-|lambda| eigenpairs" heuristic any more. The
//! rank `n` is decided geometrically with the same collinearity predicate the
//! dataset loader uses, which is what keeps the mode count equal to the
//! reference count in `train.rs`.

pub(crate) use crate::vibrations::{VibrationalModes, CM_PER_SQRT_AU};

use crate::error::Result;
use crate::linalg::Matrix;
use crate::system::PeriodicSystem;

/// Mass-weight, project the rigid-body subspace (translations always;
/// rotations by periodic dimensionality and linearity) and diagonalise a
/// Cartesian Hessian, returning the `3N - n` INTERNAL modes sorted by
/// eigenvalue ascending. See [`crate::vibrations::internal_modes`].
pub(crate) fn vibrational_modes(
    system: &PeriodicSystem,
    hessian: &Matrix,
) -> Result<VibrationalModes> {
    crate::vibrations::internal_modes(system, hessian)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::electronic::{run_electronic_core, ElectronicOptions};
    use crate::hessian::{compute_hessian, HessianMode, HessianOptions, HESSIAN_CPHF_DEFAULTS};
    use crate::math::Vec3;
    use crate::model::Gfn2PbcModel;
    use crate::params::Gfn2Parameters;
    use crate::system::Atom;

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

    fn water_hessian(system: &PeriodicSystem) -> Matrix {
        let params = Gfn2Parameters::bundled_gfn2().unwrap();
        let model = Gfn2PbcModel::new(params);
        let mut eo = ElectronicOptions::default();
        eo.charge_tolerance = 1.0e-12;
        let electronic = run_electronic_core(system, &model, eo.clone()).unwrap();
        compute_hessian(
            system,
            &model,
            &electronic,
            HessianOptions {
                include_fixed_charge: true,
                include_d4: true,
                include_aes_frozen: true,
                include_cphf_response: true,
                include_direct_pulay: true,
                mode: HessianMode::Analytic,
                finite_difference_step: 1.0e-4,
                electronic_options: Some(eo),
                cphf: HESSIAN_CPHF_DEFAULTS,
            },
        )
        .unwrap()
        .hessian
    }

    #[test]
    fn water_modes_reproduce_lambda_and_project_rigid_motion() {
        let system = water();
        let hessian = water_hessian(&system);
        let modes = vibrational_modes(&system, &hessian).unwrap();
        assert_eq!(modes.frequencies_cm.len(), 3);
        // All three internal modes of equilibrium-ish water are real and in
        // the chemically sane window.
        for &f in &modes.frequencies_cm {
            assert!(f > 500.0 && f < 5000.0, "frequency {f}");
        }
        // v_i^T H v_i must reproduce lambda_i exactly (the identity the
        // frequency-loss adjoint relies on): with the unit direction d_i,
        // lambda_i = ||v_i||^2 d_i^T H d_i.
        let ndim = 9;
        for i in 0..3 {
            let d = &modes.cart_directions[i];
            let mut curv = 0.0;
            for r in 0..ndim {
                for c in 0..ndim {
                    curv += d[r] * hessian[(r, c)] * d[c];
                }
            }
            let lam = modes.vnorm2[i] * curv;
            assert!(
                (lam - modes.lambdas[i]).abs() <= 1.0e-10 * modes.lambdas[i].abs().max(1.0),
                "mode {i}: v^T H v = {lam:.6e} vs lambda {:.6e}",
                modes.lambdas[i]
            );
        }
        // Rigid translation must have been projected out of every mode.
        for d in &modes.cart_directions {
            for axis in 0..3 {
                let mut s = 0.0;
                for a in 0..3 {
                    // mass-weighted translation overlap in Cartesian space is
                    // sum_a m_a d[3a+axis]; use plain masses.
                    s += crate::data_tables::relative_atomic_mass(system.atoms[a].z)
                        * d[3 * a + axis];
                }
                assert!(s.abs() < 1.0e-8, "translation leak {s}");
            }
        }
    }

    /// The contract `train.rs` relies on: as many modes as the dataset's
    /// linearity predicate predicts, one shared ascending order across the
    /// four vectors, unit directions, the `vnorm2` identity, and no rigid-body
    /// component (translation OR rotation) in any returned direction.
    #[test]
    fn trainer_contract_holds_for_every_returned_mode() {
        let system = water();
        let hessian = water_hessian(&system);
        let modes = vibrational_modes(&system, &hessian).unwrap();
        let positions: Vec<[f64; 3]> = system
            .atoms
            .iter()
            .map(|a| [a.position.x, a.position.y, a.position.z])
            .collect();
        let expected = if crate::vibrations::collinear_axis(&positions, crate::vibrations::LINEAR_TOL_BOHR).is_some() {
            3 * system.atoms.len() - 5
        } else {
            3 * system.atoms.len() - 6
        };
        assert_eq!(modes.frequencies_cm.len(), expected);
        assert_eq!(modes.lambdas.len(), expected);
        assert_eq!(modes.cart_directions.len(), expected);
        assert_eq!(modes.vnorm2.len(), expected);
        assert_eq!(modes.n_projected(), 6);
        assert!(modes.lambdas.windows(2).all(|w| w[0] <= w[1]), "lambdas not ascending");
        let masses: Vec<f64> = system
            .atoms
            .iter()
            .map(|a| crate::data_tables::relative_atomic_mass(a.z))
            .collect();
        let total: f64 = masses.iter().sum();
        let mut com = Vec3::zero();
        for (a, atom) in system.atoms.iter().enumerate() {
            com += atom.position * masses[a];
        }
        com = com / total;
        for (i, d) in modes.cart_directions.iter().enumerate() {
            let norm: f64 = d.iter().map(|x| x * x).sum::<f64>().sqrt();
            assert!((norm - 1.0).abs() < 1.0e-12, "direction {i} norm {norm}");
            assert_eq!(
                modes.frequencies_cm[i].signum(),
                modes.lambdas[i].signum(),
                "sign convention"
            );
            // Linear momentum and angular momentum of the displacement vanish.
            let mut lin = Vec3::zero();
            let mut ang = Vec3::zero();
            for (a, atom) in system.atoms.iter().enumerate() {
                let da = Vec3::new(d[3 * a], d[3 * a + 1], d[3 * a + 2]) * masses[a];
                lin += da;
                ang += (atom.position - com).cross(da);
            }
            assert!(lin.norm() < 1.0e-8, "translation leak {lin:?}");
            assert!(ang.norm() < 1.0e-8, "rotation leak {ang:?}");
        }
    }
}
