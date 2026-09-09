// SPDX-License-Identifier: GPL-3.0-or-later
//! **EXPERIMENTAL** open-shell / spin-polarized Gamma relaxed-Hessian blocks.
//!
//! The response block reuses the PRODUCTION closed-shell assembly
//! (`gamma_cphf_response_hessian`, validated to the FD floor), fed with the
//! spin-summed density and energy-weighted responses from the coupled spin
//! CPHF (`SpinGammaCphfResult.total_*_responses`). The per-channel
//! energy-weighted responses are built from the FULL per-channel perturbed
//! Fock (including the charge/spin/AES response folds), so the assembly's
//! `-Tr(dW S^y)` term carries every spin-fold x response cross term exactly
//! like the charge sector.
//!
//! The spin-polarization energy `E_spin = 1/2 m^T W m` additionally
//! contributes the spin-sector mirrors of the charge-sector terms that live
//! OUTSIDE the shared assembly:
//!
//! * block `A = sum_{mu,nu} 1/2 (V_mu + V_nu) P^spin_{mu,nu} d2 S_{mu,nu}`
//!   (the ground spin-potential fold against the overlap curvature 窶・the
//!   mirror of the direct-Pulay SCC potential curvature), and
//! * the response x frozen cross `(K_W dm_total^x) . dm_frozen^y` with the
//!   frozen-orbital magnetization chain `dm_frozen_l = sum_{mu in l, nu}
//!   P^spin_{mu,nu} dS_{mu,nu}` 窶・the mirror of the charge assembly's
//!   scalar-derivative term `(K dq_total^x) . (P dS^y chain)`. The frozen
//!   quadratic `dm_f K dm_f` is contained ONCE in this cross term (because
//!   `dm_total` includes the frozen chain), so no separate frozen kernel
//!   block exists 窶・same convention as the charge sector.

use crate::basis::BasisSet;
use crate::error::{Gfn2Error, Result};
use crate::integrals::{contracted_pair_with_derivatives, contracted_pair_with_second_derivatives};
use crate::linalg::{matrix_vector_product, Matrix};
use crate::spin::SpinPolarizationParameters;
use crate::system::PeriodicSystem;

/// The complete open-shell / spin-polarized relaxed response block:
/// channel eigensolves, the coupled spin CPHF, the `-2 U rhs` response form,
/// and (for spin-polarized references) the fixed-orbital spin blocks.
#[allow(clippy::too_many_arguments)]
pub(crate) fn open_shell_gamma_relaxed_response_hessian(
    system: &PeriodicSystem,
    model: &crate::model::Gfn2PbcModel,
    electronic: &crate::electronic::ElectronicResult,
    options: &super::HessianOptions,
    shell_scc_kernel: &Matrix,
    derivative_potential: crate::cphf::CphfDerivativePotential<'_>,
    ao_options: crate::cphf::AoDerivativeOptions,
    cphf_options: crate::cphf::CphfOptions,
) -> Result<Matrix> {
    use crate::cphf::{solve_spin_gamma_cartesian_cphf, SpinChannelRef};
    use crate::linalg::lowdin_solve_generalized;
    use crate::spin::{apply_spin_polarization_fock, spin_polarization_state};

    let basis = &electronic.basis;
    let overlap = &electronic.integrals.overlap;
    let spin_polarized = electronic.spin_polarization_energy != 0.0;
    let spin_params = if spin_polarized {
        let eo = options.electronic_options.as_ref().ok_or_else(|| {
            Gfn2Error::InvalidInput(
                "spin-polarized analytic Hessian requires HessianOptions.electronic_options \
                 (the spin-polarization parameters)"
                    .to_string(),
            )
        })?;
        if !eo.spin_polarization.enabled {
            return Err(Gfn2Error::InvalidInput(
                "spin-polarized analytic Hessian: the reference carries a spin energy but \
                 electronic_options.spin_polarization is disabled"
                    .to_string(),
            ));
        }
        Some(eo.spin_polarization.parameters)
    } else {
        None
    };
    // A gapped reference is integer to well below 1e-6 and is snapped, so its
    // Hessian is unchanged; a Fermi-smeared one keeps its fractional values and
    // the CPHF entry point routes it to the Mermin response instead of the
    // occupied-virtual amplitude solver.
    let (occ_a, occ_b) = crate::cphf::prepared_channel_occupations(
        &electronic.alpha_occupations,
        &electronic.beta_occupations,
    )?;
    let (eig_a, eig_b, potentials, w_kernel) = if let Some(params) = spin_params.as_ref() {
        let state = spin_polarization_state(
            basis,
            params,
            &electronic.spin_shell_magnetizations,
        )?;
        let (fa, fb) =
            apply_spin_polarization_fock(basis, overlap, &electronic.fock, &state.shell_potentials)?;
        let eig_a = lowdin_solve_generalized(&fa, overlap, 1.0e-10)?;
        let eig_b = lowdin_solve_generalized(&fb, overlap, 1.0e-10)?;
        let w_kernel = crate::cphf::spin_shell_kernel(basis, params)?;
        (eig_a, eig_b, state.shell_potentials, w_kernel)
    } else {
        let eig = lowdin_solve_generalized(&electronic.fock, overlap, 1.0e-10)?;
        let nshell = basis.shells.len();
        (
            eig.clone(),
            eig,
            vec![0.0_f64; nshell],
            Matrix::zeros(nshell, nshell),
        )
    };
    let result = solve_spin_gamma_cartesian_cphf(
        system,
        &model.params,
        basis,
        shell_scc_kernel,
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
        &potentials,
        overlap,
        &electronic.coordination_numbers,
        ao_options,
        cphf_options,
        derivative_potential,
        // A Fermi-smeared reference routes itself through the Mermin solver,
        // which needs the temperature that produced the smear. `None` here is
        // not silently ignored: the solver refuses a fractional reference
        // without a temperature, and an integer one never asks.
        options
            .electronic_options
            .as_ref()
            .map(|o| o.electronic_temperature),
    )?;
    if !result.converged {
        return Err(Gfn2Error::InvalidInput(format!(
            "open-shell CPHF Hessian response did not converge; residual {:.3e}",
            result.max_residual_norm
        )));
    }
    // The spin CPHF built the spin-summed dP^x / dW^x with the FULL
    // per-channel perturbed Fock folds; the validated closed-shell assembly
    // contracts them against the geometry-derivative integrals. The AES dW
    // fold already happened per channel inside the spin CPHF, so the
    // assembly must not re-add it (`response_w_includes_aes = true`); the
    // AES multipole cross/partner terms are spin-independent and still
    // assembled from the spin-summed density response.
    let mut hessian = super::cphf_gamma::gamma_cphf_response_hessian(
        system,
        model,
        electronic,
        options,
        &eig_a.vectors,
        &result.derivative_matrices,
        &result.total_density_responses,
        &result.total_energy_weighted_responses,
        true,
    )?;
    if let Some(params) = spin_params.as_ref() {
        let spin_density = electronic.spin_density.as_ref().ok_or_else(|| {
            Gfn2Error::InvalidInput(
                "spin-polarized Hessian: the reference carries no AO spin density".to_string(),
            )
        })?;
        let (fixed, dm_frozen) = spin_polarization_frozen_blocks(
            system,
            basis,
            spin_density,
            &electronic.spin_shell_magnetizations,
            params,
        )?;
        for (dst, src) in hessian.as_mut_slice().iter_mut().zip(fixed.as_slice()) {
            *dst += *src;
        }
        // Response x frozen spin cross: column x carries the full-response
        // spin potential `K_W dm_total^x` contracted with the frozen
        // magnetization chain over every gradient direction y (the mirror of
        // the charge assembly's scalar-derivative term).
        let ndim = 3 * system.atoms.len();
        let nshell = basis.shells.len();
        for col in 0..ndim {
            let v_s = matrix_vector_product(&w_kernel, &result.spin_responses[col])?;
            for row in 0..ndim {
                let mut acc = 0.0;
                for s in 0..nshell {
                    acc += v_s[s] * dm_frozen[row][s];
                }
                hessian[(row, col)] += acc;
            }
        }
        // Spin-fold x response-density cross: `sum 1/2 (V_mu + V_nu)
        // dP_spin^x dS^y` 窶・the spin mirror of the charge-fold x dP term the
        // shared assembly carries via the prepared-pair `scalar_shift`
        // (`DensityResponsePulayContext`), which is charge-only.
        let fold_cross = spin_fold_response_cross(
            system,
            basis,
            &electronic.spin_shell_magnetizations,
            params,
            &result.spin_density_responses,
        )?;
        for (dst, src) in hessian.as_mut_slice().iter_mut().zip(fold_cross.as_slice()) {
            *dst += *src;
        }
        symmetrize_local(&mut hessian);
    }
    Ok(hessian)
}

fn symmetrize_local(matrix: &mut Matrix) {
    let n = matrix.rows();
    for i in 0..n {
        for j in (i + 1)..n {
            let avg = 0.5 * (matrix[(i, j)] + matrix[(j, i)]);
            matrix[(i, j)] = avg;
            matrix[(j, i)] = avg;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::{compute_hessian, HessianMode, HessianOptions, HESSIAN_CPHF_DEFAULTS};
    use crate::electronic::{run_electronic_core, ElectronicOptions};
    use crate::math::Vec3;
    use crate::model::Gfn2PbcModel;
    use crate::native_gradient::{native_analytic_gradient, NativeAnalyticGradientOptions};
    use crate::params::Gfn2Parameters;
    use crate::spin::{SpinPolarizationOptions, SpinPolarizationParameters};
    use crate::system::{Atom, PeriodicSystem};

    fn water_cation() -> PeriodicSystem {
        let b = 1.8897259886_f64;
        PeriodicSystem::new(
            vec![
                Atom {
                    z: 8,
                    position: Vec3::new(0.0, -0.0024138852 * b, 0.0),
                },
                Atom {
                    z: 1,
                    position: Vec3::new(0.7620624543 * b, 0.5872069426 * b, 0.02 * b),
                },
                Atom {
                    z: 1,
                    position: Vec3::new(-0.7620624543 * b, 0.5872069426 * b, 0.0),
                },
            ],
            None,
        )
    }

    /// THE open-shell analytic-Hessian acceptance: the full relaxed Hessian
    /// of the water cation (all terms: CN + D4 + AES) against the central FD
    /// of the validated spin-complete analytic gradient, with the BUNDLED
    /// spGFN2 spin constants when `spinpol` is on.
    fn acceptance(spinpol: bool) {
        let params = Gfn2Parameters::bundled_gfn2().unwrap();
        let model = Gfn2PbcModel::new(params);
        let mut eo = ElectronicOptions::default();
        eo.charge = 1.0;
        eo.unpaired_electrons = Some(1);
        if spinpol {
            eo.spin_polarization = SpinPolarizationOptions {
                enabled: true,
                parameters: SpinPolarizationParameters::bundled_spin_gfn2().unwrap(),
            };
        }
        eo.charge_tolerance = 1.0e-12;
        eo.final_polish_iterations = 40;
        let system = water_cation();
        let electronic = run_electronic_core(&system, &model, eo.clone()).unwrap();
        if spinpol {
            assert!(electronic.spin_polarization_energy != 0.0);
        }
        let result = compute_hessian(
            &system,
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
                electronic_options: Some(eo.clone()),
                cphf: HESSIAN_CPHF_DEFAULTS,
            },
        )
        .unwrap();
        assert_eq!(result.mode_used, HessianMode::Analytic);
        // FD of the analytic gradient, seeded from the reference charges.
        let grad_at = |displaced: &PeriodicSystem| -> Vec<f64> {
            let mut seeded = eo.clone();
            seeded.initial_atomic_charges = Some(electronic.atomic_charges.clone());
            seeded.initial_shell_charges = Some(electronic.shell_charges.clone());
            let r = native_analytic_gradient(
                displaced,
                &model,
                NativeAnalyticGradientOptions {
                    electronic: seeded,
                    include_repulsion: true,
                    include_scc: true,
                    include_d4: true,
                    include_aes: true,
                    scf_tolerance_cap: 1.0e-12,
                    compute_stress: false,
                },
            )
            .unwrap();
            r.gradient.iter().flat_map(|g| [g.x, g.y, g.z]).collect()
        };
        let ndim = 3 * system.atoms.len();
        let step = 1.0e-4;
        let mut max_abs = 0.0_f64;
        for col in 0..ndim {
            let mut plus = system.clone();
            let mut minus = system.clone();
            let atom = col / 3;
            match col % 3 {
                0 => {
                    plus.atoms[atom].position.x += step;
                    minus.atoms[atom].position.x -= step;
                }
                1 => {
                    plus.atoms[atom].position.y += step;
                    minus.atoms[atom].position.y -= step;
                }
                _ => {
                    plus.atoms[atom].position.z += step;
                    minus.atoms[atom].position.z -= step;
                }
            }
            let gp = grad_at(&plus);
            let gm = grad_at(&minus);
            for row in 0..ndim {
                let fd = (gp[row] - gm[row]) / (2.0 * step);
                max_abs = max_abs.max((result.hessian[(row, col)] - fd).abs());
            }
        }
        println!(
            "open-shell analytic Hessian (spinpol = {spinpol}): max |analytic - FD| = \
             {max_abs:.3e}"
        );
        assert!(
            max_abs < 1.0e-6,
            "open-shell analytic Hessian vs gradient FD: {max_abs:.3e}"
        );
    }

    #[test]
    fn open_shell_uhf_analytic_hessian_matches_gradient_fd() {
        acceptance(false);
    }

    #[test]
    fn spin_polarized_analytic_hessian_matches_gradient_fd() {
        acceptance(true);
    }

    /// A hydroxyl radical: its degenerate beta pi levels smear at 300 K, so the
    /// reference is genuinely FRACTIONAL rather than merely odd-electron.
    fn hydroxyl_radical() -> PeriodicSystem {
        let b = 1.8897259886_f64;
        PeriodicSystem::new(
            vec![
                Atom {
                    z: 8,
                    position: Vec3::new(0.0, 0.0, 0.0),
                },
                Atom {
                    z: 1,
                    position: Vec3::new(0.9697 * b, 0.0, 0.0),
                },
            ],
            None,
        )
    }

    /// THE fractional-occupation acceptance: the full relaxed Hessian of a
    /// Fermi-SMEARED open shell against the central FD of the analytic
    /// gradient.
    ///
    /// This is the case the integer-occupation guard rejected outright before
    /// v0.6.0, and the one that actually fires on the training set - 108 of the
    /// 720 frequency structures are open shell and the small radical diatomics
    /// (CaBr, GaO, NSe) smear their degenerate pi levels exactly like OH does.
    ///
    /// It is also the ONLY test that pins the MAGNITUDE of the occupation
    /// response. The per-channel conservation test in `cphf::tests` is blind to
    /// the occupation SCALE (a uniform factor of two cancels out of both
    /// `mu^x` and `sum_p f_p^x = 0`), so the spatial-versus-channel Fermi
    /// derivative - a factor of two on every smeared level - can only be caught
    /// here, against a real second derivative.
    ///
    /// Both halves of that claim were checked by mutation, not assumed: with
    /// `ChannelMermin` switched to `OccupationScale::Spatial`, the conservation
    /// test still passed (3.5e-14 / 5.0e-14, well inside its 1e-9 gate) while
    /// BOTH tests here failed - the doubled susceptibility drove the AES
    /// self-consistency to diverge (4.5e-1 against a best of 1.8e-1). A smaller
    /// error would not diverge and would be caught by the FD comparison
    /// instead; keep both mechanisms.
    fn smeared_acceptance(spinpol: bool) {
        let params = Gfn2Parameters::bundled_gfn2().unwrap();
        let model = Gfn2PbcModel::new(params);
        let mut eo = ElectronicOptions::default();
        eo.charge = 0.0;
        eo.unpaired_electrons = Some(1);
        if spinpol {
            eo.spin_polarization = SpinPolarizationOptions {
                enabled: true,
                parameters: SpinPolarizationParameters::bundled_spin_gfn2().unwrap(),
            };
        }
        eo.charge_tolerance = 1.0e-12;
        eo.final_polish_iterations = 40;
        let system = hydroxyl_radical();
        let electronic = run_electronic_core(&system, &model, eo.clone()).unwrap();

        // Non-vacuous: on integer occupations this would quietly exercise the
        // amplitude solver and prove nothing about the Mermin path.
        assert!(
            crate::cphf::spin_occupations_are_fractional(
                &electronic.alpha_occupations,
                &electronic.beta_occupations,
            ),
            "OH must smear for this test to reach the Mermin path; alpha {:?} beta {:?}",
            electronic.alpha_occupations,
            electronic.beta_occupations
        );

        let result = compute_hessian(
            &system,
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
                electronic_options: Some(eo.clone()),
                cphf: HESSIAN_CPHF_DEFAULTS,
            },
        )
        .unwrap();
        assert_eq!(
            result.mode_used,
            HessianMode::Analytic,
            "a smeared open shell must no longer be routed to FD"
        );

        let grad_at = |displaced: &PeriodicSystem| -> Vec<f64> {
            let mut seeded = eo.clone();
            seeded.initial_atomic_charges = Some(electronic.atomic_charges.clone());
            seeded.initial_shell_charges = Some(electronic.shell_charges.clone());
            let r = native_analytic_gradient(
                displaced,
                &model,
                NativeAnalyticGradientOptions {
                    electronic: seeded,
                    include_repulsion: true,
                    include_scc: true,
                    include_d4: true,
                    include_aes: true,
                    scf_tolerance_cap: 1.0e-12,
                    compute_stress: false,
                },
            )
            .unwrap();
            r.gradient.iter().flat_map(|g| [g.x, g.y, g.z]).collect()
        };
        let ndim = 3 * system.atoms.len();
        let step = 1.0e-4;
        let mut max_abs = 0.0_f64;
        for col in 0..ndim {
            let mut plus = system.clone();
            let mut minus = system.clone();
            let atom = col / 3;
            match col % 3 {
                0 => {
                    plus.atoms[atom].position.x += step;
                    minus.atoms[atom].position.x -= step;
                }
                1 => {
                    plus.atoms[atom].position.y += step;
                    minus.atoms[atom].position.y -= step;
                }
                _ => {
                    plus.atoms[atom].position.z += step;
                    minus.atoms[atom].position.z -= step;
                }
            }
            let gp = grad_at(&plus);
            let gm = grad_at(&minus);
            for row in 0..ndim {
                let fd = (gp[row] - gm[row]) / (2.0 * step);
                max_abs = max_abs.max((result.hessian[(row, col)] - fd).abs());
            }
        }
        println!(
            "SMEARED open-shell analytic Hessian (spinpol = {spinpol}): \
             max |analytic - FD| = {max_abs:.3e}"
        );
        assert!(
            max_abs < 1.0e-6,
            "smeared open-shell analytic Hessian vs gradient FD: {max_abs:.3e}"
        );
    }

    #[test]
    fn smeared_open_shell_uhf_analytic_hessian_matches_gradient_fd() {
        smeared_acceptance(false);
    }

    #[test]
    fn smeared_spin_polarized_analytic_hessian_matches_gradient_fd() {
        smeared_acceptance(true);
    }
}

/// `out[(y, x)] = sum_pairs 1/2 (V_mu + V_nu) dP_spin^x_{mu,nu}
/// dS^y_{mu,nu}` 窶・the ground spin potential folded against the SPIN density
/// response and the overlap derivative (molecular Gamma only).
fn spin_fold_response_cross(
    system: &PeriodicSystem,
    basis: &BasisSet,
    spin_shell_magnetizations: &[f64],
    spin_params: &SpinPolarizationParameters,
    spin_density_responses: &[Matrix],
) -> Result<Matrix> {
    let nat = system.atoms.len();
    let ndim = 3 * nat;
    if spin_density_responses.len() != ndim {
        return Err(Gfn2Error::InvalidInput(
            "spin fold cross: response coordinate count mismatch".to_string(),
        ));
    }
    let state =
        crate::spin::spin_polarization_state(basis, spin_params, spin_shell_magnetizations)?;
    let potentials = &state.shell_potentials;
    let mut ao_by_atom: Vec<Vec<usize>> = vec![Vec::new(); nat];
    for (idx, ao) in basis.aos.iter().enumerate() {
        ao_by_atom[ao.atom_index].push(idx);
    }
    let mut out = Matrix::zeros(ndim, ndim);
    for i in 0..nat {
        for j in 0..nat {
            if i == j {
                continue;
            }
            let ri = system.atoms[i].position;
            let rj = system.atoms[j].position;
            for &mu in &ao_by_atom[i] {
                let v_mu = potentials[basis.aos[mu].shell_index];
                for &nu in &ao_by_atom[j] {
                    let v_nu = potentials[basis.aos[nu].shell_index];
                    let fold = 0.5 * (v_mu + v_nu);
                    if fold.abs() < 1.0e-18 {
                        continue;
                    }
                    let (_, d_bra, d_ket) =
                        contracted_pair_with_derivatives(&basis.aos[mu], &basis.aos[nu], ri, rj);
                    let db = d_bra[0].to_array();
                    let dk = d_ket[0].to_array();
                    for col in 0..ndim {
                        let dp = spin_density_responses[col][(mu, nu)];
                        if dp.abs() < 1.0e-18 {
                            continue;
                        }
                        let w = fold * dp;
                        for axis in 0..3 {
                            out[(3 * i + axis, col)] += w * db[axis];
                            out[(3 * j + axis, col)] += w * dk[axis];
                        }
                    }
                }
            }
        }
    }
    Ok(out)
}

/// The fixed-orbital spin-polarization block `A` (the ground spin-potential
/// fold against the overlap curvature) together with the frozen-orbital
/// magnetization chain `dm_frozen[coord][shell] = sum_{mu in shell, nu}
/// P^spin_{mu,nu} dS_{mu,nu}/dR_coord` needed by the response cross term.
/// Molecular Gamma references only; the dispatcher restricts accordingly.
pub(crate) fn spin_polarization_frozen_blocks(
    system: &PeriodicSystem,
    basis: &BasisSet,
    spin_density: &Matrix,
    spin_shell_magnetizations: &[f64],
    spin_params: &SpinPolarizationParameters,
) -> Result<(Matrix, Vec<Vec<f64>>)> {
    if system.lattice.is_some() {
        return Err(Gfn2Error::InvalidInput(
            "spin-polarization Hessian blocks are molecular-only for now".to_string(),
        ));
    }
    let nat = system.atoms.len();
    let ndim = 3 * nat;
    let n = basis.len();
    if spin_density.rows() != n || spin_density.cols() != n {
        return Err(Gfn2Error::InvalidInput(
            "spin Hessian: spin density shape mismatch".to_string(),
        ));
    }
    let state =
        crate::spin::spin_polarization_state(basis, spin_params, spin_shell_magnetizations)?;
    let potentials = &state.shell_potentials;
    let nshell = basis.shells.len();

    let mut ao_by_atom: Vec<Vec<usize>> = vec![Vec::new(); nat];
    for (idx, ao) in basis.aos.iter().enumerate() {
        ao_by_atom[ao.atom_index].push(idx);
    }

    let mut hessian = Matrix::zeros(ndim, ndim);
    let mut dm_frozen = vec![vec![0.0_f64; nshell]; ndim];
    for i in 0..nat {
        for j in 0..nat {
            if i == j {
                continue;
            }
            let ri = system.atoms[i].position;
            let rj = system.atoms[j].position;
            for &mu in &ao_by_atom[i] {
                let v_mu = potentials[basis.aos[mu].shell_index];
                let sh_mu = basis.aos[mu].shell_index;
                for &nu in &ao_by_atom[j] {
                    let p = spin_density[(mu, nu)];
                    if p.abs() < 1.0e-18 {
                        continue;
                    }
                    let v_nu = potentials[basis.aos[nu].shell_index];
                    let sh_nu = basis.aos[nu].shell_index;
                    let weight = p * 0.5 * (v_mu + v_nu);
                    // First derivatives feed the dm chain (block B).
                    let (_, d_bra, d_ket) =
                        contracted_pair_with_derivatives(&basis.aos[mu], &basis.aos[nu], ri, rj);
                    for axis in 0..3 {
                        let db = match axis {
                            0 => d_bra[0].x,
                            1 => d_bra[0].y,
                            _ => d_bra[0].z,
                        };
                        let dk = match axis {
                            0 => d_ket[0].x,
                            1 => d_ket[0].y,
                            _ => d_ket[0].z,
                        };
                        // dm attribution follows the Mulliken row shell; the
                        // symmetric (nu, mu) ordered pair is enumerated
                        // separately by the double loop.
                        dm_frozen[3 * i + axis][sh_mu] += p * db;
                        dm_frozen[3 * j + axis][sh_mu] += p * dk;
                        let _ = sh_nu;
                    }
                    // Second derivatives feed the spin-potential fold (block A).
                    let second = contracted_pair_with_second_derivatives(
                        &basis.aos[mu],
                        &basis.aos[nu],
                        ri,
                        rj,
                    );
                    for a_axis in 0..3 {
                        for b_axis in 0..3 {
                            let bb = second.h_bra_bra[0][a_axis][b_axis];
                            let bk = second.h_bra_ket[0][a_axis][b_axis];
                            let kb = second.h_bra_ket[0][b_axis][a_axis];
                            let kk = second.h_ket_ket[0][a_axis][b_axis];
                            hessian[(3 * i + a_axis, 3 * i + b_axis)] += weight * bb;
                            hessian[(3 * i + a_axis, 3 * j + b_axis)] += weight * bk;
                            hessian[(3 * j + a_axis, 3 * i + b_axis)] += weight * kb;
                            hessian[(3 * j + a_axis, 3 * j + b_axis)] += weight * kk;
                        }
                    }
                }
            }
        }
    }
    symmetrize_local(&mut hessian);
    Ok((hessian, dm_frozen))
}
