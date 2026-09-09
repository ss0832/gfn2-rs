// SPDX-License-Identifier: GPL-3.0-or-later
//! Long-range-corrected (LC/OFX) Gamma-point SCC path and the AO-space Fock
//! DIIS machinery it uses instead of the charge-space accelerators.

use crate::aes::{prepare_ewald_aes_potential_cache, AesPotentials};
use crate::basis::{BasisOptions, BasisSet};
use crate::coordination::CoordinationOptions;
use crate::dispersion::{default_d4_options_from_system, D4SelfConsistent};
use crate::error::{Gfn2Error, Result};
use crate::integrals::IntegralOptions;
use crate::linalg::{lowdin_orthogonalizer, lowdin_solve_with_orthogonalizer, Matrix};
use crate::model::Gfn2PbcModel;
use crate::occupations::{resolve_spin_specification, spin_channel_occupations};
use crate::spin::{
    apply_spin_polarization_fock, shell_magnetizations_from_spin_density, spin_polarization_state,
};
use crate::system::PeriodicSystem;

use super::scc_common::{
    apply_mo_level_shift, build_fock_gamma_from_image_pairs,
    build_h0_gamma_with_cn_from_image_pairs, build_shell_scc_kernel, density_from_coefficients,
    energy_weighted_density_from_coefficients, integral_matrices_from_image_pairs,
    mulliken_and_multipoles_from_image_pairs, normalized_level_shift, one_electron_energy,
    precompute_ao_image_integral_pairs, shell_resolved_scc_energy_from_kernel_or_direct,
    shell_resolved_scc_potential_from_kernel_or_direct, third_order_energy,
    update_active_level_shift,
};
use super::{
    aes_potentials_for_scf, apply_d4_cutoff_options, effective_coordination_cutoff, matrix_add,
    matrix_sub, resolve_eeqbc_d4_charges, ElectronicOptions, ElectronicResult, LcResultData,
};

/// Experimental range-separated exchange (LC-omega-xTB-style) SCF.
///
/// Spin-resolved (unrestricted) GFN2 with an added range-separated exact
/// exchange `K^s = c_SR K_Eq37[Gamma^SR] + c_LR K_Eq37[Gamma^LR]` acting on the
/// density fluctuation `dP` (default) or the full density. Because `K^s` depends
/// on the full AO density, convergence uses spin-block commutator DIIS on the AO
/// Fock matrices rather than the SCC-state mixer. Non-PBC molecules only.
///
/// Kernel/exchange references are in [`crate::range_separation`] and
/// [`crate::lr_exchange`]. The commutator DIIS accelerator follows
/// P. Pulay, "Improved SCF convergence acceleration," J. Comput. Chem. 3,
/// 556-560 (1982). doi:10.1002/jcc.540030413.
// pub(crate) for the module split
pub(crate) fn run_electronic_core_lc_gamma(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    options: ElectronicOptions,
) -> Result<ElectronicResult> {
    // ---- gating: opt-in, non-PBC molecule ----
    if system.lattice.is_some() {
        return Err(Gfn2Error::InvalidInput(
            "experimental range-separated GFN2 (LC-omega) supports non-periodic molecules only"
                .to_string(),
        ));
    }
    if let Some(mesh) = options.kpoint_grid {
        if mesh != [1, 1, 1] {
            return Err(Gfn2Error::InvalidInput(
                "experimental range-separated GFN2 does not support a nontrivial k-point grid"
                    .to_string(),
            ));
        }
    }
    // Finite electronic temperature (Fermi/Mermin smearing) is supported on the
    // LC/OFX path: the spin-resolved occupations below thread
    // `options.electronic_temperature` and the energy is the Mermin free energy.
    let range_sep = options.range_separation.unwrap_or_default();
    if range_sep.enabled
        && !(0.0..=crate::range_separation::OMEGA_MAX_SUPPORTED).contains(&range_sep.omega)
    {
        return Err(Gfn2Error::InvalidInput(format!(
            "range-separation omega must be in [0, {}] bohr^-1, got {}",
            crate::range_separation::OMEGA_MAX_SUPPORTED,
            range_sep.omega
        )));
    }

    let params = &model.params;
    let basis = BasisSet::build(
        system,
        params,
        BasisOptions {
            nprim: options.nprim,
        },
    )?;
    if basis.is_empty() {
        return Err(Gfn2Error::InvalidInput("empty AO basis".to_string()));
    }
    if options.spin_polarization.enabled {
        options
            .spin_polarization
            .parameters
            .require_basis_coverage(&basis)?;
    }
    let n = basis.len();

    let integral_cutoff = if options.integral_cutoff > 0.0 {
        options.integral_cutoff
    } else {
        model.cutoffs.integral
    };
    let image_integral_pairs = precompute_ao_image_integral_pairs(
        system,
        params,
        &basis,
        IntegralOptions {
            cutoff: integral_cutoff,
            screening_threshold: options.integral_screening,
        },
    )?;
    let integrals = integral_matrices_from_image_pairs(basis.len(), &image_integral_pairs);
    let overlap = integrals.overlap.clone();
    let orthogonalizer = lowdin_orthogonalizer(&overlap, options.eigen_tolerance)?;
    let cn_cutoff = effective_coordination_cutoff(system, &options, model);
    let coordination = if options.enable_cn_hamiltonian || options.enable_d4 {
        {
            let cn_radii = crate::coordination::cn_radii_for_system(&model.params, system)?;
            crate::coordination::coordination_numbers_with_options_and_radii(
                system,
                CoordinationOptions {
                    cutoff: cn_cutoff,
                    smooth_width: options.coordination_smoothing.max(0.0),
                    ..CoordinationOptions::default()
                },
                &cn_radii,
            )?
        }
    } else {
        vec![0.0; system.atoms.len()]
    };
    let h0 = build_h0_gamma_with_cn_from_image_pairs(
        &basis,
        &image_integral_pairs,
        if options.enable_cn_hamiltonian {
            Some(coordination.as_slice())
        } else {
            None
        },
    )?;
    let shell_scc_kernel = build_shell_scc_kernel(
        system,
        params,
        &basis,
        model.cutoffs.scc_short_range,
        model.ewald,
        model.pbc_electrostatics,
    )?;

    let nelec = basis.total_reference_electrons - options.charge;
    if nelec <= 0.0 {
        return Err(Gfn2Error::InvalidInput(format!(
            "non-positive electron count {nelec}"
        )));
    }
    let spin_spec =
        resolve_spin_specification(nelec, options.unpaired_electrons, options.multiplicity)?;
    let n_total = nelec.round() as i64;
    let n_alpha = ((n_total + spin_spec.unpaired_electrons as i64) / 2) as f64;
    let n_beta = ((n_total - spin_spec.unpaired_electrons as i64) / 2) as f64;

    let mut d4_options = default_d4_options_from_system(system);
    apply_d4_cutoff_options(&mut d4_options, &options, cn_cutoff);
    if options.d4_cutoff <= 0.0 && model.cutoffs.d4 <= 0.0 {
        d4_options.cutoff = 0.0;
    }
    if options.d4_atm_cutoff <= 0.0 && model.cutoffs.d4 <= 0.0 {
        d4_options.atm_cutoff = 0.0;
    }
    if options.d4_cn_cutoff <= 0.0 && cn_cutoff <= 0.0 {
        d4_options.cn_cutoff = 0.0;
    }
    let d4_model = D4SelfConsistent::new(d4_options);
    // SCF-independent EEQ-BC charges for D4 (non-periodic), computed once and
    // shared by every SCF path. `None` unless `d4_charge_source == EeqBc`
    // (errors on a periodic system, which EEQ-BC does not yet support).
    let eeqbc_d4_charges = resolve_eeqbc_d4_charges(system, &options)?;

    let nat = system.atoms.len();
    let aes_cutoff = if options.aes_cutoff > 0.0 {
        options.aes_cutoff
    } else {
        model.cutoffs.aes
    };
    let aes_potential_cache = if options.enable_aes_scf {
        prepare_ewald_aes_potential_cache(
            system,
            params,
            model.ewald,
            model.pbc_electrostatics.charged_cell,
            aes_cutoff,
        )?
    } else {
        None
    };
    let repulsion_energy = model.repulsion_energy(system)?;
    let reference_density_total = crate::lr_exchange::reference_density(&basis);
    let rsx = if range_sep.has_exchange() {
        Some(crate::lr_exchange::RangeSeparatedExchange::build(
            system, params, &basis, &range_sep,
        )?)
    } else {
        None
    };
    // Omega-independent one-center d correction (lambda = 1 prototype). Inert if
    // the system has no d shells.
    let one_center_ctx = match options.one_center_d.is_active() {
        true => {
            let d_only = matches!(
                options.one_center_d.mode,
                crate::range_separation::OneCenterDMode::DOnlyJk
            );
            let ctx = crate::one_center_d::OneCenterDContext::build(&basis, 1.0, d_only)?;
            if ctx.is_empty() {
                None
            } else {
                Some(ctx)
            }
        }
        false => None,
    };
    // Per-spin reference density P0/2 (the one-center d acts on the fluctuation).
    let mut half_p0 = reference_density_total.clone();
    for v in half_p0.as_mut_slice() {
        *v *= 0.5;
    }

    // Initial guess: GFN2 common Fock at zero shell charges.
    let zero_shell = vec![0.0; basis.shells.len()];
    let guess_fock = build_fock_gamma_from_image_pairs(
        system,
        params,
        &basis,
        &h0,
        &image_integral_pairs,
        lc_cn_slice(options.enable_cn_hamiltonian, &coordination),
        &zero_shell,
        Some(&shell_scc_kernel),
        None,
        None,
        model.cutoffs.scc_short_range,
        model.ewald,
        model.pbc_electrostatics,
    )?;
    let guess_eig =
        lowdin_solve_with_orthogonalizer(&guess_fock, &orthogonalizer, options.eigen_tolerance)?;
    let occ_a0 =
        spin_channel_occupations(&guess_eig.values, n_alpha, options.electronic_temperature)?;
    let occ_b0 =
        spin_channel_occupations(&guess_eig.values, n_beta, options.electronic_temperature)?;
    let mut p_alpha = density_from_coefficients(&guess_eig.vectors, &occ_a0.occupations)?;
    let mut p_beta = density_from_coefficients(&guess_eig.vectors, &occ_b0.occupations)?;

    let tol = options.charge_tolerance.max(1.0e-12);
    let mut diis = LcFockDiis::new(options.scf_diis_size.max(1));
    let mut converged = false;
    let mut iterations = 0usize;
    let mut prev_energy = f64::INFINITY;
    let mut prev_resid = f64::INFINITY;
    let mut residual_history: Vec<f64> = Vec::new();
    let mut prev_fock_alpha: Option<Matrix> = None;
    let mut prev_fock_beta: Option<Matrix> = None;
    let fallback_mix = options.mixing.clamp(0.05, 0.6);
    let mut active_level_shift = normalized_level_shift(options.level_shift);
    let mut alpha_level_shift_reference: Option<(Matrix, Vec<f64>)> = None;
    let mut beta_level_shift_reference: Option<(Matrix, Vec<f64>)> = None;

    for iter in 1..=options.max_scf.max(1) {
        iterations = iter;
        let density = matrix_add(&p_alpha, &p_beta)?;
        let spin_density = matrix_sub(&p_alpha, &p_beta)?;
        let (analysis, multipoles) = mulliken_and_multipoles_from_image_pairs(
            system,
            &basis,
            &image_integral_pairs,
            &density,
        )?;
        let d4 = if options.enable_d4 {
            d4_model.energy_and_potential_with_cn(
                system,
                params,
                &analysis.atomic_charges,
                &coordination,
            )?
        } else {
            crate::dispersion::D4Energy {
                energy: 0.0,
                pair_energy: 0.0,
                atm_energy: 0.0,
                atomic_potential: vec![0.0; nat],
                coordination_numbers: coordination.clone(),
            }
        };
        let aes_potential = if options.enable_aes_scf {
            Some(aes_potentials_for_scf(
                &aes_potential_cache,
                system,
                params,
                &multipoles,
                model,
                aes_cutoff,
            )?)
        } else {
            None
        };
        let common_fock = build_fock_gamma_from_image_pairs(
            system,
            params,
            &basis,
            &h0,
            &image_integral_pairs,
            lc_cn_slice(options.enable_cn_hamiltonian, &coordination),
            &analysis.shell_charges,
            Some(&shell_scc_kernel),
            Some(&d4.atomic_potential),
            aes_potential.as_ref(),
            model.cutoffs.scc_short_range,
            model.ewald,
            model.pbc_electrostatics,
        )?;
        let (mut fock_alpha, mut fock_beta, spin_energy) = if options.spin_polarization.enabled {
            let spin_mags =
                shell_magnetizations_from_spin_density(&basis, &overlap, &spin_density)?;
            let spin_state =
                spin_polarization_state(&basis, &options.spin_polarization.parameters, &spin_mags)?;
            let (fa, fb) = apply_spin_polarization_fock(
                &basis,
                &overlap,
                &common_fock,
                &spin_state.shell_potentials,
            )?;
            (fa, fb, spin_state.energy)
        } else {
            (common_fock.clone(), common_fock.clone(), 0.0)
        };
        let (k_alpha, k_beta, e_lrx) = match &rsx {
            Some(rsx) => rsx.energy_and_fock(&overlap, &p_alpha, &p_beta)?,
            None => (Matrix::zeros(n, n), Matrix::zeros(n, n), 0.0),
        };
        lc_add_in_place(&mut fock_alpha, &k_alpha);
        lc_add_in_place(&mut fock_beta, &k_beta);
        let e_one_center = match &one_center_ctx {
            Some(oc) => {
                let dp_alpha = matrix_sub(&p_alpha, &half_p0)?;
                let dp_beta = matrix_sub(&p_beta, &half_p0)?;
                oc.apply(
                    &dp_alpha,
                    &dp_beta,
                    &overlap,
                    &mut fock_alpha,
                    &mut fock_beta,
                )
            }
            None => 0.0,
        };

        let electronic_energy = one_electron_energy(&density, &h0);
        let isotropic_scc = shell_resolved_scc_energy_from_kernel_or_direct(
            Some(&shell_scc_kernel),
            system,
            params,
            &basis,
            &analysis.shell_charges,
            model.cutoffs.scc_short_range,
            model.ewald,
            model.pbc_electrostatics,
        )?;
        let third_order = third_order_energy(params, &basis, &analysis.shell_charges)?;
        let aes_energy = aes_potential.as_ref().map(|a| a.energy).unwrap_or(0.0);
        let energy = electronic_energy
            + repulsion_energy
            + isotropic_scc
            + third_order
            + d4.energy
            + spin_energy
            + aes_energy
            + e_lrx
            + e_one_center;

        let err_alpha = lc_ao_commutator(&overlap, &p_alpha, &fock_alpha)?;
        let err_beta = lc_ao_commutator(&overlap, &p_beta, &fock_beta)?;
        let resid = lc_max_abs(&err_alpha).max(lc_max_abs(&err_beta));
        // The LC path iterates on the Fock commutator rather than on charges,
        // so its residual is not the same quantity as the other drivers'. It
        // is recorded in the same slot because what a reader wants from it is
        // the same: the shape of the convergence.
        residual_history.push(resid);
        let energy_change = (energy - prev_energy).abs();
        if resid < tol && energy_change < tol {
            converged = true;
            break;
        }
        prev_energy = energy;

        // DIIS restart if the residual blew up (mirrors the main SCC path); the
        // damped fallback below then carries the step until DIIS rebuilds a
        // trustworthy history.
        if resid > options.scf_diis_restart_factor.max(1.1) * prev_resid.max(1.0e-30) {
            diis.clear();
        }
        let resid_prev = prev_resid;
        prev_resid = resid;

        // Push the *orthonormalised* commutator X^T(FPS-SPF)X (X = S^-1/2) as the DIIS
        // error -- the true MO-basis off-diagonal Fock, far better conditioned than the
        // raw AO commutator, so DIIS keeps extrapolating effectively right up to a tight
        // (1e-10 gradient-path) tolerance instead of crawling there. The convergence test
        // above still uses the AO commutator, so converged energies are unchanged.
        let derr_alpha = lc_orthonormalize(&err_alpha, &orthogonalizer)?;
        let derr_beta = lc_orthonormalize(&err_beta, &orthogonalizer)?;
        diis.push(&fock_alpha, &fock_beta, &derr_alpha, &derr_beta);
        // Pulay/DIIS once it has >= 2 residuals and a non-singular B-matrix; otherwise
        // damp against the previous Fock so a hard system cannot run away as an
        // undamped fixed-point iteration (the CO / ED40a non-convergence at some omega).
        let (mut ext_alpha, mut ext_beta) = match diis.extrapolate(n) {
            Some(ext) => ext,
            None => match (prev_fock_alpha.as_ref(), prev_fock_beta.as_ref()) {
                (Some(pa), Some(pb)) => (
                    lc_mix(&fock_alpha, pa, fallback_mix),
                    lc_mix(&fock_beta, pb, fallback_mix),
                ),
                _ => (fock_alpha.clone(), fock_beta.clone()),
            },
        };
        prev_fock_alpha = Some(ext_alpha.clone());
        prev_fock_beta = Some(ext_beta.clone());
        // Virtual-space level shift, auto-engaged on divergence (no static shift
        // needed). It acts only on the virtual subspace, so it never moves the
        // converged density/occupied energies, and decays back out as the SCF settles
        // -- this rescues small-gap LC references (e.g. CO at some omega).
        if let Some((coeff, occ)) = alpha_level_shift_reference.as_ref() {
            apply_mo_level_shift(&mut ext_alpha, &overlap, coeff, occ, active_level_shift)?;
        }
        if let Some((coeff, occ)) = beta_level_shift_reference.as_ref() {
            apply_mo_level_shift(&mut ext_beta, &overlap, coeff, occ, active_level_shift)?;
        }
        let eig_alpha =
            lowdin_solve_with_orthogonalizer(&ext_alpha, &orthogonalizer, options.eigen_tolerance)?;
        let eig_beta =
            lowdin_solve_with_orthogonalizer(&ext_beta, &orthogonalizer, options.eigen_tolerance)?;
        let occ_a =
            spin_channel_occupations(&eig_alpha.values, n_alpha, options.electronic_temperature)?;
        let occ_b =
            spin_channel_occupations(&eig_beta.values, n_beta, options.electronic_temperature)?;
        alpha_level_shift_reference = Some((eig_alpha.vectors.clone(), occ_a.occupations.clone()));
        beta_level_shift_reference = Some((eig_beta.vectors.clone(), occ_b.occupations.clone()));
        active_level_shift = update_active_level_shift(
            active_level_shift,
            options.level_shift_decay,
            Some(resid_prev),
            resid,
        );
        p_alpha = density_from_coefficients(&eig_alpha.vectors, &occ_a.occupations)?;
        p_beta = density_from_coefficients(&eig_beta.vectors, &occ_b.occupations)?;
    }

    // ---- final assembly from the converged density ----
    let density = matrix_add(&p_alpha, &p_beta)?;
    let spin_density = matrix_sub(&p_alpha, &p_beta)?;
    let (analysis, multipoles) =
        mulliken_and_multipoles_from_image_pairs(system, &basis, &image_integral_pairs, &density)?;
    let final_d4 = if options.enable_d4 {
        let charges_for_d4 = eeqbc_d4_charges
            .as_deref()
            .unwrap_or(&analysis.atomic_charges);
        let mut e =
            d4_model.energy_and_potential_with_cn(system, params, charges_for_d4, &coordination)?;
        if eeqbc_d4_charges.is_some() {
            // SCF-independent charges: no Fock shift from D4.
            e.atomic_potential = vec![0.0; nat];
        }
        e
    } else {
        crate::dispersion::D4Energy {
            energy: 0.0,
            pair_energy: 0.0,
            atm_energy: 0.0,
            atomic_potential: vec![0.0; nat],
            coordination_numbers: coordination.clone(),
        }
    };
    let final_aes = if options.enable_aes_scf {
        aes_potentials_for_scf(
            &aes_potential_cache,
            system,
            params,
            &multipoles,
            model,
            aes_cutoff,
        )?
    } else {
        AesPotentials::zeros(nat)
    };
    let common_fock = build_fock_gamma_from_image_pairs(
        system,
        params,
        &basis,
        &h0,
        &image_integral_pairs,
        lc_cn_slice(options.enable_cn_hamiltonian, &coordination),
        &analysis.shell_charges,
        Some(&shell_scc_kernel),
        Some(&final_d4.atomic_potential),
        if options.enable_aes_scf {
            Some(&final_aes)
        } else {
            None
        },
        model.cutoffs.scc_short_range,
        model.ewald,
        model.pbc_electrostatics,
    )?;
    let (mut fock_alpha, mut fock_beta, spin_energy, final_spin_shell_magnetizations) =
        if options.spin_polarization.enabled {
            let spin_mags =
                shell_magnetizations_from_spin_density(&basis, &overlap, &spin_density)?;
            let spin_state =
                spin_polarization_state(&basis, &options.spin_polarization.parameters, &spin_mags)?;
            let (fa, fb) = apply_spin_polarization_fock(
                &basis,
                &overlap,
                &common_fock,
                &spin_state.shell_potentials,
            )?;
            (fa, fb, spin_state.energy, spin_state.shell_magnetizations)
        } else {
            (
                common_fock.clone(),
                common_fock.clone(),
                0.0,
                vec![0.0; basis.shells.len()],
            )
        };
    let (k_alpha, k_beta, lr_exchange_energy_val) = match &rsx {
        Some(rsx) => rsx.energy_and_fock(&overlap, &p_alpha, &p_beta)?,
        None => (Matrix::zeros(n, n), Matrix::zeros(n, n), 0.0),
    };
    lc_add_in_place(&mut fock_alpha, &k_alpha);
    lc_add_in_place(&mut fock_beta, &k_beta);
    let one_center_d_energy_val = match &one_center_ctx {
        Some(oc) => {
            let dp_alpha = matrix_sub(&p_alpha, &half_p0)?;
            let dp_beta = matrix_sub(&p_beta, &half_p0)?;
            oc.apply(
                &dp_alpha,
                &dp_beta,
                &overlap,
                &mut fock_alpha,
                &mut fock_beta,
            )
        }
        None => 0.0,
    };

    let eig_alpha =
        lowdin_solve_with_orthogonalizer(&fock_alpha, &orthogonalizer, options.eigen_tolerance)?;
    let eig_beta =
        lowdin_solve_with_orthogonalizer(&fock_beta, &orthogonalizer, options.eigen_tolerance)?;
    let occ_a =
        spin_channel_occupations(&eig_alpha.values, n_alpha, options.electronic_temperature)?;
    let occ_b =
        spin_channel_occupations(&eig_beta.values, n_beta, options.electronic_temperature)?;
    let alpha_occupations = occ_a.occupations;
    let beta_occupations = occ_b.occupations;
    let alpha_density = density_from_coefficients(&eig_alpha.vectors, &alpha_occupations)?;
    let beta_density = density_from_coefficients(&eig_beta.vectors, &beta_occupations)?;
    let density = matrix_add(&alpha_density, &beta_density)?;
    let w_alpha = energy_weighted_density_from_coefficients(
        &eig_alpha.vectors,
        &alpha_occupations,
        &eig_alpha.values,
    )?;
    let w_beta = energy_weighted_density_from_coefficients(
        &eig_beta.vectors,
        &beta_occupations,
        &eig_beta.values,
    )?;
    let energy_weighted_density = matrix_add(&w_alpha, &w_beta)?;
    let occupations: Vec<f64> = alpha_occupations
        .iter()
        .zip(beta_occupations.iter())
        .map(|(&a, &b)| a + b)
        .collect();
    let (analysis, multipoles) =
        mulliken_and_multipoles_from_image_pairs(system, &basis, &image_integral_pairs, &density)?;
    let electronic_energy = one_electron_energy(&density, &h0);
    let isotropic_scc_energy = shell_resolved_scc_energy_from_kernel_or_direct(
        Some(&shell_scc_kernel),
        system,
        params,
        &basis,
        &analysis.shell_charges,
        model.cutoffs.scc_short_range,
        model.ewald,
        model.pbc_electrostatics,
    )?;
    let third_order_energy = third_order_energy(params, &basis, &analysis.shell_charges)?;
    let shell_scc_potential = shell_resolved_scc_potential_from_kernel_or_direct(
        Some(&shell_scc_kernel),
        system,
        params,
        &basis,
        &analysis.shell_charges,
        model.cutoffs.scc_short_range,
        model.ewald,
        model.pbc_electrostatics,
    )?;
    let entropy_term = occ_a.entropy_term + occ_b.entropy_term;
    let total_internal_without_aes = electronic_energy
        + repulsion_energy
        + isotropic_scc_energy
        + third_order_energy
        + final_d4.energy
        + spin_energy
        + lr_exchange_energy_val
        + one_center_d_energy_val;
    let total_internal = total_internal_without_aes + final_aes.energy;
    let total_free_without_aes = total_internal_without_aes + entropy_term;
    let total_free = total_internal + entropy_term;

    let lc = LcResultData {
        alpha_density: alpha_density.clone(),
        beta_density: beta_density.clone(),
        alpha_fock: fock_alpha,
        beta_fock: fock_beta,
        alpha_mos: eig_alpha.vectors.clone(),
        beta_mos: eig_beta.vectors.clone(),
        alpha_energy_weighted_density: w_alpha,
        beta_energy_weighted_density: w_beta,
        reference_density: reference_density_total,
        lr_fock_alpha: k_alpha,
        lr_fock_beta: k_beta,
        lr_exchange_energy: lr_exchange_energy_val,
        one_center_d_energy: one_center_d_energy_val,
        omega: range_sep.omega,
        range_separation_enabled: range_sep.enabled,
        one_center_d_enabled: options.one_center_d.is_active(),
    };

    Ok(ElectronicResult {
        basis,
        integrals,
        h0,
        fock: common_fock,
        density,
        energy_weighted_density,
        orbital_energies: eig_alpha.values.clone(),
        occupations,
        alpha_occupations,
        beta_occupations,
        alpha_orbital_energies: eig_alpha.values,
        beta_orbital_energies: eig_beta.values,
        scc_residual_history: residual_history,
        spin_shell_magnetizations: final_spin_shell_magnetizations,
        spin_polarization_energy: spin_energy,
        spin_density: Some(spin_density.clone()),
        mulliken_populations: analysis.atomic_populations,
        ao_populations: analysis.ao_populations,
        ao_charges: analysis.ao_charges,
        shell_charges: analysis.shell_charges,
        atomic_charges: analysis.atomic_charges,
        multipoles,
        shell_scc_potential,
        d4_atomic_potential: final_d4.atomic_potential.clone(),
        aes_potential: final_aes.clone(),
        electronic_energy,
        repulsion_energy,
        isotropic_scc_energy,
        third_order_energy,
        d4_energy: final_d4.energy,
        d4_pair_energy: final_d4.pair_energy,
        d4_atm_energy: final_d4.atm_energy,
        aes_energy: final_aes.energy,
        aes_pair_energy: final_aes.pair_energy,
        aes_onsite_polarization_energy: final_aes.onsite_polarization_energy,
        electronic_entropy_term: entropy_term,
        fermi_level: 0.5 * (occ_a.fermi_level + occ_b.fermi_level),
        fermi_level_alpha: occ_a.fermi_level,
        fermi_level_beta: occ_b.fermi_level,
        coordination_numbers: coordination,
        total_internal_without_aes,
        total_internal,
        total_free_without_aes,
        total_free,
        total_energy_without_aes: total_free_without_aes,
        total_energy: total_free,
        nelec,
        n_alpha,
        n_beta,
        unpaired_electrons: spin_spec.unpaired_electrons,
        spin_multiplicity: spin_spec.multiplicity,
        iterations,
        converged,
        lc: Some(lc),
        used_dc: false,
        dc: None,
    })
}

fn lc_cn_slice(enabled: bool, coord: &[f64]) -> Option<&[f64]> {
    if enabled {
        Some(coord)
    } else {
        None
    }
}

fn lc_add_in_place(target: &mut Matrix, src: &Matrix) {
    for i in 0..target.rows() {
        for j in 0..target.cols() {
            target[(i, j)] += src[(i, j)];
        }
    }
}

/// AO commutator `S P F - F P S` (the DIIS error matrix; vanishes at the SCF
/// fixed point).
/// `S P F - F P S`, i.e. the negative of the usual orientation.
///
/// One triple product, not two: see [`crate::scc_accel::commutator_fps_minus_spf`].
/// The sign is kept as it was, because both spin channels here feed the same
/// DIIS history and only a CONSISTENT orientation matters.
fn lc_ao_commutator(s: &Matrix, p: &Matrix, f: &Matrix) -> Result<Matrix> {
    let mut out = crate::scc_accel::commutator_fps_minus_spf(f, p, s)?;
    for value in out.as_mut_slice() {
        *value = -*value;
    }
    Ok(out)
}

/// Transform an AO-basis commutator into the orthonormal (Lowdin) basis: `X^T E X`
/// with `X = S^{-1/2}`. Gives DIIS the well-conditioned MO-basis error metric instead
/// of the raw AO commutator (which over-weights diffuse functions and stalls DIIS just
/// short of a tight tolerance -- the cause of the slow gradient-path LC convergence).
fn lc_orthonormalize(e: &Matrix, orth: &crate::linalg::LowdinOrthogonalizer) -> Result<Matrix> {
    orth.xt.matmul(e)?.matmul(&orth.x)
}

/// Damped linear blend `mix * new + (1 - mix) * old` of two (square) Fock matrices,
/// used as the LC-SCF fallback when Pulay/DIIS cannot (yet) extrapolate.
fn lc_mix(new: &Matrix, old: &Matrix, mix: f64) -> Matrix {
    let n = new.rows();
    let mut out = Matrix::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            out[(i, j)] = mix * new[(i, j)] + (1.0 - mix) * old[(i, j)];
        }
    }
    out
}

/// Maximum absolute commutator element. Used as the SCF convergence metric
/// because it is size-independent, unlike the Frobenius norm which grows with
/// the basis size and is unreachable at a fixed tolerance for large systems.
fn lc_max_abs(m: &Matrix) -> f64 {
    m.as_slice()
        .iter()
        .fold(0.0_f64, |acc, &x| acc.max(x.abs()))
}

/// Spin-block Pulay (commutator) DIIS on the AO Fock matrices.
struct LcFockDiis {
    max: usize,
    fock_alpha: Vec<Matrix>,
    fock_beta: Vec<Matrix>,
    errors: Vec<Vec<f64>>,
}

impl LcFockDiis {
    fn new(max: usize) -> Self {
        Self {
            max: max.max(1),
            fock_alpha: Vec::new(),
            fock_beta: Vec::new(),
            errors: Vec::new(),
        }
    }

    fn push(&mut self, fa: &Matrix, fb: &Matrix, ea: &Matrix, eb: &Matrix) {
        let mut e = Vec::with_capacity(ea.as_slice().len() + eb.as_slice().len());
        e.extend_from_slice(ea.as_slice());
        e.extend_from_slice(eb.as_slice());
        self.fock_alpha.push(fa.clone());
        self.fock_beta.push(fb.clone());
        self.errors.push(e);
        if self.fock_alpha.len() > self.max {
            self.fock_alpha.remove(0);
            self.fock_beta.remove(0);
            self.errors.remove(0);
        }
    }

    fn clear(&mut self) {
        self.fock_alpha.clear();
        self.fock_beta.clear();
        self.errors.clear();
    }

    fn extrapolate(&self, n: usize) -> Option<(Matrix, Matrix)> {
        let m = self.errors.len();
        if m == 0 {
            return None;
        }
        if m == 1 {
            // A single residual cannot be extrapolated; signal the caller to fall
            // back to damped mixing rather than an undamped fixed-point step.
            return None;
        }
        let mut b = vec![vec![0.0; m + 1]; m + 1];
        for i in 0..m {
            for j in 0..m {
                b[i][j] = lc_vec_dot(&self.errors[i], &self.errors[j]);
            }
            b[i][m] = -1.0;
            b[m][i] = -1.0;
        }
        let mut rhs = vec![0.0; m + 1];
        rhs[m] = -1.0;
        let c = lc_solve_linear(b, rhs)?;
        let mut fa = Matrix::zeros(n, n);
        let mut fb = Matrix::zeros(n, n);
        for (k, &ck) in c.iter().take(m).enumerate() {
            if ck == 0.0 {
                continue;
            }
            for i in 0..n {
                for j in 0..n {
                    fa[(i, j)] += ck * self.fock_alpha[k][(i, j)];
                    fb[(i, j)] += ck * self.fock_beta[k][(i, j)];
                }
            }
        }
        Some((fa, fb))
    }
}

fn lc_vec_dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

/// Dense Gauss-Jordan solve for the small DIIS linear system.
fn lc_solve_linear(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Option<Vec<f64>> {
    let n = b.len();
    for col in 0..n {
        let mut piv = col;
        for r in (col + 1)..n {
            if a[r][col].abs() > a[piv][col].abs() {
                piv = r;
            }
        }
        if a[piv][col].abs() < 1.0e-14 {
            return None;
        }
        a.swap(col, piv);
        b.swap(col, piv);
        let diag = a[col][col];
        for r in 0..n {
            if r == col {
                continue;
            }
            let factor = a[r][col] / diag;
            if factor == 0.0 {
                continue;
            }
            for c in col..n {
                a[r][c] -= factor * a[col][c];
            }
            b[r] -= factor * b[col];
        }
    }
    let mut x = vec![0.0; n];
    for i in 0..n {
        x[i] = b[i] / a[i][i];
    }
    Some(x)
}
