// SPDX-License-Identifier: GPL-3.0-or-later
//! Collinear spin-polarized SCC paths: the unrestricted Gamma-point driver
//! and the spin-resolved Bloch k-point driver plus their shared spin-shifted
//! Fock and magnetization helpers.

use crate::aes::{ewald_aes_potentials, prepare_ewald_aes_potential_cache, AesPotentials};
use crate::basis::{BasisOptions, BasisSet};
use crate::coordination::CoordinationOptions;
use crate::dispersion::{default_d4_options_from_system, D4SelfConsistent};
use crate::error::{Gfn2Error, Result};
use crate::integrals::IntegralOptions;
use crate::kpoints::KPoint;
use crate::linalg::{
    lowdin_orthogonalizer, lowdin_solve_generalized, lowdin_solve_with_orthogonalizer, Matrix,
};
use crate::model::Gfn2PbcModel;
use crate::multipole::AtomicMultipole;
use crate::occupations::{
    resolve_spin_specification, spin_channel_occupations, weighted_spin_channel_occupations,
};
use crate::spin::{
    apply_spin_polarization_fock, shell_magnetizations_from_spin_density, spin_polarization_state,
};
use crate::system::PeriodicSystem;

use super::bloch::{
    build_kpoint_scf_matrices_from_pairs, compact_kpoint_bands, kpoint_home_density,
    kpoint_mulliken_and_multipoles, kpoint_one_electron_energy, kpoint_shell_populations,
    realify_complex_hermitian, scf_kpoint_list, validate_kpoint_mesh_for_system, ComplexMatrixBlock,
    KScfMatrices, KScfPoint,
};
use super::scc_common::{
    adaptive_scf_mixing, apply_mo_level_shift, apply_scc_state_trusted, build_fock,
    build_fock_gamma_from_image_pairs, build_h0_gamma_with_cn_from_image_pairs,
    build_shell_scc_kernel, density_from_coefficients, energy_weighted_density_from_coefficients,
    initial_atomic_charges_for, initial_f64_or_zeros, initial_multipoles_or_default, integral_matrices_from_image_pairs,
    max_multipole_delta, mix_multipoles, mulliken_and_multipoles_from_image_pairs,
    normalized_level_shift, one_electron_energy, pack_scc_diis_weights, pack_scc_state,
    precompute_ao_image_integral_pairs, shell_resolved_scc_energy,
    shell_resolved_scc_energy_from_kernel_or_direct,
    shell_resolved_scc_potential_from_kernel_or_direct, shell_resolved_scc_potentials,
    third_order_energy, third_order_shell_potentials, try_broyden_scc_update, try_diis_scc_update,
    update_active_level_shift, vector_difference, AoImageIntegralPair, SccBroydenHistory,
    SccDiisHistory, ShellSccKernel,
};
use super::{
    aes_potentials_for_scf, apply_d4_cutoff_options, effective_coordination_cutoff, matrix_add,
    matrix_sub, resolve_eeqbc_d4_charges, ElectronicOptions, ElectronicResult, MullikenAnalysis,
};

// pub(crate) for the module split
pub(crate) fn run_electronic_core_spinpol_gamma(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    options: ElectronicOptions,
) -> Result<ElectronicResult> {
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
    options
        .spin_polarization
        .parameters
        .require_basis_coverage(&basis)?;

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
    let orthogonalizer = lowdin_orthogonalizer(&integrals.overlap, options.eigen_tolerance)?;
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
            Some(&coordination)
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
    if system.lattice.is_none() {
        if options.d4_cutoff <= 0.0 && model.cutoffs.d4 <= 0.0 {
            d4_options.cutoff = 0.0;
        }
        if options.d4_atm_cutoff <= 0.0 && model.cutoffs.d4 <= 0.0 {
            d4_options.atm_cutoff = 0.0;
        }
        if options.d4_cn_cutoff <= 0.0 && cn_cutoff <= 0.0 {
            d4_options.cn_cutoff = 0.0;
        }
    }
    let d4_model = D4SelfConsistent::new(d4_options);
    // SCF-independent EEQ-BC charges for D4 (non-periodic), computed once and
    // shared by every SCF path. `None` unless `d4_charge_source == EeqBc`
    // (errors on a periodic system, which EEQ-BC does not yet support).
    let eeqbc_d4_charges = resolve_eeqbc_d4_charges(system, &options)?;

    let nat = system.atoms.len();
    let mut charges = initial_atomic_charges_for(system, &options);
    let mut shell_charges =
        initial_f64_or_zeros(&options.initial_shell_charges, basis.shells.len());
    let mut spin_shell_magnetizations = initial_f64_or_zeros(
        &options.initial_spin_shell_magnetizations,
        basis.shells.len(),
    );
    let mut multipoles = initial_multipoles_or_default(&options.initial_multipoles, nat);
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

    let mut converged = false;
    let mut iterations = 0usize;
    let mut current_mixing = options.mixing;
    let mut previous_residual: Option<f64> = None;
    // One f64 per iteration; see the same variable in `gamma.rs`.
    let mut residual_history: Vec<f64> = Vec::new();
    let mut diis_history = SccDiisHistory::new(options.scf_diis_size);
    let mut broyden_history = SccBroydenHistory::new(options.scf_broyden_size);
    let mut active_level_shift = normalized_level_shift(options.level_shift);
    let mut alpha_level_shift_reference: Option<(Matrix, Vec<f64>)> = None;
    let mut beta_level_shift_reference: Option<(Matrix, Vec<f64>)> = None;

    // Geometry-only D4 state is invariant across SCC iterations: hoist it out
    // of the loop instead of re-deriving it (and taking the global
    // geometry-cache mutexes) inside every iteration.
    let d4_scf_context = if options.enable_d4 {
        Some(d4_model.scf_context(system, params)?)
    } else {
        None
    };

    for iter in 1..=options.max_scf.max(1) {
        iterations = iter;
        let d4_shift = if let Some(ctx) = d4_scf_context.as_ref() {
            d4_model
                .energy_and_potential_with_context(system, &charges, ctx)?
                .atomic_potential
        } else {
            vec![0.0; nat]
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
            if options.enable_cn_hamiltonian {
                Some(&coordination)
            } else {
                None
            },
            &shell_charges,
            Some(&shell_scc_kernel),
            Some(&d4_shift),
            aes_potential.as_ref(),
            model.cutoffs.scc_short_range,
            model.ewald,
            model.pbc_electrostatics,
        )?;
        let spin_state = spin_polarization_state(
            &basis,
            &options.spin_polarization.parameters,
            &spin_shell_magnetizations,
        )?;
        let (mut fock_alpha, mut fock_beta) = apply_spin_polarization_fock(
            &basis,
            &integrals.overlap,
            &common_fock,
            &spin_state.shell_potentials,
        )?;
        if let Some((coeff, occ)) = alpha_level_shift_reference.as_ref() {
            apply_mo_level_shift(
                &mut fock_alpha,
                &integrals.overlap,
                coeff,
                occ,
                active_level_shift,
            )?;
        }
        if let Some((coeff, occ)) = beta_level_shift_reference.as_ref() {
            apply_mo_level_shift(
                &mut fock_beta,
                &integrals.overlap,
                coeff,
                occ,
                active_level_shift,
            )?;
        }
        let eig_alpha = lowdin_solve_with_orthogonalizer(
            &fock_alpha,
            &orthogonalizer,
            options.eigen_tolerance,
        )?;
        let eig_beta =
            lowdin_solve_with_orthogonalizer(&fock_beta, &orthogonalizer, options.eigen_tolerance)?;
        let alpha_orbital_energies = eig_alpha.values;
        let beta_orbital_energies = eig_beta.values;
        let occ_alpha = spin_channel_occupations(
            &alpha_orbital_energies,
            n_alpha,
            options.electronic_temperature,
        )?;
        let occ_beta = spin_channel_occupations(
            &beta_orbital_energies,
            n_beta,
            options.electronic_temperature,
        )?;
        let alpha_occupations = occ_alpha.occupations;
        let beta_occupations = occ_beta.occupations;
        let alpha_density = density_from_coefficients(&eig_alpha.vectors, &alpha_occupations)?;
        let beta_density = density_from_coefficients(&eig_beta.vectors, &beta_occupations)?;
        let density = matrix_add(&alpha_density, &beta_density)?;
        let spin_density = matrix_sub(&alpha_density, &beta_density)?;
        let (analysis, new_multipoles) = mulliken_and_multipoles_from_image_pairs(
            system,
            &basis,
            &image_integral_pairs,
            &density,
        )?;
        let new_spin_m =
            shell_magnetizations_from_spin_density(&basis, &integrals.overlap, &spin_density)?;
        let charge_delta = analysis
            .atomic_charges
            .iter()
            .zip(charges.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max);
        let shell_delta = analysis
            .shell_charges
            .iter()
            .zip(shell_charges.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max);
        let spin_delta = new_spin_m
            .iter()
            .zip(spin_shell_magnetizations.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max);
        let multipole_delta = max_multipole_delta(&new_multipoles, &multipoles);
        let residual = charge_delta
            .max(shell_delta)
            .max(spin_delta)
            .max(multipole_delta);
        residual_history.push(residual);
        if residual < options.charge_tolerance {
            charges = analysis.atomic_charges.clone();
            shell_charges = analysis.shell_charges.clone();
            spin_shell_magnetizations = new_spin_m;
            multipoles = new_multipoles;
            converged = true;
            break;
        }
        alpha_level_shift_reference = Some((eig_alpha.vectors.clone(), alpha_occupations.clone()));
        beta_level_shift_reference = Some((eig_beta.vectors.clone(), beta_occupations.clone()));
        active_level_shift = update_active_level_shift(
            active_level_shift,
            options.level_shift_decay,
            previous_residual,
            residual,
        );
        if let Some(prev) = previous_residual {
            if residual > options.scf_diis_restart_factor.max(1.1) * prev.max(1.0e-30) {
                diis_history.clear();
                broyden_history.clear();
            }
        }
        current_mixing = adaptive_scf_mixing(&options, current_mixing, previous_residual, residual);
        let current_state = pack_scc_state(
            &charges,
            &shell_charges,
            Some(&spin_shell_magnetizations),
            &multipoles,
        );
        let target_state = pack_scc_state(
            &analysis.atomic_charges,
            &analysis.shell_charges,
            Some(&new_spin_m),
            &new_multipoles,
        );
        let metric_weights = pack_scc_diis_weights(
            &charges,
            &shell_charges,
            Some(&spin_shell_magnetizations),
            &multipoles,
        );
        let mut used_diis = false;
        if let Some(diis_state) = try_diis_scc_update(
            &options,
            iter,
            current_state.clone(),
            target_state.clone(),
            &metric_weights,
            &mut diis_history,
        ) {
            used_diis = apply_scc_state_trusted(
                &diis_state,
                &current_state,
                &mut charges,
                &mut shell_charges,
                Some(spin_shell_magnetizations.as_mut_slice()),
                &mut multipoles,
            );
            if !used_diis {
                diis_history.clear();
            }
        }
        if !used_diis {
            let raw_residual = vector_difference(&target_state, &current_state);
            if let Some(broyden_state) = try_broyden_scc_update(
                &options,
                &current_state,
                &raw_residual,
                &mut broyden_history,
            ) {
                used_diis = apply_scc_state_trusted(
                    &broyden_state,
                    &current_state,
                    &mut charges,
                    &mut shell_charges,
                    Some(spin_shell_magnetizations.as_mut_slice()),
                    &mut multipoles,
                );
                if !used_diis {
                    broyden_history.clear();
                }
            }
        }
        if !used_diis {
            for i in 0..nat {
                charges[i] = current_mixing * analysis.atomic_charges[i]
                    + (1.0 - current_mixing) * charges[i];
            }
            for i in 0..shell_charges.len() {
                shell_charges[i] = current_mixing * analysis.shell_charges[i]
                    + (1.0 - current_mixing) * shell_charges[i];
            }
            for i in 0..spin_shell_magnetizations.len() {
                spin_shell_magnetizations[i] = current_mixing * new_spin_m[i]
                    + (1.0 - current_mixing) * spin_shell_magnetizations[i];
            }
            mix_multipoles(&mut multipoles, &new_multipoles, current_mixing);
        }
        previous_residual = Some(residual);
    }

    let predictor_d4 = if let Some(ctx) = d4_scf_context.as_ref() {
        d4_model.energy_and_potential_with_context(system, &charges, ctx)?
    } else {
        crate::dispersion::D4Energy {
            energy: 0.0,
            pair_energy: 0.0,
            atm_energy: 0.0,
            atomic_potential: vec![0.0; nat],
            coordination_numbers: coordination.clone(),
        }
    };
    let predictor_aes_potential = if options.enable_aes_scf {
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
        if options.enable_cn_hamiltonian {
            Some(&coordination)
        } else {
            None
        },
        &shell_charges,
        Some(&shell_scc_kernel),
        Some(&predictor_d4.atomic_potential),
        predictor_aes_potential.as_ref(),
        model.cutoffs.scc_short_range,
        model.ewald,
        model.pbc_electrostatics,
    )?;
    let spin_state = spin_polarization_state(
        &basis,
        &options.spin_polarization.parameters,
        &spin_shell_magnetizations,
    )?;
    let (fock_alpha, fock_beta) = apply_spin_polarization_fock(
        &basis,
        &integrals.overlap,
        &common_fock,
        &spin_state.shell_potentials,
    )?;
    let eig_alpha =
        lowdin_solve_with_orthogonalizer(&fock_alpha, &orthogonalizer, options.eigen_tolerance)?;
    let eig_beta =
        lowdin_solve_with_orthogonalizer(&fock_beta, &orthogonalizer, options.eigen_tolerance)?;
    let alpha_orbital_energies = eig_alpha.values;
    let beta_orbital_energies = eig_beta.values;
    let occ_alpha = spin_channel_occupations(
        &alpha_orbital_energies,
        n_alpha,
        options.electronic_temperature,
    )?;
    let occ_beta = spin_channel_occupations(
        &beta_orbital_energies,
        n_beta,
        options.electronic_temperature,
    )?;
    let alpha_occupations = occ_alpha.occupations;
    let beta_occupations = occ_beta.occupations;
    let occupations = alpha_occupations
        .iter()
        .zip(beta_occupations.iter())
        .map(|(&a, &b)| a + b)
        .collect();
    let fermi_level_alpha = occ_alpha.fermi_level;
    let fermi_level_beta = occ_beta.fermi_level;
    let entropy_term = occ_alpha.entropy_term + occ_beta.entropy_term;
    let alpha_density = density_from_coefficients(&eig_alpha.vectors, &alpha_occupations)?;
    let beta_density = density_from_coefficients(&eig_beta.vectors, &beta_occupations)?;
    let density = matrix_add(&alpha_density, &beta_density)?;
    let w_alpha = energy_weighted_density_from_coefficients(
        &eig_alpha.vectors,
        &alpha_occupations,
        &alpha_orbital_energies,
    )?;
    let w_beta = energy_weighted_density_from_coefficients(
        &eig_beta.vectors,
        &beta_occupations,
        &beta_orbital_energies,
    )?;
    let energy_weighted_density = matrix_add(&w_alpha, &w_beta)?;
    let spin_density = matrix_sub(&alpha_density, &beta_density)?;
    let (analysis, multipoles) =
        mulliken_and_multipoles_from_image_pairs(system, &basis, &image_integral_pairs, &density)?;
    let final_spin_shell_magnetizations =
        shell_magnetizations_from_spin_density(&basis, &integrals.overlap, &spin_density)?;
    let final_spin_state = spin_polarization_state(
        &basis,
        &options.spin_polarization.parameters,
        &final_spin_shell_magnetizations,
    )?;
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
        if options.enable_cn_hamiltonian {
            Some(&coordination)
        } else {
            None
        },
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

    let electronic_energy = one_electron_energy(&density, &h0);
    let repulsion_energy = model.repulsion_energy(system)?;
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
    let d4_energy = final_d4.energy;
    let spin_energy = final_spin_state.energy;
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
    let total_internal_without_aes = electronic_energy
        + repulsion_energy
        + isotropic_scc_energy
        + third_order_energy
        + d4_energy
        + spin_energy;
    let total_internal = total_internal_without_aes + final_aes.energy;
    let total_free_without_aes = total_internal_without_aes + entropy_term;
    let total_free = total_internal + entropy_term;
    let total_energy_without_aes = total_free_without_aes;
    let total_energy = total_free;
    Ok(ElectronicResult {
        basis,
        integrals,
        h0,
        fock: common_fock,
        density,
        energy_weighted_density,
        orbital_energies: alpha_orbital_energies.clone(),
        occupations,
        alpha_occupations,
        beta_occupations,
        alpha_orbital_energies,
        beta_orbital_energies,
        scc_residual_history: residual_history,
        spin_shell_magnetizations: final_spin_shell_magnetizations,
        spin_polarization_energy: spin_energy,
        spin_density: Some(spin_density),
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
        d4_energy,
        d4_pair_energy: final_d4.pair_energy,
        d4_atm_energy: final_d4.atm_energy,
        aes_energy: final_aes.energy,
        aes_pair_energy: final_aes.pair_energy,
        aes_onsite_polarization_energy: final_aes.onsite_polarization_energy,
        electronic_entropy_term: entropy_term,
        fermi_level: 0.5 * (fermi_level_alpha + fermi_level_beta),
        fermi_level_alpha,
        fermi_level_beta,
        coordination_numbers: coordination,
        total_internal_without_aes,
        total_internal,
        total_free_without_aes,
        total_free,
        total_energy_without_aes,
        total_energy,
        nelec,
        n_alpha,
        n_beta,
        unpaired_electrons: spin_spec.unpaired_electrons,
        spin_multiplicity: spin_spec.multiplicity,
        iterations,
        converged,
        lc: None,
        used_dc: false,
        dc: None,
    })
}

#[derive(Clone, Debug)]
struct KSpinScfEvaluation {
    density: Matrix,
    analysis: MullikenAnalysis,
    multipoles: Vec<AtomicMultipole>,
    shell_magnetizations: Vec<f64>,
    electronic_energy: f64,
    alpha_orbital_energies: Vec<f64>,
    beta_orbital_energies: Vec<f64>,
    occupations: Vec<f64>,
    alpha_occupations: Vec<f64>,
    beta_occupations: Vec<f64>,
    n_alpha: f64,
    n_beta: f64,
    fermi_level_alpha: f64,
    fermi_level_beta: f64,
    entropy_term: f64,
    unpaired_electrons: usize,
    spin_multiplicity: usize,
}

// pub(crate) for the module split
pub(crate) fn run_electronic_core_spinpol_kpoints(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    options: ElectronicOptions,
) -> Result<ElectronicResult> {
    let params = &model.params;
    let mesh = options.kpoint_grid.ok_or_else(|| {
        Gfn2Error::InvalidInput("spin-polarized k-point SCC requested without a mesh".to_string())
    })?;
    validate_kpoint_mesh_for_system(system, mesh)?;
    let kpoints = scf_kpoint_list(mesh, &options)?;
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
    options
        .spin_polarization
        .parameters
        .require_basis_coverage(&basis)?;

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
            Some(&coordination)
        } else {
            None
        },
    )?;

    let nelec = basis.total_reference_electrons - options.charge;
    if nelec <= 0.0 {
        return Err(Gfn2Error::InvalidInput(format!(
            "non-positive electron count {nelec}"
        )));
    }
    let spin_spec =
        resolve_spin_specification(nelec, options.unpaired_electrons, options.multiplicity)?;

    let mut d4_options = default_d4_options_from_system(system);
    apply_d4_cutoff_options(&mut d4_options, &options, cn_cutoff);
    if system.lattice.is_none() {
        if options.d4_cutoff <= 0.0 && model.cutoffs.d4 <= 0.0 {
            d4_options.cutoff = 0.0;
        }
        if options.d4_atm_cutoff <= 0.0 && model.cutoffs.d4 <= 0.0 {
            d4_options.atm_cutoff = 0.0;
        }
        if options.d4_cn_cutoff <= 0.0 && cn_cutoff <= 0.0 {
            d4_options.cn_cutoff = 0.0;
        }
    }
    let d4_model = D4SelfConsistent::new(d4_options);
    // SCF-independent EEQ-BC charges for D4 (non-periodic), computed once and
    // shared by every SCF path. `None` unless `d4_charge_source == EeqBc`
    // (errors on a periodic system, which EEQ-BC does not yet support).
    // PBC path: EEQ-BC is non-periodic; this call only gates EeqBc+PBC (errors).
    let _eeqbc_d4_charges = resolve_eeqbc_d4_charges(system, &options)?;
    let aes_cutoff = if options.aes_cutoff > 0.0 {
        options.aes_cutoff
    } else {
        model.cutoffs.aes
    };

    let nat = system.atoms.len();
    let mut charges = initial_atomic_charges_for(system, &options);
    let mut shell_charges =
        initial_f64_or_zeros(&options.initial_shell_charges, basis.shells.len());
    let mut spin_shell_magnetizations = initial_f64_or_zeros(
        &options.initial_spin_shell_magnetizations,
        basis.shells.len(),
    );
    let mut multipoles = initial_multipoles_or_default(&options.initial_multipoles, nat);
    let mut converged = false;
    let mut iterations = 0usize;
    let mut current_mixing = options.mixing;
    let mut previous_residual: Option<f64> = None;
    // One f64 per iteration; see the same variable in `gamma.rs`.
    let mut residual_history: Vec<f64> = Vec::new();
    let mut diis_history = SccDiisHistory::new(options.scf_diis_size);
    let mut broyden_history = SccBroydenHistory::new(options.scf_broyden_size);

    // Prebuild the k-independent isotropic SCC Ewald kernel once (charged-cell
    // capable) so each SCF iteration is an O(n^2) matvec, not a full direct Ewald.
    let shell_scc_kernel = {
        let _profile = crate::profile::scope("electronic.build_shell_scc_kernel");
        build_shell_scc_kernel(
            system,
            &model.params,
            &basis,
            model.cutoffs.scc_short_range,
            model.ewald,
            model.pbc_electrostatics,
        )?
    };

    for iter in 1..=options.max_scf.max(1) {
        iterations = iter;
        let eval = evaluate_kpoint_spinpol_scf_state(
            system,
            model,
            &basis,
            &kpoints,
            &coordination,
            &charges,
            &shell_charges,
            &spin_shell_magnetizations,
            &multipoles,
            &d4_model,
            &options,
            &image_integral_pairs,
            aes_cutoff,
            spin_spec.unpaired_electrons,
            Some(&shell_scc_kernel),
        )?;
        let charge_delta = eval
            .analysis
            .atomic_charges
            .iter()
            .zip(charges.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max);
        let shell_delta = eval
            .analysis
            .shell_charges
            .iter()
            .zip(shell_charges.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max);
        let spin_delta = eval
            .shell_magnetizations
            .iter()
            .zip(spin_shell_magnetizations.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max);
        let multipole_delta = max_multipole_delta(&eval.multipoles, &multipoles);
        let residual = charge_delta
            .max(shell_delta)
            .max(spin_delta)
            .max(multipole_delta);
        residual_history.push(residual);
        if residual < options.charge_tolerance {
            charges = eval.analysis.atomic_charges;
            shell_charges = eval.analysis.shell_charges;
            spin_shell_magnetizations = eval.shell_magnetizations;
            multipoles = eval.multipoles;
            converged = true;
            break;
        }
        if let Some(prev) = previous_residual {
            if residual > options.scf_diis_restart_factor.max(1.1) * prev.max(1.0e-30) {
                diis_history.clear();
                broyden_history.clear();
            }
        }
        current_mixing = adaptive_scf_mixing(&options, current_mixing, previous_residual, residual);
        let current_state = pack_scc_state(
            &charges,
            &shell_charges,
            Some(&spin_shell_magnetizations),
            &multipoles,
        );
        let target_state = pack_scc_state(
            &eval.analysis.atomic_charges,
            &eval.analysis.shell_charges,
            Some(&eval.shell_magnetizations),
            &eval.multipoles,
        );
        let metric_weights = pack_scc_diis_weights(
            &charges,
            &shell_charges,
            Some(&spin_shell_magnetizations),
            &multipoles,
        );
        let mut used_diis = false;
        if let Some(diis_state) = try_diis_scc_update(
            &options,
            iter,
            current_state.clone(),
            target_state.clone(),
            &metric_weights,
            &mut diis_history,
        ) {
            used_diis = apply_scc_state_trusted(
                &diis_state,
                &current_state,
                &mut charges,
                &mut shell_charges,
                Some(spin_shell_magnetizations.as_mut_slice()),
                &mut multipoles,
            );
            if !used_diis {
                diis_history.clear();
            }
        }
        if !used_diis {
            let raw_residual = vector_difference(&target_state, &current_state);
            if let Some(broyden_state) = try_broyden_scc_update(
                &options,
                &current_state,
                &raw_residual,
                &mut broyden_history,
            ) {
                used_diis = apply_scc_state_trusted(
                    &broyden_state,
                    &current_state,
                    &mut charges,
                    &mut shell_charges,
                    Some(spin_shell_magnetizations.as_mut_slice()),
                    &mut multipoles,
                );
                if !used_diis {
                    broyden_history.clear();
                }
            }
        }
        if !used_diis {
            for i in 0..nat {
                charges[i] = current_mixing * eval.analysis.atomic_charges[i]
                    + (1.0 - current_mixing) * charges[i];
            }
            for i in 0..shell_charges.len() {
                shell_charges[i] = current_mixing * eval.analysis.shell_charges[i]
                    + (1.0 - current_mixing) * shell_charges[i];
            }
            for i in 0..spin_shell_magnetizations.len() {
                spin_shell_magnetizations[i] = current_mixing * eval.shell_magnetizations[i]
                    + (1.0 - current_mixing) * spin_shell_magnetizations[i];
            }
            mix_multipoles(&mut multipoles, &eval.multipoles, current_mixing);
        }
        previous_residual = Some(residual);
    }

    let final_eval = evaluate_kpoint_spinpol_scf_state(
        system,
        model,
        &basis,
        &kpoints,
        &coordination,
        &charges,
        &shell_charges,
        &spin_shell_magnetizations,
        &multipoles,
        &d4_model,
        &options,
        &image_integral_pairs,
        aes_cutoff,
        spin_spec.unpaired_electrons,
        None,
    )?;
    let final_d4 = if options.enable_d4 {
        d4_model.energy_and_potential_with_cn(
            system,
            params,
            &final_eval.analysis.atomic_charges,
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
    let final_aes = if options.enable_aes_scf {
        ewald_aes_potentials(
            system,
            params,
            &final_eval.multipoles,
            model.ewald,
            model.pbc_electrostatics.charged_cell,
            aes_cutoff,
        )?
    } else {
        AesPotentials::zeros(nat)
    };
    let final_shell_scc_potential = shell_resolved_scc_potentials(
        system,
        params,
        &basis,
        &final_eval.analysis.shell_charges,
        model.cutoffs.scc_short_range,
        model.ewald,
        model.pbc_electrostatics,
    )?;
    let common_fock = build_fock(
        system,
        params,
        &basis,
        &integrals,
        &h0,
        &final_eval.analysis.shell_charges,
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
    let spin_state = spin_polarization_state(
        &basis,
        &options.spin_polarization.parameters,
        &final_eval.shell_magnetizations,
    )?;
    let (fock_alpha, _fock_beta) = apply_spin_polarization_fock(
        &basis,
        &integrals.overlap,
        &common_fock,
        &spin_state.shell_potentials,
    )?;
    let repulsion_energy = model.repulsion_energy(system)?;
    let isotropic_scc_energy = shell_resolved_scc_energy(
        system,
        params,
        &basis,
        &final_eval.analysis.shell_charges,
        model.cutoffs.scc_short_range,
        model.ewald,
        model.pbc_electrostatics,
    )?;
    let third_order_energy =
        third_order_energy(params, &basis, &final_eval.analysis.shell_charges)?;
    let spin_energy = spin_state.energy;
    let total_internal_without_aes = final_eval.electronic_energy
        + repulsion_energy
        + isotropic_scc_energy
        + third_order_energy
        + final_d4.energy
        + spin_energy;
    let total_internal = total_internal_without_aes + final_aes.energy;
    let total_free_without_aes = total_internal_without_aes + final_eval.entropy_term;
    let total_free = total_internal + final_eval.entropy_term;
    let nbasis_final = basis.len();
    Ok(ElectronicResult {
        basis,
        integrals,
        h0,
        fock: fock_alpha,
        density: final_eval.density,
        energy_weighted_density: Matrix::zeros(nbasis_final, nbasis_final),
        orbital_energies: final_eval
            .alpha_orbital_energies
            .iter()
            .copied()
            .chain(final_eval.beta_orbital_energies.iter().copied())
            .collect(),
        occupations: final_eval.occupations,
        alpha_occupations: final_eval.alpha_occupations,
        beta_occupations: final_eval.beta_occupations,
        alpha_orbital_energies: final_eval.alpha_orbital_energies,
        beta_orbital_energies: final_eval.beta_orbital_energies,
        scc_residual_history: residual_history,
        spin_shell_magnetizations: final_eval.shell_magnetizations,
        spin_polarization_energy: spin_energy,
        // This constructor also zeroes the energy-weighted density: the path
        // does not support analytic gradients, so no AO spin density either.
        spin_density: None,
        mulliken_populations: final_eval.analysis.atomic_populations,
        ao_populations: final_eval.analysis.ao_populations,
        ao_charges: final_eval.analysis.ao_charges,
        shell_charges: final_eval.analysis.shell_charges,
        atomic_charges: final_eval.analysis.atomic_charges,
        multipoles: final_eval.multipoles,
        shell_scc_potential: final_shell_scc_potential,
        d4_atomic_potential: final_d4.atomic_potential.clone(),
        aes_potential: final_aes.clone(),
        electronic_energy: final_eval.electronic_energy,
        repulsion_energy,
        isotropic_scc_energy,
        third_order_energy,
        d4_energy: final_d4.energy,
        d4_pair_energy: final_d4.pair_energy,
        d4_atm_energy: final_d4.atm_energy,
        aes_energy: final_aes.energy,
        aes_pair_energy: final_aes.pair_energy,
        aes_onsite_polarization_energy: final_aes.onsite_polarization_energy,
        electronic_entropy_term: final_eval.entropy_term,
        fermi_level: 0.5 * (final_eval.fermi_level_alpha + final_eval.fermi_level_beta),
        fermi_level_alpha: final_eval.fermi_level_alpha,
        fermi_level_beta: final_eval.fermi_level_beta,
        coordination_numbers: coordination,
        total_internal_without_aes,
        total_internal,
        total_free_without_aes: total_free_without_aes,
        total_free,
        total_energy_without_aes: total_free_without_aes,
        total_energy: total_free,
        nelec,
        n_alpha: final_eval.n_alpha,
        n_beta: final_eval.n_beta,
        unpaired_electrons: final_eval.unpaired_electrons,
        spin_multiplicity: final_eval.spin_multiplicity,
        iterations,
        converged,
        lc: None,
        used_dc: false,
        dc: None,
    })
}

#[allow(clippy::too_many_arguments)]
fn evaluate_kpoint_spinpol_scf_state(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    basis: &BasisSet,
    kpoints: &[KPoint],
    coordination: &[f64],
    charges: &[f64],
    shell_charges: &[f64],
    spin_shell_magnetizations: &[f64],
    multipoles: &[AtomicMultipole],
    d4_model: &D4SelfConsistent,
    options: &ElectronicOptions,
    image_integral_pairs: &[AoImageIntegralPair],
    aes_cutoff: f64,
    unpaired: usize,
    shell_scc_kernel: Option<&ShellSccKernel>,
) -> Result<KSpinScfEvaluation> {
    let params = &model.params;
    let nat = system.atoms.len();
    let d4_shift = if options.enable_d4 {
        d4_model
            .energy_and_potential_with_cn(system, params, charges, coordination)?
            .atomic_potential
    } else {
        vec![0.0; nat]
    };
    let aes_potential = if options.enable_aes_scf {
        Some(ewald_aes_potentials(
            system,
            params,
            multipoles,
            model.ewald,
            model.pbc_electrostatics.charged_cell,
            aes_cutoff,
        )?)
    } else {
        None
    };
    // k-independent isotropic SCC shell potential via the prebuilt Ewald kernel
    // (O(n^2) matvec, charged-cell capable) instead of a full direct Ewald per iter.
    let scc_shell_potential = shell_resolved_scc_potential_from_kernel_or_direct(
        shell_scc_kernel,
        system,
        params,
        basis,
        shell_charges,
        model.cutoffs.scc_short_range,
        model.ewald,
        model.pbc_electrostatics,
    )?;
    let third_order_potential = third_order_shell_potentials(params, basis, shell_charges)?;
    let spin_state = spin_polarization_state(
        basis,
        &options.spin_polarization.parameters,
        spin_shell_magnetizations,
    )?;

    let mut alpha_points: Vec<KScfPoint> = Vec::with_capacity(kpoints.len());
    let mut beta_points: Vec<KScfPoint> = Vec::with_capacity(kpoints.len());
    let mut alpha_values = Vec::new();
    let mut beta_values = Vec::new();
    let mut alpha_weights = Vec::new();
    let mut beta_weights = Vec::new();

    for &kp in kpoints {
        let common = build_kpoint_scf_matrices_from_pairs(
            system,
            basis,
            kp,
            image_integral_pairs,
            if options.enable_cn_hamiltonian {
                Some(coordination)
            } else {
                None
            },
            &scc_shell_potential,
            Some(&d4_shift),
            aes_potential.as_ref(),
            &third_order_potential,
        )?;
        let fock_alpha =
            spin_shifted_complex_fock(basis, &common, &spin_state.shell_potentials, 1.0)?;
        let fock_beta =
            spin_shifted_complex_fock(basis, &common, &spin_state.shell_potentials, -1.0)?;
        let s_real = realify_complex_hermitian(&common.overlap)?;
        let h_alpha = realify_complex_hermitian(&fock_alpha)?;
        let h_beta = realify_complex_hermitian(&fock_beta)?;
        let eig_alpha = lowdin_solve_generalized(&h_alpha, &s_real, options.eigen_tolerance)?;
        let eig_beta = lowdin_solve_generalized(&h_beta, &s_real, options.eigen_tolerance)?;
        let alpha_bands =
            compact_kpoint_bands(&eig_alpha.values, &eig_alpha.vectors, &s_real, basis.len())?;
        let beta_bands =
            compact_kpoint_bands(&eig_beta.values, &eig_beta.vectors, &s_real, basis.len())?;
        for b in &alpha_bands {
            alpha_values.push(b.energy);
            alpha_weights.push(kp.weight);
        }
        for b in &beta_bands {
            beta_values.push(b.energy);
            beta_weights.push(kp.weight);
        }
        alpha_points.push(KScfPoint {
            kpoint: kp,
            matrices: common.clone(),
            bands: alpha_bands,
        });
        beta_points.push(KScfPoint {
            kpoint: kp,
            matrices: common,
            bands: beta_bands,
        });
    }

    let nelec = basis.total_reference_electrons - options.charge;
    let n_total = nelec.round() as i64;
    let n_alpha = ((n_total + unpaired as i64) / 2) as f64;
    let n_beta = ((n_total - unpaired as i64) / 2) as f64;
    if n_beta < -1.0e-12 {
        return Err(Gfn2Error::InvalidInput(
            "negative beta electron count in spin-polarized k-point SCC".to_string(),
        ));
    }
    let occ_alpha = weighted_spin_channel_occupations(
        &alpha_values,
        &alpha_weights,
        n_alpha,
        options.electronic_temperature,
    )?;
    let occ_beta = weighted_spin_channel_occupations(
        &beta_values,
        &beta_weights,
        n_beta,
        options.electronic_temperature,
    )?;

    let mut cursor = 0usize;
    for point in &mut alpha_points {
        for band in &mut point.bands {
            band.occupation = occ_alpha.occupations[cursor];
            band.alpha_occupation = occ_alpha.occupations[cursor];
            cursor += 1;
        }
    }
    cursor = 0usize;
    for point in &mut beta_points {
        for band in &mut point.bands {
            band.occupation = occ_beta.occupations[cursor];
            band.beta_occupation = occ_beta.occupations[cursor];
            cursor += 1;
        }
    }

    let density_alpha = kpoint_home_density(basis.len(), &alpha_points)?;
    let density_beta = kpoint_home_density(basis.len(), &beta_points)?;
    let density = matrix_add(&density_alpha, &density_beta)?;
    let mut combined_points = Vec::with_capacity(kpoints.len());
    for idx in 0..alpha_points.len() {
        let mut bands = alpha_points[idx].bands.clone();
        bands.extend(beta_points[idx].bands.clone());
        combined_points.push(KScfPoint {
            kpoint: alpha_points[idx].kpoint,
            matrices: alpha_points[idx].matrices.clone(),
            bands,
        });
    }
    let (analysis, multipoles) =
        kpoint_mulliken_and_multipoles(system, basis, &combined_points, image_integral_pairs)?;
    let shell_magnetizations = kpoint_shell_magnetizations(basis, &alpha_points, &beta_points)?;
    let electronic_energy =
        kpoint_one_electron_energy(&alpha_points)? + kpoint_one_electron_energy(&beta_points)?;
    let occupations = occ_alpha
        .occupations
        .iter()
        .copied()
        .chain(occ_beta.occupations.iter().copied())
        .collect::<Vec<_>>();
    Ok(KSpinScfEvaluation {
        density,
        analysis,
        multipoles,
        shell_magnetizations,
        electronic_energy,
        alpha_orbital_energies: alpha_values,
        beta_orbital_energies: beta_values,
        occupations,
        alpha_occupations: occ_alpha.occupations,
        beta_occupations: occ_beta.occupations,
        n_alpha,
        n_beta,
        fermi_level_alpha: occ_alpha.fermi_level,
        fermi_level_beta: occ_beta.fermi_level,
        entropy_term: occ_alpha.entropy_term + occ_beta.entropy_term,
        unpaired_electrons: unpaired,
        spin_multiplicity: unpaired + 1,
    })
}

// pub(crate) for the module split
pub(crate) fn spin_shifted_complex_fock(
    basis: &BasisSet,
    common: &KScfMatrices,
    shell_potentials: &[f64],
    sign: f64,
) -> Result<ComplexMatrixBlock> {
    if shell_potentials.len() != basis.shells.len() {
        return Err(Gfn2Error::InvalidInput(
            "spin-polarization potential vector length mismatch".to_string(),
        ));
    }
    let n = basis.len();
    let mut out = common.fock.clone();
    for mu in 0..n {
        let p_mu = shell_potentials[basis.aos[mu].shell_index];
        for nu in mu..n {
            let p_nu = shell_potentials[basis.aos[nu].shell_index];
            let scale = sign * 0.5 * (p_mu + p_nu);
            let dre = scale * common.overlap.re[(mu, nu)];
            let dim = scale * common.overlap.im[(mu, nu)];
            out.re[(mu, nu)] += dre;
            out.im[(mu, nu)] += dim;
            if mu != nu {
                out.re[(nu, mu)] += dre;
                out.im[(nu, mu)] -= dim;
            } else {
                out.im[(mu, mu)] = 0.0;
            }
        }
    }
    out.hermitize();
    Ok(out)
}

fn kpoint_shell_magnetizations(
    basis: &BasisSet,
    alpha_points: &[KScfPoint],
    beta_points: &[KScfPoint],
) -> Result<Vec<f64>> {
    let alpha = kpoint_shell_populations(basis, alpha_points)?;
    let beta = kpoint_shell_populations(basis, beta_points)?;
    Ok(alpha
        .iter()
        .zip(beta.iter())
        .map(|(&a, &b)| a - b)
        .collect())
}
