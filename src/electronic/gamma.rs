// SPDX-License-Identifier: GPL-3.0-or-later
//! Closed-shell Gamma-point SCC driver: the real-space fixed-point loop with
//! the Fock-space accelerator branch, the post-SCF polish, and the final
//! energy assembly. Also dispatches the spin-polarized, LC/OFX and k-point
//! paths that share the same public entry point.

use crate::aes::{prepare_ewald_aes_potential_cache, AesPotentials};
use crate::basis::{BasisOptions, BasisSet};
use crate::coordination::CoordinationOptions;
use crate::dispersion::{default_d4_options_from_system, D4SelfConsistent};
use crate::error::{Gfn2Error, Result};
use crate::integrals::IntegralOptions;
use crate::linalg::{lowdin_orthogonalizer, lowdin_solve_with_orthogonalizer, Matrix};
use crate::model::Gfn2PbcModel;
use crate::multipole::AtomicMultipole;
use crate::occupations::spin_resolved_occupations;
use crate::system::PeriodicSystem;

use super::bloch::run_electronic_core_kpoints;
use super::lc::run_electronic_core_lc_gamma;
use super::scc_common::{
    adaptive_scf_mixing, apply_fourth_order_coefficient, apply_mo_level_shift,
    apply_scc_state_trusted, build_fock_gamma_from_image_pairs,
    build_h0_gamma_with_cn_from_image_pairs, build_shell_scc_kernel, density_from_coefficients,
    energy_weighted_density_from_coefficients, initial_atomic_charges_for, initial_f64_or_zeros, initial_multipoles_or_default,
    integral_matrices_from_image_pairs, max_multipole_delta, mix_multipoles,
    mulliken_and_multipoles_from_image_pairs, normalized_level_shift, one_electron_energy,
    pack_scc_diis_weights, pack_scc_state, precompute_ao_image_integral_pairs,
    shell_resolved_scc_energy_from_kernel_or_direct,
    shell_resolved_scc_potential_from_kernel_or_direct, third_order_energy, try_broyden_scc_update,
    try_diis_scc_update, update_active_level_shift, vector_difference, SccBroydenHistory,
    SccDiisHistory,
};
use super::spinpol::{run_electronic_core_spinpol_gamma, run_electronic_core_spinpol_kpoints};
use super::{
    aes_potentials_for_scf, apply_d4_cutoff_options, effective_coordination_cutoff,
    resolve_eeqbc_d4_charges, ElectronicOptions, ElectronicResult, MullikenAnalysis,
};

/// Residual-growth factor above which the post-SCF fixed-point polish is
/// considered to be diverging.  The polish is an *undamped* fixed-point
/// iteration whose Jacobian can have a spectral radius > 1 for highly
/// polarizable references (the textbook example is linear CO2, whose pi system
/// produces a charge-sloshing mode that grows ~2.5x per undamped step).  When
/// the residual grows past this factor of the best iterate seen so far we stop
/// and restore the lowest-residual snapshot, so the polish can never amplify
/// round-off away from the converged SCC stationary point.
const POLISH_RESIDUAL_GROWTH_LIMIT: f64 = 2.0;

/// Lowest-residual snapshot of the post-SCF polish loop (closed-shell Gamma).
/// Capturing the best iterate lets the polish bail out the instant an undamped
/// fixed-point step starts to diverge while still returning a fully consistent
/// (density, energy-weighted density, charges, multipoles, D4/AES potential)
/// set for the analytic gradient.
struct GammaPolishSnapshot {
    density: Matrix,
    energy_weighted_density: Matrix,
    orbital_energies: Vec<f64>,
    occupations: Vec<f64>,
    alpha_occupations: Vec<f64>,
    beta_occupations: Vec<f64>,
    n_alpha: f64,
    n_beta: f64,
    fermi_level: f64,
    fermi_level_alpha: f64,
    fermi_level_beta: f64,
    entropy_term: f64,
    unpaired_electrons: usize,
    spin_multiplicity: usize,
    analysis: MullikenAnalysis,
    multipoles: Vec<AtomicMultipole>,
    d4: crate::dispersion::D4Energy,
    aes: AesPotentials,
    /// Subsystem eigen solutions of this iterate on the divide-and-conquer path.
    dc_solutions: Option<Vec<crate::dc::DcSubsystemSolution>>,
}

pub fn run_electronic_core(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    options: ElectronicOptions,
) -> Result<ElectronicResult> {
    let _profile_total = crate::profile::scope("run_electronic_core.gamma_total");
    apply_fourth_order_coefficient(&options);
    let params = &model.params;
    if !(0.0..=1.0).contains(&options.mixing) {
        return Err(Gfn2Error::InvalidInput(format!(
            "SCF mixing must be in [0,1], got {}",
            options.mixing
        )));
    }
    if options.nprim > 6 {
        return Err(Gfn2Error::InvalidInput(format!(
            "nprim must be 0 or 1..=6, got {}",
            options.nprim
        )));
    }
    if let Some(mesh) = options.kpoint_grid {
        if mesh.contains(&0) {
            return Err(Gfn2Error::InvalidInput(
                "k-point mesh dimensions must be >= 1".to_string(),
            ));
        }
    }
    let lc_active = options
        .range_separation
        .map(|rs| rs.enabled)
        .unwrap_or(false)
        || options.one_center_d.is_active();
    if options.dc_enabled {
        // k-point meshes are accepted: the dispatch below routes them to the
        // Bloch driver, which runs the per-k DC step with one global Fermi level.
        crate::dc::validate_dc_options(
            lc_active,
            options.spin_polarization.enabled,
            options.unpaired_electrons,
            options.multiplicity,
            options.electronic_temperature,
        )?;
    }
    if lc_active {
        return run_electronic_core_lc_gamma(system, model, options);
    }
    if options.spin_polarization.enabled {
        if let Some(mesh) = options.kpoint_grid {
            if mesh != [1, 1, 1] {
                return run_electronic_core_spinpol_kpoints(system, model, options);
            }
        }
        return run_electronic_core_spinpol_gamma(system, model, options);
    }
    if let Some(mesh) = options.kpoint_grid {
        if mesh.contains(&0) {
            return Err(Gfn2Error::InvalidInput(
                "k-point mesh dimensions must be >= 1".to_string(),
            ));
        }
        if mesh != [1, 1, 1] {
            return run_electronic_core_kpoints(system, model, options);
        }
    }

    let basis = {
        let _profile = crate::profile::scope("electronic.basis_build");
        BasisSet::build(
            system,
            params,
            BasisOptions {
                nprim: options.nprim,
            },
        )?
    };
    if basis.is_empty() {
        return Err(Gfn2Error::InvalidInput("empty AO basis".to_string()));
    }
    let integral_cutoff = if options.integral_cutoff > 0.0 {
        options.integral_cutoff
    } else {
        model.cutoffs.integral
    };
    let image_integral_pairs = {
        let _profile = crate::profile::scope("electronic.precompute_ao_image_integral_pairs");
        let pairs = precompute_ao_image_integral_pairs(
            system,
            params,
            &basis,
            IntegralOptions {
                cutoff: integral_cutoff,
                screening_threshold: options.integral_screening,
            },
        )?;
        crate::profile::event("electronic.ao_image_pair_count", pairs.len());
        pairs
    };
    let integrals = {
        let _profile = crate::profile::scope("electronic.integral_matrices_from_image_pairs");
        integral_matrices_from_image_pairs(basis.len(), &image_integral_pairs)
    };
    let cn_cutoff = effective_coordination_cutoff(system, &options, model);
    let coordination = if options.enable_cn_hamiltonian || options.enable_d4 {
        let _profile = crate::profile::scope("electronic.coordination_numbers");
        // Per-atom counting radii: the NN-xTB `atom.rcov` overlay when
        // installed, else the table bit-identically.
        let cn_radii = crate::coordination::cn_radii_for_system(params, system)?;
        crate::coordination::coordination_numbers_with_options_and_radii(
            system,
            CoordinationOptions {
                cutoff: cn_cutoff,
                smooth_width: options.coordination_smoothing.max(0.0),
                ..CoordinationOptions::default()
            },
            &cn_radii,
        )?
    } else {
        vec![0.0; system.atoms.len()]
    };
    let h0 = {
        let _profile = crate::profile::scope("electronic.build_h0_gamma_with_cn");
        build_h0_gamma_with_cn_from_image_pairs(
            &basis,
            &image_integral_pairs,
            if options.enable_cn_hamiltonian {
                Some(&coordination)
            } else {
                None
            },
        )?
    };
    let shell_scc_kernel = {
        let _profile = crate::profile::scope("electronic.build_shell_scc_kernel");
        build_shell_scc_kernel(
            system,
            params,
            &basis,
            model.cutoffs.scc_short_range,
            model.ewald,
            model.pbc_electrostatics,
        )?
    };

    // The DC partition depends only on geometry and basis, so it is built once
    // and reused by every SCC iteration and by the final polish.
    let dc_partition = if options.dc_enabled {
        let _profile = crate::profile::scope("electronic.dc_build_partition");
        Some(crate::dc::build_partition(
            system,
            &basis,
            &options.dc_scheme,
            options.dc_buffer_radius,
        )?)
    } else {
        None
    };

    // O(nao^3), and only the exact path consumes it: the DC path diagonalizes
    // its own subsystem blocks (each with its own generalized Lowdin solve, so
    // the overlap is still checked for positive definiteness there) and the
    // Fock-space accelerator is disabled under DC. Building it unconditionally
    // would reintroduce exactly the cubic term DC exists to remove.
    let orthogonalizer = if dc_partition.is_none() {
        let _profile = crate::profile::scope("electronic.lowdin_orthogonalizer");
        Some(lowdin_orthogonalizer(
            &integrals.overlap,
            options.eigen_tolerance,
        )?)
    } else {
        None
    };

    let nelec = basis.total_reference_electrons - options.charge;
    if nelec <= 0.0 {
        return Err(Gfn2Error::InvalidInput(format!(
            "non-positive electron count {nelec}"
        )));
    }
    if options.dc_enabled {
        let spec = crate::occupations::resolve_spin_specification(
            nelec,
            options.unpaired_electrons,
            options.multiplicity,
        )?;
        if spec.unpaired_electrons != 0 {
            return Err(Gfn2Error::InvalidInput(format!(
                "divide-and-conquer SCC is implemented for closed-shell references only, but \
                 {nelec} electrons imply {} unpaired electron(s)",
                spec.unpaired_electrons
            )));
        }
    }
    let mut occupations = vec![0.0; basis.len()];
    let mut alpha_occupations = vec![0.0; basis.len()];
    let mut beta_occupations = vec![0.0; basis.len()];
    let mut n_alpha = 0.0;
    let mut n_beta = 0.0;
    let mut fermi_level = 0.0;
    let mut fermi_level_alpha = 0.0;
    let mut fermi_level_beta = 0.0;
    let mut entropy_term = 0.0;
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
    let mut multipoles = initial_multipoles_or_default(&options.initial_multipoles, nat);
    let aes_cutoff = if options.aes_cutoff > 0.0 {
        options.aes_cutoff
    } else {
        model.cutoffs.aes
    };
    let aes_potential_cache = if options.enable_aes_scf {
        let _profile = crate::profile::scope("electronic.prepare_aes_potential_cache");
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
    let mut density = Matrix::zeros(basis.len(), basis.len());
    let mut orbital_energies = Vec::new();
    let mut converged = false;
    let mut iterations = 0usize;
    let mut current_mixing = options.mixing;
    let mut previous_residual: Option<f64> = None;
    // One f64 per iteration. Cheap enough to always keep, and the only record
    // that survives to say whether an unconverged run was creeping, sloshing
    // or stalled.
    let mut residual_history: Vec<f64> = Vec::new();
    let mut diis_history = SccDiisHistory::new(options.scf_diis_size);
    let mut broyden_history = SccBroydenHistory::new(options.scf_broyden_size);
    let mut active_level_shift = normalized_level_shift(options.level_shift);
    let mut level_shift_reference: Option<(Matrix, Vec<f64>)> = None;
    // Fock-space ADIIS -> CDIIS accelerator state (see crate::scc_accel).
    // `fock_accel_enabled` can drop to false mid-run: on pathological
    // surfaces (e.g. forced high-spin lanthanide occupations) the ADIIS
    // energy model can wander; the divergence guard below then hands the
    // remaining iterations to the legacy charge-space accelerators.
    let mut fock_accel_enabled =
        options.scf_accelerator == crate::scc_accel::SccAccelerator::FockAdiisCdiis;
    if fock_accel_enabled && dc_partition.is_some() {
        // The DC density is not a diagonalization of the extrapolated Fock
        // matrix, so the ADIIS energy model does not apply.
        eprintln!(
            "note: divide-and-conquer SCC does not support the Fock-space ADIIS/CDIIS \
             accelerator; falling back to charge-space acceleration."
        );
        fock_accel_enabled = false;
    }
    let mut fock_accel =
        crate::scc_accel::FockAccelHistory::new(options.scf_diis_size.clamp(2, 8));
    let mut fock_accel_prev_density: Option<Matrix> = None;
    let mut fock_accel_best_residual = f64::INFINITY;
    const FOCK_ACCEL_ADIIS_SWITCH: f64 = 1.0e-2;
    const FOCK_ACCEL_DIVERGENCE_FACTOR: f64 = 1.0e2;
    const FOCK_ACCEL_GUARD_START: usize = 8;

    // Geometry-only D4 state (covCN, neighbour enumerations, C6 reference
    // tables) is invariant across SCC iterations: hoist it out of the loop
    // instead of re-deriving it - and taking the global geometry-cache mutexes
    // - inside every iteration of every concurrently-training rayon worker.
    let d4_scf_context = if options.enable_d4 && eeqbc_d4_charges.is_none() {
        let _profile = crate::profile::scope("electronic.scf.d4_context");
        Some(d4_model.scf_context(system, params)?)
    } else {
        None
    };

    for iter in 1..=options.max_scf.max(1) {
        let _profile_iter = crate::profile::scope("electronic.scf_iteration");
        iterations = iter;
        let d4_shift = if let Some(ctx) = d4_scf_context.as_ref() {
            let _profile = crate::profile::scope("electronic.scf.d4_energy_potential");
            d4_model
                .energy_potential_parts_with_context(system, &charges, ctx)?
                .2
        } else {
            // No Fock coupling when D4 is off or uses SCF-independent EEQ-BC charges.
            vec![0.0; nat]
        };
        let aes_potential = if options.enable_aes_scf {
            let _profile = crate::profile::scope("electronic.scf.aes_potential");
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
        let mut fock = {
            let _profile = crate::profile::scope("electronic.scf.build_fock_gamma");
            build_fock_gamma_from_image_pairs(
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
            )?
        };
        if fock_accel_enabled {
            // Record (F, P_prev, e) on the un-shifted Fock and replace the
            // matrix to diagonalize with the ADIIS/CDIIS extrapolation.
            if let Some(prev_density) = fock_accel_prev_density.as_ref() {
                let _profile = crate::profile::scope("electronic.scf.fock_accel");
                let error = crate::scc_accel::orthogonal_commutator(
                    &fock,
                    prev_density,
                    &integrals.overlap,
                    orthogonalizer
                        .as_ref()
                        .expect("Fock accelerator is disabled under DC, so the exact path built X"),
                )?;
                fock_accel.push(crate::scc_accel::FockAccelEntry::single(
                    fock.clone(),
                    prev_density.clone(),
                    error,
                ));
                if let (Some(extrapolated), _kind) =
                    crate::scc_accel::extrapolated_fock(&fock_accel, FOCK_ACCEL_ADIIS_SWITCH)?
                {
                    fock = extrapolated;
                }
            }
        }
        let mut mo_vectors: Option<Matrix> = None;
        if let Some(partition) = dc_partition.as_ref() {
            let _profile = crate::profile::scope("electronic.scf.dc_density_step");
            let step = crate::dc::dc_density_step(
                partition,
                &fock,
                &integrals.overlap,
                nelec,
                options.electronic_temperature,
                options.eigen_tolerance,
                false,
            )?;
            orbital_energies = step.pooled_eigenvalues;
            occupations = step.pooled_occupations;
            alpha_occupations = occupations.iter().map(|&f| 0.5 * f).collect();
            beta_occupations = alpha_occupations.clone();
            n_alpha = 0.5 * nelec;
            n_beta = 0.5 * nelec;
            fermi_level_alpha = step.fermi_level;
            fermi_level_beta = step.fermi_level;
            fermi_level = step.fermi_level;
            entropy_term = step.entropy_term;
            density = step.density;
        } else {
            if let Some((coeff, occ)) = level_shift_reference.as_ref() {
                apply_mo_level_shift(
                    &mut fock,
                    &integrals.overlap,
                    coeff,
                    occ,
                    active_level_shift,
                )?;
            }
            let eig = {
                let _profile = crate::profile::scope("electronic.scf.lowdin_solve");
                lowdin_solve_with_orthogonalizer(
                    &fock,
                    orthogonalizer
                        .as_ref()
                        .expect("this branch runs only without a DC partition, which builds X"),
                    options.eigen_tolerance,
                )?
            };
            orbital_energies = eig.values;
            let occ_result = spin_resolved_occupations(
                &orbital_energies,
                nelec,
                options.unpaired_electrons,
                options.multiplicity,
                options.electronic_temperature,
            )?;
            occupations = occ_result.occupations;
            alpha_occupations = occ_result.alpha_occupations;
            beta_occupations = occ_result.beta_occupations;
            n_alpha = occ_result.n_alpha;
            n_beta = occ_result.n_beta;
            fermi_level_alpha = occ_result.fermi_level_alpha;
            fermi_level_beta = occ_result.fermi_level_beta;
            fermi_level = 0.5 * (fermi_level_alpha + fermi_level_beta);
            entropy_term = occ_result.entropy_term;
            density = {
                let _profile = crate::profile::scope("electronic.scf.density_from_coefficients");
                density_from_coefficients(&eig.vectors, &occupations)?
            };
            mo_vectors = Some(eig.vectors);
        }
        let (analysis, new_multipoles) = {
            let _profile = crate::profile::scope("electronic.scf.mulliken_and_multipoles");
            mulliken_and_multipoles_from_image_pairs(
                system,
                &basis,
                &image_integral_pairs,
                &density,
            )?
        };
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
        let multipole_delta = max_multipole_delta(&new_multipoles, &multipoles);
        let residual = charge_delta.max(shell_delta).max(multipole_delta);
        residual_history.push(residual);
        if residual < options.charge_tolerance {
            converged = true;
            break;
        }
        if fock_accel_enabled {
            fock_accel_best_residual = fock_accel_best_residual.min(residual);
            if iter >= FOCK_ACCEL_GUARD_START
                && residual
                    > FOCK_ACCEL_DIVERGENCE_FACTOR * fock_accel_best_residual.max(1.0e-14)
            {
                // Divergence guard: the energy-model extrapolation is
                // wandering (seen on forced high-spin open-shell surfaces).
                // Hand the remaining iterations to the legacy charge-space
                // accelerators from the best current state.
                fock_accel_enabled = false;
                fock_accel.clear();
                fock_accel_prev_density = None;
                diis_history.clear();
                broyden_history.clear();
            } else {
                // The Fock-space extrapolation replaces the charge-space
                // update: accept the raw Mulliken results (no damping) and let
                // the next iteration's ADIIS/CDIIS extrapolation stabilize.
                fock_accel_prev_density = Some(density.clone());
                if let Some(prev) = previous_residual {
                    if residual > options.scf_diis_restart_factor.max(1.1) * prev.max(1.0e-30) {
                        fock_accel.clear();
                    }
                }
                charges = analysis.atomic_charges.clone();
                shell_charges = analysis.shell_charges.clone();
                multipoles = new_multipoles.clone();
                previous_residual = Some(residual);
                continue;
            }
        }
        if let Some(vectors) = mo_vectors {
            level_shift_reference = Some((vectors, occupations.clone()));
        }
        // Auto-engage the level shift only at zero electronic temperature (Fermi
        // smearing already damps sloshing at finite T).
        if options.electronic_temperature <= 0.0 {
            active_level_shift = update_active_level_shift(
                active_level_shift,
                options.level_shift_decay,
                previous_residual,
                residual,
            );
        }
        if let Some(prev) = previous_residual {
            if residual > options.scf_diis_restart_factor.max(1.1) * prev.max(1.0e-30) {
                diis_history.clear();
                broyden_history.clear();
            }
        }
        current_mixing = adaptive_scf_mixing(&options, current_mixing, previous_residual, residual);
        let current_state = pack_scc_state(&charges, &shell_charges, None, &multipoles);
        let target_state = pack_scc_state(
            &analysis.atomic_charges,
            &analysis.shell_charges,
            None,
            &new_multipoles,
        );
        let metric_weights = pack_scc_diis_weights(&charges, &shell_charges, None, &multipoles);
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
                None,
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
                    None,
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
            mix_multipoles(&mut multipoles, &new_multipoles, current_mixing);
        }
        previous_residual = Some(residual);
    }

    // Final fixed-point polishing.  The SCF loop convergence test compares the
    // density generated by a Fock matrix built from the previous SCC variables.
    // For analytical gradients the energy-weighted density W must correspond to
    // the same final Fock operator whose overlap-dependent scalar shifts enter
    // the Pulay term.  A single post-SCF diagonalization is not sufficient in
    // general, so perform a few tight fixed-point polish iterations.
    let (mut final_analysis, mut final_multipoles) =
        mulliken_and_multipoles_from_image_pairs(system, &basis, &image_integral_pairs, &density)?;
    let mut final_d4 = if options.enable_d4 {
        let charges_for_d4 = eeqbc_d4_charges
            .as_deref()
            .unwrap_or(&final_analysis.atomic_charges);
        let mut e = if let Some(ctx) = d4_scf_context.as_ref() {
            d4_model.energy_and_potential_with_context(system, charges_for_d4, ctx)?
        } else {
            d4_model.energy_and_potential_with_cn(system, params, charges_for_d4, &coordination)?
        };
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
    let mut final_aes = if options.enable_aes_scf {
        aes_potentials_for_scf(
            &aes_potential_cache,
            system,
            params,
            &final_multipoles,
            model,
            aes_cutoff,
        )?
    } else {
        AesPotentials::zeros(nat)
    };
    let mut energy_weighted_density = Matrix::zeros(basis.len(), basis.len());
    let mut final_unpaired_electrons = 0usize;
    let mut final_spin_multiplicity = 1usize;
    let mut final_dc_solutions: Option<Vec<crate::dc::DcSubsystemSolution>> = None;
    let mut best_polish: Option<GammaPolishSnapshot> = None;
    let mut best_polish_residual = f64::INFINITY;
    for _ in 0..options.final_polish_iterations.max(1) {
        let _profile_polish = crate::profile::scope("electronic.final_polish_iteration");
        let fock = {
            let _profile = crate::profile::scope("electronic.final.build_fock_gamma");
            build_fock_gamma_from_image_pairs(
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
                &final_analysis.shell_charges,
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
            )?
        };
        if let Some(partition) = dc_partition.as_ref() {
            let _profile = crate::profile::scope("electronic.final.dc_density_step");
            let step = crate::dc::dc_density_step(
                partition,
                &fock,
                &integrals.overlap,
                nelec,
                options.electronic_temperature,
                options.eigen_tolerance,
                true,
            )?;
            orbital_energies = step.pooled_eigenvalues;
            occupations = step.pooled_occupations;
            alpha_occupations = occupations.iter().map(|&f| 0.5 * f).collect();
            beta_occupations = alpha_occupations.clone();
            n_alpha = 0.5 * nelec;
            n_beta = 0.5 * nelec;
            fermi_level_alpha = step.fermi_level;
            fermi_level_beta = step.fermi_level;
            fermi_level = step.fermi_level;
            entropy_term = step.entropy_term;
            final_unpaired_electrons = 0;
            final_spin_multiplicity = 1;
            density = step.density;
            energy_weighted_density = step
                .energy_weighted_density
                .expect("DC step returns W when requested");
            final_dc_solutions = Some(step.subsystems);
        } else {
            let eig_final = {
                let _profile = crate::profile::scope("electronic.final.lowdin_solve");
                lowdin_solve_with_orthogonalizer(
                    &fock,
                    orthogonalizer
                        .as_ref()
                        .expect("this branch runs only without a DC partition, which builds X"),
                    options.eigen_tolerance,
                )?
            };
            orbital_energies = eig_final.values;
            let occ_result = spin_resolved_occupations(
                &orbital_energies,
                nelec,
                options.unpaired_electrons,
                options.multiplicity,
                options.electronic_temperature,
            )?;
            occupations = occ_result.occupations;
            alpha_occupations = occ_result.alpha_occupations;
            beta_occupations = occ_result.beta_occupations;
            n_alpha = occ_result.n_alpha;
            n_beta = occ_result.n_beta;
            fermi_level_alpha = occ_result.fermi_level_alpha;
            fermi_level_beta = occ_result.fermi_level_beta;
            fermi_level = 0.5 * (fermi_level_alpha + fermi_level_beta);
            entropy_term = occ_result.entropy_term;
            final_unpaired_electrons = occ_result.unpaired_electrons;
            final_spin_multiplicity = occ_result.spin_multiplicity;
            density = {
                let _profile = crate::profile::scope("electronic.final.density_from_coefficients");
                density_from_coefficients(&eig_final.vectors, &occupations)?
            };
            energy_weighted_density = {
                let _profile = crate::profile::scope("electronic.final.energy_weighted_density");
                energy_weighted_density_from_coefficients(
                    &eig_final.vectors,
                    &occupations,
                    &orbital_energies,
                )?
            };
        }
        let (next_analysis, next_multipoles) = {
            let _profile = crate::profile::scope("electronic.final.mulliken_and_multipoles");
            mulliken_and_multipoles_from_image_pairs(
                system,
                &basis,
                &image_integral_pairs,
                &density,
            )?
        };
        let delta_charge = next_analysis
            .atomic_charges
            .iter()
            .zip(final_analysis.atomic_charges.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max);
        let delta_shell = next_analysis
            .shell_charges
            .iter()
            .zip(final_analysis.shell_charges.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max);
        let delta_multipole = max_multipole_delta(&next_multipoles, &final_multipoles);
        final_analysis = next_analysis;
        final_multipoles = next_multipoles;
        final_d4 = if options.enable_d4 {
            let _profile = crate::profile::scope("electronic.final.d4_energy_potential");
            let charges_for_d4 = eeqbc_d4_charges
                .as_deref()
                .unwrap_or(&final_analysis.atomic_charges);
            let mut e = if let Some(ctx) = d4_scf_context.as_ref() {
                d4_model.energy_and_potential_with_context(system, charges_for_d4, ctx)?
            } else {
                d4_model.energy_and_potential_with_cn(
                    system,
                    params,
                    charges_for_d4,
                    &coordination,
                )?
            };
            if eeqbc_d4_charges.is_some() {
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
        final_aes = if options.enable_aes_scf {
            let _profile = crate::profile::scope("electronic.final.aes_potential");
            aes_potentials_for_scf(
                &aes_potential_cache,
                system,
                params,
                &final_multipoles,
                model,
                aes_cutoff,
            )?
        } else {
            AesPotentials::zeros(nat)
        };
        let polish_residual = delta_charge.max(delta_shell).max(delta_multipole);
        if polish_residual < best_polish_residual {
            best_polish_residual = polish_residual;
            best_polish = Some(GammaPolishSnapshot {
                density: density.clone(),
                energy_weighted_density: energy_weighted_density.clone(),
                orbital_energies: orbital_energies.clone(),
                occupations: occupations.clone(),
                alpha_occupations: alpha_occupations.clone(),
                beta_occupations: beta_occupations.clone(),
                n_alpha,
                n_beta,
                fermi_level,
                fermi_level_alpha,
                fermi_level_beta,
                entropy_term,
                unpaired_electrons: final_unpaired_electrons,
                spin_multiplicity: final_spin_multiplicity,
                analysis: final_analysis.clone(),
                multipoles: final_multipoles.clone(),
                d4: final_d4.clone(),
                aes: final_aes.clone(),
                dc_solutions: final_dc_solutions.clone(),
            });
        }
        if polish_residual < options.charge_tolerance {
            break;
        }
        if polish_residual > POLISH_RESIDUAL_GROWTH_LIMIT * best_polish_residual {
            // Undamped fixed-point divergence (e.g. linear CO2's polarizable pi
            // system): stop and fall back to the lowest-residual snapshot below
            // instead of letting the polish amplify round-off into a garbage
            // density (which would corrupt the analytic gradient/Hessian).
            break;
        }
    }
    // Always finalize from the lowest-residual polish iterate.  For a healthy
    // (contractive) polish this is simply the last, most-converged step; for a
    // divergent one it restores the best snapshot taken before the blow-up.
    if let Some(best) = best_polish {
        density = best.density;
        energy_weighted_density = best.energy_weighted_density;
        orbital_energies = best.orbital_energies;
        occupations = best.occupations;
        alpha_occupations = best.alpha_occupations;
        beta_occupations = best.beta_occupations;
        n_alpha = best.n_alpha;
        n_beta = best.n_beta;
        fermi_level = best.fermi_level;
        fermi_level_alpha = best.fermi_level_alpha;
        fermi_level_beta = best.fermi_level_beta;
        entropy_term = best.entropy_term;
        final_unpaired_electrons = best.unpaired_electrons;
        final_spin_multiplicity = best.spin_multiplicity;
        final_analysis = best.analysis;
        final_multipoles = best.multipoles;
        final_d4 = best.d4;
        final_aes = best.aes;
        final_dc_solutions = best.dc_solutions;
    }
    // The fixed-point polish can reach self-consistency after the main SCC loop
    // hit its iteration cap; reflect that in `converged` and only warn when the
    // density is genuinely not self-consistent.
    if !converged
        && best_polish_residual.is_finite()
        && best_polish_residual < options.charge_tolerance
    {
        converged = true;
    }
    if !converged {
        eprintln!(
            "warning: SCC did not reach charge tolerance {:.1e} in {} iteration(s) \
             (best residual {:.3e}); using the lowest-residual iterate. For hard references try \
             a larger --max-scf, a smaller --mix, a non-zero level shift, or electronic \
             temperature (--etemp).",
            options.charge_tolerance, iterations, best_polish_residual
        );
    }
    let fock = build_fock_gamma_from_image_pairs(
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
        &final_analysis.shell_charges,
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
    let analysis = final_analysis;
    let multipoles = final_multipoles;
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
    let third_order_energy = third_order_energy(params, &basis, &analysis.shell_charges)?;
    let d4_energy = final_d4.energy;
    let total_internal_without_aes = electronic_energy
        + repulsion_energy
        + isotropic_scc_energy
        + third_order_energy
        + d4_energy;
    let total_internal = total_internal_without_aes + final_aes.energy;
    let total_free_without_aes = total_internal_without_aes + entropy_term;
    let total_free = total_internal + entropy_term;
    let total_energy_without_aes = total_free_without_aes;
    let total_energy = total_free;
    let dc = match (dc_partition, final_dc_solutions) {
        (Some(partition), Some(subsystems)) => Some(crate::dc::DcResultData {
            partition,
            subsystems,
            fermi_level,
            buffer_radius: options.dc_buffer_radius,
        }),
        _ => None,
    };
    Ok(ElectronicResult {
        basis,
        integrals,
        h0,
        fock,
        density,
        energy_weighted_density,
        orbital_energies: orbital_energies.clone(),
        occupations,
        alpha_occupations,
        beta_occupations,
        alpha_orbital_energies: orbital_energies.clone(),
        beta_orbital_energies: orbital_energies,
        scc_residual_history: residual_history,
        spin_shell_magnetizations: vec![0.0; analysis.shell_charges.len()],
        spin_polarization_energy: 0.0,
        spin_density: None,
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
        fermi_level,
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
        unpaired_electrons: final_unpaired_electrons,
        spin_multiplicity: final_spin_multiplicity,
        iterations,
        converged,
        lc: None,
        used_dc: dc.is_some(),
        dc,
    })
}
