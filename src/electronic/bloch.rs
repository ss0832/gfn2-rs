// SPDX-License-Identifier: GPL-3.0-or-later
//! Bloch (k-point) SCC machinery: complex AO blocks, the k-resolved
//! self-consistency driver, band compaction and realification, k-point
//! Mulliken/multipole analysis, and the Pulay gradient/stress and
//! band-reconstruction helpers the response solvers consume.

use crate::aes::{ewald_aes_potentials, AesPotentials};
use crate::basis::{BasisOptions, BasisSet, EV_TO_HARTREE};
use crate::coordination::CoordinationOptions;
use crate::dispersion::{default_d4_options_from_system, D4ScfContext, D4SelfConsistent};
use crate::error::{Gfn2Error, Result};
use crate::integrals::{contracted_pair_with_derivatives, IntegralOptions};
use crate::kpoints::{KPoint, KPointGrid};
use crate::lattice::ImageOffset;
use crate::linalg::{column_weighted_gram, lowdin_solve_generalized, matrix_vector_product, Matrix};
use crate::math::Vec3;
use crate::model::{ChargedCellTreatment, Gfn2PbcModel};
use crate::multipole::{AtomicMultipole, Quadrupole};
use crate::occupations::{spin_resolved_weighted_occupations, weighted_spin_channel_occupations};
use crate::params::Gfn2Parameters;
use crate::spin::spin_polarization_state;
use crate::system::PeriodicSystem;
use std::f64::consts::PI;
use std::thread;

use super::scc_common::{
    adaptive_scf_mixing, ao_hdiag_values_with_cn, apply_scc_state_trusted, apply_scc_trust_region,
    array_to_tuple, build_fock, build_h0_gamma_with_cn_from_image_pairs, build_shell_scc_kernel,
    h0_scaling, initial_atomic_charges_for, initial_f64_or_zeros, initial_multipoles_or_default,
    integral_matrices_from_image_pairs, kpoint_aes_fock_pair_from_moments,
    kpoint_pulay_worker_count, max_multipole_delta, mix_multipoles, newton_scc_rescue,
    normalized_level_shift, pack_scc_diis_weights, pack_scc_state,
    precompute_ao_image_integral_pairs, shell_resolved_scc_energy,
    shell_resolved_scc_potential_from_kernel_or_direct, shell_resolved_scc_potentials,
    slater_exponent_scale, third_order_energy, third_order_shell_potentials, try_broyden_scc_update,
    try_diis_scc_update, update_active_level_shift, vector_difference, AoImageIntegralPair,
    SccBroydenHistory, SccDiisHistory, ShellSccKernel, SCC_ACCEPT_TOL, SCC_ENERGY_ACCEPT_TOL,
    SCC_NEWTON_MAX_ITERS, SCC_STALL_MIN_ITER, SCC_STALL_WINDOW, SCC_TRUST_RADIUS,
};
use super::spinpol::spin_shifted_complex_fock;
use super::{
    apply_d4_cutoff_options, effective_coordination_cutoff, matrix_add, resolve_eeqbc_d4_charges,
    ElectronicOptions, ElectronicResult, MullikenAnalysis, DIST_EPS,
};

#[derive(Clone, Debug)]
pub(crate) struct ComplexMatrixBlock {
    pub(crate) re: Matrix,
    pub(crate) im: Matrix,
}

impl ComplexMatrixBlock {
    fn zeros(n: usize) -> Self {
        Self {
            re: Matrix::zeros(n, n),
            im: Matrix::zeros(n, n),
        }
    }
    fn add_phase(&mut self, row: usize, col: usize, value: f64, cos_phase: f64, sin_phase: f64) {
        self.re[(row, col)] += value * cos_phase;
        self.im[(row, col)] += value * sin_phase;
    }
    // pub(crate) for the module split
    pub(crate) fn hermitize(&mut self) {
        let n = self.re.rows();
        for i in 0..n {
            self.im[(i, i)] = 0.0;
            for j in (i + 1)..n {
                let re = 0.5 * (self.re[(i, j)] + self.re[(j, i)]);
                let im = 0.5 * (self.im[(i, j)] - self.im[(j, i)]);
                self.re[(i, j)] = re;
                self.re[(j, i)] = re;
                self.im[(i, j)] = im;
                self.im[(j, i)] = -im;
            }
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct KScfMatrices {
    pub(crate) overlap: ComplexMatrixBlock,
    pub(crate) h0: ComplexMatrixBlock,
    pub(crate) fock: ComplexMatrixBlock,
    pub(crate) dipole_x: ComplexMatrixBlock,
    pub(crate) dipole_y: ComplexMatrixBlock,
    pub(crate) dipole_z: ComplexMatrixBlock,
    quad_xx: ComplexMatrixBlock,
    quad_xy: ComplexMatrixBlock,
    quad_yy: ComplexMatrixBlock,
    quad_xz: ComplexMatrixBlock,
    quad_yz: ComplexMatrixBlock,
    quad_zz: ComplexMatrixBlock,
}

impl KScfMatrices {
    fn zeros(n: usize) -> Self {
        Self {
            overlap: ComplexMatrixBlock::zeros(n),
            h0: ComplexMatrixBlock::zeros(n),
            fock: ComplexMatrixBlock::zeros(n),
            dipole_x: ComplexMatrixBlock::zeros(n),
            dipole_y: ComplexMatrixBlock::zeros(n),
            dipole_z: ComplexMatrixBlock::zeros(n),
            quad_xx: ComplexMatrixBlock::zeros(n),
            quad_xy: ComplexMatrixBlock::zeros(n),
            quad_yy: ComplexMatrixBlock::zeros(n),
            quad_xz: ComplexMatrixBlock::zeros(n),
            quad_yz: ComplexMatrixBlock::zeros(n),
            quad_zz: ComplexMatrixBlock::zeros(n),
        }
    }
    fn hermitize(&mut self) {
        self.overlap.hermitize();
        self.h0.hermitize();
        self.fock.hermitize();
        // Do not hermitize ket-origin moment matrices. The GFN2 multipole
        // definitions use D_{mu,nu}=<mu|r-R_nu|nu> and Q_{mu,nu}=<mu|...R_nu...|nu>,
        // so the column/ket convention is chemically meaningful for Mulliken
        // accumulated atomic moments. Hermitizing these blocks would mix the
        // bra- and ket-centered origins and biases the k-resolved multipoles.
    }
}

#[derive(Clone, Debug)]
pub(crate) struct KScfBand {
    pub(crate) energy: f64,
    pub(crate) coeff_re: Vec<f64>,
    pub(crate) coeff_im: Vec<f64>,
    pub(crate) occupation: f64,
    pub(crate) alpha_occupation: f64,
    pub(crate) beta_occupation: f64,
}

#[derive(Clone, Debug)]
pub(crate) struct KScfPoint {
    pub(crate) kpoint: KPoint,
    pub(crate) matrices: KScfMatrices,
    pub(crate) bands: Vec<KScfBand>,
}

/// ADIIS -> CDIIS switch threshold for the Bloch path (commutator inf-norm on
/// the realified per-k blocks; same value as the Gamma path).
const KPOINT_FOCK_ACCEL_ADIIS_SWITCH: f64 = 1.0e-2;

/// Ordered parallel map over per-k work items (results come back in input
/// order so the global band ordering, and hence the occupations, stays
/// deterministic).
fn run_kpoint_parallel<I, O, F>(items: Vec<I>, workers: usize, op: F) -> Result<Vec<O>>
where
    I: Send,
    O: Send,
    // Send as well as Sync: rayon MOVES the operation into the parallel
    // iterator, where the scoped-thread version only shared it by reference.
    F: Fn(I) -> Result<O> + Sync + Send,
{
    let n = items.len();
    if workers <= 1 || n < 2 {
        return items.into_iter().map(op).collect();
    }
    // rayon's persistent pool rather than `std::thread::scope`. This runs per
    // SCC iteration on the k-point path, and spawning a fresh set of OS
    // threads that often serializes concurrent callers on the OS's
    // process-wide thread-creation locks. `into_par_iter` also preserves
    // input order by itself, so the index tags and the sort the scoped
    // version needed are gone; rayon splits the work from its own pool, which
    // is why `workers` now only decides serial-vs-parallel.
    use rayon::prelude::*;
    items.into_par_iter().map(op).collect()
}

/// Fock-space ADIIS -> CDIIS state for the Bloch k-point SCC: one realified
/// block per k-point (weighted by the k-weight) plus the previous iteration's
/// per-k realified densities the errors are evaluated against.
pub(crate) struct KpointFockAccelState {
    pub(crate) history: crate::scc_accel::FockAccelHistory,
    pub(crate) prev_densities: Option<Vec<Matrix>>,
}

impl KpointFockAccelState {
    pub(crate) fn new(capacity: usize) -> Self {
        Self {
            history: crate::scc_accel::FockAccelHistory::new(capacity),
            prev_densities: None,
        }
    }

    pub(crate) fn clear(&mut self) {
        self.history.clear();
        self.prev_densities = None;
    }
}

/// Realified density `[[P_re, -P_im], [P_im, P_re]]` of one k-point built from
/// its occupied compact bands (`P_re = sum_n f_n (re re^T + im im^T)`,
/// `P_im = sum_n f_n (im re^T - re im^T)`).
fn realified_density_from_point(nbasis: usize, point: &KScfPoint) -> Matrix {
    let n2 = 2 * nbasis;
    let mut out = Matrix::zeros(n2, n2);
    for band in &point.bands {
        let f = band.occupation;
        if f <= 1.0e-14 {
            continue;
        }
        let re = &band.coeff_re;
        let im = &band.coeff_im;
        for i in 0..nbasis {
            for j in 0..nbasis {
                let p_re = f * (re[i] * re[j] + im[i] * im[j]);
                let p_im = f * (im[i] * re[j] - re[i] * im[j]);
                out[(i, j)] += p_re;
                out[(i + nbasis, j + nbasis)] += p_re;
                out[(i, j + nbasis)] -= p_im;
                out[(i + nbasis, j)] += p_im;
            }
        }
    }
    out
}

#[derive(Clone, Debug)]
struct KScfEvaluation {
    density: Matrix,
    analysis: MullikenAnalysis,
    multipoles: Vec<AtomicMultipole>,
    /// Per-k-point bands/matrices for this evaluation; reused as the previous
    /// iteration's orbitals when applying the complex level shift.
    points: Vec<KScfPoint>,
    electronic_energy: f64,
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
}

/// Build the k-point list shared by every k-point SCF/gradient/response path.
///
/// All k-point consumers must call this (never `KPointGrid::monkhorst_pack`
/// directly) so the SCF and its derivative helpers always agree on the list.
/// With `kpoint_time_reversal` the Monkhorst-Pack mesh is folded onto its
/// time-reversal-irreducible half (k merged with -k, weights accumulated);
/// this is exact for the real-valued SCC ground state and its derivatives and
/// is validated against the full mesh by tests.
pub(crate) fn scf_kpoint_list(
    mesh: [usize; 3],
    options: &ElectronicOptions,
) -> Result<Vec<crate::kpoints::KPoint>> {
    if options.kpoint_time_reversal {
        crate::kpoints::monkhorst_pack_with_time_reversal(mesh, options.kpoint_shifted)
    } else {
        KPointGrid::monkhorst_pack(mesh, options.kpoint_shifted)
    }
}

// pub(crate) for the module split
pub(crate) fn run_electronic_core_kpoints(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    options: ElectronicOptions,
) -> Result<ElectronicResult> {
    let params = &model.params;
    let mesh = options.kpoint_grid.ok_or_else(|| {
        Gfn2Error::InvalidInput("k-point electronic path requested without a mesh".to_string())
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
    // The DC partition depends only on the reference-cell geometry and basis
    // (it is k-independent), so it is built once and shared by every SCC
    // iteration, the Newton rescue and the final evaluation. The Gamma-folding
    // guard applies unchanged: the k-phased subsystem blocks fold lattice
    // images exactly like the Gamma blocks, so buffer-image ambiguity is the
    // same geometric condition.
    let dc_partition = if options.dc_enabled {
        let _profile = crate::profile::scope("electronic.kpoint.dc_build_partition");
        Some(crate::dc::build_partition(
            system,
            &basis,
            &options.dc_scheme,
            options.dc_buffer_radius,
        )?)
    } else {
        None
    };
    let nat = system.atoms.len();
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

    let mut charges = initial_atomic_charges_for(system, &options);
    let mut shell_charges =
        initial_f64_or_zeros(&options.initial_shell_charges, basis.shells.len());
    let mut multipoles = initial_multipoles_or_default(&options.initial_multipoles, nat);
    let mut converged = false;
    let mut iterations = 0usize;
    let mut current_mixing = options.mixing;
    let mut previous_residual: Option<f64> = None;
    // See the same variable in `gamma.rs`: one f64 per iteration, kept so an
    // unconverged k-point run can be told apart from a slow one.
    let mut residual_history: Vec<f64> = Vec::new();
    // Which atom each shell belongs to. The Kerker step needs it to keep the
    // atomic charges equal to the shell sums; built once because the basis
    // does not change between iterations.
    let shell_atom_index: Vec<usize> = basis.shells.iter().map(|s| s.atom_index).collect();
    let mut diis_history = SccDiisHistory::new(options.scf_diis_size);
    let mut broyden_history = SccBroydenHistory::new(options.scf_broyden_size);
    let mut best_residual = f64::INFINITY;
    let mut best_state: Option<(Vec<f64>, Vec<f64>, Vec<AtomicMultipole>)> = None;
    let mut active_level_shift = normalized_level_shift(options.level_shift);
    let mut prev_points: Option<Vec<KScfPoint>> = None;
    let mut consecutive_growth = 0usize;
    let mut iters_since_improved = 0usize;
    let mut prev_free_energy: Option<f64> = None;
    let mut best_energy_change = f64::INFINITY;
    // Fock-space ADIIS -> CDIIS accelerator state (see crate::scc_accel):
    // one realified block per k-point. Mirrors the Gamma path, including the
    // divergence guard that hands pathological cases back to the legacy
    // charge-space accelerators.
    let mut fock_accel_enabled =
        options.scf_accelerator == crate::scc_accel::SccAccelerator::FockAdiisCdiis;
    if fock_accel_enabled && dc_partition.is_some() {
        // The DC density is not a diagonalization of the extrapolated Fock
        // matrix, so the ADIIS energy model does not apply (same fallback as
        // the Gamma driver).
        eprintln!(
            "note: divide-and-conquer SCC does not support the Fock-space ADIIS/CDIIS \
             accelerator; falling back to charge-space acceleration."
        );
        fock_accel_enabled = false;
    }
    let mut kpoint_fock_accel = KpointFockAccelState::new(options.scf_diis_size.clamp(2, 8));
    let mut fock_accel_best_residual = f64::INFINITY;
    const FOCK_ACCEL_DIVERGENCE_FACTOR: f64 = 1.0e2;
    const FOCK_ACCEL_GUARD_START: usize = 8;

    // Prebuild the k-independent isotropic SCC Ewald kernel once so every SCF
    // iteration applies it as an O(n^2) matvec instead of recomputing the full direct
    // Ewald (the non-Gamma analogue of the Gamma fast path; also handles charged cells).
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

    // Geometry-only D4 state (covCN, neighbour enumerations, C6 reference
    // tables) is invariant across SCC iterations: hoist it out of the loop
    // instead of re-deriving it (and taking the global geometry-cache mutexes)
    // inside every iteration.
    let d4_scf_context = if options.enable_d4 {
        Some(d4_model.scf_context(system, &model.params)?)
    } else {
        None
    };

    for iter in 1..=options.max_scf.max(1) {
        iterations = iter;
        let eval = evaluate_kpoint_scf_state(
            system,
            model,
            &basis,
            &kpoints,
            &coordination,
            &charges,
            &shell_charges,
            &multipoles,
            &d4_model,
            d4_scf_context.as_ref(),
            &options,
            &image_integral_pairs,
            aes_cutoff,
            active_level_shift,
            prev_points.as_deref(),
            Some(&shell_scc_kernel),
            dc_partition.as_deref(),
            if fock_accel_enabled {
                Some(&mut kpoint_fock_accel)
            } else {
                None
            },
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
        let multipole_delta = max_multipole_delta(&eval.multipoles, &multipoles);
        let residual = charge_delta.max(shell_delta).max(multipole_delta);
        residual_history.push(residual);
        // xTB-style companion energy residual: change in the electronic free
        // energy between iterations.
        let free_energy = eval.electronic_energy + eval.entropy_term;
        let energy_change =
            prev_free_energy.map_or(f64::INFINITY, |pe: f64| (free_energy - pe).abs());
        prev_free_energy = Some(free_energy);
        if residual < best_residual {
            best_residual = residual;
            best_energy_change = energy_change;
            best_state = Some((
                eval.analysis.atomic_charges.clone(),
                eval.analysis.shell_charges.clone(),
                eval.multipoles.clone(),
            ));
            iters_since_improved = 0;
        } else {
            iters_since_improved += 1;
        }
        if residual < options.charge_tolerance {
            charges = eval.analysis.atomic_charges;
            shell_charges = eval.analysis.shell_charges;
            multipoles = eval.multipoles;
            converged = true;
            break;
        }
        // Stall detection: a sloshing fixed point whose best residual has plateaued
        // is handed to the Newton-Jacobian rescue below rather than burning the
        // rest of the iteration budget.
        if iters_since_improved >= SCC_STALL_WINDOW && iter >= SCC_STALL_MIN_ITER {
            break;
        }
        if fock_accel_enabled {
            fock_accel_best_residual = fock_accel_best_residual.min(residual);
            if iter >= FOCK_ACCEL_GUARD_START
                && residual
                    > FOCK_ACCEL_DIVERGENCE_FACTOR * fock_accel_best_residual.max(1.0e-14)
            {
                // Divergence guard: hand the remaining iterations to the
                // legacy charge-space accelerators from the current state.
                fock_accel_enabled = false;
                kpoint_fock_accel.clear();
                diis_history.clear();
                broyden_history.clear();
            } else {
                // The Fock-space extrapolation replaces the charge-space
                // update: accept the raw Mulliken results undamped.
                charges = eval.analysis.atomic_charges.clone();
                shell_charges = eval.analysis.shell_charges.clone();
                multipoles = eval.multipoles.clone();
                prev_points = Some(eval.points);
                previous_residual = Some(residual);
                continue;
            }
        }
        // Auto-engage the level shift only at zero electronic temperature: with
        // Fermi smearing the fractional occupations already damp charge sloshing,
        // and an extra virtual shift can stall the finite-temperature SCC.
        if options.electronic_temperature <= 0.0 {
            active_level_shift = update_active_level_shift(
                active_level_shift,
                options.level_shift_decay,
                previous_residual,
                residual,
            );
        }
        if let Some(prev) = previous_residual {
            // Count only *significant* growth (>10%) so small oscillations near a
            // smeared fixed point do not repeatedly wipe the DIIS history.
            if residual > 1.10 * prev.max(1.0e-30) {
                consecutive_growth += 1;
            } else {
                consecutive_growth = 0;
            }
            // Emergency history flush: sustained significant growth means the
            // DIIS/Broyden extrapolation is diverging; wipe the history and fall
            // back to clean damped mixing.
            if residual > options.scf_diis_restart_factor.max(1.1) * prev.max(1.0e-30)
                || consecutive_growth >= 2
            {
                diis_history.clear();
                broyden_history.clear();
                consecutive_growth = 0;
            }
        }
        current_mixing = adaptive_scf_mixing(&options, current_mixing, previous_residual, residual);
        let current_state = pack_scc_state(&charges, &shell_charges, None, &multipoles);
        // Kerker-style preconditioning goes here, on the TARGET the mixer aims
        // at, so that DIIS and Broyden extrapolate the preconditioned map.
        // The convergence test above used the raw residual and is unaffected:
        // what is being filtered is the step, not the measure of how far away
        // the fixed point is.
        let (target_charges, target_shells) = if options.kerker_beta > 0.0 {
            crate::electronic::scc_strategy::kerker_preconditioned_target(
                &shell_scc_kernel.matrix,
                options.kerker_beta,
                &shell_atom_index,
                &charges,
                &shell_charges,
                &eval.analysis.shell_charges,
            )
            .unwrap_or_else(|_| {
                (
                    eval.analysis.atomic_charges.clone(),
                    eval.analysis.shell_charges.clone(),
                )
            })
        } else {
            (
                eval.analysis.atomic_charges.clone(),
                eval.analysis.shell_charges.clone(),
            )
        };
        let target_state =
            pack_scc_state(&target_charges, &target_shells, None, &eval.multipoles);
        let metric_weights = pack_scc_diis_weights(&charges, &shell_charges, None, &multipoles);
        // Trust-region snapshot (opt-in via GFN2_DIAG_SCC_TRUST_REGION; OFF by
        // default).  Capping the step starves the tight-tolerance endgame within
        // the iteration budget, so it is left to Jacobian preconditioning instead.
        let trust_snapshot = if std::env::var("GFN2_DIAG_SCC_TRUST_REGION").is_ok() {
            Some((charges.clone(), shell_charges.clone(), multipoles.clone()))
        } else {
            None
        };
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
            // The same preconditioned target the extrapolators were offered.
            for i in 0..nat {
                charges[i] =
                    current_mixing * target_charges[i] + (1.0 - current_mixing) * charges[i];
            }
            for i in 0..shell_charges.len() {
                shell_charges[i] =
                    current_mixing * target_shells[i] + (1.0 - current_mixing) * shell_charges[i];
            }
            mix_multipoles(&mut multipoles, &eval.multipoles, current_mixing);
        }
        // Trust-region (opt-in): while the residual is growing, scale the
        // accepted charge step back within the radius.
        if let Some((pc, ps, pm)) = trust_snapshot.as_ref() {
            if previous_residual.is_some_and(|p| residual > p) {
                apply_scc_trust_region(
                    &mut charges,
                    &mut shell_charges,
                    &mut multipoles,
                    pc,
                    ps,
                    pm,
                    SCC_TRUST_RADIUS,
                );
            }
        }
        prev_points = Some(eval.points);
        previous_residual = Some(residual);
    }

    // Finalize from the lowest-residual iterate when the loop hit its cap.
    // Convergence is accepted at the practical tolerance (>= SCC_ACCEPT_TOL): a
    // sub-1e-6 charge residual already gives a production-accurate density, so
    // references that plateau there (e.g. CO2) are accepted rather than flagged.
    if !converged {
        if let Some((best_charges, best_shells, best_multipoles)) = best_state {
            charges = best_charges;
            shell_charges = best_shells;
            multipoles = best_multipoles;
        }
        let accept_tol = options.charge_tolerance.max(SCC_ACCEPT_TOL);
        if best_residual < accept_tol && best_energy_change < SCC_ENERGY_ACCEPT_TOL {
            // The best iterate meets the practical dual (charge + energy) tolerance.
            converged = true;
        } else {
            // Newton-Jacobian rescue from the best fixed-point iterate: builds the
            // numerical Jacobian of the k-point SCC charge map and Newton-steps to
            // convergence, breaking the charge sloshing that defeats plain
            // fixed-point acceleration for hard, small-gap references.
            // The finite-difference perturbations transiently break charge
            // neutrality.  Only the `Reject` treatment forbids that, and `Reject`
            // is used solely for neutral references -- where the neutral fixed
            // point is unchanged because the neutralizing background vanishes
            // there (the Mulliken charge map always returns charges summing to the
            // system charge).  An already-charged reference keeps its own
            // treatment (background / vacuum-sphere), which defines its fixed
            // point, so it must not be overridden.
            let mut newton_model = model.clone();
            if matches!(
                newton_model.pbc_electrostatics.charged_cell,
                ChargedCellTreatment::Reject
            ) {
                newton_model.pbc_electrostatics.charged_cell =
                    ChargedCellTreatment::UniformNeutralizingBackground;
            }
            let newton_converged = newton_scc_rescue(
                &mut charges,
                &mut shell_charges,
                &mut multipoles,
                accept_tol,
                SCC_NEWTON_MAX_ITERS,
                |c, s, m| {
                    let e = evaluate_kpoint_scf_state(
                        system,
                        &newton_model,
                        &basis,
                        &kpoints,
                        &coordination,
                        c,
                        s,
                        m,
                        &d4_model,
                        // `newton_model` only relaxes the charged-cell
                        // treatment; the D4 inputs are unchanged, so the
                        // hoisted context stays valid.
                        d4_scf_context.as_ref(),
                        &options,
                        &image_integral_pairs,
                        aes_cutoff,
                        0.0,
                        None,
                        None,
                        dc_partition.as_deref(),
                        None,
                    )?;
                    Ok((
                        e.analysis.atomic_charges,
                        e.analysis.shell_charges,
                        e.multipoles,
                    ))
                },
            )?;
            if newton_converged {
                converged = true;
            } else {
                eprintln!(
                    "warning: k-point SCC did not reach the acceptance tolerance {:.1e} in {} \
                     iteration(s) (best residual {:.3e}); the Newton-Jacobian rescue did not \
                     converge either; using the lowest-residual iterate. For hard references try \
                     a larger --max-scf, a smaller --mix, or electronic temperature (--etemp).",
                    accept_tol, iterations, best_residual
                );
            }
        }
    }

    let final_eval = evaluate_kpoint_scf_state(
        system,
        model,
        &basis,
        &kpoints,
        &coordination,
        &charges,
        &shell_charges,
        &multipoles,
        &d4_model,
        d4_scf_context.as_ref(),
        &options,
        &image_integral_pairs,
        aes_cutoff,
        0.0,
        None,
        None,
        dc_partition.as_deref(),
        None,
    )?;
    let final_d4 = if let Some(ctx) = d4_scf_context.as_ref() {
        d4_model.energy_and_potential_with_context(
            system,
            &final_eval.analysis.atomic_charges,
            ctx,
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
    let fock = build_fock(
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
    let total_internal_without_aes = final_eval.electronic_energy
        + repulsion_energy
        + isotropic_scc_energy
        + third_order_energy
        + final_d4.energy;
    let total_internal = total_internal_without_aes + final_aes.energy;
    let total_free_without_aes = total_internal_without_aes + final_eval.entropy_term;
    let total_free = total_internal + final_eval.entropy_term;
    let total_energy_without_aes = total_free_without_aes;
    let total_energy = total_free;
    let nbasis_final = basis.len();
    let final_orbital_energies = final_eval.orbital_energies.clone();
    // The k-point DC gradient rebuilds the per-k DC solutions from the
    // converged potentials on demand (mirroring the standard k-point band
    // reconstruction), so only the partition itself is carried on the result.
    let dc = dc_partition.map(|partition| crate::dc::DcResultData {
        partition,
        subsystems: Vec::new(),
        fermi_level: final_eval.fermi_level,
        buffer_radius: options.dc_buffer_radius,
    });
    Ok(ElectronicResult {
        basis,
        integrals,
        h0,
        fock,
        density: final_eval.density,
        energy_weighted_density: Matrix::zeros(nbasis_final, nbasis_final),
        orbital_energies: final_orbital_energies.clone(),
        occupations: final_eval.occupations,
        alpha_occupations: final_eval.alpha_occupations,
        beta_occupations: final_eval.beta_occupations,
        alpha_orbital_energies: final_orbital_energies.clone(),
        beta_orbital_energies: final_orbital_energies,
        scc_residual_history: residual_history,
        spin_shell_magnetizations: vec![0.0; final_eval.analysis.shell_charges.len()],
        spin_polarization_energy: 0.0,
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
        fermi_level: final_eval.fermi_level,
        fermi_level_alpha: final_eval.fermi_level_alpha,
        fermi_level_beta: final_eval.fermi_level_beta,
        coordination_numbers: coordination,
        total_internal_without_aes,
        total_internal,
        total_free_without_aes,
        total_free,
        total_energy_without_aes,
        total_energy,
        nelec,
        n_alpha: final_eval.n_alpha,
        n_beta: final_eval.n_beta,
        unpaired_electrons: final_eval.unpaired_electrons,
        spin_multiplicity: final_eval.spin_multiplicity,
        iterations,
        converged,
        lc: None,
        used_dc: dc.is_some(),
        dc,
    })
}

// pub(crate) for the module split
pub(crate) fn kpoint_shell_populations(basis: &BasisSet, points: &[KScfPoint]) -> Result<Vec<f64>> {
    let n = basis.len();
    let mut shell_pop = vec![0.0; basis.shells.len()];
    for point in points {
        for band in &point.bands {
            let wocc = point.kpoint.weight * band.occupation;
            if wocc.abs() <= 1.0e-14 {
                continue;
            }
            let overlap_diag = complex_hermitian_diagonal_expectation(
                &point.matrices.overlap,
                &band.coeff_re,
                &band.coeff_im,
            )?;
            for nu in 0..n {
                let pop = wocc * overlap_diag[nu];
                shell_pop[basis.aos[nu].shell_index] += pop;
            }
        }
    }
    Ok(shell_pop)
}

// pub(crate) for the module split
pub(crate) fn validate_kpoint_mesh_for_system(system: &PeriodicSystem, mesh: [usize; 3]) -> Result<()> {
    let lattice = system
        .lattice
        .as_ref()
        .ok_or_else(|| Gfn2Error::InvalidInput("k-point SCF requires a lattice".to_string()))?;
    for axis in 0..3 {
        if !lattice.periodic[axis] && mesh[axis] != 1 {
            return Err(Gfn2Error::InvalidInput(format!(
                "k-point mesh along non-periodic axis {axis} must be 1, got {}",
                mesh[axis]
            )));
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn evaluate_kpoint_scf_state(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    basis: &BasisSet,
    kpoints: &[KPoint],
    coordination: &[f64],
    charges: &[f64],
    shell_charges: &[f64],
    multipoles: &[AtomicMultipole],
    d4_model: &D4SelfConsistent,
    d4_scf_context: Option<&D4ScfContext>,
    options: &ElectronicOptions,
    image_integral_pairs: &[AoImageIntegralPair],
    aes_cutoff: f64,
    level_shift: f64,
    prev_points: Option<&[KScfPoint]>,
    shell_scc_kernel: Option<&ShellSccKernel>,
    dc_partition: Option<&[crate::dc::DcSubsystem]>,
    mut fock_accel: Option<&mut KpointFockAccelState>,
) -> Result<KScfEvaluation> {
    let params = &model.params;
    let d4_shift = if let Some(ctx) = d4_scf_context {
        // Hoisted geometry-only D4 state from the caller's SCC loop.
        d4_model
            .energy_and_potential_with_context(system, charges, ctx)?
            .atomic_potential
    } else if options.enable_d4 {
        d4_model
            .energy_and_potential_with_cn(system, params, charges, coordination)?
            .atomic_potential
    } else {
        vec![0.0; system.atoms.len()]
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
    // The isotropic SCC shell potential is k-independent; reuse the prebuilt neutral
    // (and charged-capable) Ewald kernel so every SCF iteration is an O(n^2) matvec
    // instead of a full direct Ewald (the non-Gamma analogue of the Gamma fast path).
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
    // Build + diagonalize each k-point. The SCC/AES/D4/third-order potentials are
    // shared and already fixed for this iteration, so the per-k Fock build and
    // generalized eigensolve are independent and parallelizable. This is the
    // dominant non-Gamma cost (it runs every SCF iteration), and parallelizing it
    // does not raise peak memory: the `points` vector stores every k-point's
    // matrices in either path. Results are reassembled in k order so the global
    // band ordering (and hence occupations) stays deterministic.
    let n_kp = kpoints.len();
    let kpoint_workers = if n_kp < 2 {
        1
    } else {
        thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .min(32)
            .min(n_kp)
    };
    // Phase A: build per-k matrices and realify. The complex level shift is a
    // charge-sloshing damper for the legacy path; the Fock-space accelerator
    // replaces it, so it is bypassed while `fock_accel` is active.
    let apply_shift = level_shift > 0.0 && fock_accel.is_none();
    let build_kpoint = |kp_idx: usize, kp: KPoint| -> Result<(KPoint, KScfMatrices, Matrix, Matrix)> {
        let mut matrices = build_kpoint_scf_matrices_from_pairs(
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
        // Damp charge sloshing by shifting the previous iteration's virtual
        // bands up before diagonalizing (no-op at convergence / when shift == 0).
        if apply_shift {
            if let Some(prev_point) = prev_points.and_then(|pts| pts.get(kp_idx)) {
                apply_complex_mo_level_shift(
                    &mut matrices.fock,
                    &matrices.overlap,
                    &prev_point.bands,
                    level_shift,
                )?;
            }
        }
        let h_real = realify_complex_hermitian(&matrices.fock)?;
        let s_real = realify_complex_hermitian(&matrices.overlap)?;
        Ok((kp, matrices, h_real, s_real))
    };
    let mut built: Vec<(KPoint, KScfMatrices, Matrix, Matrix)> = run_kpoint_parallel(
        (0..n_kp).map(|i| (i, kpoints[i])).collect(),
        kpoint_workers,
        |(kp_idx, kp)| build_kpoint(kp_idx, kp),
    )?;
    // Divide-and-conquer branch: replace the per-k eigen-solve + density build
    // with the per-k DC step ([`crate::dc::dc_kpoint_density_step`]): every
    // subsystem block is diagonalized on the complex F(k)/S(k) built above and
    // one global Fermi level couples all k-points and subsystems. The Mulliken
    // analysis, CAMM multipoles, band energy and home-cell density are then
    // plain functionals of the complex P_DC(k), so every other SCC ingredient
    // (SCC/AES/D4 potentials, Ewald, entropy accounting) stays exact and
    // full-system. The level shift and the Fock-space accelerator do not apply
    // to the DC step (the driver disables the accelerator; `points` is empty,
    // so the level shift never finds previous bands).
    if let Some(partition) = dc_partition {
        let _profile = crate::profile::scope("electronic.kpoint.dc_density_step");
        let nelec = basis.total_reference_electrons - options.charge;
        let blocks: Vec<crate::dc::DcKpointBlockInput> = built
            .iter()
            .map(|(kp, matrices, _h, _s)| crate::dc::DcKpointBlockInput {
                kpoint: *kp,
                fock: &matrices.fock,
                overlap: &matrices.overlap,
            })
            .collect();
        let step = crate::dc::dc_kpoint_density_step(
            partition,
            &blocks,
            nelec,
            options.electronic_temperature,
            options.eigen_tolerance,
            false,
        )?;
        let (analysis, multipoles) = kpoint_dc_mulliken_and_multipoles(
            system,
            basis,
            &built,
            &step.densities,
            image_integral_pairs,
        )?;
        let electronic_energy = kpoint_dc_one_electron_energy(&built, &step.densities)?;
        let density = kpoint_dc_home_density(basis.len(), &step.densities)?;
        let alpha_occupations: Vec<f64> =
            step.pooled_occupations.iter().map(|&f| 0.5 * f).collect();
        return Ok(KScfEvaluation {
            density,
            analysis,
            multipoles,
            points: Vec::new(),
            electronic_energy,
            orbital_energies: step.pooled_eigenvalues,
            occupations: step.pooled_occupations,
            beta_occupations: alpha_occupations.clone(),
            alpha_occupations,
            n_alpha: 0.5 * nelec,
            n_beta: 0.5 * nelec,
            fermi_level: step.fermi_level,
            fermi_level_alpha: step.fermi_level,
            fermi_level_beta: step.fermi_level,
            entropy_term: step.entropy_term,
            unpaired_electrons: 0,
            spin_multiplicity: 1,
        });
    }
    // Phase B (serial): Fock-space ADIIS -> CDIIS extrapolation with shared
    // coefficients across the k blocks (weighted by the k-weights).
    if let Some(accel) = fock_accel.as_deref_mut() {
        if let Some(prev_densities) = accel.prev_densities.as_ref() {
            if prev_densities.len() == n_kp {
                let mut errors = Vec::with_capacity(n_kp);
                let mut focks = Vec::with_capacity(n_kp);
                let mut weights = Vec::with_capacity(n_kp);
                for (k, (kp, _matrices, h_real, s_real)) in built.iter().enumerate() {
                    errors.push(crate::scc_accel::ao_commutator(
                        h_real,
                        &prev_densities[k],
                        s_real,
                    )?);
                    focks.push(h_real.clone());
                    weights.push(kp.weight);
                }
                accel.history.push(crate::scc_accel::FockAccelEntry {
                    focks,
                    densities: prev_densities.clone(),
                    errors,
                    weights,
                });
                if let (Some(extrapolated), _kind) = crate::scc_accel::extrapolated_focks(
                    &accel.history,
                    KPOINT_FOCK_ACCEL_ADIIS_SWITCH,
                )? {
                    for (slot, fock) in built.iter_mut().zip(extrapolated) {
                        slot.2 = fock;
                    }
                }
            }
        }
    }
    // Phase C: solve each (possibly extrapolated) k block.
    let mut points: Vec<KScfPoint> = run_kpoint_parallel(
        built,
        kpoint_workers,
        |(kp, matrices, h_real, s_real)| -> Result<KScfPoint> {
            let eig = lowdin_solve_generalized(&h_real, &s_real, options.eigen_tolerance)?;
            let bands = compact_kpoint_bands(&eig.values, &eig.vectors, &s_real, basis.len())?;
            Ok(KScfPoint {
                kpoint: kp,
                matrices,
                bands,
            })
        },
    )?;
    let mut eigenvalues = Vec::new();
    let mut weights = Vec::new();
    for point in &points {
        for band in &point.bands {
            eigenvalues.push(band.energy);
            weights.push(point.kpoint.weight);
        }
    }
    let occ = spin_resolved_weighted_occupations(
        &eigenvalues,
        &weights,
        basis.total_reference_electrons - options.charge,
        options.unpaired_electrons,
        options.multiplicity,
        options.electronic_temperature,
    )?;
    let mut level = 0usize;
    for point in &mut points {
        for band in &mut point.bands {
            band.occupation = occ.occupations[level];
            band.alpha_occupation = occ.alpha_occupations[level];
            band.beta_occupation = occ.beta_occupations[level];
            level += 1;
        }
    }
    // Stash this iteration's per-k realified densities for the next Fock-space
    // acceleration step (errors are evaluated against the density each Fock
    // was built from).
    if let Some(accel) = fock_accel.as_deref_mut() {
        accel.prev_densities = Some(
            points
                .iter()
                .map(|point| realified_density_from_point(basis.len(), point))
                .collect(),
        );
    }
    let density = kpoint_home_density(basis.len(), &points)?;
    let (analysis, multipoles) =
        kpoint_mulliken_and_multipoles(system, basis, &points, image_integral_pairs)?;
    let electronic_energy = kpoint_one_electron_energy(&points)?;
    Ok(KScfEvaluation {
        density,
        analysis,
        multipoles,
        points,
        electronic_energy,
        orbital_energies: eigenvalues,
        occupations: occ.occupations,
        alpha_occupations: occ.alpha_occupations,
        beta_occupations: occ.beta_occupations,
        n_alpha: occ.n_alpha,
        n_beta: occ.n_beta,
        fermi_level: 0.5 * (occ.fermi_level_alpha + occ.fermi_level_beta),
        fermi_level_alpha: occ.fermi_level_alpha,
        fermi_level_beta: occ.fermi_level_beta,
        entropy_term: occ.entropy_term,
        unpaired_electrons: occ.unpaired_electrons,
        spin_multiplicity: occ.spin_multiplicity,
    })
}

// pub(crate) for the module split
pub(crate) fn build_kpoint_scf_matrices_from_pairs(
    system: &PeriodicSystem,
    basis: &BasisSet,
    kpoint: KPoint,
    image_integral_pairs: &[AoImageIntegralPair],
    coordination: Option<&[f64]>,
    scc_shell_potential: &[f64],
    extra_atom_potential: Option<&[f64]>,
    aes_potential: Option<&AesPotentials>,
    third_order_potential: &[f64],
) -> Result<KScfMatrices> {
    let lattice = system
        .lattice
        .as_ref()
        .ok_or_else(|| Gfn2Error::InvalidInput("k-point matrices require a lattice".to_string()))?;
    for axis in 0..3 {
        if !lattice.periodic[axis] && kpoint.fractional[axis].abs() > 1.0e-12 {
            return Err(Gfn2Error::InvalidInput(format!(
                "non-periodic axis {axis} requires Gamma k component, got {}",
                kpoint.fractional[axis]
            )));
        }
    }
    let n = basis.len();
    let mut out = KScfMatrices::zeros(n);
    let hdiag = ao_hdiag_values_with_cn(basis, coordination)?;
    for p in image_integral_pairs {
        let mu = p.mu;
        let nu = p.nu;
        let a = p.bra_atom;
        let b = p.ket_atom;
        let smu = p.bra_shell;
        let snu = p.ket_shell;
        let m = p.moments;
        let overlap = m[0];
        let phase = kpoint_phase(kpoint, p.offset);
        let cp = phase.cos();
        let sp = phase.sin();
        let h0_pair = p.h0_pair(&hdiag);
        let extra_mu = extra_atom_potential.map(|v| v[a]).unwrap_or(0.0);
        let extra_nu = extra_atom_potential.map(|v| v[b]).unwrap_or(0.0);
        let vmu = scc_shell_potential[smu] + extra_mu + third_order_potential[smu];
        let vnu = scc_shell_potential[snu] + extra_nu + third_order_potential[snu];
        let mut fpair = h0_pair - 0.5 * (vmu + vnu) * overlap;
        if let Some(aes) = aes_potential {
            fpair -= kpoint_aes_fock_pair_from_moments(
                aes,
                array_to_tuple(p.moments),
                array_to_tuple(p.reverse_moments),
                a,
                b,
            );
        }
        out.overlap.add_phase(mu, nu, overlap, cp, sp);
        out.h0.add_phase(mu, nu, h0_pair, cp, sp);
        out.fock.add_phase(mu, nu, fpair, cp, sp);
        out.dipole_x.add_phase(mu, nu, m[1], cp, sp);
        out.dipole_y.add_phase(mu, nu, m[2], cp, sp);
        out.dipole_z.add_phase(mu, nu, m[3], cp, sp);
        out.quad_xx.add_phase(mu, nu, m[4], cp, sp);
        out.quad_xy.add_phase(mu, nu, m[5], cp, sp);
        out.quad_yy.add_phase(mu, nu, m[6], cp, sp);
        out.quad_xz.add_phase(mu, nu, m[7], cp, sp);
        out.quad_yz.add_phase(mu, nu, m[8], cp, sp);
        out.quad_zz.add_phase(mu, nu, m[9], cp, sp);
    }
    out.hermitize();
    Ok(out)
}

// pub(crate) for the module split
pub(crate) fn compact_kpoint_bands(
    values: &[f64],
    vectors: &Matrix,
    metric: &Matrix,
    n: usize,
) -> Result<Vec<KScfBand>> {
    let dim = 2 * n;
    if vectors.rows() != dim || metric.rows() != dim || metric.cols() != dim {
        return Err(Gfn2Error::InvalidInput(
            "realified k-point eigenvector/metric dimension mismatch".to_string(),
        ));
    }
    if values.len() < dim || vectors.cols() < dim {
        return Err(Gfn2Error::InvalidInput(format!(
            "realified k-point spectrum has {} roots/{} columns but needs at least {}",
            values.len(),
            vectors.cols(),
            dim
        )));
    }

    // Realification of a complex Hermitian generalized eigenproblem produces a
    // two-dimensional real subspace for every physical complex eigenvector:
    // c = x + i y and Jc = -y + i x. Pairing adjacent sorted roots is unsafe
    // when physical degeneracies are present, because the sorted sequence can
    // interleave different bands.  Instead, find the unused vector with the
    // largest S-metric overlap with J times the seed vector.
    let mut used = vec![false; dim];
    let mut out = Vec::with_capacity(n);
    for seed in 0..dim {
        if used[seed] {
            continue;
        }
        let metric_j_seed = realified_j_metric_vector(vectors, metric, seed, n)?;
        let mut best: Option<(usize, f64)> = None;
        for cand in 0..dim {
            if cand == seed || used[cand] {
                continue;
            }
            let score = realified_partner_overlap_from_metric(vectors, cand, &metric_j_seed).abs();
            match best {
                Some((_, current)) if current >= score => {}
                _ => best = Some((cand, score)),
            }
        }
        let partner = match best {
            Some((idx, score)) if score > 1.0e-8 => idx,
            _ => nearest_unused_energy_partner(values, &used, seed, dim).ok_or_else(|| {
                Gfn2Error::InvalidInput("could not pair realified k-point eigenvector".to_string())
            })?,
        };
        let split = (values[partner] - values[seed]).abs();
        let scale = values[seed].abs().max(values[partner].abs()).max(1.0);
        if split > 1.0e-5 * scale {
            return Err(Gfn2Error::InvalidInput(format!(
                "realified k-point eigen-subspace is not paired: roots {seed} and {partner} have split {:.3e}; use a tighter eigensolver or a native complex generalized solver",
                split
            )));
        }
        used[seed] = true;
        used[partner] = true;
        let mut re = vec![0.0; n];
        let mut im = vec![0.0; n];
        for mu in 0..n {
            re[mu] = vectors[(mu, seed)];
            im[mu] = vectors[(mu + n, seed)];
        }
        canonicalize_kpoint_band_phase(&mut re, &mut im);
        out.push(KScfBand {
            energy: 0.5 * (values[seed] + values[partner]),
            coeff_re: re,
            coeff_im: im,
            occupation: 0.0,
            alpha_occupation: 0.0,
            beta_occupation: 0.0,
        });
        if out.len() == n {
            break;
        }
    }
    if out.len() != n {
        return Err(Gfn2Error::InvalidInput(format!(
            "realified k-point compaction produced {} physical bands, expected {n}",
            out.len()
        )));
    }
    out.sort_by(|a, b| {
        a.energy
            .partial_cmp(&b.energy)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    Ok(out)
}

// pub(crate) for the module split
pub(crate) fn canonicalize_kpoint_band_phase(re: &mut [f64], im: &mut [f64]) {
    let Some(pivot) = re
        .iter()
        .zip(im.iter())
        .enumerate()
        .max_by(|(_, (ar, ai)), (_, (br, bi))| {
            ((*ar) * (*ar) + (*ai) * (*ai))
                .partial_cmp(&((*br) * (*br) + (*bi) * (*bi)))
                .unwrap_or(std::cmp::Ordering::Equal)
        })
        .map(|(idx, _)| idx)
    else {
        return;
    };
    let norm = re[pivot].hypot(im[pivot]);
    if norm <= 1.0e-30 {
        return;
    }
    let c = re[pivot] / norm;
    let s = im[pivot] / norm;
    for (r, i) in re.iter_mut().zip(im.iter_mut()) {
        let old_r = *r;
        let old_i = *i;
        *r = old_r * c + old_i * s;
        *i = old_i * c - old_r * s;
    }
}

fn realified_j_metric_vector(
    vectors: &Matrix,
    metric: &Matrix,
    seed: usize,
    n: usize,
) -> Result<Vec<f64>> {
    let dim = 2 * n;
    let mut j_seed = vec![0.0; dim];
    for col in 0..dim {
        j_seed[col] = if col < n {
            -vectors[(col + n, seed)]
        } else {
            vectors[(col - n, seed)]
        };
    }
    matrix_vector_product(metric, &j_seed)
}

fn realified_partner_overlap_from_metric(
    vectors: &Matrix,
    cand: usize,
    metric_j_seed: &[f64],
) -> f64 {
    let mut dot = 0.0;
    for row in 0..metric_j_seed.len() {
        dot += vectors[(row, cand)] * metric_j_seed[row];
    }
    dot
}

fn nearest_unused_energy_partner(
    values: &[f64],
    used: &[bool],
    seed: usize,
    dim: usize,
) -> Option<usize> {
    let mut best: Option<(usize, f64)> = None;
    for cand in 0..dim {
        if cand == seed || used[cand] {
            continue;
        }
        let score = (values[cand] - values[seed]).abs();
        match best {
            Some((_, current)) if current <= score => {}
            _ => best = Some((cand, score)),
        }
    }
    best.map(|(idx, _)| idx)
}

// pub(crate) for the module split
pub(crate) fn realify_complex_hermitian(m: &ComplexMatrixBlock) -> Result<Matrix> {
    if m.re.rows() != m.re.cols() || m.im.rows() != m.im.cols() || m.re.rows() != m.im.rows() {
        return Err(Gfn2Error::InvalidInput(
            "complex matrix realification shape mismatch".to_string(),
        ));
    }
    let n = m.re.rows();
    let mut out = Matrix::zeros(2 * n, 2 * n);
    for i in 0..n {
        for j in 0..n {
            out[(i, j)] = m.re[(i, j)];
            out[(i, j + n)] = -m.im[(i, j)];
            out[(i + n, j)] = m.im[(i, j)];
            out[(i + n, j + n)] = m.re[(i, j)];
        }
    }
    Ok(out)
}

// pub(crate) for the module split
pub(crate) fn kpoint_home_density(n: usize, points: &[KScfPoint]) -> Result<Matrix> {
    let nband = points.iter().map(|point| point.bands.len()).sum::<usize>();
    let mut re = Matrix::zeros(n, nband);
    let mut im = Matrix::zeros(n, nband);
    let mut weights = Vec::with_capacity(nband);
    let mut col = 0usize;
    for point in points {
        for band in &point.bands {
            let wocc = point.kpoint.weight * band.occupation;
            if band.coeff_re.len() != n || band.coeff_im.len() != n {
                return Err(Gfn2Error::InvalidInput(
                    "k-point band coefficient length mismatch".to_string(),
                ));
            }
            for mu in 0..n {
                re[(mu, col)] = band.coeff_re[mu];
                im[(mu, col)] = band.coeff_im[mu];
            }
            weights.push(wocc);
            col += 1;
        }
    }
    let re_density = column_weighted_gram(&re, &weights)?;
    let im_density = column_weighted_gram(&im, &weights)?;
    matrix_add(&re_density, &im_density)
}

// pub(crate) for the module split
pub(crate) fn kpoint_mulliken_and_multipoles(
    system: &PeriodicSystem,
    basis: &BasisSet,
    points: &[KScfPoint],
    image_integral_pairs: &[AoImageIntegralPair],
) -> Result<(MullikenAnalysis, Vec<AtomicMultipole>)> {
    let n = basis.len();
    let nat = system.atoms.len();
    let nshell = basis.shells.len();
    let mut ao_populations = vec![0.0; n];
    let mut ao_charges = vec![0.0; n];
    let mut shell_charges = vec![0.0; nshell];
    let mut atomic_populations = vec![0.0; nat];
    let mut dip = vec![Vec3::zero(); nat];
    let mut quad = vec![Quadrupole::default(); nat];
    for point in points {
        for band in &point.bands {
            let wocc = point.kpoint.weight * band.occupation;
            if wocc.abs() <= 1.0e-14 {
                continue;
            }
            let overlap_diag = complex_hermitian_diagonal_expectation(
                &point.matrices.overlap,
                &band.coeff_re,
                &band.coeff_im,
            )?;
            for nu in 0..n {
                let pop = wocc * overlap_diag[nu];
                ao_populations[nu] += pop;
                atomic_populations[basis.aos[nu].atom_index] += pop;
            }
        }
    }
    // Cumulative atomic multipole moments (CAMM) for the dipole/quadrupole.
    // Mirror the Gamma image-pair convention exactly: ket-referenced moments
    // assigned to the ket atom. The earlier implementation contracted the
    // Hermitized (midpoint-referenced) dipole/quadrupole matrices via a
    // diagonal expectation that assigned the moment to the BRA atom; that
    // disagreed with the validated Gamma CAMM and produced an on-site AES
    // energy several times too large (and a Gamma/Bloch mismatch on the
    // k-independent on-site term). The k-resolved real-space density between
    // bra `mu` (home cell) and ket `nu` (image `offset`) is the inverse Bloch
    // transform `rho = sum_k w_k Re(P(k)_{mu,nu} e^{-i k.offset})`, with
    // `P(k)_{mu,nu} = sum_band wocc c_mu(k) conj(c_nu(k))`.
    for point in points {
        for pair in image_integral_pairs {
            let mu = pair.mu;
            let nu = pair.nu;
            let theta = kpoint_phase(point.kpoint, pair.offset);
            let (cos_t, sin_t) = (theta.cos(), theta.sin());
            let mut p_re = 0.0;
            let mut p_im = 0.0;
            for band in &point.bands {
                let wocc = point.kpoint.weight * band.occupation;
                if wocc.abs() <= 1.0e-14 {
                    continue;
                }
                p_re += wocc
                    * (band.coeff_re[mu] * band.coeff_re[nu]
                        + band.coeff_im[mu] * band.coeff_im[nu]);
                p_im += wocc
                    * (band.coeff_im[mu] * band.coeff_re[nu]
                        - band.coeff_re[mu] * band.coeff_im[nu]);
            }
            let rho = p_re * cos_t + p_im * sin_t;
            if rho == 0.0 {
                continue;
            }
            let m = pair.moments;
            let atom = pair.ket_atom;
            dip[atom].x -= rho * m[1];
            dip[atom].y -= rho * m[2];
            dip[atom].z -= rho * m[3];
            quad[atom].xx -= rho * m[4];
            quad[atom].xy -= rho * m[5];
            quad[atom].yy -= rho * m[6];
            quad[atom].xz -= rho * m[7];
            quad[atom].yz -= rho * m[8];
            quad[atom].zz -= rho * m[9];
        }
    }
    for nu in 0..n {
        ao_charges[nu] = basis.aos[nu].reference_occ - ao_populations[nu];
        shell_charges[basis.aos[nu].shell_index] += ao_charges[nu];
    }
    let atomic_charges = atomic_populations
        .iter()
        .enumerate()
        .map(|(i, &pop)| basis.reference_electrons[i] - pop)
        .collect::<Vec<_>>();
    let multipoles = (0..nat)
        .map(|a| AtomicMultipole::new(atomic_charges[a], dip[a], quad[a].gfn2_traceless()))
        .collect::<Vec<_>>();
    Ok((
        MullikenAnalysis {
            ao_populations,
            ao_charges,
            shell_charges,
            atomic_populations,
            atomic_charges,
        },
        multipoles,
    ))
}

// pub(crate) for the module split
pub(crate) fn kpoint_one_electron_energy(points: &[KScfPoint]) -> Result<f64> {
    let mut energy = 0.0;
    for point in points {
        for band in &point.bands {
            let wocc = point.kpoint.weight * band.occupation;
            if wocc.abs() <= 1.0e-14 {
                continue;
            }
            energy +=
                wocc * complex_expectation(&point.matrices.h0, &band.coeff_re, &band.coeff_im)?;
        }
    }
    Ok(energy)
}

/// Mulliken analysis + CAMM multipoles from explicit complex per-k densities
/// (the divide-and-conquer `P_DC(k)`). The population of AO `nu` is
/// `sum_k w_k Re[(S(k) P(k))_{nu,nu}]` and the CAMM moments use the identical
/// ket-referenced image-pair convention as [`kpoint_mulliken_and_multipoles`],
/// with the band contraction replaced by the explicit density matrices.
fn kpoint_dc_mulliken_and_multipoles(
    system: &PeriodicSystem,
    basis: &BasisSet,
    built: &[(KPoint, KScfMatrices, Matrix, Matrix)],
    densities: &[crate::dc::DcKpointDensity],
    image_integral_pairs: &[AoImageIntegralPair],
) -> Result<(MullikenAnalysis, Vec<AtomicMultipole>)> {
    if built.len() != densities.len() {
        return Err(Gfn2Error::InvalidInput(
            "k-point DC analysis: k-point/density count mismatch".to_string(),
        ));
    }
    let n = basis.len();
    let nat = system.atoms.len();
    let nshell = basis.shells.len();
    let mut ao_populations = vec![0.0; n];
    let mut ao_charges = vec![0.0; n];
    let mut shell_charges = vec![0.0; nshell];
    let mut atomic_populations = vec![0.0; nat];
    let mut dip = vec![Vec3::zero(); nat];
    let mut quad = vec![Quadrupole::default(); nat];
    for ((_kp, matrices, _h, _s), density) in built.iter().zip(densities.iter()) {
        let wk = density.kpoint.weight;
        let s_re = &matrices.overlap.re;
        let s_im = &matrices.overlap.im;
        for nu in 0..n {
            let mut pop = 0.0;
            for mu in 0..n {
                // Re[(S P)_{nu,nu}] = sum_mu S_re[nu,mu] P_re[mu,nu] - S_im[nu,mu] P_im[mu,nu]
                pop += s_re[(nu, mu)] * density.p_re[(mu, nu)]
                    - s_im[(nu, mu)] * density.p_im[(mu, nu)];
            }
            ao_populations[nu] += wk * pop;
            atomic_populations[basis.aos[nu].atom_index] += wk * pop;
        }
    }
    for pair in image_integral_pairs {
        let mu = pair.mu;
        let nu = pair.nu;
        let mut rho = 0.0;
        for density in densities {
            let theta = kpoint_phase(density.kpoint, pair.offset);
            rho += density.density_contraction(mu, nu, theta.cos(), theta.sin());
        }
        if rho == 0.0 {
            continue;
        }
        let m = pair.moments;
        let atom = pair.ket_atom;
        dip[atom].x -= rho * m[1];
        dip[atom].y -= rho * m[2];
        dip[atom].z -= rho * m[3];
        quad[atom].xx -= rho * m[4];
        quad[atom].xy -= rho * m[5];
        quad[atom].yy -= rho * m[6];
        quad[atom].xz -= rho * m[7];
        quad[atom].yz -= rho * m[8];
        quad[atom].zz -= rho * m[9];
    }
    for nu in 0..n {
        ao_charges[nu] = basis.aos[nu].reference_occ - ao_populations[nu];
        shell_charges[basis.aos[nu].shell_index] += ao_charges[nu];
    }
    let atomic_charges = atomic_populations
        .iter()
        .enumerate()
        .map(|(i, &pop)| basis.reference_electrons[i] - pop)
        .collect::<Vec<_>>();
    let multipoles = (0..nat)
        .map(|a| AtomicMultipole::new(atomic_charges[a], dip[a], quad[a].gfn2_traceless()))
        .collect::<Vec<_>>();
    Ok((
        MullikenAnalysis {
            ao_populations,
            ao_charges,
            shell_charges,
            atomic_populations,
            atomic_charges,
        },
        multipoles,
    ))
}

/// One-electron (band-structure) energy from explicit complex per-k densities:
/// `sum_k w_k Re Tr(H0(k) P(k))`, elementwise
/// `sum_{mu,nu} H0_re P_re + H0_im P_im` for Hermitian blocks.
fn kpoint_dc_one_electron_energy(
    built: &[(KPoint, KScfMatrices, Matrix, Matrix)],
    densities: &[crate::dc::DcKpointDensity],
) -> Result<f64> {
    if built.len() != densities.len() {
        return Err(Gfn2Error::InvalidInput(
            "k-point DC band energy: k-point/density count mismatch".to_string(),
        ));
    }
    let mut energy = 0.0;
    for ((_kp, matrices, _h, _s), density) in built.iter().zip(densities.iter()) {
        let n = matrices.h0.re.rows();
        let mut e_k = 0.0;
        for mu in 0..n {
            for nu in 0..n {
                e_k += matrices.h0.re[(mu, nu)] * density.p_re[(mu, nu)]
                    + matrices.h0.im[(mu, nu)] * density.p_im[(mu, nu)];
            }
        }
        energy += density.kpoint.weight * e_k;
    }
    Ok(energy)
}

/// Home-cell (Gamma-folded real) density from explicit complex per-k
/// densities: `sum_k w_k Re P(k)` (the imaginary parts cancel by
/// time-reversal / Hermiticity in the folded sum, matching
/// [`kpoint_home_density`]).
fn kpoint_dc_home_density(
    n: usize,
    densities: &[crate::dc::DcKpointDensity],
) -> Result<Matrix> {
    let mut out = Matrix::zeros(n, n);
    for density in densities {
        if density.p_re.rows() != n || density.p_re.cols() != n {
            return Err(Gfn2Error::InvalidInput(
                "k-point DC home density: density shape mismatch".to_string(),
            ));
        }
        let wk = density.kpoint.weight;
        for mu in 0..n {
            for nu in 0..n {
                out[(mu, nu)] += wk * density.p_re[(mu, nu)];
            }
        }
    }
    Ok(out)
}

/// **EXPERIMENTAL** k-point divide-and-conquer analytic Pulay gradient/stress.
///
/// The DC analogue of [`kpoint_electronic_pulay_gradient_stress`]: the per-k
/// F(k)/S(k) are rebuilt from the converged potentials stored on `result`
/// (exactly like the standard band reconstruction), the per-k DC step is
/// re-run with the FIXED partition stored on the result (geometry-independent
/// by the fixed-partition contract, k-independent by construction), and the
/// standard k-point Pulay/CN walker is fed the Fourier-summed real-space
/// contractions of `P_DC(k)`/`W_DC(k)` instead of the band contraction.
///
/// Why no extra terms survive (see the derivation notes in [`crate::dc`]):
/// every energy term is a plain functional of `P_DC(k)`, so the
/// explicit-geometry and potential-fold pieces are exact for any density; the
/// density-response part is handled by the subsystem eigen-stationarity
/// `H^a(k) C = S^a(k) C eps` per k (its Pulay contraction is the folded,
/// k-phased image sum this walker evaluates), and the global-Fermi-level
/// occupation-shift term collapses to `mu_F dN = 0` because the bisection
/// constraint fixes the k-weighted total electron count
/// `sum_k w_k sum_{a,i} n^a_i f_i = N/2` (the quadrature weights `w_k` are
/// geometry-independent). With truncated buffers the partition-boundary
/// response survives outside the contraction exactly as at Gamma.
pub(crate) fn kpoint_dc_electronic_pulay_gradient_stress(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    result: &ElectronicResult,
    options: &ElectronicOptions,
    compute_stress: bool,
) -> Result<KPointPulayGradientStress> {
    let mesh = options.kpoint_grid.ok_or_else(|| {
        Gfn2Error::InvalidInput(
            "k-point DC analytical gradient requested without a mesh".to_string(),
        )
    })?;
    if mesh == [1, 1, 1] {
        return Err(Gfn2Error::InvalidInput(
            "k-point DC analytical gradient helper requires a non-Gamma mesh".to_string(),
        ));
    }
    validate_kpoint_mesh_for_system(system, mesh)?;
    let dc = result.dc.as_ref().ok_or_else(|| {
        Gfn2Error::InvalidInput(
            "k-point DC analytical gradient requires a divide-and-conquer SCC result".to_string(),
        )
    })?;
    if options.spin_polarization.enabled {
        return Err(Gfn2Error::InvalidInput(
            "divide-and-conquer SCC is not implemented for spin-polarized SCC".to_string(),
        ));
    }
    let basis = &result.basis;
    let cutoff = if options.integral_cutoff > 0.0 {
        options.integral_cutoff
    } else {
        model.cutoffs.integral
    };
    if cutoff <= 0.0 || !cutoff.is_finite() {
        return Err(Gfn2Error::InvalidInput(
            "k-point DC analytical gradient requires a positive finite --integral-cutoff"
                .to_string(),
        ));
    }
    let image_integral_pairs = precompute_ao_image_integral_pairs(
        system,
        &model.params,
        basis,
        IntegralOptions {
            cutoff,
            screening_threshold: options.integral_screening.max(0.0),
        },
    )?;
    let kpoints = scf_kpoint_list(mesh, options)?;
    let shell_scc_potential =
        cached_shell_scc_potential_or_recompute(system, model, basis, result)?;
    let third_order_potential =
        third_order_shell_potentials(&model.params, basis, &result.shell_charges)?;
    let d4_shift = if options.enable_d4 {
        if result.d4_atomic_potential.len() == system.atoms.len() {
            result.d4_atomic_potential.clone()
        } else {
            vec![0.0; system.atoms.len()]
        }
    } else {
        vec![0.0; system.atoms.len()]
    };
    let aes = if options.enable_aes_scf {
        Some(result.aes_potential.clone())
    } else {
        None
    };
    // Rebuild the per-k F(k)/S(k) at the converged potentials and re-run the
    // fixed-partition DC step (with W) at those potentials.
    let mut matrices = Vec::with_capacity(kpoints.len());
    for &kp in &kpoints {
        matrices.push(build_kpoint_scf_matrices_from_pairs(
            system,
            basis,
            kp,
            &image_integral_pairs,
            if options.enable_cn_hamiltonian {
                Some(&result.coordination_numbers)
            } else {
                None
            },
            &shell_scc_potential,
            Some(&d4_shift),
            aes.as_ref(),
            &third_order_potential,
        )?);
    }
    let blocks: Vec<crate::dc::DcKpointBlockInput> = kpoints
        .iter()
        .zip(matrices.iter())
        .map(|(kp, m)| crate::dc::DcKpointBlockInput {
            kpoint: *kp,
            fock: &m.fock,
            overlap: &m.overlap,
        })
        .collect();
    let step = crate::dc::dc_kpoint_density_step(
        &dc.partition,
        &blocks,
        result.nelec,
        options.electronic_temperature,
        options.eigen_tolerance,
        true,
    )?;
    // Verify (not assume) the constraint behind the mu_F cancellation: the
    // k-weighted, partition-weighted electron count of the state this gradient
    // differentiates reproduces the spin-channel electron number, so a
    // displacement moves occupations only along the fixed-N constraint surface.
    let weighted_count = step.weighted_electron_count();
    if (weighted_count - 0.5 * result.nelec).abs() > 1.0e-6 {
        return Err(Gfn2Error::InvalidInput(format!(
            "k-point DC gradient: the common-Fermi-level electron-count constraint is violated \
             ({weighted_count} vs {}); the DC state is not usable for the analytic gradient",
            0.5 * result.nelec
        )));
    }
    let densities = step.densities;

    kpoint_pulay_gradient_stress_from_contractions(
        system,
        model,
        result,
        options,
        &image_integral_pairs,
        &shell_scc_potential,
        &third_order_potential,
        &d4_shift,
        aes.as_ref(),
        None,
        compute_stress,
        &|mu, nu, offset| {
            let mut density = 0.0;
            let mut energy_weighted = 0.0;
            for d in &densities {
                let theta = kpoint_phase(d.kpoint, offset);
                let (cos_t, sin_t) = (theta.cos(), theta.sin());
                density += d.density_contraction(mu, nu, cos_t, sin_t);
                energy_weighted += d.energy_weighted_contraction(mu, nu, cos_t, sin_t);
            }
            KPointPairContraction {
                density,
                energy_weighted,
                spin_density: 0.0,
            }
        },
    )
}

#[derive(Clone, Debug)]
pub(crate) struct KPointPulayGradientStress {
    pub gradient: Vec<Vec3>,
    pub stress: [[f64; 3]; 3],
}

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct KPointPairContraction {
    pub(crate) density: f64,
    pub(crate) energy_weighted: f64,
    pub(crate) spin_density: f64,
}

#[derive(Clone, Debug)]
pub(crate) struct KPointGradientBands {
    pub(crate) closed_or_common: Vec<KScfPoint>,
    pub(crate) beta: Option<Vec<KScfPoint>>,
}

impl KPointGradientBands {
    pub(crate) fn pair_contraction(
        &self,
        mu: usize,
        nu: usize,
        offset: ImageOffset,
    ) -> KPointPairContraction {
        let (pa, wa) = kpoint_pair_density_energy(&self.closed_or_common, mu, nu, offset);
        if let Some(beta) = &self.beta {
            let (pb, wb) = kpoint_pair_density_energy(beta, mu, nu, offset);
            KPointPairContraction {
                density: pa + pb,
                energy_weighted: wa + wb,
                spin_density: pa - pb,
            }
        } else {
            KPointPairContraction {
                density: pa,
                energy_weighted: wa,
                spin_density: 0.0,
            }
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct KPointAoResponsePoint {
    pub(crate) kpoint: KPoint,
    pub(crate) density_re: Matrix,
    pub(crate) density_im: Matrix,
    pub(crate) spin_density_re: Matrix,
    pub(crate) spin_density_im: Matrix,
    pub(crate) energy_weighted_re: Matrix,
    pub(crate) energy_weighted_im: Matrix,
}

#[derive(Clone, Debug)]
pub(crate) struct KPointAoResponse {
    pub(crate) points: Vec<KPointAoResponsePoint>,
}

impl KPointAoResponse {
    pub(crate) fn pair_contraction(
        &self,
        mu: usize,
        nu: usize,
        offset: ImageOffset,
    ) -> KPointPairContraction {
        let mut density = 0.0;
        let mut spin_density = 0.0;
        let mut energy_weighted = 0.0;
        for point in &self.points {
            let phase = kpoint_phase(point.kpoint, offset);
            let cp = phase.cos();
            let sp = phase.sin();
            density += point.kpoint.weight
                * (point.density_re[(mu, nu)] * cp - point.density_im[(mu, nu)] * sp);
            spin_density += point.kpoint.weight
                * (point.spin_density_re[(mu, nu)] * cp - point.spin_density_im[(mu, nu)] * sp);
            energy_weighted += point.kpoint.weight
                * (point.energy_weighted_re[(mu, nu)] * cp
                    - point.energy_weighted_im[(mu, nu)] * sp);
        }
        KPointPairContraction {
            density,
            energy_weighted,
            spin_density,
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn reconstruct_kpoint_gradient_bands(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    result: &ElectronicResult,
    options: &ElectronicOptions,
) -> Result<KPointGradientBands> {
    let mesh = options.kpoint_grid.ok_or_else(|| {
        Gfn2Error::InvalidInput("k-point band reconstruction requested without a mesh".to_string())
    })?;
    if mesh == [1, 1, 1] {
        return Err(Gfn2Error::InvalidInput(
            "k-point band reconstruction requires a non-Gamma mesh".to_string(),
        ));
    }
    validate_kpoint_mesh_for_system(system, mesh)?;
    let basis = &result.basis;
    let cutoff = if options.integral_cutoff > 0.0 {
        options.integral_cutoff
    } else {
        model.cutoffs.integral
    };
    if cutoff <= 0.0 || !cutoff.is_finite() {
        return Err(Gfn2Error::InvalidInput(
            "k-point band reconstruction requires a positive finite --integral-cutoff".to_string(),
        ));
    }
    let image_integral_pairs = precompute_ao_image_integral_pairs(
        system,
        &model.params,
        basis,
        IntegralOptions {
            cutoff,
            screening_threshold: options.integral_screening.max(0.0),
        },
    )?;
    let kpoints = scf_kpoint_list(mesh, options)?;
    let shell_scc_potential =
        cached_shell_scc_potential_or_recompute(system, model, basis, result)?;
    let third_order_potential =
        third_order_shell_potentials(&model.params, basis, &result.shell_charges)?;
    let d4_shift = if options.enable_d4 {
        if result.d4_atomic_potential.len() == system.atoms.len() {
            result.d4_atomic_potential.clone()
        } else {
            vec![0.0; system.atoms.len()]
        }
    } else {
        vec![0.0; system.atoms.len()]
    };
    let aes = if options.enable_aes_scf {
        Some(result.aes_potential.clone())
    } else {
        None
    };
    let spin_shell_potentials = if options.spin_polarization.enabled {
        let spin_state = spin_polarization_state(
            basis,
            &options.spin_polarization.parameters,
            &result.spin_shell_magnetizations,
        )?;
        Some(spin_state.shell_potentials)
    } else {
        None
    };
    kpoint_gradient_bands(
        system,
        basis,
        &kpoints,
        &image_integral_pairs,
        &result.coordination_numbers,
        &shell_scc_potential,
        &d4_shift,
        aes.as_ref(),
        &third_order_potential,
        spin_shell_potentials.as_deref(),
        result,
        options,
    )
}

/// The converged closed-shell Fock diagonalised at an EXPLICIT list of
/// k-points, with the band occupations left at zero for the caller to assign.
///
/// The wavevector-resolved response (`dfpt`) needs bands at `k + q`, which is
/// generally not on the SCF mesh, and needs them built from exactly the same
/// ingredients [`reconstruct_kpoint_gradient_bands`] uses (image-pair
/// integrals, the converged shell potential, third order, D4 shift, AES) so
/// that a point ON the mesh reproduces the SCF's own bands. Sharing the
/// builder is what makes that identity structural rather than a convention.
///
/// Closed shell only: a spin-polarized or open-shell reference has two Fock
/// operators, and the caller has no way to say which one it wants.
pub(crate) fn closed_shell_scf_points_at(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    result: &ElectronicResult,
    options: &ElectronicOptions,
    kpoints: &[KPoint],
) -> Result<Vec<KScfPoint>> {
    if options.spin_polarization.enabled {
        return Err(Gfn2Error::InvalidInput(
            "explicit k-point band reconstruction is closed-shell only (spin-polarized reference)"
                .to_string(),
        ));
    }
    let basis = &result.basis;
    let cutoff = if options.integral_cutoff > 0.0 {
        options.integral_cutoff
    } else {
        model.cutoffs.integral
    };
    if cutoff <= 0.0 || !cutoff.is_finite() {
        return Err(Gfn2Error::InvalidInput(
            "explicit k-point band reconstruction requires a positive finite --integral-cutoff"
                .to_string(),
        ));
    }
    let image_integral_pairs = precompute_ao_image_integral_pairs(
        system,
        &model.params,
        basis,
        IntegralOptions {
            cutoff,
            screening_threshold: options.integral_screening.max(0.0),
        },
    )?;
    let shell_scc_potential =
        cached_shell_scc_potential_or_recompute(system, model, basis, result)?;
    let third_order_potential =
        third_order_shell_potentials(&model.params, basis, &result.shell_charges)?;
    let d4_shift = if options.enable_d4 && result.d4_atomic_potential.len() == system.atoms.len()
    {
        result.d4_atomic_potential.clone()
    } else {
        vec![0.0; system.atoms.len()]
    };
    let aes = options.enable_aes_scf.then(|| result.aes_potential.clone());
    let mut points = Vec::with_capacity(kpoints.len());
    for &kp in kpoints {
        let common = build_kpoint_scf_matrices_from_pairs(
            system,
            basis,
            kp,
            &image_integral_pairs,
            options
                .enable_cn_hamiltonian
                .then_some(result.coordination_numbers.as_slice()),
            &shell_scc_potential,
            Some(&d4_shift),
            aes.as_ref(),
            &third_order_potential,
        )?;
        let h_real = realify_complex_hermitian(&common.fock)?;
        let s_real = realify_complex_hermitian(&common.overlap)?;
        let eig = lowdin_solve_generalized(&h_real, &s_real, options.eigen_tolerance)?;
        let bands = compact_kpoint_bands(&eig.values, &eig.vectors, &s_real, basis.len())?;
        points.push(KScfPoint {
            kpoint: kp,
            matrices: common,
            bands,
        });
    }
    Ok(points)
}

pub(crate) fn kpoint_electronic_pulay_gradient_stress(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    result: &ElectronicResult,
    options: &ElectronicOptions,
    compute_stress: bool,
) -> Result<KPointPulayGradientStress> {
    let mesh = options.kpoint_grid.ok_or_else(|| {
        Gfn2Error::InvalidInput("k-point analytical gradient requested without a mesh".to_string())
    })?;
    if mesh == [1, 1, 1] {
        return Err(Gfn2Error::InvalidInput(
            "k-point analytical gradient helper requires a non-Gamma mesh".to_string(),
        ));
    }
    validate_kpoint_mesh_for_system(system, mesh)?;
    let basis = &result.basis;
    let cutoff = if options.integral_cutoff > 0.0 {
        options.integral_cutoff
    } else {
        model.cutoffs.integral
    };
    if cutoff <= 0.0 || !cutoff.is_finite() {
        return Err(Gfn2Error::InvalidInput(
            "k-point analytical gradient requires a positive finite --integral-cutoff".to_string(),
        ));
    }
    let image_integral_pairs = precompute_ao_image_integral_pairs(
        system,
        &model.params,
        basis,
        IntegralOptions {
            cutoff,
            screening_threshold: options.integral_screening.max(0.0),
        },
    )?;
    let kpoints = scf_kpoint_list(mesh, options)?;
    let shell_scc_potential =
        cached_shell_scc_potential_or_recompute(system, model, basis, result)?;
    let third_order_potential =
        third_order_shell_potentials(&model.params, basis, &result.shell_charges)?;
    let d4_shift = if options.enable_d4 {
        if result.d4_atomic_potential.len() == system.atoms.len() {
            result.d4_atomic_potential.clone()
        } else {
            vec![0.0; system.atoms.len()]
        }
    } else {
        vec![0.0; system.atoms.len()]
    };
    let aes = if options.enable_aes_scf {
        Some(result.aes_potential.clone())
    } else {
        None
    };
    let spin_shell_potentials = if options.spin_polarization.enabled {
        let spin_state = spin_polarization_state(
            basis,
            &options.spin_polarization.parameters,
            &result.spin_shell_magnetizations,
        )?;
        Some(spin_state.shell_potentials)
    } else {
        None
    };
    let bands = kpoint_gradient_bands(
        system,
        basis,
        &kpoints,
        &image_integral_pairs,
        &result.coordination_numbers,
        &shell_scc_potential,
        &d4_shift,
        aes.as_ref(),
        &third_order_potential,
        spin_shell_potentials.as_deref(),
        result,
        options,
    )?;

    kpoint_pulay_gradient_stress_from_contractions(
        system,
        model,
        result,
        options,
        &image_integral_pairs,
        &shell_scc_potential,
        &third_order_potential,
        &d4_shift,
        aes.as_ref(),
        spin_shell_potentials.as_deref(),
        compute_stress,
        &|mu, nu, offset| bands.pair_contraction(mu, nu, offset),
    )
}

/// Fixed-density (frozen Bloch bands) k-point Pulay gradient/stress.
///
/// Unlike [`kpoint_electronic_pulay_gradient_stress`], the occupied Bloch bands
/// are NOT reconstructed (re-diagonalized) at the perturbed geometry: the
/// supplied `bands` density matrix is held fixed and only the geometry-dependent
/// integrals vary. Its Cartesian derivative is therefore the fixed-density direct
/// Pulay Hessian (`hessian_pulay::direct_pulay_hessian_kpoints`). It uses the
/// physical x1 CN-H0 coupling via [`kpoint_cn_dependent_h0_gradient_stress`] — NOT
/// the x2 spin-summed *response*-density convention of
/// [`kpoint_electronic_response_gradient_stress`], which is for CPHF response
/// densities and validated separately by the Bloch CPHF tests.
#[cfg(test)]
pub(crate) fn kpoint_fixed_density_pulay_gradient_stress(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    result: &ElectronicResult,
    options: &ElectronicOptions,
    bands: &KPointGradientBands,
    compute_stress: bool,
) -> Result<KPointPulayGradientStress> {
    let mesh = options.kpoint_grid.ok_or_else(|| {
        Gfn2Error::InvalidInput(
            "k-point fixed-density gradient requested without a mesh".to_string(),
        )
    })?;
    if mesh == [1, 1, 1] {
        return Err(Gfn2Error::InvalidInput(
            "k-point fixed-density gradient helper requires a non-Gamma mesh".to_string(),
        ));
    }
    validate_kpoint_mesh_for_system(system, mesh)?;
    let basis = &result.basis;
    let cutoff = if options.integral_cutoff > 0.0 {
        options.integral_cutoff
    } else {
        model.cutoffs.integral
    };
    if cutoff <= 0.0 || !cutoff.is_finite() {
        return Err(Gfn2Error::InvalidInput(
            "k-point fixed-density gradient requires a positive finite --integral-cutoff"
                .to_string(),
        ));
    }
    let image_integral_pairs = precompute_ao_image_integral_pairs(
        system,
        &model.params,
        basis,
        IntegralOptions {
            cutoff,
            screening_threshold: options.integral_screening.max(0.0),
        },
    )?;
    let shell_scc_potential =
        cached_shell_scc_potential_or_recompute(system, model, basis, result)?;
    let third_order_potential =
        third_order_shell_potentials(&model.params, basis, &result.shell_charges)?;
    let d4_shift = if options.enable_d4 {
        if result.d4_atomic_potential.len() == system.atoms.len() {
            result.d4_atomic_potential.clone()
        } else {
            vec![0.0; system.atoms.len()]
        }
    } else {
        vec![0.0; system.atoms.len()]
    };
    let aes = if options.enable_aes_scf {
        Some(result.aes_potential.clone())
    } else {
        None
    };
    let spin_shell_potentials = if options.spin_polarization.enabled {
        let spin_state = spin_polarization_state(
            basis,
            &options.spin_polarization.parameters,
            &result.spin_shell_magnetizations,
        )?;
        Some(spin_state.shell_potentials)
    } else {
        None
    };
    kpoint_pulay_gradient_stress_from_contractions(
        system,
        model,
        result,
        options,
        &image_integral_pairs,
        &shell_scc_potential,
        &third_order_potential,
        &d4_shift,
        aes.as_ref(),
        spin_shell_potentials.as_deref(),
        compute_stress,
        &|mu, nu, offset| bands.pair_contraction(mu, nu, offset),
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn kpoint_electronic_response_gradient_stress(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    result: &ElectronicResult,
    options: &ElectronicOptions,
    response: &KPointAoResponse,
    compute_stress: bool,
) -> Result<KPointPulayGradientStress> {
    let mut gradients = kpoint_electronic_response_gradients_stress(
        system,
        model,
        result,
        options,
        std::slice::from_ref(response),
        compute_stress,
    )?;
    gradients.pop().ok_or_else(|| {
        Gfn2Error::InvalidInput("k-point response gradient batch returned no result".to_string())
    })
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn kpoint_electronic_response_gradients_stress(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    result: &ElectronicResult,
    options: &ElectronicOptions,
    responses: &[KPointAoResponse],
    compute_stress: bool,
) -> Result<Vec<KPointPulayGradientStress>> {
    let mesh = options.kpoint_grid.ok_or_else(|| {
        Gfn2Error::InvalidInput("k-point response gradient requested without a mesh".to_string())
    })?;
    if mesh == [1, 1, 1] {
        return Err(Gfn2Error::InvalidInput(
            "k-point response gradient requires a non-Gamma mesh".to_string(),
        ));
    }
    validate_kpoint_mesh_for_system(system, mesh)?;
    let basis = &result.basis;
    let cutoff = if options.integral_cutoff > 0.0 {
        options.integral_cutoff
    } else {
        model.cutoffs.integral
    };
    if cutoff <= 0.0 || !cutoff.is_finite() {
        return Err(Gfn2Error::InvalidInput(
            "k-point response gradient requires a positive finite --integral-cutoff".to_string(),
        ));
    }
    let expected = scf_kpoint_list(mesh, options)?;
    for (response_idx, response) in responses.iter().enumerate() {
        if expected.len() != response.points.len() {
            return Err(Gfn2Error::InvalidInput(format!(
                "k-point response {response_idx} has {} point(s), expected {}",
                response.points.len(),
                expected.len()
            )));
        }
        for (idx, (lhs, rhs)) in response.points.iter().zip(expected.iter()).enumerate() {
            for axis in 0..3 {
                if (lhs.kpoint.fractional[axis] - rhs.fractional[axis]).abs() > 1.0e-12 {
                    return Err(Gfn2Error::InvalidInput(format!(
                        "k-point response {response_idx} point {idx} does not match requested mesh"
                    )));
                }
            }
        }
    }
    crate::profile::event("electronic.kpoint_response.batch_columns", responses.len());
    let image_integral_pairs = {
        let _profile =
            crate::profile::scope("electronic.kpoint_response.batch_precompute_ao_pairs");
        precompute_ao_image_integral_pairs(
            system,
            &model.params,
            basis,
            IntegralOptions {
                cutoff,
                screening_threshold: options.integral_screening.max(0.0),
            },
        )?
    };
    let shell_scc_potential = {
        let _profile = crate::profile::scope("electronic.kpoint_response.shell_scc_potential");
        cached_shell_scc_potential_or_recompute(system, model, basis, result)?
    };
    let third_order_potential = {
        let _profile = crate::profile::scope("electronic.kpoint_response.third_order_potential");
        third_order_shell_potentials(&model.params, basis, &result.shell_charges)?
    };
    let d4_shift = if options.enable_d4 {
        let _profile = crate::profile::scope("electronic.kpoint_response.d4_shift");
        if result.d4_atomic_potential.len() == system.atoms.len() {
            result.d4_atomic_potential.clone()
        } else {
            vec![0.0; system.atoms.len()]
        }
    } else {
        vec![0.0; system.atoms.len()]
    };
    let aes = if options.enable_aes_scf {
        Some(result.aes_potential.clone())
    } else {
        None
    };
    let spin_shell_potentials = if options.spin_polarization.enabled {
        let _profile = crate::profile::scope("electronic.kpoint_response.spin_potential");
        let spin_state = spin_polarization_state(
            basis,
            &options.spin_polarization.parameters,
            &result.spin_shell_magnetizations,
        )?;
        Some(spin_state.shell_potentials)
    } else {
        None
    };
    let gradients = {
        let _profile = crate::profile::scope("electronic.kpoint_response.batch_pulay_contract");
        kpoint_pulay_gradients_stress_from_response_batch(
            system,
            model,
            result,
            options,
            &image_integral_pairs,
            &shell_scc_potential,
            &third_order_potential,
            &d4_shift,
            aes.as_ref(),
            spin_shell_potentials.as_deref(),
            compute_stress,
            responses,
        )?
    };
    Ok(gradients)
}

#[allow(clippy::too_many_arguments)]
fn kpoint_pulay_gradient_stress_from_contractions<F>(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    result: &ElectronicResult,
    options: &ElectronicOptions,
    image_integral_pairs: &[AoImageIntegralPair],
    shell_scc_potential: &[f64],
    third_order_potential: &[f64],
    d4_shift: &[f64],
    aes: Option<&AesPotentials>,
    spin_shell_potentials: Option<&[f64]>,
    compute_stress: bool,
    pair_contraction: &F,
) -> Result<KPointPulayGradientStress>
where
    F: Fn(usize, usize, ImageOffset) -> KPointPairContraction + Sync + ?Sized,
{
    let basis = &result.basis;
    let workers = kpoint_pulay_worker_count(image_integral_pairs.len());
    crate::profile::event(
        "electronic.kpoint_pulay_ao_tasks",
        image_integral_pairs.len(),
    );
    crate::profile::event("electronic.kpoint_pulay_workers", workers);
    let (mut grad, mut sigma) = if workers <= 1 {
        let mut grad = vec![Vec3::zero(); system.atoms.len()];
        let mut sigma = [[0.0_f64; 3]; 3];
        for pair in image_integral_pairs {
            accumulate_kpoint_pulay_pair(
                system,
                model,
                result,
                basis,
                shell_scc_potential,
                third_order_potential,
                d4_shift,
                aes,
                spin_shell_potentials,
                compute_stress,
                pair_contraction,
                pair,
                &mut grad,
                &mut sigma,
            )?;
        }
        (grad, sigma)
    } else {
        let chunk = (image_integral_pairs.len() + workers - 1) / workers;
        // rayon's persistent pool (see `defaults::map_chunks`).
        let partials = crate::defaults::map_chunks(
            image_integral_pairs,
            chunk,
            |part| -> Result<(Vec<Vec3>, [[f64; 3]; 3])> {
                let mut local_grad = vec![Vec3::zero(); system.atoms.len()];
                let mut local_sigma = [[0.0_f64; 3]; 3];
                for pair in part {
                    accumulate_kpoint_pulay_pair(
                        system,
                        model,
                        result,
                        basis,
                        shell_scc_potential,
                        third_order_potential,
                        d4_shift,
                        aes,
                        spin_shell_potentials,
                        compute_stress,
                        pair_contraction,
                        pair,
                        &mut local_grad,
                        &mut local_sigma,
                    )?;
                }
                Ok((local_grad, local_sigma))
            },
        )
        .into_iter()
        .collect::<Result<Vec<_>>>()?;
        let mut grad = vec![Vec3::zero(); system.atoms.len()];
        let mut sigma = [[0.0_f64; 3]; 3];
        for (local_grad, local_sigma) in partials {
            for (dst, src) in grad.iter_mut().zip(local_grad.iter()) {
                *dst += *src;
            }
            add_kpoint_matrix(&mut sigma, &local_sigma);
        }
        (grad, sigma)
    };

    let cn = kpoint_cn_dependent_h0_gradient_stress(
        system,
        model,
        result,
        options,
        image_integral_pairs,
        pair_contraction,
        compute_stress,
    )?;
    for (g, cg) in grad.iter_mut().zip(cn.gradient.iter()) {
        *g += *cg;
    }
    if compute_stress {
        add_kpoint_matrix(&mut sigma, &kpoint_stress_to_strain(system, cn.stress));
    }
    Ok(KPointPulayGradientStress {
        gradient: grad,
        stress: if compute_stress {
            kpoint_virial_to_stress(system, sigma)
        } else {
            [[0.0; 3]; 3]
        },
    })
}

#[allow(clippy::too_many_arguments)]
fn kpoint_pulay_gradients_stress_from_response_batch(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    result: &ElectronicResult,
    options: &ElectronicOptions,
    image_integral_pairs: &[AoImageIntegralPair],
    shell_scc_potential: &[f64],
    third_order_potential: &[f64],
    d4_shift: &[f64],
    aes: Option<&AesPotentials>,
    spin_shell_potentials: Option<&[f64]>,
    compute_stress: bool,
    responses: &[KPointAoResponse],
) -> Result<Vec<KPointPulayGradientStress>> {
    let basis = &result.basis;
    let nresp = responses.len();
    let natoms = system.atoms.len();
    let workers = kpoint_pulay_worker_count(image_integral_pairs.len());
    crate::profile::event(
        "electronic.kpoint_response.batch_ao_tasks",
        image_integral_pairs.len(),
    );
    crate::profile::event("electronic.kpoint_response.batch_workers", workers);
    let (mut gradients, mut sigmas) = if workers <= 1 {
        let mut gradients = vec![vec![Vec3::zero(); natoms]; nresp];
        let mut sigmas = vec![[[0.0_f64; 3]; 3]; nresp];
        for pair in image_integral_pairs {
            accumulate_kpoint_pulay_pair_for_responses(
                system,
                model,
                result,
                basis,
                shell_scc_potential,
                third_order_potential,
                d4_shift,
                aes,
                spin_shell_potentials,
                compute_stress,
                responses,
                pair,
                &mut gradients,
                &mut sigmas,
            )?;
        }
        (gradients, sigmas)
    } else {
        let chunk = (image_integral_pairs.len() + workers - 1) / workers;
        // rayon's persistent pool (see `defaults::map_chunks`).
        let partials = crate::defaults::map_chunks(
            image_integral_pairs,
            chunk,
            |part| -> Result<(Vec<Vec<Vec3>>, Vec<[[f64; 3]; 3]>)> {
                let mut local_gradients = vec![vec![Vec3::zero(); natoms]; nresp];
                let mut local_sigmas = vec![[[0.0_f64; 3]; 3]; nresp];
                for pair in part {
                    accumulate_kpoint_pulay_pair_for_responses(
                        system,
                        model,
                        result,
                        basis,
                        shell_scc_potential,
                        third_order_potential,
                        d4_shift,
                        aes,
                        spin_shell_potentials,
                        compute_stress,
                        responses,
                        pair,
                        &mut local_gradients,
                        &mut local_sigmas,
                    )?;
                }
                Ok((local_gradients, local_sigmas))
            },
        )
        .into_iter()
        .collect::<Result<Vec<_>>>()?;
        let mut gradients = vec![vec![Vec3::zero(); natoms]; nresp];
        let mut sigmas = vec![[[0.0_f64; 3]; 3]; nresp];
        for (local_gradients, local_sigmas) in partials {
            for resp_idx in 0..nresp {
                for (dst, src) in gradients[resp_idx]
                    .iter_mut()
                    .zip(local_gradients[resp_idx].iter())
                {
                    *dst += *src;
                }
                add_kpoint_matrix(&mut sigmas[resp_idx], &local_sigmas[resp_idx]);
            }
        }
        (gradients, sigmas)
    };

    let cn = kpoint_cn_dependent_h0_gradients_stress_for_responses(
        system,
        model,
        result,
        options,
        image_integral_pairs,
        responses,
        compute_stress,
    )?;
    for (response, cn_response) in gradients.iter_mut().zip(cn.iter()) {
        for (g, cg) in response.iter_mut().zip(cn_response.gradient.iter()) {
            *g += *cg;
        }
    }
    if compute_stress {
        for (sigma, cn_response) in sigmas.iter_mut().zip(cn.iter()) {
            add_kpoint_matrix(sigma, &kpoint_stress_to_strain(system, cn_response.stress));
        }
    }

    Ok(gradients
        .into_iter()
        .zip(sigmas)
        .map(|(gradient, sigma)| KPointPulayGradientStress {
            gradient,
            stress: if compute_stress {
                kpoint_virial_to_stress(system, sigma)
            } else {
                [[0.0; 3]; 3]
            },
        })
        .collect())
}

fn cached_shell_scc_potential_or_recompute(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    basis: &BasisSet,
    result: &ElectronicResult,
) -> Result<Vec<f64>> {
    if result.shell_scc_potential.len() == basis.shells.len() {
        return Ok(result.shell_scc_potential.clone());
    }
    shell_resolved_scc_potentials(
        system,
        &model.params,
        basis,
        &result.shell_charges,
        model.cutoffs.scc_short_range,
        model.ewald,
        model.pbc_electrostatics,
    )
}

#[allow(clippy::too_many_arguments)]
fn accumulate_kpoint_pulay_pair<F>(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    result: &ElectronicResult,
    basis: &BasisSet,
    shell_scc_potential: &[f64],
    third_order_potential: &[f64],
    d4_shift: &[f64],
    aes: Option<&AesPotentials>,
    spin_shell_potentials: Option<&[f64]>,
    compute_stress: bool,
    pair_contraction: &F,
    pair: &AoImageIntegralPair,
    grad: &mut [Vec3],
    sigma: &mut [[f64; 3]; 3],
) -> Result<()>
where
    F: Fn(usize, usize, ImageOffset) -> KPointPairContraction + ?Sized,
{
    let mu = pair.mu;
    let nu = pair.nu;
    let contraction = pair_contraction(mu, nu, pair.offset);
    let p = contraction.density;
    let w = contraction.energy_weighted;
    if p.abs().max(w.abs()).max(contraction.spin_density.abs()) < 1.0e-18 {
        return Ok(());
    }
    let ao_mu = &basis.aos[mu];
    let ao_nu = &basis.aos[nu];
    let a = pair.bra_atom;
    let b = pair.ket_atom;
    let rmu = system.atoms[a].position;
    let rnu = system.atoms[b].position
        + system
            .lattice
            .as_ref()
            .map(|lat| lat.translation(pair.offset))
            .unwrap_or_else(Vec3::zero);
    let (moments, d_bra, d_ket) = contracted_pair_with_derivatives(ao_mu, ao_nu, rmu, rnu);
    if moments.iter().map(|x| x.abs()).fold(0.0, f64::max) < 1.0e-18 {
        return Ok(());
    }
    let (h_pref, dhpref_bra, dhpref_ket) = h0_prefactor_derivatives_for_image_pair(
        &model.params,
        system,
        basis,
        mu,
        nu,
        pair.offset,
        &result.coordination_numbers,
    )?;
    let common_scalar = 0.5
        * (shell_scc_potential[pair.bra_shell]
            + shell_scc_potential[pair.ket_shell]
            + d4_shift[a]
            + d4_shift[b]
            + third_order_potential[pair.bra_shell]
            + third_order_potential[pair.ket_shell]);
    let spin_scalar = spin_shell_potentials
        .as_ref()
        .map(|v| 0.5 * (v[pair.bra_shell] + v[pair.ket_shell]))
        .unwrap_or(0.0);
    let diagonal_self = mu == nu && pair.offset == ImageOffset::origin();
    let h_overlap_coeff = if diagonal_self { 0.0 } else { h_pref };
    let prefactor_derivative_scale = if diagonal_self { 0.0 } else { p * moments[0] };
    let overlap_derivative_coeff =
        p * (h_overlap_coeff - common_scalar) + contraction.spin_density * spin_scalar - w;
    let mut d_bra_e = d_bra[0] * overlap_derivative_coeff + dhpref_bra * prefactor_derivative_scale;
    let mut d_ket_e = d_ket[0] * overlap_derivative_coeff + dhpref_ket * prefactor_derivative_scale;
    if let Some(aes) = aes {
        // CAMM moments are ket-referenced and assigned to the ket atom `b`
        // (matching the Gamma CAMM / `kpoint_mulliken_and_multipoles`), so the
        // AES potential projection of both position derivatives uses the ket
        // atom's multipole potential. (Previously this used the bra atom `a`,
        // consistent with the old bra-assigned CAMM that is now fixed.)
        let aes_bra = kpoint_density_multipole_projection_derivative(aes, b, &d_bra);
        let aes_ket = kpoint_density_multipole_projection_derivative(aes, b, &d_ket);
        d_bra_e -= aes_bra * p;
        d_ket_e -= aes_ket * p;
    }
    grad[a] += d_bra_e;
    grad[b] += d_ket_e;
    if compute_stress {
        add_kpoint_center_gradient_strain(sigma, rmu, d_bra_e);
        add_kpoint_center_gradient_strain(sigma, rnu, d_ket_e);
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn accumulate_kpoint_pulay_pair_for_responses(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    result: &ElectronicResult,
    basis: &BasisSet,
    shell_scc_potential: &[f64],
    third_order_potential: &[f64],
    d4_shift: &[f64],
    aes: Option<&AesPotentials>,
    spin_shell_potentials: Option<&[f64]>,
    compute_stress: bool,
    responses: &[KPointAoResponse],
    pair: &AoImageIntegralPair,
    gradients: &mut [Vec<Vec3>],
    sigmas: &mut [[[f64; 3]; 3]],
) -> Result<()> {
    let mu = pair.mu;
    let nu = pair.nu;
    let contractions = responses
        .iter()
        .map(|response| response.pair_contraction(mu, nu, pair.offset))
        .collect::<Vec<_>>();
    if contractions.iter().all(|c| {
        c.density
            .abs()
            .max(c.energy_weighted.abs())
            .max(c.spin_density.abs())
            < 1.0e-18
    }) {
        return Ok(());
    }
    let ao_mu = &basis.aos[mu];
    let ao_nu = &basis.aos[nu];
    let a = pair.bra_atom;
    let b = pair.ket_atom;
    let rmu = system.atoms[a].position;
    let rnu = system.atoms[b].position
        + system
            .lattice
            .as_ref()
            .map(|lat| lat.translation(pair.offset))
            .unwrap_or_else(Vec3::zero);
    let (moments, d_bra, d_ket) = contracted_pair_with_derivatives(ao_mu, ao_nu, rmu, rnu);
    if moments.iter().map(|x| x.abs()).fold(0.0, f64::max) < 1.0e-18 {
        return Ok(());
    }
    let (h_pref, dhpref_bra, dhpref_ket) = h0_prefactor_derivatives_for_image_pair(
        &model.params,
        system,
        basis,
        mu,
        nu,
        pair.offset,
        &result.coordination_numbers,
    )?;
    let common_scalar = 0.5
        * (shell_scc_potential[pair.bra_shell]
            + shell_scc_potential[pair.ket_shell]
            + d4_shift[a]
            + d4_shift[b]
            + third_order_potential[pair.bra_shell]
            + third_order_potential[pair.ket_shell]);
    let spin_scalar = spin_shell_potentials
        .as_ref()
        .map(|v| 0.5 * (v[pair.bra_shell] + v[pair.ket_shell]))
        .unwrap_or(0.0);
    let diagonal_self = mu == nu && pair.offset == ImageOffset::origin();
    let h_overlap_coeff = if diagonal_self { 0.0 } else { h_pref };
    let aes_derivatives = if let Some(potentials) = aes {
        if std::env::var("GFN2_DIAG_BLOCH_AES_RESPONSE_FOCK_DERIV").is_ok() {
            let (_, d_rev_bra, d_rev_ket) =
                contracted_pair_with_derivatives(ao_nu, ao_mu, rnu, rmu);
            Some((
                kpoint_bloch_aes_fock_projection_derivative(potentials, a, b, &d_bra, &d_rev_ket),
                kpoint_bloch_aes_fock_projection_derivative(potentials, a, b, &d_ket, &d_rev_bra),
            ))
        } else {
            // Ket-referenced CAMM moments project with the ket atom `b`
            // (matches the fixed Gamma-convention CAMM); was bra atom `a`.
            Some((
                kpoint_density_multipole_projection_derivative(potentials, b, &d_bra),
                kpoint_density_multipole_projection_derivative(potentials, b, &d_ket),
            ))
        }
    } else {
        None
    };
    for ((contraction, grad), sigma) in contractions
        .iter()
        .zip(gradients.iter_mut())
        .zip(sigmas.iter_mut())
    {
        let p = contraction.density;
        let w = contraction.energy_weighted;
        if p.abs().max(w.abs()).max(contraction.spin_density.abs()) < 1.0e-18 {
            continue;
        }
        let prefactor_derivative_scale = if diagonal_self { 0.0 } else { p * moments[0] };
        let overlap_derivative_coeff =
            p * (h_overlap_coeff - common_scalar) + contraction.spin_density * spin_scalar - w;
        let mut d_bra_e =
            d_bra[0] * overlap_derivative_coeff + dhpref_bra * prefactor_derivative_scale;
        let mut d_ket_e =
            d_ket[0] * overlap_derivative_coeff + dhpref_ket * prefactor_derivative_scale;
        if let Some((aes_bra, aes_ket)) = aes_derivatives {
            d_bra_e -= aes_bra * p;
            d_ket_e -= aes_ket * p;
        }
        grad[a] += d_bra_e;
        grad[b] += d_ket_e;
        if compute_stress {
            add_kpoint_center_gradient_strain(sigma, rmu, d_bra_e);
            add_kpoint_center_gradient_strain(sigma, rnu, d_ket_e);
        }
    }
    Ok(())
}

fn complex_expectation(m: &ComplexMatrixBlock, c_re: &[f64], c_im: &[f64]) -> Result<f64> {
    Ok(complex_hermitian_diagonal_expectation(m, c_re, c_im)?
        .iter()
        .sum())
}

#[allow(clippy::too_many_arguments)]
fn kpoint_gradient_bands(
    system: &PeriodicSystem,
    basis: &BasisSet,
    kpoints: &[KPoint],
    image_integral_pairs: &[AoImageIntegralPair],
    coordination: &[f64],
    shell_scc_potential: &[f64],
    d4_shift: &[f64],
    aes: Option<&AesPotentials>,
    third_order_potential: &[f64],
    spin_shell_potentials: Option<&[f64]>,
    result: &ElectronicResult,
    options: &ElectronicOptions,
) -> Result<KPointGradientBands> {
    if let Some(spin_pot) = spin_shell_potentials {
        let mut alpha_points = Vec::with_capacity(kpoints.len());
        let mut beta_points = Vec::with_capacity(kpoints.len());
        let mut alpha_values = Vec::new();
        let mut beta_values = Vec::new();
        let mut weights = Vec::new();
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
                shell_scc_potential,
                Some(d4_shift),
                aes,
                third_order_potential,
            )?;
            let alpha_fock = spin_shifted_complex_fock(basis, &common, spin_pot, 1.0)?;
            let beta_fock = spin_shifted_complex_fock(basis, &common, spin_pot, -1.0)?;
            let s_real = realify_complex_hermitian(&common.overlap)?;
            let eig_alpha = lowdin_solve_generalized(
                &realify_complex_block(&alpha_fock)?,
                &s_real,
                options.eigen_tolerance,
            )?;
            let eig_beta = lowdin_solve_generalized(
                &realify_complex_block(&beta_fock)?,
                &s_real,
                options.eigen_tolerance,
            )?;
            let mut alpha_bands =
                compact_kpoint_bands(&eig_alpha.values, &eig_alpha.vectors, &s_real, basis.len())?;
            let mut beta_bands =
                compact_kpoint_bands(&eig_beta.values, &eig_beta.vectors, &s_real, basis.len())?;
            for band in &alpha_bands {
                alpha_values.push(band.energy);
                weights.push(kp.weight);
            }
            for band in &beta_bands {
                beta_values.push(band.energy);
            }
            alpha_points.push(KScfPoint {
                kpoint: kp,
                matrices: common.clone(),
                bands: std::mem::take(&mut alpha_bands),
            });
            beta_points.push(KScfPoint {
                kpoint: kp,
                matrices: common,
                bands: std::mem::take(&mut beta_bands),
            });
        }
        let occ_alpha = weighted_spin_channel_occupations(
            &alpha_values,
            &weights,
            result.n_alpha,
            options.electronic_temperature,
        )?;
        let occ_beta = weighted_spin_channel_occupations(
            &beta_values,
            &weights,
            result.n_beta,
            options.electronic_temperature,
        )?;
        assign_kpoint_band_occupations(&mut alpha_points, &occ_alpha.occupations)?;
        assign_kpoint_band_occupations(&mut beta_points, &occ_beta.occupations)?;
        Ok(KPointGradientBands {
            closed_or_common: alpha_points,
            beta: Some(beta_points),
        })
    } else {
        let mut points = Vec::with_capacity(kpoints.len());
        let mut eigenvalues = Vec::new();
        let mut weights = Vec::new();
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
                shell_scc_potential,
                Some(d4_shift),
                aes,
                third_order_potential,
            )?;
            let h_real = realify_complex_hermitian(&common.fock)?;
            let s_real = realify_complex_hermitian(&common.overlap)?;
            let eig = lowdin_solve_generalized(&h_real, &s_real, options.eigen_tolerance)?;
            let bands = compact_kpoint_bands(&eig.values, &eig.vectors, &s_real, basis.len())?;
            for band in &bands {
                eigenvalues.push(band.energy);
                weights.push(kp.weight);
            }
            points.push(KScfPoint {
                kpoint: kp,
                matrices: common,
                bands,
            });
        }
        let occ = spin_resolved_weighted_occupations(
            &eigenvalues,
            &weights,
            result.nelec,
            options.unpaired_electrons,
            options.multiplicity,
            options.electronic_temperature,
        )?;
        assign_kpoint_band_occupations(&mut points, &occ.occupations)?;
        Ok(KPointGradientBands {
            closed_or_common: points,
            beta: None,
        })
    }
}

fn realify_complex_block(m: &ComplexMatrixBlock) -> Result<Matrix> {
    realify_complex_hermitian(m)
}

fn assign_kpoint_band_occupations(points: &mut [KScfPoint], occupations: &[f64]) -> Result<()> {
    let nband = points.iter().map(|p| p.bands.len()).sum::<usize>();
    if nband != occupations.len() {
        return Err(Gfn2Error::InvalidInput(format!(
            "k-point occupation length mismatch: {nband} bands but {} occupations",
            occupations.len()
        )));
    }
    let mut level = 0usize;
    for point in points {
        for band in &mut point.bands {
            band.occupation = occupations[level];
            level += 1;
        }
    }
    Ok(())
}

fn kpoint_pair_density_energy(
    points: &[KScfPoint],
    mu: usize,
    nu: usize,
    offset: ImageOffset,
) -> (f64, f64) {
    let mut density = 0.0;
    let mut energy_weighted = 0.0;
    for point in points {
        let phase = kpoint_phase(point.kpoint, offset);
        let cp = phase.cos();
        let sp = phase.sin();
        for band in &point.bands {
            let wocc = point.kpoint.weight * band.occupation;
            if wocc.abs() <= 1.0e-14 {
                continue;
            }
            let re = band.coeff_re[mu] * band.coeff_re[nu] + band.coeff_im[mu] * band.coeff_im[nu];
            let im = band.coeff_re[mu] * band.coeff_im[nu] - band.coeff_im[mu] * band.coeff_re[nu];
            let phased = re * cp - im * sp;
            density += wocc * phased;
            energy_weighted += wocc * band.energy * phased;
        }
    }
    (density, energy_weighted)
}

fn kpoint_bloch_aes_fock_projection_derivative(
    aes: &AesPotentials,
    bra_atom: usize,
    ket_atom: usize,
    d_forward: &[Vec3; 10],
    d_reverse: &[Vec3; 10],
) -> Vec3 {
    d_forward[0] * (0.5 * (aes.scalar[bra_atom] + aes.scalar[ket_atom]))
        + (kpoint_density_moment_projection_derivative(aes, ket_atom, d_forward)
            + kpoint_density_moment_projection_derivative(aes, bra_atom, d_reverse))
            * 0.5
}

fn kpoint_density_multipole_projection_derivative(
    aes: &AesPotentials,
    atom: usize,
    d: &[Vec3; 10],
) -> Vec3 {
    aes.scalar[atom] * d[0] + kpoint_density_moment_projection_derivative(aes, atom, d)
}

fn kpoint_density_moment_projection_derivative(
    aes: &AesPotentials,
    atom: usize,
    d: &[Vec3; 10],
) -> Vec3 {
    let dip = aes.dipole[atom];
    let q = aes.quadrupole[atom];
    d[1] * dip.x
        + d[2] * dip.y
        + d[3] * dip.z
        + d[4] * q.xx
        + d[5] * q.xy
        + d[6] * q.yy
        + d[7] * q.xz
        + d[8] * q.yz
        + d[9] * q.zz
}

fn h0_prefactor_derivatives_for_image_pair(
    params: &Gfn2Parameters,
    system: &PeriodicSystem,
    basis: &BasisSet,
    mu: usize,
    nu: usize,
    offset: ImageOffset,
    cn: &[f64],
) -> Result<(f64, Vec3, Vec3)> {
    if mu == nu && offset == ImageOffset::origin() {
        return Ok((basis.aos[mu].hdiag_ha, Vec3::zero(), Vec3::zero()));
    }
    let si = basis.shell_of_ao(mu);
    let sj = basis.shell_of_ao(nu);
    let k = h0_scaling(
        params,
        si.atom_index,
        si.z,
        sj.atom_index,
        sj.z,
        si.angular,
        sj.angular,
        si.is_valence,
        sj.is_valence,
    )?;
    let hii = kpoint_ao_hdiag_with_cn(&basis.aos[mu], cn);
    let hjj = kpoint_ao_hdiag_with_cn(&basis.aos[nu], cn);
    let zeta_scale = slater_exponent_scale(si.slater, sj.slater);
    let (poly, dpoly_bra, dpoly_ket) = shell_poly_factor_with_offset_derivative(
        params,
        system,
        si.atom_index,
        sj.atom_index,
        si.z,
        sj.z,
        si.poly_raw,
        sj.poly_raw,
        offset,
    )?;
    let base = 0.5 * k * (hii + hjj) * zeta_scale;
    Ok((base * poly, dpoly_bra * base, dpoly_ket * base))
}

fn kpoint_ao_hdiag_with_cn(ao: &crate::basis::AOBasisFunction, cn: &[f64]) -> f64 {
    let c = cn.get(ao.atom_index).copied().unwrap_or(0.0);
    let kcn_ev = 0.1 * ao.kcn_raw.unwrap_or(0.0);
    ao.hdiag_ha - kcn_ev * c * EV_TO_HARTREE
}

#[allow(clippy::too_many_arguments)]
fn shell_poly_factor_with_offset_derivative(
    params: &crate::params::Gfn2Parameters,
    system: &PeriodicSystem,
    ai: usize,
    aj: usize,
    zi: u8,
    zj: u8,
    pi: Option<f64>,
    pj: Option<f64>,
    offset: ImageOffset,
) -> Result<(f64, Vec3, Vec3)> {
    let ipoly = pi.unwrap_or(0.0);
    let jpoly = pj.unwrap_or(0.0);
    if ipoly == 0.0 && jpoly == 0.0 {
        return Ok((1.0, Vec3::zero(), Vec3::zero()));
    }
    let translation = system
        .lattice
        .as_ref()
        .map(|lat| lat.translation(offset))
        .unwrap_or_else(Vec3::zero);
    let dr = system.atoms[aj].position + translation - system.atoms[ai].position;
    let r = dr.norm();
    if r <= DIST_EPS {
        return Ok((1.0, Vec3::zero(), Vec3::zero()));
    }
    // Per-atom `atom.arad` overlay when installed, else the table.
    let rr = params.poly_radius_for_atom(ai, zi)? + params.poly_radius_for_atom(aj, zj)?;
    let scaled = (r / rr).max(0.0).sqrt();
    let fi = 1.0 + 0.01 * ipoly * scaled;
    let fj = 1.0 + 0.01 * jpoly * scaled;
    let poly = fi * fj;
    let dscaled_dr = 0.5 / (rr * scaled.max(1.0e-16));
    let dpoly_dr = (0.01 * ipoly * fj + 0.01 * jpoly * fi) * dscaled_dr;
    let u = dr / r;
    Ok((poly, u * (-dpoly_dr), u * dpoly_dr))
}

fn kpoint_cn_dependent_h0_gradient_stress<F>(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    result: &ElectronicResult,
    options: &ElectronicOptions,
    image_integral_pairs: &[AoImageIntegralPair],
    pair_contraction: &F,
    compute_stress: bool,
) -> Result<KPointPulayGradientStress>
where
    F: Fn(usize, usize, ImageOffset) -> KPointPairContraction + ?Sized,
{
    if !options.enable_cn_hamiltonian {
        return Ok(KPointPulayGradientStress {
            gradient: vec![Vec3::zero(); system.atoms.len()],
            stress: [[0.0; 3]; 3],
        });
    }
    let basis = &result.basis;
    let mut denergy_dcn = vec![0.0_f64; system.atoms.len()];
    for pair in image_integral_pairs {
        let mu = pair.mu;
        let nu = pair.nu;
        let p = pair_contraction(mu, nu, pair.offset).density;
        if p.abs() < 1.0e-18 {
            continue;
        }
        if mu == nu && pair.offset == ImageOffset::origin() {
            let dh = -0.1 * basis.aos[mu].kcn_raw.unwrap_or(0.0) * EV_TO_HARTREE;
            denergy_dcn[pair.bra_atom] += p * dh;
            continue;
        }
        let overlap = pair.moments[0];
        if overlap.abs() < 1.0e-18 {
            continue;
        }
        let si = basis.shell_of_ao(mu);
        let sj = basis.shell_of_ao(nu);
        let k = h0_scaling(
            &model.params,
            si.atom_index,
            si.z,
            sj.atom_index,
            sj.z,
            si.angular,
            sj.angular,
            si.is_valence,
            sj.is_valence,
        )?;
        let zeta_scale = slater_exponent_scale(si.slater, sj.slater);
        let (poly, _, _) = shell_poly_factor_with_offset_derivative(
            &model.params,
            system,
            si.atom_index,
            sj.atom_index,
            si.z,
            sj.z,
            si.poly_raw,
            sj.poly_raw,
            pair.offset,
        )?;
        let coeff = p * overlap * 0.5 * k * zeta_scale * poly;
        let dhi = -0.1 * basis.aos[mu].kcn_raw.unwrap_or(0.0) * EV_TO_HARTREE;
        let dhj = -0.1 * basis.aos[nu].kcn_raw.unwrap_or(0.0) * EV_TO_HARTREE;
        denergy_dcn[pair.bra_atom] += coeff * dhi;
        denergy_dcn[pair.ket_atom] += coeff * dhj;
    }
    let cn_deriv = crate::coordination::coordination_with_derivatives_and_radii(
        system,
        CoordinationOptions {
            cutoff: options.coordination_cutoff.max(model.cutoffs.coordination),
            smooth_width: options.coordination_smoothing.max(0.0),
            steepness: 16.0,
        },
        &crate::coordination::cn_radii_for_system(&model.params, system)?,
    )?;
    let mut grad = vec![Vec3::zero(); system.atoms.len()];
    let mut sigma = [[0.0_f64; 3]; 3];
    for pair in &cn_deriv.pairs {
        let r = pair.r_ij.norm();
        if r <= DIST_EPS {
            continue;
        }
        let de_dr = (denergy_dcn[pair.i] + denergy_dcn[pair.j]) * pair.dcn_dr;
        let g_j = pair.r_ij * (de_dr / r);
        if pair.i != pair.j {
            grad[pair.i] -= g_j;
            grad[pair.j] += g_j;
        }
        if compute_stress {
            add_kpoint_pair_strain(&mut sigma, pair.r_ij, g_j);
        }
    }
    Ok(KPointPulayGradientStress {
        gradient: grad,
        stress: if compute_stress {
            kpoint_virial_to_stress(system, sigma)
        } else {
            [[0.0; 3]; 3]
        },
    })
}

fn kpoint_cn_dependent_h0_gradients_stress_for_responses(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    result: &ElectronicResult,
    options: &ElectronicOptions,
    image_integral_pairs: &[AoImageIntegralPair],
    responses: &[KPointAoResponse],
    compute_stress: bool,
) -> Result<Vec<KPointPulayGradientStress>> {
    let nresp = responses.len();
    let natoms = system.atoms.len();
    if !options.enable_cn_hamiltonian {
        return Ok((0..nresp)
            .map(|_| KPointPulayGradientStress {
                gradient: vec![Vec3::zero(); natoms],
                stress: [[0.0; 3]; 3],
            })
            .collect());
    }
    let basis = &result.basis;
    let mut denergy_dcn = vec![vec![0.0_f64; natoms]; nresp];
    for pair in image_integral_pairs {
        let mu = pair.mu;
        let nu = pair.nu;
        let densities = responses
            .iter()
            .map(|response| response.pair_contraction(mu, nu, pair.offset).density)
            .collect::<Vec<_>>();
        if densities.iter().all(|p| p.abs() < 1.0e-18) {
            continue;
        }
        if mu == nu && pair.offset == ImageOffset::origin() {
            let dh = -0.1 * basis.aos[mu].kcn_raw.unwrap_or(0.0) * EV_TO_HARTREE;
            for (response_dcn, p) in denergy_dcn.iter_mut().zip(densities.iter()) {
                if p.abs() >= 1.0e-18 {
                    response_dcn[pair.bra_atom] += p * dh;
                }
            }
            continue;
        }
        let overlap = pair.moments[0];
        if overlap.abs() < 1.0e-18 {
            continue;
        }
        let si = basis.shell_of_ao(mu);
        let sj = basis.shell_of_ao(nu);
        let k = h0_scaling(
            &model.params,
            si.atom_index,
            si.z,
            sj.atom_index,
            sj.z,
            si.angular,
            sj.angular,
            si.is_valence,
            sj.is_valence,
        )?;
        let zeta_scale = slater_exponent_scale(si.slater, sj.slater);
        let (poly, _, _) = shell_poly_factor_with_offset_derivative(
            &model.params,
            system,
            si.atom_index,
            sj.atom_index,
            si.z,
            sj.z,
            si.poly_raw,
            sj.poly_raw,
            pair.offset,
        )?;
        let coeff_base = overlap * 0.5 * k * zeta_scale * poly;
        let dhi = -0.1 * basis.aos[mu].kcn_raw.unwrap_or(0.0) * EV_TO_HARTREE;
        let dhj = -0.1 * basis.aos[nu].kcn_raw.unwrap_or(0.0) * EV_TO_HARTREE;
        for (response_dcn, p) in denergy_dcn.iter_mut().zip(densities.iter()) {
            if p.abs() < 1.0e-18 {
                continue;
            }
            let coeff = p * coeff_base;
            response_dcn[pair.bra_atom] += coeff * dhi;
            response_dcn[pair.ket_atom] += coeff * dhj;
        }
    }
    let cn_deriv = crate::coordination::coordination_with_derivatives_and_radii(
        system,
        CoordinationOptions {
            cutoff: options.coordination_cutoff.max(model.cutoffs.coordination),
            smooth_width: options.coordination_smoothing.max(0.0),
            steepness: 16.0,
        },
        &crate::coordination::cn_radii_for_system(&model.params, system)?,
    )?;
    let mut out = Vec::with_capacity(nresp);
    for response_dcn in denergy_dcn {
        let mut grad = vec![Vec3::zero(); natoms];
        let mut sigma = [[0.0_f64; 3]; 3];
        for pair in &cn_deriv.pairs {
            let r = pair.r_ij.norm();
            if r <= DIST_EPS {
                continue;
            }
            let de_dr = (response_dcn[pair.i] + response_dcn[pair.j]) * pair.dcn_dr;
            let g_j = pair.r_ij * (de_dr / r);
            if pair.i != pair.j {
                grad[pair.i] -= g_j;
                grad[pair.j] += g_j;
            }
            if compute_stress {
                add_kpoint_pair_strain(&mut sigma, pair.r_ij, g_j);
            }
        }
        // CN-H0 chain at weight 1: the response densities handed in here are
        // already spin-summed (like the Gamma path), so the per-atom dE/dCN
        // accumulated above is the complete CN potential of the response
        // density. A historical x2 "spin-summed response convention" here
        // double-counted the fold and left the k-point relaxed analytic
        // Hessian ~1.4e-3 Eh/bohr^2 off its gradient FD (H2, kgrid [2,1,1]);
        // weight 1 lands it at the same 7.6e-9 FD floor as the Gamma cell —
        // mirroring the identical factor-of-2 bug fixed in the Gamma
        // `DensityResponsePulayContext::contract`.
        out.push(KPointPulayGradientStress {
            gradient: grad,
            stress: if compute_stress {
                kpoint_virial_to_stress(system, sigma)
            } else {
                [[0.0; 3]; 3]
            },
        });
    }
    Ok(out)
}

fn add_kpoint_matrix(dst: &mut [[f64; 3]; 3], src: &[[f64; 3]; 3]) {
    for a in 0..3 {
        for b in 0..3 {
            dst[a][b] += src[a][b];
        }
    }
}

fn add_kpoint_center_gradient_strain(sigma: &mut [[f64; 3]; 3], center: Vec3, grad: Vec3) {
    let r = center.to_array();
    let g = grad.to_array();
    for a in 0..3 {
        for b in 0..3 {
            sigma[a][b] += r[a] * g[b];
        }
    }
}

fn add_kpoint_pair_strain(sigma: &mut [[f64; 3]; 3], dr: Vec3, grad_j: Vec3) {
    let r = dr.to_array();
    let g = grad_j.to_array();
    for a in 0..3 {
        for b in 0..3 {
            sigma[a][b] += r[a] * g[b];
        }
    }
}

fn kpoint_stress_to_strain(system: &PeriodicSystem, stress: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let Some(lattice) = system.lattice.as_ref() else {
        return [[0.0; 3]; 3];
    };
    let volume = lattice.volume();
    let mut sigma = [[0.0_f64; 3]; 3];
    for a in 0..3 {
        for b in 0..3 {
            sigma[a][b] = stress[a][b] * volume;
        }
    }
    sigma
}

fn kpoint_virial_to_stress(system: &PeriodicSystem, virial: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let Some(lattice) = system.lattice.as_ref() else {
        return [[0.0; 3]; 3];
    };
    let volume = lattice.volume().max(1.0e-30);
    let mut stress = [[0.0_f64; 3]; 3];
    for a in 0..3 {
        for b in 0..3 {
            stress[a][b] = virial[a][b] / volume;
        }
    }
    stress
}

fn complex_hermitian_diagonal_expectation(
    m: &ComplexMatrixBlock,
    c_re: &[f64],
    c_im: &[f64],
) -> Result<Vec<f64>> {
    if c_re.len() != c_im.len()
        || m.re.rows() != c_re.len()
        || m.re.cols() != c_re.len()
        || m.im.rows() != c_re.len()
        || m.im.cols() != c_re.len()
    {
        return Err(Gfn2Error::InvalidInput(
            "complex Hermitian expectation dimension mismatch".to_string(),
        ));
    }
    let re_re = matrix_vector_product(&m.re, c_re)?;
    let im_im = matrix_vector_product(&m.im, c_im)?;
    let re_im = matrix_vector_product(&m.re, c_im)?;
    let im_re = matrix_vector_product(&m.im, c_re)?;
    let mut out = Vec::with_capacity(c_re.len());
    for i in 0..c_re.len() {
        let u_re = re_re[i] - im_im[i];
        let u_im = re_im[i] + im_re[i];
        out.push(c_re[i] * u_re + c_im[i] * u_im);
    }
    Ok(out)
}

fn kpoint_phase(kpoint: KPoint, offset: ImageOffset) -> f64 {
    2.0 * PI
        * (kpoint.fractional[0] * offset.n[0] as f64
            + kpoint.fractional[1] * offset.n[1] as f64
            + kpoint.fractional[2] * offset.n[2] as f64)
}

/// Complex (k-point) analogue of [`apply_mo_level_shift`].  Adds
/// `shift * sum_b (1 - f_b) (S c_b)(S c_b)^dagger` to the per-k Fock, raising
/// empty/virtual bands and lowering filled ones (factor `1 - f`, `f` in `[0, 2]`)
/// to widen the gap and damp charge sloshing in small-gap / metallic k-point
/// references.  `bands` are the previous iteration's complex orbitals at this
/// k-point.  The added term is Hermitian, so the shifted Fock realifies and
/// diagonalizes exactly as before, and the converged density (shift -> 0) is
/// unchanged.
fn apply_complex_mo_level_shift(
    fock: &mut ComplexMatrixBlock,
    overlap: &ComplexMatrixBlock,
    bands: &[KScfBand],
    shift: f64,
) -> Result<()> {
    if shift <= 0.0 || bands.is_empty() {
        return Ok(());
    }
    let n = fock.re.rows();
    let mut sc_re = vec![0.0_f64; n];
    let mut sc_im = vec![0.0_f64; n];
    for band in bands {
        if band.coeff_re.len() != n || band.coeff_im.len() != n {
            return Err(Gfn2Error::InvalidInput(
                "k-point level-shift coefficient dimension mismatch".to_string(),
            ));
        }
        let weight = shift * (1.0 - band.occupation);
        if weight.abs() <= 1.0e-30 {
            continue;
        }
        // sc = S c_b  (complex matrix-vector product).
        for mu in 0..n {
            let mut re = 0.0;
            let mut im = 0.0;
            for nu in 0..n {
                re += overlap.re[(mu, nu)] * band.coeff_re[nu]
                    - overlap.im[(mu, nu)] * band.coeff_im[nu];
                im += overlap.re[(mu, nu)] * band.coeff_im[nu]
                    + overlap.im[(mu, nu)] * band.coeff_re[nu];
            }
            sc_re[mu] = re;
            sc_im[mu] = im;
        }
        // fock += weight * sc sc^dagger.
        for mu in 0..n {
            for nu in 0..n {
                fock.re[(mu, nu)] += weight * (sc_re[mu] * sc_re[nu] + sc_im[mu] * sc_im[nu]);
                fock.im[(mu, nu)] += weight * (sc_im[mu] * sc_re[nu] - sc_re[mu] * sc_im[nu]);
            }
        }
    }
    Ok(())
}
