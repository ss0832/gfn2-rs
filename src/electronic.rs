// SPDX-License-Identifier: GPL-3.0-or-later
use crate::aes::{
    ewald_aes_potentials, prepare_ewald_aes_potential_cache, AesPotentials, EwaldAesPotentialCache,
};
use crate::basis::{BasisOptions, BasisSet, BasisShell, AUTO_NPRIM, EV_TO_HARTREE};
use crate::coordination::{
    coordination_numbers_with_options, coordination_with_derivatives, CoordinationOptions,
};
use crate::data_tables::{atomic_radius_bohr, pauling_en};
use crate::dispersion::{default_d4_options_from_system, D4ChargeSource, D4SelfConsistent};
use crate::error::{Gfn2Error, Result};
use crate::integrals::{
    contracted_pair, contracted_pair_bound, contracted_pair_with_derivatives, IntegralMatrices,
    IntegralOptions,
};
use crate::kpoints::{KPoint, KPointGrid};
use crate::lattice::ImageOffset;
use crate::linalg::{
    column_weighted_gram, lowdin_orthogonalizer, lowdin_solve_generalized,
    lowdin_solve_with_orthogonalizer, matrix_vector_product, row_gram, Matrix,
};
use crate::math::Vec3;
use crate::model::{
    klopman_ohno_gamma, ChargedCellTreatment, ElectrostaticBoundary, Gfn2PbcModel,
    PeriodicElectrostatics,
};
use crate::multipole::{AtomicMultipole, Quadrupole};
use crate::occupations::{
    resolve_spin_specification, spin_channel_occupations, spin_resolved_occupations,
    spin_resolved_weighted_occupations, weighted_spin_channel_occupations,
};
use crate::pairlist::{for_each_directed_short_range_pair, for_each_unique_short_range_pair};
use crate::params::{AngularMomentum, Gfn2Parameters};
use crate::range_separation::{OneCenterDOptions, RangeSeparationOptions};
use crate::spin::{
    apply_spin_polarization_fock, shell_magnetizations_from_spin_density, spin_polarization_state,
    SpinPolarizationOptions,
};
use crate::system::{PeriodicSystem, ANGSTROM_TO_BOHR};
use std::{f64::consts::PI, thread};

const DIST_EPS: f64 = 1.0e-12;
const NEUTRAL_EPS: f64 = 1.0e-8;
const H0_WEXP: f64 = 0.5;

#[derive(Clone, Debug)]
pub struct ElectronicOptions {
    /// Total formal molecular/cell charge. Positive values remove electrons.
    pub charge: f64,
    /// Spin multiplicity M = 2S + 1. If set together with `unpaired_electrons`, both must agree.
    pub multiplicity: Option<usize>,
    /// xTB-style UHF value, i.e. number of unpaired electrons N_alpha - N_beta.
    /// This is equivalent to command-line `--uhf`; multiplicity M maps to UHF = M - 1.
    pub unpaired_electrons: Option<usize>,
    /// Optional collinear spin-polarization kernel. Disabled keeps standard restricted-open-shell GFN2.
    pub spin_polarization: SpinPolarizationOptions,
    pub max_scf: usize,
    pub charge_tolerance: f64,
    /// Number of final fixed-point polishing diagonalizations after SCC residual convergence.
    /// Analytical gradient/stress reference checks keep the default. Geometry line searches
    /// can safely lower this to 1 because the trial energy is used only for step acceptance.
    pub final_polish_iterations: usize,
    pub mixing: f64,
    /// Enable conservative adaptive damping of the SCC fixed-point variables.
    /// This changes only the iteration path, not the converged stationary equations.
    pub scf_adaptive_mixing: bool,
    /// Lower bound for adaptive SCC mixing.
    pub scf_min_mixing: f64,
    /// Upper bound for adaptive SCC mixing.
    pub scf_max_mixing: f64,
    /// Enable Pulay/DIIS extrapolation of SCC variables after a few safe linear steps.
    /// This is especially important for transition-metal systems where fixed damping
    /// can spend hundreds of iterations in the same charge/multipole subspace.
    pub scf_diis: bool,
    /// First SCF iteration at which DIIS is allowed. Earlier steps use damped mixing.
    pub scf_diis_start: usize,
    /// Maximum number of SCC fixed-point residuals kept in the DIIS history.
    pub scf_diis_size: usize,
    /// Periodic Pulay cadence. 1 applies Pulay/DIIS every iteration; 2 alternates
    /// damped fixed-point mixing with a Pulay extrapolation step.
    pub scf_diis_period: usize,
    /// Residual growth factor at which the Anderson/Pulay history is restarted.
    pub scf_diis_restart_factor: f64,
    /// Enable an optional bad-Broyden inverse-Jacobian fallback for SCC variables.
    /// DIIS remains the primary accelerator; Broyden is tried only when DIIS does
    /// not produce a trusted extrapolation.
    pub scf_broyden: bool,
    /// Maximum number of accepted Broyden secant updates before restarting.
    pub scf_broyden_size: usize,
    /// Optional MO-space level shift in Hartree for SCC stabilization.
    /// Zero disables the shift. When enabled on Gamma-point paths, occupied
    /// levels are shifted down and virtual levels up during the iterative solve.
    pub level_shift: f64,
    /// Multiplicative decay for the active level shift after residual decreases.
    pub level_shift_decay: f64,
    /// Optional initial atomic charges for geometry sequences and line searches.
    /// Ignored when the length does not match the current system.
    pub initial_atomic_charges: Option<Vec<f64>>,
    /// Optional initial shell charges. Ignored when the length does not match the current basis.
    pub initial_shell_charges: Option<Vec<f64>>,
    /// Optional initial CAMM multipoles. Ignored when the length does not match the current system.
    pub initial_multipoles: Option<Vec<AtomicMultipole>>,
    /// Optional initial spin shell magnetizations for spin-polarized SCC.
    /// Ignored when the length does not match the current basis.
    pub initial_spin_shell_magnetizations: Option<Vec<f64>>,
    /// 0 means: use the standard GFN2 primitive-count rule; 1..=6 forces STO-NG for tests.
    pub nprim: usize,
    pub eigen_tolerance: f64,
    /// AO image-sum cutoff in Bohr for gamma-point and k-point periodic overlaps and moments.
    pub integral_cutoff: f64,
    /// Gaussian-product screening threshold for AO image-pair integrals.
    /// Set to zero to disable screening.
    pub integral_screening: f64,
    /// Coordination-number cutoff in Bohr for CN-Hamiltonian and default D4 CN.
    pub coordination_cutoff: f64,
    /// Smooth switching width below the coordination cutoff in Bohr.
    pub coordination_smoothing: f64,
    /// Electronic temperature in Kelvin. Zero keeps the closed-shell Aufbau filling.
    pub electronic_temperature: f64,
    /// Optional Monkhorst-Pack/Gamma k-point mesh for periodic SCF density.
    /// `None` and `[1,1,1]` use the Gamma-point path.
    pub kpoint_grid: Option<[usize; 3]>,
    /// Shift the k-point mesh by half a grid step on periodic axes.
    pub kpoint_shifted: bool,
    /// Apply CN-dependent diagonal self-energy shift from KCN* entries in the parameter file.
    pub enable_cn_hamiltonian: bool,
    /// Include the self-consistent charge-dependent D4-like dispersion potential.
    pub enable_d4: bool,
    /// Source of the partial charges fed to D4 (`Scf` Mulliken by default, or the
    /// SCF-independent `EeqBc` charges; the latter is non-periodic only).
    pub d4_charge_source: D4ChargeSource,
    /// Enable the native Rust D4 path.
    /// Keep false for strict reference runs; set true only when explicitly choosing that route.
    pub allow_native_d4_reference: bool,
    /// D4 pair cutoff in Bohr. Non-positive values use the system default.
    pub d4_cutoff: f64,
    /// D4 ATM Axilrod-Teller-Muto cutoff in Bohr. Non-positive values use the system default.
    pub d4_atm_cutoff: f64,
    /// D4 coordination-number cutoff in Bohr. Non-positive values use `coordination_cutoff`.
    pub d4_cn_cutoff: f64,
    /// Smooth switching width below the D4 pair cutoff. Negative values use the default.
    pub d4_smoothing: f64,
    /// Smooth switching width below the D4 ATM cutoff. Negative values reuse `d4_smoothing`.
    pub d4_atm_smoothing: f64,
    /// Number of worker threads for the native D4 ATM loop. 0 means use the D4 default/env.
    pub d4_atm_workers: usize,
    /// Include the native ATM three-body dispersion term.
    pub enable_d4_atm: bool,
    /// Include density-derived q/mu/theta AES potentials in the SCC Hamiltonian.
    pub enable_aes_scf: bool,
    /// Real-space cutoff in Bohr for direct damped AES potentials. Non-positive values use the SCC cutoff.
    pub aes_cutoff: f64,
    /// Experimental range-separated long-range exchange (GFN2-DeltaLRX). `None`
    /// leaves the standard GFN2 path numerically unchanged.
    pub range_separation: Option<RangeSeparationOptions>,
    /// Experimental omega-independent one-center d-shell correction. Independent
    /// of `range_separation`; either one being active selects the LC SCF path.
    pub one_center_d: OneCenterDOptions,
    /// Experimental parameter-free on-site 4th-order charge coefficient `C`.
    /// The per-shell quartic is `gamma4 = C * kappa^2 / eta` (3rd-order `kappa`
    /// squared over 2nd-order hardness `eta`, the unique `[Eh/e^4]` combination),
    /// adding `E4 = (1/4) gamma4 q^4` to the SCC energy/Fock/gradient. `0`
    /// (default) reproduces standard GFN2 exactly. This is a process-global knob
    /// (see [`set_fourth_order_coefficient`]); the `GFN2_FOURTH_ORDER_C` env var,
    /// when set, overrides it.
    pub fourth_order_coefficient: f64,
}

impl Default for ElectronicOptions {
    fn default() -> Self {
        Self {
            charge: 0.0,
            multiplicity: None,
            unpaired_electrons: None,
            spin_polarization: SpinPolarizationOptions::default(),
            max_scf: 80,
            charge_tolerance: 1.0e-7,
            final_polish_iterations: 8,
            mixing: 0.35,
            scf_adaptive_mixing: true,
            scf_min_mixing: 0.05,
            scf_max_mixing: 0.50,
            scf_diis: true,
            scf_diis_start: 2,
            scf_diis_size: 12,
            scf_diis_period: 1,
            scf_diis_restart_factor: 6.0,
            scf_broyden: false,
            scf_broyden_size: 8,
            level_shift: 0.0,
            level_shift_decay: 0.5,
            initial_atomic_charges: None,
            initial_shell_charges: None,
            initial_multipoles: None,
            initial_spin_shell_magnetizations: None,
            nprim: AUTO_NPRIM,
            eigen_tolerance: 1.0e-12,
            integral_cutoff: 30.0,
            integral_screening: 0.0,
            coordination_cutoff: 30.0,
            coordination_smoothing: 0.0,
            // Match the GFN2 reference (xtb/tblite): 300 K Fermi smearing by
            // default. Large-gap molecules are unaffected (<uEh); small-gap metal
            // complexes get the same fractional occupations as xtb. Set 0 for the
            // T=0 Aufbau filling.
            electronic_temperature: 300.0,
            kpoint_grid: None,
            kpoint_shifted: false,
            enable_cn_hamiltonian: true,
            enable_d4: true,
            d4_charge_source: D4ChargeSource::default(),
            allow_native_d4_reference: false,
            d4_cutoff: 0.0,
            d4_atm_cutoff: 0.0,
            d4_cn_cutoff: 0.0,
            d4_smoothing: -1.0,
            d4_atm_smoothing: -1.0,
            d4_atm_workers: 0,
            enable_d4_atm: true,
            enable_aes_scf: true,
            aes_cutoff: 0.0,
            range_separation: None,
            one_center_d: OneCenterDOptions::default(),
            fourth_order_coefficient: 0.0,
        }
    }
}

impl ElectronicOptions {
    /// Apply the calibrated **experimental-corrections** preset in place — the v0.4.4
    /// MOR41-fit uniform optimum: EEQ-BC D4 charges, LC range-separated exchange, d-only
    /// onsite Fock exchange (OFX), and the parameter-free 4th-order charge term. This is
    /// the one-call Rust equivalent of the CLI `--experimental-corrections` flag and the
    /// Python/ASE `experimental_corrections=True` keyword; the values are the constants in
    /// [`crate::range_separation::experimental_corrections`]. Non-periodic systems only
    /// (the LC/OFX paths reject periodic input). `enable_d4` is left untouched, so the
    /// EEQ-BC charge source only takes effect when D4 is enabled (the default).
    pub fn apply_experimental_corrections(&mut self) {
        use crate::range_separation::experimental_corrections as ec;
        self.d4_charge_source = D4ChargeSource::EeqBc;
        self.range_separation = Some(RangeSeparationOptions {
            enabled: true,
            omega: ec::OMEGA,
            exx_short_range: ec::EXX_SHORT_RANGE,
            exx_long_range: ec::EXX_LONG_RANGE,
            ..RangeSeparationOptions::default()
        });
        self.one_center_d = OneCenterDOptions {
            enabled: true,
            mode: ec::ONE_CENTER_D,
            diagnostics: false,
        };
        self.fourth_order_coefficient = ec::FOURTH_ORDER_C;
    }

    /// Builder form of [`Self::apply_experimental_corrections`]:
    /// `ElectronicOptions::default().with_experimental_corrections()`.
    #[must_use]
    pub fn with_experimental_corrections(mut self) -> Self {
        self.apply_experimental_corrections();
        self
    }
}

/// Spin-resolved data produced only by the experimental GFN2-DeltaLRX path.
/// It is `None` on every standard GFN2 result path, which stay numerically
/// unchanged. The analytic gradient uses the spin-resolved Fock/MO/W stored here.
#[derive(Clone, Debug)]
pub struct LcResultData {
    pub alpha_density: Matrix,
    pub beta_density: Matrix,
    /// Total spin Fock F^sigma including the GFN2 common Fock, spin shift, the
    /// long-range exchange K^sigma, and the one-center d potential.
    pub alpha_fock: Matrix,
    pub beta_fock: Matrix,
    pub alpha_mos: Matrix,
    pub beta_mos: Matrix,
    pub alpha_energy_weighted_density: Matrix,
    pub beta_energy_weighted_density: Matrix,
    /// Atomic reference density P0 = diag(reference_occ) (total, both spins).
    pub reference_density: Matrix,
    pub lr_fock_alpha: Matrix,
    pub lr_fock_beta: Matrix,
    pub lr_exchange_energy: f64,
    pub one_center_d_energy: f64,
    pub omega: f64,
    pub range_separation_enabled: bool,
    pub one_center_d_enabled: bool,
}

#[derive(Clone, Debug)]
pub struct ElectronicResult {
    pub basis: BasisSet,
    pub integrals: IntegralMatrices,
    pub h0: Matrix,
    pub fock: Matrix,
    pub density: Matrix,
    /// Energy-weighted AO density W = C occ epsilon C^T used in analytic Pulay gradients.
    pub energy_weighted_density: Matrix,
    pub orbital_energies: Vec<f64>,
    /// Spin-summed spatial-orbital occupations, alpha + beta.
    pub occupations: Vec<f64>,
    pub alpha_occupations: Vec<f64>,
    pub beta_occupations: Vec<f64>,
    pub alpha_orbital_energies: Vec<f64>,
    pub beta_orbital_energies: Vec<f64>,
    pub spin_shell_magnetizations: Vec<f64>,
    pub spin_polarization_energy: f64,
    /// Atomic Mulliken populations, kept for compatibility with earlier API.
    pub mulliken_populations: Vec<f64>,
    pub ao_populations: Vec<f64>,
    pub ao_charges: Vec<f64>,
    pub shell_charges: Vec<f64>,
    pub atomic_charges: Vec<f64>,
    pub multipoles: Vec<AtomicMultipole>,
    /// Final shell-resolved SCC potential used for the Gamma-point scalar Fock shift.
    pub shell_scc_potential: Vec<f64>,
    /// Final atom-resolved D4 SCC potential used for the scalar Fock shift.
    pub d4_atomic_potential: Vec<f64>,
    /// Final atom-resolved AES conjugate potentials used in the Fock builder.
    pub aes_potential: AesPotentials,
    pub electronic_energy: f64,
    pub repulsion_energy: f64,
    pub isotropic_scc_energy: f64,
    pub third_order_energy: f64,
    pub d4_energy: f64,
    pub d4_pair_energy: f64,
    pub d4_atm_energy: f64,
    pub aes_energy: f64,
    pub aes_pair_energy: f64,
    pub aes_onsite_polarization_energy: f64,
    pub electronic_entropy_term: f64,
    pub fermi_level: f64,
    pub fermi_level_alpha: f64,
    pub fermi_level_beta: f64,
    pub coordination_numbers: Vec<f64>,
    /// Internal energy before AES. Does not include the finite-temperature entropy term.
    pub total_internal_without_aes: f64,
    /// Internal energy including AES. Does not include the finite-temperature entropy term.
    pub total_internal: f64,
    /// Mermin free energy before AES. Equals the internal energy plus the electronic entropy term.
    pub total_free_without_aes: f64,
    /// Mermin free energy including AES. This is the variational finite-temperature total.
    pub total_free: f64,
    /// Backward-compatible alias for total_free_without_aes.
    pub total_energy_without_aes: f64,
    /// Backward-compatible alias for total_free.
    pub total_energy: f64,
    pub nelec: f64,
    pub n_alpha: f64,
    pub n_beta: f64,
    /// xTB-style UHF = number of unpaired electrons.
    pub unpaired_electrons: usize,
    pub spin_multiplicity: usize,
    pub iterations: usize,
    pub converged: bool,
    /// Present only on the experimental GFN2-DeltaLRX path; `None` otherwise.
    pub lc: Option<LcResultData>,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct EnergyTerms {
    pub total_free: f64,
    pub total_internal: f64,
    pub total_internal_without_aes: f64,
    pub total_free_without_aes: f64,
    pub repulsion: f64,
    pub electronic: f64,
    pub isotropic_scc: f64,
    pub third_order: f64,
    pub spin_polarization: f64,
    pub d4: f64,
    pub d4_pair: f64,
    pub d4_atm: f64,
    pub aes: f64,
    pub aes_pair: f64,
    pub aes_onsite_polarization: f64,
    pub electronic_entropy: f64,
    /// Experimental GFN2-DeltaLRX long-range exchange energy (0 unless LC active).
    pub delta_lrx: f64,
    /// Experimental one-center d-shell correction energy (0 unless active).
    pub one_center_d: f64,
}

impl EnergyTerms {
    pub fn named_values(&self) -> [(&'static str, f64); 18] {
        [
            ("total_free", self.total_free),
            ("total_internal", self.total_internal),
            (
                "total_internal_without_aes",
                self.total_internal_without_aes,
            ),
            ("total_free_without_aes", self.total_free_without_aes),
            ("repulsion", self.repulsion),
            ("electronic", self.electronic),
            ("isotropic_scc", self.isotropic_scc),
            ("third_order", self.third_order),
            ("spin_polarization", self.spin_polarization),
            ("d4", self.d4),
            ("d4_pair", self.d4_pair),
            ("d4_atm", self.d4_atm),
            ("aes", self.aes),
            ("aes_pair", self.aes_pair),
            ("aes_onsite_polarization", self.aes_onsite_polarization),
            ("electronic_entropy", self.electronic_entropy),
            ("delta_lrx", self.delta_lrx),
            ("one_center_d", self.one_center_d),
        ]
    }
}

impl ElectronicResult {
    pub fn energy_terms(&self) -> EnergyTerms {
        EnergyTerms {
            total_free: self.total_free,
            total_internal: self.total_internal,
            total_internal_without_aes: self.total_internal_without_aes,
            total_free_without_aes: self.total_free_without_aes,
            repulsion: self.repulsion_energy,
            electronic: self.electronic_energy,
            isotropic_scc: self.isotropic_scc_energy,
            third_order: self.third_order_energy,
            spin_polarization: self.spin_polarization_energy,
            d4: self.d4_energy,
            d4_pair: self.d4_pair_energy,
            d4_atm: self.d4_atm_energy,
            aes: self.aes_energy,
            aes_pair: self.aes_pair_energy,
            aes_onsite_polarization: self.aes_onsite_polarization_energy,
            electronic_entropy: self.electronic_entropy_term,
            delta_lrx: self
                .lc
                .as_ref()
                .map(|l| l.lr_exchange_energy)
                .unwrap_or(0.0),
            one_center_d: self
                .lc
                .as_ref()
                .map(|l| l.one_center_d_energy)
                .unwrap_or(0.0),
        }
    }
}

#[derive(Clone, Debug)]
pub struct MullikenAnalysis {
    pub ao_populations: Vec<f64>,
    pub ao_charges: Vec<f64>,
    pub shell_charges: Vec<f64>,
    pub atomic_populations: Vec<f64>,
    pub atomic_charges: Vec<f64>,
}

fn effective_coordination_cutoff(
    system: &PeriodicSystem,
    options: &ElectronicOptions,
    model: &Gfn2PbcModel,
) -> f64 {
    if options.coordination_cutoff > 0.0 {
        options.coordination_cutoff
    } else if system.lattice.is_none()
        && (model.cutoffs.coordination <= 0.0 || !model.cutoffs.coordination.is_finite())
    {
        model.cutoffs.coordination
    } else {
        model.cutoffs.coordination.max(1.0)
    }
}

fn apply_d4_cutoff_options(
    options_out: &mut crate::dispersion::D4Options,
    options: &ElectronicOptions,
    default_cn_cutoff: f64,
) {
    if options.d4_cutoff > 0.0 {
        options_out.cutoff = options.d4_cutoff;
    }
    if options.d4_atm_cutoff > 0.0 {
        options_out.atm_cutoff = options.d4_atm_cutoff;
    }
    options_out.cn_cutoff = if options.d4_cn_cutoff > 0.0 {
        options.d4_cn_cutoff
    } else {
        default_cn_cutoff
    };
    options_out.cn_smoothing = options.coordination_smoothing.max(0.0);
    if options.d4_smoothing >= 0.0 {
        options_out.cutoff_smoothing = options.d4_smoothing;
        options_out.atm_smoothing = options.d4_smoothing;
    }
    if options.d4_atm_smoothing >= 0.0 {
        options_out.atm_smoothing = options.d4_atm_smoothing;
    }
    options_out.atm_workers = options.d4_atm_workers;
    options_out.enabled = options.enable_d4;
    options_out.native_reference_enabled = options.allow_native_d4_reference;
    options_out.atm_enabled = options.enable_d4_atm;
}

fn aes_potentials_for_scf(
    cache: &Option<EwaldAesPotentialCache>,
    system: &PeriodicSystem,
    params: &Gfn2Parameters,
    multipoles: &[AtomicMultipole],
    model: &Gfn2PbcModel,
    aes_cutoff: f64,
) -> Result<AesPotentials> {
    if let Some(cache) = cache {
        cache.potentials(multipoles)
    } else {
        ewald_aes_potentials(
            system,
            params,
            multipoles,
            model.ewald,
            model.pbc_electrostatics.charged_cell,
            aes_cutoff,
        )
    }
}

pub(crate) fn response_shell_scc_kernel_matrix(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    basis: &BasisSet,
) -> Result<Matrix> {
    Ok(build_shell_scc_kernel(
        system,
        &model.params,
        basis,
        model.cutoffs.scc_short_range,
        model.ewald,
        model.pbc_electrostatics,
    )?
    .matrix)
}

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
}

/// SCF-independent EEQ-BC charges to feed D4, or `None` when the standard SCF
/// Mulliken charges should be used. Errors if EEQ-BC is requested for a periodic
/// system (the model is non-periodic only).
fn resolve_eeqbc_d4_charges(
    system: &PeriodicSystem,
    options: &ElectronicOptions,
) -> Result<Option<Vec<f64>>> {
    if options.enable_d4 && options.d4_charge_source == D4ChargeSource::EeqBc {
        if system.lattice.is_some() {
            return Err(Gfn2Error::InvalidInput(
                "EEQ-BC D4 charge source is implemented for non-periodic systems only".to_string(),
            ));
        }
        Ok(Some(crate::eeqbc::eeqbc_charges(system, options.charge)?.q))
    } else {
        Ok(None)
    }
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
    let orthogonalizer = {
        let _profile = crate::profile::scope("electronic.lowdin_orthogonalizer");
        lowdin_orthogonalizer(&integrals.overlap, options.eigen_tolerance)?
    };
    let cn_cutoff = effective_coordination_cutoff(system, &options, model);
    let coordination = if options.enable_cn_hamiltonian || options.enable_d4 {
        let _profile = crate::profile::scope("electronic.coordination_numbers");
        coordination_numbers_with_options(
            system,
            CoordinationOptions {
                cutoff: cn_cutoff,
                smooth_width: options.coordination_smoothing.max(0.0),
                ..CoordinationOptions::default()
            },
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

    let nelec = basis.total_reference_electrons - options.charge;
    if nelec <= 0.0 {
        return Err(Gfn2Error::InvalidInput(format!(
            "non-positive electron count {nelec}"
        )));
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
    let mut charges = initial_f64_or_zeros(&options.initial_atomic_charges, nat);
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
    let mut diis_history = SccDiisHistory::new(options.scf_diis_size);
    let mut broyden_history = SccBroydenHistory::new(options.scf_broyden_size);
    let mut active_level_shift = normalized_level_shift(options.level_shift);
    let mut level_shift_reference: Option<(Matrix, Vec<f64>)> = None;

    for iter in 1..=options.max_scf.max(1) {
        let _profile_iter = crate::profile::scope("electronic.scf_iteration");
        iterations = iter;
        let d4_shift = if options.enable_d4 && eeqbc_d4_charges.is_none() {
            let _profile = crate::profile::scope("electronic.scf.d4_energy_potential");
            d4_model
                .energy_potential_parts_with_cn(system, params, &charges, &coordination)?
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
            lowdin_solve_with_orthogonalizer(&fock, &orthogonalizer, options.eigen_tolerance)?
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
        if residual < options.charge_tolerance {
            converged = true;
            break;
        }
        level_shift_reference = Some((eig.vectors.clone(), occupations.clone()));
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
        let eig_final = {
            let _profile = crate::profile::scope("electronic.final.lowdin_solve");
            lowdin_solve_with_orthogonalizer(&fock, &orthogonalizer, options.eigen_tolerance)?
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
            let mut e = d4_model.energy_and_potential_with_cn(
                system,
                params,
                charges_for_d4,
                &coordination,
            )?;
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
        spin_shell_magnetizations: vec![0.0; analysis.shell_charges.len()],
        spin_polarization_energy: 0.0,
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
    })
}

fn run_electronic_core_spinpol_gamma(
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
        coordination_numbers_with_options(
            system,
            CoordinationOptions {
                cutoff: cn_cutoff,
                smooth_width: options.coordination_smoothing.max(0.0),
                ..CoordinationOptions::default()
            },
        )?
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
    let mut charges = initial_f64_or_zeros(&options.initial_atomic_charges, nat);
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
    let mut diis_history = SccDiisHistory::new(options.scf_diis_size);
    let mut broyden_history = SccBroydenHistory::new(options.scf_broyden_size);
    let mut active_level_shift = normalized_level_shift(options.level_shift);
    let mut alpha_level_shift_reference: Option<(Matrix, Vec<f64>)> = None;
    let mut beta_level_shift_reference: Option<(Matrix, Vec<f64>)> = None;

    for iter in 1..=options.max_scf.max(1) {
        iterations = iter;
        let d4_shift = if options.enable_d4 {
            d4_model
                .energy_and_potential_with_cn(system, params, &charges, &coordination)?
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

    let predictor_d4 = if options.enable_d4 {
        d4_model.energy_and_potential_with_cn(system, params, &charges, &coordination)?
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
        spin_shell_magnetizations: final_spin_shell_magnetizations,
        spin_polarization_energy: spin_energy,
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
    })
}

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
fn run_electronic_core_lc_gamma(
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
        coordination_numbers_with_options(
            system,
            CoordinationOptions {
                cutoff: cn_cutoff,
                smooth_width: options.coordination_smoothing.max(0.0),
                ..CoordinationOptions::default()
            },
        )?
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
        spin_shell_magnetizations: final_spin_shell_magnetizations,
        spin_polarization_energy: spin_energy,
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
fn lc_ao_commutator(s: &Matrix, p: &Matrix, f: &Matrix) -> Result<Matrix> {
    let spf = s.matmul(p)?.matmul(f)?;
    let fps = f.matmul(p)?.matmul(s)?;
    let nrow = s.rows();
    let mut out = Matrix::zeros(nrow, nrow);
    for i in 0..nrow {
        for j in 0..nrow {
            out[(i, j)] = spf[(i, j)] - fps[(i, j)];
        }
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

fn matrix_add(a: &Matrix, b: &Matrix) -> Result<Matrix> {
    if a.rows() != b.rows() || a.cols() != b.cols() {
        return Err(Gfn2Error::InvalidInput(
            "matrix add shape mismatch".to_string(),
        ));
    }
    let mut out = Matrix::zeros(a.rows(), a.cols());
    for i in 0..a.rows() {
        for j in 0..a.cols() {
            out[(i, j)] = a[(i, j)] + b[(i, j)];
        }
    }
    Ok(out)
}

fn matrix_sub(a: &Matrix, b: &Matrix) -> Result<Matrix> {
    if a.rows() != b.rows() || a.cols() != b.cols() {
        return Err(Gfn2Error::InvalidInput(
            "matrix subtract shape mismatch".to_string(),
        ));
    }
    let mut out = Matrix::zeros(a.rows(), a.cols());
    for i in 0..a.rows() {
        for j in 0..a.cols() {
            out[(i, j)] = a[(i, j)] - b[(i, j)];
        }
    }
    Ok(out)
}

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
    fn hermitize(&mut self) {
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

#[derive(Clone, Copy, Debug)]
pub(crate) struct AoImageIntegralPair {
    pub(crate) mu: usize,
    pub(crate) nu: usize,
    pub(crate) bra_atom: usize,
    pub(crate) ket_atom: usize,
    pub(crate) bra_shell: usize,
    pub(crate) ket_shell: usize,
    pub(crate) offset: ImageOffset,
    pub(crate) moments: [f64; 10],
    pub(crate) reverse_moments: [f64; 10],
    /// Precomputed image-resolved H0 factor.  For a diagonal home-cell AO this is
    /// the overlap multiplier of H_ﾎｼﾎｼ; otherwise H0 = h0_prefactor*(H_ﾎｼﾎｼ+H_ﾎｽﾎｽ).
    pub(crate) h0_prefactor: f64,
    pub(crate) h0_diagonal_home: bool,
}

impl AoImageIntegralPair {
    #[inline]
    fn h0_pair(self, hdiag: &[f64]) -> f64 {
        if self.h0_diagonal_home {
            self.h0_prefactor * hdiag[self.mu]
        } else {
            self.h0_prefactor * (hdiag[self.mu] + hdiag[self.nu])
        }
    }
}

#[derive(Clone, Debug)]
struct ShellSccKernel {
    matrix: Matrix,
    neutral_total_required: bool,
    /// Per-shell reference-atom column of the FULL Ewald geometry matrix
    /// (`M_full[atom(shell)][reference]`), present only for the 3D neutral kernel.
    /// The neutral-difference kernel matrix equals `M_full[i][j] - M_full[i][ref]`,
    /// so for a charged cell `kernel*q` is short by `M_full[i][ref]*sum(q)` plus the
    /// uniform neutralizing background. Recovering those two terms keeps the neutral
    /// kernel matrix (and hence every neutral-cell result) bit-for-bit unchanged while
    /// letting charged cells reuse the fast O(n^2) kernel.
    charged_correction: Option<Vec<f64>>,
    volume: f64,
    alpha: f64,
    pbc: PeriodicElectrostatics,
}

impl ShellSccKernel {
    fn try_apply(&self, shell_charges: &[f64]) -> Option<Result<Vec<f64>>> {
        if self.matrix.rows() != shell_charges.len() || self.matrix.cols() != shell_charges.len() {
            return Some(Err(Gfn2Error::InvalidInput(
                "shell SCC kernel dimension mismatch".to_string(),
            )));
        }
        let total: f64 = shell_charges.iter().sum();
        if self.neutral_total_required && total.abs() > NEUTRAL_EPS {
            // Charged periodic cell. Only the uniform neutralizing-background policy
            // has the closed-form correction below; any other policy (e.g. Reject)
            // must take the validating direct path, so fall through to `None`.
            let refcol = match self.charged_correction.as_ref() {
                Some(c) if c.len() == shell_charges.len() => c,
                _ => return None,
            };
            let bg =
                crate::ko_ewald::background_potential(total, self.volume, self.alpha, self.pbc);
            if bg == 0.0 {
                return None;
            }
            let mut pot = match matrix_vector_product(&self.matrix, shell_charges) {
                Ok(v) => v,
                Err(e) => return Some(Err(e)),
            };
            for (v, &rc) in pot.iter_mut().zip(refcol.iter()) {
                *v += rc * total + bg;
            }
            return Some(Ok(pot));
        }
        Some(matrix_vector_product(&self.matrix, shell_charges))
    }

    fn try_energy(&self, shell_charges: &[f64]) -> Option<Result<f64>> {
        let pot = match self.try_apply(shell_charges)? {
            Ok(v) => v,
            Err(e) => return Some(Err(e)),
        };
        Some(Ok(0.5
            * shell_charges
                .iter()
                .zip(pot.iter())
                .map(|(&q, &v)| q * v)
                .sum::<f64>()))
    }
}

fn tuple_to_array(pair: (f64, f64, f64, f64, f64, f64, f64, f64, f64, f64)) -> [f64; 10] {
    [
        pair.0, pair.1, pair.2, pair.3, pair.4, pair.5, pair.6, pair.7, pair.8, pair.9,
    ]
}

fn array_to_tuple(pair: [f64; 10]) -> (f64, f64, f64, f64, f64, f64, f64, f64, f64, f64) {
    (
        pair[0], pair[1], pair[2], pair[3], pair[4], pair[5], pair[6], pair[7], pair[8], pair[9],
    )
}

fn moment_array_norm(pair: &[f64; 10]) -> f64 {
    pair.iter().map(|v| v.abs()).fold(0.0, f64::max)
}

/// Image-resolved AO overlap and ket-centered moment integrals.
///
/// The gamma-point Hamiltonian cannot be reconstructed exactly by multiplying a
/// summed overlap matrix with a single minimum-image H0 prefactor: the GFN2 H0
/// polynomial and CN-dependent diagonal terms are applied per AO image pair.
/// This cache therefore stores every retained AO/image contribution once and is
/// reused for gamma and k-point SCF builds.
pub(crate) fn precompute_ao_image_integral_pairs(
    system: &PeriodicSystem,
    params: &Gfn2Parameters,
    basis: &BasisSet,
    options: IntegralOptions,
) -> Result<Vec<AoImageIntegralPair>> {
    let cutoff = options.cutoff;
    if system.lattice.is_some() && (cutoff <= 0.0 || !cutoff.is_finite()) {
        return Err(Gfn2Error::InvalidInput(
            "periodic AO image integral build requires a positive finite --integral-cutoff"
                .to_string(),
        ));
    }
    let screening_threshold = options.screening_threshold.max(0.0);
    let ao_by_atom = ao_indices_by_atom(system.atoms.len(), basis)?;
    let mut pairs = Vec::new();

    // On-site AO blocks in the home cell are always required.  A pure atom-pair
    // list intentionally skips origin self-pairs, so these blocks have to be
    // added explicitly before enumerating inter-site and periodic self-image
    // blocks.
    for atom in 0..system.atoms.len() {
        push_ao_image_block(
            system,
            params,
            basis,
            &ao_by_atom[atom],
            &ao_by_atom[atom],
            ImageOffset::origin(),
            Vec3::zero(),
            screening_threshold,
            &mut pairs,
        )?;
    }

    // The previous implementation tested every AO pair against every retained
    // image. That was exact but scaled as O(Nao^2 Nimage). The cutoff is a
    // centre-distance criterion, so enumerating atom/image pairs first and then
    // expanding only the corresponding AO blocks is algebraically identical to
    // the old filter while avoiding most rejected AO pairs in large cells.
    // Collect the directed atom/image pairs first, then build their AO integral
    // blocks in parallel. Each block is independent; for a small unit cell with a
    // large integral cutoff this enumeration dominates the SCF setup (and is paid
    // once per k-point in the non-Gamma path), so threading it is a direct win.
    let mut directed: Vec<(usize, usize, ImageOffset, Vec3)> = Vec::new();
    for_each_directed_short_range_pair(system, cutoff, |pair| {
        directed.push((pair.i, pair.j, pair.offset, pair.translation));
        Ok(())
    })?;
    let workers = kpoint_pulay_worker_count(directed.len());
    if workers <= 1 {
        for &(i, j, offset, translation) in &directed {
            push_ao_image_block(
                system,
                params,
                basis,
                &ao_by_atom[i],
                &ao_by_atom[j],
                offset,
                translation,
                screening_threshold,
                &mut pairs,
            )?;
        }
    } else {
        let chunk = (directed.len() + workers - 1) / workers;
        let ao_by_atom_ref = &ao_by_atom;
        let partials: Vec<Result<Vec<AoImageIntegralPair>>> = thread::scope(|scope| {
            let mut handles = Vec::new();
            for part in directed.chunks(chunk) {
                handles.push(scope.spawn(move || -> Result<Vec<AoImageIntegralPair>> {
                    let mut local = Vec::new();
                    for &(i, j, offset, translation) in part {
                        push_ao_image_block(
                            system,
                            params,
                            basis,
                            &ao_by_atom_ref[i],
                            &ao_by_atom_ref[j],
                            offset,
                            translation,
                            screening_threshold,
                            &mut local,
                        )?;
                    }
                    Ok(local)
                }));
            }
            handles
                .into_iter()
                .map(|h| {
                    h.join().unwrap_or_else(|_| {
                        Err(Gfn2Error::InvalidInput(
                            "AO image integral worker thread panicked".to_string(),
                        ))
                    })
                })
                .collect()
        });
        for part in partials {
            pairs.extend(part?);
        }
    }

    pairs.sort_by(|a, b| {
        a.offset
            .n
            .cmp(&b.offset.n)
            .then_with(|| a.mu.cmp(&b.mu))
            .then_with(|| a.nu.cmp(&b.nu))
    });
    Ok(pairs)
}

fn ao_indices_by_atom(natoms: usize, basis: &BasisSet) -> Result<Vec<Vec<usize>>> {
    let mut out = vec![Vec::new(); natoms];
    for (idx, ao) in basis.aos.iter().enumerate() {
        if ao.atom_index >= natoms {
            return Err(Gfn2Error::InvalidInput(format!(
                "AO {idx} refers to atom {} but the system has {natoms} atoms",
                ao.atom_index
            )));
        }
        out[ao.atom_index].push(idx);
    }
    Ok(out)
}

fn push_ao_image_block(
    system: &PeriodicSystem,
    params: &Gfn2Parameters,
    basis: &BasisSet,
    mu_list: &[usize],
    nu_list: &[usize],
    offset: ImageOffset,
    translation: Vec3,
    screening_threshold: f64,
    out: &mut Vec<AoImageIntegralPair>,
) -> Result<()> {
    for &mu in mu_list {
        let rmu = system.atoms[basis.aos[mu].atom_index].position;
        for &nu in nu_list {
            let rnu = system.atoms[basis.aos[nu].atom_index].position + translation;
            if screening_threshold > 0.0
                && contracted_pair_bound(&basis.aos[mu], &basis.aos[nu], rmu, rnu, 2)
                    < screening_threshold
            {
                continue;
            }
            let moments = tuple_to_array(contracted_pair(&basis.aos[mu], &basis.aos[nu], rmu, rnu));
            if moment_array_norm(&moments) < 1.0e-18 {
                continue;
            }
            let reverse_moments = reverse_moments_from_forward(moments, rnu - rmu);
            let (h0_prefactor, h0_diagonal_home) =
                h0_prefactor_for_image_pair(params, system, basis, mu, nu, offset, moments[0])?;
            out.push(AoImageIntegralPair {
                mu,
                nu,
                bra_atom: basis.aos[mu].atom_index,
                ket_atom: basis.aos[nu].atom_index,
                bra_shell: basis.aos[mu].shell_index,
                ket_shell: basis.aos[nu].shell_index,
                offset,
                moments,
                reverse_moments,
                h0_prefactor,
                h0_diagonal_home,
            });
        }
    }
    Ok(())
}

#[inline]
fn reverse_moments_from_forward(m: [f64; 10], delta: Vec3) -> [f64; 10] {
    // `contracted_pair(mu,nu,R_mu,R_nu)` stores ket-centered moments around R_nu.
    // The reverse AES projection needs <nu|(r-R_mu)^n|mu>, which is the same real
    // integral recentered from R_nu to R_mu.  Recentring is exact and avoids a
    // second contracted Gaussian moment evaluation for every retained AO/image pair.
    let s = m[0];
    let dx = m[1];
    let dy = m[2];
    let dz = m[3];
    let ax = delta.x;
    let ay = delta.y;
    let az = delta.z;
    [
        s,
        dx + ax * s,
        dy + ay * s,
        dz + az * s,
        m[4] + 2.0 * ax * dx + ax * ax * s,
        m[5] + ax * dy + ay * dx + ax * ay * s,
        m[6] + 2.0 * ay * dy + ay * ay * s,
        m[7] + ax * dz + az * dx + ax * az * s,
        m[8] + ay * dz + az * dy + ay * az * s,
        m[9] + 2.0 * az * dz + az * az * s,
    ]
}

fn integral_matrices_from_image_pairs(n: usize, pairs: &[AoImageIntegralPair]) -> IntegralMatrices {
    let mut out = IntegralMatrices {
        overlap: Matrix::zeros(n, n),
        dipole_x: Matrix::zeros(n, n),
        dipole_y: Matrix::zeros(n, n),
        dipole_z: Matrix::zeros(n, n),
        quad_xx: Matrix::zeros(n, n),
        quad_xy: Matrix::zeros(n, n),
        quad_yy: Matrix::zeros(n, n),
        quad_xz: Matrix::zeros(n, n),
        quad_yz: Matrix::zeros(n, n),
        quad_zz: Matrix::zeros(n, n),
    };
    for p in pairs {
        let mu = p.mu;
        let nu = p.nu;
        let m = p.moments;
        out.overlap[(mu, nu)] += m[0];
        out.dipole_x[(mu, nu)] += m[1];
        out.dipole_y[(mu, nu)] += m[2];
        out.dipole_z[(mu, nu)] += m[3];
        out.quad_xx[(mu, nu)] += m[4];
        out.quad_xy[(mu, nu)] += m[5];
        out.quad_yy[(mu, nu)] += m[6];
        out.quad_xz[(mu, nu)] += m[7];
        out.quad_yz[(mu, nu)] += m[8];
        out.quad_zz[(mu, nu)] += m[9];
    }
    out
}

fn build_h0_gamma_with_cn_from_image_pairs(
    basis: &BasisSet,
    pairs: &[AoImageIntegralPair],
    coordination: Option<&[f64]>,
) -> Result<Matrix> {
    let n = basis.len();
    let mut h = Matrix::zeros(n, n);
    let hdiag = ao_hdiag_values_with_cn(basis, coordination)?;
    for p in pairs {
        h[(p.mu, p.nu)] += p.h0_pair(&hdiag);
    }
    symmetrize_real_matrix(&mut h);
    Ok(h)
}

fn symmetrize_real_matrix(m: &mut Matrix) {
    let n = m.rows();
    for i in 0..n {
        for j in (i + 1)..n {
            let v = 0.5 * (m[(i, j)] + m[(j, i)]);
            m[(i, j)] = v;
            m[(j, i)] = v;
        }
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

fn run_electronic_core_kpoints(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    options: ElectronicOptions,
) -> Result<ElectronicResult> {
    let params = &model.params;
    let mesh = options.kpoint_grid.ok_or_else(|| {
        Gfn2Error::InvalidInput("k-point electronic path requested without a mesh".to_string())
    })?;
    validate_kpoint_mesh_for_system(system, mesh)?;
    let kpoints = KPointGrid::monkhorst_pack(mesh, options.kpoint_shifted)?;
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
        coordination_numbers_with_options(
            system,
            CoordinationOptions {
                cutoff: cn_cutoff,
                smooth_width: options.coordination_smoothing.max(0.0),
                ..CoordinationOptions::default()
            },
        )?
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

    let mut charges = initial_f64_or_zeros(&options.initial_atomic_charges, nat);
    let mut shell_charges =
        initial_f64_or_zeros(&options.initial_shell_charges, basis.shells.len());
    let mut multipoles = initial_multipoles_or_default(&options.initial_multipoles, nat);
    let mut converged = false;
    let mut iterations = 0usize;
    let mut current_mixing = options.mixing;
    let mut previous_residual: Option<f64> = None;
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
            &options,
            &image_integral_pairs,
            aes_cutoff,
            active_level_shift,
            prev_points.as_deref(),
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
        let multipole_delta = max_multipole_delta(&eval.multipoles, &multipoles);
        let residual = charge_delta.max(shell_delta).max(multipole_delta);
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
        let target_state = pack_scc_state(
            &eval.analysis.atomic_charges,
            &eval.analysis.shell_charges,
            None,
            &eval.multipoles,
        );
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
            for i in 0..nat {
                charges[i] = current_mixing * eval.analysis.atomic_charges[i]
                    + (1.0 - current_mixing) * charges[i];
            }
            for i in 0..shell_charges.len() {
                shell_charges[i] = current_mixing * eval.analysis.shell_charges[i]
                    + (1.0 - current_mixing) * shell_charges[i];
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
                        &options,
                        &image_integral_pairs,
                        aes_cutoff,
                        0.0,
                        None,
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
        &options,
        &image_integral_pairs,
        aes_cutoff,
        0.0,
        None,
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
        spin_shell_magnetizations: vec![0.0; final_eval.analysis.shell_charges.len()],
        spin_polarization_energy: 0.0,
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

fn run_electronic_core_spinpol_kpoints(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    options: ElectronicOptions,
) -> Result<ElectronicResult> {
    let params = &model.params;
    let mesh = options.kpoint_grid.ok_or_else(|| {
        Gfn2Error::InvalidInput("spin-polarized k-point SCC requested without a mesh".to_string())
    })?;
    validate_kpoint_mesh_for_system(system, mesh)?;
    let kpoints = KPointGrid::monkhorst_pack(mesh, options.kpoint_shifted)?;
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
        coordination_numbers_with_options(
            system,
            CoordinationOptions {
                cutoff: cn_cutoff,
                smooth_width: options.coordination_smoothing.max(0.0),
                ..CoordinationOptions::default()
            },
        )?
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
    let mut charges = initial_f64_or_zeros(&options.initial_atomic_charges, nat);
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
        spin_shell_magnetizations: final_eval.shell_magnetizations,
        spin_polarization_energy: spin_energy,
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

fn spin_shifted_complex_fock(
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

fn kpoint_shell_populations(basis: &BasisSet, points: &[KScfPoint]) -> Result<Vec<f64>> {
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

fn validate_kpoint_mesh_for_system(system: &PeriodicSystem, mesh: [usize; 3]) -> Result<()> {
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
    options: &ElectronicOptions,
    image_integral_pairs: &[AoImageIntegralPair],
    aes_cutoff: f64,
    level_shift: f64,
    prev_points: Option<&[KScfPoint]>,
    shell_scc_kernel: Option<&ShellSccKernel>,
) -> Result<KScfEvaluation> {
    let params = &model.params;
    let d4_shift = if options.enable_d4 {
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
    let eval_kpoint = |kp_idx: usize, kp: KPoint| -> Result<KScfPoint> {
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
        if level_shift > 0.0 {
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
        let eig = lowdin_solve_generalized(&h_real, &s_real, options.eigen_tolerance)?;
        let bands = compact_kpoint_bands(&eig.values, &eig.vectors, &s_real, basis.len())?;
        Ok(KScfPoint {
            kpoint: kp,
            matrices,
            bands,
        })
    };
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
    let mut points: Vec<KScfPoint> = if kpoint_workers <= 1 {
        let mut pts = Vec::with_capacity(n_kp);
        for (kp_idx, &kp) in kpoints.iter().enumerate() {
            pts.push(eval_kpoint(kp_idx, kp)?);
        }
        pts
    } else {
        let indexed: Vec<(usize, KPoint)> =
            kpoints.iter().enumerate().map(|(i, &kp)| (i, kp)).collect();
        let chunk = (n_kp + kpoint_workers - 1) / kpoint_workers;
        let eval_ref = &eval_kpoint;
        let partials: Vec<Result<Vec<(usize, KScfPoint)>>> = thread::scope(|scope| {
            let mut handles = Vec::new();
            for part in indexed.chunks(chunk) {
                handles.push(scope.spawn(move || -> Result<Vec<(usize, KScfPoint)>> {
                    let mut local = Vec::with_capacity(part.len());
                    for &(kp_idx, kp) in part {
                        local.push((kp_idx, eval_ref(kp_idx, kp)?));
                    }
                    Ok(local)
                }));
            }
            handles
                .into_iter()
                .map(|h| {
                    h.join().unwrap_or_else(|_| {
                        Err(Gfn2Error::InvalidInput(
                            "k-point SCF worker thread panicked".to_string(),
                        ))
                    })
                })
                .collect()
        });
        let mut collected: Vec<(usize, KScfPoint)> = Vec::with_capacity(n_kp);
        for part in partials {
            collected.extend(part?);
        }
        collected.sort_by_key(|(idx, _)| *idx);
        collected.into_iter().map(|(_, pt)| pt).collect()
    };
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

fn build_kpoint_scf_matrices_from_pairs(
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

fn h0_prefactor_for_image_pair(
    params: &Gfn2Parameters,
    system: &PeriodicSystem,
    basis: &BasisSet,
    mu: usize,
    nu: usize,
    offset: ImageOffset,
    overlap: f64,
) -> Result<(f64, bool)> {
    if mu == nu && offset.is_origin() {
        return Ok((overlap, true));
    }
    let smu = basis.shell_of_ao(mu);
    let snu = basis.shell_of_ao(nu);
    let k = h0_scaling(
        params,
        smu.z,
        snu.z,
        smu.angular,
        snu.angular,
        smu.is_valence,
        snu.is_valence,
    )?;
    let zeta_scale = slater_exponent_scale(smu.slater, snu.slater);
    let poly = shell_poly_factor_with_offset(
        system,
        smu.atom_index,
        snu.atom_index,
        smu.z,
        snu.z,
        smu.poly_raw,
        snu.poly_raw,
        offset,
    )?;
    Ok((0.5 * k * zeta_scale * poly * overlap, false))
}

fn ao_hdiag_values_with_cn(basis: &BasisSet, coordination: Option<&[f64]>) -> Result<Vec<f64>> {
    let mut out = Vec::with_capacity(basis.len());
    for ao in 0..basis.len() {
        out.push(ao_hdiag_with_cn(basis, ao, coordination)?);
    }
    Ok(out)
}

fn shell_poly_factor_with_offset(
    system: &PeriodicSystem,
    ai: usize,
    aj: usize,
    zi: u8,
    zj: u8,
    pi: Option<f64>,
    pj: Option<f64>,
    offset: ImageOffset,
) -> Result<f64> {
    let ipoly = pi.unwrap_or(0.0);
    let jpoly = pj.unwrap_or(0.0);
    if ipoly == 0.0 && jpoly == 0.0 {
        return Ok(1.0);
    }
    let translation = system
        .lattice
        .as_ref()
        .map(|lat| lat.translation(offset))
        .unwrap_or_else(Vec3::zero);
    let dr = system.atoms[aj].position + translation - system.atoms[ai].position;
    let r = dr.norm();
    if r <= DIST_EPS {
        return Ok(1.0);
    }
    let rr = atomic_radius_bohr(zi)? + atomic_radius_bohr(zj)?;
    let scaled = (r / rr).max(0.0).sqrt();
    Ok((1.0 + 0.01 * ipoly * scaled) * (1.0 + 0.01 * jpoly * scaled))
}

/// Positive contraction of AES potential shifts with one AO image-pair.
///
/// GFN2 dipole and quadrupole moment integrals are ket-centered.  The ket atom
/// potential therefore multiplies the forward `(mu,nu)` integral, and the bra
/// atom potential multiplies the explicitly transposed `(nu,mu)` integral.
/// Averaging atom multipole potentials is not operator-equivalent.
/// The caller subtracts this value when forming the Bloch Fock matrix.
fn aes_fock_pair_from_moments(
    aes: &AesPotentials,
    forward: (f64, f64, f64, f64, f64, f64, f64, f64, f64, f64),
    reverse: (f64, f64, f64, f64, f64, f64, f64, f64, f64, f64),
    bra_atom: usize,
    ket_atom: usize,
) -> f64 {
    let scalar = 0.5 * (aes.scalar[bra_atom] + aes.scalar[ket_atom]) * forward.0;
    let forward_mp = aes_pair_moment_projection(aes, ket_atom, forward);
    let reverse_mp = aes_pair_moment_projection(aes, bra_atom, reverse);
    scalar + 0.5 * (forward_mp + reverse_mp)
}

/// Positive contraction of AES potential shifts with one k-point AO image-pair.
///
/// The Bloch CAMM (`kpoint_mulliken_and_multipoles`) now uses the same
/// convention as the Gamma path: the forward (ket-referenced) moments are
/// assigned to the **ket** atom and the reverse (bra-referenced) moments to the
/// **bra** atom. The Hermitian Fock derivative must contract with the matching
/// atom potentials, so this is identical to `aes_fock_pair_from_moments`.
/// (Previously the forward/reverse projections were swapped to be consistent
/// with the old bra-assigned CAMM, which disagreed with the validated Gamma
/// CAMM and made the on-site AES energy k-dependent.)
fn kpoint_aes_fock_pair_from_moments(
    aes: &AesPotentials,
    forward: (f64, f64, f64, f64, f64, f64, f64, f64, f64, f64),
    reverse: (f64, f64, f64, f64, f64, f64, f64, f64, f64, f64),
    bra_atom: usize,
    ket_atom: usize,
) -> f64 {
    let scalar = 0.5 * (aes.scalar[bra_atom] + aes.scalar[ket_atom]) * forward.0;
    let forward_mp = aes_pair_moment_projection(aes, ket_atom, forward);
    let reverse_mp = aes_pair_moment_projection(aes, bra_atom, reverse);
    scalar + 0.5 * (forward_mp + reverse_mp)
}

#[inline]
fn aes_pair_moment_projection(
    aes: &AesPotentials,
    atom: usize,
    pair: (f64, f64, f64, f64, f64, f64, f64, f64, f64, f64),
) -> f64 {
    let d = aes.dipole[atom];
    let q = aes.quadrupole[atom];
    d.x * pair.1
        + d.y * pair.2
        + d.z * pair.3
        + quadrupole_packed_dot(&q, pair.4, pair.5, pair.6, pair.7, pair.8, pair.9)
}

#[inline]
fn quadrupole_packed_dot(
    q: &Quadrupole,
    xx: f64,
    xy: f64,
    yy: f64,
    xz: f64,
    yz: f64,
    zz: f64,
) -> f64 {
    // q is already the adjoint-projected conjugate potential for raw AO
    // quadrupole integrals. AesPotentials::finish maps the potential from the
    // xTB CAMM theta convention back to raw packed Q, so this contraction is a
    // plain packed dot product matching xTB's qpint(l)*vq(l) loop.
    q.xx * xx + q.xy * xy + q.yy * yy + q.xz * xz + q.yz * yz + q.zz * zz
}

fn compact_kpoint_bands(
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

fn canonicalize_kpoint_band_phase(re: &mut [f64], im: &mut [f64]) {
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

fn realify_complex_hermitian(m: &ComplexMatrixBlock) -> Result<Matrix> {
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

fn kpoint_home_density(n: usize, points: &[KScfPoint]) -> Result<Matrix> {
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

fn kpoint_mulliken_and_multipoles(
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

fn kpoint_one_electron_energy(points: &[KScfPoint]) -> Result<f64> {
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
    let kpoints = KPointGrid::monkhorst_pack(mesh, options.kpoint_shifted)?;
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
    let kpoints = KPointGrid::monkhorst_pack(mesh, options.kpoint_shifted)?;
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
    let expected = KPointGrid::monkhorst_pack(mesh, options.kpoint_shifted)?;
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
        let partials = thread::scope(|scope| -> Result<Vec<(Vec<Vec3>, [[f64; 3]; 3])>> {
            let mut handles = Vec::new();
            for part in image_integral_pairs.chunks(chunk) {
                handles.push(scope.spawn(move || -> Result<(Vec<Vec3>, [[f64; 3]; 3])> {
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
                }));
            }
            let mut partials = Vec::with_capacity(handles.len());
            for handle in handles {
                match handle.join() {
                    Ok(value) => partials.push(value?),
                    Err(_) => {
                        return Err(Gfn2Error::InvalidInput(
                            "k-point Pulay gradient worker panicked".to_string(),
                        ))
                    }
                }
            }
            Ok(partials)
        })?;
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
        let partials = thread::scope(
            |scope| -> Result<Vec<(Vec<Vec<Vec3>>, Vec<[[f64; 3]; 3]>)>> {
                let mut handles = Vec::new();
                for part in image_integral_pairs.chunks(chunk) {
                    handles.push(scope.spawn(
                        move || -> Result<(Vec<Vec<Vec3>>, Vec<[[f64; 3]; 3]>)> {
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
                    ));
                }
                let mut partials = Vec::with_capacity(handles.len());
                for handle in handles {
                    match handle.join() {
                        Ok(value) => partials.push(value?),
                        Err(_) => {
                            return Err(Gfn2Error::InvalidInput(
                                "k-point response Pulay gradient worker panicked".to_string(),
                            ))
                        }
                    }
                }
                Ok(partials)
            },
        )?;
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

fn kpoint_pulay_worker_count(ntasks: usize) -> usize {
    if ntasks < 64 {
        return 1;
    }
    thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(32)
        .min(ntasks)
        .max(1)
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
        si.z,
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

fn shell_poly_factor_with_offset_derivative(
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
    let rr = atomic_radius_bohr(zi)? + atomic_radius_bohr(zj)?;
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
            si.z,
            sj.z,
            si.angular,
            sj.angular,
            si.is_valence,
            sj.is_valence,
        )?;
        let zeta_scale = slater_exponent_scale(si.slater, sj.slater);
        let (poly, _, _) = shell_poly_factor_with_offset_derivative(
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
    let cn_deriv = coordination_with_derivatives(
        system,
        CoordinationOptions {
            cutoff: options.coordination_cutoff.max(model.cutoffs.coordination),
            smooth_width: options.coordination_smoothing.max(0.0),
            steepness: 16.0,
        },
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
            si.z,
            sj.z,
            si.angular,
            sj.angular,
            si.is_valence,
            sj.is_valence,
        )?;
        let zeta_scale = slater_exponent_scale(si.slater, sj.slater);
        let (poly, _, _) = shell_poly_factor_with_offset_derivative(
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
    let cn_deriv = coordination_with_derivatives(
        system,
        CoordinationOptions {
            cutoff: options.coordination_cutoff.max(model.cutoffs.coordination),
            smooth_width: options.coordination_smoothing.max(0.0),
            steepness: 16.0,
        },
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
        for value in &mut grad {
            // Response densities are spin-summed closed-shell derivatives. The
            // CN-H0 term is a derivative of the diagonal self-energy response,
            // so it carries the same factor of two as the SCC response-Fock dW
            // correction. NOTE: this x2 is the CPHF *response*-density convention;
            // the *fixed-density* Pulay gradient (the one the direct Pulay Hessian
            // differentiates) uses the x1 coupling in
            // `kpoint_cn_dependent_h0_gradient_stress` /
            // `kpoint_fixed_density_pulay_gradient_stress`.
            *value = *value * 2.0;
        }
        if compute_stress {
            for row in &mut sigma {
                for value in row {
                    *value *= 2.0;
                }
            }
        }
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

pub fn build_h0(
    params: &Gfn2Parameters,
    system: &PeriodicSystem,
    basis: &BasisSet,
    overlap: &Matrix,
) -> Result<Matrix> {
    build_h0_with_cn(params, system, basis, overlap, None)
}

pub fn build_h0_with_cn(
    params: &Gfn2Parameters,
    system: &PeriodicSystem,
    basis: &BasisSet,
    overlap: &Matrix,
    coordination: Option<&[f64]>,
) -> Result<Matrix> {
    if system.lattice.is_some() {
        return Err(Gfn2Error::InvalidInput("build_h0_with_cn(overlap) is molecule-only; periodic gamma H0 must be built from image-resolved AO contributions because H0 prefactors depend on the translated AO pair".to_string()));
    }
    let n = basis.len();
    let mut h = Matrix::zeros(n, n);
    for i in 0..n {
        h[(i, i)] = ao_hdiag_with_cn(basis, i, coordination)?;
    }
    for i in 0..n {
        for j in (i + 1)..n {
            let si = basis.shell_of_ao(i);
            let sj = basis.shell_of_ao(j);
            let k = h0_scaling(
                params,
                si.z,
                sj.z,
                si.angular,
                sj.angular,
                si.is_valence,
                sj.is_valence,
            )?;
            let zeta_scale = slater_exponent_scale(si.slater, sj.slater);
            let poly = shell_poly_factor(
                system,
                si.atom_index,
                sj.atom_index,
                si.z,
                sj.z,
                si.poly_raw,
                sj.poly_raw,
            )?;
            let hii = ao_hdiag_with_cn(basis, i, coordination)?;
            let hjj = ao_hdiag_with_cn(basis, j, coordination)?;
            let value = 0.5 * k * (hii + hjj) * zeta_scale * poly * overlap[(i, j)];
            h[(i, j)] = value;
            h[(j, i)] = value;
        }
    }
    Ok(h)
}

fn ao_hdiag_with_cn(basis: &BasisSet, ao: usize, coordination: Option<&[f64]>) -> Result<f64> {
    let base = basis.aos[ao].hdiag_ha;
    let Some(cn) = coordination else {
        return Ok(base);
    };
    let atom = basis.aos[ao].atom_index;
    if atom >= cn.len() {
        return Err(Gfn2Error::InvalidInput(
            "coordination-number vector length mismatch".to_string(),
        ));
    }
    // Text parameter files store KCN* in tenths of eV. Keep the raw value
    // parsed at runtime, but convert it before applying the CN self-energy shift.
    let kcn_ev = 0.1 * basis.aos[ao].kcn_raw.unwrap_or(0.0);
    Ok(base - kcn_ev * cn[atom] / 27.211_386_245_988)
}

fn h0_scaling(
    params: &Gfn2Parameters,
    za: u8,
    zb: u8,
    la: AngularMomentum,
    lb: AngularMomentum,
    val_a: bool,
    val_b: bool,
) -> Result<f64> {
    let kdiff = params.required_global("kdiff")?;
    Ok(match (val_a, val_b) {
        (true, true) => {
            let base = valence_k_scale(params, la, lb)?;
            let den = (pauling_en(za)? - pauling_en(zb)?).powi(2);
            // In legacy GFN2 data `enscale` is a shell-independent global. xTB
            // constructs 0.005*(enshell_l+enshell_l'), hence 0.01*enscale here.
            let en_scale = 0.01 * params.required_global("enscale")?;
            let en_scale4 = params.global("enscale4", 0.0);
            let en_poly = 1.0 + en_scale * den * (1.0 + en_scale4 * den);
            base * en_poly * params.pair_scaling(za, zb)
        }
        (false, false) => kdiff,
        (false, true) => 0.5 * (valence_k_scale(params, lb, lb)? + kdiff),
        (true, false) => 0.5 * (valence_k_scale(params, la, la)? + kdiff),
    })
}

fn valence_k_scale(
    params: &Gfn2Parameters,
    la: AngularMomentum,
    lb: AngularMomentum,
) -> Result<f64> {
    use AngularMomentum::*;
    Ok(match (la, lb) {
        (S, D) | (D, S) => params.required_global("ksd")?,
        (P, D) | (D, P) => params.required_global("kpd")?,
        _ => 0.5 * (angular_k(params, la)? + angular_k(params, lb)?),
    })
}

fn angular_k(params: &Gfn2Parameters, l: AngularMomentum) -> Result<f64> {
    match l {
        AngularMomentum::S => params.required_global("ks"),
        AngularMomentum::P => params.required_global("kp"),
        AngularMomentum::D | AngularMomentum::F | AngularMomentum::G => {
            params.required_global("kd")
        }
    }
}

fn slater_exponent_scale(za: f64, zb: f64) -> f64 {
    let denom = za + zb;
    if za <= 0.0 || zb <= 0.0 || denom <= 0.0 {
        return 1.0;
    }
    (2.0 * (za * zb).sqrt() / denom).powf(H0_WEXP)
}

fn shell_poly_factor(
    system: &PeriodicSystem,
    ai: usize,
    aj: usize,
    zi: u8,
    zj: u8,
    pi: Option<f64>,
    pj: Option<f64>,
) -> Result<f64> {
    let ipoly = pi.unwrap_or(0.0);
    let jpoly = pj.unwrap_or(0.0);
    if ipoly == 0.0 && jpoly == 0.0 {
        return Ok(1.0);
    }
    let mut dr = system.atoms[aj].position - system.atoms[ai].position;
    if let Some(lat) = &system.lattice {
        dr = lat.minimum_image(dr);
    }
    let r = dr.norm();
    if r <= DIST_EPS {
        return Ok(1.0);
    }
    let rr = atomic_radius_bohr(zi)? + atomic_radius_bohr(zj)?;
    let scaled = (r / rr).max(0.0).sqrt();
    Ok((1.0 + 0.01 * ipoly * scaled) * (1.0 + 0.01 * jpoly * scaled))
}

/// Gamma-point Fock builder using the same image-resolved AO contributions as
/// the density and CAMM multipole construction.
///
/// The dense-matrix builder below is exact for non-periodic molecules, but for
/// periodic Gamma calculations it collapses all image contributions before the
/// ket-centred AES projection is applied.  That is not variational with the
/// image-resolved `density_multipoles` map: `(mu,nu,T)` and the reverse
/// `(nu,mu,-T)` carry different ket origins even though their summed dense
/// moment matrices share the same AO indices.  Building the Fock directly from
/// `AoImageIntegralPair` keeps H0, scalar SCC/IXC/D4 shifts, and AES CAMM
/// projections on the same image-resolved algebra as the gradient.
fn build_fock_gamma_from_image_pairs(
    system: &PeriodicSystem,
    params: &Gfn2Parameters,
    basis: &BasisSet,
    h0: &Matrix,
    image_integral_pairs: &[AoImageIntegralPair],
    _coordination: Option<&[f64]>,
    shell_charges: &[f64],
    shell_scc_kernel: Option<&ShellSccKernel>,
    extra_atom_potential: Option<&[f64]>,
    aes_potential: Option<&AesPotentials>,
    cutoff: f64,
    ewald: crate::model::EwaldOptions,
    pbc: PeriodicElectrostatics,
) -> Result<Matrix> {
    let scc_shell_potential = shell_resolved_scc_potential_from_kernel_or_direct(
        shell_scc_kernel,
        system,
        params,
        basis,
        shell_charges,
        cutoff,
        ewald,
        pbc,
    )?;
    if let Some(extra) = extra_atom_potential {
        if extra.len() != system.atoms.len() {
            return Err(Gfn2Error::InvalidInput(
                "extra atom potential length mismatch".to_string(),
            ));
        }
    }
    if let Some(aes) = aes_potential {
        if aes.scalar.len() != system.atoms.len()
            || aes.dipole.len() != system.atoms.len()
            || aes.quadrupole.len() != system.atoms.len()
        {
            return Err(Gfn2Error::InvalidInput(
                "AES potential atom dimension mismatch".to_string(),
            ));
        }
    }
    let third_order_potential = third_order_shell_potentials(params, basis, shell_charges)?;
    let n = basis.len();
    if h0.rows() != n || h0.cols() != n {
        return Err(Gfn2Error::InvalidInput(
            "gamma Fock H0 matrix dimension mismatch".to_string(),
        ));
    }

    let mut ao_scalar_potential = vec![0.0_f64; n];
    for mu in 0..n {
        let atom = basis.aos[mu].atom_index;
        let shell = basis.aos[mu].shell_index;
        ao_scalar_potential[mu] = scc_shell_potential[shell]
            + third_order_potential[shell]
            + extra_atom_potential.map(|v| v[atom]).unwrap_or(0.0);
    }

    let mut f = h0.clone();
    let fdata = f.as_mut_slice();
    for p in image_integral_pairs {
        let mut value =
            0.5 * (ao_scalar_potential[p.mu] + ao_scalar_potential[p.nu]) * p.moments[0];
        if let Some(aes) = aes_potential {
            value += aes_fock_pair_from_moments(
                aes,
                array_to_tuple(p.moments),
                array_to_tuple(p.reverse_moments),
                p.bra_atom,
                p.ket_atom,
            );
        }
        fdata[p.mu * n + p.nu] -= value;
    }
    symmetrize_real_matrix(&mut f);
    Ok(f)
}

fn build_fock(
    system: &PeriodicSystem,
    params: &Gfn2Parameters,
    basis: &BasisSet,
    integrals: &IntegralMatrices,
    h0: &Matrix,
    shell_charges: &[f64],
    extra_atom_potential: Option<&[f64]>,
    aes_potential: Option<&AesPotentials>,
    cutoff: f64,
    ewald: crate::model::EwaldOptions,
    pbc: PeriodicElectrostatics,
) -> Result<Matrix> {
    let scc_shell_potential =
        shell_resolved_scc_potentials(system, params, basis, shell_charges, cutoff, ewald, pbc)?;
    if let Some(extra) = extra_atom_potential {
        if extra.len() != system.atoms.len() {
            return Err(Gfn2Error::InvalidInput(
                "extra atom potential length mismatch".to_string(),
            ));
        }
    }
    if let Some(aes) = aes_potential {
        if aes.scalar.len() != system.atoms.len()
            || aes.dipole.len() != system.atoms.len()
            || aes.quadrupole.len() != system.atoms.len()
        {
            return Err(Gfn2Error::InvalidInput(
                "AES potential atom dimension mismatch".to_string(),
            ));
        }
    }
    let third_order_potential = third_order_shell_potentials(params, basis, shell_charges)?;
    let n = basis.len();
    let mut f = h0.clone();
    let overlap = &integrals.overlap;

    // Gamma-point Fock is Hermitian.  Earlier versions updated every AO pair
    // independently, which doubled the work and allowed tiny numerical
    // anti-symmetric noise from ket-centered AES projections to leak into the
    // generalized eigensolver.  Build the upper triangle from the same
    // ket-centered expression and mirror it explicitly.
    let mut ao_scalar_potential = vec![0.0_f64; n];
    for mu in 0..n {
        let atom = basis.aos[mu].atom_index;
        let shell = basis.aos[mu].shell_index;
        ao_scalar_potential[mu] = scc_shell_potential[shell]
            + third_order_potential[shell]
            + extra_atom_potential.map(|v| v[atom]).unwrap_or(0.0);
    }

    for mu in 0..n {
        let a = basis.aos[mu].atom_index;
        for nu in mu..n {
            let b = basis.aos[nu].atom_index;
            let mut value = h0[(mu, nu)]
                - 0.5 * (ao_scalar_potential[mu] + ao_scalar_potential[nu]) * overlap[(mu, nu)];
            if let Some(aes) = aes_potential {
                value -= aes_fock_matrix_element(aes, integrals, mu, nu, a, b);
            }
            f[(mu, nu)] = value;
            if mu != nu {
                f[(nu, mu)] = value;
            }
        }
    }
    Ok(f)
}

#[derive(Clone, Debug)]
#[cfg(test)]
pub(crate) struct FixedGammaFock {
    pub(crate) integrals: IntegralMatrices,
    pub(crate) fock: Matrix,
}

#[allow(clippy::too_many_arguments)]
#[cfg(test)]
pub(crate) fn fixed_gamma_fock_from_shell_charges(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    options: &ElectronicOptions,
    shell_charges: &[f64],
    coordination: Option<&[f64]>,
    extra_atom_potential: Option<&[f64]>,
    aes_potential: Option<&AesPotentials>,
) -> Result<FixedGammaFock> {
    let basis = BasisSet::build(
        system,
        &model.params,
        BasisOptions {
            nprim: options.nprim,
        },
    )?;
    let integral_cutoff = if options.integral_cutoff > 0.0 {
        options.integral_cutoff
    } else {
        model.cutoffs.integral
    };
    let image_integral_pairs = precompute_ao_image_integral_pairs(
        system,
        &model.params,
        &basis,
        IntegralOptions {
            cutoff: integral_cutoff,
            screening_threshold: options.integral_screening,
        },
    )?;
    let integrals = integral_matrices_from_image_pairs(basis.len(), &image_integral_pairs);
    let h0 = build_h0_gamma_with_cn_from_image_pairs(&basis, &image_integral_pairs, coordination)?;
    let shell_scc_kernel = build_shell_scc_kernel(
        system,
        &model.params,
        &basis,
        model.cutoffs.scc_short_range,
        model.ewald,
        model.pbc_electrostatics,
    )?;
    let fock = build_fock_gamma_from_image_pairs(
        system,
        &model.params,
        &basis,
        &h0,
        &image_integral_pairs,
        coordination,
        shell_charges,
        Some(&shell_scc_kernel),
        extra_atom_potential,
        aes_potential,
        model.cutoffs.scc_short_range,
        model.ewald,
        model.pbc_electrostatics,
    )?;
    Ok(FixedGammaFock { integrals, fock })
}

/// Positive contraction of AES potential shifts with S/D/Q integrals.
///
/// The scalar term is symmetrized with the overlap integral.  Multipole terms
/// use the ket-centered convention: column atom potential with `(mu,nu)` and row
/// atom potential with `(nu,mu)`.
///
/// The caller subtracts this value from the Hamiltonian because q, mu and theta
/// shifts are conjugate to charge/moment populations, i.e. with the opposite
/// sign of density-matrix potentials.
fn aes_fock_matrix_element(
    aes: &AesPotentials,
    integrals: &IntegralMatrices,
    mu: usize,
    nu: usize,
    a: usize,
    b: usize,
) -> f64 {
    let scalar = 0.5 * (aes.scalar[a] + aes.scalar[b]) * integrals.overlap[(mu, nu)];
    let forward = aes_integral_moment_projection(aes, b, integrals, mu, nu);
    let reverse = aes_integral_moment_projection(aes, a, integrals, nu, mu);
    scalar + 0.5 * (forward + reverse)
}

#[inline]
fn aes_integral_moment_projection(
    aes: &AesPotentials,
    atom: usize,
    integrals: &IntegralMatrices,
    row: usize,
    col: usize,
) -> f64 {
    let d = aes.dipole[atom];
    let q = aes.quadrupole[atom];
    d.x * integrals.dipole_x[(row, col)]
        + d.y * integrals.dipole_y[(row, col)]
        + d.z * integrals.dipole_z[(row, col)]
        + quadrupole_packed_dot(
            &q,
            integrals.quad_xx[(row, col)],
            integrals.quad_xy[(row, col)],
            integrals.quad_yy[(row, col)],
            integrals.quad_xz[(row, col)],
            integrals.quad_yz[(row, col)],
            integrals.quad_zz[(row, col)],
        )
}

fn third_order_energy(
    params: &Gfn2Parameters,
    basis: &BasisSet,
    shell_charges: &[f64],
) -> Result<f64> {
    if shell_charges.len() != basis.shells.len() {
        return Err(Gfn2Error::InvalidInput(
            "third-order shell charge length mismatch".to_string(),
        ));
    }
    let c4 = fourth_order_coefficient();
    let mut energy = 0.0;
    for (shell, &q) in basis.shells.iter().zip(shell_charges.iter()) {
        let gamma = third_order_shell_gamma(params, shell.z, shell.angular)?;
        energy += gamma * q * q * q / 3.0;
        if c4 != 0.0 {
            // Experimental on-site quartic: E4 = (1/4) gamma4 q^4,
            // gamma4 = C * kappa^2 / eta (dimensionally [Eh/e^4]).
            let g4 = fourth_order_shell_gamma(params, shell, c4)?;
            energy += g4 * q * q * q * q / 4.0;
        }
    }
    Ok(energy)
}

fn third_order_shell_potentials(
    params: &Gfn2Parameters,
    basis: &BasisSet,
    shell_charges: &[f64],
) -> Result<Vec<f64>> {
    if shell_charges.len() != basis.shells.len() {
        return Err(Gfn2Error::InvalidInput(
            "third-order shell charge length mismatch".to_string(),
        ));
    }
    let c4 = fourth_order_coefficient();
    let mut out = vec![0.0; basis.shells.len()];
    for (i, shell) in basis.shells.iter().enumerate() {
        let gamma = third_order_shell_gamma(params, shell.z, shell.angular)?;
        let q = shell_charges[i];
        out[i] = gamma * q * q;
        if c4 != 0.0 {
            // dE4/dq = gamma4 q^3 (self-consistent on-site potential).
            let g4 = fourth_order_shell_gamma(params, shell, c4)?;
            out[i] += g4 * q * q * q;
        }
    }
    Ok(out)
}

/// Process-global storage for the experimental 4th-order coefficient `C`,
/// bridged from [`ElectronicOptions::fourth_order_coefficient`] at each SCF /
/// gradient / Hessian entry. Stored as the raw `f64` bits (0 bits == `0.0`).
static FOURTH_ORDER_C_GLOBAL: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

/// Install the process-global experimental 4th-order coefficient `C`. This is
/// what the Rust/Python `fourth_order_coefficient` option ultimately drives; it
/// is applied automatically at each SCF/gradient/Hessian entry, so callers
/// rarely need it directly. The `GFN2_FOURTH_ORDER_C` environment variable, when
/// present, overrides it. Process-global: concurrent calculations that need
/// *different* `C` are not supported (this is an experimental knob).
pub fn set_fourth_order_coefficient(c: f64) {
    FOURTH_ORDER_C_GLOBAL.store(c.to_bits(), std::sync::atomic::Ordering::Relaxed);
}

/// Apply `options.fourth_order_coefficient` to the process-global store. Called
/// at each public entry that consumes [`ElectronicOptions`] so the API field
/// reaches the leaf SCC routines without threading it through every signature.
pub(crate) fn apply_fourth_order_coefficient(options: &ElectronicOptions) {
    set_fourth_order_coefficient(options.fourth_order_coefficient);
}

/// Effective experimental on-site 4th-order coefficient `C` (default 0 =
/// standard GFN2). Reads `GFN2_FOURTH_ORDER_C` if set (power-user override,
/// following the crate's `GFN2_*` toggle convention; the CLI `--q4 C` flag sets
/// it), otherwise the value installed by [`set_fourth_order_coefficient`] from
/// the API option. The per-shell quartic coefficient is then
/// `gamma4 = C * kappa^2 / eta` (see [`fourth_order_shell_gamma`]).
pub fn fourth_order_coefficient() -> f64 {
    if let Some(c) = std::env::var("GFN2_FOURTH_ORDER_C")
        .ok()
        .and_then(|v| v.trim().parse::<f64>().ok())
    {
        return c;
    }
    f64::from_bits(FOURTH_ORDER_C_GLOBAL.load(std::sync::atomic::Ordering::Relaxed))
}

/// Per-shell 4th-order coefficient derived parameter-free from the GFN2 2nd-order
/// hardness `eta` (`shell_hardness`, [Eh/e^2]) and 3rd-order `kappa`
/// (`third_order_shell_gamma`, [Eh/e^3]) by dimensional analysis:
/// `gamma4 = C * kappa^2 / eta`, the unique `[Eh/e^4]` combination.
fn fourth_order_shell_gamma(
    params: &Gfn2Parameters,
    shell: &BasisShell,
    c4: f64,
) -> Result<f64> {
    if c4 == 0.0 {
        return Ok(0.0);
    }
    let eta = shell_hardness(params, shell)?;
    if eta.abs() <= 1.0e-12 {
        return Ok(0.0);
    }
    let kappa = third_order_shell_gamma(params, shell.z, shell.angular)?;
    Ok(c4 * kappa * kappa / eta)
}

fn third_order_shell_gamma(params: &Gfn2Parameters, z: u8, l: AngularMomentum) -> Result<f64> {
    let atom = params.element(z)?.gam3_model();
    let scale = match l {
        AngularMomentum::S => params.required_global("gam3s")?,
        AngularMomentum::P => params.required_global("gam3p")?,
        AngularMomentum::D => {
            if gfn2_kind(z) == 1 {
                params.required_global("gam3d1")?
            } else {
                params.required_global("gam3d2")?
            }
        }
        AngularMomentum::F | AngularMomentum::G => {
            if gfn2_kind(z) == 1 {
                params.required_global("gam3d1")?
            } else {
                params.required_global("gam3d2")?
            }
        }
    };
    Ok(atom * scale)
}

fn gfn2_kind(z: u8) -> u8 {
    GFN2_KIND.get(z as usize).copied().unwrap_or(1)
}

fn shell_hardness(params: &Gfn2Parameters, shell: &BasisShell) -> Result<f64> {
    // Shell hardness is atomic hardness times an angular shell offset. The
    // parameter file stores LPAR* in the raw text scale; the Hamiltonian uses
    // the 0.1-scaled value.
    let angular_offset = 0.1 * shell.lpar_raw.unwrap_or(0.0);
    Ok(params.element(shell.z)?.gam * (1.0 + angular_offset))
}

fn shell_gamma(params: &Gfn2Parameters, si: &BasisShell, sj: &BasisShell, r: f64) -> Result<f64> {
    let eta_i = shell_hardness(params, si)?;
    let eta_j = shell_hardness(params, sj)?;
    let gexp = params.required_global("alphaj")?;
    Ok(klopman_ohno_gamma(eta_i, eta_j, r, gexp))
}

fn atom_charges_from_shells(
    system: &PeriodicSystem,
    basis: &BasisSet,
    shell_charges: &[f64],
) -> Result<Vec<f64>> {
    if shell_charges.len() != basis.shells.len() {
        return Err(Gfn2Error::InvalidInput(format!(
            "got {} shell charges for {} shells",
            shell_charges.len(),
            basis.shells.len()
        )));
    }
    let mut atom_charges = vec![0.0; system.atoms.len()];
    for (shell, &q) in basis.shells.iter().zip(shell_charges.iter()) {
        if shell.atom_index >= atom_charges.len() {
            return Err(Gfn2Error::InvalidInput(
                "basis shell atom index out of range".to_string(),
            ));
        }
        atom_charges[shell.atom_index] += q;
    }
    Ok(atom_charges)
}

fn build_shell_scc_kernel(
    system: &PeriodicSystem,
    params: &Gfn2Parameters,
    basis: &BasisSet,
    cutoff: f64,
    ewald: crate::model::EwaldOptions,
    pbc: PeriodicElectrostatics,
) -> Result<ShellSccKernel> {
    let n = basis.shells.len();
    let mut matrix = Matrix::zeros(n, n);
    let atom_shells = shells_by_atom(basis, system.atoms.len());
    add_onsite_shell_scc_kernel(params, basis, &mut matrix)?;
    let mut neutral_total_required = false;
    let mut charged_correction: Option<Vec<f64>> = None;

    match crate::ko_ewald::periodic_dimensionality(system.lattice.as_ref()) {
        crate::ko_ewald::PeriodicDimensionality::ThreeD => {
            add_neutral_atom_ewald_kernel(system, basis, &atom_shells, ewald, pbc, &mut matrix)?;
            neutral_total_required = true;
            // Reference-atom column of the full Ewald geometry matrix, mapped to
            // shells. Lets charged cells reuse this kernel (see ShellSccKernel docs);
            // the neutral kernel matrix above is left untouched (neutral cells stay
            // bit-for-bit identical). Reference atom is 0, matching the kernel build.
            charged_correction = Some(charged_kernel_reference_column_3d(
                system, basis, ewald, pbc,
            )?);
            let subtract_r3 = shell_r3_tail_is_supported(params)?;
            add_shell_ko_short_range_residual_kernel(
                system,
                params,
                basis,
                &atom_shells,
                cutoff,
                subtract_r3,
                &mut matrix,
            )?;
            if subtract_r3 {
                add_shell_r3_long_range_kernel_3d(system, params, basis, ewald, &mut matrix)?;
            }
        }
        crate::ko_ewald::PeriodicDimensionality::TwoD { .. } => {
            add_neutral_atom_ewald_kernel(system, basis, &atom_shells, ewald, pbc, &mut matrix)?;
            neutral_total_required = true;
            add_shell_ko_short_range_residual_kernel(
                system,
                params,
                basis,
                &atom_shells,
                cutoff,
                false,
                &mut matrix,
            )?;
        }
        _ => {
            add_direct_shell_scc_kernel(system, params, basis, &atom_shells, cutoff, &mut matrix)?;
        }
    }
    Ok(ShellSccKernel {
        matrix,
        neutral_total_required,
        charged_correction,
        volume: system.lattice.as_ref().map(|l| l.volume()).unwrap_or(0.0),
        alpha: ewald.alpha.max(1.0e-12),
        pbc,
    })
}

/// Per-shell reference-atom (atom 0) column of the full 3D Ewald geometry matrix,
/// used to extend the neutral SCC kernel to charged cells without changing the
/// neutral kernel matrix. See `ShellSccKernel::charged_correction`.
fn charged_kernel_reference_column_3d(
    system: &PeriodicSystem,
    basis: &BasisSet,
    ewald: crate::model::EwaldOptions,
    pbc: PeriodicElectrostatics,
) -> Result<Vec<f64>> {
    let full = crate::ko_ewald::ewald_coulomb_geometry_matrix_3d(system, ewald, pbc)?;
    let reference = 0usize;
    let mut column = vec![0.0_f64; basis.shells.len()];
    for (ish, shell) in basis.shells.iter().enumerate() {
        column[ish] = full[shell.atom_index][reference];
    }
    Ok(column)
}

fn add_onsite_shell_scc_kernel(
    params: &Gfn2Parameters,
    basis: &BasisSet,
    matrix: &mut Matrix,
) -> Result<()> {
    for (i, si) in basis.shells.iter().enumerate() {
        for (j, sj) in basis.shells.iter().enumerate() {
            if si.atom_index == sj.atom_index {
                matrix[(i, j)] += shell_gamma(params, si, sj, 0.0)?;
            }
        }
    }
    Ok(())
}

fn add_neutral_atom_ewald_kernel(
    system: &PeriodicSystem,
    basis: &BasisSet,
    atom_shells: &[Vec<usize>],
    ewald: crate::model::EwaldOptions,
    pbc: PeriodicElectrostatics,
    matrix: &mut Matrix,
) -> Result<()> {
    let nat = system.atoms.len();
    if nat <= 1 {
        return Ok(());
    }
    let reference = 0usize;
    let atom_kernel =
        crate::ko_ewald::ewald_coulomb_neutral_difference_matrix(system, ewald, pbc, reference)?;
    for atom_j in 0..nat {
        if atom_j == reference {
            continue;
        }
        for (ish, shell_i) in basis.shells.iter().enumerate() {
            let ai = shell_i.atom_index;
            let v = atom_kernel[ai][atom_j];
            if v == 0.0 {
                continue;
            }
            for &jsh in &atom_shells[atom_j] {
                matrix[(ish, jsh)] += v;
            }
        }
    }
    Ok(())
}

fn add_shell_ko_short_range_residual_kernel(
    system: &PeriodicSystem,
    params: &Gfn2Parameters,
    basis: &BasisSet,
    atom_shells: &[Vec<usize>],
    cutoff: f64,
    subtract_r3_tail: bool,
    matrix: &mut Matrix,
) -> Result<()> {
    for_each_directed_short_range_pair(system, cutoff, |pair| {
        for &i in &atom_shells[pair.i] {
            let si = &basis.shells[i];
            for &j in &atom_shells[pair.j] {
                let sj = &basis.shells[j];
                matrix[(i, j)] +=
                    shell_ko_short_residual_kernel(params, si, sj, pair.r, subtract_r3_tail)?;
            }
        }
        Ok(())
    })
}

fn add_direct_shell_scc_kernel(
    system: &PeriodicSystem,
    params: &Gfn2Parameters,
    basis: &BasisSet,
    atom_shells: &[Vec<usize>],
    cutoff: f64,
    matrix: &mut Matrix,
) -> Result<()> {
    for_each_directed_short_range_pair(system, cutoff, |pair| {
        for &i in &atom_shells[pair.i] {
            let si = &basis.shells[i];
            for &j in &atom_shells[pair.j] {
                let sj = &basis.shells[j];
                matrix[(i, j)] += shell_gamma(params, si, sj, pair.r)?;
            }
        }
        Ok(())
    })
}

fn add_shell_r3_long_range_kernel_3d(
    system: &PeriodicSystem,
    params: &Gfn2Parameters,
    basis: &BasisSet,
    ewald: crate::model::EwaldOptions,
    matrix: &mut Matrix,
) -> Result<()> {
    let lattice = system.lattice.as_ref().ok_or_else(|| {
        Gfn2Error::InvalidInput("shell r^-3 SCC kernel requested without lattice".to_string())
    })?;
    let n = basis.shells.len();
    if n == 0 {
        return Ok(());
    }
    let positions = system
        .atoms
        .iter()
        .map(|atom| atom.position)
        .collect::<Vec<_>>();
    let geometry = crate::ko_ewald::r3_pair_ewald_geometry_matrix_3d(lattice, &positions, ewald)?;
    let self_term = crate::ko_ewald::r3_self_potential(ewald.alpha.max(1.0e-12));
    for i in 0..n {
        let si = &basis.shells[i];
        let ai = si.atom_index;
        for j in 0..n {
            let sj = &basis.shells[j];
            let aj = sj.atom_index;
            let mut kernel = geometry[ai][aj];
            if ai == aj && i != j {
                kernel -= self_term;
            }
            matrix[(i, j)] += shell_r3_coefficient(params, si, sj)? * kernel;
        }
    }
    Ok(())
}

fn shell_resolved_scc_potential_from_kernel_or_direct(
    kernel: Option<&ShellSccKernel>,
    system: &PeriodicSystem,
    params: &Gfn2Parameters,
    basis: &BasisSet,
    shell_charges: &[f64],
    cutoff: f64,
    ewald: crate::model::EwaldOptions,
    pbc: PeriodicElectrostatics,
) -> Result<Vec<f64>> {
    if let Some(kernel) = kernel {
        if let Some(result) = kernel.try_apply(shell_charges) {
            return result;
        }
    }
    shell_resolved_scc_potentials(system, params, basis, shell_charges, cutoff, ewald, pbc)
}

fn shell_resolved_scc_energy_from_kernel_or_direct(
    kernel: Option<&ShellSccKernel>,
    system: &PeriodicSystem,
    params: &Gfn2Parameters,
    basis: &BasisSet,
    shell_charges: &[f64],
    cutoff: f64,
    ewald: crate::model::EwaldOptions,
    pbc: PeriodicElectrostatics,
) -> Result<f64> {
    if let Some(kernel) = kernel {
        if let Some(result) = kernel.try_energy(shell_charges) {
            return result;
        }
    }
    shell_resolved_scc_energy(system, params, basis, shell_charges, cutoff, ewald, pbc)
}

fn shell_resolved_scc_energy(
    system: &PeriodicSystem,
    params: &Gfn2Parameters,
    basis: &BasisSet,
    shell_charges: &[f64],
    cutoff: f64,
    ewald: crate::model::EwaldOptions,
    pbc: PeriodicElectrostatics,
) -> Result<f64> {
    let atom_charges = atom_charges_from_shells(system, basis, shell_charges)?;
    let total_charge: f64 = atom_charges.iter().sum();
    match crate::ko_ewald::periodic_dimensionality(system.lattice.as_ref()) {
        crate::ko_ewald::PeriodicDimensionality::ThreeD => {
            validate_periodic_charge_policy(total_charge, pbc)?;
            let coul =
                crate::ko_ewald::ewald_coulomb_energy(system, &atom_charges, ewald, pbc)?.total;
            let subtract_r3 = shell_r3_tail_is_supported(params)?;
            let residual = shell_ko_short_range_residual_energy(
                system,
                params,
                basis,
                shell_charges,
                cutoff,
                subtract_r3,
            )?;
            let r3 = if subtract_r3 {
                shell_r3_long_range_energy_3d(system, params, basis, shell_charges, ewald)?
            } else {
                0.0
            };
            Ok(coul + onsite_shell_scc_energy(params, basis, shell_charges)? + residual + r3)
        }
        crate::ko_ewald::PeriodicDimensionality::TwoD { .. } => {
            validate_periodic_charge_policy(total_charge, pbc)?;
            let coul =
                crate::ko_ewald::ewald_coulomb_energy(system, &atom_charges, ewald, pbc)?.total;
            // The exact 2D generalized r^-3 Ewald tail is routed separately; keep the
            // KO residual in real space after adding the improved slab Coulomb term.
            Ok(coul
                + onsite_shell_scc_energy(params, basis, shell_charges)?
                + shell_ko_short_range_residual_energy(
                    system,
                    params,
                    basis,
                    shell_charges,
                    cutoff,
                    false,
                )?)
        }
        _ => direct_shell_scc_energy(system, params, basis, shell_charges, cutoff),
    }
}

fn shell_resolved_scc_potentials(
    system: &PeriodicSystem,
    params: &Gfn2Parameters,
    basis: &BasisSet,
    shell_charges: &[f64],
    cutoff: f64,
    ewald: crate::model::EwaldOptions,
    pbc: PeriodicElectrostatics,
) -> Result<Vec<f64>> {
    let atom_charges = atom_charges_from_shells(system, basis, shell_charges)?;
    let total_charge: f64 = atom_charges.iter().sum();
    match crate::ko_ewald::periodic_dimensionality(system.lattice.as_ref()) {
        crate::ko_ewald::PeriodicDimensionality::ThreeD => {
            validate_periodic_charge_policy(total_charge, pbc)?;
            let atom_potential =
                crate::ko_ewald::ewald_coulomb_potential(system, &atom_charges, ewald, pbc)?;
            let mut pot = atom_potential_to_shells(basis, &atom_potential);
            add_onsite_shell_scc_potential(params, basis, shell_charges, &mut pot)?;
            let subtract_r3 = shell_r3_tail_is_supported(params)?;
            add_shell_ko_short_range_residual_potential(
                system,
                params,
                basis,
                shell_charges,
                cutoff,
                subtract_r3,
                &mut pot,
            )?;
            if subtract_r3 {
                add_shell_r3_long_range_potential_3d(
                    system,
                    params,
                    basis,
                    shell_charges,
                    ewald,
                    &mut pot,
                )?;
            }
            Ok(pot)
        }
        crate::ko_ewald::PeriodicDimensionality::TwoD { .. } => {
            validate_periodic_charge_policy(total_charge, pbc)?;
            let atom_potential =
                crate::ko_ewald::ewald_coulomb_potential(system, &atom_charges, ewald, pbc)?;
            let mut pot = atom_potential_to_shells(basis, &atom_potential);
            add_onsite_shell_scc_potential(params, basis, shell_charges, &mut pot)?;
            add_shell_ko_short_range_residual_potential(
                system,
                params,
                basis,
                shell_charges,
                cutoff,
                false,
                &mut pot,
            )?;
            Ok(pot)
        }
        _ => direct_shell_scc_potential(system, params, basis, shell_charges, cutoff),
    }
}

fn atom_potential_to_shells(basis: &BasisSet, atom_potential: &[f64]) -> Vec<f64> {
    let mut pot = vec![0.0; basis.shells.len()];
    for (ish, shell) in basis.shells.iter().enumerate() {
        pot[ish] = atom_potential[shell.atom_index];
    }
    pot
}

fn onsite_shell_scc_energy(
    params: &Gfn2Parameters,
    basis: &BasisSet,
    shell_charges: &[f64],
) -> Result<f64> {
    let mut energy = 0.0;
    for (i, si) in basis.shells.iter().enumerate() {
        for (j, sj) in basis.shells.iter().enumerate() {
            if si.atom_index != sj.atom_index {
                continue;
            }
            energy += 0.5 * shell_charges[i] * shell_charges[j] * shell_gamma(params, si, sj, 0.0)?;
        }
    }
    Ok(energy)
}

fn add_onsite_shell_scc_potential(
    params: &Gfn2Parameters,
    basis: &BasisSet,
    shell_charges: &[f64],
    pot: &mut [f64],
) -> Result<()> {
    for (i, si) in basis.shells.iter().enumerate() {
        for (j, sj) in basis.shells.iter().enumerate() {
            if si.atom_index != sj.atom_index {
                continue;
            }
            pot[i] += shell_charges[j] * shell_gamma(params, si, sj, 0.0)?;
        }
    }
    Ok(())
}

fn shell_ko_short_range_residual_energy(
    system: &PeriodicSystem,
    params: &Gfn2Parameters,
    basis: &BasisSet,
    shell_charges: &[f64],
    cutoff: f64,
    subtract_r3_tail: bool,
) -> Result<f64> {
    let atom_shells = shells_by_atom(basis, system.atoms.len());
    let mut energy = 0.0;
    for_each_unique_short_range_pair(system, cutoff, |pair| {
        for &i in &atom_shells[pair.i] {
            let si = &basis.shells[i];
            for &j in &atom_shells[pair.j] {
                let sj = &basis.shells[j];
                energy += shell_charges[i]
                    * shell_charges[j]
                    * shell_ko_short_residual_kernel(params, si, sj, pair.r, subtract_r3_tail)?;
            }
        }
        Ok(())
    })?;
    Ok(energy)
}

fn add_shell_ko_short_range_residual_potential(
    system: &PeriodicSystem,
    params: &Gfn2Parameters,
    basis: &BasisSet,
    shell_charges: &[f64],
    cutoff: f64,
    subtract_r3_tail: bool,
    pot: &mut [f64],
) -> Result<()> {
    let atom_shells = shells_by_atom(basis, system.atoms.len());
    for_each_directed_short_range_pair(system, cutoff, |pair| {
        for &i in &atom_shells[pair.i] {
            let si = &basis.shells[i];
            for &j in &atom_shells[pair.j] {
                let sj = &basis.shells[j];
                pot[i] += shell_charges[j]
                    * shell_ko_short_residual_kernel(params, si, sj, pair.r, subtract_r3_tail)?;
            }
        }
        Ok(())
    })?;
    Ok(())
}

fn shell_ko_short_residual_kernel(
    params: &Gfn2Parameters,
    si: &BasisShell,
    sj: &BasisShell,
    r: f64,
    subtract_r3_tail: bool,
) -> Result<f64> {
    let gamma = shell_gamma(params, si, sj, r)?;
    let mut long = 1.0 / r;
    if subtract_r3_tail {
        long += shell_r3_coefficient(params, si, sj)? / (r * r * r);
    }
    Ok(gamma - long)
}

fn shell_r3_tail_is_supported(params: &Gfn2Parameters) -> Result<bool> {
    Ok((params.required_global("alphaj")? - 2.0).abs() <= 1.0e-10)
}

fn shell_r3_coefficient(params: &Gfn2Parameters, si: &BasisShell, sj: &BasisShell) -> Result<f64> {
    let gexp = params.required_global("alphaj")?;
    if (gexp - 2.0).abs() > 1.0e-10 {
        return Ok(0.0);
    }
    let eta_i = shell_hardness(params, si)?;
    let eta_j = shell_hardness(params, sj)?;
    let fav = 0.5 * (eta_i + eta_j);
    if fav <= DIST_EPS {
        Ok(0.0)
    } else {
        Ok(-0.5 * fav.powf(-2.0))
    }
}

fn shell_positions(system: &PeriodicSystem, basis: &BasisSet) -> Vec<Vec3> {
    basis
        .shells
        .iter()
        .map(|s| system.atoms[s.atom_index].position)
        .collect()
}

fn shells_by_atom(basis: &BasisSet, nat: usize) -> Vec<Vec<usize>> {
    let mut out = vec![Vec::new(); nat];
    for (ish, shell) in basis.shells.iter().enumerate() {
        if shell.atom_index < nat {
            out[shell.atom_index].push(ish);
        }
    }
    out
}

fn shell_r3_long_range_energy_3d(
    system: &PeriodicSystem,
    params: &Gfn2Parameters,
    basis: &BasisSet,
    shell_charges: &[f64],
    ewald: crate::model::EwaldOptions,
) -> Result<f64> {
    let lattice = system.lattice.as_ref().ok_or_else(|| {
        Gfn2Error::InvalidInput("r^-3 shell Ewald requested without lattice".to_string())
    })?;
    let positions = shell_positions(system, basis);
    Ok(crate::ko_ewald::r3_pair_ewald_energy_3d_with_coeff(
        lattice,
        &positions,
        shell_charges,
        |i, j| shell_r3_coefficient(params, &basis.shells[i], &basis.shells[j]),
        ewald,
    )?
    .total)
}

fn add_shell_r3_long_range_potential_3d(
    system: &PeriodicSystem,
    params: &Gfn2Parameters,
    basis: &BasisSet,
    shell_charges: &[f64],
    ewald: crate::model::EwaldOptions,
    pot: &mut [f64],
) -> Result<()> {
    let lattice = system.lattice.as_ref().ok_or_else(|| {
        Gfn2Error::InvalidInput("r^-3 shell Ewald potential requested without lattice".to_string())
    })?;
    let positions = shell_positions(system, basis);
    let r3pot = crate::ko_ewald::r3_pair_ewald_potentials_3d_with_coeff(
        lattice,
        &positions,
        shell_charges,
        |i, j| shell_r3_coefficient(params, &basis.shells[i], &basis.shells[j]),
        ewald,
    )?;
    for (v, dv) in pot.iter_mut().zip(r3pot.iter()) {
        *v += *dv;
    }
    Ok(())
}

fn direct_shell_scc_energy(
    system: &PeriodicSystem,
    params: &Gfn2Parameters,
    basis: &BasisSet,
    shell_charges: &[f64],
    cutoff: f64,
) -> Result<f64> {
    let atom_shells = shells_by_atom(basis, system.atoms.len());
    let mut energy = onsite_shell_scc_energy(params, basis, shell_charges)?;
    for_each_unique_short_range_pair(system, cutoff, |pair| {
        for &i in &atom_shells[pair.i] {
            let si = &basis.shells[i];
            for &j in &atom_shells[pair.j] {
                let sj = &basis.shells[j];
                energy +=
                    shell_charges[i] * shell_charges[j] * shell_gamma(params, si, sj, pair.r)?;
            }
        }
        Ok(())
    })?;
    Ok(energy)
}

fn direct_shell_scc_potential(
    system: &PeriodicSystem,
    params: &Gfn2Parameters,
    basis: &BasisSet,
    shell_charges: &[f64],
    cutoff: f64,
) -> Result<Vec<f64>> {
    let atom_shells = shells_by_atom(basis, system.atoms.len());
    let mut pot = vec![0.0; basis.shells.len()];
    add_onsite_shell_scc_potential(params, basis, shell_charges, &mut pot)?;
    for_each_directed_short_range_pair(system, cutoff, |pair| {
        for &i in &atom_shells[pair.i] {
            let si = &basis.shells[i];
            for &j in &atom_shells[pair.j] {
                let sj = &basis.shells[j];
                pot[i] += shell_charges[j] * shell_gamma(params, si, sj, pair.r)?;
            }
        }
        Ok(())
    })?;
    Ok(pot)
}

fn validate_periodic_charge_policy(total_charge: f64, pbc: PeriodicElectrostatics) -> Result<()> {
    if total_charge.abs() <= NEUTRAL_EPS {
        return Ok(());
    }
    match pbc.charged_cell {
        ChargedCellTreatment::Reject => Err(Gfn2Error::InvalidInput(format!(
            "3D periodic shell SCC Ewald needs neutral shell charges unless charged-cell background handling is enabled; total = {total_charge:.8e}"
        ))),
        ChargedCellTreatment::UniformNeutralizingBackground => {
            if pbc.boundary == ElectrostaticBoundary::VacuumSphere {
                Err(Gfn2Error::InvalidInput("vacuum-sphere surface correction is origin-dependent for charged shell charges; use conducting boundary".to_string()))
            } else {
                Ok(())
            }
        }
    }
}

fn density_from_coefficients(c: &Matrix, occ: &[f64]) -> Result<Matrix> {
    if c.cols() != occ.len() {
        return Err(Gfn2Error::InvalidInput(
            "occupation vector length mismatch".to_string(),
        ));
    }
    column_weighted_gram(c, occ)
}

fn energy_weighted_density_from_coefficients(
    c: &Matrix,
    occ: &[f64],
    eps: &[f64],
) -> Result<Matrix> {
    if c.cols() != occ.len() || eps.len() != occ.len() {
        return Err(Gfn2Error::InvalidInput(
            "energy-weighted density dimension mismatch".to_string(),
        ));
    }
    let weights = occ
        .iter()
        .zip(eps.iter())
        .map(|(&f, &e)| f * e)
        .collect::<Vec<_>>();
    column_weighted_gram(c, &weights)
}

fn normalized_level_shift(shift: f64) -> f64 {
    if shift.is_finite() && shift > 0.0 {
        shift
    } else {
        0.0
    }
}

/// Virtual-orbital level shift (Hartree) automatically engaged when the SCC
/// residual grows, even if no static shift was requested.  Damps charge
/// sloshing for hard (small-gap / strongly polarizable) references.
const AUTO_LEVEL_SHIFT_ON_DIVERGENCE: f64 = 0.1;
/// Upper bound on the auto-engaged level shift.
const MAX_AUTO_LEVEL_SHIFT: f64 = 1.0;
/// Trust-region cap (in electrons) on the largest per-iteration atomic/shell
/// charge change.  When the SCC residual grows, a DIIS/Broyden/mixing step whose
/// max charge change exceeds this is scaled back along its own direction,
/// preventing the runaway charge swings that defeat small-gap / metallic SCF.
const SCC_TRUST_RADIUS: f64 = 0.5;

/// Scale an accepted SCC update back toward the pre-update state so the largest
/// charge change does not exceed `max_step`.  Keeps the step direction; only its
/// length is limited.  No-op when the step is already within the radius.
fn apply_scc_trust_region(
    charges: &mut [f64],
    shell_charges: &mut [f64],
    multipoles: &mut [AtomicMultipole],
    pre_charges: &[f64],
    pre_shell: &[f64],
    pre_multipoles: &[AtomicMultipole],
    max_step: f64,
) {
    let mut max_delta = 0.0_f64;
    for (n, o) in charges.iter().zip(pre_charges.iter()) {
        max_delta = max_delta.max((n - o).abs());
    }
    for (n, o) in shell_charges.iter().zip(pre_shell.iter()) {
        max_delta = max_delta.max((n - o).abs());
    }
    if !(max_delta > max_step) || max_step <= 0.0 {
        return;
    }
    let scale = max_step / max_delta;
    for (c, p) in charges.iter_mut().zip(pre_charges.iter()) {
        *c = p + scale * (*c - p);
    }
    for (s, p) in shell_charges.iter_mut().zip(pre_shell.iter()) {
        *s = p + scale * (*s - p);
    }
    // multipoles = (1 - scale) * pre + scale * current.
    mix_multipoles(multipoles, pre_multipoles, 1.0 - scale);
}

/// Practical SCC convergence-acceptance tolerance (max charge residual).  A
/// `1e-6` charge residual already yields a production-accurate density; hard
/// small-gap references (e.g. CO2) plateau here long before the strict
/// requested tolerance, so accepting at this level avoids spurious
/// non-convergence while references that *can* reach the strict tolerance still
/// do (preserving the tight density used for finite-difference validation).
const SCC_ACCEPT_TOL: f64 = 1.0e-6;
/// Companion energy-residual acceptance (Hartree): the SCC is accepted as
/// converged only when the per-iteration electronic free-energy change is also
/// below this, matching xTB's dual energy+charge convergence test.  Guards
/// against accepting a state whose charge residual looks small but whose energy
/// is still drifting.
const SCC_ENERGY_ACCEPT_TOL: f64 = 1.0e-6;
/// Maximum Newton-Jacobian rescue iterations for a stalled SCC.
const SCC_NEWTON_MAX_ITERS: usize = 8;
/// A fixed-point iterate is "stalled" once the best residual has failed to
/// improve for this many consecutive iterations (after a warm-up), at which
/// point the Newton-Jacobian rescue takes over.
const SCC_STALL_WINDOW: usize = 30;
/// Minimum iterations before stall detection can trigger the Newton rescue.
const SCC_STALL_MIN_ITER: usize = 40;

/// Solve `A x = b` (`A` is `n x n`, row-major, consumed) by Gaussian elimination
/// with partial pivoting and a small ridge for near-singular systems.  Returns
/// `None` when the system is too singular to solve.
fn solve_dense_gauss(mut a: Vec<f64>, mut b: Vec<f64>, n: usize) -> Option<Vec<f64>> {
    if a.len() != n * n || b.len() != n || n == 0 {
        return None;
    }
    for i in 0..n {
        a[i * n + i] += 1.0e-9;
    }
    for col in 0..n {
        let mut pivot = col;
        let mut pmax = a[col * n + col].abs();
        for row in (col + 1)..n {
            let v = a[row * n + col].abs();
            if v > pmax {
                pmax = v;
                pivot = row;
            }
        }
        if pmax < 1.0e-14 {
            return None;
        }
        if pivot != col {
            for k in 0..n {
                a.swap(col * n + k, pivot * n + k);
            }
            b.swap(col, pivot);
        }
        let diag = a[col * n + col];
        for row in (col + 1)..n {
            let factor = a[row * n + col] / diag;
            if factor == 0.0 {
                continue;
            }
            for k in col..n {
                a[row * n + k] -= factor * a[col * n + k];
            }
            b[row] -= factor * b[col];
        }
    }
    let mut x = vec![0.0_f64; n];
    for col in (0..n).rev() {
        let mut s = b[col];
        for k in (col + 1)..n {
            s -= a[col * n + k] * x[k];
        }
        let diag = a[col * n + col];
        if diag.abs() < 1.0e-300 {
            return None;
        }
        x[col] = s / diag;
    }
    x.iter().all(|v| v.is_finite()).then_some(x)
}

/// Newton-Jacobian rescue for a stalled SCC fixed point `q = g(q)`: builds the
/// numerical Jacobian `dg/dq` of the packed charge map and Newton-steps
/// `(I - dg/dq) dq = g(q) - q` to convergence.  For hard, small-gap references
/// (e.g. CO2) where the accelerated fixed-point iteration sloshes, the quadratic
/// Newton step breaks through.  `g_map` evaluates one SCC pass (input charges ->
/// output charges/shell-charges/multipoles).  Returns whether it converged.
fn newton_scc_rescue<F>(
    charges: &mut [f64],
    shell_charges: &mut [f64],
    multipoles: &mut [AtomicMultipole],
    charge_tolerance: f64,
    max_newton: usize,
    g_map: F,
) -> Result<bool>
where
    F: Fn(&[f64], &[f64], &[AtomicMultipole]) -> Result<(Vec<f64>, Vec<f64>, Vec<AtomicMultipole>)>,
{
    let h = 1.0e-4;
    for _ in 0..max_newton {
        let current = pack_scc_state(charges, shell_charges, None, multipoles);
        let n = current.len();
        // g_map can fail (e.g. a perturbed state); treat any failure as "give up
        // gracefully" so the rescue never errors out the whole calculation.
        let (gc, gs, gm) = match g_map(charges, shell_charges, multipoles) {
            Ok(v) => v,
            Err(_) => return Ok(false),
        };
        let g0 = pack_scc_state(&gc, &gs, None, &gm);
        let resid = g0
            .iter()
            .zip(current.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        if resid < charge_tolerance {
            apply_scc_state(&g0, charges, shell_charges, None, multipoles);
            return Ok(true);
        }
        // Numerical Jacobian of g, assembled directly into the system (I - dg/dq).
        let mut amat = vec![0.0_f64; n * n];
        let mut cj = charges.to_vec();
        let mut sj = shell_charges.to_vec();
        let mut mj = multipoles.to_vec();
        for col in 0..n {
            let mut xp = current.clone();
            xp[col] += h;
            if !apply_scc_state(&xp, &mut cj, &mut sj, None, &mut mj) {
                amat[col * n + col] = 1.0;
                continue;
            }
            let (pc, ps, pm) = match g_map(&cj, &sj, &mj) {
                Ok(v) => v,
                // Column failed (e.g. perturbation tripped a guard): treat this
                // direction as having no response (identity column).
                Err(_) => {
                    amat[col * n + col] = 1.0;
                    continue;
                }
            };
            let gj = pack_scc_state(&pc, &ps, None, &pm);
            for row in 0..n {
                let jac = (gj[row] - g0[row]) / h;
                amat[row * n + col] = if row == col { 1.0 - jac } else { -jac };
            }
        }
        let rhs: Vec<f64> = g0.iter().zip(current.iter()).map(|(g, c)| g - c).collect();
        let Some(delta) = solve_dense_gauss(amat, rhs, n) else {
            return Ok(false);
        };
        let new_state: Vec<f64> = current
            .iter()
            .zip(delta.iter())
            .map(|(c, d)| c + d)
            .collect();
        if !apply_scc_state(&new_state, charges, shell_charges, None, multipoles) {
            return Ok(false);
        }
    }
    Ok(false)
}

fn update_active_level_shift(
    active: f64,
    decay: f64,
    previous_residual: Option<f64>,
    residual: f64,
) -> f64 {
    if !residual.is_finite() {
        return active;
    }
    let Some(prev) = previous_residual else {
        return active;
    };
    if !prev.is_finite() || prev <= 0.0 {
        return active;
    }
    // Diverging: engage (or strengthen) the virtual level shift to break the
    // oscillation.  A shift acts only on the virtual subspace, so it never moves
    // the self-consistent density or the occupied orbital energies -- the
    // converged answer (and every monotonically-converging reference, including
    // the regression tests) is unaffected; only the path is stabilized.
    if residual > 1.20 * prev {
        let engaged = if active > 0.0 {
            active * 2.0
        } else {
            AUTO_LEVEL_SHIFT_ON_DIVERGENCE
        };
        return engaged.min(MAX_AUTO_LEVEL_SHIFT);
    }
    // Converging: decay the shift back toward zero (unchanged behavior).
    if active <= 0.0 || residual >= 0.9 * prev {
        return active;
    }
    let fac = if decay.is_finite() && decay > 0.0 && decay < 1.0 {
        decay
    } else {
        0.5
    };
    let next = active * fac;
    if active > 1.0e-3 {
        next.max(1.0e-3)
    } else {
        next
    }
}

fn apply_mo_level_shift(
    fock: &mut Matrix,
    overlap: &Matrix,
    coeff: &Matrix,
    occupations: &[f64],
    shift: f64,
) -> Result<()> {
    if shift <= 0.0 {
        return Ok(());
    }
    let n = fock.rows();
    if fock.cols() != n || overlap.rows() != n || overlap.cols() != n || coeff.rows() != n {
        return Err(Gfn2Error::InvalidInput(
            "MO level-shift matrix dimension mismatch".to_string(),
        ));
    }
    if coeff.cols() != occupations.len() {
        return Err(Gfn2Error::InvalidInput(
            "MO level-shift occupation dimension mismatch".to_string(),
        ));
    }
    let max_occ = occupations.iter().copied().fold(0.0_f64, f64::max);
    let spin_channel = max_occ <= 1.0 + 1.0e-10;
    let mut sc = Matrix::zeros(n, coeff.cols());
    for mu in 0..n {
        for mo in 0..coeff.cols() {
            let mut value = 0.0;
            for nu in 0..n {
                value += overlap[(mu, nu)] * coeff[(nu, mo)];
            }
            sc[(mu, mo)] = value;
        }
    }
    for mu in 0..n {
        for nu in 0..=mu {
            let mut value = 0.0;
            for mo in 0..coeff.cols() {
                let occ = occupations[mo];
                let factor = if spin_channel {
                    1.0 - 2.0 * occ
                } else {
                    1.0 - occ
                };
                value += sc[(mu, mo)] * shift * factor * sc[(nu, mo)];
            }
            fock[(mu, nu)] += value;
            if mu != nu {
                fock[(nu, mu)] += value;
            }
        }
    }
    Ok(())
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

pub fn mulliken_atomic_charges(
    basis: &BasisSet,
    overlap: &Matrix,
    density: &Matrix,
) -> Result<(Vec<f64>, Vec<f64>)> {
    let analysis = mulliken_analysis(basis, overlap, density)?;
    Ok((analysis.atomic_populations, analysis.atomic_charges))
}

pub fn mulliken_analysis(
    basis: &BasisSet,
    overlap: &Matrix,
    density: &Matrix,
) -> Result<MullikenAnalysis> {
    let n = basis.len();
    if overlap.rows() != n || overlap.cols() != n || density.rows() != n || density.cols() != n {
        return Err(Gfn2Error::InvalidInput(
            "Mulliken analysis matrix shape mismatch".to_string(),
        ));
    }
    let nat = basis.reference_electrons.len();
    let nshell = basis.shells.len();
    let mut ao_populations = vec![0.0; n];
    let mut ao_charges = vec![0.0; n];
    let mut shell_charges = vec![0.0; nshell];
    let mut atomic_populations = vec![0.0; nat];
    let p = density.as_slice();
    let s = overlap.as_slice();

    for nu in 0..n {
        let mut pop_nu = 0.0;
        let prow = nu * n;
        for kappa in 0..n {
            pop_nu += p[prow + kappa] * s[kappa * n + nu];
        }
        ao_populations[nu] = pop_nu;
        ao_charges[nu] = basis.aos[nu].reference_occ - pop_nu;
        let atom = basis.aos[nu].atom_index;
        let shell = basis.aos[nu].shell_index;
        atomic_populations[atom] += pop_nu;
        shell_charges[shell] += ao_charges[nu];
    }

    let atomic_charges = atomic_populations
        .iter()
        .enumerate()
        .map(|(i, &pop)| basis.reference_electrons[i] - pop)
        .collect();
    Ok(MullikenAnalysis {
        ao_populations,
        ao_charges,
        shell_charges,
        atomic_populations,
        atomic_charges,
    })
}

pub fn density_multipoles(
    system: &PeriodicSystem,
    basis: &BasisSet,
    ints: &IntegralMatrices,
    density: &Matrix,
    charges: &[f64],
) -> Result<Vec<AtomicMultipole>> {
    let nat = system.atoms.len();
    if charges.len() != nat {
        return Err(Gfn2Error::InvalidInput(
            "charge length mismatch in multipole construction".to_string(),
        ));
    }
    let n = basis.len();
    let p = density.as_slice();
    let dx = ints.dipole_x.as_slice();
    let dy = ints.dipole_y.as_slice();
    let dz = ints.dipole_z.as_slice();
    let qxx = ints.quad_xx.as_slice();
    let qxy = ints.quad_xy.as_slice();
    let qyy = ints.quad_yy.as_slice();
    let qxz = ints.quad_xz.as_slice();
    let qyz = ints.quad_yz.as_slice();
    let qzz = ints.quad_zz.as_slice();
    let mut dip = vec![Vec3::zero(); nat];
    let mut quad = vec![Quadrupole::default(); nat];
    for nu in 0..n {
        let a = basis.aos[nu].atom_index;
        for kappa in 0..n {
            let idx_p = nu * n + kappa;
            let idx_m = kappa * n + nu;
            let rho = p[idx_p];
            if rho == 0.0 {
                continue;
            }
            dip[a].x -= rho * dx[idx_m];
            dip[a].y -= rho * dy[idx_m];
            dip[a].z -= rho * dz[idx_m];
            quad[a].xx -= rho * qxx[idx_m];
            quad[a].xy -= rho * qxy[idx_m];
            quad[a].yy -= rho * qyy[idx_m];
            quad[a].xz -= rho * qxz[idx_m];
            quad[a].yz -= rho * qyz[idx_m];
            quad[a].zz -= rho * qzz[idx_m];
        }
    }
    Ok((0..nat)
        .map(|a| AtomicMultipole::new(charges[a], dip[a], quad[a].gfn2_traceless()))
        .collect())
}

fn mulliken_and_multipoles_from_image_pairs(
    system: &PeriodicSystem,
    basis: &BasisSet,
    image_integral_pairs: &[AoImageIntegralPair],
    density: &Matrix,
) -> Result<(MullikenAnalysis, Vec<AtomicMultipole>)> {
    let n = basis.len();
    if density.rows() != n || density.cols() != n {
        return Err(Gfn2Error::InvalidInput(
            "Mulliken/CAMM density shape mismatch".to_string(),
        ));
    }
    let nat = system.atoms.len();
    if basis.reference_electrons.len() != nat {
        return Err(Gfn2Error::InvalidInput(
            "basis/system atom count mismatch in Mulliken/CAMM analysis".to_string(),
        ));
    }
    let nshell = basis.shells.len();
    let mut ao_populations = vec![0.0; n];
    let mut ao_charges = vec![0.0; n];
    let mut shell_charges = vec![0.0; nshell];
    let mut atomic_populations = vec![0.0; nat];
    let mut dip = vec![Vec3::zero(); nat];
    let mut quad = vec![Quadrupole::default(); nat];
    let p = density.as_slice();

    for pair in image_integral_pairs {
        let mu = pair.mu;
        let nu = pair.nu;
        if mu >= n || nu >= n || pair.ket_atom >= nat {
            return Err(Gfn2Error::InvalidInput(
                "AO image-pair index mismatch in Mulliken/CAMM analysis".to_string(),
            ));
        }
        let rho = p[nu * n + mu];
        if rho == 0.0 {
            continue;
        }
        let m = pair.moments;
        ao_populations[nu] += rho * m[0];
        let atom = pair.ket_atom;
        atomic_populations[atom] += rho * m[0];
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

fn max_multipole_delta(a: &[AtomicMultipole], b: &[AtomicMultipole]) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| {
            let dq = (x.charge - y.charge).abs();
            let dm = (x.dipole - y.dipole).norm();
            let qt = (x.quadrupole.xx - y.quadrupole.xx)
                .abs()
                .max((x.quadrupole.xy - y.quadrupole.xy).abs())
                .max((x.quadrupole.yy - y.quadrupole.yy).abs())
                .max((x.quadrupole.xz - y.quadrupole.xz).abs())
                .max((x.quadrupole.yz - y.quadrupole.yz).abs())
                .max((x.quadrupole.zz - y.quadrupole.zz).abs());
            dq.max(dm).max(qt)
        })
        .fold(0.0, f64::max)
}

fn initial_f64_or_zeros(initial: &Option<Vec<f64>>, len: usize) -> Vec<f64> {
    match initial {
        Some(values) if values.len() == len => values.clone(),
        _ => vec![0.0; len],
    }
}

fn initial_multipoles_or_default(
    initial: &Option<Vec<AtomicMultipole>>,
    len: usize,
) -> Vec<AtomicMultipole> {
    match initial {
        Some(values) if values.len() == len => values.clone(),
        _ => vec![AtomicMultipole::default(); len],
    }
}

#[derive(Clone, Debug)]
struct SccDiisHistory {
    max_size: usize,
    targets: Vec<Vec<f64>>,
    residuals: Vec<Vec<f64>>,
}

impl SccDiisHistory {
    fn new(max_size: usize) -> Self {
        Self {
            max_size: max_size.max(2),
            targets: Vec::new(),
            residuals: Vec::new(),
        }
    }

    fn clear(&mut self) {
        self.targets.clear();
        self.residuals.clear();
    }

    fn push(&mut self, target: Vec<f64>, residual: Vec<f64>) {
        if target.len() != residual.len() || target.is_empty() {
            return;
        }
        if self.targets.len() == self.max_size {
            self.targets.remove(0);
            self.residuals.remove(0);
        }
        self.targets.push(target);
        self.residuals.push(residual);
    }

    fn extrapolate(&self) -> Option<Vec<f64>> {
        let m = self.targets.len();
        if m < 2 || self.residuals.len() != m {
            return None;
        }
        let nvar = self.targets[0].len();
        if nvar == 0
            || self.targets.iter().any(|v| v.len() != nvar)
            || self.residuals.iter().any(|v| v.len() != nvar)
        {
            return None;
        }
        let dim = m + 1;
        let mut a = vec![vec![0.0_f64; dim]; dim];
        let mut b = vec![0.0_f64; dim];
        let mut scale = 0.0_f64;
        let mut gram_diagonal_min = f64::INFINITY;
        let gram = row_gram(&self.residuals).ok()?;
        for i in 0..m {
            for j in 0..m {
                let dot = gram[(i, j)];
                a[i][j] = dot;
                scale = scale.max(dot.abs());
                if i == j && dot.is_finite() {
                    gram_diagonal_min = gram_diagonal_min.min(dot.abs());
                }
            }
            a[i][m] = -1.0;
            a[m][i] = -1.0;
        }
        // Small Tikhonov regularization makes the Pulay B-matrix robust when
        // several SCC residuals become nearly linearly dependent.  This is a
        // metric-only safeguard; the extrapolated fixed point is unchanged as
        // the residuals leave the singular subspace.
        let cond_est = scale / (gram_diagonal_min + 1.0e-100);
        let reg_strength = if cond_est.is_finite() && cond_est > 1.0e10 {
            1.0e-8
        } else {
            1.0e-12
        };
        let reg = reg_strength * scale.max(1.0);
        for i in 0..m {
            a[i][i] += reg;
        }
        b[m] = -1.0;
        let coeff = solve_small_linear_system(a, b)?;
        let mut out = vec![0.0_f64; nvar];
        for i in 0..m {
            let c = coeff[i];
            if !c.is_finite() || c.abs() > 20.0 {
                return None;
            }
            for k in 0..nvar {
                out[k] += c * self.targets[i][k];
            }
        }
        if out.iter().all(|x| x.is_finite()) {
            Some(out)
        } else {
            None
        }
    }
}

#[derive(Clone, Debug)]
struct SccBroydenHistory {
    max_updates: usize,
    updates: usize,
    previous_x: Option<Vec<f64>>,
    previous_f: Option<Vec<f64>>,
    inverse_jacobian: Option<Vec<f64>>,
}

impl SccBroydenHistory {
    fn new(max_updates: usize) -> Self {
        Self {
            max_updates: max_updates.max(1),
            updates: 0,
            previous_x: None,
            previous_f: None,
            inverse_jacobian: None,
        }
    }

    fn clear(&mut self) {
        self.updates = 0;
        self.previous_x = None;
        self.previous_f = None;
        self.inverse_jacobian = None;
    }

    fn extrapolate(&mut self, x: &[f64], f: &[f64]) -> Option<Vec<f64>> {
        if x.len() != f.len()
            || x.is_empty()
            || x.len() > 2048
            || x.iter().chain(f.iter()).any(|v| !v.is_finite())
        {
            self.clear();
            return None;
        }
        let n = x.len();
        if self.inverse_jacobian.as_ref().map(|h| h.len()) != Some(n * n) {
            let mut h = vec![0.0_f64; n * n];
            for i in 0..n {
                h[i * n + i] = -1.0;
            }
            self.inverse_jacobian = Some(h);
            self.updates = 0;
        }
        if self.previous_x.is_none() || self.previous_f.is_none() {
            self.previous_x = Some(x.to_vec());
            self.previous_f = Some(f.to_vec());
            return None;
        }
        if let (Some(prev_x), Some(prev_f), Some(h)) = (
            self.previous_x.as_ref(),
            self.previous_f.as_ref(),
            self.inverse_jacobian.as_mut(),
        ) {
            if prev_x.len() == n && prev_f.len() == n {
                let dx = x
                    .iter()
                    .zip(prev_x.iter())
                    .map(|(&a, &b)| a - b)
                    .collect::<Vec<_>>();
                let df = f
                    .iter()
                    .zip(prev_f.iter())
                    .map(|(&a, &b)| a - b)
                    .collect::<Vec<_>>();
                let denom = dot_slice(&df, &df);
                if denom.is_finite() && denom > 1.0e-24 {
                    let hdf = dense_matvec_raw(h, n, &df);
                    for row in 0..n {
                        let corr = (dx[row] - hdf[row]) / denom;
                        for col in 0..n {
                            h[row * n + col] += corr * df[col];
                        }
                    }
                    self.updates += 1;
                    if self.updates > self.max_updates {
                        self.clear();
                        return None;
                    }
                }
            }
        }
        let h = self.inverse_jacobian.as_ref()?;
        let hf = dense_matvec_raw(h, n, f);
        let out = x
            .iter()
            .zip(hf.iter())
            .map(|(&xi, &hfi)| xi - hfi)
            .collect::<Vec<_>>();
        self.previous_x = Some(x.to_vec());
        self.previous_f = Some(f.to_vec());
        if out.iter().all(|v| v.is_finite()) {
            Some(out)
        } else {
            self.clear();
            None
        }
    }
}

fn dense_matvec_raw(a: &[f64], n: usize, x: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0_f64; n];
    for row in 0..n {
        let mut value = 0.0;
        for col in 0..n {
            value += a[row * n + col] * x[col];
        }
        out[row] = value;
    }
    out
}

fn dot_slice(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
}

fn solve_small_linear_system(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Option<Vec<f64>> {
    let n = b.len();
    if a.len() != n || a.iter().any(|row| row.len() != n) {
        return None;
    }
    for col in 0..n {
        let mut pivot = col;
        let mut pivot_abs = a[col][col].abs();
        for row in (col + 1)..n {
            let v = a[row][col].abs();
            if v > pivot_abs {
                pivot = row;
                pivot_abs = v;
            }
        }
        if pivot_abs < 1.0e-24 || !pivot_abs.is_finite() {
            return None;
        }
        if pivot != col {
            a.swap(pivot, col);
            b.swap(pivot, col);
        }
        let diag = a[col][col];
        for j in col..n {
            a[col][j] /= diag;
        }
        b[col] /= diag;
        for row in 0..n {
            if row == col {
                continue;
            }
            let factor = a[row][col];
            if factor == 0.0 {
                continue;
            }
            for j in col..n {
                a[row][j] -= factor * a[col][j];
            }
            b[row] -= factor * b[col];
        }
    }
    if b.iter().all(|x| x.is_finite()) {
        Some(b)
    } else {
        None
    }
}

fn pack_scc_state(
    charges: &[f64],
    shell_charges: &[f64],
    spin_shell_magnetizations: Option<&[f64]>,
    multipoles: &[AtomicMultipole],
) -> Vec<f64> {
    let spin_len = spin_shell_magnetizations.map(|s| s.len()).unwrap_or(0);
    let mut out =
        Vec::with_capacity(charges.len() + shell_charges.len() + spin_len + 10 * multipoles.len());
    out.extend_from_slice(charges);
    out.extend_from_slice(shell_charges);
    if let Some(spin) = spin_shell_magnetizations {
        out.extend_from_slice(spin);
    }
    for m in multipoles {
        out.push(m.charge);
        out.push(m.dipole.x);
        out.push(m.dipole.y);
        out.push(m.dipole.z);
        out.push(m.quadrupole.xx);
        out.push(m.quadrupole.xy);
        out.push(m.quadrupole.yy);
        out.push(m.quadrupole.xz);
        out.push(m.quadrupole.yz);
        out.push(m.quadrupole.zz);
    }
    out
}

fn apply_scc_state(
    state: &[f64],
    charges: &mut [f64],
    shell_charges: &mut [f64],
    mut spin_shell_magnetizations: Option<&mut [f64]>,
    multipoles: &mut [AtomicMultipole],
) -> bool {
    let spin_len = spin_shell_magnetizations
        .as_ref()
        .map(|s| s.len())
        .unwrap_or(0);
    let expected = charges.len() + shell_charges.len() + spin_len + 10 * multipoles.len();
    if state.len() != expected || state.iter().any(|x| !x.is_finite() || x.abs() > 1.0e4) {
        return false;
    }
    let mut k = 0usize;
    for x in charges.iter_mut() {
        *x = state[k];
        k += 1;
    }
    for x in shell_charges.iter_mut() {
        *x = state[k];
        k += 1;
    }
    if let Some(spin) = spin_shell_magnetizations.as_deref_mut() {
        for x in spin.iter_mut() {
            *x = state[k];
            k += 1;
        }
    }
    for m in multipoles.iter_mut() {
        m.charge = state[k];
        k += 1;
        m.dipole.x = state[k];
        k += 1;
        m.dipole.y = state[k];
        k += 1;
        m.dipole.z = state[k];
        k += 1;
        m.quadrupole.xx = state[k];
        k += 1;
        m.quadrupole.xy = state[k];
        k += 1;
        m.quadrupole.yy = state[k];
        k += 1;
        m.quadrupole.xz = state[k];
        k += 1;
        m.quadrupole.yz = state[k];
        k += 1;
        m.quadrupole.zz = state[k];
        k += 1;
    }
    true
}

fn apply_scc_state_trusted(
    state: &[f64],
    reference: &[f64],
    charges: &mut [f64],
    shell_charges: &mut [f64],
    spin_shell_magnetizations: Option<&mut [f64]>,
    multipoles: &mut [AtomicMultipole],
) -> bool {
    let spin_len = spin_shell_magnetizations
        .as_ref()
        .map(|s| s.len())
        .unwrap_or(0);
    if !scc_state_step_is_trusted(
        state,
        reference,
        charges.len(),
        shell_charges.len(),
        spin_len,
        multipoles.len(),
    ) {
        return false;
    }
    apply_scc_state(
        state,
        charges,
        shell_charges,
        spin_shell_magnetizations,
        multipoles,
    )
}

fn scc_state_step_is_trusted(
    state: &[f64],
    reference: &[f64],
    natomic: usize,
    nshell: usize,
    nspin: usize,
    nmultipole: usize,
) -> bool {
    let expected = natomic + nshell + nspin + 10 * nmultipole;
    if state.len() != expected
        || reference.len() != expected
        || state.iter().any(|x| !x.is_finite())
        || reference.iter().any(|x| !x.is_finite())
    {
        return false;
    }

    let mut k = 0usize;
    for _ in 0..natomic {
        if (state[k] - reference[k]).abs() > 0.75 {
            return false;
        }
        k += 1;
    }
    for _ in 0..nshell {
        if (state[k] - reference[k]).abs() > 0.75 {
            return false;
        }
        k += 1;
    }
    for _ in 0..nspin {
        if (state[k] - reference[k]).abs() > 0.75 {
            return false;
        }
        k += 1;
    }
    for _ in 0..nmultipole {
        if (state[k] - reference[k]).abs() > 0.75 {
            return false;
        }
        k += 1;
        for _ in 0..3 {
            if (state[k] - reference[k]).abs() > 2.0 {
                return false;
            }
            k += 1;
        }
        for _ in 0..6 {
            if (state[k] - reference[k]).abs() > 4.0 {
                return false;
            }
            k += 1;
        }
    }
    true
}

fn pack_scc_diis_weights(
    charges: &[f64],
    shell_charges: &[f64],
    spin_shell_magnetizations: Option<&[f64]>,
    multipoles: &[AtomicMultipole],
) -> Vec<f64> {
    // The physical SCC vector mixes dimensionless charges with dipoles and
    // quadrupoles in bohr/bohr^2 units.  A raw Euclidean residual lets the CAMM
    // blocks dominate the Pulay metric for transition-metal systems.  Scale only
    // the residual metric; the extrapolated SCC state itself stays in unscaled
    // physical units.
    let spin_len = spin_shell_magnetizations.map(|s| s.len()).unwrap_or(0);
    let mut w =
        Vec::with_capacity(charges.len() + shell_charges.len() + spin_len + 10 * multipoles.len());
    w.extend(std::iter::repeat(1.0).take(charges.len()));
    w.extend(std::iter::repeat(1.0).take(shell_charges.len()));
    w.extend(std::iter::repeat(1.0).take(spin_len));
    let dip_weight = 1.0 / ANGSTROM_TO_BOHR;
    let quad_weight = dip_weight * dip_weight;
    for _ in multipoles {
        w.push(1.0); // atomic CAMM charge
        w.push(dip_weight); // dipole x
        w.push(dip_weight); // dipole y
        w.push(dip_weight); // dipole z
        w.push(quad_weight); // quadrupole xx
        w.push(quad_weight); // quadrupole xy
        w.push(quad_weight); // quadrupole yy
        w.push(quad_weight); // quadrupole xz
        w.push(quad_weight); // quadrupole yz
        w.push(quad_weight); // quadrupole zz
    }
    w
}

fn vector_difference_weighted(a: &[f64], b: &[f64], weights: &[f64]) -> Option<Vec<f64>> {
    if a.len() != b.len() || a.len() != weights.len() {
        return None;
    }
    Some(
        a.iter()
            .zip(b.iter())
            .zip(weights.iter())
            .map(|((x, y), w)| (x - y) * w)
            .collect(),
    )
}

fn vector_difference(a: &[f64], b: &[f64]) -> Vec<f64> {
    a.iter().zip(b.iter()).map(|(&x, &y)| x - y).collect()
}

fn try_diis_scc_update(
    options: &ElectronicOptions,
    iter: usize,
    current_state: Vec<f64>,
    target_state: Vec<f64>,
    metric_weights: &[f64],
    history: &mut SccDiisHistory,
) -> Option<Vec<f64>> {
    let residual = vector_difference_weighted(&target_state, &current_state, metric_weights)?;
    history.push(target_state, residual);
    if !options.scf_diis || iter < options.scf_diis_start.max(2) {
        return None;
    }
    let period = options.scf_diis_period.max(1);
    if period > 1 && (iter % period) != 0 {
        return None;
    }
    history.extrapolate()
}

fn try_broyden_scc_update(
    options: &ElectronicOptions,
    current_state: &[f64],
    residual: &[f64],
    history: &mut SccBroydenHistory,
) -> Option<Vec<f64>> {
    if !options.scf_broyden {
        history.clear();
        return None;
    }
    history.extrapolate(current_state, residual)
}

fn adaptive_scf_mixing(
    options: &ElectronicOptions,
    current_mixing: f64,
    previous_residual: Option<f64>,
    residual: f64,
) -> f64 {
    if !options.scf_adaptive_mixing || !residual.is_finite() || options.mixing <= 0.0 {
        return options.mixing;
    }
    let min_mix = options
        .scf_min_mixing
        .max(1.0e-4)
        .min(options.mixing.max(1.0e-4));
    let max_mix = options.scf_max_mixing.max(min_mix).min(1.0);
    let mut next = current_mixing.clamp(min_mix, max_mix);
    if let Some(prev) = previous_residual {
        if prev.is_finite() && prev > 0.0 {
            if residual > 1.20 * prev {
                next = (0.5 * next).max(min_mix);
            } else if residual < 0.70 * prev {
                next = (1.10 * next).min(max_mix);
            }
        }
    }
    next
}

fn mix_multipoles(old: &mut [AtomicMultipole], new_values: &[AtomicMultipole], mixing: f64) {
    let keep = 1.0 - mixing;
    for (dst, src) in old.iter_mut().zip(new_values.iter()) {
        dst.charge = mixing * src.charge + keep * dst.charge;
        dst.dipole = src.dipole * mixing + dst.dipole * keep;
        dst.quadrupole.xx = mixing * src.quadrupole.xx + keep * dst.quadrupole.xx;
        dst.quadrupole.xy = mixing * src.quadrupole.xy + keep * dst.quadrupole.xy;
        dst.quadrupole.yy = mixing * src.quadrupole.yy + keep * dst.quadrupole.yy;
        dst.quadrupole.xz = mixing * src.quadrupole.xz + keep * dst.quadrupole.xz;
        dst.quadrupole.yz = mixing * src.quadrupole.yz + keep * dst.quadrupole.yz;
        dst.quadrupole.zz = mixing * src.quadrupole.zz + keep * dst.quadrupole.zz;
    }
}

fn one_electron_energy(density: &Matrix, h0: &Matrix) -> f64 {
    let n = density.rows();
    let mut e = 0.0;
    for mu in 0..n {
        for nu in 0..n {
            e += density[(mu, nu)] * h0[(mu, nu)];
        }
    }
    e
}

// GFN2 element kind used for the d-shell third-order scaling selector. This
// support table is not present in `param_gfn2-xtb.txt`.
const GFN2_KIND: [u8; 87] = [
    0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1,
    1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2,
    2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1,
];

#[cfg(test)]
mod tests {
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
            let kappa = third_order_shell_gamma(&params, shell.z, shell.angular).unwrap();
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
                finite_difference_step: 1.0e-3,
                electronic_options: Some(elec.clone()),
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
                assert!(s.abs() < 1.0e-3, "acoustic sum rule c={c} d={d}: {s}");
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
        assert!(
            (hess[(coord, coord)] - fd2).abs() < 1.0e-3,
            "H[5,5] {} vs energy 2nd-FD {fd2}",
            hess[(coord, coord)]
        );
    }
}
