// SPDX-License-Identifier: GPL-3.0-or-later
//! GFN2-xTB self-consistent-charge drivers and their shared options/results.
//!
//! [`run_electronic_core`] is the single entry point; it dispatches to the
//! closed-shell Gamma path, the spin-polarized paths, the LC/OFX path, or the
//! Bloch k-point paths. The submodules hold the drivers themselves; this file
//! keeps the option/result types and the helpers every path shares.

use crate::aes::{ewald_aes_potentials, AesPotentials, EwaldAesPotentialCache};
use crate::basis::{BasisSet, AUTO_NPRIM};
use crate::dispersion::D4ChargeSource;
use crate::error::{Gfn2Error, Result};
use crate::integrals::IntegralMatrices;
use crate::linalg::Matrix;
use crate::model::Gfn2PbcModel;
use crate::multipole::AtomicMultipole;
use crate::params::Gfn2Parameters;
use crate::range_separation::{OneCenterDOptions, RangeSeparationOptions};
use crate::spin::SpinPolarizationOptions;
use crate::system::PeriodicSystem;

mod bloch;
mod frontier;
mod gamma;
mod lc;
mod scc_common;
mod scc_strategy;
mod spinpol;

pub use frontier::{FrontierChannel, FrontierOrbitals, INTEGRAL_OCCUPATION_TOL};
pub use gamma::run_electronic_core;
pub use scc_strategy::{
    anneal_electronic_temperature, classify_from_frontier, kerker_precondition, AnnealingReport,
    AnnealingSchedule, ResidualMonitor, ResidualVerdict, SccClass, SccPreset,
    METALLIC_GAP_HARTREE,
};

/// Where the SCC starts when the caller supplies no explicit charges.
///
/// Both reference implementations of GFN2-xTB start from a superposition of
/// atomic densities rather than from a neutral molecule; this crate started
/// from zero until v0.6.1, and that is a different basin. See
/// [`scc_common::initial_atomic_charges_for`] and `docs/measurements.md`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum InitialGuess {
    /// Electronegativity-equilibration (EEQ-BC) charges. The default since
    /// v0.6.1. Molecular only; a periodic system falls back to `Zero`.
    #[default]
    Eeq,
    /// All charges zero: the pre-v0.6.1 behaviour, kept for reproducing older
    /// numbers and for isolating a convergence question from the guess.
    Zero,
}

/// Number of rungs on the SCC convergence ladder, `0..=SCC_LADDER_TOP`.
///
/// A caller may stop short of the top; the NN trainer does, because it has
/// thousands of structures and a per-item time budget. The CLI walks the whole
/// ladder, because a user has one structure and wants the answer.
pub const SCC_LADDER_TOP: u8 = 5;

/// Apply one rung of the SCC convergence ladder to a base option set.
///
/// The order goes from the fastest accelerator to the most heavily damped one:
/// charge-space DIIS with a Broyden secant update, Fock-space ADIIS→CDIIS,
/// plain charge-space DIIS, damped mixing, heavy damping with a level shift,
/// and finally very heavy damping with a large iteration budget. Nothing here
/// loosens a tolerance: every rung converges the same equations to the same
/// residual, and they differ only in how they get there.
///
/// The ladder exists because a single accelerator cannot serve both regimes.
/// Fock-space ADIIS→CDIIS drives the commutator residual `FPS - SPF` to zero,
/// which is superlinear when it works and blind to curvature when it does not:
/// that residual vanishes at any stationary point, so it can settle on a
/// charge distribution that is a maximum of the energy (measured on titanium
/// halides, `docs/measurements.md`). Damped charge-space mixing stays in the
/// basin it started in but converges only linearly, which is why it is not the
/// default. Neither is right everywhere, so the caller tries them in order and
/// keeps the first answer that passes a physical test.
pub fn apply_scc_rung(options: &mut ElectronicOptions, rung: u8) {
    options.scf_accelerator = crate::scc_accel::SccAccelerator::ChargeSpace;
    match rung {
        0 => options.scf_broyden = true,
        1 => options.scf_accelerator = crate::scc_accel::SccAccelerator::FockAdiisCdiis,
        2 => {}
        3 => options.mixing = 0.15,
        4 => {
            options.mixing = 0.05;
            options.scf_adaptive_mixing = false;
            options.level_shift = 0.5;
            options.max_scf = options.max_scf.max(1000);
        }
        _ => {
            // Very heavy damping, a large iteration budget, and NO level
            // shift. Measured on WH2, where every lighter rung leaves the SCC
            // oscillating at a residual of order 1: this reaches tblite to
            // 3.8e-7 Eh. The level shift of rung 4 is what has to go — it
            // helps a system whose frontier is nearly degenerate and hurts one
            // that simply needs smaller steps, which is why the two live on
            // separate rungs instead of being combined. Adaptive mixing stays
            // on here for the same reason: rung 4 already covers the case
            // where it is the adaptivity that oscillates.
            options.mixing = 0.02;
            options.max_scf = options.max_scf.max(2000);
        }
    }
}

/// On-site curvature of the SCC energy with respect to each shell charge,
/// `eta_s + 2 gamma3_s q_s` in `Eh/e^2`.
///
/// A converged SCC is a minimum in the charges only where every entry is
/// positive. The third-order term contributes `2 gamma3_s q_s`, negative
/// wherever a shell has gained charge and unbounded as `q_s` grows, so a
/// negative entry says the iteration has settled on a maximum along that
/// coordinate and that the `q^3` expansion has stopped being a correction.
/// See [`scc_common::shell_charge_curvature`] for the derivation and
/// `docs/measurements.md` for the defect it was written for.
pub fn scc_charge_curvature(
    params: &crate::params::Gfn2Parameters,
    basis: &crate::basis::BasisSet,
    shell_charges: &[f64],
) -> crate::error::Result<Vec<f64>> {
    scc_common::shell_charge_curvature(params, basis, shell_charges)
}
pub use scc_common::{
    build_h0, build_h0_with_cn, density_multipoles, fourth_order_coefficient, mulliken_analysis,
    mulliken_atomic_charges, set_fourth_order_coefficient,
};

pub(crate) use bloch::{
    closed_shell_scf_points_at, compact_kpoint_bands, kpoint_dc_electronic_pulay_gradient_stress,
    kpoint_electronic_pulay_gradient_stress, kpoint_electronic_response_gradient_stress,
    kpoint_electronic_response_gradients_stress, realify_complex_hermitian,
    reconstruct_kpoint_gradient_bands, scf_kpoint_list, validate_kpoint_mesh_for_system,
    ComplexMatrixBlock, KPointAoResponse, KPointAoResponsePoint, KPointGradientBands, KScfBand,
    KScfPoint,
};
pub(crate) use scc_common::{
    apply_fourth_order_coefficient, build_h0_gamma_with_cn_from_image_pairs,
    fourth_order_shell_gamma, h0_scaling, integral_matrices_from_image_pairs,
    mulliken_and_multipoles_from_image_pairs, precompute_ao_image_integral_pairs,
    refresh_h0_prefactors, shell_hardness, slater_exponent_scale, slater_exponent_scale_dln,
    third_order_energy, third_order_shell_gamma, AoImageIntegralPair,
};

// Reached only by the `crate::hessian` regression tests, which keep using the
// historical `crate::electronic::` paths for these fixed-density helpers.
#[cfg(test)]
pub(crate) use bloch::kpoint_fixed_density_pulay_gradient_stress;
#[cfg(test)]
pub(crate) use scc_common::{fixed_gamma_fock_from_shell_charges, FixedGammaFock};

use self::scc_common::build_shell_scc_kernel;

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
    /// Which accelerator drives the SCC self-consistency loop.
    /// `FockAdiisCdiis` runs Fock-space ADIIS -> CDIIS (robust far from the
    /// fixed point, quadratically convergent near it); `ChargeSpace` keeps the
    /// legacy charge-space DIIS/Broyden/adaptive mixing controlled by the
    /// options above/below. Gamma real path only for now; other paths fall
    /// back to `ChargeSpace` behavior.
    pub scf_accelerator: crate::scc_accel::SccAccelerator,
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
    /// Kerker-style preconditioning strength for the charge-space residual.
    ///
    /// Zero (the default) is the identity. A positive value damps the
    /// delocalized charge rearrangements that a metal's Coulomb kernel makes
    /// unstable, by `1 / (1 + beta lambda)` per eigenmode of that kernel; see
    /// [`kerker_precondition`]. Implemented on the Bloch k-point path, which
    /// is where metallic sloshing actually happens; the Gamma-point drivers
    /// ignore it.
    pub kerker_beta: f64,
    /// Where the SCC starts when `initial_atomic_charges` is `None`. See
    /// [`InitialGuess`]; the default changed from zero charges to EEQ-BC in
    /// v0.6.1.
    pub initial_guess: InitialGuess,
    /// Optional initial atomic charges for geometry sequences and line searches.
    /// Ignored when the length does not match the current system. Overrides
    /// [`ElectronicOptions::initial_guess`] when set.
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
    /// Fold the Monkhorst-Pack mesh onto its time-reversal-irreducible half
    /// (k and -k merged with accumulated weight). Exact for the SCC ground
    /// state and its derivatives, which are real; validated against the full
    /// mesh by tests. Off by default in v0.5.0 (opt-in performance feature).
    pub kpoint_time_reversal: bool,
    /// Apply CN-dependent diagonal self-energy shift from KCN* entries in the parameter file.
    pub enable_cn_hamiltonian: bool,
    /// Include the self-consistent charge-dependent D4-like dispersion potential.
    pub enable_d4: bool,
    /// Source of the partial charges fed to D4 (`Scf` Mulliken by default, or the
    /// SCF-independent `EeqBc` charges; the latter is non-periodic only).
    pub d4_charge_source: D4ChargeSource,
    /// Enable the native Rust D4 reference-data path.
    ///
    /// The struct default is `false`, but **the effective front-end default is
    /// `true`**: the CLI (`gfn2_rs`, opt out with `--no-native-d4-reference`), the
    /// Python/ASE bindings, and the gradient / Hessian / TD drivers all set it,
    /// because the native route is the only D4 implementation left in this build.
    ///
    /// Note that the flag is currently inert downstream: it is forwarded to
    /// [`crate::dispersion::D4Options::native_reference_enabled`], whose
    /// `ensure_native_reference_allowed` no longer gates anything. It is kept so
    /// old callers and `--allow-native-d4` keep working, and so the route can be
    /// gated again without another API change.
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
    /// **EXPERIMENTAL**: run the SCC energy through the divide-and-conquer
    /// density path ([`crate::dc`]). Only the eigen-solve and density build of
    /// each iteration are replaced; H, S, the SCC/third-order kernels, AES, D4
    /// and the Ewald long-range electrostatics stay exact and full-system.
    /// Closed-shell only (molecular, Gamma-periodic and k-point meshes -- the
    /// Bloch driver runs a per-k DC step with one global Fermi level), and it
    /// needs a positive electronic temperature. `false` (default) keeps the
    /// standard SCC numerically unchanged. `level_shift` and the Fock-space
    /// accelerator do not apply to the DC step; the accelerator falls back to
    /// `ChargeSpace` automatically.
    pub dc_enabled: bool,
    /// **EXPERIMENTAL**: how the divide-and-conquer cores are chosen.
    pub dc_scheme: crate::dc::DcPartitionScheme,
    /// **EXPERIMENTAL**: divide-and-conquer buffer radius in Bohr. Every atom
    /// within this distance of a core atom joins that subsystem as a buffer atom.
    pub dc_buffer_radius: f64,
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
            scf_accelerator: crate::scc_accel::SccAccelerator::default(),
            scf_broyden: false,
            scf_broyden_size: 8,
            level_shift: 0.0,
            level_shift_decay: 0.5,
            kerker_beta: 0.0,
            initial_guess: InitialGuess::default(),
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
            kpoint_time_reversal: false,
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
            dc_enabled: false,
            dc_scheme: crate::dc::DcPartitionScheme::default(),
            dc_buffer_radius: crate::dc::DEFAULT_DC_BUFFER_RADIUS,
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
    /// AO spin density `P_alpha - P_beta`; `Some` only on the spin-polarized
    /// path (the spin Mulliken-Pulay gradient term needs it).
    pub spin_density: Option<Matrix>,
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
    /// The SCC residual after each iteration: the largest change in any
    /// charge, shell charge or multipole component.
    ///
    /// Always recorded. It is one `f64` per iteration, and it is the only way
    /// to tell after the fact whether an iteration that ran out of budget was
    /// converging slowly, oscillating, or stalled — three situations with three
    /// different remedies. [`crate::electronic::ResidualMonitor`] reads it.
    pub scc_residual_history: Vec<f64>,
    /// Present only on the experimental GFN2-DeltaLRX path; `None` otherwise.
    pub lc: Option<LcResultData>,
    /// **EXPERIMENTAL**: true when the density came from the divide-and-conquer
    /// path ([`crate::dc`]) instead of a full-system diagonalization.
    pub used_dc: bool,
    /// **EXPERIMENTAL**: the DC partition and the per-subsystem eigen solutions
    /// of the final DC step. `None` on every standard path. Analytic DC
    /// gradients read the partition weights and subsystem MOs from here.
    pub dc: Option<crate::dc::DcResultData>,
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

/// pub(crate): the NN frozen-orbital functional recomputes the CN with the
/// SAME cutoff policy when a radius overlay is installed (`nn::param_grad`).
pub(crate) fn effective_coordination_cutoff(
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

#[cfg(test)]
mod tests;
