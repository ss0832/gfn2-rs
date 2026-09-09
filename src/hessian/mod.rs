// SPDX-License-Identifier: GPL-3.0-or-later
//! Cartesian Hessian kernels for geometry-local terms.
//!
//! Analytic blocks are used where closed forms are available. Repulsion,
//! fixed-charge SCC, D4 pair/CN/ATM, frozen AES, fixed-density direct Pulay
//! AO terms, Gamma closed-shell CPHF response, and Bloch k-point CPHF response
//! are assembled without production finite-difference fallbacks.

use crate::cphf::{
    solve_bloch_cartesian_cphf_hessian_response, solve_bloch_finite_temperature_cphf_response,
    solve_gamma_cartesian_cphf_hessian_response, solve_gamma_finite_temperature_cphf_response,
    AoDerivativeOptions, CphfAesResponseOptions, CphfDerivativePotential, CphfOptions,
};
use crate::dispersion::{default_d4_options_from_system, D4Options};
use crate::electronic::{
    precompute_ao_image_integral_pairs, reconstruct_kpoint_gradient_bands,
    response_shell_scc_kernel_matrix, ElectronicOptions, ElectronicResult,
};
use crate::error::{Gfn2Error, Result};
use crate::integrals::IntegralOptions;
use crate::linalg::{lowdin_solve_generalized, Matrix};
use crate::math::Vec3;
use crate::model::Gfn2PbcModel;
use crate::multipole::AtomicMultipole;
use crate::native_gradient::{
    native_analytic_gradient, native_ao_scalar_potentials, NativeAnalyticGradientOptions,
};
use crate::coordination::CoordinationOptions;
use crate::system::PeriodicSystem;
use std::{f64::consts::PI, thread};

mod aes;
mod aes_potential_deriv;
mod classical;
mod cphf_bloch;
mod cphf_gamma;
mod d4;
mod d4_potential_deriv;
#[path = "../hessian_pulay.rs"]
mod hessian_pulay;
#[cfg(test)]
mod perf;
mod response;
mod scc_shell;
mod spin_response;

pub use aes::aes_frozen_multipole_hessian;
pub use classical::{
    classical_hessian, fixed_charge_scc_hessian, periodic_fixed_charge_scc_hessian_3d,
    repulsion_hessian,
};
pub use d4::d4_hessian_analytic;
pub use scc_shell::shell_resolved_ies_hessian;

pub(crate) use cphf_gamma::{
    add_d4_charge_response_kernel, add_third_order_response_kernel, cphf_d4_atomic_potential,
    third_order_shell_gamma_hessian,
};
/// Analytic `d^2 E_D4 / dq dR` — shared with the D4 charge-response third
/// derivatives (`third_derivatives::response3`).
pub(crate) use d4_potential_deriv::d4_atomic_potential_derivatives;
pub(crate) use response::cphf_ao_scalar_potential_derivatives;
/// Analytic AES potential-map derivatives (all system classes); shared with
/// the TD-GFN2 direct gradient's CPHF derivative potential.
pub(crate) use aes_potential_deriv::cphf_aes_potential_derivatives;
/// Occupied-occupied fold of a response Fock into an energy-weighted density
/// response — shared with the third-derivative CPHF context
/// (`third_derivatives::cphf3`), which must fold the AES-induced response
/// Fock into its stored `dW^x` exactly like the relaxed Hessian assembly does
/// in `gamma_cphf_response_hessian` (the solver's `dW` deliberately excludes
/// that Fock).
pub(crate) use response::add_gamma_response_fock_energy_weighted;
/// FD variant kept as the validation oracle of the analytic AES potential
/// derivatives (and the periodic fallback inside `aes_potential_deriv`).
#[cfg(test)]
pub(crate) use response::cphf_aes_potential_derivatives_fd;
/// Fixed-density AO/Pulay Hessian block. Exposed to the crate's test builds as
/// the FD oracle of the EXPERIMENTAL electronic third derivatives
/// (`third_derivatives::response3`), whose exact geometry derivative it is.
#[cfg(test)]
pub(crate) use hessian_pulay::direct_pulay_hessian;
/// The H0 pair-prefactor second-derivative jet, shared with the
/// wavevector-resolved force constants (`dfpt`) so their fixed-density block is
/// differentiated with the very same prefactor as this module's.
pub(crate) use hessian_pulay::{h0_prefactor_second, shell_poly_factor_second};
/// The k-point fixed-density block itself: the `q = 0` oracle of the phased
/// twin in `dfpt`.
#[cfg(test)]
pub(crate) use hessian_pulay::direct_pulay_hessian_kpoints;
/// Coordination-number `Jet2`s driving the fixed-density H0 CN chain. Exposed
/// to the crate's test builds so the third-derivative CN chain can be pinned
/// against the very jets the Hessian differentiates.
#[cfg(test)]
pub(crate) use d4::{coordination_jets as cn_jets_for_tests, jet_positions as jet_positions_for_tests};

use cphf_bloch::bloch_cphf_response_hessian;
use cphf_gamma::gamma_cphf_response_hessian;
use response::{
    add_bloch_explicit_aes_moment_response, aes_cross_charged_cell,
    aes_cross_energy_from_potentials, aes_multipole_potentials,
    bloch_aes_pulay_potential_cross_hessian, gamma_aes_pulay_potential_cross_hessian,
    gamma_aes_response_fock_matrix_from_image_pairs, gamma_response_multipoles_from_image_pairs,
    precompute_gamma_aes_explicit_dm, precompute_gamma_pair_moment_derivatives,
};

use d4::{add_scaled_hessian_slice, coordination_jets, jet_positions};

const DIST_EPS: f64 = 1.0e-12;
const DEFAULT_FD_STEP: f64 = 1.0e-4;
/// Tighter ATM (three-body dispersion) cutoff used only for the analytic Hessian.
/// The triple energy decays as ~1/r^9, so its *second derivative* (the force
/// constant contribution) falls off ~1/r^11 and is fully converged at a far
/// smaller radius than the energy/gradient need. Capping the cutoff here keeps
/// the very expensive triple second-derivative tractable while matching the
/// full-cutoff finite-difference Hessian to ~1e-6. The energy, gradient and
/// stress paths are untouched and keep the full ATM cutoff (40 bohr).
const D4_ATM_HESSIAN_CUTOFF: f64 = 20.0;

/// Cap the ATM cutoff for Hessian second-derivative loops (see
/// [`D4_ATM_HESSIAN_CUTOFF`]). Leaves the no-cutoff molecular diagnostic path
/// (non-finite/non-positive cutoff) untouched.
// pub(crate): the experimental third-derivative assembly
// (`third_derivatives::classical`) must enumerate exactly the same ATM triples
// as the analytic Hessian it is validated against.
pub(crate) fn d4_atm_hessian_cutoff(atm_cutoff: f64) -> f64 {
    if atm_cutoff.is_finite() && atm_cutoff > 0.0 {
        atm_cutoff.min(D4_ATM_HESSIAN_CUTOFF)
    } else {
        atm_cutoff
    }
}

#[derive(Clone, Copy, Debug)]
pub struct ClassicalHessianOptions {
    pub include_repulsion: bool,
    pub include_scc: bool,
    pub include_d4: bool,
    pub d4: D4Options,
    /// Compatibility knob for diagnostic callers; production Hessian assembly is analytic.
    pub finite_difference_step: f64,
}

impl Default for ClassicalHessianOptions {
    fn default() -> Self {
        Self {
            include_repulsion: true,
            include_scc: true,
            include_d4: false,
            d4: D4Options::default(),
            finite_difference_step: DEFAULT_FD_STEP,
        }
    }
}

#[derive(Clone, Debug)]
pub struct ClassicalHessianResult {
    pub energy: f64,
    pub hessian: Matrix,
    pub repulsion_energy: f64,
    pub scc_energy: f64,
    pub d4_energy: f64,
}

/// Strategy for the relaxed (density-response) Hessian.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum HessianMode {
    /// Fully analytic CPHF-response Hessian (default since v0.5.0). Validated
    /// against the central FD of the analytic gradient to the FD truncation
    /// floor (water 5.9e-8, CO2 3.7e-7, NH3 6.7e-8, H2 Gamma-cell and
    /// kgrid[2,1,1] 7.6e-9 Eh/bohr^2; all terms enabled). References with no
    /// analytic assembly (LC, EEQ-BC D4 charges, open-shell/spin-polarized)
    /// fall back to `FiniteDifference`; `HessianResult::mode_used` reports
    /// what actually ran.
    #[default]
    Analytic,
    /// The v0.4.x default: central FD of the analytic gradient for the
    /// electronic block combined with the exact analytic classical
    /// (repulsion + D4) block. Requires `electronic_options`.
    SemiNumerical,
    /// Central FD of the analytic gradient for everything. Requires
    /// `electronic_options`.
    FiniteDifference,
}

#[derive(Clone, Debug)]
pub struct HessianOptions {
    pub include_fixed_charge: bool,
    pub include_d4: bool,
    pub include_aes_frozen: bool,
    pub include_cphf_response: bool,
    pub include_direct_pulay: bool,
    /// Relaxed-Hessian strategy; see [`HessianMode`]. Only consulted when
    /// `include_cphf_response` is set (fixed-density block requests always use
    /// the analytic assembly). The deprecated `GFN2_ANALYTIC_HESSIAN` /
    /// `GFN2_NON_GAMMA_FD_HESSIAN` env toggles still override it for one
    /// release.
    pub mode: HessianMode,
    pub finite_difference_step: f64,
    pub electronic_options: Option<ElectronicOptions>,
    /// Iteration controls for the closed-form analytic CPHF response (Gamma
    /// and Bloch); consulted on the `Analytic` route.
    pub cphf: CphfOptions,
}

impl Default for HessianOptions {
    fn default() -> Self {
        Self {
            include_fixed_charge: true,
            include_d4: true,
            include_aes_frozen: true,
            include_cphf_response: false,
            include_direct_pulay: false,
            mode: HessianMode::Analytic,
            finite_difference_step: DEFAULT_FD_STEP,
            electronic_options: None,
            cphf: HESSIAN_CPHF_DEFAULTS,
        }
    }
}

/// Historical hard-coded CPHF controls of the Hessian response solver; kept as
/// the default so behaviour is unchanged when a caller does not set them.
pub const HESSIAN_CPHF_DEFAULTS: CphfOptions = CphfOptions {
    tol: 1.0e-8,
    max_iter: 200,
};

#[derive(Clone, Debug)]
pub struct HessianResult {
    pub hessian: Matrix,
    pub fixed_charge_energy: f64,
    pub d4_energy: f64,
    pub aes_energy: f64,
    pub includes_cphf_response: bool,
    pub includes_direct_pulay: bool,
    /// The strategy that actually ran (differs from the requested
    /// [`HessianOptions::mode`] when an unsupported reference forced the
    /// finite-difference fallback).
    pub mode_used: HessianMode,
}

/// The solved Gamma-point Cartesian CPHF response of an analytic relaxed
/// Hessian, handed back so a caller does not have to solve it again.
///
/// [`compute_hessian`] already solves the full `3N`-column Gamma CPHF and then
/// drops it. Consumers that need the same `dP/dR` / `dW/dR` — the analytic
/// third-derivative context (`third_derivatives::cphf3`) and, through it, the
/// fully-analytic NN-xTB Hessian — used to re-solve the identical linear
/// system from scratch, which doubled the dominant cost of that path.
/// [`compute_hessian_with_gamma_response`] returns this struct instead, for
/// free.
///
/// Every field is exactly the object the Hessian assembly itself contracted,
/// so a consumer that adopts it reproduces the Hessian's own conventions by
/// construction. Note that the solve ran with [`HessianOptions::cphf`]: a
/// consumer that needs a tighter CG tolerance than the Hessian's default must
/// ask for it through those options rather than re-solving.
///
/// `None` is returned for every reference outside the integer-occupation Gamma
/// molecular/cell route: finite-difference and semi-numerical fallbacks,
/// open-shell/spin-polarized references, Fermi-smeared (fractional) occupations
/// (whose Mermin response has no amplitude vector), and k-point (Bloch)
/// references.
#[derive(Clone, Debug)]
pub struct GammaCphfResponse {
    /// MO coefficients from the Lowdin generalized eigensolve of the converged
    /// Fock — the very `C` the response was solved against.
    pub mos: Matrix,
    /// Orbital energies from the same eigensolve.
    pub orbital_energies: Vec<f64>,
    /// Shell-space SCC response kernel `K = d^2E/dq^2` (isotropic gamma +
    /// third-order diagonal [+ D4 charge response when `include_d4`]) used by
    /// the CPHF operator.
    pub shell_scc_kernel: Matrix,
    /// Converged AO scalar potential `v_mu` — the CPHF's frozen scalar shift.
    pub ao_scalar_potential: Vec<f64>,
    /// Per-coordinate AO derivative matrices: the COMPLETE explicit Fock
    /// derivative `H0^x` (raw `H0^x`, the CN chain and both scalar/AES shift
    /// folds) and the overlap derivative `S^x`.
    pub derivative_matrices: Vec<crate::cphf::AoDerivativeMatrices>,
    /// Per-coordinate CPHF solutions (amplitudes in `CphfSpace::pairs` order).
    pub solutions: Vec<crate::cphf::CphfSolution>,
    /// Per-coordinate TOTAL AO density responses `dP^x` (orbital + occupied
    /// metric).
    pub density_responses: Vec<Matrix>,
    /// Per-coordinate AO energy-weighted density responses `dW^x`. As on the
    /// Hessian path this deliberately EXCLUDES the AES induced-multipole
    /// response Fock; a consumer that needs it folded in adds it with
    /// [`add_gamma_response_fock_energy_weighted`], exactly like
    /// `gamma_cphf_response_hessian` does per column.
    pub energy_weighted_density_responses: Vec<Matrix>,
    /// The CPHF controls the solve actually ran with
    /// ([`HessianOptions::cphf`]).
    pub cphf: CphfOptions,
}

/// First-order coordination-number gradients in the `[coord][atom]` layout the
/// CPHF derivative potential expects (`dCN_atom / dR_coord`). Mirrors the
/// TD-gradient builder (`tda::gradient::td_cn_h0_cartesian_derivatives`) so
/// the ground-state Hessian and the excited-state gradients share one CN
/// convention.
// pub(crate): shared with the spin-polarized CPHF acceptance tests.
pub(crate) fn cphf_cn_h0_cartesian_derivatives(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    options: &HessianOptions,
) -> Result<Vec<Vec<f64>>> {
    const CN_DERIV_DIST_EPS: f64 = 1.0e-12;
    let nat = system.atoms.len();
    let ndim = 3 * nat;
    let (cutoff, smoothing) = options
        .electronic_options
        .as_ref()
        .map(|o| (o.coordination_cutoff, o.coordination_smoothing.max(0.0)))
        .unwrap_or((0.0, 0.0));
    let cn_deriv = crate::coordination::coordination_with_derivatives_and_radii(
        system,
        CoordinationOptions {
            cutoff: cutoff.max(model.cutoffs.coordination),
            smooth_width: smoothing,
            steepness: 16.0,
        },
        &crate::coordination::cn_radii_for_system(&model.params, system)?,
    )?;
    let mut out = vec![vec![0.0_f64; nat]; ndim];
    for pair in &cn_deriv.pairs {
        if pair.i == pair.j {
            continue;
        }
        let r = pair.r_ij.norm();
        if r <= CN_DERIV_DIST_EPS {
            continue;
        }
        let dcn_drij = (pair.r_ij * (pair.dcn_dr / r)).to_array();
        for (axis, &component) in dcn_drij.iter().enumerate() {
            let ci = 3 * pair.i + axis;
            let cj = 3 * pair.j + axis;
            out[ci][pair.i] -= component;
            out[cj][pair.i] += component;
            out[ci][pair.j] -= component;
            out[cj][pair.j] += component;
        }
    }
    Ok(out)
}

pub fn compute_hessian(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    electronic: &ElectronicResult,
    options: HessianOptions,
) -> Result<HessianResult> {
    compute_hessian_impl(system, model, electronic, options, false).map(|(result, _)| result)
}

/// [`compute_hessian`], plus the solved Gamma CPHF response it already built.
///
/// Numerically identical to [`compute_hessian`] — the same solve, the same
/// assembly, the same `HessianResult` — it just keeps the response objects
/// instead of dropping them (see [`GammaCphfResponse`]). The second element is
/// `None` whenever the analytic integer-occupation Gamma route did not run.
///
/// Costs nothing extra beyond retaining the response matrices: the only added
/// work is cloning the (small) MO coefficients, orbital energies, shell kernel
/// and AO scalar potential; the per-coordinate `3N` matrices are moved out of
/// the solver result, not copied.
pub fn compute_hessian_with_gamma_response(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    electronic: &ElectronicResult,
    options: HessianOptions,
) -> Result<(HessianResult, Option<GammaCphfResponse>)> {
    compute_hessian_impl(system, model, electronic, options, true)
}

fn compute_hessian_impl(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    electronic: &ElectronicResult,
    options: HessianOptions,
    capture_gamma_response: bool,
) -> Result<(HessianResult, Option<GammaCphfResponse>)> {
    let _profile = crate::profile::scope("hessian.compute.total");
    if let Some(eo) = options.electronic_options.as_ref() {
        crate::electronic::apply_fourth_order_coefficient(eo);
    }
    // The EEQ-BC D4 charge source evaluates the dispersion at SCF-INDEPENDENT
    // charges `q(R)`, so (a) D4 contributes no Fock shift and no charge-response
    // kernel to the SCC, and (b) the total second derivative picks up the
    // explicit chain through `q(R)` that [`eeqbc_d4_charge_chain_hessian`] adds.
    // Both are wired below; this is no longer a reason to fall back to FD.
    let eeqbc_d4 = options
        .electronic_options
        .as_ref()
        .map(|e| e.d4_charge_source == crate::dispersion::D4ChargeSource::EeqBc)
        .unwrap_or(false);
    // The dispersion charges the FIXED-CHARGE D4 blocks must be evaluated at.
    // For the SCF charge source these are the Mulliken charges the SCC
    // converged to; for EEQ-BC they are the bond-capacitor charges, which is
    // also what `native_analytic_gradient` uses, so the analytic Hessian and
    // the gradient it is validated against agree term by term.
    let d4_charges: Vec<f64> = if eeqbc_d4 && options.include_d4 {
        if system.lattice.is_some() {
            return Err(Gfn2Error::InvalidInput(
                "EEQ-BC D4 charge source is implemented for non-periodic systems only".to_string(),
            ));
        }
        let charge = options
            .electronic_options
            .as_ref()
            .map(|e| e.charge)
            .unwrap_or(0.0);
        crate::eeqbc::eeqbc_charges(system, charge)?.q
    } else {
        electronic.atomic_charges.clone()
    };
    // D4's coupling to the SELF-CONSISTENT density. Zero under EEQ-BC: the
    // dispersion charges do not respond to the SCF, so the CPHF kernel, the
    // Fock shift and the Pulay projection must all see `include_d4 = false`
    // there, exactly as the SCF itself does (`electronic::gamma` builds no D4
    // context and zeroes `atomic_potential` for this charge source).
    let scc_d4 = options.include_d4 && !eeqbc_d4;
    // Diagnostic bisection of the decoupling above: a bitmask that forces
    // individual D4 couplings back ON under EEQ-BC so a Hessian residual can be
    // attributed to one of them instead of to "the SCC side". Unset in
    // production (the `GFN2_DIAG_*` convention used throughout this module).
    // 1 = charge-response kernel, 2 = CPHF D4 Fock shift, 4 = AO scalar
    // potential derivatives, 8 = direct Pulay.
    let diag_mask = std::env::var("GFN2_DIAG_EEQBC_SCC_D4")
        .ok()
        .and_then(|v| v.parse::<u8>().ok())
        .unwrap_or(0);
    let scc_d4_kernel = scc_d4 || (options.include_d4 && eeqbc_d4 && diag_mask & 1 != 0);
    let scc_d4_shift = scc_d4 || (options.include_d4 && eeqbc_d4 && diag_mask & 2 != 0);
    let scc_d4_dv = scc_d4 || (options.include_d4 && eeqbc_d4 && diag_mask & 4 != 0);
    let scc_d4_pulay = scc_d4 || (options.include_d4 && eeqbc_d4 && diag_mask & 8 != 0);
    // Resolve the relaxed-Hessian strategy. Since v0.5.0 the default is the
    // fully analytic CPHF response (validated to the FD truncation floor on
    // molecular / Gamma-cell / k-point references, all terms enabled). The
    // pre-0.5.0 env toggles are honored for one deprecation release:
    // GFN2_ANALYTIC_HESSIAN=1 forces Analytic (now the default anyway) and
    // GFN2_NON_GAMMA_FD_HESSIAN=1 forces the non-Gamma FD cross-check.
    let gamma_reference = electronic.occupations.len() == electronic.basis.len()
        && electronic.orbital_energies.len() == electronic.basis.len();
    let mut mode = options.mode;
    if std::env::var("GFN2_ANALYTIC_HESSIAN").is_ok() {
        mode = HessianMode::Analytic;
    }
    if !gamma_reference && std::env::var("GFN2_NON_GAMMA_FD_HESSIAN").is_ok() {
        mode = HessianMode::FiniteDifference;
    }
    if electronic.lc.is_some() {
        // LC: no closed-form analytic base is wired for this experimental path,
        // so the whole relaxed Hessian is the central FD of the validated analytic gradient
        // (which already contains the explicit long-range-exchange terms).
        let hessian = finite_difference_relaxed_hessian(system, model, electronic, &options)?;
        return Ok((
            HessianResult {
                hessian,
                fixed_charge_energy: electronic.repulsion_energy
                    + electronic.isotropic_scc_energy
                    + electronic.third_order_energy,
                d4_energy: electronic.d4_energy,
                aes_energy: electronic.aes_pair_energy,
                includes_cphf_response: true,
                includes_direct_pulay: options.include_direct_pulay,
                mode_used: HessianMode::FiniteDifference,
            },
            None,
        ));
    }
    // Open-shell and spin-polarized references, and what each of them reaches:
    //
    // * GAMMA MOLECULAR - the analytic coupled two-channel spin CPHF (v0.5.0),
    //   at integer channel occupations AND Fermi-smeared ones (the two-channel
    //   Mermin response, v0.6.0 - the smeared case is what the degenerate-pi
    //   radical diatomics need).
    // * NON-GAMMA (a k-point mesh) UHF at integer occupations - the two-channel
    //   BLOCH spin CPHF (v0.6.0), whose per-k AO responses feed the same
    //   `bloch_cphf_response_hessian` the closed-shell mesh uses.
    // * Everything else - the full FD of the (spin-complete) analytic gradient.
    //
    // A SPIN-POLARIZED mesh stays on FD for a concrete missing piece rather
    // than caution: it would additionally need the three fixed-orbital spin
    // blocks in Bloch form, which do not exist. They all carry `W` or
    // `V = W m`, so they vanish for UHF, which is why the UHF case above is
    // complete without them.
    //
    // Worth knowing if this ever looks wrong again: linear response is not the
    // right object at an orbital DEGENERACY, and an open-shell test system can
    // walk into one without announcing it. A near-equilateral H3 - the textbook
    // Jahn-Teller case - has a degenerate alpha SOMO/LUMO, and there the CPHF
    // denominator `eps_a - eps_i` collapses: its response block came out at
    // `9.4` and the Hessian missed the gradient FD by `1.2e-3`, while the SAME
    // cell at a distorted geometry gives a response block of `0.079` and a
    // residual of `3.2e-7`. Neither a coefficient scan, nor tightening the CPHF
    // from `1e-8` to `1e-14`, nor the charge response (which matches the SCF FD
    // to ~7e-8 relative) pointed at it; only the geometry did.
    //
    // A smeared reference needs the temperature that produced the smear, and
    // that only reaches the CPHF through `electronic_options`; without it the
    // solver would refuse, so route those to FD here rather than failing.
    if options.include_cphf_response
        && mode == HessianMode::Analytic
        && (electronic.unpaired_electrons != 0 || electronic.spin_polarization_energy != 0.0)
    {
        let smeared = crate::cphf::spin_occupations_are_fractional(
            &electronic.alpha_occupations,
            &electronic.beta_occupations,
        );
        let temperature_available = options
            .electronic_options
            .as_ref()
            .is_some_and(|o| o.electronic_temperature > 0.0);
        let molecular_gamma = system.lattice.is_none() && gamma_reference;
        let bloch_mesh_uhf =
            !gamma_reference && !smeared && electronic.spin_polarization_energy == 0.0;
        let reachable = if molecular_gamma {
            !smeared || temperature_available
        } else {
            bloch_mesh_uhf
        };
        if !reachable {
            mode = HessianMode::FiniteDifference;
        }
    }
    if options.include_cphf_response && mode != HessianMode::Analytic {
        if options.electronic_options.is_none() {
            return Err(Gfn2Error::InvalidInput(format!(
                "HessianMode::{mode:?} requires HessianOptions.electronic_options (the displaced-SCF settings)"
            )));
        }
        if mode == HessianMode::FiniteDifference {
            let hessian = finite_difference_relaxed_hessian(system, model, electronic, &options)?;
            return Ok((
                HessianResult {
                    hessian,
                    fixed_charge_energy: electronic.repulsion_energy
                        + electronic.isotropic_scc_energy
                        + electronic.third_order_energy,
                    d4_energy: electronic.d4_energy,
                    aes_energy: electronic.aes_pair_energy,
                    includes_cphf_response: true,
                    includes_direct_pulay: options.include_direct_pulay,
                    mode_used: HessianMode::FiniteDifference,
                },
                None,
            ));
        }
        // Semi-numerical Hessian (the v0.4.x default, kept as HessianMode::SemiNumerical):
        // everything that does NOT involve the electronic-structure calculation — the
        // classical nuclear repulsion and D4 dispersion — is the EXACT analytic Hessian;
        // everything that involves the SCC/electronic density (H0, Pulay, isotropic SCC,
        // AES, and the full density/charge relaxation) is the central FD of the validated
        // analytic gradient. Implemented as
        //   H = FD(g_full) - FD(g_classical) + H_classical^analytic
        // where g_classical is the repulsion+D4 force (no SCF). FD(g_classical) reproduces the
        // classical block's FD truncation inside FD(g_full) and cancels it exactly, so the
        // classical block is restored at its exact analytic value (no FD noise → tighter
        // acoustic sum rule), while the SCC/electronic block stays numerical. (The historical
        // reason this was the default — a ~9e-5 structural residual in the analytic CPHF
        // response — was root-caused and fixed in v0.5.0; Analytic is now the default.)
        let step = if options.finite_difference_step.is_finite()
            && options.finite_difference_step > 0.0
        {
            options.finite_difference_step
        } else {
            DEFAULT_FD_STEP
        };
        let mut d4_options = default_d4_options_from_system(system);
        d4_options.enabled = options.include_d4;
        let classical_analytic = classical_hessian(
            system,
            model,
            Some(&d4_charges),
            ClassicalHessianOptions {
                include_repulsion: options.include_fixed_charge,
                include_scc: false,
                include_d4: options.include_d4,
                d4: d4_options,
                finite_difference_step: step,
            },
        )?
        .hessian;
        let classical_fd = finite_difference_classical_hessian(
            system,
            model,
            &d4_charges,
            options.include_fixed_charge,
            options.include_d4,
            step,
        )?;
        let full_fd = finite_difference_relaxed_hessian(system, model, electronic, &options)?;
        let mut hessian = full_fd;
        let slice = hessian.as_mut_slice();
        let cfd = classical_fd.as_slice();
        let can = classical_analytic.as_slice();
        for i in 0..slice.len() {
            slice[i] += can[i] - cfd[i];
        }
        return Ok((
            HessianResult {
                hessian,
                fixed_charge_energy: electronic.repulsion_energy
                    + electronic.isotropic_scc_energy
                    + electronic.third_order_energy,
                d4_energy: electronic.d4_energy,
                aes_energy: electronic.aes_pair_energy,
                includes_cphf_response: true,
                includes_direct_pulay: options.include_direct_pulay,
                mode_used: HessianMode::SemiNumerical,
            },
            None,
        ));
    }
    let mut fixed = if options.include_fixed_charge {
        let _profile = crate::profile::scope("hessian.compute.classical");
        let mut classical_options = ClassicalHessianOptions {
            include_repulsion: true,
            include_scc: false,
            include_d4: options.include_d4,
            d4: default_d4_options_from_system(system),
            finite_difference_step: options.finite_difference_step,
        };
        classical_options.d4.enabled = options.include_d4;
        classical_hessian(system, model, Some(&d4_charges), classical_options)?
    } else {
        ClassicalHessianResult {
            energy: 0.0,
            hessian: Matrix::zeros(3 * system.atoms.len(), 3 * system.atoms.len()),
            repulsion_energy: 0.0,
            scc_energy: 0.0,
            d4_energy: 0.0,
        }
    };
    if options.include_fixed_charge {
        let _profile = crate::profile::scope("hessian.compute.shell_ies");
        let (scc_energy, scc_hessian) = shell_resolved_ies_hessian(
            system,
            model,
            &electronic.basis,
            &electronic.shell_charges,
        )?;
        add_matrix(&mut fixed.hessian, &scc_hessian)?;
        fixed.energy += scc_energy;
        fixed.scc_energy = scc_energy;
    }
    let mut hessian = fixed.hessian;
    let mut kpoint_bands = None;
    let mut aes_energy = 0.0;
    if options.include_aes_frozen {
        // The pair-geometry (frozen-multipole) AES second derivative
        // (1/2 M^T d2T/dR2 M, damping-radius CN chain included) is NOT part of
        // the direct-Pulay AES projection — the projection differentiates the
        // moment integrals against the FIXED AES potential (M'' term), which is
        // a different block of d2E_AES/dR2|_P. Add it on every path. (A
        // historical "double-count" scale scan concluded scale 0 was optimal,
        // but that experiment ran while this block carried a sign-flipped
        // q-theta coefficient; with the sign fixed, the same scan puts the
        // optimum at exactly 1 and the water all-terms relaxed residual drops
        // from 4.5e-3 to 5.9e-8 Eh/bohr^2.)
        let _profile = crate::profile::scope("hessian.compute.aes_frozen");
        let aes = aes_frozen_multipole_hessian(system, model, &electronic.multipoles)?;
        add_matrix(&mut hessian, &aes)?;
        aes_energy = electronic.aes_pair_energy;
    }
    let mut includes_direct_pulay = false;
    if options.include_direct_pulay {
        let _profile = crate::profile::scope("hessian.compute.direct_pulay");
        let direct = if gamma_reference {
            hessian_pulay::direct_pulay_hessian(
                system,
                model,
                electronic,
                scc_d4_pulay,
                options.include_aes_frozen,
                crate::integrals::IntegralOptions {
                    cutoff: model.cutoffs.integral,
                    screening_threshold: 0.0,
                },
            )?
        } else {
            let electronic_options = options.electronic_options.as_ref().ok_or_else(|| {
                Gfn2Error::InvalidInput(
                    "non-Gamma direct Pulay Hessian requires HessianOptions.electronic_options with the SCF k-point mesh"
                        .to_string(),
                )
            })?;
            let mesh = electronic_options.kpoint_grid.ok_or_else(|| {
                Gfn2Error::InvalidInput(
                    "non-Gamma direct Pulay Hessian requires a k-point mesh".to_string(),
                )
            })?;
            if mesh == [1, 1, 1] {
                return Err(Gfn2Error::InvalidInput(
                    "non-Gamma direct Pulay Hessian requires a non-Gamma k-point mesh".to_string(),
                ));
            }
            let bands = {
                let _profile = crate::profile::scope("hessian.compute.reconstruct_kpoint_bands");
                reconstruct_kpoint_gradient_bands(system, model, electronic, electronic_options)?
            };
            let mut direct = hessian_pulay::direct_pulay_hessian_kpoints(
                system,
                model,
                electronic,
                &bands,
                scc_d4_pulay,
                options.include_aes_frozen,
                crate::integrals::IntegralOptions {
                    cutoff: if electronic_options.integral_cutoff > 0.0 {
                        electronic_options.integral_cutoff
                    } else {
                        model.cutoffs.integral
                    },
                    screening_threshold: electronic_options.integral_screening.max(0.0),
                },
            )?;
            if options.include_aes_frozen
                && std::env::var("GFN2_DIAG_NO_BLOCH_AES_DIRECT_CROSS").is_err()
            {
                let cutoff = if electronic_options.integral_cutoff > 0.0 {
                    electronic_options.integral_cutoff
                } else {
                    model.cutoffs.integral
                };
                let image_pairs = precompute_ao_image_integral_pairs(
                    system,
                    &model.params,
                    &electronic.basis,
                    IntegralOptions {
                        cutoff,
                        screening_threshold: electronic_options.integral_screening.max(0.0),
                    },
                )?;
                let direct_aes_dv = bloch_aes_pulay_potential_cross_hessian(
                    system,
                    model,
                    &electronic.basis,
                    &image_pairs,
                    &bands,
                    &electronic.multipoles,
                )?;
                if std::env::var("GFN2_DIAG_FLIP_BLOCH_AES_DIRECT_CROSS").is_ok() {
                    subtract_matrix(&mut direct, &direct_aes_dv)?;
                } else {
                    add_matrix(&mut direct, &direct_aes_dv)?;
                }
                // Frozen explicit-moment self term (dM/dR . Gamma . dM/dR'), the
                // AES analogue missing from the k-point Pulay cross.  Together with
                // the +comps direct cross this completes the frozen AES second
                // derivative (validated to ~1e-8 on H2/water).
                if std::env::var("GFN2_DIAG_NO_BLOCH_AES_FROZEN_SELF_ZKZ").is_err() {
                    let ndim = 3 * system.atoms.len();
                    let mut explicit_metric = Vec::with_capacity(ndim);
                    for row in 0..ndim {
                        let mut m = vec![AtomicMultipole::default(); system.atoms.len()];
                        add_bloch_explicit_aes_moment_response(
                            system,
                            &electronic.basis,
                            &image_pairs,
                            &bands,
                            row,
                            &mut m,
                        )?;
                        explicit_metric.push(m);
                    }
                    let zscale = if std::env::var("GFN2_DIAG_BLOCH_AES_FROZEN_SELF_ZKZ_NEG").is_ok()
                    {
                        -1.0
                    } else {
                        1.0
                    };
                    // O(N^3), not O(N^4). `aes_multipole_cross_energy` costs
                    // THREE Ewald AES sums per call, so filling this block
                    // directly was `3 ndim^2` of them. The AES energy is a
                    // quadratic form and its potentials are `dE/dM`, so one
                    // potential set per column (`ndim` Ewald sums) plus a
                    // contraction gives the identical numbers.
                    let metric_potentials = explicit_metric
                        .iter()
                        .map(|m| aes_multipole_potentials(system, model, m))
                        .collect::<Result<Vec<_>>>()?;
                    for row in 0..ndim {
                        for col in 0..ndim {
                            direct[(row, col)] += zscale
                                * aes_cross_energy_from_potentials(
                                    &explicit_metric[row],
                                    &metric_potentials[col],
                                );
                        }
                    }
                }
            }
            kpoint_bands = Some(bands);
            direct
        };
        add_matrix(&mut hessian, &direct)?;
        if gamma_reference && options.include_aes_frozen {
            let image_pairs = precompute_ao_image_integral_pairs(
                system,
                &model.params,
                &electronic.basis,
                IntegralOptions {
                    cutoff: model.cutoffs.integral,
                    screening_threshold: 0.0,
                },
            )?;
            let direct_aes_dv = gamma_aes_pulay_potential_cross_hessian(
                system,
                model,
                &electronic.basis,
                &image_pairs,
                &electronic.density,
                &electronic.multipoles,
            )?;
            add_matrix(&mut hessian, &direct_aes_dv)?;
        }
        includes_direct_pulay = true;
    }
    let mut includes_cphf_response = false;
    let mut gamma_response: Option<GammaCphfResponse> = None;
    if options.include_cphf_response {
        let _profile = crate::profile::scope("hessian.compute.cphf_response");
        // Open-shell (UHF-style) and spin-polarized Gamma molecular
        // references route through the coupled two-channel spin CPHF below;
        // everything else open-shell was already downgraded to FD by the
        // dispatcher.
        let open_shell_reference =
            electronic.unpaired_electrons != 0 || electronic.spin_polarization_energy != 0.0;
        // Fermi-smeared (fractional) occupations route the Gamma branch through
        // the finite-temperature Mermin CPHF response instead of the strict
        // occ-virt (T=0) solve.
        let fractional_occupations = electronic
            .occupations
            .iter()
            .any(|&occ| occ.is_finite() && occ > 1.0e-8 && (occ - 2.0).abs() > 1.0e-8);
        let shell_scc_kernel = {
            let _profile = crate::profile::scope("hessian.compute.cphf_setup.shell_kernel");
            let mut kernel = response_shell_scc_kernel_matrix(system, model, &electronic.basis)?;
            add_third_order_response_kernel(&mut kernel, model, electronic)?;
            add_d4_charge_response_kernel(&mut kernel, system, model, electronic, scc_d4_kernel)?;
            kernel
        };
        let cphf_d4_shift = {
            let _profile = crate::profile::scope("hessian.compute.cphf_setup.d4_potential");
            cphf_d4_atomic_potential(system, model, electronic, scc_d4_shift)?
        };
        let cphf_ao_scalar_potential = native_ao_scalar_potentials(
            system,
            model,
            &electronic.basis,
            &electronic.shell_charges,
            Some(&electronic.shell_scc_potential),
            &cphf_d4_shift,
            model.cutoffs.scc_short_range,
        )?;
        let cphf_ao_scalar_potential_derivatives = {
            let _profile = crate::profile::scope("hessian.compute.cphf_setup.ao_scalar_derivs");
            cphf_ao_scalar_potential_derivatives(system, model, electronic, scc_d4_dv)?
        };
        let cphf_aes_dv_step = std::env::var("GFN2_DIAG_CPHF_AES_DV_STEP")
            .ok()
            .and_then(|value| value.parse::<f64>().ok())
            .filter(|value| value.is_finite() && *value > 0.0)
            .unwrap_or(1.0e-5);
        let cphf_aes_potential_derivatives =
            if options.include_aes_frozen && std::env::var("GFN2_DIAG_NO_CPHF_AES_DV").is_err() {
                // Analytic for every system class (molecular/0D/1D direct
                // sums and 2D/3D Ewald with reciprocal-space Jacobians); the
                // five-point FD survives only as the test oracle.
                let _profile = crate::profile::scope("hessian.compute.cphf_setup.aes_potential_derivs");
                Some(aes_potential_deriv::cphf_aes_potential_derivatives(
                    system,
                    model,
                    &electronic.multipoles,
                    cphf_aes_dv_step,
                )?)
            } else {
                None
            };
        // First-order CN gradients for the CN chain of dH0/dx in the CPHF RHS
        // and response contraction. The direct Pulay block covers the
        // fixed-density CN second derivative; the RESPONSE coupling (the
        // density response against the CN part of the perturbed H0) needs
        // these gradients in the RHS. Leaving them out was the root cause of
        // the historical ~9.3e-5 "structural residual": the v0.5.0 L0
        // diagnosis showed the analytic/semi-numerical deviation collapses
        // from 8.85e-5 to 4.7e-9 on water when the KCN parameters are zeroed,
        // and enabling this term closes the gap with CN physics on. (The old
        // comment here claimed the residual was non-CN based on an
        // experiment that compared two arrangements both missing this
        // coupling.)
        let cphf_cn_active = options
            .electronic_options
            .as_ref()
            .map(|o| o.enable_cn_hamiltonian)
            .unwrap_or(true);
        let cphf_cn_h0_gradients = if cphf_cn_active {
            Some(cphf_cn_h0_cartesian_derivatives(system, model, &options)?)
        } else {
            None
        };
        let cphf_derivative_potential = CphfDerivativePotential {
            ao_scalar_potential: Some(&cphf_ao_scalar_potential),
            ao_scalar_potential_derivatives: Some(&cphf_ao_scalar_potential_derivatives),
            cn_h0_derivatives: cphf_cn_h0_gradients.as_deref(),
            aes_potential: options
                .include_aes_frozen
                .then_some(&electronic.aes_potential),
            aes_potential_derivatives: cphf_aes_potential_derivatives.as_deref(),
            aes_response: options
                .include_aes_frozen
                .then_some(CphfAesResponseOptions {
                    ewald: model.ewald,
                    charged_cell: model.pbc_electrostatics.charged_cell,
                    damping_cutoff: model.cutoffs.aes,
                }),
        };
        // GAMMA open shell takes the two-channel Gamma spin assembly. A
        // non-Gamma open shell falls through to the Bloch branch below, which
        // has its own two-channel route; putting it here as well would shadow
        // that branch and make it dead.
        if open_shell_reference && gamma_reference {
            if system.lattice.is_some() {
                return Err(Gfn2Error::InvalidInput(
                    "open-shell analytic Hessian at GAMMA is molecular only - the Gamma spin \
                     CPHF has no periodic form and there is no Bloch problem to build at a \
                     single point (the dispatcher should have routed this to FD)"
                        .to_string(),
                ));
            }
            let ao_options = AoDerivativeOptions {
                cutoff: model.cutoffs.integral,
                screening_threshold: 0.0,
            };
            let response_hessian = spin_response::open_shell_gamma_relaxed_response_hessian(
                system,
                model,
                electronic,
                &options,
                &shell_scc_kernel,
                cphf_derivative_potential,
                ao_options,
                options.cphf,
            )?;
            add_matrix(&mut hessian, &response_hessian)?;
        } else if gamma_reference {
            let eig =
                lowdin_solve_generalized(&electronic.fock, &electronic.integrals.overlap, 1.0e-10)?;
            let ao_options = AoDerivativeOptions {
                cutoff: model.cutoffs.integral,
                screening_threshold: 0.0,
            };
            let cphf_options = options.cphf;
            let mut response_hessian = if fractional_occupations {
                let electronic_temperature = options
                    .electronic_options
                    .as_ref()
                    .map(|o| o.electronic_temperature)
                    .filter(|t| *t > 0.0)
                    .ok_or_else(|| {
                        Gfn2Error::InvalidInput(
                            "finite-temperature Mermin CPHF Hessian requires HessianOptions.electronic_options with electronic_temperature > 0".to_string(),
                        )
                    })?;
                let solve_ft = |extra: Option<&[Matrix]>| {
                    solve_gamma_finite_temperature_cphf_response(
                        system,
                        &model.params,
                        &electronic.basis,
                        &shell_scc_kernel,
                        &eig.vectors,
                        &eig.values,
                        &electronic.occupations,
                        &electronic.integrals.overlap,
                        &electronic.coordination_numbers,
                        electronic_temperature,
                        ao_options,
                        cphf_options,
                        cphf_derivative_potential,
                        extra,
                    )
                };
                // First solve the SCC(+3rd-order+D4) self-consistent finite-T
                // response; then, if AES is active, converge the AES density
                // response by feeding the AES-induced Fock back in as an extra
                // explicit perturbation (the same response functions the integer
                // path uses, so no convention drift).  When AES converges, the
                // resulting energy-weighted response already carries the AES
                // contribution, so the assembly must not re-add it.
                let mut response = solve_ft(None)?;
                if !response.converged {
                    return Err(Gfn2Error::InvalidInput(format!(
                        "finite-temperature CPHF Hessian response did not converge; max residual {:.3e}",
                        response.max_residual_norm
                    )));
                }
                let mut response_w_includes_aes = false;
                if options.include_aes_frozen {
                    let aes_image_pairs = precompute_ao_image_integral_pairs(
                        system,
                        &model.params,
                        &electronic.basis,
                        IntegralOptions {
                            cutoff: model.cutoffs.integral,
                            screening_threshold: 0.0,
                        },
                    )?;
                    let n = electronic.basis.len();
                    let ndim = 3 * system.atoms.len();
                    // Geometry-only AO moment derivatives, shared by the
                    // explicit-DM precompute below and by every multipole
                    // response walk of the 60 AES self-consistency iterations.
                    let aes_pair_derivs = precompute_gamma_pair_moment_derivatives(
                        system,
                        &electronic.basis,
                        &aes_image_pairs,
                    )?;
                    // Ground-density explicit-DM term is fixed across the 60 AES
                    // self-consistency iterations; precompute it once.
                    let aes_explicit_dm = precompute_gamma_aes_explicit_dm(
                        system,
                        &electronic.basis,
                        &aes_image_pairs,
                        &electronic.density,
                        Some(&aes_pair_derivs),
                    )?;
                    let mut extra_fock: Vec<Matrix> = vec![Matrix::zeros(n, n); ndim];
                    let mut best_change = f64::INFINITY;
                    for _aes_iter in 0..60 {
                        let mut new_extra = Vec::with_capacity(ndim);
                        let mut max_change = 0.0_f64;
                        for col in 0..ndim {
                            let multipole_response = gamma_response_multipoles_from_image_pairs(
                                system,
                                &electronic.basis,
                                &aes_image_pairs,
                                col,
                                &response.density_responses[col],
                                &electronic.density,
                                Some(aes_explicit_dm[col].as_slice()),
                                Some(&aes_pair_derivs),
                            )?;
                            let response_potential = crate::aes::ewald_aes_potentials(
                                system,
                                &model.params,
                                &multipole_response,
                                model.ewald,
                                aes_cross_charged_cell(system, model, &multipole_response),
                                model.cutoffs.aes,
                            )?;
                            let response_fock = gamma_aes_response_fock_matrix_from_image_pairs(
                                &electronic.basis,
                                &aes_image_pairs,
                                &response_potential,
                            )?;
                            max_change =
                                max_change.max(response_fock.max_abs_diff(&extra_fock[col]));
                            new_extra.push(response_fock);
                        }
                        if max_change < 1.0e-8 {
                            // Converged: `response` already reflects this `extra_fock`
                            // to within tolerance, and `extra_fock` is not read after
                            // the break, so no final store of `new_extra` is needed.
                            response_w_includes_aes = true;
                            break;
                        }
                        if max_change > 2.0 * best_change {
                            // AES coupling diverging: abandon the self-consistent
                            // AES response and fall back to the first-order AES
                            // contribution added by the assembly below.
                            response = solve_ft(None)?;
                            response_w_includes_aes = false;
                            break;
                        }
                        best_change = best_change.min(max_change);
                        let mix = 0.5_f64;
                        for col in 0..ndim {
                            for i in 0..n {
                                for j in 0..n {
                                    extra_fock[col][(i, j)] = mix * new_extra[col][(i, j)]
                                        + (1.0 - mix) * extra_fock[col][(i, j)];
                                }
                            }
                        }
                        response = solve_ft(Some(&extra_fock))?;
                        if !response.converged {
                            return Err(Gfn2Error::InvalidInput(format!(
                                "finite-temperature CPHF (AES self-consistency) did not converge; max residual {:.3e}",
                                response.max_residual_norm
                            )));
                        }
                    }
                }
                gamma_cphf_response_hessian(
                    system,
                    model,
                    electronic,
                    &options,
                    &eig.vectors,
                    &response.derivative_matrices,
                    &response.density_responses,
                    &response.energy_weighted_density_responses,
                    response_w_includes_aes,
                )?
            } else {
                let response = solve_gamma_cartesian_cphf_hessian_response(
                    system,
                    &model.params,
                    &electronic.basis,
                    &shell_scc_kernel,
                    &eig.vectors,
                    &eig.values,
                    &electronic.occupations,
                    &electronic.integrals.overlap,
                    &electronic.coordination_numbers,
                    ao_options,
                    cphf_options,
                    cphf_derivative_potential,
                )?;
                if !response.converged {
                    return Err(Gfn2Error::InvalidInput(format!(
                        "CPHF Hessian response did not converge; max residual {:.3e}",
                        response.max_residual_norm
                    )));
                }
                let assembled = gamma_cphf_response_hessian(
                    system,
                    model,
                    electronic,
                    &options,
                    &eig.vectors,
                    &response.derivative_matrices,
                    &response.density_responses,
                    &response.energy_weighted_density_responses,
                    false,
                )?;
                if capture_gamma_response {
                    // Hand the SOLVED response back instead of letting a second
                    // consumer re-solve the identical 3N-column system. The
                    // per-coordinate matrices are moved, not copied.
                    gamma_response = Some(GammaCphfResponse {
                        mos: eig.vectors.clone(),
                        orbital_energies: eig.values.clone(),
                        shell_scc_kernel: shell_scc_kernel.clone(),
                        ao_scalar_potential: cphf_ao_scalar_potential.clone(),
                        derivative_matrices: response.derivative_matrices,
                        solutions: response.solutions,
                        density_responses: response.density_responses,
                        energy_weighted_density_responses: response
                            .energy_weighted_density_responses,
                        cphf: cphf_options,
                    });
                }
                assembled
            };
            if let Some(s) = std::env::var("GFN2_DIAG_CPHF_RESPONSE_SCALE")
                .ok()
                .and_then(|v| v.parse::<f64>().ok())
            {
                for r in 0..response_hessian.rows() {
                    for c in 0..response_hessian.cols() {
                        response_hessian[(r, c)] *= s;
                    }
                }
            }
            add_matrix(&mut hessian, &response_hessian)?;
        } else {
            let electronic_options = options.electronic_options.as_ref().ok_or_else(|| {
                Gfn2Error::InvalidInput(
                    "non-Gamma Bloch CPHF Hessian response requires HessianOptions.electronic_options with the SCF k-point mesh"
                        .to_string(),
                )
            })?;
            let mesh = electronic_options.kpoint_grid.ok_or_else(|| {
                Gfn2Error::InvalidInput(
                    "non-Gamma Bloch CPHF Hessian response requires a k-point mesh".to_string(),
                )
            })?;
            if mesh == [1, 1, 1] {
                return Err(Gfn2Error::InvalidInput(
                    "non-Gamma Bloch CPHF Hessian response requires a non-Gamma k-point mesh"
                        .to_string(),
                ));
            }
            let bands = match kpoint_bands.take() {
                Some(bands) => bands,
                None => {
                    let _profile =
                        crate::profile::scope("hessian.compute.reconstruct_kpoint_bands");
                    reconstruct_kpoint_gradient_bands(
                        system,
                        model,
                        electronic,
                        electronic_options,
                    )?
                }
            };
            let ao_deriv_options = AoDerivativeOptions {
                cutoff: if electronic_options.integral_cutoff > 0.0 {
                    electronic_options.integral_cutoff
                } else {
                    model.cutoffs.integral
                },
                screening_threshold: electronic_options.integral_screening.max(0.0),
            };
            // Fermi-smeared (fractional) k-point references route through the
            // finite-temperature (Mermin) Bloch CPHF response; integer references
            // use the strict occ-virt Bloch CPHF.  Both produce the per-k AO
            // density/energy-weighted responses contracted by the same assembly.
            let non_gamma_fractional = electronic
                .occupations
                .iter()
                .any(|&occ| occ.is_finite() && occ > 1.0e-8 && (occ - 2.0).abs() > 1.0e-8);
            let response_hessian = if bands.beta.is_some() {
                // OPEN SHELL on a mesh. `KPointGradientBands` already carries
                // both channels, so the only extra inputs are the spin kernel
                // and the reference spin potentials — both zero for plain UHF,
                // which is the whole domain the dispatcher lets through here
                // (a spin-polarized mesh is still routed to FD above, for want
                // of the three fixed-orbital spin blocks in Bloch form).
                let nshell = electronic.basis.shells.len();
                let response = crate::cphf::solve_spin_bloch_cartesian_cphf(
                    system,
                    &model.params,
                    &electronic.basis,
                    &shell_scc_kernel,
                    &Matrix::zeros(nshell, nshell),
                    bands,
                    &vec![0.0_f64; nshell],
                    &electronic.coordination_numbers,
                    ao_deriv_options,
                    options.cphf,
                    cphf_derivative_potential,
                )?;
                if !response.converged {
                    return Err(Gfn2Error::InvalidInput(format!(
                        "open-shell Bloch CPHF Hessian response did not converge; max residual \
                         {:.3e}",
                        response.max_residual_norm
                    )));
                }
                bloch_cphf_response_hessian(
                    system,
                    model,
                    electronic,
                    &options,
                    electronic_options,
                    &response.ao_responses,
                    &response.charge_responses,
                    &response.aes_multipole_responses,
                )?
            } else if non_gamma_fractional {
                let electronic_temperature = electronic_options.electronic_temperature;
                if !(electronic_temperature > 0.0) {
                    return Err(Gfn2Error::InvalidInput(
                        "non-Gamma fractional (finite-temperature) Bloch CPHF Hessian requires \
                         HessianOptions.electronic_options with electronic_temperature > 0"
                            .to_string(),
                    ));
                }
                let response = solve_bloch_finite_temperature_cphf_response(
                    system,
                    &model.params,
                    &electronic.basis,
                    &shell_scc_kernel,
                    bands,
                    &electronic.coordination_numbers,
                    electronic_temperature,
                    ao_deriv_options,
                    options.cphf,
                    cphf_derivative_potential,
                )?;
                if !response.converged {
                    return Err(Gfn2Error::InvalidInput(format!(
                        "finite-temperature Bloch CPHF Hessian response did not converge; max residual {:.3e}",
                        response.max_residual_norm
                    )));
                }
                bloch_cphf_response_hessian(
                    system,
                    model,
                    electronic,
                    &options,
                    electronic_options,
                    &response.ao_responses,
                    &response.shell_charge_responses,
                    &response.aes_multipole_responses,
                )?
            } else {
                let response = solve_bloch_cartesian_cphf_hessian_response(
                    system,
                    &model.params,
                    &electronic.basis,
                    &shell_scc_kernel,
                    bands,
                    &electronic.coordination_numbers,
                    ao_deriv_options,
                    options.cphf,
                    cphf_derivative_potential,
                )?;
                if !response.converged {
                    return Err(Gfn2Error::InvalidInput(format!(
                        "Bloch CPHF Hessian response did not converge; max residual {:.3e}",
                        response.max_residual_norm
                    )));
                }
                if std::env::var("GFN2_DIAG_BLOCH_USE_BAND_RESPONSE_HESSIAN").is_ok() {
                    response.band_response_hessian.clone()
                } else if std::env::var("GFN2_DIAG_BLOCH_USE_RHS_RESPONSE_HESSIAN").is_ok() {
                    response.rhs_response_hessian.clone()
                } else {
                    bloch_cphf_response_hessian(
                        system,
                        model,
                        electronic,
                        &options,
                        electronic_options,
                        &response.ao_responses,
                        &response.shell_charge_responses,
                        &response.aes_multipole_responses,
                    )?
                }
            };
            add_matrix(&mut hessian, &response_hessian)?;
        }
        includes_cphf_response = true;
    }
    // EEQ-BC D4: everything above treated the dispersion charges as CONSTANTS
    // (the fixed-charge block is `d2E_D4/dR2|_q` at `d4_charges`, and the SCC
    // side saw `include_d4 = false`). The remaining chain through `q(R)` is
    // added here, analytically.
    if eeqbc_d4 && options.include_d4 {
        let _profile = crate::profile::scope("hessian.compute.eeqbc_d4_chain");
        let charge = options
            .electronic_options
            .as_ref()
            .map(|e| e.charge)
            .unwrap_or(0.0);
        let chain = eeqbc_d4_charge_chain_hessian(system, model, &d4_charges, charge)?;
        add_matrix(&mut hessian, &chain)?;
        // NOT symmetrized here: every block of `chain` is symmetric by
        // construction (the mixed block is explicitly symmetrized, the
        // curvature is `J^T K J` with `K` symmetric, and the charge-Hessian
        // contraction is a scalar second derivative, asserted symmetric to
        // ~1e-17 by `eeqbc::tests`). Symmetrizing the TOTAL here would silently
        // paper over an asymmetry anywhere else in the assembly, which is
        // exactly the diagnostic signal the acceptance test wants to keep.
    }
    Ok((
        HessianResult {
            hessian,
            fixed_charge_energy: fixed.energy,
            d4_energy: fixed.d4_energy,
            aes_energy,
            includes_cphf_response,
            includes_direct_pulay,
            mode_used: HessianMode::Analytic,
        },
        gamma_response,
    ))
}

/// The EEQ-BC dispersion charge chain of `d2E/dR2`.
///
/// With SCF-independent charges the dispersion energy is `E_D4[q(R), R]`, so
/// its total second derivative splits into a frozen-charge part and a chain:
///
/// ```text
/// d2E_D4/dR_a dR_b = d2E_D4/dR_a dR_b |_q                       (a)
///                  + (d2E_D4/dq dR_a) . dq/dR_b + (a <-> b)     (b)
///                  + (dq/dR_a)^T (d2E_D4/dq dq) (dq/dR_b)       (c)
///                  + (dE_D4/dq) . d2q/dR_a dR_b                 (d)
/// ```
///
/// Block (a) is the ordinary fixed-charge D4 Hessian the classical block
/// already added at these charges; this function returns (b) + (c) + (d).
///
/// DOUBLE-COUNTING AUDIT. D4's covalent coordination number is a function of
/// GEOMETRY ONLY, and every D4 primitive used here already carries its own
/// covCN chain internally: `d4_hessian_analytic` differentiates covCN to
/// second order (`dE/dCN . d2CN/dR2`, `d2E/dCN2 . dCN (x) dCN` and the
/// `d2E/dr dCN` cross terms), and `atomic_potential_derivatives` carries the
/// first-order covCN chain of `dV/dR`. None of them differentiates `q` — the
/// charges enter as a plain `&[f64]` and the reference-C6 derivatives have no
/// `dq` member at all. So covCN must NOT be chained again here, and `q` must
/// be — which is exactly the split above.
/// The three separable blocks of [`eeqbc_d4_charge_chain_hessian`], kept apart
/// so the acceptance tests can attribute a residual to one of them instead of
/// only seeing the total.
pub(crate) struct EeqbcD4ChainBlocks {
    /// (b) `(d2E/dq dR_a) . dq/dR_b`, symmetrized.
    pub mixed: Matrix,
    /// (c) `(dq/dR_a)^T (d2E/dq dq) (dq/dR_b)`.
    pub curvature: Matrix,
    /// (d) `(dE/dq) . d2q/dR_a dR_b`.
    pub charge_hessian: Matrix,
}

fn eeqbc_d4_charge_chain_hessian(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    d4_charges: &[f64],
    total_charge: f64,
) -> Result<Matrix> {
    let blocks = eeqbc_d4_charge_chain_blocks(system, model, d4_charges, total_charge)?;
    let ndim = 3 * system.atoms.len();
    let mut chain = blocks.mixed;
    for a in 0..ndim {
        for b in 0..ndim {
            chain[(a, b)] += blocks.curvature[(a, b)] + blocks.charge_hessian[(a, b)];
        }
    }
    Ok(chain)
}

pub(crate) fn eeqbc_d4_charge_chain_blocks(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    d4_charges: &[f64],
    total_charge: f64,
) -> Result<EeqbcD4ChainBlocks> {
    let nat = system.atoms.len();
    let ndim = 3 * nat;
    let mut d4_opts = default_d4_options_from_system(system);
    d4_opts.enabled = true;
    d4_opts.native_reference_enabled = true;
    let d4 = crate::dispersion::D4SelfConsistent::new(d4_opts);
    // (d) needs `dE_D4/dq` — recomputed rather than read from
    // `electronic.d4_atomic_potential`, which this charge source deliberately
    // ZEROES (there is no Fock shift to carry).
    let potential = d4
        .atomic_potential_derivatives(system, &model.params, d4_charges)?;
    let charge_deriv = crate::eeqbc::eeqbc_charge_derivatives(
        system,
        total_charge,
        &potential.potential,
    )?;
    let kernel = cphf_gamma::d4_charge_response_atom_kernel_for_charges(system, model, d4_charges)?;
    if potential.derivatives.len() != ndim || charge_deriv.dq.len() != nat * ndim {
        return Err(Gfn2Error::InvalidInput(
            "EEQ-BC D4 chain: potential-derivative / charge-Jacobian dimension mismatch"
                .to_string(),
        ));
    }
    // (b) the mixed charge/geometry block, both orientations.
    let mut mixed = Matrix::zeros(ndim, ndim);
    for a in 0..ndim {
        for b in 0..ndim {
            let mut acc = 0.0;
            for atom in 0..nat {
                acc += potential.derivatives[a][atom] * charge_deriv.dq[atom * ndim + b];
            }
            mixed[(a, b)] += acc;
            mixed[(b, a)] += acc;
        }
    }
    // (c) the charge-charge curvature sandwiched between two Jacobians.
    let mut curvature = Matrix::zeros(ndim, ndim);
    let mut kdq = vec![0.0_f64; nat * ndim];
    for atom_a in 0..nat {
        for atom_b in 0..nat {
            let k = kernel[(atom_a, atom_b)];
            if k == 0.0 {
                continue;
            }
            for b in 0..ndim {
                kdq[atom_a * ndim + b] += k * charge_deriv.dq[atom_b * ndim + b];
            }
        }
    }
    for atom in 0..nat {
        for a in 0..ndim {
            let ja = charge_deriv.dq[atom * ndim + a];
            if ja == 0.0 {
                continue;
            }
            for b in 0..ndim {
                curvature[(a, b)] += ja * kdq[atom * ndim + b];
            }
        }
    }
    // (d) the potential-contracted charge curvature.
    let mut charge_hessian = Matrix::zeros(ndim, ndim);
    for a in 0..ndim {
        for b in 0..ndim {
            charge_hessian[(a, b)] = charge_deriv.pot_hessian[a * ndim + b];
        }
    }
    Ok(EeqbcD4ChainBlocks {
        mixed,
        curvature,
        charge_hessian,
    })
}

/// Finite-difference Hessian of the analytic free-energy gradient.  Central
/// differences of `native_analytic_gradient` (the Mermin free-energy gradient,
/// valid at finite electronic temperature) for whichever energy terms the
/// options request.  Used as the semi-analytic fallback for the non-Gamma
/// (k-point) relaxed Hessian when the analytic Bloch path is unavailable
/// (fractional occupations) or explicitly disabled.
fn finite_difference_relaxed_hessian(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    electronic: &ElectronicResult,
    options: &HessianOptions,
) -> Result<Matrix> {
    let electronic_options = options.electronic_options.as_ref().ok_or_else(|| {
        Gfn2Error::InvalidInput(
            "finite-difference relaxed Hessian requires HessianOptions.electronic_options"
                .to_string(),
        )
    })?;
    let step = if options.finite_difference_step.is_finite() && options.finite_difference_step > 0.0
    {
        options.finite_difference_step
    } else {
        DEFAULT_FD_STEP
    };
    let mut grad_options = NativeAnalyticGradientOptions {
        electronic: electronic_options.clone(),
        include_repulsion: options.include_fixed_charge,
        include_scc: options.include_fixed_charge,
        include_d4: options.include_d4,
        include_aes: options.include_aes_frozen,
        scf_tolerance_cap: 1.0e-10,
        compute_stress: false,
    };
    // Warm-start every displaced-geometry SCF from the reference-geometry converged
    // shell/atomic charges. With the tiny FD step each displaced SCF then converges in a
    // few iterations instead of from the cold EEQ/zero guess (often 100+), which is the
    // dominant cost of the semi-numerical Hessian. The convergence criterion is unchanged,
    // so the analytic gradient keeps its stationary-point accuracy. (The LC SCF ignores the
    // seed when basis lengths differ; harmless.)
    if !electronic.shell_charges.is_empty() {
        grad_options.electronic.initial_shell_charges = Some(electronic.shell_charges.clone());
    }
    if !electronic.atomic_charges.is_empty() {
        grad_options.electronic.initial_atomic_charges = Some(electronic.atomic_charges.clone());
    }
    if !electronic.multipoles.is_empty() {
        grad_options.electronic.initial_multipoles = Some(electronic.multipoles.clone());
    }
    let ndim = 3 * system.atoms.len();
    let mut hessian = Matrix::zeros(ndim, ndim);
    // Each perturbation column is two independent displaced-geometry gradient evaluations
    // writing a disjoint Hessian column, so the 6N gradients parallelize exactly. The inner
    // analytic-gradient work is forced serial to avoid nested-thread oversubscription.
    let col_job = |col: usize| -> Result<Vec<f64>> {
        let atom = col / 3;
        let axis = col % 3;
        let mut plus = system.clone();
        displace_atom(&mut plus, atom, axis, step);
        let gp = free_energy_gradient_vector(&plus, model, &grad_options)?;
        let mut minus = system.clone();
        displace_atom(&mut minus, atom, axis, -step);
        let gm = free_energy_gradient_vector(&minus, model, &grad_options)?;
        Ok((0..ndim).map(|row| (gp[row] - gm[row]) / (2.0 * step)).collect())
    };
    // Each parallel column worker holds its own displaced SCF state (~O(N^2) density/Fock/
    // integrals), so peak memory is workers x O(N^2). GFN2_HESSIAN_FD_WORKERS caps the worker
    // count to trade parallel speed for a lower memory ceiling on large systems (default: all
    // cores, capped at 32 and at ndim).
    let workers = if ndim < 2 {
        1
    } else {
        let auto = thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .min(32)
            .min(ndim);
        std::env::var("GFN2_HESSIAN_FD_WORKERS")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .filter(|&w| w >= 1)
            .map(|w| w.min(ndim))
            .unwrap_or(auto)
    };
    if workers <= 1 {
        for col in 0..ndim {
            let column = col_job(col)?;
            for row in 0..ndim {
                hessian[(row, col)] = column[row];
            }
        }
    } else {
        let chunk = (ndim + workers - 1) / workers;
        let job_ref = &col_job;
        // rayon's persistent pool (see `defaults::map_index_chunks`).
        let partials: Vec<Result<Vec<(usize, Vec<f64>)>>> =
            crate::defaults::map_index_chunks(ndim, chunk, |start, end| {
                crate::native_gradient::set_pulay_force_serial(true);
                crate::dispersion::set_d4_force_serial(true);
                let mut local = Vec::with_capacity(end - start);
                for col in start..end {
                    local.push((col, job_ref(col)?));
                }
                Ok(local)
            });
        for part in partials {
            for (col, column) in part? {
                for row in 0..ndim {
                    hessian[(row, col)] = column[row];
                }
            }
        }
    }
    symmetrize_matrix(&mut hessian);
    Ok(hessian)
}

/// Central FD of the *classical* (non-electronic-structure) gradient — nuclear repulsion and
/// D4 dispersion at fixed charges, no SCF. Subtracted from the full FD Hessian so that the
/// classical block can be replaced by its exact analytic value (`classical_hessian`) while the
/// SCC/electronic block stays numerical. Cheap: no SCF, just classical force evaluations.
fn finite_difference_classical_hessian(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    charges: &[f64],
    include_repulsion: bool,
    include_d4: bool,
    step: f64,
) -> Result<Matrix> {
    let mut d4 = default_d4_options_from_system(system);
    d4.enabled = include_d4;
    let grad_options = crate::gradients::GradientOptions {
        include_repulsion,
        include_scc: false,
        include_d4,
        d4,
        compute_stress: false,
    };
    let gvec = |sys: &PeriodicSystem| -> Result<Vec<f64>> {
        let res = crate::gradients::classical_gradients_stress(
            sys,
            model,
            Some(charges),
            grad_options,
        )?;
        let mut out = Vec::with_capacity(3 * res.gradient.len());
        for g in &res.gradient {
            out.push(g.x);
            out.push(g.y);
            out.push(g.z);
        }
        Ok(out)
    };
    let ndim = 3 * system.atoms.len();
    let mut hessian = Matrix::zeros(ndim, ndim);
    for col in 0..ndim {
        let atom = col / 3;
        let axis = col % 3;
        let mut plus = system.clone();
        displace_atom(&mut plus, atom, axis, step);
        let gp = gvec(&plus)?;
        let mut minus = system.clone();
        displace_atom(&mut minus, atom, axis, -step);
        let gm = gvec(&minus)?;
        for row in 0..ndim {
            hessian[(row, col)] = (gp[row] - gm[row]) / (2.0 * step);
        }
    }
    symmetrize_matrix(&mut hessian);
    Ok(hessian)
}

fn displace_atom(system: &mut PeriodicSystem, atom: usize, axis: usize, delta: f64) {
    match axis {
        0 => system.atoms[atom].position.x += delta,
        1 => system.atoms[atom].position.y += delta,
        _ => system.atoms[atom].position.z += delta,
    }
}

fn free_energy_gradient_vector(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    grad_options: &NativeAnalyticGradientOptions,
) -> Result<Vec<f64>> {
    let result = native_analytic_gradient(system, model, grad_options.clone())?;
    let mut out = Vec::with_capacity(3 * result.gradient.len());
    for g in &result.gradient {
        out.push(g.x);
        out.push(g.y);
        out.push(g.z);
    }
    Ok(out)
}

fn add_gradient(dst: &mut [Vec3], src: &[Vec3]) -> Result<()> {
    if dst.len() != src.len() {
        return Err(Gfn2Error::InvalidInput(
            "gradient dimension mismatch in Hessian response".to_string(),
        ));
    }
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d += s;
    }
    Ok(())
}

fn set_hessian_column_from_gradient(out: &mut Matrix, col: usize, gradient: &[Vec3]) -> Result<()> {
    if out.rows() != 3 * gradient.len() || out.cols() <= col {
        return Err(Gfn2Error::InvalidInput(
            "CPHF response gradient/Hessian dimension mismatch".to_string(),
        ));
    }
    for (atom, g) in gradient.iter().enumerate() {
        out[(3 * atom, col)] = g.x;
        out[(3 * atom + 1, col)] = g.y;
        out[(3 * atom + 2, col)] = g.z;
    }
    Ok(())
}

fn screened_coulomb_derivatives(r: f64, alpha: f64) -> (f64, f64, f64) {
    if r <= DIST_EPS {
        return (0.0, 0.0, 0.0);
    }
    let ar = alpha * r;
    let erfcv = crate::math::erfc(ar);
    let expv = (-(ar * ar)).exp();
    let c = 2.0 * alpha / PI.sqrt();
    let value = erfcv / r;
    let d1 = -erfcv / (r * r) - c * expv / r;
    let d2 = 2.0 * erfcv / r.powi(3) + 2.0 * c * expv / (r * r) + 2.0 * c * alpha * alpha * expv;
    (value, d1, d2)
}

fn fill_hessian_phases(system: &PeriodicSystem, g: Vec3, phases: &mut Vec<(f64, f64)>) {
    if phases.len() != system.atoms.len() {
        phases.resize(system.atoms.len(), (0.0, 0.0));
    }
    for (slot, atom) in phases.iter_mut().zip(system.atoms.iter()) {
        let phase = g.dot(atom.position);
        let (s, c) = phase.sin_cos();
        *slot = (c, s);
    }
}

fn add_central_pair_block(
    hessian: &mut Matrix,
    i: usize,
    j: usize,
    dr: Vec3,
    r: f64,
    d1: f64,
    d2: f64,
) {
    if r <= DIST_EPS {
        return;
    }
    let e = [dr.x / r, dr.y / r, dr.z / r];
    let tangential = d1 / r;
    for a in 0..3 {
        for b in 0..3 {
            let delta = if a == b { 1.0 } else { 0.0 };
            let block = d2 * e[a] * e[b] + tangential * (delta - e[a] * e[b]);
            let ia = 3 * i + a;
            let ib = 3 * i + b;
            let ja = 3 * j + a;
            let jb = 3 * j + b;
            hessian[(ia, ib)] += block;
            hessian[(ja, jb)] += block;
            hessian[(ia, jb)] -= block;
            hessian[(ja, ib)] -= block;
        }
    }
}

fn add_matrix(dst: &mut Matrix, src: &Matrix) -> Result<()> {
    if dst.rows() != src.rows() || dst.cols() != src.cols() {
        return Err(Gfn2Error::InvalidInput(
            "Hessian matrix dimension mismatch".to_string(),
        ));
    }
    for (d, s) in dst.as_mut_slice().iter_mut().zip(src.as_slice().iter()) {
        *d += *s;
    }
    Ok(())
}

fn subtract_matrix(dst: &mut Matrix, src: &Matrix) -> Result<()> {
    if dst.rows() != src.rows() || dst.cols() != src.cols() {
        return Err(Gfn2Error::InvalidInput(
            "Hessian matrix dimension mismatch".to_string(),
        ));
    }
    for (d, s) in dst.as_mut_slice().iter_mut().zip(src.as_slice().iter()) {
        *d -= *s;
    }
    Ok(())
}

fn symmetrize_matrix(matrix: &mut Matrix) {
    let n = matrix.rows().min(matrix.cols());
    for i in 0..n {
        for j in 0..i {
            let avg = 0.5 * (matrix[(i, j)] + matrix[(j, i)]);
            matrix[(i, j)] = avg;
            matrix[(j, i)] = avg;
        }
    }
}

#[cfg(test)]
mod tests;
