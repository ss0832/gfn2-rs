// SPDX-License-Identifier: GPL-3.0-or-later
//! PyO3 bindings for the native Rust GFN2-xTB/PBC implementation.
//!
//! The binding intentionally keeps the Python-facing input/output format simple:
//! atomic numbers plus nested Python lists for positions/cells.  The ASE layer in
//! `python/gfn2_rs/ase.py` converts NumPy arrays and ASE units around this
//! thin native interface.

use crate::cphf::CphfOptions;
use crate::electronic::{run_electronic_core, ElectronicOptions, ElectronicResult};
use crate::error::Gfn2Error;
use crate::hessian::{compute_hessian, HessianOptions, HessianResult};
use crate::lattice::Lattice;
use crate::linalg::Matrix;
use crate::math::{Mat3, Vec3};
use crate::model::{
    ChargedCellTreatment, Cutoffs, ElectrostaticBoundary, EwaldOptions, Gfn2PbcModel,
    PeriodicElectrostatics,
};
use crate::molden::write_molden;
use crate::multipole::AtomicMultipole;
use crate::native_gradient::{native_analytic_gradient, NativeAnalyticGradientOptions};
use crate::nn::calculator::{load_nn_calculator, NnFallbackPolicy};
use crate::params::{Gfn2Parameters, ParameterTarget};
use crate::range_separation::{
    ExchangeDensity, OneCenterDMode, OneCenterDOptions, RangeSeparationOptions,
};
use crate::spin::{SpinPolarizationOptions, SpinPolarizationParameters};
use crate::system::{Atom, PeriodicSystem, ANGSTROM_TO_BOHR};
use crate::tda::{
    solve_kpoint_td_gfn2_from_electronic, solve_spin_conserving_open_shell_tda_from_electronic,
    solve_tda_from_electronic, td_gfn2_excited_state_gradient_from_ground,
    TdGfn2ExcitedStateGradientResult, TdGfn2GradientOptions, TdaOptions, TdaResult,
    TdaSpinAdaptation, TdaState,
};
use crate::third_derivatives::{
    compute_third_derivatives, reject_periodic_third_derivatives,
    ClassicalThirdDerivativeOptions, ElectronicThirdDerivativeOptions, ThirdDerivativeForm,
    ThirdDerivativeOptions, ThirdDerivativeRequest, ThirdDerivativeResult,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::str::FromStr;

use crate::system::HARTREE_TO_EV;
const BOHR_TO_ANGSTROM: f64 = 1.0 / ANGSTROM_TO_BOHR;
const FORCE_HARTREE_PER_BOHR_TO_EV_PER_ANGSTROM: f64 = HARTREE_TO_EV / BOHR_TO_ANGSTROM;
const STRESS_HARTREE_PER_BOHR3_TO_EV_PER_ANGSTROM3: f64 =
    HARTREE_TO_EV / (BOHR_TO_ANGSTROM * BOHR_TO_ANGSTROM * BOHR_TO_ANGSTROM);
const HESSIAN_HARTREE_PER_BOHR2_TO_EV_PER_ANGSTROM2: f64 =
    HARTREE_TO_EV / (BOHR_TO_ANGSTROM * BOHR_TO_ANGSTROM);
/// **EXPERIMENTAL** third-derivative unit conversion. `ThirdDerivativeResult`
/// reports Hartree/bohr^3 throughout; scaling is left to the caller because the
/// dense form is large enough that an eagerly converted second copy is not free.
const THIRD_DERIVATIVE_HARTREE_PER_BOHR3_TO_EV_PER_ANGSTROM3: f64 =
    HARTREE_TO_EV / (BOHR_TO_ANGSTROM * BOHR_TO_ANGSTROM * BOHR_TO_ANGSTROM);

#[pyclass(name = "Gfn2NativeCalculator")]
#[derive(Clone)]
pub struct PyGfn2NativeCalculator {
    model: Gfn2PbcModel,
    electronic: ElectronicOptions,
    reuse_scf_guess: bool,
    gradient_scf_tol: f64,
    gradient_polish: usize,
    last_atomic_charges: Option<Vec<f64>>,
    last_shell_charges: Option<Vec<f64>>,
    last_multipoles: Option<Vec<AtomicMultipole>>,
    last_spin_shell_magnetizations: Option<Vec<f64>>,
}

#[pymethods]
impl PyGfn2NativeCalculator {
    #[new]
    #[pyo3(signature = (
        param_path = None,
        charge = 0.0,
        uhf = None,
        multiplicity = None,
        spin_polarized = false,
        spin_param_path = None,
        // `#[pyo3(signature = ...)]` only accepts literals, so these two mirror
        // `crate::defaults::DEFAULT_MAX_SCF` / `DEFAULT_SCF_TOLERANCE` by hand.
        // `defaults::tests::front_end_defaults_match_the_python_signature_literals`
        // is the tripwire that keeps them in sync.
        max_scf = 250,
        scf_tol = 1.0e-7,
        mix = 0.35,
        scf_adaptive_mixing = true,
        scf_min_mixing = 0.05,
        scf_max_mixing = 0.50,
        scf_diis = true,
        scf_diis_start = 2,
        scf_diis_size = 12,
        scf_diis_period = 1,
        scf_diis_restart_factor = 6.0,
        scf_accelerator = "adiis-cdiis",
        scf_broyden = false,
        scf_broyden_size = 8,
        level_shift = 0.0,
        level_shift_decay = 0.5,
        cutoff = None,
        repulsion_cutoff = None,
        scc_cutoff = None,
        cn_cutoff = None,
        cn_smoothing = 0.0,
        integral_cutoff = None,
        d4_cutoff = None,
        d4_atm_cutoff = None,
        d4_cn_cutoff = None,
        d4_smoothing = -1.0,
        d4_atm_smoothing = -1.0,
        aes_cutoff = None,
        ewald_real_cutoff = None,
        ewald_accuracy = None,
        ewald_alpha = None,
        ewald_recip_cutoff = None,
        charged_pbc = "reject",
        ewald_boundary = "conducting",
        integral_screening = 1.0e-14,
        electronic_temperature = 300.0,
        kgrid = None,
        kshift = false,
        kpoint_trs = false,
        ln_xtb = false,
        ln_xtb_param = None,
        nprim = 0,
        eigen_tol = 1.0e-12,
        final_polish = 8,
        gradient_scf_tol = 1.0e-8,
        gradient_polish = 2,
        d4_atm_workers = 0,
        reuse_scf_guess = true,
        enable_cn_hamiltonian = true,
        enable_d4 = true,
        enable_d4_atm = true,
        enable_aes = true,
        d4_eeqbc = false,
        experimental_lc = false,
        lc_omega = 0.3,
        lc_exx_sr = 0.0,
        lc_exx_lr = 1.0,
        lc_exchange_full = false,
        lc_one_center_d = "off",
        lc_diagnostics = false,
        fourth_order_coefficient = 0.0,
        experimental_corrections = false,
        // EXPERIMENTAL divide-and-conquer SCC. The two numeric literals mirror
        // `ElectronicOptions::default().dc_buffer_radius` and
        // `DcPartitionScheme::default()`'s target core size by hand, because
        // `#[pyo3(signature = ...)]` only accepts literals;
        // `defaults::tests::dc_front_end_defaults_match_the_python_signature_literals`
        // is the tripwire that keeps them in sync.
        dc = false,
        dc_buffer_radius = 12.0,
        dc_core_atoms = 64,
        dc_fragments = None
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        param_path: Option<String>,
        charge: f64,
        uhf: Option<usize>,
        multiplicity: Option<usize>,
        spin_polarized: bool,
        spin_param_path: Option<String>,
        max_scf: usize,
        scf_tol: f64,
        mix: f64,
        scf_adaptive_mixing: bool,
        scf_min_mixing: f64,
        scf_max_mixing: f64,
        scf_diis: bool,
        scf_diis_start: usize,
        scf_diis_size: usize,
        scf_diis_period: usize,
        scf_diis_restart_factor: f64,
        scf_accelerator: &str,
        scf_broyden: bool,
        scf_broyden_size: usize,
        level_shift: f64,
        level_shift_decay: f64,
        cutoff: Option<f64>,
        repulsion_cutoff: Option<f64>,
        scc_cutoff: Option<f64>,
        cn_cutoff: Option<f64>,
        cn_smoothing: f64,
        integral_cutoff: Option<f64>,
        d4_cutoff: Option<f64>,
        d4_atm_cutoff: Option<f64>,
        d4_cn_cutoff: Option<f64>,
        d4_smoothing: f64,
        d4_atm_smoothing: f64,
        aes_cutoff: Option<f64>,
        ewald_real_cutoff: Option<f64>,
        ewald_accuracy: Option<f64>,
        ewald_alpha: Option<f64>,
        ewald_recip_cutoff: Option<f64>,
        charged_pbc: &str,
        ewald_boundary: &str,
        integral_screening: f64,
        electronic_temperature: f64,
        kgrid: Option<Vec<usize>>,
        kshift: bool,
        kpoint_trs: bool,
        ln_xtb: bool,
        ln_xtb_param: Option<String>,
        nprim: usize,
        eigen_tol: f64,
        final_polish: usize,
        gradient_scf_tol: f64,
        gradient_polish: usize,
        d4_atm_workers: usize,
        reuse_scf_guess: bool,
        enable_cn_hamiltonian: bool,
        enable_d4: bool,
        enable_d4_atm: bool,
        enable_aes: bool,
        d4_eeqbc: bool,
        experimental_lc: bool,
        lc_omega: f64,
        lc_exx_sr: f64,
        lc_exx_lr: f64,
        lc_exchange_full: bool,
        lc_one_center_d: &str,
        lc_diagnostics: bool,
        fourth_order_coefficient: f64,
        experimental_corrections: bool,
        dc: bool,
        dc_buffer_radius: f64,
        dc_core_atoms: usize,
        dc_fragments: Option<Vec<Vec<usize>>>,
    ) -> PyResult<Self> {
        // `param_path` is optional: an empty/missing value falls back to
        // `GFN2_XTB_PARAM` and then to the bundled param_gfn2-xtb.txt.
        let param_arg = param_path
            .as_deref()
            .map(str::trim)
            .filter(|path| !path.is_empty());
        let mut params = Gfn2Parameters::load(param_arg).map_err(to_py_err)?;
        if ln_xtb {
            // Experimental Ln-xTB lanthanide overlay (Zhang, JCC 2026,
            // DOI 10.1002/jcc.70321); 4f f-in-core. The reference protocol
            // sets uhf to the Ln(III) 4f unpaired count (parity-floored):
            // La/Ce/Yb/Lu 0, Pr/Nd/Er/Tm 2, Pm/Sm/Dy/Ho 4, Eu/Gd/Tb 6.
            // The parameters are NOT bundled - `ln_xtb_param=` or the
            // GFN2_LNXTB_PARAM environment variable must supply them.
            let overlay_arg = ln_xtb_param
                .as_deref()
                .map(str::trim)
                .filter(|path| !path.is_empty());
            params
                .apply_lnxtb_overlay(overlay_arg)
                .map_err(to_py_err)?;
        }
        let mut model = Gfn2PbcModel::new(params);
        let mut cutoffs = cutoff.map(Cutoffs::uniform).unwrap_or_default();
        if let Some(v) = repulsion_cutoff {
            cutoffs.repulsion = v;
        }
        if let Some(v) = scc_cutoff {
            cutoffs.scc_short_range = v;
        }
        if let Some(v) = cn_cutoff {
            cutoffs.coordination = v;
        }
        if let Some(v) = integral_cutoff {
            cutoffs.integral = v;
        }
        if let Some(v) = d4_cutoff {
            cutoffs.d4 = v;
        }
        if let Some(v) = aes_cutoff {
            cutoffs.aes = v;
        }
        model.cutoffs = cutoffs;
        model.pbc_electrostatics = PeriodicElectrostatics {
            boundary: parse_ewald_boundary(ewald_boundary)?,
            charged_cell: parse_charged_pbc(charged_pbc)?,
        };
        let mut ewald = ewald_real_cutoff
            .map(EwaldOptions::from_real_cutoff)
            .unwrap_or_else(|| EwaldOptions::from_real_cutoff(cutoffs.scc_short_range));
        if let Some(accuracy) = ewald_accuracy {
            ewald = EwaldOptions::from_accuracy(ewald.real_cutoff, accuracy);
        }
        if let Some(alpha) = ewald_alpha {
            ewald = ewald.with_alpha(alpha);
        }
        if let Some(recip) = ewald_recip_cutoff {
            ewald = ewald.with_reciprocal_cutoff(recip);
        }
        model.ewald = ewald;

        let mut electronic = ElectronicOptions::default();
        electronic.charge = charge;
        electronic.unpaired_electrons = resolve_py_unpaired(uhf, multiplicity)?;
        electronic.multiplicity = multiplicity;
        electronic.spin_polarization =
            build_spin_polarization(spin_polarized, spin_param_path.as_deref())?;
        electronic.range_separation = if experimental_lc {
            Some(RangeSeparationOptions {
                enabled: true,
                omega: lc_omega,
                exx_short_range: lc_exx_sr,
                exx_long_range: lc_exx_lr,
                exchange_density: if lc_exchange_full {
                    ExchangeDensity::Full
                } else {
                    ExchangeDensity::Fluctuation
                },
                diagnostics: lc_diagnostics,
            })
        } else {
            None
        };
        let lc_oc_mode = match lc_one_center_d {
            "off" => OneCenterDMode::Off,
            "orbital-only" => OneCenterDMode::OrbitalOnlyJK,
            "d-only" => OneCenterDMode::DOnlyJk,
            other => {
                return Err(to_py_err(Gfn2Error::InvalidInput(format!(
                    "lc_one_center_d must be off|orbital-only|d-only, got {other}"
                ))))
            }
        };
        electronic.one_center_d = OneCenterDOptions {
            enabled: lc_oc_mode != OneCenterDMode::Off,
            mode: lc_oc_mode,
            diagnostics: lc_diagnostics,
        };
        electronic.max_scf = max_scf;
        electronic.charge_tolerance = scf_tol;
        electronic.final_polish_iterations = final_polish.max(1);
        electronic.mixing = mix;
        electronic.scf_adaptive_mixing = scf_adaptive_mixing;
        electronic.scf_min_mixing = scf_min_mixing;
        electronic.scf_max_mixing = scf_max_mixing;
        electronic.scf_diis = scf_diis;
        electronic.scf_diis_start = scf_diis_start;
        electronic.scf_diis_size = scf_diis_size.max(1);
        electronic.scf_diis_period = scf_diis_period.max(1);
        electronic.scf_diis_restart_factor = scf_diis_restart_factor;
        electronic.scf_accelerator =
            crate::scc_accel::SccAccelerator::parse(scf_accelerator).map_err(to_py_err)?;
        electronic.scf_broyden = scf_broyden;
        electronic.scf_broyden_size = scf_broyden_size.max(1);
        electronic.level_shift = level_shift.max(0.0);
        electronic.level_shift_decay = level_shift_decay;
        electronic.nprim = nprim;
        electronic.eigen_tolerance = eigen_tol;
        electronic.integral_cutoff = cutoffs.integral;
        electronic.integral_screening = integral_screening;
        electronic.coordination_cutoff = cutoffs.coordination;
        electronic.coordination_smoothing = cn_smoothing.max(0.0);
        electronic.electronic_temperature = electronic_temperature;
        electronic.fourth_order_coefficient = fourth_order_coefficient;
        electronic.kpoint_grid = normalize_kgrid(kgrid)?;
        electronic.kpoint_shifted = kshift;
        electronic.kpoint_time_reversal = kpoint_trs;
        electronic.enable_cn_hamiltonian = enable_cn_hamiltonian;
        electronic.enable_d4 = enable_d4;
        electronic.d4_charge_source = if d4_eeqbc {
            crate::dispersion::D4ChargeSource::EeqBc
        } else {
            crate::dispersion::D4ChargeSource::Scf
        };
        // The experimental-corrections preset overrides the individual LC / OFX / q4 /
        // D4-EEQ-BC keywords above with the calibrated stack, via the shared Rust API
        // (so the Python and Rust front ends apply an identical preset). User diagnostics
        // toggles are preserved.
        if experimental_corrections {
            electronic.apply_experimental_corrections();
            if let Some(rs) = electronic.range_separation.as_mut() {
                rs.diagnostics = lc_diagnostics;
            }
            electronic.one_center_d.diagnostics = lc_diagnostics;
        }
        electronic.enable_d4_atm = enable_d4_atm;
        electronic.enable_aes_scf = enable_aes;
        electronic.allow_native_d4_reference = true;
        electronic.d4_cutoff = cutoffs.d4;
        electronic.d4_atm_cutoff = d4_atm_cutoff.unwrap_or(0.0);
        electronic.d4_cn_cutoff = d4_cn_cutoff.unwrap_or(cutoffs.coordination);
        electronic.d4_smoothing = d4_smoothing;
        electronic.d4_atm_smoothing = d4_atm_smoothing;
        electronic.d4_atm_workers = d4_atm_workers;
        electronic.aes_cutoff = cutoffs.aes;
        // EXPERIMENTAL divide-and-conquer SCC. `dc_fragments` (1-based atom
        // indices, one list per core) selects the explicit-fragment scheme and
        // makes `dc_core_atoms` inapplicable, so passing both is rejected rather
        // than silently resolved.
        electronic.dc_enabled = dc;
        electronic.dc_buffer_radius = dc_buffer_radius;
        electronic.dc_scheme = match dc_fragments {
            Some(fragments) => {
                if dc_core_atoms != crate::dc::DEFAULT_DC_TARGET_CORE_ATOMS {
                    return Err(to_py_err(Gfn2Error::InvalidInput(
                        "dc_fragments and dc_core_atoms select different divide-and-conquer \
                         partitions; pass only one"
                            .to_string(),
                    )));
                }
                let mut cores = Vec::with_capacity(fragments.len());
                for fragment in fragments {
                    let mut core = Vec::with_capacity(fragment.len());
                    for atom in fragment {
                        if atom == 0 {
                            return Err(to_py_err(Gfn2Error::InvalidInput(
                                "dc_fragments atom indices are 1-based, got 0".to_string(),
                            )));
                        }
                        core.push(atom - 1);
                    }
                    cores.push(core);
                }
                crate::dc::DcPartitionScheme::Fragments(cores)
            }
            None => crate::dc::DcPartitionScheme::SpatialBoxes {
                target_atoms_per_core: dc_core_atoms,
            },
        };

        let gradient_scf_tol = if gradient_scf_tol.is_finite() && gradient_scf_tol > 0.0 {
            gradient_scf_tol
        } else {
            1.0e-8
        };
        Ok(Self {
            model,
            electronic,
            reuse_scf_guess,
            gradient_scf_tol,
            gradient_polish: gradient_polish.max(1),
            last_atomic_charges: None,
            last_shell_charges: None,
            last_multipoles: None,
            last_spin_shell_magnetizations: None,
        })
    }

    #[pyo3(signature = (
        numbers,
        positions,
        cell = None,
        pbc = None,
        unit = "angstrom",
        compute_gradient = true,
        compute_stress = true,
        wrap = false
    ))]
    fn calculate(
        &mut self,
        numbers: Vec<u8>,
        positions: Vec<Vec<f64>>,
        cell: Option<Vec<Vec<f64>>>,
        pbc: Option<Vec<bool>>,
        unit: &str,
        compute_gradient: bool,
        compute_stress: bool,
        wrap: bool,
    ) -> PyResult<PyCalculationResult> {
        let mut system = build_system(numbers, positions, cell, pbc, unit)?;
        if wrap {
            system.wrap_positions();
        }
        let periodic = system
            .lattice
            .as_ref()
            .map(|l| l.periodic)
            .unwrap_or([false; 3]);

        if compute_gradient {
            let mut options = NativeAnalyticGradientOptions::default();
            options.electronic = self.electronic_options_for_call();
            options.electronic.final_polish_iterations = self.gradient_polish;
            options.scf_tolerance_cap = self.gradient_scf_tol;
            options.compute_stress = compute_stress;
            let result =
                native_analytic_gradient(&system, &self.model, options).map_err(to_py_err)?;
            self.store_scf_state(&result.electronic_result);
            Ok(PyCalculationResult::from_gradient_result(result, periodic))
        } else {
            let result =
                run_electronic_core(&system, &self.model, self.electronic_options_for_call())
                    .map_err(to_py_err)?;
            self.store_scf_state(&result);
            Ok(PyCalculationResult::from_electronic_result(
                result, periodic,
            ))
        }
    }

    #[pyo3(signature = (
        numbers,
        positions,
        cell = None,
        pbc = None,
        unit = "angstrom",
        n_states = 5,
        spin_adaptation = "spin-conserving",
        wrap = false,
        davidson_tol = 1.0e-5,
        max_davidson_iter = 100,
        guess_multiplier = 4
    ))]
    #[allow(clippy::too_many_arguments)]
    fn calculate_tda(
        &mut self,
        numbers: Vec<u8>,
        positions: Vec<Vec<f64>>,
        cell: Option<Vec<Vec<f64>>>,
        pbc: Option<Vec<bool>>,
        unit: &str,
        n_states: usize,
        spin_adaptation: &str,
        wrap: bool,
        davidson_tol: f64,
        max_davidson_iter: usize,
        guess_multiplier: usize,
    ) -> PyResult<PyTdaResult> {
        if n_states == 0 {
            return Err(PyValueError::new_err("n_states must be positive"));
        }
        let spin_adaptation = parse_tda_spin_adaptation(spin_adaptation)?;
        let tda_options = build_tda_options(
            n_states,
            spin_adaptation,
            davidson_tol,
            max_davidson_iter,
            guess_multiplier,
        )?;
        let mut system = build_system(numbers, positions, cell, pbc, unit)?;
        if wrap {
            system.wrap_positions();
        }
        let options = self.electronic_options_for_call();
        let electronic =
            run_electronic_core(&system, &self.model, options.clone()).map_err(to_py_err)?;
        self.store_scf_state(&electronic);
        let kpoint_tda = matches!(options.kpoint_grid, Some(mesh) if mesh != [1, 1, 1]);
        let (result, reference) = if kpoint_tda {
            let result = solve_kpoint_td_gfn2_from_electronic(
                &system,
                &self.model,
                &electronic,
                &options,
                tda_options,
            )
            .map_err(to_py_err)?;
            (
                result,
                td_reference_label(&electronic, true, spin_adaptation),
            )
        } else if electronic.unpaired_electrons == 0 {
            (
                solve_tda_from_electronic(&system, &self.model, &electronic, tda_options)
                    .map_err(to_py_err)?,
                td_reference_label(&electronic, false, spin_adaptation),
            )
        } else {
            (
                solve_spin_conserving_open_shell_tda_from_electronic(
                    &system,
                    &self.model,
                    &electronic,
                    &options.spin_polarization,
                    tda_options,
                )
                .map_err(to_py_err)?,
                td_reference_label(&electronic, false, spin_adaptation),
            )
        };
        Ok(PyTdaResult::from_tda_result(result, reference))
    }

    #[pyo3(signature = (
        numbers,
        positions,
        cell = None,
        pbc = None,
        unit = "angstrom",
        state = 1,
        n_states = None,
        spin_adaptation = "spin-conserving",
        compute_stress = true,
        wrap = false,
        davidson_tol = 1.0e-5,
        max_davidson_iter = 100,
        guess_multiplier = 4,
        cphf_tol = None,
        cphf_max_iter = 200
    ))]
    #[allow(clippy::too_many_arguments)]
    fn calculate_td_gradient(
        &mut self,
        numbers: Vec<u8>,
        positions: Vec<Vec<f64>>,
        cell: Option<Vec<Vec<f64>>>,
        pbc: Option<Vec<bool>>,
        unit: &str,
        state: usize,
        n_states: Option<usize>,
        spin_adaptation: &str,
        compute_stress: bool,
        wrap: bool,
        davidson_tol: f64,
        max_davidson_iter: usize,
        guess_multiplier: usize,
        cphf_tol: Option<f64>,
        cphf_max_iter: usize,
    ) -> PyResult<PyTdGradientResult> {
        if state == 0 {
            return Err(PyValueError::new_err(
                "state is 1-based and must be positive",
            ));
        }
        let spin_adaptation = parse_tda_spin_adaptation(spin_adaptation)?;
        let n_states = n_states.unwrap_or(state).max(state);
        let tda_options = build_tda_options(
            n_states,
            spin_adaptation,
            davidson_tol,
            max_davidson_iter,
            guess_multiplier,
        )?;
        // Without an explicit `cphf_tol` the historical coupling to the gradient
        // SCF tolerance is kept.
        let cphf_options = build_cphf_options(
            cphf_tol,
            cphf_max_iter,
            self.gradient_scf_tol.max(1.0e-10),
        )?;
        let mut system = build_system(numbers, positions, cell, pbc, unit)?;
        if wrap {
            system.wrap_positions();
        }
        let mut gradient_options = NativeAnalyticGradientOptions::default();
        gradient_options.electronic = self.electronic_options_for_call();
        gradient_options.electronic.final_polish_iterations = self.gradient_polish;
        gradient_options.scf_tolerance_cap = self.gradient_scf_tol;
        gradient_options.compute_stress = compute_stress;
        let ground = native_analytic_gradient(&system, &self.model, gradient_options.clone())
            .map_err(to_py_err)?;
        self.store_scf_state(&ground.electronic_result);
        let result = td_gfn2_excited_state_gradient_from_ground(
            &system,
            &self.model,
            ground,
            TdGfn2GradientOptions {
                gradient: gradient_options.clone(),
                tda: tda_options,
                cphf: cphf_options,
                state_index: state - 1,
            },
        )
        .map_err(to_py_err)?;
        let kpoint_tda =
            matches!(gradient_options.electronic.kpoint_grid, Some(mesh) if mesh != [1, 1, 1]);
        let reference = td_reference_label(
            &result.ground_state.electronic_result,
            kpoint_tda,
            spin_adaptation,
        );
        Ok(PyTdGradientResult::from_td_gradient_result(
            result, reference,
        ))
    }

    #[pyo3(signature = (
        numbers,
        positions,
        cell = None,
        pbc = None,
        unit = "angstrom",
        relaxed = true,
        include_fixed_charge = true,
        include_d4 = true,
        include_aes = true,
        include_direct_pulay = true,
        wrap = false,
        hessian_fd_step = 1.0e-4,
        cphf_tol = None,
        cphf_max_iter = 200,
        hessian_mode = None
    ))]
    #[allow(clippy::too_many_arguments)]
    fn calculate_hessian(
        &mut self,
        numbers: Vec<u8>,
        positions: Vec<Vec<f64>>,
        cell: Option<Vec<Vec<f64>>>,
        pbc: Option<Vec<bool>>,
        unit: &str,
        relaxed: bool,
        include_fixed_charge: bool,
        include_d4: bool,
        include_aes: bool,
        include_direct_pulay: bool,
        wrap: bool,
        hessian_fd_step: f64,
        cphf_tol: Option<f64>,
        cphf_max_iter: usize,
        hessian_mode: Option<&str>,
    ) -> PyResult<PyHessianResult> {
        let hessian_fd_step = positive_finite_py(hessian_fd_step, "hessian_fd_step")?;
        let hessian_mode = parse_hessian_mode(hessian_mode)?;
        let cphf_options =
            build_cphf_options(cphf_tol, cphf_max_iter, crate::hessian::HESSIAN_CPHF_DEFAULTS.tol)?;
        let mut system = build_system(numbers, positions, cell, pbc, unit)?;
        if wrap {
            system.wrap_positions();
        }
        // Mirror the CLI (`run_hessian_cli`): a Hessian needs a tight reference
        // density, so the per-call SCF is tightened beyond the calculator setting.
        let mut electronic_options = self.electronic_options_for_call();
        electronic_options.charge_tolerance = electronic_options.charge_tolerance.min(1.0e-10);
        electronic_options.final_polish_iterations =
            electronic_options.final_polish_iterations.max(40);
        let electronic = run_electronic_core(&system, &self.model, electronic_options.clone())
            .map_err(to_py_err)?;
        self.store_scf_state(&electronic);
        let result = compute_hessian(
            &system,
            &self.model,
            &electronic,
            HessianOptions {
                include_fixed_charge,
                include_d4,
                include_aes_frozen: include_aes,
                include_cphf_response: relaxed,
                include_direct_pulay,
                mode: hessian_mode,
                finite_difference_step: hessian_fd_step,
                electronic_options: Some(electronic_options),
                cphf: cphf_options,
            },
        )
        .map_err(to_py_err)?;
        Ok(PyHessianResult::from_hessian_result(result))
    }

    /// **EXPERIMENTAL** analytic third energy derivatives
    /// `E^xyz = d^3 E / dR_a dR_b dR_c`, in Hartree/bohr^3.
    ///
    /// **Molecular only, by design** — periodic (lattice-image / Ewald) third
    /// derivatives are permanently out of scope, and a `cell`/`pbc` that gives
    /// the system a lattice raises `ValueError`. The electronic block is
    /// closed-shell and integer-occupation only; both guards raise the same
    /// explicit `ValueError` whatever `form` is.
    ///
    /// `form` picks how the tensor comes back. All three accumulate into the
    /// same sink, so they agree to round-off where they overlap:
    ///
    /// * `"dense"` — the whole tensor. `result.tensor_packed` is the
    ///   symmetric-packed store and `result.dense_tensor()` materializes the
    ///   plain `3N x 3N x 3N` nested list. Capped at `3N <= 150`; the error
    ///   states the byte cost.
    /// * `"block"` — one symmetric `3N x 3N` matrix `M[a][b] = E_abc` per
    ///   coordinate in `coordinates` (default: every coordinate), i.e. the
    ///   derivative of the Hessian with respect to one Cartesian coordinate.
    ///   Never materializes `3N^3`; no size cap.
    /// * `"vec"` — one symmetric `3N x 3N` matrix
    ///   `M[a][b] = sum_c E_abc v[c]` per vector in `vectors` (required).
    ///   The primary large-system API; never materializes `3N^3`, no cap.
    ///
    /// The term flags mirror `third_derivatives::ThirdDerivativeOptions`.
    /// Combinations that would produce a silently incomplete tensor (a relaxed
    /// tensor on an AES-enabled reference without `include_aes`, the D4 charge
    /// response without `include_response`, ...) raise `ValueError` rather than
    /// returning quietly. Nothing in the assembly is staged: SCC, the D4 charge
    /// response (two-body pair AND three-body ATM) and AES (frozen and
    /// response) are all assembled, so `include_d4_response` no longer requires
    /// an ATM-free reference SCF.
    #[pyo3(signature = (
        numbers,
        positions,
        cell = None,
        pbc = None,
        unit = "angstrom",
        wrap = false,
        form = "dense",
        coordinates = None,
        vectors = None,
        include_classical = true,
        include_repulsion = true,
        include_d4 = false,
        include_electronic = true,
        include_fixed_density = true,
        include_scc_gamma = true,
        include_response = false,
        include_d4_response = false,
        include_aes = false
    ))]
    #[allow(clippy::too_many_arguments)]
    fn third_derivatives(
        &mut self,
        numbers: Vec<u8>,
        positions: Vec<Vec<f64>>,
        cell: Option<Vec<Vec<f64>>>,
        pbc: Option<Vec<bool>>,
        unit: &str,
        wrap: bool,
        form: &str,
        coordinates: Option<Vec<usize>>,
        vectors: Option<Vec<Vec<f64>>>,
        include_classical: bool,
        include_repulsion: bool,
        include_d4: bool,
        include_electronic: bool,
        include_fixed_density: bool,
        include_scc_gamma: bool,
        include_response: bool,
        include_d4_response: bool,
        include_aes: bool,
    ) -> PyResult<PyThirdDerivativeResult> {
        let mut system = build_system(numbers, positions, cell, pbc, unit)?;
        if wrap {
            system.wrap_positions();
        }
        // Refuse a lattice BEFORE the SCF: the tensor is molecular-only by
        // design, so paying for a periodic SCC just to raise afterwards is
        // pure waste. Same error the assembly itself would produce.
        reject_periodic_third_derivatives(&system).map_err(to_py_err)?;
        let ndim = 3 * system.atoms.len();
        let request = build_third_derivative_request(form, coordinates, vectors, ndim)?;
        // Mirror `calculate_hessian`: a third derivative differentiates the
        // analytic Hessian, so the reference density has to be at least as
        // tight as the Hessian's.
        let mut electronic_options = self.electronic_options_for_call();
        electronic_options.charge_tolerance = electronic_options.charge_tolerance.min(1.0e-10);
        electronic_options.final_polish_iterations =
            electronic_options.final_polish_iterations.max(40);
        // The classical D4 block is evaluated at the same cutoffs and the same
        // ATM setting the SCF used, so the tensor is the derivative of the
        // Hessian this calculator would report.
        let mut d4 = crate::dispersion::default_d4_options_from_system(&system);
        d4.enabled = include_d4;
        d4.atm_enabled = include_d4 && electronic_options.enable_d4_atm;
        let electronic = run_electronic_core(&system, &self.model, electronic_options)
            .map_err(to_py_err)?;
        self.store_scf_state(&electronic);
        let options = ThirdDerivativeOptions {
            include_classical,
            classical: ClassicalThirdDerivativeOptions {
                include_repulsion,
                include_d4,
                d4,
            },
            include_electronic,
            electronic: ElectronicThirdDerivativeOptions {
                include_fixed_density,
                include_scc_gamma,
                include_response,
                include_d4: include_d4_response,
                include_aes,
            },
        };
        let result =
            compute_third_derivatives(&system, &self.model, &electronic, options, &request)
                .map_err(to_py_err)?;
        Ok(PyThirdDerivativeResult::from_result(result))
    }

    /// Run the SCC for this geometry and write the converged wavefunction to
    /// `path` in the Molden format (structure, STO-nG AO basis, MO
    /// coefficients / energies / occupations). Gamma point only. Returns `path`.
    #[pyo3(signature = (
        path,
        numbers,
        positions,
        cell = None,
        pbc = None,
        unit = "angstrom",
        wrap = false
    ))]
    #[allow(clippy::too_many_arguments)]
    fn export_molden(
        &mut self,
        path: &str,
        numbers: Vec<u8>,
        positions: Vec<Vec<f64>>,
        cell: Option<Vec<Vec<f64>>>,
        pbc: Option<Vec<bool>>,
        unit: &str,
        wrap: bool,
    ) -> PyResult<String> {
        let options = self.electronic_options_for_call();
        // Fail before paying for a k-point SCC that cannot be exported anyway.
        if let Some(mesh) = options.kpoint_grid {
            if mesh != [1, 1, 1] {
                return Err(PyValueError::new_err(format!(
                    "export_molden writes a Gamma-point wavefunction and cannot represent the \
                     k-point mesh kgrid={mesh:?}; build the calculator with kgrid=None or \
                     kgrid=[1, 1, 1]"
                )));
            }
        }
        let mut system = build_system(numbers, positions, cell, pbc, unit)?;
        if wrap {
            system.wrap_positions();
        }
        let result = run_electronic_core(&system, &self.model, options).map_err(to_py_err)?;
        self.store_scf_state(&result);
        write_molden(&system, &result, path).map_err(to_py_err)?;
        Ok(path.to_string())
    }

    fn clear_scf_guess(&mut self) {
        self.last_atomic_charges = None;
        self.last_shell_charges = None;
        self.last_multipoles = None;
        self.last_spin_shell_magnetizations = None;
    }

    #[pyo3(signature = (
        max_scf = None,
        scf_tol = None,
        mix = None,
        electronic_temperature = None,
        scf_adaptive_mixing = None,
        scf_min_mixing = None,
        scf_max_mixing = None,
        scf_diis = None,
        scf_diis_start = None,
        scf_diis_size = None,
        scf_diis_period = None,
        scf_diis_restart_factor = None,
        scf_broyden = None,
        scf_broyden_size = None,
        level_shift = None,
        level_shift_decay = None
    ))]
    #[allow(clippy::too_many_arguments)]
    fn set_scf_controls(
        &mut self,
        max_scf: Option<usize>,
        scf_tol: Option<f64>,
        mix: Option<f64>,
        electronic_temperature: Option<f64>,
        scf_adaptive_mixing: Option<bool>,
        scf_min_mixing: Option<f64>,
        scf_max_mixing: Option<f64>,
        scf_diis: Option<bool>,
        scf_diis_start: Option<usize>,
        scf_diis_size: Option<usize>,
        scf_diis_period: Option<usize>,
        scf_diis_restart_factor: Option<f64>,
        scf_broyden: Option<bool>,
        scf_broyden_size: Option<usize>,
        level_shift: Option<f64>,
        level_shift_decay: Option<f64>,
    ) -> PyResult<()> {
        if let Some(v) = max_scf {
            if v == 0 {
                return Err(PyValueError::new_err("max_scf must be positive"));
            }
            self.electronic.max_scf = v;
        }
        if let Some(v) = scf_tol {
            if !(v.is_finite() && v > 0.0) {
                return Err(PyValueError::new_err("scf_tol must be positive and finite"));
            }
            self.electronic.charge_tolerance = v;
        }
        if let Some(v) = mix {
            if !(v.is_finite() && (0.0..=1.0).contains(&v)) {
                return Err(PyValueError::new_err("mix must be finite and in [0, 1]"));
            }
            self.electronic.mixing = v;
        }
        if let Some(v) = electronic_temperature {
            if !(v.is_finite() && v >= 0.0) {
                return Err(PyValueError::new_err(
                    "electronic_temperature must be non-negative and finite",
                ));
            }
            self.electronic.electronic_temperature = v;
        }
        if let Some(v) = scf_adaptive_mixing {
            self.electronic.scf_adaptive_mixing = v;
        }
        if let Some(v) = scf_min_mixing {
            if !(v.is_finite() && (0.0..=1.0).contains(&v)) {
                return Err(PyValueError::new_err(
                    "scf_min_mixing must be finite and in [0, 1]",
                ));
            }
            self.electronic.scf_min_mixing = v;
        }
        if let Some(v) = scf_max_mixing {
            if !(v.is_finite() && (0.0..=1.0).contains(&v)) {
                return Err(PyValueError::new_err(
                    "scf_max_mixing must be finite and in [0, 1]",
                ));
            }
            self.electronic.scf_max_mixing = v;
        }
        if self.electronic.scf_min_mixing > self.electronic.scf_max_mixing {
            return Err(PyValueError::new_err(
                "scf_min_mixing must be <= scf_max_mixing",
            ));
        }
        if let Some(v) = scf_diis {
            self.electronic.scf_diis = v;
        }
        if let Some(v) = scf_diis_start {
            self.electronic.scf_diis_start = v;
        }
        if let Some(v) = scf_diis_size {
            if v == 0 {
                return Err(PyValueError::new_err("scf_diis_size must be positive"));
            }
            self.electronic.scf_diis_size = v;
        }
        if let Some(v) = scf_diis_period {
            if v == 0 {
                return Err(PyValueError::new_err("scf_diis_period must be positive"));
            }
            self.electronic.scf_diis_period = v;
        }
        if let Some(v) = scf_diis_restart_factor {
            if !(v.is_finite() && v >= 1.0) {
                return Err(PyValueError::new_err(
                    "scf_diis_restart_factor must be finite and >= 1",
                ));
            }
            self.electronic.scf_diis_restart_factor = v;
        }
        if let Some(v) = scf_broyden {
            self.electronic.scf_broyden = v;
        }
        if let Some(v) = scf_broyden_size {
            if v == 0 {
                return Err(PyValueError::new_err("scf_broyden_size must be positive"));
            }
            self.electronic.scf_broyden_size = v;
        }
        if let Some(v) = level_shift {
            if !(v.is_finite() && v >= 0.0) {
                return Err(PyValueError::new_err(
                    "level_shift must be non-negative and finite",
                ));
            }
            self.electronic.level_shift = v;
        }
        if let Some(v) = level_shift_decay {
            if !(v.is_finite() && v > 0.0 && v <= 1.0) {
                return Err(PyValueError::new_err(
                    "level_shift_decay must be finite and in (0, 1]",
                ));
            }
            self.electronic.level_shift_decay = v;
        }
        Ok(())
    }

    #[getter]
    fn charge(&self) -> f64 {
        self.electronic.charge
    }

    #[getter]
    fn uhf(&self) -> Option<usize> {
        self.electronic.unpaired_electrons
    }

    #[getter]
    fn max_scf(&self) -> usize {
        self.electronic.max_scf
    }
}

impl PyGfn2NativeCalculator {
    fn electronic_options_for_call(&self) -> ElectronicOptions {
        let mut options = self.electronic.clone();
        if self.reuse_scf_guess {
            options.initial_atomic_charges = self.last_atomic_charges.clone();
            options.initial_shell_charges = self.last_shell_charges.clone();
            options.initial_multipoles = self.last_multipoles.clone();
            options.initial_spin_shell_magnetizations = self.last_spin_shell_magnetizations.clone();
        }
        options
    }

    fn store_scf_state(&mut self, result: &crate::electronic::ElectronicResult) {
        if self.reuse_scf_guess {
            self.last_atomic_charges = Some(result.atomic_charges.clone());
            self.last_shell_charges = Some(result.shell_charges.clone());
            self.last_multipoles = Some(result.multipoles.clone());
            self.last_spin_shell_magnetizations = Some(result.spin_shell_magnetizations.clone());
        } else {
            self.clear_scf_guess();
        }
    }
}

#[pyclass(name = "CalculationResult")]
#[derive(Clone, Debug)]
pub struct PyCalculationResult {
    energy_hartree: f64,
    total_internal_hartree: f64,
    total_internal_without_aes_hartree: f64,
    total_free_without_aes_hartree: f64,
    repulsion_hartree: f64,
    electronic_hartree: f64,
    isotropic_scc_hartree: f64,
    third_order_hartree: f64,
    spin_polarization_hartree: f64,
    d4_hartree: f64,
    d4_pair_hartree: f64,
    d4_atm_hartree: f64,
    aes_hartree: f64,
    aes_pair_hartree: f64,
    aes_onsite_polarization_hartree: f64,
    electronic_entropy_hartree: f64,
    forces_hartree_per_bohr: Vec<Vec3>,
    gradient_hartree_per_bohr: Vec<Vec3>,
    stress_hartree_per_bohr3: [[f64; 3]; 3],
    charges: Vec<f64>,
    iterations: usize,
    converged: bool,
    /// Orbital energies, occupations and frontier levels. `None` when the
    /// solution has none that mean anything, which today is the
    /// divide-and-conquer path.
    orbitals: Option<OrbitalData>,
    /// Which axes the cell is periodic along. Stress components touching a
    /// non-periodic axis are reported as zero; see
    /// [`crate::lattice::mask_stress_to_periodic_axes`].
    periodic: [bool; 3],
}

/// The orbital half of a result, copied out of the `ElectronicResult` so the
/// Python object stays self-contained.
#[derive(Clone, Debug)]
struct OrbitalData {
    frontier: crate::electronic::FrontierOrbitals,
    /// Orbital energies of the alpha channel, which on every non
    /// spin-polarized path are also the beta ones. Level `i` sits at k-point
    /// `i / n_bands`.
    energies: Vec<f64>,
    beta_energies: Vec<f64>,
    /// Spin-summed occupations, `None` when the two spins do not share a level
    /// ladder and the sum would not line up with `energies`.
    occupations: Option<Vec<f64>>,
    alpha_occupations: Vec<f64>,
    beta_occupations: Vec<f64>,
}

impl OrbitalData {
    fn from_electronic(result: &crate::electronic::ElectronicResult) -> Option<Self> {
        let frontier = result.frontier_orbitals().ok()?;
        let occupations = (frontier.total.is_some()
            && result.occupations.len() == frontier.n_bands * frontier.n_kpoints)
            .then(|| result.occupations.clone());
        Some(Self {
            frontier,
            energies: result.alpha_orbital_energies.clone(),
            beta_energies: result.beta_orbital_energies.clone(),
            occupations,
            alpha_occupations: result.alpha_occupations.clone(),
            beta_occupations: result.beta_occupations.clone(),
        })
    }

    /// The channel a caller means by "the HOMO" without saying which spin:
    /// the spin-summed one when it exists, otherwise alpha.
    fn quoted_channel(&self) -> &crate::electronic::FrontierChannel {
        self.frontier.total.as_ref().unwrap_or(&self.frontier.alpha)
    }
}

impl PyCalculationResult {
    /// The stress as it is reported: zero along every non-periodic axis.
    fn masked_stress(&self) -> [[f64; 3]; 3] {
        crate::lattice::mask_stress_to_periodic_axes(self.stress_hartree_per_bohr3, self.periodic).0
    }
}

impl PyCalculationResult {
    fn energy_terms_scaled(&self, scale: f64) -> Vec<(String, f64)> {
        [
            ("total_free", self.energy_hartree),
            ("total_internal", self.total_internal_hartree),
            (
                "total_internal_without_aes",
                self.total_internal_without_aes_hartree,
            ),
            (
                "total_free_without_aes",
                self.total_free_without_aes_hartree,
            ),
            ("repulsion", self.repulsion_hartree),
            ("electronic", self.electronic_hartree),
            ("isotropic_scc", self.isotropic_scc_hartree),
            ("third_order", self.third_order_hartree),
            ("spin_polarization", self.spin_polarization_hartree),
            ("d4", self.d4_hartree),
            ("d4_pair", self.d4_pair_hartree),
            ("d4_atm", self.d4_atm_hartree),
            ("aes", self.aes_hartree),
            ("aes_pair", self.aes_pair_hartree),
            (
                "aes_onsite_polarization",
                self.aes_onsite_polarization_hartree,
            ),
            ("electronic_entropy", self.electronic_entropy_hartree),
            (
                "energy_extrapolated_0k",
                self.energy_hartree - 0.5 * self.electronic_entropy_hartree,
            ),
        ]
        .into_iter()
        .map(|(name, value)| (name.to_string(), value * scale))
        .collect()
    }

    fn from_gradient_result(
        result: crate::native_gradient::NativeAnalyticGradientResult,
        periodic: [bool; 3],
    ) -> Self {
        let electronic = &result.electronic_result;
        Self {
            periodic,
            energy_hartree: result.total_energy,
            total_internal_hartree: electronic.total_internal,
            total_internal_without_aes_hartree: electronic.total_internal_without_aes,
            total_free_without_aes_hartree: electronic.total_free_without_aes,
            repulsion_hartree: electronic.repulsion_energy,
            electronic_hartree: electronic.electronic_energy,
            isotropic_scc_hartree: electronic.isotropic_scc_energy,
            third_order_hartree: electronic.third_order_energy,
            spin_polarization_hartree: electronic.spin_polarization_energy,
            d4_hartree: electronic.d4_energy,
            d4_pair_hartree: electronic.d4_pair_energy,
            d4_atm_hartree: electronic.d4_atm_energy,
            aes_hartree: electronic.aes_energy,
            aes_pair_hartree: electronic.aes_pair_energy,
            aes_onsite_polarization_hartree: electronic.aes_onsite_polarization_energy,
            electronic_entropy_hartree: electronic.electronic_entropy_term,
            forces_hartree_per_bohr: result.forces,
            gradient_hartree_per_bohr: result.gradient,
            stress_hartree_per_bohr3: result.stress,
            charges: electronic.atomic_charges.clone(),
            iterations: electronic.iterations,
            converged: electronic.converged,
            orbitals: OrbitalData::from_electronic(electronic),
        }
    }

    fn from_electronic_result(
        result: crate::electronic::ElectronicResult,
        periodic: [bool; 3],
    ) -> Self {
        let natoms = result.atomic_charges.len();
        let orbitals = OrbitalData::from_electronic(&result);
        Self {
            orbitals,
            periodic,
            energy_hartree: result.total_energy,
            total_internal_hartree: result.total_internal,
            total_internal_without_aes_hartree: result.total_internal_without_aes,
            total_free_without_aes_hartree: result.total_free_without_aes,
            repulsion_hartree: result.repulsion_energy,
            electronic_hartree: result.electronic_energy,
            isotropic_scc_hartree: result.isotropic_scc_energy,
            third_order_hartree: result.third_order_energy,
            spin_polarization_hartree: result.spin_polarization_energy,
            d4_hartree: result.d4_energy,
            d4_pair_hartree: result.d4_pair_energy,
            d4_atm_hartree: result.d4_atm_energy,
            aes_hartree: result.aes_energy,
            aes_pair_hartree: result.aes_pair_energy,
            aes_onsite_polarization_hartree: result.aes_onsite_polarization_energy,
            electronic_entropy_hartree: result.electronic_entropy_term,
            forces_hartree_per_bohr: vec![Vec3::zero(); natoms],
            gradient_hartree_per_bohr: vec![Vec3::zero(); natoms],
            stress_hartree_per_bohr3: [[0.0; 3]; 3],
            charges: result.atomic_charges,
            iterations: result.iterations,
            converged: result.converged,
        }
    }
}

#[pymethods]
impl PyCalculationResult {
    // -----------------------------------------------------------------------
    // Orbital energies, occupations and frontier levels.
    //
    // Every accessor here returns `None` rather than raising when the solution
    // has no orbitals that mean anything (the divide-and-conquer path pools
    // eigenvalues from independent subsystem diagonalizations). The energies
    // run k-point-major: level `i` is band `i % n_bands` at k-point
    // `i / n_bands`.
    // -----------------------------------------------------------------------

    /// Orbital energies in hartree. On a spin-polarized result these are the
    /// alpha ones; see `beta_orbital_energies_hartree`.
    #[getter]
    fn orbital_energies_hartree(&self) -> Option<Vec<f64>> {
        self.orbitals.as_ref().map(|o| o.energies.clone())
    }

    #[getter]
    fn orbital_energies_ev(&self) -> Option<Vec<f64>> {
        self.orbitals
            .as_ref()
            .map(|o| o.energies.iter().map(|e| e * HARTREE_TO_EV).collect())
    }

    #[getter]
    fn beta_orbital_energies_hartree(&self) -> Option<Vec<f64>> {
        self.orbitals.as_ref().map(|o| o.beta_energies.clone())
    }

    #[getter]
    fn beta_orbital_energies_ev(&self) -> Option<Vec<f64>> {
        self.orbitals
            .as_ref()
            .map(|o| o.beta_energies.iter().map(|e| e * HARTREE_TO_EV).collect())
    }

    /// Spin-summed occupations, 0 to 2 per level. `None` on a spin-polarized
    /// result, where the two spins have different orbitals and the sum would
    /// not line up with `orbital_energies_hartree`.
    #[getter]
    fn occupations(&self) -> Option<Vec<f64>> {
        self.orbitals.as_ref().and_then(|o| o.occupations.clone())
    }

    #[getter]
    fn alpha_occupations(&self) -> Option<Vec<f64>> {
        self.orbitals.as_ref().map(|o| o.alpha_occupations.clone())
    }

    #[getter]
    fn beta_occupations(&self) -> Option<Vec<f64>> {
        self.orbitals.as_ref().map(|o| o.beta_occupations.clone())
    }

    /// Bands per k-point.
    #[getter]
    fn n_bands(&self) -> Option<usize> {
        self.orbitals.as_ref().map(|o| o.frontier.n_bands)
    }

    #[getter]
    fn n_kpoints(&self) -> Option<usize> {
        self.orbitals.as_ref().map(|o| o.frontier.n_kpoints)
    }

    /// True when the alpha and beta Hamiltonians produced different orbital
    /// energies, rather than merely different occupations of the same ones.
    #[getter]
    fn spin_polarized(&self) -> Option<bool> {
        self.orbitals.as_ref().map(|o| o.frontier.spin_polarized)
    }

    #[getter]
    fn fermi_level_hartree(&self) -> Option<f64> {
        self.orbitals.as_ref().map(|o| o.frontier.fermi_level)
    }

    #[getter]
    fn fermi_level_ev(&self) -> Option<f64> {
        self.fermi_level_hartree().map(|e| e * HARTREE_TO_EV)
    }

    /// Index of the highest occupied level, 0-based into
    /// `orbital_energies_hartree`. `None` when there is no occupied level at
    /// all, or no orbital analysis.
    #[getter]
    fn homo_index(&self) -> Option<usize> {
        self.orbitals.as_ref().and_then(|o| o.quoted_channel().homo_index)
    }

    #[getter]
    fn lumo_index(&self) -> Option<usize> {
        self.orbitals.as_ref().and_then(|o| o.quoted_channel().lumo_index)
    }

    #[getter]
    fn homo_energy_hartree(&self) -> Option<f64> {
        self.orbitals.as_ref().and_then(|o| o.quoted_channel().homo_energy)
    }

    #[getter]
    fn lumo_energy_hartree(&self) -> Option<f64> {
        self.orbitals.as_ref().and_then(|o| o.quoted_channel().lumo_energy)
    }

    /// The fundamental gap in hartree: the lowest empty level anywhere in the
    /// Brillouin zone minus the highest occupied one.
    #[getter]
    fn homo_lumo_gap_hartree(&self) -> Option<f64> {
        self.orbitals.as_ref().and_then(|o| o.frontier.gap_hartree())
    }

    #[getter]
    fn homo_lumo_gap_ev(&self) -> Option<f64> {
        self.homo_lumo_gap_hartree().map(|g| g * HARTREE_TO_EV)
    }

    /// True when the HOMO and the LUMO sit at different k-points.
    #[getter]
    fn gap_is_indirect(&self) -> Option<bool> {
        self.orbitals
            .as_ref()
            .and_then(|o| o.quoted_channel().gap_is_indirect())
    }

    #[getter]
    fn alpha_homo_index(&self) -> Option<usize> {
        self.orbitals.as_ref().and_then(|o| o.frontier.alpha.homo_index)
    }

    #[getter]
    fn alpha_lumo_index(&self) -> Option<usize> {
        self.orbitals.as_ref().and_then(|o| o.frontier.alpha.lumo_index)
    }

    #[getter]
    fn beta_homo_index(&self) -> Option<usize> {
        self.orbitals.as_ref().and_then(|o| o.frontier.beta.homo_index)
    }

    #[getter]
    fn beta_lumo_index(&self) -> Option<usize> {
        self.orbitals.as_ref().and_then(|o| o.frontier.beta.lumo_index)
    }

    #[getter]
    fn alpha_homo_lumo_gap_hartree(&self) -> Option<f64> {
        self.orbitals.as_ref().and_then(|o| o.frontier.alpha.gap_hartree)
    }

    #[getter]
    fn beta_homo_lumo_gap_hartree(&self) -> Option<f64> {
        self.orbitals.as_ref().and_then(|o| o.frontier.beta.gap_hartree)
    }

    /// True when every occupation is 0 or full to within 1e-6 of an electron.
    /// False means smearing is active or the frontier gap has collapsed.
    #[getter]
    fn integer_occupations(&self) -> Option<bool> {
        self.orbitals.as_ref().map(|o| {
            o.frontier.alpha.integral_occupations && o.frontier.beta.integral_occupations
        })
    }

    #[getter]
    fn energy_hartree(&self) -> f64 {
        self.energy_hartree
    }

    #[getter]
    fn energy_ev(&self) -> f64 {
        self.energy_hartree * HARTREE_TO_EV
    }

    #[getter]
    fn total_internal_hartree(&self) -> f64 {
        self.total_internal_hartree
    }

    #[getter]
    fn total_internal_without_aes_hartree(&self) -> f64 {
        self.total_internal_without_aes_hartree
    }

    #[getter]
    fn total_free_without_aes_hartree(&self) -> f64 {
        self.total_free_without_aes_hartree
    }

    #[getter]
    fn repulsion_hartree(&self) -> f64 {
        self.repulsion_hartree
    }

    #[getter]
    fn electronic_hartree(&self) -> f64 {
        self.electronic_hartree
    }

    #[getter]
    fn isotropic_scc_hartree(&self) -> f64 {
        self.isotropic_scc_hartree
    }

    #[getter]
    fn third_order_hartree(&self) -> f64 {
        self.third_order_hartree
    }

    #[getter]
    fn spin_polarization_hartree(&self) -> f64 {
        self.spin_polarization_hartree
    }

    #[getter]
    fn d4_hartree(&self) -> f64 {
        self.d4_hartree
    }

    #[getter]
    fn d4_pair_hartree(&self) -> f64 {
        self.d4_pair_hartree
    }

    #[getter]
    fn d4_atm_hartree(&self) -> f64 {
        self.d4_atm_hartree
    }

    #[getter]
    fn aes_hartree(&self) -> f64 {
        self.aes_hartree
    }

    #[getter]
    fn aes_pair_hartree(&self) -> f64 {
        self.aes_pair_hartree
    }

    #[getter]
    fn aes_onsite_polarization_hartree(&self) -> f64 {
        self.aes_onsite_polarization_hartree
    }

    #[getter]
    fn electronic_entropy_hartree(&self) -> f64 {
        self.electronic_entropy_hartree
    }

    /// Electronic entropy term `-T*S = F - U` in eV (<= 0 at finite `etemp`).
    #[getter]
    fn electronic_entropy_term_ev(&self) -> f64 {
        self.electronic_entropy_hartree * HARTREE_TO_EV
    }

    /// Kresse-style 0 K extrapolation `E0 = F - (F - U)/2 = (F + U)/2` in Hartree.
    ///
    /// `energy_hartree` is the variational Mermin free energy `F`, which is the
    /// quantity whose derivative is the force; `E0` is the smearing-free energy
    /// estimate that should be reported as "the energy". They coincide at
    /// `electronic_temperature = 0`.
    #[getter]
    fn energy_extrapolated_0k_hartree(&self) -> f64 {
        self.energy_hartree - 0.5 * self.electronic_entropy_hartree
    }

    /// Kresse-style 0 K extrapolation `E0 = (F + U)/2` in eV.
    #[getter]
    fn energy_extrapolated_0k_ev(&self) -> f64 {
        self.energy_extrapolated_0k_hartree() * HARTREE_TO_EV
    }

    fn energy_terms_hartree(&self) -> Vec<(String, f64)> {
        self.energy_terms_scaled(1.0)
    }

    fn energy_terms_ev(&self) -> Vec<(String, f64)> {
        self.energy_terms_scaled(HARTREE_TO_EV)
    }

    #[getter]
    fn forces_hartree_per_bohr(&self) -> Vec<(f64, f64, f64)> {
        vec3_to_tuples(&self.forces_hartree_per_bohr)
    }

    #[getter]
    fn forces_ev_per_angstrom(&self) -> Vec<(f64, f64, f64)> {
        self.forces_hartree_per_bohr
            .iter()
            .map(|v| {
                (
                    v.x * FORCE_HARTREE_PER_BOHR_TO_EV_PER_ANGSTROM,
                    v.y * FORCE_HARTREE_PER_BOHR_TO_EV_PER_ANGSTROM,
                    v.z * FORCE_HARTREE_PER_BOHR_TO_EV_PER_ANGSTROM,
                )
            })
            .collect()
    }

    #[getter]
    fn gradient_hartree_per_bohr(&self) -> Vec<(f64, f64, f64)> {
        vec3_to_tuples(&self.gradient_hartree_per_bohr)
    }

    #[getter]
    fn gradient_ev_per_angstrom(&self) -> Vec<(f64, f64, f64)> {
        self.gradient_hartree_per_bohr
            .iter()
            .map(|v| {
                (
                    v.x * FORCE_HARTREE_PER_BOHR_TO_EV_PER_ANGSTROM,
                    v.y * FORCE_HARTREE_PER_BOHR_TO_EV_PER_ANGSTROM,
                    v.z * FORCE_HARTREE_PER_BOHR_TO_EV_PER_ANGSTROM,
                )
            })
            .collect()
    }

    /// Stress with every component touching a non-periodic axis set to zero.
    ///
    /// Along a vacuum axis the strain derivative measures what happens when
    /// the vacuum is stretched, divided by a volume the input chose, so it is
    /// not a stress. `unmasked_stress_hartree_per_bohr3` has the raw tensor for
    /// anyone who wants it.
    #[getter]
    fn stress_hartree_per_bohr3(&self) -> Vec<(f64, f64, f64)> {
        mat3_to_rows(self.masked_stress())
    }

    #[getter]
    fn unmasked_stress_hartree_per_bohr3(&self) -> Vec<(f64, f64, f64)> {
        mat3_to_rows(self.stress_hartree_per_bohr3)
    }

    /// True when at least one non-zero stress component was masked away.
    #[getter]
    fn stress_was_masked(&self) -> bool {
        crate::lattice::mask_stress_to_periodic_axes(self.stress_hartree_per_bohr3, self.periodic).1
    }

    /// The axes the cell is periodic along.
    #[getter]
    fn periodic(&self) -> (bool, bool, bool) {
        (self.periodic[0], self.periodic[1], self.periodic[2])
    }

    #[getter]
    fn stress_ev_per_angstrom3(&self) -> Vec<(f64, f64, f64)> {
        mat3_to_rows(scale_stress(
            self.masked_stress(),
            STRESS_HARTREE_PER_BOHR3_TO_EV_PER_ANGSTROM3,
        ))
    }

    /// ASE Voigt order: xx, yy, zz, yz, xz, xy.
    #[getter]
    fn stress_voigt_ev_per_angstrom3(&self) -> (f64, f64, f64, f64, f64, f64) {
        let s = scale_stress(
            self.masked_stress(),
            STRESS_HARTREE_PER_BOHR3_TO_EV_PER_ANGSTROM3,
        );
        (s[0][0], s[1][1], s[2][2], s[1][2], s[0][2], s[0][1])
    }

    #[getter]
    fn charges(&self) -> Vec<f64> {
        self.charges.clone()
    }

    #[getter]
    fn iterations(&self) -> usize {
        self.iterations
    }

    #[getter]
    fn converged(&self) -> bool {
        self.converged
    }

    fn __repr__(&self) -> String {
        format!(
            "CalculationResult(energy_hartree={:.12}, natoms={}, converged={}, iterations={})",
            self.energy_hartree,
            self.charges.len(),
            self.converged,
            self.iterations,
        )
    }
}

#[pyclass(name = "TdaState")]
#[derive(Clone, Debug)]
pub struct PyTdaState {
    excitation_energy_hartree: f64,
    oscillator_strength: f64,
    transition_dipole_bohr_e: Vec3,
    dominant_excitations: Vec<(usize, usize, f64)>,
}

impl From<TdaState> for PyTdaState {
    fn from(state: TdaState) -> Self {
        Self {
            excitation_energy_hartree: state.excitation_energy,
            oscillator_strength: state.oscillator_strength,
            transition_dipole_bohr_e: state.transition_dipole,
            dominant_excitations: state.dominant_excitations,
        }
    }
}

#[pymethods]
impl PyTdaState {
    #[getter]
    fn excitation_energy_hartree(&self) -> f64 {
        self.excitation_energy_hartree
    }

    #[getter]
    fn excitation_energy_ev(&self) -> f64 {
        self.excitation_energy_hartree * HARTREE_TO_EV
    }

    #[getter]
    fn oscillator_strength(&self) -> f64 {
        self.oscillator_strength
    }

    #[getter]
    fn transition_dipole_bohr_e(&self) -> (f64, f64, f64) {
        vec3_to_tuple(self.transition_dipole_bohr_e)
    }

    #[getter]
    fn dominant_excitations(&self) -> Vec<(usize, usize, f64)> {
        self.dominant_excitations.clone()
    }

    fn __repr__(&self) -> String {
        format!(
            "TdaState(excitation_energy_hartree={:.12}, oscillator_strength={:.6})",
            self.excitation_energy_hartree, self.oscillator_strength
        )
    }
}

#[pyclass(name = "TdaResult")]
#[derive(Clone, Debug)]
pub struct PyTdaResult {
    states: Vec<PyTdaState>,
    n_iterations: usize,
    converged: bool,
    reference: String,
}

impl PyTdaResult {
    fn from_tda_result(result: TdaResult, reference: String) -> Self {
        Self {
            states: result.states.into_iter().map(PyTdaState::from).collect(),
            n_iterations: result.n_iterations,
            converged: result.converged,
            reference,
        }
    }
}

#[pymethods]
impl PyTdaResult {
    #[getter]
    fn states(&self) -> Vec<PyTdaState> {
        self.states.clone()
    }

    #[getter]
    fn n_iterations(&self) -> usize {
        self.n_iterations
    }

    #[getter]
    fn converged(&self) -> bool {
        self.converged
    }

    #[getter]
    fn reference(&self) -> String {
        self.reference.clone()
    }

    fn __repr__(&self) -> String {
        format!(
            "TdaResult(states={}, converged={}, reference='{}')",
            self.states.len(),
            self.converged,
            self.reference
        )
    }
}

#[pyclass(name = "TdGradientResult")]
#[derive(Clone, Debug)]
pub struct PyTdGradientResult {
    state_index: usize,
    state: PyTdaState,
    excitation_energy_hartree: f64,
    total_energy_hartree: f64,
    gradient_hartree_per_bohr: Vec<Vec3>,
    forces_hartree_per_bohr: Vec<Vec3>,
    stress_hartree_per_bohr3: [[f64; 3]; 3],
    max_gradient_hartree_per_bohr: f64,
    z_converged: bool,
    z_residual_norm: f64,
    tda: PyTdaResult,
}

impl PyTdGradientResult {
    fn from_td_gradient_result(
        result: TdGfn2ExcitedStateGradientResult,
        reference: String,
    ) -> Self {
        Self {
            state_index: result.state_index + 1,
            state: PyTdaState::from(result.state.clone()),
            excitation_energy_hartree: result.excitation_energy,
            total_energy_hartree: result.total_energy,
            gradient_hartree_per_bohr: result.gradient,
            forces_hartree_per_bohr: result.forces,
            stress_hartree_per_bohr3: result.stress,
            max_gradient_hartree_per_bohr: result.max_gradient,
            z_converged: result.z_vector.converged,
            z_residual_norm: result.z_vector.residual_norm,
            tda: PyTdaResult::from_tda_result(result.td_result.result, reference),
        }
    }
}

#[pymethods]
impl PyTdGradientResult {
    #[getter]
    fn state_index(&self) -> usize {
        self.state_index
    }

    #[getter]
    fn state(&self) -> PyTdaState {
        self.state.clone()
    }

    #[getter]
    fn excitation_energy_hartree(&self) -> f64 {
        self.excitation_energy_hartree
    }

    #[getter]
    fn excitation_energy_ev(&self) -> f64 {
        self.excitation_energy_hartree * HARTREE_TO_EV
    }

    #[getter]
    fn total_energy_hartree(&self) -> f64 {
        self.total_energy_hartree
    }

    #[getter]
    fn total_energy_ev(&self) -> f64 {
        self.total_energy_hartree * HARTREE_TO_EV
    }

    #[getter]
    fn gradient_hartree_per_bohr(&self) -> Vec<(f64, f64, f64)> {
        vec3_to_tuples(&self.gradient_hartree_per_bohr)
    }

    #[getter]
    fn gradient_ev_per_angstrom(&self) -> Vec<(f64, f64, f64)> {
        self.gradient_hartree_per_bohr
            .iter()
            .map(|v| {
                (
                    v.x * FORCE_HARTREE_PER_BOHR_TO_EV_PER_ANGSTROM,
                    v.y * FORCE_HARTREE_PER_BOHR_TO_EV_PER_ANGSTROM,
                    v.z * FORCE_HARTREE_PER_BOHR_TO_EV_PER_ANGSTROM,
                )
            })
            .collect()
    }

    #[getter]
    fn forces_hartree_per_bohr(&self) -> Vec<(f64, f64, f64)> {
        vec3_to_tuples(&self.forces_hartree_per_bohr)
    }

    #[getter]
    fn forces_ev_per_angstrom(&self) -> Vec<(f64, f64, f64)> {
        self.forces_hartree_per_bohr
            .iter()
            .map(|v| {
                (
                    v.x * FORCE_HARTREE_PER_BOHR_TO_EV_PER_ANGSTROM,
                    v.y * FORCE_HARTREE_PER_BOHR_TO_EV_PER_ANGSTROM,
                    v.z * FORCE_HARTREE_PER_BOHR_TO_EV_PER_ANGSTROM,
                )
            })
            .collect()
    }

    #[getter]
    fn stress_ev_per_angstrom3(&self) -> Vec<(f64, f64, f64)> {
        mat3_to_rows(scale_stress(
            self.stress_hartree_per_bohr3,
            STRESS_HARTREE_PER_BOHR3_TO_EV_PER_ANGSTROM3,
        ))
    }

    #[getter]
    fn stress_voigt_ev_per_angstrom3(&self) -> (f64, f64, f64, f64, f64, f64) {
        let s = scale_stress(
            self.stress_hartree_per_bohr3,
            STRESS_HARTREE_PER_BOHR3_TO_EV_PER_ANGSTROM3,
        );
        (s[0][0], s[1][1], s[2][2], s[1][2], s[0][2], s[0][1])
    }

    #[getter]
    fn max_gradient_hartree_per_bohr(&self) -> f64 {
        self.max_gradient_hartree_per_bohr
    }

    #[getter]
    fn z_converged(&self) -> bool {
        self.z_converged
    }

    #[getter]
    fn z_residual_norm(&self) -> f64 {
        self.z_residual_norm
    }

    #[getter]
    fn tda(&self) -> PyTdaResult {
        self.tda.clone()
    }
}

#[pyclass(name = "HessianResult")]
#[derive(Clone, Debug)]
pub struct PyHessianResult {
    hessian_hartree_per_bohr2: Matrix,
    fixed_charge_energy_hartree: f64,
    d4_energy_hartree: f64,
    aes_energy_hartree: f64,
    includes_cphf_response: bool,
    includes_direct_pulay: bool,
    mode_used: crate::hessian::HessianMode,
}

impl PyHessianResult {
    fn from_hessian_result(result: HessianResult) -> Self {
        Self {
            hessian_hartree_per_bohr2: result.hessian,
            fixed_charge_energy_hartree: result.fixed_charge_energy,
            d4_energy_hartree: result.d4_energy,
            aes_energy_hartree: result.aes_energy,
            includes_cphf_response: result.includes_cphf_response,
            includes_direct_pulay: result.includes_direct_pulay,
            mode_used: result.mode_used,
        }
    }
}

#[pymethods]
impl PyHessianResult {
    #[getter]
    fn hessian_hartree_per_bohr2(&self) -> Vec<Vec<f64>> {
        matrix_to_rows(&self.hessian_hartree_per_bohr2, 1.0)
    }

    #[getter]
    fn hessian_ev_per_angstrom2(&self) -> Vec<Vec<f64>> {
        matrix_to_rows(
            &self.hessian_hartree_per_bohr2,
            HESSIAN_HARTREE_PER_BOHR2_TO_EV_PER_ANGSTROM2,
        )
    }

    #[getter]
    fn fixed_charge_energy_hartree(&self) -> f64 {
        self.fixed_charge_energy_hartree
    }

    #[getter]
    fn d4_energy_hartree(&self) -> f64 {
        self.d4_energy_hartree
    }

    #[getter]
    fn aes_energy_hartree(&self) -> f64 {
        self.aes_energy_hartree
    }

    #[getter]
    fn includes_cphf_response(&self) -> bool {
        self.includes_cphf_response
    }

    #[getter]
    fn includes_direct_pulay(&self) -> bool {
        self.includes_direct_pulay
    }

    /// The relaxed-Hessian strategy that actually ran, spelled the way the
    /// `hessian_mode` keyword accepts it (`"analytic"`, `"semi-numerical"` or
    /// `"fd"`). Differs from the requested mode when the reference has no
    /// analytic assembly and `compute_hessian` fell back to finite differences.
    #[getter]
    fn mode_used(&self) -> &'static str {
        hessian_mode_label(self.mode_used)
    }

    fn __repr__(&self) -> String {
        format!(
            "HessianResult(size={}x{}, includes_cphf_response={}, includes_direct_pulay={}, mode_used={})",
            self.hessian_hartree_per_bohr2.rows(),
            self.hessian_hartree_per_bohr2.cols(),
            self.includes_cphf_response,
            self.includes_direct_pulay,
            hessian_mode_label(self.mode_used)
        )
    }
}

/// **EXPERIMENTAL** result of `Gfn2NativeCalculator.third_derivatives`.
///
/// Exactly one of `tensor_packed` / `blocks` / `mode_contractions` is
/// populated, selected by the requested `form`. Everything is in
/// Hartree/bohr^3; multiply by
/// `THIRD_DERIVATIVE_HARTREE_PER_BOHR3_TO_EV_PER_ANGSTROM3` for eV/Angstrom^3.
#[pyclass(name = "ThirdDerivativeResult")]
#[derive(Clone, Debug)]
pub struct PyThirdDerivativeResult {
    inner: ThirdDerivativeResult,
}

impl PyThirdDerivativeResult {
    fn from_result(inner: ThirdDerivativeResult) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PyThirdDerivativeResult {
    /// `3N`.
    #[getter]
    fn ndim(&self) -> usize {
        self.inner.ndim
    }

    /// The output form that was produced: `"dense"`, `"block"` or `"vec"`.
    #[getter]
    fn form(&self) -> &'static str {
        self.inner.form.as_str()
    }

    /// Sum of the ASSEMBLED term energies — a cross-check against the matching
    /// Hessian call, not the total GFN2 energy.
    #[getter]
    fn energy_hartree(&self) -> f64 {
        self.inner.energy
    }

    #[getter]
    fn repulsion_energy_hartree(&self) -> f64 {
        self.inner.repulsion_energy
    }

    #[getter]
    fn d4_energy_hartree(&self) -> f64 {
        self.inner.d4_energy
    }

    #[getter]
    fn electronic_energy_hartree(&self) -> f64 {
        self.inner.electronic_energy
    }

    /// `form="dense"` only: the SYMMETRIC-PACKED store, `3N(3N+1)(3N+2)/6`
    /// entries in sorted-triple order. `None` for the other forms. Read single
    /// entries with `tensor_at`, or call `dense_tensor()` for the plain
    /// `3N x 3N x 3N` nesting.
    #[getter]
    fn tensor_packed(&self) -> Option<Vec<f64>> {
        self.inner.tensor.clone()
    }

    /// `E^xyz_abc` in Hartree/bohr^3, or `None` unless `form="dense"`.
    fn tensor_at(&self, a: usize, b: usize, c: usize) -> PyResult<Option<f64>> {
        let n = self.inner.ndim;
        for (name, value) in [("a", a), ("b", b), ("c", c)] {
            if value >= n {
                return Err(PyValueError::new_err(format!(
                    "third-derivative index {name}={value} is out of range for 3N = {n}"
                )));
            }
        }
        Ok(self.inner.tensor_at(a, b, c))
    }

    /// `form="dense"` only: the plain DENSE, fully symmetric
    /// `3N x 3N x 3N` nested list, so a caller never has to reproduce the
    /// packed index arithmetic. `None` for the other forms.
    ///
    /// This builds `3N^3` Python floats — 3.4 million at the `3N = 150` cap —
    /// so keep `tensor_packed` / `tensor_at` for anything large.
    fn dense_tensor(&self) -> Option<Vec<Vec<Vec<f64>>>> {
        let flat = self.inner.dense_tensor()?;
        let n = self.inner.ndim;
        Some(
            (0..n)
                .map(|a| {
                    (0..n)
                        .map(|b| flat[(a * n + b) * n..(a * n + b) * n + n].to_vec())
                        .collect()
                })
                .collect(),
        )
    }

    /// `form="block"` only: one symmetric `3N x 3N` matrix `M[a][b] = E_abc`
    /// per requested coordinate, in the requested order. Empty otherwise.
    #[getter]
    fn blocks(&self) -> Vec<Vec<Vec<f64>>> {
        self.inner
            .coordinate_blocks
            .iter()
            .map(|m| matrix_to_rows(m, 1.0))
            .collect()
    }

    /// `form="block"` only: the coordinates `blocks` belongs to, same order.
    #[getter]
    fn block_coordinates(&self) -> Vec<usize> {
        self.inner.block_coordinates.clone()
    }

    /// The `form="block"` slice for one coordinate, or `None` if it was not
    /// requested.
    fn block(&self, coordinate: usize) -> Option<Vec<Vec<f64>>> {
        self.inner.block(coordinate).map(|m| matrix_to_rows(m, 1.0))
    }

    /// `form="vec"` only: one symmetric `3N x 3N` matrix
    /// `M[a][b] = sum_c E_abc v[c]` per supplied vector, in the supplied order.
    /// Empty otherwise.
    #[getter]
    fn mode_contractions(&self) -> Vec<Vec<Vec<f64>>> {
        self.inner
            .mode_contractions
            .iter()
            .map(|m| matrix_to_rows(m, 1.0))
            .collect()
    }

    fn __repr__(&self) -> String {
        let payload = match self.inner.form {
            ThirdDerivativeForm::Dense => format!(
                "packed_entries={}",
                self.inner.tensor.as_ref().map_or(0, |t| t.len())
            ),
            ThirdDerivativeForm::Block => {
                format!("blocks={}", self.inner.coordinate_blocks.len())
            }
            ThirdDerivativeForm::Vec => {
                format!("vectors={}", self.inner.mode_contractions.len())
            }
        };
        format!(
            "ThirdDerivativeResult(form={}, ndim={}, {payload}, energy_hartree={:.9})",
            self.inner.form.as_str(),
            self.inner.ndim,
            self.inner.energy
        )
    }
}

/// Translate the `form` / `coordinates` / `vectors` keywords into a
/// [`ThirdDerivativeRequest`]. Shape errors are raised here so the message
/// names the Python keyword rather than the Rust variant.
fn build_third_derivative_request(
    form: &str,
    coordinates: Option<Vec<usize>>,
    vectors: Option<Vec<Vec<f64>>>,
    ndim: usize,
) -> PyResult<ThirdDerivativeRequest> {
    let form = ThirdDerivativeForm::parse(form).map_err(to_py_err)?;
    match form {
        ThirdDerivativeForm::Dense => {
            if coordinates.is_some() {
                return Err(PyValueError::new_err(
                    "`coordinates` only applies to form=\"block\"",
                ));
            }
            if vectors.is_some() {
                return Err(PyValueError::new_err(
                    "`vectors` only applies to form=\"vec\"",
                ));
            }
            Ok(ThirdDerivativeRequest::dense())
        }
        ThirdDerivativeForm::Block => {
            if vectors.is_some() {
                return Err(PyValueError::new_err(
                    "`vectors` only applies to form=\"vec\"",
                ));
            }
            Ok(ThirdDerivativeRequest::block(
                coordinates.unwrap_or_else(|| (0..ndim).collect()),
            ))
        }
        ThirdDerivativeForm::Vec => {
            if coordinates.is_some() {
                return Err(PyValueError::new_err(
                    "`coordinates` only applies to form=\"block\"",
                ));
            }
            let vectors = vectors.ok_or_else(|| {
                PyValueError::new_err(
                    "form=\"vec\" needs `vectors`: a list of 3N-long contraction vectors \
                     (use form=\"block\" for the Cartesian unit vectors)",
                )
            })?;
            Ok(ThirdDerivativeRequest::vec(vectors))
        }
    }
}

#[pyclass(name = "ParameterVector")]
#[derive(Clone, Debug)]
pub struct PyParameterVector {
    params: Gfn2Parameters,
    targets: Vec<ParameterTarget>,
}

#[pymethods]
impl PyParameterVector {
    #[new]
    fn new(param_path: String, targets: Vec<String>) -> PyResult<Self> {
        let params = Gfn2Parameters::from_file(&param_path).map_err(to_py_err)?;
        let targets = targets
            .iter()
            .map(|spec| ParameterTarget::from_str(spec).map_err(to_py_err))
            .collect::<PyResult<Vec<_>>>()?;
        Ok(Self { params, targets })
    }

    #[getter]
    fn target_specs(&self) -> Vec<String> {
        self.targets.iter().map(ParameterTarget::label).collect()
    }

    fn values(&self) -> PyResult<Vec<f64>> {
        self.targets
            .iter()
            .map(|target| target.value(&self.params).map_err(to_py_err))
            .collect()
    }

    fn with_values(&self, values: Vec<f64>) -> PyResult<Self> {
        if values.len() != self.targets.len() {
            return Err(PyValueError::new_err(format!(
                "got {} values for {} targets",
                values.len(),
                self.targets.len()
            )));
        }
        let mut params = self.params.clone();
        for (target, value) in self.targets.iter().zip(values.iter()) {
            target.set_value(&mut params, *value).map_err(to_py_err)?;
        }
        Ok(Self {
            params,
            targets: self.targets.clone(),
        })
    }

    fn shifted(&self, index: usize, delta: f64) -> PyResult<Self> {
        let mut values = self.values()?;
        let value = values.get_mut(index).ok_or_else(|| {
            PyValueError::new_err(format!("parameter index {index} is out of range"))
        })?;
        *value += delta;
        self.with_values(values)
    }

    #[pyo3(signature = (index, step, relative = None))]
    fn finite_difference_values(
        &self,
        index: usize,
        step: f64,
        relative: Option<bool>,
    ) -> PyResult<(Vec<f64>, Vec<f64>, f64)> {
        if !(step.is_finite() && step > 0.0) {
            return Err(PyValueError::new_err("step must be positive and finite"));
        }
        let values = self.values()?;
        let value = *values.get(index).ok_or_else(|| {
            PyValueError::new_err(format!("parameter index {index} is out of range"))
        })?;
        let actual = if relative.unwrap_or(false) {
            step * value.abs().max(1.0)
        } else {
            step
        };
        let mut minus = values.clone();
        let mut plus = values;
        minus[index] = value - actual;
        plus[index] = value + actual;
        Ok((minus, plus, actual))
    }

    fn to_param_file_string(&self) -> String {
        self.params.to_param_file_string()
    }

    fn write_param_file(&self, path: String) -> PyResult<()> {
        std::fs::write(path, self.params.to_param_file_string())
            .map_err(|err| PyValueError::new_err(err.to_string()))
    }
}

#[pyfunction]
#[pyo3(signature = (
    param_path,
    elements,
    include_global = true,
    include_element = true,
    include_pair = true
))]
fn parameter_targets_for_elements(
    param_path: String,
    elements: Vec<u8>,
    include_global: bool,
    include_element: bool,
    include_pair: bool,
) -> PyResult<Vec<String>> {
    let params = Gfn2Parameters::from_file(&param_path).map_err(to_py_err)?;
    Ok(params
        .parameter_targets_for_elements(&elements, include_global, include_element, include_pair)
        .map_err(to_py_err)?
        .iter()
        .map(ParameterTarget::label)
        .collect())
}

#[pyfunction]
fn all_parameter_targets(param_path: String) -> PyResult<Vec<String>> {
    let params = Gfn2Parameters::from_file(&param_path).map_err(to_py_err)?;
    Ok(params
        .all_parameter_targets()
        .iter()
        .map(ParameterTarget::label)
        .collect())
}

/// **EXPERIMENTAL** NN-xTB molecular single point with a trained `.gfn2nn`
/// model (written by the `nn_train` binary, also read by `nn_eval` and the
/// `gfn2_rs --nn-weights` CLI flag).
///
/// The model overlays the GFN2 parameters per geometry and the SCC runs on that
/// overlay; `compute_gradient=True` adds the exact analytic gradient of the NN
/// potential-energy surface. Molecular systems only - there is no cell/pbc
/// argument, and periodic input is not supported.
///
/// `nn_fallback=True` (the default) arms the out-of-domain guard: when the
/// network looks out of its trained domain (head saturation at/above 0.9 of the
/// clamp bound, an overlay the physical floors reject, or an SCC that only
/// converges without the shift), the learned correction is REJECTED and the
/// returned numbers are plain GFN2, flagged by `used_fallback` /
/// `fallback_reason`. Those triggers are PROXIES for out-of-domain input, not a
/// guarantee that GFN2 is the more accurate answer. `nn_fallback=False`
/// restores the strict behaviour, where a saturated head is an exception.
///
/// Returns a dict with `energy` (Eh), `baseline_energy` (plain GFN2, Eh),
/// `atomic_charges`, `used_fallback` (bool), `fallback_reason` (str, empty
/// unless `used_fallback`), `head_saturation` (float, fraction of the clamp
/// bound), and - when requested - `gradient` (N x 3, Eh/bohr).
#[pyfunction]
#[pyo3(signature = (
    numbers,
    positions,
    nn_weights_path,
    charge = 0.0,
    unpaired_electrons = None,
    unit = "angstrom",
    compute_gradient = false,
    param_path = None,
    nn_fallback = true
))]
#[allow(clippy::too_many_arguments)]
fn nn_single_point<'py>(
    py: Python<'py>,
    numbers: Vec<u8>,
    positions: Vec<Vec<f64>>,
    nn_weights_path: &str,
    charge: f64,
    unpaired_electrons: Option<usize>,
    unit: &str,
    compute_gradient: bool,
    param_path: Option<String>,
    nn_fallback: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let mut calc = load_nn_model(nn_weights_path)?;
    // `param_path` selects the GFN2 baseline the overlay shifts (and the
    // `baseline_energy` reference); omitted, it resolves the usual way.
    if let Some(path) = param_path
        .as_deref()
        .map(str::trim)
        .filter(|path| !path.is_empty())
    {
        calc.base = Gfn2Parameters::load(Some(path)).map_err(to_py_err)?;
    }
    let system = build_system(numbers, positions, None, None, unit)?;
    let mut options = ElectronicOptions::default();
    options.charge = charge;
    options.unpaired_electrons = unpaired_electrons;
    let template = Gfn2PbcModel::new(calc.base.clone());

    let policy = NnFallbackPolicy::from_enabled(nn_fallback);
    let eval = calc
        .evaluate_with_fallback(&system, &template, &options, &policy)
        .map_err(to_py_err)?;
    let baseline =
        run_electronic_core(&system, &template, options.clone()).map_err(to_py_err)?;

    let out = PyDict::new(py);
    out.set_item("energy", eval.electronic.total_free)?;
    out.set_item("baseline_energy", baseline.total_free)?;
    out.set_item("atomic_charges", eval.electronic.atomic_charges.clone())?;
    out.set_item("used_fallback", eval.used_fallback)?;
    out.set_item("fallback_reason", eval.fallback_reason.clone())?;
    out.set_item("head_saturation", eval.saturation_fraction())?;
    if compute_gradient {
        let grad_options = NativeAnalyticGradientOptions {
            electronic: options.clone(),
            include_repulsion: true,
            include_scc: true,
            include_d4: options.enable_d4,
            include_aes: options.enable_aes_scf,
            scf_tolerance_cap: 1.0e-10,
            compute_stress: false,
        };
        let gradient = calc
            .gradient(&system, &template, &options, &eval, &grad_options)
            .map_err(to_py_err)?;
        let rows: Vec<[f64; 3]> = gradient.iter().map(|g| [g.x, g.y, g.z]).collect();
        out.set_item("gradient", rows)?;
    }
    Ok(out)
}

/// Load a trained model, naming the file and where models come from when it
/// cannot be opened.
///
/// The bare `std::io` error is "the system cannot find the file specified" with
/// no path in it, which is the least useful thing to hand someone who typed a
/// relative path from the wrong directory — much the commonest way to get here,
/// because `nn_weights_path=` resolves against the working directory and the
/// documented spelling (`models/...`) only works from a checkout or an unpacked
/// release archive. The CLI already wraps this error; the Python entry points
/// did not.
fn load_nn_model(path: &str) -> PyResult<crate::nn::calculator::NnCalculator> {
    load_nn_calculator(std::path::Path::new(path)).map_err(|err| {
        to_py_err(Gfn2Error::InvalidInput(format!(
            "cannot load the trained NN-xTB model {path}: {err}. The path is resolved \
             against the current working directory; gfn2_rs.bundled_model_path() returns \
             an absolute path to the model that ships inside this package."
        )))
    })
}

/// A trained NN-xTB model held open across calls, and the two capabilities the
/// Rust library has on the NN path that [`nn_single_point`] does not expose.
///
/// Why a class rather than more free functions. `nn_single_point` reparses the
/// `.gfn2nn` file on every call, which is fine for one energy and wasteful for
/// a Hessian or a trajectory; holding the model open also makes it obvious that
/// several results came from the SAME weights.
///
/// **What is here, and what is not.** `hessian` and `export_molden` mirror
/// `gfn2_rs --nn-weights --freq` and `--molden` exactly, including the SCC
/// tightening the Hessian needs. TDA and excited-state gradients are NOT here:
/// the library refuses them on an NN-overlaid density (see
/// `cli::main_cli::reject_unsupported_nn_combination`), so there is no
/// capability to bind — a Python wrapper would have to invent one.
///
/// Molecular systems only, matching every other NN entry point.
#[pyclass(name = "NnCalculator")]
pub struct PyNnCalculator {
    calc: crate::nn::calculator::NnCalculator,
    template: Gfn2PbcModel,
    nn_fallback: bool,
    weights_path: String,
}

impl PyNnCalculator {
    /// Build the system and converge the overlaid evaluation, exactly the way
    /// `run_nn_single_point_cli` does.
    ///
    /// `tighten` reproduces the CLI's Hessian preparation: the analytic NN
    /// Hessian is differentiated about `eval`, so a loosely converged reference
    /// puts its own SCC error into the second derivatives. Getting this wrong
    /// would not raise — it would return slightly wrong frequencies — so it is
    /// applied here rather than left to the caller.
    fn evaluate(
        &self,
        numbers: Vec<u8>,
        positions: Vec<Vec<f64>>,
        charge: f64,
        unpaired_electrons: Option<usize>,
        unit: &str,
        tighten: bool,
    ) -> PyResult<(
        PeriodicSystem,
        ElectronicOptions,
        crate::nn::calculator::NnEvaluation,
    )> {
        let system = build_system(numbers, positions, None, None, unit)?;
        let mut options = ElectronicOptions::default();
        options.charge = charge;
        options.unpaired_electrons = unpaired_electrons;
        if tighten {
            options.charge_tolerance = options.charge_tolerance.min(1.0e-10);
            options.final_polish_iterations = options.final_polish_iterations.max(40);
        }
        let policy = NnFallbackPolicy::from_enabled(self.nn_fallback);
        let eval = self
            .calc
            .evaluate_with_fallback(&system, &self.template, &options, &policy)
            .map_err(to_py_err)?;
        Ok((system, options, eval))
    }
}

#[pymethods]
impl PyNnCalculator {
    /// Load a trained `.gfn2nn` model.
    ///
    /// `param_path` selects the GFN2 baseline the learned shift is applied to;
    /// omitted, it resolves the usual way (`GFN2_XTB_PARAM`, then the compiled-in
    /// parameters). `nn_fallback` arms the out-of-domain guard described on
    /// `nn_single_point`.
    #[new]
    #[pyo3(signature = (nn_weights_path, param_path = None, nn_fallback = true))]
    fn new(nn_weights_path: &str, param_path: Option<String>, nn_fallback: bool) -> PyResult<Self> {
        let mut calc = load_nn_model(nn_weights_path)?;
        if let Some(path) = param_path
            .as_deref()
            .map(str::trim)
            .filter(|path| !path.is_empty())
        {
            calc.base = Gfn2Parameters::load(Some(path)).map_err(to_py_err)?;
        }
        let template = Gfn2PbcModel::new(calc.base.clone());
        Ok(Self {
            calc,
            template,
            nn_fallback,
            weights_path: nn_weights_path.to_string(),
        })
    }

    /// Path of the model this calculator was loaded from.
    #[getter]
    fn weights_path(&self) -> &str {
        &self.weights_path
    }

    /// The **fully analytic** Hessian of the NN-xTB surface, `Eh/bohr^2`.
    ///
    /// This is the fixed-parameter CPHF Hessian at the overlaid parameters plus
    /// the parameter-response correction blocks — the same object the trainer's
    /// frequency loss runs on, verified against the semi-numerical route to
    /// 9.757e-9 on a scale of 4.055e-3. There is no finite-difference or
    /// semi-numerical NN route: `hessian_mode` has no counterpart here.
    ///
    /// On a fallback evaluation the result is bit-for-bit the plain-GFN2
    /// analytic Hessian, and `used_fallback` says so.
    #[pyo3(signature = (
        numbers,
        positions,
        charge = 0.0,
        unpaired_electrons = None,
        unit = "angstrom"
    ))]
    fn hessian(
        &self,
        numbers: Vec<u8>,
        positions: Vec<Vec<f64>>,
        charge: f64,
        unpaired_electrons: Option<usize>,
        unit: &str,
    ) -> PyResult<PyNnHessianResult> {
        let (system, options, eval) =
            self.evaluate(numbers, positions, charge, unpaired_electrons, unit, true)?;
        let hessian = crate::nn::hessian_analytic::analytic_hessian(
            &self.calc,
            &system,
            &self.template,
            &options,
            &eval,
        )
        .map_err(to_py_err)?;
        Ok(PyNnHessianResult {
            hessian,
            energy_hartree: eval.electronic.total_free,
            used_fallback: eval.used_fallback,
            fallback_reason: eval.fallback_reason.clone(),
            head_saturation: eval.saturation_fraction(),
        })
    }

    /// Write the overlaid single point as a Molden file; returns `path`.
    ///
    /// The exported basis carries the LEARNED `shell.exp` shift, so the file is
    /// consistent with the NN energy rather than with plain GFN2.
    ///
    /// Closed shell only. On the plain path an open-shell export is refused
    /// because `uhf` turns spin polarization on and the exporter cannot recover
    /// separate alpha/beta spatial orbitals; here `uhf` enters the network as a
    /// global feature instead and never sets `spinpol`, so that guard cannot
    /// fire — which would let an unvalidated two-channel export through. Hence
    /// the explicit refusal, matching `gfn2_rs --nn-weights --molden`.
    #[pyo3(signature = (
        path,
        numbers,
        positions,
        charge = 0.0,
        unpaired_electrons = None,
        unit = "angstrom"
    ))]
    fn export_molden(
        &self,
        path: &str,
        numbers: Vec<u8>,
        positions: Vec<Vec<f64>>,
        charge: f64,
        unpaired_electrons: Option<usize>,
        unit: &str,
    ) -> PyResult<String> {
        if unpaired_electrons.unwrap_or(0) > 0 {
            return Err(to_py_err(Gfn2Error::InvalidInput(format!(
                "NN-xTB Molden export is closed-shell only (unpaired_electrons = {}). \
                 Unlike the plain-GFN2 export this is not a spin-polarization guard that \
                 can be switched off: the NN path never enables spin polarization, so an \
                 open-shell request would produce a two-channel file this path has never \
                 been validated to write. Export without the NN weights instead.",
                unpaired_electrons.unwrap_or(0)
            ))));
        }
        let (system, _options, eval) =
            self.evaluate(numbers, positions, charge, unpaired_electrons, unit, false)?;
        write_molden(&system, &eval.electronic, path).map_err(to_py_err)?;
        Ok(path.to_string())
    }
}

/// Result of [`PyNnCalculator::hessian`].
#[pyclass(name = "NnHessianResult")]
#[derive(Clone, Debug)]
pub struct PyNnHessianResult {
    hessian: Matrix,
    energy_hartree: f64,
    used_fallback: bool,
    fallback_reason: String,
    head_saturation: f64,
}

#[pymethods]
impl PyNnHessianResult {
    #[getter]
    fn hessian_hartree_per_bohr2(&self) -> Vec<Vec<f64>> {
        matrix_to_rows(&self.hessian, 1.0)
    }

    #[getter]
    fn hessian_ev_per_angstrom2(&self) -> Vec<Vec<f64>> {
        matrix_to_rows(&self.hessian, HESSIAN_HARTREE_PER_BOHR2_TO_EV_PER_ANGSTROM2)
    }

    /// `3N`, the side of the square matrix.
    #[getter]
    fn dimension(&self) -> usize {
        self.hessian.rows()
    }

    /// Total free energy of the evaluation this Hessian was differentiated
    /// about, so a caller can check it is the geometry they meant.
    #[getter]
    fn energy_hartree(&self) -> f64 {
        self.energy_hartree
    }

    #[getter]
    fn used_fallback(&self) -> bool {
        self.used_fallback
    }

    #[getter]
    fn fallback_reason(&self) -> &str {
        &self.fallback_reason
    }

    #[getter]
    fn head_saturation(&self) -> f64 {
        self.head_saturation
    }

    /// Which surface the matrix belongs to, spelled the way the CLI's
    /// `nn_hessian_source` line spells it.
    #[getter]
    fn source(&self) -> &'static str {
        if self.used_fallback {
            "plain-gfn2-analytic-fallback"
        } else {
            "exact-nn-pes-analytic-cphf-plus-parameter-response"
        }
    }
}

#[pyfunction]
fn profile_enabled() -> bool {
    crate::profile::enabled()
}

#[pyfunction]
fn report_profile() {
    crate::profile::report();
}

/// Console entry point for the `gfn2-rs` command.
///
/// `args` is the argument list without argv[0]; the return value is the exit
/// code the caller should raise as `SystemExit`. Like the cargo-built binary
/// this may print to stdout/stderr.
#[pyfunction]
fn cli_gfn2_rs(args: Vec<String>) -> i32 {
    crate::cli::main_cli::cli_main(&args)
}

/// Console entry point for the `gfn2-nn-train` command.
///
/// `args` is the argument list without argv[0]; the return value is the exit
/// code the caller should raise as `SystemExit`. Like the cargo-built binary
/// this may print to stdout/stderr.
#[pyfunction]
fn cli_nn_train(args: Vec<String>) -> i32 {
    crate::cli::nn_train_cli::cli_main(&args)
}

/// Console entry point for the `gfn2-nn-eval` command.
///
/// `args` is the argument list without argv[0]; the return value is the exit
/// code the caller should raise as `SystemExit`. Like the cargo-built binary
/// this may print to stdout/stderr.
#[pyfunction]
fn cli_nn_eval(args: Vec<String>) -> i32 {
    crate::cli::nn_eval_cli::cli_main(&args)
}

/// Every licence and attribution notice that applies to this extension
/// module, as one string: this project's GPL-3.0-or-later licence, the
/// verbatim upstream notices of the embedded third-party data (xtb, tblite,
/// dftd4, multicharge, mctc-lib), the provenance record, the per-crate
/// notices of the statically linked Rust crates, and the full licence texts.
/// The same documents ship in the wheel's `dist-info/licenses/`; this
/// accessor exists so a copied `.pyd`/`.so` can still reproduce them.
#[pyfunction]
fn third_party_licenses() -> String {
    crate::licenses::third_party_licenses()
}

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyGfn2NativeCalculator>()?;
    m.add_class::<PyCalculationResult>()?;
    m.add_class::<PyTdaState>()?;
    m.add_class::<PyTdaResult>()?;
    m.add_class::<PyTdGradientResult>()?;
    m.add_class::<PyHessianResult>()?;
    m.add_class::<PyThirdDerivativeResult>()?;
    m.add_class::<PyParameterVector>()?;
    m.add_class::<PyNnCalculator>()?;
    m.add_class::<PyNnHessianResult>()?;
    m.add_function(pyo3::wrap_pyfunction!(parameter_targets_for_elements, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(all_parameter_targets, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(nn_single_point, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(profile_enabled, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(report_profile, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(cli_gfn2_rs, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(cli_nn_train, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(cli_nn_eval, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(third_party_licenses, m)?)?;
    m.add("HARTREE_TO_EV", HARTREE_TO_EV)?;
    m.add("BOHR_TO_ANGSTROM", BOHR_TO_ANGSTROM)?;
    m.add("ANGSTROM_TO_BOHR", ANGSTROM_TO_BOHR)?;
    m.add(
        "FORCE_HARTREE_PER_BOHR_TO_EV_PER_ANGSTROM",
        FORCE_HARTREE_PER_BOHR_TO_EV_PER_ANGSTROM,
    )?;
    m.add(
        "STRESS_HARTREE_PER_BOHR3_TO_EV_PER_ANGSTROM3",
        STRESS_HARTREE_PER_BOHR3_TO_EV_PER_ANGSTROM3,
    )?;
    m.add(
        "HESSIAN_HARTREE_PER_BOHR2_TO_EV_PER_ANGSTROM2",
        HESSIAN_HARTREE_PER_BOHR2_TO_EV_PER_ANGSTROM2,
    )?;
    m.add(
        "THIRD_DERIVATIVE_HARTREE_PER_BOHR3_TO_EV_PER_ANGSTROM3",
        THIRD_DERIVATIVE_HARTREE_PER_BOHR3_TO_EV_PER_ANGSTROM3,
    )?;
    Ok(())
}

fn build_system(
    numbers: Vec<u8>,
    positions: Vec<Vec<f64>>,
    cell: Option<Vec<Vec<f64>>>,
    pbc: Option<Vec<bool>>,
    unit: &str,
) -> PyResult<PeriodicSystem> {
    if numbers.len() != positions.len() {
        return Err(PyValueError::new_err(format!(
            "numbers has length {}, positions has length {}",
            numbers.len(),
            positions.len()
        )));
    }
    let scale = input_length_scale_to_bohr(unit)?;
    let mut atoms = Vec::with_capacity(numbers.len());
    for (idx, (z, row)) in numbers.into_iter().zip(positions.into_iter()).enumerate() {
        if !(1..=86).contains(&z) {
            return Err(PyValueError::new_err(format!(
                "atomic number at index {idx} is outside supported H..Rn range: {z}"
            )));
        }
        let pos = vec3_from_row(&row, &format!("positions[{idx}]"))? * scale;
        atoms.push(Atom { z, position: pos });
    }

    let periodic = normalize_pbc(pbc, cell.is_some())?;
    let lattice = if periodic.iter().any(|&x| x) {
        let cell_rows =
            cell.ok_or_else(|| PyValueError::new_err("periodic calculation needs a 3x3 cell"))?;
        Some(lattice_from_rows(cell_rows, periodic, scale)?)
    } else {
        None
    };
    Ok(PeriodicSystem::new(atoms, lattice))
}

fn input_length_scale_to_bohr(unit: &str) -> PyResult<f64> {
    match unit.trim().to_ascii_lowercase().as_str() {
        "angstrom" | "angstroms" | "ang" | "a" | "\u{00e5}" | "\u{212b}" => Ok(ANGSTROM_TO_BOHR),
        "bohr" | "bohrs" | "au" | "a.u." => Ok(1.0),
        other => Err(PyValueError::new_err(format!(
            "unsupported length unit '{other}', expected 'angstrom' or 'bohr'"
        ))),
    }
}

fn normalize_pbc(pbc: Option<Vec<bool>>, cell_present: bool) -> PyResult<[bool; 3]> {
    match pbc {
        Some(v) => {
            if v.len() != 3 {
                return Err(PyValueError::new_err(format!(
                    "pbc must have length 3, got {}",
                    v.len()
                )));
            }
            Ok([v[0], v[1], v[2]])
        }
        None if cell_present => Ok([true, true, true]),
        None => Ok([false, false, false]),
    }
}

fn lattice_from_rows(rows: Vec<Vec<f64>>, periodic: [bool; 3], scale: f64) -> PyResult<Lattice> {
    if rows.len() != 3 {
        return Err(PyValueError::new_err(format!(
            "cell must have 3 rows, got {}",
            rows.len()
        )));
    }
    let a = vec3_from_row(&rows[0], "cell[0]")? * scale;
    let b = vec3_from_row(&rows[1], "cell[1]")? * scale;
    let c = vec3_from_row(&rows[2], "cell[2]")? * scale;
    Lattice::new(Mat3::from_columns(a, b, c), periodic).map_err(to_py_err)
}

fn vec3_from_row(row: &[f64], label: &str) -> PyResult<Vec3> {
    if row.len() != 3 {
        return Err(PyValueError::new_err(format!(
            "{label} must have length 3, got {}",
            row.len()
        )));
    }
    let v = Vec3::new(row[0], row[1], row[2]);
    if !v.x.is_finite() || !v.y.is_finite() || !v.z.is_finite() {
        return Err(PyValueError::new_err(format!(
            "{label} contains a non-finite value"
        )));
    }
    Ok(v)
}

fn vec3_to_tuples(values: &[Vec3]) -> Vec<(f64, f64, f64)> {
    values.iter().map(|v| (v.x, v.y, v.z)).collect()
}

fn mat3_to_rows(values: [[f64; 3]; 3]) -> Vec<(f64, f64, f64)> {
    values.iter().map(|row| (row[0], row[1], row[2])).collect()
}

fn vec3_to_tuple(value: Vec3) -> (f64, f64, f64) {
    (value.x, value.y, value.z)
}

fn matrix_to_rows(matrix: &Matrix, scale: f64) -> Vec<Vec<f64>> {
    (0..matrix.rows())
        .map(|i| (0..matrix.cols()).map(|j| matrix[(i, j)] * scale).collect())
        .collect()
}

fn scale_stress(mut values: [[f64; 3]; 3], scale: f64) -> [[f64; 3]; 3] {
    for row in &mut values {
        for value in row {
            *value *= scale;
        }
    }
    values
}

fn normalize_kgrid(kgrid: Option<Vec<usize>>) -> PyResult<Option<[usize; 3]>> {
    let Some(values) = kgrid else {
        return Ok(None);
    };
    if values.len() != 3 {
        return Err(PyValueError::new_err(format!(
            "kgrid must have length 3, got {}",
            values.len()
        )));
    }
    if values.contains(&0) {
        return Err(PyValueError::new_err("kgrid entries must be positive"));
    }
    Ok(Some([values[0], values[1], values[2]]))
}

fn resolve_py_unpaired(uhf: Option<usize>, multiplicity: Option<usize>) -> PyResult<Option<usize>> {
    let from_mult = match multiplicity {
        Some(0) => return Err(PyValueError::new_err("multiplicity must be >= 1")),
        Some(mult) => Some(mult - 1),
        None => None,
    };
    match (uhf, from_mult) {
        (Some(a), Some(b)) if a != b => Err(PyValueError::new_err(format!(
            "conflicting spin settings: uhf={a}, multiplicity={} implies uhf={b}",
            multiplicity.unwrap()
        ))),
        (Some(a), _) => Ok(Some(a)),
        (_, Some(b)) => Ok(Some(b)),
        _ => Ok(None),
    }
}

fn build_spin_polarization(
    spin_polarized: bool,
    spin_param_path: Option<&str>,
) -> PyResult<SpinPolarizationOptions> {
    if spin_polarized || spin_param_path.is_some() {
        // Since v0.5.0 the spGFN2 spin constants ship with the crate
        // (data/param_spin_gfn2.txt), so `spin_polarized=True` is self-contained.
        // Resolution order: spin_param_path > GFN2_SPIN_PARAM > bundled.
        Ok(SpinPolarizationOptions {
            enabled: true,
            parameters: SpinPolarizationParameters::load(spin_param_path).map_err(to_py_err)?,
        })
    } else {
        Ok(SpinPolarizationOptions::default())
    }
}

fn parse_charged_pbc(value: &str) -> PyResult<ChargedCellTreatment> {
    match value.trim().to_ascii_lowercase().as_str() {
        "reject" | "error" | "neutral-only" => Ok(ChargedCellTreatment::Reject),
        "background" | "neutralizing-background" | "uniform-background" => {
            Ok(ChargedCellTreatment::UniformNeutralizingBackground)
        }
        other => Err(PyValueError::new_err(format!(
            "invalid charged_pbc value '{other}', expected 'reject' or 'background'"
        ))),
    }
}

fn parse_ewald_boundary(value: &str) -> PyResult<ElectrostaticBoundary> {
    match value.trim().to_ascii_lowercase().as_str() {
        "conducting" | "tin-foil" | "tinfoil" => Ok(ElectrostaticBoundary::Conducting),
        "vacuum" | "vacuum-sphere" | "spherical" => Ok(ElectrostaticBoundary::VacuumSphere),
        other => Err(PyValueError::new_err(format!(
            "invalid ewald_boundary value '{other}', expected 'conducting' or 'vacuum'"
        ))),
    }
}

fn parse_tda_spin_adaptation(value: &str) -> PyResult<TdaSpinAdaptation> {
    TdaSpinAdaptation::from_str(value).map_err(to_py_err)
}

/// The `hessian_mode` keyword spellings and the mode each one selects. Both
/// `parse_hessian_mode` and `hessian_mode_label` read this table, so the
/// keyword the caller passes and the `HessianResult.mode_used` reported back
/// cannot drift apart.
const HESSIAN_MODES: [(&str, crate::hessian::HessianMode); 3] = [
    ("analytic", crate::hessian::HessianMode::Analytic),
    ("semi-numerical", crate::hessian::HessianMode::SemiNumerical),
    ("fd", crate::hessian::HessianMode::FiniteDifference),
];

fn parse_hessian_mode(value: Option<&str>) -> PyResult<crate::hessian::HessianMode> {
    let requested = value.unwrap_or("analytic").to_ascii_lowercase();
    HESSIAN_MODES
        .iter()
        .find(|(name, _)| *name == requested)
        .map(|(_, mode)| *mode)
        .ok_or_else(|| {
            let names: Vec<&str> = HESSIAN_MODES.iter().map(|(name, _)| *name).collect();
            // "a, b or c", matching the CLI's --hessian-mode error wording.
            let expected = match names.split_last() {
                Some((last, head)) if !head.is_empty() => format!("{} or {last}", head.join(", ")),
                _ => names.join(", "),
            };
            PyValueError::new_err(format!(
                "unknown hessian_mode `{requested}` (expected {expected})"
            ))
        })
}

/// Inverse of [`parse_hessian_mode`]: the keyword spelling of a mode that ran.
fn hessian_mode_label(mode: crate::hessian::HessianMode) -> &'static str {
    HESSIAN_MODES
        .iter()
        .find(|(_, candidate)| *candidate == mode)
        .map(|(name, _)| *name)
        .expect("every HessianMode has a hessian_mode keyword spelling")
}

fn positive_finite_py(value: f64, name: &str) -> PyResult<f64> {
    if !(value.is_finite() && value > 0.0) {
        return Err(PyValueError::new_err(format!(
            "{name} must be positive and finite"
        )));
    }
    Ok(value)
}

fn positive_py(value: usize, name: &str) -> PyResult<usize> {
    if value == 0 {
        return Err(PyValueError::new_err(format!("{name} must be positive")));
    }
    Ok(value)
}

/// Build the TD-GFN2/TDA solver settings from the validated Python kwargs.
fn build_tda_options(
    n_states: usize,
    spin_adaptation: TdaSpinAdaptation,
    davidson_tol: f64,
    max_davidson_iter: usize,
    guess_multiplier: usize,
) -> PyResult<TdaOptions> {
    Ok(TdaOptions {
        n_states,
        n_guess_multiplier: positive_py(guess_multiplier, "guess_multiplier")?,
        davidson_tol: positive_finite_py(davidson_tol, "davidson_tol")?,
        max_davidson_iter: positive_py(max_davidson_iter, "max_davidson_iter")?,
        spin_adaptation,
    })
}

/// Build the CPHF / Z-vector solver settings; `fallback_tol` is used when the
/// caller leaves `cphf_tol` unset.
fn build_cphf_options(
    cphf_tol: Option<f64>,
    cphf_max_iter: usize,
    fallback_tol: f64,
) -> PyResult<CphfOptions> {
    Ok(CphfOptions {
        tol: match cphf_tol {
            Some(value) => positive_finite_py(value, "cphf_tol")?,
            None => fallback_tol,
        },
        max_iter: positive_py(cphf_max_iter, "cphf_max_iter")?,
    })
}

fn td_reference_label(
    electronic: &ElectronicResult,
    kpoint_tda: bool,
    spin_adaptation: TdaSpinAdaptation,
) -> String {
    let closed_shell = is_closed_shell(electronic);
    let reference_multiplicity = electronic.unpaired_electrons + 1;
    match (kpoint_tda, closed_shell, spin_adaptation) {
        (true, true, TdaSpinAdaptation::SpinConserving) => "closed-shell-kpoint-bloch".to_string(),
        (true, true, TdaSpinAdaptation::Singlet) => "closed-shell-kpoint-bloch-singlet".to_string(),
        (true, true, TdaSpinAdaptation::Triplet) => "closed-shell-kpoint-bloch-triplet".to_string(),
        (true, true, TdaSpinAdaptation::Multiplicity(m)) => {
            format!("closed-shell-kpoint-bloch-multiplicity-{m}")
        }
        (true, false, TdaSpinAdaptation::SpinConserving) => {
            "open-shell-kpoint-spin-conserving".to_string()
        }
        (true, false, TdaSpinAdaptation::Singlet) => {
            "open-shell-kpoint-spin-adapted-singlet".to_string()
        }
        (true, false, TdaSpinAdaptation::Triplet) => {
            "open-shell-kpoint-spin-adapted-triplet".to_string()
        }
        (true, false, TdaSpinAdaptation::Multiplicity(m)) if m == reference_multiplicity => {
            format!("open-shell-kpoint-spin-conserving-multiplicity-{m}")
        }
        (true, false, TdaSpinAdaptation::Multiplicity(m)) => {
            format!("open-shell-kpoint-spin-adapted-multiplicity-{m}")
        }
        (false, true, TdaSpinAdaptation::SpinConserving) => {
            "closed-shell-gamma-davidson".to_string()
        }
        (false, true, TdaSpinAdaptation::Singlet) => {
            "closed-shell-gamma-davidson-singlet".to_string()
        }
        (false, true, TdaSpinAdaptation::Triplet) => {
            "closed-shell-gamma-davidson-triplet".to_string()
        }
        (false, true, TdaSpinAdaptation::Multiplicity(m)) => {
            format!("closed-shell-gamma-davidson-multiplicity-{m}")
        }
        (false, false, TdaSpinAdaptation::SpinConserving) => {
            "open-shell-gamma-spin-conserving".to_string()
        }
        (false, false, TdaSpinAdaptation::Singlet) => {
            "open-shell-gamma-spin-adapted-singlet".to_string()
        }
        (false, false, TdaSpinAdaptation::Triplet) => {
            "open-shell-gamma-spin-adapted-triplet".to_string()
        }
        (false, false, TdaSpinAdaptation::Multiplicity(m)) if m == reference_multiplicity => {
            format!("open-shell-gamma-spin-conserving-multiplicity-{m}")
        }
        (false, false, TdaSpinAdaptation::Multiplicity(m)) => {
            format!("open-shell-gamma-spin-adapted-multiplicity-{m}")
        }
    }
}

fn is_closed_shell(electronic: &ElectronicResult) -> bool {
    electronic.unpaired_electrons == 0
        && electronic
            .alpha_occupations
            .iter()
            .zip(electronic.beta_occupations.iter())
            .all(|(&a, &b)| (a - b).abs() <= 1.0e-8)
}

fn to_py_err(err: Gfn2Error) -> PyErr {
    PyValueError::new_err(err.to_string())
}
