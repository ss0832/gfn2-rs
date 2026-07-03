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
use crate::multipole::AtomicMultipole;
use crate::native_gradient::{native_analytic_gradient, NativeAnalyticGradientOptions};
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
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use std::str::FromStr;

const HARTREE_TO_EV: f64 = 27.211_386_245_988;
const BOHR_TO_ANGSTROM: f64 = 1.0 / ANGSTROM_TO_BOHR;
const FORCE_HARTREE_PER_BOHR_TO_EV_PER_ANGSTROM: f64 = HARTREE_TO_EV / BOHR_TO_ANGSTROM;
const STRESS_HARTREE_PER_BOHR3_TO_EV_PER_ANGSTROM3: f64 =
    HARTREE_TO_EV / (BOHR_TO_ANGSTROM * BOHR_TO_ANGSTROM * BOHR_TO_ANGSTROM);
const HESSIAN_HARTREE_PER_BOHR2_TO_EV_PER_ANGSTROM2: f64 =
    HARTREE_TO_EV / (BOHR_TO_ANGSTROM * BOHR_TO_ANGSTROM);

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
        param_path,
        charge = 0.0,
        uhf = None,
        multiplicity = None,
        spin_polarized = false,
        spin_param_path = None,
        max_scf = 200,
        scf_tol = 1.0e-8,
        mix = 0.35,
        scf_adaptive_mixing = true,
        scf_min_mixing = 0.05,
        scf_max_mixing = 0.50,
        scf_diis = true,
        scf_diis_start = 2,
        scf_diis_size = 12,
        scf_diis_period = 1,
        scf_diis_restart_factor = 6.0,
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
        experimental_corrections = false
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        param_path: String,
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
    ) -> PyResult<Self> {
        let params = Gfn2Parameters::from_file(&param_path).map_err(to_py_err)?;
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

        if compute_gradient {
            let mut options = NativeAnalyticGradientOptions::default();
            options.electronic = self.electronic_options_for_call();
            options.electronic.final_polish_iterations = self.gradient_polish;
            options.scf_tolerance_cap = self.gradient_scf_tol;
            options.compute_stress = compute_stress;
            let result =
                native_analytic_gradient(&system, &self.model, options).map_err(to_py_err)?;
            self.store_scf_state(&result.electronic_result);
            Ok(PyCalculationResult::from_gradient_result(result))
        } else {
            let result =
                run_electronic_core(&system, &self.model, self.electronic_options_for_call())
                    .map_err(to_py_err)?;
            self.store_scf_state(&result);
            Ok(PyCalculationResult::from_electronic_result(result))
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
        wrap = false
    ))]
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
    ) -> PyResult<PyTdaResult> {
        if n_states == 0 {
            return Err(PyValueError::new_err("n_states must be positive"));
        }
        let spin_adaptation = parse_tda_spin_adaptation(spin_adaptation)?;
        let mut system = build_system(numbers, positions, cell, pbc, unit)?;
        if wrap {
            system.wrap_positions();
        }
        let options = self.electronic_options_for_call();
        let electronic =
            run_electronic_core(&system, &self.model, options.clone()).map_err(to_py_err)?;
        self.store_scf_state(&electronic);
        let tda_options = TdaOptions {
            n_states,
            spin_adaptation,
            ..TdaOptions::default()
        };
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
        wrap = false
    ))]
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
    ) -> PyResult<PyTdGradientResult> {
        if state == 0 {
            return Err(PyValueError::new_err(
                "state is 1-based and must be positive",
            ));
        }
        let spin_adaptation = parse_tda_spin_adaptation(spin_adaptation)?;
        let n_states = n_states.unwrap_or(state).max(state);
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
                tda: TdaOptions {
                    n_states,
                    spin_adaptation,
                    ..TdaOptions::default()
                },
                cphf: CphfOptions {
                    tol: self.gradient_scf_tol.max(1.0e-10),
                    max_iter: 200,
                },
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
        wrap = false
    ))]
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
    ) -> PyResult<PyHessianResult> {
        let mut system = build_system(numbers, positions, cell, pbc, unit)?;
        if wrap {
            system.wrap_positions();
        }
        let electronic_options = self.electronic_options_for_call();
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
                finite_difference_step: 1.0e-4,
                electronic_options: Some(electronic_options),
            },
        )
        .map_err(to_py_err)?;
        Ok(PyHessianResult::from_hessian_result(result))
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
        ]
        .into_iter()
        .map(|(name, value)| (name.to_string(), value * scale))
        .collect()
    }

    fn from_gradient_result(result: crate::native_gradient::NativeAnalyticGradientResult) -> Self {
        let electronic = &result.electronic_result;
        Self {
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
        }
    }

    fn from_electronic_result(result: crate::electronic::ElectronicResult) -> Self {
        let natoms = result.atomic_charges.len();
        Self {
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

    #[getter]
    fn stress_hartree_per_bohr3(&self) -> Vec<(f64, f64, f64)> {
        mat3_to_rows(self.stress_hartree_per_bohr3)
    }

    #[getter]
    fn stress_ev_per_angstrom3(&self) -> Vec<(f64, f64, f64)> {
        mat3_to_rows(scale_stress(
            self.stress_hartree_per_bohr3,
            STRESS_HARTREE_PER_BOHR3_TO_EV_PER_ANGSTROM3,
        ))
    }

    /// ASE Voigt order: xx, yy, zz, yz, xz, xy.
    #[getter]
    fn stress_voigt_ev_per_angstrom3(&self) -> (f64, f64, f64, f64, f64, f64) {
        let s = scale_stress(
            self.stress_hartree_per_bohr3,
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

    fn __repr__(&self) -> String {
        format!(
            "HessianResult(size={}x{}, includes_cphf_response={}, includes_direct_pulay={})",
            self.hessian_hartree_per_bohr2.rows(),
            self.hessian_hartree_per_bohr2.cols(),
            self.includes_cphf_response,
            self.includes_direct_pulay
        )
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

#[pyfunction]
fn profile_enabled() -> bool {
    crate::profile::enabled()
}

#[pyfunction]
fn report_profile() {
    crate::profile::report();
}

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyGfn2NativeCalculator>()?;
    m.add_class::<PyCalculationResult>()?;
    m.add_class::<PyTdaState>()?;
    m.add_class::<PyTdaResult>()?;
    m.add_class::<PyTdGradientResult>()?;
    m.add_class::<PyHessianResult>()?;
    m.add_class::<PyParameterVector>()?;
    m.add_function(pyo3::wrap_pyfunction!(parameter_targets_for_elements, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(all_parameter_targets, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(profile_enabled, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(report_profile, m)?)?;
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
    if values.iter().any(|&v| v == 0) {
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
        let path = spin_param_path.ok_or_else(|| {
            PyValueError::new_err(
                "spin_polarized=True requires spin_param_path because spin constants are not bundled",
            )
        })?;
        Ok(SpinPolarizationOptions {
            enabled: true,
            parameters: SpinPolarizationParameters::from_file(path).map_err(to_py_err)?,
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
