# SPDX-License-Identifier: GPL-3.0-or-later
"""ASE interface for the native Rust GFN2-RS implementation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from ase.calculators.calculator import Calculator, all_changes

from . import default_param_path
from ._native import Gfn2NativeCalculator


class GFN2RSCalculator(Calculator):
    """ASE calculator backed by the Rust-native GFN2-RS engine.

    ASE units are used at the Python boundary: Angstrom, eV,
    eV/Angstrom, and eV/Angstrom^3.  Native TD-GFN2 and Hessian features
    are exposed through explicit methods because ASE has no standard property
    names for those workflows.
    """

    implemented_properties = ["energy", "forces", "stress", "charges"]

    default_parameters = {
        "param_path": None,
        "charge": 0.0,
        "uhf": None,
        "multiplicity": None,
        "spin_polarized": False,
        "spin_param_path": None,
        "max_scf": 200,
        "scf_tol": 1.0e-8,
        "mix": 0.35,
        "scf_adaptive_mixing": True,
        "scf_min_mixing": 0.05,
        "scf_max_mixing": 0.50,
        "scf_diis": True,
        "scf_diis_start": 2,
        "scf_diis_size": 12,
        "scf_diis_period": 1,
        "scf_diis_restart_factor": 6.0,
        "scf_broyden": False,
        "scf_broyden_size": 8,
        "level_shift": 0.0,
        "level_shift_decay": 0.5,
        "cutoff": None,
        "repulsion_cutoff": None,
        "scc_cutoff": None,
        "cn_cutoff": None,
        "cn_smoothing": 0.0,
        "integral_cutoff": None,
        "d4_cutoff": None,
        "d4_atm_cutoff": None,
        "d4_cn_cutoff": None,
        "d4_smoothing": -1.0,
        "d4_atm_smoothing": -1.0,
        "aes_cutoff": None,
        "ewald_real_cutoff": None,
        "ewald_accuracy": None,
        "ewald_alpha": None,
        "ewald_recip_cutoff": None,
        "charged_pbc": "reject",
        "ewald_boundary": "conducting",
        "integral_screening": 1.0e-14,
        "electronic_temperature": 300.0,  # GFN2 reference (xtb/tblite) default
        "kgrid": None,
        "kshift": False,
        "nprim": 0,
        "eigen_tol": 1.0e-12,
        "final_polish": 8,
        "gradient_scf_tol": 1.0e-8,
        "gradient_polish": 2,
        "d4_atm_workers": 0,
        "reuse_scf_guess": True,
        "enable_cn_hamiltonian": True,
        "enable_d4": True,
        "enable_d4_atm": True,
        "enable_aes": True,
        # Use SCF-independent EEQ-BC charges as the D4 dispersion charge source
        # (non-periodic only); False keeps the SCF Mulliken charges.
        "d4_eeqbc": False,
        # Experimental range-separated exchange (LC-omega-xTB-style) on top of GFN2.
        "experimental_lc": False,
        "lc_omega": 0.3,
        "lc_exx_sr": 0.0,
        "lc_exx_lr": 1.0,
        "lc_exchange_full": False,
        "lc_one_center_d": "off",
        "lc_diagnostics": False,
        # Experimental parameter-free on-site 4th-order charge term:
        # E4 = (1/4) (C kappa^2/eta) q^4. 0.0 reproduces standard GFN2.
        "fourth_order_coefficient": 0.0,
        # One-switch calibrated experimental-corrections preset (v0.4.4, MOR41-fit
        # uniform optimum): EEQ-BC D4 + LC range-separated exchange (omega=0.05,
        # c_LR=1.0576) + OFX d-only + q4 (C=0.6499). True overrides the individual
        # experimental keywords above; non-PBC molecules only.
        "experimental_corrections": False,
        "wrap": False,
    }

    def __init__(
        self,
        restart: str | None = None,
        label: str | None = None,
        atoms=None,
        **kwargs: Any,
    ) -> None:
        Calculator.__init__(self, restart=restart, label=label, atoms=atoms, **kwargs)
        self._native = self._make_native_calculator()

    def set(self, **kwargs: Any) -> dict[str, Any]:
        changed = Calculator.set(self, **kwargs)
        if changed:
            self._native = self._make_native_calculator()
        return changed

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes) -> None:
        Calculator.calculate(self, atoms, properties, system_changes)
        assert self.atoms is not None

        requested = set(properties)
        payload = self._atoms_payload(self.atoms)
        has_pbc = any(payload["pbc"])
        need_stress = "stress" in requested and has_pbc
        need_forces = "forces" in requested or need_stress

        result = self._native.calculate(
            **payload,
            compute_gradient=need_forces,
            compute_stress=need_stress,
            wrap=bool(self.parameters.wrap),
        )
        self._store_single_point(result, need_forces, need_stress, requested)

    def get_tda(
        self,
        atoms=None,
        *,
        n_states: int = 5,
        spin_adaptation: str = "spin-conserving",
    ):
        """Run TD-GFN2/TDA for the supplied or attached ASE atoms."""

        atoms = self._resolve_atoms(atoms)
        result = self._native.calculate_tda(
            **self._atoms_payload(atoms),
            n_states=int(n_states),
            spin_adaptation=str(spin_adaptation),
            wrap=bool(self.parameters.wrap),
        )
        self.results["tda"] = result
        self.results["excitation_energies"] = np.asarray(
            [state.excitation_energy_ev for state in result.states],
            dtype=float,
        )
        return result

    def get_td_gradient(
        self,
        atoms=None,
        *,
        state: int = 1,
        n_states: int | None = None,
        spin_adaptation: str = "spin-conserving",
        compute_stress: bool | None = None,
    ):
        """Run an analytical TD-GFN2 excited-state gradient."""

        atoms = self._resolve_atoms(atoms)
        if compute_stress is None:
            compute_stress = any(self._atoms_payload(atoms)["pbc"])
        result = self._native.calculate_td_gradient(
            **self._atoms_payload(atoms),
            state=int(state),
            n_states=None if n_states is None else int(n_states),
            spin_adaptation=str(spin_adaptation),
            compute_stress=bool(compute_stress),
            wrap=bool(self.parameters.wrap),
        )
        self.results["td_gradient"] = result
        self.results["td_forces"] = np.asarray(result.forces_ev_per_angstrom, dtype=float)
        self.results["td_gradient_ev_per_angstrom"] = np.asarray(
            result.gradient_ev_per_angstrom,
            dtype=float,
        )
        if compute_stress:
            self.results["td_stress"] = np.asarray(
                result.stress_voigt_ev_per_angstrom3,
                dtype=float,
            )
        return result

    def get_hessian(
        self,
        atoms=None,
        *,
        relaxed: bool = True,
        include_fixed_charge: bool = True,
        include_d4: bool = True,
        include_aes: bool = True,
        include_direct_pulay: bool = True,
    ):
        """Run the native analytical Cartesian Hessian path."""

        atoms = self._resolve_atoms(atoms)
        result = self._native.calculate_hessian(
            **self._atoms_payload(atoms),
            relaxed=bool(relaxed),
            include_fixed_charge=bool(include_fixed_charge),
            include_d4=bool(include_d4),
            include_aes=bool(include_aes),
            include_direct_pulay=bool(include_direct_pulay),
            wrap=bool(self.parameters.wrap),
        )
        self.results["hessian"] = np.asarray(result.hessian_ev_per_angstrom2, dtype=float)
        self.results["hessian_native"] = result
        return result

    def clear_scf_guess(self) -> None:
        """Drop the native SCC warm-start state kept by this calculator."""

        self._native.clear_scf_guess()

    def _make_native_calculator(self) -> Gfn2NativeCalculator:
        p = self.parameters
        param_path = p.param_path or default_param_path()
        kgrid = None if p.kgrid is None else [int(v) for v in p.kgrid]
        return Gfn2NativeCalculator(
            param_path=str(Path(param_path)),
            charge=float(p.charge),
            uhf=None if p.uhf is None else int(p.uhf),
            multiplicity=None if p.multiplicity is None else int(p.multiplicity),
            spin_polarized=bool(p.spin_polarized),
            spin_param_path=None if p.spin_param_path is None else str(Path(p.spin_param_path)),
            max_scf=int(p.max_scf),
            scf_tol=float(p.scf_tol),
            mix=float(p.mix),
            scf_adaptive_mixing=bool(p.scf_adaptive_mixing),
            scf_min_mixing=float(p.scf_min_mixing),
            scf_max_mixing=float(p.scf_max_mixing),
            scf_diis=bool(p.scf_diis),
            scf_diis_start=int(p.scf_diis_start),
            scf_diis_size=int(p.scf_diis_size),
            scf_diis_period=int(p.scf_diis_period),
            scf_diis_restart_factor=float(p.scf_diis_restart_factor),
            scf_broyden=bool(p.scf_broyden),
            scf_broyden_size=int(p.scf_broyden_size),
            level_shift=float(p.level_shift),
            level_shift_decay=float(p.level_shift_decay),
            cutoff=p.cutoff,
            repulsion_cutoff=p.repulsion_cutoff,
            scc_cutoff=p.scc_cutoff,
            cn_cutoff=p.cn_cutoff,
            cn_smoothing=float(p.cn_smoothing),
            integral_cutoff=p.integral_cutoff,
            d4_cutoff=p.d4_cutoff,
            d4_atm_cutoff=p.d4_atm_cutoff,
            d4_cn_cutoff=p.d4_cn_cutoff,
            d4_smoothing=float(p.d4_smoothing),
            d4_atm_smoothing=float(p.d4_atm_smoothing),
            aes_cutoff=p.aes_cutoff,
            ewald_real_cutoff=p.ewald_real_cutoff,
            ewald_accuracy=p.ewald_accuracy,
            ewald_alpha=p.ewald_alpha,
            ewald_recip_cutoff=p.ewald_recip_cutoff,
            charged_pbc=str(p.charged_pbc),
            ewald_boundary=str(p.ewald_boundary),
            integral_screening=float(p.integral_screening),
            electronic_temperature=float(p.electronic_temperature),
            kgrid=kgrid,
            kshift=bool(p.kshift),
            nprim=int(p.nprim),
            eigen_tol=float(p.eigen_tol),
            final_polish=int(p.final_polish),
            gradient_scf_tol=float(p.gradient_scf_tol),
            gradient_polish=int(p.gradient_polish),
            d4_atm_workers=int(p.d4_atm_workers),
            reuse_scf_guess=bool(p.reuse_scf_guess),
            enable_cn_hamiltonian=bool(p.enable_cn_hamiltonian),
            enable_d4=bool(p.enable_d4),
            enable_d4_atm=bool(p.enable_d4_atm),
            d4_eeqbc=bool(p.d4_eeqbc),
            enable_aes=bool(p.enable_aes),
            experimental_lc=bool(p.experimental_lc),
            lc_omega=float(p.lc_omega),
            lc_exx_sr=float(p.lc_exx_sr),
            lc_exx_lr=float(p.lc_exx_lr),
            lc_exchange_full=bool(p.lc_exchange_full),
            lc_one_center_d=str(p.lc_one_center_d),
            lc_diagnostics=bool(p.lc_diagnostics),
            fourth_order_coefficient=float(p.fourth_order_coefficient),
            experimental_corrections=bool(p.experimental_corrections),
        )

    @staticmethod
    def _atoms_payload(atoms) -> dict[str, Any]:
        pbc = np.asarray(atoms.get_pbc(), dtype=bool).tolist()
        has_pbc = any(pbc)
        return {
            "numbers": atoms.get_atomic_numbers().astype(np.uint8).tolist(),
            "positions": np.asarray(atoms.get_positions(), dtype=float).tolist(),
            "cell": np.asarray(atoms.get_cell().array, dtype=float).tolist() if has_pbc else None,
            "pbc": pbc,
            "unit": "angstrom",
        }

    def _resolve_atoms(self, atoms):
        if atoms is not None:
            return atoms
        if self.atoms is None:
            raise RuntimeError("no ASE Atoms object supplied or attached")
        return self.atoms

    def _store_single_point(
        self,
        result,
        need_forces: bool,
        need_stress: bool,
        requested: set[str],
    ) -> None:
        self.results["energy"] = float(result.energy_ev)
        self.results["free_energy"] = self.results["energy"]
        self.results["charges"] = np.asarray(result.charges, dtype=float)
        self.results["native_energy_terms_hartree"] = dict(result.energy_terms_hartree())
        self.results["native_energy_terms_ev"] = dict(result.energy_terms_ev())
        self.results["native_converged"] = bool(result.converged)
        self.results["native_iterations"] = int(result.iterations)
        if need_forces:
            self.results["forces"] = np.asarray(result.forces_ev_per_angstrom, dtype=float)
        if need_stress:
            self.results["stress"] = np.asarray(
                result.stress_voigt_ev_per_angstrom3,
                dtype=float,
            )
        elif "stress" in requested:
            self.results["stress"] = np.zeros(6, dtype=float)
