# SPDX-License-Identifier: GPL-3.0-or-later
"""ASE interface for the native Rust GFN2-RS implementation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from ase.calculators.calculator import Calculator, all_changes

from . import default_param_path
from ._native import (
    FORCE_HARTREE_PER_BOHR_TO_EV_PER_ANGSTROM,
    HARTREE_TO_EV,
    Gfn2NativeCalculator,
    NnCalculator,
    nn_single_point,
)


class GFN2RSCalculator(Calculator):
    """ASE calculator backed by the Rust-native GFN2-RS engine.

    ASE units are used at the Python boundary: Angstrom, eV,
    eV/Angstrom, and eV/Angstrom^3.  Native TD-GFN2 and Hessian features
    are exposed through explicit methods because ASE has no standard property
    names for those workflows.

    GFN2 runs at a finite electronic temperature by default
    (``electronic_temperature=300`` K) and the GFN2-xTB total energy is BY
    DEFINITION the Mermin finite-temperature energy the SCF minimises - the
    smearing term is part of the method, not a thermodynamic correction.
    ``results["energy"]`` (``atoms.get_potential_energy()``) therefore returns
    that GFN2-xTB energy, and ``results["free_energy"]`` is the identical
    number (it is already the force-consistent variational quantity).  The
    informational 0 K extrapolation ``E0 = (F + U)/2`` is kept in
    ``results["energy_extrapolated_0k"]`` only.

    The GFN2-xTB parameter file is optional: ``param_path=...`` wins, then the
    ``GFN2_XTB_PARAM`` environment variable, and otherwise the calculator falls
    back to the parameter file bundled into the native extension.

    Spin-polarized runs are likewise self-contained since v0.5.0:
    ``spin_polarized=True`` (optionally with ``uhf=``/``multiplicity=``) is
    enough, because the spGFN2 spin constants ``W_ll'`` are bundled into the
    native extension as ``data/param_spin_gfn2.txt`` (transcribed from
    ``tblite``'s ``src/tblite/data/spin.f90``, LGPL-3.0-or-later; see
    ``THIRD_PARTY_NOTICES.md``).  ``spin_param_path=...`` still overrides them,
    followed by the ``GFN2_SPIN_PARAM`` environment variable.  The kwarg is
    plumbed straight through to the native calculator (``src/python.rs``).

    ``nn_weights="model.gfn2nn"`` (EXPERIMENTAL) replaces the potential-energy
    surface with NN-xTB: a MACE encoder reads the geometry and predicts shifts
    to the GFN2 parameters, and the SCC runs on the shifted parameters.  It is a
    plain filesystem path; ``gfn2_rs.bundled_model_path()`` returns the trained
    model this release ships, which is the one to use without a checkout.  This
    changes what ``get_potential_energy`` and ``get_forces`` mean, so it is
    worth being precise about the scope:

    * Energies, forces and Mulliken charges are supported.  The forces are
      exact for the learned surface - the correction's own dependence on the
      geometry is differentiated, not frozen at the current positions - so an
      ASE optimizer or MD run sees a consistent energy/force pair.
    * Molecular systems only in this interface, and no stress.  A periodic
      ``Atoms`` raises rather than quietly falling back to plain GFN2.  (The
      Rust API does support periodic NN energies and forces.)
    * ``get_hessian`` returns the **fully analytic** NN-xTB Hessian, and
      ``export_molden`` writes the overlaid wavefunction (closed shell only).
      Both run on the learned surface, not on plain GFN2.
    * ``get_tda``, ``get_td_gradient`` and ``get_orbital_energies`` raise while
      ``nn_weights`` is set.  For the first two this is a library-level gap and
      not a wrapper one - ``gfn2_rs --nn-weights`` refuses an excited-state
      request too, because no excited-state solver here has been validated
      against a learned parameter shift.  Returning plain-GFN2 numbers under an
      NN-xTB calculator would be a silent inconsistency.
    * ``nn_fallback=True`` (the default) arms the out-of-domain guard.  When it
      trips, the learned shift is rejected and the results are plain GFN2;
      check ``results["nn_used_fallback"]`` and ``results["nn_fallback_reason"]``.
      ``results["nn_baseline_energy"]`` always carries the plain-GFN2 energy in
      eV, and ``results["nn_head_saturation"]`` the fraction of the clamp bound
      the most saturated head reached.

    NN-xTB follows Xia et al., *Nat. Commun.* **17**, 7302 (2026); this is an
    independent implementation and its accuracy is its own, not the paper's.
    """

    implemented_properties = ["energy", "free_energy", "forces", "stress", "charges"]

    # The live ``Atoms`` object this calculator is attached to, set by
    # ``set_atoms`` below.  Deliberately NOT ``self.atoms``, which ASE defines as
    # a copy of the last calculated geometry.
    _attached_atoms = None

    default_parameters = {
        "param_path": None,
        "charge": 0.0,
        "uhf": None,
        "multiplicity": None,
        "spin_polarized": False,
        "spin_param_path": None,
        # Shared front-end defaults (crate::defaults): the CLI and the Python/ASE
        # front ends used to disagree (250/1e-7 vs 200/1e-8).
        "max_scf": 250,
        "scf_tol": 1.0e-7,
        "mix": 0.35,
        "scf_adaptive_mixing": True,
        "scf_min_mixing": 0.05,
        "scf_max_mixing": 0.50,
        "scf_diis": True,
        "scf_diis_start": 2,
        "scf_diis_size": 12,
        "scf_diis_period": 1,
        "scf_diis_restart_factor": 6.0,
        # SCC accelerator: "adiis-cdiis" (Fock-space ADIIS->CDIIS with automatic
        # legacy fallback, default) or "charge" (legacy charge-space only).
        "scf_accelerator": "adiis-cdiis",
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
        "kpoint_trs": False,
        # Ln-xTB lanthanide overlay (Z=57-71). The parameters are NOT bundled --
        # generate them from your own copy of the source article's Supporting
        # Information with ``scripts/extract_lnxtb_params.py`` and pass the file
        # here, or set ``GFN2_LNXTB_PARAM``. ``ln_xtb=True`` without either
        # raises rather than silently running plain GFN2 lanthanides.
        "ln_xtb": False,
        "ln_xtb_param": None,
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
        # EXPERIMENTAL divide-and-conquer SCC density (src/dc.rs). Only the
        # eigen-solve and density build of each SCC iteration are partitioned;
        # H, S, the SCC/third-order kernels, AES, D4 and the Ewald long-range
        # electrostatics stay exact and full-system. Gamma-point closed-shell
        # only, and it needs electronic_temperature > 0.
        "dc": False,
        "dc_buffer_radius": 12.0,
        "dc_core_atoms": 64,
        # Explicit 1-based cores, one list per fragment, instead of spatial
        # boxes; mutually exclusive with a non-default ``dc_core_atoms``.
        "dc_fragments": None,
        "wrap": False,
        # EXPERIMENTAL NN-xTB. A path to a ``.gfn2nn`` weight file switches the
        # potential-energy surface from plain GFN2-xTB to the learned one: the
        # network predicts per-atom/per-shell/global parameter shifts from the
        # geometry, and energies and forces are evaluated on the shifted
        # parameters.  Forces stay exact - the correction's own geometry
        # dependence is differentiated, not frozen.  Molecular systems only;
        # see the ``nn_weights`` notes on ``GFN2RSCalculator``.
        "nn_weights": None,
        # Arm the out-of-domain guard (recommended).  When the network looks
        # outside its trained domain the learned shift is REJECTED and plain
        # GFN2 is returned, flagged in ``results["nn_used_fallback"]``.
        "nn_fallback": True,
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

    def set_atoms(self, atoms) -> None:
        """Remember the ``Atoms`` object this calculator is attached to.

        ASE's ``atoms.calc = calc`` setter calls this hook when the calculator
        defines it, and ``Calculator.__init__(atoms=...)`` goes through the same
        setter.  The base ``Calculator`` does NOT define it, so without this
        ``self.atoms`` stayed ``None`` until the first ``calculate`` and the "or
        attached" half of ``get_tda``, ``get_td_gradient``, ``get_hessian`` and
        ``export_molden`` only worked if a single point had been run first.

        The reference is kept apart from ``self.atoms`` on purpose: ASE defines
        that attribute as a *copy* of the geometry of the last calculation and
        uses it as the ``check_state`` cache key, so aliasing it to the attached
        object would make ``compare_atoms`` blind to every in-place move and hand
        back stale energies.  Holding the live object also means a geometry moved
        in place - by an optimizer, or by assigning ``atoms.positions`` - is
        picked up by the next explicit-method call instead of silently reusing
        the geometry seen at attach time.
        """

        # Attaching to a different system invalidates results computed for the
        # previous one; on a fresh calculator ``self.atoms`` is None, so
        # ``check_state`` reports all_changes and this is a no-op.
        if self.check_state(atoms):
            self.reset()
        self._attached_atoms = atoms

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes) -> None:
        Calculator.calculate(self, atoms, properties, system_changes)
        assert self.atoms is not None

        requested = set(properties)
        payload = self._atoms_payload(self.atoms)
        has_pbc = any(payload["pbc"])
        need_stress = "stress" in requested and has_pbc
        need_forces = "forces" in requested or need_stress

        if self.parameters.nn_weights is not None:
            self._calculate_nn(payload, has_pbc, need_forces, need_stress)
            return

        result = self._native.calculate(
            **payload,
            compute_gradient=need_forces,
            compute_stress=need_stress,
            wrap=bool(self.parameters.wrap),
        )
        self._store_single_point(result, need_forces, need_stress, requested)

    def _calculate_nn(self, payload, has_pbc: bool, need_forces: bool, need_stress: bool) -> None:
        """Single point on the NN-xTB surface (EXPERIMENTAL).

        The native entry point is a standalone function rather than a method on
        ``Gfn2NativeCalculator``, because a learned overlay is rebuilt for every
        geometry and so has no per-calculator state to reuse.  Only the subset
        of options the NN path actually honours is forwarded; anything else the
        calculator was configured with would be silently ignored, so this raises
        instead - see the checks below.
        """

        p = self.parameters
        if has_pbc:
            raise NotImplementedError(
                "NN-xTB (nn_weights=...) is molecular-only in the Python "
                "interface: the encoder's neighbour list is not periodic here. "
                "Drop nn_weights for a periodic system, or use the Rust API, "
                "where periodic NN energies and forces are supported."
            )
        if need_stress:
            raise NotImplementedError(
                "NN-xTB has no stress in the Python interface (it is molecular-"
                "only here, so there is no cell to differentiate against)."
            )
        if p.spin_polarized or p.dc or p.experimental_corrections:
            raise NotImplementedError(
                "NN-xTB is wired for closed-shell/UHF molecular GFN2 only; "
                "spin_polarized, dc and experimental_corrections are not part "
                "of the learned surface and would be silently dropped."
            )

        result = nn_single_point(
            numbers=payload["numbers"],
            positions=payload["positions"],
            nn_weights_path=str(p.nn_weights),
            charge=float(p.charge),
            unpaired_electrons=None if p.uhf is None else int(p.uhf),
            unit=payload["unit"],
            compute_gradient=need_forces,
            param_path=None if p.param_path is None else str(p.param_path),
            nn_fallback=bool(p.nn_fallback),
        )

        # Same energy semantics as the plain path: the GFN2-xTB energy IS the
        # Mermin finite-temperature energy, so energy == free_energy.
        energy_ev = float(result["energy"]) * HARTREE_TO_EV
        self.results["energy"] = energy_ev
        self.results["free_energy"] = energy_ev
        self.results["charges"] = np.asarray(result["atomic_charges"], dtype=float)
        self.results["nn_baseline_energy"] = float(result["baseline_energy"]) * HARTREE_TO_EV
        self.results["nn_used_fallback"] = bool(result["used_fallback"])
        self.results["nn_fallback_reason"] = str(result["fallback_reason"])
        self.results["nn_head_saturation"] = float(result["head_saturation"])
        if need_forces:
            # `gradient` is dE/dR; a force is its negative.
            gradient = np.asarray(result["gradient"], dtype=float)
            self.results["forces"] = -gradient * FORCE_HARTREE_PER_BOHR_TO_EV_PER_ANGSTROM

    def _reject_if_nn(self, what: str) -> None:
        """Refuse a native-calculator workflow that would ignore ``nn_weights``.

        ``self._native`` is a plain GFN2 calculator - it never sees the learned
        overlay - so running one of these while ``nn_weights`` is set would hand
        back plain-GFN2 numbers under an NN-xTB calculator.  Failing loudly is
        the point: a quiet mismatch between the energy surface and its
        derivatives is far worse than an unsupported-feature error.

        What is left here is what the LIBRARY does not implement, not what this
        wrapper has not got round to.  ``get_hessian`` and ``export_molden``
        used to be on this list and are not any more: both run on the NN
        surface now, through ``NnCalculator``.  TDA and the TD gradient stay,
        because the Rust side refuses them on an NN-overlaid density too - an
        excited-state solver has never been validated against a learned
        parameter shift - so there is no capability here to expose.
        """

        if self.parameters.nn_weights is not None:
            raise NotImplementedError(
                f"{what} is not available on the NN-xTB surface: it would "
                "silently return plain GFN2 results for an nn_weights= "
                "calculator. This is a library-level gap, not a binding one - "
                "`gfn2_rs --nn-weights` refuses the same request. The NN "
                "surface supports energy, forces, charges, the fully analytic "
                "Hessian (get_hessian) and the Molden export (export_molden)."
            )

    @property
    def _nn(self) -> NnCalculator:
        """The trained model, loaded once and kept.

        Parsing a ``.gfn2nn`` is megabytes of work; ``nn_single_point`` pays it
        per call, which is tolerable for one energy and not for a Hessian or a
        trajectory.  Keyed on the settings that change what the model IS, so a
        calculator whose weights or baseline were swapped after construction
        does not keep answering from the old one.
        """

        p = self.parameters
        key = (
            str(p.nn_weights),
            None if p.param_path is None else str(p.param_path),
            bool(p.nn_fallback),
        )
        cached = getattr(self, "_nn_cache", None)
        if cached is None or cached[0] != key:
            self._nn_cache = (key, NnCalculator(key[0], param_path=key[1], nn_fallback=key[2]))
        return self._nn_cache[1]

    def _nn_molecular_payload(self, atoms) -> dict:
        """Payload for an NN entry point, with the scope checks the surface owes.

        Same three refusals as ``_calculate_nn``: the learned encoder has no
        periodic neighbour list in this interface, and spin polarization,
        divide-and-conquer and the experimental corrections are not part of the
        surface the model was trained on, so accepting them would mean silently
        dropping them.
        """

        p = self.parameters
        payload = self._atoms_payload(atoms)
        if any(payload["pbc"]):
            raise NotImplementedError(
                "NN-xTB (nn_weights=...) is molecular-only in the Python "
                "interface: the encoder's neighbour list is not periodic here."
            )
        if p.spin_polarized or p.dc or p.experimental_corrections:
            raise NotImplementedError(
                "NN-xTB is wired for closed-shell/UHF molecular GFN2 only; "
                "spin_polarized, dc and experimental_corrections are not part "
                "of the learned surface and would be silently dropped."
            )
        return {
            "numbers": payload["numbers"],
            "positions": payload["positions"],
            "charge": float(p.charge),
            "unpaired_electrons": None if p.uhf is None else int(p.uhf),
            "unit": payload["unit"],
        }

    def get_tda(
        self,
        atoms=None,
        *,
        n_states: int = 5,
        spin_adaptation: str = "spin-conserving",
        davidson_tol: float = 1.0e-5,
        max_davidson_iter: int = 100,
        guess_multiplier: int = 4,
    ):
        """Run TD-GFN2/TDA for the supplied or attached ASE atoms.

        ``davidson_tol`` (residual tolerance), ``max_davidson_iter`` (iteration
        cap) and ``guess_multiplier`` (guess-space size per requested root) are
        the Davidson solver controls; the defaults match the native ones.
        """

        self._reject_if_nn("TD-GFN2 (get_tda)")
        atoms = self._resolve_atoms(atoms)
        result = self._native.calculate_tda(
            **self._atoms_payload(atoms),
            n_states=int(n_states),
            spin_adaptation=str(spin_adaptation),
            wrap=bool(self.parameters.wrap),
            davidson_tol=float(davidson_tol),
            max_davidson_iter=int(max_davidson_iter),
            guess_multiplier=int(guess_multiplier),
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
        davidson_tol: float = 1.0e-5,
        max_davidson_iter: int = 100,
        guess_multiplier: int = 4,
        cphf_tol: float | None = None,
        cphf_max_iter: int = 200,
    ):
        """Run an analytical TD-GFN2 excited-state gradient.

        ``davidson_tol`` / ``max_davidson_iter`` / ``guess_multiplier`` control
        the TDA Davidson solve; ``cphf_tol`` / ``cphf_max_iter`` control the
        Z-vector (CPHF) solve. ``cphf_tol=None`` keeps the native default of
        ``max(gradient_scf_tol, 1e-10)``.
        """

        self._reject_if_nn("the TD-GFN2 gradient (get_td_gradient)")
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
            davidson_tol=float(davidson_tol),
            max_davidson_iter=int(max_davidson_iter),
            guess_multiplier=int(guess_multiplier),
            cphf_tol=None if cphf_tol is None else float(cphf_tol),
            cphf_max_iter=int(cphf_max_iter),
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
        hessian_fd_step: float = 1.0e-4,
        cphf_tol: float | None = None,
        cphf_max_iter: int = 200,
        hessian_mode: str | None = None,
    ):
        """Run the native analytical Cartesian Hessian path.

        ``hessian_fd_step`` is the displacement (Bohr) of the semi-numerical
        relaxed Hessian. ``cphf_tol`` / ``cphf_max_iter`` control the closed-form
        analytic CPHF response, which is used for non-Gamma meshes and when
        ``GFN2_ANALYTIC_HESSIAN=1`` forces it; ``cphf_tol=None`` keeps 1e-8.
        ``hessian_mode`` selects the relaxed-Hessian strategy: ``"analytic"``
        (default, also for ``None``), ``"semi-numerical"`` or ``"fd"``. The
        strategy that actually ran lands in ``results["hessian_mode_used"]``
        (same spellings); it reads ``"fd"`` when a reference with no analytic
        assembly forced the finite-difference fallback.
        Like the CLI, this tightens the reference SCF for the call.

        With ``nn_weights`` set this runs the **fully analytic NN-xTB Hessian**
        instead: the fixed-parameter CPHF Hessian at the overlaid parameters
        plus the parameter-response blocks, the same object the trainer's
        frequency loss is built on.  That route has no strategy to choose and no
        term to switch off, so the keywords that would select one are refused
        rather than ignored - see ``_nn_hessian``.
        """

        if self.parameters.nn_weights is not None:
            return self._nn_hessian(
                atoms,
                relaxed=relaxed,
                include_fixed_charge=include_fixed_charge,
                include_d4=include_d4,
                include_aes=include_aes,
                include_direct_pulay=include_direct_pulay,
                hessian_fd_step=hessian_fd_step,
                cphf_tol=cphf_tol,
                cphf_max_iter=cphf_max_iter,
                hessian_mode=hessian_mode,
            )
        atoms = self._resolve_atoms(atoms)
        result = self._native.calculate_hessian(
            **self._atoms_payload(atoms),
            relaxed=bool(relaxed),
            include_fixed_charge=bool(include_fixed_charge),
            include_d4=bool(include_d4),
            include_aes=bool(include_aes),
            include_direct_pulay=bool(include_direct_pulay),
            wrap=bool(self.parameters.wrap),
            hessian_fd_step=float(hessian_fd_step),
            cphf_tol=None if cphf_tol is None else float(cphf_tol),
            cphf_max_iter=int(cphf_max_iter),
            hessian_mode=None if hessian_mode is None else str(hessian_mode),
        )
        self.results["hessian"] = np.asarray(result.hessian_ev_per_angstrom2, dtype=float)
        self.results["hessian_native"] = result
        self.results["hessian_mode_used"] = result.mode_used
        return result

    #: ``get_hessian`` keywords that mean nothing on the NN route, with the
    #: value that means "not asked for". The NN Hessian is a single fully
    #: analytic assembly: there is no finite-difference or semi-numerical
    #: variant to select, no CPHF iteration for the caller to tune, and no term
    #: to leave out. Honouring the default silently while dropping a non-default
    #: is the failure mode this table exists to prevent.
    _NN_HESSIAN_INERT = {
        "relaxed": True,
        "include_fixed_charge": True,
        "include_d4": True,
        "include_aes": True,
        "include_direct_pulay": True,
        "hessian_fd_step": 1.0e-4,
        "cphf_tol": None,
        "cphf_max_iter": 200,
    }

    def _nn_hessian(self, atoms, **kwargs):
        """The fully analytic NN-xTB Hessian, in the same shape ``get_hessian``
        returns on the plain path.

        Verified in the Rust suite against the semi-numerical route to 9.757e-9
        on a scale of 4.055e-3. On a fallback evaluation it is bit-for-bit the
        plain-GFN2 analytic Hessian; ``results["nn_used_fallback"]`` and the
        result's ``source`` both say so, so a caller cannot mistake one surface
        for the other.
        """

        hessian_mode = kwargs.pop("hessian_mode", None)
        if hessian_mode is not None and str(hessian_mode) != "analytic":
            raise NotImplementedError(
                f"hessian_mode={hessian_mode!r} has no NN-xTB counterpart: the NN "
                "Hessian is fully analytic and there is no semi-numerical or "
                "finite-difference NN route. Pass hessian_mode=None or "
                '"analytic".'
            )
        offered = [
            f"{name}={kwargs[name]!r}"
            for name, inert in self._NN_HESSIAN_INERT.items()
            if name in kwargs and kwargs[name] != inert
        ]
        if offered:
            raise NotImplementedError(
                "these get_hessian keywords do not apply to the NN-xTB Hessian and "
                f"would be silently ignored: {', '.join(offered)}. It is one fully "
                "analytic assembly - every term is included, and there is no CPHF "
                "or finite-difference control to turn."
            )

        atoms = self._resolve_atoms(atoms)
        result = self._nn.hessian(**self._nn_molecular_payload(atoms))
        self.results["hessian"] = np.asarray(result.hessian_ev_per_angstrom2, dtype=float)
        self.results["hessian_native"] = result
        self.results["hessian_mode_used"] = "analytic"
        self.results["nn_used_fallback"] = bool(result.used_fallback)
        self.results["nn_fallback_reason"] = str(result.fallback_reason)
        self.results["nn_head_saturation"] = float(result.head_saturation)
        self.results["nn_hessian_source"] = str(result.source)
        return result

    def export_molden(self, path, atoms=None) -> str:
        """Write the converged wavefunction to ``path`` as a Molden file.

        Runs a single-point SCC for the supplied (or attached) ASE ``atoms`` and
        writes the structure, the STO-nG AO basis and the MO
        coefficients/energies/occupations so Multiwfn, Avogadro or Molden can
        read the wavefunction. Gamma point only: a calculator built with a
        non-``[1, 1, 1]`` ``kgrid`` raises ``ValueError``. Returns ``path``.

        With ``nn_weights`` set the exported wavefunction is the OVERLAID single
        point: the learned ``shell.exp`` shift is already in the basis, so the
        file belongs to the NN energy rather than to plain GFN2. Closed shell
        only there - ``uhf`` enters the network as a feature and never turns
        spin polarization on, so the plain path's open-shell guard cannot fire
        and an unvalidated two-channel file would slip through; the native call
        refuses it by name instead. If the out-of-domain guard tripped, the
        exported wavefunction IS plain GFN2 and ``results["nn_used_fallback"]``
        records that.
        """

        atoms = self._resolve_atoms(atoms)
        if self.parameters.nn_weights is not None:
            return self._nn.export_molden(str(path), **self._nn_molecular_payload(atoms))
        return self._native.export_molden(
            str(path),
            **self._atoms_payload(atoms),
            wrap=bool(self.parameters.wrap),
        )

    def get_orbital_energies(self, atoms=None):
        """Orbital energies in eV, running k-point-major.

        Level ``i`` is band ``i % results["orbital_n_bands"]`` at k-point
        ``i // results["orbital_n_bands"]``.  On a spin-polarized run these are
        the alpha energies and the beta ones are in
        ``results["beta_orbital_energies_ev"]``.

        Deliberately not ASE's ``eigenvalues`` property: ASE indexes that as
        (spin, k-point, band) via ``get_eigenvalues(kpt, spin)``, and a flat
        array published under that name would be misread by anything following
        the ASE convention.

        Raises ``RuntimeError`` on the divide-and-conquer path, whose pooled
        subsystem eigenvalues are not orbitals of one Hamiltonian.
        """

        self._reject_if_nn("orbital energies (get_orbital_energies)")
        atoms = self._resolve_atoms(atoms)
        # ``check_state`` is empty only when the stored results belong to this
        # geometry and these parameters; otherwise they are stale.
        if self.check_state(atoms) or "orbital_energies_ev" not in self.results:
            self.calculate(atoms, properties=("energy",))
        if "orbital_energies_ev" not in self.results:
            raise RuntimeError(
                "this result carries no orbital energies; the divide-and-conquer "
                "path pools eigenvalues from independent subsystem "
                "diagonalizations, which are not orbitals of one Hamiltonian"
            )
        return self.results["orbital_energies_ev"]

    def get_homo_lumo(self, atoms=None) -> dict[str, Any]:
        """The frontier levels: HOMO, LUMO and the gap between them, in eV.

        The gap is the fundamental one, taken between the highest occupied
        level anywhere in the Brillouin zone and the lowest empty level
        anywhere, so on a k-point run it can be indirect.

        Returns a dict with ``homo_index``, ``lumo_index``, ``homo_ev``,
        ``lumo_ev``, ``gap_ev`` and ``fermi_level_ev``.  An index is ``None``
        when the channel has no such level (a fully occupied or fully empty
        one), and ``gap_ev`` is ``None`` when there is no pair to take it
        between.
        """

        energies = self.get_orbital_energies(atoms)
        homo = self.results["homo_index"]
        lumo = self.results["lumo_index"]
        return {
            "homo_index": homo,
            "lumo_index": lumo,
            "homo_ev": None if homo is None else float(energies[homo]),
            "lumo_ev": None if lumo is None else float(energies[lumo]),
            "gap_ev": self.results.get("homo_lumo_gap_ev"),
            "fermi_level_ev": self.results.get("fermi_level_ev"),
        }

    def clear_scf_guess(self) -> None:
        """Drop the native SCC warm-start state kept by this calculator."""

        self._native.clear_scf_guess()

    def _make_native_calculator(self) -> Gfn2NativeCalculator:
        p = self.parameters
        # ``None`` here means "no explicit parameter file": the native layer then
        # falls back to the bundled ``param_gfn2-xtb.txt``.
        param_path = p.param_path or default_param_path()
        kgrid = None if p.kgrid is None else [int(v) for v in p.kgrid]
        dc_fragments = (
            None
            if p.dc_fragments is None
            else [[int(a) for a in fragment] for fragment in p.dc_fragments]
        )
        return Gfn2NativeCalculator(
            param_path=None if param_path is None else str(Path(param_path)),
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
            scf_accelerator=str(p.scf_accelerator),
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
            kpoint_trs=bool(p.kpoint_trs),
            ln_xtb=bool(p.ln_xtb),
            ln_xtb_param=None if p.ln_xtb_param is None else str(p.ln_xtb_param),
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
            dc=bool(p.dc),
            dc_buffer_radius=float(p.dc_buffer_radius),
            dc_core_atoms=int(p.dc_core_atoms),
            dc_fragments=dc_fragments,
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
        # The live attachment wins over ``self.atoms``: the latter is only ASE's
        # snapshot of the last calculated geometry and goes stale as soon as the
        # attached atoms move.  It stays as the fallback for a calculator that
        # ran a single point without ever being attached (``calc.calculate(atoms)``).
        resolved = self._attached_atoms if self._attached_atoms is not None else self.atoms
        if resolved is None:
            raise RuntimeError("no ASE Atoms object supplied or attached")
        return resolved

    def _store_single_point(
        self,
        result,
        need_forces: bool,
        need_stress: bool,
        requested: set[str],
    ) -> None:
        # The GFN2-xTB total energy IS the finite-electronic-temperature
        # (Mermin) energy: the Fermi-smearing term at the default 300 K is part
        # of the method's reported energy, exactly as xtb prints it. So
        # ``energy`` (what ``atoms.get_potential_energy()`` returns) and
        # ``free_energy`` (the ASE name for the force-consistent variational
        # quantity) are the SAME number here - there is no separate G = H - TS
        # bookkeeping. The Kresse-style 0 K extrapolation E0 = (F + U)/2 stays
        # available as ``results["energy_extrapolated_0k"]`` for band-structure
        # style analyses, but it is NOT the GFN2-xTB energy.
        self.results["energy"] = float(result.energy_ev)
        self.results["free_energy"] = float(result.energy_ev)
        self.results["energy_extrapolated_0k"] = float(result.energy_extrapolated_0k_ev)
        self.results["charges"] = np.asarray(result.charges, dtype=float)
        self.results["native_energy_terms_hartree"] = dict(result.energy_terms_hartree())
        self.results["native_energy_terms_ev"] = dict(result.energy_terms_ev())
        self.results["native_converged"] = bool(result.converged)
        self.results["native_iterations"] = int(result.iterations)
        # The orbitals come out of the same SCC at no extra cost.  They are
        # deliberately NOT published as ASE's ``eigenvalues`` property: ASE
        # expects that indexed as (spin, kpoint, band) through
        # ``get_eigenvalues(kpt, spin)``, and a flat list under that name would
        # be read wrong by anything that knows the ASE convention.  Use
        # ``get_orbital_energies()`` and ``get_homo_lumo()`` below instead.
        if result.orbital_energies_ev is not None:
            self.results["orbital_energies_ev"] = np.asarray(
                result.orbital_energies_ev, dtype=float
            )
            self.results["orbital_n_bands"] = int(result.n_bands)
            self.results["orbital_n_kpoints"] = int(result.n_kpoints)
            self.results["orbital_spin_polarized"] = bool(result.spin_polarized)
            if result.spin_polarized:
                self.results["beta_orbital_energies_ev"] = np.asarray(
                    result.beta_orbital_energies_ev, dtype=float
                )
            if result.occupations is not None:
                self.results["occupations"] = np.asarray(result.occupations, dtype=float)
            self.results["alpha_occupations"] = np.asarray(
                result.alpha_occupations, dtype=float
            )
            self.results["beta_occupations"] = np.asarray(
                result.beta_occupations, dtype=float
            )
            self.results["fermi_level_ev"] = float(result.fermi_level_ev)
            self.results["homo_index"] = result.homo_index
            self.results["lumo_index"] = result.lumo_index
            if result.homo_lumo_gap_ev is not None:
                self.results["homo_lumo_gap_ev"] = float(result.homo_lumo_gap_ev)
        if need_forces:
            self.results["forces"] = np.asarray(result.forces_ev_per_angstrom, dtype=float)
        if need_stress:
            self.results["stress"] = np.asarray(
                result.stress_voigt_ev_per_angstrom3,
                dtype=float,
            )
        elif "stress" in requested:
            self.results["stress"] = np.zeros(6, dtype=float)
