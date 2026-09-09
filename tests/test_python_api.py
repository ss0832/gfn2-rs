# SPDX-License-Identifier: GPL-3.0-or-later
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
PYTHON_DIR = ROOT / "python"
if str(PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(PYTHON_DIR))


pytest.importorskip("gfn2_rs._native", reason="build the extension with maturin first")

from gfn2_rs import Gfn2NativeCalculator  # noqa: E402


def _param_path() -> str | None:
    """Optional parameter-file override.

    Since v0.5.0 the GFN2-xTB parameter file is bundled in the extension, so
    the tests run without any environment setup; GFN2_XTB_PARAM (when set and
    valid) still takes precedence, matching the runtime resolution order.
    """
    path = os.environ.get("GFN2_XTB_PARAM")
    if path and Path(path).is_file():
        return path
    return None


def _h2_payload():
    return {
        "numbers": [1, 1],
        "positions": [[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]],
        "unit": "angstrom",
    }


def _max_abs_diff(a, b) -> float:
    return max(abs(x - y) for row_a, row_b in zip(a, b) for x, y in zip(row_a, row_b))


def _attached_h2_calculator():
    """An H2 `Atoms` with a GFN2RSCalculator attached and NO single point run."""
    from ase import Atoms
    from gfn2_rs import GFN2RSCalculator

    atoms = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]])
    atoms.calc = GFN2RSCalculator(
        param_path=_param_path(),
        charge=0.0,
        uhf=0,
        max_scf=80,
        scf_tol=1.0e-8,
        enable_d4=False,
        enable_d4_atm=False,
        enable_aes=False,
    )
    return atoms


def _h2_pbc_payload():
    return {
        "numbers": [1, 1],
        "positions": [[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]],
        "cell": [[12.0, 0.0, 0.0], [0.0, 12.0, 0.0], [0.0, 0.0, 12.0]],
        "pbc": [True, True, True],
        "unit": "angstrom",
    }


def test_native_calculator_energy_forces_tda_and_hessian():
    calc = Gfn2NativeCalculator(
        param_path=_param_path(),
        charge=0.0,
        uhf=0,
        max_scf=80,
        scf_tol=1.0e-8,
        enable_d4=False,
        enable_d4_atm=False,
        enable_aes=False,
    )
    result = calc.calculate(**_h2_payload(), compute_gradient=True, compute_stress=False)
    assert result.converged
    assert result.energy_ev < 0.0
    assert len(result.forces_ev_per_angstrom) == 2
    assert len(result.charges) == 2

    tda = calc.calculate_tda(**_h2_payload(), n_states=1, spin_adaptation="multiplicity:1")
    assert tda.converged
    assert len(tda.states) == 1
    assert tda.states[0].excitation_energy_ev > 0.0
    assert tda.reference == "closed-shell-gamma-davidson-multiplicity-1"

    td_gradient = calc.calculate_td_gradient(
        **_h2_payload(),
        state=1,
        n_states=1,
        spin_adaptation="multiplicity:1",
        compute_stress=False,
    )
    assert td_gradient.z_converged
    assert td_gradient.excitation_energy_ev > 0.0
    assert len(td_gradient.gradient_ev_per_angstrom) == 2

    hessian = calc.calculate_hessian(
        **_h2_payload(),
        relaxed=False,
        include_d4=False,
        include_aes=False,
        include_direct_pulay=False,
    )
    hmat = hessian.hessian_ev_per_angstrom2
    assert len(hmat) == 6
    assert all(len(row) == 6 for row in hmat)


def test_ase_calculator_single_point_and_tda():
    pytest.importorskip("ase")
    from ase import Atoms
    from gfn2_rs import GFN2RSCalculator

    atoms = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]])
    atoms.calc = GFN2RSCalculator(
        param_path=_param_path(),
        charge=0.0,
        uhf=0,
        max_scf=80,
        scf_tol=1.0e-8,
        enable_d4=False,
        enable_d4_atm=False,
        enable_aes=False,
    )
    assert atoms.get_potential_energy() < 0.0
    assert atoms.get_forces().shape == (2, 3)

    tda = atoms.calc.get_tda(n_states=1, spin_adaptation="multiplicity:1")
    assert tda.converged
    assert atoms.calc.results["excitation_energies"].shape == (1,)


def test_ase_energy_is_the_gfn2_mermin_energy():
    """The GFN2-xTB total energy IS the finite-temperature (Mermin) energy;
    ASE `energy` and `free_energy` must be that identical number (no G=H-TS
    split), with the 0 K extrapolation only informational."""
    pytest.importorskip("ase")
    from ase import Atoms
    from gfn2_rs import GFN2RSCalculator

    hartree_to_ev = 27.211386245988
    atoms = Atoms(
        numbers=[8, 1, 1],
        positions=[[0.0, -0.00241, 0.0], [0.76206, 0.58721, 0.0], [-0.76206, 0.58721, 0.0]],
    )
    atoms.calc = GFN2RSCalculator(param_path=_param_path(), charge=0.0, uhf=0)
    e = atoms.get_potential_energy()
    res = atoms.calc.results
    assert res["energy"] == res["free_energy"]
    assert e == res["energy"]
    native_free = res["native_energy_terms_hartree"]["total_free"]
    assert abs(e - native_free * hartree_to_ev) < 1.0e-9
    assert "energy_extrapolated_0k" in res
    # ASE units at the boundary: the absolute value must be the eV total for
    # this well-known geometry (~ -5.07 Eh), not the Hartree number.
    assert -139.0 < e < -137.0
    assert "free_energy" in atoms.calc.implemented_properties


def test_ase_calculator_forwards_scf_accelerator(monkeypatch):
    """`scf_accelerator` is an ASE keyword only if it reaches the native layer.

    v0.5.0 listed it in `default_parameters` but `_make_native_calculator`
    dropped it, so `scf_accelerator="charge"` silently ran the default
    ADIIS->CDIIS path and a typo raised nothing.
    """
    pytest.importorskip("ase")
    import gfn2_rs.ase as gfn2_ase
    from gfn2_rs import GFN2RSCalculator

    seen = {}
    native = gfn2_ase.Gfn2NativeCalculator

    def spy(**kwargs):
        seen.update(kwargs)
        return native(**kwargs)

    monkeypatch.setattr(gfn2_ase, "Gfn2NativeCalculator", spy)
    calc = GFN2RSCalculator(param_path=_param_path(), scf_accelerator="charge")
    assert seen["scf_accelerator"] == "charge"

    # `set()` rebuilds the native calculator; the keyword must survive that too.
    calc.set(scf_accelerator="adiis-cdiis")
    assert seen["scf_accelerator"] == "adiis-cdiis"

    # The native parser is the validator, so an unknown value has to be
    # rejected at construction instead of falling back to the default.
    monkeypatch.setattr(gfn2_ase, "Gfn2NativeCalculator", native)
    with pytest.raises(ValueError, match="unknown SCC accelerator"):
        GFN2RSCalculator(param_path=_param_path(), scf_accelerator="nonsense")


def test_export_molden_writes_a_parseable_wavefunction(tmp_path):
    calc = Gfn2NativeCalculator(
        param_path=_param_path(),
        charge=0.0,
        uhf=0,
        max_scf=80,
        scf_tol=1.0e-8,
        enable_d4=False,
        enable_d4_atm=False,
        enable_aes=False,
    )
    target = tmp_path / "h2.molden"
    returned = calc.export_molden(str(target), **_h2_payload())
    assert returned == str(target)
    assert target.is_file()

    text = target.read_text()
    for tag in ("[Molden Format]", "[Atoms] AU", "[GTO]", "[5D]", "[MO]"):
        assert tag in text, f"missing {tag}"

    # H2: two 1s AOs -> two MOs, two electrons in the lowest one.
    assert text.count(" Spin= Alpha") == 2
    assert " Spin= Beta" not in text
    occupations = [
        float(line.split("=", 1)[1])
        for line in text.splitlines()
        if line.strip().startswith("Occup=")
    ]
    assert len(occupations) == 2
    assert abs(sum(occupations) - 2.0) < 1.0e-8

    energies = [
        float(line.split("=", 1)[1])
        for line in text.splitlines()
        if line.strip().startswith("Ene=")
    ]
    assert len(energies) == 2
    assert energies[0] < energies[1]

    # A non-Gamma mesh has no Molden representation and must be refused.
    kpoint = Gfn2NativeCalculator(
        param_path=_param_path(),
        charge=0.0,
        uhf=0,
        max_scf=80,
        scf_tol=1.0e-8,
        enable_d4=False,
        enable_d4_atm=False,
        enable_aes=False,
        kgrid=[2, 1, 1],
    )
    with pytest.raises(ValueError):
        kpoint.export_molden(str(tmp_path / "k.molden"), **_h2_pbc_payload())


def test_orbital_accessors_agree_with_the_molden_export(tmp_path):
    """The two routes to the orbital energies must not drift apart.

    ``export_molden`` writes the canonical ``result.orbital_energies``; the
    accessors hand back the same list. If one of them is ever rewired to a
    different source, this test says so.
    """
    calc = Gfn2NativeCalculator(
        param_path=_param_path(),
        charge=0.0,
        uhf=0,
        max_scf=80,
        scf_tol=1.0e-8,
        enable_d4=False,
        enable_d4_atm=False,
        enable_aes=False,
    )
    result = calc.calculate(**_h2_payload(), compute_gradient=False, compute_stress=False)

    # H2 in the STO-nG minimal basis: two AOs, two MOs, one k-point.
    assert result.n_bands == 2
    assert result.n_kpoints == 1
    assert result.spin_polarized is False
    energies = result.orbital_energies_hartree
    assert len(energies) == 2
    assert energies[0] < energies[1]

    # eV is the same numbers scaled, not a separate calculation.
    from gfn2_rs import _native

    for a, b in zip(energies, result.orbital_energies_ev):
        assert abs(b - a * _native.HARTREE_TO_EV) < 1.0e-12 * max(1.0, abs(b))

    # Two electrons in the lower level, none in the upper one.
    assert result.occupations is not None
    assert abs(sum(result.occupations) - 2.0) < 1.0e-8
    assert abs(result.occupations[0] - 2.0) < 1.0e-8
    assert result.integer_occupations is True

    # The frontier is the boundary between them, and the gap is their spacing.
    assert result.homo_index == 0
    assert result.lumo_index == 1
    assert abs(result.homo_energy_hartree - energies[0]) < 1.0e-14
    assert abs(result.lumo_energy_hartree - energies[1]) < 1.0e-14
    gap = result.homo_lumo_gap_hartree
    assert abs(gap - (energies[1] - energies[0])) < 1.0e-14
    assert gap > 0.0
    assert abs(result.homo_lumo_gap_ev - gap * _native.HARTREE_TO_EV) < 1.0e-10
    assert result.gap_is_indirect is False
    # A gapped system's Fermi level lies inside the gap.
    assert energies[0] < result.fermi_level_hartree < energies[1]
    # Alpha and beta are the same orbitals here and each holds one electron.
    assert result.alpha_homo_index == 0
    assert result.beta_homo_index == 0
    assert result.beta_orbital_energies_hartree == energies

    # Same numbers as the Molden file's Ene= records.
    target = tmp_path / "h2.molden"
    calc.export_molden(str(target), **_h2_payload())
    molden_energies = [
        float(line.split("=", 1)[1])
        for line in target.read_text().splitlines()
        if line.strip().startswith("Ene=")
    ]
    assert len(molden_energies) == len(energies)
    for a, b in zip(energies, molden_energies):
        assert abs(a - b) < 1.0e-10, (a, b)


def test_orbital_accessors_report_a_k_point_run_per_band_block():
    calc = Gfn2NativeCalculator(
        param_path=_param_path(),
        charge=0.0,
        uhf=0,
        max_scf=200,
        scf_tol=1.0e-8,
        enable_d4=False,
        enable_d4_atm=False,
        enable_aes=False,
        kgrid=[2, 1, 1],
    )
    result = calc.calculate(
        **_h2_pbc_payload(), compute_gradient=False, compute_stress=False
    )
    assert result.n_bands == 2
    assert result.n_kpoints >= 1
    assert len(result.orbital_energies_hartree) == result.n_bands * result.n_kpoints
    assert len(result.alpha_occupations) == len(result.orbital_energies_hartree)
    # One occupied band per k-point: two electrons per cell.
    assert result.homo_index is not None
    assert result.homo_lumo_gap_hartree > 0.0


def test_ase_reports_orbitals_and_the_frontier():
    from ase import Atoms
    from gfn2_rs import GFN2RSCalculator

    atoms = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]])
    atoms.calc = GFN2RSCalculator(
        param_path=_param_path(),
        charge=0.0,
        uhf=0,
        max_scf=80,
        scf_tol=1.0e-8,
        enable_d4=False,
        enable_d4_atm=False,
        enable_aes=False,
    )
    energies = atoms.calc.get_orbital_energies(atoms)
    assert len(energies) == 2
    assert energies[0] < energies[1]

    frontier = atoms.calc.get_homo_lumo(atoms)
    assert frontier["homo_index"] == 0
    assert frontier["lumo_index"] == 1
    assert abs(frontier["homo_ev"] - energies[0]) < 1.0e-10
    assert abs(frontier["gap_ev"] - (energies[1] - energies[0])) < 1.0e-8
    assert frontier["homo_ev"] < frontier["fermi_level_ev"] < frontier["lumo_ev"]

    # The results dict carries the same thing, and deliberately NOT under
    # ASE's "eigenvalues" name, whose (spin, kpoint, band) shape this is not.
    assert "orbital_energies_ev" in atoms.calc.results
    assert "eigenvalues" not in atoms.calc.results
    assert "eigenvalues" not in GFN2RSCalculator.implemented_properties

    # Moving the atoms invalidates the stored orbitals rather than handing
    # back the previous geometry's.
    atoms.positions[1][0] = 1.10
    moved = atoms.calc.get_orbital_energies(atoms)
    assert abs(moved[0] - energies[0]) > 1.0e-6


def test_relaxed_gamma_and_kpoint_hessian_scope():
    gamma = Gfn2NativeCalculator(
        param_path=_param_path(),
        charge=0.0,
        uhf=0,
        max_scf=80,
        scf_tol=1.0e-8,
        enable_d4=False,
        enable_d4_atm=False,
        enable_aes=False,
    )
    gamma_hessian = gamma.calculate_hessian(
        **_h2_payload(),
        relaxed=True,
        include_d4=False,
        include_aes=False,
        include_direct_pulay=True,
    )
    assert gamma_hessian.includes_cphf_response
    assert len(gamma_hessian.hessian_ev_per_angstrom2) == 6

    kpoint = Gfn2NativeCalculator(
        param_path=_param_path(),
        charge=0.0,
        uhf=0,
        max_scf=80,
        scf_tol=1.0e-8,
        enable_d4=False,
        enable_d4_atm=False,
        enable_aes=False,
        kgrid=[2, 1, 1],
    )
    kpoint_hessian = kpoint.calculate_hessian(
        **_h2_pbc_payload(),
        relaxed=True,
        include_d4=False,
        include_aes=False,
        include_direct_pulay=True,
    )
    assert kpoint_hessian.includes_cphf_response
    assert len(kpoint_hessian.hessian_ev_per_angstrom2) == 6


def test_hessian_mode_used_reports_analytic_and_the_eeqbc_fd_fallback():
    """``mode_used`` must show what ran, not what was asked for.

    Both cases here run the analytic CPHF response, and that is the point of
    the second one: the EEQ-BC D4 charge source used to have no analytic
    assembly and was silently routed to the full finite-difference Hessian,
    and it now has one -- the SCF-independent charges ``q(R)`` contribute no
    Fock shift and no charge-response kernel, and the explicit chain through
    ``q(R)`` is assembled instead (``hessian::eeqbc_d4_charge_chain_blocks``).

    Accuracy caveat, deliberately recorded here rather than only in the Rust
    tests: the EEQ-BC analytic Hessian carries a KNOWN residual of about
    5e-6 Eh/bohr^2 against a finite difference of its own gradient, present
    only in the EeqBc+D4 combination. The Rust acceptance test
    ``eeqbc_d4_analytic_relaxed_hessian_matches_gradient_fd_*`` gates it at
    1e-5 with that defect written out; every other charge source reaches the
    usual ~5e-9. Pass ``hessian_mode="fd"`` if that matters for a given use.
    """

    analytic = Gfn2NativeCalculator(
        param_path=_param_path(),
        charge=0.0,
        uhf=0,
        max_scf=80,
        scf_tol=1.0e-8,
        enable_d4=False,
        enable_d4_atm=False,
        enable_aes=False,
    ).calculate_hessian(
        **_h2_payload(),
        relaxed=True,
        include_d4=False,
        include_aes=False,
        include_direct_pulay=True,
        hessian_mode="analytic",
    )
    assert analytic.mode_used == "analytic"

    eeqbc = Gfn2NativeCalculator(
        param_path=_param_path(),
        charge=0.0,
        uhf=0,
        max_scf=80,
        scf_tol=1.0e-8,
        enable_d4=True,
        enable_d4_atm=False,
        enable_aes=False,
        d4_eeqbc=True,
    ).calculate_hessian(
        **_h2_payload(),
        relaxed=True,
        include_d4=True,
        include_aes=False,
        include_direct_pulay=True,
        hessian_mode="analytic",
    )
    assert eeqbc.mode_used == "analytic"

    # An explicit "fd" request must still be honoured for the same input --
    # that is the escape hatch the accuracy caveat above points at, so it has
    # to keep working rather than being quietly upgraded to the analytic path.
    forced_fd = Gfn2NativeCalculator(
        param_path=_param_path(),
        charge=0.0,
        uhf=0,
        max_scf=80,
        scf_tol=1.0e-8,
        enable_d4=True,
        enable_d4_atm=False,
        enable_aes=False,
        d4_eeqbc=True,
    ).calculate_hessian(
        **_h2_payload(),
        relaxed=True,
        include_d4=True,
        include_aes=False,
        include_direct_pulay=True,
        hessian_mode="fd",
    )
    assert forced_fd.mode_used == "fd"


def test_ase_get_hessian_records_mode_used():
    pytest.importorskip("ase")
    from ase import Atoms
    from gfn2_rs import GFN2RSCalculator

    atoms = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]])
    atoms.calc = GFN2RSCalculator(
        param_path=_param_path(),
        charge=0.0,
        uhf=0,
        max_scf=80,
        scf_tol=1.0e-8,
        enable_d4=False,
        enable_d4_atm=False,
        enable_aes=False,
    )
    result = atoms.calc.get_hessian(include_d4=False, include_aes=False)
    assert result.mode_used == "analytic"
    assert atoms.calc.results["hessian_mode_used"] == "analytic"

    # An explicitly supplied Atoms object still wins over the attached one.
    stretched = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.90, 0.0, 0.0]])
    explicit = atoms.calc.get_hessian(stretched, include_d4=False, include_aes=False)
    assert explicit.mode_used == "analytic"
    assert (
        _max_abs_diff(explicit.hessian_ev_per_angstrom2, result.hessian_ev_per_angstrom2) > 1.0e-6
    )


def test_ase_explicit_methods_use_the_attached_atoms(tmp_path):
    """`atoms.calc = calc` must be enough for the documented "attached" path.

    ASE's `Atoms.calc` setter only forwards to `calc.set_atoms(atoms)`; the base
    `Calculator` has no such hook and sets `self.atoms` in `calculate`, so before
    `GFN2RSCalculator.set_atoms` existed every `_resolve_atoms` caller raised
    `RuntimeError("no ASE Atoms object supplied or attached")` unless a single
    point had happened to run first.
    """
    pytest.importorskip("ase")
    from gfn2_rs import GFN2RSCalculator

    atoms = _attached_h2_calculator()
    calc = atoms.calc
    # No single point yet: this is exactly the state that used to raise.
    assert calc.atoms is None
    assert calc._resolve_atoms(None) is atoms

    tda = calc.get_tda(n_states=1, spin_adaptation="multiplicity:1")
    assert tda.converged
    td_gradient = calc.get_td_gradient(state=1, spin_adaptation="multiplicity:1")
    assert len(td_gradient.forces_ev_per_angstrom) == 2
    hessian = calc.get_hessian(include_d4=False, include_aes=False)
    assert len(hessian.hessian_ev_per_angstrom2) == 6
    target = tmp_path / "attached.molden"
    assert calc.export_molden(str(target)) == str(target)
    assert "[Molden Format]" in target.read_text()

    # The constructor's own `atoms=` keyword goes through the same ASE setter.
    constructed = GFN2RSCalculator(atoms=atoms, param_path=_param_path(), charge=0.0, uhf=0)
    assert atoms.calc is constructed
    assert constructed._resolve_atoms(None) is atoms


def test_ase_attached_atoms_track_in_place_geometry_changes():
    """The attachment is the live Atoms object, not a snapshot.

    `self.atoms` is ASE's *copy* of the last calculated geometry, so resolving
    through it would silently answer for a stale geometry after an optimizer (or
    a plain `atoms.positions = ...`) has moved the atoms.
    """
    pytest.importorskip("ase")

    atoms = _attached_h2_calculator()
    calc = atoms.calc
    e_short = atoms.get_potential_energy()
    assert calc.atoms is not atoms  # ASE stored a copy, as documented

    atoms.positions[1, 0] = 1.40
    moved = calc.get_hessian(include_d4=False, include_aes=False)
    reference = calc.get_hessian(atoms.copy(), include_d4=False, include_aes=False)
    assert (
        _max_abs_diff(moved.hessian_ev_per_angstrom2, reference.hessian_ev_per_angstrom2) < 1.0e-8
    )
    # ...and the ASE cache still notices the move instead of replaying `e_short`.
    assert atoms.get_potential_energy() != e_short


def test_ase_unattached_calculator_still_reports_the_missing_atoms():
    pytest.importorskip("ase")
    from gfn2_rs import GFN2RSCalculator

    calc = GFN2RSCalculator(param_path=_param_path(), charge=0.0, uhf=0)
    with pytest.raises(RuntimeError, match="no ASE Atoms object supplied or attached"):
        calc.get_hessian()
    with pytest.raises(RuntimeError, match="no ASE Atoms object supplied or attached"):
        calc.get_tda()
    with pytest.raises(RuntimeError, match="no ASE Atoms object supplied or attached"):
        calc.get_td_gradient()
    with pytest.raises(RuntimeError, match="no ASE Atoms object supplied or attached"):
        calc.export_molden("unused.molden")


def test_ase_npt_md_actually_runs_under_pbc():
    """Operational PBC test the way a user would run it: a real NPT ensemble
    (Nose-Hoover thermostat + Parrinello-Rahman-style barostat) driven by ASE
    on a 3D-periodic cell, using the calculator's periodic energies, forces
    AND stress every step. This exercises the full PBC stack (Ewald
    electrostatics, image-resolved integrals, the stress virial) in actual
    dynamics rather than in single points; five steps are enough to prove the
    machinery turns over and stays finite while the cell itself moves.
    """
    pytest.importorskip("ase")
    import numpy as np
    from ase import Atoms, units
    from ase.md.npt import NPT
    from ase.md.velocitydistribution import MaxwellBoltzmannDistribution
    from gfn2_rs import GFN2RSCalculator

    # A small 3D-periodic H2 crystal (upper-triangular cell, as ase.md.npt
    # requires). Loose enough that five 0.5 fs steps stay well-behaved.
    a = 4.2  # Angstrom
    atoms = Atoms(
        "H2",
        positions=[[0.0, 0.0, 0.0], [0.78, 0.0, 0.0]],
        cell=[[a, 0.0, 0.0], [0.0, a, 0.0], [0.0, 0.0, a]],
        pbc=True,
    )
    atoms.calc = GFN2RSCalculator(
        param_path=_param_path(),
        charge=0.0,
        uhf=0,
        max_scf=120,
        scf_tol=1.0e-7,
        enable_d4=False,
        enable_d4_atm=False,
        enable_aes=False,
    )
    # The stress must actually be there - NPT silently needs it.
    stress0 = atoms.get_stress(voigt=False)
    assert stress0.shape == (3, 3)
    assert np.all(np.isfinite(stress0))
    e0 = atoms.get_potential_energy()
    v0 = atoms.get_volume()

    MaxwellBoltzmannDistribution(atoms, temperature_K=100.0)
    dyn = NPT(
        atoms,
        timestep=0.5 * units.fs,
        temperature_K=100.0,
        externalstress=1.0e-4 * units.GPa,
        ttime=25.0 * units.fs,
        pfactor=(75.0 * units.fs) ** 2 * 100.0 * units.GPa,
    )
    dyn.run(5)

    e1 = atoms.get_potential_energy()
    v1 = atoms.get_volume()
    assert np.isfinite(e1), "NPT drove the energy non-finite"
    assert np.all(np.isfinite(atoms.get_positions()))
    assert v1 > 0.0, "the barostat destroyed the cell"
    # The barostat must have actually MOVED the cell (the whole point of NPT):
    # with a finite external stress and thermal motion, five steps leave the
    # volume measurably different from the start.
    assert abs(v1 - v0) > 1.0e-10, f"cell never moved: V {v0} -> {v1}"
    # And the run must have stayed physically sane.
    assert abs(e1 - e0) < 5.0, f"energy exploded during NPT: {e0} -> {e1} eV"


def test_ase_nn_weights_refuses_the_workflows_that_would_ignore_it():
    """The NN-xTB scope guards fire BEFORE the weight file is ever opened.

    `nn_weights` swaps the potential-energy surface, so any workflow that ran
    through the plain-GFN2 native calculator would return GFN2 numbers under an
    NN-xTB calculator. `get_tda` and `get_td_gradient` still do, and still
    raise: the refusal is the LIBRARY's, not this wrapper's, because no
    excited-state solver here has been validated against a learned parameter
    shift. So do the periodic and stress paths, which the molecular-only Python
    entry point cannot serve either.

    `get_hessian` and `export_molden` are no longer on that list - both run on
    the learned surface now - so what is checked for them here is the opposite
    property: that they do NOT refuse, and that the keywords which would select
    a strategy the NN route does not have are refused by name instead of being
    dropped.

    A path that does not exist is deliberate: every assertion here must fail on
    a scope check, not on loading a model, which is what proves the guard runs
    first. That also keeps the test independent of any trained weight file.
    """

    from ase import Atoms
    from gfn2_rs import GFN2RSCalculator

    missing = "definitely-not-a-model.gfn2nn"

    def calc(**extra):
        return GFN2RSCalculator(
            param_path=_param_path(),
            charge=0.0,
            uhf=0,
            nn_weights=missing,
            **extra,
        )

    molecule = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]])
    molecule.calc = calc()
    for name, call in (
        ("get_tda", lambda c: c.get_tda(n_states=1)),
        ("get_td_gradient", lambda c: c.get_td_gradient(state=1)),
        ("get_orbital_energies", lambda c: c.get_orbital_energies()),
    ):
        with pytest.raises(NotImplementedError) as excinfo:
            call(molecule.calc)
        assert "NN-xTB" in str(excinfo.value), name

    # The two that DID move onto the NN surface must not be refused for being
    # unsupported. With a model path that does not exist they still fail - on
    # opening it - and that is the distinction being pinned: the failure is
    # about the missing file, not about the feature.
    for name, call in (
        ("get_hessian", lambda c: c.get_hessian()),
        ("export_molden", lambda c: c.export_molden("unused.molden")),
    ):
        with pytest.raises(Exception) as excinfo:  # noqa: PT011 - the type is the assertion
            call(molecule.calc)
        assert not isinstance(excinfo.value, NotImplementedError), (
            f"{name} still refuses the NN surface: {excinfo.value}"
        )
        assert missing in str(excinfo.value), f"{name} did not fail on the model file: {excinfo.value}"

    # Knobs with no NN counterpart are refused by name rather than ignored, and
    # before the model is opened - a silently dropped `hessian_mode="fd"` would
    # hand back an analytic Hessian the caller did not ask for.
    for kwargs in ({"hessian_mode": "fd"}, {"relaxed": False}, {"cphf_max_iter": 17}):
        with pytest.raises(NotImplementedError) as excinfo:
            molecule.calc.get_hessian(**kwargs)
        assert "NN" in str(excinfo.value), kwargs
    # ...and the defaults must still get through to the model load.
    with pytest.raises(Exception) as excinfo:  # noqa: PT011
        molecule.calc.get_hessian(hessian_mode="analytic", relaxed=True)
    assert not isinstance(excinfo.value, NotImplementedError)

    # Periodic input: molecular-only in this interface, and it must say so
    # rather than quietly evaluating plain GFN2.
    periodic = Atoms(
        "H2",
        positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]],
        cell=[[12.0, 0.0, 0.0], [0.0, 12.0, 0.0], [0.0, 0.0, 12.0]],
        pbc=True,
    )
    periodic.calc = calc()
    with pytest.raises(NotImplementedError) as excinfo:
        periodic.get_potential_energy()
    assert "molecular-only" in str(excinfo.value)

    # Options that are not part of the learned surface are refused, not dropped.
    spin = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]])
    spin.calc = calc(spin_polarized=True)
    with pytest.raises(NotImplementedError) as excinfo:
        spin.get_potential_energy()
    assert "learned surface" in str(excinfo.value)


def test_ase_without_nn_weights_is_unaffected_by_the_nn_plumbing():
    """The default path must be untouched: no NN branch, all four methods live.

    Guards this cheaply against a future edit that fires `_reject_if_nn` (or the
    `_calculate_nn` branch) on a calculator that never asked for NN-xTB.
    """

    atoms = _attached_h2_calculator()
    energy = atoms.get_potential_energy()
    assert energy == pytest.approx(atoms.calc.results["free_energy"])
    # No NN diagnostics on a plain run - their presence would mean the NN branch
    # ran for a calculator with `nn_weights=None`.
    assert "nn_used_fallback" not in atoms.calc.results
    # And the native-only workflows still work.
    assert atoms.calc.get_tda(n_states=1) is not None
