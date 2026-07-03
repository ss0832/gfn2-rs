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


def _param_path() -> str:
    path = os.environ.get("GFN2_XTB_PARAM")
    if not path:
        pytest.skip("GFN2_XTB_PARAM is required for runtime API smoke tests")
    if not Path(path).is_file():
        pytest.skip(f"GFN2_XTB_PARAM does not point to a file: {path}")
    return path


def _h2_payload():
    return {
        "numbers": [1, 1],
        "positions": [[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]],
        "unit": "angstrom",
    }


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
