# SPDX-License-Identifier: GPL-3.0-or-later
from __future__ import annotations

import math
import os
import re
import subprocess
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]


def _param_path() -> str:
    path = os.environ.get("GFN2_XTB_PARAM")
    if not path:
        pytest.skip("GFN2_XTB_PARAM is required for CLI scope validation")
    if not Path(path).is_file():
        pytest.skip(f"GFN2_XTB_PARAM does not point to a file: {path}")
    return path


def _cli_path() -> str:
    env_path = os.environ.get("GFN2_RS_CLI")
    if env_path:
        if not Path(env_path).is_file():
            pytest.skip(f"GFN2_RS_CLI does not point to a file: {env_path}")
        return env_path
    exe = "gfn2_rs.exe" if os.name == "nt" else "gfn2_rs"
    candidate = ROOT / "target" / "release" / exe
    if not candidate.is_file():
        pytest.skip("GFN2_RS_CLI is required, or build target/release/gfn2_rs first")
    return str(candidate)


def _run_cli(*args: str, timeout: int = 120) -> str:
    completed = subprocess.run(
        [_cli_path(), "--param", _param_path(), *args],
        cwd=ROOT,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=timeout,
        check=False,
    )
    if completed.returncode != 0:
        raise AssertionError(completed.stdout)
    return completed.stdout


def _run_cli_expect_error(*args: str, timeout: int = 120) -> str:
    completed = subprocess.run(
        [_cli_path(), "--param", _param_path(), *args],
        cwd=ROOT,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=timeout,
        check=False,
    )
    assert completed.returncode != 0, completed.stdout
    return completed.stdout


def _value(text: str, key: str) -> str:
    match = re.search(rf"^{re.escape(key)}\s+(.+)$", text, re.MULTILINE)
    assert match, f"missing {key} in:\n{text}"
    return match.group(1).strip()


def _float(text: str, key: str) -> float:
    value = float(_value(text, key).split()[0])
    assert math.isfinite(value), key
    return value


def _vector(text: str, key: str) -> list[float]:
    return [float(x) for x in _value(text, key).split()]


def _assert_opposite(lhs: list[float], rhs: list[float], tol: float = 1.0e-8) -> None:
    assert len(lhs) == len(rhs)
    for a, b in zip(lhs, rhs):
        assert abs(a + b) <= tol


def test_gamma_energy_gradient_td_and_td_gradient_are_physical() -> None:
    out = _run_cli(
        "--xyz",
        "examples/h2.xyz",
        "--electronic",
        "--charge",
        "0",
        "--uhf",
        "0",
        "--no-d4",
        "--no-d4-atm",
        "--no-aes-scf",
        "--gradients",
        "--td-gfn2",
        "--td-gfn2-states",
        "1",
        "--td-spin",
        "multiplicity:1",
        "--td-gfn2-gradient-state",
        "1",
        "--max-scf",
        "100",
        "--scf-tol",
        "1e-8",
    )
    assert _value(out, "scf_converged") == "true"
    assert _float(out, "total_Eh") < 0.0
    assert _float(out, "td_gfn2_state[0]_Eh") > 0.0
    assert _float(out, "td_gfn2_gradient_excitation_Eh") > 0.0
    assert _value(out, "td_gfn2_converged") == "true"
    assert _value(out, "td_gfn2_gradient_z_converged") == "true"
    _assert_opposite(
        _vector(out, "analytic_force[0]_Eh_per_bohr"),
        _vector(out, "analytic_force[1]_Eh_per_bohr"),
    )


def test_periodic_gamma_kpoint_stress_and_td_are_physical() -> None:
    out = _run_cli(
        "--xyz",
        "examples/h2_pbc_12a.xyz",
        "--electronic",
        "--charge",
        "0",
        "--uhf",
        "0",
        "--no-d4",
        "--no-d4-atm",
        "--no-aes-scf",
        "--kgrid",
        "2",
        "1",
        "1",
        "--gradients",
        "--stress",
        "--td-gfn2",
        "--td-gfn2-states",
        "1",
        "--td-spin",
        "multiplicity:1",
        "--max-scf",
        "100",
        "--scf-tol",
        "1e-8",
    )
    assert _value(out, "scf_converged") == "true"
    assert _float(out, "total_Eh") < 0.0
    assert _value(out, "kpoints_h0_diag") == "2"
    assert _value(out, "td_gfn2_converged") == "true"
    assert _value(out, "td_gfn2_reference") == "closed-shell-kpoint-bloch-multiplicity-1"
    assert _float(out, "td_gfn2_state[0]_Eh") > 0.0
    stress = _vector(out, "analytic_stress_Eh_per_bohr3")
    assert len(stress) == 9
    assert all(math.isfinite(x) for x in stress)


def test_native_lbfgs_uses_analytical_gradient() -> None:
    out_dir = ROOT / "target" / "scope_runtime"
    out_dir.mkdir(parents=True, exist_ok=True)
    opt_xyz = out_dir / "h2_opt.xyz"
    opt_trace = out_dir / "h2_opt.tsv"
    opt_xyz.unlink(missing_ok=True)
    opt_trace.unlink(missing_ok=True)
    out = _run_cli(
        "--xyz",
        "examples/h2.xyz",
        "--electronic",
        "--charge",
        "0",
        "--uhf",
        "0",
        "--no-d4",
        "--no-d4-atm",
        "--no-aes-scf",
        "--optimize",
        "--opt-max-iter",
        "2",
        "--opt-grad-tol",
        "1e-1",
        "--opt-output",
        str(opt_xyz),
        "--opt-trace",
        str(opt_trace),
        "--max-scf",
        "80",
        "--scf-tol",
        "1e-8",
    )
    assert _value(out, "opt_converged") == "true"
    assert _float(out, "opt_total_Eh") < 0.0
    assert _float(out, "opt_grad_max_Eh_per_bohr") < 1.0e-1
    assert opt_xyz.is_file()
    assert opt_trace.is_file()


def test_open_shell_requires_external_spin_parameters() -> None:
    out = _run_cli_expect_error(
        "--xyz",
        "examples/h2.xyz",
        "--electronic",
        "--charge",
        "1",
        "--uhf",
        "1",
        "--td-gfn2",
        "--td-gfn2-states",
        "1",
        "--td-spin",
        "multiplicity:2",
        "--max-scf",
        "80",
    )
    assert "requires --spin-param FILE" in out


def test_open_shell_spinpol_runtime_when_spin_params_are_provided() -> None:
    spin_param = os.environ.get("GFN2_SPIN_PARAM")
    if not spin_param:
        pytest.skip("GFN2_SPIN_PARAM is required for physical open-shell spin tests")
    if not Path(spin_param).is_file():
        pytest.skip(f"GFN2_SPIN_PARAM does not point to a file: {spin_param}")
    out = _run_cli(
        "--xyz",
        "examples/ferrocene.xyz",
        "--electronic",
        "--charge",
        "1",
        "--uhf",
        "1",
        "--spinpol",
        "--spin-param",
        spin_param,
        "--no-d4",
        "--no-d4-atm",
        "--no-aes-scf",
        "--td-gfn2",
        "--td-gfn2-states",
        "2",
        "--td-spin",
        "multiplicity:2",
        "--max-scf",
        "500",
        "--scf-tol",
        "1e-6",
        "--mix",
        "0.05",
        timeout=300,
    )
    assert _value(out, "scf_converged") == "true"
    assert _value(out, "spinpol_enabled") == "true"
    assert _value(out, "td_gfn2_converged") == "true"
    assert _value(out, "td_gfn2_reference") == "open-shell-gamma-spin-conserving-multiplicity-2"
    assert _float(out, "td_gfn2_state[0]_Eh") > 0.0
