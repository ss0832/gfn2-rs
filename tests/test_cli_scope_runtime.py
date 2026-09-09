# SPDX-License-Identifier: GPL-3.0-or-later
from __future__ import annotations

import math
import os
import re
import subprocess
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]

# CODATA, matching system::ANGSTROM_TO_BOHR. The shorter 1.8897259886 that
# used to appear here is a different number at the 1e-9 level, which is 4e-6
# bohr on a 30 angstrom cell -- enough to fail an exact-cell assertion.
ANGSTROM_TO_BOHR = 1.8897261246257702


def _param_args() -> list[str]:
    """Optional --param override.

    Since v0.5.0 the parameter file is bundled in the binary, so no environment
    setup is needed; GFN2_XTB_PARAM (when set and valid) is still forwarded to
    exercise the same resolution order the CLI uses.
    """
    path = os.environ.get("GFN2_XTB_PARAM")
    if path and Path(path).is_file():
        return ["--param", path]
    return []


def _cli_path() -> str:
    env_path = os.environ.get("GFN2_RS_CLI")
    if env_path:
        if not Path(env_path).is_file():
            pytest.skip(f"GFN2_RS_CLI does not point to a file: {env_path}")
        return env_path
    exe = "gfn2_rs.exe" if os.name == "nt" else "gfn2_rs"
    for profile in ("release", "debug"):
        candidate = ROOT / "target" / profile / exe
        if candidate.is_file():
            return str(candidate)
    pytest.skip("GFN2_RS_CLI is required, or build the gfn2_rs binary first")


def _run_cli(*args: str, timeout: int = 120) -> str:
    completed = subprocess.run(
        [_cli_path(), *_param_args(), *args],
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
        [_cli_path(), *_param_args(), *args],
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


def test_native_lbfgs_cell_relaxation_moves_the_lattice(tmp_path: Path) -> None:
    """`--opt-cell full` must relax the cell and say so in every output."""
    opt_xyz = tmp_path / "cell_opt.xyz"
    opt_trace = tmp_path / "cell_opt.tsv"
    out = _run_cli(
        "--xyz",
        "examples/h2_pbc_12a.xyz",
        "--opt-cell",
        "full",
        "--opt-max-iter",
        "12",
        "--opt-output",
        str(opt_xyz),
        "--opt-trace",
        str(opt_trace),
        "--opt-traj",
        "-",
    )
    assert _value(out, "opt_cell_mode") == "full"
    assert _value(out, "opt_converged") == "true"
    # The stress is relaxed below its tolerance, not merely reported.
    tolerance = _float(out, "opt_stress_tol_Eh_per_bohr3")
    assert _float(out, "opt_final_stress_max_Eh_per_bohr3") <= tolerance

    volume = _float(out, "opt_final_volume_bohr3")
    assert volume > 0.0
    # 12 angstrom cubed, before relaxation.
    start_volume = (12.0 * ANGSTROM_TO_BOHR) ** 3
    assert volume != pytest.approx(start_volume, abs=1.0e-6), "the cell must have moved"
    assert volume == pytest.approx(start_volume, rel=0.05), "and not by very much"

    # The relaxed geometry carries the relaxed cell, not the input one.
    header = opt_xyz.read_text().splitlines()[1]
    lattice = [float(x) for x in re.search(r'Lattice="([^"]+)"', header).group(1).split()]
    assert len(lattice) == 9
    written = abs(
        lattice[0] * (lattice[4] * lattice[8] - lattice[5] * lattice[7])
        - lattice[1] * (lattice[3] * lattice[8] - lattice[5] * lattice[6])
        + lattice[2] * (lattice[3] * lattice[7] - lattice[4] * lattice[6])
    )
    # The file is in angstrom; the reported volume is in bohr^3.
    assert written * (ANGSTROM_TO_BOHR**3) == pytest.approx(volume, rel=1.0e-6)

    # The trace carries the two cell columns.
    header = opt_trace.read_text().splitlines()[0].split("\t")
    assert "stress_max_Eh_per_bohr3" in header
    assert "volume_bohr3" in header


def test_cell_relaxation_of_a_slab_leaves_the_vacuum_axis_alone() -> None:
    """A slab may relax in its plane and nowhere else."""
    out = _run_cli(
        "--xyz",
        "examples/h2_slab.xyz",
        "--opt-cell",
        "full",
        "--opt-max-iter",
        "6",
        "--opt-traj",
        "-",
    )
    assert _value(out, "opt_cell_mode") == "full"
    c = _vector(out, "opt_final_lattice_bohr[2]")
    # The input's third vector is 30 angstrom along z and must be untouched.
    # `ANGSTROM_TO_BOHR` here is the CODATA value the crate uses
    # (`system::ANGSTROM_TO_BOHR`); the shorter 1.8897259886 is a different
    # number at the 1e-9 level and would miss by 4e-6 bohr.
    assert c[0] == 0.0 and c[1] == 0.0
    assert c[2] == pytest.approx(30.0 * ANGSTROM_TO_BOHR, abs=1.0e-9)
    # Every stress component that touches the vacuum axis is reported as zero.
    stress = _vector(out, "opt_final_stress_Eh_per_bohr3")
    for row in range(3):
        for col in range(3):
            if row == 2 or col == 2:
                assert stress[3 * row + col] == 0.0, (row, col)


def test_fixed_volume_cell_relaxation_is_refused_for_a_slab() -> None:
    out = _run_cli_expect_error(
        "--xyz",
        "examples/h2_slab.xyz",
        "--opt-cell",
        "volume",
        "--opt-max-iter",
        "2",
    )
    assert "all three axes periodic" in out


def test_explicit_spin_param_overrides_the_bundled_constants(tmp_path: Path) -> None:
    """An explicit --spin-param must win outright over the bundled table.

    Since v0.5.0 the spin constants are bundled, so --spinpol alone succeeds
    (see test_open_shell_spinpol_runtime_uses_bundled_spin_constants).  This
    checks the other half of the resolution order: a supplied file is actually
    read, and the bundle is neither used nor announced.
    """
    # ss sp pp sd pd dd, with W_ss(H) deliberately != the bundled -0.0716250.
    spin_file = tmp_path / "custom_spin.txt"
    spin_file.write_text("H  -0.1000000 0.0 0.0 0.0 0.0 0.0\n", encoding="utf-8")

    out = _run_cli(
        "--xyz",
        "examples/h2.xyz",
        "--electronic",
        "--charge",
        "1",
        "--uhf",
        "1",
        "--spinpol",
        "--spin-param",
        str(spin_file),
        "--max-scf",
        "200",
        "--scf-tol",
        "1e-7",
    )
    assert _value(out, "spinpol_enabled") == "true"
    assert "bundled spGFN2 spin constants" not in out
    # H2+ doublet: one unpaired electron shared as 0.5 per H s shell, so
    # E_spin = 1/2 * sum_A p_A^2 * W_ss = 1/2 * 2 * 0.25 * W_ss = W_ss / 4.
    assert _float(out, "spin_polarization_Eh") == pytest.approx(-0.025, abs=1e-9)


def test_invalid_explicit_spin_param_fails_instead_of_using_the_bundle(
    tmp_path: Path,
) -> None:
    """A malformed --spin-param file is an error, never a silent fallback."""
    spin_file = tmp_path / "broken_spin.txt"
    spin_file.write_text("Xx  -0.1 0.0 0.0 0.0 0.0 0.0\n", encoding="utf-8")

    out = _run_cli_expect_error(
        "--xyz",
        "examples/h2.xyz",
        "--electronic",
        "--charge",
        "1",
        "--uhf",
        "1",
        "--spinpol",
        "--spin-param",
        str(spin_file),
        "--max-scf",
        "80",
    )
    assert "invalid element in spin parameter file" in out
    assert "bundled spGFN2 spin constants" not in out
    assert "spin_polarization_Eh" not in out


def test_open_shell_spinpol_runtime_uses_bundled_spin_constants() -> None:
    """--spinpol with no --spin-param and no GFN2_SPIN_PARAM: never skipped.

    The spGFN2 constants ship in the binary (data/param_spin_gfn2.txt), so an
    open-shell spin-polarized run must work with nothing else supplied.
    """
    env_backup = os.environ.pop("GFN2_SPIN_PARAM", None)
    try:
        out = _run_cli(
            "--xyz",
            "examples/h2.xyz",
            "--electronic",
            "--charge",
            "1",
            "--uhf",
            "1",
            "--spinpol",
            "--max-scf",
            "200",
            "--scf-tol",
            "1e-7",
        )
    finally:
        if env_backup is not None:
            os.environ["GFN2_SPIN_PARAM"] = env_backup

    assert _value(out, "scf_converged") == "true"
    assert _value(out, "spinpol_enabled") == "true"
    # The bundled-constants note goes to stderr, which _run_cli folds into stdout.
    assert "bundled spGFN2 spin constants" in out
    # H2+ doublet: one unpaired electron, so the spin term must be non-zero.
    spin_energy = _float(out, "spin_polarization_Eh")
    assert spin_energy != 0.0
    assert -1.0 < spin_energy < 0.0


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
