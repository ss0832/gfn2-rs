# SPDX-License-Identifier: GPL-3.0-or-later
"""A ``pip install`` must be able to run the NN-xTB path without a checkout.

Why this exists. ``--nn-weights`` / ``nn_weights=`` take a plain filesystem
path, resolved by the OS against the working directory. Inside a checkout or an
unpacked release archive that is fine -- ``models/`` sits at the root. A
``pip install`` has no such root, so before 0.6.1 the wheel carried no model at
all and the documented invocation silently referred to a file the user did not
have. ``gfn2_rs.bundled_model_path()`` is the answer, and it is only true if
the wheel actually carries the file: hence these tests.

The end-to-end case matters more than the file-list ones. A model file that is
present but truncated, or written by an incompatible trainer, passes every
existence check and fails at the user's first call.
"""

from __future__ import annotations

import hashlib
import importlib.metadata as md
import os
import zipfile
from pathlib import Path

import pytest

DIST = "gfn2-rs-python"
ROOT = Path(__file__).resolve().parents[1]


def _gfn2_rs():
    return pytest.importorskip("gfn2_rs")


def _find_wheel() -> Path | None:
    env = os.environ.get("GFN2_RS_WHEEL")
    if env:
        path = Path(env)
        if not path.is_file():
            pytest.skip(f"GFN2_RS_WHEEL does not point at a file: {env}")
        return path
    candidates = sorted(
        (p for d in ("target/wheels", "dist") for p in (ROOT / d).glob("*.whl")),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    return candidates[0] if candidates else None


def test_bundled_model_path_points_at_a_real_file():
    gfn2_rs = _gfn2_rs()
    if not hasattr(gfn2_rs, "bundled_model_path"):
        pytest.skip("installed gfn2_rs predates bundled_model_path() (0.6.1)")
    path = Path(gfn2_rs.bundled_model_path())
    assert path.is_file(), f"bundled_model_path() returned {path}, which is not a file"
    assert path.name == gfn2_rs.BUNDLED_MODEL_NAME
    assert path.parent.name == "models"
    assert path.parent.parent.name == "gfn2_rs", (
        f"the model must live inside the importable package, not at {path.parent.parent}"
    )
    # Trained models are megabytes. A stub or a Git-LFS pointer would be bytes.
    assert path.stat().st_size > 1_000_000, f"{path.name} is only {path.stat().st_size} bytes"


def test_the_two_copies_of_the_model_are_the_same_bytes():
    """The wheel payload and the release-archive copy must not drift apart.

    Mirrors ``tests/attribution.rs``; kept here as well because this one runs
    against the INSTALLED package, so it also catches a stale ``pip install``
    left over from a previous release.
    """
    gfn2_rs = _gfn2_rs()
    if not hasattr(gfn2_rs, "bundled_model_path"):
        pytest.skip("installed gfn2_rs predates bundled_model_path() (0.6.1)")
    release = ROOT / "models" / gfn2_rs.BUNDLED_MODEL_NAME
    if not release.is_file():
        pytest.skip(f"no source-tree copy at models/{gfn2_rs.BUNDLED_MODEL_NAME}")
    installed = Path(gfn2_rs.bundled_model_path())
    a = hashlib.sha256(release.read_bytes()).hexdigest()
    b = hashlib.sha256(installed.read_bytes()).hexdigest()
    assert a == b, (
        f"models/{gfn2_rs.BUNDLED_MODEL_NAME} ({a[:16]}) and the installed copy at "
        f"{installed} ({b[:16]}) are different weights"
    )


def test_built_wheel_carries_the_model_inside_the_package():
    wheel = _find_wheel()
    if wheel is None:
        pytest.skip("no .whl found; run `maturin build --release` or set GFN2_RS_WHEEL")
    with zipfile.ZipFile(wheel) as z:
        names = z.namelist()
        models = [n for n in names if n.startswith("gfn2_rs/models/") and n.endswith(".gfn2nn")]
        assert models, (
            f"{wheel.name} carries no gfn2_rs/models/*.gfn2nn, so bundled_model_path() "
            "would raise for every pip user"
        )
        for name in models:
            assert z.getinfo(name).file_size > 1_000_000, f"{name} is truncated"


def test_installed_distribution_lists_the_model():
    try:
        dist = md.distribution(DIST)
    except md.PackageNotFoundError:
        pytest.skip(f"{DIST} is not installed")
    files = [str(f).replace("\\", "/") for f in (dist.files or [])]
    if not any(f.startswith("gfn2_rs/") for f in files):
        pytest.skip("editable install: the record describes the source tree, not the wheel")
    assert any(f.startswith("gfn2_rs/models/") and f.endswith(".gfn2nn") for f in files), (
        "the installed distribution lists no model under gfn2_rs/models/"
    )


def test_the_bundled_model_actually_runs_and_shifts_the_surface():
    """The file loads, and it moves the energy off plain GFN2.

    The shift is the assertion that a file-list check cannot make: a model that
    loads but leaves the surface untouched would mean the overlay never
    applied. ``used_fallback`` is the one legitimate way that happens, so it is
    reported rather than asserted away.
    """
    gfn2_rs = _gfn2_rs()
    if not hasattr(gfn2_rs, "bundled_model_path"):
        pytest.skip("installed gfn2_rs predates bundled_model_path() (0.6.1)")
    result = gfn2_rs.nn_single_point(
        numbers=[8, 1, 1],
        positions=[
            [0.0, 0.0, 0.119262],
            [0.0, 0.763239, -0.477047],
            [0.0, -0.763239, -0.477047],
        ],
        nn_weights_path=gfn2_rs.bundled_model_path(),
        unit="angstrom",
    )
    energy = result["energy"]
    baseline = result["baseline_energy"]
    assert energy == pytest.approx(baseline, abs=1.0), (
        f"NN energy {energy} Eh is nowhere near the GFN2 baseline {baseline} Eh; "
        "the overlay is not a correction to this surface"
    )
    if result["used_fallback"]:
        pytest.skip(f"model fell back to plain GFN2: {result['fallback_reason']}")
    assert energy != baseline, "the overlay applied but changed nothing"
    assert 0.0 <= result["head_saturation"] < 1.0, (
        f"head saturation {result['head_saturation']} is at or past the clamp bound"
    )


def test_the_bundled_model_drives_the_ase_calculator():
    """The ASE route is the one most users take, so check it end to end.

    ``GFN2RSCalculator(nn_weights=...)`` supports energies, forces and charges
    on molecules. Forces matter more than energy here: they are the analytic
    gradient of the LEARNED surface (the correction's own dependence on the
    geometry is differentiated, not frozen), so a finite difference of the
    energy is what shows the pair is consistent rather than the overlay having
    been applied to the energy alone.
    """
    gfn2_rs = _gfn2_rs()
    if not hasattr(gfn2_rs, "bundled_model_path"):
        pytest.skip("installed gfn2_rs predates bundled_model_path() (0.6.1)")
    if gfn2_rs.GFN2RSCalculator is None:
        pytest.skip("ASE is not installed")
    Atoms = pytest.importorskip("ase").Atoms

    def water():
        return Atoms(
            "OH2",
            positions=[
                [0.0, 0.0, 0.119262],
                [0.0, 0.763239, -0.477047],
                [0.0, -0.763239, -0.477047],
            ],
        )

    atoms = water()
    atoms.calc = gfn2_rs.GFN2RSCalculator(nn_weights=gfn2_rs.bundled_model_path())
    energy = atoms.get_potential_energy()
    forces = atoms.get_forces()
    assert forces.shape == (3, 3)

    if atoms.calc.results.get("nn_used_fallback"):
        pytest.skip(f"model fell back to plain GFN2: {atoms.calc.results['nn_fallback_reason']}")

    plain = water()
    plain.calc = gfn2_rs.GFN2RSCalculator()
    assert energy != plain.get_potential_energy(), (
        "the ASE calculator returned the plain-GFN2 energy: nn_weights was ignored"
    )

    # Central difference of the NN energy against the reported NN force, on the
    # oxygen's z coordinate. Loose tolerance: this is a wiring check, not the
    # gradient acceptance test (that one lives in the Rust suite).
    step = 1.0e-3
    shifted = []
    for sign in (+1, -1):
        probe = water()
        probe.positions[0, 2] += sign * step
        probe.calc = gfn2_rs.GFN2RSCalculator(nn_weights=gfn2_rs.bundled_model_path())
        shifted.append(probe.get_potential_energy())
    fd = -(shifted[0] - shifted[1]) / (2.0 * step)
    assert fd == pytest.approx(forces[0, 2], abs=2.0e-2), (
        f"force {forces[0, 2]} eV/A disagrees with the finite difference {fd} eV/A; "
        "the energy and the gradient are not describing the same surface"
    )


def _nn_water_calculator():
    gfn2_rs = _gfn2_rs()
    if not hasattr(gfn2_rs, "bundled_model_path"):
        pytest.skip("installed gfn2_rs predates bundled_model_path() (0.6.1)")
    if gfn2_rs.GFN2RSCalculator is None:
        pytest.skip("ASE is not installed")
    Atoms = pytest.importorskip("ase").Atoms
    atoms = Atoms(
        "OH2",
        positions=[
            [0.0, 0.0, 0.119262],
            [0.0, 0.763239, -0.477047],
            [0.0, -0.763239, -0.477047],
        ],
    )
    atoms.calc = gfn2_rs.GFN2RSCalculator(nn_weights=gfn2_rs.bundled_model_path())
    return gfn2_rs, atoms


def test_ase_get_hessian_runs_on_the_nn_surface():
    """`get_hessian` used to refuse an `nn_weights=` calculator; it now runs.

    The matrix must be the LEARNED one, so the check that matters is that it
    differs from the plain-GFN2 Hessian of the same geometry. Symmetry and
    dimension are cheap sanity checks on top; the numerical acceptance test for
    the analytic NN Hessian lives in the Rust suite, where it is compared with
    the semi-numerical route.
    """
    gfn2_rs, atoms = _nn_water_calculator()
    result = atoms.calc.get_hessian()
    h = atoms.calc.results["hessian"]
    assert h.shape == (9, 9)
    assert result.dimension == 9
    assert abs(h - h.T).max() < 1.0e-8, "the NN Hessian is not symmetric"

    if atoms.calc.results["nn_used_fallback"]:
        assert result.source == "plain-gfn2-analytic-fallback"
        pytest.skip("model fell back to plain GFN2")
    assert result.source == "exact-nn-pes-analytic-cphf-plus-parameter-response"
    assert atoms.calc.results["hessian_mode_used"] == "analytic"

    plain = atoms.copy()
    plain.calc = gfn2_rs.GFN2RSCalculator()
    plain.calc.get_hessian(plain)
    assert abs(h - plain.calc.results["hessian"]).max() > 1.0e-6, (
        "the NN Hessian equals the plain-GFN2 one; nn_weights was ignored"
    )


def test_ase_export_molden_writes_the_overlaid_wavefunction(tmp_path):
    """The exported basis must carry the learned `shell.exp` shift.

    Comparing against a plain-GFN2 export of the same geometry is what shows
    that: identical files would mean the exporter was handed the baseline
    result rather than the overlaid one.
    """
    gfn2_rs, atoms = _nn_water_calculator()
    out = tmp_path / "nn.molden"
    returned = atoms.calc.export_molden(out)
    assert Path(returned) == out
    text = out.read_text()
    assert "[Molden Format]" in text
    assert "[GTO]" in text

    plain_atoms = atoms.copy()
    plain_atoms.calc = gfn2_rs.GFN2RSCalculator()
    plain_out = tmp_path / "plain.molden"
    plain_atoms.calc.export_molden(plain_out)
    assert text != plain_out.read_text(), (
        "the NN export is byte-identical to the plain-GFN2 one; the overlaid "
        "basis exponents did not reach the exporter"
    )


def test_ase_still_refuses_the_excited_state_on_the_nn_surface():
    """TDA is a library-level gap, not a binding one, and must stay refused.

    `gfn2_rs --nn-weights --tda` refuses too. A wrapper that answered here
    would be inventing a capability: no excited-state solver in this project
    has been validated against a learned parameter shift.
    """
    _gfn2_rs, atoms = _nn_water_calculator()
    for call in (
        lambda c: c.get_tda(n_states=1),
        lambda c: c.get_td_gradient(state=1),
    ):
        with pytest.raises(NotImplementedError) as excinfo:
            call(atoms.calc)
        assert "NN-xTB" in str(excinfo.value)
