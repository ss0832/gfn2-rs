# SPDX-License-Identifier: GPL-3.0-or-later
"""The wheel must carry every licence document in ``dist-info/licenses``.

Why this exists. The ``_native`` extension module embeds LGPL-3.0 data (xtb
parameters, tblite spin constants, dftd4 tables), Apache-2.0 data (multicharge,
mctc-lib) and statically links dozens of MIT / Apache-2.0 Rust crates. Those
licences require their text and notices to accompany the binary; PEP 639
``license-files`` in ``pyproject.toml`` is what puts them into the wheel.

The required list is **derived from the repository**, not written out here: every
``LICENSES/*.txt`` that exists must ship. A hand-maintained list would let a new
licence file be added and forgotten, which is exactly the failure this guards.

Two checks, because they can disagree:

* the installed distribution's file list (what ``pip install`` produced);
* a built ``.whl`` when one is available, which is the artefact that is actually
  uploaded. Point ``GFN2_RS_WHEEL`` at one, or leave a wheel in
  ``target/wheels/`` or ``dist/``.
"""

from __future__ import annotations

import importlib.metadata as md
import os
import zipfile
from pathlib import Path

import pytest

DIST = "gfn2-rs-python"
ROOT = Path(__file__).resolve().parents[1]

# The documents that must travel regardless of what is in LICENSES/.
REQUIRED_ROOT_DOCS = [
    "LICENSE",
    "NOTICE",
    "THIRD_PARTY_NOTICES.md",
    "THIRD_PARTY_LICENSES_RUST.md",
]


def _required_names() -> list[str]:
    """Every licence document the wheel owes, derived from the repository."""
    names = list(REQUIRED_ROOT_DOCS)
    licences = sorted(p.name for p in (ROOT / "LICENSES").glob("*.txt"))
    assert licences, "LICENSES/ holds no .txt files; wrong repository root?"
    names.extend(f"LICENSES/{name}" for name in licences)
    return names


def _installed():
    try:
        return md.distribution(DIST)
    except md.PackageNotFoundError:
        pytest.skip(f"{DIST} is not installed")


def _version_tuple(v: str) -> tuple[int, ...]:
    out = []
    for part in v.split("."):
        digits = "".join(ch for ch in part if ch.isdigit())
        out.append(int(digits) if digits else 0)
    return tuple(out)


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


def test_installed_distribution_ships_every_licence_document():
    dist = _installed()
    if _version_tuple(dist.version) < (0, 6, 1):
        pytest.skip(f"{DIST} {dist.version} predates the licence bundling fix (0.6.1)")
    files = [str(f).replace("\\", "/") for f in (dist.files or [])]
    licences = [f for f in files if "/licenses/" in f]
    if not licences:
        # An editable install (``maturin develop``) records the source tree
        # rather than the wheel's own layout, so there is nothing to check
        # here. The wheel test below is the one that matters for a release.
        pytest.skip(
            f"{DIST} {dist.version} is installed without a dist-info/licenses listing "
            "(editable install); build a wheel and use the .whl test"
        )
    missing = [
        name
        for name in _required_names()
        if not any(f.endswith("/licenses/" + name) for f in files)
    ]
    assert not missing, f"dist-info/licenses lacks {missing}; present: {sorted(licences)}"


def test_built_wheel_ships_every_licence_document_and_nothing_it_should_not():
    """The artefact that actually gets uploaded."""
    wheel = _find_wheel()
    if wheel is None:
        pytest.skip(
            "no .whl found; run `maturin build --release --out dist` or set GFN2_RS_WHEEL"
        )
    with zipfile.ZipFile(wheel) as z:
        names = z.namelist()

    licences = [n for n in names if ".dist-info/licenses/" in n]
    assert licences, f"{wheel.name} has no dist-info/licenses entries"
    missing = [
        name
        for name in _required_names()
        if not any(n.endswith(".dist-info/licenses/" + name) for n in names)
    ]
    assert not missing, f"{wheel.name} lacks {missing}; present: {sorted(licences)}"

    # Every licence document has to be non-empty: an empty file satisfies a
    # file-list check and no licence.
    with zipfile.ZipFile(wheel) as z:
        for name in licences:
            assert z.getinfo(name).file_size > 200, f"{name} is {z.getinfo(name).file_size} bytes"

    # And the things that must NOT be in a wheel.
    for forbidden, why in [
        ("nnxtb_model.gfn2nn", "whatever was trained last, not a release artefact"),
        (".pdb", "MSVC debug symbols"),
        ("__pycache__", "stale bytecode"),
    ]:
        offenders = [n for n in names if forbidden in n]
        assert not offenders, f"{wheel.name} carries {offenders} ({why})"

    # Nothing from `data/` may ride along except the two parameter files that
    # are compiled into the extension anyway. Stated as a whitelist rather than
    # as a list of forbidden names: a guard that names what it bans only ever
    # catches the thing somebody already thought of.
    allowed_data = {"param_gfn2-xtb.txt", "param_spin_gfn2.txt"}
    strays = [
        n
        for n in names
        if "/data/" in n.replace("\\", "/")
        and n.replace("\\", "/").rsplit("/", 1)[-1] not in allowed_data
    ]
    assert not strays, f"{wheel.name} carries {strays} from data/"


def test_the_wheel_does_not_pretend_to_carry_the_docs():
    """`docs/` is deliberately not in the wheel, and nothing may claim it is.

    The licence obligations are met by ``dist-info/licenses``; ``docs/`` is
    421 kB of engineering notes with no licence text in it, and a wheel is a
    runtime artefact. What matters is that no runtime message sends a pip user
    to a file they do not have without saying so — see
    ``docs/pip_reachability.md``.
    """
    wheel = _find_wheel()
    if wheel is None:
        pytest.skip("no .whl found")
    with zipfile.ZipFile(wheel) as z:
        names = z.namelist()
    assert not [n for n in names if n.startswith("docs/")], (
        "docs/ is in the wheel; either that was deliberate (update "
        "docs/pip_reachability.md and this test) or an include glob is too wide"
    )


def test_native_module_reproduces_the_notices():
    _installed()
    gfn2_rs = pytest.importorskip("gfn2_rs")
    text = gfn2_rs.third_party_licenses()
    for needle in [
        "GNU GENERAL PUBLIC LICENSE",
        "! This file is part of multicharge.",
        "! Copyright (C) 2019-2020 Sebastian Ehlert",
        "## faer 0.24.0",
        "COPYING.EIGEN.MPL2",
        "MIT License",
        "GNU LESSER GENERAL PUBLIC LICENSE",
    ]:
        assert needle in text, f"third_party_licenses() lacks {needle!r}"
