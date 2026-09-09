# SPDX-License-Identifier: GPL-3.0-or-later
"""The console scripts installed by the wheel (PEP 621 ``[project.scripts]``).

``maturin develop`` / ``pip install`` puts ``gfn2-rs``, ``gfn2-nn-train`` and
``gfn2-nn-eval`` next to the interpreter (``Scripts`` on Windows, ``bin``
elsewhere); each one calls the same Rust CLI as the cargo-built binary.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest


SCRIPT_DIR = Path(sys.executable).resolve().parent


def _console_script(name: str) -> str:
    exe = f"{name}.exe" if os.name == "nt" else name
    candidate = SCRIPT_DIR / exe
    if candidate.is_file():
        return str(candidate)
    found = shutil.which(name)
    if found:
        return found
    pytest.skip(
        f"console script {name!r} is not installed; run "
        "`maturin develop --release --features python` first"
    )


@pytest.mark.parametrize("script", ["gfn2-rs", "gfn2-nn-train", "gfn2-nn-eval"])
def test_console_script_help_exits_zero(script: str) -> None:
    completed = subprocess.run(
        [_console_script(script), "--help"],
        text=True,
        errors="replace",
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=120,
        check=False,
    )
    assert completed.returncode == 0, completed.stdout
    assert "Usage" in completed.stdout, completed.stdout


@pytest.mark.parametrize("script", ["gfn2-nn-train", "gfn2-nn-eval"])
def test_dataset_help_says_the_caller_supplies_the_data(script: str) -> None:
    """Neither tool has a default dataset, and the help has to say so.

    ``--dataset`` names data the caller supplies; there is nothing shipped for
    it to fall back on, so a run cannot start without it. A user reading
    ``--help`` should learn that before running, not after, and should be told
    where the format is written down. See ``docs/pip_reachability.md``.
    """
    completed = subprocess.run(
        [_console_script(script), "--help"],
        text=True,
        errors="replace",
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=120,
        check=False,
    )
    assert completed.returncode == 0, completed.stdout
    text = completed.stdout
    # Both phrases are kept on one line of the help on purpose; a wrapped
    # assertion would pass or fail on where the line break landed.
    assert "There is no default" in text, text
    assert "docs/nn-xtb.md" in text, text


def test_nn_train_without_a_dataset_refuses_and_names_the_flag(tmp_path) -> None:
    """No ``--dataset`` is an error, not a run against a fixed relative path.

    A default source would name a path most callers do not have, and would let
    a run silently pick up whatever happened to sit there. The refusal has to
    name the flag and say where the format is documented.
    """
    completed = subprocess.run(
        [_console_script("gfn2-nn-train"), "--epochs", "1"],
        cwd=tmp_path,
        text=True,
        errors="replace",
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=300,
        check=False,
    )
    assert completed.returncode != 0, completed.stdout
    text = completed.stdout
    assert "--dataset is required" in text, text
    assert "There is no default" in text, text
    # And it says where the format is written down, rather than only reporting
    # a missing argument.
    assert "docs/nn-xtb.md" in text, text
