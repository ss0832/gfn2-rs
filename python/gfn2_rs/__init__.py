# SPDX-License-Identifier: GPL-3.0-or-later
"""Python interface for the native Rust periodic GFN2-xTB implementation."""

import os
from importlib.metadata import PackageNotFoundError, version as _dist_version

try:
    # Single source of truth: the version declared in pyproject.toml, read from
    # the installed distribution metadata. Bumping pyproject is therefore enough.
    __version__ = _dist_version("gfn2-rs-python")
except PackageNotFoundError:  # running from a source tree without an install
    __version__ = "0.0.0+unknown"

from ._native import (  # noqa: F401
    ANGSTROM_TO_BOHR,
    BOHR_TO_ANGSTROM,
    FORCE_HARTREE_PER_BOHR_TO_EV_PER_ANGSTROM,
    HARTREE_TO_EV,
    HESSIAN_HARTREE_PER_BOHR2_TO_EV_PER_ANGSTROM2,
    STRESS_HARTREE_PER_BOHR3_TO_EV_PER_ANGSTROM3,
    CalculationResult,
    Gfn2NativeCalculator,
    HessianResult,
    ParameterVector,
    TdaResult,
    TdaState,
    TdGradientResult,
    all_parameter_targets,
    parameter_targets_for_elements,
    profile_enabled,
    report_profile,
)


def default_param_path() -> str:
    """Return the ``GFN2_XTB_PARAM`` environment value."""
    path = os.environ.get("GFN2_XTB_PARAM")
    if not path:
        raise ValueError("set GFN2_XTB_PARAM or pass param_path explicitly")
    return path


try:  # Keep the native binding importable without ASE installed.
    from .ase import GFN2RSCalculator  # noqa: F401
except ImportError:  # pragma: no cover - optional dependency guard
    GFN2RSCalculator = None


__all__ = [
    "__version__",
    "ANGSTROM_TO_BOHR",
    "BOHR_TO_ANGSTROM",
    "FORCE_HARTREE_PER_BOHR_TO_EV_PER_ANGSTROM",
    "HARTREE_TO_EV",
    "HESSIAN_HARTREE_PER_BOHR2_TO_EV_PER_ANGSTROM2",
    "STRESS_HARTREE_PER_BOHR3_TO_EV_PER_ANGSTROM3",
    "CalculationResult",
    "Gfn2NativeCalculator",
    "HessianResult",
    "ParameterVector",
    "TdaResult",
    "TdaState",
    "TdGradientResult",
    "all_parameter_targets",
    "parameter_targets_for_elements",
    "profile_enabled",
    "report_profile",
    "GFN2RSCalculator",
    "default_param_path",
]
