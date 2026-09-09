# SPDX-License-Identifier: GPL-3.0-or-later
"""Python interface for the native Rust periodic GFN2-xTB implementation."""

import os
from importlib.metadata import PackageNotFoundError, version as _dist_version
from typing import Optional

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
    nn_single_point,
    parameter_targets_for_elements,
    profile_enabled,
    report_profile,
    third_party_licenses,
)

try:
    # EXPERIMENTAL analytic third derivatives. Guarded so that a native
    # extension built before this surface existed still imports; rebuild the
    # extension (``maturin develop --release``) if these come back ``None``.
    from ._native import (  # noqa: F401
        THIRD_DERIVATIVE_HARTREE_PER_BOHR3_TO_EV_PER_ANGSTROM3,
        ThirdDerivativeResult,
    )
except ImportError:  # pragma: no cover - stale native extension
    THIRD_DERIVATIVE_HARTREE_PER_BOHR3_TO_EV_PER_ANGSTROM3 = None
    ThirdDerivativeResult = None

try:
    # EXPERIMENTAL NN-xTB, beyond the single point: a trained model held open
    # across calls, the fully analytic NN Hessian and the overlaid Molden
    # export. Guarded like the surface above so a native extension built before
    # these existed still imports.
    from ._native import (  # noqa: F401
        NnCalculator,
        NnHessianResult,
    )
except ImportError:  # pragma: no cover - stale native extension
    NnCalculator = None
    NnHessianResult = None


def default_param_path() -> Optional[str]:
    """Return the ``GFN2_XTB_PARAM`` environment value, or ``None`` when unset.

    A parameter file is no longer required: reading ``GFN2_XTB_PARAM`` (or
    passing ``param_path=...``) only overrides the parameter file that is
    bundled with the native extension, which falls back to the bundled
    ``param_gfn2-xtb.txt`` when neither is given.  ``None`` therefore means
    "use the bundled parameter file" and is not an error.
    """
    return os.environ.get("GFN2_XTB_PARAM") or None


#: Name of the trained NN-xTB model carried inside this package. Bumped by hand
#: at each release; ``tests/attribution.rs`` pins it against the file that is
#: actually present, so a bump that forgets the file (or a file that arrives
#: without the bump) fails the gate rather than shipping.
BUNDLED_MODEL_NAME = "nnxtb-v0.6.1-provisional.gfn2nn"


def bundled_model_path() -> str:
    """Absolute path to the trained NN-xTB model shipped inside this package.

    The EXPERIMENTAL NN-xTB surface takes a plain filesystem path -- the
    ``--nn-weights`` CLI flag, ``Gfn2NativeCalculator(nn_weights_path=...)`` and
    ``GFN2RSCalculator(nn_weights=...)`` all resolve it through the OS, relative
    to the working directory. That is fine inside a checkout or an unpacked
    release archive, where ``models/`` sits at the root, but a ``pip install``
    has no such root. This function is the answer for that case::

        import gfn2_rs
        atoms.calc = gfn2_rs.GFN2RSCalculator(nn_weights=gfn2_rs.bundled_model_path())

    The file is byte-identical to ``models/<name>`` in the source tree and in
    the release zip; only the distribution channel differs, and the two copies
    are pinned equal by ``tests/attribution.rs``. See ``models/README.md`` for
    what the model was trained on and how it scores, and
    ``docs/pip_reachability.md`` for which channel carries which copy.

    Raises:
        FileNotFoundError: when the installed distribution does not carry the
            model -- which means the wheel was built with the package data
            stripped. The message names the other places to get it.
    """
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", BUNDLED_MODEL_NAME)
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"gfn2_rs: the bundled NN-xTB model {BUNDLED_MODEL_NAME} is not present at {path}. "
            "This installation was built without its package data. Get the model from the "
            "release archive or the source tree (both carry it as models/"
            f"{BUNDLED_MODEL_NAME}) and pass that path explicitly."
        )
    return path


try:  # Keep the native binding importable without ASE installed.
    from .ase import GFN2RSCalculator  # noqa: F401
except ImportError:  # pragma: no cover - optional dependency guard
    GFN2RSCalculator = None


__all__ = [
    "__version__",
    "ANGSTROM_TO_BOHR",
    "BUNDLED_MODEL_NAME",
    "BOHR_TO_ANGSTROM",
    "FORCE_HARTREE_PER_BOHR_TO_EV_PER_ANGSTROM",
    "HARTREE_TO_EV",
    "HESSIAN_HARTREE_PER_BOHR2_TO_EV_PER_ANGSTROM2",
    "STRESS_HARTREE_PER_BOHR3_TO_EV_PER_ANGSTROM3",
    "THIRD_DERIVATIVE_HARTREE_PER_BOHR3_TO_EV_PER_ANGSTROM3",
    "CalculationResult",
    "Gfn2NativeCalculator",
    "HessianResult",
    "NnCalculator",
    "NnHessianResult",
    "ParameterVector",
    "TdaResult",
    "TdaState",
    "TdGradientResult",
    "ThirdDerivativeResult",
    "all_parameter_targets",
    "nn_single_point",
    "parameter_targets_for_elements",
    "profile_enabled",
    "report_profile",
    "third_party_licenses",
    "GFN2RSCalculator",
    "bundled_model_path",
    "default_param_path",
]
