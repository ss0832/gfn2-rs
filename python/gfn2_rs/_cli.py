# SPDX-License-Identifier: GPL-3.0-or-later
"""Console-script entry points for the native GFN2-RS command line drivers.

Installing the package (``maturin develop`` / ``pip install``) puts ``gfn2-rs``,
``gfn2-nn-train`` and ``gfn2-nn-eval`` on ``PATH``; each one calls straight into
the same Rust CLI the cargo-built binaries use, so the output and exit codes are
identical.
"""

import sys

from ._native import cli_gfn2_rs, cli_nn_eval, cli_nn_train


def gfn2_rs_main():
    """Entry point of the ``gfn2-rs`` command."""
    raise SystemExit(cli_gfn2_rs(sys.argv[1:]))


def nn_train_main():
    """Entry point of the ``gfn2-nn-train`` command."""
    raise SystemExit(cli_nn_train(sys.argv[1:]))


def nn_eval_main():
    """Entry point of the ``gfn2-nn-eval`` command."""
    raise SystemExit(cli_nn_eval(sys.argv[1:]))
