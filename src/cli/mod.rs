// SPDX-License-Identifier: GPL-3.0-or-later
//! Command-line drivers, in the library so that the cargo-built binaries and
//! the Python console scripts (`gfn2-rs`, `gfn2-nn-train`, `gfn2-nn-eval`) run
//! exactly the same code.
//!
//! Every submodule exposes `cli_main(args: &[String]) -> i32`, taking the
//! argument list without argv[0] and returning the process exit code instead
//! of calling `std::process::exit`.

pub mod main_cli;
pub mod nn_eval_cli;
pub mod nn_train_cli;
