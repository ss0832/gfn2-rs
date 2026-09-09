// SPDX-License-Identifier: GPL-3.0-or-later
//! Thin wrapper around [`gfn2_rs::cli::nn_train_cli`]; the driver itself lives
//! in the library so the `gfn2-nn-train` Python console script runs the same
//! code.
extern crate gfn2_rs_core as gfn2_rs;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    std::process::exit(gfn2_rs::cli::nn_train_cli::cli_main(&args));
}
