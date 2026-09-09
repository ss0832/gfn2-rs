// SPDX-License-Identifier: GPL-3.0-or-later
extern crate gfn2_rs_core as gfn2_rs;
use gfn2_rs::{validate_h_to_rn_coverage, Gfn2Error, Gfn2Parameters, Result, GFN2_PARAM_ENV};

fn main() {
    if let Err(err) = run() {
        eprintln!("error: {err}");
        std::process::exit(2);
    }
}

fn run() -> Result<()> {
    let mut param_path = String::new();
    let mut verbose = false;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--param" | "-p" => {
                param_path = args
                    .next()
                    .ok_or_else(|| Gfn2Error::InvalidInput("--param needs a path".to_string()))?;
            }
            "--verbose" | "-v" => verbose = true,
            "--help" | "-h" => {
                println!("Usage: gfn2_check_elements [--param FILE] [--verbose]");
                println!(
                    "If --param is omitted, {GFN2_PARAM_ENV} is used; if that is unset too, the bundled param_gfn2-xtb.txt is used."
                );
                println!("Checks native GFN2-xTB element coverage from H/Z=1 through Rn/Z=86.");
                return Ok(());
            }
            other => {
                return Err(Gfn2Error::InvalidInput(format!(
                    "unknown argument: {other}"
                )))
            }
        }
    }

    let param_arg = (!param_path.is_empty()).then_some(param_path.as_str());
    let params = Gfn2Parameters::load(param_arg)?;
    let report = validate_h_to_rn_coverage(&params)?;
    println!(
        "element_coverage ok min_Z={} max_Z={} count={} shells={} aos_for_neutral_atom_set={}",
        report.min_z,
        report.max_z,
        report.item_count,
        report.total_shells,
        report.total_aos_neutral_atom_set,
    );
    println!("H(Z=1)..Rn(Z=86) is covered by the parameter file and native support tables");
    if verbose {
        println!("Z symbol ao shell_count ao_count primitives labels");
        for item in report.items {
            let prim = item
                .primitive_counts
                .iter()
                .map(|v| v.to_string())
                .collect::<Vec<_>>()
                .join(",");
            let labels = item.shell_labels.join(",");
            println!(
                "{:>2} {:<2} {:<8} {:>2} {:>3} {:<8} {}",
                item.z, item.symbol, item.ao_raw, item.shell_count, item.ao_count, prim, labels
            );
        }
    }
    Ok(())
}
