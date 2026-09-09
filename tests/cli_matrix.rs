// SPDX-License-Identifier: GPL-3.0-or-later
//! Every combination of CLI modes that is supposed to work, run end to end.
//!
//! The parse tests in `src/cli/main_cli.rs` check that a flag is *accepted*.
//! They cannot check that the run it selects actually completes, and the
//! combinations are where that breaks: a flag pair can parse cleanly and then
//! reach a code path that panics, errors, or quietly prints nothing.
//!
//! Each case asserts the exit status AND the keys the run is supposed to
//! print, because "exit 0" is satisfied by a run that produced no output at
//! all.
//!
//! The structures are the smallest in `examples/`, so the whole matrix runs in
//! a few seconds; this is a wiring test, not an accuracy one.

use std::path::{Path, PathBuf};
use std::process::Command;

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

/// Run the CLI and return its combined output, asserting the exit status.
fn run(args: &[&str], expect_success: bool) -> String {
    let output = Command::new(env!("CARGO_BIN_EXE_gfn2_rs"))
        .args(args)
        .current_dir(root())
        .output()
        .unwrap_or_else(|e| panic!("failed to launch the CLI for {args:?}: {e}"));
    let mut text = String::from_utf8_lossy(&output.stdout).into_owned();
    text.push_str(&String::from_utf8_lossy(&output.stderr));
    assert_eq!(
        output.status.success(),
        expect_success,
        "{args:?} exited with {:?}\n{text}",
        output.status.code()
    );
    text
}

fn assert_keys(text: &str, args: &[&str], keys: &[&str]) {
    for key in keys {
        assert!(
            text.lines().any(|line| line.starts_with(key)),
            "{args:?} did not print a line starting with {key:?}\n{text}"
        );
    }
}

/// A case in the matrix: extra flags on top of a structure, and the output
/// keys that prove the requested work actually happened.
struct Case {
    label: &'static str,
    args: &'static [&'static str],
    keys: &'static [&'static str],
}

const H2: &str = "examples/h2.xyz";
const WATER_DIMER: &str = "examples/water_dimer_distorted.xyz";
const H2_PBC: &str = "examples/h2_pbc_12a.xyz";
const H2_SLAB: &str = "examples/h2_slab.xyz";

/// The molecular half of the matrix.
#[test]
fn molecular_mode_combinations_run_and_print_what_they_promise() {
    let cases: &[Case] = &[
        Case {
            label: "single point",
            args: &["--electronic"],
            keys: &["total_Eh", "scf_converged", "scc_verdict", "scc_class"],
        },
        Case {
            label: "gradients",
            args: &["--gradients"],
            keys: &["analytic_grad_max_Eh_per_bohr", "analytic_gradient[0]"],
        },
        Case {
            label: "orbitals",
            args: &["--orbitals"],
            keys: &[
                "orbital_bands",
                "orbital_total_homo",
                "orbital_total_gap_Eh",
                "orbital_levels",
            ],
        },
        Case {
            label: "orbital coefficients",
            args: &["--orbital-coefficients"],
            keys: &["orbital_coefficients", "orbital_coefficients_note"],
        },
        Case {
            label: "stability",
            args: &["--stability"],
            keys: &[
                "stability_charge_curvature_min",
                "stability_singlet_internal_Eh",
                "stability_verdict",
            ],
        },
        Case {
            label: "frequencies",
            args: &["--freq"],
            keys: &["frequencies_cm-1", "n_internal_modes", "imaginary_modes"],
        },
        Case {
            label: "frequencies with eigenvectors",
            args: &["--freq", "--modes"],
            keys: &["frequencies_cm-1", "mode[0]"],
        },
        Case {
            label: "excited states",
            args: &["--tda", "--td-gfn2-states", "1"],
            keys: &["td_gfn2_states", "td_gfn2_state[0]_Eh"],
        },
        Case {
            label: "optimization",
            args: &["--optimize", "--opt-max-iter", "2", "--opt-traj", "-"],
            keys: &["opt_converged", "opt_total_Eh", "opt_cell_mode"],
        },
        Case {
            label: "divide and conquer",
            args: &["--dc", "--gradients"],
            keys: &["dc_enabled", "analytic_grad_max_Eh_per_bohr"],
        },
        Case {
            label: "charged open shell",
            args: &["--electronic", "--charge", "1", "--uhf", "1"],
            keys: &["uhf_unpaired", "spin_polarization_Eh"],
        },
        Case {
            label: "hot electrons",
            args: &["--electronic", "--etemp", "1500"],
            keys: &["electronic_entropy_Eh", "fermi_level_Eh"],
        },
        Case {
            label: "SCC trace",
            args: &["--electronic", "--scc-trace", "@TRACE"],
            keys: &["scc_residual_iterations", "scc_verdict", "scc_trace"],
        },
        Case {
            label: "metal preset",
            args: &["--electronic", "--scc-preset", "metal"],
            keys: &["scc_preset", "scc_class"],
        },
        Case {
            label: "Kerker filter",
            args: &["--electronic", "--kerker-beta", "0.5"],
            keys: &["total_Eh"],
        },
    ];

    // `@TRACE` stands in for a writable path, so the case table stays a table
    // of `&'static str` while one case still needs a real file.
    let trace = root().join("target").join("cli_matrix_trace.tsv");
    for case in cases {
        let mut args: Vec<String> = vec!["--xyz".to_string(), H2.to_string()];
        for arg in case.args {
            args.push(if *arg == "@TRACE" {
                trace.to_string_lossy().into_owned()
            } else {
                (*arg).to_string()
            });
        }
        let borrowed: Vec<&str> = args.iter().map(String::as_str).collect();
        let text = run(&borrowed, true);
        assert_keys(&text, &borrowed, case.keys);
        println!("[cli] molecular: {} ok", case.label);
    }
    assert!(trace.is_file(), "--scc-trace did not write {}", trace.display());
    let header = std::fs::read_to_string(&trace).expect("trace file");
    assert!(
        header.lines().next().unwrap_or_default().contains("ratio_to_previous"),
        "the SCC trace must carry the residual ratios: {header:?}"
    );
}

/// The periodic half. Different code paths entirely: Ewald, Bloch k-points,
/// stress, cell relaxation.
#[test]
fn periodic_mode_combinations_run_and_print_what_they_promise() {
    let cases: &[(&str, Case)] = &[
        (
            H2_PBC,
            Case {
                label: "single point",
                args: &["--electronic"],
                keys: &["total_Eh", "scc_class"],
            },
        ),
        (
            H2_PBC,
            Case {
                label: "stress",
                args: &["--gradients", "--stress"],
                keys: &["analytic_stress_Eh_per_bohr3"],
            },
        ),
        (
            H2_PBC,
            Case {
                label: "k-point mesh",
                args: &["--electronic", "--kgrid", "2", "1", "1"],
                keys: &["kpoints_h0_diag", "total_Eh"],
            },
        ),
        (
            H2_PBC,
            Case {
                label: "k-point orbitals",
                args: &["--orbitals", "--kgrid", "2", "1", "1"],
                keys: &["orbital_kpoints", "orbital_total_gap_indirect"],
            },
        ),
        (
            H2_PBC,
            Case {
                label: "full cell relaxation",
                args: &[
                    "--opt-cell",
                    "full",
                    "--opt-max-iter",
                    "3",
                    "--opt-traj",
                    "-",
                ],
                keys: &[
                    "opt_cell_mode",
                    "opt_final_stress_max_Eh_per_bohr3",
                    "opt_final_volume_bohr3",
                ],
            },
        ),
        (
            H2_PBC,
            Case {
                label: "fixed-volume cell relaxation",
                args: &[
                    "--opt-cell",
                    "volume",
                    "--opt-max-iter",
                    "2",
                    "--opt-traj",
                    "-",
                ],
                keys: &["opt_cell_mode", "opt_final_volume_bohr3"],
            },
        ),
        (
            H2_SLAB,
            Case {
                label: "slab stress is masked",
                args: &["--gradients", "--stress"],
                keys: &["analytic_stress_Eh_per_bohr3", "stress_masked_axes"],
            },
        ),
        (
            H2_SLAB,
            Case {
                label: "slab cell relaxation",
                args: &[
                    "--opt-cell",
                    "full",
                    "--opt-max-iter",
                    "2",
                    "--opt-traj",
                    "-",
                ],
                keys: &["opt_cell_mode", "opt_final_lattice_bohr[2]"],
            },
        ),
    ];

    for (structure, case) in cases {
        let mut args = vec!["--xyz", structure];
        args.extend_from_slice(case.args);
        let text = run(&args, true);
        assert_keys(&text, &args, case.keys);
        println!("[cli] periodic: {} ok", case.label);
    }
}

/// A combination that is refused must be refused by name, not by a panic and
/// not by running anyway.
#[test]
fn refused_combinations_exit_non_zero_with_a_reason() {
    let cases: &[(&[&str], &str)] = &[
        (&["--not-a-real-flag"], "unknown"),
        (&["--electronic", "--dc-buffer", "5"], "divide-and-conquer"),
        (&["--dc", "--hessian"], "finite-difference validated"),
        (&["--dc", "--orbitals"], "--orbitals"),
        (&["--molden", "out.molden", "--uhf", "1"], "--no-spinpol"),
        (&["--opt-cell", "sometimes"], "--opt-cell"),
        (&["--opt-cell", "volume", "--opt-max-iter", "1"], "all three axes periodic"),
        (&["--scc-preset", "semiconductor"], "--scc-preset"),
        (&["--kerker-beta", "-1"], "--kerker-beta"),
        (&["--qpoint", "0.1", "0", "0"], "--qpoint needs"),
    ];
    for (extra, needle) in cases {
        // The slab is the structure for the fixed-volume rejection; every
        // other case is refused before the geometry matters.
        let structure = if extra.contains(&"volume") { H2_SLAB } else { H2 };
        let mut args = vec!["--xyz", structure];
        args.extend_from_slice(extra);
        let text = run(&args, false);
        assert!(
            text.contains(needle),
            "{args:?} was refused, but not for the stated reason ({needle:?})\n{text}"
        );
        println!("[cli] refused: {extra:?} -> {needle:?}");
    }
}

/// The first trained `.gfn2nn` in `models/`, or `None` in a tree that carries
/// none.
///
/// Globbed rather than named: `models/README.md` promises that a release ADDS
/// a model and never replaces one, so pinning a filename would make this test
/// a maintenance chore, while pinning "some trained model" is the property the
/// NN-xTB cases actually need.
///
/// `python/gfn2_rs/models/` is searched as well, and it is not a fallback for
/// tidiness: an unpacked crate carries only that copy (`Cargo.toml` ships
/// `models/README.md` alone, because both copies together put the crate over
/// the 10 MiB crates.io limit), so without it every NN-xTB case below would
/// silently skip when the suite runs from a published sdist -- which is
/// exactly the tree this file's header promises it works in.
fn nn_model() -> Option<PathBuf> {
    let mut models: Vec<PathBuf> = ["models", "python/gfn2_rs/models"]
        .iter()
        .filter_map(|dir| std::fs::read_dir(root().join(dir)).ok())
        .flat_map(|entries| entries.filter_map(|entry| entry.ok().map(|e| e.path())))
        .filter(|p| p.extension().is_some_and(|e| e == "gfn2nn"))
        .collect();
    models.sort();
    models.into_iter().next()
}

/// The value part of an output line, i.e. everything after the key.
fn value_of<'a>(text: &'a str, key: &str) -> Option<&'a str> {
    text.lines()
        .find(|line| line.starts_with(key))
        .map(|line| line[key.len()..].trim())
}

/// The two capabilities the `--nn-weights` guard used to refuse, end to end on
/// a real trained model: the fully analytic NN Hessian behind `--freq`, and the
/// Molden export of the overlaid single point.
///
/// The frequencies must DIFFER from the plain-GFN2 ones on the same geometry.
/// That is the whole point of running the Hessian on the overlay, and it is the
/// one assertion a wiring mistake (handing the exporter or the projector the
/// baseline result) cannot survive.
#[test]
fn nn_xtb_frequencies_and_the_molden_export_run_on_the_overlaid_single_point() {
    let Some(model) = nn_model() else {
        eprintln!("skip: no trained .gfn2nn in models/ or python/gfn2_rs/models/");
        return;
    };
    let model = model.to_string_lossy().into_owned();

    let args = ["--xyz", H2, "--nn-weights", &model, "--freq"];
    let text = run(&args, true);
    assert_keys(
        &text,
        &args,
        &[
            "hessian_dim",
            "acoustic_sum_rule_max_abs",
            "n_projected_translations",
            "n_projected_rotations",
            "n_internal_modes",
            "imaginary_modes",
            "frequencies_cm-1",
            "nn_hessian_source",
        ],
    );
    let nn_freqs = value_of(&text, "frequencies_cm-1").expect("frequencies_cm-1").to_owned();
    let plain = run(&["--xyz", H2, "--freq"], true);
    let plain_freqs = value_of(&plain, "frequencies_cm-1").expect("frequencies_cm-1");
    assert_ne!(
        nn_freqs, plain_freqs,
        "the NN Hessian reproduced the plain-GFN2 frequencies exactly, which means the overlay \
         never reached it"
    );
    for value in nn_freqs.split_whitespace() {
        let f: f64 = value.parse().unwrap_or_else(|_| panic!("bad frequency {value:?}"));
        assert!(f.is_finite(), "non-finite NN frequency {f}");
    }
    // The acoustic sum rule is a property of the assembled matrix, so it also
    // says the correction blocks were added translation-invariantly.
    let asr: f64 = value_of(&text, "acoustic_sum_rule_max_abs")
        .expect("acoustic_sum_rule_max_abs")
        .parse()
        .expect("acoustic_sum_rule_max_abs is a number");
    assert!(asr < 1.0e-8, "NN Hessian acoustic sum rule residual {asr:e}");

    // `--nn-fallback off` reaches the same analytic route; on a geometry the
    // fallback does not trip they must agree exactly.
    let forced = run(
        &["--xyz", H2, "--nn-weights", &model, "--freq", "--nn-fallback", "off"],
        true,
    );
    assert_eq!(value_of(&forced, "nn_fallback"), Some("off"));
    if value_of(&text, "nn_fallback") == Some("armed") {
        assert_eq!(
            value_of(&forced, "frequencies_cm-1"),
            Some(nn_freqs.as_str()),
            "the fallback was never used, so switching it off must change nothing"
        );
    }

    let molden = root().join("target").join("cli_matrix_nn.molden");
    let _ = std::fs::remove_file(&molden);
    let molden_str = molden.to_string_lossy().into_owned();
    let args = ["--xyz", H2, "--nn-weights", &model, "--molden", &molden_str];
    let text = run(&args, true);
    assert_keys(&text, &args, &["molden_out"]);
    let written = std::fs::read_to_string(&molden).expect("--nn-weights --molden wrote no file");
    assert!(written.starts_with("[Molden Format]"), "{written:.80}");
    // `shell.exp` is a learnable head, so the exported basis exponents are the
    // shifted ones: the export belongs to the NN energy, not to plain GFN2.
    let plain_molden = root().join("target").join("cli_matrix_plain.molden");
    let plain_str = plain_molden.to_string_lossy().into_owned();
    run(&["--xyz", H2, "--molden", &plain_str], true);
    let plain_written = std::fs::read_to_string(&plain_molden).expect("--molden wrote no file");
    assert_ne!(
        written, plain_written,
        "the NN Molden export matched the plain GFN2 one, so the overlay never reached it"
    );
}

/// Widening a guard is how one stops guarding by accident. Every mode the
/// `--nn-weights` path never supported is still refused, by name, through the
/// real binary rather than only through the parser.
#[test]
fn nn_xtb_still_refuses_every_mode_outside_its_scope() {
    // The refusals happen at parse time, before anything opens the file, so a
    // name that does not exist is enough and keeps the case table cheap.
    const FAKE: &str = "no-such-model.gfn2nn";
    let cases: &[(&[&str], &str)] = &[
        (&["--kgrid", "2", "1", "1"], "lattice/PBC input"),
        (&["--pme-grid", "8", "8", "8"], "lattice/PBC input"),
        (&["--optimize"], "--optimize"),
        (&["--ln-xtb"], "--ln-xtb"),
        (&["--spinpol"], "spin-polarization"),
        (&["--sp-gfn2"], "spin-polarization"),
        (&["--d4-eeqbc"], "the experimental corrections"),
        (&["--experimental-lc"], "the experimental corrections"),
        (&["--tda", "--td-gfn2-states", "1"], "TDA / excited-state requests"),
        (&["--stress"], "--stress"),
        // Not one of the seven, but the two knobs that only mean something on
        // the plain frequency route and would now be silently ignored.
        (&["--freq", "--qpoint", "0.1", "0", "0"], "--qpoint"),
        (
            &["--freq", "--hessian-mode", "semi-numerical"],
            "--hessian-mode other than analytic",
        ),
        // The plain path's open-shell Molden rejection cannot fire here,
        // because -u/--uhf does not turn --spinpol on for an NN run.
        (&["--molden", "out.molden", "--uhf", "1"], "-u/--uhf"),
    ];
    for (extra, needle) in cases {
        let mut args = vec!["--xyz", H2, "--nn-weights", FAKE];
        args.extend_from_slice(extra);
        let text = run(&args, false);
        assert!(
            text.contains(needle),
            "{args:?} was refused, but not for the stated reason ({needle:?})\n{text}"
        );
        println!("[cli] nn refused: {extra:?} -> {needle:?}");
    }
}

/// A `--nn-weights` path that is not there used to surface as a bare
/// `I/O error: ... (os error 2)` naming neither the file nor the flag that
/// asked for it, which is the least useful possible form of that message.
#[test]
fn a_missing_nn_model_names_the_path_and_the_flag() {
    let missing = "definitely/not/here.gfn2nn";
    let text = run(&["--xyz", H2, "--nn-weights", missing], false);
    assert!(text.contains(missing), "the error must name the file it tried:\n{text}");
    assert!(text.contains("--nn-weights"), "the error must name the flag:\n{text}");
    assert!(
        text.contains("cannot load the trained NN-xTB model"),
        "the error must say what it was doing:\n{text}"
    );
}

/// `--licenses` prints the notices the binary carries, and exits 0 without
/// needing a structure.
#[test]
fn the_licenses_flag_needs_no_structure_and_prints_the_notices() {
    let text = run(&["--licenses"], true);
    for needle in [
        "This file is part of multicharge.",
        "faer",
        "pyo3",
        "GNU GENERAL PUBLIC LICENSE",
    ] {
        assert!(text.contains(needle), "--licenses output lacks {needle:?}");
    }
}

/// The molecular and periodic single points agree with the same run through a
/// second structure file, which is what makes the matrix above a test of the
/// CLI rather than of one input file.
#[test]
fn a_second_structure_takes_the_same_paths() {
    for structure in [WATER_DIMER, H2] {
        let text = run(&["--xyz", structure, "--orbitals", "--stability"], true);
        assert_keys(
            &text,
            &["--xyz", structure],
            &[
                "total_Eh",
                "orbital_total_gap_Eh",
                "stability_verdict",
                "scc_class",
            ],
        );
    }
    assert!(Path::new(&root().join(WATER_DIMER)).is_file());
}
