// SPDX-License-Identifier: GPL-3.0-or-later
//! **EXPERIMENTAL** validation driver and output-form front end for the
//! analytic third derivatives (`E^xyz`).
//!
//! For each requested term class it prints
//! `max |analytic E^xyz - FD(analytic Hessian of the same class)|`, so a
//! mismatch is attributable to one kernel instead of to the total.
//!
//! The finite difference is the five-point central rule. Differencing an
//! analytic second derivative to probe a third leaves the three-point
//! truncation carrying the fifth derivative, which is the same order as the
//! target accuracy for the steep repulsion kernel; both stencils are reported.
//!
//! `--form dense|block|vec` then assembles the tensor once more in the
//! requested public output form and prints its invariants (and, with
//! `--compare-forms`, the max disagreement between the three forms, which must
//! be round-off because all three accumulate into one sink). `--out` writes the
//! selected form as a TSV.
extern crate gfn2_rs_core as gfn2_rs;
use gfn2_rs::hessian::{
    compute_hessian, d4_hessian_analytic, repulsion_hessian, HessianMode, HessianOptions,
};
use gfn2_rs::third_derivatives::{
    cn_third_derivatives, compute_classical_third_derivatives_with_options,
    compute_third_derivatives, third_index, ClassicalThirdDerivativeOptions, ThirdDerivativeForm,
    ThirdDerivativeOptions, ThirdDerivativeRequest, ThirdDerivativeResult, MAX_FULL_TENSOR_NDIM,
};
use gfn2_rs::nn::calculator::load_nn_calculator;
use gfn2_rs::nn::third_derivative::{nn_third_derivatives, NnThirdDerivativeMode};
use gfn2_rs::{
    run_electronic_core, CoordinationOptions, D4Options, ElectronicOptions, ElectronicResult,
    Gfn2Error, Gfn2Parameters, Gfn2PbcModel, Matrix, PeriodicSystem, Result, GFN2_PARAM_ENV,
};
use std::{env, fs};

/// Width-0 `dexp` coordination-number steepness of the H0 chain; the same value
/// `hessian_pulay` uses, so the FD oracle differentiates the same CN the
/// analytic blocks do.
const CN_STEEPNESS: f64 = 16.0;

fn main() {
    if let Err(err) = run() {
        eprintln!("error: {err}");
        std::process::exit(2);
    }
}

fn run() -> Result<()> {
    let cli = Cli::parse(env::args().skip(1).collect())?;
    let param_arg = (!cli.param_path.is_empty()).then_some(cli.param_path.as_str());
    let params = Gfn2Parameters::load(param_arg)?;
    let mut system = PeriodicSystem::from_xyz_file(&cli.xyz_path)?;
    if cli.angstrom {
        system.convert_angstrom_to_bohr();
    }
    if system.lattice.is_some() {
        return Err(Gfn2Error::InvalidInput(
            "cubic_check is molecular only; the xyz carries a lattice".to_string(),
        ));
    }
    let template = Gfn2PbcModel::new(params);
    let nat = system.atoms.len();
    let ndim = 3 * nat;
    // The finite-difference comparison and the `dense` output form both build
    // the full tensor; `--no-fd --form block|vec` does not, and is the way to
    // run this binary above the cap.
    let needs_full = cli.fd || cli.form == ThirdDerivativeForm::Dense || cli.compare_forms;
    if needs_full && ndim > MAX_FULL_TENSOR_NDIM {
        return Err(Gfn2Error::InvalidInput(format!(
            "cubic_check's finite-difference comparison and its `dense` output form both build \
             the FULL tensor, capped at 3N = {MAX_FULL_TENSOR_NDIM}; this system has 3N = {ndim}. \
             Use --no-fd with --form block or --form vec, which never materialize 3N^3"
        )));
    }
    let charges = if cli.charges_path.is_empty() {
        vec![0.0; nat]
    } else {
        gfn2_rs::system::parse_charges_file(&cli.charges_path, nat)?
    };
    let mut d4 = D4Options::default();
    d4.atm_enabled = cli.atm;

    println!("cubic_check xyz {}", cli.xyz_path);
    println!("atoms {nat}");
    println!("ndim {ndim}");
    println!("fd_step_bohr {:.6e}", cli.step);
    println!("tolerance {:.6e}", cli.tol);
    println!("output_form {}", cli.form.as_str());

    // SCC-only reference: the electronic third-derivative batch covers the
    // fixed-density block of exactly this term selection (no D4, no AES).
    let mut electronic_options = ElectronicOptions::default();
    electronic_options.enable_d4 = false;
    electronic_options.enable_d4_atm = false;
    electronic_options.enable_aes_scf = false;

    // On the NN path the tensor is assembled at the parameters the network
    // produced for THIS geometry, so `model` becomes the overlaid model and
    // the electronic reference becomes the network's own converged SCC.
    // Everything downstream is unchanged: this binary already assembles from
    // a (model, electronic) pair and never assumes which parameters made it.
    let (model, nn_reference) = if cli.nn_weights.is_empty() {
        (template.clone(), None)
    } else {
        if cli.fd {
            return Err(Gfn2Error::InvalidInput(
                "--nn-weights needs --no-fd: this binary's finite-difference oracles displace a \
                 PLAIN-GFN2 energy closure, so comparing them against an NN tensor would measure \
                 the difference between two PESs rather than a derivative error. The sanctioned \
                 NN reference is the central difference of the analytic NN Hessian, which \
                 `nn::third_derivative`'s own tests run."
                    .to_string(),
            ));
        }
        if !cli.electronic {
            return Err(Gfn2Error::InvalidInput(
                "--nn-weights needs the electronic block: the network's correction is a shift of \
                 the SCC parameters, so a classical-only tensor would be plain GFN2 with extra \
                 steps"
                    .to_string(),
            ));
        }
        let mode = match cli.nn_mode.as_str() {
            "frozen" => NnThirdDerivativeMode::FrozenParameters,
            "chain" => NnThirdDerivativeMode::Chain,
            other => {
                return Err(Gfn2Error::InvalidInput(format!(
                    "--nn-mode {other:?}: expected `frozen` or `chain`"
                )))
            }
        };
        let calc = load_nn_calculator(std::path::Path::new(&cli.nn_weights))?;
        let eval = calc.evaluate(&system, &template, &electronic_options)?;
        println!("nn_model {}", cli.nn_weights);
        println!("nn_mode {}", mode.label());
        println!("nn_saturation {:.6}", eval.saturation_fraction());
        println!("nn_fallback {}", eval.used_fallback);
        if mode == NnThirdDerivativeMode::Chain && !eval.used_fallback {
            // Ask for the tensor purely so the library's own refusal - which
            // names every missing group - is what the user sees, rather than a
            // shorter message invented here.
            nn_third_derivatives(
                &system,
                &eval,
                mode,
                ThirdDerivativeOptions::all_available(),
                &ThirdDerivativeRequest::block(vec![0]),
            )?;
        }
        (eval.overlaid_model.clone(), Some(eval.electronic.clone()))
    };

    // One reference, shared by the finite-difference rows and the output-form
    // summary, so `--form` never pays for a second SCF.
    let electronic_reference = if let Some(reference) = nn_reference {
        println!("electronic_scf_iterations {}", reference.iterations);
        Some(reference)
    } else if cli.electronic {
        let electronic = run_electronic_core(&system, &model, electronic_options)?;
        if !electronic.converged {
            return Err(Gfn2Error::InvalidInput(
                "the SCC-only reference SCF did not converge; the electronic third-derivative \
                 check needs a converged reference"
                    .to_string(),
            ));
        }
        println!("electronic_scf_iterations {}", electronic.iterations);
        Some(electronic)
    } else {
        None
    };

    let mut worst = 0.0_f64;
    let mut rows: Vec<(String, f64, f64)> = Vec::new();

    if cli.fd && cli.repulsion {
        let options = ClassicalThirdDerivativeOptions {
            include_repulsion: true,
            include_d4: false,
            d4,
        };
        let analytic = tensor(&system, &model, None, options)?;
        let (five, three) = fd_third(&system, cli.step, |s| {
            repulsion_hessian(s, &model).map(|(_, h)| h)
        })?;
        let e5 = max_diff(&analytic, ndim, &five);
        let e3 = max_diff(&analytic, ndim, &three);
        worst = worst.max(e5);
        rows.push(("repulsion".to_string(), e5, e3));
        report_invariants("repulsion", &analytic, ndim, nat);
    }

    if cli.fd && cli.d4 {
        let pair_only = D4Options {
            atm_enabled: false,
            ..d4
        };
        let options = ClassicalThirdDerivativeOptions {
            include_repulsion: false,
            include_d4: true,
            d4: pair_only,
        };
        let analytic = tensor(&system, &model, Some(&charges), options)?;
        let (five, three) = fd_third(&system, cli.step, |s| {
            d4_hessian_analytic(s, &model, &charges, pair_only).map(|(_, h)| h)
        })?;
        let e5 = max_diff(&analytic, ndim, &five);
        let e3 = max_diff(&analytic, ndim, &three);
        worst = worst.max(e5);
        rows.push(("d4_pair".to_string(), e5, e3));
        report_invariants("d4_pair", &analytic, ndim, nat);

        if cli.atm {
            let options = ClassicalThirdDerivativeOptions {
                include_repulsion: false,
                include_d4: true,
                d4,
            };
            let full = tensor(&system, &model, Some(&charges), options)?;
            let (five, three) = fd_third(&system, cli.step, |s| {
                d4_hessian_analytic(s, &model, &charges, d4).map(|(_, h)| h)
            })?;
            let e5 = max_diff(&full, ndim, &five);
            let e3 = max_diff(&full, ndim, &three);
            worst = worst.max(e5);
            rows.push(("d4_pair_plus_atm".to_string(), e5, e3));
            report_invariants("d4_pair_plus_atm", &full, ndim, nat);
        }
    }

    if cli.fd && cli.electronic {
        let electronic = electronic_reference
            .as_ref()
            .expect("the SCC reference is built whenever --electronic is on");

        // Oracle: the analytic FROZEN-density Hessian of the same terms. The
        // coordination-number VALUE has to follow the geometry (the analytic
        // Hessian evaluates hdiag(CN) at the geometry it is called at), so an FD
        // that froze it would be differentiating a different function.
        let frozen_total = |s: &PeriodicSystem| -> Result<Matrix> {
            let mut frozen: ElectronicResult = electronic.clone();
            frozen.coordination_numbers = cn_third_derivatives(
                s,
                CoordinationOptions {
                    cutoff: model.cutoffs.coordination,
                    smooth_width: 0.0,
                    steepness: CN_STEEPNESS,
                },
            )?
            .cn;
            Ok(compute_hessian(
                s,
                &model,
                &frozen,
                HessianOptions {
                    include_fixed_charge: true,
                    include_d4: false,
                    include_aes_frozen: false,
                    include_cphf_response: false,
                    include_direct_pulay: true,
                    mode: HessianMode::Analytic,
                    ..Default::default()
                },
            )?
            .hessian)
        };

        let electronic_only = compute_third_derivatives(
            &system,
            &model,
            electronic,
            ThirdDerivativeOptions::electronic_only(),
            &ThirdDerivativeRequest::FullTensor,
        )?;
        let analytic = electronic_only.tensor.clone().ok_or_else(|| {
            Gfn2Error::InvalidInput("full third-derivative tensor was not produced".to_string())
        })?;
        println!(
            "electronic_block_energy_Eh {:.12e}",
            electronic_only.electronic_energy
        );
        // Subtracting the analytic repulsion Hessian isolates the electronic
        // block; both sides are analytic, so the subtraction is exact.
        let (five, three) = fd_third(&system, cli.step, |s| {
            let mut h = frozen_total(s)?;
            let (_, rep) = repulsion_hessian(s, &model)?;
            for (dst, src) in h.as_mut_slice().iter_mut().zip(rep.as_slice()) {
                *dst -= *src;
            }
            Ok(h)
        })?;
        let e5 = max_diff(&analytic, ndim, &five);
        let e3 = max_diff(&analytic, ndim, &three);
        worst = worst.max(e5);
        rows.push(("electronic_fixed_density".to_string(), e5, e3));
        report_invariants("electronic_fixed_density", &analytic, ndim, nat);

        let combined = compute_third_derivatives(
            &system,
            &model,
            electronic,
            ThirdDerivativeOptions {
                include_classical: true,
                classical: ClassicalThirdDerivativeOptions {
                    include_repulsion: true,
                    include_d4: false,
                    d4,
                },
                ..ThirdDerivativeOptions::all_available()
            },
            &ThirdDerivativeRequest::FullTensor,
        )?
        .tensor
        .ok_or_else(|| {
            Gfn2Error::InvalidInput("full third-derivative tensor was not produced".to_string())
        })?;
        let (five, three) = fd_third(&system, cli.step, frozen_total)?;
        let e5 = max_diff(&combined, ndim, &five);
        let e3 = max_diff(&combined, ndim, &three);
        worst = worst.max(e5);
        rows.push(("repulsion_plus_electronic".to_string(), e5, e3));
        report_invariants("repulsion_plus_electronic", &combined, ndim, nat);

        // A five-point and a three-point stencil that agree to several digits
        // are not measuring FD truncation - they are measuring a real
        // disagreement between the two analytic objects. Say so, rather than
        // leaving the operator to read it as noise.
        //
        // (Historical note: this diagnostic was added when it fired on the
        // water dimer because `hessian_pulay::cn_h0_hessian_with_density`
        // screened whole AO pairs on `|S| <= 1e-18`, which also discarded the
        // `b_grad (x) grad CN` cross term - a term proportional to the
        // overlap GRADIENT, which is ordinary for an s-p pair whose overlap
        // vanishes by symmetry. That guard is fixed; the check stays because
        // the stencil-agreement signature is the right way to tell a real
        // disagreement from truncation.)
        let electronic_e5 = rows
            .iter()
            .filter(|(name, _, _)| name.starts_with("electronic") || name.starts_with("repulsion_plus"))
            .fold(0.0_f64, |acc, (_, e5, _)| acc.max(*e5));
        let electronic_e3 = rows
            .iter()
            .filter(|(name, _, _)| name.starts_with("electronic") || name.starts_with("repulsion_plus"))
            .fold(0.0_f64, |acc, (_, _, e3)| acc.max(*e3));
        if electronic_e5 > cli.tol && (electronic_e5 - electronic_e3).abs() < 0.1 * electronic_e5 {
            println!(
                "note: the five-point and three-point stencils agree to within 10% here, so \
                 this deviation is NOT finite-difference truncation - the analytic third \
                 derivative and the finite difference of compute_hessian genuinely disagree. \
                 The tensor itself is validated independently against a twice-finite- \
                 differenced frozen-density ENERGY in third_derivatives::response3::tests::\
                 hessian_shadow_matches_the_frozen_density_energy_fd, so start by checking the \
                 analytic Hessian this run differenced."
            );
        }
    }

    for (name, e5, e3) in &rows {
        println!("max_abs_diff_Eh_per_bohr3 {name} 5pt {e5:.12e} 3pt {e3:.12e}");
    }
    if cli.fd {
        println!("max_abs_diff_Eh_per_bohr3 overall {worst:.12e}");
    }

    report_forms(
        &system,
        &model,
        electronic_reference.as_ref(),
        &charges,
        d4,
        &cli,
    )?;

    if cli.fd && worst > cli.tol {
        return Err(Gfn2Error::InvalidInput(format!(
            "third-derivative finite-difference check failed: max_abs={worst:.3e} > tol={:.3e}",
            cli.tol
        )));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Output forms
// ---------------------------------------------------------------------------

/// The term selection the output-form section assembles: whatever the term
/// flags asked for, in ONE tensor. The `--form` summary is about how the tensor
/// comes back, not about which kernels are in it.
fn form_options(cli: &Cli, d4: D4Options, electronic: bool) -> ThirdDerivativeOptions {
    ThirdDerivativeOptions {
        include_classical: cli.repulsion || cli.d4,
        classical: ClassicalThirdDerivativeOptions {
            include_repulsion: cli.repulsion,
            include_d4: cli.d4,
            d4,
        },
        include_electronic: electronic,
        electronic: Default::default(),
    }
}

/// Assemble once in `request`'s form, going through whichever public entry
/// point the term selection needs.
fn assemble(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    electronic: Option<&ElectronicResult>,
    charges: &[f64],
    d4: D4Options,
    cli: &Cli,
    request: &ThirdDerivativeRequest,
) -> Result<ThirdDerivativeResult> {
    match electronic {
        Some(reference) => compute_third_derivatives(
            system,
            model,
            reference,
            form_options(cli, d4, true),
            request,
        ),
        None => compute_classical_third_derivatives_with_options(
            system,
            model,
            Some(charges),
            ClassicalThirdDerivativeOptions {
                include_repulsion: cli.repulsion,
                include_d4: cli.d4,
                d4,
            },
            request,
        ),
    }
}

fn report_forms(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    electronic: Option<&ElectronicResult>,
    charges: &[f64],
    d4: D4Options,
    cli: &Cli,
) -> Result<()> {
    let nat = system.atoms.len();
    let ndim = 3 * nat;
    let coordinates = match &cli.block_coords {
        Some(list) => {
            // Range-check HERE, not only in the sink: the default unit vectors
            // below index by coordinate, so an out-of-range value would panic
            // before the library's explicit error could fire.
            for &c in list {
                if c >= ndim {
                    return Err(Gfn2Error::InvalidInput(format!(
                        "--block-coords names coordinate {c}, out of range for 3N = {ndim} \
                         (coordinates are 0-based, 3 * atom + axis)"
                    )));
                }
            }
            list.clone()
        }
        None => {
            // Defaulting to every coordinate would hold 3N matrices of
            // 3N x 3N -- the same 3N^3 doubles the dense cap just refused. Make
            // the caller name the coordinates instead of quietly spending it.
            if ndim > MAX_FULL_TENSOR_NDIM {
                return Err(Gfn2Error::InvalidInput(format!(
                    "with 3N = {ndim} the block/vec forms default to all {ndim} coordinates, \
                     which holds {ndim} matrices of {ndim} x {ndim} = the same 3N^3 doubles the \
                     dense cap (3N = {MAX_FULL_TENSOR_NDIM}) refuses; pass --block-coords with \
                     the coordinates you actually need, or --vectors FILE"
                )));
            }
            (0..ndim).collect()
        }
    };
    let vectors = match &cli.vectors {
        Some(list) => list.clone(),
        // Default to the unit vectors of the selected coordinates, so
        // `--form vec` is runnable without a file AND returns exactly what
        // `--form block` would: sum_c E_abc (e_k)_c = E_abk.
        None => coordinates
            .iter()
            .map(|&c| {
                let mut v = vec![0.0_f64; ndim];
                v[c] = 1.0;
                v
            })
            .collect(),
    };
    for v in &vectors {
        if v.len() != ndim {
            return Err(Gfn2Error::InvalidInput(format!(
                "--vectors supplied a vector of length {} but 3N = {ndim}",
                v.len()
            )));
        }
    }

    let request = match cli.form {
        ThirdDerivativeForm::Dense => ThirdDerivativeRequest::dense(),
        ThirdDerivativeForm::Block => ThirdDerivativeRequest::block(coordinates.clone()),
        ThirdDerivativeForm::Vec => ThirdDerivativeRequest::vec(vectors.clone()),
    };
    let result = assemble(system, model, electronic, charges, d4, cli, &request)?;
    println!("form {}", result.form.as_str());
    println!("form_assembled_energy_Eh {:.12e}", result.energy);

    match cli.form {
        ThirdDerivativeForm::Dense => {
            let packed = result.tensor.as_ref().ok_or_else(|| {
                Gfn2Error::InvalidInput("the dense form produced no tensor".to_string())
            })?;
            println!("form_packed_entries {}", packed.len());
            println!(
                "form_dense_entries {}",
                gfn2_rs::third_derivatives::dense_third_len(ndim)
            );
            report_invariants("form_dense", packed, ndim, nat);
        }
        ThirdDerivativeForm::Block => {
            println!("form_blocks {}", result.coordinate_blocks.len());
            report_matrix_set(
                "form_block",
                "c",
                &result.block_coordinates,
                &result.coordinate_blocks,
                nat,
            );
        }
        ThirdDerivativeForm::Vec => {
            println!("form_vectors {}", result.mode_contractions.len());
            let labels: Vec<usize> = (0..result.mode_contractions.len()).collect();
            report_matrix_set("form_vec", "m", &labels, &result.mode_contractions, nat);
        }
    }

    if cli.compare_forms {
        // All three forms accumulate into ONE sink, so any disagreement beyond
        // round-off is a bug in the sink, not in the physics.
        let dense = assemble(
            system,
            model,
            electronic,
            charges,
            d4,
            cli,
            &ThirdDerivativeRequest::dense(),
        )?;
        let packed = dense.tensor.as_ref().ok_or_else(|| {
            Gfn2Error::InvalidInput("the dense form produced no tensor".to_string())
        })?;
        let materialized = dense.dense_tensor().expect("dense form was requested");
        let blocks = assemble(
            system,
            model,
            electronic,
            charges,
            d4,
            cli,
            &ThirdDerivativeRequest::all_blocks(ndim),
        )?;
        let modes = assemble(
            system,
            model,
            electronic,
            charges,
            d4,
            cli,
            &ThirdDerivativeRequest::vec(
                (0..ndim)
                    .map(|c| {
                        let mut v = vec![0.0_f64; ndim];
                        v[c] = 1.0;
                        v
                    })
                    .collect(),
            ),
        )?;
        let mut dense_vs_block = 0.0_f64;
        let mut block_vs_vec = 0.0_f64;
        for c in 0..ndim {
            let block = &blocks.coordinate_blocks[c];
            let mode = &modes.mode_contractions[c];
            for a in 0..ndim {
                for b in 0..ndim {
                    let slot = gfn2_rs::third_derivatives::dense_third_index(ndim, a, b, c);
                    let d = materialized[slot];
                    dense_vs_block = dense_vs_block.max((d - block[(a, b)]).abs());
                    block_vs_vec = block_vs_vec.max((block[(a, b)] - mode[(a, b)]).abs());
                }
            }
        }
        let scale = packed.iter().fold(0.0_f64, |acc, v| acc.max(v.abs()));
        println!("form_agreement_scale_Eh_per_bohr3 {scale:.12e}");
        println!("form_agreement_dense_vs_block {dense_vs_block:.12e}");
        println!("form_agreement_block_vs_vec {block_vs_vec:.12e}");
    }

    if !cli.out_path.is_empty() {
        write_form(&cli.out_path, &result)?;
        println!("wrote {}", cli.out_path);
    }
    Ok(())
}

/// Per-matrix invariants of the `block` / `vec` forms: magnitude, the `(a, b)`
/// symmetry every slice of a fully symmetric tensor has, and the translation
/// sum rule inherited from `E^xyz`.
fn report_matrix_set(prefix: &str, key: &str, labels: &[usize], matrices: &[Matrix], nat: usize) {
    for (m, matrix) in matrices.iter().enumerate() {
        let label = labels.get(m).copied().unwrap_or(m);
        let ndim = matrix.rows();
        let mut max_abs = 0.0_f64;
        let mut max_sym = 0.0_f64;
        for a in 0..ndim {
            for b in 0..ndim {
                max_abs = max_abs.max(matrix[(a, b)].abs());
                max_sym = max_sym.max((matrix[(a, b)] - matrix[(b, a)]).abs());
            }
        }
        let mut max_trans = 0.0_f64;
        for axis in 0..3 {
            for b in 0..ndim {
                let mut sum = 0.0;
                for atom in 0..nat {
                    sum += matrix[(3 * atom + axis, b)];
                }
                max_trans = max_trans.max(sum.abs());
            }
        }
        println!("{prefix}_max_abs {key}={label} {max_abs:.12e}");
        println!("{prefix}_symmetry {key}={label} {max_sym:.12e}");
        println!("{prefix}_translation_sum_rule {key}={label} {max_trans:.12e}");
    }
}

fn tensor(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    charges: Option<&[f64]>,
    options: ClassicalThirdDerivativeOptions,
) -> Result<Vec<f64>> {
    let result = compute_classical_third_derivatives_with_options(
        system,
        model,
        charges,
        options,
        &ThirdDerivativeRequest::FullTensor,
    )?;
    result.tensor.ok_or_else(|| {
        Gfn2Error::InvalidInput("full third-derivative tensor was not produced".to_string())
    })
}

/// Dense `dH_ab / dx_c` (five-point and three-point) of an analytic Hessian.
fn fd_third<F>(system: &PeriodicSystem, step: f64, hessian: F) -> Result<(Vec<f64>, Vec<f64>)>
where
    F: Fn(&PeriodicSystem) -> Result<Matrix>,
{
    let ndim = 3 * system.atoms.len();
    let mut five = vec![0.0_f64; ndim * ndim * ndim];
    let mut three = vec![0.0_f64; ndim * ndim * ndim];
    for c in 0..ndim {
        let m2 = hessian(&displaced(system, c, -2.0 * step))?;
        let m1 = hessian(&displaced(system, c, -step))?;
        let p1 = hessian(&displaced(system, c, step))?;
        let p2 = hessian(&displaced(system, c, 2.0 * step))?;
        for a in 0..ndim {
            for b in 0..ndim {
                let idx = (a * ndim + b) * ndim + c;
                five[idx] = (m2[(a, b)] - 8.0 * m1[(a, b)] + 8.0 * p1[(a, b)] - p2[(a, b)])
                    / (12.0 * step);
                three[idx] = (p1[(a, b)] - m1[(a, b)]) / (2.0 * step);
            }
        }
    }
    Ok((five, three))
}

fn displaced(system: &PeriodicSystem, slot: usize, delta: f64) -> PeriodicSystem {
    let mut out = system.clone();
    let atom = slot / 3;
    match slot % 3 {
        0 => out.atoms[atom].position.x += delta,
        1 => out.atoms[atom].position.y += delta,
        _ => out.atoms[atom].position.z += delta,
    }
    out
}

fn max_diff(packed: &[f64], ndim: usize, dense: &[f64]) -> f64 {
    let mut worst = 0.0_f64;
    for a in 0..ndim {
        for b in 0..ndim {
            for c in 0..ndim {
                let d = packed[third_index(ndim, a, b, c)] - dense[(a * ndim + b) * ndim + c];
                worst = worst.max(d.abs());
            }
        }
    }
    worst
}

fn report_invariants(name: &str, packed: &[f64], ndim: usize, nat: usize) {
    let mut max_trans = 0.0_f64;
    for axis in 0..3 {
        for b in 0..ndim {
            for c in 0..ndim {
                let mut sum = 0.0;
                for atom in 0..nat {
                    sum += packed[third_index(ndim, 3 * atom + axis, b, c)];
                }
                max_trans = max_trans.max(sum.abs());
            }
        }
    }
    let mut max_sym = 0.0_f64;
    for a in 0..ndim {
        for b in 0..ndim {
            for c in 0..ndim {
                let v = packed[third_index(ndim, a, b, c)];
                for p in [(a, c, b), (b, a, c), (b, c, a), (c, a, b), (c, b, a)] {
                    max_sym = max_sym.max((v - packed[third_index(ndim, p.0, p.1, p.2)]).abs());
                }
            }
        }
    }
    let max_abs = packed.iter().fold(0.0_f64, |acc, v| acc.max(v.abs()));
    println!("max_abs_third_Eh_per_bohr3 {name} {max_abs:.12e}");
    println!("translation_sum_rule {name} {max_trans:.12e}");
    println!("permutation_symmetry {name} {max_sym:.12e}");
}

/// Write whichever form was assembled as a TSV.
///
/// * `dense` — `a b c value` over sorted triples (the packed store, which
///   determines every permutation).
/// * `block` — `c a b value` over `a <= b` for each requested coordinate.
/// * `vec` — `m a b value` over `a <= b` for each supplied vector.
fn write_form(path: &str, result: &ThirdDerivativeResult) -> Result<()> {
    let ndim = result.ndim;
    let mut text = String::new();
    match result.form {
        ThirdDerivativeForm::Dense => {
            let packed = result.tensor.as_ref().ok_or_else(|| {
                Gfn2Error::InvalidInput("the dense form produced no tensor".to_string())
            })?;
            text.push_str("a\tb\tc\tvalue\n");
            for a in 0..ndim {
                for b in a..ndim {
                    for c in b..ndim {
                        text.push_str(&format!(
                            "{a}\t{b}\t{c}\t{:.12e}\n",
                            packed[third_index(ndim, a, b, c)]
                        ));
                    }
                }
            }
        }
        ThirdDerivativeForm::Block => {
            text.push_str("c\ta\tb\tvalue\n");
            for (slot, matrix) in result.coordinate_blocks.iter().enumerate() {
                let c = result.block_coordinates[slot];
                for a in 0..ndim {
                    for b in a..ndim {
                        text.push_str(&format!("{c}\t{a}\t{b}\t{:.12e}\n", matrix[(a, b)]));
                    }
                }
            }
        }
        ThirdDerivativeForm::Vec => {
            text.push_str("m\ta\tb\tvalue\n");
            for (m, matrix) in result.mode_contractions.iter().enumerate() {
                for a in 0..ndim {
                    for b in a..ndim {
                        text.push_str(&format!("{m}\t{a}\t{b}\t{:.12e}\n", matrix[(a, b)]));
                    }
                }
            }
        }
    }
    if let Some(parent) = std::path::Path::new(path).parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    fs::write(path, text)?;
    Ok(())
}

/// Parse `--block-coords`: `all`, or a comma-separated list of 0-based `3N`
/// indices (`3 * atom + axis`).
fn parse_block_coords(spec: &str) -> Result<Option<Vec<usize>>> {
    if spec == "all" {
        return Ok(None);
    }
    let mut out = Vec::new();
    for token in spec.split(',').map(str::trim).filter(|t| !t.is_empty()) {
        let value = token.parse::<usize>().map_err(|_| {
            Gfn2Error::InvalidInput(format!(
                "--block-coords takes `all` or comma-separated 0-based coordinate indices; \
                 could not parse `{token}`"
            ))
        })?;
        out.push(value);
    }
    if out.is_empty() {
        return Err(Gfn2Error::InvalidInput(
            "--block-coords listed no coordinates".to_string(),
        ));
    }
    Ok(Some(out))
}

/// Parse `--vectors FILE`: one `3N`-long vector per non-empty line,
/// whitespace- or comma-separated. Lines starting with `#` are comments.
fn parse_vectors_file(path: &str) -> Result<Vec<Vec<f64>>> {
    let text = fs::read_to_string(path)?;
    let mut out = Vec::new();
    for (lineno, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut row = Vec::new();
        for token in line
            .split(|c: char| c.is_whitespace() || c == ',')
            .filter(|t| !t.is_empty())
        {
            row.push(token.parse::<f64>().map_err(|_| {
                Gfn2Error::InvalidInput(format!(
                    "--vectors {path}: line {} has the non-numeric entry `{token}`",
                    lineno + 1
                ))
            })?);
        }
        out.push(row);
    }
    if out.is_empty() {
        return Err(Gfn2Error::InvalidInput(format!(
            "--vectors {path} contains no vectors"
        )));
    }
    Ok(out)
}

#[derive(Clone, Debug)]
struct Cli {
    param_path: String,
    xyz_path: String,
    charges_path: String,
    out_path: String,
    angstrom: bool,
    step: f64,
    tol: f64,
    repulsion: bool,
    d4: bool,
    atm: bool,
    electronic: bool,
    /// Run the finite-difference comparison rows.
    fd: bool,
    /// Public output form to assemble and summarize.
    form: ThirdDerivativeForm,
    /// `--form block` coordinates; `None` means every coordinate.
    block_coords: Option<Vec<usize>>,
    /// `--form vec` vectors; `None` means the unit vectors of `block_coords`.
    vectors: Option<Vec<Vec<f64>>>,
    /// Build all three forms and print their max disagreement.
    compare_forms: bool,
    /// `--nn-weights PATH`: assemble the tensor on the NN-xTB PES instead of
    /// plain GFN2. Empty means plain GFN2.
    nn_weights: String,
    /// `--nn-mode frozen|chain`; see `gfn2_rs::nn::third_derivative`.
    nn_mode: String,
}

impl Cli {
    fn parse(args: Vec<String>) -> Result<Self> {
        let mut cli = Self {
            param_path: String::new(),
            xyz_path: "examples/h2.xyz".to_string(),
            charges_path: String::new(),
            out_path: String::new(),
            angstrom: true,
            step: 1.0e-4,
            tol: 1.0e-6,
            nn_weights: String::new(),
            nn_mode: "frozen".to_string(),
            repulsion: true,
            d4: true,
            atm: true,
            electronic: true,
            fd: true,
            form: ThirdDerivativeForm::Dense,
            block_coords: None,
            vectors: None,
            compare_forms: false,
        };
        let mut vectors_path = String::new();
        let mut i = 0usize;
        while i < args.len() {
            match args[i].as_str() {
                "--param" => {
                    i += 1;
                    cli.param_path = take_arg(&args, i, "--param")?;
                }
                "--form" => {
                    i += 1;
                    cli.form = ThirdDerivativeForm::parse(&take_arg(&args, i, "--form")?)?;
                }
                "--block-coords" => {
                    i += 1;
                    cli.block_coords = parse_block_coords(&take_arg(&args, i, "--block-coords")?)?;
                }
                "--vectors" => {
                    i += 1;
                    vectors_path = take_arg(&args, i, "--vectors")?;
                }
                "--compare-forms" => cli.compare_forms = true,
                "--nn-weights" => {
                    i += 1;
                    cli.nn_weights = take_arg(&args, i, "--nn-weights")?;
                }
                "--nn-mode" => {
                    i += 1;
                    cli.nn_mode = take_arg(&args, i, "--nn-mode")?;
                }
                "--no-fd" => cli.fd = false,
                "--xyz" => {
                    i += 1;
                    cli.xyz_path = take_arg(&args, i, "--xyz")?;
                }
                "--charges" => {
                    i += 1;
                    cli.charges_path = take_arg(&args, i, "--charges")?;
                }
                "--out" => {
                    i += 1;
                    cli.out_path = take_arg(&args, i, "--out")?;
                }
                "--step" => {
                    i += 1;
                    cli.step = parse_positive_f64(&take_arg(&args, i, "--step")?, "--step")?;
                }
                "--tol" => {
                    i += 1;
                    cli.tol = parse_positive_f64(&take_arg(&args, i, "--tol")?, "--tol")?;
                }
                "--angstrom" => cli.angstrom = true,
                "--bohr" => cli.angstrom = false,
                "--repulsion-only" => {
                    cli.repulsion = true;
                    cli.d4 = false;
                    cli.electronic = false;
                }
                "--d4-only" => {
                    cli.repulsion = false;
                    cli.d4 = true;
                    cli.electronic = false;
                }
                "--electronic-only" => {
                    cli.repulsion = false;
                    cli.d4 = false;
                    cli.electronic = true;
                }
                "--no-d4" => cli.d4 = false,
                "--no-atm" => cli.atm = false,
                "--no-electronic" => cli.electronic = false,
                "-h" | "--help" => {
                    print_usage();
                    std::process::exit(0);
                }
                other => {
                    return Err(Gfn2Error::InvalidInput(format!(
                        "unknown argument: {other}"
                    )))
                }
            }
            i += 1;
        }
        if !cli.repulsion && !cli.d4 && !cli.electronic {
            return Err(Gfn2Error::InvalidInput(
                "at least one third-derivative term class must be enabled".to_string(),
            ));
        }
        if !vectors_path.is_empty() {
            if cli.form != ThirdDerivativeForm::Vec {
                return Err(Gfn2Error::InvalidInput(
                    "--vectors only applies to --form vec".to_string(),
                ));
            }
            cli.vectors = Some(parse_vectors_file(&vectors_path)?);
        }
        if cli.block_coords.is_some() && cli.form == ThirdDerivativeForm::Dense {
            return Err(Gfn2Error::InvalidInput(
                "--block-coords only applies to --form block (and to the default --form vec \
                 vectors)"
                    .to_string(),
            ));
        }
        Ok(cli)
    }
}

fn take_arg(args: &[String], idx: usize, flag: &str) -> Result<String> {
    args.get(idx)
        .cloned()
        .ok_or_else(|| Gfn2Error::InvalidInput(format!("{flag} needs a value")))
}

fn parse_positive_f64(s: &str, flag: &str) -> Result<f64> {
    let value = s
        .parse::<f64>()
        .map_err(|_| Gfn2Error::InvalidInput(format!("{flag} must be a number")))?;
    if !(value.is_finite() && value > 0.0) {
        return Err(Gfn2Error::InvalidInput(format!(
            "{flag} must be positive and finite"
        )));
    }
    Ok(value)
}

fn print_usage() {
    println!(
        "usage: cubic_check [--param FILE] [--xyz FILE] [--charges FILE] [--angstrom|--bohr] \\\n\
         \x20        [--step H] [--tol TOL] [--out TSV] [--no-fd]\n\
         \x20        [--repulsion-only|--d4-only|--electronic-only|--no-d4|--no-atm|--no-electronic]\n\
         \x20        [--form dense|block|vec] [--block-coords all|C1,C2,..] [--vectors FILE] [--compare-forms]\n\
         EXPERIMENTAL: prints max |analytic E^xyz - FD(analytic Hessian)| per term class,\n\
         plus the translation sum rule and permutation symmetry of each block.\n\
         The `electronic_fixed_density` row runs an SCC-only SCF (no D4, no AES) and compares\n\
         against the FD of the analytic FROZEN-density Hessian.\n\
         \n\
         Output forms (--form), all assembled through the same accumulation sink:\n\
         \x20  dense  the whole E^xyz (symmetric-packed; capped at 3N = {MAX_FULL_TENSOR_NDIM})\n\
         \x20  block  symmetric 3N x 3N slices M^(c)_ab = E_abc at the --block-coords coordinates,\n\
         \x20         i.e. the derivative of the Hessian along one Cartesian coordinate; no cap\n\
         \x20  vec    symmetric 3N x 3N contractions M^(m)_ab = sum_c E_abc v^(m)_c from --vectors\n\
         \x20         (default: the unit vectors of --block-coords, which reproduce `block`); no cap\n\
         --compare-forms builds all three and prints their max disagreement (round-off by\n\
         construction). --out writes the SELECTED form as a TSV. --no-fd skips the\n\
         finite-difference rows, which is how to run above the cap with --form block|vec --\n\
         but name the coordinates/vectors you need: block and vec default to ALL 3N, which\n\
         is the same 3N^3 doubles the dense cap refuses, and is rejected above the cap.\n\
         \n\
         Molecular only, BY DESIGN: periodic (lattice-image / Ewald) third derivatives are out\n\
         of scope and a system with a lattice is rejected. Nothing else is staged: SCC, the D4\n\
         charge response (pair AND three-body ATM) and AES are all assembled.\n\
         If --param is omitted, {GFN2_PARAM_ENV} is used; if that is unset too, the bundled param_gfn2-xtb.txt is used."
    );
}
