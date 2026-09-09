// SPDX-License-Identifier: GPL-3.0-or-later
//! Cost census of the two frequency-Hessian routes, on REAL training
//! structures with REAL trained weights.
//!
//! Why this exists. The trainer's frequency item is its dominant cost, and it
//! picks between a fully-analytic Hessian and a semi-numerical one that
//! differences the exact analytic NN force at `6N` displaced geometries. Over
//! an eleven-hour run three unnamed items were eating ~10 minutes of each
//! ~21-minute epoch, and the obvious story — "those are structures falling off
//! the analytic route, and the open-shell/smeared work put them back on it" —
//! was a story, not a measurement. It has to be measured per structure,
//! because the two candidate explanations (out of domain, versus simply large)
//! predict very different fixes: one is a rebuild, the other is not fixable by
//! a rebuild at all.
//!
//! Ignored by default: it needs a trained model and the frequency dataset, and
//! it deliberately costs minutes. Run it as
//!
//! ```text
//! $env:GFN2_NN_MODEL   = "...\v051_run4.gfn2nn"
//! $env:GFN2_NN_DATASET = "<your corpus>\frequencies_extra.gfn2ds"
//! $env:GFN2_NN_DROP_HEADS = "global.gam3s,global.gam3p,global.gam3d1,global.gam3d2"
//! cargo test --release --test nn_freq_route_cost -- --ignored --nocapture
//! ```
//!
//! `GFN2_NN_LIMIT` (default 6) caps how many structures are timed, and they
//! are taken LARGEST FIRST because `6N` is what makes the semi-numerical route
//! expensive. `GFN2_NN_OPEN_SHELL_ONLY=1` restricts the census to `uhf != 0`,
//! which is the population the smeared/open-shell work actually moved.
//! `GFN2_NN_MIN_ATOMS` / `GFN2_NN_MAX_ATOMS` cut a size band, because the
//! first census found the two routes within 5% of each other at `N = 20` and
//! the crossover — if there is one — is what decides whether the analytic
//! route is worth its complexity at the sizes the trainer actually pays for.

use gfn2_rs_core::electronic::ElectronicOptions;
use gfn2_rs_core::math::Vec3;
use gfn2_rs_core::model::Gfn2PbcModel;
use gfn2_rs_core::native_gradient::NativeAnalyticGradientOptions;
use gfn2_rs_core::nn::calculator::{NnCalculator, NnFallbackPolicy};
use gfn2_rs_core::nn::dataset::Dataset;
use gfn2_rs_core::nn::heads::HeadStack;
use gfn2_rs_core::nn::mace::{MaceConfig, MaceEncoder};
use gfn2_rs_core::nn::overlay::LearnSchema;
use gfn2_rs_core::nn::rng::Pcg32;
use gfn2_rs_core::system::{Atom, PeriodicSystem, ANGSTROM_TO_BOHR};
use gfn2_rs_core::Gfn2Parameters;

fn env(name: &str) -> Option<String> {
    std::env::var(name).ok().filter(|v| !v.is_empty())
}

/// The `--preset small` encoder, kept in step with `nn_train_cli::preset_config`.
fn small_preset() -> MaceConfig {
    MaceConfig {
        layers: 3,
        l_max: 2,
        nu_max: 3,
        channels: 64,
        n_radial: 8,
        r_cut: 5.0 * ANGSTROM_TO_BOHR,
        envelope_p: 6,
        n_elements: 86,
    }
}

/// Build the trainer's calculator from a checkpoint, exactly as the CLI does:
/// `--preset small`, the schema less `GFN2_NN_DROP_HEADS`, then the trained
/// tensors copied in by name+shape over a fresh init.
fn census_calculator(model_path: &str) -> (NnCalculator, Gfn2PbcModel) {
    let base = Gfn2Parameters::load(None).unwrap();
    let template = Gfn2PbcModel::new(base.clone());
    let encoder = MaceEncoder::new(small_preset()).unwrap();
    let schema = match env("GFN2_NN_DROP_HEADS") {
        Some(list) => {
            let names: Vec<&str> = list.split(',').map(str::trim).collect();
            LearnSchema::default_v050().without_heads(&names)
        }
        None => LearnSchema::default_v050(),
    };
    let heads = HeadStack::new(encoder.descriptor_dim(), 128, schema.head_specs()).unwrap();
    let scales = schema.denorm_scales(&base).unwrap();
    let mut rng = Pcg32::new(20260821, 1);
    let mut weights = encoder.init_params(&mut rng).unwrap();
    heads.init_params(&mut weights, &mut rng).unwrap();

    let (header, trained) =
        gfn2_rs_core::nn::model_io::read_model(std::path::Path::new(model_path)).unwrap();
    assert_eq!(
        header.config,
        encoder.config,
        "checkpoint encoder config differs from the --preset small config this census assumes"
    );
    let mut loaded = 0usize;
    for (name, tensor) in weights.iter_mut() {
        if let Ok(src) = trained.get(name) {
            if src.rows() == tensor.rows() && src.cols() == tensor.cols() {
                tensor.as_mut_slice().copy_from_slice(src.as_slice());
                loaded += 1;
            }
        }
    }
    assert!(loaded > 0, "no tensor in {model_path:?} matched by name+shape");
    eprintln!("census: loaded {loaded} tensors from {model_path}");
    let calc = NnCalculator {
        encoder,
        heads,
        schema,
        scales,
        weights,
        base,
        train_elements: None,
    };
    (calc, template)
}

/// Turn one `DatasetStructure` into the system and options the trainer would
/// use for it (mirrors `nn::train::structure_system`, which is `pub(crate)`).
fn census_system(
    s: &gfn2_rs_core::nn::dataset::DatasetStructure,
    base: &ElectronicOptions,
) -> (PeriodicSystem, ElectronicOptions) {
    let atoms: Vec<Atom> = s
        .numbers
        .iter()
        .zip(s.positions_bohr.iter())
        .map(|(&z, p)| Atom {
            z,
            position: Vec3::new(p[0], p[1], p[2]),
        })
        .collect();
    let mut options = base.clone();
    options.charge = s.charge as f64;
    options.unpaired_electrons = Some(s.uhf);
    (PeriodicSystem::new(atoms, None), options)
}

#[test]
#[ignore = "needs a trained .gfn2nn and the frequency dataset; costs minutes"]
fn nn_frequency_route_cost_census() {
    let Some(model_path) = env("GFN2_NN_MODEL") else {
        eprintln!("skip: set GFN2_NN_MODEL to a trained .gfn2nn");
        return;
    };
    let Some(dataset_path) = env("GFN2_NN_DATASET") else {
        eprintln!("skip: set GFN2_NN_DATASET to a .gfn2ds file or directory");
        return;
    };
    let limit: usize = env("GFN2_NN_LIMIT")
        .and_then(|v| v.parse().ok())
        .unwrap_or(6);
    let open_shell_only = env("GFN2_NN_OPEN_SHELL_ONLY").is_some();
    let min_atoms: usize = env("GFN2_NN_MIN_ATOMS")
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);
    let max_atoms: usize = env("GFN2_NN_MAX_ATOMS")
        .and_then(|v| v.parse().ok())
        .unwrap_or(usize::MAX);

    let (calc, template) = census_calculator(&model_path);

    let dataset = Dataset::load_paths(std::slice::from_ref(&dataset_path)).unwrap();
    // Frequency structures only, LARGEST first: the semi-numerical route costs
    // 6N displaced gradients, so if size is what makes an item slow, the top of
    // this list is where it shows.
    let mut freq: Vec<&gfn2_rs_core::nn::dataset::DatasetStructure> = dataset
        .structures
        .iter()
        .filter(|s| s.frequencies_cm.is_some())
        .filter(|s| !open_shell_only || s.uhf != 0)
        .filter(|s| s.numbers.len() >= min_atoms && s.numbers.len() <= max_atoms)
        .collect();
    freq.sort_by(|a, b| {
        b.numbers
            .len()
            .cmp(&a.numbers.len())
            .then_with(|| a.name.cmp(&b.name))
    });
    eprintln!(
        "census: {} frequency structures in {dataset_path} ({} open shell); timing the {} largest",
        freq.len(),
        freq.iter().filter(|s| s.uhf != 0).count(),
        limit.min(freq.len())
    );

    let mut base_options = ElectronicOptions::default();
    base_options.max_scf = 300;

    println!("name\tnatoms\tuhf\tcharge\troute\tt_analytic_s\tt_semi_s\tspeedup\tnote");
    for s in freq.iter().take(limit) {
        let (system, options) = census_system(s, &base_options);
        let eval = match calc.evaluate(&system, &template, &options) {
            Ok(e) => e,
            Err(err) => {
                println!(
                    "{}\t{}\t{}\t{}\tSCC-FAILED\t\t\t\t{err}",
                    s.name,
                    s.numbers.len(),
                    s.uhf,
                    s.charge
                );
                continue;
            }
        };

        let t0 = std::time::Instant::now();
        let analytic = gfn2_rs_core::nn::hessian_analytic::analytic_hessian(
            &calc, &system, &template, &options, &eval,
        );
        let t_an = t0.elapsed().as_secs_f64();

        let grad_options = NativeAnalyticGradientOptions {
            electronic: options.clone(),
            include_repulsion: true,
            include_scc: true,
            include_d4: options.enable_d4,
            include_aes: options.enable_aes_scf,
            ..Default::default()
        };
        let t1 = std::time::Instant::now();
        let semi = calc.hessian_fd_of_exact_gradient(
            &system,
            &template,
            &options,
            &grad_options,
            1.0e-3,
            &NnFallbackPolicy::off(),
        );
        let t_semi = t1.elapsed().as_secs_f64();

        match (&analytic, &semi) {
            (Ok(a), Ok((b, _))) => {
                // Not an acceptance gate — the two routes are pinned against
                // each other by the trainer's own self-verifying switch and by
                // the acceptance suite. It is reported so a census that lands
                // on a structure where they DISAGREE cannot be read as a
                // clean timing result.
                let (mut diff, mut scale) = (0.0_f64, 0.0_f64);
                for i in 0..a.rows() {
                    for j in 0..a.cols() {
                        diff = diff.max((a[(i, j)] - b[(i, j)]).abs());
                        scale = scale.max(a[(i, j)].abs());
                    }
                }
                println!(
                    "{}\t{}\t{}\t{}\tanalytic\t{t_an:.2}\t{t_semi:.2}\t{:.1}x\tmaxdiff {diff:.3e} / scale {scale:.3e}",
                    s.name,
                    s.numbers.len(),
                    s.uhf,
                    s.charge,
                    t_semi / t_an.max(1.0e-9)
                );
            }
            (Err(err), Ok(_)) => {
                println!(
                    "{}\t{}\t{}\t{}\tSEMI-NUMERICAL\t\t{t_semi:.2}\t\tanalytic refused: {err}",
                    s.name,
                    s.numbers.len(),
                    s.uhf,
                    s.charge
                );
            }
            (Ok(_), Err(err)) => {
                println!(
                    "{}\t{}\t{}\t{}\tanalytic\t{t_an:.2}\t\t\tsemi-numerical failed: {err}",
                    s.name,
                    s.numbers.len(),
                    s.uhf,
                    s.charge
                );
            }
            (Err(a), Err(b)) => {
                println!(
                    "{}\t{}\t{}\t{}\tBOTH-FAILED\t\t\t\tanalytic: {a} | semi: {b}",
                    s.name,
                    s.numbers.len(),
                    s.uhf,
                    s.charge
                );
            }
        }
    }
}

/// Which heads have LEARNED anything, read straight off a checkpoint.
///
/// Every head's final layer (`w3`, `b3`) is zero-initialized, so that a fresh
/// model reproduces plain GFN2 exactly. The corollary is a free liveness
/// probe: after training, a head whose `w3` and `b3` are still bit-zero has
/// received no gradient in the entire run. That is sometimes correct and
/// sometimes a wiring bug, and the two are indistinguishable from the head
/// OUTPUT alone — both give exactly 0.000000 — so this reports the weights,
/// which separate them from the saturation census that only sees outputs.
///
/// A known-correct zero: `global.kdiff` (the paper's `k_pol`). It is read only
/// by the non-valence arms of `scc_common::h0_scaling`, and no GFN2 element
/// carries two shells of the same angular momentum, so `is_valence` is always
/// true and those arms are dead code for every system. `dE/d kdiff` is
/// therefore exactly zero and the head cannot move. Verified against the
/// bundled parameters by `every_gfn2_element_has_distinct_shell_momenta`.
///
/// ```text
/// cargo test --release --test nn_freq_route_cost -- --ignored --nocapture final_layer
/// ```
#[test]
#[ignore = "needs a trained .gfn2nn"]
fn nn_head_final_layer_census() {
    let Some(model_path) = env("GFN2_NN_MODEL") else {
        eprintln!("skip: set GFN2_NN_MODEL to a trained .gfn2nn");
        return;
    };
    let (calc, _template) = census_calculator(&model_path);
    let mut rows: Vec<(String, f64, f64)> = Vec::new();
    for spec in &calc.heads.specs {
        let peak = |suffix: &str| -> f64 {
            calc.weights
                .get(&format!("head.{}.{suffix}", spec.name))
                .map(|m| m.as_slice().iter().fold(0.0_f64, |a, v| a.max(v.abs())))
                .unwrap_or(f64::NAN)
        };
        rows.push((spec.name.clone(), peak("w3"), peak("b3")));
    }
    rows.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
    println!("head\tmax_abs_w3\tmax_abs_b3\tstate");
    for (name, w3, b3) in &rows {
        let state = if *w3 == 0.0 && *b3 == 0.0 {
            "UNTRAINED (bit-zero final layer)"
        } else {
            "trained"
        };
        println!("{name}\t{w3:.6e}\t{b3:.6e}\t{state}");
    }
    let dead: Vec<&str> = rows
        .iter()
        .filter(|(_, w3, b3)| *w3 == 0.0 && *b3 == 0.0)
        .map(|(n, _, _)| n.as_str())
        .collect();
    eprintln!("census: {} of {} heads never left their zero init: {dead:?}", dead.len(), rows.len());
}

/// No GFN2 element carries two shells of the same angular momentum.
///
/// `basis.rs` sets `is_valence = !seen_l[l]`, so a second shell of the same
/// `l` is the ONLY way to make a shell non-valence — and the non-valence arms
/// of `scc_common::h0_scaling` are the only place `kdiff` is read. This pins
/// the premise that makes `dE/d kdiff = 0` correct rather than a missing term
/// (`nn::param_grad`'s `d_shell_global_gradients_match_full_scf_fd` states it
/// in a comment; nothing checked it). A parameter set that ever added such a
/// shell would make `kdiff` live, and this test is what would say so.
#[test]
fn every_gfn2_element_has_distinct_shell_momenta() {
    let params = Gfn2Parameters::bundled_gfn2().unwrap();
    let mut checked = 0usize;
    for z in 1u8..=86 {
        let Ok(elem) = params.element(z) else { continue };
        checked += 1;
        let mut seen: Vec<gfn2_rs_core::AngularMomentum> = Vec::new();
        for shell in &elem.shells {
            assert!(
                !seen.contains(&shell.l),
                "element Z={z} carries two shells of angular momentum {:?}; that makes \
                 `is_valence` false for the second one, which makes `global.kdiff` a LIVE \
                 parameter — the NN schema's exactly-zero kdiff gradient is no longer the \
                 correct answer",
                shell.l
            );
            seen.push(shell.l);
        }
    }
    assert!(checked > 80, "only {checked} elements were reachable");
    println!("[nn] {checked} GFN2 elements, none with a repeated angular momentum");
}

/// Which HEAD is driving the trainer's saturation monitor, and on which
/// element.
///
/// The epoch line reports `sat` as a single number: the largest
/// `|bounded head output| / SHIFT_LIMIT` over every head of every structure in
/// the epoch (`nn::train::head_saturation`). That is the right alarm and the
/// wrong diagnosis — it says the network is pressing some head against its
/// clamp without saying which one, so the only available responses are to drop
/// heads by guesswork or to do nothing. A head pinned at the bound has no
/// gradient in that direction any more, which is how a run keeps training while
/// one of its parameters has quietly stopped learning.
///
/// This resolves the same maximum per head, and for per-atom and per-shell
/// heads reports the element it lands on, from a checkpoint — so it can be run
/// against a live run's latest weights without touching the run. Copy the
/// checkpoint first: the trainer rewrites it every epoch.
///
/// ```text
/// $env:GFN2_NN_MODEL   = "...\census_weights.gfn2nn"
/// $env:GFN2_NN_DATASET = "<your corpus>"
/// $env:GFN2_NN_LIMIT   = "40"
/// cargo test --release --test nn_freq_route_cost -- --ignored --nocapture head_saturation
/// ```
#[test]
#[ignore = "needs a trained .gfn2nn and the dataset"]
fn nn_head_saturation_census() {
    let Some(model_path) = env("GFN2_NN_MODEL") else {
        eprintln!("skip: set GFN2_NN_MODEL to a trained .gfn2nn");
        return;
    };
    let Some(dataset_path) = env("GFN2_NN_DATASET") else {
        eprintln!("skip: set GFN2_NN_DATASET to a .gfn2ds file or directory");
        return;
    };
    let limit: usize = env("GFN2_NN_LIMIT")
        .and_then(|v| v.parse().ok())
        .unwrap_or(40);

    let (calc, template) = census_calculator(&model_path);
    let dataset = Dataset::load_paths(&[dataset_path]).unwrap();
    let mut base_options = ElectronicOptions::default();
    base_options.max_scf = 300;

    // Deterministic spread over the dataset rather than the first N, which
    // would be one family and would miss whichever element is actually
    // driving the clamp.
    let n = dataset.structures.len();
    let take = limit.min(n);
    let stride = (n / take.max(1)).max(1);
    let sample: Vec<&gfn2_rs_core::nn::dataset::DatasetStructure> =
        dataset.structures.iter().step_by(stride).take(take).collect();

    // head -> (fraction, structure, row, col, element at that row if any)
    let mut worst: std::collections::BTreeMap<String, (f64, String, usize, usize, Option<u8>)> =
        std::collections::BTreeMap::new();
    let mut evaluated = 0usize;
    for s in &sample {
        let (system, options) = census_system(s, &base_options);
        let Ok(eval) = calc.evaluate(&system, &template, &options) else {
            continue;
        };
        evaluated += 1;
        for (name, m) in eval.head_outputs.iter() {
            for r in 0..m.rows() {
                for c in 0..m.cols() {
                    let frac = m[(r, c)].abs() / gfn2_rs_core::nn::heads::SHIFT_LIMIT;
                    let entry = worst
                        .entry(name.clone())
                        .or_insert((0.0, String::new(), 0, 0, None));
                    if frac > entry.0 {
                        // Rows index atoms for per-atom heads and shells for
                        // per-shell heads; report the element only when the
                        // row is unambiguously an atom.
                        let z = (m.rows() == s.numbers.len()).then(|| s.numbers[r]);
                        *entry = (frac, s.name.clone(), r, c, z);
                    }
                }
            }
        }
    }
    assert!(evaluated > 0, "no structure in the sample converged");
    eprintln!("census: {evaluated}/{} sampled structures converged", sample.len());

    let mut rows: Vec<_> = worst.into_iter().collect();
    rows.sort_by(|a, b| b.1 .0.partial_cmp(&a.1 .0).unwrap());
    println!("head\tsat_fraction\tvalue\telement_Z\trow\tcol\tstructure");
    for (name, (frac, structure, r, c, z)) in rows {
        println!(
            "{name}\t{frac:.4}\t{:.6}\t{}\t{r}\t{c}\t{structure}",
            frac * gfn2_rs_core::nn::heads::SHIFT_LIMIT,
            z.map(|v| v.to_string()).unwrap_or_else(|| "-".to_string())
        );
    }
}
