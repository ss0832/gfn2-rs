// SPDX-License-Identifier: GPL-3.0-or-later
//! **EXPERIMENTAL** NN-xTB evaluation driver: single points with a trained
//! `.gfn2nn` model, dataset accuracy reports (NN-xTB vs baseline GFN2), and
//! **parameter distillation** — collapsing the environment-dependent learned
//! shifts into one static GFN2 parameter file and measuring what that costs.
//!
//! Shared by the cargo-built `nn_eval` binary and the `gfn2-nn-eval` Python
//! console script.

use crate::electronic::{run_electronic_core, ElectronicOptions};
use crate::error::{Gfn2Error, Result};
use crate::math::Vec3;
use crate::model::Gfn2PbcModel;
use crate::native_gradient::{native_analytic_gradient, NativeAnalyticGradientOptions};
use crate::nn::calculator::{load_nn_calculator, FallbackMode, NnCalculator, NnFallbackPolicy};
use crate::nn::dataset::{Dataset, DatasetReaction};
use crate::nn::distill::{
    build_distilled_parameters, shell_label, stamp_info, DistillAccumulator, DistillReport,
    DistillStat, ShiftKey, SPREAD_FLAG_FRACTION,
};
use crate::nn::train::{apply_scc_rung, structure_system, HARTREE_TO_KCAL, MAX_SCC_RUNG};
use crate::params::Gfn2Parameters;
use crate::system::{Atom, PeriodicSystem};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::Path;

struct Cli {
    weights: String,
    /// Dataset sources, in the order given: each entry is either a `.gfn2ds`
    /// FILE or a DIRECTORY of them, and they all load into ONE dataset sharing
    /// a single structure-name namespace (see [`Dataset::load_paths`]). Empty
    /// means no dataset run was requested.
    dataset: Vec<String>,
    xyz: Option<String>,
    forces: bool,
    /// Write the distilled static GFN2 parameter file here.
    distill_params: Option<String>,
    /// Which statistic of the observed shifts becomes the static value.
    distill_stat: DistillStat,
    /// Write the three-way (GFN2 / NN-xTB / distilled) markdown report here.
    report: Option<String>,
    /// Write one TSV row per scored reaction here.
    ///
    /// The markdown report folds every reaction into one of seven families,
    /// and `other` holds 2448 of the 2742 - too coarse to answer "how does
    /// this model do on THIS benchmark". The rows are already built for the
    /// family table; this writes them out with the `provenance` and
    /// `ref_method` the record carries, so any grouping (source file, GMTKN55
    /// subset, level of theory) can be made afterwards without re-running a
    /// forty-minute evaluation.
    per_reaction: Option<String>,
    /// Restrict the dataset to these families (see [`family_of`]).
    subset: Option<BTreeSet<String>>,
    /// Families the CALLER asserts the model was trained on. The report then
    /// splits the accuracy tables into in-sample and never-seen families.
    /// Nothing verifies the claim — a `.gfn2nn` records the training dataset
    /// PATH but not its contents, and that path's contents can have changed.
    trained_on: Option<BTreeSet<String>>,
    /// Replay the trainer's seeded reaction split with this holdout fraction
    /// so the report can separate in-sample from held-out reactions.
    split_holdout: Option<f64>,
    /// Seed for the split replay; defaults to the seed recorded in the model.
    split_seed: Option<u64>,
    /// The out-of-domain fallback policy, matching `gfn2_rs --nn-fallback`.
    ///
    /// Default ON, because that is what a caller of the shipped model gets.
    /// `off` reproduces what TRAINING measured: `nn_train` evaluates with
    /// [`NnFallbackPolicy::off`], so a saturated model's holdout MAE in the
    /// training log and its MAE here are not the same quantity — without this
    /// switch there was no way to compute the trainer's number from outside
    /// the trainer, and the gap between the two IS the saturation damage.
    nn_fallback: NnFallbackPolicy,
}

impl Cli {
    /// The dataset sources as one human-readable label, for the distillation
    /// provenance stamp and the report header.
    fn dataset_label(&self) -> String {
        if self.dataset.is_empty() {
            "?".to_string()
        } else {
            self.dataset.join(", ")
        }
    }
}

/// Parse the argument list. `Ok(None)` means the usage text was printed
/// (`-h`/`--help`) and the caller should exit with 0.
fn parse_cli(args: &[String]) -> Result<Option<Cli>> {
    let mut cli = Cli {
        weights: String::new(),
        dataset: Vec::new(),
        xyz: None,
        forces: false,
        distill_params: None,
        distill_stat: DistillStat::Median,
        report: None,
        per_reaction: None,
        subset: None,
        trained_on: None,
        split_holdout: None,
        split_seed: None,
        nn_fallback: NnFallbackPolicy::default(),
    };
    let take = |args: &[String], i: usize, flag: &str| -> Result<String> {
        args.get(i + 1)
            .cloned()
            .ok_or_else(|| Gfn2Error::InvalidInput(format!("missing value for {flag}")))
    };
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--weights" => {
                cli.weights = take(args, i, "--weights")?;
                i += 1;
            }
            // Repeatable: every occurrence adds a source to the same dataset.
            "--dataset" => {
                cli.dataset.push(take(args, i, "--dataset")?);
                i += 1;
            }
            "--xyz" => {
                cli.xyz = Some(take(args, i, "--xyz")?);
                i += 1;
            }
            "--forces" => cli.forces = true,
            "--distill-params" => {
                cli.distill_params = Some(take(args, i, "--distill-params")?);
                i += 1;
            }
            "--distill-stat" => {
                cli.distill_stat = DistillStat::parse(&take(args, i, "--distill-stat")?)?;
                i += 1;
            }
            "--report" => {
                cli.report = Some(take(args, i, "--report")?);
                i += 1;
            }
            "--per-reaction" => {
                cli.per_reaction = Some(take(args, i, "--per-reaction")?);
                i += 1;
            }
            "--subset" => {
                cli.subset = Some(parse_family_list(&take(args, i, "--subset")?, "--subset")?);
                i += 1;
            }
            "--trained-on" => {
                cli.trained_on = Some(parse_family_list(
                    &take(args, i, "--trained-on")?,
                    "--trained-on",
                )?);
                i += 1;
            }
            "--split-holdout" => {
                let v: f64 = take(args, i, "--split-holdout")?.parse().map_err(|_| {
                    Gfn2Error::InvalidInput("--split-holdout expects a number".to_string())
                })?;
                if !(0.0..1.0).contains(&v) {
                    return Err(Gfn2Error::InvalidInput(
                        "--split-holdout must be in [0, 1)".to_string(),
                    ));
                }
                cli.split_holdout = Some(v);
                i += 1;
            }
            "--split-seed" => {
                cli.split_seed = Some(take(args, i, "--split-seed")?.parse().map_err(|_| {
                    Gfn2Error::InvalidInput("--split-seed expects an integer".to_string())
                })?);
                i += 1;
            }
            "--nn-fallback" => {
                let v = take(args, i, "--nn-fallback")?;
                cli.nn_fallback.mode = match v.as_str() {
                    "off" => FallbackMode::Off,
                    // `on` kept as the spelling `gfn2_rs` and the Python
                    // binding accept; it means the DEFAULT mode, which as of
                    // v0.6.0 is `invalid` rather than `extrapolation`.
                    "on" | "invalid" => FallbackMode::Invalid,
                    "extrapolation" => FallbackMode::Extrapolation,
                    other => {
                        return Err(Gfn2Error::InvalidInput(format!(
                            "--nn-fallback expects 'off', 'on'/'invalid' or 'extrapolation', \
                             got {other:?}"
                        )))
                    }
                };
                if cli.nn_fallback.mode == FallbackMode::Off {
                    cli.nn_fallback.element_coverage = false;
                }
                i += 1;
            }
            "--nn-element-coverage" => {
                cli.nn_fallback.element_coverage = match take(args, i, "--nn-element-coverage")?
                    .as_str()
                {
                    "on" => true,
                    "off" => false,
                    other => {
                        return Err(Gfn2Error::InvalidInput(format!(
                            "--nn-element-coverage expects 'on' or 'off', got {other:?}"
                        )))
                    }
                };
                i += 1;
            }
            "--licenses" | "--third-party-licenses" => {
                // Every licence / attribution notice compiled into this
                // binary (see `crate::licenses`); exits like `--help`.
                crate::licenses::print_licenses();
                return Ok(None);
            }
            "--help" | "-h" => {
                print_usage();
                return Ok(None);
            }
            other => {
                return Err(Gfn2Error::InvalidInput(format!(
                    "unknown argument {other:?} (see --help)"
                )))
            }
        }
        i += 1;
    }
    if cli.weights.is_empty() {
        return Err(Gfn2Error::InvalidInput(
            "--weights FILE is required".to_string(),
        ));
    }
    if cli.dataset.is_empty() && cli.xyz.is_none() {
        return Err(Gfn2Error::InvalidInput(
            "pass --xyz FILE (single point) or --dataset SRC (report)".to_string(),
        ));
    }
    if cli.dataset.is_empty()
        && (cli.distill_params.is_some() || cli.report.is_some() || cli.per_reaction.is_some())
    {
        return Err(Gfn2Error::InvalidInput(
            "--distill-params and --report need --dataset SRC (the shifts are aggregated over \
             dataset geometries)"
                .to_string(),
        ));
    }
    // The trainer's split is a seeded shuffle of the FULL dataset's reaction
    // index list; a filtered dataset renumbers those indices, so replaying it
    // on a subset would label the wrong reactions.
    if cli.split_holdout.is_some() && cli.subset.is_some() {
        return Err(Gfn2Error::InvalidInput(
            "--split-holdout cannot be combined with --subset: the trainer's split is defined on \
             the full dataset's reaction indices"
                .to_string(),
        ));
    }
    Ok(Some(cli))
}

fn print_usage() {
    println!(
        "nn_eval (EXPERIMENTAL) - evaluate a trained NN-xTB model\n\
         \n\
         Usage: nn_eval --weights MODEL.gfn2nn (--xyz FILE [--forces] | --dataset SRC .. [options])\n\
         --weights FILE        trained .gfn2nn model (required)\n\
         --licenses            print every licence and attribution notice compiled\n\
                               into this binary, then exit\n\
         --xyz FILE            single-point energy (angstrom xyz); --forces adds the exact NN gradient\n\
         --dataset SRC         dataset source for the reaction-energy and zero-force report vs\n\
         \x20                     baseline GFN2: a .gfn2ds FILE or a DIRECTORY of them (a directory\n\
         \x20                     takes every *.gfn2ds directly inside it, no recursion).\n\
         \x20                     REPEATABLE: pass --dataset as often as needed to mix files and\n\
         \x20                     directories; they all load into ONE dataset sharing one\n\
         \x20                     structure-name namespace, so a $reaction may name species defined\n\
         \x20                     in another source and a name defined twice is an error.\n\
         \x20                     There is no default: you supply the evaluation data.\n\
         \x20                     The format is documented in docs/nn-xtb.md of\n\
         \x20                     the source repository\n\
         \n\
         Parameter distillation (needs --dataset):\n\
         --distill-params FILE write a STATIC GFN2 parameter file holding the aggregated learned\n\
         \x20                     shifts, plus FILE.stats.tsv with the per-key spread they discard\n\
         --distill-stat STAT   aggregation statistic: median (default) | mean\n\
         --per-reaction FILE   write one TSV row per scored reaction: name, family,\n\
  \x20                     n_species, reference kcal/mol, and the plain-GFN2,\n\
  \x20                     NN-xTB and distilled signed errors, plus the record''s\n\
  \x20                     provenance and reference method. The markdown report''s\n\
  \x20                     family table folds 2448 of 2742 reactions into `other`;\n\
  \x20                     this is the same data before that fold, so a per-source\n\
  \x20                     or per-benchmark breakdown needs no second evaluation\n\
  --report FILE         write a markdown three-way accuracy report:\n\
         \x20                     plain GFN2 vs NN-xTB vs the distilled static parameters\n\
         --subset F[,F..]      restrict the dataset to these families:\n\
         \x20                     {FAMILY_LIST}\n\
         --trained-on F[,F..]  families the model was trained on; the report then separates\n\
         \x20                     in-sample from never-seen families (asserted, not verified)\n\
         --split-holdout X     replay the trainer's seeded reaction split with holdout fraction X\n\
         \x20                     so the report separates in-sample from held-out reactions\n\
         --split-seed S        seed for that replay (default: the seed recorded in the model)\n\
--nn-fallback MODE    out-of-domain policy, as in `gfn2_rs --nn-fallback`:\n\
                      on|invalid (DEFAULT) substitutes plain GFN2 only when the\n\
                        shifted parameters are UNUSABLE - a physical floor\n\
                        rejects them, or the overlay breaks an SCC the baseline\n\
                        converges. Head saturation is reported, not acted on.\n\
                      extrapolation ALSO substitutes on head saturation. This\n\
                        was the default before v0.6.0; measurement is why it no\n\
                        longer is. The guard is per STRUCTURE while a reaction\n\
                        energy is a DIFFERENCE of structures, so rejecting some\n\
                        species and not others differences a corrected energy\n\
                        against an uncorrected one -- on the v0.6.0 checkpoint\n\
                        that turned S66 from 1.369 into 43.998 kcal/mol against\n\
                        plain GFN2's own 0.734.\n\
                      off never substitutes and disables the element check too;\n\
                        this is what TRAINING measures, so use it to reproduce\n\
                        the training log's holdout MAE\n\
--nn-element-coverage on|off\n\
                      fall back when the system contains an element the model\n\
                      was not trained on (DEFAULT on; forced off by\n\
                      --nn-fallback off). This is the one DIRECT out-of-domain\n\
                      signal: for an unseen element the predicted shift has an\n\
                      arbitrary direction, not merely a truncated magnitude.\n\
                      Needs a model that records `train_elements` (v0.6.0 and\n\
                      later); older files cannot be checked and are skipped.\n\
                      Turning it off is supported and not advisable",
        FAMILY_LIST = FAMILIES.join(", ")
    );
}

// ---------------------------------------------------------------------------
// Dataset families
// ---------------------------------------------------------------------------

/// Record-name prefixes that identify a benchmark family in a dataset.
const FAMILIES: [&str; 6] = ["s22", "s66", "w411", "aconf", "sconf", "mor41"];

/// Parse a comma-separated family list, rejecting unknown names.
fn parse_family_list(raw: &str, flag: &str) -> Result<BTreeSet<String>> {
    let set: BTreeSet<String> = raw
        .split(',')
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty())
        .collect();
    if set.is_empty() {
        return Err(Gfn2Error::InvalidInput(format!(
            "{flag} needs at least one family name"
        )));
    }
    for f in &set {
        if !FAMILIES.contains(&f.as_str()) {
            return Err(Gfn2Error::InvalidInput(format!(
                "unknown {flag} family {f:?}; known families: {}",
                FAMILIES.join(", ")
            )));
        }
    }
    Ok(set)
}

/// Family of a structure or reaction record, from its `<family>_...` name.
fn family_of(name: &str) -> &'static str {
    for f in FAMILIES {
        if name
            .strip_prefix(f)
            .map(|rest| rest.starts_with('_'))
            .unwrap_or(false)
        {
            return f;
        }
    }
    "other"
}

/// Keep only the reactions of the requested families, plus the structures they
/// need and the matching `zero_force` structures.
fn apply_subset(dataset: &mut Dataset, families: &BTreeSet<String>) -> Result<()> {
    let reactions: Vec<DatasetReaction> = dataset
        .reactions
        .iter()
        .filter(|r| families.contains(family_of(&r.name)))
        .cloned()
        .collect();
    let mut keep: BTreeSet<String> = reactions
        .iter()
        .flat_map(|r| r.species.iter().map(|(n, _)| n.clone()))
        .collect();
    for s in &dataset.structures {
        if s.zero_force && families.contains(family_of(&s.name)) {
            keep.insert(s.name.clone());
        }
    }
    dataset.structures.retain(|s| keep.contains(&s.name));
    dataset.reactions = reactions;
    if dataset.structures.is_empty() {
        return Err(Gfn2Error::InvalidInput(format!(
            "--subset {} selected no structures",
            families.iter().cloned().collect::<Vec<_>>().join(",")
        )));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Single point
// ---------------------------------------------------------------------------

fn read_xyz_angstrom(path: &str) -> Result<PeriodicSystem> {
    const ANGSTROM_TO_BOHR: f64 = 1.889_726_124_625_770_2;
    let text = std::fs::read_to_string(path)
        .map_err(|e| Gfn2Error::InvalidInput(format!("cannot read {path:?}: {e}")))?;
    let mut lines = text.lines();
    let n: usize = lines
        .next()
        .and_then(|l| l.trim().parse().ok())
        .ok_or_else(|| Gfn2Error::InvalidInput("bad xyz header".to_string()))?;
    let _comment = lines.next();
    let mut atoms = Vec::with_capacity(n);
    for line in lines.take(n) {
        let mut parts = line.split_whitespace();
        let sym = parts
            .next()
            .ok_or_else(|| Gfn2Error::InvalidInput("bad xyz atom line".to_string()))?;
        let z = crate::system::symbol_to_z(sym)
            .ok_or_else(|| Gfn2Error::InvalidInput(format!("unknown element {sym:?}")))?;
        let mut coord = |what: &str| -> Result<f64> {
            parts
                .next()
                .and_then(|t| t.parse().ok())
                .ok_or_else(|| Gfn2Error::InvalidInput(format!("bad xyz {what}")))
        };
        let (x, y, zc) = (coord("x")?, coord("y")?, coord("z")?);
        atoms.push(Atom {
            z,
            position: Vec3::new(x, y, zc) * ANGSTROM_TO_BOHR,
        });
    }
    if atoms.len() != n {
        return Err(Gfn2Error::InvalidInput("xyz atom count mismatch".to_string()));
    }
    Ok(PeriodicSystem::new(atoms, None))
}

fn single_point(cli: &Cli, calc: &NnCalculator) -> Result<()> {
    let xyz = cli.xyz.as_ref().unwrap();
    let system = read_xyz_angstrom(xyz)?;
    let template = Gfn2PbcModel::new(calc.base.clone());
    let base_options = ElectronicOptions::default();
    let policy = cli.nn_fallback;
    let (eval, options) = scc_ladder_eval(&system, &base_options, |o| {
        calc.evaluate_with_fallback(&system, &template, o, &policy)
            .map(|eval| (eval.electronic.converged, eval))
    })
    .map_err(|err| {
        Gfn2Error::InvalidInput(format!(
            "NN-xTB SCC for {xyz:?} failed every ladder rung ({err}); \
             no converged energy to report"
        ))
    })?;
    if eval.used_fallback {
        eprintln!(
            "nn_eval: FALLBACK for {xyz:?} - the learned correction was rejected ({}); \
             the numbers below are plain GFN2",
            eval.fallback_reason
        );
    }
    println!("NN-xTB total energy   : {:.12} Eh", eval.electronic.total_free);
    // The baseline walks its own ladder: plain GFN2 may need a different rung
    // than the NN-overlaid parameters. Its failure only costs the comparison
    // lines, not the NN energy above.
    match scc_ladder_eval(&system, &base_options, |o| {
        run_electronic_core(&system, &template, o.clone()).map(|r| (r.converged, r.total_free))
    }) {
        Ok((baseline, _)) => {
            println!("GFN2 baseline energy  : {:.12} Eh", baseline);
            println!(
                "NN shift              : {:.6e} Eh",
                eval.electronic.total_free - baseline
            );
        }
        Err(err) => eprintln!(
            "nn_eval: GFN2 baseline SCC for {xyz:?} failed every ladder rung ({err}); \
             baseline and NN-shift lines omitted"
        ),
    }
    if cli.forces {
        // `options` is the rung that produced the accepted converged `eval`;
        // the gradient must be evaluated under those same options.
        let grad_options = gradient_options(&options);
        let gradient = calc.gradient(&system, &template, &options, &eval, &grad_options)?;
        println!("exact NN-xTB gradient (Eh/bohr):");
        for (a, g) in gradient.iter().enumerate() {
            println!("  {a:4}  {:+.10e}  {:+.10e}  {:+.10e}", g.x, g.y, g.z);
        }
    }
    Ok(())
}

/// Analytic-gradient options matching a converged electronic option set.
fn gradient_options(options: &ElectronicOptions) -> NativeAnalyticGradientOptions {
    NativeAnalyticGradientOptions {
        electronic: options.clone(),
        include_repulsion: true,
        include_scc: true,
        include_d4: options.enable_d4,
        include_aes: options.enable_aes_scf,
        scf_tolerance_cap: 1.0e-10,
        compute_stress: false,
    }
}

// ---------------------------------------------------------------------------
// SCC ladder
// ---------------------------------------------------------------------------

/// Walk the trainer's SCC ladder from scratch (EEQ charge seed, rungs
/// `0..=MAX_SCC_RUNG`), accepting only results whose SCF actually converged.
/// `eval_at` abstracts over the NN-xTB and baseline GFN2 evaluations; it
/// returns `(converged, value)`. The accepted value is returned together with
/// the option set that produced it, so callers that do follow-up work (the
/// gradient path) evaluate under the same options. `Err` carries the last
/// failure reason once every rung has been exhausted.
fn scc_ladder_eval<T, F>(
    system: &PeriodicSystem,
    base: &ElectronicOptions,
    mut eval_at: F,
) -> std::result::Result<(T, ElectronicOptions), String>
where
    F: FnMut(&ElectronicOptions) -> Result<(bool, T)>,
{
    let eeq = crate::eeqbc::eeqbc_charges(system, base.charge).ok();
    let mut last_err: Option<String> = None;
    for rung in 0..=MAX_SCC_RUNG {
        let mut options = base.clone();
        if let Some(eeq) = &eeq {
            options.initial_atomic_charges = Some(eeq.q.clone());
        }
        apply_scc_rung(&mut options, rung);
        match eval_at(&options) {
            Ok((true, value)) => return Ok((value, options)),
            Ok((false, _)) => last_err = Some("SCC did not converge".to_string()),
            Err(e) => last_err = Some(e.to_string()),
        }
    }
    Err(last_err.unwrap_or_default())
}

/// Converge one structure's total free energy via [`scc_ladder_eval`]. A
/// structure that fails every rung yields `None` after a stderr warning, so
/// the report flags it instead of propagating a garbage energy into the MAE.
fn converged_total_energy<F>(
    name: &str,
    label: &str,
    system: &PeriodicSystem,
    base: &ElectronicOptions,
    eval_at: F,
) -> Option<(f64, ElectronicOptions)>
where
    F: FnMut(&ElectronicOptions) -> Result<(bool, f64)>,
{
    match scc_ladder_eval(system, base, eval_at) {
        Ok((energy, options)) => Some((energy, options)),
        Err(err) => {
            eprintln!(
                "nn_eval: {label} energy for structure {name:?} failed every SCC ladder rung \
                 ({err}); its reactions are excluded from the MAE"
            );
            None
        }
    }
}

// ---------------------------------------------------------------------------
// Error statistics
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, Default)]
struct ErrStats {
    n: usize,
    mae: f64,
    rms: f64,
    max_abs: f64,
    bias: f64,
}

impl ErrStats {
    fn from(errors: &[f64]) -> Self {
        if errors.is_empty() {
            return Self::default();
        }
        let n = errors.len();
        let mae = errors.iter().map(|e| e.abs()).sum::<f64>() / n as f64;
        let rms = (errors.iter().map(|e| e * e).sum::<f64>() / n as f64).sqrt();
        let max_abs = errors.iter().fold(0.0_f64, |m, e| m.max(e.abs()));
        let bias = errors.iter().sum::<f64>() / n as f64;
        Self {
            n,
            mae,
            rms,
            max_abs,
            bias,
        }
    }
}

/// `sqrt(sum |g|^2 / 3N)` over one structure's gradient.
fn gradient_rms(g: &[Vec3]) -> f64 {
    if g.is_empty() {
        return 0.0;
    }
    let sum: f64 = g.iter().map(|v| v.x * v.x + v.y * v.y + v.z * v.z).sum();
    (sum / (3 * g.len()) as f64).sqrt()
}

fn reaction_error(r: &DatasetReaction, energy: &HashMap<String, f64>) -> Option<f64> {
    let mut d = 0.0;
    for (name, coeff) in &r.species {
        d += coeff * energy.get(name)?;
    }
    Some(d * HARTREE_TO_KCAL - r.energy_kcal)
}

/// The NN column's reaction error, computed with ONE treatment for every
/// species of the reaction.
///
/// The out-of-domain guard is a per-STRUCTURE decision, but a reaction energy
/// is a DIFFERENCE of structures. Applying the guard species by species
/// differences a corrected energy against an uncorrected one, and the result
/// is not a compromise between the two methods — it is worse than either. On
/// the v0.6.0 training checkpoint that mixing turned S66 from 1.369 into
/// 43.998 kcal/mol, against plain GFN2's own 0.734 on the same 62 reactions,
/// and produced a 1648 kcal/mol outlier that neither method can produce alone.
///
/// So: if the guard rejected ANY species, the whole reaction is reported from
/// the baseline. That is the honest reading of "this reaction is out of
/// domain" and it is what the guard would have meant if it had been given the
/// reaction rather than a structure.
fn nn_reaction_error(
    r: &DatasetReaction,
    nn: &HashMap<String, f64>,
    baseline: &HashMap<String, f64>,
    fell_back: &BTreeSet<String>,
) -> Option<f64> {
    let mixed = r.species.iter().any(|(n, _)| fell_back.contains(n));
    reaction_error(r, if mixed { baseline } else { nn })
}

// ---------------------------------------------------------------------------
// Dataset report + distillation
// ---------------------------------------------------------------------------

/// Everything the dataset pass produced, kept so the markdown writer stays a
/// pure formatter.
struct DatasetRun {
    dataset: Dataset,
    gfn2: HashMap<String, f64>,
    nn: HashMap<String, f64>,
    distilled: HashMap<String, f64>,
    /// Structures whose learned correction the out-of-domain policy rejected.
    fallback_structures: Vec<String>,
    /// `(structure, method)` pairs whose SCC failed every ladder rung.
    unconverged: Vec<(String, &'static str)>,
    /// `zero_force` structures: name -> (GFN2, NN, distilled) gradient RMS.
    forces: Vec<(String, Option<f64>, Option<f64>, Option<f64>)>,
    /// Reaction names that are in the trainer's HELD-OUT split, when a split
    /// replay was requested.
    holdout_reactions: Option<BTreeSet<String>>,
    distill: Option<DistillReport>,
    /// Structures skipped by the distillation accumulator (fallback rows).
    distill_skipped: usize,
}

fn dataset_run(cli: &Cli, calc: &NnCalculator, model_seed: u64) -> Result<DatasetRun> {
    let mut dataset = Dataset::load_paths(&cli.dataset)?;
    dataset.validate_balance()?;
    let holdout_reactions = match cli.split_holdout {
        Some(frac) if frac > 0.0 => Some(replay_holdout_split(
            &dataset,
            cli.split_seed.unwrap_or(model_seed),
            frac,
        )),
        _ => None,
    };
    if let Some(families) = &cli.subset {
        apply_subset(&mut dataset, families)?;
    }

    let template = Gfn2PbcModel::new(calc.base.clone());
    // Mirror the trainer's base electronic options (nn_train_cli) so the
    // report scores the model under the conditions it was trained with.
    let mut base_options = ElectronicOptions::default();
    base_options.max_scf = 300;

    // `--per-reaction` writes the same three-way rows the report's family table
    // folds, so it needs the distilled column and therefore the distillation.
    // Without this the rows are all EXCLUDED for want of a distilled energy and
    // the file comes out empty but successful, which is the worst way to fail.
    let want_distill =
        cli.distill_params.is_some() || cli.report.is_some() || cli.per_reaction.is_some();
    let want_forces = cli.report.is_some();
    let mut acc = want_distill.then(|| DistillAccumulator::new(&calc.schema));
    let mut distill_skipped = 0usize;

    let mut nn_energy: HashMap<String, f64> = HashMap::new();
    let mut base_energy: HashMap<String, f64> = HashMap::new();
    let mut fallback_structures: Vec<String> = Vec::new();
    let mut unconverged: Vec<(String, &'static str)> = Vec::new();
    // name -> (gfn2, nn, distilled) gradient RMS
    let mut force_rows: BTreeMap<String, (Option<f64>, Option<f64>, Option<f64>)> = BTreeMap::new();

    for s in &dataset.structures {
        let (system, options) = structure_system(s, &base_options);
        let numbers = s.numbers.clone();
        let force_target = want_forces && s.zero_force;

        // --- NN-xTB -----------------------------------------------------
        let policy = cli.nn_fallback;
        match scc_ladder_eval(&system, &options, |o| {
            calc.evaluate_with_fallback(&system, &template, o, &policy)
                .map(|eval| (eval.electronic.converged, eval))
        }) {
            Ok((eval, accepted)) => {
                nn_energy.insert(s.name.clone(), eval.electronic.total_free);
                if eval.used_fallback {
                    fallback_structures.push(s.name.clone());
                }
                if let Some(acc) = acc.as_mut() {
                    if eval.used_fallback {
                        // A fallback carries `Delta-p == 0` and no overlay;
                        // accumulating it would bias every bucket to zero.
                        distill_skipped += 1;
                    } else {
                        acc.accumulate(&calc.base, &numbers, &eval.overlaid_model.params)?;
                    }
                }
                if force_target {
                    let grad_options = gradient_options(&accepted);
                    match calc.gradient(&system, &template, &accepted, &eval, &grad_options) {
                        Ok(g) => {
                            force_rows.entry(s.name.clone()).or_default().1 =
                                Some(gradient_rms(&g))
                        }
                        Err(e) => eprintln!(
                            "nn_eval: NN-xTB gradient for {:?} failed ({e}); excluded from the \
                             zero-force RMS",
                            s.name
                        ),
                    }
                }
            }
            Err(err) => {
                eprintln!(
                    "nn_eval: NN-xTB energy for structure {:?} failed every SCC ladder rung \
                     ({err}); its reactions are excluded from the MAE",
                    s.name
                );
                unconverged.push((s.name.clone(), "NN-xTB"));
            }
        }

        // --- plain GFN2 -------------------------------------------------
        match converged_total_energy(&s.name, "GFN2", &system, &options, |o| {
            run_electronic_core(&system, &template, o.clone()).map(|r| (r.converged, r.total_free))
        }) {
            Some((e, accepted)) => {
                base_energy.insert(s.name.clone(), e);
                if force_target {
                    match native_analytic_gradient(&system, &template, gradient_options(&accepted))
                    {
                        Ok(g) => {
                            force_rows.entry(s.name.clone()).or_default().0 =
                                Some(gradient_rms(&g.gradient))
                        }
                        Err(e) => eprintln!(
                            "nn_eval: GFN2 gradient for {:?} failed ({e}); excluded from the \
                             zero-force RMS",
                            s.name
                        ),
                    }
                }
            }
            None => unconverged.push((s.name.clone(), "GFN2")),
        }
    }

    let distill = acc.map(|a| a.finish());

    // --- distilled static parameters ------------------------------------
    let mut distilled_energy: HashMap<String, f64> = HashMap::new();
    if cli.report.is_some() || cli.per_reaction.is_some() {
        let report = distill.as_ref().expect("report/per-reaction implies distillation");
        let mut built = build_distilled_parameters(&calc.base, report, cli.distill_stat)?;
        // Score the parameters as they exist ON DISK: stamp, serialize and
        // re-parse, so the comparison measures the emitted file byte for byte
        // and not an in-memory shortcut. (`$info` is inert for the physics; the
        // stamp is applied here only so the two texts are identical.)
        stamp_info(
            &mut built.params,
            &cli.weights,
            &cli.dataset_label(),
            cli.distill_stat,
        );
        let text = built.params.to_param_file_string();
        let distilled_params = Gfn2Parameters::from_str(&text)?;
        let distilled_template = Gfn2PbcModel::new(distilled_params);
        for s in &dataset.structures {
            let (system, options) = structure_system(s, &base_options);
            match converged_total_energy(&s.name, "distilled", &system, &options, |o| {
                run_electronic_core(&system, &distilled_template, o.clone())
                    .map(|r| (r.converged, r.total_free))
            }) {
                Some((e, accepted)) => {
                    distilled_energy.insert(s.name.clone(), e);
                    if s.zero_force {
                        match native_analytic_gradient(
                            &system,
                            &distilled_template,
                            gradient_options(&accepted),
                        ) {
                            Ok(g) => {
                                force_rows.entry(s.name.clone()).or_default().2 =
                                    Some(gradient_rms(&g.gradient))
                            }
                            Err(e) => eprintln!(
                                "nn_eval: distilled gradient for {:?} failed ({e}); excluded from \
                                 the zero-force RMS",
                                s.name
                            ),
                        }
                    }
                }
                None => unconverged.push((s.name.clone(), "distilled")),
            }
        }
    }

    let forces = force_rows
        .into_iter()
        .map(|(name, (a, b, c))| (name, a, b, c))
        .collect();

    Ok(DatasetRun {
        dataset,
        gfn2: base_energy,
        nn: nn_energy,
        distilled: distilled_energy,
        fallback_structures,
        unconverged,
        forces,
        holdout_reactions,
        distill,
        distill_skipped,
    })
}

/// Reproduce the trainer's held-out reaction set (`train.rs`, `Trainer::new`):
/// a seeded Fisher-Yates shuffle of `0..n_reactions` whose first
/// `round(n * fraction)` entries are the holdout.
///
/// This is a REPLAY of another module's private split, valid only when the
/// dataset directory, its file set and the trainer's split code are all
/// unchanged. The report says so wherever it uses the result.
fn replay_holdout_split(dataset: &Dataset, seed: u64, fraction: f64) -> BTreeSet<String> {
    let n = dataset.reactions.len();
    let mut streams = crate::nn::rng::RngStreams::from_seed(seed);
    let mut order: Vec<usize> = (0..n).collect();
    streams.data.shuffle(&mut order);
    let n_hold = ((n as f64) * fraction).round() as usize;
    let n_hold = n_hold.min(n.saturating_sub(1));
    order[..n_hold]
        .iter()
        .map(|&i| dataset.reactions[i].name.clone())
        .collect()
}

/// Console table (backward compatible with the pre-distillation `nn_eval`)
/// plus the distilled column when it exists.
fn print_console_report(run: &DatasetRun) {
    let has_distilled = !run.distilled.is_empty();
    println!(
        "reaction                        ref_kcal   GFN2_err   NN_err{}",
        if has_distilled { "   DIST_err" } else { "" }
    );
    let (mut base_abs, mut nn_abs, mut dist_abs) = (0.0_f64, 0.0_f64, 0.0_f64);
    let (mut n, mut skipped) = (0usize, 0usize);
    let fell_back: BTreeSet<String> = run.fallback_structures.iter().cloned().collect();
    for r in &run.dataset.reactions {
        let e_base = reaction_error(r, &run.gfn2);
        let e_nn = nn_reaction_error(r, &run.nn, &run.gfn2, &fell_back);
        let e_dist = reaction_error(r, &run.distilled);
        let cell = |e: Option<f64>| match e {
            Some(v) => format!("{v:9.3}"),
            None => format!("{:>9}", "n/a"),
        };
        println!(
            "{:<30} {:9.3}  {}  {}{}",
            r.name,
            r.energy_kcal,
            cell(e_base),
            cell(e_nn),
            if has_distilled {
                format!("  {}", cell(e_dist))
            } else {
                String::new()
            }
        );
        let complete = e_base.is_some() && e_nn.is_some() && (!has_distilled || e_dist.is_some());
        if complete {
            base_abs += e_base.unwrap().abs();
            nn_abs += e_nn.unwrap().abs();
            dist_abs += e_dist.unwrap_or(0.0).abs();
            n += 1;
        } else {
            skipped += 1;
        }
    }
    if n > 0 {
        print!(
            "reaction-energy MAE (kcal/mol): GFN2 {:.3}  NN-xTB {:.3}",
            base_abs / n as f64,
            nn_abs / n as f64
        );
        if has_distilled {
            print!("  distilled {:.3}", dist_abs / n as f64);
        }
        println!("  ({n} reactions)");
    }
    if skipped > 0 {
        println!("excluded {skipped} reaction(s) with unconverged species (n/a rows) from the MAE");
    }
    if !run.fallback_structures.is_empty() {
        println!(
            "NN-xTB fallback: {} of {} structures scored as PLAIN GFN2 (learned correction \
             rejected as out-of-domain): {}",
            run.fallback_structures.len(),
            run.dataset.structures.len(),
            run.fallback_structures.join(", ")
        );
    }
}

/// Reaction errors for the three methods, restricted to the reactions where
/// ALL THREE have a converged energy for every species — the only set on which
/// a three-way comparison is meaningful.
struct ThreeWay {
    /// `(reaction name, family, gfn2, nn, distilled)`
    rows: Vec<(String, &'static str, f64, f64, f64)>,
    excluded: Vec<(String, String)>,
}

fn three_way(run: &DatasetRun) -> ThreeWay {
    let mut rows = Vec::new();
    let mut excluded = Vec::new();
    let fell_back: BTreeSet<String> = run.fallback_structures.iter().cloned().collect();
    for r in &run.dataset.reactions {
        let (b, n, d) = (
            reaction_error(r, &run.gfn2),
            nn_reaction_error(r, &run.nn, &run.gfn2, &fell_back),
            reaction_error(r, &run.distilled),
        );
        match (b, n, d) {
            (Some(b), Some(n), Some(d)) => {
                rows.push((r.name.clone(), family_of(&r.name), b, n, d))
            }
            _ => {
                let mut missing = Vec::new();
                if b.is_none() {
                    missing.push("GFN2");
                }
                if n.is_none() {
                    missing.push("NN-xTB");
                }
                if d.is_none() {
                    missing.push("distilled");
                }
                excluded.push((r.name.clone(), missing.join(", ")));
            }
        }
    }
    ThreeWay { rows, excluded }
}

fn method_table(title: &str, rows: &[(String, &'static str, f64, f64, f64)]) -> String {
    let g = ErrStats::from(&rows.iter().map(|r| r.2).collect::<Vec<_>>());
    let n = ErrStats::from(&rows.iter().map(|r| r.3).collect::<Vec<_>>());
    let d = ErrStats::from(&rows.iter().map(|r| r.4).collect::<Vec<_>>());
    let mut out = format!("{title}\n\n");
    out.push_str("| method | n | MAE (kcal/mol) | RMS | max abs | mean signed |\n");
    out.push_str("|---|---:|---:|---:|---:|---:|\n");
    for (label, s) in [("plain GFN2", g), ("NN-xTB", n), ("distilled static", d)] {
        out.push_str(&format!(
            "| {label} | {} | {:.3} | {:.3} | {:.3} | {:+.3} |\n",
            s.n, s.mae, s.rms, s.max_abs, s.bias
        ));
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn write_markdown_report(cli: &Cli, calc: &NnCalculator, run: &DatasetRun) -> Result<String> {
    let mut out = String::new();
    let tw = three_way(run);
    let report = run
        .distill
        .as_ref()
        .ok_or_else(|| Gfn2Error::InvalidInput("no distillation report".to_string()))?;

    out.push_str("# NN-xTB parameter distillation report (EXPERIMENTAL)\n\n");
    out.push_str(&format!(
        "* model: `{}`\n* dataset: `{}`\n* aggregation statistic: **{}**\n",
        cli.weights,
        cli.dataset_label(),
        cli.distill_stat.name()
    ));
    out.push_str(&format!(
        "* distilled parameter file: {}\n",
        cli.distill_params
            .as_deref()
            .map(|p| format!("`{p}`"))
            .unwrap_or_else(|| "(not written; distilled in memory for this report)".to_string())
    ));
    if let Some(sub) = &cli.subset {
        out.push_str(&format!(
            "* subset filter: `{}`\n",
            sub.iter().cloned().collect::<Vec<_>>().join(",")
        ));
    }
    out.push_str(&format!(
        "* structures evaluated: {} | reactions in scope: {}\n",
        run.dataset.structures.len(),
        run.dataset.reactions.len()
    ));
    out.push_str(&format!(
        "* shift samples: {} geometries / {} atoms ({} structure(s) skipped as \
         out-of-domain fallbacks)\n\n",
        report.n_structures, report.n_atoms, run.distill_skipped
    ));

    // -- honesty section --------------------------------------------------
    out.push_str("## Scope of these numbers — read this first\n\n");
    match &run.holdout_reactions {
        Some(hold) => {
            out.push_str(&format!(
                "A train/holdout split replay was requested (`--split-holdout {:.3}`, seed {}). \
                 {} of the {} reactions in this dataset land in the trainer's HELD-OUT set; the \
                 rest are in-sample. The tables below are reported for **all**, **train** and \
                 **holdout** separately.\n\n",
                cli.split_holdout.unwrap_or(0.0),
                cli.split_seed
                    .map(|s| s.to_string())
                    .unwrap_or_else(|| "from the model header".to_string()),
                hold.len(),
                run.dataset.reactions.len()
            ));
            out.push_str(
                "This split is a **replay** of `nn::train::Trainer::new`'s private seeded \
                 shuffle, not a label stored in the model file. It is only correct if the \
                 dataset directory, its file set and the trainer's split code are identical to \
                 the training run. Cross-check the holdout reaction count against the \
                 `final holdout: reactions N` line the training log printed before trusting it.\n\n",
            );
        }
        None => {
            out.push_str(
                "**No train/holdout split was applied, so treat every number below as \
                 IN-SAMPLE.** The dataset files encode no split (it is made by fixed seed at \
                 training time), and the `.gfn2nn` model \
                 records the training seed but not the holdout fraction, so this tool cannot \
                 recover the split on its own. `nn_train` holds out 20% of the reactions by \
                 default, which means roughly 80% of what is averaged here was trained on. \
                 Pass `--split-holdout 0.2` to replay the trainer's split and get separated \
                 numbers.\n\n",
            );
        }
    }
    if let Some(trained) = &cli.trained_on {
        let list = trained.iter().cloned().collect::<Vec<_>>().join(", ");
        let unseen: Vec<&str> = FAMILIES
            .iter()
            .copied()
            .filter(|f| !trained.contains(*f))
            .collect();
        out.push_str(&format!(
            "The caller asserted (`--trained-on {list}`) that this model was trained on the \
             **{list}** families, leaving **{}** never seen. This tool cannot verify that: a \
             `.gfn2nn` records the training dataset *path* and seed, not its contents, and the \
             contents at that path can have changed since. The claim is worth checking against \
             the training log's reaction count before relying on the split below.\n\n",
            if unseen.is_empty() {
                "no family".to_string()
            } else {
                unseen.join(", ")
            }
        ));
    }
    out.push_str(
        "**Known split leakage in this dataset** (`docs/nn-xtb.md`): S22/S66 \
         reactions each reference a dimer and its two rigid monomers, and the ACONF/SCONF \
         conformer reactions share a common reference conformer (`B_T`, `P_TT`, `H_ttt`, `C1`, \
         `G1`). A random split at the reaction level therefore leaks structure energies across \
         the split. The W4-11 free atoms are shared by every atomization reaction and cannot be \
         isolated at all. **None of the numbers here is a clean generalization estimate.**\n\n",
    );
    out.push_str(
        "Reaction rows enter a mean only when **all three** methods have a converged SCC for \
         **every** species of that reaction; unconverged species are listed below, never \
         averaged in.\n\n",
    );

    // -- three-way tables --------------------------------------------------
    out.push_str("## Reaction-energy accuracy\n\n");
    out.push_str(&method_table("### All reactions in scope", &tw.rows));
    out.push('\n');
    if let Some(hold) = &run.holdout_reactions {
        let train: Vec<_> = tw
            .rows
            .iter()
            .filter(|r| !hold.contains(&r.0))
            .cloned()
            .collect();
        let held: Vec<_> = tw
            .rows
            .iter()
            .filter(|r| hold.contains(&r.0))
            .cloned()
            .collect();
        out.push_str(&method_table("### Trainer's TRAIN split (in-sample)", &train));
        out.push('\n');
        out.push_str(&method_table("### Trainer's HELD-OUT split", &held));
        out.push('\n');
    }

    if let Some(trained) = &cli.trained_on {
        let seen: Vec<_> = tw
            .rows
            .iter()
            .filter(|r| trained.contains(r.1))
            .cloned()
            .collect();
        let unseen: Vec<_> = tw
            .rows
            .iter()
            .filter(|r| !trained.contains(r.1))
            .cloned()
            .collect();
        out.push_str(&method_table(
            "### Families the model was trained on (IN-SAMPLE — not a generalization estimate)",
            &seen,
        ));
        out.push('\n');
        out.push_str(&method_table(
            "### Families the model has NEVER seen (out-of-sample)",
            &unseen,
        ));
        out.push_str(
            "\nThe out-of-sample block is the only table on this page that says anything about \
             generalization. Read the distilled column there before deciding whether the static \
             file is usable.\n\n",
        );
    }

    out.push_str("### Per family (MAE, kcal/mol)\n\n");
    out.push_str("| family | n | plain GFN2 | NN-xTB | distilled static |\n|---|---:|---:|---:|---:|\n");
    let mut families: Vec<&'static str> = tw.rows.iter().map(|r| r.1).collect();
    families.sort_unstable();
    families.dedup();
    for f in families {
        let sub: Vec<_> = tw.rows.iter().filter(|r| r.1 == f).collect();
        let g = ErrStats::from(&sub.iter().map(|r| r.2).collect::<Vec<_>>());
        let n = ErrStats::from(&sub.iter().map(|r| r.3).collect::<Vec<_>>());
        let d = ErrStats::from(&sub.iter().map(|r| r.4).collect::<Vec<_>>());
        out.push_str(&format!(
            "| {f} | {} | {:.3} | {:.3} | {:.3} |\n",
            g.n, g.mae, n.mae, d.mae
        ));
    }
    out.push('\n');

    // -- zero force -------------------------------------------------------
    out.push_str("## Zero-force structures (`zero_force= true`)\n\n");
    let complete: Vec<_> = run
        .forces
        .iter()
        .filter(|(_, a, b, c)| a.is_some() && b.is_some() && c.is_some())
        .collect();
    if complete.is_empty() {
        out.push_str("No structure had a gradient from all three methods.\n\n");
    } else {
        let agg = |pick: fn(&(String, Option<f64>, Option<f64>, Option<f64>)) -> f64| -> f64 {
            let v: Vec<f64> = complete.iter().map(|r| pick(r)).collect();
            (v.iter().map(|x| x * x).sum::<f64>() / v.len() as f64).sqrt()
        };
        out.push_str(&format!(
            "Aggregate RMS of the analytic gradient over {} structures (Eh/bohr; the reference \
             value is 0):\n\n| method | RMS |\n|---|---:|\n| plain GFN2 | {:.4e} |\n| NN-xTB | \
             {:.4e} |\n| distilled static | {:.4e} |\n\n",
            complete.len(),
            agg(|r| r.1.unwrap()),
            agg(|r| r.2.unwrap()),
            agg(|r| r.3.unwrap())
        ));
        out.push_str("| structure | GFN2 | NN-xTB | distilled |\n|---|---:|---:|---:|\n");
        for (name, a, b, c) in &complete {
            out.push_str(&format!(
                "| `{name}` | {:.3e} | {:.3e} | {:.3e} |\n",
                a.unwrap(),
                b.unwrap(),
                c.unwrap()
            ));
        }
        out.push('\n');
        let partial = run.forces.len() - complete.len();
        if partial > 0 {
            out.push_str(&format!(
                "{partial} zero-force structure(s) had a gradient from only some methods and are \
                 excluded from the table above.\n\n"
            ));
        }
    }

    // -- variance disclosure ----------------------------------------------
    out.push_str(&variance_section(calc, report, cli.distill_stat));

    // -- exclusions --------------------------------------------------------
    out.push_str("## Convergence and exclusions\n\n");
    if run.unconverged.is_empty() {
        out.push_str("Every structure converged under every method.\n\n");
    } else {
        out.push_str(&format!(
            "{} (structure, method) pair(s) failed every SCC ladder rung and were excluded:\n\n",
            run.unconverged.len()
        ));
        for (name, method) in &run.unconverged {
            out.push_str(&format!("* `{name}` — {method}\n"));
        }
        out.push('\n');
    }
    if !tw.excluded.is_empty() {
        out.push_str(&format!(
            "{} reaction(s) excluded from every mean above (missing a converged species):\n\n",
            tw.excluded.len()
        ));
        for (name, missing) in &tw.excluded {
            out.push_str(&format!("* `{name}` — no energy from: {missing}\n"));
        }
        out.push('\n');
    }
    if !run.fallback_structures.is_empty() {
        out.push_str(&format!(
            "{} of {} structures were scored by the NN-xTB column as **plain GFN2** because the \
             out-of-domain policy rejected the learned correction; they also contributed no \
             shift samples to the distillation:\n\n",
            run.fallback_structures.len(),
            run.dataset.structures.len()
        ));
        for name in &run.fallback_structures {
            out.push_str(&format!("* `{name}`\n"));
        }
        out.push('\n');
    }
    Ok(out)
}

/// The variance-disclosure section: what the static projection threw away.
fn variance_section(calc: &NnCalculator, report: &DistillReport, stat: DistillStat) -> String {
    let mut out = String::new();
    out.push_str("## Variance disclosure — what the static file throws away\n\n");
    let total = report.stats.len();
    let flagged = report.flagged();
    out.push_str(&format!(
        "Distillation replaces a per-atom `Delta-p(environment)` with ONE number per element (and \
         per element shell). {} of {} aggregation buckets have a sample standard deviation above \
         {:.0}% of their mean absolute shift, i.e. the network was genuinely using them \
         environment-dependently and freezing them is a real loss.\n\n",
        flagged.len(),
        total,
        SPREAD_FLAG_FRACTION * 100.0
    ));
    if !flagged.is_empty() {
        out.push_str(&format!(
            "Worst {} by `std / |mean|`:\n\n| key | element / shell | n | mean shift | median \
             shift | std | std/\\|mean\\| |\n|---|---|---:|---:|---:|---:|---:|\n",
            flagged.len().min(30)
        ));
        for (key, s) in flagged.iter().take(30) {
            let where_ = match key {
                ShiftKey::Atom { z, .. } => {
                    crate::system::z_to_symbol(*z).unwrap_or("?").to_string()
                }
                ShiftKey::Shell { z, slot, .. } => format!(
                    "{} {}",
                    crate::system::z_to_symbol(*z).unwrap_or("?"),
                    shell_label(&calc.base, *z, *slot)
                ),
                ShiftKey::Global { .. } => "(global)".to_string(),
            };
            let ratio = s.spread_ratio();
            out.push_str(&format!(
                "| `{}.{}` | {} | {} | {:+.4e} | {:+.4e} | {:.4e} | {} |\n",
                key.scope(),
                key.key_name(),
                where_,
                s.count,
                s.mean,
                s.median,
                s.std,
                if ratio.is_finite() {
                    format!("{ratio:.2}")
                } else {
                    "inf".to_string()
                }
            ));
        }
        out.push('\n');
    }
    let dropped: Vec<_> = report
        .stats
        .iter()
        .filter(|(k, _)| !k.is_representable())
        .collect();
    if !dropped.is_empty() {
        let worst = dropped
            .iter()
            .map(|(_, s)| s.value(stat).abs())
            .fold(0.0_f64, f64::max);
        out.push_str(&format!(
            "### Not representable in a GFN2 parameter file\n\n{} bucket(s) belong to learnable \
             keys that have **no column** in the parameter-file format and are therefore lost \
             entirely, not merely frozen:\n\n* `atom.en` — the per-atom Pauling \
             electronegativity of the H0 `enscale` prefactor lives in `data_tables`, not in the \
             `$Z=` blocks.\n* `shell.third` — the shell-resolved third-order multiplier \
             `K_(a,l)` is 1.0 in every parameter file and has no key at all.\n\nLargest \
             {} shift dropped this way: {:.4e}. Any accuracy the network bought with those two \
             keys is unavailable to the distilled file by construction.\n\n",
            dropped.len(),
            stat.name(),
            worst
        ));
    }
    out.push_str(
        "The full per-bucket table (mean / median / std / min / max / count / flag) is in the \
         companion `.stats.tsv`.\n\n",
    );
    out
}

fn dataset_report(cli: &Cli, calc: &NnCalculator, model_seed: u64) -> Result<()> {
    let run = dataset_run(cli, calc, model_seed)?;
    print_console_report(&run);

    if let (Some(out_path), Some(report)) = (cli.distill_params.as_ref(), run.distill.as_ref()) {
        let mut built = build_distilled_parameters(&calc.base, report, cli.distill_stat)?;
        stamp_info(
            &mut built.params,
            &cli.weights,
            &cli.dataset_label(),
            cli.distill_stat,
        );
        let text = built.params.to_param_file_string();
        // Round-trip guard: a file that does not parse back is not a
        // parameter file, and must not be presented as one.
        Gfn2Parameters::from_str(&text).map_err(|e| {
            Gfn2Error::InvalidInput(format!(
                "the distilled parameter text does not parse back ({e}); nothing was written"
            ))
        })?;
        std::fs::write(out_path, &text).map_err(|e| {
            Gfn2Error::InvalidInput(format!("cannot write {out_path:?}: {e}"))
        })?;
        let tsv_path = format!("{}.stats.tsv", out_path.trim_end_matches(".txt"));
        std::fs::write(&tsv_path, report.stats_tsv(cli.distill_stat)).map_err(|e| {
            Gfn2Error::InvalidInput(format!("cannot write {tsv_path:?}: {e}"))
        })?;
        println!();
        println!(
            "distilled {} shift(s) into {out_path} using the {} of {} geometries / {} atoms",
            built.applied,
            cli.distill_stat.name(),
            report.n_structures,
            report.n_atoms
        );
        println!("per-key spread written to {tsv_path}");
        let flagged = report.flagged();
        println!(
            "environment-dependent keys: {} of {} buckets have std > {:.0}% of |mean shift|",
            flagged.len(),
            report.stats.len(),
            SPREAD_FLAG_FRACTION * 100.0
        );
        for (key, s) in flagged.iter().take(15) {
            let ratio = s.spread_ratio();
            println!(
                "  {:<28} n={:<6} mean {:+.3e}  median {:+.3e}  std {:.3e}  std/|mean| {}",
                key.label(),
                s.count,
                s.mean,
                s.median,
                s.std,
                if ratio.is_finite() {
                    format!("{ratio:.2}")
                } else {
                    "inf".to_string()
                }
            );
        }
        if flagged.len() > 15 {
            println!("  ... {} more (see {tsv_path})", flagged.len() - 15);
        }
        if !built.dropped.is_empty() {
            println!(
                "DROPPED {} bucket(s) with no GFN2 parameter-file column (atom.en, shell.third); \
                 their learned shift is NOT in {out_path}",
                built.dropped.len()
            );
        }
        for w in &built.warnings {
            println!("warning: {w}");
        }
    }

    if let Some(path) = cli.per_reaction.as_ref() {
        let tw = three_way(&run);
        let by_name: std::collections::HashMap<&str, &crate::nn::dataset::DatasetReaction> = run
            .dataset
            .reactions
            .iter()
            .map(|r| (r.name.as_str(), r))
            .collect();
        let mut tsv = String::from(
            "reaction\tfamily\tn_species\tref_kcal\tgfn2_err\tnn_err\tdistilled_err\tref_method\tprovenance\n",
        );
        for (name, family, gfn2, nn, distilled) in &tw.rows {
            let record = by_name.get(name.as_str()).ok_or_else(|| {
                Gfn2Error::InvalidInput(format!("scored reaction {name:?} is not in the dataset"))
            })?;
            tsv.push_str(&format!(
                "{name}\t{family}\t{}\t{:.8}\t{gfn2:.8}\t{nn:.8}\t{distilled:.8}\t{}\t{}\n",
                record.species.len(),
                record.energy_kcal,
                record.ref_method.replace(['\t', '\n'], " "),
                record.provenance.replace(['\t', '\n'], " "),
            ));
        }
        std::fs::write(path, tsv)
            .map_err(|e| Gfn2Error::InvalidInput(format!("cannot write {path:?}: {e}")))?;
        println!(
            "per-reaction errors written to {path} ({} scored, {} excluded)",
            tw.rows.len(),
            tw.excluded.len()
        );
    }

    if let Some(path) = cli.report.as_ref() {
        let md = write_markdown_report(cli, calc, &run)?;
        std::fs::write(path, md)
            .map_err(|e| Gfn2Error::InvalidInput(format!("cannot write {path:?}: {e}")))?;
        println!("three-way accuracy report written to {path}");
    }
    Ok(())
}

fn run(args: &[String]) -> Result<()> {
    // `parse_cli` returns `None` after printing the usage text (the old
    // `std::process::exit(0)` help path); that is a successful exit here.
    let cli = match parse_cli(args)? {
        Some(cli) => cli,
        None => return Ok(()),
    };
    eprintln!("nn_eval: EXPERIMENTAL NN-xTB evaluation");
    let path = Path::new(&cli.weights);
    let calc = load_nn_calculator(path)?;
    // Only needed to default `--split-seed`; a header re-read is cheap next to
    // a whole dataset pass.
    let model_seed = if cli.split_holdout.is_some() && cli.split_seed.is_none() {
        crate::nn::model_io::read_model(path)?.0.seed
    } else {
        0
    };
    if cli.xyz.is_some() {
        single_point(&cli, &calc)?;
    }
    if !cli.dataset.is_empty() {
        dataset_report(&cli, &calc, model_seed)?;
    }
    Ok(())
}

/// Run the `nn_eval` CLI on `args` (the argument list *without* argv[0]) and
/// return the process exit code: 0 on success (including `--help`), 2 on error.
pub fn cli_main(args: &[String]) -> i32 {
    if let Err(e) = run(args) {
        eprintln!("nn_eval error: {e}");
        return 2;
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn families_are_recognized_from_record_names() {
        assert_eq!(family_of("s22_01_dimer"), "s22");
        assert_eq!(family_of("s66_12_interaction"), "s66");
        assert_eq!(family_of("w411_atomization_h2o"), "w411");
        assert_eq!(family_of("aconf_B_T"), "aconf");
        assert_eq!(family_of("sconf_C1"), "sconf");
        assert_eq!(family_of("mor41_PR06"), "mor41");
        // No underscore after the prefix: not a family match.
        assert_eq!(family_of("s221_x"), "other");
        assert_eq!(family_of("something_else"), "other");
    }

    #[test]
    fn cli_rejects_distillation_without_a_dataset() {
        let args: Vec<String> = ["--weights", "m.gfn2nn", "--xyz", "a.xyz", "--report", "r.md"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        assert!(parse_cli(&args).is_err());
    }

    #[test]
    fn cli_rejects_a_split_replay_on_a_subset() {
        let args: Vec<String> = [
            "--weights",
            "m.gfn2nn",
            "--dataset",
            "d",
            "--subset",
            "s22",
            "--split-holdout",
            "0.2",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        assert!(parse_cli(&args).is_err());
    }

    #[test]
    fn cli_parses_the_distillation_flags() {
        let args: Vec<String> = [
            "--weights",
            "m.gfn2nn",
            "--dataset",
            "d",
            "--distill-params",
            "out.txt",
            "--distill-stat",
            "mean",
            "--report",
            "r.md",
            "--subset",
            "s22, w411",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        let cli = parse_cli(&args).unwrap().unwrap();
        assert_eq!(cli.distill_params.as_deref(), Some("out.txt"));
        assert_eq!(cli.distill_stat, DistillStat::Mean);
        assert_eq!(cli.report.as_deref(), Some("r.md"));
        let sub = cli.subset.unwrap();
        assert!(sub.contains("s22") && sub.contains("w411") && sub.len() == 2);
    }

    #[test]
    fn cli_parses_trained_on_families() {
        let args: Vec<String> = [
            "--weights",
            "m.gfn2nn",
            "--dataset",
            "d",
            "--report",
            "r.md",
            "--trained-on",
            "s22,mor41",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        let cli = parse_cli(&args).unwrap().unwrap();
        let t = cli.trained_on.unwrap();
        assert!(t.contains("s22") && t.contains("mor41") && t.len() == 2);
        assert!(parse_family_list("s22,nope", "--trained-on").is_err());
    }

    /// `--dataset` is repeatable and keeps every source, in order: one
    /// directory plus one explicitly named file is a legal spelling.
    #[test]
    fn cli_collects_repeated_dataset_sources() {
        let args: Vec<String> = [
            "--weights",
            "m.gfn2nn",
            "--dataset",
            "my/set",
            "--dataset",
            "extra/forces.gfn2ds",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        let cli = parse_cli(&args).unwrap().unwrap();
        assert_eq!(cli.dataset, vec!["my/set", "extra/forces.gfn2ds"]);
        assert_eq!(cli.dataset_label(), "my/set, extra/forces.gfn2ds");

        // No --dataset at all still means "no dataset run requested".
        let args: Vec<String> = ["--weights", "m.gfn2nn", "--xyz", "a.xyz"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        assert!(parse_cli(&args).unwrap().unwrap().dataset.is_empty());
    }

    #[test]
    fn cli_rejects_an_unknown_subset_family() {
        let args: Vec<String> = ["--weights", "m.gfn2nn", "--dataset", "d", "--subset", "qm9"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        assert!(parse_cli(&args).is_err());
    }

    #[test]
    fn error_statistics_match_their_definitions() {
        let s = ErrStats::from(&[1.0, -3.0, 2.0]);
        assert_eq!(s.n, 3);
        assert!((s.mae - 2.0).abs() < 1e-12);
        assert!((s.rms - (14.0_f64 / 3.0).sqrt()).abs() < 1e-12);
        assert!((s.max_abs - 3.0).abs() < 1e-12);
        assert!((s.bias - 0.0).abs() < 1e-12);
        assert_eq!(ErrStats::from(&[]).n, 0);
    }

    #[test]
    fn gradient_rms_is_per_component() {
        let g = vec![Vec3::new(1.0, 0.0, 0.0), Vec3::new(0.0, 1.0, 0.0)];
        // two atoms, six components, two of them unity
        assert!((gradient_rms(&g) - (2.0_f64 / 6.0).sqrt()).abs() < 1e-12);
        assert_eq!(gradient_rms(&[]), 0.0);
    }
}
