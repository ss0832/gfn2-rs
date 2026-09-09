// SPDX-License-Identifier: GPL-3.0-or-later
//! **EXPERIMENTAL** NN-xTB training driver.
//!
//! Trains the MACE-encoder parameter-shift network on a `.gfn2ds` dataset the
//! caller supplies with `--dataset` (required; there is no default source) and
//! writes a `.gfn2nn` model file. Deterministic for a fixed `--seed`.
//!
//! Shared by the cargo-built `nn_train` binary and the `gfn2-nn-train` Python
//! console script.

use crate::electronic::ElectronicOptions;
use crate::error::{Gfn2Error, Result};
use crate::model::Gfn2PbcModel;
use crate::nn::calculator::NnCalculator;
use crate::nn::dataset::Dataset;
use crate::nn::heads::{HeadStack, ShiftBound};
use crate::nn::mace::{MaceConfig, MaceEncoder};
use crate::nn::model_io::{write_model, ModelHeader};
use crate::nn::overlay::LearnSchema;
use crate::nn::rng::Pcg32;
use crate::nn::train::{EnergyNormalization, OptimizerKind, TrainConfig, Trainer};
use crate::params::Gfn2Parameters;
use std::io::Write as _;
use std::path::PathBuf;

const ANGSTROM_TO_BOHR: f64 = 1.889_726_124_625_770_2;

struct Cli {
    /// Dataset sources, in the order given: each entry is either a `.gfn2ds`
    /// FILE or a DIRECTORY of them. They all load into ONE dataset sharing a
    /// single structure-name namespace (see [`Dataset::load_paths`]).
    dataset: Vec<String>,
    out: String,
    log: Option<String>,
    preset: String,
    epochs: usize,
    lr: f64,
    optimizer: OptimizerKind,
    seed: u64,
    w_energy: f64,
    w_force: f64,
    w_freq: f64,
    w_excitation: f64,
    holdout: f64,
    checkpoint_every: usize,
    holdout_every: usize,
    /// Initialize the network weights from an existing `.gfn2nn` checkpoint
    /// (tensors matched by name AND shape; anything the checkpoint lacks —
    /// e.g. heads added to the schema since — keeps its fresh init).
    init_model: Option<String>,
    /// Heads to remove from [`LearnSchema::default_v050`] before building the
    /// network, by full name (`global.gam3p`, `atom.rcov`, ...).
    ///
    /// A head that keeps hitting its `ClampSte` bound is a hard error per item
    /// (the STE gradient stops matching the true derivative, so the forces
    /// would not belong to the PES), which costs every item that touches it and
    /// drags the plateau LR backoff down with it. Dropping the head trains the
    /// rest of the schema at full step size instead of paying that tax every
    /// epoch. The names are validated against the schema, so a typo is an
    /// error rather than a silent no-op.
    drop_heads: Vec<String>,
    /// Checkpoint-selection criterion: "train" (best training loss, the
    /// historical behavior) or "holdout" (best held-out energy MAE at the
    /// `--holdout-every` evaluations — recommended, avoids shipping past the
    /// generalization optimum).
    select_by: String,
    /// Items per optimizer step, evaluated concurrently (deterministic;
    /// 1 = the official per-item stepping).
    batch_size: usize,
    /// Frequency items visited per epoch (0 = all; deterministic rotation).
    freq_per_epoch: usize,
    /// Excitation items visited per epoch (0 = all; deterministic rotation).
    excitation_per_epoch: usize,
    /// Cap on total TRAIN items (stratified ~3:3:1, element-coverage first).
    max_items: Option<usize>,
    /// Per-item loss above which an item is dropped from the current epoch.
    max_sample_loss: f64,
    /// Huber transition point in sqrt(normalized-loss) units.
    huber_delta: f64,
    /// Reaction-energy residual scaling (see EnergyNormalization).
    energy_normalization: EnergyNormalization,
    /// Use the fully-analytic NN Hessian for the frequency loss.
    analytic_freq_hessian: bool,
    /// Bounded map closing every head: `clamp` (the paper's, default) or
    /// `tanh` (analytic). Recorded in the model header, because the weights of
    /// a model trained under one do not transfer to the other once any head
    /// approaches the bound.
    bound: String,
}

impl Default for Cli {
    fn default() -> Self {
        Self {
            dataset: Vec::new(),
            out: "nnxtb_model.gfn2nn".to_string(),
            log: None,
            preset: "small".to_string(),
            epochs: 500,
            // Official NN-xTB starting_lr (CodeOcean train_unified.yaml); an
            // early run at 1e-3 drove the heads into clamp saturation.
            lr: 1.0e-4,
            optimizer: OptimizerKind::AdamW,
            seed: 20260821,
            w_energy: 1.0,
            w_force: 1.0,
            w_freq: 0.0,
            w_excitation: 0.0,
            holdout: 0.2,
            checkpoint_every: 25,
            holdout_every: 50,
            init_model: None,
            drop_heads: Vec::new(),
            select_by: "train".to_string(),
            batch_size: 1,
            freq_per_epoch: 0,
            excitation_per_epoch: 0,
            max_items: None,
            max_sample_loss: 0.0,
            huber_delta: 10.0,
            energy_normalization: EnergyNormalization::None,
            analytic_freq_hessian: true,
            bound: "clamp".to_string(),
        }
    }
}

/// [`LearnSchema::default_v050`] with `drop` removed, or an error naming the
/// heads that do not exist.
///
/// The validation is the point. [`LearnSchema::without_heads`] ignores names it
/// does not recognize, so without this check a mistyped `--drop-heads` would
/// train the FULL schema while reporting success — the run would look exactly
/// like the one that was asked for, and the head it was supposed to remove
/// would go on saturating.
fn schema_less_dropped_heads(drop: &[String]) -> Result<LearnSchema> {
    let full = LearnSchema::default_v050();
    if drop.is_empty() {
        return Ok(full);
    }
    let present: Vec<String> = full.head_specs().into_iter().map(|s| s.name).collect();
    let unknown: Vec<&str> = drop
        .iter()
        .map(String::as_str)
        .filter(|n| !present.iter().any(|p| p == n))
        .collect();
    if !unknown.is_empty() {
        return Err(Gfn2Error::InvalidInput(format!(
            "--drop-heads: no such head(s) in the schema: {}. Known heads: {}",
            unknown.join(", "),
            present.join(", ")
        )));
    }
    let names: Vec<&str> = drop.iter().map(String::as_str).collect();
    let cut = full.without_heads(&names);
    eprintln!(
        "nn_train: dropped {} head(s) from the schema ({} -> {} heads): {}",
        names.len(),
        present.len(),
        cut.head_specs().len(),
        names.join(", ")
    );
    Ok(cut)
}

fn preset_config(name: &str) -> Result<MaceConfig> {
    match name {
        // Full paper scale (unified model).
        "unified" => Ok(MaceConfig {
            layers: 4,
            l_max: 3,
            nu_max: 3,
            channels: 256,
            n_radial: 8,
            r_cut: 5.0 * ANGSTROM_TO_BOHR,
            envelope_p: 6,
            n_elements: 86,
        }),
        // Locally trainable reduced model (same architecture family).
        "small" => Ok(MaceConfig {
            layers: 3,
            l_max: 2,
            nu_max: 3,
            channels: 64,
            n_radial: 8,
            r_cut: 5.0 * ANGSTROM_TO_BOHR,
            envelope_p: 6,
            n_elements: 86,
        }),
        "tiny" => Ok(MaceConfig::tiny()),
        other => Err(Gfn2Error::InvalidInput(format!(
            "unknown --preset {other:?} (expected unified, small or tiny)"
        ))),
    }
}

/// Parse the argument list. `Ok(None)` means the usage text was printed
/// (`-h`/`--help`) and the caller should exit with 0.
fn parse_cli(args: &[String]) -> Result<Option<Cli>> {
    let mut cli = Cli::default();
    // `--dataset` is repeatable and REQUIRED. There is no default source, so
    // every occurrence simply appends and an empty list is rejected below.
    let mut i = 0;
    let take = |args: &[String], i: usize, flag: &str| -> Result<String> {
        args.get(i + 1)
            .cloned()
            .ok_or_else(|| Gfn2Error::InvalidInput(format!("missing value for {flag}")))
    };
    while i < args.len() {
        match args[i].as_str() {
            "--dataset" => {
                cli.dataset.push(take(&args, i, "--dataset")?);
                i += 1;
            }
            "--bound" => {
                cli.bound = take(&args, i, "--bound")?;
                ShiftBound::parse(&cli.bound)?;
                i += 1;
            }
            "--out" => {
                cli.out = take(&args, i, "--out")?;
                i += 1;
            }
            "--log" => {
                cli.log = Some(take(&args, i, "--log")?);
                i += 1;
            }
            "--preset" => {
                cli.preset = take(&args, i, "--preset")?;
                i += 1;
            }
            "--epochs" => {
                cli.epochs = take(&args, i, "--epochs")?.parse().map_err(|_| {
                    Gfn2Error::InvalidInput("--epochs expects an integer".to_string())
                })?;
                i += 1;
            }
            "--lr" => {
                cli.lr = take(&args, i, "--lr")?
                    .parse()
                    .map_err(|_| Gfn2Error::InvalidInput("--lr expects a number".to_string()))?;
                i += 1;
            }
            "--optimizer" => {
                cli.optimizer = match take(&args, i, "--optimizer")?.as_str() {
                    "adamw" => OptimizerKind::AdamW,
                    "muon" => OptimizerKind::Muon,
                    other => {
                        return Err(Gfn2Error::InvalidInput(format!(
                            "unknown --optimizer {other:?} (adamw or muon)"
                        )))
                    }
                };
                i += 1;
            }
            "--seed" => {
                cli.seed = take(&args, i, "--seed")?.parse().map_err(|_| {
                    Gfn2Error::InvalidInput("--seed expects an integer".to_string())
                })?;
                i += 1;
            }
            "--w-energy" => {
                cli.w_energy = take(&args, i, "--w-energy")?.parse().map_err(|_| {
                    Gfn2Error::InvalidInput("--w-energy expects a number".to_string())
                })?;
                i += 1;
            }
            "--w-force" => {
                cli.w_force = take(&args, i, "--w-force")?.parse().map_err(|_| {
                    Gfn2Error::InvalidInput("--w-force expects a number".to_string())
                })?;
                i += 1;
            }
            "--w-freq" => {
                cli.w_freq = take(&args, i, "--w-freq")?.parse().map_err(|_| {
                    Gfn2Error::InvalidInput("--w-freq expects a number".to_string())
                })?;
                i += 1;
            }
            "--w-excitation" => {
                cli.w_excitation = take(&args, i, "--w-excitation")?.parse().map_err(|_| {
                    Gfn2Error::InvalidInput("--w-excitation expects a number".to_string())
                })?;
                i += 1;
            }
            "--init-model" => {
                cli.init_model = Some(take(&args, i, "--init-model")?);
                i += 1;
            }
            "--drop-heads" => {
                let v = take(&args, i, "--drop-heads")?;
                cli.drop_heads = v
                    .split(',')
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
                    .collect();
                if cli.drop_heads.is_empty() {
                    return Err(Gfn2Error::InvalidInput(
                        "--drop-heads expects a comma-separated list of head names".to_string(),
                    ));
                }
                i += 1;
            }
            "--select-by" => {
                let v = take(&args, i, "--select-by")?;
                if v != "train" && v != "holdout" {
                    return Err(Gfn2Error::InvalidInput(
                        "--select-by expects 'train' or 'holdout'".to_string(),
                    ));
                }
                cli.select_by = v;
                i += 1;
            }
            "--batch-size" => {
                cli.batch_size = take(&args, i, "--batch-size")?.parse().map_err(|_| {
                    Gfn2Error::InvalidInput("--batch-size expects an integer".to_string())
                })?;
                if cli.batch_size == 0 {
                    return Err(Gfn2Error::InvalidInput(
                        "--batch-size must be at least 1".to_string(),
                    ));
                }
                i += 1;
            }
            "--freq-per-epoch" => {
                cli.freq_per_epoch = take(&args, i, "--freq-per-epoch")?.parse().map_err(
                    |_| Gfn2Error::InvalidInput("--freq-per-epoch expects an integer".to_string()),
                )?;
                i += 1;
            }
            "--excitation-per-epoch" => {
                cli.excitation_per_epoch =
                    take(&args, i, "--excitation-per-epoch")?.parse().map_err(|_| {
                        Gfn2Error::InvalidInput(
                            "--excitation-per-epoch expects an integer".to_string(),
                        )
                    })?;
                i += 1;
            }
            "--semi-numerical-freq-hessian" => {
                cli.analytic_freq_hessian = false;
            }
            "--energy-normalization" => {
                cli.energy_normalization =
                    match take(&args, i, "--energy-normalization")?.as_str() {
                        "none" => EnergyNormalization::None,
                        "wtmad2" => EnergyNormalization::Wtmad2,
                        other => {
                            return Err(Gfn2Error::InvalidInput(format!(
                                "--energy-normalization expects 'none' or 'wtmad2', got {other:?}"
                            )))
                        }
                    };
                i += 1;
            }
            "--huber-delta" => {
                cli.huber_delta = take(&args, i, "--huber-delta")?.parse().map_err(|_| {
                    Gfn2Error::InvalidInput("--huber-delta expects a number".to_string())
                })?;
                i += 1;
            }
            "--max-sample-loss" => {
                cli.max_sample_loss = take(&args, i, "--max-sample-loss")?.parse().map_err(|_| {
                    Gfn2Error::InvalidInput("--max-sample-loss expects a number".to_string())
                })?;
                i += 1;
            }
            "--max-items" => {
                let n: usize = take(&args, i, "--max-items")?.parse().map_err(|_| {
                    Gfn2Error::InvalidInput("--max-items expects an integer".to_string())
                })?;
                if n == 0 {
                    return Err(Gfn2Error::InvalidInput(
                        "--max-items must be at least 1".to_string(),
                    ));
                }
                cli.max_items = Some(n);
                i += 1;
            }
            "--holdout" => {
                cli.holdout = take(&args, i, "--holdout")?.parse().map_err(|_| {
                    Gfn2Error::InvalidInput("--holdout expects a number".to_string())
                })?;
                i += 1;
            }
            "--checkpoint-every" => {
                cli.checkpoint_every =
                    take(&args, i, "--checkpoint-every")?.parse().map_err(|_| {
                        Gfn2Error::InvalidInput("--checkpoint-every expects an integer".to_string())
                    })?;
                i += 1;
            }
            "--holdout-every" => {
                cli.holdout_every = take(&args, i, "--holdout-every")?.parse().map_err(|_| {
                    Gfn2Error::InvalidInput("--holdout-every expects an integer".to_string())
                })?;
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
    // Training data is supplied by the caller. There is deliberately no
    // default source: a default would name a path most callers do not have,
    // and a run that silently picks up whatever happens to sit at a fixed
    // relative path is not reproducible.
    if cli.dataset.is_empty() {
        return Err(Gfn2Error::InvalidInput(
            "--dataset is required. Pass a .gfn2ds FILE or a DIRECTORY of them; repeat the flag \
             to combine several sources. There is no default. The format and a worked training \
             procedure are in docs/nn-xtb.md of the source repository."
                .to_string(),
        ));
    }
    Ok(Some(cli))
}

fn print_usage() {
    println!(
        "nn_train (EXPERIMENTAL) - train the NN-xTB parameter-shift network\n\
         \n\
         Usage: nn_train [options]\n\
         --dataset SRC         REQUIRED. Dataset source: a .gfn2ds FILE or a DIRECTORY\n\
         \x20                     of them (a directory takes every *.gfn2ds directly\n\
         \x20                     inside it, no recursion). REPEATABLE: pass --dataset as\n\
         \x20                     often as needed to mix files and directories; they all\n\
         \x20                     load into ONE dataset sharing one structure-name\n\
         \x20                     namespace, so a $reaction may name species defined in\n\
         \x20                     another source and a name defined twice is an error.\n\
         \x20                     There is no default: you supply the training data. The\n\
         \x20                     format is documented in docs/nn-xtb.md of the\n\
         \x20                     source repository\n\
         --bound NAME          bounded map closing every head: clamp (default, the\n\
         \x20                     NN-xTB paper's clamp(1e-4 x, +-1/2) with a\n\
         \x20                     straight-through backward) | tanh (the analytic\n\
         \x20                     (1/2)tanh(2e-4 x); agrees with clamp to third order\n\
         \x20                     in small x, but is C-infinity, so forces, Hessians\n\
         \x20                     and third derivatives stay exact at the bound\n\
         \x20                     instead of meeting a kink). Recorded in the model\n\
         \x20                     header: weights do NOT transfer between the two\n\
         --out FILE            output .gfn2nn model (default nnxtb_model.gfn2nn)\n\
         --licenses            print every licence and attribution notice compiled\n\
                               into this binary, then exit\n\
         --log FILE            append per-epoch metrics to FILE\n\
         --preset NAME         encoder preset: unified | small (default) | tiny\n\
         --epochs N            training epochs (default 500)\n\
         --lr X                initial learning rate (default 1e-4, the official NN-xTB value)\n\
         --optimizer NAME      adamw (default) | muon\n\
         --seed N              RNG seed (default 20260821)\n\
         --w-energy X          reaction-energy loss weight (default 1)\n\
         --w-force X           force loss weight (default 1); covers both\n\
                               'zero_force= true' equilibria and records with\n\
                               explicit 'forces_eh_bohr=' reference forces\n\
         --w-freq X            frequency (Hessian) loss weight (default 0; needs\n\
                               'frequencies_cm=' dataset records)\n\
         --w-excitation X      TD-GFN2/TDA excitation-energy loss weight\n\
                               (default 0; needs 'excitations_ev=' dataset\n\
                               records, whose eV values are converted to\n\
                               hartree on load). Root k of the TDA spectrum is\n\
                               fitted to reference k, counted from the lowest\n\
         --init-model FILE     initialize weights from an existing .gfn2nn (matched\n\
                               by tensor name+shape; new heads keep fresh init)\n\
         --drop-heads A,B      remove these heads from the learned schema by full\n\
                               name (e.g. global.gam3p). A head that keeps\n\
                               saturating its clamp fails every item it touches;\n\
                               dropping it trains the rest at full step size.\n\
                               An unknown name is an error, not a no-op.\n\
         --select-by MODE      checkpoint selection: train (default) | holdout\n\
                               (best held-out energy MAE)\n\
         --holdout X           held-out fraction (default 0.2)\n\
         --checkpoint-every N  save the best model every N epochs (default 25)\n\
         --holdout-every N     evaluate held-out metrics every N epochs (default 50)\n\
         --batch-size N        items per optimizer step, evaluated CONCURRENTLY\n\
                               (default 1 = the official per-item stepping,\n\
                               reproduced bit-for-bit; the step uses the MEAN\n\
                               of the item gradients, results are reduced in\n\
                               item order, so any N is deterministic - the\n\
                               throughput mode for large datasets)\n\
         --freq-per-epoch N    frequency items visited per epoch (default 0 =\n\
                               all; deterministic rotation - a frequency item\n\
                               costs a semi-numerical Hessian, so cap this\n\
                               when hundreds of frequency structures are\n\
                               loaded; the same cap bounds the prenormalize\n\
                               and holdout frequency passes)\n\
         --excitation-per-epoch N\n\
         \x20                     excitation items visited per epoch (default\n\
                               0 = all; same deterministic rotation as\n\
                               --freq-per-epoch, and the same cap bounds the\n\
                               prenormalize and holdout excitation passes).\n\
                               Cap this HARDER than the frequency one: the\n\
                               TDA eigenvalue is stationary in its amplitudes\n\
                               but NOT in the orbitals, so d omega/d(head)\n\
                               has no frozen-orbital shortcut and every one of\n\
                               its finite-difference probes re-converges the\n\
                               SCC - two full SCC solves per head-output\n\
                               element, per fitted state, per item\n\
         --semi-numerical-freq-hessian\n\
         \x20                     build the frequency loss's Hessian by\n\
                               differencing the exact analytic NN force at 6N\n\
                               displaced geometries instead of using the\n\
                               fully-analytic assembly (the default). Both\n\
                               compute the same object; the analytic route is\n\
                               the faster one and falls back to this one\n\
                               automatically for a schema it does not cover\n\
         --energy-normalization none|wtmad2\n\
                      how the reaction-energy RESIDUAL is scaled before it\n\
                      enters the loss. Default none: the raw kcal/mol\n\
                      residual, which is what every run up to v0.6.0 used.\n\
                      wtmad2 divides by the mean |E_ref| of the reaction's\n\
                      subset (its name prefix) and multiplies by the mean over\n\
                      all reactions, the GMTKN55 WTMAD-2 weighting -- also the\n\
                      metric the NN-xTB paper reports GMTKN55 in. Without it\n\
                      the 52 subsets enter a SQUARED kcal/mol loss with mean\n\
                      reference energies spanning 0.58 to 568.7 kcal/mol, so\n\
                      the atomization sets take the whole gradient budget and\n\
                      a sub-kcal error on a weakly bound complex is invisible.\n\
                      Reported holdout MAE stays in kcal/mol either way\n\
--huber-delta X       Huber transition point in sqrt(normalized-loss)\n\
                               units (default 10): each loss term is exactly\n\
                               MSE below X^2 and LINEAR above it, which bounds\n\
                               one sample's gradient influence without a cliff\n\
                               and without discarding data. This is the outlier\n\
                               defense; gradient-norm clipping does not cover\n\
                               it (clipping rescales the step but leaves the\n\
                               DIRECTION dominated by the outlier). 0 = pure\n\
                               MSE\n\
         --max-sample-loss X   drop an item from the CURRENT epoch when its own\n\
                               loss exceeds X, retrying it next epoch exactly\n\
                               like an SCC-ladder failure. DISABLED by default\n\
                               (0) and superseded by --huber-delta: a hard cap\n\
                               has a cliff and is scale-dependent - measured, a\n\
                               cap of 100 quarantined a legitimate item at\n\
                               1.86e2 during an aggressive run. Kept as a loud\n\
                               diagnostic; a non-finite item loss is ALWAYS\n\
                               dropped regardless\n\
         --max-items N         cap the total TRAIN items: deterministic\n\
                               stratified subsample keeping the ~3:3:1\n\
                               energy:force:freq item ratio and preferring\n\
                               items that extend element coverage (holdout\n\
                               pools stay untouched)"
    );
}

/// The excitation half of a holdout report line — EMPTY unless the term is
/// active, so the historical line is unchanged for every run that does not ask
/// for it. The trainer skips the whole held-out excitation pass under the same
/// condition, so there would be nothing to report anyway.
fn excitation_holdout_segment(cli: &Cli, h: &crate::nn::train::HoldoutMetrics) -> String {
    if cli.w_excitation <= 0.0 {
        return String::new();
    }
    format!(
        "  |  excitation structures {}  RMS {:.3} eV",
        h.n_excitation_structures, h.excitation_rms_ev
    )
}

fn build_header(
    cli: &Cli,
    config: MaceConfig,
    encoder: &MaceEncoder,
    heads: &HeadStack,
    scales: &std::collections::HashMap<String, f64>,
    train_elements: Vec<u8>,
) -> ModelHeader {
    ModelHeader {
        train_elements,
        shift_bound: heads.bound,
        arch: "mace".to_string(),
        config,
        descriptor_dim: encoder.descriptor_dim(),
        head_hidden: heads.hidden,
        heads: heads
            .specs
            .iter()
            .map(|s| (s.clone(), scales.get(&s.name).copied().unwrap_or(1.0)))
            .collect(),
        seed: cli.seed,
        optimizer: match cli.optimizer {
            OptimizerKind::AdamW => "adamw".to_string(),
            OptimizerKind::Muon => "muon".to_string(),
        },
        provenance: format!(
            "gfn2-rs nn_train preset={} dataset={} epochs={} lr={} seed={}{}",
            cli.preset,
            // Comma-joined so every source survives in the single `dataset=`
            // field of this free-text `key=value` provenance line.
            cli.dataset.join(","),
            cli.epochs,
            cli.lr,
            cli.seed,
            // The `head =` lines below are the authoritative schema record;
            // this repeats the removal so the provenance line alone says the
            // run was not the default schema.
            if cli.drop_heads.is_empty() {
                String::new()
            } else {
                format!(" drop_heads={}", cli.drop_heads.join(","))
            }
        ),
        unknown_keys: Vec::new(),
    }
}

fn run(args: &[String]) -> Result<()> {
    // `parse_cli` returns `None` after printing the usage text (the old
    // `std::process::exit(0)` help path); that is a successful exit here.
    let cli = match parse_cli(args)? {
        Some(cli) => cli,
        None => return Ok(()),
    };
    // With GFN2_PROFILE=1 the accumulated per-scope breakdown prints at exit,
    // exactly as the check binaries do — the trainer is the process whose cost
    // profile matters most, so it must be measurable the same way.
    let _profile_report = crate::profile::report_on_drop();
    eprintln!(
        "nn_train: EXPERIMENTAL NN-xTB training (see docs/nn-xtb.md in the \
         source repository; docs/ is not in the wheel)"
    );
    let base = Gfn2Parameters::load(None)?;
    let template = Gfn2PbcModel::new(base.clone());
    let config = preset_config(&cli.preset)?;
    let encoder = MaceEncoder::new(config)?;
    let schema = schema_less_dropped_heads(&cli.drop_heads)?;
    let heads = HeadStack::new(encoder.descriptor_dim(), 128, schema.head_specs())?
        .with_bound(ShiftBound::parse(&cli.bound)?);
    let scales = schema.denorm_scales(&base)?;
    let mut rng = Pcg32::new(cli.seed, 1);
    let mut weights = encoder.init_params(&mut rng)?;
    heads.init_params(&mut weights, &mut rng)?;
    eprintln!(
        "nn_train: preset {} ({} tensors, {} scalars)",
        cli.preset,
        weights.len(),
        weights.n_scalars()
    );
    if let Some(init_path) = &cli.init_model {
        let (init_header, init_weights) =
            crate::nn::model_io::read_model(std::path::Path::new(init_path))?;
        if init_header.config != encoder.config {
            return Err(Gfn2Error::InvalidInput(format!(
                "--init-model {init_path:?}: encoder config mismatch with --preset {} \
                 (checkpoint {:?} vs preset {:?})",
                cli.preset, init_header.config, encoder.config
            )));
        }
        let mut loaded = 0usize;
        let mut fresh = 0usize;
        let mut skipped_shape = 0usize;
        for (name, tensor) in weights.iter_mut() {
            match init_weights.get(name) {
                Ok(src) if src.rows() == tensor.rows() && src.cols() == tensor.cols() => {
                    tensor
                        .as_mut_slice()
                        .copy_from_slice(src.as_slice());
                    loaded += 1;
                }
                Ok(_) => skipped_shape += 1,
                Err(_) => fresh += 1,
            }
        }
        if loaded == 0 {
            return Err(Gfn2Error::InvalidInput(format!(
                "--init-model {init_path:?}: no tensor matched by name+shape"
            )));
        }
        if skipped_shape > 0 {
            return Err(Gfn2Error::InvalidInput(format!(
                "--init-model {init_path:?}: {skipped_shape} tensors matched by name but \
                 not by shape (incompatible checkpoint)"
            )));
        }
        eprintln!(
            "nn_train: initialized {loaded} tensors from {init_path} \
             ({fresh} kept their fresh init)"
        );
    }
    let dataset = Dataset::load_paths(&cli.dataset)?;
    dataset.validate_balance()?;
    eprintln!(
        "nn_train: dataset {} structures / {} reactions from {} source(s): {}",
        dataset.structures.len(),
        dataset.reactions.len(),
        cli.dataset.len(),
        cli.dataset.join(", ")
    );
    let calc = NnCalculator {
        encoder,
        heads,
        schema,
        scales,
        weights,
        base,
        train_elements: None,
    };
    let mut options = ElectronicOptions::default();
    options.max_scf = 300;
    let train_config = TrainConfig {
        seed: cli.seed,
        epochs: cli.epochs,
        optimizer: cli.optimizer,
        lr: cli.lr,
        w_energy: cli.w_energy,
        w_force: cli.w_force,
        w_freq: cli.w_freq,
        w_excitation: cli.w_excitation,
        holdout_fraction: cli.holdout,
        batch_size: cli.batch_size,
        freq_per_epoch: cli.freq_per_epoch,
        excitation_per_epoch: cli.excitation_per_epoch,
        max_train_items: cli.max_items,
        max_sample_loss: cli.max_sample_loss,
        huber_delta: cli.huber_delta,
        energy_normalization: cli.energy_normalization,
        analytic_freq_hessian: cli.analytic_freq_hessian,
        ..TrainConfig::default()
    };
    let mut trainer = Trainer::new(calc, template, options, dataset, train_config)?;
    eprintln!(
        "nn_train: {} train reactions, {} train force structures, {} train frequency \
         structures",
        trainer.n_train_reactions(),
        trainer.n_train_force_structures(),
        trainer.n_train_freq_structures()
    );
    // A SEPARATE line rather than a fourth field on the one above: the term is
    // off by default, and a run that did not ask for it must produce the same
    // log it always did.
    if cli.w_excitation > 0.0 {
        eprintln!(
            "nn_train: {} train excitation structures",
            trainer.n_train_excitation_structures()
        );
    }
    trainer.prenormalize()?;
    let (mut adamw, mut muon) = trainer.make_optimizers();
    let mut log: Option<std::fs::File> = match &cli.log {
        Some(path) => Some(
            std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(path)
                .map_err(|e| Gfn2Error::InvalidInput(format!("cannot open log {path:?}: {e}")))?,
        ),
        None => None,
    };
    let select_by_holdout = cli.select_by == "holdout";
    if select_by_holdout && (cli.holdout <= 0.0 || cli.holdout_every == 0) {
        return Err(Gfn2Error::InvalidInput(
            "--select-by holdout needs --holdout > 0 and --holdout-every > 0".to_string(),
        ));
    }
    // Under holdout selection there is no "best" model until the first holdout
    // evaluation, so checkpoints before it carry the CURRENT weights rather
    // than a selected one. Say so, because the two intervals look independent
    // on the command line and a long run's first hours are the ones most worth
    // protecting.
    if select_by_holdout && cli.checkpoint_every < cli.holdout_every {
        eprintln!(
            "nn_train: --select-by holdout evaluates first at epoch {}; checkpoints \
             written before that carry the current weights, not a selected best",
            cli.holdout_every.saturating_sub(1)
        );
    }
    let mut best = f64::INFINITY;
    let mut best_epoch = 0usize;
    let mut best_weights: Option<crate::nn::paramset::ParamSet> = None;
    let out_path = PathBuf::from(&cli.out);
    for epoch in 0..cli.epochs {
        let m = trainer.epoch(epoch, &mut adamw, &mut muon)?;
        let line = format!(
            "epoch {:5}  loss {:.6e}  (E {:.3e}  F {:.3e}  Q {:.3e}{})  lr {:.3e}  sat {:.3}{}",
            m.epoch,
            m.loss_total,
            m.loss_energy,
            m.loss_force,
            m.loss_freq,
            // Appended only while the term is ACTIVE, so a run that does not
            // use it writes byte-for-byte the log line it always did.
            if cli.w_excitation > 0.0 {
                format!("  X {:.3e}", m.loss_excitation)
            } else {
                String::new()
            },
            m.lr,
            m.saturation_fraction,
            {
                // Anything that removed data from this epoch's gradient is
                // shown on the epoch line, never left to the stderr stream:
                // a run that is quietly training on less than it thinks is
                // the failure mode these counters exist to make visible.
                let mut notes = String::new();
                if m.skipped_items > 0 {
                    notes.push_str(&format!("  SKIPPED {}", m.skipped_items));
                }
                if m.outlier_items > 0 {
                    notes.push_str(&format!("  OUTLIER {}", m.outlier_items));
                }
                if m.quarantined_structures > 0 {
                    notes.push_str(&format!("  QUARANTINED {}", m.quarantined_structures));
                }
                let clamps = crate::nn::overlay::overlay_clamp_events();
                if clamps > 0 {
                    notes.push_str(&format!("  PCLAMP {clamps}"));
                }
                notes
            }
        );
        eprintln!("{line}");
        if let Some(f) = log.as_mut() {
            // Per-item notes BEFORE the epoch line they belong to, so the log
            // reads in the order the work happened. They are already on
            // stderr; the log is what survives an eleven-hour run once the
            // console scrollback has rolled, and "which structure ate ten of
            // this epoch's twenty-one minutes" is only answerable from a
            // record that persists.
            for note in &m.messages {
                let _ = writeln!(f, "epoch {:5}: {note}", m.epoch);
            }
            let _ = writeln!(f, "{line}");
        }
        // Training-loss selection: the BEST-loss weights are what gets
        // shipped, not the last epoch's.
        if !select_by_holdout && m.loss_total < best {
            best = m.loss_total;
            best_epoch = epoch;
            best_weights = Some(trainer.calc.weights.clone());
        }
        if (epoch + 1) % cli.checkpoint_every.max(1) == 0 {
            // Write the best weights when a selection criterion has produced
            // some, and the CURRENT weights otherwise.
            //
            // The fallback matters under `--select-by holdout`: `best_weights`
            // stays `None` until the first holdout evaluation, so with
            // `--checkpoint-every 10 --holdout-every 25` this block used to run
            // at epochs 9 and 19 and silently write nothing, leaving a long run
            // with no crash protection at all and no indication of it. A
            // checkpoint of the current weights is strictly better than no file
            // -- it costs one write and it is what a resume (`--init-model`)
            // needs. Selection is unaffected: the FINAL save below still ships
            // `best_weights` whenever they exist.
            let weights = best_weights.as_ref().unwrap_or(&trainer.calc.weights);
            let header = build_header(
                &cli,
                trainer.calc.encoder.config,
                &trainer.calc.encoder,
                &trainer.calc.heads,
                &trainer.calc.scales,
                trainer.train_elements(),
            );
            write_model(&out_path, &header, weights)?;
        }
        if cli.holdout > 0.0 && cli.holdout_every > 0 && (epoch + 1) % cli.holdout_every == 0 {
            let h = trainer.holdout_metrics()?;
            let hline = format!(
                "holdout @ {:5}: reactions {}  MAE {:.3} kcal/mol  RMS {:.3}  |  force structures {}  RMS {:.3e} Eh/bohr  |  freq structures {}  RMS {:.2} cm^-1{}",
                epoch, h.n_reactions, h.energy_mae_kcal, h.energy_rms_kcal, h.n_force_structures, h.force_rms, h.n_freq_structures, h.freq_rms_cm,
                excitation_holdout_segment(&cli, &h)
            );
            eprintln!("{hline}");
            if let Some(f) = log.as_mut() {
                let _ = writeln!(f, "{hline}");
            }
            // Holdout selection: energy MAE is the criterion (the benchmark
            // showed training-loss selection ships past the generalization
            // optimum).
            if select_by_holdout && h.energy_mae_kcal < best {
                best = h.energy_mae_kcal;
                best_epoch = epoch;
                best_weights = Some(trainer.calc.weights.clone());
            }
        }
        if trainer.stopped() {
            eprintln!("nn_train: learning rate below min_lr - stopping");
            break;
        }
    }
    // Final save (best-loss weights) + holdout report at those weights.
    let header = build_header(
        &cli,
        trainer.calc.encoder.config,
        &trainer.calc.encoder,
        &trainer.calc.heads,
                &trainer.calc.scales,
                trainer.train_elements(),
    );
    if let Some(w) = best_weights {
        eprintln!(
            "nn_train: shipping best weights by {} criterion (epoch {best_epoch}, \
             metric {best:.6e})",
            cli.select_by
        );
        trainer.calc.weights = w;
    }
    write_model(&out_path, &header, &trainer.calc.weights)?;
    if cli.holdout > 0.0 {
        let h = trainer.holdout_metrics()?;
        let hline = format!(
            "final holdout: reactions {}  MAE {:.3} kcal/mol  RMS {:.3}  |  force structures {}  RMS {:.3e} Eh/bohr  |  freq structures {}  RMS {:.2} cm^-1{}",
            h.n_reactions, h.energy_mae_kcal, h.energy_rms_kcal, h.n_force_structures, h.force_rms, h.n_freq_structures, h.freq_rms_cm,
            excitation_holdout_segment(&cli, &h)
        );
        eprintln!("{hline}");
        if let Some(f) = log.as_mut() {
            let _ = writeln!(f, "{hline}");
        }
    }
    eprintln!("nn_train: wrote {}", cli.out);
    Ok(())
}

/// Run the `nn_train` CLI on `args` (the argument list *without* argv[0]) and
/// return the process exit code: 0 on success (including `--help`), 2 on error.
pub fn cli_main(args: &[String]) -> i32 {
    if let Err(e) = run(args) {
        eprintln!("nn_train error: {e}");
        return 2;
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Parse a test argument list. `--dataset` is REQUIRED by the parser, so
    /// a list that does not itself exercise it is given a placeholder source:
    /// every test that uses this helper is about some other flag.
    fn parse(args: &[&str]) -> Cli {
        let mut owned: Vec<String> = Vec::new();
        if !args.contains(&"--dataset") {
            owned.push("--dataset".to_string());
            owned.push("test/set".to_string());
        }
        owned.extend(args.iter().map(|s| (*s).to_string()));
        parse_cli(&owned)
            .expect("argument list must parse")
            .expect("this argument list is not the help path")
    }

    /// There is NO default source. A run with no `--dataset` is an error, not
    /// a run against whatever happens to sit at a fixed relative path.
    #[test]
    fn dataset_is_required_and_has_no_default() {
        let owned: Vec<String> = ["--epochs".to_string(), "1".to_string()].to_vec();
        let msg = match parse_cli(&owned) {
            Err(err) => err.to_string(),
            Ok(_) => panic!("a run with no --dataset must not parse"),
        };
        assert!(msg.contains("--dataset is required"), "{msg}");
        assert!(msg.contains("no default"), "{msg}");
    }

    /// `--dataset` is repeatable: every occurrence adds a source, order
    /// preserved. There is no default for the first one to replace.
    #[test]
    fn repeated_dataset_flags_accumulate_in_order() {
        assert_eq!(parse(&["--dataset", "my/set"]).dataset, vec!["my/set"]);
        let cli = parse(&[
            "--dataset",
            "my/set",
            "--dataset",
            "extra/forces.gfn2ds",
            "--dataset",
            "more",
        ]);
        assert_eq!(cli.dataset, vec!["my/set", "extra/forces.gfn2ds", "more"]);
        // A missing value is still an error, per occurrence.
        let owned: Vec<String> = ["--dataset".to_string()].to_vec();
        assert!(parse_cli(&owned).is_err());
    }

    /// `--drop-heads` splits on commas and tolerates whitespace, and an empty
    /// list is an error rather than a silently full schema.
    #[test]
    fn drop_heads_parses_a_comma_separated_list() {
        assert!(parse(&[]).drop_heads.is_empty());
        assert_eq!(
            parse(&["--drop-heads", "global.gam3p"]).drop_heads,
            vec!["global.gam3p"]
        );
        assert_eq!(
            parse(&["--drop-heads", " global.gam3p , atom.rcov "]).drop_heads,
            vec!["global.gam3p", "atom.rcov"]
        );
        for empty in [",", " , ", ""] {
            let owned: Vec<String> =
                vec!["--drop-heads".to_string(), empty.to_string()];
            assert!(
                parse_cli(&owned).is_err(),
                "--drop-heads {empty:?} must be an error, not an empty removal"
            );
        }
    }

    /// The removal has to MEAN something: a name that is not in the schema is
    /// an error, because `without_heads` would otherwise ignore it and train
    /// the full schema while the log claimed the head was dropped.
    #[test]
    fn drop_heads_rejects_a_name_that_is_not_in_the_schema() {
        let full = LearnSchema::default_v050().head_specs().len();

        let kept = schema_less_dropped_heads(&[]).expect("no removal must succeed");
        assert_eq!(kept.head_specs().len(), full);

        let cut = schema_less_dropped_heads(&["global.gam3p".to_string()])
            .expect("a real head name must be accepted");
        assert_eq!(
            cut.head_specs().len(),
            full - 1,
            "dropping one real head must remove exactly one head"
        );
        assert!(
            !cut.head_specs().iter().any(|s| s.name == "global.gam3p"),
            "the named head must be gone from the schema"
        );

        // Case matters, and so does a plain typo.
        for bad in ["global.gam3P", "gam3p", "global.nosuchhead"] {
            let err = schema_less_dropped_heads(&[bad.to_string()])
                .expect_err("an unknown head name must be rejected");
            let msg = err.to_string();
            assert!(
                msg.contains(bad),
                "the error must name the offending head, got {msg:?}"
            );
        }

        // One bad name in an otherwise valid list still fails the whole run.
        assert!(
            schema_less_dropped_heads(&[
                "global.gam3p".to_string(),
                "global.nosuchhead".to_string(),
            ])
            .is_err(),
            "a partially valid list must not silently drop only the valid names"
        );
    }
}
