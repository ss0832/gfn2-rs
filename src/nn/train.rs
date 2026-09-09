// SPDX-License-Identifier: GPL-3.0-or-later
//! **EXPERIMENTAL** NN-xTB training: composite loss (relative/reaction
//! energies + zero-force equilibrium targets), full-batch epochs, AdamW or
//! Muon, per-term pre-normalization, reduce-on-plateau, deterministic
//! fixed-seed execution.
//!
//! Loss (paper Eq. 26, all three terms):
//!
//! `L = c_E/N_R sum_R w_R (dE_R - dE_R^ref)^2
//!    + c_F/N_F sum_s w_s |F_s|^2 / 3N_s
//!    + c_Q/N_Q sum_s w_s mean_i (omega_i - omega_i^ref)^2`
//!
//! with `c_E`, `c_F`, `c_Q` fixed by a pre-normalization pass that brings
//! each enabled term to ~10 at the initial parameters. Gradients:
//! * energy term: per-structure adjoint seeds `dL/dE_s * g_s` on the head
//!   outputs (`g_s` from the frozen-orbital functional), one tape reverse
//!   pass per structure;
//! * force term: the adjoint `grad_theta <w, G - G_ref>` with
//!   `w = 2 c_F w_s (G - G_ref) / (3 N_s N_F)`, computed either by the O(1)
//!   double FD `[dE/dtheta(R + tau w) - dE/dtheta(R - tau w)] / 2 tau`
//!   (`tau = tau0 / max(|w|, eps)`, each side one full NN evaluation +
//!   reverse pass at the displaced geometry) or by the EXACT contraction of
//!   [`crate::nn::force_adjoint`], selected per run by the self-verifying
//!   switch in the `Item::Force` arm (agree AND faster, else FD). `G_ref` is
//!   `-F_ref` from a record's `forces_eh_bohr=` (non-equilibrium reference
//!   forces), or zero for a `zero_force=` equilibrium record — the reference
//!   enters only through the direction `w`, so the adjoint is unchanged in
//!   form;
//! * frequency term (`w_freq > 0`, structures carrying `frequencies_cm=`):
//!   modes from the semi-numerical NN Hessian (central FD of the EXACT
//!   analytic NN gradient, mass-weighted + Eckart-projected via
//!   [`crate::nn::freq_modes`]), then the Hellmann-Feynman mode-projected
//!   parameter derivative
//!   `d lambda_i/d theta = ||v_i||^2 [dE/dtheta(R+tau d_i) - 2 dE/dtheta(R)
//!    + dE/dtheta(R-tau d_i)] / tau^2` (eigenvectors fixed; each side one
//!   full NN evaluation + reverse pass), chained through
//!   `d omega/d lambda = C_cm / (2 sqrt(|lambda|))`;
//! * excitation term (`w_excitation > 0`, structures carrying
//!   `excitations_ev=`): the TD-GFN2/TDA roots of the OVERLAID model
//!   (`crate::solve_tda_from_electronic_with_amplitudes`) against the record's
//!   vertical references, with the parameter derivative
//!   `d omega_k/d(head output)` from the FROZEN-AMPLITUDE probes of
//!   [`crate::nn::tda_gradient`] — the TDA eigenvalue is a Rayleigh quotient in
//!   its amplitudes but is NOT stationary in the orbitals, so every probe
//!   re-converges the SCC. That makes an excitation item the most expensive
//!   item kind in this file (two SCC solves per head-output element per fitted
//!   state), which is why it carries its own per-epoch cap exactly as the
//!   frequency term does.
//!
//! Determinism: gradient accumulation runs in a fixed order (item order,
//! `ParamSet` tensor order), so training is bit-reproducible for a fixed
//! seed. With `batch_size > 1` the items of a batch are evaluated
//! CONCURRENTLY against the frozen weights of that step, but their results
//! are reduced in item order regardless of thread completion order, so the
//! run stays deterministic; `batch_size = 1` (the default, the official
//! NN-xTB batch size) reproduces the historical per-item stepping exactly.

use crate::electronic::ElectronicOptions;
use crate::error::{Gfn2Error, Result};
use crate::linalg::Matrix;
use crate::math::Vec3;
use crate::model::Gfn2PbcModel;
use crate::native_gradient::NativeAnalyticGradientOptions;
use crate::nn::calculator::{NnCalculator, NnEvaluation};
use crate::nn::dataset::{Dataset, DatasetReaction, DatasetStructure};
use crate::nn::optim::{AdamW, AdamWConfig, Muon, MuonConfig};
use crate::nn::rng::RngStreams;
use crate::nn::tape::NodeId;
use crate::system::{Atom, PeriodicSystem};
use std::collections::{BTreeSet, HashMap};
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::sync::Mutex;

pub const HARTREE_TO_KCAL: f64 = 627.509_474_063_1;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OptimizerKind {
    AdamW,
    Muon,
}

/// How the reaction-energy residual is scaled before it enters the loss.
///
/// The energy loss is a SQUARED residual in kcal/mol, and the reference
/// energies in this dataset span three orders of magnitude — the 52 subsets
/// range from a mean `|E_ref|` of 0.580 kcal/mol (rare-gas dimers) to 568.7
/// (W4-17 total atomization energies). Unweighted, the optimizer therefore
/// spends its budget almost entirely on the atomization sets and cannot see a
/// sub-kcal error on a weakly bound complex at all. That is visible in the
/// trained model: measured against plain GFN2 it wins on every subset whose
/// own error is large (W4-17 190.3 -> 43.6, W4-11 120.7 -> 37.6) and loses on
/// every subset whose error is small (RG18 0.112 -> 0.398, ACONF 0.194 ->
/// 1.677, S66x8 0.591 -> 1.174), with the crossover at a plain-GFN2 MAE
/// around 2-3 kcal/mol.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EnergyNormalization {
    /// Raw kcal/mol residual.
    None,
    /// Scale each residual by `mean|E_ref| over all reactions / mean|E_ref|
    /// over its subset`, the GMTKN55 WTMAD-2 weighting
    /// (Goerigk et al., Phys. Chem. Chem. Phys. 19, 32184 (2017)) — which is
    /// also the metric the NN-xTB paper reports its GMTKN55 result in.
    ///
    /// The scale multiplies the RESIDUAL rather than the loss on purpose: the
    /// Huber knee is then at the same *relative* error for every subset. A
    /// linear factor on the squared loss would instead move the knee per
    /// subset, which is the opposite of putting them on a common footing.
    Wtmad2,
}

#[derive(Clone, Debug)]
pub struct TrainConfig {
    pub seed: u64,
    pub epochs: usize,
    pub optimizer: OptimizerKind,
    pub lr: f64,
    pub weight_decay: f64,
    pub plateau_factor: f64,
    pub plateau_patience: usize,
    /// Floor under EVERY learning-rate reduction (plateau scheduler,
    /// saturation backoffs). The historical 1e-9 floor let repeated backoffs
    /// collapse a run to a rate where training could not move at all; the
    /// default is now 1e-5 so a long run keeps making progress.
    pub min_lr: f64,
    /// Number of items whose gradients are AVERAGED into one optimizer step,
    /// with the items of a batch evaluated concurrently. `1` (the default,
    /// the official NN-xTB batch size) reproduces the historical per-item
    /// stepping bit-for-bit. Larger batches are the throughput mode for
    /// large datasets (the 1e5-item target): wall-clock per epoch drops by
    /// roughly the available parallelism while the run stays deterministic,
    /// because item results are reduced in item order regardless of thread
    /// completion order.
    pub batch_size: usize,
    pub w_energy: f64,
    /// Weight of the force loss term. `0.0` disables it. It covers BOTH
    /// kinds of force target: `zero_force= true` equilibrium records, whose
    /// target is the zero gradient, and records carrying explicit
    /// `forces_eh_bohr=` reference forces. There is no separate weight for
    /// the two.
    pub w_force: f64,
    /// Weight of the frequency (Hessian) loss term. `0.0` disables it;
    /// enabling it requires at least one structure carrying
    /// `frequencies_cm=` references.
    pub w_freq: f64,
    /// Weight of the TD-GFN2/TDA excitation-energy loss term. `0.0` disables
    /// it; enabling it requires at least one structure carrying
    /// `excitations_ev=` references.
    pub w_excitation: f64,
    /// Base displacement of the force-loss double-FD (bohr, before the
    /// 1/|w| scaling).
    pub force_tau: f64,
    /// Displacement of the frequency-loss three-point mode-projected second
    /// difference (bohr, along the unit mode direction).
    pub freq_tau: f64,
    /// Step of the semi-numerical NN Hessian (central FD of the exact
    /// analytic NN gradient) used by the frequency loss (bohr).
    pub freq_hessian_step: f64,
    pub holdout_fraction: f64,
    /// FD step of the frozen-orbital head-gradient chain (bounded units).
    pub head_grad_step: f64,
    /// Global gradient-norm clip (0 disables). The official NN-xTB training
    /// configuration clips at 0.5.
    pub gradient_clip_norm: f64,
    /// Head-saturation guard: when the epoch's max |output|/bound exceeds
    /// this, the learning rate is multiplied by `saturation_backoff` (and an
    /// item that hard-errors on saturation is skipped with the same backoff
    /// instead of killing the run). The clamp bound itself sits at 1.0; an
    /// early run at 10x the official learning rate died exactly this way.
    pub saturation_guard: f64,
    pub saturation_backoff: f64,
    /// Minimum number of epochs between two saturation backoffs.
    ///
    /// Head saturation is a property of the CONVERGED weights, not of the step
    /// size, so a guard that fires every epoch it is exceeded drives the
    /// learning rate to zero without ever reducing saturation. Measured on a
    /// real run: saturation pinned at 0.912 while the learning rate fell from
    /// 1e-4 to 6e-9 over ~25 consecutive backoffs and the loss stopped moving.
    /// With the cooldown the guard fires only when saturation is actually
    /// getting WORSE, which is the only situation a smaller step can help.
    pub saturation_backoff_cooldown: usize,
    /// Muon hybrid: learning-rate scale of the AdamW fallback for non-2D
    /// parameters, relative to the main learning rate.
    pub muon_fallback_scale: f64,
    /// Frequency items visited per epoch (0 = all). A frequency item costs a
    /// semi-numerical NN Hessian (6N gradient evaluations) plus the
    /// mode-projected adjoint, so with hundreds of frequency structures one
    /// epoch would be dominated by them; this caps the per-epoch count with a
    /// DETERMINISTIC rotation (epoch k takes the k-th window of the shuffled
    /// list), so successive epochs sweep the whole set.
    pub freq_per_epoch: usize,
    /// Excitation items visited per epoch (0 = all), with the same
    /// DETERMINISTIC rotation as [`Self::freq_per_epoch`] (epoch `k` takes the
    /// `k`-th window of the shuffled list, so successive epochs sweep the whole
    /// set).
    ///
    /// The cap exists for the same reason and more so: one excitation item
    /// pays `2 * (number of head-output elements)` full SCC re-convergences per
    /// fitted state, because `d omega/dp` is not available from the
    /// frozen-orbital functional — the TDA eigenvalue is stationary in its
    /// amplitudes, not in the orbitals, so the orbital relaxation the probes
    /// re-converge IS part of the derivative. That is at or above the cost of
    /// a frequency item's semi-numerical Hessian, per state.
    pub excitation_per_epoch: usize,
    /// `Some(n)`: deterministically subsample the TRAIN pools to at most `n`
    /// items total, keeping the energy:force:freq item ratio at ~3:3:1 (the
    /// excitation pool joins at the frequency pool's share when it is
    /// non-empty) and preferring items that extend each pool's element
    /// coverage. Holdout pools are untouched. `None`: train on everything.
    pub max_train_items: Option<usize>,
    /// Per-item loss above which an item is dropped from the CURRENT epoch's
    /// gradient (and from its loss average), then retried next epoch — the
    /// same per-epoch quarantine the SCC-non-convergence path uses.
    ///
    /// A non-finite item loss is ALWAYS dropped regardless of this value.
    ///
    /// Rationale, and its limits: the losses are pre-normalized so a healthy
    /// item sits around 10, and a single pathological structure can carry a
    /// loss many orders larger. Gradient-norm clipping does NOT rescue that
    /// case — it rescales the step but leaves the DIRECTION dominated by the
    /// outlier. Dropping the item is `loss truncation`, a recognized robust
    /// -statistics tool, but it is a symptom treatment: an item whose loss is
    /// astronomically large usually signals a broken reference or a garbage
    /// SCC fixed point, so every exclusion is logged by name. Set `<= 0` (or
    /// non-finite) to disable the threshold and keep only the non-finite
    /// guard.
    ///
    /// **Superseded by [`Self::huber_delta`] and DISABLED by default.** A hard
    /// cap has a cliff and is scale-dependent: measured on an aggressive
    /// overfitting run it quarantined a legitimate item at normalized loss
    /// 1.86e2, which is a hard sample, not a broken one. Left available as a
    /// loud diagnostic for genuinely pathological data.
    pub max_sample_loss: f64,
    /// Huber transition point, in units of `sqrt(normalized loss)` — the loss
    /// stays exactly MSE while a term's normalized value is below
    /// `huber_delta^2` and becomes linear above it.
    ///
    /// This is the outlier defense: it bounds each sample's gradient
    /// influence without a cliff and without discarding data, where the
    /// existing global gradient-norm clip does NOT help (clipping rescales
    /// the step but leaves its DIRECTION dominated by the outlier). Set to 0
    /// or non-finite for pure MSE.
    ///
    /// The default 10 keeps the quadratic region up to a normalized loss of
    /// 100, i.e. ~10x a healthy term (pre-normalization targets 10).
    pub huber_delta: f64,
    /// Use the FULLY-ANALYTIC NN Hessian for the frequency loss instead of
    /// differencing the exact analytic force at `6N` displaced geometries.
    ///
    /// The frequency item is the trainer's dominant cost, and the two routes
    /// compute the same object: the semi-numerical one is a central
    /// difference of a gradient that is itself exact, the analytic one is the
    /// closed-form Eq. 25 assembly. Falls back to the semi-numerical route
    /// (with one warning per run) when the schema contains a head the
    /// analytic assembly does not cover, so a partially covered schema stays
    /// trainable.
    pub analytic_freq_hessian: bool,
    /// Allow the EXACT analytic force-loss adjoint
    /// ([`crate::nn::force_adjoint`]) in place of the double finite
    /// difference. It is not a bare enable: the first force item of a run
    /// computes BOTH routes, verifies they agree, TIMES them, and uses the
    /// analytic one only if it agreed AND was faster. Measured today it is
    /// 3.6x-13x slower (that module's cost notes), so the switch normally
    /// settles on the finite difference; it flips on its own the moment the
    /// analytic route's `shell.exp` cross and `3N` geometric CPHF are brought
    /// down, with no config change.
    pub analytic_force_adjoint: bool,
    /// Scaling applied to the reaction-energy residual — see
    /// [`EnergyNormalization`]. Defaults to `None`, which is what every run up
    /// to v0.6.0 used; changing it changes what the loss MEANS, so it is opt
    /// in and recorded in the model's optimizer string.
    pub energy_normalization: EnergyNormalization,
}

impl Default for TrainConfig {
    fn default() -> Self {
        Self {
            seed: 20260821,
            epochs: 500,
            optimizer: OptimizerKind::AdamW,
            // Official NN-xTB training configuration (CodeOcean capsule
            // train_unified.yaml): starting_lr 1e-4, weight_decay 1e-8,
            // ReduceLROnPlateau factor 0.5 / patience 25, batch size 1,
            // gradient clip 0.5.
            lr: 1.0e-4,
            weight_decay: 1.0e-8,
            plateau_factor: 0.5,
            plateau_patience: 25,
            min_lr: 1.0e-5,
            batch_size: 1,
            w_energy: 1.0,
            w_force: 1.0,
            w_freq: 0.0,
            w_excitation: 0.0,
            force_tau: 5.0e-3,
            freq_tau: 1.0e-2,
            freq_hessian_step: 1.0e-3,
            holdout_fraction: 0.2,
            head_grad_step: 1.0e-4,
            gradient_clip_norm: 0.5,
            saturation_guard: 0.9,
            saturation_backoff: 0.5,
            saturation_backoff_cooldown: 5,
            muon_fallback_scale: 1.0,
            freq_per_epoch: 0,
            excitation_per_epoch: 0,
            max_train_items: None,
            max_sample_loss: 0.0,
            huber_delta: 10.0,
            analytic_freq_hessian: true,
            analytic_force_adjoint: true,
            energy_normalization: EnergyNormalization::None,
        }
    }
}

/// Subset label of a reaction, for [`EnergyNormalization::Wtmad2`].
///
/// The dataset has no subset field, and does not need one: every reaction in
/// it is named `<subset>_<rest>` (`rg18_...`, `s66x8_...`, `w411_...`), which
/// is how the benchmark suites themselves name their entries. Taking the
/// segment before the first `_` reproduces all 52 subsets exactly; a name with
/// no `_` is its own subset rather than an error, so a hand-written record
/// cannot silently join someone else's group.
fn reaction_subset(name: &str) -> &str {
    match name.find('_') {
        Some(i) => &name[..i],
        None => name,
    }
}

/// WTMAD-2 residual scales, one per reaction of `reactions`.
///
/// `scale_i = mean|E_ref| over ALL reactions / mean|E_ref| over subset(i)`.
/// A subset whose mean is zero (every reference energy exactly zero) gets 1.0:
/// its residuals are already on an absolute footing and there is nothing to
/// normalize against.
fn wtmad2_scales(reactions: &[DatasetReaction]) -> Vec<f64> {
    if reactions.is_empty() {
        return Vec::new();
    }
    let mut sums: HashMap<&str, (f64, usize)> = HashMap::new();
    let mut total = 0.0_f64;
    for r in reactions {
        let e = r.energy_kcal.abs();
        total += e;
        let slot = sums.entry(reaction_subset(&r.name)).or_insert((0.0, 0));
        slot.0 += e;
        slot.1 += 1;
    }
    let global = total / reactions.len() as f64;
    reactions
        .iter()
        .map(|r| {
            let (sum, n) = sums[reaction_subset(&r.name)];
            let mean = sum / n as f64;
            if mean > 0.0 && global > 0.0 {
                global / mean
            } else {
                1.0
            }
        })
        .collect()
}

/// Per-run decision on the frequency Hessian route, set by the one-time
/// verification in `freq_item`: unknown -> {analytic, semi-numerical}.
static FREQ_ANALYTIC_STATE: AtomicU8 = AtomicU8::new(FREQ_ANALYTIC_UNKNOWN);
const FREQ_ANALYTIC_UNKNOWN: u8 = 0;
const FREQ_ANALYTIC_OK: u8 = 1;
const FREQ_ANALYTIC_FALLBACK: u8 = 2;
/// One-shot announcement that SOME frequency structures fall back per item
/// (as opposed to the whole run falling back).
static FREQ_ITEM_FALLBACK_WARNED: AtomicBool = AtomicBool::new(false);
/// Structures already named as out of the analytic frequency Hessian's
/// domain. See [`ItemScope::note_fallback`] for why the set is needed.
static FREQ_FALLBACK_REPORTED: Mutex<BTreeSet<usize>> = Mutex::new(BTreeSet::new());

/// Per-run decision on the force-loss adjoint route, set by the one-time
/// verification in the `Item::Force` arm: unknown -> {analytic, double FD}.
static FORCE_ANALYTIC_STATE: AtomicU8 = AtomicU8::new(FORCE_ANALYTIC_UNKNOWN);
const FORCE_ANALYTIC_UNKNOWN: u8 = 0;
const FORCE_ANALYTIC_OK: u8 = 1;
const FORCE_ANALYTIC_FALLBACK: u8 = 2;
/// One-shot announcement that SOME force structures fall back per item (as
/// opposed to the whole run falling back).
static FORCE_ITEM_FALLBACK_WARNED: AtomicBool = AtomicBool::new(false);
/// Structures already named as out of the analytic force adjoint's domain.
/// See [`ItemScope::note_fallback`] for why the set is needed.
static FORCE_FALLBACK_REPORTED: Mutex<BTreeSet<usize>> = Mutex::new(BTreeSet::new());

/// Largest absolute difference between two ParamSet-shaped gradient buffers,
/// and the scale to judge it against.
fn param_grad_max_difference(a: &[Option<Matrix>], b: &[Option<Matrix>]) -> (f64, f64) {
    let (mut diff, mut scale) = (0.0_f64, 0.0_f64);
    for (x, y) in a.iter().zip(b.iter()) {
        match (x, y) {
            (Some(x), Some(y)) => {
                for (u, v) in x.as_slice().iter().zip(y.as_slice()) {
                    diff = diff.max((u - v).abs());
                    scale = scale.max(u.abs().max(v.abs()));
                }
            }
            (Some(m), None) | (None, Some(m)) => {
                for u in m.as_slice() {
                    diff = diff.max(u.abs());
                    scale = scale.max(u.abs());
                }
            }
            (None, None) => {}
        }
    }
    (diff, scale)
}

/// Merge a scratch gradient buffer into an item accumulator.
fn merge_param_grads(acc: &mut [Option<Matrix>], src: Vec<Option<Matrix>>) {
    for (dst, s) in acc.iter_mut().zip(src) {
        let Some(s) = s else { continue };
        match dst {
            Some(existing) => {
                for (e, v) in existing.as_mut_slice().iter_mut().zip(s.as_slice()) {
                    *e += *v;
                }
            }
            None => *dst = Some(s),
        }
    }
}

#[derive(Clone, Debug)]
pub struct EpochMetrics {
    pub epoch: usize,
    pub lr: f64,
    pub loss_total: f64,
    pub loss_energy: f64,
    pub loss_force: f64,
    pub loss_freq: f64,
    /// Mean per-item TDA excitation loss of the epoch; zero when no excitation
    /// item ran (the term is off, or the dataset carries no `excitations_ev=`).
    pub loss_excitation: f64,
    /// Largest |bounded head output| / SHIFT_LIMIT over the epoch (head
    /// saturation monitor from the paper).
    pub saturation_fraction: f64,
    /// Items skipped this epoch (saturation hard error or an SCC ladder
    /// failure on one of the item's structures). Non-zero values are loud in
    /// the training log; a majority-skipped epoch is a hard error.
    pub skipped_items: usize,
    /// Items skipped this epoch because their own loss exceeded
    /// [`TrainConfig::max_sample_loss`] (or was non-finite). Counted inside
    /// `skipped_items` as well, so the majority-skipped guard covers them.
    pub outlier_items: usize,
    /// Structures quarantined for the rest of the run (their SCC ladder failed
    /// in [`QUARANTINE_AFTER_EPOCHS`] consecutive epochs). A non-zero value
    /// means the dataset carries references this build cannot converge.
    pub quarantined_structures: usize,
    /// Per-item notes raised during the epoch — slow items, fast-route
    /// fallbacks, SCC ladder events — each already naming its structure.
    ///
    /// Carried out of the epoch instead of being printed and forgotten. The
    /// counters above follow the rule that anything which removed data from
    /// the gradient belongs on the epoch line rather than in the stderr
    /// stream; these notes say where the epoch's TIME went, which over a
    /// hundred epochs and eleven hours is just as unrecoverable once the
    /// console scrollback rolls. The caller writes them to `--log`.
    pub messages: Vec<String>,
}

#[derive(Clone, Debug)]
pub struct HoldoutMetrics {
    pub n_reactions: usize,
    pub energy_mae_kcal: f64,
    pub energy_rms_kcal: f64,
    pub n_force_structures: usize,
    pub force_rms: f64,
    /// Held-out frequency structures and their RMS frequency deviation
    /// (cm^-1) over all matched modes; zero when no held-out structure
    /// carries `frequencies_cm=`.
    pub n_freq_structures: usize,
    pub freq_rms_cm: f64,
    /// Held-out excitation structures and their RMS excitation-energy
    /// deviation (**eV**, the unit the references are written in) over all
    /// matched roots.
    ///
    /// Unlike the frequency metric this pass is GATED on
    /// [`TrainConfig::w_excitation`] and reports zero structures when the term
    /// is off. A held-out excitation structure costs a full SCC plus a Davidson
    /// TDA solve, and — unlike the frequency references, which were in the
    /// shipped set long before `w_freq` existed — `excitations_ev=` is only
    /// ever present because someone intends to fit it. Paying for a metric
    /// nobody asked for would also write warm charges and SCC rungs into the
    /// trainer's memory, which is exactly the state a run with the term off
    /// must not have touched.
    pub n_excitation_structures: usize,
    pub excitation_rms_ev: f64,
}

struct StructureRecord {
    name: String,
    system: PeriodicSystem,
    options: ElectronicOptions,
    natoms: usize,
    zero_force_weight: Option<f64>,
    /// Harmonic frequency references (cm^-1, ascending) and the record's
    /// loss weight, when the structure feeds the frequency loss.
    freq_reference: Option<(Vec<f64>, f64)>,
    /// Vertical excitation-energy references (HARTREE, ascending, one per TDA
    /// root counted from the lowest) and the record's loss weight, when the
    /// structure feeds the excitation loss.
    excitation_reference: Option<(Vec<f64>, f64)>,
    /// Per-atom reference GRADIENT `dE/dR` (Eh/bohr) the force loss is
    /// measured against. `None` for a plain equilibrium (`zero_force`)
    /// record, whose target is the zero gradient. Stored as the GRADIENT,
    /// not the force, because that is what the trainer compares against.
    force_reference_gradient: Option<Vec<Vec3>>,
}

pub struct Trainer {
    pub calc: NnCalculator,
    pub template: Gfn2PbcModel,
    pub config: TrainConfig,
    structures: Vec<StructureRecord>,
    structure_index: HashMap<String, usize>,
    train_reactions: Vec<usize>,
    holdout_reactions: Vec<usize>,
    train_force: Vec<usize>,
    holdout_force: Vec<usize>,
    train_freq: Vec<usize>,
    holdout_freq: Vec<usize>,
    train_excitation: Vec<usize>,
    holdout_excitation: Vec<usize>,
    dataset: Dataset,
    /// Per-reaction residual scale from [`TrainConfig::energy_normalization`],
    /// indexed like `dataset.reactions`. All ones under `None`.
    energy_scales: Vec<f64>,
    norm_energy: f64,
    norm_force: f64,
    norm_freq: f64,
    norm_excitation: f64,
    /// Whether [`Trainer::prenormalize`] has run. Gates the ABSOLUTE outlier
    /// cap, which is only meaningful in normalized loss units.
    prenormalized: bool,
    /// True only WHILE [`Trainer::prenormalize`] runs. The pass estimates one
    /// SCALE constant per term, so its evaluations go straight to the
    /// tolerance-relief ladder tier (1e-7 — a 1e-3 relative error on the
    /// scale would be irrelevant, and the historical full-tolerance pass cost
    /// 75 minutes on the full set) and must NOT write the SCC rung memory
    /// (a relief rung remembered from here would route the structure's REAL
    /// epochs through the relaxed tolerance and kill the gradient's SCC-state
    /// reuse). Warm charges ARE written: a 1e-7 state is an excellent warm
    /// start for epoch 0's 1e-10 solves.
    prenormalizing: bool,
    warm_charges: HashMap<String, (Vec<f64>, Vec<f64>)>,
    /// Convergence-ladder rung that last converged each structure (fast path
    /// for subsequent epochs).
    scc_rung: HashMap<String, u8>,
    /// Structures whose full SCC ladder (or network forward) failed in the
    /// CURRENT epoch: items touching them are skipped for the rest of the
    /// epoch instead of re-paying the whole ladder, and retried next epoch.
    failed_structures: std::collections::HashSet<usize>,
    /// Consecutive epochs each structure's SCC ladder has failed in. Reset
    /// the moment it succeeds; see [`QUARANTINE_AFTER_EPOCHS`].
    failed_streak: HashMap<usize, usize>,
    /// Structures whose ladder failed in [`QUARANTINE_AFTER_EPOCHS`] straight
    /// epochs: skipped for the REST of the run rather than retried. The
    /// per-epoch exclusion is for transient failures; a structure plain GFN2
    /// cannot converge is a data defect and re-paying its full ladder every
    /// epoch costs more than the item is worth (measured: 304 s for one).
    quarantined: std::collections::HashSet<usize>,
    best_loss: f64,
    plateau_counter: usize,
    /// `(epoch, saturation)` of the last saturation backoff; see
    /// [`TrainConfig::saturation_backoff_cooldown`].
    last_saturation_backoff: Option<(usize, f64)>,
    pub current_lr: f64,
}

struct StructureComputation {
    eval: NnEvaluation,
    head_grads: HashMap<String, Matrix>,
    energy: f64,
}

/// One training item: a reaction-energy record, a force structure, a
/// frequency structure, or an excitation structure.
#[derive(Clone, Copy)]
enum Item {
    Reaction(usize),
    Force(usize),
    Freq(usize),
    Excitation(usize),
}

/// Everything one item run hands back to the sequential merge step.
///
/// Items are evaluated against an immutable `&Trainer` — concurrently when
/// `batch_size > 1` — so every state update the historical `&mut self` path
/// made inline (warm-start charges, remembered SCC rungs, failed-structure
/// marks, log lines) is collected here and applied by the caller in ITEM
/// ORDER, which keeps the run deterministic no matter how threads finish.
#[derive(Default)]
struct ItemOutput {
    grads: Vec<Option<Matrix>>,
    loss_e: Option<f64>,
    loss_f: Option<f64>,
    loss_q: Option<f64>,
    loss_x: Option<f64>,
    saturation: f64,
    warm: Vec<(String, (Vec<f64>, Vec<f64>))>,
    rung: Vec<(String, u8)>,
    failed: Vec<usize>,
    messages: Vec<String>,
}

struct ItemRun {
    outcome: Result<()>,
    out: ItemOutput,
}

/// Item-local view of the trainer state. Reads go through the local overlay
/// first, so evaluations later in the SAME item see the charges converged
/// earlier in it (exactly what the historical in-place mutation provided —
/// e.g. a force item's displaced probes warm-start from the charges its own
/// reference evaluation just converged); writes stay local until the caller
/// merges them in item order.
struct ItemScope<'a> {
    t: &'a Trainer,
    warm: HashMap<String, (Vec<f64>, Vec<f64>)>,
    rung: HashMap<String, u8>,
    failed: Vec<usize>,
    messages: Vec<String>,
}

impl<'a> ItemScope<'a> {
    fn new(t: &'a Trainer) -> Self {
        Self {
            t,
            warm: HashMap::new(),
            rung: HashMap::new(),
            failed: Vec::new(),
            messages: Vec::new(),
        }
    }

    fn warm_of(&self, name: &str) -> Option<&(Vec<f64>, Vec<f64>)> {
        self.warm.get(name).or_else(|| self.t.warm_charges.get(name))
    }

    /// Name a structure that fell off one of the two fast routes, together
    /// with the route's OWN reason for rejecting it.
    ///
    /// Both fallbacks used to announce themselves as a single global
    /// `eprintln!` with the error DISCARDED, so the log said neither how many
    /// structures were on the slow route, nor which ones, nor why — and the
    /// slow route is the trainer's dominant cost, so that is exactly the
    /// question worth asking of a long epoch. Both messages had also gone
    /// stale against the code they described: the frequency one listed
    /// "molecular references" among the causes when it is PERIODIC references
    /// that are rejected, and the force one still claimed "closed shell"
    /// after the open-shell adjoint landed. Printing the route's own error
    /// cannot drift that way.
    ///
    /// Once per STRUCTURE, not once per item: the route is re-decided on
    /// every item, so an unconditional push would repeat the whole list once
    /// per epoch — a hundred times over a full run.
    fn note_fallback(
        &mut self,
        reported: &'static Mutex<BTreeSet<usize>>,
        route: &str,
        idx: usize,
        err: &dyn std::fmt::Display,
    ) {
        // On a poisoned lock, report rather than stay silent: a duplicated
        // line is noise, a silently slow route is the failure this exists to
        // catch.
        let fresh = reported.lock().map(|mut s| s.insert(idx)).unwrap_or(true);
        if !fresh {
            return;
        }
        let name = self.t.structures[idx].name.clone();
        self.messages
            .push(format!("{name:?} left the {route} fast path: {err}"));
    }

    fn rung_of(&self, name: &str) -> u8 {
        self.rung
            .get(name)
            .copied()
            .or_else(|| self.t.scc_rung.get(name).copied())
            .unwrap_or(0)
    }

    fn options_for(&self, record: &StructureRecord) -> ElectronicOptions {
        let mut o = record.options.clone();
        if let Some((atomic, shell)) = self.warm_of(&record.name) {
            o.initial_atomic_charges = Some(atomic.clone());
            o.initial_shell_charges = Some(shell.clone());
        }
        apply_scc_rung(&mut o, self.rung_of(&record.name));
        o
    }

    /// Converge one structure with the current NN parameters, escalating the
    /// SCC ladder if the remembered rung fails. Only CONVERGED results are
    /// warm-start cached (a diverged iterate must never seed later epochs).
    fn converged_evaluation(&mut self, idx: usize) -> Result<(NnEvaluation, ElectronicOptions)> {
        let record = &self.t.structures[idx];
        let name = record.name.clone();
        let remembered = self.rung_of(&name);
        // Attempt list: remembered rung with warm start first, then every
        // rung from scratch (EEQ guess handled by rung 0's default charges),
        // then the tolerance-relief tier (the historical 1e-7 evaluation
        // tolerance) for references that PLATEAU between 1e-10 and 1e-7 — see
        // [`SCC_RELIEF_RUNG_OFFSET`] for why this is not a correctness
        // relaxation. The remembered rung may itself be a relief rung, so a
        // structure that needed relief once goes straight there next epoch.
        let mut attempts: Vec<(u8, bool)> = vec![(remembered, true)];
        for rung in 0..=MAX_SCC_RUNG {
            attempts.push((rung, false));
        }
        for rung in 0..=MAX_SCC_RUNG {
            attempts.push((SCC_RELIEF_RUNG_OFFSET + rung, false));
        }
        if self.t.prenormalizing {
            // Scale-only pass: relief tier directly (see the field doc).
            attempts = vec![(SCC_RELIEF_RUNG_OFFSET, true)];
            for rung in 0..=MAX_SCC_RUNG {
                attempts.push((SCC_RELIEF_RUNG_OFFSET + rung, false));
            }
        }
        // Iteration cap for the scale-only pass. The pass's wall time is the
        // LAST hard structure's ladder: a genuinely non-convergent reference
        // (the mindless-TM cohort) burns every attempt to max_scf and fails
        // regardless, so 6 x 300 iterations of one structure held the whole
        // 16-worker pool hostage (measured: ~1.8 cores average while 2-3
        // stragglers ground through their ladders). 150 iterations at the
        // relief tolerance is enough for everything that converges at all
        // under the ladder's accelerators; a structure that needs more only
        // drops out of the SCALE average (never out of training), exactly as
        // it would have after 300.
        let iteration_cap = self.t.prenormalizing.then_some(150usize);
        let mut last_err: Option<String> = None;
        for (rung, warm) in attempts {
            let mut options = record.options.clone();
            if warm {
                if let Some((atomic, shell)) = self.warm_of(&name) {
                    options.initial_atomic_charges = Some(atomic.clone());
                    options.initial_shell_charges = Some(shell.clone());
                }
            } else if let Ok(eeq) = crate::eeqbc::eeqbc_charges(&record.system, options.charge) {
                options.initial_atomic_charges = Some(eeq.q);
            }
            apply_scc_rung(&mut options, rung);
            if let Some(cap) = iteration_cap {
                options.max_scf = options.max_scf.min(cap);
            }
            match self.t.calc.evaluate(&record.system, &self.t.template, &options) {
                Ok(eval) if eval.electronic.converged => {
                    // The scale-only pre-normalization pass must not leave
                    // relief rungs in the memory (field doc on
                    // `prenormalizing`); its warm charges are still valuable.
                    if !self.t.prenormalizing {
                        self.rung.insert(name.clone(), rung);
                    }
                    self.warm.insert(
                        name.clone(),
                        (
                            eval.electronic.atomic_charges.clone(),
                            eval.electronic.shell_charges.clone(),
                        ),
                    );
                    return Ok((eval, options));
                }
                Ok(_) => {
                    last_err = Some("SCC did not converge".to_string());
                }
                Err(e) => {
                    let msg = e.to_string();
                    // A saturated head is rung-independent: retrying the SCC
                    // ladder cannot fix it, so fail fast and let the epoch
                    // loop skip the item and back off the learning rate.
                    if msg.contains("saturated its shift bound") {
                        self.failed.push(idx);
                        return Err(e);
                    }
                    last_err = Some(msg);
                }
            }
        }
        self.failed.push(idx);
        Err(Gfn2Error::InvalidInput(format!(
            "structure {name:?}: every SCC ladder rung failed ({})",
            last_err.unwrap_or_default()
        )))
    }

    fn compute_structure(
        &mut self,
        idx: usize,
        with_head_grads: bool,
    ) -> Result<StructureComputation> {
        let _scope = crate::profile::scope("nn::train_compute_structure");
        let (eval, options) = self.converged_evaluation(idx)?;
        let record = &self.t.structures[idx];
        let head_grads = if with_head_grads {
            crate::nn::param_grad::frozen_energy_head_gradients(
                &record.system,
                &self.t.calc.base,
                &self.t.template,
                &options,
                &eval.electronic,
                &self.t.calc.schema,
                &eval.head_outputs,
                &self.t.calc.scales,
                self.t.config.head_grad_step,
            )?
        } else {
            HashMap::new()
        };
        let energy = eval.electronic.total_free;
        Ok(StructureComputation {
            eval,
            head_grads,
            energy,
        })
    }

    /// One frequency-loss structure: the RAW loss `w_s * mean_i
    /// (omega_i - ref_i)^2` (cm^-2), the head-saturation monitor, and — when
    /// `grads` is supplied — the mode-projected double-FD adjoint scaled by
    /// `grad_scale` (the caller passes `norm_freq * w_freq`; the returned
    /// loss stays raw).
    fn freq_item(
        &mut self,
        idx: usize,
        grad_scale: f64,
        mut grads: Option<&mut [Option<Matrix>]>,
    ) -> Result<(f64, f64)> {
        let (refs, w_s) = self.t.structures[idx].freq_reference.clone().ok_or_else(|| {
            Gfn2Error::InvalidInput("freq item without frequency references".to_string())
        })?;
        let with_adjoint = grads.is_some() && grad_scale != 0.0;
        let comp = self.compute_structure(idx, with_adjoint)?;
        let saturation = head_saturation(&comp.eval);
        let (system, options) = {
            let r = &self.t.structures[idx];
            (r.system.clone(), self.options_for(r))
        };
        // The frequency item is the trainer's dominant cost: the
        // semi-numerical route differences the exact analytic NN force at 6N
        // displaced geometries, each a full SCC + network + parameter-response
        // evaluation. The fully-analytic assembly replaces all of that with
        // one CPHF Hessian plus 3N parameter-direction responses, so it is
        // preferred whenever the schema is fully covered by it — and it falls
        // back rather than failing, because a schema with an unimplemented
        // head must still be trainable.
        let semi_numerical = |t: &Trainer| -> Result<Matrix> {
            Ok(t.calc
                .hessian_fd_of_exact_gradient(
                    &system,
                    &t.template,
                    &options,
                    &t.grad_options(&options),
                    t.config.freq_hessian_step,
                    &crate::nn::calculator::NnFallbackPolicy::off(),
                )?
                .0)
        };
        let analytic = |t: &Trainer| {
            crate::nn::hessian_analytic::analytic_hessian(
                &t.calc,
                &system,
                &t.template,
                &options,
                &comp.eval,
            )
        };
        // SELF-VERIFYING switch, not a bare flag. The analytic assembly is the
        // fast route, but a head family it does not cover would make it
        // silently WRONG rather than loudly absent, and a wrong Hessian
        // poisons the frequency loss without ever failing. So the first
        // frequency item of a run computes BOTH and compares; the decision is
        // cached for the rest of the run. The check costs one extra
        // semi-numerical Hessian, once.
        let hessian = if !self.t.config.analytic_freq_hessian {
            semi_numerical(self.t)?
        } else {
            match FREQ_ANALYTIC_STATE.load(Ordering::Relaxed) {
                FREQ_ANALYTIC_OK => match analytic(self.t) {
                    Ok(h) => h,
                    // PER-STRUCTURE fallback, so that one out-of-domain
                    // structure does not disable the fast path for the rest —
                    // an earlier revision made this decision run-wide and one
                    // radical in the set was enough to halve the throughput.
                    //
                    // The analytic assembly DOES cover open shell - UHF and
                    // spin-polarized, at integer occupations and at
                    // Fermi-smeared ones (the two-channel Mermin response, so
                    // the degenerate-pi radical diatomics are in domain too).
                    // What it still rejects is a periodic reference, a head
                    // outside `IMPLEMENTED_HEADS`, and a non-zero fourth-order
                    // coefficient. Do not narrow this message back to "closed
                    // shell" or to "integer occupations": both read as a much
                    // smaller analytic domain than the code has, and the first
                    // did for a whole release.
                    Err(err) => {
                        if !FREQ_ITEM_FALLBACK_WARNED.swap(true, Ordering::Relaxed) {
                            eprintln!(
                                "nn_train: some frequency structures are outside the analytic \
                                 Hessian's domain; those items use the semi-numerical route \
                                 while the rest stay analytic. Each such structure is named \
                                 once, with the reason, in the epoch log."
                            );
                        }
                        self.note_fallback(
                            &FREQ_FALLBACK_REPORTED,
                            "analytic frequency Hessian",
                            idx,
                            &err,
                        );
                        semi_numerical(self.t)?
                    }
                },
                FREQ_ANALYTIC_FALLBACK => semi_numerical(self.t)?,
                _ => {
                    let reference = semi_numerical(self.t)?;
                    match analytic(self.t) {
                        Ok(h) => {
                            let n = reference.rows();
                            let mut diff = 0.0_f64;
                            let mut scale = 0.0_f64;
                            for a in 0..n {
                                for b in 0..n {
                                    diff = diff.max((h[(a, b)] - reference[(a, b)]).abs());
                                    scale = scale.max(reference[(a, b)].abs());
                                }
                            }
                            // The semi-numerical reference carries its own
                            // h^2 truncation, so the gate is relative and
                            // generous; a missing block is orders out, not
                            // percent.
                            let tol = (1.0e-3 * scale).max(1.0e-5);
                            if diff <= tol {
                                FREQ_ANALYTIC_STATE.store(FREQ_ANALYTIC_OK, Ordering::Relaxed);
                                eprintln!(
                                    "nn_train: frequency Hessian uses the FULLY-ANALYTIC \
                                     assembly (verified against the semi-numerical route: \
                                     max diff {diff:.3e} on a scale of {scale:.3e})"
                                );
                                h
                            } else {
                                FREQ_ANALYTIC_STATE
                                    .store(FREQ_ANALYTIC_FALLBACK, Ordering::Relaxed);
                                eprintln!(
                                    "warning: the analytic NN Hessian disagrees with the \
                                     semi-numerical route by {diff:.3e} (scale {scale:.3e}, \
                                     tolerance {tol:.3e}) - falling back to the \
                                     semi-numerical frequency Hessian for this run. This \
                                     means a head family's blocks are incomplete; the \
                                     training result stays correct but slow."
                                );
                                reference
                            }
                        }
                        // This structure is outside the analytic domain, so it
                        // says nothing about the assembly's correctness — leave
                        // the decision UNKNOWN so a later, in-domain structure
                        // makes it.
                        Err(_) => reference,
                    }
                }
            }
        };
        let modes = crate::nn::freq_modes::vibrational_modes(&system, &hessian)?;
        if modes.frequencies_cm.len() != refs.len() {
            return Err(Gfn2Error::InvalidInput(format!(
                "structure {:?}: {} internal modes but {} reference frequencies (linearity \
                 detection disagreement between the dataset and the Eckart projection?)",
                self.t.structures[idx].name,
                modes.frequencies_cm.len(),
                refs.len()
            )));
        }
        let n_modes = refs.len() as f64;
        let mut loss = 0.0;
        for (i, &r) in refs.iter().enumerate() {
            let d = modes.frequencies_cm[i] - r;
            loss += d * d;
        }
        let raw_loss = w_s * loss / n_modes;
        if let Some(acc) = grads.as_deref_mut() {
            if grad_scale != 0.0 {
                let base = grad_scale * w_s * 2.0 / n_modes;
                let tau = self.t.config.freq_tau;
                let mut center_scale = 0.0;
                for i in 0..refs.len() {
                    let resid = modes.frequencies_cm[i] - refs[i];
                    let lam = modes.lambdas[i];
                    // Soft-mode guard, numerical not physical: d omega/d lambda
                    // = C / (2 sqrt|lambda|) diverges as lambda -> 0 and would
                    // let one flat internal rotor dominate the step. Since the
                    // modes come from a complement-basis diagonalisation
                    // (`crate::vibrations`) no projected rigid-body residue
                    // can reach this point any more; only a genuinely soft
                    // internal mode does, and no reference below 20 cm^-1 is
                    // worth fitting through that derivative.
                    if lam.abs().sqrt() * crate::nn::freq_modes::CM_PER_SQRT_AU < 20.0 {
                        self.messages.push(format!(
                            "freq loss: skipping soft mode {i} (< 20 cm^-1) of structure {:?}",
                            self.t.structures[idx].name
                        ));
                        continue;
                    }
                    let domega_dlam =
                        crate::nn::freq_modes::CM_PER_SQRT_AU / (2.0 * lam.abs().sqrt());
                    let c_i = base * resid * domega_dlam * modes.vnorm2[i] / (tau * tau);
                    if c_i == 0.0 {
                        continue;
                    }
                    for sign in [1.0_f64, -1.0] {
                        let displaced_atoms: Vec<Atom> = system
                            .atoms
                            .iter()
                            .enumerate()
                            .map(|(a, at)| Atom {
                                z: at.z,
                                position: at.position
                                    + Vec3::new(
                                        modes.cart_directions[i][3 * a],
                                        modes.cart_directions[i][3 * a + 1],
                                        modes.cart_directions[i][3 * a + 2],
                                    ) * (sign * tau),
                            })
                            .collect();
                        let displaced = PeriodicSystem::new(displaced_atoms, None);
                        let d_eval =
                            self.t.calc.evaluate(&displaced, &self.t.template, &options)?;
                        if !d_eval.electronic.converged {
                            return Err(Gfn2Error::InvalidInput(format!(
                                "freq-loss displaced SCC did not converge for structure {:?}",
                                self.t.structures[idx].name
                            )));
                        }
                        let d_grads = crate::nn::param_grad::frozen_energy_head_gradients(
                            &displaced,
                            &self.t.calc.base,
                            &self.t.template,
                            &options,
                            &d_eval.electronic,
                            &self.t.calc.schema,
                            &d_eval.head_outputs,
                            &self.t.calc.scales,
                            self.t.config.head_grad_step,
                        )?;
                        let d_comp = StructureComputation {
                            energy: d_eval.electronic.total_free,
                            eval: d_eval,
                            head_grads: d_grads,
                        };
                        self.t.accumulate_param_grads(&d_comp, c_i, acc)?;
                    }
                    center_scale += -2.0 * c_i;
                }
                self.t.accumulate_param_grads(&comp, center_scale, acc)?;
            }
        }
        Ok((raw_loss, saturation))
    }

    /// One excitation-loss structure: the RAW loss `w_s * mean_k
    /// (omega_k - ref_k)^2` (hartree^2), the head-saturation monitor, and —
    /// when `grads` is supplied — the frozen-amplitude adjoint scaled by
    /// `grad_scale` (the caller passes `norm_excitation * w_excitation`; the
    /// returned loss stays raw). Exactly the shape of [`Self::freq_item`].
    ///
    /// The TDA roots come from the OVERLAID model of the reference evaluation,
    /// so the spectrum sees the per-atom parameter shifts; root `k` is compared
    /// against reference `k` counted from the lowest, which is the order both
    /// the eigensolver and the loader enforce.
    ///
    /// One fidelity caveat, shared with the frequency item: the probes inherit
    /// the structure's remembered SCC rung, so a structure that only converges
    /// on the tolerance-relief tier ([`SCC_RELIEF_RUNG_OFFSET`]) has its
    /// `d omega/dp` differenced from 1e-7 solves. That is a noisier derivative,
    /// not a wrong one, and it is confined to the same small cohort of hard
    /// references the relief tier exists for.
    fn excitation_item(
        &mut self,
        idx: usize,
        grad_scale: f64,
        mut grads: Option<&mut [Option<Matrix>]>,
    ) -> Result<(f64, f64)> {
        let (refs, w_s) = self.t.structures[idx]
            .excitation_reference
            .clone()
            .ok_or_else(|| {
                Gfn2Error::InvalidInput(
                    "excitation item without excitation references".to_string(),
                )
            })?;
        let name = self.t.structures[idx].name.clone();
        // No head gradients: the seed is `d omega/d(head output)` alone, not
        // the frozen-ORBITAL energy functional (the excited-state energy is not
        // part of this target).
        let comp = self.compute_structure(idx, false)?;
        let saturation = head_saturation(&comp.eval);
        let (system, options) = {
            let r = &self.t.structures[idx];
            (r.system.clone(), self.options_for(r))
        };
        let tda_options = excitation_tda_options(refs.len());
        let solved = crate::solve_tda_from_electronic_with_amplitudes(
            &system,
            &comp.eval.overlaid_model,
            &comp.eval.electronic,
            tda_options,
        )
        .map_err(|e| {
            Gfn2Error::InvalidInput(format!(
                "excitation loss: the TDA solve failed for structure {name:?} ({e})"
            ))
        })?;
        if !solved.result.converged {
            return Err(Gfn2Error::InvalidInput(format!(
                "excitation loss: the TDA Davidson iteration did not converge for structure \
                 {name:?}"
            )));
        }
        if solved.result.states.len() < refs.len() {
            return Err(Gfn2Error::InvalidInput(format!(
                "structure {name:?}: {} TDA roots solved but {} reference excitations (the \
                 occupied-virtual space is smaller than the reference list)",
                solved.result.states.len(),
                refs.len()
            )));
        }
        let omegas: Vec<f64> = solved
            .result
            .states
            .iter()
            .map(|s| s.excitation_energy)
            .collect();
        let n_states = refs.len() as f64;
        let mut loss = 0.0;
        for (k, &r) in refs.iter().enumerate() {
            let d = omegas[k] - r;
            loss += d * d;
        }
        let raw_loss = w_s * loss / n_states;
        if let Some(acc) = grads.as_deref_mut() {
            if grad_scale != 0.0 {
                let base = grad_scale * w_s * 2.0 / n_states;
                for k in 0..refs.len() {
                    // Degeneracy guard, numerical not physical — the excitation
                    // analogue of the frequency term's soft-mode guard. The
                    // frozen-amplitude derivative `t^T (dA/dp) t` is only the
                    // derivative of ROOT k while `t` is the unique amplitude
                    // vector of that root. Inside a degenerate (or
                    // near-degenerate) pair the eigensolver returns an
                    // arbitrary rotation of the subspace, so the probes would
                    // differentiate whichever mixture came out of this
                    // diagonalization and the seed would be reproducible only
                    // by accident. The LOSS still counts the state (its
                    // residual is real); only its gradient is dropped, exactly
                    // as a soft mode's is.
                    //
                    // Scope of the check: it compares against the SOLVED roots
                    // only, and the solve stops at the record's reference
                    // count. A root degenerate with the first UNSOLVED one is
                    // therefore not caught — solving a spare root to find out
                    // would cost the whole Davidson pass for a diagnostic. A
                    // record that pins a state near the top of a degenerate
                    // manifold should pin the whole manifold.
                    let degenerate = omegas
                        .iter()
                        .enumerate()
                        .any(|(j, w)| j != k && (w - omegas[k]).abs() < EXCITATION_DEGENERACY_TOL);
                    if degenerate {
                        self.messages.push(format!(
                            "excitation loss: skipping near-degenerate root {k} (within \
                             {EXCITATION_DEGENERACY_TOL:.1e} Eh of another root) of structure \
                             {name:?}"
                        ));
                        continue;
                    }
                    let c_k = base * (omegas[k] - refs[k]);
                    if c_k == 0.0 {
                        continue;
                    }
                    // Every probe re-converges the SCC; a probe that does not
                    // converge SKIPS the whole item (named) rather than
                    // contributing a truncated derivative to the step.
                    let g_omega = crate::nn::tda_gradient::excitation_head_gradients(
                        &system,
                        &self.t.calc.base,
                        &self.t.template,
                        &options,
                        &comp.eval.electronic,
                        &self.t.calc.schema,
                        &comp.eval.head_outputs,
                        &self.t.calc.scales,
                        &solved.amplitudes[k],
                        tda_options,
                        self.t.config.head_grad_step,
                    )
                    .map_err(|e| {
                        Gfn2Error::InvalidInput(format!(
                            "excitation loss: the frozen-amplitude probe of root {k} failed for \
                             structure {name:?} ({e}); the item is skipped for this epoch"
                        ))
                    })?;
                    self.t
                        .accumulate_head_seed_grads(&comp.eval, &g_omega, c_k, acc)?;
                }
            }
        }
        Ok((raw_loss, saturation))
    }
}

impl Trainer {
    pub fn new(
        calc: NnCalculator,
        template: Gfn2PbcModel,
        base_options: ElectronicOptions,
        dataset: Dataset,
        config: TrainConfig,
    ) -> Result<Self> {
        if config.w_freq < 0.0 || !config.w_freq.is_finite() {
            return Err(Gfn2Error::InvalidInput(
                "w_freq must be a finite non-negative weight".to_string(),
            ));
        }
        if config.w_excitation < 0.0 || !config.w_excitation.is_finite() {
            return Err(Gfn2Error::InvalidInput(
                "w_excitation must be a finite non-negative weight".to_string(),
            ));
        }
        // Evaluate every structure at GRADIENT-grade SCC tolerance. The
        // parameter adjoints differentiate the converged state, and the exact
        // force gradient reuses the evaluation's SCC state whenever its
        // tolerance meets the gradient's 1e-10 stationarity cap — so one
        // gradient-grade SCC per item replaces the historical pair (a loose
        // evaluation SCC followed by the gradient path re-converging its own).
        // A caller-tightened tolerance is kept as is.
        let mut base_options = base_options;
        base_options.charge_tolerance = base_options.charge_tolerance.min(1.0e-10);
        let mut structures = Vec::new();
        let mut structure_index = HashMap::new();
        for s in &dataset.structures {
            let (system, options) = structure_system(s, &base_options);
            structure_index.insert(s.name.clone(), structures.len());
            // A record feeds the force loss when it is a zero-force
            // equilibrium OR carries explicit reference forces.
            let force_weight = if s.zero_force || s.forces_eh_bohr.is_some() {
                Some(s.weight)
            } else {
                None
            };
            // Reference forces are published as F = -dE/dR; the trainer works
            // with the gradient, so flip the sign once here.
            let force_reference_gradient = s.forces_eh_bohr.as_ref().map(|f| {
                f.chunks_exact(3)
                    .map(|c| Vec3::new(-c[0], -c[1], -c[2]))
                    .collect::<Vec<_>>()
            });
            structures.push(StructureRecord {
                name: s.name.clone(),
                natoms: s.numbers.len(),
                zero_force_weight: force_weight,
                freq_reference: s
                    .frequencies_cm
                    .as_ref()
                    .map(|f| (f.clone(), s.weight)),
                excitation_reference: s
                    .excitations_eh
                    .as_ref()
                    .map(|e| (e.clone(), s.weight)),
                force_reference_gradient,
                system,
                options,
            });
        }
        let mut streams = RngStreams::from_seed(config.seed);
        let mut reaction_order: Vec<usize> = (0..dataset.reactions.len()).collect();
        streams.data.shuffle(&mut reaction_order);
        let n_hold_r = ((dataset.reactions.len() as f64) * config.holdout_fraction).round()
            as usize;
        let (holdout_reactions, train_reactions) = reaction_order.split_at(n_hold_r.min(
            dataset.reactions.len().saturating_sub(1),
        ));
        let force_ids: Vec<usize> = structures
            .iter()
            .enumerate()
            .filter(|(_, s)| s.zero_force_weight.is_some())
            .map(|(i, _)| i)
            .collect();
        let mut force_order = force_ids.clone();
        streams.data.shuffle(&mut force_order);
        let n_hold_f =
            ((force_order.len() as f64) * config.holdout_fraction).round() as usize;
        let (holdout_force, train_force) =
            force_order.split_at(n_hold_f.min(force_order.len().saturating_sub(1)));
        let freq_ids: Vec<usize> = structures
            .iter()
            .enumerate()
            .filter(|(_, s)| s.freq_reference.is_some())
            .map(|(i, _)| i)
            .collect();
        if config.w_freq > 0.0 && freq_ids.is_empty() {
            return Err(Gfn2Error::InvalidInput(
                "w_freq > 0 but no structure carries 'frequencies_cm=' references".to_string(),
            ));
        }
        let mut freq_order = freq_ids.clone();
        streams.data.shuffle(&mut freq_order);
        let n_hold_q = ((freq_order.len() as f64) * config.holdout_fraction).round() as usize;
        let (holdout_freq, train_freq) =
            freq_order.split_at(n_hold_q.min(freq_order.len().saturating_sub(1)));
        let excitation_ids: Vec<usize> = structures
            .iter()
            .enumerate()
            .filter(|(_, s)| s.excitation_reference.is_some())
            .map(|(i, _)| i)
            .collect();
        if config.w_excitation > 0.0 && excitation_ids.is_empty() {
            return Err(Gfn2Error::InvalidInput(
                "w_excitation > 0 but no structure carries 'excitations_ev=' references"
                    .to_string(),
            ));
        }
        // LAST of the four shuffles on purpose: the pools above draw from
        // `streams.data` in a fixed order, so appending here leaves every
        // existing split bit-for-bit identical for a given seed.
        let mut excitation_order = excitation_ids.clone();
        streams.data.shuffle(&mut excitation_order);
        let n_hold_x =
            ((excitation_order.len() as f64) * config.holdout_fraction).round() as usize;
        let (holdout_excitation, train_excitation) = excitation_order
            .split_at(n_hold_x.min(excitation_order.len().saturating_sub(1)));
        let mut train_reactions = train_reactions.to_vec();
        let mut train_force = train_force.to_vec();
        let mut train_freq = train_freq.to_vec();
        let mut train_excitation = train_excitation.to_vec();
        if let Some(cap) = config.max_train_items {
            // Deterministic stratified subsample: keep the energy:force:freq
            // item ratio at ~3:3:1 and prefer items that extend each pool's
            // ELEMENT coverage, so a reduced run still touches every element
            // the full training pools do. Holdout pools are untouched (the
            // metric stays comparable across caps).
            //
            // The excitation pool joins at the frequency pool's share (both are
            // the expensive-per-item kinds), with weight ZERO while it is
            // empty: an absent pool must not carve a share out of the other
            // three, so a dataset with no `excitations_ev=` gets exactly the
            // historical three-way quotas — the same integers, not merely a
            // similar split.
            let sizes = [
                train_reactions.len(),
                train_force.len(),
                train_freq.len(),
                train_excitation.len(),
            ];
            let quotas = ratio_quotas(
                cap,
                sizes,
                [
                    3.0,
                    3.0,
                    1.0,
                    if train_excitation.is_empty() { 0.0 } else { 1.0 },
                ],
            );
            let structure_elems = |idx: usize| -> std::collections::BTreeSet<u8> {
                structures[idx].system.atoms.iter().map(|a| a.z).collect()
            };
            let reaction_elems = |r: usize| -> std::collections::BTreeSet<u8> {
                dataset.reactions[r]
                    .species
                    .iter()
                    .filter_map(|(name, _)| structure_index.get(name))
                    .flat_map(|&idx| structures[idx].system.atoms.iter().map(|a| a.z))
                    .collect()
            };
            train_reactions = stratified_take(&train_reactions, quotas[0], &reaction_elems);
            train_force = stratified_take(&train_force, quotas[1], &structure_elems);
            train_freq = stratified_take(&train_freq, quotas[2], &structure_elems);
            train_excitation = stratified_take(&train_excitation, quotas[3], &structure_elems);
        }
        let current_lr = config.lr;
        // Computed over EVERY reaction, not just the train split: the scale is
        // a property of the subset's energy scale, and deriving it from the
        // split would make the loss depend on which reactions happened to be
        // held out.
        let energy_scales = match config.energy_normalization {
            EnergyNormalization::None => vec![1.0; dataset.reactions.len()],
            EnergyNormalization::Wtmad2 => {
                let s = wtmad2_scales(&dataset.reactions);
                if let (Some(lo), Some(hi)) = (
                    s.iter().copied().reduce(f64::min),
                    s.iter().copied().reduce(f64::max),
                ) {
                    eprintln!(
                        "nn_train: WTMAD-2 energy normalization over {} reactions \
                         (residual scale {lo:.3} .. {hi:.1})",
                        s.len()
                    );
                }
                s
            }
        };
        Ok(Self {
            calc,
            template,
            structures,
            structure_index,
            train_reactions,
            holdout_reactions: holdout_reactions.to_vec(),
            train_force,
            holdout_force: holdout_force.to_vec(),
            train_freq,
            holdout_freq: holdout_freq.to_vec(),
            train_excitation,
            holdout_excitation: holdout_excitation.to_vec(),
            energy_scales,
            dataset,
            norm_energy: 1.0,
            norm_force: 1.0,
            norm_freq: 1.0,
            norm_excitation: 1.0,
            prenormalized: false,
            prenormalizing: false,
            warm_charges: HashMap::new(),
            scc_rung: HashMap::new(),
            failed_structures: std::collections::HashSet::new(),
            failed_streak: HashMap::new(),
            quarantined: std::collections::HashSet::new(),
            best_loss: f64::INFINITY,
            plateau_counter: 0,
            last_saturation_backoff: None,
            current_lr,
            config,
        })
    }

    pub fn n_train_reactions(&self) -> usize {
        self.train_reactions.len()
    }

    pub fn n_train_force_structures(&self) -> usize {
        self.train_force.len()
    }

    pub fn n_train_freq_structures(&self) -> usize {
        self.train_freq.len()
    }

    pub fn n_train_excitation_structures(&self) -> usize {
        self.train_excitation.len()
    }

    /// Merge an item scope's collected state updates back into the trainer
    /// (in the caller's order) and flush its log lines.
    fn absorb_scope(&mut self, out: ItemOutput) {
        for (k, v) in out.warm {
            self.warm_charges.insert(k, v);
        }
        for (k, v) in out.rung {
            self.scc_rung.insert(k, v);
        }
        for idx in out.failed {
            self.failed_structures.insert(idx);
        }
        for m in out.messages {
            eprintln!("{m}");
        }
    }

    /// Detach an [`ItemScope`]'s owned state so the `&Trainer` borrow ends
    /// before the merge mutates `self`.
    fn scope_output(scope: ItemScope<'_>) -> ItemOutput {
        let ItemScope {
            warm,
            rung,
            failed,
            messages,
            ..
        } = scope;
        ItemOutput {
            warm: warm.into_iter().collect(),
            rung: rung.into_iter().collect(),
            failed,
            messages,
            ..ItemOutput::default()
        }
    }

    /// Sequential wrapper over the scoped core; the production epoch and the
    /// read-only passes go through [`ItemScope`] directly, so this survives
    /// as the test-facing entry point.
    #[allow(dead_code)]
    fn compute_structure(
        &mut self,
        idx: usize,
        with_head_grads: bool,
    ) -> Result<StructureComputation> {
        let mut scope = ItemScope::new(self);
        let result = scope.compute_structure(idx, with_head_grads);
        let out = Self::scope_output(scope);
        self.absorb_scope(out);
        result
    }

    /// See [`Self::compute_structure`] — test-facing wrapper.
    #[allow(dead_code)]
    fn options_for(&self, record: &StructureRecord) -> ElectronicOptions {
        ItemScope::new(self).options_for(record)
    }

    /// Backward one structure's tape with `scale * g` seeds and accumulate
    /// the parameter gradients (ParamSet order) into `acc`.
    fn accumulate_param_grads(
        &self,
        comp: &StructureComputation,
        scale: f64,
        acc: &mut [Option<Matrix>],
    ) -> Result<()> {
        self.accumulate_head_seed_grads(&comp.eval, &comp.head_grads, scale, acc)
    }

    /// The body of [`Self::accumulate_param_grads`], taking the evaluation and
    /// the head-output gradients separately.
    ///
    /// Split out for the excitation term, whose seed is `d omega/d(head
    /// output)` from [`crate::nn::tda_gradient`] rather than the frozen-orbital
    /// energy functional's — the tape being backpropagated is the SAME
    /// evaluation's, so pairing a foreign gradient map with it must not require
    /// cloning a whole `NnEvaluation` (tape included) per state.
    fn accumulate_head_seed_grads(
        &self,
        eval: &NnEvaluation,
        head_grads: &HashMap<String, Matrix>,
        scale: f64,
        acc: &mut [Option<Matrix>],
    ) -> Result<()> {
        if scale == 0.0 {
            return Ok(());
        }
        let _scope = crate::profile::scope("nn::train_accumulate_param_grads");
        let mut seeds: Vec<(NodeId, Matrix)> = Vec::new();
        for spec in &self.calc.heads.specs {
            let node = eval.head_nodes[&spec.name].0;
            let g = head_grads.get(&spec.name).ok_or_else(|| {
                Gfn2Error::InvalidInput(format!("missing head gradient {:?}", spec.name))
            })?;
            let mut seed = g.clone();
            for v in seed.as_mut_slice() {
                *v *= scale;
            }
            seeds.push((node, seed));
        }
        let adjoints = eval.tape.backward(&seeds)?;
        for (i, &leaf) in eval.handles.param_leaves.iter().enumerate() {
            if let Some(g) = adjoints[leaf].as_ref() {
                match &mut acc[i] {
                    Some(existing) => {
                        for (e, v) in existing.as_mut_slice().iter_mut().zip(g.as_slice()) {
                            *e += *v;
                        }
                    }
                    None => acc[i] = Some(g.clone()),
                }
            }
        }
        Ok(())
    }

    /// Pre-normalization pass: fix `c_E` and `c_F` so each enabled term is
    /// ~10 at the current parameters (paper protocol). Call once before
    /// training.
    pub fn prenormalize(&mut self) -> Result<()> {
        // FULL-set pass (user order: never reduce the training data, the
        // scale pass included) evaluated at the RELIEF tolerance — the speed
        // comes entirely from the solver side: every SCC goes straight to the
        // 1e-7 relief tier (a plateau structure used to burn the whole 1e-10
        // ladder here, 75 minutes of wall for three scalars), the rung memory
        // is left untouched, and the converged charges warm-seed epoch 0's
        // 1e-10 solves. NOTE the force pass hands `record.options` to the
        // gradient while its evaluation converged at 1e-7, so the gradient's
        // SCC-state reuse fires on a 1e-7 state here — a ~1e-7 absolute
        // gradient error against the ~1e-2 residuals being normalized,
        // irrelevant for a scale constant and confined to this pass (real
        // epochs converge at 1e-10 first).
        self.prenormalizing = true;
        let raw = self.raw_losses();
        self.prenormalizing = false;
        let (raw_e, raw_f, raw_q, raw_x, _) = raw?;
        self.norm_energy = if self.config.w_energy > 0.0 && raw_e > 1.0e-12 {
            10.0 / raw_e
        } else {
            1.0
        };
        self.norm_force = if self.config.w_force > 0.0 && raw_f > 1.0e-12 {
            10.0 / raw_f
        } else {
            1.0
        };
        self.norm_freq = if self.config.w_freq > 0.0 && raw_q > 1.0e-12 {
            10.0 / raw_q
        } else {
            1.0
        };
        self.norm_excitation = if self.config.w_excitation > 0.0 && raw_x > 1.0e-12 {
            10.0 / raw_x
        } else {
            1.0
        };
        // The absolute outlier cap is expressed in NORMALIZED loss units (a
        // healthy item sits near 10 after this pass), so it only becomes
        // meaningful once this pass has run. Without it the losses carry
        // whatever raw scale the dataset happens to have and a fixed
        // threshold would quarantine perfectly good items — measured: an
        // un-normalized overfitting run legitimately reaches 1.9e2.
        self.prenormalized = true;
        Ok(())
    }

    /// Evaluate the energies of a set of structures (no head gradients) at
    /// the current weights, CONCURRENTLY, merging the warm-start updates in
    /// index order afterwards. The workhorse of the read-only passes
    /// (pre-normalization, holdout): at the large-dataset target these passes
    /// are as big as an epoch, and every evaluation is independent because
    /// the weights are fixed.
    /// Failures (SCC ladder exhaustion, head saturation) SKIP the structure
    /// with a warning instead of killing the pass — at the multi-thousand-item
    /// scale one pathological structure must not abort a run; the caller
    /// enforces a majority-healthy guard.
    fn parallel_energies(
        &mut self,
        indices: &[usize],
    ) -> Result<(HashMap<usize, f64>, f64, usize)> {
        use rayon::prelude::*;
        let runs: Vec<(usize, Result<(f64, f64, ItemOutput)>)> = indices
            .par_iter()
            .map(|&idx| {
                let mut scope = ItemScope::new(self);
                let result = scope.compute_structure(idx, false).map(|comp| {
                    (comp.energy, head_saturation(&comp.eval))
                });
                let out = Self::scope_output(scope);
                (idx, result.map(|(e, s)| (e, s, out)))
            })
            .collect();
        let mut cache = HashMap::new();
        let mut saturation = 0.0_f64;
        let mut failed = 0usize;
        for (idx, run) in runs {
            match run {
                Ok((energy, sat, out)) => {
                    self.absorb_scope(out);
                    saturation = saturation.max(sat);
                    cache.insert(idx, energy);
                }
                Err(e) => {
                    failed += 1;
                    eprintln!(
                        "warning: skipping structure {:?}: {e}",
                        self.structures[idx].name
                    );
                }
            }
        }
        if failed * 2 > indices.len().max(1) {
            return Err(Gfn2Error::InvalidInput(format!(
                "{failed}/{} structures failed to evaluate - the model or the \
                 dataset is unhealthy",
                indices.len()
            )));
        }
        Ok((cache, saturation, failed))
    }

    /// Unique structure indices referenced by the given reactions, in first-
    /// appearance order (deterministic).
    fn unique_species_indices(&self, reactions: &[usize]) -> Vec<usize> {
        let mut seen = std::collections::HashSet::new();
        let mut out = Vec::new();
        for &r in reactions {
            for (name, _) in &self.dataset.reactions[r].species {
                let idx = self.structure_index[name];
                if seen.insert(idx) {
                    out.push(idx);
                }
            }
        }
        out
    }

    /// Raw (unnormalized) loss terms over the TRAIN split, plus the epoch
    /// saturation monitor.
    fn raw_losses(&mut self) -> Result<(f64, f64, f64, f64, f64)> {
        // Phase timings go to stderr: the pass runs once per launch and its
        // wall time was repeatedly mis-attributed from the outside (a silent
        // 75-minute prelude), so each phase reports itself.
        let phase = |label: &str, t: std::time::Instant| {
            eprintln!(
                "nn_train: prenormalize {label} in {:.1} s",
                t.elapsed().as_secs_f64()
            );
        };
        let t_e = std::time::Instant::now();
        let reactions = self.train_reactions.clone();
        let unique = self.unique_species_indices(&reactions);
        let (cache, mut saturation, _failed) = self.parallel_energies(&unique)?;
        phase(&format!("energies ({} species)", unique.len()), t_e);
        let mut loss_e = 0.0;
        let mut n_e = 0usize;
        let mut skipped_rxn = 0usize;
        for &r in &reactions {
            let reaction = &self.dataset.reactions[r];
            let mut delta = 0.0;
            let mut ok = true;
            for (name, coeff) in &reaction.species {
                match cache.get(&self.structure_index[name]) {
                    Some(e) => delta += coeff * e,
                    None => {
                        ok = false;
                        break;
                    }
                }
            }
            if !ok {
                skipped_rxn += 1;
                continue;
            }
            // Same scaling as the epoch loss, or `norm_energy` would be
            // calibrated against a different quantity than the one it
            // normalizes.
            let resid = (delta * HARTREE_TO_KCAL - reaction.energy_kcal) * self.energy_scales[r];
            loss_e += reaction.weight * resid * resid;
            n_e += 1;
        }
        if skipped_rxn > 0 {
            eprintln!(
                "warning: pre-normalization skipped {skipped_rxn} reaction(s) with \
                 unevaluable species"
            );
        }
        if n_e > 0 {
            loss_e /= n_e as f64;
        }
        let mut loss_f = 0.0;
        let t_f = std::time::Instant::now();
        let force_ids = self.train_force.clone();
        {
            use rayon::prelude::*;
            let runs: Vec<Result<(f64, f64, ItemOutput)>> = force_ids
                .par_iter()
                .map(|&idx| {
                    let mut scope = ItemScope::new(self);
                    let result = (|| {
                        let comp = scope.compute_structure(idx, true)?;
                        let sat = head_saturation(&comp.eval);
                        let record = &self.structures[idx];
                        let forces = self.calc.gradient_with_head_gradients(
                            &record.system,
                            &record.options,
                            &comp.eval,
                            &self.grad_options(&record.options),
                            &comp.head_grads,
                        )?;
                        let w = record.zero_force_weight.unwrap_or(1.0);
                        let n3 = (3 * record.natoms) as f64;
                        let residual = self.gradient_residual(idx, &forces)?;
                        let sq: f64 = residual.iter().map(|f| f.norm2()).sum();
                        Ok((w * sq / n3, sat))
                    })();
                    let out = Self::scope_output(scope);
                    result.map(|(l, s)| (l, s, out))
                })
                .collect();
            let mut n_ok = 0usize;
            for run in runs {
                match run {
                    Ok((l, sat, out)) => {
                        self.absorb_scope(out);
                        saturation = saturation.max(sat);
                        loss_f += l;
                        n_ok += 1;
                    }
                    Err(e) => eprintln!("warning: pre-normalization force item skipped: {e}"),
                }
            }
            if n_ok * 2 < force_ids.len() {
                return Err(Gfn2Error::InvalidInput(
                    "over half of the force items failed during pre-normalization".to_string(),
                ));
            }
            if n_ok > 0 {
                loss_f /= n_ok as f64;
            }
        }
        phase(&format!("forces ({} structures)", force_ids.len()), t_f);
        let mut loss_q = 0.0;
        if self.config.w_freq > 0.0 {
            use rayon::prelude::*;
            // The pre-normalization pass only needs the SCALE of the term;
            // with `freq_per_epoch` active, a deterministic subset estimates
            // it at a fraction of the full semi-numerical-Hessian cost.
            let mut freq_ids = self.train_freq.clone();
            let cap = self.config.freq_per_epoch;
            if cap > 0 && freq_ids.len() > cap.max(32) {
                freq_ids.truncate(cap.max(32));
            }
            // Settle the analytic-vs-semi-numerical Hessian decision ONCE,
            // serially, on the SMALLEST frequency structure before the
            // parallel pass. The decision is made by the first frequency item
            // that runs, and that item pays for both routes; letting the
            // rayon pass race for it would make every thread in flight pay
            // that cost instead of one.
            let t_probe = std::time::Instant::now();
            if self.config.analytic_freq_hessian
                && FREQ_ANALYTIC_STATE.load(Ordering::Relaxed) == FREQ_ANALYTIC_UNKNOWN
            {
                // Probe SMALLEST-FIRST until one structure actually settles the
                // decision. A structure outside the analytic domain (open
                // shell) leaves the state UNKNOWN rather than deciding it, so
                // the probe has to keep looking instead of concluding from the
                // first candidate.
                // CLOSED-SHELL first, then smallest. 15% of the shipped
                // frequency set is open shell (108 of 720) and several of the
                // very smallest are radical diatomics, so ordering by size
                // alone would spend the whole probe window on structures the
                // analytic assembly cannot take by construction.
                let mut order: Vec<usize> = freq_ids.clone();
                order.sort_by_key(|&idx| {
                    let open = self.structures[idx]
                        .options
                        .unpaired_electrons
                        .unwrap_or(0)
                        != 0;
                    (open, self.structures[idx].natoms)
                });
                for probe in order.into_iter().take(8) {
                    let mut scope = ItemScope::new(self);
                    let probed = scope.freq_item(probe, 0.0, None);
                    let out = Self::scope_output(scope);
                    self.absorb_scope(out);
                    if let Err(e) = probed {
                        eprintln!(
                            "nn_train: frequency Hessian route probe skipped structure {:?} \
                             ({e})",
                            self.structures[probe].name
                        );
                    }
                    if FREQ_ANALYTIC_STATE.load(Ordering::Relaxed) != FREQ_ANALYTIC_UNKNOWN {
                        break;
                    }
                }
                if FREQ_ANALYTIC_STATE.load(Ordering::Relaxed) == FREQ_ANALYTIC_UNKNOWN {
                    eprintln!(
                        "nn_train: no frequency structure in the probe window is inside the \
                         analytic Hessian's domain; the route decision falls to the first \
                         in-domain item of the run"
                    );
                }
                phase("frequency route probe", t_probe);
            }
            let t_q = std::time::Instant::now();
            let runs: Vec<Result<(f64, f64, ItemOutput)>> = freq_ids
                .par_iter()
                .map(|&idx| {
                    let mut scope = ItemScope::new(self);
                    let result = scope.freq_item(idx, 0.0, None);
                    let out = Self::scope_output(scope);
                    result.map(|(raw, sat)| (raw, sat, out))
                })
                .collect();
            let mut n_ok = 0usize;
            for run in runs {
                match run {
                    Ok((raw, sat, out)) => {
                        self.absorb_scope(out);
                        saturation = saturation.max(sat);
                        loss_q += raw;
                        n_ok += 1;
                    }
                    Err(e) => {
                        eprintln!("warning: pre-normalization frequency item skipped: {e}")
                    }
                }
            }
            if n_ok * 2 < freq_ids.len() {
                return Err(Gfn2Error::InvalidInput(
                    "over half of the frequency items failed during pre-normalization"
                        .to_string(),
                ));
            }
            if n_ok > 0 {
                loss_q /= n_ok as f64;
            }
            phase(&format!("frequencies ({} structures)", freq_ids.len()), t_q);
        }
        let mut loss_x = 0.0;
        if self.config.w_excitation > 0.0 {
            use rayon::prelude::*;
            // Same cap rationale as the frequency pass: the scale constant only
            // needs the term's magnitude, and an excitation item is the most
            // expensive kind in this file.
            let mut excitation_ids = self.train_excitation.clone();
            let cap = self.config.excitation_per_epoch;
            if cap > 0 && excitation_ids.len() > cap.max(32) {
                excitation_ids.truncate(cap.max(32));
            }
            let t_x = std::time::Instant::now();
            let runs: Vec<Result<(f64, f64, ItemOutput)>> = excitation_ids
                .par_iter()
                .map(|&idx| {
                    let mut scope = ItemScope::new(self);
                    let result = scope.excitation_item(idx, 0.0, None);
                    let out = Self::scope_output(scope);
                    result.map(|(raw, sat)| (raw, sat, out))
                })
                .collect();
            let mut n_ok = 0usize;
            for run in runs {
                match run {
                    Ok((raw, sat, out)) => {
                        self.absorb_scope(out);
                        saturation = saturation.max(sat);
                        loss_x += raw;
                        n_ok += 1;
                    }
                    Err(e) => {
                        eprintln!("warning: pre-normalization excitation item skipped: {e}")
                    }
                }
            }
            if n_ok * 2 < excitation_ids.len() {
                return Err(Gfn2Error::InvalidInput(
                    "over half of the excitation items failed during pre-normalization"
                        .to_string(),
                ));
            }
            if n_ok > 0 {
                loss_x /= n_ok as f64;
            }
            phase(
                &format!("excitations ({} structures)", excitation_ids.len()),
                t_x,
            );
        }
        Ok((loss_e, loss_f, loss_q, loss_x, saturation))
    }

    /// `G - G_ref` for structure `idx`: the plain gradient for an
    /// equilibrium (`zero_force`) record, the residual against the published
    /// reference forces otherwise.
    fn gradient_residual(&self, idx: usize, gradient: &[Vec3]) -> Result<Vec<Vec3>> {
        match self.structures[idx].force_reference_gradient.as_ref() {
            None => Ok(gradient.to_vec()),
            Some(reference) => {
                if reference.len() != gradient.len() {
                    return Err(Gfn2Error::InvalidInput(format!(
                        "structure {:?}: {} reference force vectors for {} atoms",
                        self.structures[idx].name,
                        reference.len(),
                        gradient.len()
                    )));
                }
                Ok(gradient
                    .iter()
                    .zip(reference.iter())
                    .map(|(g, r)| *g - *r)
                    .collect())
            }
        }
    }

    /// One frequency-loss structure (sequential wrapper over the scoped
    /// core; see [`ItemScope::freq_item`]) — test-facing.
    #[allow(dead_code)]
    fn freq_item(
        &mut self,
        idx: usize,
        grad_scale: f64,
        grads: Option<&mut [Option<Matrix>]>,
    ) -> Result<(f64, f64)> {
        let mut scope = ItemScope::new(self);
        let result = scope.freq_item(idx, grad_scale, grads);
        let out = Self::scope_output(scope);
        self.absorb_scope(out);
        result
    }

    /// One excitation-loss structure (sequential wrapper over the scoped core;
    /// see [`ItemScope::excitation_item`]) — test-facing.
    ///
    /// `cfg(test)` rather than the sibling frequency wrapper's
    /// `allow(dead_code)`: the production epoch and the read-only passes go
    /// through [`ItemScope`] directly, so outside the test build this really
    /// has no caller and saying so is better than silencing the lint.
    #[cfg(test)]
    fn excitation_item(
        &mut self,
        idx: usize,
        grad_scale: f64,
        grads: Option<&mut [Option<Matrix>]>,
    ) -> Result<(f64, f64)> {
        let mut scope = ItemScope::new(self);
        let result = scope.excitation_item(idx, grad_scale, grads);
        let out = Self::scope_output(scope);
        self.absorb_scope(out);
        result
    }

    /// Atomic numbers the TRAIN split actually contains, ascending.
    ///
    /// Recorded in the model header so a later evaluation can tell whether a
    /// system is made of elements this model ever saw. Deliberately the train
    /// split and not the whole dataset: a held-out structure contributed no
    /// gradient, so claiming its elements as covered would be exactly the
    /// over-claim the check exists to prevent.
    pub fn train_elements(&self) -> Vec<u8> {
        let mut seen: BTreeSet<u8> = BTreeSet::new();
        let add = |idx: usize, seen: &mut BTreeSet<u8>| {
            for atom in &self.structures[idx].system.atoms {
                seen.insert(atom.z);
            }
        };
        for &idx in self
            .train_force
            .iter()
            .chain(self.train_freq.iter())
            .chain(self.train_excitation.iter())
        {
            add(idx, &mut seen);
        }
        for &r in &self.train_reactions {
            for (name, _) in &self.dataset.reactions[r].species {
                if let Some(&idx) = self.structure_index.get(name) {
                    add(idx, &mut seen);
                }
            }
        }
        seen.into_iter().collect()
    }

    fn grad_options(&self, options: &ElectronicOptions) -> NativeAnalyticGradientOptions {
        NativeAnalyticGradientOptions {
            electronic: options.clone(),
            include_repulsion: true,
            include_scc: true,
            include_d4: options.enable_d4,
            include_aes: options.enable_aes_scf,
            // Scale-only pre-normalization gradients run at the relief
            // tolerance so the SCC-state reuse fires on the pass's 1e-7
            // evaluations — otherwise every (displaced) gradient re-converged
            // its own SCC to 1e-10, and the semi-numerical Hessian probe paid
            // 6N+1 of those for a normalization constant. Real epochs keep
            // the 1e-10 stationarity cap.
            scf_tolerance_cap: if self.prenormalizing {
                SCC_RELIEF_TOLERANCE
            } else {
                1.0e-10
            },
            compute_stress: false,
        }
    }

    /// Clip and apply one accumulated gradient with the active optimizer.
    fn apply_step(
        &mut self,
        grads: &mut [Option<Matrix>],
        adamw: &mut AdamW,
        muon: &mut Option<Muon>,
    ) -> Result<()> {
        let _scope = crate::profile::scope("nn::train_apply_step");
        if self.config.gradient_clip_norm > 0.0 {
            let mut norm_sq = 0.0_f64;
            for g in grads.iter().flatten() {
                for &v in g.as_slice() {
                    norm_sq += v * v;
                }
            }
            let norm = norm_sq.sqrt();
            if norm > self.config.gradient_clip_norm {
                let scale = self.config.gradient_clip_norm / norm;
                for g in grads.iter_mut().flatten() {
                    for v in g.as_mut_slice() {
                        *v *= scale;
                    }
                }
            }
        }
        match self.config.optimizer {
            OptimizerKind::AdamW => {
                adamw.config.lr = self.current_lr;
                adamw.step(&mut self.calc.weights, grads, None)?;
            }
            OptimizerKind::Muon => {
                let m = muon.as_mut().ok_or_else(|| {
                    Gfn2Error::InvalidInput("Muon optimizer state missing".to_string())
                })?;
                m.config.lr = self.current_lr;
                m.set_fallback_lr(self.current_lr * self.config.muon_fallback_scale);
                m.step(&mut self.calc.weights, grads, None)?;
            }
        }
        Ok(())
    }

    /// One training epoch with PER-ITEM stepping (the official NN-xTB
    /// training uses batch size 1): each reaction and each zero-force
    /// structure produces its own gradient and optimizer step, in a
    /// deterministic per-epoch shuffled order. Returns the mean per-item
    /// losses of the epoch (evaluated before each item's step).
    /// Compute one item against the CURRENT weights, without touching
    /// trainer state: all state updates come back in the [`ItemOutput`] for
    /// the caller to merge in item order. Safe to call concurrently.
    /// Human-readable identity of a training item, for the outlier log — an
    /// exclusion has to name what it dropped or it hides the cause.
    fn item_label(&self, item: Item) -> String {
        match item {
            Item::Reaction(r) => format!("reaction {:?}", self.dataset.reactions[r].name),
            Item::Force(idx) => format!("force {:?}", self.structures[idx].name),
            Item::Freq(idx) => format!("frequency {:?}", self.structures[idx].name),
            Item::Excitation(idx) => {
                format!("excitation {:?}", self.structures[idx].name)
            }
        }
    }

    fn run_item(&self, item: Item) -> ItemRun {
        let n_params = self.calc.weights.len();
        let item_start = std::time::Instant::now();
        let mut scope = ItemScope::new(self);
        let mut grads: Vec<Option<Matrix>> = vec![None; n_params];
        let mut item_loss_e: Option<f64> = None;
        let mut item_loss_f: Option<f64> = None;
        let mut item_loss_q: Option<f64> = None;
        let mut item_loss_x: Option<f64> = None;
        let mut item_sat = 0.0_f64;
        let outcome: Result<()> = (|| {
            match item {
                Item::Reaction(r) => {
                    let species = self.dataset.reactions[r].species.clone();
                    let ref_kcal = self.dataset.reactions[r].energy_kcal;
                    let weight = self.dataset.reactions[r].weight;
                    let mut comps: Vec<(usize, f64, StructureComputation)> = Vec::new();
                    let mut delta = 0.0;
                    for (name, coeff) in &species {
                        let idx = self.structure_index[name];
                        let comp = scope.compute_structure(idx, true)?;
                        item_sat = item_sat.max(head_saturation(&comp.eval));
                        delta += coeff * comp.energy;
                        comps.push((idx, *coeff, comp));
                    }
                    // `scale` puts the residual in units of its subset's own
                    // energy scale (see `EnergyNormalization`). It multiplies
                    // the residual, so it enters the gradient TWICE: once
                    // through `resid_n` and once through
                    // `d resid_n / d delta = scale * HARTREE_TO_KCAL`.
                    let scale = self.energy_scales[r];
                    let resid = delta * HARTREE_TO_KCAL - ref_kcal;
                    let resid_n = resid * scale;
                    let lq = self.norm_energy * self.config.w_energy * weight * resid_n * resid_n;
                    let (lh, hw) = huber_from_quadratic(lq, self.config.huber_delta);
                    item_loss_e = Some(lh);
                    let base_scale = hw
                        * self.norm_energy
                        * self.config.w_energy
                        * 2.0
                        * weight
                        * resid_n
                        * scale
                        * HARTREE_TO_KCAL;
                    for (_, coeff, comp) in &comps {
                        self.accumulate_param_grads(comp, base_scale * coeff, &mut grads)?;
                    }
                }
                Item::Force(idx) => {
                    let comp = scope.compute_structure(idx, true)?;
                    item_sat = item_sat.max(head_saturation(&comp.eval));
                    let w_s = self.structures[idx].zero_force_weight.unwrap_or(1.0);
                    let n3 = (3 * self.structures[idx].natoms) as f64;
                    let (system, options) = {
                        let rec = &self.structures[idx];
                        (rec.system.clone(), scope.options_for(rec))
                    };
                    let forces = self.calc.gradient_with_head_gradients(
                        &system,
                        &options,
                        &comp.eval,
                        &self.grad_options(&options),
                        &comp.head_grads,
                    )?;
                    // Residual against the reference GRADIENT (zero for a
                    // `zero_force` equilibrium record).
                    let residual = self.gradient_residual(idx, &forces)?;
                    let sq: f64 = residual.iter().map(|f| f.norm2()).sum();
                    let lq = self.norm_force * self.config.w_force * w_s * sq / n3;
                    let (lh, hw) = huber_from_quadratic(lq, self.config.huber_delta);
                    item_loss_f = Some(lh);
                    // adjoint direction w = dL/dG = 2 c_F w_f w_s (G - G_ref) / (3N),
                    // times the Huber weight (the linear branch rescales the
                    // whole direction, it does not rotate it).
                    let coeff = hw * self.norm_force * self.config.w_force * 2.0 * w_s / n3;
                    let wvec: Vec<Vec3> = residual.iter().map(|f| *f * coeff).collect();
                    let wnorm: f64 = wvec.iter().map(|v| v.norm2()).sum::<f64>().sqrt();
                    if wnorm >= 1.0e-14 {
                        let n_params = grads.len();
                        // The double FD: two displaced SCCs plus two frozen
                        // head-gradient evaluations. Kept as the verification
                        // reference, the out-of-domain fallback, and - for now
                        // - the faster route.
                        // Seed the displaced SCCs from the REFERENCE evaluation
                        // that was just converged, not from `options`' warm
                        // start (the same structure's charges from the PREVIOUS
                        // epoch, at different network parameters).
                        //
                        // Speed is the smaller half of it. The bigger half is
                        // that GFN2's SCC equations admit MULTIPLE
                        // self-consistent solutions for some references - this
                        // project has measured basins 0.38 Eh apart on
                        // mindless05 - and the starting guess is what picks the
                        // basin. A stale guess can drop a displaced point into
                        // a different basin than the reference, and the finite
                        // difference then measures the gap between two
                        // solutions instead of a derivative. Seeding from the
                        // reference, which is `tau` away in geometry and
                        // IDENTICAL in parameters, keeps both displaced points
                        // in the reference's basin by construction.
                        let displaced_options = {
                            let mut o = options.clone();
                            o.initial_atomic_charges =
                                Some(comp.eval.electronic.atomic_charges.clone());
                            o.initial_shell_charges =
                                Some(comp.eval.electronic.shell_charges.clone());
                            o
                        };
                        let double_fd = |acc: &mut [Option<Matrix>]| -> Result<()> {
                            let tau = self.config.force_tau / wnorm;
                            for (sign, tau_signed) in [(1.0, tau), (-1.0, -tau)] {
                                let displaced_atoms: Vec<Atom> = system
                                    .atoms
                                    .iter()
                                    .zip(wvec.iter())
                                    .map(|(a, w)| Atom {
                                        z: a.z,
                                        position: a.position + *w * tau_signed,
                                    })
                                    .collect();
                                let displaced = PeriodicSystem::new(displaced_atoms, None);
                                let d_eval = self.calc.evaluate(
                                    &displaced,
                                    &self.template,
                                    &displaced_options,
                                )?;
                                if !d_eval.electronic.converged {
                                    return Err(Gfn2Error::InvalidInput(format!(
                                        "force-loss displaced SCC did not converge for \
                                         structure index {idx}"
                                    )));
                                }
                                let d_grads = crate::nn::param_grad::frozen_energy_head_gradients(
                                    &displaced,
                                    &self.calc.base,
                                    &self.template,
                                    &displaced_options,
                                    &d_eval.electronic,
                                    &self.calc.schema,
                                    &d_eval.head_outputs,
                                    &self.calc.scales,
                                    self.config.head_grad_step,
                                )?;
                                let d_comp = StructureComputation {
                                    energy: d_eval.electronic.total_free,
                                    eval: d_eval,
                                    head_grads: d_grads,
                                };
                                // The loss is built from the GRADIENT
                                // G = dE/dR (not the force -G), so
                                // <w, G> = d/dtau E(R+tau w) and
                                // grad_theta <w, G> =
                                //   +[dEdtheta(+) - dEdtheta(-)] / (2 tau).
                                self.accumulate_param_grads(&d_comp, sign / (2.0 * tau), acc)?;
                            }
                            Ok(())
                        };
                        // The exact contraction: no displaced SCC, no O(tau^2)
                        // truncation. Outside its domain it ERRORS rather than
                        // returning a wrong answer, and the error names what
                        // is missing - so do not restate the domain here, in
                        // prose that goes stale the moment the domain grows
                        // (this comment said "closed shell" for a release
                        // after the open-shell adjoint landed).
                        let analytic = |acc: &mut [Option<Matrix>]| -> Result<()> {
                            crate::nn::force_adjoint::accumulate_force_adjoint_param_grads(
                                &self.calc,
                                &system,
                                &options,
                                &comp.eval,
                                &comp.head_grads,
                                &wvec,
                                1.0,
                                acc,
                            )
                        };
                        // SELF-VERIFYING switch, the same shape the frequency
                        // Hessian uses - plus a cost decision, because the
                        // exact route is currently the SLOWER one and a bare
                        // "is it right?" test would happily adopt a
                        // regression. The first force item of a run computes
                        // both (which the verification needs anyway), times
                        // them, and caches the decision.
                        if !self.config.analytic_force_adjoint {
                            double_fd(&mut grads)?;
                        } else {
                            match FORCE_ANALYTIC_STATE.load(Ordering::Relaxed) {
                                FORCE_ANALYTIC_OK => {
                                    let mut scratch: Vec<Option<Matrix>> = vec![None; n_params];
                                    match analytic(&mut scratch) {
                                        Ok(()) => merge_param_grads(&mut grads, scratch),
                                        // PER-STRUCTURE fallback: an
                                        // out-of-domain structure must not
                                        // disable the fast path for the rest.
                                        Err(err) => {
                                            if !FORCE_ITEM_FALLBACK_WARNED
                                                .swap(true, Ordering::Relaxed)
                                            {
                                                eprintln!(
                                                    "nn_train: some force structures are \
                                                     outside the analytic force adjoint's \
                                                     domain; those items use the double finite \
                                                     difference while the rest stay analytic. \
                                                     Each such structure is named once, with \
                                                     the reason, in the epoch log."
                                                );
                                            }
                                            scope.note_fallback(
                                                &FORCE_FALLBACK_REPORTED,
                                                "analytic force adjoint",
                                                idx,
                                                &err,
                                            );
                                            double_fd(&mut grads)?;
                                        }
                                    }
                                }
                                FORCE_ANALYTIC_FALLBACK => double_fd(&mut grads)?,
                                _ => {
                                    let t0 = std::time::Instant::now();
                                    let mut reference: Vec<Option<Matrix>> = vec![None; n_params];
                                    double_fd(&mut reference)?;
                                    let t_fd = t0.elapsed().as_secs_f64();
                                    let t1 = std::time::Instant::now();
                                    let mut candidate: Vec<Option<Matrix>> = vec![None; n_params];
                                    match analytic(&mut candidate) {
                                        Ok(()) => {
                                            let t_an = t1.elapsed().as_secs_f64();
                                            let (diff, scale) =
                                                param_grad_max_difference(&candidate, &reference);
                                            // The double FD carries its own
                                            // O(tau^2) truncation, so the gate
                                            // is relative and generous; a
                                            // missing block is orders out, not
                                            // percent.
                                            let tol = (1.0e-3 * scale).max(1.0e-12);
                                            if diff > tol {
                                                FORCE_ANALYTIC_STATE.store(
                                                    FORCE_ANALYTIC_FALLBACK,
                                                    Ordering::Relaxed,
                                                );
                                                eprintln!(
                                                    "warning: the analytic force adjoint \
                                                     disagrees with the double finite \
                                                     difference by {diff:.3e} (scale \
                                                     {scale:.3e}, tolerance {tol:.3e}) - \
                                                     falling back to the double FD force loss \
                                                     for this run. A head family's mixed block \
                                                     is incomplete; training stays correct."
                                                );
                                                merge_param_grads(&mut grads, reference);
                                            } else if t_an >= t_fd {
                                                FORCE_ANALYTIC_STATE.store(
                                                    FORCE_ANALYTIC_FALLBACK,
                                                    Ordering::Relaxed,
                                                );
                                                eprintln!(
                                                    "nn_train: the analytic force adjoint \
                                                     VERIFIED (max diff {diff:.3e} on a scale \
                                                     of {scale:.3e}) but costs {t_an:.3} s \
                                                     against the double FD's {t_fd:.3} s - \
                                                     keeping the finite difference for this \
                                                     run."
                                                );
                                                merge_param_grads(&mut grads, reference);
                                            } else {
                                                FORCE_ANALYTIC_STATE
                                                    .store(FORCE_ANALYTIC_OK, Ordering::Relaxed);
                                                eprintln!(
                                                    "nn_train: force loss uses the EXACT \
                                                     analytic adjoint (verified against the \
                                                     double FD: max diff {diff:.3e} on a scale \
                                                     of {scale:.3e}; {t_an:.3} s vs \
                                                     {t_fd:.3} s)"
                                                );
                                                merge_param_grads(&mut grads, candidate);
                                            }
                                        }
                                        // Out of domain: says nothing about the
                                        // contraction, so leave the decision
                                        // UNKNOWN for a later in-domain item.
                                        Err(_) => merge_param_grads(&mut grads, reference),
                                    }
                                }
                            }
                        }
                    }
                }
                Item::Freq(idx) => {
                    let grad_scale = self.norm_freq * self.config.w_freq;
                    // The frequency adjoint is accumulated inside `freq_item`,
                    // but the Huber weight is only known once its loss is. A
                    // frequency item costs a semi-numerical Hessian, so it is
                    // evaluated ONCE into a local buffer and rescaled on
                    // merge rather than evaluated twice.
                    let mut local: Vec<Option<Matrix>> = vec![None; n_params];
                    let (raw, sat) = scope.freq_item(idx, grad_scale, Some(&mut local))?;
                    item_sat = item_sat.max(sat);
                    let lq = grad_scale * raw;
                    let (lh, hw) = huber_from_quadratic(lq, self.config.huber_delta);
                    item_loss_q = Some(lh);
                    for (acc, g) in grads.iter_mut().zip(local) {
                        let Some(g) = g else { continue };
                        match acc {
                            Some(existing) => {
                                for (e, v) in
                                    existing.as_mut_slice().iter_mut().zip(g.as_slice())
                                {
                                    *e += hw * *v;
                                }
                            }
                            None => {
                                let mut scaled = g;
                                for v in scaled.as_mut_slice() {
                                    *v *= hw;
                                }
                                *acc = Some(scaled);
                            }
                        }
                    }
                }
                Item::Excitation(idx) => {
                    // Same one-evaluation-then-rescale shape as `Item::Freq`:
                    // the Huber weight is only known once the item's loss is,
                    // and an excitation adjoint is far too expensive to compute
                    // twice.
                    let grad_scale = self.norm_excitation * self.config.w_excitation;
                    let mut local: Vec<Option<Matrix>> = vec![None; n_params];
                    let (raw, sat) = scope.excitation_item(idx, grad_scale, Some(&mut local))?;
                    item_sat = item_sat.max(sat);
                    let lq = grad_scale * raw;
                    let (lh, hw) = huber_from_quadratic(lq, self.config.huber_delta);
                    item_loss_x = Some(lh);
                    for (acc, g) in grads.iter_mut().zip(local) {
                        let Some(g) = g else { continue };
                        match acc {
                            Some(existing) => {
                                for (e, v) in
                                    existing.as_mut_slice().iter_mut().zip(g.as_slice())
                                {
                                    *e += hw * *v;
                                }
                            }
                            None => {
                                let mut scaled = g;
                                for v in scaled.as_mut_slice() {
                                    *v *= hw;
                                }
                                *acc = Some(scaled);
                            }
                        }
                    }
                }
            }
            Ok(())
        })();
        let secs = item_start.elapsed().as_secs_f64();
        if secs > 120.0 {
            // NAME the item. Without it the warning says only that something
            // took minutes, which is not actionable: on a 550-item epoch of
            // ~21 minutes, three unnamed slow items accounted for ~10 of those
            // minutes and there was no way to tell from the log which
            // structures they were, or even which KIND of item.
            scope.messages.push(format!(
                "slow item {} ({secs:.0} s)",
                self.item_label(item)
            ));
        }
        let mut out = Self::scope_output(scope);
        out.grads = grads;
        out.loss_e = item_loss_e;
        out.loss_f = item_loss_f;
        out.loss_q = item_loss_q;
        out.loss_x = item_loss_x;
        out.saturation = item_sat;
        ItemRun { outcome, out }
    }

    pub fn epoch(
        &mut self,
        epoch: usize,
        adamw: &mut AdamW,
        muon: &mut Option<Muon>,
    ) -> Result<EpochMetrics> {
        let n_params = self.calc.weights.len();
        let mut items: Vec<Item> = Vec::new();
        if self.config.w_energy > 0.0 {
            items.extend(self.train_reactions.iter().map(|&r| Item::Reaction(r)));
        }
        if self.config.w_force > 0.0 {
            items.extend(self.train_force.iter().map(|&i| Item::Force(i)));
        }
        if self.config.w_freq > 0.0 {
            let cap = self.config.freq_per_epoch;
            if cap == 0 || cap >= self.train_freq.len() {
                items.extend(self.train_freq.iter().map(|&i| Item::Freq(i)));
            } else {
                // Deterministic rotation: epoch k visits the k-th consecutive
                // window (mod n) of the train_freq list, so every structure is
                // visited every ceil(n / cap) epochs.
                let n = self.train_freq.len();
                let start = (epoch * cap) % n;
                items.extend(
                    (0..cap).map(|j| Item::Freq(self.train_freq[(start + j) % n])),
                );
            }
        }
        if self.config.w_excitation > 0.0 {
            let cap = self.config.excitation_per_epoch;
            if cap == 0 || cap >= self.train_excitation.len() {
                items.extend(self.train_excitation.iter().map(|&i| Item::Excitation(i)));
            } else {
                // Same deterministic rotation as the frequency pool.
                let n = self.train_excitation.len();
                let start = (epoch * cap) % n;
                items.extend(
                    (0..cap).map(|j| Item::Excitation(self.train_excitation[(start + j) % n])),
                );
            }
        }
        // Deterministic per-epoch order.
        let mut order_rng = crate::nn::rng::Pcg32::new(
            self.config.seed ^ (epoch as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15),
            11,
        );
        order_rng.shuffle(&mut items);

        let n_items = items.len();
        // A structure that failed LAST epoch stays marked so this epoch's
        // batch assembly skips it before paying the ladder; it is cleared
        // below only if it has not yet earned a quarantine. (Retrying a
        // hopeless structure every epoch is what turned one diverging entry
        // into 304 s per epoch.)
        let previously_failed: Vec<usize> = self.failed_structures.iter().copied().collect();
        for idx in previously_failed {
            let streak = self.failed_streak.entry(idx).or_insert(0);
            *streak += 1;
            if *streak >= QUARANTINE_AFTER_EPOCHS && self.quarantined.insert(idx) {
                eprintln!(
                    "nn_train: quarantining structure {:?} for the rest of the run - its SCC \
                     ladder failed in {QUARANTINE_AFTER_EPOCHS} consecutive epochs. Every item \
                     touching it is skipped from now on; fix or remove the reference rather \
                     than paying for it each epoch.",
                    self.structures[idx].name
                );
            }
        }
        // Structures that succeeded last epoch lose their streak.
        let failed_now: std::collections::HashSet<usize> =
            self.failed_structures.iter().copied().collect();
        self.failed_streak.retain(|idx, _| failed_now.contains(idx));
        self.failed_structures.clear();
        for &idx in &self.quarantined {
            self.failed_structures.insert(idx);
        }
        let mut saturation = 0.0_f64;
        let mut loss_e_sum = 0.0;
        let mut n_e = 0usize;
        let mut loss_f_sum = 0.0;
        let mut n_f = 0usize;
        let mut loss_q_sum = 0.0;
        let mut n_q = 0usize;
        let mut loss_x_sum = 0.0;
        let mut n_x = 0usize;
        let mut skipped = 0usize;
        let mut outliers = 0usize;
        let mut epoch_messages: Vec<String> = Vec::new();
        let batch_size = self.config.batch_size.max(1);
        for chunk in items.chunks(batch_size) {
            // Skip items touching a structure whose full ladder already
            // failed this epoch (bounded epoch time; retried next epoch).
            // The check runs at batch assembly: failures INSIDE a batch are
            // only visible to later batches, so at most `batch_size` items
            // can each pay the full ladder for one bad structure.
            let active: Vec<Item> = chunk
                .iter()
                .copied()
                .filter(|&item| {
                    let precheck_failed = match item {
                        Item::Reaction(r) => self.dataset.reactions[r].species.iter().any(
                            |(name, _)| {
                                self.failed_structures
                                    .contains(&self.structure_index[name])
                            },
                        ),
                        Item::Force(idx) | Item::Freq(idx) | Item::Excitation(idx) => {
                            self.failed_structures.contains(&idx)
                        }
                    };
                    if precheck_failed {
                        skipped += 1;
                    }
                    !precheck_failed
                })
                .collect();
            if active.is_empty() {
                continue;
            }
            // Evaluate the batch's items — concurrently for a real batch —
            // then reduce in ITEM ORDER so the run is deterministic
            // regardless of thread completion order.
            let runs: Vec<ItemRun> = if active.len() == 1 {
                vec![self.run_item(active[0])]
            } else {
                use rayon::prelude::*;
                active.par_iter().map(|&item| self.run_item(item)).collect()
            };
            let mut grads: Vec<Option<Matrix>> = vec![None; n_params];
            let mut n_ok = 0usize;
            for (&item, run) in active.iter().zip(runs) {
                let ItemRun { outcome, out } = run;
                for m in out.messages {
                    eprintln!("epoch {epoch}: {m}");
                    epoch_messages.push(m);
                }
                for (k, v) in out.warm {
                    self.warm_charges.insert(k, v);
                }
                for (k, v) in out.rung {
                    self.scc_rung.insert(k, v);
                }
                for idx in out.failed {
                    self.failed_structures.insert(idx);
                }
                match outcome {
                    Ok(()) => {
                        // Outlier quarantine, applied BEFORE anything from
                        // this item enters the epoch's loss average or its
                        // gradient. Same per-epoch semantics as the SCC
                        // ladder failures: dropped now, retried next epoch.
                        let item_loss = out.loss_e.unwrap_or(0.0)
                            + out.loss_f.unwrap_or(0.0)
                            + out.loss_q.unwrap_or(0.0)
                            + out.loss_x.unwrap_or(0.0);
                        let cap = self.config.max_sample_loss;
                        let over_cap = self.prenormalized
                            && cap.is_finite()
                            && cap > 0.0
                            && item_loss > cap;
                        if !item_loss.is_finite() || over_cap {
                            skipped += 1;
                            outliers += 1;
                            saturation = saturation.max(out.saturation);
                            eprintln!(
                                "epoch {epoch}: dropping outlier item {} (loss {:.3e} > {:.3e}); \
                                 an outlier this large usually means a bad reference or a \
                                 garbage SCC fixed point, not a hard sample",
                                self.item_label(item),
                                item_loss,
                                cap
                            );
                            continue;
                        }
                        saturation = saturation.max(out.saturation);
                        if let Some(l) = out.loss_e {
                            loss_e_sum += l;
                            n_e += 1;
                        }
                        if let Some(l) = out.loss_f {
                            loss_f_sum += l;
                            n_f += 1;
                        }
                        if let Some(l) = out.loss_q {
                            loss_q_sum += l;
                            n_q += 1;
                        }
                        if let Some(l) = out.loss_x {
                            loss_x_sum += l;
                            n_x += 1;
                        }
                        for (acc, g) in grads.iter_mut().zip(out.grads) {
                            if let Some(g) = g {
                                match acc {
                                    Some(existing) => {
                                        for (e, v) in existing
                                            .as_mut_slice()
                                            .iter_mut()
                                            .zip(g.as_slice())
                                        {
                                            *e += *v;
                                        }
                                    }
                                    None => *acc = Some(g),
                                }
                            }
                        }
                        n_ok += 1;
                    }
                    Err(e) => {
                        skipped += 1;
                        let msg = e.to_string();
                        eprintln!("epoch {epoch}: skipping item after error: {msg}");
                        if msg.contains("saturated its shift bound") {
                            // RATE-LIMITED like the epoch-end guard: hard head
                            // saturation is a property of the converged
                            // weights, and an unconditional halving per skip
                            // collapsed a full run's learning rate to the
                            // floor (one hard-saturating structure fired it
                            // every epoch). One backoff per cooldown window,
                            // and never below `min_lr`.
                            let fire = match self.last_saturation_backoff {
                                None => true,
                                Some((last_epoch, _)) => {
                                    epoch >= last_epoch + self.config.saturation_backoff_cooldown
                                }
                            };
                            if fire {
                                self.current_lr = (self.current_lr
                                    * self.config.saturation_backoff)
                                    .max(self.config.min_lr);
                                self.last_saturation_backoff = Some((epoch, 1.0));
                                eprintln!(
                                    "epoch {epoch}: saturation backoff -> lr {:.3e}",
                                    self.current_lr
                                );
                            }
                        }
                    }
                }
            }
            if n_ok > 0 {
                // Mini-batch convention: the step uses the MEAN of the item
                // gradients, so the per-item gradient scale (and thus a given
                // learning rate) transfers between batch sizes. n_ok == 1
                // divides by one and reproduces per-item stepping exactly.
                if n_ok > 1 {
                    let inv = 1.0 / n_ok as f64;
                    for g in grads.iter_mut().flatten() {
                        for v in g.as_mut_slice() {
                            *v *= inv;
                        }
                    }
                }
                self.apply_step(&mut grads, adamw, muon)?;
            }
        }
        if skipped * 2 > n_items.max(1) {
            return Err(Gfn2Error::InvalidInput(format!(
                "epoch {epoch}: {skipped}/{n_items} items skipped - training is unhealthy \
                 (saturation runaway or widespread SCC failure)"
            )));
        }
        // Proactive saturation guard: back off BEFORE the clamp bound is hit,
        // but RATE-LIMITED (see `TrainConfig::saturation_backoff_cooldown`).
        // A smaller step can only help while saturation is still growing; once
        // it has settled above the guard, the clamp bound — not the step size
        // — is the binding constraint, and halving the learning rate every
        // epoch just kills the run.
        if saturation > self.config.saturation_guard {
            let fire = match self.last_saturation_backoff {
                None => true,
                Some((last_epoch, last_saturation)) => {
                    epoch >= last_epoch + self.config.saturation_backoff_cooldown
                        && saturation > last_saturation + 1.0e-3
                }
            };
            if fire {
                self.current_lr =
                    (self.current_lr * self.config.saturation_backoff).max(self.config.min_lr);
                self.last_saturation_backoff = Some((epoch, saturation));
                eprintln!(
                    "epoch {epoch}: saturation {saturation:.3} > guard {:.3} and rising, \
                     lr -> {:.3e}",
                    self.config.saturation_guard, self.current_lr
                );
            } else {
                eprintln!(
                    "epoch {epoch}: saturation {saturation:.3} > guard {:.3} but not rising; \
                     holding lr {:.3e} (the head clamp bound, not the step size, is the \
                     binding constraint here)",
                    self.config.saturation_guard, self.current_lr
                );
            }
        }
        let loss_e = if n_e > 0 { loss_e_sum / n_e as f64 } else { 0.0 };
        let loss_f = if n_f > 0 { loss_f_sum / n_f as f64 } else { 0.0 };
        let loss_q = if n_q > 0 { loss_q_sum / n_q as f64 } else { 0.0 };
        let loss_x = if n_x > 0 { loss_x_sum / n_x as f64 } else { 0.0 };
        let loss_total = loss_e + loss_f + loss_q + loss_x;

        // ---- plateau scheduler ------------------------------------------
        if loss_total < self.best_loss - 1.0e-12 {
            self.best_loss = loss_total;
            self.plateau_counter = 0;
        } else {
            self.plateau_counter += 1;
            if self.plateau_counter > self.config.plateau_patience {
                self.current_lr =
                    (self.current_lr * self.config.plateau_factor).max(self.config.min_lr);
                self.plateau_counter = 0;
            }
        }

        Ok(EpochMetrics {
            epoch,
            lr: self.current_lr,
            loss_total,
            loss_energy: loss_e,
            loss_force: loss_f,
            loss_freq: loss_q,
            loss_excitation: loss_x,
            saturation_fraction: saturation,
            skipped_items: skipped,
            outlier_items: outliers,
            quarantined_structures: self.quarantined.len(),
            messages: epoch_messages,
        })
    }

    /// Held-out metrics at the current parameters (no gradients). Structure
    /// evaluations run CONCURRENTLY (the weights are fixed, every evaluation
    /// is independent); metrics are reduced in id order, so the result is
    /// deterministic.
    pub fn holdout_metrics(&mut self) -> Result<HoldoutMetrics> {
        use rayon::prelude::*;
        let reactions = self.holdout_reactions.clone();
        let unique = self.unique_species_indices(&reactions);
        let (cache, _sat, _failed) = self.parallel_energies(&unique)?;
        let mut abs_sum = 0.0;
        let mut sq_sum = 0.0;
        let mut n_r = 0usize;
        for &r in &reactions {
            let reaction = &self.dataset.reactions[r];
            let mut delta = 0.0;
            let mut ok = true;
            for (name, coeff) in &reaction.species {
                match cache.get(&self.structure_index[name]) {
                    Some(e) => delta += coeff * e,
                    None => {
                        ok = false;
                        break;
                    }
                }
            }
            if !ok {
                continue;
            }
            // DELIBERATELY unscaled: this is the reported holdout MAE in
            // kcal/mol, a physical quantity that must stay comparable across
            // runs and against published benchmarks. `energy_normalization`
            // changes what the LOSS weighs, never what the metric measures.
            let resid = delta * HARTREE_TO_KCAL - reaction.energy_kcal;
            abs_sum += resid.abs();
            sq_sum += resid * resid;
            n_r += 1;
        }
        if n_r < reactions.len() {
            eprintln!(
                "warning: holdout evaluated {n_r}/{} reactions (skips carry \
                 unevaluable species)",
                reactions.len()
            );
        }
        let mut force_sq = 0.0;
        let mut force_n = 0.0;
        let force_ids = self.holdout_force.clone();
        {
            let runs: Vec<Result<(f64, f64, ItemOutput)>> = force_ids
                .par_iter()
                .map(|&idx| {
                    let mut scope = ItemScope::new(self);
                    let result = (|| {
                        let comp = scope.compute_structure(idx, true)?;
                        let (system, options) = {
                            let r = &self.structures[idx];
                            (r.system.clone(), scope.options_for(r))
                        };
                        let forces = self.calc.gradient_with_head_gradients(
                            &system,
                            &options,
                            &comp.eval,
                            &self.grad_options(&options),
                            &comp.head_grads,
                        )?;
                        let residual = self.gradient_residual(idx, &forces)?;
                        Ok((
                            residual.iter().map(|f| f.norm2()).sum::<f64>(),
                            (3 * self.structures[idx].natoms) as f64,
                        ))
                    })();
                    let out = Self::scope_output(scope);
                    result.map(|(sq, n3)| (sq, n3, out))
                })
                .collect();
            for run in runs {
                match run {
                    Ok((sq, n3, out)) => {
                        self.absorb_scope(out);
                        force_sq += sq;
                        force_n += n3;
                    }
                    Err(e) => eprintln!("warning: holdout force item skipped: {e}"),
                }
            }
        }
        let mut freq_sq = 0.0;
        let mut freq_n = 0usize;
        // Same cap rationale as the training epoch: a held-out frequency
        // structure costs a full semi-numerical Hessian, so with
        // `freq_per_epoch` active the metric is computed over a deterministic
        // subset (reported honestly via `n_freq_structures`).
        let mut freq_ids = self.holdout_freq.clone();
        if self.config.freq_per_epoch > 0 && freq_ids.len() > self.config.freq_per_epoch.max(32)
        {
            freq_ids.truncate(self.config.freq_per_epoch.max(32));
        }
        {
            let runs: Vec<Result<(f64, usize, ItemOutput)>> = freq_ids
                .par_iter()
                .map(|&idx| {
                    let scope = ItemScope::new(self);
                    let result = (|| {
                        // Borrowed, not cloned: this runs once per held-out
                        // frequency structure on every epoch and only the
                        // reference list is read. `holdout_freq` is built by
                        // filtering on `freq_reference.is_some()`, so `None`
                        // cannot happen - but report it like the other item
                        // failures in this loop instead of panicking a rayon
                        // worker and taking the whole run down with it.
                        let refs = self.structures[idx]
                            .freq_reference
                            .as_ref()
                            .map(|(refs, _)| refs.as_slice())
                            .ok_or_else(|| {
                                Gfn2Error::InvalidInput(format!(
                                    "holdout structure {:?}: frequency references missing",
                                    self.structures[idx].name
                                ))
                            })?;
                        let (system, options) = {
                            let r = &self.structures[idx];
                            (r.system.clone(), scope.options_for(r))
                        };
                        let (hessian, _asym) = self.calc.hessian_fd_of_exact_gradient(
                            &system,
                            &self.template,
                            &options,
                            &self.grad_options(&options),
                            self.config.freq_hessian_step,
                            &crate::nn::calculator::NnFallbackPolicy::off(),
                        )?;
                        let modes =
                            crate::nn::freq_modes::vibrational_modes(&system, &hessian)?;
                        if modes.frequencies_cm.len() != refs.len() {
                            return Err(Gfn2Error::InvalidInput(format!(
                                "holdout structure {:?}: mode/reference count mismatch",
                                self.structures[idx].name
                            )));
                        }
                        let mut sq = 0.0;
                        for (i, &r) in refs.iter().enumerate() {
                            let d = modes.frequencies_cm[i] - r;
                            sq += d * d;
                        }
                        Ok((sq, refs.len()))
                    })();
                    let out = Self::scope_output(scope);
                    result.map(|(sq, n)| (sq, n, out))
                })
                .collect();
            for run in runs {
                match run {
                    Ok((sq, n, out)) => {
                        self.absorb_scope(out);
                        freq_sq += sq;
                        freq_n += n;
                    }
                    Err(e) => eprintln!("warning: holdout frequency item skipped: {e}"),
                }
            }
        }
        // Held-out excitation metric. GATED on the weight, unlike the frequency
        // one — see the `HoldoutMetrics::n_excitation_structures` doc for why.
        let mut excitation_sq = 0.0;
        let mut excitation_n = 0usize;
        let mut excitation_ids: Vec<usize> = Vec::new();
        if self.config.w_excitation > 0.0 {
            excitation_ids = self.holdout_excitation.clone();
            if self.config.excitation_per_epoch > 0
                && excitation_ids.len() > self.config.excitation_per_epoch.max(32)
            {
                excitation_ids.truncate(self.config.excitation_per_epoch.max(32));
            }
            let runs: Vec<Result<(f64, usize, ItemOutput)>> = excitation_ids
                .par_iter()
                .map(|&idx| {
                    let mut scope = ItemScope::new(self);
                    let result = (|| {
                        // References borrowed, not cloned: only the list is
                        // read. `holdout_excitation` is built by filtering on
                        // `excitation_reference.is_some()`, so `None` cannot
                        // happen — reported like the other item failures rather
                        // than panicking a rayon worker.
                        let refs = self.structures[idx]
                            .excitation_reference
                            .as_ref()
                            .map(|(refs, _)| refs.clone())
                            .ok_or_else(|| {
                                Gfn2Error::InvalidInput(format!(
                                    "holdout structure {:?}: excitation references missing",
                                    self.structures[idx].name
                                ))
                            })?;
                        let comp = scope.compute_structure(idx, false)?;
                        let system = self.structures[idx].system.clone();
                        let solved = self.calc.tda(
                            &system,
                            &comp.eval,
                            excitation_tda_options(refs.len()),
                        )?;
                        if !solved.converged || solved.states.len() < refs.len() {
                            return Err(Gfn2Error::InvalidInput(format!(
                                "holdout structure {:?}: TDA root/reference mismatch",
                                self.structures[idx].name
                            )));
                        }
                        let mut sq = 0.0;
                        for (k, &r) in refs.iter().enumerate() {
                            // Reported in eV, the unit the references are
                            // written in and the one a reader can judge.
                            let d = (solved.states[k].excitation_energy - r)
                                * crate::system::HARTREE_TO_EV;
                            sq += d * d;
                        }
                        Ok((sq, refs.len()))
                    })();
                    let out = Self::scope_output(scope);
                    result.map(|(sq, n)| (sq, n, out))
                })
                .collect();
            for run in runs {
                match run {
                    Ok((sq, n, out)) => {
                        self.absorb_scope(out);
                        excitation_sq += sq;
                        excitation_n += n;
                    }
                    Err(e) => eprintln!("warning: holdout excitation item skipped: {e}"),
                }
            }
        }
        Ok(HoldoutMetrics {
            n_reactions: n_r,
            energy_mae_kcal: if n_r > 0 { abs_sum / n_r as f64 } else { 0.0 },
            energy_rms_kcal: if n_r > 0 {
                (sq_sum / n_r as f64).sqrt()
            } else {
                0.0
            },
            n_force_structures: force_ids.len(),
            force_rms: if force_n > 0.0 {
                (force_sq / force_n).sqrt()
            } else {
                0.0
            },
            n_freq_structures: freq_ids.len(),
            freq_rms_cm: if freq_n > 0 {
                (freq_sq / freq_n as f64).sqrt()
            } else {
                0.0
            },
            n_excitation_structures: excitation_ids.len(),
            excitation_rms_ev: if excitation_n > 0 {
                (excitation_sq / excitation_n as f64).sqrt()
            } else {
                0.0
            },
        })
    }

    pub fn make_optimizers(&self) -> (AdamW, Option<Muon>) {
        let adamw = AdamW::new(
            AdamWConfig {
                lr: self.config.lr,
                weight_decay: self.config.weight_decay,
                ..AdamWConfig::default()
            },
            &self.calc.weights,
        );
        let muon = if self.config.optimizer == OptimizerKind::Muon {
            Some(Muon::new(
                MuonConfig {
                    lr: self.config.lr,
                    weight_decay: self.config.weight_decay,
                    fallback: AdamWConfig {
                        lr: self.config.lr * 0.05,
                        weight_decay: self.config.weight_decay,
                        ..AdamWConfig::default()
                    },
                    ..MuonConfig::default()
                },
                &self.calc.weights,
                Muon::default_selector,
            ))
        } else {
            None
        };
        (adamw, muon)
    }

    pub fn stopped(&self) -> bool {
        self.current_lr < self.config.min_lr
    }
}

fn head_saturation(eval: &NnEvaluation) -> f64 {
    let mut m = 0.0_f64;
    for (_, v) in eval.head_outputs.iter() {
        for &x in v.as_slice() {
            m = m.max(x.abs());
        }
    }
    m / crate::nn::heads::SHIFT_LIMIT
}

/// Proportional per-pool quotas for [`TrainConfig::max_train_items`]: ideal
/// `cap * w_i / sum(w)` targets rounded and clamped to the pool sizes, with
/// the drift settled deterministically (grow the first pool with headroom /
/// shrink the pool furthest above its ideal share) so the quotas sum to
/// exactly `min(cap, total)`.
///
/// A pool passed with weight `0` and size `0` is inert: it takes no share out
/// of `wsum`, can never be grown (`q[i] < sizes[i]` is false) and can never be
/// shrunk (the `q[i] > 0` guard), so the remaining pools get exactly the
/// quotas they would have got without it. That is what lets the excitation
/// pool join this split without moving a single existing run's numbers.
fn ratio_quotas(cap: usize, sizes: [usize; 4], weights: [f64; 4]) -> [usize; 4] {
    let n = sizes.len();
    let total: usize = sizes.iter().sum();
    if cap >= total {
        return sizes;
    }
    let wsum: f64 = weights.iter().sum();
    let mut q = [0usize; 4];
    for i in 0..n {
        q[i] = (((cap as f64) * weights[i] / wsum).round() as usize).min(sizes[i]);
    }
    loop {
        let s: usize = q.iter().sum();
        if s == cap {
            break;
        }
        if s < cap {
            let Some(i) = (0..n).find(|&i| q[i] < sizes[i]) else {
                break;
            };
            q[i] += 1;
        } else {
            let mut worst = 0;
            let mut worst_excess = f64::MIN;
            for i in 0..n {
                let excess = q[i] as f64 - (cap as f64) * weights[i] / wsum;
                if q[i] > 0 && excess > worst_excess {
                    worst = i;
                    worst_excess = excess;
                }
            }
            q[worst] -= 1;
        }
    }
    q
}

/// Deterministically take `target` items from an already seed-shuffled pool:
/// a first pass keeps items that extend the pool's ELEMENT coverage (so the
/// reduced pool still touches every element the full pool does), then the
/// remainder fills in shuffled order.
fn stratified_take<F>(pool: &[usize], target: usize, elems_of: F) -> Vec<usize>
where
    F: Fn(usize) -> std::collections::BTreeSet<u8>,
{
    if pool.len() <= target {
        return pool.to_vec();
    }
    let full: std::collections::BTreeSet<u8> = pool.iter().flat_map(|&id| elems_of(id)).collect();
    let mut chosen = Vec::with_capacity(target);
    let mut used = vec![false; pool.len()];
    let mut covered = std::collections::BTreeSet::new();
    for (k, &id) in pool.iter().enumerate() {
        if chosen.len() >= target || covered.len() == full.len() {
            break;
        }
        let es = elems_of(id);
        if es.iter().any(|e| !covered.contains(e)) {
            covered.extend(es.iter().copied());
            chosen.push(id);
            used[k] = true;
        }
    }
    for (k, &id) in pool.iter().enumerate() {
        if chosen.len() >= target {
            break;
        }
        if !used[k] {
            chosen.push(id);
        }
    }
    chosen
}

/// Huber transform of an already-assembled QUADRATIC loss term.
///
/// The standard Huber loss is quadratic in the residual up to `delta` and
/// linear beyond it, which bounds each sample's gradient influence instead of
/// discarding the sample. Applying it to `lq = c r^2` rather than to `r`
/// directly is what makes it usable across all three loss terms at once: the
/// three residuals live in different physical units (kcal/mol, Eh/bohr,
/// cm^-1) but `sqrt(lq)` is in the SAME normalized units for all of them
/// (pre-normalization puts a healthy term near 10, so `sqrt(lq) ~ 3`).
///
/// Returns `(huber_loss, gradient_weight)`. Because
/// `d/dtheta huber(sqrt(lq)) = w * d lq / d theta` with
/// `w = min(1, delta / sqrt(lq))`, every adjoint in this file needs exactly
/// one extra scalar factor — the chain rule for the linear branch collapses
/// onto the quadratic one.
fn huber_from_quadratic(lq: f64, delta: f64) -> (f64, f64) {
    if !(delta.is_finite() && delta > 0.0) || !lq.is_finite() || lq <= 0.0 {
        return (lq, 1.0);
    }
    let r = lq.sqrt();
    if r <= delta {
        return (lq, 1.0);
    }
    let w = delta / r;
    // lq w (2 - w) = 2 delta r - delta^2, the linear branch.
    (lq * w * (2.0 - w), w)
}

/// TDA settings of the excitation loss for a record asking for `n_states`
/// roots.
///
/// `n_states` follows the record rather than a config knob: root `k` is
/// compared against reference `k`, so solving for more roots than the record
/// pins would be pure cost. The Davidson tolerance is deliberately much
/// tighter than [`crate::TdaOptions::default`]'s 1e-5: the SAME value is the
/// floor of the generalized eigensolve inside every frozen-amplitude probe
/// ([`crate::nn::tda_gradient::frozen_amplitude_excitation_energy`]), and a
/// 1e-5 eigenvector cannot support a central difference taken at a head-output
/// step of 1e-4.
fn excitation_tda_options(n_states: usize) -> crate::TdaOptions {
    crate::TdaOptions {
        n_states: n_states.max(1),
        davidson_tol: EXCITATION_DAVIDSON_TOL,
        ..crate::TdaOptions::default()
    }
}

/// Davidson / eigensolve tolerance of the excitation loss. See
/// [`excitation_tda_options`].
const EXCITATION_DAVIDSON_TOL: f64 = 1.0e-10;

/// Two TDA roots closer than this (hartree) are treated as degenerate and
/// their gradient contribution is dropped — the excitation analogue of the
/// frequency term's 20 cm^-1 soft-mode guard. Inside a degenerate pair the
/// eigensolver returns an arbitrary rotation of the subspace, so the
/// frozen-amplitude derivative would differentiate an accident of this
/// diagonalization rather than a state. 1e-4 Eh is ~2.7 meV: six orders above
/// [`EXCITATION_DAVIDSON_TOL`], so a genuinely split pair is never caught, and
/// far below any excitation splitting worth fitting.
const EXCITATION_DEGENERACY_TOL: f64 = 1.0e-4;

/// Consecutive failing epochs after which a structure is quarantined for the
/// rest of the run. Three keeps a genuinely transient failure (a bad warm
/// start, a saturation excursion the learning-rate backoff then fixes) fully
/// retryable, while capping what a permanently diverging reference can cost.
const QUARANTINE_AFTER_EPOCHS: usize = 3;

/// Highest rung of the SCC convergence ladder; rungs run `0..=MAX_SCC_RUNG`.
pub(crate) const MAX_SCC_RUNG: u8 = 4;

/// Tolerance-relief tier of the ladder: rung `SCC_RELIEF_RUNG_OFFSET + k`
/// re-runs rung `k` at the HISTORICAL evaluation tolerance
/// [`SCC_RELIEF_TOLERANCE`]. The trainer evaluates at gradient-grade 1e-10 so
/// the gradient can reuse the evaluation's SCC state, but a small cohort of
/// hard references (measured ~40 of 6391 on the full v0.5.0 set, mostly TM
/// species) PLATEAUS between 1e-10 and 1e-7: under a bare 1e-10 gate they
/// burn the whole ladder every epoch and are quarantined after three — a
/// silent dataset loss governed by a solver knob rather than physics. The
/// relief tier restores the pre-clamp behavior for exactly that cohort: the
/// evaluation converges at 1e-7, the gradient's SCC-reuse gate sees the
/// relaxed tolerance and DECLINES, and the gradient path re-converges its own
/// warm-started SCC under its 1e-10 stationarity cap, exactly as before the
/// clamp. Every structure that does reach 1e-10 keeps the fast reuse path.
pub(crate) const SCC_RELIEF_RUNG_OFFSET: u8 = 8;
const SCC_RELIEF_TOLERANCE: f64 = 1.0e-7;


/// Apply the convergence-ladder rung to a base option set. Rung order
/// mirrors the oracle-suite ladder (reference-basin EEQ+Broyden first,
/// then Fock ADIIS->CDIIS, legacy charge-DIIS, damped mixing, heavy
/// damping + level shift). Shared by the trainer and the `nn_eval` dataset
/// report so evaluation converges the same structures training does.
pub(crate) fn apply_scc_rung(options: &mut ElectronicOptions, rung: u8) {
    let rung = if rung >= SCC_RELIEF_RUNG_OFFSET {
        // Tolerance-relief tier: same accelerator ladder, historical
        // evaluation tolerance. See [`SCC_RELIEF_RUNG_OFFSET`].
        options.charge_tolerance = options.charge_tolerance.max(SCC_RELIEF_TOLERANCE);
        rung - SCC_RELIEF_RUNG_OFFSET
    } else {
        rung
    };
    // The rung table itself lives in `crate::electronic` so the trainer, the
    // `nn_eval` report and the CLI all walk the same ladder. The trainer stops
    // at [`MAX_SCC_RUNG`], below the table's top, because it has thousands of
    // structures and a per-item time budget.
    crate::electronic::apply_scc_rung(options, rung);
}

pub(crate) fn structure_system(
    s: &DatasetStructure,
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nn::dataset::{DatasetReaction, DatasetStructure};
    use crate::nn::heads::HeadStack;
    use crate::nn::mace::{MaceConfig, MaceEncoder};
    use crate::nn::overlay::LearnSchema;
    use crate::nn::rng::Pcg32;
    use crate::params::Gfn2Parameters;

    fn tiny_calculator(seed: u64) -> NnCalculator {
        let base = Gfn2Parameters::bundled_gfn2().unwrap();
        let mut config = MaceConfig::tiny();
        config.channels = 4;
        config.l_max = 1;
        config.layers = 1;
        config.nu_max = 2;
        let encoder = MaceEncoder::new(config).unwrap();
        let schema = LearnSchema::default_v050();
        let heads = HeadStack::new(encoder.descriptor_dim(), 8, schema.head_specs()).unwrap();
        let scales = schema.denorm_scales(&base).unwrap();
        let mut rng = Pcg32::new(seed, 9);
        let mut weights = encoder.init_params(&mut rng).unwrap();
        heads.init_params(&mut weights, &mut rng).unwrap();
        NnCalculator {
            encoder,
            heads,
            schema,
            scales,
            weights,
            base,
            train_elements: None,
        }
    }

    fn synthetic_dataset() -> Dataset {
        // H2O and H2 structures plus one reaction with a DELIBERATELY shifted
        // reference so the network has something to learn.
        let b = 1.8897259886_f64;
        let water = DatasetStructure {
            name: "w".to_string(),
            provenance: "synthetic".to_string(),
            ref_method: "test".to_string(),
            charge: 0,
            uhf: 0,
            numbers: vec![8, 1, 1],
            positions_bohr: vec![
                [0.0, -0.0024138852 * b, 0.0],
                [0.7620624543 * b, 0.5872069426 * b, 0.0],
                [-0.7620624543 * b, 0.5872069426 * b, 0.0],
            ],
            zero_force: true,
            forces_eh_bohr: None,
            dipole_debye: None,
            frequencies_cm: None,
            excitations_eh: None,
            weight: 1.0,
        };
        let h2 = DatasetStructure {
            name: "h2".to_string(),
            provenance: "synthetic".to_string(),
            ref_method: "test".to_string(),
            charge: 0,
            uhf: 0,
            numbers: vec![1, 1],
            positions_bohr: vec![[0.0, 0.0, 0.0], [1.4, 0.0, 0.0]],
            zero_force: false,
            forces_eh_bohr: None,
            dipole_debye: None,
            frequencies_cm: None,
            excitations_eh: None,
            weight: 1.0,
        };
        let reaction = DatasetReaction {
            name: "r1".to_string(),
            provenance: "synthetic".to_string(),
            ref_method: "test".to_string(),
            // 2 H2O - 2 H2 ... an arbitrary balanced-ish combination is not
            // needed here; use w - w (trivially zero) NO — use a real
            // stoichiometry: H2 appears twice vs water once is unbalanced in
            // elements, but the trainer does not re-validate balance; the
            // loss only needs a well-defined linear combination.
            species: vec![("w".to_string(), 1.0), ("h2".to_string(), -1.0)],
            energy_kcal: 0.0, // placeholder, set below
            weight: 1.0,
        };
        Dataset {
            structures: vec![water, h2],
            reactions: vec![reaction],
        }
    }

    /// `reaction_subset` splits on the FIRST underscore and treats a name with
    /// none as its own subset, so a hand-written record can never silently
    /// join someone else's group and change its scale.
    #[test]
    fn reaction_subset_is_the_name_prefix() {
        assert_eq!(reaction_subset("s66x8_01-0.90_dimer"), "s66x8");
        assert_eq!(reaction_subset("w411_atomization_h2o"), "w411");
        assert_eq!(reaction_subset("rg18_01"), "rg18");
        assert_eq!(reaction_subset("solo"), "solo");
        assert_eq!(reaction_subset("_leading"), "");
    }

    /// The WTMAD-2 scale is `mean|E_ref| over ALL reactions / mean|E_ref| over
    /// the subset`, computed per part rather than fitted to one aggregate.
    #[test]
    fn wtmad2_scales_are_the_subset_energy_ratio() {
        let mk = |name: &str, e: f64| DatasetReaction {
            name: name.to_string(),
            provenance: "synthetic".to_string(),
            ref_method: "test".to_string(),
            species: vec![("w".to_string(), 1.0)],
            energy_kcal: e,
            weight: 1.0,
        };
        // small: mean |E| = 1.0   big: mean |E| = 100.0   global = 50.5
        let reactions = vec![
            mk("small_a", 0.5),
            mk("small_b", -1.5),
            mk("big_a", 100.0),
            mk("big_b", -100.0),
        ];
        let s = wtmad2_scales(&reactions);
        let global = (0.5 + 1.5 + 100.0 + 100.0) / 4.0;
        for (i, expected) in [global / 1.0, global / 1.0, global / 100.0, global / 100.0]
            .into_iter()
            .enumerate()
        {
            assert!(
                (s[i] - expected).abs() < 1.0e-12,
                "scale[{i}] = {} want {expected}",
                s[i]
            );
        }
        // The SIGN of a reference energy must not change its subset scale —
        // the scale is a magnitude, and half of these references are negative.
        assert_eq!(s[0].to_bits(), s[1].to_bits());
        assert_eq!(s[2].to_bits(), s[3].to_bits());
        // An all-zero subset normalizes against nothing; 1.0, not a division
        // by zero.
        let zeros = vec![mk("z_a", 0.0), mk("z_b", 0.0)];
        assert_eq!(wtmad2_scales(&zeros), vec![1.0, 1.0]);
    }

    /// The residual scale enters the energy gradient TWICE — once through the
    /// scaled residual and once through `d resid_n / d delta` — so a version
    /// that applies it to the loss but not the chain rule, or vice versa, is
    /// off by exactly one factor of `scale` and would still look plausible.
    /// This pins the composition against a finite difference of the LOSS in a
    /// parameter, with a scale deliberately far from 1.
    #[test]
    fn wtmad2_energy_gradient_matches_parameter_fd() {
        let calc = tiny_calculator(11);
        let template = Gfn2PbcModel::new(calc.base.clone());
        let mut options = ElectronicOptions::default();
        options.charge_tolerance = 1.0e-11;
        let mut dataset = synthetic_dataset();
        // Two subsets an order of magnitude apart, so the scales are 1.8 and
        // 0.18 rather than anything near 1.
        dataset.reactions[0].name = "small_r1".to_string();
        dataset.reactions[0].energy_kcal = 5.0;
        let mut second = dataset.reactions[0].clone();
        second.name = "big_r1".to_string();
        second.species = vec![("h2".to_string(), 1.0), ("w".to_string(), -1.0)];
        second.energy_kcal = 50.0;
        dataset.reactions.push(second);

        let mut config = TrainConfig::default();
        config.holdout_fraction = 0.0;
        config.w_force = 0.0;
        config.w_freq = 0.0;
        config.huber_delta = f64::INFINITY; // pure MSE: isolate the scaling
        config.energy_normalization = EnergyNormalization::Wtmad2;
        let mut trainer =
            Trainer::new(calc, template, options, dataset, config).unwrap();
        assert!(
            (trainer.energy_scales[0] - 10.0 * trainer.energy_scales[1]).abs() < 1.0e-9,
            "scales {:?} should differ by the 10x subset ratio",
            trainer.energy_scales
        );

        // dLoss/dp for one weight, from the trainer's own accumulation ...
        // The FINAL layer specifically: `w1`/`w2` have identically zero
        // gradient at the zero init (the head output is linear in `w3`), so a
        // test driven through them passes vacuously with 0 == 0.
        let name: String = trainer
            .calc
            .weights
            .iter()
            .map(|(n, _)| n.to_string())
            .find(|n| n == "head.atom.gam.w3")
            .expect("the schema has an atom.gam head with a w3 layer");
        let slot = trainer
            .calc
            .weights
            .iter()
            .position(|(n, _)| n == name)
            .unwrap();
        let items: Vec<Item> = vec![Item::Reaction(0), Item::Reaction(1)];
        let analytic: f64 = items
            .iter()
            .map(|&it| {
                let run = trainer.run_item(it);
                run.outcome.unwrap();
                run.out.grads[slot]
                    .as_ref()
                    .map(|m| m[(0, 0)])
                    .unwrap_or(0.0)
            })
            .sum();

        // ... against a central difference of the loss in the same weight.
        let loss_at = |t: &Trainer| -> f64 {
            items
                .iter()
                .map(|&it| {
                    let run = t.run_item(it);
                    run.outcome.unwrap();
                    run.out.loss_e.unwrap_or(0.0)
                })
                .sum::<f64>()
        };
        // A step SCAN, not one step: a wrong chain-rule factor is h-INDEPENDENT
        // while finite-difference noise and truncation both move with h, so
        // the scan separates the two instead of guessing which one a single
        // residual represents.
        // The verdict is taken at a FIXED h, not at whichever step happened to
        // agree best — picking the minimum of a scan is a quiet way of fitting
        // the answer. The scan is printed because its SHAPE is the evidence
        // that the residual is noise: measured 4.1e-5 at h=1e-3 rising
        // monotonically to 1.0e-3 at h=1e-5, i.e. the 1/h amplification of the
        // SCC's own convergence floor. A wrong chain-rule factor would be flat
        // in h instead, and that is the failure this test exists to catch.
        const VERDICT_H: f64 = 1.0e-3;
        let base = trainer.calc.weights.get(&name).unwrap()[(0, 0)];
        let mut fd = f64::NAN;
        for &h in &[VERDICT_H, 3.0e-4, 1.0e-4, 3.0e-5, 1.0e-5] {
            trainer.calc.weights.get_mut(&name).unwrap()[(0, 0)] = base + h;
            let plus = loss_at(&trainer);
            trainer.calc.weights.get_mut(&name).unwrap()[(0, 0)] = base - h;
            let minus = loss_at(&trainer);
            let d = (plus - minus) / (2.0 * h);
            let r = (analytic - d).abs() / analytic.abs().max(1.0e-12);
            println!("[nn]   h {h:.1e}  FD {d:.8e}  rel {r:.3e}");
            if h == VERDICT_H {
                fd = d;
            }
        }
        trainer.calc.weights.get_mut(&name).unwrap()[(0, 0)] = base;
        let scale = analytic.abs().max(fd.abs()).max(1.0e-12);
        let rel = (analytic - fd).abs() / scale;
        println!("[nn] WTMAD-2 energy gradient {analytic:.6e} vs FD {fd:.6e} (rel {rel:.3e})");
        // Without this the test passes on 0 == 0, which is exactly what it
        // did the first time it was run.
        assert!(
            analytic.abs() > 1.0e-8,
            "gradient is {analytic:.3e}: the probe weight has no influence, so the \
             agreement below would be vacuous"
        );
        assert!(
            rel < 2.0e-4,
            "WTMAD-2 energy gradient disagrees with the loss FD: \
             analytic {analytic:.6e}, FD {fd:.6e}, relative {rel:.3e}"
        );
    }

    #[test]
    fn w_freq_without_references_is_rejected() {
        let calc = tiny_calculator(1);
        let template = Gfn2PbcModel::new(calc.base.clone());
        let mut config = TrainConfig::default();
        config.w_freq = 0.1;
        let err = Trainer::new(
            calc,
            template,
            ElectronicOptions::default(),
            synthetic_dataset(),
            config,
        );
        assert!(err.is_err());
    }

    #[test]
    fn w_excitation_without_references_is_rejected() {
        let calc = tiny_calculator(1);
        let template = Gfn2PbcModel::new(calc.base.clone());
        let mut config = TrainConfig::default();
        config.w_excitation = 0.1;
        let err = Trainer::new(
            calc,
            template,
            ElectronicOptions::default(),
            synthetic_dataset(),
            config,
        );
        let message = err
            .err()
            .expect("w_excitation > 0 without references must be rejected")
            .to_string();
        assert!(message.contains("excitations_ev"), "{message}");
    }

    /// An empty excitation pool must leave the historical three-way
    /// `--max-items` quotas EXACTLY as they were — the numbers, not merely the
    /// proportions. This is the arithmetic half of the bit-for-bit guarantee
    /// (the other half is that the pool's shuffle is drawn last).
    #[test]
    fn empty_excitation_pool_does_not_move_the_item_quotas() {
        // The three-pool quotas this function produced before the excitation
        // pool joined it, recomputed here from the same formula: ideal
        // `cap * w_i / 7` rounded, clamped, drift settled.
        let three_way = |cap: usize, sizes: [usize; 3]| -> [usize; 3] {
            let q = ratio_quotas(cap, [sizes[0], sizes[1], sizes[2], 0], [3.0, 3.0, 1.0, 0.0]);
            [q[0], q[1], q[2]]
        };
        for &(cap, sizes) in &[
            (100usize, [500usize, 400, 200]),
            (7, [500, 400, 200]),
            (1, [500, 400, 200]),
            (999, [500, 400, 200]),
            (50, [10, 400, 200]),
            (50, [500, 400, 3]),
            (50, [500, 400, 0]),
            (33, [17, 17, 17]),
        ] {
            let q = three_way(cap, sizes);
            assert_eq!(
                q.iter().sum::<usize>(),
                cap.min(sizes.iter().sum::<usize>()),
                "cap {cap} sizes {sizes:?} gave {q:?}"
            );
            for i in 0..3 {
                assert!(q[i] <= sizes[i], "cap {cap} sizes {sizes:?} gave {q:?}");
            }
        }
        // A non-empty excitation pool DOES take a share, at the frequency
        // pool's weight - the behaviour the zero-weight case is protecting the
        // old runs from.
        let with = ratio_quotas(80, [500, 400, 200, 200], [3.0, 3.0, 1.0, 1.0]);
        assert_eq!(with.iter().sum::<usize>(), 80);
        assert!(with[3] > 0, "{with:?}");
        assert_eq!(with[2], with[3], "equal weights, equal headroom: {with:?}");
    }

    /// THE excitation-loss acceptance: the frozen-amplitude adjoint seeded onto
    /// the head outputs really reaches the NETWORK weights, and it points the
    /// way the loss actually moves.
    ///
    /// A DIRECTIONAL finite difference rather than the frequency test's
    /// per-parameter sweep, for cost: one excitation adjoint already pays two
    /// full SCC re-convergences per head-output element, so a per-parameter FD
    /// of the same loss would pay that again per probed weight. The directional
    /// form pins the same thing — `<g, d>` against `d/dh L(theta + h d)` for
    /// `d = g/|g|`, which is exactly zero if the seed never reached the tape,
    /// and wrong-signed if the chain rule is wrong-signed.
    #[test]
    fn excitation_loss_gradient_reaches_the_network() {
        let b = 1.8897259886_f64;
        let water = DatasetStructure {
            name: "wx".to_string(),
            provenance: "synthetic".to_string(),
            ref_method: "test".to_string(),
            charge: 0,
            uhf: 0,
            numbers: vec![8, 1, 1],
            positions_bohr: vec![
                [0.0, -0.0024138852 * b, 0.0],
                [0.7620624543 * b, 0.5872069426 * b, 0.0],
                [-0.7620624543 * b, 0.5872069426 * b, 0.0],
            ],
            zero_force: false,
            forces_eh_bohr: None,
            dipole_debye: None,
            frequencies_cm: None,
            // Deliberately well off the GFN2/TDA root so the residual - and
            // therefore the adjoint - is unambiguously nonzero. 5 eV.
            excitations_eh: Some(vec![5.0 / crate::system::HARTREE_TO_EV]),
            weight: 1.0,
        };
        let dataset = Dataset {
            structures: vec![water],
            reactions: Vec::new(),
        };
        let mut calc = tiny_calculator(7);
        // A nonzero network output keeps the test honest: the gradient must
        // flow through the encoder, not just the zero-initialized heads.
        for (name, tensor) in calc.weights.iter_mut() {
            if name.contains("head") {
                for (k, v) in tensor.as_mut_slice().iter_mut().enumerate() {
                    if k % 17 == 0 {
                        *v += 1.0e-3;
                    }
                }
            }
        }
        let template = Gfn2PbcModel::new(calc.base.clone());
        let mut config = TrainConfig::default();
        config.w_energy = 0.0;
        config.w_force = 0.0;
        config.w_freq = 0.0;
        config.w_excitation = 1.0;
        config.holdout_fraction = 0.0;
        let mut trainer = Trainer::new(
            calc,
            template,
            ElectronicOptions::default(),
            dataset,
            config,
        )
        .unwrap();
        assert_eq!(trainer.train_excitation.len(), 1);
        let n_params = trainer.calc.weights.len();
        let mut grads: Vec<Option<Matrix>> = vec![None; n_params];
        let t0 = std::time::Instant::now();
        let (raw0, _) = trainer.excitation_item(0, 1.0, Some(&mut grads)).unwrap();
        let adjoint_secs = t0.elapsed().as_secs_f64();
        println!("excitation adjoint: raw loss {raw0:.6e} Eh^2 in {adjoint_secs:.1} s");
        assert!(
            raw0 > 1.0e-4,
            "a 5 eV reference must leave a visible residual: {raw0}"
        );
        // Descent direction: d = g / |g|, so the predicted directional
        // derivative is exactly |g|.
        let norm = grads
            .iter()
            .flatten()
            .flat_map(|g| g.as_slice().iter())
            .map(|v| v * v)
            .sum::<f64>()
            .sqrt();
        assert!(
            norm > 1.0e-8,
            "the seeded excitation gradient never reached the weights: |g| = {norm:.3e}"
        );
        let step = |trainer: &mut Trainer, alpha: f64| {
            for (slot, g) in trainer.calc.weights.iter_mut().zip(grads.iter()) {
                let Some(g) = g else { continue };
                for (w, v) in slot.1.as_mut_slice().iter_mut().zip(g.as_slice()) {
                    *w += alpha * v / norm;
                }
            }
        };
        let h = 1.0e-3;
        step(&mut trainer, h);
        let (plus, _) = trainer.excitation_item(0, 0.0, None).unwrap();
        step(&mut trainer, -2.0 * h);
        let (minus, _) = trainer.excitation_item(0, 0.0, None).unwrap();
        step(&mut trainer, h);
        let fd = (plus - minus) / (2.0 * h);
        let rel = (fd - norm).abs() / norm.max(1.0e-12);
        println!(
            "excitation directional derivative: adjoint |g| {norm:.6e} vs FD {fd:.6e} \
             (rel {rel:.3e}); loss {minus:.9e} -> {raw0:.9e} -> {plus:.9e}"
        );
        assert!(
            fd > 0.0,
            "stepping ALONG the seeded gradient must raise the loss, not lower it: \
             FD {fd:.6e}"
        );
        // Measured 4.6e-9 on this fixture; the pin keeps four orders of
        // headroom for platform FP differences and is still far tighter than
        // "roughly right".
        assert!(
            rel < 1.0e-4,
            "excitation adjoint disagrees with the loss FD: |g| {norm:.6e} vs FD {fd:.6e}"
        );
    }

    /// THE frequency-loss acceptance: the mode-projected double-FD adjoint
    /// gradient of `L_freq` matches a central per-parameter FD of the same
    /// loss (each side recomputing the NN Hessian, modes and frequencies at
    /// the shifted network parameter).
    #[test]
    fn freq_loss_gradient_matches_parameter_fd() {
        let b = 1.8897259886_f64;
        let water = DatasetStructure {
            name: "wq".to_string(),
            provenance: "synthetic".to_string(),
            ref_method: "test".to_string(),
            charge: 0,
            uhf: 0,
            numbers: vec![8, 1, 1],
            positions_bohr: vec![
                [0.0, -0.0024138852 * b, 0.0],
                [0.7620624543 * b, 0.5872069426 * b, 0.0],
                [-0.7620624543 * b, 0.5872069426 * b, 0.0],
            ],
            zero_force: false,
            forces_eh_bohr: None,
            dipole_debye: None,
            // Deliberately offset from the GFN2 values so every residual is
            // nonzero and the adjoint has a real signal to reproduce.
            frequencies_cm: Some(vec![1500.0, 3600.0, 3900.0]),
            excitations_eh: None,
            weight: 1.0,
        };
        let dataset = Dataset {
            structures: vec![water],
            reactions: Vec::new(),
        };
        let mut calc = tiny_calculator(7);
        // A nonzero network output keeps the test honest (the gradient must
        // flow through the encoder, not just the zero-initialized heads):
        // nudge a few head weights off the zero init.
        for (name, tensor) in calc.weights.iter_mut() {
            if name.contains("head") {
                for (k, v) in tensor.as_mut_slice().iter_mut().enumerate() {
                    if k % 17 == 0 {
                        *v += 1.0e-3;
                    }
                }
            }
        }
        let template = Gfn2PbcModel::new(calc.base.clone());
        let mut config = TrainConfig::default();
        config.w_energy = 0.0;
        config.w_force = 0.0;
        config.w_freq = 1.0;
        config.holdout_fraction = 0.0;
        let mut trainer = Trainer::new(
            calc,
            template,
            ElectronicOptions::default(),
            dataset,
            config,
        )
        .unwrap();
        assert_eq!(trainer.train_freq.len(), 1);
        let n_params = trainer.calc.weights.len();
        let mut grads: Vec<Option<Matrix>> = vec![None; n_params];
        let (raw0, _) = trainer.freq_item(0, 1.0, Some(&mut grads)).unwrap();
        assert!(raw0 > 1.0, "synthetic refs must give a visible loss: {raw0}");
        // Compare a handful of parameter entries (the largest adjoint
        // components) against the central FD of the raw loss.
        let mut probes: Vec<(usize, usize, f64)> = Vec::new();
        for (i, g) in grads.iter().enumerate() {
            if let Some(g) = g {
                for (k, &v) in g.as_slice().iter().enumerate() {
                    if v.abs() > 0.0 {
                        probes.push((i, k, v));
                    }
                }
            }
        }
        probes.sort_by(|a, b| b.2.abs().partial_cmp(&a.2.abs()).unwrap());
        probes.truncate(4);
        assert!(!probes.is_empty(), "adjoint produced no nonzero components");
        let delta = 1.0e-4;
        for &(tensor_idx, flat_idx, adjoint) in &probes {
            let mut eval_at = |shift: f64| -> f64 {
                let (_, tensor) = trainer.calc.weights.iter_mut().nth(tensor_idx).unwrap();
                tensor.as_mut_slice()[flat_idx] += shift;
                let (raw, _) = trainer.freq_item(0, 0.0, None).unwrap();
                let (_, tensor) = trainer.calc.weights.iter_mut().nth(tensor_idx).unwrap();
                tensor.as_mut_slice()[flat_idx] -= shift;
                raw
            };
            let fd = (eval_at(delta) - eval_at(-delta)) / (2.0 * delta);
            let denom = fd.abs().max(adjoint.abs()).max(1.0e-6);
            let rel = (adjoint - fd).abs() / denom;
            println!(
                "freq-loss dL/dtheta[{tensor_idx}][{flat_idx}]: adjoint {adjoint:.6e} vs FD \
                 {fd:.6e} (rel {rel:.3e})"
            );
            assert!(
                rel < 5.0e-3,
                "freq-loss adjoint mismatch: adjoint {adjoint:.6e} vs FD {fd:.6e}"
            );
        }
    }

    #[test]
    fn overfit_two_structures_and_reproduce_bitwise() {
        let run = |seed: u64| -> (Vec<f64>, f64) {
            let calc = tiny_calculator(seed);
            let template = Gfn2PbcModel::new(calc.base.clone());
            let mut options = ElectronicOptions::default();
            options.charge_tolerance = 1.0e-10;
            let mut dataset = synthetic_dataset();
            // Reference = baseline delta + 3 kcal/mol so the initial residual
            // is exactly 3 kcal/mol and learnable.
            let baseline = {
                let mut t = Trainer::new(
                    tiny_calculator(seed),
                    template.clone(),
                    options.clone(),
                    synthetic_dataset(),
                    TrainConfig {
                        holdout_fraction: 0.0,
                        ..TrainConfig::default()
                    },
                )
                .unwrap();
                let c0 = t.compute_structure(0, false).unwrap().energy;
                let c1 = t.compute_structure(1, false).unwrap().energy;
                (c0 - c1) * HARTREE_TO_KCAL
            };
            dataset.reactions[0].energy_kcal = baseline + 3.0;
            let mut config = TrainConfig::default();
            config.holdout_fraction = 0.0;
            // The bounded-shift scale c = 1e-4 (paper value) makes the final
            // head layers walk ~30 units before the output reaches the few
            // milli-hartree needed here, so the overfit test runs an
            // aggressive learning rate for a bounded number of epochs.
            config.epochs = 120;
            config.lr = 0.3;
            config.plateau_patience = 30;
            config.w_force = 0.0; // energy-only for the fast overfit test
            let mut trainer =
                Trainer::new(calc, template, options, dataset, config).unwrap();
            trainer.prenormalize().unwrap();
            let (mut adamw, mut muon) = trainer.make_optimizers();
            let mut losses = Vec::new();
            for e in 0..trainer.config.epochs {
                let m = trainer.epoch(e, &mut adamw, &mut muon).unwrap();
                losses.push(m.loss_total);
                if trainer.stopped() {
                    break;
                }
            }
            let final_loss = *losses.last().unwrap();
            (losses, final_loss)
        };
        let (losses_a, final_a) = run(4242);
        let (losses_b, final_b) = run(4242);
        assert_eq!(
            losses_a, losses_b,
            "training is not bit-reproducible for a fixed seed"
        );
        let initial = losses_a[0];
        assert!(
            final_a < 0.1 * initial,
            "energy overfit failed to converge: initial {initial:.3e}, final {final_a:.3e}"
        );
        assert_eq!(final_a.to_bits(), final_b.to_bits());
    }

    /// Batched training (`batch_size > 1`) is the large-dataset throughput
    /// mode: the items of a batch are evaluated CONCURRENTLY and their
    /// gradients averaged into one optimizer step. The run must be
    /// bit-reproducible — item results are reduced in item order, never in
    /// thread completion order — and must actually train.
    #[test]
    fn batched_epoch_is_deterministic_and_trains() {
        let run = || -> (Vec<f64>, Vec<u64>) {
            let calc = tiny_calculator(4242);
            let template = Gfn2PbcModel::new(calc.base.clone());
            let mut options = ElectronicOptions::default();
            options.charge_tolerance = 1.0e-10;
            let mut dataset = synthetic_dataset();
            let baseline = {
                let mut t = Trainer::new(
                    tiny_calculator(4242),
                    template.clone(),
                    options.clone(),
                    synthetic_dataset(),
                    TrainConfig {
                        holdout_fraction: 0.0,
                        ..TrainConfig::default()
                    },
                )
                .unwrap();
                let c0 = t.compute_structure(0, false).unwrap().energy;
                let c1 = t.compute_structure(1, false).unwrap().energy;
                (c0 - c1) * HARTREE_TO_KCAL
            };
            dataset.reactions[0].energy_kcal = baseline + 3.0;
            let mut config = TrainConfig::default();
            config.holdout_fraction = 0.0;
            // Milder learning rate than the energy-only overfit test: with
            // the force item active and one MEAN step per two-item batch, lr
            // 0.3 oscillates (and saturates the heads near epoch ~24, a hard
            // error by design).
            config.epochs = 25;
            config.lr = 0.1;
            config.plateau_patience = 30;
            // Both item kinds active: the reaction item and the zero-force
            // item land in ONE batch of two and run through the concurrent
            // path every epoch.
            config.w_force = 1.0;
            config.batch_size = 2;
            let mut trainer = Trainer::new(calc, template, options, dataset, config).unwrap();
            trainer.prenormalize().unwrap();
            let (mut adamw, mut muon) = trainer.make_optimizers();
            let mut losses = Vec::new();
            for e in 0..trainer.config.epochs {
                let m = trainer.epoch(e, &mut adamw, &mut muon).unwrap();
                losses.push(m.loss_total);
            }
            let bits: Vec<u64> = trainer
                .calc
                .weights
                .iter()
                .flat_map(|(_, t)| t.as_slice().iter().map(|v| v.to_bits()))
                .collect();
            (losses, bits)
        };
        let (losses_a, bits_a) = run();
        let (losses_b, bits_b) = run();
        assert_eq!(losses_a, losses_b, "batched training is not deterministic");
        assert_eq!(bits_a, bits_b, "batched final weights differ between runs");
        assert!(
            *losses_a.last().unwrap() < 0.8 * losses_a[0],
            "batched training failed to reduce the loss: initial {:.3e}, final {:.3e}",
            losses_a[0],
            losses_a.last().unwrap()
        );
    }

    /// The Huber transform must be exactly MSE inside the quadratic region,
    /// match the linear branch outside it, and be C1 across the transition —
    /// the whole point over a hard cap is that there is no cliff. The weight
    /// it returns is the factor every adjoint in this file multiplies by, so
    /// it is checked against a finite difference of the loss itself.
    #[test]
    fn huber_transform_is_mse_inside_and_c1_at_the_knee() {
        let delta = 10.0;
        for lq in [0.0, 1.0, 50.0, 99.0, 100.0] {
            let (l, w) = huber_from_quadratic(lq, delta);
            assert_eq!(l, lq, "quadratic region must be untouched at {lq}");
            assert_eq!(w, 1.0);
        }
        for lq in [101.0, 400.0, 1.0e6, 1.0e78] {
            let (l, w) = huber_from_quadratic(lq, delta);
            let r = lq.sqrt();
            let expect = 2.0 * delta * r - delta * delta;
            assert!(
                (l - expect).abs() <= 1.0e-9 * expect.abs(),
                "linear branch at {lq}: {l} vs {expect}"
            );
            assert!((w - delta / r).abs() < 1.0e-12);
            // The gradient weight is d(huber)/d(lq): finite-difference it.
            let h = lq * 1.0e-7;
            let (lp, _) = huber_from_quadratic(lq + h, delta);
            let (lm, _) = huber_from_quadratic(lq - h, delta);
            let fd = (lp - lm) / (2.0 * h);
            assert!(
                (w - fd).abs() <= 1.0e-5 * w.abs().max(1.0e-12),
                "weight must be d(huber)/d(lq) at {lq}: {w} vs {fd}"
            );
        }
        // C1 at the knee, from both sides.
        let knee = delta * delta;
        let (a, wa) = huber_from_quadratic(knee - 1.0e-6, delta);
        let (b, wb) = huber_from_quadratic(knee + 1.0e-6, delta);
        assert!((a - b).abs() < 1.0e-5, "value jump at the knee");
        assert!((wa - wb).abs() < 1.0e-6, "slope jump at the knee");
        // Disabled -> pure MSE.
        assert_eq!(huber_from_quadratic(1.0e78, 0.0), (1.0e78, 1.0));
    }

    #[test]
    fn force_loss_epoch_runs_and_decreases() {
        let calc = tiny_calculator(7);
        let template = Gfn2PbcModel::new(calc.base.clone());
        let mut options = ElectronicOptions::default();
        options.charge_tolerance = 1.0e-10;
        let mut dataset = synthetic_dataset();
        dataset.reactions.clear(); // force-only training
        let mut config = TrainConfig::default();
        config.holdout_fraction = 0.0;
        config.epochs = 25;
        config.lr = 2.0e-3;
        config.w_energy = 0.0;
        let mut trainer = Trainer::new(calc, template, options, dataset, config).unwrap();
        trainer.prenormalize().unwrap();
        let (mut adamw, mut muon) = trainer.make_optimizers();
        let mut first = None;
        let mut last = 0.0;
        for e in 0..trainer.config.epochs {
            let m = trainer.epoch(e, &mut adamw, &mut muon).unwrap();
            if first.is_none() {
                first = Some(m.loss_total);
            }
            last = m.loss_total;
        }
        let first = first.unwrap();
        assert!(
            last < first,
            "force loss did not decrease: first {first:.6e}, last {last:.6e}"
        );
    }

    /// The force loss reaches the four RADIUS heads (`atom.rcov`,
    /// `atom.arad`, `atom.mprad`, `atom.mpvcn`) only through the DOUBLE
    /// FINITE DIFFERENCE: they are the analytic force adjoint's documented
    /// coverage gap (`force_adjoint::tests::force_adjoint_rejects_unimplemented_head`),
    /// and every analytic-adjoint test restricts itself to
    /// `force_adjoint::IMPLEMENTED_HEADS`. So the composition that actually
    /// trains them - the double FD wrapped around a frozen-orbital `dE/dp`
    /// that itself carries the radius chains - had no coverage at all, which
    /// is how a missed radius chain could sit in `dE/dp` (the `arad` H0
    /// polynomial read the frozen table instead of the overlay) and reach the
    /// force loss unnoticed. This pins the trainer's own force gradient
    /// against the central FD of the force loss in the very same parameter,
    /// with the production `force_tau`.
    #[test]
    fn force_loss_radius_head_gradient_matches_parameter_fd() {
        const RADIUS_HEADS: [&str; 4] = [
            "head.atom.rcov.",
            "head.atom.arad.",
            "head.atom.mprad.",
            "head.atom.mpvcn.",
        ];
        let b = 1.8897259886_f64;
        // Reference forces deliberately offset from the GFN2 values so the
        // residual - and therefore the adjoint direction `w` - is nonzero.
        let water = DatasetStructure {
            name: "wf".to_string(),
            provenance: "synthetic".to_string(),
            ref_method: "test".to_string(),
            charge: 0,
            uhf: 0,
            numbers: vec![8, 1, 1],
            positions_bohr: vec![
                [0.0, -0.0024138852 * b, 0.0],
                [0.7620624543 * b, 0.5872069426 * b, 0.0],
                [-0.7620624543 * b, 0.5872069426 * b, 0.0],
            ],
            zero_force: false,
            forces_eh_bohr: Some(vec![
                0.0, 3.0e-2, 0.0, -1.5e-2, -2.0e-2, 0.0, 1.5e-2, -2.0e-2, 0.0,
            ]),
            dipole_debye: None,
            frequencies_cm: None,
            excitations_eh: None,
            weight: 1.0,
        };
        let dataset = Dataset {
            structures: vec![water],
            reactions: Vec::new(),
        };
        let mut calc = tiny_calculator(11);
        // Nonzero head outputs: the zero-initialized last layer would leave
        // every radius shift at 0 and the gradient chain untested.
        for (name, tensor) in calc.weights.iter_mut() {
            if name.contains("head") {
                for (k, v) in tensor.as_mut_slice().iter_mut().enumerate() {
                    if k % 17 == 0 {
                        *v += 1.0e-3;
                    }
                }
            }
        }
        let template = Gfn2PbcModel::new(calc.base.clone());
        let mut options = ElectronicOptions::default();
        options.charge_tolerance = 1.0e-12;
        let mut config = TrainConfig::default();
        config.w_energy = 0.0;
        config.w_force = 1.0;
        config.w_freq = 0.0;
        config.holdout_fraction = 0.0;
        // The route under test. (The self-verifying switch would otherwise
        // pick whichever route is faster, and the analytic one cannot even
        // represent these heads.)
        config.analytic_force_adjoint = false;
        let mut trainer = Trainer::new(calc, template, options, dataset, config).unwrap();
        assert_eq!(trainer.train_force.len(), 1);
        let idx = trainer.train_force[0];

        let radius_tensors: Vec<usize> = trainer
            .calc
            .weights
            .iter()
            .enumerate()
            .filter(|(_, (name, _))| RADIUS_HEADS.iter().any(|h| name.starts_with(h)))
            .map(|(i, _)| i)
            .collect();
        assert_eq!(
            radius_tensors.len(),
            4 * 6,
            "expected six tensors per radius head"
        );

        let run = trainer.run_item(Item::Force(idx));
        run.outcome.unwrap();
        let grads = run.out.grads;
        let loss0 = run.out.loss_f.expect("force item must produce a loss");
        assert!(loss0 > 0.0, "force loss must be nonzero: {loss0}");

        // The largest adjoint components INSIDE the radius heads.
        let mut probes: Vec<(usize, usize, f64)> = Vec::new();
        for &i in &radius_tensors {
            if let Some(g) = &grads[i] {
                for (k, &v) in g.as_slice().iter().enumerate() {
                    if v != 0.0 {
                        probes.push((i, k, v));
                    }
                }
            }
        }
        probes.sort_by(|a, b| b.2.abs().partial_cmp(&a.2.abs()).unwrap());
        probes.truncate(4);
        assert!(
            !probes.is_empty(),
            "the double FD produced no gradient in any radius head - the force \
             loss is not reaching them at all"
        );

        let delta = 1.0e-4;
        let mut worst = 0.0_f64;
        for &(tensor_idx, flat_idx, adjoint) in &probes {
            let eval_at = |t: &mut Trainer, shift: f64| -> f64 {
                let (_, tensor) = t.calc.weights.iter_mut().nth(tensor_idx).unwrap();
                tensor.as_mut_slice()[flat_idx] += shift;
                let r = t.run_item(Item::Force(idx));
                r.outcome.unwrap();
                let loss = r.out.loss_f.unwrap();
                let (_, tensor) = t.calc.weights.iter_mut().nth(tensor_idx).unwrap();
                tensor.as_mut_slice()[flat_idx] -= shift;
                loss
            };
            let plus = eval_at(&mut trainer, delta);
            let minus = eval_at(&mut trainer, -delta);
            let fd = (plus - minus) / (2.0 * delta);
            let name = trainer.calc.weights.iter().nth(tensor_idx).unwrap().0;
            let denom = fd.abs().max(adjoint.abs()).max(1.0e-8);
            let rel = (adjoint - fd).abs() / denom;
            worst = worst.max(rel);
            println!(
                "force-loss dL/dtheta[{name}][{flat_idx}]: double-FD adjoint \
                 {adjoint:.6e} vs parameter FD {fd:.6e} (rel {rel:.3e})"
            );
        }
        // Both sides carry an O(tau^2) truncation (the inner force-direction
        // double FD at the production `force_tau`, the outer parameter FD at
        // `delta`), so the gate is relative and generous - a missing radius
        // chain is orders out, not percent. Measured worst case: see the
        // printed table above.
        assert!(
            worst < 1.0e-2,
            "force-loss radius-head gradient disagrees with the parameter FD \
             (worst relative {worst:.3e})"
        );
    }

    /// Cost census of the force-loss adjoint's two routes, through the
    /// PRODUCTION `run_item` path, on real structures with real weights.
    ///
    /// Why this exists. The route is chosen once per run, by timing both on
    /// whichever force item happens to come first, and the decision is then
    /// cached in `FORCE_ANALYTIC_STATE` for every force item of every epoch.
    /// That is a single sample generalized to 2166 structures spanning 2 to 27
    /// atoms, and the two routes scale differently in N — the double FD pays
    /// `6N` displaced SCCs plus `6N` frozen head-gradient passes, the analytic
    /// adjoint pays one response solve. A first item that is small can
    /// therefore pin the whole run to the route that loses badly on the large
    /// ones, and nothing in the log would say so.
    ///
    /// This measures that directly rather than arguing it: same trainer, same
    /// item, the route forced both ways. Ignored by default — it needs a
    /// trained model and the real dataset, and it costs minutes per structure.
    ///
    /// ```text
    /// $env:GFN2_NN_MODEL      = "...\v051_run4.gfn2nn"
    /// $env:GFN2_NN_DATASET    = "<your corpus>\forces2.gfn2ds"
    /// $env:GFN2_NN_DROP_HEADS = "global.gam3s,global.gam3p,global.gam3d1,global.gam3d2"
    /// $env:GFN2_NN_STRUCTURES = "force_3bpa_md300_f0141,force_ethanol_rmd17_f0001"
    /// cargo test --release --lib -- --ignored --nocapture force_route_cost_census
    /// ```
    #[test]
    #[ignore = "needs a trained .gfn2nn and the real force dataset; costs minutes"]
    fn force_route_cost_census() {
        let env = |k: &str| std::env::var(k).ok().filter(|v| !v.is_empty());
        let (Some(model), Some(data), Some(names)) = (
            env("GFN2_NN_MODEL"),
            env("GFN2_NN_DATASET"),
            env("GFN2_NN_STRUCTURES"),
        ) else {
            eprintln!("skip: set GFN2_NN_MODEL, GFN2_NN_DATASET and GFN2_NN_STRUCTURES");
            return;
        };
        let wanted: Vec<String> = names.split(',').map(|s| s.trim().to_string()).collect();

        let base = Gfn2Parameters::bundled_gfn2().unwrap();
        let mut config = MaceConfig::tiny();
        config.layers = 3;
        config.l_max = 2;
        config.nu_max = 3;
        config.channels = 64;
        config.n_radial = 8;
        config.r_cut = 5.0 * 1.889_726_124_625_770_2;
        config.envelope_p = 6;
        config.n_elements = 86;
        let encoder = MaceEncoder::new(config).unwrap();
        let schema = match env("GFN2_NN_DROP_HEADS") {
            Some(list) => {
                let drop: Vec<&str> = list.split(',').map(str::trim).collect();
                LearnSchema::default_v050().without_heads(&drop)
            }
            None => LearnSchema::default_v050(),
        };
        let heads = HeadStack::new(encoder.descriptor_dim(), 128, schema.head_specs()).unwrap();
        let scales = schema.denorm_scales(&base).unwrap();
        let mut rng = Pcg32::new(20260821, 1);
        let mut weights = encoder.init_params(&mut rng).unwrap();
        heads.init_params(&mut weights, &mut rng).unwrap();
        let (header, trained) =
            crate::nn::model_io::read_model(std::path::Path::new(&model)).unwrap();
        assert_eq!(header.config, encoder.config, "checkpoint preset mismatch");
        let mut loaded = 0usize;
        for (name, tensor) in weights.iter_mut() {
            if let Ok(src) = trained.get(name) {
                if src.rows() == tensor.rows() && src.cols() == tensor.cols() {
                    tensor.as_mut_slice().copy_from_slice(src.as_slice());
                    loaded += 1;
                }
            }
        }
        assert!(loaded > 0, "no tensor matched by name+shape");

        let calc = NnCalculator {
            encoder,
            heads,
            schema,
            scales,
            weights,
            base,
            train_elements: None,
        };
        let template = Gfn2PbcModel::new(calc.base.clone());
        let mut options = ElectronicOptions::default();
        options.max_scf = 300;
        // Keep ONLY the requested structures: `Trainer::new` walks every
        // record, and the census is about a handful of them.
        let mut dataset = Dataset::load_paths(std::slice::from_ref(&data)).unwrap();
        dataset.reactions.clear();
        dataset
            .structures
            .retain(|s| wanted.iter().any(|w| w == &s.name));
        assert!(
            !dataset.structures.is_empty(),
            "none of {wanted:?} is in {data:?}"
        );
        let mut config = TrainConfig::default();
        config.holdout_fraction = 0.0;
        config.w_energy = 0.0;
        config.w_freq = 0.0;
        let trainer = Trainer::new(calc, template, options, dataset, config).unwrap();

        println!("name\tnatoms\tt_double_fd_s\tt_analytic_s\tspeedup");
        for name in &wanted {
            let Some(&idx) = trainer.structure_index.get(name) else {
                println!("{name}\t-\t-\t-\tNOT IN DATASET");
                continue;
            };
            let natoms = trainer.structures[idx].natoms;
            // Force the route, then run the PRODUCTION item both ways. The
            // one-time self-verifying branch is skipped on purpose: it would
            // run both routes itself and cache a decision, which is the very
            // behaviour under test.
            FORCE_ANALYTIC_STATE.store(FORCE_ANALYTIC_FALLBACK, Ordering::Relaxed);
            let t0 = std::time::Instant::now();
            let fd = trainer.run_item(Item::Force(idx));
            let t_fd = t0.elapsed().as_secs_f64();
            FORCE_ANALYTIC_STATE.store(FORCE_ANALYTIC_OK, Ordering::Relaxed);
            let t1 = std::time::Instant::now();
            let an = trainer.run_item(Item::Force(idx));
            let t_an = t1.elapsed().as_secs_f64();
            match (fd.outcome, an.outcome) {
                (Ok(()), Ok(())) => println!(
                    "{name}\t{natoms}\t{t_fd:.2}\t{t_an:.2}\t{:.2}x",
                    t_fd / t_an.max(1.0e-9)
                ),
                (Err(e), _) => println!("{name}\t{natoms}\t-\t-\tdouble FD failed: {e}"),
                (_, Err(e)) => println!("{name}\t{natoms}\t{t_fd:.2}\t-\tanalytic failed: {e}"),
            }
        }
        FORCE_ANALYTIC_STATE.store(FORCE_ANALYTIC_UNKNOWN, Ordering::Relaxed);
    }
}
