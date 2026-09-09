// SPDX-License-Identifier: GPL-3.0-or-later
//! **EXPERIMENTAL** NN-xTB evaluation path: encoder + heads + parameter
//! overlay + SCC, with EXACT analytic forces on the true PES
//! `E(p_theta(R), R)` (paper Eq. 23):
//!
//! `dE/dR = [analytic gradient at fixed p] + (dp/dR)^T (dE/dp)`
//!
//! The second term is evaluated as one reverse pass of the encoder/head tape
//! seeded with `g = dE/d(head outputs)` (from the frozen-orbital functional,
//! `nn::param_grad`), chained through the closed-form geometric-feature
//! Jacobians (`MaceEncoder::position_gradient`). No frozen-`Delta p`
//! approximation anywhere.

use crate::electronic::{run_electronic_core, ElectronicOptions, ElectronicResult};
use crate::error::{Gfn2Error, Result};
use crate::linalg::Matrix;
use crate::math::Vec3;
use crate::model::Gfn2PbcModel;
use crate::native_gradient::{native_analytic_gradient, NativeAnalyticGradientOptions};
use crate::nn::heads::{HeadKind, HeadStack};
use crate::nn::mace::{EncodeHandles, EncoderGraph, MaceEncoder};
use crate::nn::model_io::{read_model, require_arch};
use crate::nn::overlay::{build_overlaid_parameters, LearnSchema};
use crate::nn::param_grad::frozen_energy_head_gradients;
use crate::nn::paramset::ParamSet;
use crate::nn::tape::{NodeId, Tape};
use crate::params::Gfn2Parameters;
use crate::system::PeriodicSystem;
use std::collections::{BTreeSet, HashMap};
use std::path::Path;

/// Out-of-domain guard for [`NnCalculator::evaluate_with_fallback`]: when the
/// learned correction looks likely to DEGRADE the result relative to stock
/// GFN2, the shift is rejected (`Delta-p := 0`) and the evaluation re-runs as
/// plain GFN2, flagged on [`NnEvaluation::used_fallback`].
///
/// The trigger signals are PROXIES for "the network is being asked about a
/// geometry it was not trained for", not a guarantee that plain GFN2 is the
/// more accurate answer:
///
/// * **head saturation** — the largest `|bounded head output| / SHIFT_LIMIT`
///   over every head. At (or near) the clamp bound the straight-through
///   backward no longer matches the true derivative, so both the shift and
///   the parameter-response force are outside the regime the model was
///   trained in. `saturation_threshold` (default 0.9) is the trip point; it
///   deliberately matches the trainer's `TrainConfig::saturation_guard`.
/// * **clamp saturation** (`>= 1.0`) — always trips when `enabled`, whatever
///   `saturation_threshold` says. With the policy DISABLED this is the
///   historical hard error instead.
/// * **physical-floor rejection** — `build_overlaid_parameters` refusing the
///   shifted parameters (`zeta < 0.05`, `GAM`/`REPA` floors).
/// * **SCC failure on the overlay while plain GFN2 converges** — an overlay
///   that breaks self-consistency the baseline handles is not usable. If
///   plain GFN2 fails too, there is nothing better to fall back to and the
///   NN result (or its error) is reported unchanged.
/// What kind of evidence makes an evaluation abandon the learned correction.
///
/// The four trigger signals are not equivalent and v0.6.0 stopped treating
/// them as if they were. Two say the shifted model is UNUSABLE; two say it is
/// merely being asked something unfamiliar, and the measured consequence of
/// acting on those is that the answer gets worse, not better.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FallbackMode {
    /// Never substitute — including the element-coverage check, which this
    /// mode also disables so that "off" means off with no exceptions. Head
    /// saturation at the clamp bound becomes a hard ERROR instead, which is
    /// what TRAINING depends on: `nn_train`'s item-skip and learning-rate
    /// backoff need to see saturation as instability, not as a quietly
    /// substituted baseline energy.
    Off,
    /// Substitute only when the shifted parameters are INVALID: the physical
    /// floors reject them (`zeta < 0.05`, `GAM`/`REPA`), or the overlay breaks
    /// an SCC that plain GFN2 converges. **The default.** In both cases the
    /// alternative is not a less accurate answer but a meaningless one.
    Invalid,
    /// Also substitute on EXTRAPOLATION evidence — head saturation at or above
    /// `saturation_threshold`, and the clamp bound itself. This was the
    /// pre-v0.6.0 default, and measurement is why it no longer is: a saturated
    /// head yields a shift that is truncated but still correctly directed,
    /// which beats `Delta-p = 0` on every subset that was checked, while
    /// substituting per structure inside a reaction differences a corrected
    /// energy against an uncorrected one and produced errors far larger than
    /// either method alone (S66 1.369 -> 43.998 kcal/mol against plain GFN2's
    /// own 0.734).
    Extrapolation,
}

/// Out-of-domain guard, applied per evaluation.  See [`FallbackMode`] for
/// which evidence acts and which is only recorded.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NnFallbackPolicy {
    /// Which evidence causes a substitution.
    pub mode: FallbackMode,
    /// Head-saturation trip point, as a fraction of the clamp bound. Always
    /// RECORDED; acts only under [`FallbackMode::Extrapolation`].
    pub saturation_threshold: f64,
    /// Fall back when the system contains an element the model was not trained
    /// on, if the model records its training elements (see
    /// [`NnCalculator::train_elements`]).
    ///
    /// Independent of `mode` and ON by default, because this is the one
    /// extrapolation signal that is direct rather than a proxy: for an unseen
    /// element the encoder's descriptors sit outside anything the heads ever
    /// saw, so the predicted shift has an arbitrary DIRECTION, not merely a
    /// truncated magnitude. Turning it off is supported and not advisable.
    pub element_coverage: bool,
}

impl Default for NnFallbackPolicy {
    fn default() -> Self {
        Self {
            mode: FallbackMode::Invalid,
            saturation_threshold: 0.9,
            element_coverage: true,
        }
    }
}

impl NnFallbackPolicy {
    /// The policy disabled: saturation is the historical hard error, an
    /// unusable overlay propagates its error, and no evaluation ever silently
    /// reverts to plain GFN2. This is what [`NnCalculator::evaluate`] and
    /// hence TRAINING use — the trainer's item-skip and learning-rate backoff
    /// guards depend on seeing saturation as instability, not on silently
    /// scoring a baseline energy.
    pub const fn off() -> Self {
        Self {
            mode: FallbackMode::Off,
            saturation_threshold: 0.9,
            element_coverage: false,
        }
    }

    /// `on|off` as accepted by `gfn2_rs --nn-fallback` (and the Python
    /// `nn_fallback=` keyword).
    ///
    /// `on` is the default policy — invalid parameters and unseen elements
    /// substitute, saturation only warns. `off` is [`Self::off`]. The
    /// pre-v0.6.0 `on` also substituted on saturation; that behaviour is now
    /// [`FallbackMode::Extrapolation`], reachable but not the default.
    pub const fn from_enabled(enabled: bool) -> Self {
        if enabled {
            Self {
                mode: FallbackMode::Invalid,
                saturation_threshold: 0.9,
                element_coverage: true,
            }
        } else {
            Self::off()
        }
    }

    /// True when any evidence at all can cause a substitution.
    pub const fn substitutes(&self) -> bool {
        !matches!(self.mode, FallbackMode::Off) || self.element_coverage
    }
}

/// A complete NN-xTB model: encoder + heads + their weights + the GFN2
/// baseline and the frozen denormalization scales.
pub struct NnCalculator {
    pub encoder: MaceEncoder,
    pub heads: HeadStack,
    pub schema: LearnSchema,
    pub scales: HashMap<String, f64>,
    pub weights: ParamSet,
    pub base: Gfn2Parameters,
    /// Atomic numbers the model was TRAINED on, when the file records them.
    ///
    /// `None` means the model does not say — a hand-built calculator, or one
    /// written before v0.6.0 added the `train_elements` header key. The
    /// coverage check then cannot run and is skipped: absence of the record is
    /// not evidence that every element was covered, so it must not be treated
    /// as a pass OR as a failure.
    pub train_elements: Option<BTreeSet<u8>>,
}

/// Rebuild a ready-to-run [`NnCalculator`] from a trained `.gfn2nn` file
/// (`nn_train` writes them, `nn_eval` and the `--nn-weights` front ends read
/// them): encoder + heads are reconstructed from the header, the frozen
/// de-normalization scales come from the head declarations, and the GFN2
/// baseline the overlay shifts is resolved the usual way
/// (`GFN2_XTB_PARAM`, else the bundled parameter file).
///
/// **EXPERIMENTAL**, like everything else on the NN-xTB path.
pub fn load_nn_calculator(path: &Path) -> Result<NnCalculator> {
    let (header, weights) = read_model(path)?;
    require_arch(&header, "mace")?;
    let encoder = MaceEncoder::new(header.config)?;
    let specs: Vec<_> = header.heads.iter().map(|(s, _)| s.clone()).collect();
    // The schema is a property of the TRAINED model: reconstruct it from the
    // header's head names, so models trained before a schema extension (e.g.
    // the later addition of shell.third) keep loading and evaluating.
    let schema = LearnSchema::from_head_names(specs.iter().map(|s| s.name.as_str()))?;
    let heads = HeadStack::new(header.descriptor_dim, header.head_hidden, specs)?;
    let scales: HashMap<String, f64> = header
        .heads
        .iter()
        .map(|(s, scale)| (s.name.clone(), *scale))
        .collect();
    let base = Gfn2Parameters::load(None)?;
    // Empty in the file means "not recorded", which must stay distinguishable
    // from "recorded as empty" — hence Option, not an empty set.
    let train_elements = (!header.train_elements.is_empty())
        .then(|| header.train_elements.iter().copied().collect::<BTreeSet<u8>>());
    Ok(NnCalculator {
        encoder,
        heads,
        schema,
        scales,
        weights,
        base,
        train_elements,
    })
}

/// Retained state of one geometry evaluation (the tape is kept alive for the
/// force reverse pass).
pub struct NnEvaluation {
    pub tape: Tape,
    pub graph: EncoderGraph,
    pub handles: EncodeHandles,
    /// Head name -> (tape node of the bounded output, its value).
    pub head_nodes: HashMap<String, (NodeId, Matrix)>,
    pub head_outputs: HashMap<String, Matrix>,
    /// The parameter set the reported `electronic` was produced with. On a
    /// fallback (`used_fallback`) this is the UNSHIFTED template, i.e. plain
    /// GFN2, so every consumer (gradient, TDA) stays consistent with the
    /// energy.
    pub overlaid_model: Gfn2PbcModel,
    pub electronic: ElectronicResult,
    /// `true` when [`NnFallbackPolicy`] rejected the learned correction and
    /// this evaluation is plain GFN2 (`Delta-p = 0`). Decided ONCE per
    /// `evaluate` call and carried, so gradient/Hessian/TDA consumers of this
    /// evaluation all see the same decision.
    pub used_fallback: bool,
    /// Human-readable trigger, e.g. `head saturation 0.97 >= 0.90`. Empty on
    /// the normal path.
    pub fallback_reason: String,
    /// Evidence of extrapolation that was RECORDED but not acted on, because
    /// the policy's [`FallbackMode`] does not substitute on it. Empty when
    /// there is none.
    ///
    /// The distinction matters: under the default mode a saturated head is
    /// reported here and the learned answer is still returned, so a caller
    /// that wants the pre-v0.6.0 behaviour can act on this field itself rather
    /// than having the decision made for it.
    pub extrapolation_warning: String,
}

impl NnEvaluation {
    /// Largest `|bounded head output| / SHIFT_LIMIT` over every head — the
    /// paper's head-saturation monitor, and the primary fallback signal.
    /// Reported even on a fallback evaluation (the network still ran).
    pub fn saturation_fraction(&self) -> f64 {
        let mut m = 0.0_f64;
        for v in self.head_outputs.values() {
            for &x in v.as_slice() {
                m = m.max(x.abs());
            }
        }
        m / crate::nn::heads::SHIFT_LIMIT
    }
}

/// Result of the network forward pass, with the saturation diagnostics the
/// fallback policy needs.
struct NetworkForward {
    tape: Tape,
    graph: EncoderGraph,
    handles: EncodeHandles,
    head_nodes: HashMap<String, (NodeId, Matrix)>,
    /// max `|bounded output| / SHIFT_LIMIT` over every head.
    saturation: f64,
    /// First head (in declaration order) that reached the clamp bound.
    clamped_head: Option<String>,
}

/// What the overlaid (`Delta-p != 0`) attempt produced.
enum OverlaidAttempt {
    /// The overlay is usable: its model and SCC result.
    Accepted(Box<Gfn2PbcModel>, Box<ElectronicResult>),
    /// Reject `Delta-p`; the reason, plus the plain-GFN2 result if the
    /// decision already had to compute one (SCC trigger).
    Reject(String, Option<Box<ElectronicResult>>),
}

impl NnCalculator {
    /// Run the network for one geometry: encoder forward, every head, and
    /// collect the bounded outputs.
    ///
    /// The straight-through clamp backward is exact only in the linear
    /// region; a saturated head would make the parameter-response force
    /// correction inconsistent with the true PES. With
    /// [`NnFallbackPolicy::enabled`] the saturation is reported to the caller
    /// (which rejects `Delta-p` and reverts to plain GFN2); with the policy
    /// off it stays the historical hard error.
    fn network_forward(
        &self,
        numbers: &[u8],
        positions: &[Vec3],
        lattice: Option<&crate::lattice::Lattice>,
        charge: f64,
        unpaired: f64,
        policy: &NnFallbackPolicy,
    ) -> Result<NetworkForward> {
        let _scope = crate::profile::scope("nn::network_forward");
        let graph = {
            let _s = crate::profile::scope("nn::graph_build");
            EncoderGraph::build(&self.encoder.config, numbers, positions, lattice)?
        };
        let mut tape = Tape::new();
        let handles = self.encoder.forward(&mut tape, &graph, &self.weights)?;
        let _heads_scope = crate::profile::scope("nn::heads_forward");
        let mut head_nodes = HashMap::new();
        let mut saturation = 0.0_f64;
        let mut clamped_head: Option<String> = None;
        let global_input = self
            .heads
            .global_input(&mut tape, handles.z_atom, charge, unpaired)?;
        for spec in &self.heads.specs {
            let input = match spec.kind {
                HeadKind::AtomWise => handles.z_atom,
                HeadKind::Global => global_input,
            };
            let out = self.heads.forward_head(
                &mut tape,
                spec,
                input,
                &self.weights,
                &handles.param_leaves,
            )?;
            let value = tape.value(out).clone();
            let peak = value
                .as_slice()
                .iter()
                .fold(0.0_f64, |m, v| m.max(v.abs()));
            saturation = saturation.max(peak / crate::nn::heads::SHIFT_LIMIT);
            let sat_limit = crate::nn::heads::SHIFT_LIMIT * (1.0 - 1.0e-9);
            if peak >= sat_limit {
                if policy.mode == FallbackMode::Off {
                    // The paper reports the bound is uniformly sufficient for
                    // trained models, so without the fallback policy this is a
                    // hard error rather than a silent inconsistency.
                    return Err(Gfn2Error::InvalidInput(format!(
                        "NN-xTB head {:?} saturated its shift bound; forces would be \
                         inconsistent with the PES (retrain or rescale the head)",
                        spec.name
                    )));
                }
                if clamped_head.is_none() {
                    clamped_head = Some(spec.name.clone());
                }
            }
            head_nodes.insert(spec.name.clone(), (out, value));
        }
        Ok(NetworkForward {
            tape,
            graph,
            handles,
            head_nodes,
            saturation,
            clamped_head,
        })
    }

    /// Try the learned correction: build the overlay and converge it. Returns
    /// [`OverlaidAttempt::Reject`] only when the policy is enabled; with it
    /// off, every failure propagates as it always did.
    fn overlaid_attempt(
        &self,
        system: &PeriodicSystem,
        template: &Gfn2PbcModel,
        options: &ElectronicOptions,
        numbers: &[u8],
        head_outputs: &HashMap<String, Matrix>,
        policy: &NnFallbackPolicy,
    ) -> Result<OverlaidAttempt> {
        let _scope = crate::profile::scope("nn::overlaid_attempt");
        let overlay_scope = crate::profile::scope("nn::overlay_build");
        let overlaid = match build_overlaid_parameters(
            &self.base,
            numbers,
            &self.schema,
            head_outputs,
            &self.scales,
        ) {
            Ok(p) => p,
            Err(e) if policy.mode != FallbackMode::Off => {
                return Ok(OverlaidAttempt::Reject(
                    format!("overlaid parameters rejected: {e}"),
                    None,
                ))
            }
            Err(e) => return Err(e),
        };
        let mut overlaid_model = template.clone();
        overlaid_model.params = overlaid;
        drop(overlay_scope);
        let scc_scope = crate::profile::scope("nn::scc");
        let outcome = run_electronic_core(system, &overlaid_model, options.clone());
        drop(scc_scope);
        if policy.mode == FallbackMode::Off {
            return Ok(OverlaidAttempt::Accepted(
                Box::new(overlaid_model),
                Box::new(outcome?),
            ));
        }
        // Falling back on an SCC failure is only justified if plain GFN2 does
        // better; if the baseline fails too there is nothing to gain, so the
        // NN outcome (result or error) is reported unchanged.
        let describe = match &outcome {
            Ok(r) if r.converged => {
                return Ok(OverlaidAttempt::Accepted(
                    Box::new(overlaid_model),
                    Box::new(outcome?),
                ))
            }
            Ok(r) => format!("SCC did not converge in {} iterations", r.iterations),
            Err(e) => format!("SCC failed ({e})"),
        };
        match run_electronic_core(system, template, options.clone()) {
            Ok(plain) if plain.converged => Ok(OverlaidAttempt::Reject(
                format!("overlaid {describe}; plain GFN2 converges"),
                Some(Box::new(plain)),
            )),
            // Baseline is no better: keep the NN answer (or its error).
            _ => Ok(OverlaidAttempt::Accepted(
                Box::new(overlaid_model),
                Box::new(outcome?),
            )),
        }
    }

    /// Full NN-xTB single point with NO out-of-domain fallback: network
    /// forward, overlay construction, SCC with the overlaid parameters. A
    /// saturated head, an overlay the physical floors reject, and an SCC
    /// failure are all hard errors, and the returned evaluation always has
    /// `used_fallback == false`.
    ///
    /// This is the raw path TRAINING uses — the trainer's item skip and
    /// learning-rate backoff are driven by exactly those errors. Front ends
    /// that score a trained model on new geometries should call
    /// [`Self::evaluate_with_fallback`] instead.
    pub fn evaluate(
        &self,
        system: &PeriodicSystem,
        template: &Gfn2PbcModel,
        options: &ElectronicOptions,
    ) -> Result<NnEvaluation> {
        self.evaluate_with_fallback(system, template, options, &NnFallbackPolicy::off())
    }

    /// Full NN-xTB single point under an out-of-domain fallback policy.
    ///
    /// When [`NnFallbackPolicy`] trips (see its docs for the trigger list) the
    /// learned correction is REJECTED (`Delta-p := 0`) and the returned
    /// evaluation is a plain-GFN2 run of `template`, bit-identical to a
    /// non-NN evaluation of the same system, with
    /// [`NnEvaluation::used_fallback`] set and
    /// [`NnEvaluation::fallback_reason`] naming the trigger. The decision is
    /// made ONCE here and carried on the result, so the gradient, Hessian and
    /// TDA consumers of this evaluation all follow it.
    ///
    /// `NnFallbackPolicy::default()` is the safe-by-default policy (enabled,
    /// saturation threshold 0.9); `NnFallbackPolicy::off()` reproduces
    /// [`Self::evaluate`] exactly.
    pub fn evaluate_with_fallback(
        &self,
        system: &PeriodicSystem,
        template: &Gfn2PbcModel,
        options: &ElectronicOptions,
        policy: &NnFallbackPolicy,
    ) -> Result<NnEvaluation> {
        let _scope = crate::profile::scope("nn::evaluate");
        // Periodic references are supported: the encoder enumerates every
        // image edge within r_cut and the overlaid parameters flow into the
        // periodic SCC exactly like the molecular ones. (Forces additionally
        // need the periodic frozen-orbital functional - see `gradient`.)
        let numbers: Vec<u8> = system.atoms.iter().map(|a| a.z).collect();
        let positions: Vec<Vec3> = system.atoms.iter().map(|a| a.position).collect();
        let unpaired = options.unpaired_electrons.unwrap_or(0) as f64;
        let forward = self.network_forward(
            &numbers,
            &positions,
            system.lattice.as_ref(),
            options.charge,
            unpaired,
            policy,
        )?;
        let NetworkForward {
            tape,
            graph,
            handles,
            head_nodes,
            saturation,
            clamped_head,
        } = forward;
        let head_outputs: HashMap<String, Matrix> = head_nodes
            .iter()
            .map(|(k, (_, v))| (k.clone(), v.clone()))
            .collect();
        // ONE decision per evaluate call, carried on the result.
        //
        // The evidence is split by what it means (see `FallbackMode`).
        // Element coverage acts on its own switch because it is the only
        // DIRECT extrapolation signal here: for an unseen element the shift's
        // direction is arbitrary, not merely its magnitude truncated.
        let uncovered = if policy.element_coverage && policy.mode != FallbackMode::Off {
            self.train_elements.as_ref().and_then(|known| {
                let mut missing: Vec<u8> =
                    numbers.iter().copied().filter(|z| !known.contains(z)).collect();
                missing.sort_unstable();
                missing.dedup();
                (!missing.is_empty()).then(|| {
                    format!("element(s) {missing:?} are absent from the model's training set")
                })
            })
        } else {
            None
        };
        let extrapolating = if let Some(name) = &clamped_head {
            Some(format!(
                "head {name:?} saturated its shift bound (saturation {saturation:.2} >= 1.00)"
            ))
        } else if saturation >= policy.saturation_threshold {
            Some(format!(
                "head saturation {saturation:.2} >= {:.2}",
                policy.saturation_threshold
            ))
        } else {
            None
        };
        let out_of_domain = match (&uncovered, &extrapolating, policy.mode) {
            (Some(r), _, _) => Some(r.clone()),
            (None, Some(r), FallbackMode::Extrapolation) => Some(r.clone()),
            _ => None,
        };
        // Evidence that did NOT act still has to reach the caller, or the
        // policy change would trade a wrong substitution for a silent one.
        let extrapolation_warning = match (&extrapolating, out_of_domain.is_some()) {
            (Some(r), false) => r.clone(),
            _ => String::new(),
        };
        let attempt = match out_of_domain {
            Some(reason) => OverlaidAttempt::Reject(reason, None),
            None => {
                self.overlaid_attempt(system, template, options, &numbers, &head_outputs, policy)?
            }
        };
        let (overlaid_model, electronic, used_fallback, fallback_reason) = match attempt {
            OverlaidAttempt::Accepted(model, electronic) => {
                (*model, *electronic, false, String::new())
            }
            OverlaidAttempt::Reject(reason, plain) => {
                // Delta-p := 0. The unmodified template IS the GFN2 baseline
                // the overlay would have shifted, so this run is bit-identical
                // to a plain, non-NN evaluation of the same system.
                let electronic = match plain {
                    Some(r) => *r,
                    None => run_electronic_core(system, template, options.clone())?,
                };
                (template.clone(), electronic, true, reason)
            }
        };
        Ok(NnEvaluation {
            tape,
            graph,
            handles,
            head_nodes,
            head_outputs,
            overlaid_model,
            electronic,
            used_fallback,
            fallback_reason,
            extrapolation_warning,
        })
    }

    /// Plain-GFN2 analytic gradient of a FALLBACK evaluation: the fixed-`p`
    /// gradient of the unshifted template with no warm start and no
    /// parameter-response correction, i.e. bit-identical to
    /// [`native_analytic_gradient`] on a non-NN run of the same system.
    fn fallback_gradient(
        &self,
        system: &PeriodicSystem,
        options: &ElectronicOptions,
        eval: &NnEvaluation,
        grad_options: &NativeAnalyticGradientOptions,
    ) -> Result<Vec<Vec3>> {
        let mut plain_opts = grad_options.clone();
        plain_opts.electronic = options.clone();
        // Same SCC-state reuse as the learned path: the fallback evaluation
        // carries the plain-template converged state, which is the exact state
        // a re-run would reproduce whenever the evaluation tolerance meets the
        // gradient's stationarity cap.
        let cap = if grad_options.scf_tolerance_cap.is_finite() && grad_options.scf_tolerance_cap > 0.0
        {
            grad_options.scf_tolerance_cap
        } else {
            1.0e-10
        };
        if eval.electronic.converged && system.lattice.is_none() && options.charge_tolerance <= cap
        {
            return Ok(crate::native_gradient::native_analytic_gradient_with_electronic(
                system,
                &eval.overlaid_model,
                plain_opts,
                eval.electronic.clone(),
            )?
            .gradient);
        }
        Ok(native_analytic_gradient(system, &eval.overlaid_model, plain_opts)?.gradient)
    }

    /// `g = dE/d(head outputs)` at the evaluation's converged reference, in
    /// bounded head-output units (the adjoint seeds shared by the force
    /// correction and the training energy-loss chain).
    ///
    /// On a FALLBACK evaluation there is no parameter shift to differentiate:
    /// every seed is exactly zero.
    pub fn head_gradients(
        &self,
        system: &PeriodicSystem,
        template: &Gfn2PbcModel,
        options: &ElectronicOptions,
        eval: &NnEvaluation,
    ) -> Result<HashMap<String, Matrix>> {
        let _scope = crate::profile::scope("nn::head_gradients");
        if eval.used_fallback {
            return Ok(eval
                .head_outputs
                .iter()
                .map(|(name, m)| (name.clone(), Matrix::zeros(m.rows(), m.cols())))
                .collect());
        }
        frozen_energy_head_gradients(
            system,
            &self.base,
            template,
            options,
            &eval.electronic,
            &self.schema,
            &eval.head_outputs,
            &self.scales,
            1.0e-4,
        )
    }

    /// Exact NN-xTB gradient `dE/dR` (Eh/bohr): the fixed-`p` analytic
    /// gradient plus the parameter-response correction
    /// `grad_R [g^T Delta-p(R)]` at fixed `g = dE/dp`.
    ///
    /// On a FALLBACK evaluation (`eval.used_fallback`) the learned correction
    /// was rejected, so this is the plain GFN2 analytic gradient.
    pub fn gradient(
        &self,
        system: &PeriodicSystem,
        template: &Gfn2PbcModel,
        options: &ElectronicOptions,
        eval: &NnEvaluation,
        grad_options: &NativeAnalyticGradientOptions,
    ) -> Result<Vec<Vec3>> {
        if eval.used_fallback {
            return self.fallback_gradient(system, options, eval, grad_options);
        }
        let g = self.head_gradients(system, template, options, eval)?;
        self.gradient_with_head_gradients(system, options, eval, grad_options, &g)
    }

    /// [`NnCalculator::gradient`] with precomputed head gradients (the
    /// training loop shares them with the energy-loss chain).
    pub fn gradient_with_head_gradients(
        &self,
        system: &PeriodicSystem,
        options: &ElectronicOptions,
        eval: &NnEvaluation,
        grad_options: &NativeAnalyticGradientOptions,
        g: &HashMap<String, Matrix>,
    ) -> Result<Vec<Vec3>> {
        let _scope = crate::profile::scope("nn::gradient");
        // A fallback evaluation carries no parameter shift: skip the reverse
        // pass entirely rather than adding a zero correction, so the result is
        // BIT-identical to the plain GFN2 gradient (`x + 0.0` is not the
        // identity for `x = -0.0`).
        if eval.used_fallback {
            return self.fallback_gradient(system, options, eval, grad_options);
        }
        // 1) fixed-p gradient with the overlaid parameters (warm-started from
        // the evaluation's converged charges for an identical fixed point).
        let mut fixed_opts = grad_options.clone();
        fixed_opts.electronic = options.clone();
        fixed_opts.electronic.initial_atomic_charges = Some(eval.electronic.atomic_charges.clone());
        fixed_opts.electronic.initial_shell_charges = Some(eval.electronic.shell_charges.clone());
        let fixed = {
            let _s = crate::profile::scope("nn::gradient_fixed_p");
            // The evaluation's converged SCC state already sits at the fixed
            // point the gradient needs whenever its tolerance was at least as
            // tight as the gradient's stationarity cap (the trainer runs both
            // at 1e-10): reuse it instead of re-running the SCC, which cost
            // seconds per training gradient for zero information. A looser
            // evaluation keeps the legacy re-converging path unchanged.
            let cap = if grad_options.scf_tolerance_cap.is_finite()
                && grad_options.scf_tolerance_cap > 0.0
            {
                grad_options.scf_tolerance_cap
            } else {
                1.0e-10
            };
            if eval.electronic.converged
                && system.lattice.is_none()
                && options.charge_tolerance <= cap
            {
                crate::native_gradient::native_analytic_gradient_with_electronic(
                    system,
                    &eval.overlaid_model,
                    fixed_opts,
                    eval.electronic.clone(),
                )?
            } else {
                native_analytic_gradient(system, &eval.overlaid_model, fixed_opts)?
            }
        };
        // 2) reverse pass: seed every head-output node with its dE/d(output).
        let correction = self.parameter_response_gradient(eval, g)?;
        let mut total = fixed.gradient.clone();
        for (t, c) in total.iter_mut().zip(correction.iter()) {
            *t += *c;
        }
        Ok(total)
    }

    /// `grad_R [g^T Delta-p(R)]` at fixed `g`: one reverse pass of the
    /// encoder/head tape seeded with `g`, chained through the closed-form
    /// geometric-feature Jacobians. Shared by the ground-state force
    /// correction and the excited-state one (which seeds `g_0 + g_omega`).
    fn parameter_response_gradient(
        &self,
        eval: &NnEvaluation,
        g: &HashMap<String, Matrix>,
    ) -> Result<Vec<Vec3>> {
        let _scope = crate::profile::scope("nn::param_response");
        let seeds: Vec<(NodeId, Matrix)> = eval
            .head_nodes
            .iter()
            .map(|(name, (node, _))| {
                let seed = g.get(name).ok_or_else(|| {
                    Gfn2Error::InvalidInput(format!("missing head gradient {name:?}"))
                })?;
                Ok((*node, seed.clone()))
            })
            .collect::<Result<Vec<_>>>()?;
        let adjoints = {
            let _s = crate::profile::scope("nn::tape_backward");
            eval.tape.backward(&seeds)?
        };
        let zero_r = Matrix::zeros(eval.graph.n_edges(), self.encoder.config.n_radial);
        let zero_y = Matrix::zeros(
            eval.graph.n_edges() * crate::nn::spherical::sh_len(self.encoder.config.l_max),
            1,
        );
        let radial_grad = adjoints[eval.handles.radial_leaf]
            .as_ref()
            .unwrap_or(&zero_r);
        let sh_grad = adjoints[eval.handles.sh_leaf].as_ref().unwrap_or(&zero_y);
        let _s = crate::profile::scope("nn::position_gradient");
        self.encoder
            .position_gradient(&eval.graph, radial_grad, sh_grad)
    }

    /// TD-GFN2/TDA excitation spectrum ON THE NN-OVERLAID PARAMETERS: the
    /// TDA eigenproblem is solved over the overlaid model's converged SCC
    /// reference, so excitation energies, oscillator strengths and
    /// amplitudes consistently see the per-atom parameter shifts. (The
    /// EXCITED-state NN gradient - which additionally needs `d omega / dp` -
    /// is staged; ground-state NN forces are exact via [`Self::gradient`].)
    ///
    /// On a FALLBACK evaluation `eval.overlaid_model` IS the unshifted
    /// baseline, so this is the plain GFN2 spectrum - consistent, by
    /// construction, with the energy and gradient of the same evaluation.
    pub fn tda(
        &self,
        system: &PeriodicSystem,
        eval: &NnEvaluation,
        tda_options: crate::TdaOptions,
    ) -> Result<crate::TdaResult> {
        crate::solve_tda_from_electronic(system, &eval.overlaid_model, &eval.electronic, tda_options)
    }

    /// EXACT NN-xTB TD-GFN2 excited-state gradient `dE*/dR` (Eh/bohr) for
    /// state `state_index` (0-based), on the true NN PES
    /// `E*(R) = E_0(p(R), R) + omega(p(R), R)`:
    ///
    /// `dE*/dR = [fixed-p TD gradient on the overlaid model]
    ///         + grad_R [ (g_0 + g_omega)^T Delta-p(R) ]`
    ///
    /// `g_0 = dE_0/d(head outputs)` comes from the frozen-orbital functional;
    /// `g_omega = d omega/d(head outputs)` from the frozen-AMPLITUDE probes of
    /// `nn::tda_gradient` (the TDA eigenvalue is variational in its
    /// amplitudes but NOT in the orbitals, so those probes re-converge the
    /// SCC — see that module for the derivation).
    ///
    /// On a FALLBACK evaluation the learned correction was rejected, so this
    /// is the plain fixed-parameter TD gradient.
    pub fn tda_gradient(
        &self,
        system: &PeriodicSystem,
        template: &Gfn2PbcModel,
        options: &ElectronicOptions,
        eval: &NnEvaluation,
        td_options: crate::TdGfn2GradientOptions,
        head_grad_step: f64,
    ) -> Result<Vec<Vec3>> {
        if system.lattice.is_some() {
            return Err(Gfn2Error::InvalidInput(
                "NN-xTB excited-state gradients are molecular-only".to_string(),
            ));
        }
        let state_index = td_options.state_index;
        // Fixed-parameter TD gradient on the OVERLAID model.
        let fixed = crate::td_gfn2_excited_state_gradient(
            system,
            &eval.overlaid_model,
            td_options.clone(),
        )?;
        if eval.used_fallback {
            return Ok(fixed.gradient);
        }
        // Reference amplitudes of the tracked state.
        let with_amplitudes = crate::solve_tda_from_electronic_with_amplitudes(
            system,
            &eval.overlaid_model,
            &eval.electronic,
            td_options.tda,
        )?;
        let amplitudes = with_amplitudes
            .amplitudes
            .get(state_index)
            .ok_or_else(|| {
                Gfn2Error::InvalidInput(format!(
                    "NN excited-state gradient: state {state_index} was not solved for"
                ))
            })?
            .clone();
        let g_ground = self.head_gradients(system, template, options, eval)?;
        let g_omega = crate::nn::tda_gradient::excitation_head_gradients(
            system,
            &self.base,
            template,
            options,
            &eval.electronic,
            &self.schema,
            &eval.head_outputs,
            &self.scales,
            &amplitudes,
            td_options.tda,
            head_grad_step,
        )?;
        let mut total = g_ground;
        for (name, m) in g_omega {
            let dst = total.get_mut(&name).ok_or_else(|| {
                Gfn2Error::InvalidInput(format!("excited-state head gradient {name:?} unmatched"))
            })?;
            for (d, s) in dst.as_mut_slice().iter_mut().zip(m.as_slice()) {
                *d += *s;
            }
        }
        let correction = self.parameter_response_gradient(eval, &total)?;
        let mut out = fixed.gradient;
        for (g, c) in out.iter_mut().zip(correction.iter()) {
            *g += *c;
        }
        Ok(out)
    }

    /// NN-xTB Hessian of the true PES `E(p_theta(R), R)`, computed as the
    /// central finite difference of the EXACT analytic NN gradient
    /// (`step` in bohr; 3N gradient pairs, each a full network + SCC +
    /// parameter-response evaluation warm-started from the reference
    /// charges). Returns the symmetrized `3N x 3N` matrix plus the maximum
    /// pre-symmetrization asymmetry (a differencing-quality diagnostic).
    ///
    /// This is the design review's sanctioned semi-numerical route: it is
    /// consistent with the true NN PES because the differenced gradient is
    /// exact (validated at ~1e-9 Eh/bohr against energy FD). The fully
    /// analytic Eq. 25 assembly is staged: the encoder-side machinery
    /// (`Tape::backward_with_tangent` HVPs and the featurization curvature in
    /// `MaceEncoder::position_gradient_tangent`) is implemented and tested;
    /// the missing pieces are the SCC-side parameter-response blocks
    /// (`d2E/dR dp` and `d2E/dp2` require CPHF solves with
    /// parameter-perturbation right-hand sides), documented in
    /// `docs/nn-xtb.md`.
    ///
    /// `policy` is applied to the reference AND to every displaced evaluation,
    /// each of which decides for its own geometry (a displacement can leave
    /// the trained domain that the reference is inside). Pass
    /// [`NnFallbackPolicy::off`] for the historical strict behaviour.
    pub fn hessian_fd_of_exact_gradient(
        &self,
        system: &PeriodicSystem,
        template: &Gfn2PbcModel,
        options: &ElectronicOptions,
        grad_options: &NativeAnalyticGradientOptions,
        step: f64,
        policy: &NnFallbackPolicy,
    ) -> Result<(Matrix, f64)> {
        let _scope = crate::profile::scope("nn::hessian_fd");
        if !(step.is_finite() && step > 0.0) {
            return Err(Gfn2Error::InvalidInput(format!(
                "NN Hessian: displacement step must be positive, got {step}"
            )));
        }
        let reference = self.evaluate_with_fallback(system, template, options, policy)?;
        let n_atoms = system.atoms.len();
        let n = 3 * n_atoms;
        let base_pos: Vec<Vec3> = system.atoms.iter().map(|a| a.position).collect();
        let gradient_at = |positions: &[Vec3]| -> Result<Vec<Vec3>> {
            let atoms: Vec<crate::system::Atom> = system
                .atoms
                .iter()
                .zip(positions.iter())
                .map(|(a, &p)| crate::system::Atom { z: a.z, position: p })
                .collect();
            let displaced = PeriodicSystem::new(atoms, None);
            let mut warm = options.clone();
            warm.initial_atomic_charges = Some(reference.electronic.atomic_charges.clone());
            warm.initial_shell_charges = Some(reference.electronic.shell_charges.clone());
            warm.initial_multipoles = Some(reference.electronic.multipoles.clone());
            let eval = self.evaluate_with_fallback(&displaced, template, &warm, policy)?;
            self.gradient(&displaced, template, &warm, &eval, grad_options)
        };
        // The 3N displaced columns are independent: differentiate them across
        // rayon's pool (they were walked serially, which left every other
        // worker idle for minutes whenever a single semi-numerical Hessian —
        // the trainer's per-structure fallback and the analytic-route probe —
        // ran). Column results are assembled in index order, so the matrix is
        // bit-identical to the serial walk.
        let columns: Vec<(usize, Vec<Vec3>, Vec<Vec3>)> = {
            use rayon::prelude::*;
            (0..n)
                .into_par_iter()
                .map(|col| {
                    let a = col / 3;
                    let axis = col % 3;
                    let mut plus = base_pos.clone();
                    let mut minus = base_pos.clone();
                    let d = Vec3::new(
                        if axis == 0 { step } else { 0.0 },
                        if axis == 1 { step } else { 0.0 },
                        if axis == 2 { step } else { 0.0 },
                    );
                    plus[a] += d;
                    minus[a] -= d;
                    let gp = gradient_at(&plus)?;
                    let gm = gradient_at(&minus)?;
                    Ok((col, gp, gm))
                })
                .collect::<Result<Vec<_>>>()?
        };
        let mut raw = Matrix::zeros(n, n);
        for (col, gp, gm) in columns {
            for b in 0..n_atoms {
                let diff = (gp[b] - gm[b]) * (1.0 / (2.0 * step));
                raw[(3 * b, col)] = diff.x;
                raw[(3 * b + 1, col)] = diff.y;
                raw[(3 * b + 2, col)] = diff.z;
            }
        }
        let mut asym = 0.0_f64;
        let mut hessian = Matrix::zeros(n, n);
        for i in 0..n {
            for j in 0..n {
                asym = asym.max((raw[(i, j)] - raw[(j, i)]).abs());
                hessian[(i, j)] = 0.5 * (raw[(i, j)] + raw[(j, i)]);
            }
        }
        Ok((hessian, asym))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nn::heads::HeadStack;
    use crate::nn::mace::MaceConfig;
    use crate::nn::rng::Pcg32;
    use crate::system::Atom;

    fn water(shift: f64) -> PeriodicSystem {
        let b = 1.8897259886_f64;
        PeriodicSystem::new(
            vec![
                Atom {
                    z: 8,
                    position: Vec3::new(0.0, -0.0024138852 * b + shift, 0.0),
                },
                Atom {
                    z: 1,
                    position: Vec3::new(0.7620624543 * b, 0.5872069426 * b, 0.02 * b),
                },
                Atom {
                    z: 1,
                    position: Vec3::new(-0.7620624543 * b, 0.5872069426 * b, 0.0),
                },
            ],
            None,
        )
    }

    /// H2 in a cubic cell — small enough that the periodic frozen-orbital FD
    /// probe walk (every head component, no analytic closed forms under PBC)
    /// stays a fast test.
    fn h2_in_cell(r_bohr: f64, a: f64) -> PeriodicSystem {
        let lattice = crate::lattice::Lattice::new(
            crate::math::Mat3::from_columns(
                Vec3::new(a, 0.0, 0.0),
                Vec3::new(0.0, a, 0.0),
                Vec3::new(0.0, 0.0, a),
            ),
            [true, true, true],
        )
        .unwrap();
        PeriodicSystem::new(
            vec![
                Atom {
                    z: 1,
                    position: Vec3::new(0.0, 0.0, 0.0),
                },
                Atom {
                    z: 1,
                    position: Vec3::new(r_bohr, 0.0, 0.0),
                },
            ],
            Some(lattice),
        )
    }

    fn periodic_options() -> ElectronicOptions {
        let mut options = ElectronicOptions::default();
        options.charge_tolerance = 1.0e-12;
        options.final_polish_iterations = 40;
        // The periodic AO image sum needs an explicit positive cutoff.
        options.integral_cutoff = 20.0;
        options
    }

    fn test_calculator() -> NnCalculator {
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
        let mut rng = Pcg32::new(2026, 5);
        let mut weights = encoder.init_params(&mut rng).unwrap();
        heads.init_params(&mut weights, &mut rng).unwrap();
        // Make the shifts genuinely nonzero: randomize the zero-initialized
        // final head layers at a small magnitude.
        let names: Vec<String> = weights
            .iter()
            .map(|(n, _)| n.to_string())
            .filter(|n| n.starts_with("head.") && (n.ends_with(".w3") || n.ends_with(".b3")))
            .collect();
        for name in names {
            for v in weights.get_mut(&name).unwrap().as_mut_slice() {
                *v = rng.normal() * 2.0; // small enough to stay in the linear clamp region
            }
        }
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

    #[test]
    fn nn_energy_differs_from_baseline_and_is_deterministic() {
        let calc = test_calculator();
        let template = Gfn2PbcModel::new(calc.base.clone());
        let system = water(0.0);
        let mut options = ElectronicOptions::default();
        options.charge_tolerance = 1.0e-12;
        options.final_polish_iterations = 40;
        let eval1 = calc.evaluate(&system, &template, &options).unwrap();
        let eval2 = calc.evaluate(&system, &template, &options).unwrap();
        assert_eq!(
            eval1.electronic.total_free.to_bits(),
            eval2.electronic.total_free.to_bits(),
            "NN evaluation must be deterministic"
        );
        let baseline = run_electronic_core(&system, &template, options.clone()).unwrap();
        let delta = (eval1.electronic.total_free - baseline.total_free).abs();
        assert!(
            delta > 1.0e-7,
            "randomized heads should shift the energy; delta = {delta:.3e}"
        );
    }

    #[test]
    fn nn_tda_sees_the_parameter_shifts() {
        // TDA on the overlaid parameters: deterministic, different from the
        // baseline spectrum (the shifts move the orbital energies), and the
        // zero-shift calculator reproduces the baseline excitation exactly.
        let calc = test_calculator();
        let template = Gfn2PbcModel::new(calc.base.clone());
        let system = water(0.0);
        let mut options = ElectronicOptions::default();
        options.charge_tolerance = 1.0e-12;
        options.final_polish_iterations = 40;
        let eval = calc.evaluate(&system, &template, &options).unwrap();
        let mut tda_options = crate::TdaOptions::default();
        tda_options.n_states = 1;
        let nn_tda = calc.tda(&system, &eval, tda_options).unwrap();
        assert!(nn_tda.converged);
        let baseline_electronic = run_electronic_core(&system, &template, options.clone()).unwrap();
        let baseline_tda = crate::solve_tda_from_electronic(
            &system,
            &template,
            &baseline_electronic,
            tda_options,
        )
        .unwrap();
        let nn_omega = nn_tda.states[0].excitation_energy;
        let base_omega = baseline_tda.states[0].excitation_energy;
        assert!(
            (nn_omega - base_omega).abs() > 1.0e-6,
            "randomized heads should shift the excitation: NN {nn_omega:.9} vs base {base_omega:.9}"
        );
        // Determinism.
        let again = calc.tda(&system, &eval, tda_options).unwrap();
        assert_eq!(
            nn_omega.to_bits(),
            again.states[0].excitation_energy.to_bits()
        );
    }

    #[test]
    fn nn_hessian_is_symmetric_and_matches_energy_curvature() {
        // Semi-numerical NN Hessian (central FD of the exact analytic NN
        // gradient): symmetry, acoustic sum rule, and consistency with the
        // second energy difference of the fully re-evaluated NN PES along a
        // random direction field.
        let calc = test_calculator();
        let template = Gfn2PbcModel::new(calc.base.clone());
        let system = water(0.0);
        let mut options = ElectronicOptions::default();
        options.charge_tolerance = 1.0e-12;
        options.final_polish_iterations = 40;
        let grad_options = NativeAnalyticGradientOptions {
            electronic: options.clone(),
            include_repulsion: true,
            include_scc: true,
            include_d4: true,
            include_aes: true,
            scf_tolerance_cap: 1.0e-12,
            compute_stress: false,
        };
        let (hessian, asym) = calc
            .hessian_fd_of_exact_gradient(
                &system,
                &template,
                &options,
                &grad_options,
                1.0e-4,
                &NnFallbackPolicy::off(),
            )
            .unwrap();
        println!("NN Hessian pre-symmetrization asymmetry: {asym:.3e}");
        assert!(asym < 1.0e-6, "NN Hessian asymmetry {asym:.3e}");
        // Acoustic sum rule: rigid translations are zero-curvature directions.
        let n = 3 * system.atoms.len();
        for axis in 0..3 {
            for row in 0..n {
                let mut sum = 0.0;
                for atom in 0..system.atoms.len() {
                    sum += hessian[(row, 3 * atom + axis)];
                }
                assert!(
                    sum.abs() < 5.0e-6,
                    "acoustic sum rule violated: row {row}, axis {axis}: {sum:.3e}"
                );
            }
        }
        // v^T H v against the second energy difference along a random v.
        let mut rng = Pcg32::new(31, 7);
        let v: Vec<f64> = (0..n).map(|_| rng.normal()).collect();
        let mut quad = 0.0;
        for i in 0..n {
            for j in 0..n {
                quad += v[i] * hessian[(i, j)] * v[j];
            }
        }
        let eval0 = calc.evaluate(&system, &template, &options).unwrap();
        let energy_at = |scale: f64| -> f64 {
            let atoms: Vec<Atom> = system
                .atoms
                .iter()
                .enumerate()
                .map(|(a, atom)| Atom {
                    z: atom.z,
                    position: atom.position
                        + Vec3::new(v[3 * a], v[3 * a + 1], v[3 * a + 2]) * scale,
                })
                .collect();
            let displaced = PeriodicSystem::new(atoms, None);
            let mut o = options.clone();
            o.initial_atomic_charges = Some(eval0.electronic.atomic_charges.clone());
            o.initial_shell_charges = Some(eval0.electronic.shell_charges.clone());
            calc.evaluate(&displaced, &template, &o)
                .unwrap()
                .electronic
                .total_free
        };
        let eps = 5.0e-3;
        let second_diff =
            (energy_at(eps) - 2.0 * eval0.electronic.total_free + energy_at(-eps)) / (eps * eps);
        let rel = (quad - second_diff).abs() / (1.0 + second_diff.abs());
        println!(
            "NN Hessian quadratic form {quad:.9e} vs energy curvature {second_diff:.9e} \
             (rel {rel:.3e})"
        );
        assert!(rel < 2.0e-4, "NN Hessian vs energy curvature: rel {rel:.3e}");
    }

    #[test]
    fn zero_shift_nn_hessian_matches_analytic_gfn2_hessian() {
        // Delta-p = 0 reduction: with the head final layers left at their
        // zero initialization, the semi-numerical NN Hessian must reproduce
        // the validated analytic GFN2 Hessian to the FD truncation floor.
        use crate::hessian::{
            compute_hessian, HessianMode, HessianOptions, HESSIAN_CPHF_DEFAULTS,
        };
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
        let mut rng = Pcg32::new(2026, 9);
        let mut weights = encoder.init_params(&mut rng).unwrap();
        heads.init_params(&mut weights, &mut rng).unwrap();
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
        let system = water(0.0);
        let mut options = ElectronicOptions::default();
        options.charge_tolerance = 1.0e-12;
        options.final_polish_iterations = 40;
        let grad_options = NativeAnalyticGradientOptions {
            electronic: options.clone(),
            include_repulsion: true,
            include_scc: true,
            include_d4: true,
            include_aes: true,
            scf_tolerance_cap: 1.0e-12,
            compute_stress: false,
        };
        let (nn_hessian, _) = calc
            .hessian_fd_of_exact_gradient(
                &system,
                &template,
                &options,
                &grad_options,
                1.0e-4,
                &NnFallbackPolicy::off(),
            )
            .unwrap();
        let electronic = run_electronic_core(&system, &template, options.clone()).unwrap();
        let analytic = compute_hessian(
            &system,
            &template,
            &electronic,
            HessianOptions {
                include_fixed_charge: true,
                include_d4: true,
                include_aes_frozen: true,
                include_cphf_response: true,
                include_direct_pulay: true,
                mode: HessianMode::Analytic,
                finite_difference_step: 1.0e-4,
                electronic_options: Some(options.clone()),
                cphf: HESSIAN_CPHF_DEFAULTS,
            },
        )
        .unwrap();
        let n = 3 * system.atoms.len();
        let mut max_diff = 0.0_f64;
        for i in 0..n {
            for j in 0..n {
                max_diff = max_diff.max((nn_hessian[(i, j)] - analytic.hessian[(i, j)]).abs());
            }
        }
        println!("zero-shift NN Hessian vs analytic GFN2: max |diff| = {max_diff:.3e}");
        assert!(
            max_diff < 2.0e-6,
            "zero-shift NN Hessian vs analytic GFN2 Hessian: {max_diff:.3e}"
        );
    }

    #[test]
    fn nn_gradient_matches_energy_finite_difference() {
        // THE exact-force acceptance: analytic dE/dR of the true NN PES
        // (fixed-p gradient + encoder reverse-pass correction) vs central FD
        // of the fully re-evaluated NN energy (network re-run at each
        // displaced geometry).
        let calc = test_calculator();
        let template = Gfn2PbcModel::new(calc.base.clone());
        let system = water(0.0);
        let mut options = ElectronicOptions::default();
        options.charge_tolerance = 1.0e-12;
        options.final_polish_iterations = 40;
        let eval = calc.evaluate(&system, &template, &options).unwrap();
        let grad_options = NativeAnalyticGradientOptions {
            electronic: options.clone(),
            include_repulsion: true,
            include_scc: true,
            include_d4: true,
            include_aes: true,
            scf_tolerance_cap: 1.0e-12,
            compute_stress: false,
        };
        let analytic = calc
            .gradient(&system, &template, &options, &eval, &grad_options)
            .unwrap();
        let energy_at = |positions: &[Vec3]| -> f64 {
            let atoms: Vec<Atom> = system
                .atoms
                .iter()
                .zip(positions.iter())
                .map(|(a, &p)| Atom {
                    z: a.z,
                    position: p,
                })
                .collect();
            let displaced = PeriodicSystem::new(atoms, None);
            let mut o = options.clone();
            o.initial_atomic_charges = Some(eval.electronic.atomic_charges.clone());
            o.initial_shell_charges = Some(eval.electronic.shell_charges.clone());
            calc.evaluate(&displaced, &template, &o)
                .unwrap()
                .electronic
                .total_free
        };
        let base_pos: Vec<Vec3> = system.atoms.iter().map(|a| a.position).collect();
        let step = 1.0e-4;
        let mut max_diff = 0.0_f64;
        for a in 0..system.atoms.len() {
            for axis in 0..3 {
                let mut plus = base_pos.clone();
                let mut minus = base_pos.clone();
                match axis {
                    0 => {
                        plus[a].x += step;
                        minus[a].x -= step;
                    }
                    1 => {
                        plus[a].y += step;
                        minus[a].y -= step;
                    }
                    _ => {
                        plus[a].z += step;
                        minus[a].z -= step;
                    }
                }
                let fd = (energy_at(&plus) - energy_at(&minus)) / (2.0 * step);
                let ana = match axis {
                    0 => analytic[a].x,
                    1 => analytic[a].y,
                    _ => analytic[a].z,
                };
                max_diff = max_diff.max((fd - ana).abs());
            }
        }
        println!("NN-xTB exact-force check: max |analytic - FD| = {max_diff:.3e} Eh/bohr");
        assert!(
            max_diff < 5.0e-7,
            "NN gradient vs energy FD: {max_diff:.3e} Eh/bohr"
        );
        // And the correction genuinely matters: dropping it must break the
        // agreement (guards against a silently-zero reverse pass).
        let fixed_only = {
            let mut fixed_opts = grad_options.clone();
            fixed_opts.electronic = options.clone();
            fixed_opts.electronic.initial_atomic_charges =
                Some(eval.electronic.atomic_charges.clone());
            fixed_opts.electronic.initial_shell_charges =
                Some(eval.electronic.shell_charges.clone());
            native_analytic_gradient(&system, &eval.overlaid_model, fixed_opts).unwrap()
        };
        let mut correction_norm = 0.0_f64;
        for (full, fixed) in analytic.iter().zip(fixed_only.gradient.iter()) {
            correction_norm += (*full - *fixed).norm2();
        }
        assert!(
            correction_norm.sqrt() > 1.0e-7,
            "parameter-response force correction is suspiciously zero"
        );
    }

    /// [`test_calculator`] with every head's final bias blown past the clamp
    /// bound, so `B(x) = clamp(1e-4 x, +/- 0.5)` saturates for ANY geometry
    /// (`1e-4 * 1e7 = 1e3 >> 0.5`) — the out-of-domain signal the fallback
    /// policy exists for.
    fn saturating_calculator() -> NnCalculator {
        let mut calc = test_calculator();
        let names: Vec<String> = calc
            .weights
            .iter()
            .map(|(n, _)| n.to_string())
            .filter(|n| n.starts_with("head.") && n.ends_with(".b3"))
            .collect();
        assert!(!names.is_empty(), "no head output biases to saturate");
        for name in names {
            for v in calc.weights.get_mut(&name).unwrap().as_mut_slice() {
                *v = 1.0e7;
            }
        }
        calc
    }

    fn tight_options() -> ElectronicOptions {
        let mut options = ElectronicOptions::default();
        options.charge_tolerance = 1.0e-12;
        options.final_polish_iterations = 40;
        options
    }

    fn tight_grad_options(options: &ElectronicOptions) -> NativeAnalyticGradientOptions {
        NativeAnalyticGradientOptions {
            electronic: options.clone(),
            include_repulsion: true,
            include_scc: true,
            include_d4: true,
            include_aes: true,
            scf_tolerance_cap: 1.0e-12,
            compute_stress: false,
        }
    }

    #[test]
    fn saturated_heads_fall_back_to_bit_identical_plain_gfn2() {
        // THE fallback acceptance: when the guard DOES reject Delta-p, what
        // comes back is plain GFN2 - not "close to", but bit-identical in
        // energy, gradient AND excitation energy, because the rejected path
        // runs the unshifted template through the same code a non-NN run does.
        //
        // `Extrapolation` explicitly, because as of v0.6.0 clamp saturation no
        // longer substitutes under the DEFAULT mode; see
        // `default_mode_reports_saturation_without_substituting`, which pins
        // the other half. This test is about the substitution's fidelity, not
        // about which evidence triggers it.
        let calc = saturating_calculator();
        let template = Gfn2PbcModel::new(calc.base.clone());
        let system = water(0.0);
        let options = tight_options();
        let policy = NnFallbackPolicy {
            mode: FallbackMode::Extrapolation,
            ..NnFallbackPolicy::default()
        };
        let eval = calc
            .evaluate_with_fallback(&system, &template, &options, &policy)
            .unwrap();
        assert!(eval.used_fallback, "saturated heads must trip the fallback");
        assert!(
            eval.fallback_reason.contains("saturated its shift bound"),
            "unexpected reason: {}",
            eval.fallback_reason
        );
        assert!(
            eval.saturation_fraction() >= 1.0,
            "saturation fraction {}",
            eval.saturation_fraction()
        );

        let plain = run_electronic_core(&system, &template, options.clone()).unwrap();
        assert_eq!(
            eval.electronic.total_free.to_bits(),
            plain.total_free.to_bits(),
            "fallback energy must be bit-identical to plain GFN2"
        );
        assert_eq!(
            eval.electronic.total_energy.to_bits(),
            plain.total_energy.to_bits()
        );

        // Gradient: the plain GFN2 analytic gradient, bit for bit.
        let grad_options = tight_grad_options(&options);
        let nn_gradient = calc
            .gradient(&system, &template, &options, &eval, &grad_options)
            .unwrap();
        let plain_gradient = native_analytic_gradient(&system, &template, grad_options.clone())
            .unwrap()
            .gradient;
        assert_eq!(nn_gradient.len(), plain_gradient.len());
        for (a, (n, p)) in nn_gradient.iter().zip(plain_gradient.iter()).enumerate() {
            assert_eq!(n.x.to_bits(), p.x.to_bits(), "atom {a} gradient x");
            assert_eq!(n.y.to_bits(), p.y.to_bits(), "atom {a} gradient y");
            assert_eq!(n.z.to_bits(), p.z.to_bits(), "atom {a} gradient z");
        }

        // TDA rides on `overlaid_model` + `electronic`, so it follows the same
        // decision without any extra plumbing.
        let mut tda_options = crate::TdaOptions::default();
        tda_options.n_states = 1;
        let nn_tda = calc.tda(&system, &eval, tda_options).unwrap();
        let plain_tda =
            crate::solve_tda_from_electronic(&system, &template, &plain, tda_options).unwrap();
        assert_eq!(
            nn_tda.states[0].excitation_energy.to_bits(),
            plain_tda.states[0].excitation_energy.to_bits(),
            "fallback TDA must be the plain GFN2 spectrum"
        );
    }

    #[test]
    fn disabled_policy_preserves_the_saturation_hard_error() {
        // The guard the fallback replaces must survive verbatim when the
        // policy is off (and `evaluate` must stay that strict path, because
        // training depends on the error).
        let calc = saturating_calculator();
        let template = Gfn2PbcModel::new(calc.base.clone());
        let system = water(0.0);
        let options = tight_options();
        let message = calc
            .evaluate(&system, &template, &options)
            .map(|_| ())
            .unwrap_err()
            .to_string();
        assert!(
            message.contains("saturated its shift bound")
                && message.contains(
                    "forces would be inconsistent with the PES (retrain or rescale the head)"
                ),
            "unexpected error text: {message}"
        );
        let explicit = calc
            .evaluate_with_fallback(&system, &template, &options, &NnFallbackPolicy::off())
            .map(|_| ())
            .unwrap_err()
            .to_string();
        assert_eq!(explicit, message);
    }

    #[test]
    fn in_domain_model_does_not_fall_back() {
        // No silent reversion for a healthy model: same numbers as the strict
        // path, and the NN shift is still there.
        let calc = test_calculator();
        let template = Gfn2PbcModel::new(calc.base.clone());
        let system = water(0.0);
        let options = tight_options();
        let eval = calc
            .evaluate_with_fallback(&system, &template, &options, &NnFallbackPolicy::default())
            .unwrap();
        assert!(!eval.used_fallback);
        assert!(eval.fallback_reason.is_empty());
        assert!(
            eval.saturation_fraction() < NnFallbackPolicy::default().saturation_threshold,
            "saturation fraction {}",
            eval.saturation_fraction()
        );
        let strict = calc.evaluate(&system, &template, &options).unwrap();
        assert_eq!(
            eval.electronic.total_free.to_bits(),
            strict.electronic.total_free.to_bits(),
            "an armed policy must not change an in-domain evaluation"
        );
        let plain = run_electronic_core(&system, &template, options.clone()).unwrap();
        assert!(
            (eval.electronic.total_free - plain.total_free).abs() > 1.0e-7,
            "the learned shift must still be applied"
        );
        // And the gradient keeps its parameter-response correction.
        let grad_options = tight_grad_options(&options);
        let nn_gradient = calc
            .gradient(&system, &template, &options, &eval, &grad_options)
            .unwrap();
        let plain_gradient = native_analytic_gradient(&system, &template, grad_options)
            .unwrap()
            .gradient;
        let diff: f64 = nn_gradient
            .iter()
            .zip(plain_gradient.iter())
            .map(|(n, p)| (*n - *p).norm2())
            .sum();
        assert!(diff.sqrt() > 1.0e-7, "NN gradient collapsed onto plain GFN2");
    }

    #[test]
    fn saturation_threshold_trips_before_the_clamp_bound() {
        // The out-of-domain branch (saturation >= threshold, still inside the
        // clamp's linear region) and its reason string.
        let calc = test_calculator();
        let template = Gfn2PbcModel::new(calc.base.clone());
        let system = water(0.0);
        let options = tight_options();
        // `Extrapolation` explicitly: under the DEFAULT mode saturation is
        // recorded and not acted on, so this test would have silently stopped
        // exercising the substitution it exists to pin.
        let policy = NnFallbackPolicy {
            mode: FallbackMode::Extrapolation,
            saturation_threshold: 1.0e-12,
            element_coverage: false,
        };
        let eval = calc
            .evaluate_with_fallback(&system, &template, &options, &policy)
            .unwrap();
        assert!(eval.used_fallback);
        assert!(
            eval.fallback_reason.starts_with("head saturation ")
                && eval.fallback_reason.contains(">="),
            "unexpected reason: {}",
            eval.fallback_reason
        );
        assert!(
            eval.saturation_fraction() < 1.0,
            "this fixture should NOT be clamp-saturated"
        );
        let plain = run_electronic_core(&system, &template, options.clone()).unwrap();
        assert_eq!(
            eval.electronic.total_free.to_bits(),
            plain.total_free.to_bits()
        );
    }

    /// THE periodic NN-xTB force acceptance: under PBC the exact-force
    /// identity `dE/dR = [fixed-p analytic gradient] + (dp/dR)^T dE/dp` needs
    /// BOTH halves to be periodic — the encoder's image edges (already
    /// validated separately) and the frozen-orbital functional's `dE/dp` on
    /// the periodic energy expression (image-resolved Gamma H0 and CAMM map,
    /// Ewald IES/AES, periodic D4/repulsion). Checked against the central FD
    /// of the NN energy itself, which is the only oracle that sees both.
    #[test]
    fn periodic_nn_gradient_matches_energy_fd() {
        let calc = test_calculator();
        let template = Gfn2PbcModel::new(calc.base.clone());
        let system = h2_in_cell(1.4, 9.0);
        let options = periodic_options();
        let eval = calc.evaluate(&system, &template, &options).unwrap();
        let grad_options = NativeAnalyticGradientOptions {
            electronic: options.clone(),
            include_repulsion: true,
            include_scc: true,
            include_d4: true,
            include_aes: true,
            scf_tolerance_cap: 1.0e-12,
            compute_stress: false,
        };
        let analytic = calc
            .gradient(&system, &template, &options, &eval, &grad_options)
            .unwrap();
        let lattice = system.lattice;
        let energy_at = |positions: &[Vec3]| -> f64 {
            let atoms: Vec<Atom> = system
                .atoms
                .iter()
                .zip(positions.iter())
                .map(|(a, &p)| Atom { z: a.z, position: p })
                .collect();
            let displaced = PeriodicSystem::new(atoms, lattice);
            let mut o = options.clone();
            o.initial_atomic_charges = Some(eval.electronic.atomic_charges.clone());
            o.initial_shell_charges = Some(eval.electronic.shell_charges.clone());
            calc.evaluate(&displaced, &template, &o)
                .unwrap()
                .electronic
                .total_free
        };
        let base_pos: Vec<Vec3> = system.atoms.iter().map(|a| a.position).collect();
        let step = 1.0e-4;
        let mut max_diff = 0.0_f64;
        for a in 0..system.atoms.len() {
            for axis in 0..3 {
                let mut plus = base_pos.clone();
                let mut minus = base_pos.clone();
                match axis {
                    0 => {
                        plus[a].x += step;
                        minus[a].x -= step;
                    }
                    1 => {
                        plus[a].y += step;
                        minus[a].y -= step;
                    }
                    _ => {
                        plus[a].z += step;
                        minus[a].z -= step;
                    }
                }
                let fd = (energy_at(&plus) - energy_at(&minus)) / (2.0 * step);
                let ana = match axis {
                    0 => analytic[a].x,
                    1 => analytic[a].y,
                    _ => analytic[a].z,
                };
                max_diff = max_diff.max((fd - ana).abs());
            }
        }
        println!("periodic NN-xTB force check: max |analytic - FD| = {max_diff:.3e} Eh/bohr");
        assert!(
            max_diff < 1.0e-6,
            "periodic NN gradient vs energy FD: {max_diff:.3e} Eh/bohr"
        );
        // The parameter-response half must be doing real work: the fixed-p
        // gradient alone has to DISAGREE with the FD (otherwise a silently
        // zeroed periodic reverse pass would pass the check above).
        let fixed_only = {
            let mut fixed_opts = grad_options.clone();
            fixed_opts.electronic.initial_atomic_charges =
                Some(eval.electronic.atomic_charges.clone());
            fixed_opts.electronic.initial_shell_charges =
                Some(eval.electronic.shell_charges.clone());
            native_analytic_gradient(&system, &eval.overlaid_model, fixed_opts).unwrap()
        };
        let mut correction_norm = 0.0_f64;
        for (full, fixed) in analytic.iter().zip(fixed_only.gradient.iter()) {
            correction_norm += (*full - *fixed).norm2();
        }
        assert!(
            correction_norm.sqrt() > 1.0e-7,
            "periodic parameter-response correction is suspiciously zero: {:.3e}",
            correction_norm.sqrt()
        );
    }

    /// THE NN-xTB excited-state gradient acceptance: `dE*/dR` on the true NN
    /// PES against the central FD of `E_0 + omega` with the network RE-RUN at
    /// every displaced geometry (so the FD sees the full
    /// `p(R)`-dependence, exactly what the analytic assembly claims to
    /// reproduce). The excited state is tracked by frozen amplitudes on both
    /// sides.
    #[test]
    fn nn_excited_state_gradient_matches_energy_fd() {
        let calc = test_calculator();
        let template = Gfn2PbcModel::new(calc.base.clone());
        let system = water(0.0);
        let mut options = ElectronicOptions::default();
        options.charge_tolerance = 1.0e-12;
        options.final_polish_iterations = 40;
        let eval = calc.evaluate(&system, &template, &options).unwrap();
        let mut tda_options = crate::TdaOptions::default();
        tda_options.n_states = 1;
        tda_options.davidson_tol = 1.0e-11;
        let td_options = crate::TdGfn2GradientOptions {
            gradient: NativeAnalyticGradientOptions {
                electronic: options.clone(),
                include_repulsion: true,
                include_scc: true,
                include_d4: true,
                include_aes: true,
                scf_tolerance_cap: 1.0e-12,
                compute_stress: false,
            },
            tda: tda_options,
            cphf: crate::CphfOptions::default(),
            state_index: 0,
        };
        let analytic = calc
            .tda_gradient(&system, &template, &options, &eval, td_options.clone(), 1.0e-4)
            .unwrap();
        // Reference amplitudes for state tracking across the FD displacements.
        let reference_amplitudes = crate::solve_tda_from_electronic_with_amplitudes(
            &system,
            &eval.overlaid_model,
            &eval.electronic,
            tda_options,
        )
        .unwrap()
        .amplitudes[0]
            .clone();
        let reference_mos = crate::linalg::lowdin_solve_generalized(
            &eval.electronic.fock,
            &eval.electronic.integrals.overlap,
            1.0e-12,
        )
        .unwrap()
        .vectors;
        let excited_energy_at = |positions: &[Vec3]| -> f64 {
            let atoms: Vec<Atom> = system
                .atoms
                .iter()
                .zip(positions.iter())
                .map(|(a, &p)| Atom { z: a.z, position: p })
                .collect();
            let displaced = PeriodicSystem::new(atoms, None);
            let mut o = options.clone();
            o.initial_atomic_charges = Some(eval.electronic.atomic_charges.clone());
            o.initial_shell_charges = Some(eval.electronic.shell_charges.clone());
            let d_eval = calc.evaluate(&displaced, &template, &o).unwrap();
            let omega = crate::nn::tda_gradient::frozen_amplitude_excitation_energy(
                &displaced,
                &d_eval.overlaid_model,
                &d_eval.electronic,
                &reference_mos,
                &reference_amplitudes,
                tda_options,
            )
            .unwrap();
            d_eval.electronic.total_free + omega
        };
        let base_pos: Vec<Vec3> = system.atoms.iter().map(|a| a.position).collect();
        let step = 1.0e-4;
        let mut max_diff = 0.0_f64;
        for a in 0..system.atoms.len() {
            for axis in 0..3 {
                let mut plus = base_pos.clone();
                let mut minus = base_pos.clone();
                match axis {
                    0 => {
                        plus[a].x += step;
                        minus[a].x -= step;
                    }
                    1 => {
                        plus[a].y += step;
                        minus[a].y -= step;
                    }
                    _ => {
                        plus[a].z += step;
                        minus[a].z -= step;
                    }
                }
                let fd = (excited_energy_at(&plus) - excited_energy_at(&minus)) / (2.0 * step);
                let ana = match axis {
                    0 => analytic[a].x,
                    1 => analytic[a].y,
                    _ => analytic[a].z,
                };
                max_diff = max_diff.max((fd - ana).abs());
            }
        }
        println!("NN excited-state gradient: max |analytic - FD| = {max_diff:.3e} Eh/bohr");
        assert!(
            max_diff < 1.0e-6,
            "NN excited-state gradient vs energy FD: {max_diff:.3e} Eh/bohr"
        );
        // The omega parameter response must be doing real work: the
        // ground-state-only seeding has to disagree with the FD.
        let ground_only = {
            let g0 = calc
                .head_gradients(&system, &template, &options, &eval)
                .unwrap();
            let corr = calc.parameter_response_gradient(&eval, &g0).unwrap();
            let fixed = crate::td_gfn2_excited_state_gradient(
                &system,
                &eval.overlaid_model,
                td_options,
            )
            .unwrap()
            .gradient;
            fixed
                .iter()
                .zip(corr.iter())
                .map(|(f, c)| *f + *c)
                .collect::<Vec<_>>()
        };
        let mut omega_share = 0.0_f64;
        for (full, g_only) in analytic.iter().zip(ground_only.iter()) {
            omega_share = omega_share.max((*full - *g_only).norm());
        }
        println!("  d omega/dp share of the correction: {omega_share:.3e} Eh/bohr");
        assert!(
            omega_share > 1.0e-6,
            "the d omega/dp term is suspiciously small: {omega_share:.3e}"
        );
    }

    /// Regression guard for the periodic parameter-gradient staleness bug:
    /// the image-pair list carries each pair's H0 PREFACTOR, so reusing a
    /// cached list across probes silently zeroed every gradient class that
    /// moves that prefactor (the Wolfsberg globals, `shell.poly`, `atom.en`).
    /// `global.ks` came out exactly 0.0 against a true -5.7e-1 and the
    /// periodic force check only missed by 3.4e-6, which is why this compares
    /// the frozen-orbital `dE/d(head output)` with the FD of the FULLY
    /// re-converged periodic SCC total, class by class.
    #[test]
    fn periodic_frozen_head_gradients_match_full_scf_fd() {
        let calc = test_calculator();
        let template = Gfn2PbcModel::new(calc.base.clone());
        let system = h2_in_cell(1.4, 9.0);
        let options = periodic_options();
        let eval = calc.evaluate(&system, &template, &options).unwrap();
        let hg = calc
            .head_gradients(&system, &template, &options, &eval)
            .unwrap();
        let numbers: Vec<u8> = system.atoms.iter().map(|a| a.z).collect();
        let scf_total = |outputs: &HashMap<String, Matrix>| -> f64 {
            let overlaid = crate::nn::overlay::build_overlaid_parameters(
                &calc.base,
                &numbers,
                &calc.schema,
                outputs,
                &calc.scales,
            )
            .unwrap();
            let mut m = template.clone();
            m.params = overlaid;
            let mut o = options.clone();
            o.initial_atomic_charges = Some(eval.electronic.atomic_charges.clone());
            o.initial_shell_charges = Some(eval.electronic.shell_charges.clone());
            run_electronic_core(&system, &m, o).unwrap().total_internal
        };
        let step = 1.0e-4;
        // One probe per class that reaches H2: the diagonal level, the
        // Slater exponent (basis-moving), and a Wolfsberg global (the class
        // the staleness bug zeroed).
        let mut checked = 0usize;
        for (name, idx) in [("shell.lev", 0usize), ("shell.exp", 0), ("global.ks", 0)] {
            let mut plus = eval.head_outputs.clone();
            plus.get_mut(name).unwrap().as_mut_slice()[idx] += step;
            let mut minus = eval.head_outputs.clone();
            minus.get_mut(name).unwrap().as_mut_slice()[idx] -= step;
            let full_fd = (scf_total(&plus) - scf_total(&minus)) / (2.0 * step);
            let frozen = hg[name].as_slice()[idx];
            println!(
                "periodic variational {name}[{idx}]: frozen {frozen:.10e} vs full-SCF FD \
                 {full_fd:.10e}"
            );
            assert!(
                full_fd.abs() > 1.0e-3,
                "{name}[{idx}] must be a live probe on this fixture, got {full_fd:.3e}"
            );
            assert!(
                (frozen - full_fd).abs() < 2.0e-7 * (1.0 + full_fd.abs()),
                "periodic frozen {name}[{idx}]: {frozen:.10e} vs full-SCF FD {full_fd:.10e}"
            );
            checked += 1;
        }
        assert_eq!(checked, 3);
    }
    /// The periodic frozen-orbital functional must reproduce the converged
    /// periodic total at the reference parameters — the identity that makes
    /// its parameter derivatives the exact relaxed `dE/dp`.
    #[test]
    fn periodic_frozen_functional_reproduces_the_converged_total() {
        let calc = test_calculator();
        let template = Gfn2PbcModel::new(calc.base.clone());
        let system = h2_in_cell(1.4, 9.0);
        let options = periodic_options();
        let eval = calc.evaluate(&system, &template, &options).unwrap();
        let frozen = crate::nn::param_grad::frozen_orbital_energy(
            &system,
            &eval.overlaid_model,
            &options,
            &eval.electronic,
        )
        .unwrap();
        let diff = (frozen - eval.electronic.total_internal).abs();
        assert!(
            diff < 1.0e-9,
            "periodic frozen functional off the converged total by {diff:.3e}"
        );
    }

    /// Under the DEFAULT mode a saturated head is reported and NOT acted on.
    ///
    /// This is the v0.6.0 behaviour change, and it needs its own pin because
    /// the old behaviour and the new one differ only in whether a field is set
    /// or an energy is replaced — an accidental revert would still produce a
    /// converged, plausible number.
    #[test]
    fn default_mode_reports_saturation_without_substituting() {
        let calc = test_calculator();
        let template = Gfn2PbcModel::new(calc.base.clone());
        let system = water(0.0);
        let options = tight_options();
        // A threshold nothing can satisfy, so the extrapolation branch fires
        // on a perfectly ordinary evaluation.
        let policy = NnFallbackPolicy {
            mode: FallbackMode::Invalid,
            saturation_threshold: 1.0e-12,
            element_coverage: false,
        };
        let eval = calc
            .evaluate_with_fallback(&system, &template, &options, &policy)
            .unwrap();
        assert!(!eval.used_fallback, "default mode must not substitute on saturation");
        assert!(eval.fallback_reason.is_empty());
        assert!(
            eval.extrapolation_warning.starts_with("head saturation "),
            "the evidence must still be REPORTED, got {:?}",
            eval.extrapolation_warning
        );
        // And the answer is the learned one, bit for bit.
        let strict = calc.evaluate(&system, &template, &options).unwrap();
        assert_eq!(
            eval.electronic.total_free.to_bits(),
            strict.electronic.total_free.to_bits(),
            "reporting-only mode must not perturb the evaluation"
        );
    }

    /// CLAMP saturation (`>= 1.0`) also stops substituting under the default
    /// mode.
    ///
    /// The clamp and the threshold are SEPARATE branches of the decision — the
    /// clamp used to trip "whatever `saturation_threshold` says" — so pinning
    /// the threshold branch alone would leave the louder of the two untested.
    /// This drives the genuinely clamp-saturated fixture instead of a normal
    /// molecule under an impossible threshold.
    #[test]
    fn default_mode_reports_clamp_saturation_without_substituting() {
        let calc = saturating_calculator();
        let template = Gfn2PbcModel::new(calc.base.clone());
        let system = water(0.0);
        let options = tight_options();
        let eval = calc
            .evaluate_with_fallback(&system, &template, &options, &NnFallbackPolicy::default())
            .unwrap();
        assert!(
            eval.saturation_fraction() >= 1.0,
            "fixture is not clamp-saturated: {}",
            eval.saturation_fraction()
        );
        assert!(
            !eval.used_fallback,
            "default mode must not substitute even at the clamp bound"
        );
        assert!(
            eval.extrapolation_warning.contains("saturated its shift bound"),
            "the clamp must still be REPORTED, got {:?}",
            eval.extrapolation_warning
        );
        // The same fixture under `Extrapolation` does substitute — the two
        // modes must actually differ here, or this test proves nothing.
        let old = NnFallbackPolicy {
            mode: FallbackMode::Extrapolation,
            ..NnFallbackPolicy::default()
        };
        let substituted = calc
            .evaluate_with_fallback(&system, &template, &options, &old)
            .unwrap();
        assert!(substituted.used_fallback);
        assert_ne!(
            eval.electronic.total_free.to_bits(),
            substituted.electronic.total_free.to_bits(),
            "the two modes returned the same energy, so the fixture does not \
             discriminate between them"
        );
    }

    /// An element the model never trained on substitutes, and says which.
    #[test]
    fn unseen_element_falls_back_and_names_it() {
        let mut calc = test_calculator();
        // Water is H and O; declare a model that saw only hydrogen.
        calc.train_elements = Some([1u8].into_iter().collect());
        let template = Gfn2PbcModel::new(calc.base.clone());
        let system = water(0.0);
        let options = tight_options();
        let eval = calc
            .evaluate_with_fallback(
                &system,
                &template,
                &options,
                &NnFallbackPolicy::default(),
            )
            .unwrap();
        assert!(eval.used_fallback, "an unseen element must fall back");
        assert!(
            eval.fallback_reason.contains("[8]"),
            "the reason must name the uncovered element, got {:?}",
            eval.fallback_reason
        );
        // Same model, coverage switched off: no substitution.
        let permissive = NnFallbackPolicy {
            element_coverage: false,
            ..NnFallbackPolicy::default()
        };
        let open = calc
            .evaluate_with_fallback(&system, &template, &options, &permissive)
            .unwrap();
        assert!(!open.used_fallback, "--nn-element-coverage off must disable it");
    }

    /// A model that does not RECORD its training elements cannot be checked,
    /// and silence must not be read as coverage.
    #[test]
    fn unrecorded_training_elements_skip_the_coverage_check() {
        let calc = test_calculator();
        assert!(calc.train_elements.is_none(), "the fixture records nothing");
        let template = Gfn2PbcModel::new(calc.base.clone());
        let eval = calc
            .evaluate_with_fallback(
                &water(0.0),
                &template,
                &tight_options(),
                &NnFallbackPolicy::default(),
            )
            .unwrap();
        assert!(!eval.used_fallback);
        assert!(eval.fallback_reason.is_empty());
    }
}
