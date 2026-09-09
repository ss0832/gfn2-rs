// SPDX-License-Identifier: GPL-3.0-or-later
//! **EXPERIMENTAL** exact parameter gradient of the NN-xTB FORCE loss — the
//! mixed second derivative `d2E/dR dtheta` contracted with one Cartesian
//! direction, with no finite differences anywhere.
//!
//! # What this replaces
//!
//! The force loss is `L = c |G - G_ref|^2` with `G = dE/dR`, so its parameter
//! gradient needs `grad_theta <w, G>` for the adjoint direction
//! `w = dL/dG`. `nn::train` obtained that by a DOUBLE finite difference,
//!
//! ```text
//! grad_theta <w, G> ~= [ dE/dtheta(R + tau w) - dE/dtheta(R - tau w) ] / (2 tau)
//! ```
//!
//! each side a full SCC plus a frozen-orbital head-gradient evaluation at a
//! displaced geometry: two extra SCCs per force item, every epoch, over up to
//! 2150 force items — and an O(tau^2) truncation on top.
//!
//! # The exact object
//!
//! Writing `theta` for the BOUNDED head outputs (the network's parameter
//! shifts) and `G_th = dE/dtheta` for the analytic frozen-orbital head
//! gradients ([`crate::nn::param_grad::frozen_energy_head_gradients`]), the
//! FD above measures the TOTAL derivative of the head gradients along the
//! physical path `tau -> (R + tau w, theta(R + tau w))`:
//!
//! ```text
//! S_th := d/dtau G_th(R + tau w)
//!       = M_{w,th}                                    (frozen mixed block)
//!       + sum_th' K_{th,th'} J_{w,th'}                (theta-theta block)
//! M_{w,th}   = sum_a w_a d2E_frozen/dR_a dth |_{P,W}
//!            + Tr(dP/dR_w . A_th) + Tr(dW/dR_w . B_th)
//! K_{th,th'} = d2E_frozen/dth dth' |_{P,W}
//!            + Tr(P^{(th')} . A_th) + Tr(W^{(th')} . B_th)
//! A_th = d2E_frozen/dP dth,   B_th = d2E_frozen/dW dth  (= -dS/dth, zeta only)
//! ```
//!
//! with `J_{w,th} = sum_a w_a dtheta_th/dR_a` the encoder Jacobian contracted
//! with `w` (ONE forward-mode tape tangent). These are exactly the Eq. 25
//! blocks of [`super::hessian_analytic`] — but that module contracts them the
//! OTHER way (over `theta` with `J`, keeping two Cartesian indices free),
//! while the force adjoint needs them THETA-RESOLVED with the Cartesian index
//! contracted against `w`.
//!
//! Because both folds ride the SAME `A_th`/`B_th` operators, the two response
//! densities combine into one:
//!
//! ```text
//! dP_tot = sum_a w_a dP/dR_a + P^{(J_w)},   dW_tot likewise
//! S_th   = [frozen mixed]_{w,th} + [frozen K]_{th, J_w}
//!        + Tr(dP_tot . A_th) + Tr(dW_tot . B_th)
//! ```
//!
//! and `dP_tot` is precisely the total density response along the physical
//! path — the analytic replacement for the two displaced SCCs.
//!
//! # How the theta resolution is obtained (reuse, not re-derivation)
//!
//! Every family block builder in [`super::hessian_analytic`] and its three
//! family modules is written GENERICALLY over a list of parameter directions
//! `tangents[b]` (head name -> bounded head-output tangent). Nothing in them
//! requires those directions to be encoder Jacobian columns. Feeding a
//! direction list whose entries are ONE-HOT in a single head-output component
//! therefore returns the theta-RESOLVED blocks:
//!
//! ```text
//! dirs[0] = J_w,  dirs[1 + i] = e_{slot i}
//! mix[a][1 + i]      = d2E_frozen/dR_a d(theta_slot_i)
//! k[1 + i][0]        = sum_th' K_{slot_i, th'} J_{w,th'}
//! a_ops[1 + i]       = A_{slot_i},   b_ops[1 + i] = B_{slot_i}
//! a_ops[0]           = A^{(J_w)}  (the parameter-CPHF drive)
//! ```
//!
//! The builders size their output by `ndim = 3 nat`, so the slots are
//! processed in BATCHES of `ndim - 1` (direction 0 is always `J_w`, so every
//! batch can read its own `k[.][0]` column, including the `shell.exp` CROSS
//! corner in both orientations).
//!
//! ALL SIX family builders are called directly — the three in
//! [`super::hessian_analytic`]
//! ([`repulsion_family_blocks`], [`charge_family_blocks`],
//! [`onsite_family_blocks`], through its [`FamilyInputs`]) and the three
//! family modules'. There is no second copy of any walk here, so the two
//! assemblies cannot disagree about a family block by construction, and the
//! traps those docs record — the Mulliken metric `dq/dR|_P = -rho(P, dS/dR)`
//! of the charge family, the dense `dCN/dR` fold of the band family — are
//! fixed once, in one place. `IMPLEMENTED_HEADS`, `scc_response_fock` and
//! `trace_product` are shared for the same reason.
//!
//! An earlier revision of this module carried direction-generic
//! REIMPLEMENTATIONS of the three `hessian_analytic` walks (~1100 lines),
//! because they were private there. Making them `pub(crate)` deleted all of
//! it at bit-identical results: nothing in those walks ever assumed its
//! directions were encoder Jacobian columns.
//!
//! # Scope and gating
//!
//! Molecular, closed shell, non-fallback, every schema head in
//! [`IMPLEMENTED_HEADS`], fourth-order coefficient zero — the same domain as
//! [`super::hessian_analytic::analytic_hessian`]. Anything else is an
//! explicit error so the caller falls back to the double FD, exactly as
//! `nn::train`'s `FREQ_ANALYTIC_STATE` switch already does for the frequency
//! Hessian.
//!
//! # Cost — MEASURED, and the reason this is not on by default
//!
//! `force_adjoint_cost_vs_double_fd` / `force_adjoint_cost_breakdown`
//! (full v0.5.0 schema, `--ignored`):
//!
//! ```text
//!  3 atoms   67 slots   9 batches   analytic 0.264 s   double FD 0.021 s
//! 21 atoms  337 slots   6 batches   analytic 13.55 s   double FD 1.811 s
//!
//! 21-atom split: Cphf3Context (63 solves) 1.41 s; per batch 2.21 s =
//!   exp 1.417 | band 0.476 | d4 0.124 | charge 0.100 | aes 0.085 | rep 0.009
//! ```
//!
//! So the exact route is 8-13x SLOWER than the finite difference it replaces,
//! and the trainer must keep the FD unless something changes. The premise
//! that the double FD is expensive does not survive measurement at these
//! sizes: its two extra SCCs are cheap, while a mixed SECOND derivative needs
//! objects of Hessian-level cost.
//!
//! Where it goes, and what each fix is worth (21 atoms):
//!
//! 1. **`exp_family_blocks`, 1.42 s x 6 batches = 8.5 s — the bottleneck.**
//!    Its cost is an AO-pair walk over second exponent derivatives and scales
//!    as `nao^2`, essentially INDEPENDENTLY of how many directions it is
//!    handed (water 0.024 s at `nao = 6`, 21 atoms 1.417 s at `nao = 42`:
//!    a 49x ratio for `nao^2 = 49x`, against a 343x prediction if the
//!    direction count mattered). It is called once per batch only because the
//!    `shell.exp` CROSS corner needs the OTHER families' conjugates, and only
//!    `3N - 1` slots' worth fit in one call. Computing that cross here —
//!    contract the `J_w`-direction exponent tangents `dS/dzeta.J_w`,
//!    `dq/dzeta.J_w`, `dM/dzeta.J_w` against each slot's conjugate, which
//!    this module already has — would collapse six calls to one: ~7.1 s.
//! 2. **`Cphf3Context`, 1.41 s.** All `3N` Cartesian solves, then contracted
//!    with `w`; a single `w`-contracted right-hand side would do. The
//!    per-coordinate metric RHS builders that needs
//!    (`add_gamma_metric_scc_rhs`, `add_gamma_metric_aes_rhs`,
//!    `gamma_cartesian_ao_derivative_matrices`) are private to
//!    `cphf::gamma`/`cphf::rhs_gamma`, so the `3N` context is what ships:
//!    ~1.4 s. (The parameter-direction response is already a SINGLE solve.)
//! 3. **`onsite_family_blocks`, 0.48 s x 2.** Slot-resolved in one pass
//!    instead of batched: ~0.5 s.
//!
//! All three together land near 4 s against the FD's 1.8 s — still short.
//! Actually winning needs the family walks themselves rewritten slot-resolved
//! (one AO pass emitting every slot's block at once) rather than probed with
//! one-hot directions, which is a change inside the family modules.
//!
//! What the exact route buys today, at that price: no `O(tau^2)` truncation
//! in the force-loss gradient (the FD's own `h`-level error is ~1e-5 relative
//! on water), and no displaced SCC — so a force item can never fail with
//! "force-loss displaced SCC did not converge". The ratio also improves with
//! size (12.6x at 3 atoms, 7.5x at 21), because the FD's two SCCs scale worse
//! than these `nao^2` walks.

use std::collections::HashMap;

use crate::cphf::{
    add_occupied_metric_density_response, add_occupied_metric_energy_weighted_response,
    solve_gamma_parameter_cphf_response, AoDerivativeOptions, CphfAesResponseOptions, CphfOptions,
};
use crate::electronic::{ElectronicOptions, ElectronicResult};
use crate::error::{Gfn2Error, Result};
use crate::linalg::Matrix;
use crate::math::Vec3;
use crate::nn::tape::NodeId;
use crate::system::PeriodicSystem;

use super::calculator::{NnCalculator, NnEvaluation};
use super::hessian_analytic::{
    charge_family_blocks, onsite_family_blocks, repulsion_family_blocks, scc_response_fock,
    trace_product, EncoderSecondOrder, FamilyInputs,
};
use super::hessian_exp_family::CrossConjugate;

/// Head families whose theta-resolved force-adjoint blocks are implemented —
/// the SAME constant the analytic Hessian gates on, shared rather than copied
/// so the two assemblies cannot drift apart (they run the same family
/// builders, so a head covered by one and not the other would be a bug, not a
/// staging state).
pub(crate) use super::hessian_analytic::IMPLEMENTED_HEADS;

/// One scalar head-output component: the theta index the blocks are resolved
/// in.
#[derive(Clone, Debug)]
struct Slot {
    head: String,
    row: usize,
    col: usize,
}

/// `dE/dtheta`-shaped force adjoint `S_th = d/dtau [dE/dtheta](R + tau w)`,
/// in BOUNDED head-output units — the same shape and units as
/// [`crate::nn::param_grad::frozen_energy_head_gradients`], so it can be fed
/// to the tape exactly like the energy-loss seeds.
///
/// `eval` must be the calculator's CONVERGED evaluation for `system` and `w`
/// one displacement vector per atom. The `template` argument the sibling
/// entry points carry is deliberately absent: every parameter this needs is
/// already in `eval.overlaid_model`, and an unused argument is a lie about
/// what the result depends on.
///
/// Returns an explicit error (never a silently wrong map) outside the
/// implemented domain — molecular, closed shell, non-fallback, schema covered
/// by [`IMPLEMENTED_HEADS`], fourth-order coefficient zero.
///
pub(crate) fn force_adjoint_head_gradients(
    calc: &NnCalculator,
    system: &PeriodicSystem,
    options: &ElectronicOptions,
    eval: &NnEvaluation,
    w: &[Vec3],
) -> Result<HashMap<String, Matrix>> {
    let (slots, parts) = force_adjoint_parts(calc, system, options, eval, w)?;
    let mut out = zero_like(&eval.head_outputs);
    for (slot, part) in slots.iter().zip(parts.iter()) {
        let m = out.get_mut(&slot.head).ok_or_else(|| {
            Gfn2Error::InvalidInput(format!("force adjoint: unknown head {:?}", slot.head))
        })?;
        m[(slot.row, slot.col)] = part.mixed + part.k_theta + part.fold;
    }
    Ok(out)
}

/// The three separable contributions to one slot's adjoint. Kept apart so the
/// acceptance tests can MEASURE each — a blockwise-zero contribution that a
/// refactor drops shows up as an unchanged residual instead of hiding inside a
/// passing total (the lesson `hessian_analytic`'s tests record).
#[derive(Clone, Copy, Debug, Default)]
struct AdjointParts {
    /// `sum_a w_a d2E_frozen/dR_a dth |_{P,W}`.
    mixed: f64,
    /// `sum_th' K_{th,th'} J_{w,th'}` (frozen theta-theta, incl. the
    /// `shell.exp` cross corner in both orientations).
    k_theta: f64,
    /// `Tr(dP_tot . A_th) + Tr(dW_tot . B_th)`.
    fold: f64,
}

fn force_adjoint_parts(
    calc: &NnCalculator,
    system: &PeriodicSystem,
    options: &ElectronicOptions,
    eval: &NnEvaluation,
    w: &[Vec3],
) -> Result<(Vec<Slot>, Vec<AdjointParts>)> {
    let _scope = crate::profile::scope("nn::force_adjoint_head_gradients");
    let nat = system.atoms.len();
    let ndim = 3 * nat;
    guard_domain(calc, system, eval, w)?;

    let electronic = &eval.electronic;
    let model = &eval.overlaid_model;
    let nao = electronic.basis.len();

    // ---- encoder: the w-contracted Jacobian column J_w --------------------
    let j_w = encoder_direction_tangent(calc, eval, w)?;

    // ---- theta slots and their one-hot directions -------------------------
    let slots = enumerate_slots(eval, electronic);
    if slots.is_empty() {
        return Ok((slots, Vec::new()));
    }

    let open_shell = electronic.unpaired_electrons != 0
        || electronic.spin_polarization_energy != 0.0;

    // ---- geometric response, contracted with w ----------------------------
    //
    // Closed shell keeps the `Cphf3Context` (its `mos`/`eps`/`occupations`/
    // `kernel` are also what the closed-shell parameter solve below needs).
    // Open shell has no single-channel reference to put in that context, so the
    // whole response — geometric AND parameter-direction — goes through the
    // spin path in one call.
    let ctx = if open_shell {
        None
    } else {
        let _s = crate::profile::scope("nn::force_adjoint_cphf3");
        Some(crate::third_derivatives::cphf3::Cphf3Context::build(
            system,
            model,
            electronic,
            options.enable_d4,
            options.enable_aes_scf,
        )?)
    };
    let mut dp_tot = Matrix::zeros(nao, nao);
    let mut dw_tot = Matrix::zeros(nao, nao);
    if let Some(ctx) = ctx.as_ref() {
        for a in 0..ndim {
            let wa = cartesian_component(w, a);
            if wa == 0.0 {
                continue;
            }
            axpy(&mut dp_tot, &ctx.dp[a], wa);
            axpy(&mut dw_tot, &ctx.dw[a], wa);
        }
    }

    // ---- batched theta-resolved blocks ------------------------------------
    let batch = ndim.saturating_sub(1).max(1);
    let mut adjoint = vec![AdjointParts::default(); slots.len()];
    let mut param_response_done = false;
    for chunk_start in (0..slots.len()).step_by(batch) {
        let chunk: &[Slot] = &slots[chunk_start..(chunk_start + batch).min(slots.len())];
        let dirs = build_directions(eval, &j_w, chunk, ndim);
        let blocks = family_blocks(calc, system, options, eval, dirs)?;
        // The parameter-direction response is driven by direction 0 (`J_w`),
        // which every batch carries — solve it once, on the first batch.
        if !param_response_done {
            match ctx.as_ref() {
                Some(ctx) => {
                    let (dp_param, dw_param) =
                        parameter_direction_response(system, options, eval, ctx, &blocks)?;
                    axpy(&mut dp_tot, &dp_param, 1.0);
                    axpy(&mut dw_tot, &dw_param, 1.0);
                }
                None => {
                    // ONE parameter direction (`J_w`), not `ndim` of them: the
                    // force adjoint's directions are head slots, and only
                    // direction 0 drives this response.
                    //
                    // The RELAXED spin solver supplies the whole metric
                    // right-hand side itself, so the drive must have the SCC
                    // kernel-response fold REMOVED — the mirror image of the
                    // closed-shell branch, which hands `a_ops` over whole and
                    // adds the occupied-metric half by hand because its solver
                    // adds neither.
                    let mut drive = blocks.a_ops[0].clone();
                    for (d, m) in drive
                        .as_mut_slice()
                        .iter_mut()
                        .zip(blocks.metric_kernel_ops[0].as_slice())
                    {
                        *d -= *m;
                    }
                    let perturbations = [(drive, blocks.s_ops[0].clone())];
                    // The SAME call returns the geometric response, which is a
                    // property of the reference and not of the batch — so the
                    // open-shell path takes both halves here, once, where the
                    // closed-shell path took the geometric half from
                    // `Cphf3Context` before the loop.
                    let (dp_geo, dw_geo, dp_param, dw_param) =
                        super::hessian_analytic::open_shell_response_folds(
                            system,
                            options,
                            eval,
                            &perturbations,
                        )?;
                    for a in 0..ndim {
                        let wa = cartesian_component(w, a);
                        if wa == 0.0 {
                            continue;
                        }
                        axpy(&mut dp_tot, &dp_geo[a], wa);
                        axpy(&mut dw_tot, &dw_geo[a], wa);
                    }
                    axpy(&mut dp_tot, &dp_param[0], 1.0);
                    axpy(&mut dw_tot, &dw_param[0], 1.0);
                }
            }
            param_response_done = true;
        }
        for (i, _slot) in chunk.iter().enumerate() {
            let b = i + 1;
            let mut mixed = 0.0;
            for a in 0..ndim {
                let wa = cartesian_component(w, a);
                if wa != 0.0 {
                    mixed += wa * blocks.mix[(a, b)];
                }
            }
            adjoint[chunk_start + i] = AdjointParts {
                mixed,
                k_theta: blocks.k[(b, 0)],
                fold: trace_product(&dp_tot, &blocks.a_ops[b])
                    + trace_product(&dw_tot, &blocks.b_ops[b]),
            };
        }
    }
    Ok((slots, adjoint))
}

/// Accumulate `scale * grad_weights <w, G>` into `acc` (ParamSet order) — the
/// complete force-loss parameter gradient, the drop-in replacement for the
/// trainer's two displaced `accumulate_param_grads` calls.
///
/// The head-gradient map alone is NOT the whole gradient. With
/// `E(R, weights) = E_scc(R, theta(R, weights))`,
///
/// ```text
/// d2E/dR_w dweights = sum_th S_th dtheta_th/dweights          (1)
///                   + sum_th G_th d2theta_th/dR_w dweights    (2)
/// ```
///
/// and (2) is an ENCODER second derivative that no seed vector can express:
/// the trainer's double FD picked it up implicitly because it back-propagated
/// the DISPLACED tape. Here it is exact and explicit — one
/// [`crate::nn::tape::Tape::backward_with_tangent`] whose value tangents are
/// the encoder's `w` direction, whose adjoint seeds are `G_th` and whose seed
/// TANGENTS are `S_th`, so the returned adjoint tangent of every parameter
/// leaf is exactly `(1) + (2)`.
///
/// `head_grads` must be `G_th` at this geometry (the trainer's
/// `comp.head_grads`).
///
#[allow(clippy::too_many_arguments)]
pub(crate) fn accumulate_force_adjoint_param_grads(
    calc: &NnCalculator,
    system: &PeriodicSystem,
    options: &ElectronicOptions,
    eval: &NnEvaluation,
    head_grads: &HashMap<String, Matrix>,
    w: &[Vec3],
    scale: f64,
    acc: &mut [Option<Matrix>],
) -> Result<()> {
    let _scope = crate::profile::scope("nn::force_adjoint_param_grads");
    if scale == 0.0 {
        return Ok(());
    }
    let s_th = force_adjoint_head_gradients(calc, system, options, eval, w)?;
    let mut seeds: Vec<(NodeId, Matrix)> = Vec::with_capacity(eval.head_nodes.len());
    let mut seed_tangents: Vec<(NodeId, Matrix)> = Vec::with_capacity(eval.head_nodes.len());
    for (name, (node, value)) in &eval.head_nodes {
        let g = head_grads.get(name).ok_or_else(|| {
            Gfn2Error::InvalidInput(format!("force adjoint: missing head gradient {name:?}"))
        })?;
        let s = s_th
            .get(name)
            .cloned()
            .unwrap_or_else(|| Matrix::zeros(value.rows(), value.cols()));
        seeds.push((*node, scaled(g, scale)));
        seed_tangents.push((*node, scaled(&s, scale)));
    }
    let (radial_dot, sh_dot) = calc.encoder.leaf_tangents(&eval.graph, w)?;
    let value_tangents = eval.tape.forward_tangent(&[
        (eval.handles.radial_leaf, radial_dot),
        (eval.handles.sh_leaf, sh_dot),
    ])?;
    let (_, adjoint_tangents) =
        eval.tape
            .backward_with_tangent(&seeds, &seed_tangents, &value_tangents)?;
    for (i, &leaf) in eval.handles.param_leaves.iter().enumerate() {
        let Some(g) = adjoint_tangents[leaf].as_ref() else {
            continue;
        };
        match &mut acc[i] {
            Some(existing) => {
                for (e, v) in existing.as_mut_slice().iter_mut().zip(g.as_slice()) {
                    *e += *v;
                }
            }
            None => acc[i] = Some(g.clone()),
        }
    }
    Ok(())
}

// ===========================================================================
// framework
// ===========================================================================

fn guard_domain(
    calc: &NnCalculator,
    system: &PeriodicSystem,
    eval: &NnEvaluation,
    w: &[Vec3],
) -> Result<()> {
    if system.lattice.is_some() {
        return Err(Gfn2Error::InvalidInput(
            "force-loss analytic adjoint: molecular references only (the frozen-orbital head \
             gradients it differentiates are molecule-only)"
                .to_string(),
        ));
    }
    if w.len() != system.atoms.len() {
        return Err(Gfn2Error::InvalidInput(format!(
            "force-loss analytic adjoint: direction has {} atoms, system has {}",
            w.len(),
            system.atoms.len()
        )));
    }
    if eval.used_fallback {
        return Err(Gfn2Error::InvalidInput(
            "force-loss analytic adjoint: the evaluation fell back to plain GFN2 (Delta-p = 0), \
             so there is no parameter shift to differentiate"
                .to_string(),
        ));
    }
    // Open shell needs no guard: both response solves route through the coupled
    // two-channel spin CPHF, exactly as the analytic NN Hessian's
    // `open_shell_response_folds` does (which this calls). The family blocks
    // need no spin work of their own — every implemented head couples to a
    // SPIN-SUMMED quantity, so each `A_th`/`B_th` operator is already the right
    // object.
    if crate::electronic::fourth_order_coefficient() != 0.0 {
        return Err(Gfn2Error::InvalidInput(
            "force-loss analytic adjoint: the quartic (fourth-order) charge sector is not \
             implemented; run with the fourth-order coefficient at zero"
                .to_string(),
        ));
    }
    let mut missing: Vec<String> = calc
        .schema
        .head_specs()
        .iter()
        .map(|s| s.name.clone())
        .filter(|n| !IMPLEMENTED_HEADS.contains(&n.as_str()))
        .collect();
    missing.sort();
    if !missing.is_empty() {
        return Err(Gfn2Error::InvalidInput(format!(
            "force-loss analytic adjoint: mixed blocks not implemented for head(s) {missing:?}"
        )));
    }
    Ok(())
}

/// `J_w[head] = sum_a w_a dtheta/dR_a`, in BOUNDED head-output units: one
/// forward-mode tangent of the encoder/head tape along `w`.
fn encoder_direction_tangent(
    calc: &NnCalculator,
    eval: &NnEvaluation,
    w: &[Vec3],
) -> Result<HashMap<String, Matrix>> {
    let (radial_dot, sh_dot) = calc.encoder.leaf_tangents(&eval.graph, w)?;
    let value_tangents = eval.tape.forward_tangent(&[
        (eval.handles.radial_leaf, radial_dot),
        (eval.handles.sh_leaf, sh_dot),
    ])?;
    let mut out = HashMap::new();
    for (name, (node, value)) in &eval.head_nodes {
        let t = value_tangents[*node]
            .clone()
            .unwrap_or_else(|| Matrix::zeros(value.rows(), value.cols()));
        out.insert(name.clone(), t);
    }
    Ok(out)
}

/// Every head-output component that can move the energy. Shell-wise heads are
/// laid out `(nat, MAX_SHELL_SLOTS)`; slots past an atom's shell count address
/// nothing and are skipped rather than solved for zero.
fn enumerate_slots(eval: &NnEvaluation, electronic: &ElectronicResult) -> Vec<Slot> {
    let nat = electronic
        .basis
        .shells
        .iter()
        .map(|s| s.atom_index + 1)
        .max()
        .unwrap_or(0);
    let mut shells_per_atom = vec![0usize; nat];
    for s in &electronic.basis.shells {
        shells_per_atom[s.atom_index] += 1;
    }
    let mut names: Vec<&String> = eval.head_outputs.keys().collect();
    names.sort();
    let mut out = Vec::new();
    for name in names {
        let m = &eval.head_outputs[name];
        let shellwise = name.starts_with("shell.");
        for row in 0..m.rows() {
            for col in 0..m.cols() {
                if shellwise && (row >= shells_per_atom.len() || col >= shells_per_atom[row]) {
                    continue;
                }
                out.push(Slot {
                    head: name.clone(),
                    row,
                    col,
                });
            }
        }
    }
    out
}

/// Direction list for one batch: index 0 is `J_w`, indices `1..=chunk.len()`
/// are one-hot in a single head-output component, the rest are identically
/// zero (an empty map — every family builder reads directions through
/// `get(head)` and treats a missing head as zero).
fn build_directions(
    eval: &NnEvaluation,
    j_w: &HashMap<String, Matrix>,
    chunk: &[Slot],
    ndim: usize,
) -> Vec<HashMap<String, Matrix>> {
    let mut dirs: Vec<HashMap<String, Matrix>> = Vec::with_capacity(ndim);
    dirs.push(j_w.clone());
    for slot in chunk {
        let shape = &eval.head_outputs[&slot.head];
        let mut m = Matrix::zeros(shape.rows(), shape.cols());
        m[(slot.row, slot.col)] = 1.0;
        let mut map = HashMap::new();
        map.insert(slot.head.clone(), m);
        dirs.push(map);
    }
    while dirs.len() < ndim {
        dirs.push(HashMap::new());
    }
    dirs
}

/// The direction-resolved blocks of every family, summed.
struct Blocks {
    /// `mix[(a, b)] = sum_th (d2E_frozen/dR_a dth) J_b,th`.
    mix: Matrix,
    /// `k[(a, b)] = sum_th,th' J_a,th (d2E_frozen/dth dth') J_b,th'`, INCLUDING
    /// both orientations of the `shell.exp` cross corner.
    k: Matrix,
    a_ops: Vec<Matrix>,
    b_ops: Vec<Matrix>,
    s_ops: Vec<Matrix>,
    /// The SCC kernel-response part of `a_ops`, split out bit-exactly by
    /// [`super::hessian_exp_family::ExpFamilyBlocks`].
    ///
    /// Only the open-shell path needs it. The closed-shell parameter solver
    /// here is the NON-relaxed one, which adds no metric right-hand side of its
    /// own, so `a_ops` is handed to it whole; the RELAXED spin solver adds the
    /// full metric RHS internally, so its drive must be
    /// `a_ops - metric_kernel_ops` or the fold is counted twice.
    metric_kernel_ops: Vec<Matrix>,
}

/// One batch of directions, run through the SHARED family builders.
///
/// `dirs` is moved into an [`EncoderSecondOrder`] because that is the shape
/// [`FamilyInputs`] takes; its `curvature` field is the encoder's
/// `sum_th G_th d2theta/dR dR` block, which no family builder reads (only
/// `hessian_analytic`'s own assembly does), so a zero matrix is the honest
/// value here rather than a stub — this module's encoder second-order term is
/// carried by `backward_with_tangent` in
/// [`accumulate_force_adjoint_param_grads`] instead.
fn family_blocks(
    calc: &NnCalculator,
    system: &PeriodicSystem,
    options: &ElectronicOptions,
    eval: &NnEvaluation,
    dirs: Vec<HashMap<String, Matrix>>,
) -> Result<Blocks> {
    let _scope = crate::profile::scope("nn::force_adjoint_family_blocks");
    let nat = system.atoms.len();
    let ndim = 3 * nat;
    let nao = eval.electronic.basis.len();
    let model = &eval.overlaid_model;
    let electronic = &eval.electronic;
    let enc = EncoderSecondOrder {
        tangents: dirs,
        curvature: Matrix::zeros(ndim, ndim),
    };
    let fam = FamilyInputs {
        system,
        model,
        calc,
        enc: &enc,
        ndim,
    };
    let dirs = &enc.tangents;

    let (mut mix, mut k) = repulsion_family_blocks(&fam)?;
    let mut a_ops = vec![Matrix::zeros(nao, nao); ndim];

    let (band_mix, band_ops, band_k, band_h_pref) = onsite_family_blocks(&fam, electronic)?;
    add_matrix(&mut mix, &band_mix);
    add_matrix(&mut k, &band_k);
    add_ops(&mut a_ops, &band_ops);

    let (chg_mix, chg_ops, chg_k, chg_v) = charge_family_blocks(&fam, electronic)?;
    add_matrix(&mut mix, &chg_mix);
    add_matrix(&mut k, &chg_k);
    add_ops(&mut a_ops, &chg_ops);

    let (aes_mix, aes_ops, aes_k, aes_pot) = super::hessian_aes_family::aes_family_blocks(
        system,
        model,
        electronic,
        options,
        dirs,
        &calc.scales,
    )?;
    add_matrix(&mut mix, &aes_mix);
    add_matrix(&mut k, &aes_k);
    add_ops(&mut a_ops, &aes_ops);

    let (d4_mix, d4_ops, d4_k, d4_w) = super::hessian_d4_family::d4_family_blocks(
        system,
        model,
        electronic,
        options,
        dirs,
        &calc.scales,
    )?;
    add_matrix(&mut mix, &d4_mix);
    add_matrix(&mut k, &d4_k);
    add_ops(&mut a_ops, &d4_ops);

    let cross = CrossConjugate {
        h_pref: band_h_pref,
        v_shell: chg_v,
        v_atom: d4_w,
        v_aes: aes_pot,
    };
    let exp = super::hessian_exp_family::exp_family_blocks(
        system,
        model,
        electronic,
        options,
        dirs,
        &calc.scales,
        &cross,
    )?;
    add_matrix(&mut mix, &exp.mix);
    add_matrix(&mut k, &exp.k_frozen);
    for a in 0..ndim {
        for b in 0..ndim {
            k[(a, b)] += exp.k_cross[(a, b)] + exp.k_cross[(b, a)];
        }
    }
    add_ops(&mut a_ops, &exp.a_ops);

    Ok(Blocks {
        mix,
        k,
        a_ops,
        b_ops: exp.b_ops,
        s_ops: exp.s_ops,
        metric_kernel_ops: exp.metric_kernel_ops,
    })
}

/// `P^{(J_w)}`, `W^{(J_w)}`: the parameter-direction response along the
/// encoder's `w` column — ONE CPHF solve, driven by direction 0 of the
/// batch's blocks. The wiring (metric right-hand side folded into `dH`, the
/// three occupied-metric halves applied afterwards) mirrors
/// `hessian_analytic::correction_blocks` exactly; the parameter solver returns
/// the ORBITAL response only.
fn parameter_direction_response(
    system: &PeriodicSystem,
    options: &ElectronicOptions,
    eval: &NnEvaluation,
    ctx: &crate::third_derivatives::cphf3::Cphf3Context,
    blocks: &Blocks,
) -> Result<(Matrix, Matrix)> {
    let _scope = crate::profile::scope("nn::force_adjoint_param_cphf");
    let model = &eval.overlaid_model;
    let electronic = &eval.electronic;
    let nao = electronic.basis.len();
    let a_op = &blocks.a_ops[0];
    let s_op = &blocks.s_ops[0];
    let zero_overlap = Matrix::zeros(nao, nao);
    let mut drive = a_op.clone();
    if s_op.as_slice().iter().any(|v| *v != 0.0) {
        let mut dp_metric = Matrix::zeros(nao, nao);
        add_occupied_metric_density_response(&mut dp_metric, &ctx.mos, &ctx.occupations, s_op)?;
        let fock = scc_response_fock(
            system,
            model,
            electronic,
            &ctx.kernel,
            &dp_metric,
            options.enable_aes_scf,
        )?;
        add_matrix(&mut drive, &fock);
    }
    let (mut dp, mut dw) = solve_gamma_parameter_cphf_response(
        system,
        &model.params,
        &electronic.basis,
        &ctx.kernel,
        &ctx.mos,
        &ctx.eps,
        &ctx.occupations,
        &electronic.integrals.overlap,
        AoDerivativeOptions {
            cutoff: model.cutoffs.integral,
            screening_threshold: 0.0,
        },
        CphfOptions {
            tol: 1.0e-10,
            max_iter: 300,
        },
        options
            .enable_aes_scf
            .then_some(CphfAesResponseOptions {
                ewald: model.ewald,
                charged_cell: model.pbc_electrostatics.charged_cell,
                damping_cutoff: model.cutoffs.aes,
            }),
        &[(drive, s_op.clone())],
    )?;
    add_occupied_metric_density_response(&mut dp[0], &ctx.mos, &ctx.occupations, s_op)?;
    add_occupied_metric_energy_weighted_response(
        &mut dw[0],
        &ctx.mos,
        &ctx.occupations,
        &ctx.eps,
        a_op,
        s_op,
    )?;
    let response_fock = scc_response_fock(
        system,
        model,
        electronic,
        &ctx.kernel,
        &dp[0],
        options.enable_aes_scf,
    )?;
    add_occupied_metric_energy_weighted_response(
        &mut dw[0],
        &ctx.mos,
        &ctx.occupations,
        &ctx.eps,
        &response_fock,
        &zero_overlap,
    )?;
    let dw0 = dw.swap_remove(0);
    let dp0 = dp.swap_remove(0);
    Ok((dp0, dw0))
}

// ---- small helpers --------------------------------------------------------

fn cartesian_component(w: &[Vec3], a: usize) -> f64 {
    let v = w[a / 3];
    match a % 3 {
        0 => v.x,
        1 => v.y,
        _ => v.z,
    }
}

fn zero_like(outputs: &HashMap<String, Matrix>) -> HashMap<String, Matrix> {
    outputs
        .iter()
        .map(|(name, m)| (name.clone(), Matrix::zeros(m.rows(), m.cols())))
        .collect()
}

fn scaled(m: &Matrix, scale: f64) -> Matrix {
    let mut out = m.clone();
    for v in out.as_mut_slice() {
        *v *= scale;
    }
    out
}

fn axpy(dst: &mut Matrix, src: &Matrix, alpha: f64) {
    for (d, s) in dst.as_mut_slice().iter_mut().zip(src.as_slice()) {
        *d += alpha * *s;
    }
}

fn add_matrix(dst: &mut Matrix, src: &Matrix) {
    for (d, s) in dst.as_mut_slice().iter_mut().zip(src.as_slice()) {
        *d += *s;
    }
}

fn add_ops(dst: &mut [Matrix], src: &[Matrix]) {
    for (d, s) in dst.iter_mut().zip(src.iter()) {
        add_matrix(d, s);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::electronic::run_electronic_core;
    // Only the tests build a template model; the assembly itself reads the
    // OVERLAID model out of the evaluation.
    use crate::model::Gfn2PbcModel;
    use crate::nn::heads::HeadStack;
    use crate::nn::mace::{MaceConfig, MaceEncoder};
    use crate::nn::overlay::LearnSchema;
    use crate::nn::rng::Pcg32;
    use crate::params::Gfn2Parameters;
    use crate::system::Atom;

    fn water() -> PeriodicSystem {
        PeriodicSystem::new(
            vec![
                Atom {
                    z: 8,
                    position: Vec3::new(0.0, 0.0, 0.0),
                },
                Atom {
                    z: 1,
                    position: Vec3::new(1.78, 0.10, -0.05),
                },
                Atom {
                    z: 1,
                    position: Vec3::new(-0.55, 1.70, 0.08),
                },
            ],
            None,
        )
    }

    fn water_cluster(n: usize) -> PeriodicSystem {
        let mut atoms = Vec::new();
        let side = (n as f64).cbrt().ceil() as usize;
        let spacing = 5.6_f64;
        for k in 0..n {
            let (ix, iy, iz) = (k % side, (k / side) % side, k / (side * side));
            let o = Vec3::new(
                ix as f64 * spacing,
                iy as f64 * spacing,
                iz as f64 * spacing,
            );
            atoms.push(Atom { z: 8, position: o });
            atoms.push(Atom {
                z: 1,
                position: o + Vec3::new(1.78, 0.10, -0.05),
            });
            atoms.push(Atom {
                z: 1,
                position: o + Vec3::new(-0.55, 1.70, 0.08),
            });
        }
        PeriodicSystem::new(atoms, None)
    }

    /// A nonzero-shift calculator over a RESTRICTED head schema, mirroring
    /// `hessian_analytic::tests::restricted_calculator_with`.
    ///
    /// `magnitude` scales the randomized FINAL head layer, and it has to be
    /// large: the bounded output is `clamp(1e-4 z, +-1/2)`, so a default O(1)
    /// initialization gives shifts of order `1e-3` whose mixed blocks sink
    /// below the double-FD reference's own noise — a test at that amplitude
    /// passes no matter what the blocks contain. Every acceptance test below
    /// therefore also asserts the adjoint is big enough to be tested.
    fn restricted_calculator_with(heads: &[&str], magnitude: f64) -> NnCalculator {
        let base = Gfn2Parameters::bundled_gfn2().unwrap();
        let mut config = MaceConfig::tiny();
        config.channels = 4;
        config.l_max = 1;
        config.layers = 1;
        config.nu_max = 2;
        let encoder = MaceEncoder::new(config).unwrap();
        let schema = LearnSchema::from_head_names(heads.iter().copied()).unwrap();
        let heads_stack = HeadStack::new(encoder.descriptor_dim(), 8, schema.head_specs()).unwrap();
        let scales = schema.denorm_scales(&base).unwrap();
        let mut rng = Pcg32::new(2026, 25);
        let mut weights = encoder.init_params(&mut rng).unwrap();
        heads_stack.init_params(&mut weights, &mut rng).unwrap();
        let names: Vec<String> = weights
            .iter()
            .map(|(n, _)| n.to_string())
            .filter(|n| n.starts_with("head.") && (n.ends_with(".w3") || n.ends_with(".b3")))
            .collect();
        for name in names {
            for v in weights.get_mut(&name).unwrap().as_mut_slice() {
                *v = rng.normal() * magnitude;
            }
        }
        NnCalculator {
            encoder,
            heads: heads_stack,
            schema,
            scales,
            weights,
            base,
            train_elements: None,
        }
    }

    fn restricted_calculator(heads: &[&str]) -> NnCalculator {
        restricted_calculator_with(heads, 300.0)
    }

    fn tight_options() -> ElectronicOptions {
        ElectronicOptions {
            charge_tolerance: 1.0e-12,
            final_polish_iterations: 40,
            ..ElectronicOptions::default()
        }
    }

    /// Deterministic unit-norm probe direction with the rigid-translation
    /// component projected out, so it exercises the INTERNAL coordinates (the
    /// pure translation is the invariance pin, a separate test).
    fn probe_direction(nat: usize) -> Vec<Vec3> {
        let mut rng = Pcg32::new(7, 11);
        let mut w: Vec<Vec3> = (0..nat)
            .map(|_| Vec3::new(rng.normal(), rng.normal(), rng.normal()))
            .collect();
        let mut mean = Vec3::zero();
        for v in &w {
            mean = mean + *v;
        }
        mean = mean * (1.0 / nat as f64);
        for v in w.iter_mut() {
            *v = *v - mean;
        }
        let norm = w.iter().map(|v| v.norm2()).sum::<f64>().sqrt();
        for v in w.iter_mut() {
            *v = *v * (1.0 / norm);
        }
        w
    }

    fn translation_direction(nat: usize) -> Vec<Vec3> {
        let c = 1.0 / (3.0 * nat as f64).sqrt();
        vec![Vec3::new(c, c, c); nat]
    }

    /// `d/dtau G_th(R + tau w)` by CENTRAL difference — the object the
    /// trainer's double FD measures, evaluated one level up (head gradients
    /// instead of parameter gradients) so it tests the SCC contraction without
    /// the tape in the way.
    fn fd_head_gradients(
        calc: &NnCalculator,
        system: &PeriodicSystem,
        template: &Gfn2PbcModel,
        options: &ElectronicOptions,
        w: &[Vec3],
        tau: f64,
    ) -> HashMap<String, Matrix> {
        let at = |signed: f64| -> HashMap<String, Matrix> {
            let atoms: Vec<Atom> = system
                .atoms
                .iter()
                .zip(w.iter())
                .map(|(a, d)| Atom {
                    z: a.z,
                    position: a.position + *d * signed,
                })
                .collect();
            let displaced = PeriodicSystem::new(atoms, None);
            let eval = calc.evaluate(&displaced, template, options).unwrap();
            assert!(eval.electronic.converged, "displaced SCC did not converge");
            assert!(!eval.used_fallback, "displaced evaluation fell back");
            calc.head_gradients(&displaced, template, options, &eval)
                .unwrap()
        };
        let plus = at(tau);
        let minus = at(-tau);
        plus
            .iter()
            .map(|(name, p)| {
                let m = &minus[name];
                let mut out = Matrix::zeros(p.rows(), p.cols());
                for (o, (a, b)) in out
                    .as_mut_slice()
                    .iter_mut()
                    .zip(p.as_slice().iter().zip(m.as_slice()))
                {
                    *o = (a - b) / (2.0 * tau);
                }
                (name.clone(), out)
            })
            .collect()
    }

    /// Residual gate, RELATIVE to the largest block the assembly had to get
    /// right. A dropped family block is orders out, so this is deliberately
    /// far tighter than "would catch a bug" — measured margins are 60x to
    /// 1000x on every family.
    const RELATIVE_GATE: f64 = 1.0e-7;
    /// Absolute floor: below this the double-FD reference is measuring its own
    /// SCC convergence noise, not the adjoint.
    const FD_FLOOR: f64 = 1.0e-12;

    /// Shared acceptance body: the analytic adjoint against the double FD at
    /// two steps plus the Richardson extrapolation `(4 D_h - D_2h)/3`, with a
    /// sensitivity guard and a per-block magnitude report.
    ///
    /// The sensitivity guard measures the largest BLOCK, not the largest
    /// total. The D4-only schema is why: its frozen mixed block (1.0e-4) and
    /// its response fold (1.2e-4) very nearly cancel, leaving a total of
    /// 9.3e-6 — a total-based guard would call that "too small to test" when
    /// it is in fact the sharpest test in the file, because two blocks an
    /// order larger than their sum both have to be right.
    fn assert_adjoint_matches_double_fd(label: &str, heads: &[&str]) {
        assert_adjoint_matches_double_fd_on(label, heads, water(), tight_options());
    }

    /// The same body on an arbitrary reference, so the open-shell path is held
    /// to the identical oracle rather than a weaker one of its own.
    fn assert_adjoint_matches_double_fd_on(
        label: &str,
        heads: &[&str],
        system: PeriodicSystem,
        options: ElectronicOptions,
    ) {
        let calc = restricted_calculator(heads);
        let template = Gfn2PbcModel::new(calc.base.clone());
        let eval = calc.evaluate(&system, &template, &options).unwrap();
        assert!(!eval.used_fallback);
        let baseline = run_electronic_core(&system, &template, options.clone()).unwrap();
        let delta = (eval.electronic.total_free - baseline.total_free).abs();
        assert!(
            delta > 1.0e-7,
            "{label}: restricted-schema shifts too small to test: {delta:.3e}"
        );
        let w = probe_direction(system.atoms.len());
        let (slots, parts) = force_adjoint_parts(&calc, &system, &options, &eval, &w).unwrap();
        assert!(!slots.is_empty(), "{label}: no head-output slots");
        let step = 2.0e-3;
        let fd_h = fd_head_gradients(&calc, &system, &template, &options, &w, step);
        let fd_2h = fd_head_gradients(&calc, &system, &template, &options, &w, 2.0 * step);
        let (mut diff_h, mut diff_rich, mut mag) = (0.0_f64, 0.0_f64, 0.0_f64);
        let mut part_mag = [0.0_f64; 3];
        let mut worst = String::new();
        for (slot, part) in slots.iter().zip(parts.iter()) {
            let v = part.mixed + part.k_theta + part.fold;
            let idx = (slot.row, slot.col);
            let a = fd_h[&slot.head][idx];
            let b = fd_2h[&slot.head][idx];
            let rich = (4.0 * a - b) / 3.0;
            diff_h = diff_h.max((v - a).abs());
            let d = (v - rich).abs();
            if d > diff_rich {
                diff_rich = d;
                worst = format!("{}[{},{}]", slot.head, slot.row, slot.col);
            }
            mag = mag.max(rich.abs());
            part_mag[0] = part_mag[0].max(part.mixed.abs());
            part_mag[1] = part_mag[1].max(part.k_theta.abs());
            part_mag[2] = part_mag[2].max(part.fold.abs());
        }
        let scale = part_mag.iter().fold(mag, |a, b| a.max(*b));
        println!(
            "{label}: analytic force adjoint vs double FD over {} slots — h {diff_h:.3e}, \
             Richardson {diff_rich:.3e} (worst {worst}); |adjoint| max {mag:.3e}; blocks \
             |mixed| {:.3e} |K.J_w| {:.3e} |fold| {:.3e}; residual/scale {:.2e}",
            slots.len(),
            part_mag[0],
            part_mag[1],
            part_mag[2],
            diff_rich / scale
        );
        assert!(
            scale > 1.0e-5,
            "{label}: the largest block is only {scale:.3e} — too small for this comparison to \
             prove anything (raise the head magnitude)"
        );
        let gate = (RELATIVE_GATE * scale).max(FD_FLOOR);
        assert!(
            diff_rich < gate,
            "{label}: analytic force adjoint disagrees with the Richardson-extrapolated \
             double FD by {diff_rich:.3e} (gate {gate:.3e} = {RELATIVE_GATE:.0e} of the \
             {scale:.3e} block scale) at {worst}"
        );
    }

    // ---- primary acceptance ----------------------------------------------

    #[test]
    fn force_adjoint_full_schema_matches_double_fd() {
        let heads: Vec<&str> = IMPLEMENTED_HEADS.to_vec();
        assert_adjoint_matches_double_fd("full schema", &heads);
    }

    /// The water CATION: an open-shell reference with a clean gap, so its
    /// channel occupations are integer and the spin CPHF takes the
    /// occupied-virtual amplitude route.
    fn water_cation() -> PeriodicSystem {
        let b = 1.8897259886_f64;
        PeriodicSystem::new(
            vec![
                Atom {
                    z: 8,
                    position: Vec3::new(0.0, -0.0024138852 * b, 0.0),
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

    fn water_cation_options() -> ElectronicOptions {
        ElectronicOptions {
            charge: 1.0,
            unpaired_electrons: Some(1),
            ..tight_options()
        }
    }

    /// A hydroxyl radical: degenerate beta pi levels smear at 300 K, so the
    /// spin CPHF takes the two-channel MERMIN route instead.
    fn hydroxyl_radical() -> PeriodicSystem {
        let b = 1.8897259886_f64;
        PeriodicSystem::new(
            vec![
                Atom {
                    z: 8,
                    position: Vec3::new(0.0, 0.0, 0.0),
                },
                Atom {
                    z: 1,
                    position: Vec3::new(0.9697 * b, 0.0, 0.0),
                },
            ],
            None,
        )
    }

    fn radical_options() -> ElectronicOptions {
        ElectronicOptions {
            unpaired_electrons: Some(1),
            ..tight_options()
        }
    }

    /// OPEN-SHELL acceptance, integer occupations: the full schema against the
    /// same Richardson-extrapolated double FD the closed-shell path answers to.
    ///
    /// Before v0.6.0 this reference was refused outright, so every open-shell
    /// force structure in training paid the double finite difference.
    #[test]
    fn force_adjoint_open_shell_full_schema_matches_double_fd() {
        let heads: Vec<&str> = IMPLEMENTED_HEADS.to_vec();
        assert_adjoint_matches_double_fd_on(
            "open shell (H2O+, integer occupations)",
            &heads,
            water_cation(),
            water_cation_options(),
        );
    }

    /// Is a residual FD NOISE or a missing term? Decisive because the two scale
    /// oppositely in the step: truncation falls like `h^2` (what survives
    /// Richardson, like `h^4`), while a noise floor in the double-FD reference
    /// GROWS like `1/h`. A FLAT residual is neither, and means the analytic
    /// side is wrong.
    ///
    /// This probe earned its keep once already. The smeared open-shell case
    /// first came in three decades above every other reference at `2.4e-8`, and
    /// the plausible story - `f' = -f(1-f)/kT` reaches ~263 Eh^-1 at 300 K, so
    /// SCC noise in a displaced reference is amplified by ~1/kT - was WRONG.
    /// The scan was flat to four digits from `5e-4` to `4e-3`, which ruled the
    /// oracle out and pointed at the analytic path; the cause was
    /// `cphf::spin_gamma`'s AES self-consistency tolerance, then `1e-8`.
    /// Tightening it left this scan reading
    /// `4.5e-11 / 7.5e-12 / 1.3e-10 / 2.1e-9` - noise floor at small step,
    /// `h^4` truncation at large - which is what a correct derivative looks
    /// like.
    ///
    /// Prints, does not assert: it characterises the comparison, not the
    /// adjoint, and the assertion belongs in the acceptance tests.
    #[test]
    #[ignore = "diagnostic: characterises the double-FD reference's own noise"]
    fn force_adjoint_smeared_fd_reference_step_scaling() {
        let heads: Vec<&str> = IMPLEMENTED_HEADS.to_vec();
        let calc = restricted_calculator(&heads);
        let template = Gfn2PbcModel::new(calc.base.clone());
        let system = hydroxyl_radical();
        let options = radical_options();
        let eval = calc.evaluate(&system, &template, &options).unwrap();
        let w = probe_direction(system.atoms.len());
        let (slots, parts) = force_adjoint_parts(&calc, &system, &options, &eval, &w).unwrap();
        println!("step      max|analytic - Richardson|");
        for &step in &[5.0e-4_f64, 1.0e-3, 2.0e-3, 4.0e-3] {
            let fd_h = fd_head_gradients(&calc, &system, &template, &options, &w, step);
            let fd_2h = fd_head_gradients(&calc, &system, &template, &options, &w, 2.0 * step);
            let mut worst = 0.0_f64;
            for (slot, part) in slots.iter().zip(parts.iter()) {
                let v = part.mixed + part.k_theta + part.fold;
                let idx = (slot.row, slot.col);
                let rich = (4.0 * fd_h[&slot.head][idx] - fd_2h[&slot.head][idx]) / 3.0;
                worst = worst.max((v - rich).abs());
            }
            println!("{step:.1e}  {worst:.3e}");
        }
    }

    /// OPEN-SHELL acceptance, FRACTIONAL occupations: the same, on a reference
    /// whose smeared channels route the spin CPHF through the Mermin response.
    ///
    /// Both open-shell tests are needed for the reason the Hessian's own
    /// carve-out records: a single open-shell example is worthless, because the
    /// broken closed-shell wiring passed H2O+ by accident while missing 5.6% of
    /// CH2's correction blocks.
    #[test]
    fn force_adjoint_smeared_open_shell_full_schema_matches_double_fd() {
        let heads: Vec<&str> = IMPLEMENTED_HEADS.to_vec();
        assert_adjoint_matches_double_fd_on(
            "open shell (OH radical, smeared occupations)",
            &heads,
            hydroxyl_radical(),
            radical_options(),
        );
    }

    // ---- per-family probes -------------------------------------------------

    #[test]
    fn force_adjoint_repulsion_family_matches_double_fd() {
        assert_adjoint_matches_double_fd(
            "repulsion",
            &["atom.repa", "atom.repb", "global.kexp"],
        );
    }

    #[test]
    fn force_adjoint_band_family_matches_double_fd() {
        assert_adjoint_matches_double_fd(
            "band",
            &[
                "shell.lev",
                "shell.kcn",
                "shell.poly",
                "atom.en",
                "global.enscale",
                "global.ks",
                "global.kp",
                "global.kd",
                "global.ksd",
                "global.kpd",
                "global.kdiff",
            ],
        );
    }

    /// `atom.arad` is the H0 polynomial PAIR RADIUS `rr = arad_i + arad_j`. It
    /// rides the band family's poly factor one derivative further in than
    /// `shell.poly` does, so it exercises `PolyFactor`'s `rr` chain:
    /// `d poly/drr`, its radial derivative, and the three second derivatives
    /// `d2poly/dp_i drr`, `d2poly/dp_j drr`, `d2poly/drr2`.
    #[test]
    fn force_adjoint_arad_family_matches_double_fd() {
        assert_adjoint_matches_double_fd("arad", &["atom.arad"]);
    }

    /// `atom.arad` against the head it shares the poly factor with: this is
    /// the only probe that reaches the MIXED `d2poly/dp drr` corner, which a
    /// single-head schema cannot see.
    #[test]
    fn force_adjoint_arad_cross_poly_matches_double_fd() {
        assert_adjoint_matches_double_fd("arad x poly", &["atom.arad", "shell.poly", "shell.lev"]);
    }

    /// `atom.rcov`, the CN counting radius, on the force-adjoint side.
    ///
    /// The adjoint shares every family block with the analytic Hessian, so
    /// this and `hessian_analytic::tests::analytic_nn_hessian_rcov_*` check the
    /// same assembly against two INDEPENDENT references — a double finite
    /// difference of the head gradients here, a finite difference of the exact
    /// NN force there. A term that is right in one convention and wrong in the
    /// other cannot pass both.
    #[test]
    fn force_adjoint_rcov_family_matches_double_fd() {
        assert_adjoint_matches_double_fd("rcov", &["atom.rcov"]);
    }

    /// `atom.rcov` against the two heads its chain actually meets: `shell.kcn`
    /// (the `h` bilinearity, i.e. the corner that exists only when both are
    /// learnable) and `atom.mpvcn` (the AES damping radius, the coordination
    /// number's other consumer).
    #[test]
    fn force_adjoint_rcov_cross_cn_consumers_matches_double_fd() {
        assert_adjoint_matches_double_fd(
            "rcov x cn-consumers",
            &["atom.rcov", "shell.kcn", "atom.mpvcn"],
        );
    }

    /// The two per-atom AES RADIUS heads. `atom.mprad` is the damping base
    /// radius `R0` and `atom.mpvcn` its valence CN; both reach the model only
    /// through the damping radius `R = R0 + (rmax - R0) sigmoid(kexp (CN - vCN
    /// - shift))`, so they exercise `RadiusJet`'s two new axes -- including the
    /// `d/dvcn == d/dshift` identity and the affine `d2R/dR0^2 = 0`.
    #[test]
    fn force_adjoint_aes_radius_family_matches_double_fd() {
        assert_adjoint_matches_double_fd("aes radius", &["atom.mprad", "atom.mpvcn"]);
    }

    /// The AES radius heads against the damping globals they share the sigmoid
    /// with: this is the probe that reaches the mixed `r0 x {kexp, shift}` and
    /// `vcn x {kexp, rmax}` curvature corners a single-head schema cannot see.
    #[test]
    fn force_adjoint_aes_radius_cross_damping_matches_double_fd() {
        assert_adjoint_matches_double_fd(
            "aes radius x damping",
            &[
                "atom.mprad",
                "atom.mpvcn",
                "global.aesexp",
                "global.aesshift",
                "global.aesrmax",
                "atom.dpol",
            ],
        );
    }

    #[test]
    fn force_adjoint_charge_family_matches_double_fd() {
        assert_adjoint_matches_double_fd(
            "charge",
            &[
                "atom.gam",
                "shell.lpar",
                "atom.gam3",
                "shell.third",
                "global.gam3s",
                "global.gam3p",
                "global.gam3d1",
                "global.gam3d2",
                "global.alphaj",
            ],
        );
    }

    #[test]
    fn force_adjoint_d4_family_matches_double_fd() {
        assert_adjoint_matches_double_fd(
            "d4",
            &["global.a1", "global.a2", "global.s8", "global.s9"],
        );
    }

    #[test]
    fn force_adjoint_aes_family_matches_double_fd() {
        assert_adjoint_matches_double_fd(
            "aes",
            &[
                "atom.dpol",
                "atom.qpol",
                "global.aesdmp3",
                "global.aesdmp5",
                "global.aesexp",
                "global.aesshift",
                "global.aesrmax",
            ],
        );
    }

    #[test]
    fn force_adjoint_exp_family_matches_double_fd() {
        assert_adjoint_matches_double_fd("exp", &["shell.exp"]);
    }

    /// `shell.exp` paired with one other family: the CROSS corner of `K` is
    /// the block that belongs to no single family, and it only shows up in a
    /// mixed schema.
    #[test]
    fn force_adjoint_exp_cross_matches_double_fd() {
        assert_adjoint_matches_double_fd(
            "exp x band+charge",
            &["shell.exp", "shell.lev", "atom.gam"],
        );
    }

    // ---- physics pin -------------------------------------------------------

    /// TRANSLATION INVARIANCE. For a rigid translation `w = t` every one of
    /// the three blocks vanishes SEPARATELY, and each for its own reason:
    ///
    /// * the frozen mixed block is `sum_a t_a d2E_frozen/dR_a dth`, i.e. the
    ///   `th`-derivative of `d/dt E_frozen(R + t)`; with `P`, `W` held fixed
    ///   AS MATRICES every term of the frozen functional (repulsion, `H0`, the
    ///   Klopman-Ohno kernel, the CAMM/AES kernel, D4, the CN counting
    ///   function, and the AO overlap/moment integrals themselves) depends on
    ///   INTERAL coordinates only, so it is identically zero — including the
    ///   Mulliken metric term `-rho(P, dS/dR)`, whose `dS/dt` vanishes;
    /// * `J_w = dtheta/dt = 0` because the encoder is translation invariant,
    ///   which kills the `K . J_w` block AND the parameter-direction response
    ///   `P^{(J_w)}` it drives;
    /// * `dP/dt = 0` and `dW/dt = 0` because the AO basis translates with the
    ///   atoms, so the density MATRIX is unchanged — the response fold's other
    ///   half vanishes too.
    ///
    /// Everything is therefore zero to solver tolerance, not merely small
    /// after cancellation, which is why each block is asserted on its own.
    #[test]
    fn force_adjoint_vanishes_for_rigid_translation() {
        let heads: Vec<&str> = IMPLEMENTED_HEADS.to_vec();
        let calc = restricted_calculator(&heads);
        let template = Gfn2PbcModel::new(calc.base.clone());
        let system = water();
        let options = tight_options();
        let eval = calc.evaluate(&system, &template, &options).unwrap();
        assert!(!eval.used_fallback);
        let nat = system.atoms.len();
        let t = translation_direction(nat);
        let (slots, parts) = force_adjoint_parts(&calc, &system, &options, &eval, &t).unwrap();
        let mut worst = [0.0_f64; 3];
        let mut worst_total = 0.0_f64;
        for part in &parts {
            worst[0] = worst[0].max(part.mixed.abs());
            worst[1] = worst[1].max(part.k_theta.abs());
            worst[2] = worst[2].max(part.fold.abs());
            worst_total = worst_total.max((part.mixed + part.k_theta + part.fold).abs());
        }
        // Scale reference: the SAME schema along a non-rigid direction.
        let w = probe_direction(nat);
        let (_, internal) = force_adjoint_parts(&calc, &system, &options, &eval, &w).unwrap();
        let scale = internal
            .iter()
            .map(|p| (p.mixed + p.k_theta + p.fold).abs())
            .fold(0.0_f64, f64::max);
        println!(
            "rigid-translation pin over {} slots: |mixed| {:.3e}, |K.J_w| {:.3e}, |fold| \
             {:.3e}, |total| {:.3e}; internal-direction scale {scale:.3e}",
            slots.len(),
            worst[0],
            worst[1],
            worst[2],
            worst_total
        );
        assert!(scale > 1.0e-5, "pin scale reference too small: {scale:.3e}");
        for (i, name) in ["frozen mixed", "K . J_w", "response fold"].iter().enumerate() {
            assert!(
                worst[i] < 1.0e-9 * scale.max(1.0),
                "{name} block does not vanish under a rigid translation: {:.3e} (scale \
                 {scale:.3e})",
                worst[i]
            );
        }
        assert!(
            worst_total < 1.0e-9 * scale.max(1.0),
            "the force adjoint does not vanish under a rigid translation: {worst_total:.3e}"
        );
    }

    // ---- end-to-end parameter gradient (tape wiring) -----------------------

    /// The trainer's double-FD parameter gradient, reproduced exactly (the
    /// `Item::Force` arm of `nn::train`): displace by `+-tau w`, converge,
    /// take the frozen head gradients and back-propagate the DISPLACED tape.
    fn double_fd_param_grads(
        calc: &NnCalculator,
        system: &PeriodicSystem,
        template: &Gfn2PbcModel,
        options: &ElectronicOptions,
        w: &[Vec3],
        tau: f64,
    ) -> Vec<Option<Matrix>> {
        let mut acc: Vec<Option<Matrix>> = vec![None; calc.weights.len()];
        for (sign, signed) in [(1.0_f64, tau), (-1.0_f64, -tau)] {
            let atoms: Vec<Atom> = system
                .atoms
                .iter()
                .zip(w.iter())
                .map(|(a, d)| Atom {
                    z: a.z,
                    position: a.position + *d * signed,
                })
                .collect();
            let displaced = PeriodicSystem::new(atoms, None);
            let eval = calc.evaluate(&displaced, template, options).unwrap();
            assert!(eval.electronic.converged);
            let g = calc
                .head_gradients(&displaced, template, options, &eval)
                .unwrap();
            let scale = sign / (2.0 * tau);
            let seeds: Vec<(NodeId, Matrix)> = eval
                .head_nodes
                .iter()
                .map(|(name, (node, _))| (*node, scaled(&g[name], scale)))
                .collect();
            let adjoints = eval.tape.backward(&seeds).unwrap();
            for (i, &leaf) in eval.handles.param_leaves.iter().enumerate() {
                let Some(v) = adjoints[leaf].as_ref() else {
                    continue;
                };
                match &mut acc[i] {
                    Some(existing) => {
                        for (e, s) in existing.as_mut_slice().iter_mut().zip(v.as_slice()) {
                            *e += *s;
                        }
                    }
                    None => acc[i] = Some(v.clone()),
                }
            }
        }
        acc
    }

    fn param_grad_diff(a: &[Option<Matrix>], b: &[Option<Matrix>]) -> (f64, f64) {
        let (mut diff, mut mag) = (0.0_f64, 0.0_f64);
        for (x, y) in a.iter().zip(b.iter()) {
            match (x, y) {
                (Some(x), Some(y)) => {
                    for (u, v) in x.as_slice().iter().zip(y.as_slice()) {
                        diff = diff.max((u - v).abs());
                        mag = mag.max(u.abs().max(v.abs()));
                    }
                }
                (Some(x), None) | (None, Some(x)) => {
                    for u in x.as_slice() {
                        diff = diff.max(u.abs());
                        mag = mag.max(u.abs());
                    }
                }
                (None, None) => {}
            }
        }
        (diff, mag)
    }

    /// The complete replacement, end to end: `grad_weights <w, G>` including
    /// the ENCODER mixed term `sum_th G_th d2theta/dR_w dweights` that no seed
    /// vector can carry.
    #[test]
    fn force_adjoint_param_gradient_matches_double_fd() {
        let heads: Vec<&str> = IMPLEMENTED_HEADS.to_vec();
        let calc = restricted_calculator(&heads);
        let template = Gfn2PbcModel::new(calc.base.clone());
        let system = water();
        let options = tight_options();
        let eval = calc.evaluate(&system, &template, &options).unwrap();
        assert!(!eval.used_fallback);
        let w = probe_direction(system.atoms.len());
        let g = calc
            .head_gradients(&system, &template, &options, &eval)
            .unwrap();
        let mut analytic: Vec<Option<Matrix>> = vec![None; calc.weights.len()];
        accumulate_force_adjoint_param_grads(
            &calc,
            &system,
            &options,
            &eval,
            &g,
            &w,
            1.0,
            &mut analytic,
        )
        .unwrap();
        let step = 2.0e-3;
        let fd_h = double_fd_param_grads(&calc, &system, &template, &options, &w, step);
        let fd_2h = double_fd_param_grads(&calc, &system, &template, &options, &w, 2.0 * step);
        let rich: Vec<Option<Matrix>> = fd_h
            .iter()
            .zip(fd_2h.iter())
            .map(|(a, b)| match (a, b) {
                (Some(a), Some(b)) => {
                    let mut m = a.clone();
                    for (o, (x, y)) in m
                        .as_mut_slice()
                        .iter_mut()
                        .zip(a.as_slice().iter().zip(b.as_slice()))
                    {
                        *o = (4.0 * x - y) / 3.0;
                    }
                    Some(m)
                }
                _ => a.clone(),
            })
            .collect();
        let (diff_h, mag) = param_grad_diff(&analytic, &fd_h);
        let (diff_rich, _) = param_grad_diff(&analytic, &rich);
        println!(
            "force-loss parameter gradient: analytic vs double FD — h {diff_h:.3e}, \
             Richardson {diff_rich:.3e}; |gradient| max {mag:.3e}"
        );
        assert!(mag > 1.0e-4, "parameter gradient too small to test: {mag:.3e}");
        assert!(
            diff_rich < 1.0e-4 * mag,
            "the analytic force-loss parameter gradient disagrees with the \
             Richardson-extrapolated double FD: {diff_rich:.3e} on a scale of {mag:.3e}"
        );
    }

    // ---- domain guards -----------------------------------------------------

    #[test]
    fn force_adjoint_rejects_unimplemented_head() {
        // The shipped schema is now covered head for head: `atom.arad` rides
        // the H0 shell polynomial's pair radius, and `atom.rcov` - the last
        // one to land - rides the coordination number into both the band and
        // the AES family. The force adjoint shares every family block with the
        // analytic Hessian, which is why it shares this list; any head that
        // falls out of it is a regression, and force items on such a schema
        // would drop to the double FD through the per-item error.
        let missing: Vec<String> = LearnSchema::default_v050()
            .head_specs()
            .iter()
            .map(|s| s.name.clone())
            .filter(|n| !IMPLEMENTED_HEADS.contains(&n.as_str()))
            .collect();
        assert!(
            missing.is_empty(),
            "the force adjoint no longer covers the shipped schema: {missing:?}"
        );
    }

    #[test]
    fn force_adjoint_rejects_periodic_reference() {
        let calc = restricted_calculator(&["atom.repa", "atom.repb"]);
        let template = Gfn2PbcModel::new(calc.base.clone());
        let system = water();
        let options = tight_options();
        let eval = calc.evaluate(&system, &template, &options).unwrap();
        let mut periodic = water();
        periodic.lattice = Some(
            crate::lattice::Lattice::new(
                crate::math::Mat3::from_columns(
                    Vec3::new(12.0, 0.0, 0.0),
                    Vec3::new(0.0, 12.0, 0.0),
                    Vec3::new(0.0, 0.0, 12.0),
                ),
                [true, true, true],
            )
            .unwrap(),
        );
        let w = probe_direction(3);
        let err = force_adjoint_head_gradients(&calc, &periodic, &options, &eval, &w)
            .expect_err("a periodic reference must be rejected, not approximated");
        assert!(
            err.to_string().contains("molecular references only"),
            "unexpected rejection: {err}"
        );
    }

    #[test]
    fn force_adjoint_rejects_direction_length_mismatch() {
        let calc = restricted_calculator(&["atom.repa", "atom.repb"]);
        let template = Gfn2PbcModel::new(calc.base.clone());
        let system = water();
        let options = tight_options();
        let eval = calc.evaluate(&system, &template, &options).unwrap();
        let err = force_adjoint_head_gradients(&calc, &system, &options, &eval, &[Vec3::zero()])
            .expect_err("a direction of the wrong length must be rejected");
        assert!(err.to_string().contains("direction has"), "{err}");
    }

    // ---- cost --------------------------------------------------------------

    /// Wall time of the analytic route against the double FD it replaces.
    /// Opt-in (`--ignored`): the 21-atom point pays for a `3N` geometric CPHF
    /// context, which is exactly the cost this measurement exists to expose.
    #[test]
    #[ignore]
    fn force_adjoint_cost_vs_double_fd() {
        let heads: Vec<&str> = IMPLEMENTED_HEADS.to_vec();
        let calc = restricted_calculator(&heads);
        let template = Gfn2PbcModel::new(calc.base.clone());
        let options = tight_options();
        for n_water in [1usize, 7] {
            let system = water_cluster(n_water);
            let nat = system.atoms.len();
            let Ok(eval) = calc.evaluate(&system, &template, &options) else {
                println!("{nat} atoms: evaluation failed, skipped");
                continue;
            };
            let w = probe_direction(nat);
            let g = calc
                .head_gradients(&system, &template, &options, &eval)
                .unwrap();
            let t0 = std::time::Instant::now();
            let mut analytic: Vec<Option<Matrix>> = vec![None; calc.weights.len()];
            accumulate_force_adjoint_param_grads(
                &calc,
                &system,
                &options,
                &eval,
                &g,
                &w,
                1.0,
                &mut analytic,
            )
            .unwrap();
            let t_analytic = t0.elapsed();
            let t1 = std::time::Instant::now();
            let fd = double_fd_param_grads(&calc, &system, &template, &options, &w, 2.0e-3);
            let t_fd = t1.elapsed();
            let (diff, mag) = param_grad_diff(&analytic, &fd);
            println!(
                "{nat} atoms: analytic {:.3} s, double FD {:.3} s (speedup {:.2}x); \
                 |analytic - FD(h)| {diff:.3e} on {mag:.3e}",
                t_analytic.as_secs_f64(),
                t_fd.as_secs_f64(),
                t_fd.as_secs_f64() / t_analytic.as_secs_f64().max(1.0e-9)
            );
        }
    }

    /// Where the analytic route's time actually goes: the `3N` geometric CPHF
    /// context against the per-batch family walks. Opt-in; this is the
    /// measurement any optimization has to be justified against.
    #[test]
    #[ignore]
    fn force_adjoint_cost_breakdown() {
        let heads: Vec<&str> = IMPLEMENTED_HEADS.to_vec();
        let calc = restricted_calculator(&heads);
        let template = Gfn2PbcModel::new(calc.base.clone());
        let options = tight_options();
        for n_water in [1usize, 7] {
            let system = water_cluster(n_water);
            let nat = system.atoms.len();
            let ndim = 3 * nat;
            let Ok(eval) = calc.evaluate(&system, &template, &options) else {
                println!("{nat} atoms: evaluation failed, skipped");
                continue;
            };
            let w = probe_direction(nat);
            let t0 = std::time::Instant::now();
            let _ctx = crate::third_derivatives::cphf3::Cphf3Context::build(
                &system,
                &eval.overlaid_model,
                &eval.electronic,
                options.enable_d4,
                options.enable_aes_scf,
            )
            .unwrap();
            let t_ctx = t0.elapsed();
            let j_w = encoder_direction_tangent(&calc, &eval, &w).unwrap();
            let slots = enumerate_slots(&eval, &eval.electronic);
            let batch = ndim.saturating_sub(1).max(1);
            let n_batches = slots.len().div_ceil(batch);
            let chunk = &slots[..batch.min(slots.len())];
            let enc = EncoderSecondOrder {
                tangents: build_directions(&eval, &j_w, chunk, ndim),
                curvature: Matrix::zeros(ndim, ndim),
            };
            let fam = FamilyInputs {
                system: &system,
                model: &eval.overlaid_model,
                calc: &calc,
                enc: &enc,
                ndim,
            };
            let dirs = &enc.tangents;
            let mut timings: Vec<(&str, f64)> = Vec::new();
            let t = std::time::Instant::now();
            let _ = repulsion_family_blocks(&fam).unwrap();
            timings.push(("repulsion", t.elapsed().as_secs_f64()));
            let t = std::time::Instant::now();
            let (_, _, _, h_pref) = onsite_family_blocks(&fam, &eval.electronic).unwrap();
            timings.push(("band", t.elapsed().as_secs_f64()));
            let t = std::time::Instant::now();
            let (_, _, _, v_shell) = charge_family_blocks(&fam, &eval.electronic).unwrap();
            timings.push(("charge", t.elapsed().as_secs_f64()));
            let t = std::time::Instant::now();
            let (_, _, _, v_aes) = crate::nn::hessian_aes_family::aes_family_blocks(
                &system,
                &eval.overlaid_model,
                &eval.electronic,
                &options,
                &dirs,
                &calc.scales,
            )
            .unwrap();
            timings.push(("aes", t.elapsed().as_secs_f64()));
            let t = std::time::Instant::now();
            let (_, _, _, v_atom) = crate::nn::hessian_d4_family::d4_family_blocks(
                &system,
                &eval.overlaid_model,
                &eval.electronic,
                &options,
                &dirs,
                &calc.scales,
            )
            .unwrap();
            timings.push(("d4", t.elapsed().as_secs_f64()));
            let cross = CrossConjugate {
                h_pref,
                v_shell,
                v_atom,
                v_aes,
            };
            let t = std::time::Instant::now();
            let _ = crate::nn::hessian_exp_family::exp_family_blocks(
                &system,
                &eval.overlaid_model,
                &eval.electronic,
                &options,
                &dirs,
                &calc.scales,
                &cross,
            )
            .unwrap();
            timings.push(("exp", t.elapsed().as_secs_f64()));
            let per_batch: f64 = timings.iter().map(|(_, v)| *v).sum();
            println!(
                "{nat} atoms ({} slots, {n_batches} batches of {batch}): Cphf3Context({ndim} \
                 solves) {:.3} s; one batch {per_batch:.3} s = {:?}; batches total \
                 {:.3} s",
                slots.len(),
                t_ctx.as_secs_f64(),
                timings
                    .iter()
                    .map(|(n, v)| format!("{n} {v:.3}"))
                    .collect::<Vec<_>>(),
                per_batch * n_batches as f64
            );
        }
    }
}
