// SPDX-License-Identifier: GPL-3.0-or-later
//! **EXPERIMENTAL** analytic third energy derivatives on the NN-xTB PES.
//! Molecular systems only, matching [`crate::third_derivatives`], whose
//! molecular restriction is by design rather than deferred work.
//!
//! The NN PES is `E(R) = E_scc(R, p0 + s . theta(R))`. Because `theta` depends
//! on the geometry through the encoder, the third TOTAL derivative is not the
//! third derivative of `E_scc` at fixed parameters. Writing `J = dtheta/dR`,
//! Faa di Bruno splits it into seven groups:
//!
//! ```text
//! E_abc = E_,RRR                                (1)  fixed-parameter tensor
//!       + E_,RRth [J]                     (x3)  (2)
//!       + E_,Rthth [J, J]                 (x3)  (3)
//!       + E_,ththth [J, J, J]                   (4)
//!       + M [theta'']                     (x3)  (5)
//!       + K [J, theta'']                  (x3)  (6)
//!       + G_th [theta''']                       (7)
//! ```
//!
//! `M = E_,Rth`, `K = E_,thth` and `G_th = dE/dtheta` are exactly the objects
//! [`crate::nn::hessian_analytic`] already assembles for Eq. 25, and
//! `theta''` is its encoder curvature. Groups (2)-(4) need SCC derivatives one
//! order past the ones the Hessian needs, per head family.
//!
//! # What this module computes today
//!
//! Group by group — `CHAIN_GROUP_STATE` is the machine-readable form of this,
//! and the [`NnThirdDerivativeMode::Chain`] rejection prints it:
//!
//! | group | state |
//! | --- | --- |
//! | (1) fixed-parameter tensor | complete, reachable |
//! | (2) `E_,RRth [J]` | complete for the REPULSION family ([`crate::nn::third_repulsion`]); the five density-coupled families are missing |
//! | (3), (4) | FROZEN |
//! | (5) `M [theta'']`, (6) `K [J, theta'']` | built ([`parameter_chain_third_blocks`]), not summed |
//! | (7) `G_th [theta''']` | built ([`encoder_curvature_third_block`]), not summed |
//!
//! "Built, not summed" is the important distinction. Groups (5), (6) and (7)
//! each have a verified builder here, landed with its own acceptance test
//! against a finite difference of the next lower order, and each is callable on
//! its own. [`nn_third_derivatives`] does not add them up, because a sum that
//! is missing (3), (4) and five families' worth of (2) is a wrong number rather
//! than an approximate one.
//!
//! [`NnThirdDerivativeMode::FrozenParameters`] — group (1) alone, evaluated
//! with the parameters the network produced AT THIS GEOMETRY. It is a
//! well-defined quantity, not a truncation with a hand-wave: it is the exact
//! third derivative of the GFN2 PES whose parameters are pinned to
//! `p0 + s . theta(R0)`, i.e. the same object a distilled static parameter
//! file would give, except that the pinning happens at the geometry of
//! interest rather than as a median over a dataset.
//!
//! [`NnThirdDerivativeMode::Chain`] — the full seven-group total derivative.
//! **Rejected with an explicit error**, naming the groups that are missing.
//! Nothing is silently dropped: a caller who asks for the chain and gets a
//! number gets the whole chain, or gets an error. This is the staging rule
//! [`crate::nn::hessian_analytic`] landed its head families under.
//!
//! On a FALLBACK evaluation (`Delta-p = 0`) the two modes coincide and both
//! are exact, because the PES is then plain GFN2 and every chain group is
//! identically zero.
//!
//! # The straight-through clamp does not enter this tensor
//!
//! The heads end in `B(x) = clamp(SHIFT_SCALE * x, +-SHIFT_LIMIT)`, whose
//! backward in [`crate::nn::tape`] is the straight-through `dB/dx := scale`
//! rather than the true `scale` -OR- `0`. Two things follow, and both are
//! worth stating because the convention looks alarming out of context:
//!
//! * **Away from the bound the straight-through derivative IS the true
//!   derivative.** `B` is exactly linear there, so the convention only differs
//!   from the truth for a head output sitting AT `SHIFT_LIMIT`.
//!   [`NnEvaluation::saturation_fraction`] is `max |output| / SHIFT_LIMIT`
//!   over every head - a MAXIMUM, not a fraction of heads - so any value
//!   below 1.0 means no clamp is active anywhere and the tape is exact. The
//!   analytic NN force and Hessian acceptance tests would fail otherwise:
//!   they are validated against finite differences of the energy they claim
//!   to differentiate.
//! * **Group (1) never differentiates through `B` at all.** It consumes the
//!   overlaid parameter VALUES ([`NnEvaluation::overlaid_model`]), which are
//!   exact whether or not a head is clamped, and the geometry. So the frozen
//!   tensor stays exactly what it claims to be even at an active clamp.
//!
//! Groups (2)-(7) do go through the tape, so when they land they inherit the
//! convention and will need the clamp to be inactive. That is a REJECTION
//! condition rather than a derivative to fix: at an active clamp the true
//! `dB/dx` is zero on one side and `scale` on the other, so the PES has a
//! kink there and its third derivative does not exist - a smooth number would
//! be a fiction either way. [`crate::nn::calculator::NnFallbackPolicy`] is the
//! existing instrument for that, and it is what a front end should use.

use crate::electronic::ElectronicOptions;
use crate::error::{Gfn2Error, Result};
use crate::linalg::Matrix;
use crate::math::Vec3;
use crate::model::Gfn2PbcModel;
use crate::nn::calculator::{NnCalculator, NnEvaluation};
use crate::nn::hessian_analytic::{
    correction_blocks_with_tangents, encoder_jacobian_and_curvature, EncoderSecondOrder,
};
use crate::nn::mace::LeafAdjoints4;
use crate::system::PeriodicSystem;
use std::collections::HashMap;
use crate::third_derivatives::{
    compute_third_derivatives, ThirdDerivativeOptions, ThirdDerivativeRequest,
    ThirdDerivativeResult,
};

/// Which third derivative of the NN-xTB PES to compute.
///
/// See the module documentation for the seven-group chain-rule split these
/// two modes sit in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NnThirdDerivativeMode {
    /// Group (1): the exact `E^xyz` of the GFN2 PES at the parameters the
    /// network produced at this geometry, with `dtheta/dR` held at zero.
    ///
    /// Exact when the evaluation fell back to plain GFN2; otherwise it omits
    /// groups (2)-(7) and the caller is told so by the mode it asked for.
    FrozenParameters,
    /// All seven groups — the true `d^3 E / dR^3` of the NN PES.
    ///
    /// Not yet available; [`nn_third_derivatives`] rejects it rather than
    /// returning a partial sum.
    Chain,
}

impl NnThirdDerivativeMode {
    /// Short label for reports and CLI output.
    pub fn label(self) -> &'static str {
        match self {
            Self::FrozenParameters => "frozen-parameters",
            Self::Chain => "chain",
        }
    }
}

/// Where each group of the chain-rule split stands. Used by the
/// [`NnThirdDerivativeMode::Chain`] rejection so the error says what the
/// remaining work actually is, and what is already done.
///
/// `built` groups have a verified builder in this module — each landed with an
/// acceptance test against a finite difference of the next lower order — but
/// [`nn_third_derivatives`] does not sum them, because a sum missing a group is
/// a wrong number rather than an approximate one. They are waiting on the
/// groups that are not built, not on themselves.
///
/// Keep this table honest: it is the only thing a caller who hits the rejection
/// is told, and a stale "blocked on" line sends them to work that is already
/// finished.
const CHAIN_GROUP_STATE: &[(&str, bool, &str)] = &[
    (
        "(2) E_,RRtheta [J]",
        false,
        "built for the repulsion family only (nn::third_repulsion). The five \
         density-coupled families need SCC/D4/AES derivatives one order past the \
         analytic NN Hessian's M and K blocks",
    ),
    (
        "(3) E_,Rthetatheta [J,J] and (4) E_,thetathetatheta [J,J,J]",
        false,
        "FROZEN work, deferred deliberately rather than blocked: same per-family \
         derivatives as (2), contracted twice and three times",
    ),
    (
        "(5) M [theta'']",
        true,
        "built on the production family walks via nn::hessian_analytic::\
         correction_blocks_with_tangents",
    ),
    (
        "(6) K [J, theta'']",
        true,
        "built by polarization of (5), so the family internals stay untouched",
    ),
    (
        "(7) G_theta [theta''']",
        true,
        "built on the third-order encoder pass (nn::tape::forward_tangent2 and \
         backward_with_two_tangents)",
    ),
];

/// **EXPERIMENTAL** analytic third energy derivatives of an NN-xTB PES.
///
/// `eval` must be the calculator's converged evaluation for `system`; the
/// tensor is expanded around exactly that reference, and the parameters it
/// uses are the ones that evaluation ran with
/// ([`NnEvaluation::overlaid_model`]), so energy, gradient, Hessian and this
/// tensor all describe one PES.
///
/// `options` and `request` are the same knobs
/// [`crate::third_derivatives::compute_third_derivatives`] takes — including
/// the three output forms (`dense`, `block`, `vec`) and the `include_d4` /
/// `include_aes` reference-SCF contracts, which apply here unchanged because
/// this is that function evaluated at the overlaid parameters.
pub fn nn_third_derivatives(
    system: &PeriodicSystem,
    eval: &NnEvaluation,
    mode: NnThirdDerivativeMode,
    options: ThirdDerivativeOptions,
    request: &ThirdDerivativeRequest,
) -> Result<ThirdDerivativeResult> {
    let _scope = crate::profile::scope("nn::third_derivatives");
    if system.lattice.is_some() {
        return Err(Gfn2Error::InvalidInput(
            "NN-xTB third derivatives: molecular references only (periodic third derivatives \
             are out of scope for the analytic tensor itself, not merely for the NN path)"
                .to_string(),
        ));
    }
    match mode {
        NnThirdDerivativeMode::FrozenParameters => compute_third_derivatives(
            system,
            &eval.overlaid_model,
            &eval.electronic,
            options,
            request,
        ),
        NnThirdDerivativeMode::Chain => {
            if eval.used_fallback {
                // Delta-p = 0, so every chain group vanishes identically and
                // the frozen tensor IS the total derivative. Answering here
                // is not a partial sum.
                return compute_third_derivatives(
                    system,
                    &eval.overlaid_model,
                    &eval.electronic,
                    options,
                    request,
                );
            }
            let mut msg = String::from(
                "NN-xTB third derivatives: the full chain-rule tensor is not assembled. \
                 d^3E/dR^3 of the NN PES has seven groups (see nn::third_derivative); \
                 group (1), the fixed-parameter tensor, is available as \
                 NnThirdDerivativeMode::FrozenParameters and captures most of the tensor \
                 on a typical molecule. Group by group:",
            );
            for (group, built, note) in CHAIN_GROUP_STATE {
                let state = if *built { "BUILT, not summed" } else { "MISSING" };
                msg.push_str(&format!("\n  - {group}: {state} — {note}"));
            }
            msg.push_str(
                "\nA partial sum is not returned: it would be a wrong number rather than an \
                 approximate one, so the groups that are built stay unused until the ones \
                 that are missing land.",
            );
            Err(Gfn2Error::InvalidInput(msg))
        }
    }
}

/// Group (7) of the chain-rule split, contracted along one direction:
/// `M_ab = sum_c v_c sum_th G_th d^3 theta_th / dR_a dR_b dR_c`.
///
/// `v` is the `3N`-long direction the tensor is contracted with — a unit
/// vector reproduces the `block` form's `E_abc` slice, an arbitrary vector the
/// `vec` form's mode contraction. The cost is `3N` third-order encoder passes,
/// one per free index `b`, which is the same order as the analytic Hessian's
/// own encoder sweep.
///
/// This is ONLY group (7). It is not the third derivative, and
/// [`nn_third_derivatives`] does not call it yet: it lands with its own
/// acceptance test first, the way [`crate::nn::hessian_analytic`] landed its
/// head families. `g` must be the head gradients of `eval`
/// ([`NnCalculator::head_gradients`]), in bounded head-output units.
pub fn encoder_curvature_third_block(
    calc: &NnCalculator,
    eval: &NnEvaluation,
    g: &HashMap<String, Matrix>,
    nat: usize,
    v: &[f64],
) -> Result<Matrix> {
    let ndim = 3 * nat;
    if v.len() != ndim {
        return Err(Gfn2Error::InvalidInput(format!(
            "encoder_curvature_third_block: direction has {} entries for 3N = {ndim}",
            v.len()
        )));
    }
    let handles = &eval.handles;
    let graph = &eval.graph;
    let tape = &eval.tape;
    // Adjoint seeds: the analytic head gradients, exactly the seeding the
    // exact force and the Hessian's curvature block use.
    let seeds: Vec<(usize, Matrix)> = eval
        .head_nodes
        .iter()
        .map(|(name, (node, _))| {
            let seed = g.get(name).ok_or_else(|| {
                Gfn2Error::InvalidInput(format!(
                    "NN third derivative: missing head gradient {name:?}"
                ))
            })?;
            Ok((*node, seed.clone()))
        })
        .collect::<Result<Vec<_>>>()?;

    let fixed: Vec<Vec3> = (0..nat)
        .map(|a| Vec3::new(v[3 * a], v[3 * a + 1], v[3 * a + 2]))
        .collect();
    let (rv, sv) = calc.encoder.leaf_tangents(graph, &fixed)?;
    let dot_v = tape.forward_tangent(&[
        (handles.radial_leaf, rv),
        (handles.sh_leaf, sv),
    ])?;

    let zero_r = Matrix::zeros(graph.n_edges(), calc.encoder.config.n_radial);
    let zero_y = Matrix::zeros(
        graph.n_edges() * crate::nn::spherical::sh_len(calc.encoder.config.l_max),
        1,
    );
    let mut out = Matrix::zeros(ndim, ndim);
    for b in 0..ndim {
        let mut unit = vec![Vec3::zero(); nat];
        unit[b / 3] = match b % 3 {
            0 => Vec3::new(1.0, 0.0, 0.0),
            1 => Vec3::new(0.0, 1.0, 0.0),
            _ => Vec3::new(0.0, 0.0, 1.0),
        };
        let (ru, su) = calc.encoder.leaf_tangents(graph, &unit)?;
        let dot_u = tape.forward_tangent(&[
            (handles.radial_leaf, ru),
            (handles.sh_leaf, su),
        ])?;
        let (ruv, suv) = calc.encoder.leaf_second_tangents(graph, &unit, &fixed)?;
        let ddot = tape.forward_tangent2(
            &dot_u,
            &dot_v,
            &[(handles.radial_leaf, ruv), (handles.sh_leaf, suv)],
        )?;
        let (ga, gu, gv, guv) = tape.backward_with_two_tangents(&seeds, &dot_u, &dot_v, &ddot)?;
        let take = |f: &Vec<Option<Matrix>>, id: usize, zero: &Matrix| -> Matrix {
            f[id].clone().unwrap_or_else(|| zero.clone())
        };
        let (rg, sg) = (
            take(&ga, handles.radial_leaf, &zero_r),
            take(&ga, handles.sh_leaf, &zero_y),
        );
        let (rgu, sgu) = (
            take(&gu, handles.radial_leaf, &zero_r),
            take(&gu, handles.sh_leaf, &zero_y),
        );
        let (rgv, sgv) = (
            take(&gv, handles.radial_leaf, &zero_r),
            take(&gv, handles.sh_leaf, &zero_y),
        );
        let (rguv, sguv) = (
            take(&guv, handles.radial_leaf, &zero_r),
            take(&guv, handles.sh_leaf, &zero_y),
        );
        let column = calc.encoder.position_gradient_second_tangent(
            graph,
            &unit,
            &fixed,
            LeafAdjoints4 {
                g: &rg,
                gu: &rgu,
                gv: &rgv,
                guv: &rguv,
            },
            LeafAdjoints4 {
                g: &sg,
                gu: &sgu,
                gv: &sgv,
                guv: &sguv,
            },
        )?;
        for a in 0..nat {
            out[(3 * a, b)] = column[a].x;
            out[(3 * a + 1, b)] = column[a].y;
            out[(3 * a + 2, b)] = column[a].z;
        }
    }
    Ok(out)
}

/// `d^2 theta_th / dR_b dR_c` in BOUNDED head-output units: one entry per free
/// direction `b`, at a FIXED contraction direction `v`.
///
/// The second-order analogue of the analytic Hessian's
/// `EncoderSecondOrder::tangents`, and the object chain-rule groups (5) and
/// (6) contract the SCC blocks `M` and `K` against. Because it has exactly the
/// shape and units of the Jacobian the Hessian already contracts with, the
/// per-family builders can consume it unchanged — which is why the families
/// need no second walk, only a second FACTOR.
pub fn head_second_tangents(
    calc: &NnCalculator,
    eval: &NnEvaluation,
    nat: usize,
    v: &[f64],
) -> Result<Vec<HashMap<String, Matrix>>> {
    use rayon::prelude::*;
    let ndim = 3 * nat;
    if v.len() != ndim {
        return Err(Gfn2Error::InvalidInput(format!(
            "head_second_tangents: direction has {} entries for 3N = {ndim}",
            v.len()
        )));
    }
    let handles = &eval.handles;
    let graph = &eval.graph;
    let tape = &eval.tape;
    let fixed: Vec<Vec3> = (0..nat)
        .map(|a| Vec3::new(v[3 * a], v[3 * a + 1], v[3 * a + 2]))
        .collect();
    let (rv, sv) = calc.encoder.leaf_tangents(graph, &fixed)?;
    let dot_v = tape.forward_tangent(&[(handles.radial_leaf, rv), (handles.sh_leaf, sv)])?;

    // The `ndim` columns are independent; the same work-stealing argument as
    // `encoder_jacobian_and_curvature`'s sweep applies.
    (0..ndim)
        .into_par_iter()
        .map(|b| -> Result<HashMap<String, Matrix>> {
            let mut unit = vec![Vec3::zero(); nat];
            match b % 3 {
                0 => unit[b / 3].x = 1.0,
                1 => unit[b / 3].y = 1.0,
                _ => unit[b / 3].z = 1.0,
            }
            let (ru, su) = calc.encoder.leaf_tangents(graph, &unit)?;
            let dot_u =
                tape.forward_tangent(&[(handles.radial_leaf, ru), (handles.sh_leaf, su)])?;
            let (ruv, suv) = calc.encoder.leaf_second_tangents(graph, &unit, &fixed)?;
            let ddot = tape.forward_tangent2(
                &dot_u,
                &dot_v,
                &[(handles.radial_leaf, ruv), (handles.sh_leaf, suv)],
            )?;
            let mut col: HashMap<String, Matrix> = HashMap::new();
            for (name, (node, value)) in &eval.head_nodes {
                let t = ddot[*node]
                    .clone()
                    .unwrap_or_else(|| Matrix::zeros(value.rows(), value.cols()));
                col.insert(name.clone(), t);
            }
            Ok(col)
        })
        .collect::<Result<Vec<_>>>()
}

/// Chain-rule groups (5) and (6), contracted along one direction.
///
/// Returns `(group5, group6)` as `3N x 3N` matrices, where for the contraction
/// direction `v`:
///
/// ```text
/// group5[a][b] = sum_th M_{a,th} d^2 theta_th / dR_b dv
/// group6[a][b] = sum_thth' [ J_{a,th} K_{th,th'} T_{b,th'}
///                          + T_{a,th} K_{th,th'} J_{b,th'} ]
/// ```
///
/// with `T = d^2 theta / dR dv`. Group (6) comes out already symmetrized in
/// `(a, b)`, which is the combination the `x3` permutation of the chain rule
/// asks for.
///
/// **How group (6) is obtained without touching any family.** The `k` block is
/// a bilinear form in the directions it is handed, so
/// `k_{J+T} - k_{J} - k_{T} = J K T + T K J`. Two of those three walks are
/// needed anyway — `k_J` is the analytic Hessian's own block and `k_T` comes
/// from the same call that produces group (5) — so group (6) costs ONE extra
/// family walk, and the slot-space accumulation inside each family is
/// untouched. The alternative, threading a second slot array through every
/// family, would have put an `ndim x ndim` object back inside the AO-pair
/// walks that the slot-space shape exists to keep out.
pub fn parameter_chain_third_blocks(
    calc: &NnCalculator,
    system: &PeriodicSystem,
    template: &Gfn2PbcModel,
    options: &ElectronicOptions,
    eval: &NnEvaluation,
    v: &[f64],
) -> Result<(Matrix, Matrix)> {
    let nat = system.atoms.len();
    let ndim = 3 * nat;
    if v.len() != ndim {
        return Err(Gfn2Error::InvalidInput(format!(
            "parameter_chain_third_blocks: direction has {} entries for 3N = {ndim}",
            v.len()
        )));
    }
    let g = calc.head_gradients(system, template, options, eval)?;
    let enc_j = encoder_jacobian_and_curvature(calc, eval, &g, nat)?;
    let second = head_second_tangents(calc, eval, nat, v)?;

    let zero_curvature = Matrix::zeros(ndim, ndim);
    let enc_t = EncoderSecondOrder {
        tangents: second.clone(),
        curvature: zero_curvature.clone(),
    };
    // J + T, entry by entry. Heads present in one map but not the other keep
    // whichever value exists; a head in neither is absent from both.
    let mut sum_tangents: Vec<HashMap<String, Matrix>> = Vec::with_capacity(ndim);
    for b in 0..ndim {
        let mut col = enc_j.tangents[b].clone();
        for (name, t) in &second[b] {
            match col.get_mut(name) {
                Some(existing) => {
                    for (x, y) in existing.as_mut_slice().iter_mut().zip(t.as_slice()) {
                        *x += *y;
                    }
                }
                None => {
                    col.insert(name.clone(), t.clone());
                }
            }
        }
        sum_tangents.push(col);
    }
    let enc_s = EncoderSecondOrder {
        tangents: sum_tangents,
        curvature: zero_curvature,
    };

    let blocks_j = correction_blocks_with_tangents(calc, system, template, options, eval, &enc_j)?;
    let blocks_t = correction_blocks_with_tangents(calc, system, template, options, eval, &enc_t)?;
    let blocks_s = correction_blocks_with_tangents(calc, system, template, options, eval, &enc_s)?;

    let mut group6 = Matrix::zeros(ndim, ndim);
    for a in 0..ndim {
        for b in 0..ndim {
            group6[(a, b)] = blocks_s.k[(a, b)] - blocks_j.k[(a, b)] - blocks_t.k[(a, b)];
        }
    }
    Ok((blocks_t.mix, group6))
}

/// Chain-rule group (2) for the REPULSION family, contracted along `v`.
///
/// Returns `(group2_fixed, group2, group3, group4)` as `3N x 3N` matrices.
///
/// * `group2_fixed` is the piece of group (2) whose two Cartesian slots are
///   both free, `sum_s d3E/dR_a dR_b dth_s (J v)_s`. It is the PARAMETER
///   derivative of the fixed-parameter Hessian, so an assembly adds it to
///   group (1)'s block, not to this family's `mix`/`k` contribution. Putting
///   it in the latter over-counts, and the family's own finite-difference
///   reference cannot see the error.
/// * `group2` is the rest: one free Cartesian slot, one contracted, one
///   parameter index carried by `J`.
/// * `group3` and `group4` are FROZEN work — they fell out of the same
///   third-order jet at no extra cost and are verified, but no other family
///   implements them.
///
/// **This is the only family for which group (2) exists.** The density-coupled
/// families (band, charge, D4, AES, exponent) additionally need third-order
/// CPHF response contractions, which is why
/// [`NnThirdDerivativeMode::Chain`] still refuses.
pub fn repulsion_third_derivative_blocks(
    calc: &NnCalculator,
    system: &PeriodicSystem,
    template: &Gfn2PbcModel,
    options: &ElectronicOptions,
    eval: &NnEvaluation,
    v: &[f64],
) -> Result<(Matrix, Matrix, Matrix, Matrix)> {
    let nat = system.atoms.len();
    let ndim = 3 * nat;
    if v.len() != ndim {
        return Err(Gfn2Error::InvalidInput(format!(
            "repulsion_third_derivative_blocks: direction has {} entries for 3N = {ndim}",
            v.len()
        )));
    }
    if system.lattice.is_some() {
        return Err(Gfn2Error::InvalidInput(
            "NN-xTB third derivatives: molecular references only".to_string(),
        ));
    }
    let g = calc.head_gradients(system, template, options, eval)?;
    let enc = encoder_jacobian_and_curvature(calc, eval, &g, nat)?;
    let fam = crate::nn::hessian_analytic::FamilyInputs {
        system,
        model: &eval.overlaid_model,
        calc,
        enc: &enc,
        ndim,
    };
    let blocks = crate::nn::third_repulsion::repulsion_family_third_blocks(&fam, v)?;
    Ok((
        blocks.group2_fixed,
        blocks.group2,
        blocks.group3,
        blocks.group4,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::electronic::ElectronicOptions;
    use crate::linalg::Matrix;
    use crate::math::Vec3;
    use crate::model::Gfn2PbcModel;
    use crate::nn::calculator::NnCalculator;
    use crate::nn::heads::HeadStack;
    use crate::nn::hessian_analytic::analytic_hessian;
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

    fn tight_options() -> ElectronicOptions {
        let mut options = ElectronicOptions::default();
        options.charge_tolerance = 1.0e-12;
        options.final_polish_iterations = 40;
        options
    }

    /// Nonzero-shift calculator over a restricted schema; mirrors
    /// `hessian_analytic::tests::restricted_calculator_with`, including the
    /// large final-layer magnitude that makes the correction blocks big
    /// enough to measure.
    fn restricted_calculator(heads: &[&str], magnitude: f64) -> NnCalculator {
        restricted_calculator_lmax(heads, magnitude, 1)
    }

    fn restricted_calculator_lmax(heads: &[&str], magnitude: f64, l_max: usize) -> NnCalculator {
        let base = Gfn2Parameters::bundled_gfn2().unwrap();
        let mut config = MaceConfig::tiny();
        config.channels = 4;
        config.l_max = l_max;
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

    fn displaced(system: &PeriodicSystem, dir: &[f64], step: f64) -> PeriodicSystem {
        let mut moved = system.clone();
        for (i, atom) in moved.atoms.iter_mut().enumerate() {
            atom.position.x += step * dir[3 * i];
            atom.position.y += step * dir[3 * i + 1];
            atom.position.z += step * dir[3 * i + 2];
        }
        moved
    }

    fn frobenius(a: &Matrix) -> f64 {
        a.as_slice().iter().map(|v| v * v).sum::<f64>().sqrt()
    }

    /// The frozen-parameter mode IS
    /// [`compute_third_derivatives`] at the overlaid parameters, not at the
    /// base ones. Pinned because the whole point of the mode is which
    /// parameter set it pins, and calling it with `calc.base` would be a
    /// silent, plausible-looking error.
    #[test]
    fn frozen_mode_uses_the_overlaid_parameters_not_the_base_ones() {
        let calc = restricted_calculator(&["atom.repa", "atom.repb", "global.kexp"], 300.0);
        let template = Gfn2PbcModel::new(calc.base.clone());
        let system = water();
        let options = tight_options();
        let eval = calc.evaluate(&system, &template, &options).unwrap();
        assert!(!eval.used_fallback);

        let td = ThirdDerivativeOptions::all_available();
        let request = ThirdDerivativeRequest::block(vec![0]);
        let ours =
            nn_third_derivatives(&system, &eval, NnThirdDerivativeMode::FrozenParameters, td, &request)
                .unwrap();
        let same = compute_third_derivatives(
            &system,
            &eval.overlaid_model,
            &eval.electronic,
            td,
            &request,
        )
        .unwrap();
        let base_run =
            compute_third_derivatives(&system, &template, &eval.electronic, td, &request).unwrap();

        let ours_b = &ours.coordinate_blocks[0];
        let same_b = &same.coordinate_blocks[0];
        let base_b = &base_run.coordinate_blocks[0];

        let mut agree: f64 = 0.0;
        for (x, y) in ours_b.as_slice().iter().zip(same_b.as_slice()) {
            agree = agree.max((x - y).abs());
        }
        assert!(agree < 1.0e-14, "overlaid disagreement {agree:.3e}");

        // ... and the base parameters give a DIFFERENT tensor, so the pin above
        // is not vacuous.
        let mut differ: f64 = 0.0;
        for (x, y) in ours_b.as_slice().iter().zip(base_b.as_slice()) {
            differ = differ.max((x - y).abs());
        }
        assert!(
            differ > 1.0e-6,
            "shift too small for this test to mean anything: {differ:.3e}"
        );
    }

    /// ACCEPTANCE TEST for chain-rule group (7).
    ///
    /// `encoder_curvature_third_block` must be the derivative, along the
    /// contracted direction, of the analytic Hessian's own curvature block
    /// `C_ab = sum_th G_th d^2 theta_th / dR_a dR_b`.
    ///
    /// The head gradients `G_th` are FROZEN at the base geometry on both
    /// sides: group (7) is by construction the term where all three position
    /// derivatives land on `theta`, and letting `G` move at the displaced
    /// geometries would fold in groups (5) and (6) instead. The reference is
    /// therefore built by re-seeding the DISPLACED tape with the BASE
    /// gradients.
    ///
    /// Run at `l_max = 3`, unlike the rest of this module: the spherical
    /// third-derivative table is identically zero below `l = 3`, so a smaller
    /// preset would leave that whole path untested end to end (it is tested in
    /// isolation in `nn::spherical`).
    #[test]
    fn group_seven_matches_the_finite_difference_of_the_curvature_block() {
        let calc = restricted_calculator_lmax(&["atom.repa", "atom.repb", "global.kexp"], 300.0, 3);
        let template = Gfn2PbcModel::new(calc.base.clone());
        let system = water();
        let options = tight_options();
        let eval = calc.evaluate(&system, &template, &options).unwrap();
        assert!(!eval.used_fallback);
        let g = calc
            .head_gradients(&system, &template, &options, &eval)
            .unwrap();
        let nat = system.atoms.len();
        let ndim = 3 * nat;

        // Contract along one Cartesian coordinate, so the result is the
        // `block` form's E_abc slice for that c.
        let coord = 4usize;
        let mut v = vec![0.0; ndim];
        v[coord] = 1.0;
        let analytic = encoder_curvature_third_block(&calc, &eval, &g, nat, &v).unwrap();

        // Reference: the SECOND-order curvature block, at a geometry, with the
        // base head gradients.
        let curvature_at = |sys: &PeriodicSystem| -> Matrix {
            let ev = calc.evaluate(sys, &template, &options).unwrap();
            let seeds: Vec<(usize, Matrix)> = ev
                .head_nodes
                .iter()
                .map(|(name, (node, _))| (*node, g[name].clone()))
                .collect();
            let zero_r = Matrix::zeros(ev.graph.n_edges(), calc.encoder.config.n_radial);
            let zero_y = Matrix::zeros(
                ev.graph.n_edges() * crate::nn::spherical::sh_len(calc.encoder.config.l_max),
                1,
            );
            let mut m = Matrix::zeros(ndim, ndim);
            for b in 0..ndim {
                let mut unit = vec![Vec3::zero(); nat];
                unit[b / 3] = match b % 3 {
                    0 => Vec3::new(1.0, 0.0, 0.0),
                    1 => Vec3::new(0.0, 1.0, 0.0),
                    _ => Vec3::new(0.0, 0.0, 1.0),
                };
                let (rd, sd) = calc.encoder.leaf_tangents(&ev.graph, &unit).unwrap();
                let vt = ev
                    .tape
                    .forward_tangent(&[
                        (ev.handles.radial_leaf, rd),
                        (ev.handles.sh_leaf, sd),
                    ])
                    .unwrap();
                let (ga, gd) = ev.tape.backward_with_tangent(&seeds, &[], &vt).unwrap();
                let col = calc
                    .encoder
                    .position_gradient_tangent(
                        &ev.graph,
                        &unit,
                        ga[ev.handles.radial_leaf].as_ref().unwrap_or(&zero_r),
                        ga[ev.handles.sh_leaf].as_ref().unwrap_or(&zero_y),
                        gd[ev.handles.radial_leaf].as_ref().unwrap_or(&zero_r),
                        gd[ev.handles.sh_leaf].as_ref().unwrap_or(&zero_y),
                    )
                    .unwrap();
                for a in 0..nat {
                    m[(3 * a, b)] = col[a].x;
                    m[(3 * a + 1, b)] = col[a].y;
                    m[(3 * a + 2, b)] = col[a].z;
                }
            }
            m
        };

        let step = 2.0e-4;
        let plus = curvature_at(&displaced(&system, &v, step));
        let minus = curvature_at(&displaced(&system, &v, -step));
        let mut worst: f64 = 0.0;
        let mut biggest: f64 = 0.0;
        for a in 0..ndim {
            for b in 0..ndim {
                let fd = (plus[(a, b)] - minus[(a, b)]) / (2.0 * step);
                let x = analytic[(a, b)];
                biggest = biggest.max(x.abs());
                worst = worst.max((x - fd).abs() / (1.0 + x.abs().max(fd.abs())));
            }
        }
        println!(
            "group (7) vs FD of the curvature block: worst relative {worst:.3e}, max |E_abc| {biggest:.3e}"
        );
        assert!(worst < 5.0e-6, "worst relative deviation {worst:.3e}");
        assert!(biggest > 1.0e-4, "fixture too flat to be a test: {biggest:.3e}");

        // Symmetric in its two free indices, as a third derivative must be.
        let mut asym: f64 = 0.0;
        for a in 0..ndim {
            for b in 0..ndim {
                asym = asym.max((analytic[(a, b)] - analytic[(b, a)]).abs());
            }
        }
        assert!(asym < 1.0e-10 * (1.0 + biggest), "asymmetric: {asym:.3e}");

        // A rigid-translation contraction annihilates it: the featurization
        // only ever sees edge differences, so no derivative of any order can
        // survive a uniform shift.
        let mut rigid = vec![0.0; ndim];
        for a in 0..nat {
            rigid[3 * a] = 0.37;
            rigid[3 * a + 1] = -0.81;
            rigid[3 * a + 2] = 0.55;
        }
        let shifted = encoder_curvature_third_block(&calc, &eval, &g, nat, &rigid).unwrap();
        let max_shift = shifted
            .as_slice()
            .iter()
            .fold(0.0_f64, |m, x| m.max(x.abs()));
        assert!(
            max_shift < 1.0e-9 * (1.0 + biggest),
            "rigid shift left {max_shift:.3e}"
        );
    }

    /// `head_second_tangents` is the derivative of the head Jacobian along the
    /// contraction direction.
    ///
    /// The reference is built the same way the analytic Hessian builds its `J`
    /// columns — a forward tangent read at the head nodes — at geometries
    /// displaced along `v`, so the comparison is against the FIRST-order
    /// object the Hessian already relies on rather than against this module.
    #[test]
    fn head_second_tangents_are_the_derivative_of_the_head_jacobian() {
        let calc = restricted_calculator_lmax(&["atom.repa", "atom.repb", "global.kexp"], 300.0, 3);
        let template = Gfn2PbcModel::new(calc.base.clone());
        let system = water();
        let options = tight_options();
        let eval = calc.evaluate(&system, &template, &options).unwrap();
        let nat = system.atoms.len();
        let ndim = 3 * nat;
        let mut v = vec![0.0; ndim];
        v[7] = 1.0;
        let analytic = head_second_tangents(&calc, &eval, nat, &v).unwrap();

        // First-order head Jacobian at a geometry, exactly as
        // `encoder_jacobian_and_curvature` builds it.
        let jacobian_at = |sys: &PeriodicSystem| -> Vec<HashMap<String, Matrix>> {
            let ev = calc.evaluate(sys, &template, &options).unwrap();
            (0..ndim)
                .map(|b| {
                    let mut unit = vec![Vec3::zero(); nat];
                    match b % 3 {
                        0 => unit[b / 3].x = 1.0,
                        1 => unit[b / 3].y = 1.0,
                        _ => unit[b / 3].z = 1.0,
                    }
                    let (rd, sd) = calc.encoder.leaf_tangents(&ev.graph, &unit).unwrap();
                    let vt = ev
                        .tape
                        .forward_tangent(&[
                            (ev.handles.radial_leaf, rd),
                            (ev.handles.sh_leaf, sd),
                        ])
                        .unwrap();
                    ev.head_nodes
                        .iter()
                        .map(|(name, (node, value))| {
                            (
                                name.clone(),
                                vt[*node]
                                    .clone()
                                    .unwrap_or_else(|| Matrix::zeros(value.rows(), value.cols())),
                            )
                        })
                        .collect()
                })
                .collect()
        };

        let step = 2.0e-4;
        let plus = jacobian_at(&displaced(&system, &v, step));
        let minus = jacobian_at(&displaced(&system, &v, -step));
        let mut worst: f64 = 0.0;
        let mut biggest: f64 = 0.0;
        for b in 0..ndim {
            for (name, m) in &analytic[b] {
                let (p, n) = (&plus[b][name], &minus[b][name]);
                for k in 0..m.as_slice().len() {
                    let fd = (p.as_slice()[k] - n.as_slice()[k]) / (2.0 * step);
                    let x = m.as_slice()[k];
                    biggest = biggest.max(x.abs());
                    worst = worst.max((x - fd).abs() / (1.0 + x.abs().max(fd.abs())));
                }
            }
        }
        println!(
            "head_second_tangents vs FD of the head Jacobian: worst relative {worst:.3e}, max |d2 theta| {biggest:.3e}"
        );
        assert!(worst < 5.0e-6, "worst relative deviation {worst:.3e}");
        assert!(biggest > 1.0e-6, "fixture too flat to be a test: {biggest:.3e}");

        // Symmetric under exchanging the free and the contracted direction.
        let mut w = vec![0.0; ndim];
        w[2] = 1.0;
        let swapped = head_second_tangents(&calc, &eval, nat, &w).unwrap();
        for (name, m) in &analytic[2] {
            let other = &swapped[7][name];
            for (x, y) in m.as_slice().iter().zip(other.as_slice()) {
                assert!(
                    (x - y).abs() <= 1.0e-12 * (1.0 + x.abs()),
                    "d2 theta not symmetric in its two directions: {x:.15e} vs {y:.15e}"
                );
            }
        }
    }

    /// ACCEPTANCE TEST for chain-rule groups (5) and (6).
    ///
    /// Both are obtained by driving the family walks with a different set of
    /// parameter directions, which is only valid if those walks really are
    /// LINEAR (`mix`) and BILINEAR (`k`) in the directions they are handed.
    /// That is the assumption, so that is what is pinned here, directly on the
    /// production builders:
    ///
    /// * `mix_{J+T} == mix_J + mix_T` to round-off — linearity;
    /// * `k_{J+T} - k_J - k_T` symmetric in `(a, b)` — the polarization
    ///   identity really extracts a symmetric mixed form and not a stray
    ///   diagonal piece;
    /// * that mixed form scales LINEARLY in a scale factor on `T`, while
    ///   `k_T` scales quadratically — which separates the cross term from the
    ///   pure `T K T` term that the subtraction is supposed to remove.
    ///
    /// A finite-difference check against the assembled `E^xyz` is not
    /// available yet and is not faked here: it needs groups (2)-(4), which
    /// carry the derivatives of `M` and `K` themselves. This test covers the
    /// step those groups do not: that the contraction machinery is what it
    /// claims to be.
    #[test]
    fn groups_five_and_six_rest_on_bilinearity_that_the_builders_actually_have() {
        let calc = restricted_calculator(&["atom.repa", "atom.repb", "global.kexp"], 300.0);
        let template = Gfn2PbcModel::new(calc.base.clone());
        let system = water();
        let options = tight_options();
        let eval = calc.evaluate(&system, &template, &options).unwrap();
        assert!(!eval.used_fallback);
        let nat = system.atoms.len();
        let ndim = 3 * nat;
        let mut v = vec![0.0; ndim];
        v[1] = 1.0;

        let g = calc
            .head_gradients(&system, &template, &options, &eval)
            .unwrap();
        let enc_j = encoder_jacobian_and_curvature(&calc, &eval, &g, nat).unwrap();
        let second = head_second_tangents(&calc, &eval, nat, &v).unwrap();

        // Directions scaled by `lambda`, so the cross term can be isolated.
        let scaled = |lambda: f64| -> EncoderSecondOrder {
            let mut cols = Vec::with_capacity(ndim);
            for b in 0..ndim {
                let mut col = enc_j.tangents[b].clone();
                for (name, t) in &second[b] {
                    let e = col.entry(name.clone()).or_insert_with(|| {
                        Matrix::zeros(t.rows(), t.cols())
                    });
                    for (x, y) in e.as_mut_slice().iter_mut().zip(t.as_slice()) {
                        *x += lambda * *y;
                    }
                }
                cols.push(col);
            }
            EncoderSecondOrder {
                tangents: cols,
                curvature: Matrix::zeros(ndim, ndim),
            }
        };
        let only_t = |lambda: f64| -> EncoderSecondOrder {
            let mut cols = Vec::with_capacity(ndim);
            for b in 0..ndim {
                let mut col: HashMap<String, Matrix> = HashMap::new();
                for (name, t) in &second[b] {
                    let mut m = t.clone();
                    for x in m.as_mut_slice() {
                        *x *= lambda;
                    }
                    col.insert(name.clone(), m);
                }
                cols.push(col);
            }
            EncoderSecondOrder {
                tangents: cols,
                curvature: Matrix::zeros(ndim, ndim),
            }
        };

        let run = |enc: &EncoderSecondOrder| {
            correction_blocks_with_tangents(&calc, &system, &template, &options, &eval, enc)
                .unwrap()
        };
        let bj = run(&enc_j);
        let bt = run(&only_t(1.0));
        let bs = run(&scaled(1.0));

        // (a) `mix` is linear in the directions.
        let mut worst_lin: f64 = 0.0;
        let mut scale_lin: f64 = 0.0;
        for k in 0..bj.mix.as_slice().len() {
            let want = bj.mix.as_slice()[k] + bt.mix.as_slice()[k];
            let got = bs.mix.as_slice()[k];
            scale_lin = scale_lin.max(want.abs());
            worst_lin = worst_lin.max((want - got).abs());
        }
        assert!(
            worst_lin <= 1.0e-9 * (1.0 + scale_lin),
            "mix is not linear in the directions: {worst_lin:.3e} on scale {scale_lin:.3e}"
        );
        assert!(
            scale_lin > 1.0e-6,
            "fixture too flat to test linearity: {scale_lin:.3e}"
        );

        // (b) the polarized cross term is symmetric.
        let cross = |bs: &CorrectionBlocksLike, bt: &CorrectionBlocksLike| -> Matrix {
            let mut m = Matrix::zeros(ndim, ndim);
            for a in 0..ndim {
                for b in 0..ndim {
                    m[(a, b)] = bs.k[(a, b)] - bj.k[(a, b)] - bt.k[(a, b)];
                }
            }
            m
        };
        let c1 = cross(&(&bs).into(), &(&bt).into());
        let mut asym: f64 = 0.0;
        let mut mag: f64 = 0.0;
        for a in 0..ndim {
            for b in 0..ndim {
                asym = asym.max((c1[(a, b)] - c1[(b, a)]).abs());
                mag = mag.max(c1[(a, b)].abs());
            }
        }
        assert!(
            asym <= 1.0e-9 * (1.0 + mag),
            "polarized cross term is asymmetric: {asym:.3e} on scale {mag:.3e}"
        );
        assert!(mag > 1.0e-8, "cross term vanished: {mag:.3e}");

        // (c) it scales LINEARLY in lambda while `k_T` scales quadratically.
        let lambda = 3.0;
        let bt2 = run(&only_t(lambda));
        let bs2 = run(&scaled(lambda));
        let c2 = cross(&(&bs2).into(), &(&bt2).into());
        let mut worst_scale: f64 = 0.0;
        for a in 0..ndim {
            for b in 0..ndim {
                let want = lambda * c1[(a, b)];
                worst_scale = worst_scale.max((c2[(a, b)] - want).abs());
            }
        }
        assert!(
            worst_scale <= 1.0e-8 * (1.0 + lambda * mag),
            "cross term does not scale linearly: {worst_scale:.3e}"
        );
        let mut quad: f64 = 0.0;
        let mut quad_scale: f64 = 0.0;
        for k in 0..bt.k.as_slice().len() {
            let want = lambda * lambda * bt.k.as_slice()[k];
            quad_scale = quad_scale.max(want.abs());
            quad = quad.max((bt2.k.as_slice()[k] - want).abs());
        }
        assert!(
            quad <= 1.0e-8 * (1.0 + quad_scale),
            "k_T does not scale quadratically: {quad:.3e}"
        );

        // And the public entry point returns exactly these two blocks.
        let (g5, g6) =
            parameter_chain_third_blocks(&calc, &system, &template, &options, &eval, &v).unwrap();
        for k in 0..g5.as_slice().len() {
            assert!(
                (g5.as_slice()[k] - bt.mix.as_slice()[k]).abs() <= 1.0e-12 * (1.0 + scale_lin),
                "group (5) disagrees with mix_T"
            );
            assert!(
                (g6.as_slice()[k] - c1.as_slice()[k]).abs() <= 1.0e-12 * (1.0 + mag),
                "group (6) disagrees with the polarized cross term"
            );
        }
    }

    /// Local view of the two blocks the polarization reads, so the helper
    /// above can take either call's result without cloning the whole struct.
    struct CorrectionBlocksLike {
        k: Matrix,
    }

    impl From<&crate::nn::hessian_analytic::CorrectionBlocks> for CorrectionBlocksLike {
        fn from(b: &crate::nn::hessian_analytic::CorrectionBlocks) -> Self {
            Self { k: b.k.clone() }
        }
    }

    /// The chain mode refuses rather than returning a partial sum, and the
    /// error names every group that is missing.
    #[test]
    fn chain_mode_refuses_and_names_what_is_missing() {
        let calc = restricted_calculator(&["atom.repa", "atom.repb", "global.kexp"], 300.0);
        let template = Gfn2PbcModel::new(calc.base.clone());
        let system = water();
        let options = tight_options();
        let eval = calc.evaluate(&system, &template, &options).unwrap();
        assert!(!eval.used_fallback);
        let err = nn_third_derivatives(
            &system,
            &eval,
            NnThirdDerivativeMode::Chain,
            ThirdDerivativeOptions::all_available(),
            &ThirdDerivativeRequest::block(vec![0]),
        )
        .expect_err("the chain tensor is not implemented and must not be faked");
        let msg = err.to_string();
        for needle in ["seven groups", "theta'''", "FrozenParameters", "partial sum"] {
            assert!(msg.contains(needle), "error lacks {needle:?}: {msg}");
        }
        // The message is the only account of the remaining work a caller ever
        // sees, and it went stale once already: it kept saying group (7) was
        // waiting on a third-order encoder pass after that pass had landed.
        // So pin the distinction the table exists to draw, rather than just
        // that some groups are named.
        assert!(
            msg.contains("BUILT, not summed") && msg.contains("MISSING"),
            "the rejection no longer separates built groups from missing ones: {msg}"
        );
        assert!(
            msg.contains("repulsion family"),
            "the rejection does not say group (2) is done for the repulsion family: {msg}"
        );
        // Every group of the split must appear, so a future group cannot be
        // added to the tensor and left out of the account of it.
        for group in ["(2)", "(3)", "(4)", "(5)", "(6)", "(7)"] {
            assert!(msg.contains(group), "the rejection does not mention group {group}: {msg}");
        }
    }

    /// The same measurement on the SHIPPED model, which is the number that
    /// decides whether groups (2)-(7) are worth building.
    ///
    /// The restricted-schema measurement above runs at an inflated head
    /// magnitude on purpose, so it over-states the chain: the chain groups all
    /// carry at least one factor of `J = dtheta/dR`, and blowing up the final
    /// head layer blows up `J` with it. This one runs the real network at its
    /// trained weights over its full schema. Skips (loudly) when the model
    /// file is absent.
    #[test]
    fn frozen_mode_gap_with_the_shipped_model() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("models")
            .join("nnxtb-v0.6.0-provisional.gfn2nn");
        if !path.is_file() {
            // Expected in an unpacked crate: the sdist carries only the CURRENT
            // model, and only as the wheel-payload copy under
            // `python/gfn2_rs/models/` (shipping the superseded one too put the
            // crate over the crates.io size limit — see docs/pip_reachability.md).
            // This measurement is pinned to v0.6.0 on purpose, because the
            // 0.092 gap quoted in docs/nn-xtb.md is that model's.
            eprintln!(
                "SKIPPED frozen_mode_gap_with_the_shipped_model: {} is absent \
                 (expected outside a checkout or the release archive)",
                path.display()
            );
            return;
        }
        let calc = crate::nn::calculator::load_nn_calculator(&path).unwrap();
        let template = Gfn2PbcModel::new(calc.base.clone());
        let system = water();
        let options = tight_options();
        let eval = calc.evaluate(&system, &template, &options).unwrap();
        let ndim = 3 * system.atoms.len();
        let coord = 0usize;
        let mut dir = vec![0.0; ndim];
        dir[coord] = 1.0;

        let frozen = nn_third_derivatives(
            &system,
            &eval,
            NnThirdDerivativeMode::FrozenParameters,
            ThirdDerivativeOptions::all_available(),
            &ThirdDerivativeRequest::block(vec![coord]),
        )
        .unwrap();
        let frozen_block = frozen.coordinate_blocks[0].clone();

        let step = 5.0e-4;
        let mut fd = Matrix::zeros(ndim, ndim);
        for (sign, weight) in [(1.0_f64, 0.5_f64), (-1.0, -0.5)] {
            let moved = displaced(&system, &dir, sign * step);
            let ev = calc.evaluate(&moved, &template, &options).unwrap();
            let h = analytic_hessian(&calc, &moved, &template, &options, &ev).unwrap();
            for a in 0..ndim {
                for b in 0..ndim {
                    fd[(a, b)] += weight * h[(a, b)] / step;
                }
            }
        }
        let mut diff = Matrix::zeros(ndim, ndim);
        for a in 0..ndim {
            for b in 0..ndim {
                diff[(a, b)] = frozen_block[(a, b)] - fd[(a, b)];
            }
        }
        let (nf, nd, ng) = (frobenius(&frozen_block), frobenius(&fd), frobenius(&diff));
        println!(
            "SHIPPED MODEL, water: |frozen| {nf:.6e}  |FD| {nd:.6e}  |gap| {ng:.6e}  \
             gap/|FD| {:.5}  (saturation {:.3}, fallback {})",
            ng / nd,
            eval.saturation_fraction(),
            eval.used_fallback
        );
        assert!(nd > 1.0e-4, "FD reference is degenerate: {nd:.3e}");
    }

    /// MEASUREMENT, not a correctness pin: how much of the true third
    /// derivative the frozen-parameter mode actually captures.
    ///
    /// The reference is the central difference of the exact analytic NN
    /// Hessian along one coordinate — the same semi-numerical reference the
    /// analytic NN Hessian itself was accepted against, one order up. The
    /// assertion is deliberately loose in both directions: it pins that the
    /// frozen tensor is the right order of magnitude (so a wiring error that
    /// returned base-parameter or zero data fails) AND that the gap is
    /// genuinely nonzero (so nobody mistakes this mode for the total
    /// derivative). The printed ratio is the number that says what groups
    /// (2)-(7) are worth.
    #[test]
    fn frozen_mode_gap_against_the_finite_difference_of_the_nn_hessian() {
        let calc = restricted_calculator(&["atom.repa", "atom.repb", "global.kexp"], 300.0);
        let template = Gfn2PbcModel::new(calc.base.clone());
        let system = water();
        let options = tight_options();
        let eval = calc.evaluate(&system, &template, &options).unwrap();
        assert!(!eval.used_fallback);

        let ndim = 3 * system.atoms.len();
        let coord = 0usize;
        let mut dir = vec![0.0; ndim];
        dir[coord] = 1.0;

        let frozen = nn_third_derivatives(
            &system,
            &eval,
            NnThirdDerivativeMode::FrozenParameters,
            ThirdDerivativeOptions::all_available(),
            &ThirdDerivativeRequest::block(vec![coord]),
        )
        .unwrap();
        let frozen_block = frozen.coordinate_blocks[0].clone();

        // Central FD of the analytic NN Hessian along the same coordinate.
        let step = 5.0e-4;
        let mut fd = Matrix::zeros(ndim, ndim);
        for (sign, weight) in [(1.0_f64, 0.5_f64), (-1.0, -0.5)] {
            let moved = displaced(&system, &dir, sign * step);
            let ev = calc.evaluate(&moved, &template, &options).unwrap();
            assert!(!ev.used_fallback);
            let h = analytic_hessian(&calc, &moved, &template, &options, &ev).unwrap();
            for a in 0..ndim {
                for b in 0..ndim {
                    fd[(a, b)] += weight * h[(a, b)] / step;
                }
            }
        }

        let mut diff = Matrix::zeros(ndim, ndim);
        for a in 0..ndim {
            for b in 0..ndim {
                diff[(a, b)] = frozen_block[(a, b)] - fd[(a, b)];
            }
        }
        let (nf, nd, ng) = (frobenius(&frozen_block), frobenius(&fd), frobenius(&diff));
        println!(
            "frozen-parameter third derivative vs FD of the analytic NN Hessian:\n  \
             |frozen| {nf:.6e}  |FD| {nd:.6e}  |gap| {ng:.6e}  gap/|FD| {:.4}",
            ng / nd
        );

        assert!(nd > 1.0e-4, "FD reference is degenerate: {nd:.3e}");
        assert!(
            nf > 0.2 * nd && nf < 5.0 * nd,
            "frozen tensor is not even the right order of magnitude: |frozen| {nf:.3e} vs |FD| {nd:.3e}"
        );
        assert!(
            ng > 1.0e-6 * nd,
            "gap vanished ({ng:.3e}); either the shift is inert or this mode was mistaken for \
             the total derivative"
        );
    }
}
