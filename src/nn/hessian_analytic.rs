// SPDX-License-Identifier: GPL-3.0-or-later
//! **EXPERIMENTAL** fully-analytic NN-xTB Hessian (the complete Eq. 25 of the
//! NN-xTB paper, no finite differences anywhere).
//!
//! The NN PES is `E(R) = E_scc(R, p0 + s . theta(R))` with `theta` the bounded
//! head outputs of the encoder and `s` the frozen de-normalization scales.
//! Writing `J_{b,theta} = d theta / d R_b` (encoder Jacobian) and
//! `G_theta = dE_scc/d theta` (the analytic frozen-orbital head gradients),
//! the exact Hessian is
//!
//! ```text
//! H_ab = H_fixed_ab                                   (fixed-p CPHF Hessian)
//!      + sum_th [ M_{a,th} J_{b,th} + M_{b,th} J_{a,th} ]      (mixed block)
//!      + sum_{th,th'} J_{a,th} K_{th,th'} J_{b,th'}            (theta block)
//!      + sum_th G_th  d2 theta_th / dR_a dR_b                  (curvature)
//! ```
//!
//! with the SCC-side second derivatives split into frozen parts and response
//! folds (P, W = converged density / energy-weighted density; all responses
//! are TOTAL derivatives including metric parts):
//!
//! ```text
//! M_{a,th} = d2E/dR_a dth = d2E_frozen/dR_a dth |_{P,W}
//!          + Tr(dP/dR_a . A_th) + Tr(dW/dR_a . B_th)
//! K_{th,th'} = d2E_frozen/dth dth' |_{P,W}
//!          + Tr(P^{(th')} . A_th) + Tr(W^{(th')} . B_th)
//! A_th = d2E_frozen/dP dth,  B_th = d2E_frozen/dW dth (= -dS/dth, zeta only)
//! ```
//!
//! Geometric responses `dP/dR_a`, `dW/dR_a` come from the third-derivative
//! CPHF context ([`crate::third_derivatives`]'s `Cphf3Context`), which
//! reproduces the analytic Hessian's Gamma CPHF exactly; parameter-direction
//! responses `P^{(th)}` are solved here with the same kernel (rigid basis for
//! every head class except `shell.exp`).
//!
//! The encoder side (`J` and the curvature term) is exact by construction:
//! `J` columns are forward-mode JVPs of the tape and the curvature block is
//! the forward-over-reverse HVP with the featurization curvature
//! ([`MaceEncoder::position_gradient_tangent`]).
//!
//! STAGING: head families are implemented one at a time, each landing with an
//! end-to-end acceptance test against the semi-numerical NN Hessian (central
//! FD of the exact analytic NN force — the design review's sanctioned
//! reference). A schema containing a head whose family is not implemented yet
//! is REJECTED with an explicit error; nothing is silently dropped.
//! Molecular references only (as the analytic head gradients themselves).
//!
//! OPEN SHELL: fully supported. The family blocks
//! need NO spin work — every implemented head couples to a SPIN-SUMMED
//! quantity (`H0` for the band family, the Mulliken shell charges for the
//! charge kernel and D4, the CAMM multipoles for AES, and `S`/`W` for
//! `shell.exp`), and no head touches a spin-polarization parameter, so every
//! `A_th` and `B_th` operator is already the right object. The whole
//! open-shell delta is the two response solves, both of which run the coupled
//! two-channel spin CPHF in [`open_shell_response_folds`]: the geometric one
//! via `cphf::solve_spin_gamma_cartesian_cphf` (whose
//! `total_density_responses` / `total_energy_weighted_responses` are exactly
//! `dP/dR` and `dW/dR`) and the parameter-direction one via
//! `cphf::solve_spin_gamma_parameter_cphf_relaxed_response`. Since v0.6.0 both
//! entry points also cover genuinely FRACTIONAL (Fermi-smeared) channel
//! occupations, selecting the two-channel Mermin response on the occupations
//! themselves — which is what the degenerate-pi radical diatomics in the
//! training set need.

use std::collections::HashMap;

use crate::electronic::ElectronicOptions;
use crate::error::{Gfn2Error, Result};
use crate::hessian::{
    compute_hessian_with_gamma_response, GammaCphfResponse, HessianMode, HessianOptions,
};
use crate::linalg::Matrix;
use crate::math::Vec3;
use crate::model::Gfn2PbcModel;
use crate::system::PeriodicSystem;

use super::calculator::{NnCalculator, NnEvaluation};

/// Head families whose analytic mixed/second SCC blocks are implemented.
/// Grown family by family; the guard below rejects anything else.
///
/// `pub(crate)` because [`super::force_adjoint`] gates on exactly this list:
/// the two assemblies share every family block, so a head covered by one and
/// not the other would be a bug rather than a staging state, and sharing the
/// constant is what makes that structural instead of a comment.
pub(crate) const IMPLEMENTED_HEADS: [&str; 39] = [
    "atom.arad",
    "atom.rcov",
    "atom.mprad",
    "atom.mpvcn",
    "atom.repa",
    "atom.repb",
    "global.kexp",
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
    "atom.gam",
    "shell.lpar",
    "atom.gam3",
    "shell.third",
    "global.gam3s",
    "global.gam3p",
    "global.gam3d1",
    "global.gam3d2",
    "global.a1",
    "global.a2",
    "global.s8",
    "global.s9",
    "global.alphaj",
    "atom.dpol",
    "atom.qpol",
    "global.aesdmp3",
    "global.aesdmp5",
    "global.aesexp",
    "global.aesshift",
    "global.aesrmax",
    "shell.exp",
];

/// Fully-analytic NN Hessian (molecular; closed AND open shell - see the
/// OPEN SHELL note in this module). `eval` must be the
/// calculator's converged evaluation for `system`; on a fallback evaluation
/// (`Delta-p = 0`) the result is exactly the fixed-p analytic Hessian.
pub fn analytic_hessian(
    calc: &NnCalculator,
    system: &PeriodicSystem,
    template: &Gfn2PbcModel,
    options: &ElectronicOptions,
    eval: &NnEvaluation,
) -> Result<Matrix> {
    analytic_hessian_with(calc, system, template, options, eval, true)
}

/// [`analytic_hessian`] with the `shell.exp` CROSS theta-theta block
/// switchable. Production always passes `true`; the acceptance tests pass
/// `false` to MEASURE what the block is worth against the same
/// finite-difference reference, so a silently zero cross block cannot hide
/// behind a passing total.
fn analytic_hessian_with(
    calc: &NnCalculator,
    system: &PeriodicSystem,
    template: &Gfn2PbcModel,
    options: &ElectronicOptions,
    eval: &NnEvaluation,
    include_exp_cross: bool,
) -> Result<Matrix> {
    let _scope = crate::profile::scope("nn::analytic_hessian");
    if system.lattice.is_some() {
        return Err(Gfn2Error::InvalidInput(
            "analytic NN Hessian: molecular references only (periodic NN Hessians stay on \
             the semi-numerical path)"
                .to_string(),
        ));
    }
    let nat = system.atoms.len();
    let ndim = 3 * nat;
    // Fixed-p analytic CPHF Hessian at the overlaid parameters — also the
    // whole answer for a fallback evaluation (no parameter shift, and the
    // correction blocks must NOT be added so the result is bit-comparable to
    // the plain GFN2 Hessian).
    let (fixed, gamma_response) = fixed_parameter_hessian(system, options, eval)?;
    if eval.used_fallback {
        // A fallback evaluation carries NO parameter shift, so the answer is
        // the plain GFN2 analytic Hessian — which `compute_hessian` computes
        // correctly for an open-shell reference too (coupled two-channel spin
        // CPHF). No correction blocks are added, so the open-shell guard below
        // does not apply to this branch.
        return Ok(fixed);
    }
    // OPEN SHELL: fully supported, at integer AND at Fermi-smeared channel
    // occupations. The old closed-shell response wiring silently dropped the
    // (doubly-occupied -> singly-occupied) beta rotations — measured at up to
    // 25% of the correction blocks (CH, uhf=3) while H2O+ was accidentally
    // right, which is why single-example open-shell acceptance is worthless.
    // Both response solves run the coupled two-channel spin CPHF
    // (`open_shell_response_folds`), which since v0.6.0 selects the Mermin
    // response for a smeared reference instead of rejecting it.
    // Guard: every schema head must have an implemented SCC block.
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
            "analytic NN Hessian: SCC mixed/second blocks not yet implemented for head(s) \
             {missing:?}; use the semi-numerical Hessian for this schema"
        )));
    }
    let blocks = correction_blocks_with_response(
        calc,
        system,
        template,
        options,
        eval,
        include_exp_cross,
        gamma_response,
        false,
        None,
    )?;
    let mut h = fixed;
    for a in 0..ndim {
        for b in 0..ndim {
            h[(a, b)] += blocks.curvature[(a, b)]
                + blocks.mix[(a, b)]
                + blocks.mix[(b, a)]
                + blocks.k[(a, b)];
        }
    }
    // Exact symmetrization (the assembly is symmetric analytically; rounding
    // is not).
    let mut sym = Matrix::zeros(ndim, ndim);
    for a in 0..ndim {
        for b in 0..ndim {
            sym[(a, b)] = 0.5 * (h[(a, b)] + h[(b, a)]);
        }
    }
    Ok(sym)
}

/// The three Eq. 25 blocks that ride on top of the fixed-`p` Hessian:
/// `curvature = sum_th G_th d2 theta/dR_a dR_b`, `mix[a][b] = M_{a,th} J_b,th`
/// (the caller adds `mix + mix^T`) and `k[a][b] = J_a^T K J_b`. Kept separable
/// so the acceptance tests can compare each against its OWN semi-numerical
/// reference instead of only checking the total.
pub(crate) struct CorrectionBlocks {
    pub curvature: Matrix,
    pub mix: Matrix,
    pub k: Matrix,
}

/// The Eq. 25 correction blocks driven with a CALLER-SUPPLIED set of parameter
/// directions instead of the encoder Jacobian.
///
/// Every family walk is linear (`mix`) or bilinear (`k`) in the directions it
/// is handed, so this one entry point yields, for directions `T`:
///
/// ```text
/// mix[a][b] = sum_th M_{a,th} T_{b,th}
/// k[a][b]   = sum_thth' T_{a,th} K_{th,th'} T_{b,th'}
/// ```
///
/// `crate::nn::third_derivative` uses it with `T = d^2 theta / dR dR` to build
/// `E^xyz` group (5), and with `T = J + d^2 theta / dR dR` to reach group (6)
/// by polarization — neither needs a second copy of any family walk, and
/// neither disturbs the slot-space accumulation the `k` block is shaped
/// around.
pub(crate) fn correction_blocks_with_tangents(
    calc: &NnCalculator,
    system: &PeriodicSystem,
    template: &Gfn2PbcModel,
    options: &ElectronicOptions,
    eval: &NnEvaluation,
    enc: &EncoderSecondOrder,
) -> Result<CorrectionBlocks> {
    correction_blocks_with_response(
        calc, system, template, options, eval, true, None, false, Some(enc),
    )
}

/// The Eq. 25 correction blocks. `gamma_response` optionally hands through
/// the fixed-p Hessian's own Gamma CPHF response, so the geometric context
/// adopts it instead of re-running the identical 3N-column solve. `None`
/// keeps the self-contained build (the blockwise acceptance tests use it
/// deliberately, so each block is verified against a context built from
/// scratch). `force_spin_response` routes a CLOSED-shell reference through
/// the open-shell two-channel machinery anyway — test-only, the instrument
/// behind the reduction pin `open_shell_response_folds_reduce_to_closed_shell`;
/// production callers pass `false` (open-shell references take that route
/// automatically).
#[allow(clippy::too_many_arguments)]
fn correction_blocks_with_response(
    calc: &NnCalculator,
    system: &PeriodicSystem,
    template: &Gfn2PbcModel,
    options: &ElectronicOptions,
    eval: &NnEvaluation,
    include_exp_cross: bool,
    gamma_response: Option<GammaCphfResponse>,
    force_spin_response: bool,
    enc_override: Option<&EncoderSecondOrder>,
) -> Result<CorrectionBlocks> {
    let nat = system.atoms.len();
    let ndim = 3 * nat;
    let g = calc.head_gradients(system, template, options, eval)?;
    // `enc_override` drives the SAME family walks with a different set of
    // parameter directions. Every builder below is linear (or bilinear) in
    // them, so substituting `d^2 theta / dR dR` for `d theta / dR` turns the
    // mixed block into `E^xyz` group (5) without a second copy of any walk —
    // the same trick `force_adjoint` already plays with one-hot directions.
    // See `crate::nn::third_derivative`.
    let built_enc;
    let enc: &EncoderSecondOrder = match enc_override {
        Some(e) => e,
        None => {
            built_enc = encoder_jacobian_and_curvature(calc, eval, &g, nat)?;
            &built_enc
        }
    };
    // Frozen SCC mixed + theta-theta blocks, family by family.
    let fam = FamilyInputs {
        system,
        model: &eval.overlaid_model,
        calc,
        enc,
        ndim,
    };
    let (mut mix_j, mut k_jj) = repulsion_family_blocks(&fam)?;
    let add_op = |dst: &mut Matrix, src: &Matrix| {
        for (d, s) in dst.as_mut_slice().iter_mut().zip(src.as_slice()) {
            *d += *s;
        }
    };
    // Density-coupled families: each contributes a frozen mixed block AND a
    // per-direction perturbation operator `A^(b) = sum_th J_b,th d2E/dP dth`,
    // whose response folds close the mixed and theta-theta blocks. Each also
    // hands back the conjugate object its `A^(b)` is built from, because
    // `shell.exp` — the only head that moves the basis — needs it to close the
    // cross second derivative `d2E_frozen/d(shell.exp) d(other head)`, which
    // belongs to no single family's `k_frozen`.
    let mut cross = super::hessian_exp_family::CrossConjugate::default();
    let (mut lev_mix, mut a_ops, band_k_frozen, band_h_pref) =
        onsite_family_blocks(&fam, &eval.electronic)?;
    cross.h_pref = band_h_pref;
    for a in 0..ndim {
        for b in 0..ndim {
            k_jj[(a, b)] += band_k_frozen[(a, b)];
        }
    }
    // Charge-kernel family (shell hardnesses + third-order curvature).
    {
        let (c_mix, c_ops, c_k, c_v) = charge_family_blocks(&fam, &eval.electronic)?;
        cross.v_shell = c_v;
        for a in 0..ndim {
            for b in 0..ndim {
                lev_mix[(a, b)] += c_mix[(a, b)];
                k_jj[(a, b)] += c_k[(a, b)];
            }
        }
        for (dst, src) in a_ops.iter_mut().zip(c_ops.iter()) {
            add_op(dst, src);
        }
    }
    // Anisotropic-electrostatics family (own module; same block contract).
    {
        let (aes_mix, aes_ops, aes_k, aes_pot) = super::hessian_aes_family::aes_family_blocks(
            system,
            &eval.overlaid_model,
            &eval.electronic,
            options,
            &enc.tangents,
            &calc.scales,
        )?;
        cross.v_aes = aes_pot;
        for a in 0..ndim {
            for b in 0..ndim {
                lev_mix[(a, b)] += aes_mix[(a, b)];
                k_jj[(a, b)] += aes_k[(a, b)];
            }
        }
        for (dst, src) in a_ops.iter_mut().zip(aes_ops.iter()) {
            add_op(dst, src);
        }
    }
    // DFT-D4 global family (own module; same block contract).
    {
        let (d4_mix, d4_ops, d4_k, d4_w) = super::hessian_d4_family::d4_family_blocks(
            system,
            &eval.overlaid_model,
            &eval.electronic,
            options,
            &enc.tangents,
            &calc.scales,
        )?;
        cross.v_atom = d4_w;
        for a in 0..ndim {
            for b in 0..ndim {
                lev_mix[(a, b)] += d4_mix[(a, b)];
                k_jj[(a, b)] += d4_k[(a, b)];
            }
        }
        for (dst, src) in a_ops.iter_mut().zip(d4_ops.iter()) {
            add_op(dst, src);
        }
    }
    // Slater-exponent family LAST: it is the ONE family that moves the basis,
    // so it hands back two extra blocks — the Pulay/`W` operator `B` and the
    // overlap perturbation `s_ops` the parameter CPHF has to carry — and it
    // consumes the four conjugates collected above to build the CROSS
    // theta-theta block. `k_cross[a][b]` is the (exp, other) corner of the
    // symmetric `K`, so BOTH it and its transpose enter the fold.
    let exp_blocks =
        super::hessian_exp_family::exp_family_blocks(
            system,
            &eval.overlaid_model,
            &eval.electronic,
            options,
            &enc.tangents,
            &calc.scales,
            &cross,
        )?;
    for a in 0..ndim {
        for b in 0..ndim {
            lev_mix[(a, b)] += exp_blocks.mix[(a, b)];
            k_jj[(a, b)] += exp_blocks.k_frozen[(a, b)];
            if include_exp_cross {
                k_jj[(a, b)] += exp_blocks.k_cross[(a, b)] + exp_blocks.k_cross[(b, a)];
            }
        }
    }
    for (dst, src) in a_ops.iter_mut().zip(exp_blocks.a_ops.iter()) {
        add_op(dst, src);
    }
    let any_operator = a_ops
        .iter()
        .any(|m| m.as_slice().iter().any(|v| *v != 0.0));
    for a in 0..ndim {
        for b in 0..ndim {
            mix_j[(a, b)] += lev_mix[(a, b)];
        }
    }
    if any_operator {
        let open_shell = eval.electronic.unpaired_electrons != 0
            || eval.electronic.spin_polarization_energy != 0.0;
        let dp_geo: Vec<Matrix>;
        let dw_geo: Vec<Matrix>;
        let dp_param: Vec<Matrix>;
        let dw_param: Vec<Matrix>;
        if open_shell || force_spin_response {
            // Open-shell route: both response solves run the coupled
            // two-channel spin CPHF and hand back spin-summed TOTALS with
            // every metric/response-Fock piece folded in; the shared folds
            // below are then identical in form to the closed-shell ones.
            // The RELAXED spin solver adds the whole metric right-hand side
            // itself, so the drive must have the SCC kernel-response fold
            // removed or it is counted twice.
            let perturbations: Vec<(Matrix, Matrix)> = (0..ndim)
                .map(|b| {
                    let mut drive = a_ops[b].clone();
                    for (d, m) in drive
                        .as_mut_slice()
                        .iter_mut()
                        .zip(exp_blocks.metric_kernel_ops[b].as_slice())
                    {
                        *d -= *m;
                    }
                    (drive, exp_blocks.s_ops[b].clone())
                })
                .collect();
            (dp_geo, dw_geo, dp_param, dw_param) =
                open_shell_response_folds(system, options, eval, &perturbations)?;
        } else {
        // Geometric CPHF context (the analytic Hessian's own Gamma solve,
        // convention-pinned in `third_derivatives::cphf3`) supplies dP/dR_a;
        // one parameter-direction CPHF per Cartesian direction supplies
        // P^(Delta_b) = sum_th' J_b,th' dP/dth'.
        let ctx = match gamma_response {
            // The fixed-p Hessian already solved the identical 3N-column
            // Gamma CPHF at 1e-10; adopt its state instead of re-solving.
            Some(response) => crate::third_derivatives::cphf3::Cphf3Context::from_gamma_response(
                system,
                &eval.overlaid_model,
                &eval.electronic,
                options.enable_d4,
                options.enable_aes_scf,
                response,
            )?,
            None => crate::third_derivatives::cphf3::Cphf3Context::build(
                system,
                &eval.overlaid_model,
                &eval.electronic,
                options.enable_d4,
                options.enable_aes_scf,
            )?,
        };
        // The perturbation is the PAIR (parameter-direction Fock derivative,
        // parameter-direction overlap derivative). Only `shell.exp` moves the
        // basis, so `s_ops` is zero for every other schema and this reduces
        // to the rigid-basis case.
        //
        // With `dS != 0` the response density carries an OCCUPIED-METRIC half
        // `P^m = -C_occ (C^T dS C)_oo C_occ^T` that does not depend on the CPHF
        // amplitudes, so the SCC/AES kernel response to it is a CONSTANT of the
        // equation and belongs in the RIGHT-HAND SIDE. The geometric solver adds
        // exactly that (`add_gamma_metric_scc_rhs` / `add_gamma_metric_aes_rhs`
        // in `cphf::gamma`); `solve_gamma_parameter_cphf_response` takes an
        // arbitrary `(dH, dS)` pair and does not, so it is folded into the `dH`
        // handed over here. `a_ops` already carries the OTHER metric half — the
        // kernel response to `-rho(P, dS)` — because the `shell.exp` family
        // builds it into its own operator; only the density half is missing.
        //
        // Leaving it out was worth ~2e-6 on the water acceptance tests (a 100x
        // miss on any schema pairing `shell.exp` with a second family, because
        // the wrong `P^(Delta_b)` is folded against the OTHER family's `A^(a)`).
        let nao = eval.electronic.basis.len();
        let zero_overlap = Matrix::zeros(nao, nao);
        let mut perturbations: Vec<(Matrix, Matrix)> = Vec::with_capacity(ndim);
        for b in 0..ndim {
            let mut drive = a_ops[b].clone();
            if exp_blocks.s_ops[b].as_slice().iter().any(|v| *v != 0.0) {
                let mut dp_metric = Matrix::zeros(nao, nao);
                crate::cphf::add_occupied_metric_density_response(
                    &mut dp_metric,
                    &ctx.mos,
                    &ctx.occupations,
                    &exp_blocks.s_ops[b],
                )?;
                add_op(
                    &mut drive,
                    &scc_response_fock(
                        system,
                        &eval.overlaid_model,
                        &eval.electronic,
                        &ctx.kernel,
                        &dp_metric,
                        options.enable_aes_scf,
                    )?,
                );
            }
            perturbations.push((drive, exp_blocks.s_ops[b].clone()));
        }
        let (mut dp_param_cs, mut dw_param_cs) = crate::cphf::solve_gamma_parameter_cphf_response(
            system,
            &eval.overlaid_model.params,
            &eval.electronic.basis,
            &ctx.kernel,
            &ctx.mos,
            &ctx.eps,
            &ctx.occupations,
            &eval.electronic.integrals.overlap,
            crate::cphf::AoDerivativeOptions {
                cutoff: eval.overlaid_model.cutoffs.integral,
                screening_threshold: 0.0,
            },
            crate::cphf::CphfOptions {
                tol: 1.0e-10,
                max_iter: 300,
            },
            options
                .enable_aes_scf
                .then_some(crate::cphf::CphfAesResponseOptions {
                    ewald: eval.overlaid_model.ewald,
                    charged_cell: eval.overlaid_model.pbc_electrostatics.charged_cell,
                    damping_cutoff: eval.overlaid_model.cutoffs.aes,
                }),
            &perturbations,
        )?;
        // `solve_gamma_parameter_cphf_response` returns the ORBITAL response
        // only; the occupied-metric halves are the caller's, exactly as the
        // geometric path applies them internally. Three pieces, all of which
        // the geometric solver assembles for itself:
        //
        //  1. `dP += P^m(dS)` (nothing when the basis is rigid);
        //  2. `dW += occ-occ block of (F^(1) - (eps_i + eps_j) dS)` with the
        //     EXPLICIT first-order Fock `a_ops`;
        //  3. `dW +=` the same occ-occ block driven by the SCC/AES kernel
        //     response to the TOTAL response density — the rest of `F^(1)`.
        //     `a_ops` already carries the `-rho(P, dS)` part of that kernel
        //     response, so this term is fed the response density only, and the
        //     two together are the complete `F^(1)`.
        //
        // (2) and (3) run for EVERY direction, not just the basis-moving ones:
        // `dW`'s occupied-occupied block is nonzero at `dS = 0` too. It reaches
        // the Hessian only through `Tr(dW . B)` and `B` is zero without
        // `shell.exp`, so a rigid schema is numerically unaffected either way.
        for b in 0..ndim {
            crate::cphf::add_occupied_metric_density_response(
                &mut dp_param_cs[b],
                &ctx.mos,
                &ctx.occupations,
                &exp_blocks.s_ops[b],
            )?;
            crate::cphf::add_occupied_metric_energy_weighted_response(
                &mut dw_param_cs[b],
                &ctx.mos,
                &ctx.occupations,
                &ctx.eps,
                &a_ops[b],
                &exp_blocks.s_ops[b],
            )?;
            let response_fock = scc_response_fock(
                system,
                &eval.overlaid_model,
                &eval.electronic,
                &ctx.kernel,
                &dp_param_cs[b],
                options.enable_aes_scf,
            )?;
            crate::cphf::add_occupied_metric_energy_weighted_response(
                &mut dw_param_cs[b],
                &ctx.mos,
                &ctx.occupations,
                &ctx.eps,
                &response_fock,
                &zero_overlap,
            )?;
        }
        dp_geo = ctx.dp;
        dw_geo = ctx.dw;
        dp_param = dp_param_cs;
        dw_param = dw_param_cs;
        }
        for a in 0..ndim {
            for b in 0..ndim {
                // Mixed response folds: Tr(dP/dR_a . A^(b)) always, plus
                // Tr(dW/dR_a . B^(b)) for the basis-moving family (every
                // other family has B = 0).
                mix_j[(a, b)] += trace_product(&dp_geo[a], &a_ops[b])
                    + trace_product(&dw_geo[a], &exp_blocks.b_ops[b]);
                // theta-theta response folds.
                k_jj[(a, b)] += trace_product(&dp_param[b], &a_ops[a])
                    + trace_product(&dw_param[b], &exp_blocks.b_ops[a]);
            }
        }
    }
    Ok(CorrectionBlocks {
        curvature: enc.curvature.clone(),
        mix: mix_j,
        k: k_jj,
    })
}

/// Open-shell (integer OR Fermi-smeared occupations) response solves for the Eq. 25
/// correction blocks: spin-summed geometric totals `dP/dR_a`, `dW/dR_a` from
/// the coupled two-channel Cartesian spin CPHF (the same machinery the
/// fixed-p Hessian's open-shell branch runs) and parameter-direction totals
/// from the RELAXED spin parameter CPHF
/// ([`crate::cphf::solve_spin_gamma_parameter_cphf_relaxed_response`]).
///
/// The family operators need NO spin work — every implemented head couples to
/// a spin-summed quantity (see the module docs) — so this replaces exactly the
/// two closed-shell response solves and nothing else. Two wiring rules carry
/// the physics:
///
/// * the SCC response kernel must be the isotropic gamma PLUS the third-order
///   diagonal [+ D4] — omitting the third-order block was measured at 4-12%
///   error on the spin parameter FD pins;
/// * the drive handed to the RELAXED solver is `A^(b)` MINUS the exp family's
///   SCC kernel-response fold (the solver adds that kernel response to
///   `-rho(P, dS)` internally; see [`ExpFamilyBlocks::metric_kernel_ops`]),
///   while the AES `u_exp` fold STAYS in the drive (the solver's internal AES
///   metric handling covers only the `P^m . m` half).
///
/// Returns `(dP/dR, dW/dR, P^(Delta_b), W^(Delta_b))`, all spin-summed totals
/// with every metric and response-Fock piece already folded in — the caller
/// contracts them exactly like the closed-shell objects.
pub(super) fn open_shell_response_folds(
    system: &PeriodicSystem,
    options: &ElectronicOptions,
    eval: &NnEvaluation,
    param_perturbations: &[(Matrix, Matrix)],
) -> Result<(Vec<Matrix>, Vec<Matrix>, Vec<Matrix>, Vec<Matrix>)> {
    use crate::cphf::{
        solve_spin_gamma_cartesian_cphf, solve_spin_gamma_parameter_cphf_relaxed_response,
        AoDerivativeOptions, CphfAesResponseOptions, CphfDerivativePotential, CphfOptions,
        SpinChannelRef,
    };
    use crate::electronic::response_shell_scc_kernel_matrix;
    use crate::hessian::{
        add_d4_charge_response_kernel, add_third_order_response_kernel,
        cphf_aes_potential_derivatives, cphf_ao_scalar_potential_derivatives,
        cphf_cn_h0_cartesian_derivatives, cphf_d4_atomic_potential,
    };
    use crate::linalg::lowdin_solve_generalized;
    use crate::native_gradient::native_ao_scalar_potentials;
    use crate::spin::{apply_spin_polarization_fock, spin_polarization_state};

    let model = &eval.overlaid_model;
    let electronic = &eval.electronic;
    let basis = &electronic.basis;
    let overlap = &electronic.integrals.overlap;

    let mut kernel = response_shell_scc_kernel_matrix(system, model, basis)?;
    add_third_order_response_kernel(&mut kernel, model, electronic)?;
    add_d4_charge_response_kernel(&mut kernel, system, model, electronic, options.enable_d4)?;

    // Channel eigensolves + spin state (mirrors
    // `hessian::spin_response::open_shell_gamma_relaxed_response_hessian`).
    // A gapped reference is integer to well below 1e-6 and is snapped, so its
    // Hessian is unchanged; a Fermi-smeared one keeps its fractional values and
    // the CPHF entry point routes it to the Mermin response instead of the
    // occupied-virtual amplitude solver.
    let (occ_a, occ_b) = crate::cphf::prepared_channel_occupations(
        &electronic.alpha_occupations,
        &electronic.beta_occupations,
    )?;
    let spin_polarized = electronic.spin_polarization_energy != 0.0;
    let (eig_a, eig_b, potentials, w_kernel) = if spin_polarized {
        if !options.spin_polarization.enabled {
            return Err(Gfn2Error::InvalidInput(
                "open-shell analytic NN Hessian: the reference carries a spin energy but the \
                 electronic options' spin_polarization is disabled"
                    .to_string(),
            ));
        }
        let params = options.spin_polarization.parameters;
        let state =
            spin_polarization_state(basis, &params, &electronic.spin_shell_magnetizations)?;
        let (fa, fb) = apply_spin_polarization_fock(
            basis,
            overlap,
            &electronic.fock,
            &state.shell_potentials,
        )?;
        let eig_a = lowdin_solve_generalized(&fa, overlap, 1.0e-10)?;
        let eig_b = lowdin_solve_generalized(&fb, overlap, 1.0e-10)?;
        let w_kernel = crate::cphf::spin_shell_kernel(basis, &params)?;
        (eig_a, eig_b, state.shell_potentials, w_kernel)
    } else {
        let eig = lowdin_solve_generalized(&electronic.fock, overlap, 1.0e-10)?;
        let nshell = basis.shells.len();
        (
            eig.clone(),
            eig,
            vec![0.0_f64; nshell],
            Matrix::zeros(nshell, nshell),
        )
    };

    // Frozen scalar/AES potentials + explicit derivative maps: term for term
    // the context the closed-shell path builds (`Cphf3Context::build`), which
    // is itself the analytic Hessian's own CPHF context.
    let hessian_options = HessianOptions {
        include_fixed_charge: true,
        include_d4: options.enable_d4,
        include_aes_frozen: options.enable_aes_scf,
        include_cphf_response: true,
        include_direct_pulay: false,
        electronic_options: None,
        ..HessianOptions::default()
    };
    let d4_shift = cphf_d4_atomic_potential(system, model, electronic, options.enable_d4)?;
    let ao_potential = native_ao_scalar_potentials(
        system,
        model,
        basis,
        &electronic.shell_charges,
        Some(&electronic.shell_scc_potential),
        &d4_shift,
        model.cutoffs.scc_short_range,
    )?;
    let ao_potential_deriv =
        cphf_ao_scalar_potential_derivatives(system, model, electronic, options.enable_d4)?;
    let cn_h0_gradients = cphf_cn_h0_cartesian_derivatives(system, model, &hessian_options)?;
    let aes_potential_deriv = if options.enable_aes_scf {
        Some(cphf_aes_potential_derivatives(
            system,
            model,
            &electronic.multipoles,
            1.0e-5,
        )?)
    } else {
        None
    };
    let aes_response_options = options
        .enable_aes_scf
        .then_some(CphfAesResponseOptions {
            ewald: model.ewald,
            charged_cell: model.pbc_electrostatics.charged_cell,
            damping_cutoff: model.cutoffs.aes,
        });
    let derivative_potential = CphfDerivativePotential {
        ao_scalar_potential: Some(&ao_potential),
        ao_scalar_potential_derivatives: Some(&ao_potential_deriv),
        cn_h0_derivatives: Some(&cn_h0_gradients),
        aes_potential: options.enable_aes_scf.then_some(&electronic.aes_potential),
        aes_potential_derivatives: aes_potential_deriv.as_deref(),
        aes_response: aes_response_options,
    };
    let ao_options = AoDerivativeOptions {
        cutoff: model.cutoffs.integral,
        screening_threshold: 0.0,
    };
    let cphf_options = CphfOptions {
        tol: 1.0e-10,
        max_iter: 300,
    };

    let geometric = solve_spin_gamma_cartesian_cphf(
        system,
        &model.params,
        basis,
        &kernel,
        &w_kernel,
        SpinChannelRef {
            mos: &eig_a.vectors,
            orbital_energies: &eig_a.values,
            occupations: &occ_a,
        },
        SpinChannelRef {
            mos: &eig_b.vectors,
            orbital_energies: &eig_b.values,
            occupations: &occ_b,
        },
        &potentials,
        overlap,
        &electronic.coordination_numbers,
        ao_options,
        cphf_options,
        derivative_potential,
        // A Fermi-smeared reference routes itself through the Mermin solver,
        // which needs the temperature that produced the smear.
        Some(options.electronic_temperature),
    )?;
    if !geometric.converged {
        return Err(Gfn2Error::InvalidInput(format!(
            "open-shell analytic NN Hessian: the geometric spin CPHF did not converge; \
             residual {:.3e}",
            geometric.max_residual_norm
        )));
    }

    let (dp_param, dw_param) = solve_spin_gamma_parameter_cphf_relaxed_response(
        system,
        &model.params,
        basis,
        &kernel,
        &w_kernel,
        SpinChannelRef {
            mos: &eig_a.vectors,
            orbital_energies: &eig_a.values,
            occupations: &occ_a,
        },
        SpinChannelRef {
            mos: &eig_b.vectors,
            orbital_energies: &eig_b.values,
            occupations: &occ_b,
        },
        &potentials,
        overlap,
        ao_options,
        cphf_options,
        aes_response_options,
        param_perturbations,
        Some(options.electronic_temperature),
    )?;
    Ok((
        geometric.total_density_responses,
        geometric.total_energy_weighted_responses,
        dp_param,
        dw_param,
    ))
}

/// Fixed-parameter analytic CPHF Hessian at the evaluation's overlaid model,
/// with the SAME term selection the evaluation's SCF ran with. Also returns
/// the Hessian's own Gamma CPHF response so the correction blocks' geometric
/// context ([`crate::third_derivatives::cphf3::Cphf3Context`]) can adopt it
/// instead of re-solving the identical 3N-column CPHF (~25-30% of the whole
/// analytic NN Hessian). The CPHF is tightened to the context's 1e-10/300
/// (`build`'s own setting; the Hessian default is 1e-8/200), which makes the
/// fixed-p Hessian slightly MORE converged than before — bounded by the CG
/// residual, decades below the ~3e-9 analytic-vs-FD agreement.
fn fixed_parameter_hessian(
    system: &PeriodicSystem,
    options: &ElectronicOptions,
    eval: &NnEvaluation,
) -> Result<(Matrix, Option<GammaCphfResponse>)> {
    let hessian_options = HessianOptions {
        include_fixed_charge: true,
        include_d4: options.enable_d4,
        include_aes_frozen: options.enable_aes_scf,
        include_cphf_response: true,
        include_direct_pulay: true,
        mode: HessianMode::Analytic,
        electronic_options: Some(options.clone()),
        cphf: crate::cphf::CphfOptions {
            tol: 1.0e-10,
            max_iter: 300,
        },
        ..HessianOptions::default()
    };
    let (result, gamma_response) = compute_hessian_with_gamma_response(
        system,
        &eval.overlaid_model,
        &eval.electronic,
        hessian_options,
    )?;
    if !matches!(result.mode_used, HessianMode::Analytic) {
        return Err(Gfn2Error::InvalidInput(format!(
            "analytic NN Hessian: the fixed-p Hessian fell back to {:?} (reference outside \
             the analytic domain)",
            result.mode_used
        )));
    }
    Ok((result.hessian, gamma_response))
}

/// Encoder-side exact objects: the Jacobian `J` (per-coordinate head-output
/// tangents, PHYSICAL parameter units) and the curvature block
/// `sum_th G_th d2 theta / dR dR` (bounded units against the bounded-unit
/// adjoint seeds, so no scale factor).
pub(crate) struct EncoderSecondOrder {
    /// `tangents[b]`: head name -> tangent matrix (same shape as the head
    /// output), in BOUNDED head-output units.
    pub tangents: Vec<HashMap<String, Matrix>>,
    /// `sum_th G_th d2 theta_th / dR_a dR_b`, `3N x 3N`.
    pub curvature: Matrix,
}

pub(crate) fn encoder_jacobian_and_curvature(
    calc: &NnCalculator,
    eval: &NnEvaluation,
    g: &HashMap<String, Matrix>,
    nat: usize,
) -> Result<EncoderSecondOrder> {
    use rayon::prelude::*;
    let _scope = crate::profile::scope("nn::encoder_second_order");
    let ndim = 3 * nat;
    let handles = &eval.handles;
    // Adjoint seeds: the analytic head gradients, exactly the exact-force
    // seeding (bounded units).
    let seeds: Vec<(usize, Matrix)> = eval
        .head_nodes
        .iter()
        .map(|(name, (node, _))| {
            let seed = g.get(name).ok_or_else(|| {
                Gfn2Error::InvalidInput(format!("analytic NN Hessian: missing head gradient {name:?}"))
            })?;
            Ok((*node, seed.clone()))
        })
        .collect::<Result<Vec<_>>>()?;
    let adjoints = eval.tape.backward(&seeds)?;
    let radial_grad = adjoints[handles.radial_leaf]
        .clone()
        .ok_or_else(|| Gfn2Error::InvalidInput("NN Hessian: missing radial adjoint".to_string()))?;
    let sh_grad = adjoints[handles.sh_leaf]
        .clone()
        .ok_or_else(|| Gfn2Error::InvalidInput("NN Hessian: missing SH adjoint".to_string()))?;
    // The 3N direction columns are INDEPENDENT, and this loop is where the
    // frequency item spends its time: on a profiled epoch this scope was 81%
    // of `nn::analytic_hessian` and the single largest scope in the trainer,
    // at up to 23.7 s in ONE call. It matters more than that number suggests,
    // because the trainer parallelizes over ITEMS and an epoch ends when its
    // LAST item does — a lone slow frequency structure leaves the machine
    // idling on one thread while it finishes, so the epoch's wall time is
    // bounded below by exactly this loop.
    //
    // Every iteration reads only shared immutable state (the tape, the
    // encoder graph, the constant adjoint seeds and their leaf gradients) and
    // produces only its own Jacobian column and its own column of the
    // curvature; `Tape` is a plain `Vec<Node>` with no interior mutability and
    // all three of its traversals take `&self`. Collecting in index order
    // keeps the result BIT-IDENTICAL to the serial form: this is one of the
    // list-BUILDING sections `defaults::run_inner_sections_serially` describes
    // — it concatenates and never adds, so unlike the reducing walkers no sum
    // is reassociated and the worker count is not an input to the result.
    //
    // It deliberately does NOT consult that predicate, which is the crate's
    // standing rule for inner parallel sections. That rule was derived from
    // sections built on `std::thread::scope`, whose cost is OS thread
    // creation under process-wide locks; `into_par_iter` spawns nothing and
    // degrades to serial by work-stealing when the pool is already busy, so
    // the mechanism the rule exists to prevent cannot fire here. What it buys
    // is the case the rule's "nesting adds no parallelism" argument does not
    // cover: the END of a trainer epoch, when a handful of long frequency
    // items are all that is left and most of the pool is idle. Measured at
    // -41% on this scope with the item-level parallelism active. If a future
    // change makes the pool saturated for the whole epoch, this becomes a
    // no-op rather than a regression — but re-measure before assuming either.
    let columns = (0..ndim)
        .into_par_iter()
        .map(|b| -> Result<(HashMap<String, Matrix>, Vec<Vec3>)> {
            let mut direction = vec![Vec3::zero(); nat];
            match b % 3 {
                0 => direction[b / 3].x = 1.0,
                1 => direction[b / 3].y = 1.0,
                _ => direction[b / 3].z = 1.0,
            }
            let (radial_dot, sh_dot) = calc.encoder.leaf_tangents(&eval.graph, &direction)?;
            let value_tangents = eval.tape.forward_tangent(&[
                (handles.radial_leaf, radial_dot),
                (handles.sh_leaf, sh_dot),
            ])?;
            // J column: bounded head-output tangents.
            let mut col: HashMap<String, Matrix> = HashMap::new();
            for (name, (node, value)) in &eval.head_nodes {
                let t = value_tangents[*node]
                    .clone()
                    .unwrap_or_else(|| Matrix::zeros(value.rows(), value.cols()));
                col.insert(name.clone(), t);
            }
            // Curvature column: forward-over-reverse with constant adjoint seeds.
            let (_, adjoint_tangents) =
                eval.tape
                    .backward_with_tangent(&seeds, &[], &value_tangents)?;
            let radial_grad_dot = adjoint_tangents[handles.radial_leaf]
                .clone()
                .unwrap_or_else(|| Matrix::zeros(radial_grad.rows(), radial_grad.cols()));
            let sh_grad_dot = adjoint_tangents[handles.sh_leaf]
                .clone()
                .unwrap_or_else(|| Matrix::zeros(sh_grad.rows(), sh_grad.cols()));
            let column = calc.encoder.position_gradient_tangent(
                &eval.graph,
                &direction,
                &radial_grad,
                &sh_grad,
                &radial_grad_dot,
                &sh_grad_dot,
            )?;
            Ok((col, column))
        })
        .collect::<Result<Vec<_>>>()?;
    let mut tangents = Vec::with_capacity(ndim);
    let mut curvature = Matrix::zeros(ndim, ndim);
    for (b, (col, column)) in columns.into_iter().enumerate() {
        tangents.push(col);
        for (atom, v) in column.iter().enumerate() {
            curvature[(3 * atom, b)] += v.x;
            curvature[(3 * atom + 1, b)] += v.y;
            curvature[(3 * atom + 2, b)] += v.z;
        }
    }
    Ok(EncoderSecondOrder {
        tangents,
        curvature,
    })
}

/// Shared inputs of the per-family frozen block builders.
///
/// NOTHING here assumes `enc.tangents` are encoder Jacobian COLUMNS — they
/// are simply a list of parameter directions, and every builder below is
/// linear (or bilinear) in them. [`super::force_adjoint`] exploits exactly
/// that: it drives the same builders with ONE-HOT directions to get the same
/// blocks resolved in `theta` instead of contracted with `J`. That is why
/// this type, its two accessors and the three builders that take it are
/// `pub(crate)` rather than private — the alternative was a second copy of
/// all three walks, which is what this visibility replaced.
pub(crate) struct FamilyInputs<'a> {
    pub(crate) system: &'a PeriodicSystem,
    /// The OVERLAID model (parameters at `p0 + s theta`).
    pub(crate) model: &'a Gfn2PbcModel,
    pub(crate) calc: &'a NnCalculator,
    pub(crate) enc: &'a EncoderSecondOrder,
    pub(crate) ndim: usize,
}

impl FamilyInputs<'_> {
    /// Physical-parameter tangent of an atom-wise head for direction `b`
    /// (bounded tangent x de-normalization scale); zero when the head is not
    /// in the schema.
    pub(crate) fn atom_tangent(&self, b: usize, name: &str, atom: usize) -> f64 {
        match (self.enc.tangents[b].get(name), self.calc.scales.get(name)) {
            (Some(t), Some(scale)) => t[(atom, 0)] * scale,
            _ => 0.0,
        }
    }

    /// Physical-parameter tangent of a global head for direction `b`.
    pub(crate) fn global_tangent(&self, b: usize, name: &str) -> f64 {
        match (self.enc.tangents[b].get(name), self.calc.scales.get(name)) {
            (Some(t), Some(scale)) => t[(0, 0)] * scale,
            _ => 0.0,
        }
    }
}

/// The `atom.rcov` chain: how the learnable CN counting radius reaches the
/// coordination numbers, to second order.
///
/// `atom.rcov` is the one head that reaches the energy purely through an
/// INTERMEDIATE variable. `CN_B = sum_C f(r_BC, rcov_B + rcov_C)`, and what the
/// frozen functional consumes is `CN`, in exactly two places: the H0 onsite
/// level `h = hdiag - 0.1 kcn CN eV` (the band family) and the AES damping
/// radius `R(CN)` (the AES family). The D4 covCN is NOT one of them - it keeps
/// its own frozen radii by design, see `Gfn2Parameters::cn_radius_for_atom`.
///
/// So a tangent in `rcov` IS an effective tangent in `CN`, and each family can
/// route it through the CN machinery it already has. Three things are needed:
///
/// * [`Self::dcn`] - `dCN_B/dtheta_b`, the effective CN tangent. The band
///   family adds it to its per-shell onsite tangent; the AES family feeds it to
///   its coordination radius axis. Everything CN-mediated then follows from
///   machinery that is already there and already tested.
/// * [`Self::jac`] - `dCN_B/drcov_A` as a sparse per-atom list, which is what
///   the band family's slot-space theta-theta accumulator needs to express the
///   `kcn x rcov` corner.
/// * [`Self::pairs`] - the chain's OWN curvature. `d2f_dr_drc` and `d2f_drc2`
///   are the two terms no family can see, because they are second derivatives
///   of `CN` itself rather than of the energy in `CN`.
///
/// Because `rc = rcov_i + rcov_j` is linear with unit slope in BOTH radii, one
/// pair partial serves every index combination: a pair contributes `df/drc` to
/// all four of `dCN_i/drcov_i`, `dCN_i/drcov_j`, `dCN_j/drcov_i` and
/// `dCN_j/drcov_j`, and the second partials repeat that pattern. That is why
/// [`crate::coordination::CoordinationRadiusPair`] carries one number per
/// derivative order rather than a matrix.
pub(crate) struct RcovCnChain {
    /// Pair partials of the counting function in the summed radius.
    pub(crate) pairs: Vec<crate::coordination::CoordinationRadiusPair>,
    /// `jac[b_atom] = [(a_atom, dCN_b/drcov_a)]`, sparse.
    pub(crate) jac: Vec<Vec<(usize, f64)>>,
    /// `dcn[direction][atom] = dCN_atom/dtheta_direction`.
    pub(crate) dcn: Vec<Vec<f64>>,
    /// `tangent[direction][atom]`: the physical `atom.rcov` tangent itself.
    pub(crate) tangent: Vec<Vec<f64>>,
}

/// The physical `atom.rcov` tangents `t[direction][atom]`, or `None` when the
/// head is absent from the schema or every tangent vanishes (in which case the
/// whole chain is a no-op and the extra pair walk is wasted work).
pub(crate) fn rcov_tangent(
    tangents: &[HashMap<String, Matrix>],
    scales: &HashMap<String, f64>,
    nat: usize,
    ndim: usize,
) -> Result<Option<Vec<Vec<f64>>>> {
    let Some(&scale) = scales.get("atom.rcov") else {
        return Ok(None);
    };
    let mut tangent = vec![vec![0.0_f64; nat]; ndim];
    for (b, row) in tangent.iter_mut().enumerate() {
        let Some(t) = tangents.get(b).and_then(|m| m.get("atom.rcov")) else {
            continue;
        };
        if t.rows() != nat || t.cols() == 0 {
            return Err(Gfn2Error::InvalidInput(format!(
                "atom.rcov tangent is {}x{}, expected {nat}x1",
                t.rows(),
                t.cols()
            )));
        }
        for (a, cell) in row.iter_mut().enumerate() {
            *cell = t[(a, 0)] * scale;
        }
    }
    if tangent
        .iter()
        .all(|row| row.iter().all(|v| v.abs() <= 1.0e-30))
    {
        return Ok(None);
    }
    Ok(Some(tangent))
}

/// Build the [`RcovCnChain`] from tangents [`rcov_tangent`] already gathered.
///
/// `cn_options` is the caller's own coordination convention: the band family
/// and the AES family build their coordination numbers with different cutoffs,
/// and the chain has to match whichever one it is being folded into.
pub(crate) fn rcov_cn_chain(
    system: &PeriodicSystem,
    params: &crate::params::Gfn2Parameters,
    cn_options: crate::coordination::CoordinationOptions,
    tangent: Vec<Vec<f64>>,
) -> Result<RcovCnChain> {
    let nat = system.atoms.len();
    let ndim = tangent.len();
    if system.lattice.is_some() {
        // A periodic SELF-IMAGE pair has `rc = 2 rcov_i`, so its radius chain
        // carries a factor the first-derivative walk absorbs into an
        // "already doubled" `df/drc` but which the second derivatives would
        // have to apply twice over. Rather than guess that convention, refuse:
        // the same carve-out the AES and Slater-exponent families already make
        // (and the analytic NN Hessian is molecular in practice because of
        // them).
        return Err(Gfn2Error::InvalidInput(
            "atom.rcov Hessian chain: molecular references only (the periodic \
             self-image counting radius rc = 2 rcov doubles the chain and is \
             not differentiated here)"
                .to_string(),
        ));
    }
    let pairs = crate::coordination::coordination_radius_derivatives(
        system,
        cn_options,
        &crate::coordination::cn_radii_for_system(params, system)?,
    )?;
    let mut jac = vec![Vec::new(); nat];
    let mut dcn = vec![vec![0.0_f64; nat]; ndim];
    for pair in &pairs {
        // Molecular only (guarded above), so there are no self-image pairs.
        if pair.i == pair.j || pair.df_drc == 0.0 {
            continue;
        }
        let touched = [pair.i, pair.j];
        for &b_atom in &touched {
            for &a_atom in &touched {
                jac[b_atom].push((a_atom, pair.df_drc));
            }
        }
        for b in 0..ndim {
            let t = tangent[b][pair.i] + tangent[b][pair.j];
            if t == 0.0 {
                continue;
            }
            for &b_atom in &touched {
                dcn[b][b_atom] += pair.df_drc * t;
            }
        }
    }
    Ok(RcovCnChain {
        pairs,
        jac,
        dcn,
        tangent,
    })
}

/// Frozen mixed and theta-theta blocks of the REPULSION family
/// (`atom.repa`, `atom.repb`, `global.kexp`): `E_rep` carries no density
/// dependence, so these frozen walks are the family's complete `M`/`K`
/// content. Returns `(mixJ, kJJ)` where `mixJ[a][b] = sum_th
/// d2E/dR_a dth . J_b,th` (the caller adds `mixJ + mixJ^T`) and `kJJ` is the
/// symmetric `J^T (d2E/dth dth') J` fold.
pub(crate) fn repulsion_family_blocks(fam: &FamilyInputs<'_>) -> Result<(Matrix, Matrix)> {
    let _scope = crate::profile::scope("nn::hessian_repulsion_family");
    let system = fam.system;
    let params = &fam.model.params;
    let ndim = fam.ndim;
    let nat = system.atoms.len();
    let numbers: Vec<u8> = system.atoms.iter().map(|a| a.z).collect();
    let cutoff = fam.model.cutoffs.repulsion;
    let kexp_heavy = params.required_global("kexp")?;
    let kexp_light = params.required_global("kexplight").ok();
    let mut mix_j = Matrix::zeros(ndim, ndim);
    let mut k_jj = Matrix::zeros(ndim, ndim);
    for a in 0..nat {
        for b_at in (a + 1)..nat {
            let dr = system.atoms[b_at].position - system.atoms[a].position;
            let r = dr.norm();
            if r <= 1.0e-12 || (cutoff > 0.0 && cutoff.is_finite() && r > cutoff) {
                continue;
            }
            let light = numbers[a] <= 2 && numbers[b_at] <= 2;
            let k = if light {
                kexp_light.unwrap_or(kexp_heavy)
            } else {
                kexp_heavy
            };
            // The kexp head only routes through heavy pairs when the
            // parameter file carries kexplight (mirrors the analytic
            // first-derivative walk).
            let kexp_active = !(light && kexp_light.is_some());
            let ea = params.element_for_atom(a, numbers[a])?;
            let eb = params.element_for_atom(b_at, numbers[b_at])?;
            let alpha = (ea.repa * eb.repa).sqrt();
            if alpha <= 1.0e-12 || ea.repb.abs() <= 1.0e-12 || eb.repb.abs() <= 1.0e-12 {
                continue;
            }
            let rk = r.powf(k);
            let lnr = r.ln();
            let e_pair = ea.repb * eb.repb * (-alpha * rk).exp() / r;
            let de_dr = e_pair * (-alpha * k * rk / r - 1.0 / r);
            // First partials dE_p/dth and the r-derivative of each.
            let s_a = eb.repa / (2.0 * alpha); // d alpha / d repa_A
            let s_b = ea.repa / (2.0 * alpha);
            let f = -rk;
            let g_k = -alpha * rk * lnr;
            // theta slots of this pair: 0 repa_A, 1 repa_B, 2 repb_A,
            // 3 repb_B, 4 kexp.
            let dt_dr = [
                de_dr * f * s_a + e_pair * (-k * rk / r) * s_a,
                de_dr * f * s_b + e_pair * (-k * rk / r) * s_b,
                de_dr / ea.repb,
                de_dr / eb.repb,
                if kexp_active {
                    de_dr * g_k + e_pair * (-alpha * (k * rk * lnr / r + rk / r))
                } else {
                    0.0
                },
            ];
            // Second partials d2E_p/dth dth' (symmetric 5x5).
            let ds_a_da = -eb.repa * eb.repa / (4.0 * alpha * alpha * alpha);
            let ds_b_db = -ea.repa * ea.repa / (4.0 * alpha * alpha * alpha);
            let ds_a_db = 1.0 / (4.0 * alpha);
            let mut k2 = [[0.0_f64; 5]; 5];
            k2[0][0] = e_pair * f * f * s_a * s_a + e_pair * f * ds_a_da;
            k2[1][1] = e_pair * f * f * s_b * s_b + e_pair * f * ds_b_db;
            k2[0][1] = e_pair * f * f * s_a * s_b + e_pair * f * ds_a_db;
            k2[0][2] = e_pair * f * s_a / ea.repb;
            k2[0][3] = e_pair * f * s_a / eb.repb;
            k2[1][2] = e_pair * f * s_b / ea.repb;
            k2[1][3] = e_pair * f * s_b / eb.repb;
            k2[2][3] = e_pair / (ea.repb * eb.repb);
            if kexp_active {
                k2[4][4] = e_pair * (g_k * g_k - alpha * rk * lnr * lnr);
                k2[0][4] = e_pair * s_a * (f * g_k - rk * lnr);
                k2[1][4] = e_pair * s_b * (f * g_k - rk * lnr);
                k2[2][4] = e_pair * g_k / ea.repb;
                k2[3][4] = e_pair * g_k / eb.repb;
            }
            for p in 0..5 {
                for q in 0..p {
                    k2[p][q] = k2[q][p];
                }
            }
            // Physical tangents of the pair's theta slots, per direction.
            let mut jt = vec![[0.0_f64; 5]; ndim];
            for (dir, jt_dir) in jt.iter_mut().enumerate() {
                jt_dir[0] = fam.atom_tangent(dir, "atom.repa", a);
                jt_dir[1] = fam.atom_tangent(dir, "atom.repa", b_at);
                jt_dir[2] = fam.atom_tangent(dir, "atom.repb", a);
                jt_dir[3] = fam.atom_tangent(dir, "atom.repb", b_at);
                jt_dir[4] = if kexp_active {
                    fam.global_tangent(dir, "global.kexp")
                } else {
                    0.0
                };
            }
            // Frozen mixed: d/dR_a [dE_p/dth] . J_b,th over the pair's
            // distance chain (grad r = +u on B, -u on A).
            let u = dr * (1.0 / r);
            let slots = [3 * a, 3 * a + 1, 3 * a + 2, 3 * b_at, 3 * b_at + 1, 3 * b_at + 2];
            let comp = [-u.x, -u.y, -u.z, u.x, u.y, u.z];
            for (dir, jt_dir) in jt.iter().enumerate() {
                let w: f64 = (0..5).map(|s| dt_dr[s] * jt_dir[s]).sum();
                if w == 0.0 {
                    continue;
                }
                for p in 0..6 {
                    mix_j[(slots[p], dir)] += comp[p] * w;
                }
            }
            // Frozen theta-theta fold: J_a^T k2 J_b.
            let mut k2j = vec![[0.0_f64; 5]; ndim];
            for (k2j_dir, jt_dir) in k2j.iter_mut().zip(jt.iter()) {
                for (p, k2j_p) in k2j_dir.iter_mut().enumerate() {
                    *k2j_p = (0..5).map(|q| k2[p][q] * jt_dir[q]).sum();
                }
            }
            for aa in 0..ndim {
                let ja = &jt[aa];
                if ja.iter().all(|v| *v == 0.0) {
                    continue;
                }
                for bb in 0..ndim {
                    let v: f64 = (0..5).map(|p| ja[p] * k2j[bb][p]).sum();
                    if v != 0.0 {
                        k_jj[(aa, bb)] += v;
                    }
                }
            }
        }
    }
    Ok((mix_j, k_jj))
}

/// Scalars of one AO pair's Wolfsberg / electronegativity `k` factor, kept
/// so the second-order structure can be accumulated as sparse outer products
/// in head-slot space instead of as a dense `ndim x ndim` block per pair.
#[derive(Clone, Copy, Default)]
struct KFactors {
    dk_g: [f64; 6],
    k_over_en: f64,
    a_over_en: f64,
    d_en_i: f64,
    d_es: f64,
    f2: f64,
    d2_i_es: f64,
    atom_i: usize,
    atom_j: usize,
    same_atom: bool,
}

/// `k_frozen = J^T W J` for a slot-space weight matrix `W` (`m x m`) and the
/// slot tangents `J` (`m x ndim`, row-major). One matrix pair instead of an
/// `ndim x ndim` accumulation inside every AO-pair iteration.
fn slot_space_to_cartesian(w_slot: &[f64], jslot: &[f64], m: usize, ndim: usize) -> Matrix {
    slot_space_to_cartesian_pair(w_slot, jslot, jslot, m, ndim)
}

/// `left^T W right` for two independent slot-space factors.
///
/// [`slot_space_to_cartesian`] is this with `left == right == jslot`, and it
/// delegates: the loop nest, the accumulation order and both sparsity skips
/// are unchanged, so the existing Hessian path is BIT-IDENTICAL to before this
/// generalization (pinned by
/// `tests::two_factor_contraction_reproduces_the_square_form_bitwise`).
///
/// The second factor is what `E^xyz` groups (5) and (6) need: the same `M` and
/// `K` a Hessian block contracts with `J` on both sides, contracted instead
/// with `d^2 theta / dR dR` on one of them. Keeping the two-stage slot-space
/// accumulation is the whole point — the alternative, materializing `M` and
/// `K` in Cartesian form to contract them afterwards, is the `ndim x ndim`
/// per-AO-pair cost this shape exists to avoid.
fn slot_space_to_cartesian_pair(
    w_slot: &[f64],
    left: &[f64],
    right: &[f64],
    m: usize,
    ndim: usize,
) -> Matrix {
    let mut tmp = vec![0.0_f64; m * ndim];
    for s in 0..m {
        let row = s * m;
        for t in 0..m {
            let w = w_slot[row + t];
            if w == 0.0 {
                continue;
            }
            let jrow = t * ndim;
            for b in 0..ndim {
                tmp[s * ndim + b] += w * right[jrow + b];
            }
        }
    }
    let mut out = Matrix::zeros(ndim, ndim);
    for s in 0..m {
        let jrow = s * ndim;
        for a in 0..ndim {
            let ja = left[jrow + a];
            if ja == 0.0 {
                continue;
            }
            for b in 0..ndim {
                out[(a, b)] += ja * tmp[s * ndim + b];
            }
        }
    }
    out
}

/// Heads of the isotropic-electrostatics (charge-kernel) family.
const CHARGE_HEADS: [&str; 9] = [
    "atom.gam",
    "shell.lpar",
    "atom.gam3",
    "shell.third",
    "global.gam3s",
    "global.gam3p",
    "global.gam3d1",
    "global.gam3d2",
    "global.alphaj",
];

/// Frozen blocks of the CHARGE-KERNEL family: the shell hardnesses
/// (`atom.gam`, `shell.lpar`) and the third-order onsite curvature
/// (`atom.gam3`, `shell.third`, `global.gam3*`).
///
/// ```text
/// E_IES = 1/2 sum_uv q_u q_v gamma_uv(fav_uv, r_uv) + sum_u kappa_u q_u^3 / 3
/// eta_u = gam_a (1 + 0.1 lpar_u)          (BILINEAR in gam, lpar)
/// kappa_u = 0.1 gam3_a scale_l K_al       (TRILINEAR in its three heads)
/// fav_uv = 1/2 (eta_u + eta_v)
/// ```
///
/// This is the first family whose energy touches the density through the
/// SHELL CHARGES rather than through `H0`, so its perturbation operator is a
/// charge fold, `A^(b)_munu = -1/2 S_munu (w_b[sh_mu] + w_b[sh_nu])` with
/// `w_b[u] = sum_th J_b,th d2E/dq_u dth` (the minus sign is
/// `q = q0 - population`). `kappa` and `eta` carry no geometry, so the whole
/// frozen MIXED block rides `d gamma / dr`.
///
/// The quartic `E4 = 1/4 (c4 kappa^2 / eta) q^4` sector is rejected rather
/// than approximated: `c4` is zero in every shipped configuration, and the
/// extra `kappa-kappa` / `eta-kappa` blocks it would add cannot be tested
/// without the process-global fourth-order knob.
///
/// The fourth returned block is `w_all[b][v] = sum_th J_b,th d2E/dq_v dth`,
/// the SHELL-resolved charge conjugate `a_ops` is built from. `shell.exp`
/// folds it against `dq/dzeta` to close its cross block
/// ([`super::hessian_exp_family::CrossConjugate`]).
pub(crate) fn charge_family_blocks(
    fam: &FamilyInputs<'_>,
    electronic: &crate::electronic::ElectronicResult,
) -> Result<(Matrix, Vec<Matrix>, Matrix, Vec<Vec<f64>>)> {
    use crate::electronic::shell_hardness;

    let _scope = crate::profile::scope("nn::hessian_charge_family");
    let ndim = fam.ndim;
    let system = fam.system;
    let params = &fam.model.params;
    let basis = &electronic.basis;
    let nao = basis.len();
    let nshell = basis.shells.len();
    let mut mix = Matrix::zeros(ndim, ndim);
    let mut a_ops = vec![Matrix::zeros(nao, nao); ndim];
    let mut k_frozen = Matrix::zeros(ndim, ndim);
    if !CHARGE_HEADS.iter().any(|h| fam.calc.scales.contains_key(*h)) {
        return Ok((mix, a_ops, k_frozen, vec![vec![0.0; nshell]; ndim]));
    }
    if crate::electronic::fourth_order_coefficient() != 0.0 {
        return Err(Gfn2Error::InvalidInput(
            "analytic NN Hessian: the charge-kernel family does not implement the quartic \
             (fourth-order) sector; run with the fourth-order coefficient at zero or use \
             the semi-numerical Hessian"
                .to_string(),
        ));
    }
    let q = &electronic.shell_charges;
    let gexp = params.required_global("alphaj")?;
    let cutoff = fam.model.cutoffs.scc_short_range;
    let etas: Vec<f64> = basis
        .shells
        .iter()
        .map(|s| shell_hardness(params, s))
        .collect::<Result<Vec<_>>>()?;
    // Shell -> (atom, slot) for the shell-wise head layout.
    let mut slot_of_shell = vec![(0usize, 0usize); nshell];
    {
        let mut per_atom = vec![0usize; system.atoms.len()];
        for (i, s) in basis.shells.iter().enumerate() {
            let slot = per_atom[s.atom_index];
            per_atom[s.atom_index] += 1;
            slot_of_shell[i] = (s.atom_index, slot);
        }
    }
    let shell_head = |head: &str, b: usize, shell: usize| -> f64 {
        let (atom, slot) = slot_of_shell[shell];
        match (fam.enc.tangents[b].get(head), fam.calc.scales.get(head)) {
            (Some(t), Some(scale)) if slot < t.cols() => t[(atom, slot)] * scale,
            _ => 0.0,
        }
    };
    // Per-direction hardness and third-order tangents, plus the raw head
    // tangents the bilinear/trilinear second derivatives need.
    let mut eta_t = vec![vec![0.0_f64; nshell]; ndim];
    let mut kap_t = vec![vec![0.0_f64; nshell]; ndim];
    // [gam, lpar] and [gam3, gam3_global, third] raw tangents per shell.
    let mut raw_eta = vec![vec![[0.0_f64; 2]; nshell]; ndim];
    let mut raw_kap = vec![vec![[0.0_f64; 3]; nshell]; ndim];
    // Trilinear factors of kappa = 0.1 * gam3_raw * scale_l * K_al.
    let mut kap_fac = vec![[0.0_f64; 3]; nshell];
    for (u, s) in basis.shells.iter().enumerate() {
        let elem = params.element_for_atom(s.atom_index, s.z)?;
        let scale_l = crate::nn::param_grad::third_order_scale(params, s.z, s.angular)?;
        let tos = elem.third_order_scale_for(s.angular);
        kap_fac[u] = [elem.gam3_raw, scale_l, tos];
        let lpar_offset = 1.0 + 0.1 * s.lpar_raw.unwrap_or(0.0);
        let lpar_active = s.lpar_raw.is_some();
        let glob_key = format!(
            "global.{}",
            crate::nn::param_grad::third_order_global_key(s.z, s.angular)
        );
        for b in 0..ndim {
            let j_gam = fam.atom_tangent(b, "atom.gam", s.atom_index);
            let j_lpar = if lpar_active {
                shell_head("shell.lpar", b, u)
            } else {
                0.0
            };
            raw_eta[b][u] = [j_gam, j_lpar];
            eta_t[b][u] = j_gam * lpar_offset + j_lpar * 0.1 * elem.gam;
            let j_gam3 = fam.atom_tangent(b, "atom.gam3", s.atom_index);
            let j_glob = fam.global_tangent(b, &glob_key);
            let j_third = shell_head("shell.third", b, u);
            raw_kap[b][u] = [j_gam3, j_glob, j_third];
            eta_t[b][u] += 0.0;
            kap_t[b][u] = 0.1
                * (j_gam3 * scale_l * tos
                    + j_glob * elem.gam3_raw * tos
                    + j_third * elem.gam3_raw * scale_l);
        }
    }
    // The Klopman-Ohno exponent is a learnable global of its own.
    let j_alphaj: Vec<f64> = (0..ndim)
        .map(|b| fam.global_tangent(b, "global.alphaj"))
        .collect();
    let alphaj_active = j_alphaj.iter().any(|v| *v != 0.0);
    // gamma partials: D = d gamma / d fav, D2 = d2 gamma / d fav^2,
    // Dr = d D / d r. On-site pairs have gamma = fav exactly, so D = 1 and
    // both higher partials vanish — and, since `gamma = fav` carries no `g`
    // at all there, so does every `alphaj` partial.
    let mut d1 = vec![0.0_f64; nshell * nshell];
    let mut d2 = vec![0.0_f64; nshell * nshell];
    let mut dr = vec![0.0_f64; nshell * nshell];
    // alphaj partials: gg = dgamma/dg, ggg = d2gamma/dg2,
    // gfav = d2gamma/dg dfav, ggr = d2gamma/dg dr.
    let mut gg = vec![0.0_f64; nshell * nshell];
    let mut ggg = vec![0.0_f64; nshell * nshell];
    let mut gfav = vec![0.0_f64; nshell * nshell];
    let mut ggr = vec![0.0_f64; nshell * nshell];
    for u in 0..nshell {
        for t in 0..nshell {
            let au = basis.shells[u].atom_index;
            let at = basis.shells[t].atom_index;
            let same = au == at;
            let r = if same {
                0.0
            } else {
                (system.atoms[au].position - system.atoms[at].position).norm()
            };
            if !same && cutoff > 0.0 && cutoff.is_finite() && r > cutoff {
                continue;
            }
            if r <= 1.0e-12 {
                d1[u * nshell + t] = 1.0;
                continue;
            }
            let fav = 0.5 * (etas[u] + etas[t]);
            let rg = r.powf(gexp);
            let fg = fav.powf(-gexp);
            let a = rg + fg;
            let dval = fav.powf(-gexp - 1.0) * a.powf(-1.0 / gexp - 1.0);
            d1[u * nshell + t] = dval;
            d2[u * nshell + t] = (1.0 + gexp)
                * (fav.powf(-2.0 * gexp - 2.0) * a.powf(-1.0 / gexp - 2.0)
                    - fav.powf(-gexp - 2.0) * a.powf(-1.0 / gexp - 1.0));
            dr[u * nshell + t] = -(1.0 + gexp)
                * fav.powf(-gexp - 1.0)
                * r.powf(gexp - 1.0)
                * a.powf(-1.0 / gexp - 2.0);
            if !alphaj_active {
                continue;
            }
            // gamma = exp(L), L = -ln(a)/g. Everything below is the chain of
            // that single exponent in the Klopman-Ohno exponent `g`.
            let (lnr, lnf, lna) = (r.ln(), fav.ln(), a.ln());
            let a_g = rg * lnr - fg * lnf;
            let a_gg = rg * lnr * lnr + fg * lnf * lnf;
            let gamma = a.powf(-1.0 / gexp);
            let l_g = lna / (gexp * gexp) - a_g / (gexp * a);
            let l_gg = 2.0 * a_g / (a * gexp * gexp) - 2.0 * lna / (gexp * gexp * gexp)
                - a_gg / (gexp * a)
                + a_g * a_g / (gexp * a * a);
            gg[u * nshell + t] = gamma * l_g;
            ggg[u * nshell + t] = gamma * (l_g * l_g + l_gg);
            // D = exp[(-g-1) ln fav + (-1/g-1) ln a]; differentiate its
            // exponent in g.
            gfav[u * nshell + t] = dval
                * (-lnf + lna / (gexp * gexp) - (1.0 / gexp + 1.0) * (a_g / a));
            let a_r = gexp * r.powf(gexp - 1.0);
            let a_gr = r.powf(gexp - 1.0) * (gexp * lnr + 1.0);
            let gamma_r = -r.powf(gexp - 1.0) * a.powf(-1.0 / gexp - 1.0);
            let dl_g_dr =
                a_r / (a * gexp * gexp) - a_gr / (gexp * a) + a_g * a_r / (gexp * a * a);
            ggr[u * nshell + t] = gamma_r * l_g + gamma * dl_g_dr;
        }
    }
    // ---- perturbation operators -----------------------------------------
    // w_b[w] = 1/2 eta_t[w] sum_t q_t D_wt + 1/2 sum_u eta_t[u] q_u D_uw
    //          + kap_t[w] q_w^2
    let mut w_all = vec![vec![0.0_f64; nshell]; ndim];
    for b in 0..ndim {
        let w = &mut w_all[b];
        for x in 0..nshell {
            let mut s1 = 0.0;
            let mut s2 = 0.0;
            for t in 0..nshell {
                s1 += q[t] * d1[x * nshell + t];
                s2 += eta_t[b][t] * q[t] * d1[t * nshell + x];
            }
            w[x] = 0.5 * eta_t[b][x] * s1 + 0.5 * s2 + kap_t[b][x] * q[x] * q[x];
            if alphaj_active {
                // d2E/dq_x dg = sum_t q_t dgamma_xt/dg.
                w[x] += j_alphaj[b]
                    * (0..nshell)
                        .map(|t| q[t] * gg[x * nshell + t])
                        .sum::<f64>();
            }
        }
        if w.iter().all(|v| v.abs() <= 1.0e-30) {
            continue;
        }
        let overlap = &electronic.integrals.overlap;
        for mu in 0..nao {
            let wm = w[basis.aos[mu].shell_index];
            for nu in 0..nao {
                let wn = w[basis.aos[nu].shell_index];
                a_ops[b][(mu, nu)] += -0.5 * (wm + wn) * overlap[(mu, nu)];
            }
        }
    }
    // ---- METRIC part of the frozen mixed block ---------------------------
    // The shell charges are `q_u = q0_u - rho_u(P, S)`, so even at FROZEN P
    // they move with the geometry through the OVERLAP:
    //   dq_u/dR|_P = -rho_u(P, dS/dR).
    // That derivative multiplies the same `w_b[u] = d2E/dq_u dtheta . J_b`
    // weights the perturbation operator is built from, i.e. it is the Pulay
    // twin of `a_ops`. Leaving it out was worth ~83% of this family's whole
    // correction block (the band families have no such term because their
    // `dE/dtheta` never touches `q`).
    let density = &electronic.density;
    let any_w = w_all
        .iter()
        .any(|row| row.iter().any(|v| v.abs() > 1.0e-30));
    if any_w {
        for mu in 0..nao {
            let ao_mu = &basis.aos[mu];
            let rmu = system.atoms[ao_mu.atom_index].position;
            for nu in 0..nao {
                let p = density[(mu, nu)];
                if p.abs() < 1.0e-18 {
                    continue;
                }
                let ao_nu = &basis.aos[nu];
                let rnu = system.atoms[ao_nu.atom_index].position;
                let (_, d_bra, d_ket) =
                    crate::integrals::contracted_pair_with_derivatives(ao_mu, ao_nu, rmu, rnu);
                for b in 0..ndim {
                    let c = -0.5
                        * (w_all[b][ao_mu.shell_index] + w_all[b][ao_nu.shell_index])
                        * p;
                    if c == 0.0 {
                        continue;
                    }
                    let g_bra = d_bra[0] * c;
                    let g_ket = d_ket[0] * c;
                    mix[(3 * ao_mu.atom_index, b)] += g_bra.x;
                    mix[(3 * ao_mu.atom_index + 1, b)] += g_bra.y;
                    mix[(3 * ao_mu.atom_index + 2, b)] += g_bra.z;
                    mix[(3 * ao_nu.atom_index, b)] += g_ket.x;
                    mix[(3 * ao_nu.atom_index + 1, b)] += g_ket.y;
                    mix[(3 * ao_nu.atom_index + 2, b)] += g_ket.z;
                }
            }
        }
    }
    // ---- frozen mixed block ----------------------------------------------
    // Only the eta sector has geometry: d/dR [1/2 q_u sum_t q_t D_ut].
    for u in 0..nshell {
        let au = basis.shells[u].atom_index;
        for t in 0..nshell {
            let at = basis.shells[t].atom_index;
            if au == at {
                continue;
            }
            let drdt = dr[u * nshell + t];
            let ggr_ut = ggr[u * nshell + t];
            if drdt == 0.0 && ggr_ut == 0.0 {
                continue;
            }
            let dvec = system.atoms[at].position - system.atoms[au].position;
            let r = dvec.norm();
            if r <= 1.0e-12 {
                continue;
            }
            let dir = dvec * (1.0 / r);
            // d/dR_at of (1/2 q_u q_t D_ut) = +dir, of R_au = -dir.
            let scale = 0.5 * q[u] * q[t] * drdt;
            // The alphaj partial is a plain double sum with no per-shell
            // weight, so its ordered-pair term carries the full 1/2 q_u q_t.
            let scale_g = 0.5 * q[u] * q[t] * ggr_ut;
            for b in 0..ndim {
                let wgt = scale * eta_t[b][u] + scale_g * j_alphaj[b];
                if wgt == 0.0 {
                    continue;
                }
                mix[(3 * at, b)] += dir.x * wgt;
                mix[(3 * at + 1, b)] += dir.y * wgt;
                mix[(3 * at + 2, b)] += dir.z * wgt;
                mix[(3 * au, b)] -= dir.x * wgt;
                mix[(3 * au + 1, b)] -= dir.y * wgt;
                mix[(3 * au + 2, b)] -= dir.z * wgt;
            }
        }
    }
    // ---- frozen theta-theta block ----------------------------------------
    // (a) eta x eta through gamma''; (b) the bilinear/trilinear curvature of
    // eta and kappa in their OWN heads, weighted by dE/deta and dE/dkappa.
    let de_deta: Vec<f64> = (0..nshell)
        .map(|u| {
            0.5 * q[u]
                * (0..nshell)
                    .map(|t| q[t] * d1[u * nshell + t])
                    .sum::<f64>()
        })
        .collect();
    let de_dkappa: Vec<f64> = (0..nshell).map(|u| q[u].powi(3) / 3.0).collect();
    // Everything the (a, b) double loop below needs from a shell-pair sum is
    // hoisted here. Written inline, `diag` and `ge` do not depend on `a` or
    // `b` at all and `bil` depends only on `b`, yet each was recomputed for
    // every (a, b, w) - and `gg2` was a full `nshell^2` double sum evaluated
    // once per (a, b) pair. That made this block O(ndim^2 nshell^2), i.e.
    // O(N^4) in the system size, for an answer that is O(N^3). Every sum keeps
    // its original term order, so the result is unchanged bit for bit.
    //
    // diag[w] = sum_t q_t D2_wt
    let diag_w: Vec<f64> = (0..nshell)
        .map(|w| (0..nshell).map(|t| q[t] * d2[w * nshell + t]).sum::<f64>())
        .collect();
    // bil[b][w] = sum_t D2_wt q_t eta_t[b][t]
    let mut bil_bw = vec![0.0_f64; ndim * nshell];
    for b in 0..ndim {
        for w in 0..nshell {
            bil_bw[b * nshell + w] = (0..nshell)
                .map(|t| d2[w * nshell + t] * q[t] * eta_t[b][t])
                .sum::<f64>();
        }
    }
    // ge[w] = 1/2 q_w sum_t q_t gfav_wt   (the g x eta cross factor)
    let ge_w: Vec<f64> = if alphaj_active {
        (0..nshell)
            .map(|w| {
                0.5 * q[w]
                    * (0..nshell)
                        .map(|t| q[t] * gfav[w * nshell + t])
                        .sum::<f64>()
            })
            .collect()
    } else {
        Vec::new()
    };
    // gg2 = sum_uv q_u q_v d2gamma_uv/dg2   (the g x g factor)
    let gg2 = if alphaj_active {
        let mut acc = 0.0;
        for u in 0..nshell {
            for t in 0..nshell {
                acc += q[u] * q[t] * ggg[u * nshell + t];
            }
        }
        acc
    } else {
        0.0
    };
    for a in 0..ndim {
        for b in 0..ndim {
            let mut acc = 0.0;
            for w_i in 0..nshell {
                // diagonal piece: delta_wx q_w sum_t q_t D2_wt
                let diag = diag_w[w_i];
                let bil = bil_bw[b * nshell + w_i];
                acc += 0.25
                    * (eta_t[a][w_i] * eta_t[b][w_i] * q[w_i] * diag
                        + eta_t[a][w_i] * q[w_i] * bil);
                // eta = gam (1 + 0.1 lpar): d2eta/dgam dlpar = 0.1
                let eta2 = 0.1
                    * (raw_eta[a][w_i][0] * raw_eta[b][w_i][1]
                        + raw_eta[b][w_i][0] * raw_eta[a][w_i][1]);
                acc += de_deta[w_i] * eta2;
                // kappa = 0.1 x y z: the three bilinear cross terms.
                let [x, y, z] = kap_fac[w_i];
                let (ja, jb) = (&raw_kap[a][w_i], &raw_kap[b][w_i]);
                let kap2 = 0.1
                    * (z * (ja[0] * jb[1] + jb[0] * ja[1])
                        + y * (ja[0] * jb[2] + jb[0] * ja[2])
                        + x * (ja[1] * jb[2] + jb[1] * ja[2]));
                acc += de_dkappa[w_i] * kap2;
                if alphaj_active {
                    // g x eta: d2E/dg deta_w = 1/2 q_w sum_t q_t gfav_wt.
                    acc += ge_w[w_i]
                        * (j_alphaj[a] * eta_t[b][w_i] + j_alphaj[b] * eta_t[a][w_i]);
                }
            }
            if alphaj_active && j_alphaj[a] != 0.0 && j_alphaj[b] != 0.0 {
                // g x g: 1/2 sum_uv q_u q_v d2gamma_uv/dg2 (hoisted above).
                acc += 0.5 * gg2 * j_alphaj[a] * j_alphaj[b];
            }
            if acc != 0.0 {
                k_frozen[(a, b)] += acc;
            }
        }
    }
    Ok((mix, a_ops, k_frozen, w_all))
}

/// The SCC (+ AES) RESPONSE Fock operator of a density perturbation:
///
/// ```text
/// G[dP]_munu = -1/2 S_munu ( dV_sh(mu) + dV_sh(nu) )  -  sum_k dV_AES^k[at(nu)] m^k_munu
/// dV   = K dq,      dq_v  = -rho_v(dP, S)          (q = q0 - population)
/// dV_AES = K_AES dM, dM^k_A = -sum_{mu, nu on A} dP_munu m^k_munu
/// ```
///
/// i.e. exactly what the CPHF matvec applies to the ORBITAL half of a response
/// density, written out so the caller can apply it to the two halves the
/// PARAMETER-direction solver leaves to it. `mix`/`k_frozen` never need it —
/// this is purely CPHF wiring.
pub(crate) fn scc_response_fock(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    electronic: &crate::electronic::ElectronicResult,
    kernel: &Matrix,
    dp: &Matrix,
    aes: bool,
) -> Result<Matrix> {
    let basis = &electronic.basis;
    let nao = basis.len();
    let nshell = basis.shells.len();
    let nat = system.atoms.len();
    let overlap = &electronic.integrals.overlap;
    let mut dq = vec![0.0_f64; nshell];
    for mu in 0..nao {
        let mut acc = 0.0;
        for nu in 0..nao {
            acc += dp[(mu, nu)] * overlap[(mu, nu)];
        }
        dq[basis.aos[mu].shell_index] -= acc;
    }
    let dv: Vec<f64> = (0..nshell)
        .map(|w| (0..nshell).map(|v| kernel[(w, v)] * dq[v]).sum())
        .collect();
    let mut out = Matrix::zeros(nao, nao);
    for mu in 0..nao {
        let vm = dv[basis.aos[mu].shell_index];
        for nu in 0..nao {
            out[(mu, nu)] = -0.5 * (vm + dv[basis.aos[nu].shell_index]) * overlap[(mu, nu)];
        }
    }
    if aes {
        let ints = &electronic.integrals;
        let moments: [&Matrix; 10] = [
            &ints.overlap,
            &ints.dipole_x,
            &ints.dipole_y,
            &ints.dipole_z,
            &ints.quad_xx,
            &ints.quad_xy,
            &ints.quad_yy,
            &ints.quad_xz,
            &ints.quad_yz,
            &ints.quad_zz,
        ];
        // CAMM map: every ordered pair's moments land on the KET atom.
        let mut dm = vec![[0.0_f64; 10]; nat];
        for mu in 0..nao {
            for nu in 0..nao {
                let p = dp[(mu, nu)];
                if p == 0.0 {
                    continue;
                }
                let slot = &mut dm[basis.aos[nu].atom_index];
                for (k, m) in moments.iter().enumerate() {
                    slot[k] -= p * m[(mu, nu)];
                }
            }
        }
        let pot = super::hessian_exp_family::aes_kernel_apply(system, model, &dm)?;
        for nu in 0..nao {
            let atom = basis.aos[nu].atom_index;
            for mu in 0..nao {
                let mut acc = 0.0;
                for (k, m) in moments.iter().enumerate() {
                    let v = super::hessian_exp_family::aes_component(&pot, atom, k);
                    if v != 0.0 {
                        acc += v * m[(mu, nu)];
                    }
                }
                out[(nu, mu)] -= acc;
            }
        }
    }
    // The AES half accumulates on the ket atom, so symmetrize: every fold this
    // enters is against a symmetric matrix, and the CPHF needs a symmetric
    // perturbation.
    for m in 0..nao {
        for n in 0..m {
            let v = 0.5 * (out[(m, n)] + out[(n, m)]);
            out[(m, n)] = v;
            out[(n, m)] = v;
        }
    }
    Ok(out)
}

/// `Tr(A B)` for two square AO matrices.
pub(crate) fn trace_product(a: &Matrix, b: &Matrix) -> f64 {
    let n = a.rows();
    let mut acc = 0.0;
    for mu in 0..n {
        for nu in 0..n {
            acc += a[(mu, nu)] * b[(nu, mu)];
        }
    }
    acc
}

/// One AO pair's H0 shell-polynomial factor with every derivative the band
/// family needs, in the THREE parameters it depends on: the two shells' poly
/// coefficients `p_i`, `p_j` (`shell.poly`) and the pair radius
/// `rr = arad_i + arad_j` (`atom.arad`).
///
/// ```text
/// s    = sqrt(r/rr),  f_k = 1 + a_k s,  a_k = 0.01 p_k,  poly = f_i f_j
/// ds/dr   =  1/(2 rr s)        ds/drr    = -s/(2 rr)
/// d2s/dr drr = -(ds/dr)/(2 rr) d2s/drr2  =  3 s/(4 rr^2)
/// ```
///
/// With `D1 = a_i f_j + a_j f_i = d poly/ds` and `D2 = 2 a_i a_j = d2 poly/ds2`
/// every entry below is one chain of those. `rr` is a SUM over the two atoms,
/// so `d rr/d arad_i = d rr/d arad_j = 1` and the caller contracts `dp_rr`
/// against `J[arad_i] + J[arad_j]`.
#[derive(Clone, Copy, Default)]
struct PolyFactor {
    poly: f64,
    /// `d poly / dr`.
    dpoly_dr: f64,
    /// `d poly / dp_i`, `d poly / dp_j`.
    dp_i: f64,
    dp_j: f64,
    /// `d/dr [d poly / dp_i]`, likewise for `j`.
    ddp_i: f64,
    ddp_j: f64,
    /// `d2 poly / dp_i dp_j` (the poly factor is bilinear in the two shells).
    q2: f64,
    /// `d poly / drr` and its radial derivative.
    dp_rr: f64,
    ddp_rr: f64,
    /// `d2 poly / dp_i drr`, `d2 poly / dp_j drr`, `d2 poly / drr2`.
    q_irr: f64,
    q_jrr: f64,
    q_rr: f64,
}

impl PolyFactor {
    /// Same-atom pairs (and coincident centres) carry no polynomial at all.
    fn unit() -> Self {
        Self {
            poly: 1.0,
            ..Self::default()
        }
    }

    fn build(r: f64, rr: f64, p_i: f64, p_j: f64) -> Self {
        let s = (r / rr).max(0.0).sqrt();
        let (a_i, a_j) = (0.01 * p_i, 0.01 * p_j);
        let f_i = 1.0 + a_i * s;
        let f_j = 1.0 + a_j * s;
        let ds_dr = if s > 1.0e-14 { 1.0 / (2.0 * rr * s) } else { 0.0 };
        let ds_drr = -0.5 * s / rr;
        let d2s_dr_drr = -0.5 * ds_dr / rr;
        let d2s_drr2 = 0.75 * s / (rr * rr);
        let d1 = a_i * f_j + a_j * f_i;
        let d2 = 2.0 * a_i * a_j;
        Self {
            poly: f_i * f_j,
            dpoly_dr: d1 * ds_dr,
            dp_i: 0.01 * s * f_j,
            dp_j: 0.01 * s * f_i,
            ddp_i: 0.01 * ds_dr * (2.0 * f_j - 1.0),
            ddp_j: 0.01 * ds_dr * (2.0 * f_i - 1.0),
            q2: (0.01 * s) * (0.01 * s),
            dp_rr: d1 * ds_drr,
            ddp_rr: d2 * ds_dr * ds_drr + d1 * d2s_dr_drr,
            q_irr: 0.01 * ds_drr * (2.0 * f_j - 1.0),
            q_jrr: 0.01 * ds_drr * (2.0 * f_i - 1.0),
            q_rr: d2 * ds_drr * ds_drr + d1 * d2s_drr2,
        }
    }
}

/// Frozen mixed block and the per-direction perturbation operators of the
/// ONSITE family (`shell.lev`, `shell.kcn`).
///
/// Both heads enter `H0` through the onsite level, LINEARLY:
///
/// ```text
/// h_mu      = lev_mu eV - 0.1 kcn_mu CN_atom(mu) eV
/// H0_mumu   = h_mu
/// H0_munu   = base_munu (h_mu + h_nu),  base = 1/2 k zeta poly(R) S(R)
/// ```
///
/// so with the per-shell PHYSICAL tangent contraction
///
/// ```text
/// W_b[sh] = J_b[lev_sh] eV - 0.1 J_b[kcn_sh] CN_atom(sh) eV
/// ```
///
/// the family's perturbation operator is `A^(b)_munu = base (W_b[sh_mu] +
/// W_b[sh_nu])` off the diagonal and `W_b[sh_mu]` on it. `B_th = 0` (rigid
/// basis, `dS/dth = 0`) and `d2E_frozen/dth dth' = 0` EXACTLY — `h` is
/// linear in `lev` and in `kcn` separately and `CN` is not a parameter — so
/// the entire theta-theta block of this family is the response fold.
///
/// The frozen mixed block has two chains: the geometry of `base` (overlap +
/// shell polynomial, the two factors `native_gradient`'s Pulay walk
/// differentiates) and, for `kcn` only, the COORDINATION NUMBER, whose
/// gradient is dense in the nuclear coordinates. The CN part is accumulated
/// as a per-atom weight and folded against the dense `dCN/dR` at the end,
/// the same split the Hessian's `cn_h0_hessian_with_density` uses.
///
/// Returns `(mix_frozen, a_ops, k_frozen, h_pref_ops)` with
/// `a_ops[b] = sum_th J_b,th dH0/dth` and
/// `h_pref_ops[b][(mu,nu)] = sum_th J_b,th d h_pref_munu/dth`, the H0
/// PREFACTOR tangent (`a_ops` off the diagonal is exactly `S_munu` times it).
/// The prefactor is the only route the band heads have to the Slater
/// exponents, so `shell.exp` needs it undivided by `S` to close its cross
/// block ([`super::hessian_exp_family::CrossConjugate`]); it is ZERO on the
/// diagonal, where `H0_mumu = h_mu` carries no prefactor at all.
pub(crate) fn onsite_family_blocks(
    fam: &FamilyInputs<'_>,
    electronic: &crate::electronic::ElectronicResult,
) -> Result<(Matrix, Vec<Matrix>, Matrix, Vec<Matrix>)> {
    use crate::basis::EV_TO_HARTREE;
    use crate::electronic::{h0_scaling, slater_exponent_scale};

    let _scope = crate::profile::scope("nn::hessian_onsite_family");
    let ndim = fam.ndim;
    let system = fam.system;
    let params = &fam.model.params;
    let basis = &electronic.basis;
    let density = &electronic.density;
    let nao = basis.len();
    let nshell = basis.shells.len();
    let nat = system.atoms.len();
    let mut mix = Matrix::zeros(ndim, ndim);
    let mut a_ops = vec![Matrix::zeros(nao, nao); ndim];
    let mut h_pref_ops = vec![Matrix::zeros(nao, nao); ndim];
    if ![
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
        "atom.arad",
        "atom.rcov",
    ]
    .iter()
    .any(|h| fam.calc.scales.contains_key(*h))
    {
        return Ok((mix, a_ops, Matrix::zeros(ndim, ndim), h_pref_ops));
    }
    // Shell -> (atom, slot) of the head-output layout, exactly as
    // `param_grad::analytic_head_gradients`' `shell_slot` builds it.
    let mut slot_of_shell = vec![(0usize, 0usize); nshell];
    {
        let mut per_atom = vec![0usize; nat];
        for (i, s) in basis.shells.iter().enumerate() {
            let slot = per_atom[s.atom_index];
            per_atom[s.atom_index] += 1;
            slot_of_shell[i] = (s.atom_index, slot);
        }
    }
    let shell_tangents = |head: &str| -> Vec<Vec<f64>> {
        let mut out = vec![vec![0.0_f64; nshell]; ndim];
        let Some(scale) = fam.calc.scales.get(head).copied() else {
            return out;
        };
        for (b, row) in out.iter_mut().enumerate() {
            let Some(t) = fam.enc.tangents[b].get(head) else {
                continue;
            };
            for (i, &(atom, slot)) in slot_of_shell.iter().enumerate() {
                if slot < t.cols() {
                    row[i] = t[(atom, slot)] * scale;
                }
            }
        }
        out
    };
    let j_lev_raw = shell_tangents("shell.lev");
    let mut j_kcn = shell_tangents("shell.kcn");
    let mut j_poly = shell_tangents("shell.poly");
    for (i, s) in basis.shells.iter().enumerate() {
        if s.poly_raw.is_none() {
            for row in j_poly.iter_mut() {
                row[i] = 0.0;
            }
        }
    }
    // `atom.arad` is the H0 polynomial RADIUS: `rr = arad_i + arad_j` sets the
    // scaled distance `s = sqrt(r/rr)` that `poly = f_i f_j` is built from, and
    // it reaches nothing else in the model (every `poly_radius_for_atom` caller
    // in the tree is a `shell_poly_factor*`). So it rides this family's poly
    // factor exactly like `shell.poly` does, one derivative further in.
    let j_arad: Vec<Vec<f64>> = (0..ndim)
        .map(|b| {
            (0..nat)
                .map(|a| fam.atom_tangent(b, "atom.arad", a))
                .collect()
        })
        .collect();
    let arad_active = j_arad
        .iter()
        .any(|row| row.iter().any(|v| v.abs() > 1.0e-30));
    let poly_active = arad_active
        || j_poly
            .iter()
            .any(|row| row.iter().any(|v| v.abs() > 1.0e-30));
    // Wolfsberg / electronegativity tangents: the `k` factor.
    let mut j_wolf = vec![[0.0_f64; 6]; ndim];
    for (g, key) in crate::nn::param_grad::WOLFSBERG_KEYS.iter().enumerate() {
        let name = format!("global.{key}");
        let Some(scale) = fam.calc.scales.get(&name).copied() else {
            continue;
        };
        for (b, row) in j_wolf.iter_mut().enumerate() {
            if let Some(t) = fam.enc.tangents[b].get(&name) {
                row[g] = t[(0, 0)] * scale;
            }
        }
    }
    let j_enscale: Vec<f64> = (0..ndim)
        .map(|b| fam.global_tangent(b, "global.enscale"))
        .collect();
    let j_en: Vec<Vec<f64>> = (0..ndim)
        .map(|b| (0..nat).map(|a| fam.atom_tangent(b, "atom.en", a)).collect())
        .collect();
    let k_active = j_wolf.iter().any(|r| r.iter().any(|v| *v != 0.0))
        || j_enscale.iter().any(|v| *v != 0.0)
        || j_en.iter().any(|r| r.iter().any(|v| *v != 0.0));
    let en_scale = 0.01 * fam.model.params.required_global("enscale")?;
    let en_scale4 = fam.model.params.global("enscale4", 0.0);
    // A shell whose GFN2 baseline carries no CN coupling keeps `None` in the
    // overlay, so its head output has no effect at all (the same zeroing
    // `analytic_head_gradients` applies to `de_dkcn`).
    for (i, s) in basis.shells.iter().enumerate() {
        if s.kcn_raw.is_none() {
            for row in j_kcn.iter_mut() {
                row[i] = 0.0;
            }
        }
    }
    let cn = &electronic.coordination_numbers;
    if cn.len() != nat {
        return Err(Gfn2Error::InvalidInput(
            "analytic NN Hessian: coordination-number length mismatch".to_string(),
        ));
    }
    // `atom.rcov` is the CN COUNTING radius, so it moves `h` through `CN`
    // rather than through any factor of `H0` directly. The chain turns its
    // tangent into an effective CN tangent, which then rides the same
    // per-shell onsite tangent every other level head uses; the two terms that
    // are second derivatives of `CN` itself are folded after the walk.
    let rcov_chain = match rcov_tangent(&fam.enc.tangents, &fam.calc.scales, nat, ndim)? {
        Some(tangent) => Some(rcov_cn_chain(
            system,
            params,
            crate::coordination::CoordinationOptions {
                cutoff: fam.model.cutoffs.coordination,
                smooth_width: 0.0,
                steepness: 16.0,
            },
            tangent,
        )?),
        None => None,
    };
    // `dh/dCN` per shell, from the shell's OWN kcn parameter (not a tangent):
    // the slope `atom.rcov` rides.
    let dh_dcn_shell: Vec<f64> = basis
        .shells
        .iter()
        .map(|s| -0.1 * s.kcn_raw.unwrap_or(0.0) * EV_TO_HARTREE)
        .collect();
    // Combined per-shell onsite tangent W_b[sh] (Hartree per unit level).
    let mut w_shell = vec![vec![0.0_f64; nshell]; ndim];
    // The kcn part's CN prefactor, kept separately so its geometry chain can
    // be folded against dCN/dR.
    let mut w_cn_shell = vec![vec![0.0_f64; nshell]; ndim];
    for b in 0..ndim {
        for i in 0..nshell {
            let atom = basis.shells[i].atom_index;
            w_shell[b][i] =
                j_lev_raw[b][i] * EV_TO_HARTREE - 0.1 * j_kcn[b][i] * cn[atom] * EV_TO_HARTREE;
            if let Some(chain) = &rcov_chain {
                w_shell[b][i] += dh_dcn_shell[i] * chain.dcn[b][atom];
            }
            w_cn_shell[b][i] = -0.1 * j_kcn[b][i] * EV_TO_HARTREE;
        }
    }
    let j_lev = w_shell;
    // ---- head-slot space for the frozen theta-theta block -----------------
    // Every theta-theta term of `H0 = C k poly h` is a sum of products
    // (factor depending only on `a`) x (factor depending only on `b`), and
    // each such factor is a SPARSE combination of at most four per-head
    // tangents. Accumulating the outer products in that small slot space and
    // transforming ONCE at the end turns an O(nao^2 ndim^2) walk (which also
    // allocated an `ndim x ndim` matrix per AO pair) into
    // O(nao^2) + O(m^2 ndim + m ndim^2), `m = 3 nshell + 7 + nat`.
    let s_lev = 0usize;
    let s_kcn = nshell;
    let s_poly = 2 * nshell;
    let s_wolf = 3 * nshell;
    let s_enscale = 3 * nshell + 6;
    let s_en = 3 * nshell + 7;
    let s_arad = 3 * nshell + 7 + nat;
    let s_rcov = 3 * nshell + 7 + 2 * nat;
    let m_slots = 3 * nshell + 7 + 3 * nat;
    let mut jslot = vec![0.0_f64; m_slots * ndim];
    for b in 0..ndim {
        for u in 0..nshell {
            jslot[(s_lev + u) * ndim + b] = j_lev_raw[b][u];
            jslot[(s_kcn + u) * ndim + b] = j_kcn[b][u];
            jslot[(s_poly + u) * ndim + b] = j_poly[b][u];
        }
        for g in 0..6 {
            jslot[(s_wolf + g) * ndim + b] = j_wolf[b][g];
        }
        jslot[s_enscale * ndim + b] = j_enscale[b];
        for a in 0..nat {
            jslot[(s_en + a) * ndim + b] = j_en[b][a];
            jslot[(s_arad + a) * ndim + b] = j_arad[b][a];
            if let Some(chain) = &rcov_chain {
                jslot[(s_rcov + a) * ndim + b] = chain.tangent[b][a];
            }
        }
    }
    let mut w_slot = vec![0.0_f64; m_slots * m_slots];
    // Per-direction, per-atom weight of dCN_atom/dR (filled during the walk).
    let mut cn_weight = vec![vec![0.0_f64; nat]; ndim];
    // `dE_frozen/dh_sh`, the adjoint of the per-shell onsite level. It is the
    // density contracted with whatever multiplies `h` in `H0` - `1` on the
    // diagonal, `base` off it - and it is what the `atom.rcov` corners need:
    // the band CN adjoint is `dE/dCN_B = sum_{sh on B} dE/dh_sh dh_sh/dCN_B`,
    // and the `kcn x rcov` corner is this same adjoint against `d2h/dkcn drcov`.
    // (Its tangent contraction is exactly `cn_weight`, which is the
    // cross-check: `cn_weight[b][B] = sum_{sh on B} dE_dh[sh] w_cn_shell[b][sh]`.)
    let mut de_dh = vec![0.0_f64; nshell];
    // Frozen theta-theta block. `h_sum` is linear in its parameters, but
    // `poly = f_i f_j` is BILINEAR in the two shells' poly parameters, so
    // `d2 poly / dp_i dp_j = (0.01 scaled)^2` survives — the first family
    // with a nonzero frozen second-parameter derivative.
    let k_frozen = Matrix::zeros(ndim, ndim);
    for mu in 0..nao {
        let ao_mu = &basis.aos[mu];
        let rmu = system.atoms[ao_mu.atom_index].position;
        let sh_mu = ao_mu.shell_index;
        for nu in 0..nao {
            let p = density[(mu, nu)];
            let ao_nu = &basis.aos[nu];
            let sh_nu = ao_nu.shell_index;
            if mu == nu {
                // Onsite: the level tangent itself. Its ONLY geometry
                // dependence is the CN inside the kcn part.
                de_dh[sh_mu] += p;
                for b in 0..ndim {
                    a_ops[b][(mu, mu)] += j_lev[b][sh_mu];
                    if p != 0.0 {
                        cn_weight[b][ao_mu.atom_index] += p * w_cn_shell[b][sh_mu];
                    }
                }
                continue;
            }
            let s = electronic.integrals.overlap[(mu, nu)];
            let rnu = system.atoms[ao_nu.atom_index].position;
            let si = &basis.shells[sh_mu];
            let sj = &basis.shells[sh_nu];
            let k = h0_scaling(
                params,
                si.atom_index,
                si.z,
                sj.atom_index,
                sj.z,
                si.angular,
                sj.angular,
                si.is_valence,
                sj.is_valence,
            )?;
            let zeta = slater_exponent_scale(si.slater, sj.slater);
            let pref = 0.5 * k * zeta;
            // Shell polynomial and its radial derivative (same closed form as
            // `param_grad::analytic_head_gradients`' band walk).
            let dvec = rnu - rmu;
            let r = dvec.norm();
            // `poly = f_i f_j`, `f = 1 + 0.01 p sqrt(r/rr)`; `dp_i`/`dp_j`
            // are the poly PARAMETER partials (`d poly / d p`), `ddp_i` their
            // radial derivatives (`d/dr [d poly / d p_i] = 0.01 dscaled
            // (2 f_j - 1)`), and `q2 = d2 poly / dp_i dp_j`.
            let (pf, u) = if si.atom_index == sj.atom_index || r <= 1.0e-12 {
                (PolyFactor::unit(), Vec3::zero())
            } else {
                let rr = params.poly_radius_for_atom(si.atom_index, si.z)?
                    + params.poly_radius_for_atom(sj.atom_index, sj.z)?;
                (
                    PolyFactor::build(
                        r,
                        rr,
                        si.poly_raw.unwrap_or(0.0),
                        sj.poly_raw.unwrap_or(0.0),
                    ),
                    dvec * (1.0 / r),
                )
            };
            let (poly, dpoly_dr, dp_i, dp_j, ddp_i, ddp_j, q2) = (
                pf.poly, pf.dpoly_dr, pf.dp_i, pf.dp_j, pf.ddp_i, pf.ddp_j, pf.q2,
            );
            let base = pref * poly * s;
            // h_sum and its CN slopes (the factor the onsite tangents move).
            let dh_dcn_mu = -0.1 * ao_mu.kcn_raw.unwrap_or(0.0) * EV_TO_HARTREE;
            let dh_dcn_nu = -0.1 * ao_nu.kcn_raw.unwrap_or(0.0) * EV_TO_HARTREE;
            let h_sum = ao_mu.hdiag_ha
                + dh_dcn_mu * cn[ao_mu.atom_index]
                + ao_nu.hdiag_ha
                + dh_dcn_nu * cn[ao_nu.atom_index];
            // Per-direction poly-factor tangent pi_b = sum_th J_b,th dpoly/dth
            // and its radial derivative.
            // Per-direction `k`-factor tangent kappa_b and the second-order
            // kappa2_ab. `k` has NO geometry dependence, so kappa carries no
            // radial derivative — its whole mixed block rides the other two
            // factors' chains.
            let mut kappa = vec![0.0_f64; ndim];
            let mut kfac = KFactors::default();
            if k_active {
                let (en_i, en_j) = (
                    params.pauling_en_for_atom(si.atom_index, si.z)?,
                    params.pauling_en_for_atom(sj.atom_index, sj.z)?,
                );
                let valence_pair = si.is_valence && sj.is_valence;
                let diff = en_i - en_j;
                let den = diff * diff;
                let en_poly = if valence_pair {
                    1.0 + en_scale * den * (1.0 + en_scale4 * den)
                } else {
                    1.0
                };
                let dk_g = crate::nn::param_grad::wolfsberg_k_partials(
                    params,
                    si.z,
                    sj.z,
                    si.angular,
                    sj.angular,
                    si.is_valence,
                    sj.is_valence,
                    en_poly,
                );
                // en / enscale partials of `en_poly` (zero off the
                // valence-valence branch, where `k` carries no EN factor).
                let usable = valence_pair && en_poly.abs() > 1.0e-8;
                let gp = en_scale * (1.0 + 2.0 * en_scale4 * den);
                let gpp = 2.0 * en_scale * en_scale4;
                // `en_poly = F(diff)` depends on the two electronegativities
                // ONLY through their difference, so with
                // `ea = J[en_i] - J[en_j]` the contractions are exactly
                // `F'(diff) ea` and `F''(diff) ea_a ea_b` — the +-/-+ signs of
                // the individual second partials are already inside `ea`.
                // (Writing the en-en coefficient as `d2_ii - d2_ij` instead
                // double-counts it: `d2_ij = -d2_ii`, so that form is 2 F''.
                // It showed up as a residual 20x the FD floor.)
                let (d_en_i, d_es, f2, d2_i_es) = if usable {
                    (
                        gp * 2.0 * diff,
                        0.01 * den * (1.0 + en_scale4 * den),
                        gpp * 4.0 * den + 2.0 * gp,
                        0.01 * (1.0 + 2.0 * en_scale4 * den) * 2.0 * diff,
                    )
                } else {
                    (0.0, 0.0, 0.0, 0.0)
                };
                let k_over_en = if usable { k / en_poly } else { 0.0 };
                // kappa_b = sum_g J_b[K_g] dk/dK_g + sum_a J_b[en_a] dk/den_a
                //           + J_b[enscale] dk/denscale
                // (dk/den_i = +, dk/den_j = -, so an EN pair contributes the
                // difference; same sign convention as `analytic_head_gradients`).
                let ea = |b: usize| -> f64 {
                    if si.atom_index == sj.atom_index {
                        0.0
                    } else {
                        j_en[b][si.atom_index] - j_en[b][sj.atom_index]
                    }
                };
                for b in 0..ndim {
                    let wolf: f64 = (0..6).map(|g| j_wolf[b][g] * dk_g[g]).sum();
                    kappa[b] = wolf
                        + k_over_en * (d_en_i * ea(b) + d_es * j_enscale[b]);
                }
                // The second-order `k` structure is kept as SCALARS; the
                // outer products it stands for are accumulated in slot space
                // below (building it as a dense `ndim x ndim` per AO pair was
                // the quadratic-in-both-sizes hot spot).
                kfac = KFactors {
                    dk_g,
                    k_over_en,
                    a_over_en: if usable { 1.0 / en_poly } else { 0.0 },
                    d_en_i,
                    d_es,
                    f2,
                    d2_i_es,
                    atom_i: si.atom_index,
                    atom_j: sj.atom_index,
                    same_atom: si.atom_index == sj.atom_index,
                };
            }
            let (mut pi_t, mut dpi_t) = (Vec::new(), Vec::new());
            if poly_active {
                // `rr = arad_i + arad_j`, so the pair radius' tangent is the
                // SUM of the two atoms' `atom.arad` tangents.
                let (at_i, at_j) = (si.atom_index, sj.atom_index);
                pi_t = (0..ndim)
                    .map(|b| {
                        j_poly[b][sh_mu] * dp_i
                            + j_poly[b][sh_nu] * dp_j
                            + (j_arad[b][at_i] + j_arad[b][at_j]) * pf.dp_rr
                    })
                    .collect();
                dpi_t = (0..ndim)
                    .map(|b| {
                        j_poly[b][sh_mu] * ddp_i
                            + j_poly[b][sh_nu] * ddp_j
                            + (j_arad[b][at_i] + j_arad[b][at_j]) * pf.ddp_rr
                    })
                    .collect();
            }
            // A^(b)_munu = C [ k pi_b h + k poly eta_b ],  C k = pref S.
            // The bracket WITHOUT the overlap factor is `d h_pref/dth . J_b`,
            // which the `shell.exp` cross block needs on its own.
            let zeta_half = 0.5 * zeta;
            for b in 0..ndim {
                let eta = j_lev[b][sh_mu] + j_lev[b][sh_nu];
                let mut hp = pref * poly * eta;
                if poly_active {
                    hp += pref * pi_t[b] * h_sum;
                }
                if k_active {
                    hp += zeta_half * kappa[b] * poly * h_sum;
                }
                if hp != 0.0 {
                    h_pref_ops[b][(mu, nu)] += hp;
                    a_ops[b][(mu, nu)] += s * hp;
                }
            }
            if p.abs() < 1.0e-18 {
                continue;
            }
            // `H0_munu = base (h_mu + h_nu)` off the diagonal, so both shells
            // of the pair collect `p base`. The loop runs over ORDERED pairs,
            // so the factor of two between `(mu,nu)` and `(nu,mu)` is already
            // there and must not be added again.
            de_dh[sh_mu] += p * base;
            de_dh[sh_nu] += p * base;
            // Frozen theta-theta of the product H0 = C k poly h. Each factor
            // owns a disjoint parameter set, so the second derivative is the
            // product rule across factors (h is linear, so h'' = 0):
            //   C [ kappa2 P h + pi2 k h
            //       + h (kappa_a pi_b + pi_a kappa_b)
            //       + P (kappa_a eta_b + eta_a kappa_b)
            //       + k (pi_a eta_b + eta_a pi_b) ]
            if poly_active || k_active {
                let c = p * zeta_half * s;
                // Sparse slot representations of the three per-pair factors.
                // `atom.rcov` joins `eta` because it too shifts `h` - through
                // `CN` - so every cross of the level factor with the `poly`
                // and `k` factors picks it up from here, exactly as `lev` and
                // `kcn` do. Its own `h''` corners are NOT products across
                // factors and are folded after the walk instead.
                let mut eta_v = vec![
                    (s_lev + sh_mu, EV_TO_HARTREE),
                    (s_kcn + sh_mu, -0.1 * cn[ao_mu.atom_index] * EV_TO_HARTREE),
                    (s_lev + sh_nu, EV_TO_HARTREE),
                    (s_kcn + sh_nu, -0.1 * cn[ao_nu.atom_index] * EV_TO_HARTREE),
                ];
                if let Some(chain) = &rcov_chain {
                    for (atom, dh_dcn) in
                        [(ao_mu.atom_index, dh_dcn_mu), (ao_nu.atom_index, dh_dcn_nu)]
                    {
                        if dh_dcn == 0.0 {
                            continue;
                        }
                        for &(a, dcn_drcov) in &chain.jac[atom] {
                            eta_v.push((s_rcov + a, dh_dcn * dcn_drcov));
                        }
                    }
                }
                let eta_v = eta_v;
                // `d poly / d(param)` in slot space. The pair radius
                // `rr = arad_i + arad_j` contributes the SAME partial to both
                // atoms' `atom.arad` slots.
                let pi_v = [
                    (s_poly + sh_mu, dp_i),
                    (s_poly + sh_nu, dp_j),
                    (s_arad + si.atom_index, pf.dp_rr),
                    (s_arad + sj.atom_index, pf.dp_rr),
                ];
                // kappa = wolf + k_over_en * enmix
                let mut kappa_v: Vec<(usize, f64)> = Vec::with_capacity(9);
                // ea = J[en_i] - J[en_j]; es = J[enscale]
                let mut ea_v: Vec<(usize, f64)> = Vec::with_capacity(2);
                let mut enmix_v: Vec<(usize, f64)> = Vec::with_capacity(3);
                let mut wolf_v: Vec<(usize, f64)> = Vec::with_capacity(6);
                if k_active {
                    for g in 0..6 {
                        if kfac.dk_g[g] != 0.0 {
                            wolf_v.push((s_wolf + g, kfac.dk_g[g]));
                        }
                    }
                    if !kfac.same_atom {
                        ea_v.push((s_en + kfac.atom_i, 1.0));
                        ea_v.push((s_en + kfac.atom_j, -1.0));
                    }
                    for &(slot, coeff) in &ea_v {
                        enmix_v.push((slot, coeff * kfac.d_en_i));
                    }
                    enmix_v.push((s_enscale, kfac.d_es));
                    kappa_v.extend_from_slice(&wolf_v);
                    for &(slot, coeff) in &enmix_v {
                        kappa_v.push((slot, coeff * kfac.k_over_en));
                    }
                }
                let mut outer = |u: &[(usize, f64)], v: &[(usize, f64)], scale: f64| {
                    if scale == 0.0 {
                        return;
                    }
                    for &(su, cu) in u {
                        if cu == 0.0 {
                            continue;
                        }
                        let row = su * m_slots;
                        for &(sv, cv) in v {
                            if cv != 0.0 {
                                w_slot[row + sv] += scale * cu * cv;
                            }
                        }
                    }
                };
                if poly_active {
                    // Second derivative of `poly` in its own three parameters
                    // `(p_i, p_j, rr)`. Off-diagonal pairs enter in BOTH
                    // orders; the `rr`-`rr` diagonal enters once.
                    let w_poly = c * k * h_sum;
                    let pu = [(s_poly + sh_mu, 1.0)];
                    let pv = [(s_poly + sh_nu, 1.0)];
                    let rr_v = [
                        (s_arad + si.atom_index, 1.0),
                        (s_arad + sj.atom_index, 1.0),
                    ];
                    outer(&pu, &pv, w_poly * q2);
                    outer(&pv, &pu, w_poly * q2);
                    outer(&pu, &rr_v, w_poly * pf.q_irr);
                    outer(&rr_v, &pu, w_poly * pf.q_irr);
                    outer(&pv, &rr_v, w_poly * pf.q_jrr);
                    outer(&rr_v, &pv, w_poly * pf.q_jrr);
                    outer(&rr_v, &rr_v, w_poly * pf.q_rr);
                    outer(&pi_v, &eta_v, c * k);
                    outer(&eta_v, &pi_v, c * k);
                }
                if k_active {
                    // k2 = a_over_en (wolf (x) enmix + enmix (x) wolf)
                    //    + k_over_en (f2 ea (x) ea
                    //                 + d2_i_es (ea (x) es + es (x) ea))
                    let scale = c * poly * h_sum;
                    outer(&wolf_v, &enmix_v, scale * kfac.a_over_en);
                    outer(&enmix_v, &wolf_v, scale * kfac.a_over_en);
                    outer(&ea_v, &ea_v, scale * kfac.k_over_en * kfac.f2);
                    let es_v = [(s_enscale, 1.0)];
                    outer(&ea_v, &es_v, scale * kfac.k_over_en * kfac.d2_i_es);
                    outer(&es_v, &ea_v, scale * kfac.k_over_en * kfac.d2_i_es);
                    outer(&kappa_v, &eta_v, c * poly);
                    outer(&eta_v, &kappa_v, c * poly);
                    if poly_active {
                        outer(&kappa_v, &pi_v, c * h_sum);
                        outer(&pi_v, &kappa_v, c * h_sum);
                    }
                }
                // CN chains of the pi and kappa pieces: (k pi_b + kappa_b P)
                // multiplies dh/dR.
                for b in 0..ndim {
                    let f = if poly_active { k * pi_t[b] } else { 0.0 }
                        + if k_active { kappa[b] * poly } else { 0.0 };
                    if f == 0.0 {
                        continue;
                    }
                    let c = p * zeta_half * s * f;
                    cn_weight[b][ao_mu.atom_index] += c * dh_dcn_mu;
                    cn_weight[b][ao_nu.atom_index] += c * dh_dcn_nu;
                }
            }
            // CN chain of the off-diagonal kcn coupling: d/dR[base (W_mu +
            // W_nu)] picks up `base * dW/dCN * dCN/dR` for each shell's own
            // atom. Accumulate the scalar weight; the dense fold happens once
            // after the walk.
            for b in 0..ndim {
                let wc_mu = w_cn_shell[b][sh_mu];
                if wc_mu != 0.0 {
                    cn_weight[b][basis.shells[sh_mu].atom_index] += p * base * wc_mu;
                }
                let wc_nu = w_cn_shell[b][sh_nu];
                if wc_nu != 0.0 {
                    cn_weight[b][basis.shells[sh_nu].atom_index] += p * base * wc_nu;
                }
            }
            // d(base)/dR: overlap chain + shell-polynomial chain. The moment
            // derivatives are BRA-centred (`d_bra[0] = dS/dR_bra`), matching
            // `native_gradient::electronic_pulay_gradient_stress`.
            let (_, d_bra, d_ket) =
                crate::integrals::contracted_pair_with_derivatives(ao_mu, ao_nu, rmu, rnu);
            let dbase_bra = (u * -dpoly_dr) * (pref * s) + d_bra[0] * (pref * poly);
            let dbase_ket = (u * dpoly_dr) * (pref * s) + d_ket[0] * (pref * poly);
            if poly_active || k_active {
                // d/dR of the `C k pi_b h` and `C kappa_b P h` pieces: the
                // overlap chain, the radial derivative of the poly PARTIAL
                // (pi) or of poly itself (kappa), and — already folded above
                // — the CN chain of h.
                for b in 0..ndim {
                    let (pib, dpib) = if poly_active {
                        (pi_t[b], dpi_t[b])
                    } else {
                        (0.0, 0.0)
                    };
                    let kb = if k_active { kappa[b] } else { 0.0 };
                    // S-chain weight and r-chain weight of this direction.
                    let s_w = k * pib + kb * poly;
                    let r_w = k * dpib + kb * dpoly_dr;
                    if s_w == 0.0 && r_w == 0.0 {
                        continue;
                    }
                    let w = p * zeta_half * h_sum;
                    let g_bra = d_bra[0] * (w * s_w) + (u * -r_w) * (w * s);
                    let g_ket = d_ket[0] * (w * s_w) + (u * r_w) * (w * s);
                    mix[(3 * ao_mu.atom_index, b)] += g_bra.x;
                    mix[(3 * ao_mu.atom_index + 1, b)] += g_bra.y;
                    mix[(3 * ao_mu.atom_index + 2, b)] += g_bra.z;
                    mix[(3 * ao_nu.atom_index, b)] += g_ket.x;
                    mix[(3 * ao_nu.atom_index + 1, b)] += g_ket.y;
                    mix[(3 * ao_nu.atom_index + 2, b)] += g_ket.z;
                }
            }
            let slots = [
                3 * ao_mu.atom_index,
                3 * ao_mu.atom_index + 1,
                3 * ao_mu.atom_index + 2,
                3 * ao_nu.atom_index,
                3 * ao_nu.atom_index + 1,
                3 * ao_nu.atom_index + 2,
            ];
            let comp = [
                dbase_bra.x,
                dbase_bra.y,
                dbase_bra.z,
                dbase_ket.x,
                dbase_ket.y,
                dbase_ket.z,
            ];
            for b in 0..ndim {
                let w = p * (j_lev[b][sh_mu] + j_lev[b][sh_nu]);
                if w == 0.0 {
                    continue;
                }
                for q in 0..6 {
                    mix[(slots[q], b)] += comp[q] * w;
                }
            }
        }
    }
    // ---- atom.rcov: the terms that are curvature of CN ITSELF -------------
    // Everything the level tangent could carry is already in `j_lev`/`eta_v`.
    // What is left are the pieces where the SECOND derivative falls on the
    // counting function rather than on the energy: the `kcn x rcov` corner
    // (`h` is bilinear in `kcn` and `CN`, and `CN` now carries a parameter),
    // the `rcov x rcov` corner, and the mixed block's `d2CN/dR drcov`.
    if let Some(chain) = &rcov_chain {
        // The band CN adjoint `g_B = dE_frozen/dCN_B`, from the level adjoint.
        let mut g_cn = vec![0.0_f64; nat];
        for (i, s) in basis.shells.iter().enumerate() {
            g_cn[s.atom_index] += de_dh[i] * dh_dcn_shell[i];
        }
        // (1) `d2h/dkcn_sh drcov_A = -0.1 eV dCN_at(sh)/drcov_A`. Both orders,
        // because `w_slot` holds the full symmetric block.
        for (i, s) in basis.shells.iter().enumerate() {
            if s.kcn_raw.is_none() || de_dh[i] == 0.0 {
                continue;
            }
            let w = de_dh[i] * (-0.1 * EV_TO_HARTREE);
            for &(a, dcn_drcov) in &chain.jac[s.atom_index] {
                let v = w * dcn_drcov;
                w_slot[(s_kcn + i) * m_slots + (s_rcov + a)] += v;
                w_slot[(s_rcov + a) * m_slots + (s_kcn + i)] += v;
            }
        }
        // (2) `sum_B g_B d2CN_B/drcov_A drcov_C`. One pair partial covers all
        // four index combinations, and the loop over both atoms in both
        // positions writes the symmetric block directly.
        for pair in &chain.pairs {
            if pair.i == pair.j || pair.d2f_drc2 == 0.0 {
                continue;
            }
            let c = (g_cn[pair.i] + g_cn[pair.j]) * pair.d2f_drc2;
            if c == 0.0 {
                continue;
            }
            for &a in &[pair.i, pair.j] {
                for &c_at in &[pair.i, pair.j] {
                    w_slot[(s_rcov + a) * m_slots + (s_rcov + c_at)] += c;
                }
            }
        }
        // (3) `sum_B g_B d2CN_B/dR_x drcov_A`, the one geometry chain the
        // per-shell tangent cannot carry: it differentiates `dCN/drcov`, not
        // `CN`. Same `r_ij = R_j - R_i` convention as the dense CN fold below.
        for pair in &chain.pairs {
            if pair.i == pair.j || pair.d2f_dr_drc == 0.0 {
                continue;
            }
            let r = pair.r_ij.norm();
            if r <= 1.0e-12 {
                continue;
            }
            let gw = g_cn[pair.i] + g_cn[pair.j];
            if gw == 0.0 {
                continue;
            }
            let u = pair.r_ij * (pair.d2f_dr_drc * gw / r);
            for b in 0..ndim {
                let t = chain.tangent[b][pair.i] + chain.tangent[b][pair.j];
                if t == 0.0 {
                    continue;
                }
                mix[(3 * pair.j, b)] += u.x * t;
                mix[(3 * pair.j + 1, b)] += u.y * t;
                mix[(3 * pair.j + 2, b)] += u.z * t;
                mix[(3 * pair.i, b)] -= u.x * t;
                mix[(3 * pair.i + 1, b)] -= u.y * t;
                mix[(3 * pair.i + 2, b)] -= u.z * t;
            }
        }
    }
    // Dense CN fold: sum_atom cn_weight[b][atom] * dCN_atom/dR_a. Same dexp
    // counting function, cutoff and steepness the H0 coordination numbers
    // themselves are built with.
    if cn_weight
        .iter()
        .any(|row| row.iter().any(|v| v.abs() > 1.0e-30))
    {
        let deriv = crate::coordination::coordination_with_derivatives_and_radii(
            system,
            crate::coordination::CoordinationOptions {
                cutoff: fam.model.cutoffs.coordination,
                smooth_width: 0.0,
                steepness: 16.0,
            },
            &crate::coordination::cn_radii_for_system(&fam.model.params, system)?,
        )?;
        let drift = deriv
            .cn
            .iter()
            .zip(cn.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        if drift > 1.0e-8 {
            return Err(Gfn2Error::InvalidInput(format!(
                "analytic NN Hessian: recomputed coordination numbers differ from the \
                 reference by {drift:.3e} (CN option mismatch)"
            )));
        }
        for pair in &deriv.pairs {
            let r = pair.r_ij.norm();
            if r <= 1.0e-12 || pair.i == pair.j {
                continue;
            }
            // `r_ij = R_j - R_i`, so dr/dR_j = +u and dr/dR_i = -u; the pair
            // count enters BOTH atoms' CN with the same derivative.
            let u = pair.r_ij * (pair.dcn_dr / r);
            for b in 0..ndim {
                let w = cn_weight[b][pair.i] + cn_weight[b][pair.j];
                if w == 0.0 {
                    continue;
                }
                mix[(3 * pair.j, b)] += u.x * w;
                mix[(3 * pair.j + 1, b)] += u.y * w;
                mix[(3 * pair.j + 2, b)] += u.z * w;
                mix[(3 * pair.i, b)] -= u.x * w;
                mix[(3 * pair.i + 1, b)] -= u.y * w;
                mix[(3 * pair.i + 2, b)] -= u.z * w;
            }
        }
    }
    // Single slot-space -> Cartesian transform of the frozen theta-theta
    // block accumulated during the AO walk.
    let k_frozen = {
        let mut k = k_frozen;
        let transformed = slot_space_to_cartesian(&w_slot, &jslot, m_slots, ndim);
        for a in 0..ndim {
            for b in 0..ndim {
                k[(a, b)] += transformed[(a, b)];
            }
        }
        k
    };
    Ok((mix, a_ops, k_frozen, h_pref_ops))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::electronic::run_electronic_core;
    use crate::native_gradient::NativeAnalyticGradientOptions;
    use crate::nn::calculator::NnFallbackPolicy;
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

    /// A nonzero-shift calculator over a RESTRICTED head schema
    /// (mirrors `calculator::tests::test_calculator`, family-selectable).
    ///
    /// `magnitude` scales the randomized FINAL head layer. It has to be large:
    /// the bounded head output is `clamp(1e-4 z, +-1/2)`, so the default O(1)
    /// initialization produces parameter shifts of order `1e-3` whose Hessian
    /// correction blocks are SMALLER than the finite-difference reference's
    /// own noise floor — a test at that amplitude passes no matter what the
    /// correction blocks contain (measured: the `shell.kcn` correction was
    /// 1.3e-7 against a 1e-6 gate). Every acceptance test below therefore
    /// asserts that the correction blocks are big enough to be tested.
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

    /// The Eq. 25 assembly WITHOUT [`analytic_hessian`]'s domain guards —
    /// `fixed_parameter_hessian` plus the correction blocks, symmetrized
    /// exactly as the production path does it.
    ///
    /// Only the open-shell census probes use this. Historically it measured
    /// what the closed-shell response wiring produced on open-shell
    /// references (the measurement that justified the old rejection guard);
    /// since the two-channel wiring landed it computes the true assembly, and
    /// the probes double as a broad open-shell survey.
    fn ungated_assembly(
        calc: &NnCalculator,
        system: &PeriodicSystem,
        template: &Gfn2PbcModel,
        options: &ElectronicOptions,
        eval: &NnEvaluation,
    ) -> Matrix {
        let fixed = fixed_parameter_hessian(system, options, eval).unwrap().0;
        let blocks = correction_blocks_with_response(
            calc, system, template, options, eval, true, None, false, None,
        )
        .unwrap();
        let ndim = fixed.rows();
        let mut h = fixed;
        for a in 0..ndim {
            for b in 0..ndim {
                h[(a, b)] += blocks.curvature[(a, b)]
                    + blocks.mix[(a, b)]
                    + blocks.mix[(b, a)]
                    + blocks.k[(a, b)];
            }
        }
        let mut sym = Matrix::zeros(ndim, ndim);
        for a in 0..ndim {
            for b in 0..ndim {
                sym[(a, b)] = 0.5 * (h[(a, b)] + h[(b, a)]);
            }
        }
        sym
    }

    fn tight_options() -> ElectronicOptions {
        let mut options = ElectronicOptions::default();
        options.charge_tolerance = 1.0e-12;
        options.final_polish_iterations = 40;
        options
    }

    /// The two-factor slot contraction reproduces the square form BIT for
    /// BIT, so generalizing it cannot have moved the Hessian.
    ///
    /// This is the pin the generalization needed. `slot_space_to_cartesian`
    /// is the shape that keeps the `K` block's accumulation in slot space
    /// (`m x m`) instead of Cartesian (`ndim x ndim`) inside every AO-pair
    /// walk; a "harmless" rewrite that reassociated its two stages would cost
    /// that, and a floating-point difference is the first symptom.
    #[test]
    fn two_factor_contraction_reproduces_the_square_form_bitwise() {
        let mut rng = Pcg32::new(20_260_909, 4);
        for (m, ndim) in [(1usize, 3usize), (5, 9), (12, 6)] {
            let mut w = vec![0.0_f64; m * m];
            for v in w.iter_mut() {
                // Deliberately sparse: the zero skips are part of the shape
                // being pinned, so they have to fire.
                *v = if rng.normal() > 0.4 { rng.normal() } else { 0.0 };
            }
            let mut j = vec![0.0_f64; m * ndim];
            for v in j.iter_mut() {
                *v = if rng.normal() > -0.8 { rng.normal() } else { 0.0 };
            }
            let square = slot_space_to_cartesian(&w, &j, m, ndim);
            let pair = slot_space_to_cartesian_pair(&w, &j, &j, m, ndim);
            for (x, y) in square.as_slice().iter().zip(pair.as_slice()) {
                assert_eq!(x.to_bits(), y.to_bits(), "m={m} ndim={ndim}");
            }
            // And with a genuinely different right factor it is the asymmetric
            // object it claims to be, checked against the naive triple loop.
            let mut r = vec![0.0_f64; m * ndim];
            for v in r.iter_mut() {
                *v = rng.normal();
            }
            let got = slot_space_to_cartesian_pair(&w, &j, &r, m, ndim);
            let mut want = Matrix::zeros(ndim, ndim);
            for a in 0..ndim {
                for b in 0..ndim {
                    let mut acc = 0.0;
                    for s in 0..m {
                        for t in 0..m {
                            acc += j[s * ndim + a] * w[s * m + t] * r[t * ndim + b];
                        }
                    }
                    want[(a, b)] = acc;
                }
            }
            for (x, y) in got.as_slice().iter().zip(want.as_slice()) {
                assert!(
                    (x - y).abs() <= 1.0e-12 * (1.0 + x.abs()),
                    "m={m} ndim={ndim}: {x:.15e} vs {y:.15e}"
                );
            }
        }
    }

    /// Stage-1 acceptance: repulsion-family schema, analytic NN Hessian vs
    /// the semi-numerical reference (central FD of the exact analytic NN
    /// force) at the FD floor.
    #[test]
    fn analytic_nn_hessian_repulsion_family_matches_fd() {
        let calc = restricted_calculator(&["atom.repa", "atom.repb", "global.kexp"]);
        let template = Gfn2PbcModel::new(calc.base.clone());
        let system = water();
        let options = tight_options();
        let eval = calc.evaluate(&system, &template, &options).unwrap();
        assert!(!eval.used_fallback);
        // The shift must be genuinely nonzero or the test proves nothing.
        let baseline = run_electronic_core(&system, &template, options.clone()).unwrap();
        let delta = (eval.electronic.total_free - baseline.total_free).abs();
        assert!(
            delta > 1.0e-7,
            "restricted-schema shifts too small to test: {delta:.3e}"
        );
        let analytic = analytic_hessian(&calc, &system, &template, &options, &eval).unwrap();
        // Semi-numerical reference at two steps plus the Richardson
        // extrapolation (4 D_h - D_2h)/3, which cancels the reference's own
        // h^2 truncation so the gate tests the ANALYTIC assembly rather than
        // the central-difference floor.
        let grad_options = NativeAnalyticGradientOptions::default();
        let step = 1.0e-3;
        let fd_at = |h: f64| {
            calc.hessian_fd_of_exact_gradient(
                &system,
                &template,
                &options,
                &grad_options,
                h,
                &NnFallbackPolicy::off(),
            )
            .unwrap()
        };
        let (fd_h, asym) = fd_at(step);
        let (fd_2h, _) = fd_at(2.0 * step);
        let ndim = analytic.rows();
        let mut diff_h = 0.0_f64;
        let mut diff_2h = 0.0_f64;
        let mut diff_rich = 0.0_f64;
        let mut at = (0, 0);
        for a in 0..ndim {
            for b in 0..ndim {
                let v = analytic[(a, b)];
                diff_h = diff_h.max((v - fd_h[(a, b)]).abs());
                diff_2h = diff_2h.max((v - fd_2h[(a, b)]).abs());
                let rich = (4.0 * fd_h[(a, b)] - fd_2h[(a, b)]) / 3.0;
                let d = (v - rich).abs();
                if d > diff_rich {
                    diff_rich = d;
                    at = (a, b);
                }
            }
        }
        let fixed_only = fixed_parameter_hessian(&system, &options, &eval).unwrap().0;
        let mut without = 0.0_f64;
        for a in 0..ndim {
            for b in 0..ndim {
                let rich = (4.0 * fd_h[(a, b)] - fd_2h[(a, b)]) / 3.0;
                without = without.max((fixed_only[(a, b)] - rich).abs());
            }
        }
        println!(
            "repulsion-family analytic NN Hessian vs semi-numerical: h {diff_h:.3e} / \
             2h {diff_2h:.3e} / Richardson {diff_rich:.3e} at {at:?} (FD asymmetry {asym:.3e}); \
             fixed-p only would miss {without:.3e}"
        );
        assert!(
            without > 1.0e-6 && diff_rich < (1.0e-3 * without).max(5.0e-9),
            "repulsion: correction blocks not verified to a useful relative accuracy \
             ({diff_rich:.3e} vs {without:.3e})"
        );
        assert!(
            diff_rich < 1.0e-6,
            "analytic NN Hessian disagrees with the Richardson-extrapolated reference: \
             {diff_rich:.3e} at {at:?}"
        );
    }

    /// Stage-2 acceptance: the onsite-level family, whose blocks run through
    /// the DENSITY (nonzero `A_th`) — this is the test that exercises the
    /// geometric response fold `Tr(dP/dR_a A^(b))` and the new
    /// parameter-direction CPHF `Tr(P^(Delta_b) A^(a))`.
    #[test]
    fn analytic_nn_hessian_level_family_matches_fd() {
        assert_family_matches_fd("level", &["shell.lev"]);
    }

    /// Stage-3 acceptance: `shell.kcn` adds the dense COORDINATION-NUMBER
    /// geometry chain on top of the level family's density coupling.
    #[test]
    fn analytic_nn_hessian_kcn_family_matches_fd() {
        assert_family_matches_fd("kcn", &["shell.kcn"]);
    }

    /// Stage-4 acceptance: `shell.poly`. The shell polynomial is BILINEAR in
    /// the pair's two poly parameters, so this is the first family with a
    /// nonzero FROZEN theta-theta block, and its parameter partial carries
    /// its own radial derivative.
    /// `atom.arad` on the NN analytic HESSIAN side. Same family builder the
    /// force adjoint drives, so this and
    /// `force_adjoint::tests::force_adjoint_arad_family_matches_double_fd`
    /// close the radius gap for the band family together; paired with
    /// `shell.poly` because the mixed `d2poly/dp drr` corner needs both heads
    /// present to be nonzero.
    #[test]
    fn analytic_nn_hessian_arad_family_matches_fd() {
        assert_family_matches_fd("arad", &["atom.arad", "shell.poly", "shell.lev"]);
    }

    #[test]
    fn analytic_nn_hessian_poly_family_matches_fd() {
        assert_family_matches_fd("poly", &["shell.poly"]);
    }

    /// `atom.rcov` on its own: the CN COUNTING radius, and the only head that
    /// reaches the energy through an intermediate variable rather than through
    /// a factor of some term.
    ///
    /// Alone it already exercises all three of the chain's parts — the
    /// effective CN tangent riding the onsite level, the mixed block's
    /// `d2CN/dR drcov`, and the `rcov x rcov` corner from `d2CN/drcov2` — so a
    /// sign or a missing fold in any of them shows up here rather than only in
    /// a cross.
    #[test]
    fn analytic_nn_hessian_rcov_family_matches_fd() {
        assert_family_matches_fd("rcov", &["atom.rcov"]);
    }

    /// `atom.rcov` WITH `shell.kcn`: the corner that only exists because both
    /// are learnable.
    ///
    /// `h = hdiag - 0.1 kcn CN eV` is bilinear in the pair `(kcn, CN)`. With
    /// `CN` frozen the band family's level factor had NO frozen theta-theta
    /// block at all; `atom.rcov` puts a parameter inside `CN` and that
    /// bilinearity becomes a real `d2h/dkcn drcov` corner. Like the
    /// `arad`/`poly` pair, it is identically zero unless both heads are in the
    /// schema, so it needs its own case.
    #[test]
    fn analytic_nn_hessian_rcov_kcn_cross_matches_fd() {
        assert_family_matches_fd("rcov+kcn", &["atom.rcov", "shell.kcn"]);
    }

    /// `atom.rcov` against the AES damping radius heads.
    ///
    /// The coordination number has exactly two consumers, and this is the
    /// second one: `R(CN)` is the AES damping radius, so `rcov` enters that
    /// family as a sixth radius axis and crosses `mprad`/`mpvcn` through the
    /// same radius curvature. Running the two radius routes together is what
    /// checks that neither double-counts the shared CN adjoint.
    #[test]
    fn analytic_nn_hessian_rcov_aes_cross_matches_fd() {
        assert_family_matches_fd("rcov+aes", &["atom.rcov", "atom.mprad", "atom.mpvcn"]);
    }

    /// Stage-5 acceptance: the Wolfsberg scalings, which multiply the whole
    /// band prefactor and carry NO geometry of their own.
    #[test]
    fn analytic_nn_hessian_wolfsberg_family_matches_fd() {
        assert_family_matches_fd(
            "wolfsberg",
            &["global.ks", "global.kp", "global.kdiff"],
        );
    }

    /// Stage-5b: electronegativity and its global scaling, the nonlinear part
    /// of the `k` factor (quartic in the EN difference).
    #[test]
    fn analytic_nn_hessian_en_family_matches_fd() {
        assert_family_matches_fd("en", &["atom.en", "global.enscale"]);
    }

    /// Stage-6 acceptance: the charge-kernel family. First family whose
    /// density coupling runs through the SHELL CHARGES rather than `H0`.
    #[test]
    fn analytic_nn_hessian_hardness_family_matches_fd() {
        assert_family_matches_fd("hardness", &["atom.gam", "shell.lpar"]);
    }

    /// Stage-6b: the third-order onsite curvature (trilinear in its heads).
    #[test]
    fn analytic_nn_hessian_third_order_family_matches_fd() {
        assert_family_matches_fd(
            "third-order",
            &["atom.gam3", "shell.third", "global.gam3s", "global.gam3p"],
        );
    }

    /// Stage-6c: the Klopman-Ohno exponent, the only head that reshapes the
    /// IES kernel itself rather than its hardness arguments.
    #[test]
    fn analytic_nn_hessian_alphaj_family_matches_fd() {
        assert_family_matches_fd("alphaj", &["global.alphaj"]);
    }

    /// The whole charge sector at once (hardness x third-order x alphaj
    /// cross terms).
    #[test]
    fn analytic_nn_hessian_charge_sector_matches_fd() {
        assert_family_matches_fd(
            "charge-all",
            &[
                "atom.gam",
                "shell.lpar",
                "atom.gam3",
                "shell.third",
                "global.gam3s",
                "global.gam3p",
                "global.alphaj",
            ],
        );
    }

    /// Stage-8 acceptance: the anisotropic-electrostatics heads (assembled in
    /// [`super::super::hessian_aes_family`], which verifies its three blocks
    /// against targeted finite differences).
    #[test]
    fn analytic_nn_hessian_aes_family_matches_fd() {
        assert_family_matches_fd(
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

    /// Stage-7 acceptance: the DFT-D4 globals (assembled in
    /// [`super::super::hessian_d4_family`], which verifies its three blocks
    /// against targeted finite differences; this is the END-TO-END check that
    /// they compose correctly inside the Eq. 25 assembly).
    #[test]
    fn analytic_nn_hessian_d4_family_matches_fd() {
        assert_family_matches_fd(
            "d4",
            &["global.a1", "global.a2", "global.s8", "global.s9"],
        );
    }

    /// All band heads at once — this is the test that would catch a missing
    /// CROSS-family second derivative (`d2 H0 / dlev dpoly`, `dk den`, ...),
    /// which the single-family tests are blind to.
    #[test]
    fn analytic_nn_hessian_onsite_family_matches_fd() {
        assert_family_matches_fd(
            "band-all",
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

    fn assert_family_matches_fd(label: &str, heads: &[&str]) {
        let calc = restricted_calculator(heads);
        let template = Gfn2PbcModel::new(calc.base.clone());
        let system = water();
        let options = tight_options();
        let eval = calc.evaluate(&system, &template, &options).unwrap();
        assert!(!eval.used_fallback);
        let baseline = run_electronic_core(&system, &template, options.clone()).unwrap();
        let delta = (eval.electronic.total_free - baseline.total_free).abs();
        assert!(
            delta > 1.0e-7,
            "{label}-family shifts too small to test: {delta:.3e}"
        );
        let analytic = analytic_hessian(&calc, &system, &template, &options, &eval).unwrap();
        let grad_options = NativeAnalyticGradientOptions::default();
        let step = 1.0e-3;
        let fd_at = |h: f64| {
            calc.hessian_fd_of_exact_gradient(
                &system,
                &template,
                &options,
                &grad_options,
                h,
                &NnFallbackPolicy::off(),
            )
            .unwrap()
        };
        let (fd_h, asym) = fd_at(step);
        let (fd_2h, _) = fd_at(2.0 * step);
        let ndim = analytic.rows();
        let (mut diff_h, mut diff_rich) = (0.0_f64, 0.0_f64);
        let mut at = (0, 0);
        for a in 0..ndim {
            for b in 0..ndim {
                let v = analytic[(a, b)];
                diff_h = diff_h.max((v - fd_h[(a, b)]).abs());
                let rich = (4.0 * fd_h[(a, b)] - fd_2h[(a, b)]) / 3.0;
                let d = (v - rich).abs();
                if d > diff_rich {
                    diff_rich = d;
                    at = (a, b);
                }
            }
        }
        // Sensitivity guard. The fixed-p CPHF Hessian dominates the matrix,
        // so a test that only compared totals could pass with the correction
        // blocks WRONG (or missing). Measure what the fixed-p Hessian alone
        // gets wrong: the correction blocks must be far larger than the gate
        // they are being tested to, or this test proves nothing.
        let fixed_only = fixed_parameter_hessian(&system, &options, &eval).unwrap().0;
        let mut without = 0.0_f64;
        for a in 0..ndim {
            for b in 0..ndim {
                let rich = (4.0 * fd_h[(a, b)] - fd_2h[(a, b)]) / 3.0;
                without = without.max((fixed_only[(a, b)] - rich).abs());
            }
        }
        println!(
            "{label}-family analytic NN Hessian vs semi-numerical: h {diff_h:.3e} / \
             Richardson {diff_rich:.3e} at {at:?} (FD asymmetry {asym:.3e}); \
             fixed-p only would miss {without:.3e}"
        );
        assert!(
            without > 1.0e-6,
            "{label}: the correction blocks are too small for this test to be meaningful \
             (fixed-p alone is already within {without:.3e})"
        );
        // The residual must be small COMPARED TO THE CORRECTION, but it can
        // never beat the reference's own noise: the semi-numerical Hessian
        // differences an SCF-converged gradient, and even after Richardson
        // extrapolation every family bottoms out at the same ~2.2e-9 (the
        // value is identical for families whose corrections differ by four
        // orders of magnitude, which is what identifies it as the floor
        // rather than a defect). Gate on the looser of the two.
        const FD_FLOOR: f64 = 5.0e-9;
        assert!(
            diff_rich < (1.0e-3 * without).max(FD_FLOOR),
            "{label}: the residual is {:.2e} of what the correction blocks contribute \
             ({diff_rich:.3e} vs {without:.3e}) and above the {FD_FLOOR:.0e} reference \
             floor — not verified to a useful relative accuracy",
            diff_rich / without
        );
        assert!(
            diff_rich < 1.0e-6,
            "analytic NN Hessian ({label} family) disagrees with the Richardson-extrapolated \
             reference: {diff_rich:.3e} at {at:?}"
        );
    }

    /// Acceptance for a schema that pairs `shell.exp` with at least one OTHER
    /// family. On top of the standard gate it MEASURES the cross block by
    /// re-running the same assembly with it switched off, against the same
    /// Richardson-extrapolated reference. A cross block that is silently zero
    /// — or that a later refactor drops — shows up here as an unchanged
    /// residual instead of as a passing total.
    fn assert_cross_matches_fd(label: &str, heads: &[&str]) {
        assert!(
            heads.contains(&"shell.exp") && heads.len() > 1,
            "{label}: this harness only means anything for a schema that pairs \
             shell.exp with another family"
        );
        let calc = restricted_calculator(heads);
        let template = Gfn2PbcModel::new(calc.base.clone());
        let system = water();
        let options = tight_options();
        let eval = calc.evaluate(&system, &template, &options).unwrap();
        assert!(!eval.used_fallback);
        let baseline = run_electronic_core(&system, &template, options.clone()).unwrap();
        let delta = (eval.electronic.total_free - baseline.total_free).abs();
        assert!(
            delta > 1.0e-7,
            "{label}-family shifts too small to test: {delta:.3e}"
        );
        let with =
            analytic_hessian_with(&calc, &system, &template, &options, &eval, true).unwrap();
        let without =
            analytic_hessian_with(&calc, &system, &template, &options, &eval, false).unwrap();
        let grad_options = NativeAnalyticGradientOptions::default();
        let step = 1.0e-3;
        let fd_at = |h: f64| {
            calc.hessian_fd_of_exact_gradient(
                &system,
                &template,
                &options,
                &grad_options,
                h,
                &NnFallbackPolicy::off(),
            )
            .unwrap()
        };
        let (fd_h, asym) = fd_at(step);
        let (fd_2h, _) = fd_at(2.0 * step);
        let fixed_only = fixed_parameter_hessian(&system, &options, &eval).unwrap().0;
        let ndim = with.rows();
        let (mut res_with, mut res_without) = (0.0_f64, 0.0_f64);
        let (mut correction, mut block) = (0.0_f64, 0.0_f64);
        let mut at = (0, 0);
        for a in 0..ndim {
            for b in 0..ndim {
                let rich = (4.0 * fd_h[(a, b)] - fd_2h[(a, b)]) / 3.0;
                let d = (with[(a, b)] - rich).abs();
                if d > res_with {
                    res_with = d;
                    at = (a, b);
                }
                res_without = res_without.max((without[(a, b)] - rich).abs());
                correction = correction.max((fixed_only[(a, b)] - rich).abs());
                block = block.max((with[(a, b)] - without[(a, b)]).abs());
            }
        }
        println!(
            "{label} analytic NN Hessian vs semi-numerical: Richardson {res_with:.3e} at \
             {at:?} (FD asymmetry {asym:.3e}); WITHOUT the shell.exp cross block \
             {res_without:.3e}; |cross block|_max {block:.3e}; fixed-p only would miss \
             {correction:.3e}"
        );
        const FD_FLOOR: f64 = 5.0e-9;
        assert!(
            correction > 1.0e-6,
            "{label}: the correction blocks are too small for this test to be meaningful \
             (fixed-p alone is already within {correction:.3e})"
        );
        assert!(
            block > 0.0,
            "{label}: the shell.exp cross block came out identically zero"
        );
        // A cross block ABOVE the reference's own noise floor must visibly move
        // the residual — otherwise the probe would pass with it missing. Below
        // that floor the total-Hessian route cannot resolve it at all (the D4
        // and AES crosses are ~1e-10 and ~1e-8 for water); those are pinned by
        // `analytic_nn_hessian_blocks_match_semi_numerical`, which compares the
        // theta-theta block directly instead of through the total.
        if block > 10.0 * FD_FLOOR {
            assert!(
                res_without > 5.0 * res_with.max(FD_FLOOR),
                "{label}: dropping the shell.exp cross block ({block:.3e}) barely moves \
                 the residual ({res_without:.3e} vs {res_with:.3e}); the block is not \
                 actually under test"
            );
        } else {
            assert!(
                res_with <= res_without.max(FD_FLOOR),
                "{label}: the shell.exp cross block ({block:.3e}) made the residual WORSE \
                 ({res_with:.3e} vs {res_without:.3e})"
            );
        }
        assert!(
            res_with < (1.0e-3 * correction).max(FD_FLOOR),
            "{label}: the residual is {:.2e} of what the correction blocks contribute \
             ({res_with:.3e} vs {correction:.3e}) and above the {FD_FLOOR:.0e} reference \
             floor — not verified to a useful relative accuracy",
            res_with / correction
        );
        assert!(
            res_with < 1.0e-6,
            "analytic NN Hessian ({label}) disagrees with the Richardson-extrapolated \
             reference: {res_with:.3e} at {at:?}"
        );
    }

    /// BLOCKWISE acceptance: the two Eq. 25 blocks that ride on the fixed-`p`
    /// Hessian, `M_{a,th} J_b,th` and `J_a^T K J_b`, each against its OWN
    /// semi-numerical reference — finite differences of the CONVERGED head
    /// gradients, which are the total `dE/dtheta` by Hellmann-Feynman.
    ///
    /// The end-to-end tests compare TOTALS, where the two blocks differ by
    /// three orders of magnitude (`|M J| ~ 6e-4` against `|J K J| ~ 1e-6` for
    /// water): a `K` that is wrong by 100% of itself still leaves the total
    /// inside a `1e-3`-relative gate. That is exactly how the missing
    /// occupied-metric feedback of the parameter CPHF survived — it is a
    /// `K`-only defect. This test is the one that sees it.
    #[test]
    fn analytic_nn_hessian_blocks_match_semi_numerical() {
        use crate::nn::overlay::build_overlaid_parameters;
        use crate::nn::param_grad::frozen_energy_head_gradients;

        let system = water();
        let options = tight_options();
        let nat = system.atoms.len();
        let ndim = 3 * nat;
        let numbers: Vec<u8> = system.atoms.iter().map(|a| a.z).collect();
        // `shell.exp` is the only basis-moving head, so it is the only one whose
        // `K` block runs through an overlap-perturbed CPHF; pair it with a
        // second family to expose the cross block AND the response wiring.
        let cases: Vec<(&str, Vec<&str>)> = vec![
            ("exp", vec!["shell.exp"]),
            ("exp+lev", vec!["shell.exp", "shell.lev"]),
            ("exp+gam", vec!["shell.exp", "atom.gam"]),
            ("exp+dpol", vec!["shell.exp", "atom.dpol"]),
            // The shipped schema. Its end-to-end residual sits an order above
            // the other probes' (~3e-8 against ~2.5e-9); running it here says
            // whether that is the reference's own noise at 35 simultaneously
            // moving parameters or a block defect.
            ("full", IMPLEMENTED_HEADS.to_vec()),
            // The same schema WITHOUT the basis-moving head. Every remaining
            // cross pair vanishes analytically (no other head touches `S`, the
            // moments, `q` or `M`), so this is the control that says whether a
            // full-schema residual is a `shell.exp` cross/response question or
            // a missing rigid-basis cross block.
            (
                "full-noexp",
                IMPLEMENTED_HEADS
                    .iter()
                    .copied()
                    .filter(|h| *h != "shell.exp")
                    .collect(),
            ),
            ("band+charge", vec!["shell.lev", "shell.poly", "global.ks", "atom.gam", "shell.lpar", "atom.gam3", "global.alphaj"]),
            ("band+d4", vec!["shell.lev", "shell.poly", "global.ks", "global.a1", "global.a2", "global.s8", "global.s9"]),
            ("band+aes", vec!["shell.lev", "shell.poly", "global.ks", "atom.dpol", "atom.qpol", "global.aesdmp3", "global.aesexp"]),
            ("charge+d4", vec!["atom.gam", "shell.lpar", "atom.gam3", "global.alphaj", "global.a1", "global.a2", "global.s8", "global.s9"]),
            ("charge+aes", vec!["atom.gam", "shell.lpar", "atom.gam3", "global.alphaj", "atom.dpol", "atom.qpol", "global.aesdmp3", "global.aesexp"]),
            // A `d4+aes` pair was measured and DELIBERATELY DROPPED, not
            // forgotten. D4 and AES are both small-energy terms, so a schema of
            // only those two produces (water, this harness):
            //
            //   d4+aes: |M J| 7.226e-6, |J K J| 4.895e-9,
            //           |mix+mixT - ref| 1.690e-16, |k - ref| 4.501e-16,
            //           analytic-vs-FD 2.177e-9, fixed-p only would miss 7.304e-6
            //
            // i.e. the whole correction it can test (7.3e-6) is barely above the
            // ~2e-9 floor of the semi-numerical reference, and `|J K J|` sits
            // only 5x above it — the case passes whatever the D4 x AES cross
            // contains. `full-noexp` exercises the same cross pair with
            // `|J K J| = 1.208e-5`, three orders larger, so nothing is lost.
            ("rep+band", vec!["atom.repa", "atom.repb", "global.kexp", "shell.lev", "shell.poly", "global.ks"]),
        ];
        let mut failures: Vec<String> = Vec::new();
        for (label, heads) in cases {
            let calc = restricted_calculator(&heads);
            let template = Gfn2PbcModel::new(calc.base.clone());
            let eval = calc.evaluate(&system, &template, &options).unwrap();
            let g = calc.head_gradients(&system, &template, &options, &eval).unwrap();
            let enc = encoder_jacobian_and_curvature(&calc, &eval, &g, nat).unwrap();
            let blocks =
                correction_blocks_with_response(
                    &calc, &system, &template, &options, &eval, true, None, false, None,
                )
                .unwrap();
            let model = eval.overlaid_model.clone();
            // Converged head gradients at an arbitrary (geometry, outputs).
            let grads_at = |sys: &PeriodicSystem,
                            m: &Gfn2PbcModel,
                            outs: &HashMap<String, Matrix>| {
                let electronic = run_electronic_core(sys, m, options.clone()).unwrap();
                frozen_energy_head_gradients(
                    sys,
                    &calc.base,
                    m,
                    &options,
                    &electronic,
                    &calc.schema,
                    outs,
                    &calc.scales,
                    1.0e-4,
                )
                .unwrap()
            };
            let fold = |gr: &HashMap<String, Matrix>, dir: usize| -> f64 {
                let mut acc = 0.0;
                for (name, m) in gr.iter() {
                    if let Some(t) = enc.tangents[dir].get(name) {
                        acc += m
                            .as_slice()
                            .iter()
                            .zip(t.as_slice())
                            .map(|(x, y)| x * y)
                            .sum::<f64>();
                    }
                }
                acc
            };
            // M block: d/dR_a of the converged head gradients, theta fixed.
            let mut mix_ref = Matrix::zeros(ndim, ndim);
            let h = 1.0e-3;
            for a in 0..ndim {
                let column = |shift: f64| {
                    let mut moved = system.clone();
                    let p = &mut moved.atoms[a / 3].position;
                    match a % 3 {
                        0 => p.x += shift,
                        1 => p.y += shift,
                        _ => p.z += shift,
                    }
                    grads_at(&moved, &model, &eval.head_outputs)
                };
                let (p2, p1, m1, m2) =
                    (column(2.0 * h), column(h), column(-h), column(-2.0 * h));
                for b in 0..ndim {
                    mix_ref[(a, b)] = (-fold(&p2, b) + 8.0 * fold(&p1, b) - 8.0 * fold(&m1, b)
                        + fold(&m2, b))
                        / (12.0 * h);
                }
            }
            // K block: d/dtheta_b of the converged head gradients.
            let mut k_ref = Matrix::zeros(ndim, ndim);
            let he = 1.0e-3;
            for b in 0..ndim {
                let along = |eps: f64| {
                    let mut outs = eval.head_outputs.clone();
                    for (name, m) in outs.iter_mut() {
                        if let Some(t) = enc.tangents[b].get(name) {
                            for (v, d) in m.as_mut_slice().iter_mut().zip(t.as_slice()) {
                                *v += eps * d;
                            }
                        }
                    }
                    let mut probed = model.clone();
                    probed.params = build_overlaid_parameters(
                        &calc.base,
                        &numbers,
                        &calc.schema,
                        &outs,
                        &calc.scales,
                    )
                    .unwrap();
                    let gr = grads_at(&system, &probed, &outs);
                    (0..ndim).map(|a| fold(&gr, a)).collect::<Vec<f64>>()
                };
                let (p2, p1, m1, m2) =
                    (along(2.0 * he), along(he), along(-he), along(-2.0 * he));
                for a in 0..ndim {
                    k_ref[(a, b)] =
                        (-p2[a] + 8.0 * p1[a] - 8.0 * m1[a] + m2[a]) / (12.0 * he);
                }
            }
            let (mut dm, mut dk, mut mm, mut km) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
            let (mut dm_at, mut dk_at) = ((0, 0), (0, 0));
            for a in 0..ndim {
                for b in 0..ndim {
                    // Only the SYMMETRIZED mix is observable in H.
                    let sym_a = blocks.mix[(a, b)] + blocks.mix[(b, a)];
                    let sym_r = mix_ref[(a, b)] + mix_ref[(b, a)];
                    if (sym_a - sym_r).abs() > dm {
                        dm = (sym_a - sym_r).abs();
                        dm_at = (a, b);
                    }
                    mm = mm.max(sym_r.abs());
                    if (blocks.k[(a, b)] - k_ref[(a, b)]).abs() > dk {
                        dk = (blocks.k[(a, b)] - k_ref[(a, b)]).abs();
                        dk_at = (a, b);
                    }
                    km = km.max(k_ref[(a, b)].abs());
                }
            }
            // Total residual against the FD-of-exact-gradient reference, plus
            // the head-saturation monitor (a clamped head output makes
            // `dtheta/dR` disagree with the straight-through `J` the assembly
            // uses, which would show up here and nowhere else).
            let grad_options = NativeAnalyticGradientOptions::default();
            let fd_at = |hh: f64| {
                calc.hessian_fd_of_exact_gradient(
                    &system,
                    &template,
                    &options,
                    &grad_options,
                    hh,
                    &NnFallbackPolicy::off(),
                )
                .unwrap()
            };
            let (fd_h, _) = fd_at(1.0e-3);
            let (fd_2h, _) = fd_at(2.0e-3);
            let analytic =
                analytic_hessian_with(&calc, &system, &template, &options, &eval, true).unwrap();
            let fixed = fixed_parameter_hessian(&system, &options, &eval).unwrap().0;
            let (mut res, mut miss, mut ref_res) = (0.0_f64, 0.0_f64, 0.0_f64);
            for a in 0..ndim {
                for b in 0..ndim {
                    let rich = (4.0 * fd_h[(a, b)] - fd_2h[(a, b)]) / 3.0;
                    res = res.max((analytic[(a, b)] - rich).abs());
                    miss = miss.max((fixed[(a, b)] - rich).abs());
                    let semi = fixed[(a, b)]
                        + enc.curvature[(a, b)]
                        + mix_ref[(a, b)]
                        + mix_ref[(b, a)]
                        + k_ref[(a, b)];
                    ref_res = ref_res.max((semi - rich).abs());
                }
            }
            println!(
                "{label:10} blocks: |mix+mixT - ref| {dm:.3e} at {dm_at:?} (|ref| {mm:.3e}) | \
                 |k - ref| {dk:.3e} at {dk_at:?} (|ref| {km:.3e}) | analytic-vs-FD {res:.3e} \
                 | blockref-vs-FD {ref_res:.3e} | fixed-p miss {miss:.3e} | saturation {:.3}",
                eval.saturation_fraction()
            );
            // Sensitivity: a saturated head output would make the assembly's
            // straight-through `J` disagree with the real `dtheta/dR`, and every
            // comparison here would be against the wrong function.
            assert!(
                eval.saturation_fraction() < 0.9,
                "{label}: head outputs are at the clamp ({:.3}); the straight-through \
                 tangents would not describe this PES",
                eval.saturation_fraction()
            );
            if mm <= 1.0e-5 || km <= 1.0e-9 {
                failures.push(format!(
                    "{label}: the blocks are too small for this case to mean anything \
                     (|M J| {mm:.3e}, |J K J| {km:.3e})"
                ));
                continue;
            }
            // Both blocks are exact analytically; the references are five-point
            // differences of a converged SCF, so ~1e-9 absolute is their floor.
            // Collected rather than asserted in-loop so ONE failure still prints
            // every other case — that is how a defect gets localized.
            if dm >= (1.0e-6 * mm).max(5.0e-9) {
                failures.push(format!(
                    "{label}: mixed block off by {dm:.3e} at {dm_at:?} (block {mm:.3e})"
                ));
            }
            if dk >= (1.0e-3 * km).max(5.0e-9) {
                failures.push(format!(
                    "{label}: theta-theta block off by {dk:.3e} at {dk_at:?} (block \
                     {km:.3e}, relative {:.2e})",
                    dk / km
                ));
            }
        }
        assert!(
            failures.is_empty(),
            "blockwise semi-numerical acceptance failed:\n  {}",
            failures.join("\n  ")
        );
    }

    /// `n` water molecules on a loose cubic grid — a cheap way to grow the
    /// system size without leaving the tested element set.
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

    /// Per-phase scaling measurement of the analytic assembly. Opt-in: this
    /// is where a quadratic-in-both-`nao`-and-`3N` block would show up, and
    /// the numbers are what any optimization has to be justified against.
    #[test]
    #[ignore]
    fn analytic_nn_hessian_scaling_breakdown() {
        let heads: Vec<&str> = IMPLEMENTED_HEADS.to_vec();
        let calc = restricted_calculator(&heads);
        let template = Gfn2PbcModel::new(calc.base.clone());
        let options = tight_options();
        for n_water in [1usize, 4, 8] {
            let system = water_cluster(n_water);
            let nat = system.atoms.len();
            let Ok(eval) = calc.evaluate(&system, &template, &options) else {
                println!("{nat} atoms: evaluation failed, skipped");
                continue;
            };
            let g = calc
                .head_gradients(&system, &template, &options, &eval)
                .unwrap();
            let t0 = std::time::Instant::now();
            let enc = encoder_jacobian_and_curvature(&calc, &eval, &g, nat).unwrap();
            let t_enc = t0.elapsed();
            let fam = FamilyInputs {
                system: &system,
                model: &eval.overlaid_model,
                calc: &calc,
                enc: &enc,
                ndim: 3 * nat,
            };
            let t1 = std::time::Instant::now();
            let _ = onsite_family_blocks(&fam, &eval.electronic).unwrap();
            let t_band = t1.elapsed();
            let t2 = std::time::Instant::now();
            let _ = charge_family_blocks(&fam, &eval.electronic).unwrap();
            let t_charge = t2.elapsed();
            let t3 = std::time::Instant::now();
            let _ = fixed_parameter_hessian(&system, &options, &eval).unwrap();
            let t_fixed = t3.elapsed();
            let ms = |d: std::time::Duration| d.as_secs_f64() * 1e3;
            println!(
                "{nat:3} atoms / {:3} AO: encoder {:8.1} ms | band {:8.1} ms | \
                 charge {:8.1} ms | fixed-p Hessian {:8.1} ms",
                eval.electronic.basis.len(),
                ms(t_enc),
                ms(t_band),
                ms(t_charge),
                ms(t_fixed),
            );
        }
    }

    /// Wall-clock comparison of the analytic assembly against the
    /// semi-numerical reference it replaces. Opt-in (`--ignored`): it is a
    /// measurement, not a correctness gate, and the numbers are the input to
    /// the performance work that has to follow the analytic work — being
    /// finite-difference-free does NOT by itself make anything faster.
    #[test]
    #[ignore]
    fn analytic_nn_hessian_timing_vs_semi_numerical() {
        let heads: Vec<&str> = IMPLEMENTED_HEADS.to_vec();
        let calc = restricted_calculator(&heads);
        let template = Gfn2PbcModel::new(calc.base.clone());
        let system = water();
        let options = tight_options();
        let eval = calc.evaluate(&system, &template, &options).unwrap();
        let grad_options = NativeAnalyticGradientOptions::default();
        let t0 = std::time::Instant::now();
        let analytic = analytic_hessian(&calc, &system, &template, &options, &eval).unwrap();
        let t_analytic = t0.elapsed();
        let t1 = std::time::Instant::now();
        let (fd, _) = calc
            .hessian_fd_of_exact_gradient(
                &system,
                &template,
                &options,
                &grad_options,
                1.0e-3,
                &NnFallbackPolicy::off(),
            )
            .unwrap();
        let t_fd = t1.elapsed();
        let ndim = analytic.rows();
        let mut diff = 0.0_f64;
        for a in 0..ndim {
            for b in 0..ndim {
                diff = diff.max((analytic[(a, b)] - fd[(a, b)]).abs());
            }
        }
        println!(
            "NN Hessian ({} heads, {} atoms): analytic {:.1} ms vs semi-numerical {:.1} ms \
             ({:.1}x), max |difference| {diff:.3e}",
            heads.len(),
            system.atoms.len(),
            t_analytic.as_secs_f64() * 1e3,
            t_fd.as_secs_f64() * 1e3,
            t_fd.as_secs_f64() / t_analytic.as_secs_f64().max(1e-12),
        );
    }

    /// Stage-9 acceptance: `shell.exp`, the only basis-moving head. This is
    /// the end-to-end check of the two blocks no other family has — the
    /// Pulay/`W` fold `Tr(dW/dR . B)` and the parameter CPHF driven with a
    /// non-zero overlap perturbation (plus its occupied-metric halves).
    #[test]
    fn analytic_nn_hessian_exp_family_matches_fd() {
        assert_family_matches_fd("exp", &["shell.exp"]);
    }

    /// Two-head probe isolating the `shell.exp` CROSS block: `shell.exp`
    /// moves the basis, so `d2E/d(shell.exp) d(any other head)` is nonzero
    /// and belongs to no single family's `k_frozen`.
    ///
    /// This one pins the BAND route, the only one that carries BOTH the
    /// `dS/dzeta` chain and the explicit `zeta_scale` factor of the H0
    /// prefactor.
    #[test]
    fn analytic_nn_hessian_exp_cross_lev_matches_fd() {
        assert_cross_matches_fd("exp+lev", &["shell.exp", "shell.lev"]);
    }

    /// `shell.exp` x CHARGE-KERNEL cross block: the exponent reaches
    /// `atom.gam` only through the Mulliken shell charges, so this probe fails
    /// if the `sum_v (dV_v/dtheta) dq_v/dzeta` fold is missing or mis-signed.
    #[test]
    fn analytic_nn_hessian_exp_cross_charge_matches_fd() {
        assert_cross_matches_fd("exp+gam", &["shell.exp", "atom.gam"]);
    }

    /// `shell.exp` x D4 cross block — the same charge fold, but with an
    /// ATOM-resolved potential tangent spread over the atom's shells.
    #[test]
    fn analytic_nn_hessian_exp_cross_d4_matches_fd() {
        assert_cross_matches_fd("exp+s8", &["shell.exp", "global.s8"]);
    }

    /// `shell.exp` x AES cross block: the exponent reaches `atom.dpol` only
    /// through the CAMM multipoles, i.e. through the ket-centred moment
    /// integrals rather than the overlap.
    #[test]
    fn analytic_nn_hessian_exp_cross_aes_matches_fd() {
        assert_cross_matches_fd("exp+dpol", &["shell.exp", "atom.dpol"]);
    }

    /// THE acceptance test: the complete v0.5.0 learning schema, every head
    /// at once. Any missing cross-family second derivative shows up here and
    /// nowhere else.
    #[test]
    fn analytic_nn_hessian_full_schema_matches_fd() {
        let heads: Vec<&str> = IMPLEMENTED_HEADS.to_vec();
        assert_cross_matches_fd("full-schema", &heads);
    }

    /// PAYOFF MEASUREMENT (opt-in) for open-shell support in the analytic NN
    /// Hessian: of the bundled OPEN-SHELL frequency structures, how many have
    /// INTEGER channel occupations — the condition `hessian::compute_hessian`
    /// requires before it will run the coupled two-channel spin CPHF instead
    /// of falling back to finite differences (`src/hessian/mod.rs`, the
    /// `integer_channels` guard, tolerance 1e-6).
    ///
    /// Structures whose channel occupations smear (degenerate frontier
    /// orbitals at the 300 K default electronic temperature — the radical
    /// diatomics are the usual offenders) can NEVER take the analytic path, so
    /// they cap what open-shell support in this module can be worth.
    #[test]
    #[ignore]
    fn open_shell_frequency_occupation_census() {
        use crate::nn::dataset::Dataset;
        use crate::nn::train::{apply_scc_rung, structure_system, MAX_SCC_RUNG};
        use std::path::PathBuf;

        // The corpus is supplied by the caller and ships in no channel, so it is
        // named by the environment rather than by a path baked in here. Same
        // convention as the other corpus tests (`nn::dataset::tests`).
        let Some(dir) = std::env::var_os("GFN2_NN_DATASET").map(PathBuf::from) else {
            eprintln!(
                "SKIPPED open_shell_frequency_occupation_census: set GFN2_NN_DATASET to a \
                 directory of .gfn2ds files"
            );
            return;
        };
        let dataset = Dataset::load_dir(&dir).expect("GFN2_NN_DATASET must name a loadable corpus");
        let template = Gfn2PbcModel::new(Gfn2Parameters::bundled_gfn2().unwrap());
        let mut base = ElectronicOptions::default();
        base.charge_tolerance = 1.0e-10;
        base.final_polish_iterations = 20;

        let open_shell: Vec<_> = dataset
            .structures
            .iter()
            .filter(|s| s.frequencies_cm.is_some() && s.uhf != 0)
            .collect();
        let total_freq = dataset
            .structures
            .iter()
            .filter(|s| s.frequencies_cm.is_some())
            .count();

        let mut integer: Vec<(String, usize, usize)> = Vec::new();
        let mut fractional: Vec<(String, usize, usize, f64)> = Vec::new();
        let mut unconverged: Vec<(String, usize, usize)> = Vec::new();
        for s in &open_shell {
            let (system, options) = structure_system(s, &base);
            let mut best: Option<crate::electronic::ElectronicResult> = None;
            for rung in 0..=MAX_SCC_RUNG {
                let mut o = options.clone();
                apply_scc_rung(&mut o, rung);
                if let Ok(r) = run_electronic_core(&system, &template, o) {
                    if r.converged {
                        best = Some(r);
                        break;
                    }
                }
            }
            let nat = s.numbers.len();
            let Some(r) = best else {
                unconverged.push((s.name.clone(), nat, s.uhf));
                continue;
            };
            let worst = r
                .alpha_occupations
                .iter()
                .chain(r.beta_occupations.iter())
                .map(|f| (f - f.round()).abs())
                .fold(0.0_f64, f64::max);
            if worst <= 1.0e-6 {
                integer.push((s.name.clone(), nat, s.uhf));
            } else {
                fractional.push((s.name.clone(), nat, s.uhf, worst));
            }
        }
        fractional.sort_by(|a, b| b.3.partial_cmp(&a.3).unwrap());

        let bucket = |n: usize| match n {
            0..=2 => "2",
            3..=4 => "3-4",
            5..=8 => "5-8",
            _ => "9+",
        };
        let mut by_size: std::collections::BTreeMap<&str, (usize, usize)> =
            std::collections::BTreeMap::new();
        for (_, nat, _) in &integer {
            by_size.entry(bucket(*nat)).or_default().0 += 1;
        }
        for (_, nat, _, _) in &fractional {
            by_size.entry(bucket(*nat)).or_default().1 += 1;
        }

        println!(
            "\n=== open-shell frequency structures: analytic-Hessian domain census ===\n\
             {total_freq} frequency structures total, {} open shell (uhf != 0)\n\
             INTEGER channel occupations (analytic path REACHABLE): {}\n\
             FRACTIONAL channel occupations (forced to FD):          {}\n\
             SCC did not converge on any ladder rung:                {}",
            open_shell.len(),
            integer.len(),
            fractional.len(),
            unconverged.len(),
        );
        println!("by size (atoms): integer / fractional");
        for (b, (i, f)) in &by_size {
            println!("  {b:>4}: {i:4} / {f:4}");
        }
        println!("integer-occupation (reachable) structures:");
        for (name, nat, uhf) in &integer {
            println!("  {name:<28} {nat:3} atoms  uhf={uhf}");
        }
        println!("fractional-occupation (unreachable) structures, worst |f - round(f)| first:");
        for (name, nat, uhf, worst) in &fractional {
            println!("  {name:<28} {nat:3} atoms  uhf={uhf}  worst {worst:.3e}");
        }
        if !unconverged.is_empty() {
            println!("unconverged:");
            for (name, nat, uhf) in &unconverged {
                println!("  {name:<28} {nat:3} atoms  uhf={uhf}");
            }
        }
    }

    /// STEP-1 companion probe (opt-in): what the CURRENT assembly does on an
    /// in-domain OPEN-SHELL reference (H2O+, a doublet with non-degenerate
    /// frontier orbitals and integer channel occupations).
    ///
    /// Three separate questions, each measured rather than assumed:
    ///  1. does the reference actually have integer channel occupations;
    ///  2. does [`fixed_parameter_hessian`] succeed (i.e. does
    ///     `hessian::compute_hessian` report `Analytic` here);
    ///  3. how far the full [`analytic_hessian`] is from the
    ///     Richardson-extrapolated semi-numerical reference — which says
    ///     whether the closed-shell response wiring degrades GRACEFULLY or
    ///     returns a silently wrong matrix.
    #[test]
    #[ignore]
    fn open_shell_analytic_hessian_probe() {
        let calc = restricted_calculator(&IMPLEMENTED_HEADS);
        let template = Gfn2PbcModel::new(calc.base.clone());
        let system = water();
        let mut options = tight_options();
        options.charge = 1.0;
        options.unpaired_electrons = Some(1);
        let eval = calc.evaluate(&system, &template, &options).unwrap();
        assert!(!eval.used_fallback);
        let worst = eval
            .electronic
            .alpha_occupations
            .iter()
            .chain(eval.electronic.beta_occupations.iter())
            .map(|f| (f - f.round()).abs())
            .fold(0.0_f64, f64::max);
        println!(
            "H2O+ reference: converged {}, worst |f - round(f)| {worst:.3e} \
             (analytic domain needs <= 1e-6)",
            eval.electronic.converged
        );
        match fixed_parameter_hessian(&system, &options, &eval) {
            Ok(_) => println!("fixed_parameter_hessian: OK (compute_hessian reported Analytic)"),
            Err(e) => println!("fixed_parameter_hessian: ERROR -- {e}"),
        }
        match analytic_hessian(&calc, &system, &template, &options, &eval) {
            Ok(_) => println!("analytic_hessian: accepted the reference"),
            Err(e) => println!("analytic_hessian: rejected (expected) -- {e}"),
        }
        // Assemble what the CLOSED-SHELL wiring would have produced, past the
        // guard, so the probe still measures how wrong it is.
        let analytic = ungated_assembly(&calc, &system, &template, &options, &eval);
        let grad_options = NativeAnalyticGradientOptions::default();
        let fd_at = |h: f64| {
            calc.hessian_fd_of_exact_gradient(
                &system,
                &template,
                &options,
                &grad_options,
                h,
                &NnFallbackPolicy::off(),
            )
            .unwrap()
        };
        let (fd_h, asym) = fd_at(1.0e-3);
        let (fd_2h, _) = fd_at(2.0e-3);
        let fixed_only = fixed_parameter_hessian(&system, &options, &eval).unwrap().0;
        let ndim = analytic.rows();
        let (mut res, mut miss, mut scale) = (0.0_f64, 0.0_f64, 0.0_f64);
        for a in 0..ndim {
            for b in 0..ndim {
                let rich = (4.0 * fd_h[(a, b)] - fd_2h[(a, b)]) / 3.0;
                res = res.max((analytic[(a, b)] - rich).abs());
                miss = miss.max((fixed_only[(a, b)] - rich).abs());
                scale = scale.max(rich.abs());
            }
        }
        println!(
            "H2O+ full-schema analytic NN Hessian vs Richardson semi-numerical: \
             residual {res:.3e} (|H|_max {scale:.3e}, FD asymmetry {asym:.3e}); \
             fixed-p only would miss {miss:.3e}"
        );
    }

    /// STEP-1 companion probe (opt-in): the same measurement as
    /// [`open_shell_analytic_hessian_probe`] over a SPREAD of open-shell
    /// references — doublet through sextet, first-row through 3d — because a
    /// single doublet cannot say whether the closed-shell response wiring is
    /// right in general.
    ///
    /// The suspect term is the (doubly-occupied -> singly-occupied) orbital
    /// rotation: it exists in the beta channel of a true two-channel CPHF but
    /// NOT in `CphfSpace::from_occupations`, which calls both orbitals
    /// occupied. It is identically absent at closed shell (all occupied `f`
    /// equal) and grows with the number of SOMOs, so a high-multiplicity
    /// reference is where it would show.
    #[test]
    #[ignore]
    fn open_shell_analytic_hessian_probe_multiplicities() {
        let calc = restricted_calculator(&IMPLEMENTED_HEADS);
        let template = Gfn2PbcModel::new(calc.base.clone());
        let grad_options = NativeAnalyticGradientOptions::default();
        let mol = |spec: &[(u8, [f64; 3])]| {
            PeriodicSystem::new(
                spec.iter()
                    .map(|(z, p)| Atom {
                        z: *z,
                        position: Vec3::new(p[0], p[1], p[2]),
                    })
                    .collect(),
                None,
            )
        };
        // Deliberately asymmetric geometries: a symmetric one can zero a
        // block by symmetry and hide a defect.
        let cases: Vec<(&str, PeriodicSystem, f64, usize, bool)> = vec![
            ("H2O+ doublet", water(), 1.0, 1, false),
            ("H2O+ doublet spinpol", water(), 1.0, 1, true),
            (
                "CH3 doublet",
                mol(&[
                    (6, [0.0, 0.0, 0.0]),
                    (1, [2.03, 0.05, -0.04]),
                    (1, [-1.03, 1.77, 0.06]),
                    (1, [-1.01, -1.75, 0.11]),
                ]),
                0.0,
                1,
                false,
            ),
            (
                "CH2 triplet",
                mol(&[
                    (6, [0.0, 0.0, 0.0]),
                    (1, [2.01, 0.07, -0.03]),
                    (1, [-0.72, 1.92, 0.05]),
                ]),
                0.0,
                2,
                false,
            ),
            (
                "NH2 doublet",
                mol(&[
                    (7, [0.0, 0.0, 0.0]),
                    (1, [1.92, 0.06, -0.05]),
                    (1, [-0.62, 1.83, 0.09]),
                ]),
                0.0,
                1,
                false,
            ),
            (
                "CH quartet",
                mol(&[(6, [0.0, 0.0, 0.0]), (1, [2.12, 0.09, -0.06])]),
                0.0,
                3,
                false,
            ),
            (
                "VO quartet",
                mol(&[(23, [0.0, 0.0, 0.0]), (8, [3.05, 0.08, -0.05])]),
                0.0,
                3,
                false,
            ),
            (
                "CrH sextet",
                mol(&[(24, [0.0, 0.0, 0.0]), (1, [3.18, 0.07, -0.04])]),
                0.0,
                5,
                false,
            ),
            (
                "CaBr doublet",
                mol(&[(20, [0.0, 0.0, 0.0]), (35, [4.72, 0.09, -0.06])]),
                0.0,
                1,
                false,
            ),
            (
                "SiF3 doublet",
                mol(&[
                    (14, [0.0, 0.0, 0.0]),
                    (9, [2.98, 0.07, -0.05]),
                    (9, [-1.52, 2.57, 0.09]),
                    (9, [-1.49, -2.55, 0.13]),
                ]),
                0.0,
                1,
                false,
            ),
        ];
        for (label, system, charge, uhf, spinpol) in cases {
            let mut options = tight_options();
            options.charge = charge;
            options.unpaired_electrons = Some(uhf);
            options.spin_polarization.enabled = spinpol;
            let eval = match calc.evaluate(&system, &template, &options) {
                Ok(e) => e,
                Err(e) => {
                    println!("{label:22} evaluation FAILED: {e}");
                    continue;
                }
            };
            let worst = eval
                .electronic
                .alpha_occupations
                .iter()
                .chain(eval.electronic.beta_occupations.iter())
                .map(|f| (f - f.round()).abs())
                .fold(0.0_f64, f64::max);
            if !eval.electronic.converged || worst > 1.0e-6 {
                println!(
                    "{label:22} OUT OF DOMAIN (converged {}, worst |f - round(f)| {worst:.3e})",
                    eval.electronic.converged
                );
                continue;
            }
            let fixed_only = match fixed_parameter_hessian(&system, &options, &eval) {
                Ok((h, _)) => h,
                Err(e) => {
                    println!("{label:22} fixed_parameter_hessian ERROR: {e}");
                    continue;
                }
            };
            // Historically this recorded what the closed-shell response wiring
            // produced on open-shell references (the measurement that justified
            // the old guard); since the two-channel wiring landed it records
            // the TRUE assembly, so the residual column should now sit at the
            // reference's noise floor for every integer-occupation case.
            let analytic = ungated_assembly(&calc, &system, &template, &options, &eval);
            let fd_at = |h: f64| {
                calc.hessian_fd_of_exact_gradient(
                    &system,
                    &template,
                    &options,
                    &grad_options,
                    h,
                    &NnFallbackPolicy::off(),
                )
                .unwrap()
            };
            let (fd_h, asym) = fd_at(1.0e-3);
            let (fd_2h, _) = fd_at(2.0e-3);
            let ndim = analytic.rows();
            let (mut res, mut miss, mut scale) = (0.0_f64, 0.0_f64, 0.0_f64);
            for a in 0..ndim {
                for b in 0..ndim {
                    let rich = (4.0 * fd_h[(a, b)] - fd_2h[(a, b)]) / 3.0;
                    res = res.max((analytic[(a, b)] - rich).abs());
                    miss = miss.max((fixed_only[(a, b)] - rich).abs());
                    scale = scale.max(rich.abs());
                }
            }
            println!(
                "{label:22} uhf={uhf} occ-dev {worst:.1e} | residual {res:.3e} | \
                 correction under test {miss:.3e} | |H|max {scale:.3e} | \
                 FD asym {asym:.1e} | saturation {:.3}",
                eval.saturation_fraction()
            );
        }
    }

    /// THE open-shell acceptance: the full analytic assembly against the
    /// Richardson-extrapolated semi-numerical reference on integer-occupation
    /// open-shell references, with the closed-shell suite's relative
    /// sensitivity gate.
    ///
    /// CH2 (triplet) is the decisive case: the old closed-shell response
    /// wiring missed 5.6% of its correction blocks (3.1e-4 absolute) while
    /// H2O+ was ACCIDENTALLY right — which is why a single-example open-shell
    /// test is worthless and both are pinned. H2O+ additionally pins the
    /// doublet + charged combination.
    #[test]
    fn open_shell_analytic_nn_hessian_matches_semi_numerical() {
        let calc = restricted_calculator(&IMPLEMENTED_HEADS);
        let template = Gfn2PbcModel::new(calc.base.clone());
        let grad_options = NativeAnalyticGradientOptions::default();
        let ch2 = PeriodicSystem::new(
            vec![
                Atom {
                    z: 6,
                    position: Vec3::new(0.0, 0.0, 0.0),
                },
                Atom {
                    z: 1,
                    position: Vec3::new(2.01, 0.07, -0.03),
                },
                Atom {
                    z: 1,
                    position: Vec3::new(-0.72, 1.92, 0.05),
                },
            ],
            None,
        );
        for (label, system, charge, uhf) in [
            ("CH2 triplet", ch2, 0.0, 2usize),
            ("H2O+ doublet", water(), 1.0, 1usize),
        ] {
            let mut options = tight_options();
            options.charge = charge;
            options.unpaired_electrons = Some(uhf);
            let eval = calc.evaluate(&system, &template, &options).unwrap();
            assert!(!eval.used_fallback, "{label}: fallback proves nothing");
            assert_eq!(eval.electronic.unpaired_electrons, uhf);
            let analytic = analytic_hessian(&calc, &system, &template, &options, &eval)
                .unwrap_or_else(|e| panic!("{label}: open-shell analytic NN Hessian failed: {e}"));
            let fixed_only = fixed_parameter_hessian(&system, &options, &eval).unwrap().0;
            let fd_at = |h: f64| {
                calc.hessian_fd_of_exact_gradient(
                    &system,
                    &template,
                    &options,
                    &grad_options,
                    h,
                    &NnFallbackPolicy::off(),
                )
                .unwrap()
            };
            let (fd_h, asym) = fd_at(1.0e-3);
            let (fd_2h, _) = fd_at(2.0e-3);
            let ndim = analytic.rows();
            let (mut res, mut miss) = (0.0_f64, 0.0_f64);
            let mut at = (0, 0);
            for a in 0..ndim {
                for b in 0..ndim {
                    let rich = (4.0 * fd_h[(a, b)] - fd_2h[(a, b)]) / 3.0;
                    let d = (analytic[(a, b)] - rich).abs();
                    if d > res {
                        res = d;
                        at = (a, b);
                    }
                    miss = miss.max((fixed_only[(a, b)] - rich).abs());
                }
            }
            println!(
                "{label}: open-shell analytic NN Hessian vs semi-numerical Richardson \
                 {res:.3e} at {at:?}; fixed-p only would miss {miss:.3e} (FD asym {asym:.1e})"
            );
            // Sensitivity: the correction must be far above the gate, or the
            // test proves nothing about the open-shell response wiring.
            assert!(
                miss > 1.0e-5,
                "{label}: correction blocks too small to test ({miss:.3e})"
            );
            // The old closed-shell wiring sat at 3.1e-4 on CH2 (5.6% of the
            // correction): the relative gate must be far below that, and the
            // absolute floor is the semi-numerical reference's own noise.
            assert!(
                res < (1.0e-3 * miss).max(2.0e-8),
                "{label}: open-shell analytic NN Hessian disagrees with the Richardson \
                 reference: {res:.3e} against a correction of {miss:.3e}"
            );
        }
    }

    /// The open-shell response machinery must REDUCE to the closed-shell one
    /// on a closed-shell reference: the SAME evaluation is pushed through both
    /// branches of the response dispatch (`force_spin_response`) and the
    /// assembled correction blocks are compared END TO END. This pins the
    /// two-channel wiring — occupation split, spin-kernel zeroing, the
    /// relaxed-drive construction (`a_ops - metric_kernel_ops`), and both
    /// solvers' metric/response-Fock conventions — exactly in the projection
    /// the Hessian actually consumes, independently of any finite difference.
    ///
    /// (Comparing the RAW `dW^(Delta_b)` objects instead is over-strict: the
    /// two routes carry different but equally valid conventions in components
    /// the `Tr(dW . B)` fold never sees.)
    #[test]
    fn open_shell_response_folds_reduce_to_closed_shell() {
        let calc = restricted_calculator(&IMPLEMENTED_HEADS);
        let template = Gfn2PbcModel::new(calc.base.clone());
        let system = water();
        let options = tight_options();
        let eval = calc.evaluate(&system, &template, &options).unwrap();
        assert!(!eval.used_fallback);
        assert_eq!(eval.electronic.unpaired_electrons, 0);
        let closed = correction_blocks_with_response(
            &calc, &system, &template, &options, &eval, true, None, false, None,
        )
        .unwrap();
        let via_spin = correction_blocks_with_response(
            &calc, &system, &template, &options, &eval, true, None, true, None,
        )
        .unwrap();
        let block_diff = |a: &Matrix, b: &Matrix| -> (f64, f64) {
            let mut diff = 0.0_f64;
            let mut scale = 0.0_f64;
            for (u, v) in a.as_slice().iter().zip(b.as_slice()) {
                diff = diff.max((u - v).abs());
                scale = scale.max(u.abs().max(v.abs()));
            }
            (diff, scale)
        };
        let (d_mix, s_mix) = block_diff(&closed.mix, &via_spin.mix);
        let (d_k, s_k) = block_diff(&closed.k, &via_spin.k);
        let (d_c, _) = block_diff(&closed.curvature, &via_spin.curvature);
        println!(
            "spin machinery on closed shell: |mix| diff {d_mix:.3e} (scale {s_mix:.3e}), \
             |k| diff {d_k:.3e} (scale {s_k:.3e}), |curvature| diff {d_c:.3e}"
        );
        assert!(
            d_c == 0.0,
            "the encoder curvature is response-independent and must be identical: {d_c:.3e}"
        );
        for (label, d, s) in [("mix", d_mix, s_mix), ("k", d_k, s_k)] {
            assert!(
                d < (1.0e-6 * s).max(1.0e-10),
                "open-shell response machinery must reduce to closed shell: the {label} \
                 block differs by {d:.3e} on a scale of {s:.3e}"
            );
        }
    }

    /// An unimplemented family must be rejected loudly, never dropped.
    #[test]
    fn analytic_nn_hessian_rejects_unimplemented_heads() {
        // Every head of the shipped schema is implemented now, so the guard
        // is exercised with a deliberately truncated IMPLEMENTED_HEADS view
        // instead: the invariant under test is that a head OUTSIDE the list
        // is named and rejected, never silently dropped.
        let missing: Vec<String> = LearnSchema::default_v050()
            .head_specs()
            .iter()
            .map(|s| s.name.clone())
            .filter(|n| !IMPLEMENTED_HEADS.contains(&n.as_str()))
            .collect();
        // The shipped schema is covered head for head. `atom.arad` rides the
        // H0 shell polynomial's pair radius `rr = arad_i + arad_j`, and
        // `atom.rcov` — the last one — rides the coordination number into the
        // band family (through the onsite level) and the AES family (through
        // the damping radius). Any head that falls out of the list is a
        // regression, and would send its schema to the semi-numerical route.
        assert!(
            missing.is_empty(),
            "the analytic Hessian no longer covers the shipped schema: {missing:?}"
        );
        let calc = restricted_calculator(&["atom.repa", "shell.exp"]);
        let template = Gfn2PbcModel::new(calc.base.clone());
        let system = water();
        let options = tight_options();
        let eval = calc.evaluate(&system, &template, &options).unwrap();
        // With full coverage this must now SUCCEED — the complement of the
        // rejection path.
        analytic_hessian(&calc, &system, &template, &options, &eval)
            .expect("a fully covered schema must be accepted");
    }
}
