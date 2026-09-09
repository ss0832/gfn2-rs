// SPDX-License-Identifier: GPL-3.0-or-later
//! **EXPERIMENTAL** chain-rule groups (2), (3) and (4) of the NN-xTB third
//! energy derivative, for the REPULSION family.
//!
//! These are the groups that carry derivatives of `M` and `K` themselves —
//! the ones [`crate::nn::third_derivative`]'s groups (5)-(7) leave behind:
//!
//! ```text
//! (2)  E_,RRth   [J]        x3
//! (3)  E_,Rthth  [J, J]     x3
//! (4)  E_,ththth [J, J, J]
//! ```
//!
//! # Why this family first, and why it is short
//!
//! `E_rep` carries no density dependence, so the family's `M` and `K` are
//! complete without a CPHF response fold — which makes it the one family where
//! groups (2)-(4) are a pure kernel derivative with no response algebra
//! attached. It is the pattern the density-coupled families will follow, not a
//! special case of it.
//!
//! And the kernel derivatives are not written out by hand. The pair energy
//!
//! ```text
//! E_p = repb_A repb_B exp(-sqrt(repa_A repa_B) r^kexp) / r
//! ```
//!
//! is evaluated as a [`Local3`] jet over the SIX variables
//! `(r, repa_A, repa_B, repb_A, repb_B, kexp)`, so every third derivative —
//! including the mixed `r-theta` ones — falls out of one forward pass.
//! Hand-differentiating this kernel to third order in five parameters would be
//! about thirty expressions, each a place to make a sign error that a
//! finite-difference test would then have to localize.
//!
//! What is left is the ASSEMBLY: turning radial derivatives into Cartesian
//! ones and contracting the parameter indices with the encoder Jacobian. That
//! is the part that differs per group, and it is what this module writes out.

use crate::error::Result;
use crate::linalg::Matrix;
use crate::nn::hessian_analytic::FamilyInputs;
use crate::range_separation::radial_to_cartesian_hessian;
use crate::third_derivatives::{hess_index, third_index, Local3};

/// Number of jet variables: the pair distance plus the five parameter slots.
const NV: usize = 6;
/// Jet variable of the pair distance.
const V_R: usize = 0;
/// Jet variables of the five theta slots, in the order the family uses them:
/// `repa_A`, `repa_B`, `repb_A`, `repb_B`, `kexp`.
const V_THETA: [usize; 5] = [1, 2, 3, 4, 5];

/// Groups (2), (3) and (4) of the repulsion family, each contracted along one
/// direction and returned as a `3N x 3N` matrix over the two free Cartesian
/// indices.
///
/// **(3) and (4) are FROZEN work** as of v0.6.1: they fell out of the same jet
/// as (2) at no extra cost for this family and are kept and tested here, but
/// no other family implements them and nothing assembles a complete `E^xyz`
/// from them. [`crate::nn::third_derivative::NnThirdDerivativeMode::Chain`]
/// stays refused.
pub(crate) struct RepulsionThirdBlocks {
    /// The piece of group (2) whose two Cartesian slots are BOTH free:
    /// `sum_s d3E/dR_a dR_b dth_s (J v)_s`.
    ///
    /// Kept separate because of where it belongs in the assembly: it is the
    /// PARAMETER derivative of the fixed-parameter Hessian, so it rides with
    /// group (1)'s block and not with this family's `mix`/`k` contribution.
    /// Adding it to the latter — which is what the first draft of this module
    /// did — over-counts by exactly this matrix, and the family's own
    /// finite-difference reference cannot see the error because that reference
    /// does not contain the fixed-parameter Hessian at all.
    pub group2_fixed: Matrix,
    /// The rest of group (2): one free Cartesian slot, one contracted, one
    /// parameter index carried by `J`. This part IS in the family's `mix`
    /// derivative.
    pub group2: Matrix,
    pub group3: Matrix,
    pub group4: Matrix,
}

impl RepulsionThirdBlocks {
    fn zeros(ndim: usize) -> Self {
        Self {
            group2_fixed: Matrix::zeros(ndim, ndim),
            group2: Matrix::zeros(ndim, ndim),
            group3: Matrix::zeros(ndim, ndim),
            group4: Matrix::zeros(ndim, ndim),
        }
    }

}

/// Build the repulsion pair energy as a third-order jet in
/// `(r, repa_A, repa_B, repb_A, repb_B, kexp)`.
///
/// `r^kexp` is written `exp(kexp ln r)` because the exponent is a VARIABLE
/// here, not the constant [`Local3::powf`] takes.
fn pair_jet(
    r: f64,
    repa_a: f64,
    repa_b: f64,
    repb_a: f64,
    repb_b: f64,
    kexp: f64,
) -> Local3<NV> {
    let rv = Local3::<NV>::var(V_R, r);
    let xa = Local3::<NV>::var(V_THETA[0], repa_a);
    let xb = Local3::<NV>::var(V_THETA[1], repa_b);
    let pa = Local3::<NV>::var(V_THETA[2], repb_a);
    let pb = Local3::<NV>::var(V_THETA[3], repb_b);
    let kk = Local3::<NV>::var(V_THETA[4], kexp);
    let alpha = xa.mul(&xb).sqrt();
    let rk = kk.mul(&rv.ln()).exp();
    pa.mul(&pb)
        .mul(&alpha.mul(&rk).neg().exp())
        .mul(&rv.recip())
}

pub(crate) fn repulsion_family_third_blocks(
    fam: &FamilyInputs<'_>,
    v: &[f64],
) -> Result<RepulsionThirdBlocks> {
    let _scope = crate::profile::scope("nn::third_repulsion_family");
    let system = fam.system;
    let params = &fam.model.params;
    let ndim = fam.ndim;
    let nat = system.atoms.len();
    let numbers: Vec<u8> = system.atoms.iter().map(|a| a.z).collect();
    let cutoff = fam.model.cutoffs.repulsion;
    let kexp_heavy = params.required_global("kexp")?;
    let kexp_light = params.required_global("kexplight").ok();
    let mut out = RepulsionThirdBlocks::zeros(ndim);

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
            let kexp_active = !(light && kexp_light.is_some());
            let ea = params.element_for_atom(a, numbers[a])?;
            let eb = params.element_for_atom(b_at, numbers[b_at])?;
            if (ea.repa * eb.repa).sqrt() <= 1.0e-12
                || ea.repb.abs() <= 1.0e-12
                || eb.repb.abs() <= 1.0e-12
            {
                continue;
            }
            let jet = pair_jet(r, ea.repa, eb.repa, ea.repb, eb.repb, k);
            let hess = jet.hess_packed();
            let third = jet.third_packed();
            let d2 = |i: usize, j: usize| hess[hess_index(NV, i, j)];
            let d3 = |i: usize, j: usize, l: usize| third[third_index(NV, i, j, l)];

            // Per-pair theta slots, and the encoder Jacobian on each.
            let slot_names: [(&str, Option<usize>); 5] = [
                ("atom.repa", Some(a)),
                ("atom.repa", Some(b_at)),
                ("atom.repb", Some(a)),
                ("atom.repb", Some(b_at)),
                ("global.kexp", None),
            ];
            let mut jt = vec![[0.0_f64; 5]; ndim];
            for (dir, jt_dir) in jt.iter_mut().enumerate() {
                for (s, (name, atom)) in slot_names.iter().enumerate() {
                    jt_dir[s] = match atom {
                        Some(at) => fam.atom_tangent(dir, name, *at),
                        None => {
                            if kexp_active {
                                fam.global_tangent(dir, name)
                            } else {
                                0.0
                            }
                        }
                    };
                }
            }
            // The contracted direction's parameter projection, `w = J v`.
            let mut w = [0.0_f64; 5];
            for (dir, jt_dir) in jt.iter().enumerate() {
                if v[dir] == 0.0 {
                    continue;
                }
                for s in 0..5 {
                    w[s] += jt_dir[s] * v[dir];
                }
            }

            // Cartesian bookkeeping: the pair's six components and the sign of
            // `d r / d R` on each (`-u` on A, `+u` on B).
            let u = dr * (1.0 / r);
            let slots = [
                3 * a,
                3 * a + 1,
                3 * a + 2,
                3 * b_at,
                3 * b_at + 1,
                3 * b_at + 2,
            ];
            let sign = [-1.0_f64, -1.0, -1.0, 1.0, 1.0, 1.0];
            let axis = [0usize, 1, 2, 0, 1, 2];
            // Cartesian Hessian of a radial function, as a 6x6 block over the
            // pair's components: `s_p s_q H[axis_p][axis_q]`.
            let pair_hessian = |f1: f64, f2: f64| -> [[f64; 6]; 6] {
                let h = radial_to_cartesian_hessian(f1, f2, dr, r);
                let mut out = [[0.0_f64; 6]; 6];
                for p in 0..6 {
                    for q in 0..6 {
                        out[p][q] = sign[p] * sign[q] * h[axis[p]][axis[q]];
                    }
                }
                out
            };
            // `v` restricted to this pair's six components.
            let vp: [f64; 6] = std::array::from_fn(|p| v[slots[p]]);
            // `u` component with the sign of that Cartesian slot.
            let up: [f64; 6] = std::array::from_fn(|p| sign[p] * u.to_array()[axis[p]]);

            // ---- group (2): two R-slots, one theta slot ------------------
            // (2a) R-slots on the two FREE indices; the contracted index
            // supplies the parameter direction `w`.
            let (mut f1, mut f2) = (0.0, 0.0);
            for s in 0..5 {
                if w[s] == 0.0 {
                    continue;
                }
                f1 += d2(V_R, V_THETA[s]) * w[s];
                f2 += d3(V_R, V_R, V_THETA[s]) * w[s];
            }
            let hw = pair_hessian(f1, f2);
            for p in 0..6 {
                for q in 0..6 {
                    out.group2_fixed[(slots[p], slots[q])] += hw[p][q];
                }
            }
            // (2b, 2c) One free index carries the parameter, so the Cartesian
            // Hessian of the theta-resolved first derivative is contracted
            // with `v` on the OTHER Cartesian slot.
            for s in 0..5 {
                let hs = pair_hessian(d2(V_R, V_THETA[s]), d3(V_R, V_R, V_THETA[s]));
                // `hv[p] = sum_q H[p][q] v_q` over the pair's components.
                let hv: [f64; 6] = std::array::from_fn(|p| {
                    (0..6).map(|q| hs[p][q] * vp[q]).sum::<f64>()
                });
                for (dir, jt_dir) in jt.iter().enumerate() {
                    let j = jt_dir[s];
                    if j == 0.0 {
                        continue;
                    }
                    for p in 0..6 {
                        if hv[p] == 0.0 {
                            continue;
                        }
                        out.group2[(slots[p], dir)] += hv[p] * j;
                        out.group2[(dir, slots[p])] += hv[p] * j;
                    }
                }
            }

            // ---- group (3): one R-slot, two theta slots ------------------
            // R-slot on a free index: `d/dR_a [d2E/dth_p dth_q] J_b,p w_q`.
            for p_s in 0..5 {
                for q_s in 0..5 {
                    let g = d3(V_R, V_THETA[p_s], V_THETA[q_s]);
                    if g == 0.0 {
                        continue;
                    }
                    // Free Cartesian index carries dE/dR; the parameter pair is
                    // (J on the other free index, w on the contracted one).
                    for (dir, jt_dir) in jt.iter().enumerate() {
                        let jp = jt_dir[p_s];
                        if jp == 0.0 || w[q_s] == 0.0 {
                            continue;
                        }
                        let coeff = g * jp * w[q_s];
                        for p in 0..6 {
                            out.group3[(slots[p], dir)] += up[p] * coeff;
                            out.group3[(dir, slots[p])] += up[p] * coeff;
                        }
                    }
                    // R-slot on the CONTRACTED index: both free indices carry
                    // parameters.
                    let dv: f64 = (0..6).map(|p| up[p] * vp[p]).sum();
                    if dv != 0.0 {
                        for (dir_a, jt_a) in jt.iter().enumerate() {
                            let ja = jt_a[p_s];
                            if ja == 0.0 {
                                continue;
                            }
                            for (dir_b, jt_b) in jt.iter().enumerate() {
                                let jb = jt_b[q_s];
                                if jb == 0.0 {
                                    continue;
                                }
                                out.group3[(dir_a, dir_b)] += g * dv * ja * jb;
                            }
                        }
                    }
                }
            }

            // ---- group (4): three theta slots (FROZEN, see the type docs) --
            for p_s in 0..5 {
                for q_s in 0..5 {
                    for r_s in 0..5 {
                        let c = d3(V_THETA[p_s], V_THETA[q_s], V_THETA[r_s]);
                        if c == 0.0 || w[r_s] == 0.0 {
                            continue;
                        }
                        let cw = c * w[r_s];
                        for (dir_a, jt_a) in jt.iter().enumerate() {
                            let ja = jt_a[p_s];
                            if ja == 0.0 {
                                continue;
                            }
                            for (dir_b, jt_b) in jt.iter().enumerate() {
                                let jb = jt_b[q_s];
                                if jb == 0.0 {
                                    continue;
                                }
                                out.group4[(dir_a, dir_b)] += cw * ja * jb;
                            }
                        }
                    }
                }
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::electronic::ElectronicOptions;
    use crate::math::Vec3;
    use crate::model::Gfn2PbcModel;
    use crate::nn::calculator::NnCalculator;
    use crate::nn::heads::HeadStack;
    use crate::nn::hessian_analytic::{
        encoder_jacobian_and_curvature, repulsion_family_blocks, EncoderSecondOrder,
    };
    use crate::nn::mace::{MaceConfig, MaceEncoder};
    use crate::nn::overlay::LearnSchema;
    use crate::nn::rng::Pcg32;
    use crate::nn::third_derivative::head_second_tangents;
    use crate::params::Gfn2Parameters;
    use crate::system::{Atom, PeriodicSystem};

    fn water() -> PeriodicSystem {
        PeriodicSystem::new(
            vec![
                Atom { z: 8, position: Vec3::new(0.0, 0.0, 0.0) },
                Atom { z: 1, position: Vec3::new(1.78, 0.10, -0.05) },
                Atom { z: 1, position: Vec3::new(-0.55, 1.70, 0.08) },
            ],
            None,
        )
    }

    fn tight_options() -> ElectronicOptions {
        let mut o = ElectronicOptions::default();
        o.charge_tolerance = 1.0e-12;
        o.final_polish_iterations = 40;
        o
    }

    fn calculator() -> NnCalculator {
        let base = Gfn2Parameters::bundled_gfn2().unwrap();
        let mut config = MaceConfig::tiny();
        config.channels = 4;
        config.l_max = 1;
        config.layers = 1;
        config.nu_max = 2;
        let encoder = MaceEncoder::new(config).unwrap();
        let schema =
            LearnSchema::from_head_names(["atom.repa", "atom.repb", "global.kexp"]).unwrap();
        let heads = HeadStack::new(encoder.descriptor_dim(), 8, schema.head_specs()).unwrap();
        let scales = schema.denorm_scales(&base).unwrap();
        let mut rng = Pcg32::new(2026, 25);
        let mut weights = encoder.init_params(&mut rng).unwrap();
        heads.init_params(&mut weights, &mut rng).unwrap();
        let names: Vec<String> = weights
            .iter()
            .map(|(n, _)| n.to_string())
            .filter(|n| n.starts_with("head.") && (n.ends_with(".w3") || n.ends_with(".b3")))
            .collect();
        for name in names {
            for v in weights.get_mut(&name).unwrap().as_mut_slice() {
                *v = rng.normal() * 300.0;
            }
        }
        NnCalculator { encoder, heads, schema, scales, weights, base, train_elements: None }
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

    /// ACCEPTANCE TEST for chain-rule group (2) (with the frozen (3) and (4)
    /// along for the ride) on the repulsion family.
    ///
    /// The repulsion family's whole contribution to the analytic NN Hessian is
    /// `mix_J + mix_J^T + k_JJ`. Differentiating THAT along `v` is, by the
    /// chain rule and nothing else, exactly
    ///
    /// ```text
    ///   [ (2) + (3) + (4) ]        (M and K move)
    /// + [ mix_T + mix_T^T + (6) ]  (the tangents move)
    /// ```
    ///
    /// so the finite difference of the family's own Hessian block is a
    /// COMPLETE reference for this family — no group is left out of either
    /// side, which is what makes it an acceptance test rather than a
    /// plausibility check.
    #[test]
    fn repulsion_third_blocks_match_the_finite_difference_of_the_family_hessian() {
        let calc = calculator();
        let template = Gfn2PbcModel::new(calc.base.clone());
        let system = water();
        let options = tight_options();
        let eval = calc.evaluate(&system, &template, &options).unwrap();
        assert!(!eval.used_fallback);
        let nat = system.atoms.len();
        let ndim = 3 * nat;
        let mut v = vec![0.0; ndim];
        v[3] = 1.0;

        let g = calc.head_gradients(&system, &template, &options, &eval).unwrap();
        let enc_j = encoder_jacobian_and_curvature(&calc, &eval, &g, nat).unwrap();
        let second = head_second_tangents(&calc, &eval, nat, &v).unwrap();

        let fam_with = |enc: &EncoderSecondOrder| {
            let fam = FamilyInputs {
                system: &system,
                model: &eval.overlaid_model,
                calc: &calc,
                enc,
                ndim,
            };
            repulsion_family_blocks(&fam).unwrap()
        };
        let enc_t = EncoderSecondOrder {
            tangents: second.clone(),
            curvature: Matrix::zeros(ndim, ndim),
        };
        let mut sum_cols = Vec::with_capacity(ndim);
        for b in 0..ndim {
            let mut col = enc_j.tangents[b].clone();
            for (name, t) in &second[b] {
                let e = col
                    .entry(name.clone())
                    .or_insert_with(|| Matrix::zeros(t.rows(), t.cols()));
                for (x, y) in e.as_mut_slice().iter_mut().zip(t.as_slice()) {
                    *x += *y;
                }
            }
            sum_cols.push(col);
        }
        let enc_s = EncoderSecondOrder {
            tangents: sum_cols,
            curvature: Matrix::zeros(ndim, ndim),
        };
        let (mix_j, k_j) = fam_with(&enc_j);
        let (mix_t, k_t) = fam_with(&enc_t);
        let (_, k_s) = fam_with(&enc_s);
        let _ = mix_j;

        let fam = FamilyInputs {
            system: &system,
            model: &eval.overlaid_model,
            calc: &calc,
            enc: &enc_j,
            ndim,
        };
        let third = repulsion_family_third_blocks(&fam, &v).unwrap();

        // Groups (2) + (3) + (4), WITHOUT `group2_fixed`: that piece belongs to
        // the fixed-parameter Hessian's derivative and is therefore absent
        // from this family's `mix`/`k` reference.
        let mut analytic = Matrix::zeros(ndim, ndim);
        for a in 0..ndim {
            for b in 0..ndim {
                analytic[(a, b)] =
                    third.group2[(a, b)] + third.group3[(a, b)] + third.group4[(a, b)];
            }
        }
        for a in 0..ndim {
            for b in 0..ndim {
                analytic[(a, b)] += mix_t[(a, b)] + mix_t[(b, a)];
                analytic[(a, b)] += k_s[(a, b)] - k_j[(a, b)] - k_t[(a, b)];
            }
        }

        // Reference: the family's Hessian block at displaced geometries, with
        // EVERYTHING (M, K and J) recomputed there.
        let block_at = |sys: &PeriodicSystem| -> Matrix {
            let ev = calc.evaluate(sys, &template, &options).unwrap();
            let gg = calc.head_gradients(sys, &template, &options, &ev).unwrap();
            let enc = encoder_jacobian_and_curvature(&calc, &ev, &gg, nat).unwrap();
            let f = FamilyInputs {
                system: sys,
                model: &ev.overlaid_model,
                calc: &calc,
                enc: &enc,
                ndim,
            };
            let (m, k) = repulsion_family_blocks(&f).unwrap();
            let mut out = Matrix::zeros(ndim, ndim);
            for a in 0..ndim {
                for b in 0..ndim {
                    out[(a, b)] = m[(a, b)] + m[(b, a)] + k[(a, b)];
                }
            }
            out
        };
        let step = 2.0e-4;
        let plus = block_at(&displaced(&system, &v, step));
        let minus = block_at(&displaced(&system, &v, -step));
        let mut worst = 0.0_f64;
        let mut biggest = 0.0_f64;
        for a in 0..ndim {
            for b in 0..ndim {
                let fd = (plus[(a, b)] - minus[(a, b)]) / (2.0 * step);
                let x = analytic[(a, b)];
                biggest = biggest.max(x.abs());
                worst = worst.max((x - fd).abs() / (1.0 + x.abs().max(fd.abs())));
            }
        }
        println!(
            "repulsion groups (2)+(3)+(4)+(5)+(6) vs FD of the family Hessian: worst relative {worst:.3e}, max |value| {biggest:.3e}"
        );
        assert!(worst < 1.0e-5, "worst relative deviation {worst:.3e}");
        assert!(biggest > 1.0e-4, "fixture too flat to be a test: {biggest:.3e}");
    }

    /// The jet reproduces the family's own hand-written first and second
    /// parameter derivatives.
    ///
    /// `repulsion_family_blocks` differentiates the same kernel by hand; if the
    /// jet disagreed with it at SECOND order, its third order would be exact
    /// for a different energy than the Hessian uses.
    #[test]
    fn the_jet_reproduces_the_hand_written_pair_derivatives() {
        let (r, xa, xb, pa, pb, k) = (2.7_f64, 2.3_f64, 1.7_f64, 1.9_f64, 2.4_f64, 1.5_f64);
        let jet = pair_jet(r, xa, xb, pa, pb, k);
        let alpha = (xa * xb).sqrt();
        let rk = r.powf(k);
        let e_pair = pa * pb * (-alpha * rk).exp() / r;
        assert!((jet.value - e_pair).abs() < 1.0e-12 * e_pair.abs());
        // dE/dr and dE/drepb_A, against the closed forms the family uses.
        let de_dr = e_pair * (-alpha * k * rk / r - 1.0 / r);
        assert!((jet.grad[V_R] - de_dr).abs() < 1.0e-10 * (1.0 + de_dr.abs()));
        let d_repb_a = e_pair / pa;
        assert!((jet.grad[V_THETA[2]] - d_repb_a).abs() < 1.0e-10 * (1.0 + d_repb_a.abs()));
        // d2E/drepb_A drepb_B = E / (repb_A repb_B).
        let hess = jet.hess_packed();
        let want = e_pair / (pa * pb);
        let got = hess[hess_index(NV, V_THETA[2], V_THETA[3])];
        assert!((got - want).abs() < 1.0e-10 * (1.0 + want.abs()));
        // repb enters LINEARLY, so its own second derivative is exactly zero.
        assert_eq!(hess[hess_index(NV, V_THETA[2], V_THETA[2])], 0.0);
    }
}