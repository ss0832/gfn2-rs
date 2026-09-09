// SPDX-License-Identifier: GPL-3.0-or-later
//! **EXPERIMENTAL** Clebsch-Gordan coupling tables for the real spherical
//! harmonic basis, `l <= 3`, computed at construction time from Racah's
//! closed-form complex CG coefficients and the complex-to-real change of
//! basis.
//!
//! The product of the transform is real up to one *global* phase per
//! `(l1, l2, l3)` block: the transformed tensor comes out either purely real
//! (l1+l2+l3 even) or purely imaginary (odd). A constant phase on the coupled
//! output irrep commutes with every rotation, so the imaginary blocks are
//! multiplied by `-i` and stored as real tables — the coupling stays exactly
//! equivariant, which the tests pin by rotating all inputs of the invariant
//! triple scalar `< T(a (x) b), c >` together.
//!
//! Index convention inside a block: `mi = M + l` in `0..2l+1`, matching
//! `spherical::sh_index(l, M) - l*l`.
//!
//! # Reference
//!
//! These tables are what makes the product basis of MACE's correlation order
//! `nu` equivariant; the construction and its notation are in I. Batatia
//! et al., "The Design Space of E(3)-Equivariant Atom-Centred Interatomic
//! Potentials", arXiv:`2205.06643`, and the many-body basis it expands is
//! R. Drautz, *Phys. Rev. B* **99**, 014104 (2019). See [`crate::nn::mace`]
//! for the full reference list. Racah's closed form for the complex
//! coefficients is standard angular-momentum theory (e.g. Varshalovich,
//! Moskalev and Khersonskii, *Quantum Theory of Angular Momentum*, 1988).

use crate::error::{Gfn2Error, Result};

/// One coupling entry `(m3_index, m1_index, m2_index, coeff)` with indices
/// local to their `(2l+1)`-sized blocks.
pub type CgTriple = (usize, usize, usize, f64);

const MAX_L: usize = 3;
const PRUNE_EPS: f64 = 1.0e-12;
const PURITY_EPS: f64 = 1.0e-10;

fn fact(n: i64) -> f64 {
    debug_assert!((0..=20).contains(&n));
    let mut out = 1.0_f64;
    for k in 2..=n {
        out *= k as f64;
    }
    out
}

/// Complex Clebsch-Gordan coefficient `<j1 m1 j2 m2 | j3 m3>` for integer
/// angular momenta (Racah's closed form; Condon-Shortley phases).
pub fn clebsch_gordan(j1: i64, m1: i64, j2: i64, m2: i64, j3: i64, m3: i64) -> f64 {
    if m1 + m2 != m3
        || j3 < (j1 - j2).abs()
        || j3 > j1 + j2
        || m1.abs() > j1
        || m2.abs() > j2
        || m3.abs() > j3
    {
        return 0.0;
    }
    let delta = fact(j1 + j2 - j3) * fact(j1 - j2 + j3) * fact(-j1 + j2 + j3)
        / fact(j1 + j2 + j3 + 1);
    let pref = ((2 * j3 + 1) as f64 * delta).sqrt()
        * (fact(j3 + m3)
            * fact(j3 - m3)
            * fact(j1 - m1)
            * fact(j1 + m1)
            * fact(j2 - m2)
            * fact(j2 + m2))
        .sqrt();
    let kmin = 0.max(j2 - j3 - m1).max(j1 + m2 - j3);
    let kmax = (j1 + j2 - j3).min(j1 - m1).min(j2 + m2);
    let mut sum = 0.0;
    let mut k = kmin;
    while k <= kmax {
        let denom = fact(k)
            * fact(j1 + j2 - j3 - k)
            * fact(j1 - m1 - k)
            * fact(j2 + m2 - k)
            * fact(j3 - j2 + m1 + k)
            * fact(j3 - j1 - m2 + k);
        let sign = if k % 2 == 0 { 1.0 } else { -1.0 };
        sum += sign / denom;
        k += 1;
    }
    pref * sum
}

/// Complex-to-real basis coefficient `U^l_{M, m}` (real-SH row `M`, complex
/// column `m`), as `(re, im)`.
fn u_coeff(_l: i64, mreal: i64, mcplx: i64) -> (f64, f64) {
    let inv_sqrt2 = std::f64::consts::FRAC_1_SQRT_2;
    if mreal == 0 {
        if mcplx == 0 {
            (1.0, 0.0)
        } else {
            (0.0, 0.0)
        }
    } else if mreal > 0 {
        if mcplx == mreal {
            (if mreal % 2 == 0 { inv_sqrt2 } else { -inv_sqrt2 }, 0.0)
        } else if mcplx == -mreal {
            (inv_sqrt2, 0.0)
        } else {
            (0.0, 0.0)
        }
    } else {
        let a = -mreal;
        if mcplx == -a {
            (0.0, inv_sqrt2)
        } else if mcplx == a {
            (0.0, if a % 2 == 0 { -inv_sqrt2 } else { inv_sqrt2 })
        } else {
            (0.0, 0.0)
        }
    }
}

#[inline]
fn cmul(a: (f64, f64), b: (f64, f64)) -> (f64, f64) {
    (a.0 * b.0 - a.1 * b.1, a.0 * b.1 + a.1 * b.0)
}

#[inline]
fn cconj(a: (f64, f64)) -> (f64, f64) {
    (a.0, -a.1)
}

/// Real-basis coupling table for `l1 (x) l2 -> l3`. Entries are
/// `(m3_index, m1_index, m2_index, coeff)` with `mi = M + l`.
///
/// Errors when the triangle rule fails or any `l` exceeds 3.
pub fn real_cg_triples(l1: usize, l2: usize, l3: usize) -> Result<Vec<CgTriple>> {
    if l1 > MAX_L || l2 > MAX_L || l3 > MAX_L {
        return Err(Gfn2Error::InvalidInput(format!(
            "real CG table request ({l1}, {l2}, {l3}) exceeds l_max = {MAX_L}"
        )));
    }
    let (j1, j2, j3) = (l1 as i64, l2 as i64, l3 as i64);
    if j3 < (j1 - j2).abs() || j3 > j1 + j2 {
        return Err(Gfn2Error::InvalidInput(format!(
            "real CG table request ({l1}, {l2}, {l3}) violates the triangle rule"
        )));
    }
    let mut re_max = 0.0_f64;
    let mut im_max = 0.0_f64;
    let mut dense = Vec::new();
    for m3 in -j3..=j3 {
        for m1 in -j1..=j1 {
            for m2 in -j2..=j2 {
                let mut acc = (0.0, 0.0);
                for c1 in -j1..=j1 {
                    let u1 = u_coeff(j1, m1, c1);
                    if u1 == (0.0, 0.0) {
                        continue;
                    }
                    for c2 in -j2..=j2 {
                        let u2 = u_coeff(j2, m2, c2);
                        if u2 == (0.0, 0.0) {
                            continue;
                        }
                        let c3 = c1 + c2;
                        if c3.abs() > j3 {
                            continue;
                        }
                        let u3 = cconj(u_coeff(j3, m3, c3));
                        let cg = clebsch_gordan(j1, c1, j2, c2, j3, c3);
                        if cg == 0.0 {
                            continue;
                        }
                        let term = cmul(cmul(u1, u2), u3);
                        acc.0 += term.0 * cg;
                        acc.1 += term.1 * cg;
                    }
                }
                re_max = re_max.max(acc.0.abs());
                im_max = im_max.max(acc.1.abs());
                dense.push((m3, m1, m2, acc));
            }
        }
    }
    // Fix the global block phase: purely real blocks keep Re, purely
    // imaginary blocks are rotated by -i (take Im). Anything mixed would be a
    // convention bug.
    let scale = re_max.max(im_max);
    let take_re = re_max >= im_max;
    if scale > 0.0 {
        let impurity = if take_re { im_max } else { re_max };
        if impurity > PURITY_EPS * scale {
            return Err(Gfn2Error::InvalidInput(format!(
                "real CG block ({l1}, {l2}, {l3}) is not phase-pure: |Re|max = {re_max:.3e}, |Im|max = {im_max:.3e}"
            )));
        }
    }
    let mut out = Vec::new();
    for (m3, m1, m2, acc) in dense {
        let v = if take_re { acc.0 } else { acc.1 };
        if v.abs() > PRUNE_EPS {
            out.push((
                (m3 + j3) as usize,
                (m1 + j1) as usize,
                (m2 + j2) as usize,
                v,
            ));
        }
    }
    Ok(out)
}

/// Apply a coupling table to two real-SH component vectors (test/reference
/// helper; the production path uses `tape::cg_contract` over channels).
pub fn couple(table: &[CgTriple], a: &[f64], b: &[f64], out_len: usize) -> Vec<f64> {
    let mut out = vec![0.0; out_len];
    for &(i, j, k, w) in table {
        out[i] += w * a[j] * b[k];
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::Vec3;
    use crate::nn::spherical::{real_sh, sh_index};

    fn rotation(axis: Vec3, angle: f64) -> impl Fn(Vec3) -> Vec3 {
        let u = axis * (1.0 / axis.norm());
        let (s, c) = angle.sin_cos();
        move |v: Vec3| v * c + u.cross(v) * s + u * (u.dot(v) * (1.0 - c))
    }

    fn sh_block(u: Vec3, l: usize) -> Vec<f64> {
        let y = real_sh(u);
        (-(l as isize)..=(l as isize))
            .map(|m| y[sh_index(l, m)])
            .collect()
    }

    fn quasi_unit(i: usize) -> Vec3 {
        let a = 0.37 + 0.729 * i as f64;
        let b = 1.1 + 0.379 * i as f64;
        let z = (a.sin() * 0.97).clamp(-0.97, 0.97);
        let phi = 2.0 * std::f64::consts::PI * (b - b.floor());
        let s = (1.0 - z * z).sqrt();
        Vec3::new(s * phi.cos(), s * phi.sin(), z)
    }

    #[test]
    fn cg_reference_values() {
        // <1 0 1 0 | 2 0> = sqrt(2/3), <1 1 1 -1 | 0 0> = 1/sqrt(3),
        // <1 1 1 0 | 2 1> = 1/sqrt(2), <1 1 1 -1 | 2 0> = 1/sqrt(6),
        // <2 2 1 -1 | 3 1> = sqrt(1/15) * ... use standard tables:
        assert!((clebsch_gordan(1, 0, 1, 0, 2, 0) - (2.0f64 / 3.0).sqrt()).abs() < 1e-14);
        assert!((clebsch_gordan(1, 1, 1, -1, 0, 0) - 1.0 / 3.0f64.sqrt()).abs() < 1e-14);
        assert!((clebsch_gordan(1, 0, 1, 0, 1, 0)).abs() < 1e-14);
        assert!((clebsch_gordan(1, 1, 1, 0, 2, 1) - 0.5f64.sqrt()).abs() < 1e-14);
        assert!((clebsch_gordan(1, 1, 1, -1, 2, 0) - (1.0f64 / 6.0).sqrt()).abs() < 1e-14);
        assert!((clebsch_gordan(1, 1, 1, 0, 1, 1) - 0.5f64.sqrt()).abs() < 1e-14);
        // Orthogonality: sum over (m1,m2) of CG^2 at fixed (j3,m3) = 1.
        for (j3, m3) in [(0i64, 0i64), (1, 1), (2, 0), (2, 2), (3, -1)] {
            let mut s = 0.0;
            for m1 in -2i64..=2 {
                for m2 in -1i64..=1 {
                    let c = clebsch_gordan(2, m1, 1, m2, j3, m3);
                    s += c * c;
                }
            }
            if m3.abs() <= j3 && (1..=3).contains(&j3) || (j3 == 0) {
                let expect = if j3 >= 1 || j3 == 0 { 1.0 } else { 0.0 };
                // (2 x 1) contains j3 = 1, 2, 3 but NOT 0:
                let expect = if j3 == 0 { 0.0 } else { expect };
                assert!(
                    (s - expect).abs() < 1e-13,
                    "CG normalization at (j3={j3}, m3={m3}): {s}"
                );
            }
        }
    }

    #[test]
    fn table_1_1_0_is_dot_product() {
        let t = real_cg_triples(1, 1, 0).unwrap();
        // Must be c * delta_{m1, m2}: three entries, equal weights.
        assert_eq!(t.len(), 3);
        let w0 = t[0].3;
        for &(i, j, k, w) in &t {
            assert_eq!(i, 0);
            assert_eq!(j, k);
            assert!((w - w0).abs() < 1e-13, "non-uniform dot weights");
        }
    }

    #[test]
    fn table_1_1_1_is_cross_product() {
        let t = real_cg_triples(1, 1, 1).unwrap();
        // Antisymmetric coupling: 6 entries, pairwise (j,k)/(k,j) with
        // opposite signs, all |w| equal.
        assert_eq!(t.len(), 6);
        let mag = t[0].3.abs();
        for &(_, j, k, w) in &t {
            assert_ne!(j, k);
            assert!((w.abs() - mag).abs() < 1e-13);
        }
        // Verify against the actual cross product through the SH embedding:
        // real l=1 components of v are ordered (y, z, x) up to one constant.
        let a = Vec3::new(0.3, -0.7, 0.64);
        let b = Vec3::new(-0.52, 0.11, 0.85);
        let ya = [a.y, a.z, a.x];
        let yb = [b.y, b.z, b.x];
        let coupled = couple(&t, &ya, &yb, 3);
        let cross = a.cross(b);
        let expect = [cross.y, cross.z, cross.x];
        // proportional?
        let mut ratio = 0.0;
        for i in 0..3 {
            if expect[i].abs() > 1e-12 {
                ratio = coupled[i] / expect[i];
                break;
            }
        }
        assert!(ratio.abs() > 1e-8, "degenerate cross-product test");
        for i in 0..3 {
            assert!(
                (coupled[i] - ratio * expect[i]).abs() < 1e-12,
                "cross-product structure broken at {i}: {coupled:?} vs {expect:?}"
            );
        }
    }

    #[test]
    fn table_1_1_2_is_symmetric_traceless() {
        let t = real_cg_triples(1, 1, 2).unwrap();
        // Symmetric in (j, k): for every entry with j != k there is a matching
        // (k, j) entry with the SAME weight.
        for &(i, j, k, w) in &t {
            if j != k {
                let found = t
                    .iter()
                    .any(|&(i2, j2, k2, w2)| i2 == i && j2 == k && k2 == j && (w2 - w).abs() < 1e-13);
                assert!(found, "missing symmetric partner of ({i},{j},{k})");
            }
        }
        // The M3=0 row must be the traceless combination of (y^2, z^2, x^2).
        let row0: Vec<_> = t.iter().filter(|&&(i, _, _, _)| i == 2).collect();
        let mut diag_sum = 0.0;
        for &&(_, j, k, w) in &row0 {
            if j == k {
                diag_sum += w;
            }
        }
        assert!(
            diag_sum.abs() < 1e-12,
            "M3=0 diagonal weights must sum to zero (traceless): {diag_sum}"
        );
    }

    #[test]
    fn triangle_rule_and_lmax_are_enforced() {
        assert!(real_cg_triples(1, 1, 3).is_err());
        assert!(real_cg_triples(0, 1, 2).is_err());
        assert!(real_cg_triples(4, 1, 3).is_err());
    }

    #[test]
    fn triple_scalar_is_rotation_invariant_for_all_blocks() {
        // < T(Y_l1(a) (x) Y_l2(b)), Y_l3(c) > must be invariant when a, b, c
        // rotate together (real Wigner-D matrices are orthogonal). This tests
        // the full equivariant tensor structure of every table we can build.
        let rots = [
            rotation(Vec3::new(0.2, 0.9, -0.5), 0.813),
            rotation(Vec3::new(-1.0, 0.4, 0.1), 2.371),
            rotation(Vec3::new(0.05, -0.3, 1.2), -1.111),
        ];
        for l1 in 0..=3usize {
            for l2 in 0..=3usize {
                for l3 in l1.abs_diff(l2)..=(l1 + l2).min(3) {
                    let table = real_cg_triples(l1, l2, l3).unwrap();
                    if table.is_empty() {
                        continue;
                    }
                    for trial in 0..4 {
                        let a = quasi_unit(3 * trial);
                        let b = quasi_unit(3 * trial + 1);
                        let c = quasi_unit(3 * trial + 2);
                        let base: f64 = couple(
                            &table,
                            &sh_block(a, l1),
                            &sh_block(b, l2),
                            2 * l3 + 1,
                        )
                        .iter()
                        .zip(sh_block(c, l3).iter())
                        .map(|(t, y)| t * y)
                        .sum();
                        for rot in &rots {
                            let rotated: f64 = couple(
                                &table,
                                &sh_block(rot(a), l1),
                                &sh_block(rot(b), l2),
                                2 * l3 + 1,
                            )
                            .iter()
                            .zip(sh_block(rot(c), l3).iter())
                            .map(|(t, y)| t * y)
                            .sum();
                            assert!(
                                (base - rotated).abs() < 1e-11 * (1.0 + base.abs()),
                                "({l1},{l2},{l3}) trial {trial}: {base:.12e} vs {rotated:.12e}"
                            );
                        }
                    }
                }
            }
        }
    }
}
