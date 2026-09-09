// SPDX-License-Identifier: GPL-3.0-or-later
//! **EXPERIMENTAL** third Cartesian derivatives of the contracted AO pair
//! moments (overlap, dipole, quadrupole) built by [`crate::integrals`].
//!
//! One order above `integrals::contracted_pair_with_second_derivatives`. The
//! moment operator origin is the ket AO centre, expressed as extra angular
//! powers on the ket exactly as the value and gradient paths do, so the pair
//! moment depends on the two centres only through their difference and is
//! invariant under a rigid translation of the pair.
//!
//! **Bra/ket convention.** Translation invariance therefore fixes every ket
//! derivative from the bra one:
//!
//! ```text
//! d/dB          = -  d/dA
//! d^2/dB^2      = +  d^2/dA^2        d^2/dA dB = -  d^2/dA^2
//! d^3/dB^3      = -  d^3/dA^3        every mixed block alternates likewise
//! ```
//!
//! `integrals::contracted_pair_with_second_derivatives` evaluates `h_bra_bra`,
//! `h_bra_ket`, and `h_ket_ket` from three independent Obara-Saika ladders
//! rather than exploiting this, so those three blocks are numerically redundant
//! (`h_bra_ket = -h_bra_bra`, `h_ket_ket = +h_bra_bra`); a unit test here pins
//! that. This module returns bra derivatives only and leaves the sign flip to
//! the caller.
//!
//! The 1D moment recursion is duplicated here rather than imported because the
//! `integrals` helpers are private to that module and `integrals.rs` must stay
//! untouched. `moments_agree_with_the_integrals_module` pins the duplicate
//! against the original.

use crate::basis::{AOBasisFunction, CartesianPower};
use crate::math::Vec3;
use crate::third_derivatives::jet3::third_index;
use std::f64::consts::PI;

/// Fully symmetric Cartesian 3x3x3 tensor for one moment, packed as
/// `xxx, xxy, xxz, xyy, xyz, xzz, yyy, yyz, yzz, zzz`.
pub type CartesianThird = [f64; 10];

/// Packed slot of the symmetric Cartesian triple `(a, b, c)` in a
/// [`CartesianThird`]. Argument order does not matter.
#[inline]
pub fn cart3_index(a: usize, b: usize, c: usize) -> usize {
    third_index(3, a, b, c)
}

/// The ten moments carried by a pair, in the `integrals` order:
/// `s, x, y, z, xx, xy, yy, xz, yz, zz`.
const MOMENT_EXTRAS: [[usize; 3]; 10] = [
    [0, 0, 0],
    [1, 0, 0],
    [0, 1, 0],
    [0, 0, 1],
    [2, 0, 0],
    [1, 1, 0],
    [0, 2, 0],
    [1, 0, 1],
    [0, 1, 1],
    [0, 0, 2],
];

/// Contracted AO pair moments with first, second, and third derivatives with
/// respect to the **bra** centre `ca`.
///
/// Ket derivatives are not returned; see the module note - order `n` with
/// respect to the ket is `(-1)^n` times the same tensor, and mixed blocks carry
/// `(-1)^(number of ket indices)`.
pub fn contracted_pair_with_third_derivatives(
    a: &AOBasisFunction,
    b: &AOBasisFunction,
    ca: Vec3,
    cb: Vec3,
) -> (
    [f64; 10],
    [Vec3; 10],
    [[[f64; 3]; 3]; 10],
    [CartesianThird; 10],
) {
    let mut moments = [0.0_f64; 10];
    let mut d = [Vec3::zero(); 10];
    let mut dd = [[[0.0_f64; 3]; 3]; 10];
    let mut ddd = [[0.0_f64; 10]; 10];

    for pa in &a.primitives {
        for pb in &b.primitives {
            let pref = pa.coefficient * pb.coefficient;
            for ca_term in &a.components {
                for cb_term in &b.components {
                    let cfac = pref * ca_term.coefficient * cb_term.coefficient;
                    let primitive = primitive_moments_third_derivatives_up_to_quadrupole(
                        ca_term.power,
                        cb_term.power,
                        pa.exponent,
                        pb.exponent,
                        ca,
                        cb,
                    );
                    for k in 0..10 {
                        moments[k] += cfac * primitive.moments[k];
                        d[k] += primitive.d_bra[k] * cfac;
                        for x in 0..3 {
                            for y in 0..3 {
                                dd[k][x][y] += cfac * primitive.dd_bra[k][x][y];
                            }
                        }
                        for slot in 0..10 {
                            ddd[k][slot] += cfac * primitive.ddd_bra[k][slot];
                        }
                    }
                }
            }
        }
    }
    (moments, d, dd, ddd)
}

// ---------------------------------------------------------------------------
// Primitive level
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct PrimitiveMomentThirdDerivatives {
    moments: [f64; 10],
    d_bra: [Vec3; 10],
    d_ket: [Vec3; 10],
    dd_bra: [[[f64; 3]; 3]; 10],
    dd_ket: [[[f64; 3]; 3]; 10],
    ddd_bra: [CartesianThird; 10],
    ddd_ket: [CartesianThird; 10],
}

#[derive(Clone, Copy, Debug)]
enum CenterDerivative {
    Bra,
    Ket,
}

/// `d^n I / dC^n` for `n = 0..=3` on each centre; `bra[0] == ket[0]` is the
/// undifferentiated 1D moment.
#[derive(Clone, Copy, Debug)]
struct AxisThirdDerivatives {
    bra: [f64; 4],
    ket: [f64; 4],
}

impl AxisThirdDerivatives {
    #[inline]
    fn order(&self, n: usize, center: CenterDerivative) -> f64 {
        match center {
            CenterDerivative::Bra => self.bra[n],
            CenterDerivative::Ket => self.ket[n],
        }
    }
}

fn primitive_moments_third_derivatives_up_to_quadrupole(
    pa: CartesianPower,
    pb: CartesianPower,
    alpha: f64,
    beta: f64,
    ca: Vec3,
    cb: Vec3,
) -> PrimitiveMomentThirdDerivatives {
    // Three bra ladder steps reach i + 3; the ket carries up to two moment
    // powers on top of its three ladder steps.
    let max_ix = pa.x + 3;
    let max_iy = pa.y + 3;
    let max_iz = pa.z + 3;
    let max_jx = pb.x + 5;
    let max_jy = pb.y + 5;
    let max_jz = pb.z + 5;
    let mx = moment_1d_table(max_ix, max_jx, alpha, beta, ca.x, cb.x);
    let my = moment_1d_table(max_iy, max_jy, alpha, beta, ca.y, cb.y);
    let mz = moment_1d_table(max_iz, max_jz, alpha, beta, ca.z, cb.z);

    let mut out = PrimitiveMomentThirdDerivatives {
        moments: [0.0; 10],
        d_bra: [Vec3::zero(); 10],
        d_ket: [Vec3::zero(); 10],
        dd_bra: [[[0.0; 3]; 3]; 10],
        dd_ket: [[[0.0; 3]; 3]; 10],
        ddd_bra: [[0.0; 10]; 10],
        ddd_ket: [[0.0; 10]; 10],
    };

    for (k, extra) in MOMENT_EXTRAS.iter().enumerate() {
        let axes = [
            axis_third_derivatives(&mx, max_jx, pa.x, pb.x + extra[0], alpha, beta),
            axis_third_derivatives(&my, max_jy, pa.y, pb.y + extra[1], alpha, beta),
            axis_third_derivatives(&mz, max_jz, pa.z, pb.z + extra[2], alpha, beta),
        ];

        out.moments[k] = axes[0].bra[0] * axes[1].bra[0] * axes[2].bra[0];

        out.d_bra[k] = Vec3::new(
            first_product(&axes, 0, CenterDerivative::Bra),
            first_product(&axes, 1, CenterDerivative::Bra),
            first_product(&axes, 2, CenterDerivative::Bra),
        );
        out.d_ket[k] = Vec3::new(
            first_product(&axes, 0, CenterDerivative::Ket),
            first_product(&axes, 1, CenterDerivative::Ket),
            first_product(&axes, 2, CenterDerivative::Ket),
        );

        for x in 0..3 {
            for y in 0..3 {
                out.dd_bra[k][x][y] = second_product(&axes, x, y, CenterDerivative::Bra);
                out.dd_ket[k][x][y] = second_product(&axes, x, y, CenterDerivative::Ket);
            }
        }

        for x in 0..3 {
            for y in x..3 {
                for z in y..3 {
                    let slot = cart3_index(x, y, z);
                    out.ddd_bra[k][slot] = third_product(&axes, x, y, z, CenterDerivative::Bra);
                    out.ddd_ket[k][slot] = third_product(&axes, x, y, z, CenterDerivative::Ket);
                }
            }
        }
    }
    out
}

/// Product of the three 1D factors with the differentiation orders given by
/// `counts`. All derivatives act on the same centre, which is what
/// translation invariance leaves independent.
#[inline]
fn product_of_orders(
    axes: &[AxisThirdDerivatives; 3],
    counts: [usize; 3],
    center: CenterDerivative,
) -> f64 {
    axes[0].order(counts[0], center)
        * axes[1].order(counts[1], center)
        * axes[2].order(counts[2], center)
}

#[inline]
fn first_product(axes: &[AxisThirdDerivatives; 3], axis: usize, center: CenterDerivative) -> f64 {
    let mut counts = [0usize; 3];
    counts[axis] += 1;
    product_of_orders(axes, counts, center)
}

#[inline]
fn second_product(
    axes: &[AxisThirdDerivatives; 3],
    lhs_axis: usize,
    rhs_axis: usize,
    center: CenterDerivative,
) -> f64 {
    let mut counts = [0usize; 3];
    counts[lhs_axis] += 1;
    counts[rhs_axis] += 1;
    product_of_orders(axes, counts, center)
}

/// Mirrors `second_product` one order up: the Cartesian third derivative of a
/// separable 1D product is the product of per-axis derivatives whose orders are
/// the multiplicities of that axis among `(a, b, c)`.
#[inline]
fn third_product(
    axes: &[AxisThirdDerivatives; 3],
    a: usize,
    b: usize,
    c: usize,
    center: CenterDerivative,
) -> f64 {
    let mut counts = [0usize; 3];
    counts[a] += 1;
    counts[b] += 1;
    counts[c] += 1;
    product_of_orders(axes, counts, center)
}

// ---------------------------------------------------------------------------
// Obara-Saika centre-derivative ladder
// ---------------------------------------------------------------------------

/// Offsets reachable in three ladder steps: `-3 ..= 3`.
const LADDER_SPAN: usize = 7;
const LADDER_ZERO: usize = 3;

/// A linear combination `sum_o coeff[o] * I(l + o)` in the angular power of one
/// centre. Applying [`Ladder::step`] differentiates once with respect to that
/// centre's coordinate via `d/dC I(l) = 2 zeta I(l + 1) - l I(l - 1)`.
///
/// Building the ladder by repeated application of the rule keeps the
/// third-order coefficients free of hand algebra.
#[derive(Clone, Copy, Debug)]
struct Ladder {
    coeff: [f64; LADDER_SPAN],
}

impl Ladder {
    fn identity() -> Self {
        let mut coeff = [0.0; LADDER_SPAN];
        coeff[LADDER_ZERO] = 1.0;
        Self { coeff }
    }

    fn step(&self, l_base: isize, zeta: f64) -> Self {
        let mut coeff = [0.0; LADDER_SPAN];
        for (slot, &c) in self.coeff.iter().enumerate() {
            if c == 0.0 {
                continue;
            }
            let offset = slot as isize - LADDER_ZERO as isize;
            debug_assert!(slot + 1 < LADDER_SPAN, "ladder raised past its span");
            coeff[slot + 1] += 2.0 * zeta * c;
            // Only strictly positive angular momentum lowers; `l` can never go
            // negative because a lowering step already requires `l >= 1`.
            let l = l_base + offset;
            if l > 0 {
                debug_assert!(slot >= 1, "ladder lowered past its span");
                coeff[slot - 1] -= (l as f64) * c;
            }
        }
        Self { coeff }
    }

    fn eval<F: Fn(isize) -> f64>(&self, get: F) -> f64 {
        let mut sum = 0.0;
        for (slot, &c) in self.coeff.iter().enumerate() {
            if c == 0.0 {
                continue;
            }
            sum += c * get(slot as isize - LADDER_ZERO as isize);
        }
        sum
    }
}

fn axis_third_derivatives(
    table: &[f64],
    max_j: usize,
    i: usize,
    j: usize,
    alpha: f64,
    beta: f64,
) -> AxisThirdDerivatives {
    let get = |ii: isize, jj: isize| -> f64 {
        if ii < 0 || jj < 0 {
            0.0
        } else {
            moment_1d_get(table, max_j, ii as usize, jj as usize)
        }
    };
    let (i_s, j_s) = (i as isize, j as isize);
    let value = get(i_s, j_s);
    let mut bra = [0.0_f64; 4];
    let mut ket = [0.0_f64; 4];
    bra[0] = value;
    ket[0] = value;
    let mut lb = Ladder::identity();
    let mut lk = Ladder::identity();
    for n in 1..4 {
        lb = lb.step(i_s, alpha);
        lk = lk.step(j_s, beta);
        bra[n] = lb.eval(|off| get(i_s + off, j_s));
        ket[n] = lk.eval(|off| get(i_s, j_s + off));
    }
    AxisThirdDerivatives { bra, ket }
}

// ---------------------------------------------------------------------------
// 1D moment primitives
//
// Duplicated from `integrals` (private there, and `integrals.rs` is untouched).
// `moments_agree_with_the_integrals_module` pins this copy against the original.
// ---------------------------------------------------------------------------

fn moment_1d_table(max_i: usize, max_j: usize, alpha: f64, beta: f64, a: f64, b: f64) -> Vec<f64> {
    let mut out = vec![0.0_f64; (max_i + 1) * (max_j + 1)];
    for i in 0..=max_i {
        for j in 0..=max_j {
            out[i * (max_j + 1) + j] = moment_1d(i, j, alpha, beta, a, b);
        }
    }
    out
}

#[inline]
fn moment_1d_get(table: &[f64], max_j: usize, i: usize, j: usize) -> f64 {
    table[i * (max_j + 1) + j]
}

fn moment_1d(ia: usize, jb_total: usize, alpha: f64, beta: f64, a: f64, b: f64) -> f64 {
    let p = alpha + beta;
    let product_center = (alpha * a + beta * b) / p;
    let pa = product_center - a;
    let pb = product_center - b;
    let kab = (-alpha * beta / p * (a - b) * (a - b)).exp();
    let mut sum = 0.0;
    for u in 0..=ia {
        let ca = binom(ia, u) * pa.powi((ia - u) as i32);
        for v in 0..=jb_total {
            let cb = binom(jb_total, v) * pb.powi((jb_total - v) as i32);
            sum += ca * cb * even_gaussian_moment(u + v, p);
        }
    }
    kab * sum
}

fn even_gaussian_moment(n: usize, p: f64) -> f64 {
    if n % 2 == 1 {
        return 0.0;
    }
    if n == 0 {
        return (PI / p).sqrt();
    }
    let m = n / 2;
    odd_double_factorial(2 * m - 1) * PI.sqrt() / (2.0_f64.powi(m as i32) * p.powf(m as f64 + 0.5))
}

fn odd_double_factorial(n: usize) -> f64 {
    if n == 0 || n == 1 {
        return 1.0;
    }
    let mut prod = 1.0;
    let mut k = n;
    while k > 1 {
        prod *= k as f64;
        k -= 2;
    }
    prod
}

fn binom(n: usize, k: usize) -> f64 {
    if k > n {
        return 0.0;
    }
    let k = k.min(n - k);
    let mut out = 1.0;
    for i in 0..k {
        out *= (n - i) as f64 / (i + 1) as f64;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::basis::CartesianComponent;
    use crate::integrals::contracted_pair_with_second_derivatives;
    use crate::params::AngularMomentum;
    use crate::sto::PrimitiveGaussian;

    /// Exponent grid shared by every shell-pair test below.
    const EXPONENTS: [(f64, f64); 4] = [(0.8, 1.1), (0.35, 0.35), (2.4, 0.42), (1.7, 3.1)];

    fn ao(
        angular: AngularMomentum,
        components: Vec<CartesianComponent>,
        primitives: Vec<PrimitiveGaussian>,
    ) -> AOBasisFunction {
        AOBasisFunction {
            atom_index: 0,
            z: 6,
            shell_index: 0,
            shell_param_index: 0,
            shell_label: "test".to_string(),
            angular,
            cart_label: "t",
            components,
            hdiag_ev: 0.0,
            hdiag_ha: 0.0,
            slater: 1.0,
            principal_n: 2,
            nprim: primitives.len(),
            reference_occ: 0.0,
            is_valence: true,
            poly_raw: None,
            kcn_raw: None,
            lpar_raw: None,
            primitives,
        }
    }

    /// s, p_x, and a contracted d_xy-like function with two primitives and two
    /// Cartesian components, so contraction over both loops is exercised.
    fn shell(kind: &str, exponents: &[(f64, f64)]) -> AOBasisFunction {
        let primitives = exponents
            .iter()
            .map(|&(exponent, coefficient)| PrimitiveGaussian {
                exponent,
                coefficient,
            })
            .collect::<Vec<_>>();
        match kind {
            "s" => ao(
                AngularMomentum::S,
                vec![CartesianComponent::new(CartesianPower::new(0, 0, 0), 1.0)],
                primitives,
            ),
            "p" => ao(
                AngularMomentum::P,
                vec![CartesianComponent::new(CartesianPower::new(1, 0, 0), 1.0)],
                primitives,
            ),
            "d" => ao(
                AngularMomentum::D,
                vec![
                    CartesianComponent::new(CartesianPower::new(1, 1, 0), 0.7),
                    CartesianComponent::new(CartesianPower::new(0, 0, 2), -0.4),
                ],
                primitives,
            ),
            _ => panic!("unknown shell kind"),
        }
    }

    fn pair_for(kind_a: &str, kind_b: &str, alpha: f64, beta: f64) -> (AOBasisFunction, AOBasisFunction) {
        (
            shell(kind_a, &[(alpha, 0.6), (alpha * 2.3, 0.31)]),
            shell(kind_b, &[(beta, 0.45), (beta * 1.7, -0.22)]),
        )
    }

    fn shifted(mut v: Vec3, axis: usize, delta: f64) -> Vec3 {
        match axis {
            0 => v.x += delta,
            1 => v.y += delta,
            2 => v.z += delta,
            _ => panic!("axis out of range"),
        }
        v
    }

    fn component(v: Vec3, axis: usize) -> f64 {
        match axis {
            0 => v.x,
            1 => v.y,
            2 => v.z,
            _ => panic!("axis out of range"),
        }
    }

    const CA: Vec3 = Vec3::new(-0.24, 0.13, 0.31);
    const CB: Vec3 = Vec3::new(0.42, -0.35, 0.18);

    /// The duplicated 1D recursion must reproduce the `integrals` module value
    /// and gradient paths exactly, otherwise every derivative above is built on
    /// a different integral.
    #[test]
    fn moments_agree_with_the_integrals_module() {
        for kind_a in ["s", "p", "d"] {
            for kind_b in ["s", "p", "d"] {
                for &(alpha, beta) in EXPONENTS.iter() {
                    let (a, b) = pair_for(kind_a, kind_b, alpha, beta);
                    let (m, d, dd, _) = contracted_pair_with_third_derivatives(&a, &b, CA, CB);
                    let reference = contracted_pair_with_second_derivatives(&a, &b, CA, CB);
                    for k in 0..10 {
                        assert!(
                            (m[k] - reference.moments[k]).abs() < 1.0e-13,
                            "{kind_a}{kind_b} moment {k}: {} vs {}",
                            m[k],
                            reference.moments[k]
                        );
                        assert!(
                            (d[k] - reference.d_bra[k]).norm() < 1.0e-12,
                            "{kind_a}{kind_b} d_bra {k}"
                        );
                        for x in 0..3 {
                            for y in 0..3 {
                                assert!(
                                    (dd[k][x][y] - reference.h_bra_bra[k][x][y]).abs() < 1.0e-11,
                                    "{kind_a}{kind_b} dd[{k}][{x}][{y}]: {} vs {}",
                                    dd[k][x][y],
                                    reference.h_bra_bra[k][x][y]
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    /// Pins the bra/ket convention documented at the top of this module against
    /// the existing second-derivative code, which computes the three blocks
    /// independently.
    #[test]
    fn existing_second_derivatives_obey_translation_invariance() {
        let mut max_first = 0.0_f64;
        let mut max_mixed = 0.0_f64;
        let mut max_ket = 0.0_f64;
        for kind_a in ["s", "p", "d"] {
            for kind_b in ["s", "p", "d"] {
                for &(alpha, beta) in EXPONENTS.iter() {
                    let (a, b) = pair_for(kind_a, kind_b, alpha, beta);
                    let r = contracted_pair_with_second_derivatives(&a, &b, CA, CB);
                    for k in 0..10 {
                        max_first = max_first.max((r.d_bra[k] + r.d_ket[k]).norm());
                        for x in 0..3 {
                            for y in 0..3 {
                                max_mixed = max_mixed
                                    .max((r.h_bra_ket[k][x][y] + r.h_bra_bra[k][x][y]).abs());
                                max_ket = max_ket
                                    .max((r.h_ket_ket[k][x][y] - r.h_bra_bra[k][x][y]).abs());
                            }
                        }
                    }
                }
            }
        }
        println!(
            "existing 2nd-deriv integrals: |d_bra+d_ket| {max_first:.2e}, \
             |h_bra_ket+h_bra_bra| {max_mixed:.2e}, |h_ket_ket-h_bra_bra| {max_ket:.2e}"
        );
        assert!(max_first < 1.0e-12, "d_bra + d_ket: {max_first:.3e}");
        assert!(
            max_mixed < 1.0e-12,
            "h_bra_ket + h_bra_bra: {max_mixed:.3e}"
        );
        assert!(max_ket < 1.0e-12, "h_ket_ket - h_bra_bra: {max_ket:.3e}");
    }

    #[test]
    fn third_derivatives_match_finite_difference_of_the_second() {
        let h = 1.0e-5;
        let mut max_err = 0.0_f64;
        for kind_a in ["s", "p", "d"] {
            for kind_b in ["s", "p", "d"] {
                let mut pair_err = 0.0_f64;
                for &(alpha, beta) in EXPONENTS.iter() {
                    let (a, b) = pair_for(kind_a, kind_b, alpha, beta);
                    let (_, _, _, ddd) = contracted_pair_with_third_derivatives(&a, &b, CA, CB);
                    for c in 0..3 {
                        let plus = contracted_pair_with_second_derivatives(
                            &a,
                            &b,
                            shifted(CA, c, h),
                            CB,
                        );
                        let minus = contracted_pair_with_second_derivatives(
                            &a,
                            &b,
                            shifted(CA, c, -h),
                            CB,
                        );
                        for k in 0..10 {
                            for x in 0..3 {
                                for y in 0..3 {
                                    let fd = (plus.h_bra_bra[k][x][y] - minus.h_bra_bra[k][x][y])
                                        / (2.0 * h);
                                    let got = ddd[k][cart3_index(x, y, c)];
                                    let err = (got - fd).abs();
                                    assert!(
                                        err < 1.0e-9 * (1.0 + got.abs()),
                                        "{kind_a}{kind_b} a={alpha} b={beta} \
                                         ddd[{k}][{x}{y}{c}] = {got} vs fd {fd} (err {err:.3e})"
                                    );
                                    max_err = max_err.max(err);
                                    pair_err = pair_err.max(err);
                                }
                            }
                        }
                    }
                }
                println!(
                    "integrals ddd vs fd(dd) {kind_a}{kind_b} shell pair: max abs err {pair_err:.2e}"
                );
            }
        }
        println!("integrals ddd vs fd(dd) over all shell pairs / exponent grid: {max_err:.2e}");
    }

    #[test]
    fn second_derivatives_match_finite_difference_of_the_first() {
        use crate::integrals::contracted_pair_with_derivatives;
        let h = 1.0e-5;
        for kind_a in ["s", "p", "d"] {
            for kind_b in ["s", "p", "d"] {
                for &(alpha, beta) in EXPONENTS.iter() {
                    let (a, b) = pair_for(kind_a, kind_b, alpha, beta);
                    let (_, _, dd, _) = contracted_pair_with_third_derivatives(&a, &b, CA, CB);
                    for y in 0..3 {
                        let (_, plus, _) =
                            contracted_pair_with_derivatives(&a, &b, shifted(CA, y, h), CB);
                        let (_, minus, _) =
                            contracted_pair_with_derivatives(&a, &b, shifted(CA, y, -h), CB);
                        for k in 0..10 {
                            for x in 0..3 {
                                let fd = (component(plus[k], x) - component(minus[k], x))
                                    / (2.0 * h);
                                assert!(
                                    (dd[k][x][y] - fd).abs() < 1.0e-9 * (1.0 + dd[k][x][y].abs()),
                                    "{kind_a}{kind_b} dd[{k}][{x}][{y}] = {} vs fd {fd}",
                                    dd[k][x][y]
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    /// The bra and ket ladders share no arithmetic (different exponent,
    /// different angular power, different table axis), so a vanishing sum at
    /// every order is a strong independent check of both.
    #[test]
    fn bra_and_ket_derivative_sums_vanish() {
        let mut max_first = 0.0_f64;
        let mut max_second = 0.0_f64;
        let mut max_third = 0.0_f64;
        for powers_a in [
            CartesianPower::new(0, 0, 0),
            CartesianPower::new(1, 0, 0),
            CartesianPower::new(0, 2, 0),
            CartesianPower::new(1, 1, 1),
        ] {
            for powers_b in [
                CartesianPower::new(0, 0, 0),
                CartesianPower::new(0, 1, 0),
                CartesianPower::new(2, 0, 0),
                CartesianPower::new(1, 0, 1),
            ] {
                for &(alpha, beta) in EXPONENTS.iter() {
                    let p = primitive_moments_third_derivatives_up_to_quadrupole(
                        powers_a, powers_b, alpha, beta, CA, CB,
                    );
                    let scale = p
                        .moments
                        .iter()
                        .fold(0.0_f64, |acc, v| acc.max(v.abs()))
                        .max(1.0);
                    for k in 0..10 {
                        max_first =
                            max_first.max((p.d_bra[k] + p.d_ket[k]).norm() / scale);
                        for x in 0..3 {
                            for y in 0..3 {
                                // Even order: the two agree rather than cancel.
                                max_second = max_second
                                    .max((p.dd_bra[k][x][y] - p.dd_ket[k][x][y]).abs() / scale);
                            }
                        }
                        for slot in 0..10 {
                            max_third = max_third
                                .max((p.ddd_bra[k][slot] + p.ddd_ket[k][slot]).abs() / scale);
                        }
                    }
                }
            }
        }
        println!(
            "integrals translation invariance (scaled): d1 {max_first:.2e}, \
             d2 {max_second:.2e}, d3 {max_third:.2e}"
        );
        assert!(max_first < 1.0e-12, "first order sum: {max_first:.3e}");
        assert!(max_second < 1.0e-12, "second order match: {max_second:.3e}");
        assert!(max_third < 1.0e-12, "third order sum: {max_third:.3e}");
    }

    #[test]
    fn ladder_reproduces_the_hand_derived_first_and_second_order_coefficients() {
        // d/dA I(i) = 2a I(i+1) - i I(i-1)
        // d2/dA2 I(i) = 4a^2 I(i+2) - 2a(2i+1) I(i) + i(i-1) I(i-2)
        let alpha = 1.37_f64;
        for i in 0..4usize {
            let l = i as isize;
            let first = Ladder::identity().step(l, alpha);
            let second = first.step(l, alpha);
            let pick = |lad: &Ladder, off: isize| lad.coeff[(off + LADDER_ZERO as isize) as usize];
            assert!((pick(&first, 1) - 2.0 * alpha).abs() < 1.0e-14);
            assert!((pick(&first, -1) + i as f64).abs() < 1.0e-14);
            assert!((pick(&second, 2) - 4.0 * alpha * alpha).abs() < 1.0e-13);
            assert!(
                (pick(&second, 0) + 2.0 * alpha * (2.0 * i as f64 + 1.0)).abs() < 1.0e-13,
                "i={i}: {} vs {}",
                pick(&second, 0),
                -2.0 * alpha * (2.0 * i as f64 + 1.0)
            );
            let expect_low = (i as f64) * (i as f64 - 1.0);
            assert!((pick(&second, -2) - expect_low).abs() < 1.0e-13, "i={i}");
        }
    }

    #[test]
    fn third_tensor_is_symmetric_under_index_permutation() {
        let (a, b) = pair_for("d", "p", 0.9, 1.4);
        let (_, _, _, ddd) = contracted_pair_with_third_derivatives(&a, &b, CA, CB);
        for x in 0..3 {
            for y in 0..3 {
                for z in 0..3 {
                    let slot = cart3_index(x, y, z);
                    for p in [(x, z, y), (y, x, z), (y, z, x), (z, x, y), (z, y, x)] {
                        assert_eq!(slot, cart3_index(p.0, p.1, p.2));
                    }
                    assert!(ddd[0][slot].is_finite());
                }
            }
        }
    }

    #[test]
    fn cartesian_packing_order_is_the_documented_one() {
        let want = [
            (0, 0, 0),
            (0, 0, 1),
            (0, 0, 2),
            (0, 1, 1),
            (0, 1, 2),
            (0, 2, 2),
            (1, 1, 1),
            (1, 1, 2),
            (1, 2, 2),
            (2, 2, 2),
        ];
        for (slot, (a, b, c)) in want.iter().enumerate() {
            assert_eq!(cart3_index(*a, *b, *c), slot);
        }
    }
}
