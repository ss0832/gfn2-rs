// SPDX-License-Identifier: GPL-3.0-or-later
//! **EXPERIMENTAL** third derivatives of the GFN2 `dexp` coordination number
//! that drives the H0 shell prefactors.
//!
//! One order above `coordination::coordination_with_derivatives` and
//! `hessian::d4::coordination_jets`, and deliberately built on the same pair
//! enumeration (`for_each_unique_short_range_pair`), the same covalent radii,
//! and the same septic smoothing switch, so a pair present here is the same
//! image-resolved pair present there.
//!
//! Sign convention, matching [`crate::coordination::CoordinationPairDerivative`]:
//! `r_ij = R_j - R_i` is the stored displacement, and the pair contribution
//! `F(r)` enters both `CN_i` and `CN_j`. A Cartesian derivative index on atom
//! `j` carries `+1` and one on atom `i` carries `-1`, so
//!
//! ```text
//! d^3 F / dR^(p)_a dR^(q)_b dR^(s)_c = s_p s_q s_s * third_cart[abc]
//! ```
//!
//! with `s = +1` for atom `j`, `-1` for atom `i`, and `0` for any other atom.
//! Because the second derivative carries an even number of signs it is
//! sign-independent, but the third derivative is **odd**: getting `r_ij`
//! backwards flips it.
//!
//! Constraint: periodic self-image pairs (`i == j`, non-origin offset) are kept
//! in the list because they carry CN value and strain response, but they have
//! no Cartesian derivative at any order - the atom and its images translate
//! together, so `s_i + s_j = 0` and every Cartesian term cancels identically.

use crate::coordination::CoordinationOptions;
use crate::cutoff::SmoothCutoff;
use crate::data_tables::covalent_radius_d3_bohr;
use crate::error::{Gfn2Error, Result};
use crate::math::Vec3;
use crate::pairlist::for_each_unique_short_range_pair;
use crate::range_separation::radial_to_cartesian_hessian;
use crate::system::PeriodicSystem;

use super::jet3::{third_index, Local3};

/// Mirrors the private constants of [`crate::coordination`]; the `dexp` CN is
/// pinned to the mctc steepness values and is not user tunable.
const DIST_EPS: f64 = 1.0e-12;
const DEXP_KA: f64 = 10.0;
const DEXP_KB: f64 = 20.0;
const DEXP_R_SHIFT_BOHR: f64 = 2.0;
/// Argument clamp of the energy-path counting function. Outside this window the
/// energy path reports a saturated value and a zero derivative; every higher
/// order must be zeroed the same way or the CN response is discontinuous with
/// respect to the gradient code.
const EXP_ARG_CLAMP: f64 = 80.0;

/// Packed slot of the fully symmetric Cartesian triple `(a, b, c)`.
///
/// Ordering is `xxx, xxy, xxz, xyy, xyz, xzz, yyy, yyz, yzz, zzz`; argument
/// order does not matter.
#[inline]
pub fn cart3_index(a: usize, b: usize, c: usize) -> usize {
    third_index(3, a, b, c)
}

/// Pairwise counting-function contribution with all three radial derivatives
/// and the assembled Cartesian tensors.
#[derive(Clone, Copy, Debug)]
pub struct CoordinationPairThirdDerivative {
    pub i: usize,
    pub j: usize,
    /// `R_j - R_i` including the image translation.
    pub r_ij: Vec3,
    pub r: f64,
    pub value: f64,
    pub dcn_dr: f64,
    pub d2cn_dr2: f64,
    pub d3cn_dr3: f64,
    /// `d^2 F / dd_a dd_b` with `d = r_ij`. Sign-independent.
    pub second_cart: [[f64; 3]; 3],
    /// `d^3 F / dd_a dd_b dd_c` with `d = r_ij`, packed by [`cart3_index`].
    pub third_cart: [f64; 10],
    /// Periodic self image: carries CN value and strain response only.
    pub self_image: bool,
}

impl CoordinationPairThirdDerivative {
    /// Cartesian chain sign carried by `atom` for one derivative index.
    #[inline]
    pub fn atom_sign(&self, atom: usize) -> f64 {
        let mut s = 0.0;
        if atom == self.j {
            s += 1.0;
        }
        if atom == self.i {
            s -= 1.0;
        }
        s
    }

    /// `d^3 F / dd_a dd_b dd_c` read from the packed store.
    #[inline]
    pub fn third_cart_at(&self, a: usize, b: usize, c: usize) -> f64 {
        self.third_cart[cart3_index(a, b, c)]
    }
}

/// Parallels [`crate::coordination::CoordinationDerivatives`]: the same `cn`
/// vector and the same pair enumeration, carried up to third order.
#[derive(Clone, Debug)]
pub struct CoordinationThirdDerivatives {
    pub cn: Vec<f64>,
    pub pairs: Vec<CoordinationPairThirdDerivative>,
}

/// Value and the first three radial derivatives of the GFN2 `dexp` counting
/// function, the product of two Fermi switches at `rc` and `rc + 2 a0`.
///
/// Orders zero and one reproduce
/// [`crate::coordination::dexp_count_value_derivative`] bit for bit; order two
/// reproduces the closed form used by `hessian::d4::exp_count_jet`.
pub fn dexp_count_third_derivative(r: f64, rc: f64) -> (f64, f64, f64, f64) {
    let jet = dexp_count_local3(&Local3::<1>::var(0, r), rc);
    (jet.value, jet.grad[0], jet.hess[0][0], jet.third[0][0][0])
}

fn exp_count_local3(r: &Local3<1>, k: f64, r0: f64) -> Local3<1> {
    let raw_arg = -k * (r0 / r.value - 1.0);
    if !(-EXP_ARG_CLAMP..=EXP_ARG_CLAMP).contains(&raw_arg) {
        let arg = raw_arg.clamp(-EXP_ARG_CLAMP, EXP_ARG_CLAMP);
        return Local3::constant(1.0 / (1.0 + arg.exp()));
    }
    // arg(r) = -k (r0 / r - 1) = -k r0 / r + k
    let arg = r.recip().scale(-k * r0).add_const(k);
    arg.exp().add_const(1.0).recip()
}

fn dexp_count_local3(r: &Local3<1>, rc: f64) -> Local3<1> {
    exp_count_local3(r, DEXP_KA, rc).mul(&exp_count_local3(
        r,
        DEXP_KB,
        rc + DEXP_R_SHIFT_BOHR,
    ))
}

/// Septic C3 switch of [`SmoothCutoff`] carried to third order. `base_r` selects
/// the branch exactly as the energy path does, so a pair that the energy path
/// drops is dropped here too.
fn smooth_switch_local3(sw: SmoothCutoff, base_r: f64, r: &Local3<1>) -> Local3<1> {
    if base_r >= sw.cutoff {
        return Local3::constant(0.0);
    }
    if sw.width <= 0.0 || base_r <= sw.cutoff - sw.width {
        return Local3::constant(1.0);
    }
    let t = r.add_const(-(sw.cutoff - sw.width)).scale(1.0 / sw.width);
    let t2 = t.mul(&t);
    let t3 = t2.mul(&t);
    let t4 = t2.mul(&t2);
    let t5 = t4.mul(&t);
    let t6 = t3.mul(&t3);
    let t7 = t6.mul(&t);
    Local3::constant(1.0)
        .sub(&t4.scale(35.0))
        .add(&t5.scale(84.0))
        .sub(&t6.scale(70.0))
        .add(&t7.scale(20.0))
}

/// Map radial derivatives of `f(r)` onto the Cartesian third-derivative tensor
/// `d^3 f / dd_a dd_b dd_c`, packed by [`cart3_index`].
///
/// With `u = d / r` and `P_ab = delta_ab - u_a u_b`,
///
/// ```text
/// f_abc = f''' u_a u_b u_c + (f''/r - f'/r^2) (P_ab u_c + P_ac u_b + P_bc u_a)
/// ```
///
/// This is odd under `d -> -d`, unlike
/// [`radial_to_cartesian_hessian`], so `d` must be the same displacement whose
/// sign convention the caller applies downstream.
pub fn radial_to_cartesian_third(
    d_dr: f64,
    d_drr: f64,
    d_drrr: f64,
    r_vec: Vec3,
    r: f64,
) -> [f64; 10] {
    let mut out = [0.0_f64; 10];
    if r <= 0.0 {
        return out;
    }
    let u = (r_vec / r).to_array();
    let coeff = d_drr / r - d_dr / (r * r);
    for a in 0..3 {
        for b in a..3 {
            for c in b..3 {
                let p = |x: usize, y: usize| -> f64 {
                    let delta = if x == y { 1.0 } else { 0.0 };
                    delta - u[x] * u[y]
                };
                let s = p(a, b) * u[c] + p(a, c) * u[b] + p(b, c) * u[a];
                out[cart3_index(a, b, c)] = d_drrr * u[a] * u[b] * u[c] + coeff * s;
            }
        }
    }
    out
}

/// GFN2 `dexp` coordination numbers with pair-resolved first, second, and third
/// derivatives.
///
/// Pair enumeration, radii, cutoff validation, and the smoothing switch match
/// [`crate::coordination::coordination_with_derivatives`] exactly, so `cn` here
/// equals the energy-path CN.
pub fn cn_third_derivatives(
    system: &PeriodicSystem,
    options: CoordinationOptions,
) -> Result<CoordinationThirdDerivatives> {
    let radii = system
        .atoms
        .iter()
        .map(|atom| covalent_radius_d3_bohr(atom.z))
        .collect::<Result<Vec<_>>>()?;
    cn_third_derivatives_with_radii(system, options, &radii)
}

/// [`cn_third_derivatives`] with caller-supplied per-atom CN radii, so an
/// overlaid model (NN `atom.rcov` head) differentiates the same CN the
/// production energy path evaluates. The plain entry delegates with the table
/// radii.
pub fn cn_third_derivatives_with_radii(
    system: &PeriodicSystem,
    options: CoordinationOptions,
    radii: &[f64],
) -> Result<CoordinationThirdDerivatives> {
    let _profile = crate::profile::scope("third_derivatives.cn_third_derivatives");
    if radii.len() != system.atoms.len() {
        return Err(Gfn2Error::InvalidInput(
            "cn_third_derivatives_with_radii: radii length must match atom count".to_string(),
        ));
    }
    let no_cutoff_molecule =
        system.lattice.is_none() && (options.cutoff <= 0.0 || !options.cutoff.is_finite());
    if (options.cutoff <= 0.0 || !options.cutoff.is_finite()) && !no_cutoff_molecule {
        return Err(Gfn2Error::InvalidInput("coordination cutoff must be positive for periodic systems; use a positive cutoff or a non-periodic molecule with cutoff <= 0 for all-pair CN".to_string()));
    }
    if options.steepness <= 0.0 {
        return Err(Gfn2Error::InvalidInput(
            "coordination steepness must be positive".to_string(),
        ));
    }
    let switch = if no_cutoff_molecule {
        None
    } else {
        Some(SmoothCutoff::new(
            options.cutoff,
            options.smooth_width.max(0.0),
        )?)
    };
    let nat = system.atoms.len();
    let mut cn = vec![0.0; nat];
    let mut pairs = Vec::new();
    for_each_unique_short_range_pair(system, options.cutoff, |pair| {
        let rc = radii[pair.i] + radii[pair.j];
        if rc <= DIST_EPS || pair.r <= DIST_EPS {
            return Ok(());
        }
        let rj = Local3::<1>::var(0, pair.r);
        let raw = dexp_count_local3(&rj, rc);
        let total = match switch {
            Some(s) => {
                let sw = smooth_switch_local3(s, pair.r, &rj);
                if sw.value <= 0.0 {
                    return Ok(());
                }
                sw.mul(&raw)
            }
            None => raw,
        };

        let self_image = pair.i == pair.j;
        let weight = if self_image { 2.0 } else { 1.0 };
        let value = weight * total.value;
        let d1 = weight * total.grad[0];
        let d2 = weight * total.hess[0][0];
        let d3 = weight * total.third[0][0][0];

        if self_image {
            cn[pair.i] += value;
        } else {
            cn[pair.i] += value;
            cn[pair.j] += value;
        }

        pairs.push(CoordinationPairThirdDerivative {
            i: pair.i,
            j: pair.j,
            r_ij: pair.dr,
            r: pair.r,
            value,
            dcn_dr: d1,
            d2cn_dr2: d2,
            d3cn_dr3: d3,
            second_cart: radial_to_cartesian_hessian(d1, d2, pair.dr, pair.r),
            third_cart: radial_to_cartesian_third(d1, d2, d3, pair.dr, pair.r),
            self_image,
        });
        Ok(())
    })?;
    Ok(CoordinationThirdDerivatives { cn, pairs })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::coordination::{coordination_numbers_with_options, dexp_count_value_derivative};
    use crate::lattice::Lattice;
    use crate::math::Mat3;
    use crate::system::{Atom, ANGSTROM_TO_BOHR};

    fn hcn_molecule() -> PeriodicSystem {
        PeriodicSystem::new(
            vec![
                Atom {
                    z: 1,
                    position: Vec3::new(0.0, 0.0, 0.0),
                },
                Atom {
                    z: 6,
                    position: Vec3::new(1.064 * ANGSTROM_TO_BOHR, 0.12, -0.05),
                },
                Atom {
                    z: 7,
                    position: Vec3::new(2.215 * ANGSTROM_TO_BOHR, -0.09, 0.21),
                },
            ],
            None,
        )
    }

    fn periodic_cell() -> PeriodicSystem {
        let lattice = Lattice::new(
            Mat3::from_columns(
                Vec3::new(7.0, 0.0, 0.0),
                Vec3::new(0.0, 7.5, 0.0),
                Vec3::new(0.0, 0.0, 8.0),
            ),
            [true, true, true],
        )
        .unwrap();
        PeriodicSystem::new(
            vec![
                Atom {
                    z: 6,
                    position: Vec3::new(0.31, 0.22, 0.17),
                },
                Atom {
                    z: 1,
                    position: Vec3::new(2.05, 0.41, -0.28),
                },
                Atom {
                    z: 8,
                    position: Vec3::new(0.62, 2.35, 1.04),
                },
            ],
            Some(lattice),
        )
    }

    /// Five-point central derivative, truncation `O(h^4)`. Differencing an
    /// analytic second derivative to check a third needs the extra order: the
    /// three-point error term carries the fifth derivative, which is large for
    /// the steep `kb = 20` Fermi switch.
    fn fd5(m2: f64, m1: f64, p1: f64, p2: f64, h: f64) -> f64 {
        (m2 - 8.0 * m1 + 8.0 * p1 - p2) / (12.0 * h)
    }

    fn molecule_options() -> CoordinationOptions {
        CoordinationOptions {
            cutoff: 30.0,
            smooth_width: 0.0,
            steepness: 16.0,
        }
    }

    fn periodic_options() -> CoordinationOptions {
        CoordinationOptions {
            cutoff: 12.0,
            smooth_width: 0.0,
            steepness: 16.0,
        }
    }

    // ---------------------------------------------------------------- radial

    #[test]
    fn dexp_value_and_first_derivative_match_the_energy_path() {
        for &rc in &[2.6_f64, 3.4, 4.9] {
            for step in 0..24 {
                let r = 1.1 + 0.25 * step as f64;
                let (v, d1, _, _) = dexp_count_third_derivative(r, rc);
                let (rv, rd) = dexp_count_value_derivative(r, rc);
                assert!(
                    (v - rv).abs() < 1.0e-15 && (d1 - rd).abs() < 1.0e-14,
                    "r={r} rc={rc}: value {v} vs {rv}, d1 {d1} vs {rd}"
                );
            }
        }
    }

    /// Closed form of `d^2/dr^2` of a single Fermi switch, transcribed
    /// independently from `hessian::d4::exp_count_jet`. Guards the jet3
    /// composition against an algebra slip at second order, which is the order
    /// the analytic Hessian already depends on.
    fn reference_exp_count_second(k: f64, v: f64, r0: f64) -> f64 {
        let raw_arg = -k * (r0 / v - 1.0);
        if !(-80.0..=80.0).contains(&raw_arg) {
            return 0.0;
        }
        let expterm = raw_arg.exp();
        let denom = 1.0 + expterm;
        let kr0 = k * r0;
        2.0 * kr0 * expterm / (v * v * v * denom * denom)
            - kr0 * kr0 * expterm * (1.0 - expterm) / (v * v * v * v * denom * denom * denom)
    }

    #[test]
    fn single_fermi_switch_second_derivative_matches_hessian_path_closed_form() {
        for &k in &[DEXP_KA, DEXP_KB] {
            for &r0 in &[2.6_f64, 4.9] {
                for step in 0..20 {
                    let r = 1.2 + 0.3 * step as f64;
                    let jet = exp_count_local3(&Local3::<1>::var(0, r), k, r0);
                    let want = reference_exp_count_second(k, r, r0);
                    assert!(
                        (jet.hess[0][0] - want).abs() < 1.0e-12 * (1.0 + want.abs()),
                        "k={k} r0={r0} r={r}: jet3 {} vs reference {want}",
                        jet.hess[0][0]
                    );
                }
            }
        }
    }

    #[test]
    fn dexp_third_derivative_matches_finite_difference_of_the_second() {
        // Five-point stencil: the kb = 20 Fermi switch is steep enough that the
        // three-point rule's O(h^2) truncation dominates the comparison.
        let h = 3.0e-4;
        let mut max_d2 = 0.0_f64;
        let mut max_d3 = 0.0_f64;
        for &rc in &[2.6_f64, 3.4, 4.9] {
            for step in 0..24 {
                let r = 1.3 + 0.25 * step as f64;
                let (_, _, d2, d3) = dexp_count_third_derivative(r, rc);
                let at = |s: f64| dexp_count_third_derivative(r + s, rc);
                let (m2, m1, p1, p2) = (at(-2.0 * h), at(-h), at(h), at(2.0 * h));
                let fd2 = fd5(m2.1, m1.1, p1.1, p2.1, h);
                let fd3 = fd5(m2.2, m1.2, p1.2, p2.2, h);
                max_d2 = max_d2.max((d2 - fd2).abs());
                max_d3 = max_d3.max((d3 - fd3).abs());
            }
        }
        println!("dexp f'' vs fd(f') {max_d2:.2e}; f''' vs fd(f'') {max_d3:.2e}");
        assert!(max_d2 < 1.0e-9, "d2 vs fd(d1): {max_d2:.3e}");
        assert!(max_d3 < 1.0e-9, "d3 vs fd(d2): {max_d3:.3e}");
    }

    #[test]
    fn smooth_switch_third_derivative_matches_finite_difference() {
        let sw = SmoothCutoff::new(6.0, 2.0).unwrap();
        let h = 1.0e-5;
        for step in 0..40 {
            let r = 4.1 + 0.045 * step as f64;
            let at = |x: f64| smooth_switch_local3(sw, r, &Local3::<1>::var(0, x));
            let a = at(r);
            let fd2 = (at(r + h).grad[0] - at(r - h).grad[0]) / (2.0 * h);
            let fd3 = (at(r + h).hess[0][0] - at(r - h).hess[0][0]) / (2.0 * h);
            assert!(
                (a.hess[0][0] - fd2).abs() < 1.0e-8,
                "switch d2 at r={r}: {} vs {fd2}",
                a.hess[0][0]
            );
            assert!(
                (a.third[0][0][0] - fd3).abs() < 1.0e-7,
                "switch d3 at r={r}: {} vs {fd3}",
                a.third[0][0][0]
            );
        }
    }

    // ------------------------------------------------------------- Cartesian

    #[test]
    fn radial_to_cartesian_third_matches_finite_difference_of_the_hessian() {
        // Radial profile f(r) = exp(-0.7 r) + 2/r; the tuple is (f', f'', f''').
        // These three must be mutually consistent or the comparison is
        // meaningless, so they are written out from that single closed form.
        let f = |r: f64| -> (f64, f64, f64) {
            let e = (-0.7 * r).exp();
            (
                -0.7 * e - 2.0 / (r * r),
                0.49 * e + 4.0 / (r * r * r),
                -0.343 * e - 12.0 / (r * r * r * r),
            )
        };
        let h = 3.0e-4;
        let base = Vec3::new(0.83, -1.24, 0.57);
        let mut max_err = 0.0_f64;
        for c in 0..3 {
            let hess_at = |s: f64| {
                let mut v = base;
                match c {
                    0 => v.x += s,
                    1 => v.y += s,
                    _ => v.z += s,
                }
                let r = v.norm();
                let (d1, d2, _) = f(r);
                radial_to_cartesian_hessian(d1, d2, v, r)
            };
            let (m2, m1, p1, p2) = (
                hess_at(-2.0 * h),
                hess_at(-h),
                hess_at(h),
                hess_at(2.0 * h),
            );
            let r = base.norm();
            let (d1, d2, d3) = f(r);
            let third = radial_to_cartesian_third(d1, d2, d3, base, r);
            for a in 0..3 {
                for b in 0..3 {
                    let fd = fd5(m2[a][b], m1[a][b], p1[a][b], p2[a][b], h);
                    max_err = max_err.max((third[cart3_index(a, b, c)] - fd).abs());
                }
            }
        }
        println!("radial_to_cartesian_third vs fd(hessian): {max_err:.2e}");
        assert!(
            max_err < 1.0e-9,
            "cartesian third vs fd(hessian): {max_err:.3e}"
        );
    }

    #[test]
    fn radial_to_cartesian_third_is_odd_under_displacement_reversal() {
        let d = Vec3::new(0.4, -0.9, 1.1);
        let r = d.norm();
        let plus = radial_to_cartesian_third(0.3, -0.7, 1.9, d, r);
        let minus = radial_to_cartesian_third(0.3, -0.7, 1.9, -d, r);
        for slot in 0..10 {
            assert!((plus[slot] + minus[slot]).abs() < 1.0e-14);
        }
        // The second derivative is even, by contrast.
        let hp = radial_to_cartesian_hessian(0.3, -0.7, d, r);
        let hm = radial_to_cartesian_hessian(0.3, -0.7, -d, r);
        for a in 0..3 {
            for b in 0..3 {
                assert!((hp[a][b] - hm[a][b]).abs() < 1.0e-14);
            }
        }
    }

    // ------------------------------------------------------- dense assembly

    fn dense_first(res: &CoordinationThirdDerivatives, nat: usize) -> Vec<Vec<f64>> {
        let ndim = 3 * nat;
        let mut out = vec![vec![0.0; ndim]; nat];
        for p in &res.pairs {
            if p.self_image || p.r <= 0.0 {
                continue;
            }
            let u = (p.r_ij / p.r).to_array();
            for &target in &[p.i, p.j] {
                for atom in [p.i, p.j] {
                    let s = p.atom_sign(atom);
                    for a in 0..3 {
                        out[target][3 * atom + a] += s * p.dcn_dr * u[a];
                    }
                }
            }
        }
        out
    }

    fn dense_second(res: &CoordinationThirdDerivatives, nat: usize) -> Vec<Vec<f64>> {
        let ndim = 3 * nat;
        let mut out = vec![vec![0.0; ndim * ndim]; nat];
        for p in &res.pairs {
            if p.self_image {
                continue;
            }
            for &target in &[p.i, p.j] {
                for pa in [p.i, p.j] {
                    for pb in [p.i, p.j] {
                        let s = p.atom_sign(pa) * p.atom_sign(pb);
                        for a in 0..3 {
                            for b in 0..3 {
                                out[target][(3 * pa + a) * ndim + 3 * pb + b] +=
                                    s * p.second_cart[a][b];
                            }
                        }
                    }
                }
            }
        }
        out
    }

    fn dense_third(res: &CoordinationThirdDerivatives, nat: usize) -> Vec<Vec<f64>> {
        let ndim = 3 * nat;
        let mut out = vec![vec![0.0; ndim * ndim * ndim]; nat];
        for p in &res.pairs {
            if p.self_image {
                continue;
            }
            for &target in &[p.i, p.j] {
                for pa in [p.i, p.j] {
                    for pb in [p.i, p.j] {
                        for pc in [p.i, p.j] {
                            let s = p.atom_sign(pa) * p.atom_sign(pb) * p.atom_sign(pc);
                            for a in 0..3 {
                                for b in 0..3 {
                                    for c in 0..3 {
                                        let idx = (3 * pa + a) * ndim * ndim
                                            + (3 * pb + b) * ndim
                                            + 3 * pc + c;
                                        out[target][idx] += s * p.third_cart_at(a, b, c);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        out
    }

    fn displaced(system: &PeriodicSystem, slot: usize, step: f64) -> PeriodicSystem {
        let mut out = system.clone();
        let atom = slot / 3;
        match slot % 3 {
            0 => out.atoms[atom].position.x += step,
            1 => out.atoms[atom].position.y += step,
            _ => out.atoms[atom].position.z += step,
        }
        out
    }

    #[test]
    fn cn_values_match_the_energy_path() {
        for (system, options) in [
            (hcn_molecule(), molecule_options()),
            (periodic_cell(), periodic_options()),
        ] {
            let mine = cn_third_derivatives(&system, options).unwrap();
            let energy = coordination_numbers_with_options(&system, options).unwrap();
            assert_eq!(mine.cn.len(), energy.len());
            for (a, (&got, &want)) in mine.cn.iter().zip(energy.iter()).enumerate() {
                assert!(
                    (got - want).abs() < 1.0e-13,
                    "CN[{a}] = {got} vs energy path {want}"
                );
            }
        }
    }

    /// Anchor of the finite-difference chain: the analytic first derivative is
    /// checked against the CN values themselves, which are the ground truth.
    #[test]
    fn analytic_first_derivative_matches_finite_difference_of_cn_values() {
        for (label, system, options) in [
            ("HCN molecule", hcn_molecule(), molecule_options()),
            ("periodic cell", periodic_cell(), periodic_options()),
        ] {
            let nat = system.atoms.len();
            let ndim = 3 * nat;
            let res = cn_third_derivatives(&system, options).unwrap();
            let first = dense_first(&res, nat);
            let h = 1.0e-6;
            let mut max_err = 0.0_f64;
            for slot in 0..ndim {
                let cp = coordination_numbers_with_options(&displaced(&system, slot, h), options)
                    .unwrap();
                let cm = coordination_numbers_with_options(&displaced(&system, slot, -h), options)
                    .unwrap();
                for target in 0..nat {
                    let fd = (cp[target] - cm[target]) / (2.0 * h);
                    max_err = max_err.max((first[target][slot] - fd).abs());
                }
            }
            println!("{label}: d1 CN vs fd(CN) {max_err:.2e}");
            assert!(max_err < 1.0e-8, "dCN vs fd(CN): {max_err:.3e}");
        }
    }

    #[test]
    fn analytic_second_derivative_matches_finite_difference_of_the_first() {
        for (label, system, options) in [
            ("HCN molecule", hcn_molecule(), molecule_options()),
            ("periodic cell", periodic_cell(), periodic_options()),
        ] {
            let nat = system.atoms.len();
            let ndim = 3 * nat;
            let res = cn_third_derivatives(&system, options).unwrap();
            let second = dense_second(&res, nat);
            let h = 1.0e-5;
            let mut max_err = 0.0_f64;
            for slot in 0..ndim {
                let fp = dense_first(
                    &cn_third_derivatives(&displaced(&system, slot, h), options).unwrap(),
                    nat,
                );
                let fm = dense_first(
                    &cn_third_derivatives(&displaced(&system, slot, -h), options).unwrap(),
                    nat,
                );
                for target in 0..nat {
                    for a in 0..ndim {
                        let fd = (fp[target][a] - fm[target][a]) / (2.0 * h);
                        max_err = max_err.max((second[target][a * ndim + slot] - fd).abs());
                    }
                }
            }
            println!("{label}: d2 CN vs fd(d1 CN) {max_err:.2e}");
            assert!(max_err < 1.0e-8, "d2CN vs fd(dCN): {max_err:.3e}");
        }
    }

    #[test]
    fn analytic_third_derivative_matches_finite_difference_of_the_second() {
        for (label, system, options) in [
            ("HCN molecule", hcn_molecule(), molecule_options()),
            ("periodic cell", periodic_cell(), periodic_options()),
        ] {
            let nat = system.atoms.len();
            let ndim = 3 * nat;
            let res = cn_third_derivatives(&system, options).unwrap();
            let third = dense_third(&res, nat);
            let h = 1.0e-5;
            let mut max_err = 0.0_f64;
            for slot in 0..ndim {
                let sp = dense_second(
                    &cn_third_derivatives(&displaced(&system, slot, h), options).unwrap(),
                    nat,
                );
                let sm = dense_second(
                    &cn_third_derivatives(&displaced(&system, slot, -h), options).unwrap(),
                    nat,
                );
                for target in 0..nat {
                    for a in 0..ndim {
                        for b in 0..ndim {
                            let fd = (sp[target][a * ndim + b] - sm[target][a * ndim + b])
                                / (2.0 * h);
                            let got = third[target][(a * ndim + b) * ndim + slot];
                            max_err = max_err.max((got - fd).abs());
                        }
                    }
                }
            }
            println!("{label}: d3 CN vs fd(d2 CN) {max_err:.2e}");
            assert!(max_err < 1.0e-8, "d3CN vs fd(d2CN): {max_err:.3e}");
        }
    }

    #[test]
    fn third_derivative_tensor_is_symmetric_and_translation_invariant() {
        for (label, system, options) in [
            ("HCN molecule", hcn_molecule(), molecule_options()),
            ("periodic cell", periodic_cell(), periodic_options()),
        ] {
            let nat = system.atoms.len();
            let ndim = 3 * nat;
            let res = cn_third_derivatives(&system, options).unwrap();
            let third = dense_third(&res, nat);
            let mut max_sym = 0.0_f64;
            let mut max_trans = 0.0_f64;
            let at = |t: &Vec<f64>, a: usize, b: usize, c: usize| t[(a * ndim + b) * ndim + c];
            for target in 0..nat {
                let t = &third[target];
                for a in 0..ndim {
                    for b in 0..ndim {
                        for c in 0..ndim {
                            let v = at(t, a, b, c);
                            for p in [
                                (a, c, b),
                                (b, a, c),
                                (b, c, a),
                                (c, a, b),
                                (c, b, a),
                            ] {
                                max_sym = max_sym.max((v - at(t, p.0, p.1, p.2)).abs());
                            }
                        }
                    }
                }
                // Contracting any index with a uniform translation must vanish.
                for axis in 0..3 {
                    for b in 0..ndim {
                        for c in 0..ndim {
                            let mut sum = 0.0;
                            for atom in 0..nat {
                                sum += at(t, 3 * atom + axis, b, c);
                            }
                            max_trans = max_trans.max(sum.abs());
                        }
                    }
                }
            }
            println!(
                "{label}: d3 CN permutation symmetry {max_sym:.2e}, \
                 translation sum rule {max_trans:.2e}"
            );
            assert!(max_sym < 1.0e-12, "d3CN not symmetric: {max_sym:.3e}");
            assert!(
                max_trans < 1.0e-10,
                "d3CN translation sum rule: {max_trans:.3e}"
            );
        }
    }

    #[test]
    fn pair_enumeration_matches_the_energy_path() {
        use crate::coordination::coordination_with_derivatives;
        for (system, options) in [
            (hcn_molecule(), molecule_options()),
            (periodic_cell(), periodic_options()),
        ] {
            let mine = cn_third_derivatives(&system, options).unwrap();
            let energy = coordination_with_derivatives(&system, options).unwrap();
            assert_eq!(
                mine.pairs.len(),
                energy.pairs.len(),
                "pair count differs from the energy path"
            );
            for (a, b) in mine.pairs.iter().zip(energy.pairs.iter()) {
                assert_eq!((a.i, a.j), (b.i, b.j));
                assert!((a.r_ij - b.r_ij).norm() < 1.0e-14);
                assert!((a.value - b.value).abs() < 1.0e-14);
                assert!(
                    (a.dcn_dr - b.dcn_dr).abs() < 1.0e-13,
                    "pair ({},{}) dcn_dr {} vs {}",
                    a.i,
                    a.j,
                    a.dcn_dr,
                    b.dcn_dr
                );
            }
        }
    }

    #[test]
    fn self_image_pairs_carry_value_but_no_cartesian_response() {
        // A cell short enough that every atom sees its own images.
        let lattice = Lattice::new(
            Mat3::from_columns(
                Vec3::new(4.2, 0.0, 0.0),
                Vec3::new(0.0, 4.2, 0.0),
                Vec3::new(0.0, 0.0, 4.2),
            ),
            [true, true, true],
        )
        .unwrap();
        let system = PeriodicSystem::new(
            vec![Atom {
                z: 6,
                position: Vec3::new(0.1, 0.2, 0.3),
            }],
            Some(lattice),
        );
        let options = CoordinationOptions {
            cutoff: 9.0,
            smooth_width: 0.0,
            steepness: 16.0,
        };
        let res = cn_third_derivatives(&system, options).unwrap();
        let self_images = res.pairs.iter().filter(|p| p.self_image).count();
        assert!(self_images > 0, "expected periodic self-image pairs");
        for p in res.pairs.iter().filter(|p| p.self_image) {
            assert_eq!(p.atom_sign(p.i), 0.0);
        }
        assert!(res.cn[0] > 0.0);
    }
}
