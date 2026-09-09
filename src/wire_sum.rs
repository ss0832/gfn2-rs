// SPDX-License-Identifier: GPL-3.0-or-later
//! Exact Coulomb lattice sum for a cell that is periodic along a SINGLE axis.
//!
//! # Why this is not an Ewald sum
//!
//! The 3D Ewald split works because the smooth part of `1/r`, summed over the
//! images, Poisson-transforms into a Gaussian-damped reciprocal sum.  Do the
//! same with one periodic direction and the reciprocal term becomes
//!
//! ```text
//!   I(k, rho; alpha) = integral_0^alpha (ds/s) exp(-s^2 rho^2 - k^2/(4 s^2))
//! ```
//!
//! an *incomplete* Bessel function: no closed form, and its power series in
//! `rho^2` alternates with terms of size `(k rho/2)^{2p}/p!`, so it loses every
//! digit exactly where a wire needs it (`k rho` of order ten).  That is the
//! reason there was no 1D Ewald here.
//!
//! # What this module does instead
//!
//! It does not split.  Taking `alpha -> infinity` removes the incompleteness
//! and leaves the *complete* Bessel function, which is a standard one.  So the
//! full lattice sum is evaluated directly.  For a period `L` along the unit
//! vector `ahat`, a pair separated by `d` with `z = d . ahat` and `rho` the
//! transverse distance, define
//!
//! ```text
//!   psi(rho, z) = lim_{N->inf} [ sum_{|n|<=N} 1/|d + n L ahat| - (2/L) ln N ]
//! ```
//!
//! The subtraction is forced: every individual term of a 1D Coulomb sum
//! diverges logarithmically.  What it subtracts is one constant, the same for
//! every pair, so it contributes `(1/2) C (sum_i q_i)^2` to the energy and
//! cancels exactly for a neutral cell.  A charged wire has no finite Coulomb
//! energy at all and is refused by the caller rather than papered over.
//!
//! Two expansions cover every geometry, and they overlap:
//!
//! * **Near** (`r = |d| <= 0.7 L`, after folding `z` into `[-L/2, L/2]`).
//!   Expanding each image in Legendre polynomials and summing over `n` turns
//!   the image index into the Riemann zeta function; the odd orders cancel
//!   between `+n` and `-n`:
//!
//!   ```text
//!     psi = 1/r + 2 gamma/L + (2/L) sum_{k=2,4,6,...} zeta(k+1) P_k(z/r) (r/L)^k
//!   ```
//!
//! * **Far** (`r > 0.7 L`, which forces `rho > 0.489 L`).  Poisson summation
//!   along the wire, with `int e^{-iku}/sqrt(rho^2+u^2) du = 2 K_0(|k| rho)`:
//!
//!   ```text
//!     psi = (2/L) ln(2L/rho) + (4/L) sum_{m>=1} K_0(2 pi m rho/L) cos(2 pi m z/L)
//!   ```
//!
//! The switch is placed so that both are converging fast where they meet: at
//! `r = 0.7 L` the near series decays like `0.7^k` and the far series like
//! `exp(-3.08 m)`.  `near_and_far_expansions_agree_across_the_whole_overlap`
//! pins that they describe the same function, which is the one test that would
//! catch a wrong additive constant in either.
//!
//! # Verification
//!
//! Every piece is checked against something that was not used to build it:
//! `K_0`/`K_1` against the Wronskian `I_0 K_1 + I_1 K_0 = 1/x`, zeta against
//! closed forms, the near expansion against `psi(0, L/2) = (2/L)(gamma + 2 ln 2)`
//! derived from the digamma function, and the whole thing against a
//! brute-force sum over a million images and against the exact 1D Madelung
//! constant `2 ln 2`.

use crate::error::{Gfn2Error, Result};
use std::f64::consts::PI;
use std::sync::OnceLock;

/// Euler-Mascheroni constant.
pub const EULER_GAMMA: f64 = 0.577_215_664_901_532_9;

/// Below `r <= NEAR_RADIUS_FRACTION * L` the near expansion is used.
///
/// This also fixes the far branch's worst case: with `|z| <= L/2` after
/// folding, `r > 0.7 L` implies `rho^2 > (0.49 - 0.25) L^2`, so the far branch
/// never sees `rho/L` below `0.4898`.  Both series are then bounded, which is
/// what makes the term caps below safe rather than hopeful.
const NEAR_RADIUS_FRACTION: f64 = 0.7;

/// Highest Legendre order the near expansion will take.  At the switch radius
/// the terms fall like `0.7^k`, so `1e-17` is reached by `k = 110`; the cap is
/// generous and its exhaustion is reported rather than ignored.
const NEAR_MAX_ORDER: usize = 400;

/// Highest Fourier order the far expansion will take.  At the switch radius
/// `K_0(3.078 m)` reaches `1e-18` by `m = 14`.
const FAR_MAX_ORDER: usize = 512;

/// Absolute term size, in units of `1/L`, below which a series is truncated.
const SERIES_TOL: f64 = 1.0e-18;

/// Distances below this are treated as coincident sites.
const DIST_EPS: f64 = 1.0e-12;

/// `psi` and the derivatives the forces and the stress need.
///
/// The radial derivative is returned already divided by `rho`.  That is not a
/// convenience: `d psi/d rho` vanishes linearly on the wire axis, and every
/// caller wants the quotient (it multiplies the transverse displacement
/// vector), so forming and then dividing by a `rho` that may be exactly zero
/// would introduce a singularity the function does not have.
#[derive(Clone, Copy, Debug)]
pub struct WirePotential {
    /// The regularized lattice sum `psi(rho, z)`.
    pub psi: f64,
    /// `(d psi / d rho) / rho`, finite everywhere including on the axis.
    pub dpsi_drho_over_rho: f64,
    /// `d psi / d z`.
    pub dpsi_dz: f64,
    /// `d psi / d L` at fixed `rho`, `z`.
    ///
    /// Obtained from Euler's theorem rather than by differentiating the
    /// series: `psi` is homogeneous of degree -1 in `(rho, z, L)` jointly, so
    /// `L psi_L = -psi - rho psi_rho - z psi_z` exactly.
    /// `wire_potential_is_homogeneous_of_degree_minus_one` checks the premise
    /// against finite differences.
    ///
    /// Unlike `psi` and the other two derivatives, this one is NOT periodic in
    /// `z`: differentiating `psi(z + L, L) = psi(z, L)` with respect to `L`
    /// gives `psi_L(z + L) = psi_L(z) - psi_z`.  Stretching the cell at a fixed
    /// Cartesian separation moves the images, and how much it moves them
    /// depends on which image you are looking at.  So the UNFOLDED `z` enters
    /// here, and `stretching_the_cell_shifts_the_period_derivative` pins it.
    pub dpsi_dl: f64,
}

/// The lattice sum for a pair of DISTINCT sites, including the `n = 0` image.
///
/// `l` is the period, `rho >= 0` the transverse separation and `z` the axial
/// separation; `z` need not be folded into the cell, and the result is exactly
/// periodic in it.
pub fn wire_potential(l: f64, rho: f64, z: f64) -> Result<WirePotential> {
    if !(l > 0.0) || !l.is_finite() {
        return Err(Gfn2Error::InvalidInput(format!(
            "wire lattice sum needs a positive finite period, got {l}"
        )));
    }
    if rho < 0.0 || !rho.is_finite() || !z.is_finite() {
        return Err(Gfn2Error::InvalidInput(format!(
            "wire lattice sum got a non-finite geometry: rho = {rho}, z = {z}"
        )));
    }
    // Fold onto the nearest image.  psi is periodic in z, so this changes
    // nothing except which term of the sum is the largest, and it is what puts
    // the near expansion inside its radius of convergence.
    let zf = z - l * (z / l).round();
    let r2 = rho * rho + zf * zf;
    let r = r2.sqrt();
    if r <= DIST_EPS {
        return Err(Gfn2Error::InvalidInput(
            "wire lattice sum got two sites at the same position; the pair term is \
             infinite and the caller must exclude it"
                .to_string(),
        ));
    }
    let raw = if r <= NEAR_RADIUS_FRACTION * l {
        near_expansion(l, zf, r)?
    } else {
        far_expansion(l, rho, zf)?
    };
    // The homogeneity relation is in the UNFOLDED z: see `dpsi_dl`.
    Ok(finish(raw, rho, z, l))
}

/// The lattice sum of one site with its OWN images, i.e. the `n != 0` terms.
///
/// `sum_{n != 0} 1/(|n| L) - (2/L) ln N` is `(2/L)(H_N - ln N) -> 2 gamma/L`.
/// It is also the `r -> 0` limit of the near expansion with its `1/r` term
/// removed, which `wire_self_potential_is_the_near_expansion_without_1_over_r`
/// checks.
pub fn wire_self_potential(l: f64) -> Result<WirePotential> {
    if !(l > 0.0) || !l.is_finite() {
        return Err(Gfn2Error::InvalidInput(format!(
            "wire lattice sum needs a positive finite period, got {l}"
        )));
    }
    let psi = 2.0 * EULER_GAMMA / l;
    Ok(WirePotential {
        psi,
        // A site sits on its own axis: by symmetry the sum of the forces from
        // its images vanishes in every direction.
        dpsi_drho_over_rho: 0.0,
        dpsi_dz: 0.0,
        dpsi_dl: -psi / l,
    })
}

/// Partial result before the homogeneity relation supplies `d psi / d L`.
struct RawPotential {
    psi: f64,
    dpsi_drho_over_rho: f64,
    dpsi_dz: f64,
}

fn finish(raw: RawPotential, rho: f64, z: f64, l: f64) -> WirePotential {
    let rho_dpsi_drho = rho * rho * raw.dpsi_drho_over_rho;
    WirePotential {
        psi: raw.psi,
        dpsi_drho_over_rho: raw.dpsi_drho_over_rho,
        dpsi_dz: raw.dpsi_dz,
        dpsi_dl: -(raw.psi + rho_dpsi_drho + z * raw.dpsi_dz) / l,
    }
}

/// Legendre/zeta expansion, convergent for `r < L`.
///
/// Summing `1/|d + n L ahat|` over `n` with the generating function of the
/// Legendre polynomials gives `sum_n |n|^{-1} n^{-k}`, which is `2 zeta(k+1)`
/// for even `k` and vanishes for odd `k`.  The `k = 0` term is the divergent
/// `zeta(1)` that the regularization removes.
fn near_expansion(l: f64, zf: f64, r: f64) -> Result<RawPotential> {
    let u = zf / r;
    let t = r / l;
    // Rounding can push |u| a hair past 1 when rho is zero.
    let one_minus_u2 = (1.0 - u * u).max(0.0);

    let mut p_prev = 1.0; // P_0
    let mut p_cur = u; // P_1
    let mut dp_prev = 0.0; // P_0'
    let mut dp_cur = 1.0; // P_1'
    let mut tk = t; // t^1
    let mut sum_psi = 0.0;
    let mut sum_rho = 0.0;
    let mut sum_z = 0.0;
    let mut converged = false;

    for k in 2..=NEAR_MAX_ORDER {
        let kf = k as f64;
        // (k) P_k = (2k-1) u P_{k-1} - (k-1) P_{k-2}
        let p_next = ((2.0 * kf - 1.0) * u * p_cur - (kf - 1.0) * p_prev) / kf;
        // P_k' = (2k-1) P_{k-1} + P_{k-2}'
        let dp_next = (2.0 * kf - 1.0) * p_cur + dp_prev;
        p_prev = p_cur;
        p_cur = p_next;
        dp_prev = dp_cur;
        dp_cur = dp_next;
        tk *= t;
        if !k.is_multiple_of(2) {
            continue;
        }
        let w = zeta_integer(k + 1) * tk;
        sum_psi += w * p_cur;
        sum_rho += w * (kf * p_cur - u * dp_cur);
        sum_z += w * (one_minus_u2 * dp_cur + kf * u * p_cur);
        // |P_k| <= 1 and |P_k'| <= k(k+1)/2, so the largest of the three terms
        // is bounded by |w| k^2; stop when that cannot matter.
        if w.abs() * kf * kf < SERIES_TOL {
            converged = true;
            break;
        }
    }
    if !converged {
        return Err(Gfn2Error::InvalidInput(format!(
            "wire lattice sum: the near expansion did not converge in {NEAR_MAX_ORDER} \
             orders at r/L = {t:.6}; this should be impossible below the switch \
             radius {NEAR_RADIUS_FRACTION}"
        )));
    }

    let inv_r = 1.0 / r;
    let inv_r2 = inv_r * inv_r;
    let two_over_l = 2.0 / l;
    Ok(RawPotential {
        psi: inv_r + 2.0 * EULER_GAMMA / l + two_over_l * sum_psi,
        dpsi_drho_over_rho: -inv_r * inv_r2 + two_over_l * inv_r2 * sum_rho,
        dpsi_dz: -u * inv_r2 + two_over_l * inv_r * sum_z,
    })
}

/// Poisson-summed form, convergent for `rho > 0` and fastest for `rho ~ L`.
fn far_expansion(l: f64, rho: f64, zf: f64) -> Result<RawPotential> {
    let two_over_l = 2.0 / l;
    let mut psi = two_over_l * (2.0 * l / rho).ln();
    let mut dpsi_drho = -two_over_l / rho;
    let mut dpsi_dz = 0.0;
    let k1_step = 2.0 * PI / l;
    let mut converged = false;

    for m in 1..=FAR_MAX_ORDER {
        let kx = k1_step * m as f64;
        let x = kx * rho;
        let (k0, k1) = bessel_k0_k1(x);
        let (sin_t, cos_t) = (kx * zf).sin_cos();
        psi += 2.0 * two_over_l * k0 * cos_t;
        dpsi_drho -= 2.0 * two_over_l * kx * k1 * cos_t;
        dpsi_dz -= 2.0 * two_over_l * kx * k0 * sin_t;
        // The z derivative carries the extra factor kx, so it is what decides
        // when the sum may stop.
        if k0 * (1.0 + kx) + k1 * kx < SERIES_TOL {
            converged = true;
            break;
        }
    }
    if !converged {
        return Err(Gfn2Error::InvalidInput(format!(
            "wire lattice sum: the far expansion did not converge in {FAR_MAX_ORDER} \
             orders at rho/L = {:.6}",
            rho / l
        )));
    }
    Ok(RawPotential {
        psi,
        dpsi_drho_over_rho: dpsi_drho / rho,
        dpsi_dz,
    })
}

// ---------------------------------------------------------------------------
// Modified Bessel functions of the second kind
// ---------------------------------------------------------------------------

/// Step of the trapezoidal rule used for `K_0`, `K_1`.
///
/// `K_nu(x) = integral_0^inf exp(-x cosh t) cosh(nu t) dt` has an integrand
/// that is analytic in a strip and decays doubly exponentially, so the
/// trapezoidal rule converges geometrically: the error goes like
/// `exp(-2 pi d / h)` with `d` approaching `pi/2`.  At `h = 0.15` that bound is
/// below `1e-21` even with a conservative `d = 1.2`.
const BESSEL_QUAD_STEP: f64 = 0.15;

/// `exp(-EXP_FLOOR)` is below the smallest normal double, so nodes past the
/// point where `x cosh t` exceeds it contribute nothing.
const EXP_FLOOR: f64 = 700.0;

/// Above this argument the asymptotic expansion is exact to double precision
/// (its truncation error is of order `exp(-2x)`) and much cheaper.
const BESSEL_ASYMPTOTIC_MIN: f64 = 20.0;

/// `K_0(x)` and `K_1(x)` for `x > 0`, computed together because they share
/// every node of the same quadrature.
pub fn bessel_k0_k1(x: f64) -> (f64, f64) {
    if x <= 0.0 {
        return (f64::INFINITY, f64::INFINITY);
    }
    if x >= BESSEL_ASYMPTOTIC_MIN {
        return (bessel_k_asymptotic(x, 0.0), bessel_k_asymptotic(x, 4.0));
    }
    bessel_k0_k1_quadrature(x)
}

/// The quadrature branch on its own, so the test that compares it with the
/// asymptotic branch drives the same code the caller does.
fn bessel_k0_k1_quadrature(x: f64) -> (f64, f64) {
    // Trapezoidal rule on [0, inf) for the even integrand, so the node at
    // t = 0 carries half weight.  cosh(0) = 1, so that node is exp(-x).
    let w0 = 0.5 * (-x).exp();
    let mut k0 = w0;
    let mut k1 = w0;
    let t_max = (EXP_FLOOR / x).acosh();
    let n_nodes = (t_max / BESSEL_QUAD_STEP).ceil() as usize;
    for j in 1..=n_nodes {
        let t = BESSEL_QUAD_STEP * j as f64;
        let ch = t.cosh();
        let w = (-x * ch).exp();
        if w == 0.0 {
            break;
        }
        k0 += w;
        k1 += w * ch;
    }
    (k0 * BESSEL_QUAD_STEP, k1 * BESSEL_QUAD_STEP)
}

/// `K_0(x)` alone.
pub fn bessel_k0(x: f64) -> f64 {
    bessel_k0_k1(x).0
}

/// `K_1(x)` alone.
pub fn bessel_k1(x: f64) -> f64 {
    bessel_k0_k1(x).1
}

/// `K_nu(x) ~ sqrt(pi/2x) e^{-x} sum_k t_k`, with
/// `t_k = t_{k-1} (mu - (2k-1)^2)/(8 k x)` and `mu = 4 nu^2`.
///
/// The series is asymptotic, so it is summed only while its terms shrink.
fn bessel_k_asymptotic(x: f64, mu: f64) -> f64 {
    let mut term = 1.0_f64;
    let mut sum = 1.0_f64;
    for k in 1..64 {
        let kf = k as f64;
        let next = term * (mu - (2.0 * kf - 1.0) * (2.0 * kf - 1.0)) / (8.0 * kf * x);
        if next.abs() >= term.abs() {
            break;
        }
        sum += next;
        term = next;
        if term.abs() < 1.0e-19 {
            break;
        }
    }
    (PI / (2.0 * x)).sqrt() * (-x).exp() * sum
}

// ---------------------------------------------------------------------------
// Riemann zeta at integer arguments
// ---------------------------------------------------------------------------

/// Euler-Maclaurin split point.  With three Bernoulli terms the first omitted
/// one is of order `B_8/8! * (s)_7 * N^{-s-7}`, below `1e-17` at `N = 48` for
/// every `s >= 2`.
const ZETA_SPLIT: u32 = 48;

fn zeta_table() -> &'static Vec<f64> {
    static TABLE: OnceLock<Vec<f64>> = OnceLock::new();
    TABLE.get_or_init(|| (0..=(NEAR_MAX_ORDER + 2)).map(zeta_euler_maclaurin).collect())
}

/// `zeta(s)` for integer `s >= 2`.
pub fn zeta_integer(s: usize) -> f64 {
    let table = zeta_table();
    if s < table.len() {
        table[s]
    } else {
        zeta_euler_maclaurin(s)
    }
}

fn zeta_euler_maclaurin(s: usize) -> f64 {
    if s < 2 {
        return f64::INFINITY;
    }
    let sf = s as f64;
    let n = ZETA_SPLIT as f64;
    let mut sum = 0.0;
    // Ascending index but summed from the small terms up keeps the rounding
    // of the head below the size of the tail corrections.
    for k in (1..ZETA_SPLIT).rev() {
        sum += (k as f64).powi(-(s as i32));
    }
    let n_pow = n.powi(-(s as i32));
    sum += n * n_pow / (sf - 1.0);
    sum += 0.5 * n_pow;
    // B_2/2! s N^{-s-1}
    sum += (sf / 12.0) * n_pow / n;
    // B_4/4! s(s+1)(s+2) N^{-s-3}
    sum -= (sf * (sf + 1.0) * (sf + 2.0) / 720.0) * n_pow / n.powi(3);
    // B_6/6! s(s+1)(s+2)(s+3)(s+4) N^{-s-5}
    sum += (sf * (sf + 1.0) * (sf + 2.0) * (sf + 3.0) * (sf + 4.0) / 30240.0) * n_pow / n.powi(5);
    sum
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `I_0` and `I_1` by their ascending series: every term is positive, so
    /// these are correct to rounding and owe nothing to the code under test.
    fn bessel_i0_i1(x: f64) -> (f64, f64) {
        let y = 0.25 * x * x;
        let mut term = 1.0_f64;
        let mut i0 = 1.0_f64;
        let mut term1 = 0.5 * x;
        let mut i1 = term1;
        for k in 1..400 {
            let kf = k as f64;
            term *= y / (kf * kf);
            i0 += term;
            term1 *= y / (kf * (kf + 1.0));
            i1 += term1;
            if term < 1.0e-20 * i0 {
                break;
            }
        }
        (i0, i1)
    }

    /// The lattice sum by brute force, with the harmonic head removed
    /// analytically so the remainder converges as `1/N^2`.
    fn brute_force_psi(l: f64, rho: f64, z: f64, n_max: u32) -> f64 {
        let mut s = 0.0;
        for k in (1..=n_max).rev() {
            let a = z + (k as f64) * l;
            let b = z - (k as f64) * l;
            s += 1.0 / (rho * rho + a * a).sqrt() + 1.0 / (rho * rho + b * b).sqrt();
        }
        s += 1.0 / (rho * rho + z * z).sqrt();
        let n = n_max as f64;
        // H_N - gamma to better than 1e-17 for N >= 100.
        let h_minus_gamma =
            n.ln() + 0.5 / n - 1.0 / (12.0 * n * n) + 1.0 / (120.0 * n.powi(4));
        s - (2.0 / l) * h_minus_gamma
    }

    #[test]
    fn bessel_k0_k1_satisfy_the_wronskian() {
        // I_0(x) K_1(x) + I_1(x) K_0(x) = 1/x, exactly, for every x > 0.  This
        // ties both functions to a series that shares no code with them, and
        // it spans the quadrature branch, the asymptotic branch and the switch.
        let mut worst: f64 = 0.0;
        for i in 1..=600 {
            let x = 0.1 * i as f64;
            let (k0, k1) = bessel_k0_k1(x);
            let (i0, i1) = bessel_i0_i1(x);
            let rel = ((i0 * k1 + i1 * k0) * x - 1.0).abs();
            worst = worst.max(rel);
        }
        assert!(worst < 1.0e-13, "worst Wronskian residual {worst:e}");
    }

    #[test]
    fn bessel_matches_reference_values() {
        // Reference values from the ascending series of K_0 evaluated in exact
        // arithmetic elsewhere; quoted to the digits a double can hold.
        for &(x, k0_ref, k1_ref) in &[
            (0.5_f64, 0.924_419_071_227_666_2_f64, 1.656_441_120_003_300_9_f64),
            (1.0, 0.421_024_438_240_708_3, 0.601_907_230_197_234_6),
            (2.0, 0.113_893_872_749_533_4, 0.139_865_881_816_522_4),
            (5.0, 3.691_098_334_042_594e-3, 4.044_613_445_452_164e-3),
            (10.0, 1.778_006_231_616_765e-5, 1.864_877_345_382_558e-5),
        ] {
            let (k0, k1) = bessel_k0_k1(x);
            assert!(
                (k0 / k0_ref - 1.0).abs() < 1.0e-13,
                "K0({x}) = {k0:e}, expected {k0_ref:e}"
            );
            assert!(
                (k1 / k1_ref - 1.0).abs() < 1.0e-13,
                "K1({x}) = {k1:e}, expected {k1_ref:e}"
            );
        }
    }

    #[test]
    fn the_two_bessel_branches_agree_where_they_meet() {
        // The asymptotic branch takes over at x = 20.  Below it the quadrature
        // is used; check the two describe the same function on both sides, so
        // the switch cannot introduce a step.
        for i in 0..=40 {
            let x = 15.0 + 0.5 * i as f64;
            let quad = bessel_k0_k1_quadrature(x);
            let asym = (bessel_k_asymptotic(x, 0.0), bessel_k_asymptotic(x, 4.0));
            // The quadrature's error is ABSOLUTE, not relative: it is the
            // Poisson tail sum_{k!=0} 2 K_{i 2 pi k/h}(x), of order
            // exp(-pi^2/h) ~ 1e-28 whatever x is.  Beyond x ~ 30 that floor is
            // a growing fraction of K itself, so the comparison has to carry
            // it.  It is far below anything the far expansion accumulates.
            let floor = 1.0e-27;
            assert!(
                (quad.0 - asym.0).abs() < 1.0e-13 * asym.0 + floor,
                "K0 branches differ at x = {x}: {:e} vs {:e}",
                quad.0,
                asym.0
            );
            assert!(
                (quad.1 - asym.1).abs() < 1.0e-13 * asym.1 + floor,
                "K1 branches differ at x = {x}: {:e} vs {:e}",
                quad.1,
                asym.1
            );
        }
    }

    #[test]
    fn zeta_matches_closed_forms_and_known_decimals() {
        let pi2 = PI * PI;
        assert!((zeta_integer(2) - pi2 / 6.0).abs() < 1.0e-15);
        assert!((zeta_integer(4) - pi2 * pi2 / 90.0).abs() < 1.0e-15);
        assert!((zeta_integer(6) - pi2 * pi2 * pi2 / 945.0).abs() < 1.0e-15);
        assert!((zeta_integer(3) - 1.202_056_903_159_594_3).abs() < 1.0e-15);
        assert!((zeta_integer(5) - 1.036_927_755_143_369_9).abs() < 1.0e-15);
        assert!((zeta_integer(7) - 1.008_349_277_381_922_8).abs() < 1.0e-15);
        // The tail the near expansion actually leans on: zeta -> 1.
        assert!((zeta_integer(101) - 1.0).abs() < 1.0e-15);
    }

    #[test]
    fn the_near_expansion_reproduces_the_exact_midpoint_value() {
        // On the axis at half a period the sum is elementary:
        //   psi(0, L/2) = (2/L) sum_{k>=0} 1/(k+1/2) - (2/L) ln N -> (2/L)(gamma + 2 ln 2),
        // the constant coming from the digamma values psi(1/2) and psi(3/2).
        // Nothing in the implementation knows this number.
        for &l in &[1.0_f64, 3.7, 12.5] {
            let got = wire_potential(l, 0.0, 0.5 * l).expect("midpoint");
            let want = (2.0 / l) * (EULER_GAMMA + 2.0 * (2.0_f64).ln());
            assert!(
                (got.psi - want).abs() < 1.0e-14 * want.abs().max(1.0),
                "L = {l}: got {:.16e}, want {want:.16e}",
                got.psi
            );
        }
    }

    #[test]
    fn near_and_far_expansions_agree_across_the_whole_overlap() {
        // The one test that would catch a wrong additive constant in either
        // expansion: they are used for different pairs of the SAME sum, so a
        // constant offset between them would not cancel with the total charge.
        let l = 2.3_f64;
        let mut worst: f64 = 0.0;
        for iz in 0..=10 {
            let zf = -0.5 * l + 0.1 * l * iz as f64;
            for irho in 0..=20 {
                // Both branches must be legal here: near needs r < L, far
                // needs rho > 0.
                let rho = 0.50 * l + 0.024 * l * irho as f64;
                let r = (rho * rho + zf * zf).sqrt();
                // The near expansion is only USED below 0.7 L; it still
                // converges to 0.85 L, and that is as far as the overlap can
                // be probed within NEAR_MAX_ORDER.
                if r >= 0.85 * l {
                    continue;
                }
                let near = near_expansion(l, zf, r).expect("near");
                let far = far_expansion(l, rho, zf).expect("far");
                worst = worst.max((near.psi - far.psi).abs());
                worst = worst.max((near.dpsi_dz - far.dpsi_dz).abs());
                worst = worst
                    .max((near.dpsi_drho_over_rho - far.dpsi_drho_over_rho).abs() * rho * rho);
            }
        }
        assert!(worst < 1.0e-12, "near/far disagreement {worst:e}");
    }

    #[test]
    fn wire_potential_matches_a_brute_force_image_sum() {
        let l = 3.1_f64;
        for &(rho, z) in &[
            (0.0_f64, 0.4_f64),
            (0.05, 1.2),
            (0.4, 0.0),
            (1.0, 1.4),
            (2.6, 0.7),
            (7.0, 2.0),
            (0.9, 9.3),
        ] {
            let got = wire_potential(l, rho, z).expect("psi");
            let want = brute_force_psi(l, rho, z, 1_000_000);
            assert!(
                (got.psi - want).abs() < 1.0e-9,
                "rho = {rho}, z = {z}: got {:.12e}, brute force {want:.12e}",
                got.psi
            );
        }
    }

    #[test]
    fn wire_self_potential_is_the_near_expansion_without_1_over_r() {
        // Approach the axis along z: what is left after removing the n = 0
        // image has to be the site's interaction with its own images.
        let l = 4.4_f64;
        let self_term = wire_self_potential(l).expect("self").psi;
        for &eps in &[1.0e-3_f64, 1.0e-4, 1.0e-5] {
            let near = wire_potential(l, 0.0, eps).expect("psi");
            let residue = near.psi - 1.0 / eps;
            assert!(
                (residue - self_term).abs() < 1.0e-6,
                "eps = {eps}: residue {residue:.12e} vs self {self_term:.12e}"
            );
        }
    }

    #[test]
    fn wire_potential_is_periodic_in_the_axial_separation() {
        let l = 2.75_f64;
        for &(rho, z) in &[(0.3_f64, 0.6_f64), (1.9, -1.1), (0.0, 0.9)] {
            let base = wire_potential(l, rho, z).expect("psi");
            for n in [-3_i32, -1, 1, 4] {
                let shifted = wire_potential(l, rho, z + n as f64 * l).expect("psi");
                assert!(
                    (shifted.psi - base.psi).abs() < 1.0e-13,
                    "n = {n}: {:.15e} vs {:.15e}",
                    shifted.psi,
                    base.psi
                );
                assert!((shifted.dpsi_dz - base.dpsi_dz).abs() < 1.0e-13);
            }
        }
    }

    #[test]
    fn stretching_the_cell_shifts_the_period_derivative() {
        // psi(z + L, L) = psi(z, L) differentiated with respect to L gives
        // psi_L(z + L) = psi_L(z) - psi_z.  Using the FOLDED z would make
        // psi_L periodic instead, which is the mistake this pins.
        let l = 2.6_f64;
        for &(rho, z) in &[(0.35_f64, 0.7_f64), (1.7, -0.4), (0.0, 1.1)] {
            let base = wire_potential(l, rho, z).expect("psi");
            for n in [-2_i32, 1, 3] {
                let shifted = wire_potential(l, rho, z + n as f64 * l).expect("psi");
                let want = base.dpsi_dl - n as f64 * base.dpsi_dz;
                assert!(
                    (shifted.dpsi_dl - want).abs() < 1.0e-12,
                    "n = {n} at ({rho}, {z}): {:.15e} vs {want:.15e}",
                    shifted.dpsi_dl
                );
            }
        }
    }
    #[test]
    fn wire_potential_derivatives_match_finite_differences() {
        let l = 3.3_f64;
        let h = 1.0e-5;
        for &(rho, z) in &[
            (0.4_f64, 0.5_f64),
            (1.0, 1.2),
            (2.9, 0.3),
            (0.15, 1.55),
            (5.0, 0.9),
            // Past half a period, where the folded and unfolded z differ and
            // d psi/d L stops being periodic.
            (0.4, 2.7),
            (1.0, -4.4),
            (3.5, 8.1),
        ] {
            let p = wire_potential(l, rho, z).expect("psi");
            let drho = (wire_potential(l, rho + h, z).expect("psi").psi
                - wire_potential(l, rho - h, z).expect("psi").psi)
                / (2.0 * h);
            let dz = (wire_potential(l, rho, z + h).expect("psi").psi
                - wire_potential(l, rho, z - h).expect("psi").psi)
                / (2.0 * h);
            let dl = (wire_potential(l + h, rho, z).expect("psi").psi
                - wire_potential(l - h, rho, z).expect("psi").psi)
                / (2.0 * h);
            assert!(
                (p.dpsi_drho_over_rho * rho - drho).abs() < 1.0e-7,
                "rho derivative at ({rho}, {z}): {:.10e} vs {drho:.10e}",
                p.dpsi_drho_over_rho * rho
            );
            assert!(
                (p.dpsi_dz - dz).abs() < 1.0e-7,
                "z derivative at ({rho}, {z}): {:.10e} vs {dz:.10e}",
                p.dpsi_dz
            );
            assert!(
                (p.dpsi_dl - dl).abs() < 1.0e-7,
                "L derivative at ({rho}, {z}): {:.10e} vs {dl:.10e}",
                p.dpsi_dl
            );
        }
    }

    #[test]
    fn wire_potential_is_homogeneous_of_degree_minus_one() {
        // psi(lambda rho, lambda z; lambda L) = psi(rho, z; L)/lambda.  This is
        // the premise the stress route rests on: it is what lets d psi/d L come
        // from the other two derivatives instead of a third series.
        let l = 2.05_f64;
        for &(rho, z) in &[(0.2_f64, 0.7_f64), (1.6, 0.4), (4.0, 1.9)] {
            let base = wire_potential(l, rho, z).expect("psi");
            for &lambda in &[0.37_f64, 1.0, 2.9] {
                let scaled =
                    wire_potential(lambda * l, lambda * rho, lambda * z).expect("psi");
                assert!(
                    (scaled.psi * lambda - base.psi).abs() < 1.0e-13,
                    "lambda = {lambda}: {:.15e} vs {:.15e}",
                    scaled.psi * lambda,
                    base.psi
                );
            }
        }
    }

    #[test]
    fn the_alternating_chain_reproduces_the_madelung_constant() {
        // An infinite chain of alternating unit charges spaced a apart has
        // Madelung constant 2 ln 2 EXACTLY: the energy of a two-ion cell is
        // -2 ln 2 / a.  In this module's terms that is
        //   E = -psi(0, a) + psi_self, with L = 2a.
        for &a in &[0.9_f64, 1.0, 3.25] {
            let l = 2.0 * a;
            let e = -wire_potential(l, 0.0, a).expect("psi").psi
                + wire_self_potential(l).expect("self").psi;
            let want = -2.0 * (2.0_f64).ln() / a;
            assert!(
                (e - want).abs() < 1.0e-14 * want.abs(),
                "a = {a}: got {e:.16e}, want {want:.16e}"
            );
        }
    }

    #[test]
    fn coincident_and_degenerate_inputs_are_refused() {
        assert!(wire_potential(3.0, 0.0, 0.0).is_err());
        assert!(wire_potential(3.0, 0.0, 6.0).is_err());
        assert!(wire_potential(0.0, 1.0, 1.0).is_err());
        assert!(wire_potential(-1.0, 1.0, 1.0).is_err());
        assert!(wire_potential(3.0, f64::NAN, 1.0).is_err());
        assert!(wire_self_potential(0.0).is_err());
    }
}
