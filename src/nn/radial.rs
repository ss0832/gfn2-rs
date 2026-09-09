// SPDX-License-Identifier: GPL-3.0-or-later
//! **EXPERIMENTAL** radial featurization for the NN-xTB encoder: Bessel-type
//! radial basis functions with a smooth polynomial cutoff envelope
//! (DimeNet-style, as used by MACE), plus closed-form radial derivatives for
//! the exact-force reverse pass.
//!
//! * Basis: `e_n(r) = sqrt(2 / r_c) * sin(n pi r / r_c) / r`, `n = 1..=N`.
//! * Envelope (degree `p`): `u(x) = 1 - (p+1)(p+2)/2 x^p + p(p+2) x^{p+1}
//!   - p(p+1)/2 x^{p+2}` for `x = r / r_c in [0, 1]`, zero outside; `u`, `u'`
//!   and `u''` all vanish at `x = 1`.
//! * Feature: `R_n(r) = e_n(r) * u(r / r_c)`.
//!
//! The learnable per-layer / per-`l` linear mixing of these features lives in
//! the encoder (`nn::mace`), not here.
//!
//! # Reference
//!
//! Both the Bessel basis and the polynomial envelope are from J. Gasteiger,
//! J. Gross, S. Gunnemann, "Directional Message Passing for Molecular Graphs"
//! (DimeNet), *ICLR* 2020, arXiv:`2003.03123` (basis in section 3.2, envelope
//! in section 3.3); MACE adopts them unchanged. See
//! [`crate::nn::mace`] for the full reference list.

use crate::error::{Gfn2Error, Result};
use std::f64::consts::PI;

/// Fixed (non-learnable) radial featurization settings.
#[derive(Clone, Copy, Debug)]
pub struct RadialBasis {
    pub n_basis: usize,
    pub r_cut: f64,
    pub envelope_p: usize,
}

impl RadialBasis {
    pub fn new(n_basis: usize, r_cut: f64, envelope_p: usize) -> Result<Self> {
        if n_basis == 0 || !(r_cut.is_finite() && r_cut > 0.0) || envelope_p < 2 {
            return Err(Gfn2Error::InvalidInput(format!(
                "invalid radial basis: n_basis = {n_basis}, r_cut = {r_cut}, p = {envelope_p}"
            )));
        }
        Ok(Self {
            n_basis,
            r_cut,
            envelope_p,
        })
    }

    /// Smooth cutoff `u(r / r_cut)` (zero at and beyond the cutoff).
    pub fn envelope(&self, r: f64) -> f64 {
        self.envelope_and_derivative(r).0
    }

    /// `u` and `du/dr`.
    pub fn envelope_and_derivative(&self, r: f64) -> (f64, f64) {
        let x = r / self.r_cut;
        if x >= 1.0 {
            return (0.0, 0.0);
        }
        let p = self.envelope_p as f64;
        let a = -(p + 1.0) * (p + 2.0) / 2.0;
        let b = p * (p + 2.0);
        let c = -p * (p + 1.0) / 2.0;
        let xp = x.powi(self.envelope_p as i32 - 1);
        let u = 1.0 + xp * x * (a + x * (b + x * c));
        let du_dx = xp * (a * p + x * (b * (p + 1.0) + x * c * (p + 2.0)));
        (u, du_dx / self.r_cut)
    }

    /// `u`, `du/dr` and `d2u/dr2`.
    pub fn envelope_and_two_derivatives(&self, r: f64) -> (f64, f64, f64) {
        let x = r / self.r_cut;
        if x >= 1.0 {
            return (0.0, 0.0, 0.0);
        }
        let p = self.envelope_p as f64;
        let a = -(p + 1.0) * (p + 2.0) / 2.0;
        let b = p * (p + 2.0);
        let c = -p * (p + 1.0) / 2.0;
        // Same expressions as `envelope_and_derivative` (bit-identical u, du)
        // plus the second derivative one rung down the power ladder.
        let xp = x.powi(self.envelope_p as i32 - 1);
        let xpm2 = x.powi(self.envelope_p as i32 - 2);
        let u = 1.0 + xp * x * (a + x * (b + x * c));
        let du_dx = xp * (a * p + x * (b * (p + 1.0) + x * c * (p + 2.0)));
        let d2u_dx2 = xpm2
            * (a * p * (p - 1.0)
                + x * (b * (p + 1.0) * p + x * c * (p + 2.0) * (p + 1.0)));
        (u, du_dx / self.r_cut, d2u_dx2 / (self.r_cut * self.r_cut))
    }

    /// `u`, `du/dr`, `d2u/dr2` and `d3u/dr3`.
    ///
    /// The first three are the same expressions as
    /// [`Self::envelope_and_two_derivatives`], so the two agree bit for bit
    /// where they overlap.
    pub fn envelope_and_three_derivatives(&self, r: f64) -> (f64, f64, f64, f64) {
        let x = r / self.r_cut;
        if x >= 1.0 {
            return (0.0, 0.0, 0.0, 0.0);
        }
        let p = self.envelope_p as f64;
        let a = -(p + 1.0) * (p + 2.0) / 2.0;
        let b = p * (p + 2.0);
        let c = -p * (p + 1.0) / 2.0;
        let xp = x.powi(self.envelope_p as i32 - 1);
        let xpm2 = x.powi(self.envelope_p as i32 - 2);
        let u = 1.0 + xp * x * (a + x * (b + x * c));
        let du_dx = xp * (a * p + x * (b * (p + 1.0) + x * c * (p + 2.0)));
        let d2u_dx2 =
            xpm2 * (a * p * (p - 1.0) + x * (b * (p + 1.0) * p + x * c * (p + 2.0) * (p + 1.0)));
        // One rung further down the ladder. `x^(p-3)` is only reached with a
        // NONZERO coefficient when `p >= 3`; for `p < 3` the leading factor
        // `p(p-1)(p-2)` is exactly zero, and `0 * inf` would be NaN rather
        // than the zero it stands for, so each term is gated on its own
        // coefficient.
        let term = |coef: f64, exp: i32| -> f64 {
            if coef == 0.0 {
                0.0
            } else {
                coef * x.powi(exp)
            }
        };
        let pi = self.envelope_p as i32;
        let d3u_dx3 = term(a * p * (p - 1.0) * (p - 2.0), pi - 3)
            + term(b * (p + 1.0) * p * (p - 1.0), pi - 2)
            + term(c * (p + 2.0) * (p + 1.0) * p, pi - 1);
        (
            u,
            du_dx / self.r_cut,
            d2u_dx2 / (self.r_cut * self.r_cut),
            d3u_dx3 / (self.r_cut * self.r_cut * self.r_cut),
        )
    }

    /// Features with the first THREE radial derivatives, for the encoder's
    /// third-derivative pass.
    ///
    /// `e_n(r) = sin(k r)/r` with `k = n pi / r_cut`, so
    ///
    /// ```text
    /// e'''  = -k^3 cos(kr)/r + 3 k^2 sin(kr)/r^2 + 6 k cos(kr)/r^3
    ///         - 6 sin(kr)/r^4
    /// ```
    ///
    /// and `R_n = norm e u` gives
    /// `R''' = norm (e''' u + 3 e'' u' + 3 e' u'' + e u''')`. Near `r = 0` the
    /// closed form is a difference of large terms, so the same series cutoff
    /// as [`Self::values_and_two_derivatives`] applies, with
    /// `e''' = k^5 r / 5 + O(r^3)`.
    pub fn values_and_three_derivatives(
        &self,
        r: f64,
    ) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
        let mut values = vec![0.0; self.n_basis];
        let mut derivs = vec![0.0; self.n_basis];
        let mut seconds = vec![0.0; self.n_basis];
        let mut thirds = vec![0.0; self.n_basis];
        if r >= self.r_cut {
            return (values, derivs, seconds, thirds);
        }
        let (u, du, d2u, d3u) = self.envelope_and_three_derivatives(r);
        let norm = (2.0 / self.r_cut).sqrt();
        const R_SERIES: f64 = 1.0e-6;
        for n in 1..=self.n_basis {
            let k = n as f64 * PI / self.r_cut;
            let (e, de, d2e, d3e) = if r > R_SERIES {
                let s = (k * r).sin();
                let cs = (k * r).cos();
                let e = s / r;
                (
                    e,
                    (k * cs - e) / r,
                    (-k * k * s - 2.0 * k * cs / r + 2.0 * s / (r * r)) / r,
                    -k * k * k * cs / r + 3.0 * k * k * s / (r * r) + 6.0 * k * cs / (r * r * r)
                        - 6.0 * s / (r * r * r * r),
                )
            } else {
                let k3 = k * k * k;
                let k5 = k3 * k * k;
                (
                    k - k3 * r * r / 6.0 + k5 * r * r * r * r / 120.0,
                    -k3 * r / 3.0 + k5 * r * r * r / 30.0,
                    -k3 / 3.0 + k5 * r * r / 10.0,
                    k5 * r / 5.0,
                )
            };
            values[n - 1] = norm * e * u;
            derivs[n - 1] = norm * (de * u + e * du);
            seconds[n - 1] = norm * (d2e * u + 2.0 * de * du + e * d2u);
            thirds[n - 1] = norm * (d3e * u + 3.0 * d2e * du + 3.0 * de * d2u + e * d3u);
        }
        (values, derivs, seconds, thirds)
    }

    /// The `n_basis` radial features `R_n(r)`.
    pub fn values(&self, r: f64) -> Vec<f64> {
        self.values_and_derivatives(r).0
    }

    /// Features with first and second radial derivatives
    /// (`R_n``, `dR_n/dr`, `d2R_n/dr2`), for the encoder position HVP.
    pub fn values_and_two_derivatives(&self, r: f64) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let mut values = vec![0.0; self.n_basis];
        let mut derivs = vec![0.0; self.n_basis];
        let mut seconds = vec![0.0; self.n_basis];
        if r >= self.r_cut {
            return (values, derivs, seconds);
        }
        let (u, du, d2u) = self.envelope_and_two_derivatives(r);
        let norm = (2.0 / self.r_cut).sqrt();
        const R_SERIES: f64 = 1.0e-6;
        for n in 1..=self.n_basis {
            let k = n as f64 * PI / self.r_cut;
            let (e, de, d2e) = if r > R_SERIES {
                let s = (k * r).sin();
                let cs = (k * r).cos();
                let e = s / r;
                (
                    e,
                    (k * cs - e) / r,
                    (-k * k * s - 2.0 * k * cs / r + 2.0 * s / (r * r)) / r,
                )
            } else {
                // sin(kr)/r = k - k^3 r^2/6 + k^5 r^4/120 + O(r^6)
                let k3 = k * k * k;
                let k5 = k3 * k * k;
                (
                    k - k3 * r * r / 6.0 + k5 * r * r * r * r / 120.0,
                    -k3 * r / 3.0 + k5 * r * r * r / 30.0,
                    -k3 / 3.0 + k5 * r * r / 10.0,
                )
            };
            values[n - 1] = norm * e * u;
            derivs[n - 1] = norm * (de * u + e * du);
            seconds[n - 1] = norm * (d2e * u + 2.0 * de * du + e * d2u);
        }
        (values, derivs, seconds)
    }

    /// Features and their radial derivatives `dR_n/dr`.
    pub fn values_and_derivatives(&self, r: f64) -> (Vec<f64>, Vec<f64>) {
        let mut values = vec![0.0; self.n_basis];
        let mut derivs = vec![0.0; self.n_basis];
        if r >= self.r_cut {
            return (values, derivs);
        }
        let (u, du) = self.envelope_and_derivative(r);
        let norm = (2.0 / self.r_cut).sqrt();
        // sin(k r)/r is analytic at r = 0 (limit k); switch to the series
        // below a tiny radius so edge lists with pathological geometries do
        // not produce NaN. Physical edges always have r >> this threshold.
        const R_SERIES: f64 = 1.0e-6;
        for n in 1..=self.n_basis {
            let k = n as f64 * PI / self.r_cut;
            let (e, de) = if r > R_SERIES {
                let s = (k * r).sin();
                let cs = (k * r).cos();
                (s / r, (k * cs - s / r) / r)
            } else {
                // sin(kr)/r = k - k^3 r^2/6 + O(r^4)
                (k - k * k * k * r * r / 6.0, -k * k * k * r / 3.0)
            };
            values[n - 1] = norm * e * u;
            derivs[n - 1] = norm * (de * u + e * du);
        }
        (values, derivs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The third radial derivative against the central difference of the
    /// second, and the overlap with [`RadialBasis::values_and_two_derivatives`]
    /// bit for bit.
    ///
    /// The overlap check is the important half. `values_and_three_derivatives`
    /// repeats those expressions rather than calling the two-derivative
    /// function, so that the two can never disagree on `R`, `R'` or `R''` -
    /// which would leave a third derivative that is exact for a slightly
    /// different basis than the Hessian uses.
    #[test]
    fn third_radial_derivative_matches_finite_difference() {
        let basis = RadialBasis::new(8, 5.0, 6).unwrap();
        for &r in &[0.35_f64, 1.0, 2.5, 4.0, 4.9] {
            let (v, d1, d2, d3) = basis.values_and_three_derivatives(r);
            let (v2, e1, e2) = basis.values_and_two_derivatives(r);
            for n in 0..8 {
                assert_eq!(v[n].to_bits(), v2[n].to_bits(), "value r={r}");
                assert_eq!(d1[n].to_bits(), e1[n].to_bits(), "first r={r}");
                assert_eq!(d2[n].to_bits(), e2[n].to_bits(), "second r={r}");
            }
            let h = 1.0e-5;
            let (_, _, plus) = basis.values_and_two_derivatives(r + h);
            let (_, _, minus) = basis.values_and_two_derivatives(r - h);
            for n in 0..8 {
                let fd = (plus[n] - minus[n]) / (2.0 * h);
                let scale = 1.0 + d3[n].abs().max(fd.abs());
                assert!(
                    (d3[n] - fd).abs() / scale < 1.0e-6,
                    "r={r} n={n}: analytic {:.9e} vs FD {fd:.9e}",
                    d3[n]
                );
            }
        }
        // Past the cutoff every order is identically zero, not merely small.
        let (v, d1, d2, d3) = basis.values_and_three_derivatives(5.0);
        for n in 0..8 {
            assert_eq!((v[n], d1[n], d2[n], d3[n]), (0.0, 0.0, 0.0, 0.0));
        }
    }

    /// The envelope's third derivative, including the low-`p` guard.
    ///
    /// `RadialBasis::new` requires `p >= 2`, so `p = 2` is the one reachable
    /// case where the `x^(p-3)` term has a negative exponent - and there its
    /// coefficient `a p (p-1) (p-2)` is exactly zero, which without the guard
    /// would evaluate as `0 * inf = NaN` at small `r` instead of the zero it
    /// stands for.
    #[test]
    fn envelope_third_derivative_is_finite_for_every_order() {
        for p in 2..=8usize {
            let basis = RadialBasis::new(4, 5.0, p).unwrap();
            for &r in &[1.0e-9_f64, 0.5, 2.0, 4.5] {
                let (_, _, _, d3) = basis.envelope_and_three_derivatives(r);
                assert!(d3.is_finite(), "p={p} r={r}: envelope''' = {d3}");
            }
            // And it is the derivative of the second, away from the origin.
            let h = 1.0e-5;
            let r = 2.0;
            let (_, _, _, d3) = basis.envelope_and_three_derivatives(r);
            let (_, _, up) = basis.envelope_and_two_derivatives(r + h);
            let (_, _, um) = basis.envelope_and_two_derivatives(r - h);
            let fd = (up - um) / (2.0 * h);
            assert!(
                (d3 - fd).abs() / (1.0 + d3.abs().max(fd.abs())) < 1.0e-6,
                "p={p}: analytic {d3:.9e} vs FD {fd:.9e}"
            );
        }
    }

    #[test]
    fn envelope_vanishes_smoothly_at_cutoff() {
        let basis = RadialBasis::new(8, 5.0, 6).unwrap();
        let (u, du) = basis.envelope_and_derivative(5.0);
        assert_eq!(u, 0.0);
        assert_eq!(du, 0.0);
        let (u, du) = basis.envelope_and_derivative(4.999999);
        assert!(u.abs() < 1.0e-15 * 1.0e3);
        assert!(du.abs() < 1.0e-9);
        let (u0, _) = basis.envelope_and_derivative(0.0);
        assert!((u0 - 1.0).abs() < 1.0e-15);
        // Monotone decrease on [0, r_cut] for p = 6.
        let mut prev = 1.0;
        for i in 1..=100 {
            let r = 5.0 * i as f64 / 100.0;
            let u = basis.envelope(r);
            assert!(u <= prev + 1.0e-15);
            prev = u;
        }
    }

    #[test]
    fn derivatives_match_finite_difference() {
        let basis = RadialBasis::new(8, 5.0, 6).unwrap();
        let step = 1.0e-6;
        for &r in &[0.3, 0.9, 1.7, 2.6, 3.9, 4.7] {
            let (_, derivs) = basis.values_and_derivatives(r);
            let vp = basis.values(r + step);
            let vm = basis.values(r - step);
            for n in 0..8 {
                let fd = (vp[n] - vm[n]) / (2.0 * step);
                assert!(
                    (fd - derivs[n]).abs() < 1.0e-7 * (1.0 + fd.abs()),
                    "r = {r}, n = {n}: analytic {:.9e} vs FD {fd:.9e}",
                    derivs[n]
                );
            }
        }
    }

    #[test]
    fn second_derivatives_match_finite_difference() {
        let basis = RadialBasis::new(8, 5.0, 6).unwrap();
        let step = 1.0e-5;
        for &r in &[0.3, 0.9, 1.7, 2.6, 3.9, 4.7] {
            let (v0, d0, s0) = basis.values_and_two_derivatives(r);
            let (vc, dc) = basis.values_and_derivatives(r);
            let (_, dp) = basis.values_and_derivatives(r + step);
            let (_, dm) = basis.values_and_derivatives(r - step);
            for n in 0..8 {
                // First-order outputs agree with the two-derivative path to
                // rounding (instruction scheduling may differ by an ulp).
                assert!((v0[n] - vc[n]).abs() <= 1.0e-14 * (1.0 + vc[n].abs()));
                assert!((d0[n] - dc[n]).abs() <= 1.0e-14 * (1.0 + dc[n].abs()));
                let fd = (dp[n] - dm[n]) / (2.0 * step);
                assert!(
                    (fd - s0[n]).abs() < 1.0e-6 * (1.0 + fd.abs()),
                    "r = {r}, n = {n}: analytic {:.9e} vs FD {fd:.9e}",
                    s0[n]
                );
            }
        }
    }

    #[test]
    fn small_r_series_is_continuous() {
        let basis = RadialBasis::new(4, 5.0, 6).unwrap();
        let (a, da) = basis.values_and_derivatives(9.0e-7);
        let (b, db) = basis.values_and_derivatives(1.1e-6);
        for n in 0..4 {
            assert!(a[n].is_finite() && b[n].is_finite());
            assert!((a[n] - b[n]).abs() < 1.0e-6 * (1.0 + a[n].abs()));
            assert!(da[n].is_finite() && db[n].is_finite());
        }
    }

    #[test]
    fn beyond_cutoff_is_zero() {
        let basis = RadialBasis::new(8, 5.0, 6).unwrap();
        let (v, d) = basis.values_and_derivatives(5.0);
        assert!(v.iter().chain(d.iter()).all(|&x| x == 0.0));
        let (v, d) = basis.values_and_derivatives(7.3);
        assert!(v.iter().chain(d.iter()).all(|&x| x == 0.0));
    }
}
