// SPDX-License-Identifier: GPL-3.0-or-later
//! Dense complex matrices as `(re, im)` pairs of [`Matrix`], plus the handful
//! of products the wavevector-resolved response needs.
//!
//! The rest of the crate carries Bloch objects as separate real/imaginary
//! `Matrix` blocks; this keeps that convention and only adds the algebra the
//! `(k+q, k)` response needs (`A B`, `A^dagger B`, `A B^dagger`, `Tr[A^dagger B]`).
//! Every product is four real `Matrix::matmul` calls, with the conjugations
//! written out so the signs can be checked against the definitions:
//!
//! ```text
//! A  B    = (Ar Br - Ai Bi)   + i (Ar Bi + Ai Br)
//! A^H B   = (Ar^T Br + Ai^T Bi) + i (Ar^T Bi - Ai^T Br)      A^H = (Ar - i Ai)^T
//! A  B^H  = (Ar Br^T + Ai Bi^T) + i (Ai Br^T - Ar Bi^T)      B^H = (Br - i Bi)^T
//! ```

use crate::error::{Gfn2Error, Result};
use crate::linalg::Matrix;

/// One complex number. Deliberately not a `num`-style trait zoo: the response
/// code needs a dozen operations and nothing else.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct C64 {
    pub re: f64,
    pub im: f64,
}

impl C64 {
    #[inline]
    pub(crate) const fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }
    #[inline]
    pub(crate) const fn zero() -> Self {
        Self::new(0.0, 0.0)
    }
    #[inline]
    pub(crate) const fn real(re: f64) -> Self {
        Self::new(re, 0.0)
    }
    /// `e^{i theta}`.
    #[inline]
    pub(crate) fn from_angle(theta: f64) -> Self {
        let (s, c) = theta.sin_cos();
        Self::new(c, s)
    }
    #[inline]
    pub(crate) fn conj(self) -> Self {
        Self::new(self.re, -self.im)
    }
    #[inline]
    pub(crate) fn add(self, rhs: Self) -> Self {
        Self::new(self.re + rhs.re, self.im + rhs.im)
    }
    #[inline]
    pub(crate) fn sub(self, rhs: Self) -> Self {
        Self::new(self.re - rhs.re, self.im - rhs.im)
    }
    #[inline]
    pub(crate) fn mul(self, rhs: Self) -> Self {
        Self::new(
            self.re * rhs.re - self.im * rhs.im,
            self.re * rhs.im + self.im * rhs.re,
        )
    }
    #[inline]
    pub(crate) fn scale(self, s: f64) -> Self {
        Self::new(self.re * s, self.im * s)
    }
    #[inline]
    pub(crate) fn norm(self) -> f64 {
        self.re.hypot(self.im)
    }
}

/// A dense complex matrix.
#[derive(Clone, Debug)]
pub(crate) struct CMat {
    pub re: Matrix,
    pub im: Matrix,
}

fn add_real(a: &Matrix, b: &Matrix, sign: f64) -> Matrix {
    let mut out = a.clone();
    for (o, &v) in out.as_mut_slice().iter_mut().zip(b.as_slice()) {
        *o += sign * v;
    }
    out
}

impl CMat {
    pub(crate) fn zeros(rows: usize, cols: usize) -> Self {
        Self {
            re: Matrix::zeros(rows, cols),
            im: Matrix::zeros(rows, cols),
        }
    }
    #[inline]
    pub(crate) fn rows(&self) -> usize {
        self.re.rows()
    }
    #[inline]
    pub(crate) fn cols(&self) -> usize {
        self.re.cols()
    }
    #[inline]
    pub(crate) fn get(&self, i: usize, j: usize) -> C64 {
        C64::new(self.re[(i, j)], self.im[(i, j)])
    }
    #[inline]
    pub(crate) fn set(&mut self, i: usize, j: usize, v: C64) {
        self.re[(i, j)] = v.re;
        self.im[(i, j)] = v.im;
    }
    #[inline]
    pub(crate) fn add_at(&mut self, i: usize, j: usize, v: C64) {
        self.re[(i, j)] += v.re;
        self.im[(i, j)] += v.im;
    }
    pub(crate) fn add_assign(&mut self, rhs: &Self) -> Result<()> {
        if self.rows() != rhs.rows() || self.cols() != rhs.cols() {
            return Err(Gfn2Error::InvalidInput(
                "complex matrix addition shape mismatch".to_string(),
            ));
        }
        for (o, &v) in self.re.as_mut_slice().iter_mut().zip(rhs.re.as_slice()) {
            *o += v;
        }
        for (o, &v) in self.im.as_mut_slice().iter_mut().zip(rhs.im.as_slice()) {
            *o += v;
        }
        Ok(())
    }
    /// `A B`.
    pub(crate) fn mul(&self, rhs: &Self) -> Result<Self> {
        let rr = self.re.matmul(&rhs.re)?;
        let ii = self.im.matmul(&rhs.im)?;
        let ri = self.re.matmul(&rhs.im)?;
        let ir = self.im.matmul(&rhs.re)?;
        Ok(Self {
            re: add_real(&rr, &ii, -1.0),
            im: add_real(&ri, &ir, 1.0),
        })
    }
    /// `A^H B`.
    pub(crate) fn adjoint_mul(&self, rhs: &Self) -> Result<Self> {
        let at = self.re.transpose();
        let bt = self.im.transpose();
        let rr = at.matmul(&rhs.re)?;
        let ii = bt.matmul(&rhs.im)?;
        let ri = at.matmul(&rhs.im)?;
        let ir = bt.matmul(&rhs.re)?;
        Ok(Self {
            re: add_real(&rr, &ii, 1.0),
            im: add_real(&ri, &ir, -1.0),
        })
    }
    /// `A B^H`.
    pub(crate) fn mul_adjoint(&self, rhs: &Self) -> Result<Self> {
        let brt = rhs.re.transpose();
        let bit = rhs.im.transpose();
        let rr = self.re.matmul(&brt)?;
        let ii = self.im.matmul(&bit)?;
        let ir = self.im.matmul(&brt)?;
        let ri = self.re.matmul(&bit)?;
        Ok(Self {
            re: add_real(&rr, &ii, 1.0),
            im: add_real(&ir, &ri, -1.0),
        })
    }
    /// `Tr[A^H B] = sum_ij conj(a_ij) b_ij`.
    pub(crate) fn trace_adjoint_product(&self, rhs: &Self) -> Result<C64> {
        if self.rows() != rhs.rows() || self.cols() != rhs.cols() {
            return Err(Gfn2Error::InvalidInput(
                "complex trace product shape mismatch".to_string(),
            ));
        }
        let mut acc = C64::zero();
        for i in 0..self.rows() {
            for j in 0..self.cols() {
                acc = acc.add(self.get(i, j).conj().mul(rhs.get(i, j)));
            }
        }
        Ok(acc)
    }
    /// Largest `|A - A^H|` element: how far from Hermitian.
    pub(crate) fn anti_hermitian_norm(&self) -> f64 {
        let mut worst = 0.0_f64;
        for i in 0..self.rows() {
            for j in 0..self.cols() {
                let d = self.get(i, j).sub(self.get(j, i).conj());
                worst = worst.max(d.norm());
            }
        }
        worst
    }
    /// `(A + A^H) / 2`, in place.
    pub(crate) fn hermitize(&mut self) {
        let n = self.rows();
        for i in 0..n {
            self.im[(i, i)] = 0.0;
            for j in (i + 1)..n {
                let r = 0.5 * (self.re[(i, j)] + self.re[(j, i)]);
                let z = 0.5 * (self.im[(i, j)] - self.im[(j, i)]);
                self.re[(i, j)] = r;
                self.re[(j, i)] = r;
                self.im[(i, j)] = z;
                self.im[(j, i)] = -z;
            }
        }
    }
    /// Largest element. Test-only: the acceptance tests report residuals
    /// against the oracle's scale.
    #[cfg(test)]
    pub(crate) fn max_abs(&self) -> f64 {
        let mut worst = 0.0_f64;
        for i in 0..self.rows() {
            for j in 0..self.cols() {
                worst = worst.max(self.get(i, j).norm());
            }
        }
        worst
    }
    /// Largest element of `A - B`. Test-only, like [`Self::max_abs`].
    #[cfg(test)]
    pub(crate) fn max_abs_diff(&self, rhs: &Self) -> f64 {
        let mut worst = 0.0_f64;
        for i in 0..self.rows() {
            for j in 0..self.cols() {
                worst = worst.max(self.get(i, j).sub(rhs.get(i, j)).norm());
            }
        }
        worst
    }
}

/// Solve the dense complex system `A x = b` by Gaussian elimination with
/// partial pivoting on the realified `2n x 2n` form.
///
/// `n` is the number of basis SHELLS here, so a dense direct solve is the
/// right tool: it is exact, needs no mixing, and cannot stall the way the
/// fixed-point response iteration of a dense polar cell does.
pub(crate) fn solve_complex_dense(a: &CMat, b: &[C64]) -> Result<Vec<C64>> {
    let n = a.rows();
    if a.cols() != n || b.len() != n {
        return Err(Gfn2Error::InvalidInput(
            "complex dense solve shape mismatch".to_string(),
        ));
    }
    let m = 2 * n;
    // [[Ar, -Ai], [Ai, Ar]] [xr; xi] = [br; bi]
    let mut aug = vec![0.0_f64; m * (m + 1)];
    let idx = |r: usize, c: usize| r * (m + 1) + c;
    for i in 0..n {
        for j in 0..n {
            let v = a.get(i, j);
            aug[idx(i, j)] = v.re;
            aug[idx(i, j + n)] = -v.im;
            aug[idx(i + n, j)] = v.im;
            aug[idx(i + n, j + n)] = v.re;
        }
        aug[idx(i, m)] = b[i].re;
        aug[idx(i + n, m)] = b[i].im;
    }
    for col in 0..m {
        let mut pivot = col;
        let mut best = aug[idx(col, col)].abs();
        for row in (col + 1)..m {
            let v = aug[idx(row, col)].abs();
            if v > best {
                best = v;
                pivot = row;
            }
        }
        if best <= 1.0e-300 {
            return Err(Gfn2Error::InvalidInput(
                "complex dense solve: singular response system".to_string(),
            ));
        }
        if pivot != col {
            for c in 0..=m {
                aug.swap(idx(col, c), idx(pivot, c));
            }
        }
        let p = aug[idx(col, col)];
        for row in (col + 1)..m {
            let f = aug[idx(row, col)] / p;
            if f == 0.0 {
                continue;
            }
            for c in col..=m {
                let v = aug[idx(col, c)];
                aug[idx(row, c)] -= f * v;
            }
        }
    }
    let mut x = vec![0.0_f64; m];
    for row in (0..m).rev() {
        let mut acc = aug[idx(row, m)];
        for c in (row + 1)..m {
            acc -= aug[idx(row, c)] * x[c];
        }
        x[row] = acc / aug[idx(row, row)];
    }
    Ok((0..n).map(|i| C64::new(x[i], x[i + n])).collect())
}
