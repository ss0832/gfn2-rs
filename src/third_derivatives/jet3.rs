// SPDX-License-Identifier: GPL-3.0-or-later
//! **EXPERIMENTAL** third-order forward-mode automatic differentiation.
//!
//! One order above the `Local2`/`Jet2` pair in `hessian::d4`, with the same
//! operation surface and the same "explicit derivative closures" style. Two
//! containers are provided:
//!
//! * [`Local3`] - fixed variable count `N` known at compile time. Storage is
//!   the full dense `[[f64; N]; N]` / `[[[f64; N]; N]; N]` layout, matching
//!   `Local2`. Packed upper-triangle storage cannot be expressed for a
//!   const-generic `N` on stable Rust (`[f64; N * (N + 1) / 2]` requires
//!   `generic_const_exprs`), so the packed form is exposed through
//!   [`Local3::hess_packed`] / [`Local3::third_packed`] instead.
//! * [`Jet3`] - runtime variable count. Hessian and third tensor are stored
//!   **packed** (upper triangle / sorted triples), which is the layout that
//!   matters once `n = 3 * nat`: the third tensor drops from `n^3` to
//!   `n (n+1) (n+2) / 6`, a 6x saving at large `n`.
//!
//! Both containers keep their symmetric tensors exactly symmetric. `Local3`
//! computes each sorted index tuple once and writes every permutation of it
//! (write-time symmetrization); `Jet3` stores one slot per sorted tuple, so
//! symmetry is structural.
//!
//! Constraint: the unary chain rule assumes the supplied derivative closures
//! are the true derivatives of `f` at `self.value`. Domain restrictions of the
//! wrapped function (`ln`, `sqrt`, `powf` on non-positive input) are not
//! checked here.

use crate::math::Vec3;

// ---------------------------------------------------------------------------
// Packed index helpers
// ---------------------------------------------------------------------------

/// Number of independent entries of a symmetric `n x n` tensor.
#[inline]
pub const fn packed_hess_len(n: usize) -> usize {
    n * (n + 1) / 2
}

/// Number of independent entries of a fully symmetric `n x n x n` tensor.
#[inline]
pub const fn packed_third_len(n: usize) -> usize {
    n * (n + 1) * (n + 2) / 6
}

/// Number of entries of the DENSE (non-packed) `n x n x n` tensor, i.e. the
/// length of the buffer [`crate::third_derivatives::ThirdDerivativeResult::dense_tensor`]
/// returns.
#[inline]
pub const fn dense_third_len(n: usize) -> usize {
    n * n * n
}

/// Row-major slot of `(i, j, k)` in a DENSE `n x n x n` tensor: `(i n + j) n + k`.
///
/// This is the layout of
/// [`crate::third_derivatives::ThirdDerivativeResult::dense_tensor`] and the
/// counterpart of [`third_index`], which addresses the symmetric-PACKED store.
/// The dense tensor is fully symmetric, so index order does not matter to the
/// value — only to the slot.
#[inline]
pub const fn dense_third_index(n: usize, i: usize, j: usize, k: usize) -> usize {
    (i * n + j) * n + k
}

#[inline]
const fn tri(m: usize) -> usize {
    m * (m + 1) / 2
}

#[inline]
const fn tet(m: usize) -> usize {
    m * (m + 1) * (m + 2) / 6
}

/// Packed slot of the symmetric pair `(i, j)` in an `n`-variable Hessian.
///
/// Enumeration is by sorted pairs in lexicographic order:
/// `(0,0), (0,1), .., (0,n-1), (1,1), .., (n-1,n-1)`. Indices are sorted
/// internally, so argument order does not matter.
#[inline]
pub fn hess_index(n: usize, i: usize, j: usize) -> usize {
    let (i, j) = if i <= j { (i, j) } else { (j, i) };
    debug_assert!(j < n, "hess_index: index {j} out of range for n = {n}");
    tri(n) - tri(n - i) + (j - i)
}

/// Packed slot of the symmetric triple `(i, j, k)` in an `n`-variable third
/// derivative tensor.
///
/// Enumeration is by sorted triples in lexicographic order:
/// `(0,0,0), (0,0,1), .., (0,0,n-1), (0,1,1), .., (n-1,n-1,n-1)`. Indices are
/// sorted internally, so argument order does not matter.
///
/// For `n = 3` this reproduces the Cartesian packing
/// `xxx, xxy, xxz, xyy, xyz, xzz, yyy, yyz, yzz, zzz`.
#[inline]
pub fn third_index(n: usize, i: usize, j: usize, k: usize) -> usize {
    let (mut a, mut b, mut c) = (i, j, k);
    if a > b {
        core::mem::swap(&mut a, &mut b);
    }
    if b > c {
        core::mem::swap(&mut b, &mut c);
    }
    if a > b {
        core::mem::swap(&mut a, &mut b);
    }
    debug_assert!(c < n, "third_index: index {c} out of range for n = {n}");
    let m = n - a;
    let d = b - a;
    // d * (d - 1) / 2 written without an underflowing subtraction at d == 0.
    let drop = tri(d) - d;
    tet(n) - tet(n - a) + d * m - drop + (c - b)
}

// ---------------------------------------------------------------------------
// Local3: compile-time variable count
// ---------------------------------------------------------------------------

/// **EXPERIMENTAL** value plus first, second, and third derivatives with
/// respect to `N` compile-time-known variables.
#[derive(Clone, Copy, Debug)]
pub struct Local3<const N: usize> {
    pub value: f64,
    pub grad: [f64; N],
    /// Symmetric; every entry is written from its sorted representative.
    pub hess: [[f64; N]; N],
    /// Fully symmetric; every entry is written from its sorted representative.
    pub third: [[[f64; N]; N]; N],
}

#[inline]
fn set_sym2<const N: usize>(h: &mut [[f64; N]; N], i: usize, j: usize, v: f64) {
    h[i][j] = v;
    h[j][i] = v;
}

#[inline]
fn set_sym3<const N: usize>(t: &mut [[[f64; N]; N]; N], i: usize, j: usize, k: usize, v: f64) {
    t[i][j][k] = v;
    t[i][k][j] = v;
    t[j][i][k] = v;
    t[j][k][i] = v;
    t[k][i][j] = v;
    t[k][j][i] = v;
}

impl<const N: usize> Local3<N> {
    pub fn constant(value: f64) -> Self {
        Self {
            value,
            grad: [0.0; N],
            hess: [[0.0; N]; N],
            third: [[[0.0; N]; N]; N],
        }
    }

    /// Seed variable `index` with `value`. Out-of-range indices produce a
    /// constant, matching `Local2::variable`.
    pub fn var(index: usize, value: f64) -> Self {
        let mut out = Self::constant(value);
        if index < N {
            out.grad[index] = 1.0;
        }
        out
    }

    /// Symmetric Hessian in packed upper-triangle order (see [`hess_index`]).
    pub fn hess_packed(&self) -> Vec<f64> {
        let mut out = vec![0.0; packed_hess_len(N)];
        for i in 0..N {
            for j in i..N {
                out[hess_index(N, i, j)] = self.hess[i][j];
            }
        }
        out
    }

    /// Symmetric third tensor in packed sorted-triple order (see
    /// [`third_index`]).
    pub fn third_packed(&self) -> Vec<f64> {
        let mut out = vec![0.0; packed_third_len(N)];
        for i in 0..N {
            for j in i..N {
                for k in j..N {
                    out[third_index(N, i, j, k)] = self.third[i][j][k];
                }
            }
        }
        out
    }

    /// Faa di Bruno chain rule for a scalar composition `f(g)` given the value
    /// and the first three derivatives of `f` evaluated at `g = self.value`.
    pub fn chain(&self, value: f64, d1: f64, d2: f64, d3: f64) -> Self {
        let mut out = Self::constant(value);
        for i in 0..N {
            out.grad[i] = d1 * self.grad[i];
        }
        for i in 0..N {
            for j in i..N {
                let v = d1 * self.hess[i][j] + d2 * self.grad[i] * self.grad[j];
                set_sym2(&mut out.hess, i, j, v);
            }
        }
        for i in 0..N {
            for j in i..N {
                for k in j..N {
                    let v = d1 * self.third[i][j][k]
                        + d2 * (self.grad[i] * self.hess[j][k]
                            + self.grad[j] * self.hess[i][k]
                            + self.grad[k] * self.hess[i][j])
                        + d3 * self.grad[i] * self.grad[j] * self.grad[k];
                    set_sym3(&mut out.third, i, j, k, v);
                }
            }
        }
        out
    }

    /// Chain rule driven by closures, mirroring `Local2::unary`.
    pub fn unary<F, G, H, K>(&self, f: F, fp: G, fpp: H, fppp: K) -> Self
    where
        F: Fn(f64) -> f64,
        G: Fn(f64) -> f64,
        H: Fn(f64) -> f64,
        K: Fn(f64) -> f64,
    {
        let x = self.value;
        self.chain(f(x), fp(x), fpp(x), fppp(x))
    }

    pub fn add(&self, rhs: &Self) -> Self {
        let mut out = Self::constant(self.value + rhs.value);
        for i in 0..N {
            out.grad[i] = self.grad[i] + rhs.grad[i];
            for j in 0..N {
                out.hess[i][j] = self.hess[i][j] + rhs.hess[i][j];
                for k in 0..N {
                    out.third[i][j][k] = self.third[i][j][k] + rhs.third[i][j][k];
                }
            }
        }
        out
    }

    pub fn sub(&self, rhs: &Self) -> Self {
        let mut out = Self::constant(self.value - rhs.value);
        for i in 0..N {
            out.grad[i] = self.grad[i] - rhs.grad[i];
            for j in 0..N {
                out.hess[i][j] = self.hess[i][j] - rhs.hess[i][j];
                for k in 0..N {
                    out.third[i][j][k] = self.third[i][j][k] - rhs.third[i][j][k];
                }
            }
        }
        out
    }

    pub fn neg(&self) -> Self {
        self.scale(-1.0)
    }

    pub fn scale(&self, rhs: f64) -> Self {
        let mut out = Self::constant(self.value * rhs);
        for i in 0..N {
            out.grad[i] = self.grad[i] * rhs;
            for j in 0..N {
                out.hess[i][j] = self.hess[i][j] * rhs;
                for k in 0..N {
                    out.third[i][j][k] = self.third[i][j][k] * rhs;
                }
            }
        }
        out
    }

    pub fn add_const(&self, rhs: f64) -> Self {
        let mut out = *self;
        out.value += rhs;
        out
    }

    /// Full third-order Leibniz product rule.
    pub fn mul(&self, rhs: &Self) -> Self {
        let mut out = Self::constant(self.value * rhs.value);
        for i in 0..N {
            out.grad[i] = self.grad[i] * rhs.value + self.value * rhs.grad[i];
        }
        for i in 0..N {
            for j in i..N {
                let v = self.hess[i][j] * rhs.value
                    + self.value * rhs.hess[i][j]
                    + self.grad[i] * rhs.grad[j]
                    + self.grad[j] * rhs.grad[i];
                set_sym2(&mut out.hess, i, j, v);
            }
        }
        for i in 0..N {
            for j in i..N {
                for k in j..N {
                    let v = self.third[i][j][k] * rhs.value
                        + self.value * rhs.third[i][j][k]
                        + self.hess[i][j] * rhs.grad[k]
                        + self.hess[i][k] * rhs.grad[j]
                        + self.hess[j][k] * rhs.grad[i]
                        + self.grad[i] * rhs.hess[j][k]
                        + self.grad[j] * rhs.hess[i][k]
                        + self.grad[k] * rhs.hess[i][j];
                    set_sym3(&mut out.third, i, j, k, v);
                }
            }
        }
        out
    }

    pub fn div(&self, rhs: &Self) -> Self {
        self.mul(&rhs.recip())
    }

    pub fn recip(&self) -> Self {
        let x = self.value;
        let ix = 1.0 / x;
        let ix2 = ix * ix;
        self.chain(ix, -ix2, 2.0 * ix2 * ix, -6.0 * ix2 * ix2)
    }

    /// Integer power. Terms whose integer prefactor vanishes are dropped, so
    /// `x = 0` stays finite for `p >= 3`.
    pub fn powi(&self, p: i32) -> Self {
        let x = self.value;
        let c1 = p as f64;
        let c2 = (p * (p - 1)) as f64;
        let c3 = (p * (p - 1) * (p - 2)) as f64;
        let term = |c: f64, drop: i32| -> f64 {
            if c == 0.0 {
                0.0
            } else {
                c * x.powi(p - drop)
            }
        };
        self.chain(x.powi(p), term(c1, 1), term(c2, 2), term(c3, 3))
    }

    /// Constant real exponent.
    pub fn powf(&self, p: f64) -> Self {
        let x = self.value;
        self.chain(
            x.powf(p),
            p * x.powf(p - 1.0),
            p * (p - 1.0) * x.powf(p - 2.0),
            p * (p - 1.0) * (p - 2.0) * x.powf(p - 3.0),
        )
    }

    pub fn sqrt(&self) -> Self {
        self.powf(0.5)
    }

    pub fn exp(&self) -> Self {
        let e = self.value.exp();
        self.chain(e, e, e, e)
    }

    pub fn ln(&self) -> Self {
        let x = self.value;
        let ix = 1.0 / x;
        self.chain(x.ln(), ix, -ix * ix, 2.0 * ix * ix * ix)
    }

    /// Error function. `erf' = 2/sqrt(pi) e^{-x^2}`, `erf'' = -2x erf'`,
    /// `erf''' = (4x^2 - 2) erf'`.
    pub fn erf(&self) -> Self {
        let x = self.value;
        let g = TWO_OVER_SQRT_PI * (-x * x).exp();
        self.chain(libm::erf(x), g, -2.0 * x * g, (4.0 * x * x - 2.0) * g)
    }

    pub fn atan(&self) -> Self {
        let x = self.value;
        let d = 1.0 + x * x;
        let id = 1.0 / d;
        self.chain(
            x.atan(),
            id,
            -2.0 * x * id * id,
            (6.0 * x * x - 2.0) * id * id * id,
        )
    }
}

/// `2/sqrt(pi)`, the `erf` derivative prefactor. Taken from `std` rather than
/// written out: a literal here trips `clippy::approx_constant`, which is a
/// `correctness` lint and so denies clippy for the whole crate.
const TWO_OVER_SQRT_PI: f64 = std::f64::consts::FRAC_2_SQRT_PI;

/// Seed the three Cartesian components of a position as `Local3<3>` variables.
pub fn local3_position(p: Vec3) -> [Local3<3>; 3] {
    [
        Local3::var(0, p.x),
        Local3::var(1, p.y),
        Local3::var(2, p.z),
    ]
}

// ---------------------------------------------------------------------------
// Jet3: runtime variable count, packed symmetric storage
// ---------------------------------------------------------------------------

/// **EXPERIMENTAL** runtime-sized counterpart of [`Local3`]. `hess` and `third`
/// hold one slot per sorted index tuple (see [`hess_index`], [`third_index`]).
#[derive(Clone, Debug)]
pub struct Jet3 {
    pub value: f64,
    pub grad: Vec<f64>,
    pub hess: Vec<f64>,
    pub third: Vec<f64>,
    pub n: usize,
}

impl Jet3 {
    pub fn constant(value: f64, n: usize) -> Self {
        Self {
            value,
            grad: vec![0.0; n],
            hess: vec![0.0; packed_hess_len(n)],
            third: vec![0.0; packed_third_len(n)],
            n,
        }
    }

    pub fn var(index: usize, value: f64, n: usize) -> Self {
        let mut out = Self::constant(value, n);
        if index < n {
            out.grad[index] = 1.0;
        }
        out
    }

    #[inline]
    pub fn hess_at(&self, i: usize, j: usize) -> f64 {
        self.hess[hess_index(self.n, i, j)]
    }

    #[inline]
    pub fn third_at(&self, i: usize, j: usize, k: usize) -> f64 {
        self.third[third_index(self.n, i, j, k)]
    }

    /// Faa di Bruno chain rule; see [`Local3::chain`].
    pub fn chain(&self, value: f64, d1: f64, d2: f64, d3: f64) -> Self {
        let n = self.n;
        let mut out = Self::constant(value, n);
        for i in 0..n {
            out.grad[i] = d1 * self.grad[i];
        }
        for i in 0..n {
            for j in i..n {
                let s = hess_index(n, i, j);
                out.hess[s] = d1 * self.hess[s] + d2 * self.grad[i] * self.grad[j];
            }
        }
        for i in 0..n {
            for j in i..n {
                for k in j..n {
                    out.third[third_index(n, i, j, k)] = d1 * self.third_at(i, j, k)
                        + d2 * (self.grad[i] * self.hess_at(j, k)
                            + self.grad[j] * self.hess_at(i, k)
                            + self.grad[k] * self.hess_at(i, j))
                        + d3 * self.grad[i] * self.grad[j] * self.grad[k];
                }
            }
        }
        out
    }

    pub fn unary<F, G, H, K>(&self, f: F, fp: G, fpp: H, fppp: K) -> Self
    where
        F: Fn(f64) -> f64,
        G: Fn(f64) -> f64,
        H: Fn(f64) -> f64,
        K: Fn(f64) -> f64,
    {
        let x = self.value;
        self.chain(f(x), fp(x), fpp(x), fppp(x))
    }

    pub fn add(&self, rhs: &Self) -> Self {
        let mut out = self.clone();
        out.value += rhs.value;
        for i in 0..self.n {
            out.grad[i] += rhs.grad[i];
        }
        for (dst, src) in out.hess.iter_mut().zip(rhs.hess.iter()) {
            *dst += *src;
        }
        for (dst, src) in out.third.iter_mut().zip(rhs.third.iter()) {
            *dst += *src;
        }
        out
    }

    pub fn sub(&self, rhs: &Self) -> Self {
        let mut out = self.clone();
        out.value -= rhs.value;
        for i in 0..self.n {
            out.grad[i] -= rhs.grad[i];
        }
        for (dst, src) in out.hess.iter_mut().zip(rhs.hess.iter()) {
            *dst -= *src;
        }
        for (dst, src) in out.third.iter_mut().zip(rhs.third.iter()) {
            *dst -= *src;
        }
        out
    }

    pub fn neg(&self) -> Self {
        self.scale(-1.0)
    }

    pub fn scale(&self, rhs: f64) -> Self {
        let mut out = self.clone();
        out.value *= rhs;
        for v in out.grad.iter_mut() {
            *v *= rhs;
        }
        for v in out.hess.iter_mut() {
            *v *= rhs;
        }
        for v in out.third.iter_mut() {
            *v *= rhs;
        }
        out
    }

    pub fn add_const(&self, rhs: f64) -> Self {
        let mut out = self.clone();
        out.value += rhs;
        out
    }

    pub fn mul(&self, rhs: &Self) -> Self {
        let n = self.n;
        let mut out = Self::constant(self.value * rhs.value, n);
        for i in 0..n {
            out.grad[i] = self.grad[i] * rhs.value + self.value * rhs.grad[i];
        }
        for i in 0..n {
            for j in i..n {
                let s = hess_index(n, i, j);
                out.hess[s] = self.hess[s] * rhs.value
                    + self.value * rhs.hess[s]
                    + self.grad[i] * rhs.grad[j]
                    + self.grad[j] * rhs.grad[i];
            }
        }
        for i in 0..n {
            for j in i..n {
                for k in j..n {
                    out.third[third_index(n, i, j, k)] = self.third_at(i, j, k) * rhs.value
                        + self.value * rhs.third_at(i, j, k)
                        + self.hess_at(i, j) * rhs.grad[k]
                        + self.hess_at(i, k) * rhs.grad[j]
                        + self.hess_at(j, k) * rhs.grad[i]
                        + self.grad[i] * rhs.hess_at(j, k)
                        + self.grad[j] * rhs.hess_at(i, k)
                        + self.grad[k] * rhs.hess_at(i, j);
                }
            }
        }
        out
    }

    pub fn div(&self, rhs: &Self) -> Self {
        self.mul(&rhs.recip())
    }

    pub fn recip(&self) -> Self {
        let ix = 1.0 / self.value;
        let ix2 = ix * ix;
        self.chain(ix, -ix2, 2.0 * ix2 * ix, -6.0 * ix2 * ix2)
    }

    pub fn powi(&self, p: i32) -> Self {
        let x = self.value;
        let c1 = p as f64;
        let c2 = (p * (p - 1)) as f64;
        let c3 = (p * (p - 1) * (p - 2)) as f64;
        let term = |c: f64, drop: i32| -> f64 {
            if c == 0.0 {
                0.0
            } else {
                c * x.powi(p - drop)
            }
        };
        self.chain(x.powi(p), term(c1, 1), term(c2, 2), term(c3, 3))
    }

    pub fn powf(&self, p: f64) -> Self {
        let x = self.value;
        self.chain(
            x.powf(p),
            p * x.powf(p - 1.0),
            p * (p - 1.0) * x.powf(p - 2.0),
            p * (p - 1.0) * (p - 2.0) * x.powf(p - 3.0),
        )
    }

    pub fn sqrt(&self) -> Self {
        self.powf(0.5)
    }

    pub fn exp(&self) -> Self {
        let e = self.value.exp();
        self.chain(e, e, e, e)
    }

    pub fn ln(&self) -> Self {
        let x = self.value;
        let ix = 1.0 / x;
        self.chain(x.ln(), ix, -ix * ix, 2.0 * ix * ix * ix)
    }

    pub fn erf(&self) -> Self {
        let x = self.value;
        let g = TWO_OVER_SQRT_PI * (-x * x).exp();
        self.chain(libm::erf(x), g, -2.0 * x * g, (4.0 * x * x - 2.0) * g)
    }

    pub fn atan(&self) -> Self {
        let x = self.value;
        let d = 1.0 + x * x;
        let id = 1.0 / d;
        self.chain(
            x.atan(),
            id,
            -2.0 * x * id * id,
            (6.0 * x * x - 2.0) * id * id * id,
        )
    }
}

/// Seed every Cartesian coordinate of `positions` as an independent [`Jet3`]
/// variable, in the `3 * atom + axis` ordering used by the Hessian code.
pub fn jet3_positions(positions: &[Vec3]) -> Vec<[Jet3; 3]> {
    let ndim = 3 * positions.len();
    positions
        .iter()
        .enumerate()
        .map(|(i, p)| {
            [
                Jet3::var(3 * i, p.x, ndim),
                Jet3::var(3 * i + 1, p.y, ndim),
                Jet3::var(3 * i + 2, p.z, ndim),
            ]
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic small-magnitude pseudo random numbers; no dev-dependency.
    fn lcg(seed: &mut u64) -> f64 {
        *seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        ((*seed >> 11) as f64) / ((1u64 << 53) as f64)
    }

    const FD_STEP: f64 = 3.0e-4;

    /// Five-point central derivative, truncation `O(h^4)`. The three-point rule
    /// is not accurate enough here: validating a *third* derivative means
    /// differencing a second derivative, and the leading error carries the
    /// fifth derivative, which is large for `recip`/`powf` at small argument.
    fn fd5(m2: f64, m1: f64, p1: f64, p2: f64, h: f64) -> f64 {
        (m2 - 8.0 * m1 + 8.0 * p1 - p2) / (12.0 * h)
    }

    /// Validate all three derivative orders of `f` at `x` by chaining finite
    /// differences: grad against the value, hess against the grad, and third
    /// against the hess. The value itself is the true function, so the chain is
    /// anchored to ground truth at every level.
    ///
    /// Returns the largest observed error relative to the assertion scale, so
    /// callers can report how much headroom the op actually has.
    fn check_all_orders<const N: usize, F>(name: &str, f: F, x: [f64; N], tol: f64) -> f64
    where
        F: Fn([f64; N]) -> Local3<N>,
    {
        let mut worst = 0.0_f64;
        let h = FD_STEP;
        let analytic = f(x);
        // stencil[k] = [f(x - 2h e_k), f(x - h e_k), f(x + h e_k), f(x + 2h e_k)]
        let mut stencil = Vec::with_capacity(N);
        for k in 0..N {
            let at = |s: f64| {
                let mut xs = x;
                xs[k] += s;
                f(xs)
            };
            stencil.push([at(-2.0 * h), at(-h), at(h), at(2.0 * h)]);
        }

        for k in 0..N {
            let s = &stencil[k];
            let fd = fd5(s[0].value, s[1].value, s[2].value, s[3].value, h);
            let err = (analytic.grad[k] - fd).abs();
            worst = worst.max(err / (1.0 + analytic.grad[k].abs()));
            assert!(
                err < tol * (1.0 + analytic.grad[k].abs()),
                "{name}: grad[{k}] analytic={} fd={fd} err={err:.3e}",
                analytic.grad[k]
            );
        }

        for i in 0..N {
            for k in 0..N {
                let s = &stencil[k];
                let fd = fd5(s[0].grad[i], s[1].grad[i], s[2].grad[i], s[3].grad[i], h);
                let err = (analytic.hess[i][k] - fd).abs();
                worst = worst.max(err / (1.0 + analytic.hess[i][k].abs()));
                assert!(
                    err < tol * (1.0 + analytic.hess[i][k].abs()),
                    "{name}: hess[{i}][{k}] analytic={} fd={fd} err={err:.3e}",
                    analytic.hess[i][k]
                );
            }
        }

        for i in 0..N {
            for j in 0..N {
                for k in 0..N {
                    let s = &stencil[k];
                    let fd = fd5(
                        s[0].hess[i][j],
                        s[1].hess[i][j],
                        s[2].hess[i][j],
                        s[3].hess[i][j],
                        h,
                    );
                    let err = (analytic.third[i][j][k] - fd).abs();
                    worst = worst.max(err / (1.0 + analytic.third[i][j][k].abs()));
                    assert!(
                        err < tol * (1.0 + analytic.third[i][j][k].abs()),
                        "{name}: third[{i}][{j}][{k}] analytic={} fd={fd} err={err:.3e}",
                        analytic.third[i][j][k]
                    );
                }
            }
        }

        assert_exactly_symmetric(name, &analytic);
        worst
    }

    fn assert_exactly_symmetric<const N: usize>(name: &str, a: &Local3<N>) {
        for i in 0..N {
            for j in 0..N {
                assert_eq!(
                    a.hess[i][j].to_bits(),
                    a.hess[j][i].to_bits(),
                    "{name}: hess not bitwise symmetric at ({i},{j})"
                );
                for k in 0..N {
                    let v = a.third[i][j][k].to_bits();
                    for perm in [
                        (i, k, j),
                        (j, i, k),
                        (j, k, i),
                        (k, i, j),
                        (k, j, i),
                    ] {
                        assert_eq!(
                            v,
                            a.third[perm.0][perm.1][perm.2].to_bits(),
                            "{name}: third not bitwise symmetric at ({i},{j},{k})"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn packed_index_helpers_are_bijections() {
        for n in 1..8usize {
            let mut seen = vec![false; packed_hess_len(n)];
            for i in 0..n {
                for j in i..n {
                    let s = hess_index(n, i, j);
                    assert!(!seen[s], "hess_index collision at ({i},{j}) n={n}");
                    seen[s] = true;
                    assert_eq!(s, hess_index(n, j, i), "hess_index not order free");
                }
            }
            assert!(seen.iter().all(|v| *v), "hess_index not surjective n={n}");

            let mut seen3 = vec![false; packed_third_len(n)];
            for i in 0..n {
                for j in i..n {
                    for k in j..n {
                        let s = third_index(n, i, j, k);
                        assert!(!seen3[s], "third_index collision at ({i},{j},{k}) n={n}");
                        seen3[s] = true;
                        for perm in [
                            (i, k, j),
                            (j, i, k),
                            (j, k, i),
                            (k, i, j),
                            (k, j, i),
                        ] {
                            assert_eq!(
                                s,
                                third_index(n, perm.0, perm.1, perm.2),
                                "third_index not order free"
                            );
                        }
                    }
                }
            }
            assert!(seen3.iter().all(|v| *v), "third_index not surjective n={n}");
        }
    }

    #[test]
    fn cartesian_third_packing_matches_documented_order() {
        // xxx, xxy, xxz, xyy, xyz, xzz, yyy, yyz, yzz, zzz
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
            assert_eq!(third_index(3, *a, *b, *c), slot);
        }
        assert_eq!(packed_third_len(3), 10);
        assert_eq!(packed_hess_len(3), 6);
    }

    #[test]
    fn unary_ops_match_finite_difference_chain() {
        let mut seed = 0x5eed_1234_u64;
        let mut worst: Vec<(&str, f64)> = Vec::new();
        let mut record = |name: &'static str, e: f64| match worst.iter_mut().find(|w| w.0 == name) {
            Some(w) => w.1 = w.1.max(e),
            None => worst.push((name, e)),
        };
        for _ in 0..6 {
            let x = 0.4 + 1.2 * lcg(&mut seed);
            let v = |x: f64| Local3::<1>::var(0, x);
            record("recip", check_all_orders("recip", |a| v(a[0]).recip(), [x], 1.0e-9));
            record("exp", check_all_orders("exp", |a| v(a[0]).exp(), [x], 1.0e-9));
            record("ln", check_all_orders("ln", |a| v(a[0]).ln(), [x], 1.0e-9));
            record("sqrt", check_all_orders("sqrt", |a| v(a[0]).sqrt(), [x], 1.0e-9));
            record("erf", check_all_orders("erf", |a| v(a[0]).erf(), [x], 1.0e-9));
            record("atan", check_all_orders("atan", |a| v(a[0]).atan(), [x], 1.0e-9));
            record(
                "powf(2.7)",
                check_all_orders("powf", |a| v(a[0]).powf(2.7), [x], 1.0e-9),
            );
            record(
                "powf(-1.5)",
                check_all_orders("powf_neg", |a| v(a[0]).powf(-1.5), [x], 1.0e-9),
            );
            record(
                "powi(5)",
                check_all_orders("powi5", |a| v(a[0]).powi(5), [x], 1.0e-9),
            );
            record(
                "powi(-2)",
                check_all_orders("powi_neg2", |a| v(a[0]).powi(-2), [x], 1.0e-9),
            );
            // Negative arguments for the ops whose domain allows them.
            let y = -x;
            record(
                "recip(x<0)",
                check_all_orders("recip_neg", |a| v(a[0]).recip(), [y], 1.0e-9),
            );
            record(
                "atan(x<0)",
                check_all_orders("atan_neg", |a| v(a[0]).atan(), [y], 1.0e-9),
            );
            record(
                "erf(x<0)",
                check_all_orders("erf_neg", |a| v(a[0]).erf(), [y], 1.0e-9),
            );
            record(
                "powi(3,x<0)",
                check_all_orders("powi3_neg", |a| v(a[0]).powi(3), [y], 1.0e-9),
            );
        }
        for (name, e) in &worst {
            println!("jet3 unary {name:<12} max scaled fd error {e:.2e}");
        }
    }

    #[test]
    fn powi_low_orders_stay_finite_at_zero() {
        for p in 0..4i32 {
            let a = Local3::<1>::var(0, 0.0).powi(p);
            assert!(a.value.is_finite() && a.grad[0].is_finite());
            assert!(a.hess[0][0].is_finite() && a.third[0][0][0].is_finite());
        }
        // x^3 has a constant third derivative of 6.
        let a = Local3::<1>::var(0, 0.0).powi(3);
        assert!((a.third[0][0][0] - 6.0).abs() < 1.0e-12);
    }

    #[test]
    fn arithmetic_ops_match_finite_difference_chain() {
        let mut seed = 0xabcd_ef01_u64;
        let mut worst = 0.0_f64;
        for _ in 0..6 {
            let x = 0.5 + lcg(&mut seed);
            let y = 0.6 + lcg(&mut seed);
            let u = |a: [f64; 2]| Local3::<2>::var(0, a[0]);
            let w = |a: [f64; 2]| Local3::<2>::var(1, a[1]);
            worst = worst.max(check_all_orders("mul", |a| u(a).mul(&w(a)), [x, y], 1.0e-9));
            worst = worst.max(check_all_orders("div", |a| u(a).div(&w(a)), [x, y], 1.0e-9));
            worst = worst.max(check_all_orders("add", |a| u(a).add(&w(a)), [x, y], 1.0e-9));
            worst = worst.max(check_all_orders("sub", |a| u(a).sub(&w(a)), [x, y], 1.0e-9));
            worst = worst.max(check_all_orders("neg", |a| u(a).neg(), [x, y], 1.0e-9));
            worst = worst.max(check_all_orders("scale", |a| u(a).scale(-3.25), [x, y], 1.0e-9));
            worst =
                worst.max(check_all_orders("add_const", |a| u(a).add_const(2.5), [x, y], 1.0e-9));
            // Nested product of composites exercises mul against non-trivial
            // second and third derivative inputs on both factors.
            worst = worst.max(check_all_orders(
                "mul_composite",
                |a| u(a).exp().mul(&w(a).sqrt().recip()),
                [x, y],
                1.0e-9,
            ));
        }
        println!("jet3 arithmetic ops max scaled fd error {worst:.2e}");
    }

    #[test]
    fn linear_ops_have_exact_third_derivatives() {
        let x = 1.3;
        let y = 0.7;
        let u = Local3::<2>::var(0, x);
        let w = Local3::<2>::var(1, y);
        for a in [u.add(&w), u.sub(&w), u.neg(), u.scale(3.0), u.add_const(1.0)] {
            for i in 0..2 {
                for j in 0..2 {
                    assert_eq!(a.hess[i][j], 0.0);
                    for k in 0..2 {
                        assert_eq!(a.third[i][j][k], 0.0);
                    }
                }
            }
        }
    }

    /// Screened-Coulomb style composite in three Cartesian variables:
    /// `exp(-a r) erf(b r) / r` with `r = sqrt(x^2 + y^2 + z^2)`.
    fn screened_kernel(p: [f64; 3], a: f64, b: f64) -> Local3<3> {
        let x = Local3::<3>::var(0, p[0]);
        let y = Local3::<3>::var(1, p[1]);
        let z = Local3::<3>::var(2, p[2]);
        let r2 = x.mul(&x).add(&y.mul(&y)).add(&z.mul(&z));
        let r = r2.sqrt();
        let damp = r.scale(-a).exp();
        let sr = r.scale(b).erf();
        damp.mul(&sr).div(&r)
    }

    #[test]
    fn composite_three_variable_chain_matches_finite_difference() {
        let mut seed = 0x1357_9bdf_u64;
        let mut worst = 0.0_f64;
        for _ in 0..5 {
            let p = [
                0.6 + lcg(&mut seed),
                -0.4 - lcg(&mut seed),
                0.3 + lcg(&mut seed),
            ];
            worst = worst.max(check_all_orders(
                "screened",
                |q| screened_kernel(q, 0.8, 1.3),
                p,
                1.0e-8,
            ));
        }
        println!("jet3 N=3 composite exp(-a r) erf(b r)/r max scaled fd error {worst:.2e}");
    }

    #[test]
    fn composite_is_rotation_consistent_along_an_axis() {
        // On the x axis the mixed third derivatives that involve a single y or
        // z index must vanish by reflection symmetry.
        let a = screened_kernel([1.4, 0.0, 0.0], 0.8, 1.3);
        for (i, j, k) in [(0, 0, 1), (0, 0, 2), (0, 1, 2), (1, 1, 2), (1, 2, 2)] {
            assert!(
                a.third[i][j][k].abs() < 1.0e-12,
                "third[{i}][{j}][{k}] = {} should vanish on the x axis",
                a.third[i][j][k]
            );
        }
    }

    #[test]
    fn jet3_matches_local3_on_the_same_expression() {
        let p = [0.9_f64, -0.5, 0.4];
        let local = screened_kernel(p, 0.8, 1.3);

        let x = Jet3::var(0, p[0], 3);
        let y = Jet3::var(1, p[1], 3);
        let z = Jet3::var(2, p[2], 3);
        let r2 = x.mul(&x).add(&y.mul(&y)).add(&z.mul(&z));
        let r = r2.sqrt();
        let jet = r.scale(-0.8).exp().mul(&r.scale(1.3).erf()).div(&r);

        assert!((jet.value - local.value).abs() < 1.0e-14);
        for i in 0..3 {
            assert!((jet.grad[i] - local.grad[i]).abs() < 1.0e-13);
            for j in 0..3 {
                assert!((jet.hess_at(i, j) - local.hess[i][j]).abs() < 1.0e-12);
                for k in 0..3 {
                    assert!(
                        (jet.third_at(i, j, k) - local.third[i][j][k]).abs() < 1.0e-11,
                        "jet3 third[{i}][{j}][{k}] = {} vs local3 {}",
                        jet.third_at(i, j, k),
                        local.third[i][j][k]
                    );
                }
            }
        }
    }

    #[test]
    fn jet3_positions_seed_the_expected_variable_slots() {
        let pos = [Vec3::new(0.1, 0.2, 0.3), Vec3::new(-0.4, 0.5, 0.6)];
        let jets = jet3_positions(&pos);
        assert_eq!(jets.len(), 2);
        for (atom, axes) in jets.iter().enumerate() {
            for (axis, jet) in axes.iter().enumerate() {
                assert_eq!(jet.n, 6);
                for slot in 0..6 {
                    let want = if slot == 3 * atom + axis { 1.0 } else { 0.0 };
                    assert_eq!(jet.grad[slot], want);
                }
            }
        }
        let seeded = local3_position(pos[0]);
        assert_eq!(seeded[1].grad, [0.0, 1.0, 0.0]);
    }
}
