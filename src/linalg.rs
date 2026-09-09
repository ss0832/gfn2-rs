// SPDX-License-Identifier: GPL-3.0-or-later
use crate::error::{Gfn2Error, Result};
use faer::Side;
use std::ops::{Index, IndexMut};

#[derive(Debug)]
pub struct Matrix {
    rows: usize,
    cols: usize,
    data: Vec<f64>,
}

// ---------------------------------------------------------------------------
// Thread-local storage recycling for `Matrix`.
//
// The NN trainer keeps thousands of molecule evaluations in flight on a rayon
// pool, and every SCC iteration / tape node allocates nao^2-sized dense
// blocks. All of that funnels into the ONE process heap, whose lock convoy
// serializes the workers: on a 16-hardware-thread machine the prenormalize
// phase measured energies/forces 17.5/26.8 s at 4 threads but 40.7/103.2 s at
// 16 - negative scaling, with per-item work that holds no locks of its own.
// Recycling `Matrix` storage through a per-thread free list removes the heap
// from the allocation steady state on EVERY platform (no OS-specific heap
// settings involved).
//
// Semantics are unchanged: `zeros` hands out explicitly zeroed storage,
// `clone` overwrites every element it hands back, and buffer CONTENTS never
// leak between users. Blocks below `POOL_MIN_LEN` skip the pool - for them
// the bucket lookup would cost more than the allocation it avoids.
// ---------------------------------------------------------------------------

/// Smallest pooled buffer, in elements (nao^2 blocks qualify, 3x3 fry do not).
const POOL_MIN_LEN: usize = 128;
/// Free buffers retained per exact capacity class.
const POOL_MAX_PER_BUCKET: usize = 32;
/// Total retained capacity per thread, in bytes.
const POOL_MAX_RETAINED_BYTES: usize = 64 << 20;

#[derive(Default)]
struct BufferPool {
    buckets: std::collections::HashMap<usize, Vec<Vec<f64>>>,
    retained_bytes: usize,
}

impl BufferPool {
    /// A CLEARED (length 0) buffer with capacity exactly `len`, if one is free.
    fn take(&mut self, len: usize) -> Option<Vec<f64>> {
        let mut buf = self.buckets.get_mut(&len)?.pop()?;
        self.retained_bytes = self
            .retained_bytes
            .saturating_sub(8 * buf.capacity());
        buf.clear();
        Some(buf)
    }

    fn give(&mut self, buf: Vec<f64>) {
        let cap = buf.capacity();
        if cap < POOL_MIN_LEN || self.retained_bytes + 8 * cap > POOL_MAX_RETAINED_BYTES {
            return; // freed normally
        }
        let bucket = self.buckets.entry(cap).or_default();
        if bucket.len() < POOL_MAX_PER_BUCKET {
            self.retained_bytes += 8 * cap;
            bucket.push(buf);
        }
    }
}

thread_local! {
    static MATRIX_POOL: std::cell::RefCell<BufferPool> =
        std::cell::RefCell::new(BufferPool::default());
}

/// A cleared pooled buffer for `len` elements, or `None` (too small, TLS gone,
/// or nothing cached) - the caller then allocates normally.
fn pool_take(len: usize) -> Option<Vec<f64>> {
    if len < POOL_MIN_LEN {
        return None;
    }
    MATRIX_POOL
        .try_with(|p| p.borrow_mut().take(len))
        .ok()
        .flatten()
}

fn pool_zeroed(len: usize) -> Vec<f64> {
    match pool_take(len) {
        Some(mut buf) => {
            buf.resize(len, 0.0);
            buf
        }
        None => vec![0.0; len],
    }
}

fn pool_copy(src: &[f64]) -> Vec<f64> {
    match pool_take(src.len()) {
        Some(mut buf) => {
            buf.extend_from_slice(src);
            buf
        }
        None => src.to_vec(),
    }
}

impl Drop for Matrix {
    fn drop(&mut self) {
        let data = std::mem::take(&mut self.data);
        if data.capacity() >= POOL_MIN_LEN {
            // During thread teardown the TLS slot may already be destroyed;
            // `try_with` then never runs the closure and `data` frees normally.
            let _ = MATRIX_POOL.try_with(move |p| p.borrow_mut().give(data));
        }
    }
}

impl Clone for Matrix {
    fn clone(&self) -> Self {
        Self {
            rows: self.rows,
            cols: self.cols,
            data: pool_copy(&self.data),
        }
    }

    fn clone_from(&mut self, source: &Self) {
        self.rows = source.rows;
        self.cols = source.cols;
        self.data.clear();
        self.data.extend_from_slice(&source.data);
    }
}

#[derive(Clone, Debug)]
pub struct EigenDecomposition {
    pub values: Vec<f64>,
    /// Eigenvectors are stored column-wise in a dense row-major matrix.
    pub vectors: Matrix,
}

#[derive(Clone, Debug)]
pub struct LowdinOrthogonalizer {
    /// Symmetric orthogonalizer X = S^{-1/2}.
    pub x: Matrix,
    /// Cached transpose of X. For Lowdin X this is numerically symmetric, but
    /// storing it once avoids repeated allocation in SCF loops.
    pub xt: Matrix,
}

impl Matrix {
    pub fn zeros(rows: usize, cols: usize) -> Self {
        Self {
            rows,
            cols,
            data: pool_zeroed(rows * cols),
        }
    }
    pub fn identity(n: usize) -> Self {
        let mut out = Self::zeros(n, n);
        for i in 0..n {
            out[(i, i)] = 1.0;
        }
        out
    }
    pub fn from_vec(rows: usize, cols: usize, data: Vec<f64>) -> Result<Self> {
        if data.len() != rows * cols {
            return Err(Gfn2Error::InvalidInput(format!(
                "matrix data length {} does not match {rows}x{cols}",
                data.len()
            )));
        }
        Ok(Self { rows, cols, data })
    }
    #[inline]
    pub fn rows(&self) -> usize {
        self.rows
    }
    #[inline]
    pub fn cols(&self) -> usize {
        self.cols
    }
    #[inline]
    pub fn as_slice(&self) -> &[f64] {
        &self.data
    }
    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [f64] {
        &mut self.data
    }
    pub fn transpose(&self) -> Self {
        let mut out = Self::zeros(self.cols, self.rows);
        for i in 0..self.rows {
            for j in 0..self.cols {
                out[(j, i)] = self[(i, j)];
            }
        }
        out
    }
    pub fn matmul(&self, rhs: &Self) -> Result<Self> {
        matmul_dense(self, rhs)
    }
    pub fn max_abs_diff(&self, rhs: &Self) -> f64 {
        self.data
            .iter()
            .zip(rhs.data.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max)
    }
    pub fn column(&self, col: usize) -> Vec<f64> {
        (0..self.rows).map(|i| self[(i, col)]).collect()
    }
    pub fn symmetrize_from_lower(&mut self) {
        for i in 0..self.rows {
            for j in 0..i {
                self[(j, i)] = self[(i, j)];
            }
        }
    }
}

impl Index<(usize, usize)> for Matrix {
    type Output = f64;
    fn index(&self, index: (usize, usize)) -> &Self::Output {
        &self.data[index.0 * self.cols + index.1]
    }
}
impl IndexMut<(usize, usize)> for Matrix {
    fn index_mut(&mut self, index: (usize, usize)) -> &mut Self::Output {
        &mut self.data[index.0 * self.cols + index.1]
    }
}

pub fn symmetric_eigen_jacobi(
    input: &Matrix,
    tol: f64,
    max_sweeps: usize,
) -> Result<EigenDecomposition> {
    let _ = (tol, max_sweeps);
    if input.rows != input.cols {
        return Err(Gfn2Error::InvalidInput(
            "symmetric eigensolver requires a square matrix".to_string(),
        ));
    }
    let n = input.rows;
    if n == 0 {
        return Ok(EigenDecomposition {
            values: Vec::new(),
            vectors: Matrix::zeros(0, 0),
        });
    }
    if n == 1 {
        return Ok(EigenDecomposition {
            values: vec![input[(0, 0)]],
            vectors: Matrix::identity(1),
        });
    }

    // View over the row-major storage; no input copy. For a numerically
    // symmetric input reading either triangle is equivalent (the row-major
    // view is the transpose of the column-major interpretation).
    let eig = faer::MatRef::from_row_major_slice(input.as_slice(), n, n)
        .self_adjoint_eigen(Side::Lower)
        .map_err(|err| {
            Gfn2Error::InvalidInput(format!("faer symmetric eigensolver failed: {err:?}"))
        })?;
    let mut values = Vec::with_capacity(n);
    for value in eig.S().column_vector().iter() {
        values.push(*value);
    }
    let u = eig.U();
    let mut vectors = Matrix::zeros(n, n);
    for j in 0..n {
        for i in 0..n {
            vectors[(i, j)] = u[(i, j)];
        }
    }
    Ok(EigenDecomposition { values, vectors })
}

pub fn lowdin_orthogonalizer(s: &Matrix, tol: f64) -> Result<LowdinOrthogonalizer> {
    if s.rows != s.cols {
        return Err(Gfn2Error::InvalidInput(
            "Lowdin orthogonalizer requires a square overlap matrix".to_string(),
        ));
    }
    let n = s.rows;
    let seig = symmetric_eigen_jacobi(s, tol, 100 * n.max(1) * n.max(1))?;
    let mut scaled_vectors = Matrix::zeros(n, n);
    for a in 0..n {
        let lambda = seig.values[a];
        if lambda <= tol {
            return Err(Gfn2Error::InvalidInput(format!(
                "overlap matrix is not positive definite; eigenvalue {a} = {lambda:.3e}"
            )));
        }
        let fac = 1.0 / lambda.sqrt();
        for i in 0..n {
            scaled_vectors[(i, a)] = seig.vectors[(i, a)] * fac;
        }
    }
    let x = matmul_dense(&scaled_vectors, &seig.vectors.transpose())?;
    let xt = x.transpose();
    Ok(LowdinOrthogonalizer { x, xt })
}

pub fn lowdin_solve_with_orthogonalizer(
    h: &Matrix,
    orth: &LowdinOrthogonalizer,
    tol: f64,
) -> Result<EigenDecomposition> {
    if h.rows != h.cols || h.rows != orth.x.rows || h.cols != orth.x.cols {
        return Err(Gfn2Error::InvalidInput(
            "generalized eigensolver/orthogonalizer shape mismatch".to_string(),
        ));
    }
    let n = h.rows;
    let h_orth = lowdin_congruence_transform(h, orth)?;
    let eig = symmetric_eigen_jacobi(&h_orth, tol, 100 * n.max(1) * n.max(1))?;
    let coeff = matmul_dense(&orth.x, &eig.vectors)?;
    Ok(EigenDecomposition {
        values: eig.values,
        vectors: coeff,
    })
}

pub fn column_weighted_gram(c: &Matrix, weights: &[f64]) -> Result<Matrix> {
    if c.cols != weights.len() {
        return Err(Gfn2Error::InvalidInput(format!(
            "column-weighted Gram shape mismatch: matrix has {} columns but {} weights were provided",
            c.cols,
            weights.len()
        )));
    }
    if c.rows == 0 {
        return Ok(Matrix::zeros(0, 0));
    }
    let mut scaled = Matrix::zeros(c.rows, c.cols);
    for col in 0..c.cols {
        let weight = weights[col];
        if weight == 0.0 {
            continue;
        }
        for row in 0..c.rows {
            scaled[(row, col)] = c[(row, col)] * weight;
        }
    }
    let mut out = matmul_dense(&scaled, &c.transpose())?;
    for i in 0..out.rows {
        for j in 0..i {
            let avg = 0.5 * (out[(i, j)] + out[(j, i)]);
            out[(i, j)] = avg;
            out[(j, i)] = avg;
        }
    }
    Ok(out)
}

pub fn matrix_vector_product(a: &Matrix, x: &[f64]) -> Result<Vec<f64>> {
    if a.cols != x.len() {
        return Err(Gfn2Error::InvalidInput(format!(
            "matrix-vector shape mismatch: {}x{} times {}",
            a.rows,
            a.cols,
            x.len()
        )));
    }
    if a.rows == 0 {
        return Ok(Vec::new());
    }
    // Same treatment as `matmul_dense` (which documents the transpose
    // identity): `y = A x` becomes `y^T = x^T A^T`, so every operand is a
    // column-major view of storage that already exists. The old version
    // allocated and filled a full n^2 faer copy of `A` for each matvec.
    let mut out = vec![0.0_f64; a.rows];
    faer::linalg::matmul::matmul(
        faer::MatMut::from_column_major_slice_mut(&mut out, 1, a.rows),
        faer::Accum::Replace,
        faer::MatRef::from_column_major_slice(x, 1, x.len()),
        faer::MatRef::from_column_major_slice(a.as_slice(), a.cols, a.rows),
        1.0,
        faer::Par::Seq,
    );
    Ok(out)
}

pub fn row_gram(rows: &[Vec<f64>]) -> Result<Matrix> {
    let m = rows.len();
    if m == 0 {
        return Ok(Matrix::zeros(0, 0));
    }
    let n = rows[0].len();
    let mut data = Vec::with_capacity(m * n);
    for row in rows {
        if row.len() != n {
            return Err(Gfn2Error::InvalidInput(
                "row Gram input has inconsistent row lengths".to_string(),
            ));
        }
        data.extend_from_slice(row);
    }
    let r = Matrix::from_vec(m, n, data)?;
    r.matmul(&r.transpose())
}

fn lowdin_congruence_transform(h: &Matrix, orth: &LowdinOrthogonalizer) -> Result<Matrix> {
    let n = h.rows;
    if h.cols != n || orth.x.rows != n || orth.x.cols != n || orth.xt.rows != n || orth.xt.cols != n
    {
        return Err(Gfn2Error::InvalidInput(
            "Lowdin transform shape mismatch".to_string(),
        ));
    }
    let hx = matmul_dense(h, &orth.x)?;
    matmul_dense(&orth.xt, &hx)
}

fn matmul_dense(a: &Matrix, b: &Matrix) -> Result<Matrix> {
    if a.cols != b.rows {
        return Err(Gfn2Error::InvalidInput(format!(
            "matrix multiply shape mismatch: {}x{} times {}x{}",
            a.rows, a.cols, b.rows, b.cols
        )));
    }
    // Zero-copy views plus a pooled destination. The previous version built
    // two full faer copies of the inputs with `Mat::from_fn` and then read the
    // faer product back element by element: three n^2 allocations and three
    // n^2 scalar loops around every multiply, which is a large share of the
    // trainer's allocator traffic (see the pool note above).
    //
    // The views use the TRANSPOSE identity so faer still sees its native
    // column-major layout: our row-major `M (r x c)` buffer is exactly a
    // column-major `M^T (c x r)`, and `C = A B` is `C^T = B^T A^T`. Nothing is
    // permuted in memory - only how the same bytes are addressed.
    //
    // `Par::Seq` is what the operator-`*` path used (faer's rayon feature is
    // off), so the arithmetic and its ordering are unchanged.
    let mut out = Matrix::zeros(a.rows, b.cols);
    faer::linalg::matmul::matmul(
        faer::MatMut::from_column_major_slice_mut(out.as_mut_slice(), b.cols, a.rows),
        faer::Accum::Replace,
        faer::MatRef::from_column_major_slice(b.as_slice(), b.cols, b.rows),
        faer::MatRef::from_column_major_slice(a.as_slice(), a.cols, a.rows),
        1.0,
        faer::Par::Seq,
    );
    Ok(out)
}

pub fn lowdin_solve_generalized(h: &Matrix, s: &Matrix, tol: f64) -> Result<EigenDecomposition> {
    if h.rows != h.cols || s.rows != s.cols || h.rows != s.rows {
        return Err(Gfn2Error::InvalidInput(
            "generalized eigensolver requires same-size square H and S".to_string(),
        ));
    }
    let orth = lowdin_orthogonalizer(s, tol)?;
    lowdin_solve_with_orthogonalizer(h, &orth, tol)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The one way the storage pool can go wrong: handing back a recycled
    /// buffer that still holds the previous user's numbers. `Matrix::zeros`
    /// is the constructor every SCC iteration, every tape node and every
    /// family block builder calls, so a stale element there would corrupt
    /// results silently rather than fail loudly.
    ///
    /// libtest gives each test its own thread, so the thread-local pool
    /// starts empty and the free list is LIFO — the buffer recycled below is
    /// deterministically the one just dropped.
    #[test]
    fn pooled_matrix_storage_is_recycled_and_zeroed() {
        let n = 16; // 256 elements, comfortably above POOL_MIN_LEN
        let recycled = {
            let mut m = Matrix::zeros(n, n);
            for v in m.as_mut_slice() {
                *v = 7.5;
            }
            // Compared, never dereferenced.
            m.as_slice().as_ptr()
        };
        let again = Matrix::zeros(n, n);
        assert_eq!(
            again.as_slice().as_ptr(),
            recycled,
            "the pool did not recycle the dropped buffer"
        );
        assert!(
            again.as_slice().iter().all(|&v| v == 0.0),
            "recycled storage was handed back holding stale values"
        );
        drop(again);

        // A clone draws from the same pool and must carry the SOURCE's
        // contents, not whatever the recycled buffer held.
        let mut src = Matrix::zeros(n, n);
        src.as_mut_slice()[3] = -2.25;
        src.as_mut_slice()[200] = 11.0;
        let copy = src.clone();
        assert_eq!(copy.as_slice(), src.as_slice());
        assert_eq!(copy.rows(), n);
        assert_eq!(copy.cols(), n);

        // `clone_from` reuses the destination's storage; same contract.
        let mut dst = Matrix::zeros(n, n);
        for v in dst.as_mut_slice() {
            *v = 3.0;
        }
        dst.clone_from(&src);
        assert_eq!(dst.as_slice(), src.as_slice());
    }

    /// The faer views address the same bytes as the old element-by-element
    /// copies did. A transposed view or a swapped operand would still produce
    /// a plausible matrix, so this pins the product against the textbook
    /// triple loop on a NON-SQUARE, non-symmetric case (square symmetric
    /// inputs hide exactly those mistakes).
    #[test]
    fn matmul_and_matvec_match_the_naive_definition() {
        let (m, k, n) = (3usize, 4usize, 2usize);
        let mut a = Matrix::zeros(m, k);
        for i in 0..m {
            for j in 0..k {
                a[(i, j)] = (i * 7 + j * 3 + 1) as f64 * 0.25;
            }
        }
        let mut b = Matrix::zeros(k, n);
        for i in 0..k {
            for j in 0..n {
                b[(i, j)] = (i as f64) - 2.0 * (j as f64) + 0.5;
            }
        }
        let c = a.matmul(&b).unwrap();
        assert_eq!((c.rows(), c.cols()), (m, n));
        for i in 0..m {
            for j in 0..n {
                let want: f64 = (0..k).map(|t| a[(i, t)] * b[(t, j)]).sum();
                assert!(
                    (c[(i, j)] - want).abs() < 1.0e-12,
                    "matmul[{i},{j}] = {} but the definition gives {want}",
                    c[(i, j)]
                );
            }
        }
        let x: Vec<f64> = (0..k).map(|t| 1.5 - 0.75 * t as f64).collect();
        let y = matrix_vector_product(&a, &x).unwrap();
        assert_eq!(y.len(), m);
        for (i, &got) in y.iter().enumerate() {
            let want: f64 = (0..k).map(|t| a[(i, t)] * x[t]).sum();
            assert!(
                (got - want).abs() < 1.0e-12,
                "matvec[{i}] = {got} but the definition gives {want}"
            );
        }
    }
}
