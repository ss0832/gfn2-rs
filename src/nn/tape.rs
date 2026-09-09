// SPDX-License-Identifier: GPL-3.0-or-later
//! **EXPERIMENTAL** minimal reverse-mode automatic differentiation over dense
//! `f64` matrices for the NN-xTB encoder and heads.
//!
//! The op set is deliberately closed and small — every MACE building block
//! reduces to these kernels (the full tensor-product algebra collapses into
//! [`Tape::cg_contract`] with precomputed coefficient triples):
//!
//! * [`Tape::matmul`], [`Tape::add_bias`], [`Tape::silu`] — the MLP heads,
//! * [`Tape::gather`], [`Tape::segment_sum`] — edge scatter/gather,
//! * [`Tape::hadamard`], [`Tape::hadamard_broadcast`], [`Tape::scale`],
//!   [`Tape::add`], [`Tape::sum`] — glue,
//! * [`Tape::cg_contract`] — sparse bilinear `out[i,c] += w * a[j,c] * b[k,c]`
//!   over precomputed Clebsch-Gordan triples `(i, j, k, w)`,
//! * [`Tape::clamp_ste`] — the bounded parameter shift
//!   `B(x) = clamp(s*x, [-limit, limit])` with a straight-through estimator
//!   backward (`dB/dx := s`), as used by the PSPN heads.
//!
//! [`Tape::backward`] is seed-injected: the caller provides one adjoint seed
//! per output node (e.g. one per parameter head) and receives adjoints for
//! every node, from which it reads the leaves it cares about (network weights
//! for training, geometric feature leaves for the exact-force reverse pass).
//! Gradient accumulation is single-threaded and orderd by node id, so results
//! are bit-reproducible.

use crate::error::{Gfn2Error, Result};
use crate::linalg::Matrix;
use std::sync::Arc;

/// Handle to a node in a [`Tape`].
pub type NodeId = usize;

/// Precomputed sparse bilinear coefficient table for [`Tape::cg_contract`].
///
/// `out[i, ch] = sum over triples (i, j, k, w): w * a[j, ch] * b[k, ch]`,
/// with `a`/`b`/`out` sharing the channel dimension (columns).
#[derive(Clone, Debug)]
pub struct CgTable {
    pub out_rows: usize,
    pub a_rows: usize,
    pub b_rows: usize,
    /// `(out_row, a_row, b_row, coeff)`.
    pub triples: Vec<(u32, u32, u32, f64)>,
}

impl CgTable {
    pub fn validate(&self) -> Result<()> {
        for &(i, j, k, _) in &self.triples {
            if i as usize >= self.out_rows
                || j as usize >= self.a_rows
                || k as usize >= self.b_rows
            {
                return Err(Gfn2Error::InvalidInput(format!(
                    "CG triple ({i}, {j}, {k}) exceeds table shape {}x{}x{}",
                    self.out_rows, self.a_rows, self.b_rows
                )));
            }
        }
        Ok(())
    }
}

#[derive(Clone, Debug)]
enum Op {
    Leaf,
    MatMul { a: NodeId, b: NodeId },
    Add { a: NodeId, b: NodeId },
    Scale { x: NodeId, c: f64 },
    AddBias { x: NodeId, bias: NodeId },
    Silu { x: NodeId },
    Hadamard { a: NodeId, b: NodeId },
    HadamardBroadcast { x: NodeId, s: NodeId },
    SegmentSum { x: NodeId, segments: Arc<Vec<usize>> },
    Gather { x: NodeId, index: Arc<Vec<usize>> },
    CgContract { a: NodeId, b: NodeId, table: Arc<CgTable> },
    // `limit` is applied at forward time only; the straight-through backward
    // deliberately ignores saturation, so the op does not store it.
    ClampSte { x: NodeId, scale: f64 },
    // The SMOOTH bound `limit * tanh(scale * x / limit)`. Unlike `ClampSte`
    // this one keeps `limit`, because every derivative depends on it: the op
    // exists precisely so that the derivative is exact everywhere instead of
    // exact-in-the-interior.
    SmoothBound { x: NodeId, scale: f64, limit: f64 },
    Sum { x: NodeId },
}

/// First and second derivatives of `B(x) = limit * tanh(scale * x / limit)`
/// at the input value `x`.
///
/// Written in terms of `t = tanh(scale x / limit) = B(x)/limit` so both come
/// out of one `tanh` call:
///
/// ```text
/// B'(x)  = scale (1 - t^2)
/// B''(x) = -2 scale^2 / limit * t (1 - t^2)
/// ```
#[inline]
fn smooth_bound_derivatives(x: f64, scale: f64, limit: f64) -> (f64, f64) {
    let (d1, d2, _) = smooth_bound_derivatives3(x, scale, limit);
    (d1, d2)
}

/// [`smooth_bound_derivatives`] plus the THIRD derivative, which the
/// third-order tape passes need:
///
/// ```text
/// B'''(x) = -2 scale^3 / limit^2 * (1 - 3 t^2)(1 - t^2)
/// ```
///
/// obtained by differentiating `B'' = -(2 scale^2 / limit)(t - t^3)` once more
/// through `dt/dx = (scale/limit)(1 - t^2)`.
#[inline]
fn smooth_bound_derivatives3(x: f64, scale: f64, limit: f64) -> (f64, f64, f64) {
    let t = (scale * x / limit).tanh();
    let sech2 = 1.0 - t * t;
    (
        scale * sech2,
        -2.0 * scale * scale / limit * t * sech2,
        -2.0 * scale * scale * scale / (limit * limit) * (1.0 - 3.0 * t * t) * sech2,
    )
}

/// First three derivatives of `silu(x) = x sigma(x)`.
///
/// ```text
/// sigma'   = sp = s(1-s)
/// sigma''  = spp = sp (1 - 2s)
/// sigma''' = spp (1 - 2s) - 2 sp^2
/// silu'    = s + x sp
/// silu''   = 2 sp + x spp
/// silu'''  = 3 spp + x sigma'''
/// ```
#[inline]
fn silu_derivatives3(x: f64) -> (f64, f64, f64) {
    let s = sigmoid(x);
    let sp = s * (1.0 - s);
    let spp = sp * (1.0 - 2.0 * s);
    let sppp = spp * (1.0 - 2.0 * s) - 2.0 * sp * sp;
    (s + x * sp, 2.0 * sp + x * spp, 3.0 * spp + x * sppp)
}

#[derive(Clone, Debug)]
struct Node {
    op: Op,
    value: Matrix,
}

/// Reverse-mode AD tape. Build the graph with the op methods, then call
/// [`Tape::backward`] with adjoint seeds on output nodes.
#[derive(Default)]
pub struct Tape {
    nodes: Vec<Node>,
}

#[inline]
fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

impl Tape {
    pub fn new() -> Self {
        Self { nodes: Vec::new() }
    }

    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// Value of a node.
    pub fn value(&self, id: NodeId) -> &Matrix {
        &self.nodes[id].value
    }

    fn push(&mut self, op: Op, value: Matrix) -> NodeId {
        self.nodes.push(Node { op, value });
        self.nodes.len() - 1
    }

    fn shape(&self, id: NodeId) -> (usize, usize) {
        (self.nodes[id].value.rows(), self.nodes[id].value.cols())
    }

    /// Register an input or parameter tensor.
    pub fn leaf(&mut self, value: Matrix) -> NodeId {
        self.push(Op::Leaf, value)
    }

    /// `(m x k) . (k x n)`.
    pub fn matmul(&mut self, a: NodeId, b: NodeId) -> Result<NodeId> {
        let value = self.nodes[a].value.matmul(&self.nodes[b].value)?;
        Ok(self.push(Op::MatMul { a, b }, value))
    }

    /// Elementwise sum of two same-shape tensors.
    pub fn add(&mut self, a: NodeId, b: NodeId) -> Result<NodeId> {
        if self.shape(a) != self.shape(b) {
            return Err(Gfn2Error::InvalidInput(
                "tape add: shape mismatch".to_string(),
            ));
        }
        let mut value = self.nodes[a].value.clone();
        for (v, s) in value
            .as_mut_slice()
            .iter_mut()
            .zip(self.nodes[b].value.as_slice())
        {
            *v += *s;
        }
        Ok(self.push(Op::Add { a, b }, value))
    }

    /// Multiply every entry by the constant `c`.
    pub fn scale(&mut self, x: NodeId, c: f64) -> NodeId {
        let mut value = self.nodes[x].value.clone();
        for v in value.as_mut_slice() {
            *v *= c;
        }
        self.push(Op::Scale { x, c }, value)
    }

    /// `(m x n) + broadcast of a `(1 x n)` bias over rows.
    pub fn add_bias(&mut self, x: NodeId, bias: NodeId) -> Result<NodeId> {
        let (rows, cols) = self.shape(x);
        if self.shape(bias) != (1, cols) {
            return Err(Gfn2Error::InvalidInput(format!(
                "tape add_bias: bias must be 1x{cols}"
            )));
        }
        let mut value = self.nodes[x].value.clone();
        for r in 0..rows {
            for c in 0..cols {
                value[(r, c)] += self.nodes[bias].value[(0, c)];
            }
        }
        Ok(self.push(Op::AddBias { x, bias }, value))
    }

    /// SiLU activation `x * sigmoid(x)`, elementwise.
    pub fn silu(&mut self, x: NodeId) -> NodeId {
        let mut value = self.nodes[x].value.clone();
        for v in value.as_mut_slice() {
            *v *= sigmoid(*v);
        }
        self.push(Op::Silu { x }, value)
    }

    /// Elementwise product of two same-shape tensors.
    pub fn hadamard(&mut self, a: NodeId, b: NodeId) -> Result<NodeId> {
        if self.shape(a) != self.shape(b) {
            return Err(Gfn2Error::InvalidInput(
                "tape hadamard: shape mismatch".to_string(),
            ));
        }
        let mut value = self.nodes[a].value.clone();
        for (v, s) in value
            .as_mut_slice()
            .iter_mut()
            .zip(self.nodes[b].value.as_slice())
        {
            *v *= *s;
        }
        Ok(self.push(Op::Hadamard { a, b }, value))
    }

    /// Row-scale: `(m x n)` times the broadcast of an `(m x 1)` column.
    pub fn hadamard_broadcast(&mut self, x: NodeId, s: NodeId) -> Result<NodeId> {
        let (rows, cols) = self.shape(x);
        if self.shape(s) != (rows, 1) {
            return Err(Gfn2Error::InvalidInput(format!(
                "tape hadamard_broadcast: scale must be {rows}x1"
            )));
        }
        let mut value = self.nodes[x].value.clone();
        for r in 0..rows {
            let f = self.nodes[s].value[(r, 0)];
            for c in 0..cols {
                value[(r, c)] *= f;
            }
        }
        Ok(self.push(Op::HadamardBroadcast { x, s }, value))
    }

    /// Sum rows into `nseg` segment rows: `out[segments[r], :] += x[r, :]`.
    pub fn segment_sum(
        &mut self,
        x: NodeId,
        segments: Arc<Vec<usize>>,
        nseg: usize,
    ) -> Result<NodeId> {
        let (rows, cols) = self.shape(x);
        if segments.len() != rows {
            return Err(Gfn2Error::InvalidInput(
                "tape segment_sum: segment index length must equal row count".to_string(),
            ));
        }
        if let Some(&bad) = segments.iter().find(|&&s| s >= nseg) {
            return Err(Gfn2Error::InvalidInput(format!(
                "tape segment_sum: segment {bad} out of range {nseg}"
            )));
        }
        let mut value = Matrix::zeros(nseg, cols);
        {
            // Row-slice form of the same accumulation: identical operand
            // order, no per-element bounds check.
            let src = self.nodes[x].value.as_slice();
            let dst = value.as_mut_slice();
            for (r, &seg) in segments.iter().enumerate() {
                let (s, d) = (r * cols, seg * cols);
                for c in 0..cols {
                    dst[d + c] += src[s + c];
                }
            }
        }
        Ok(self.push(Op::SegmentSum { x, segments }, value))
    }

    /// Row gather: `out[r, :] = x[index[r], :]`.
    pub fn gather(&mut self, x: NodeId, index: Arc<Vec<usize>>) -> Result<NodeId> {
        let (rows, cols) = self.shape(x);
        if let Some(&bad) = index.iter().find(|&&i| i >= rows) {
            return Err(Gfn2Error::InvalidInput(format!(
                "tape gather: row {bad} out of range {rows}"
            )));
        }
        let mut value = Matrix::zeros(index.len(), cols);
        {
            let source = self.nodes[x].value.as_slice();
            let dst = value.as_mut_slice();
            for (r, &src) in index.iter().enumerate() {
                dst[r * cols..(r + 1) * cols]
                    .copy_from_slice(&source[src * cols..src * cols + cols]);
            }
        }
        Ok(self.push(Op::Gather { x, index }, value))
    }

    /// Sparse per-channel bilinear contraction over `table.triples`.
    ///
    /// When `a` has a single column it is broadcast across the channels of
    /// `b` (`out[i, c] += w * a[j, 0] * b[k, c]`) — used for the channel-free
    /// spherical-harmonic side of the encoder edge coupling.
    pub fn cg_contract(&mut self, a: NodeId, b: NodeId, table: Arc<CgTable>) -> Result<NodeId> {
        let (a_rows, a_cols) = self.shape(a);
        let (b_rows, b_cols) = self.shape(b);
        if a_cols != b_cols && a_cols != 1 {
            return Err(Gfn2Error::InvalidInput(
                "tape cg_contract: channel count mismatch (a must match b or be 1-column)"
                    .to_string(),
            ));
        }
        if a_rows != table.a_rows || b_rows != table.b_rows {
            return Err(Gfn2Error::InvalidInput(format!(
                "tape cg_contract: operand rows {a_rows}/{b_rows} do not match table {}x{}",
                table.a_rows, table.b_rows
            )));
        }
        table.validate()?;
        let broadcast_a = a_cols == 1 && b_cols != 1;
        let mut value = Matrix::zeros(table.out_rows, b_cols);
        {
            // Row-slice form of the same triple walk: identical arithmetic and
            // accumulation order, no per-element bounds check.
            let av_all = self.nodes[a].value.as_slice();
            let bv_all = self.nodes[b].value.as_slice();
            let out = value.as_mut_slice();
            for &(i, j, k, w) in &table.triples {
                let (i, j, k) = (i as usize, j as usize, k as usize);
                let brow = &bv_all[k * b_cols..k * b_cols + b_cols];
                let orow = &mut out[i * b_cols..i * b_cols + b_cols];
                if broadcast_a {
                    let av = av_all[j];
                    for c in 0..b_cols {
                        orow[c] += w * av * brow[c];
                    }
                } else {
                    let arow = &av_all[j * a_cols..j * a_cols + a_cols];
                    for c in 0..b_cols {
                        orow[c] += w * arow[c] * brow[c];
                    }
                }
            }
        }
        Ok(self.push(Op::CgContract { a, b, table }, value))
    }

    /// Bounded shift `clamp(scale * x, [-limit, limit])` with a
    /// straight-through backward (`d/dx := scale`, saturation ignored).
    pub fn clamp_ste(&mut self, x: NodeId, scale: f64, limit: f64) -> NodeId {
        let mut value = self.nodes[x].value.clone();
        for v in value.as_mut_slice() {
            *v = (*v * scale).clamp(-limit, limit);
        }
        self.push(Op::ClampSte { x, scale }, value)
    }

    /// Smooth bounded shift `B(x) = limit * tanh(scale * x / limit)`.
    ///
    /// The `C^infinity` alternative to [`Self::clamp_ste`], and the reason it
    /// exists: `B` agrees with `clamp(scale x, +-limit)` to third order in
    /// small `x` (`tanh u = u - u^3/3 + ...`) and saturates to the same bound,
    /// but it is analytic, so its FIRST, SECOND and THIRD derivatives are
    /// exact everywhere instead of exact only where the hard clamp is
    /// inactive. Under the hard clamp a head that reaches the bound puts a
    /// kink in the PES - the force jumps, the Hessian carries a delta and the
    /// third derivative does not exist - and the straight-through convention
    /// hides that behind a smooth-looking number. Here there is nothing to
    /// hide: the bound is approached, never met.
    pub fn smooth_bound(&mut self, x: NodeId, scale: f64, limit: f64) -> NodeId {
        let mut value = self.nodes[x].value.clone();
        for v in value.as_mut_slice() {
            *v = limit * (scale * *v / limit).tanh();
        }
        self.push(Op::SmoothBound { x, scale, limit }, value)
    }

    /// Sum of every entry, as a `1x1` tensor.
    pub fn sum(&mut self, x: NodeId) -> NodeId {
        let total: f64 = self.nodes[x].value.as_slice().iter().sum();
        let value = Matrix::from_vec(1, 1, vec![total]).expect("1x1");
        self.push(Op::Sum { x }, value)
    }

    /// Reverse pass. `seeds` assigns an adjoint to each listed node (shapes
    /// must match the node values); the return value holds the accumulated
    /// adjoint of every node (`None` where no gradient flowed).
    pub fn backward(&self, seeds: &[(NodeId, Matrix)]) -> Result<Vec<Option<Matrix>>> {
        let mut grads: Vec<Option<Matrix>> = vec![None; self.nodes.len()];
        for (id, seed) in seeds {
            let (rows, cols) = self.shape(*id);
            if seed.rows() != rows || seed.cols() != cols {
                return Err(Gfn2Error::InvalidInput(format!(
                    "tape backward: seed shape {}x{} does not match node {}x{}",
                    seed.rows(),
                    seed.cols(),
                    rows,
                    cols
                )));
            }
            accumulate(&mut grads[*id], seed, rows, cols);
        }
        for id in (0..self.nodes.len()).rev() {
            // Every op only references STRICTLY EARLIER nodes, so once the
            // reverse sweep reaches `id` its adjoint is final: move it out for
            // the duration of the fan-out (avoiding a full matrix clone per
            // node) and put it back afterwards.
            let Some(g) = grads[id].take() else {
                continue;
            };
            match &self.nodes[id].op {
                Op::Leaf => {}
                Op::MatMul { a, b } => {
                    let ga = g.matmul(&self.nodes[*b].value.transpose())?;
                    let gb = self.nodes[*a].value.transpose().matmul(&g)?;
                    let sa = self.shape(*a);
                    let sb = self.shape(*b);
                    accumulate(&mut grads[*a], &ga, sa.0, sa.1);
                    accumulate(&mut grads[*b], &gb, sb.0, sb.1);
                }
                Op::Add { a, b } => {
                    let (rows, cols) = self.shape(*a);
                    accumulate(&mut grads[*a], &g, rows, cols);
                    accumulate(&mut grads[*b], &g, rows, cols);
                }
                Op::Scale { x, c } => {
                    let mut gx = g.clone();
                    for v in gx.as_mut_slice() {
                        *v *= *c;
                    }
                    let (rows, cols) = self.shape(*x);
                    accumulate(&mut grads[*x], &gx, rows, cols);
                }
                Op::AddBias { x, bias } => {
                    let (rows, cols) = self.shape(*x);
                    accumulate(&mut grads[*x], &g, rows, cols);
                    let mut gb = Matrix::zeros(1, cols);
                    for r in 0..rows {
                        for c in 0..cols {
                            gb[(0, c)] += g[(r, c)];
                        }
                    }
                    accumulate(&mut grads[*bias], &gb, 1, cols);
                }
                Op::Silu { x } => {
                    let (rows, cols) = self.shape(*x);
                    let mut gx = Matrix::zeros(rows, cols);
                    for r in 0..rows {
                        for c in 0..cols {
                            let v = self.nodes[*x].value[(r, c)];
                            let s = sigmoid(v);
                            gx[(r, c)] = g[(r, c)] * (s + v * s * (1.0 - s));
                        }
                    }
                    accumulate(&mut grads[*x], &gx, rows, cols);
                }
                Op::Hadamard { a, b } => {
                    let (rows, cols) = self.shape(*a);
                    let mut ga = Matrix::zeros(rows, cols);
                    let mut gb = Matrix::zeros(rows, cols);
                    for r in 0..rows {
                        for c in 0..cols {
                            ga[(r, c)] = g[(r, c)] * self.nodes[*b].value[(r, c)];
                            gb[(r, c)] = g[(r, c)] * self.nodes[*a].value[(r, c)];
                        }
                    }
                    accumulate(&mut grads[*a], &ga, rows, cols);
                    accumulate(&mut grads[*b], &gb, rows, cols);
                }
                Op::HadamardBroadcast { x, s } => {
                    let (rows, cols) = self.shape(*x);
                    let mut gx = Matrix::zeros(rows, cols);
                    let mut gs = Matrix::zeros(rows, 1);
                    for r in 0..rows {
                        let f = self.nodes[*s].value[(r, 0)];
                        for c in 0..cols {
                            gx[(r, c)] = g[(r, c)] * f;
                            gs[(r, 0)] += g[(r, c)] * self.nodes[*x].value[(r, c)];
                        }
                    }
                    accumulate(&mut grads[*x], &gx, rows, cols);
                    accumulate(&mut grads[*s], &gs, rows, 1);
                }
                Op::SegmentSum { x, segments } => {
                    let (rows, cols) = self.shape(*x);
                    let mut gx = Matrix::zeros(rows, cols);
                    {
                        let src = g.as_slice();
                        let dst = gx.as_mut_slice();
                        for (r, &seg) in segments.iter().enumerate() {
                            dst[r * cols..(r + 1) * cols]
                                .copy_from_slice(&src[seg * cols..seg * cols + cols]);
                        }
                    }
                    accumulate(&mut grads[*x], &gx, rows, cols);
                }
                Op::Gather { x, index } => {
                    let (rows, cols) = self.shape(*x);
                    let mut gx = Matrix::zeros(rows, cols);
                    {
                        let src = g.as_slice();
                        let dst = gx.as_mut_slice();
                        for (r, &s) in index.iter().enumerate() {
                            let (so, dof) = (r * cols, s * cols);
                            for c in 0..cols {
                                dst[dof + c] += src[so + c];
                            }
                        }
                    }
                    accumulate(&mut grads[*x], &gx, rows, cols);
                }
                Op::CgContract { a, b, table } => {
                    let (a_rows, a_cols) = self.shape(*a);
                    let (b_rows, b_cols) = self.shape(*b);
                    let broadcast_a = a_cols == 1 && b_cols != 1;
                    let mut ga = Matrix::zeros(a_rows, a_cols);
                    let mut gb = Matrix::zeros(b_rows, b_cols);
                    {
                        // Same triple walk and same accumulation order as the
                        // indexed form, over row slices.
                        let av_all = self.nodes[*a].value.as_slice();
                        let bv_all = self.nodes[*b].value.as_slice();
                        let gs = g.as_slice();
                        let ga_s = ga.as_mut_slice();
                        let gb_s = gb.as_mut_slice();
                        for &(i, j, k, w) in &table.triples {
                            let (i, j, k) = (i as usize, j as usize, k as usize);
                            let grow = &gs[i * b_cols..i * b_cols + b_cols];
                            let brow = &bv_all[k * b_cols..k * b_cols + b_cols];
                            let gbrow = &mut gb_s[k * b_cols..k * b_cols + b_cols];
                            if broadcast_a {
                                let av = av_all[j];
                                let mut acc = ga_s[j];
                                for c in 0..b_cols {
                                    let gi = grow[c];
                                    acc += w * gi * brow[c];
                                    gbrow[c] += w * gi * av;
                                }
                                ga_s[j] = acc;
                            } else {
                                let arow = &av_all[j * a_cols..j * a_cols + a_cols];
                                let garow = &mut ga_s[j * a_cols..j * a_cols + a_cols];
                                for c in 0..b_cols {
                                    let gi = grow[c];
                                    garow[c] += w * gi * brow[c];
                                    gbrow[c] += w * gi * arow[c];
                                }
                            }
                        }
                    }
                    accumulate(&mut grads[*a], &ga, a_rows, a_cols);
                    accumulate(&mut grads[*b], &gb, b_rows, b_cols);
                }
                Op::ClampSte { x, scale } => {
                    let mut gx = g.clone();
                    for v in gx.as_mut_slice() {
                        *v *= *scale;
                    }
                    let (rows, cols) = self.shape(*x);
                    accumulate(&mut grads[*x], &gx, rows, cols);
                }
                Op::SmoothBound { x, scale, limit } => {
                    let (rows, cols) = self.shape(*x);
                    let mut gx = Matrix::zeros(rows, cols);
                    for r in 0..rows {
                        for c in 0..cols {
                            let (d1, _) =
                                smooth_bound_derivatives(self.nodes[*x].value[(r, c)], *scale, *limit);
                            gx[(r, c)] = g[(r, c)] * d1;
                        }
                    }
                    accumulate(&mut grads[*x], &gx, rows, cols);
                }
                Op::Sum { x } => {
                    let (rows, cols) = self.shape(*x);
                    let mut gx = Matrix::zeros(rows, cols);
                    let seed = g[(0, 0)];
                    for v in gx.as_mut_slice() {
                        *v = seed;
                    }
                    accumulate(&mut grads[*x], &gx, rows, cols);
                }
            }
            grads[id] = Some(g);
        }
        Ok(grads)
    }
}

impl Tape {
    /// Forward-mode tangent propagation: given directional tangents on some
    /// leaves, return the value tangent of every node (`None` = identically
    /// zero). This is the `J . d` half of the forward-over-reverse
    /// Hessian-vector product.
    /// Second-order forward-mode propagation: the MIXED value tangent
    /// `d^2 y / du dv` of every node, given the two first-order tangent
    /// fields and the leaves' own second tangents.
    ///
    /// `dot_u` and `dot_v` are whole-tape outputs of [`Self::forward_tangent`]
    /// along the two directions; `seeds_uv` carries `d^2 x / du dv` for the
    /// leaves that have one (the encoder's featurization curvature - the tape
    /// itself sees the radial and spherical-harmonic values as leaves, so
    /// their geometric second derivatives enter here rather than being
    /// derivable inside the tape).
    ///
    /// Third derivatives of the network need this: `d^3 E / dR^3` picks up
    /// `d^2 theta / dR_a dR_b` with BOTH indices free, which one
    /// forward-over-reverse pass cannot give (it contracts the head index
    /// against an adjoint seed). Cost is one pass per direction PAIR, so
    /// callers should fix one direction and sweep the other rather than
    /// building the full `(3N)^2` set.
    pub fn forward_tangent2(
        &self,
        dot_u: &[Option<Matrix>],
        dot_v: &[Option<Matrix>],
        seeds_uv: &[(NodeId, Matrix)],
    ) -> Result<Vec<Option<Matrix>>> {
        for (name, d) in [("dot_u", dot_u), ("dot_v", dot_v)] {
            if d.len() != self.nodes.len() {
                return Err(Gfn2Error::InvalidInput(format!(
                    "forward_tangent2: {name} has {} entries for {} nodes",
                    d.len(),
                    self.nodes.len()
                )));
            }
        }
        let mut ddot: Vec<Option<Matrix>> = vec![None; self.nodes.len()];
        for (id, t) in seeds_uv {
            let (rows, cols) = self.shape(*id);
            if t.rows() != rows || t.cols() != cols {
                return Err(Gfn2Error::InvalidInput(format!(
                    "forward_tangent2: seed shape {}x{} does not match node {}x{}",
                    t.rows(),
                    t.cols(),
                    rows,
                    cols
                )));
            }
            accumulate(&mut ddot[*id], t, rows, cols);
        }
        // Product rule for a bilinear op: `(ab)'' = a'' b + a' b' + b' a' + a b''`.
        // Every arm below is that identity, or the chain rule
        // `phi(x)'' = phi'(x) x'' + phi''(x) x' x'` for the elementwise ones.
        for id in 0..self.nodes.len() {
            let value_ddot = match &self.nodes[id].op {
                Op::Leaf => continue,
                Op::MatMul { a, b } => {
                    let mut acc: Option<Matrix> = None;
                    if let Some(dda) = ddot[*a].as_ref() {
                        let m = dda.matmul(&self.nodes[*b].value)?;
                        accumulate(&mut acc, &m, m.rows(), m.cols());
                    }
                    if let Some(ddb) = ddot[*b].as_ref() {
                        let m = self.nodes[*a].value.matmul(ddb)?;
                        accumulate(&mut acc, &m, m.rows(), m.cols());
                    }
                    if let (Some(au), Some(bv)) = (dot_u[*a].as_ref(), dot_v[*b].as_ref()) {
                        let m = au.matmul(bv)?;
                        accumulate(&mut acc, &m, m.rows(), m.cols());
                    }
                    if let (Some(av), Some(bu)) = (dot_v[*a].as_ref(), dot_u[*b].as_ref()) {
                        let m = av.matmul(bu)?;
                        accumulate(&mut acc, &m, m.rows(), m.cols());
                    }
                    acc
                }
                Op::Add { a, b } => {
                    let (rows, cols) = self.shape(id);
                    let mut acc: Option<Matrix> = None;
                    if let Some(d) = ddot[*a].as_ref() {
                        accumulate(&mut acc, d, rows, cols);
                    }
                    if let Some(d) = ddot[*b].as_ref() {
                        accumulate(&mut acc, d, rows, cols);
                    }
                    acc
                }
                Op::Scale { x, c } => ddot[*x].as_ref().map(|dx| {
                    let mut m = dx.clone();
                    for v in m.as_mut_slice() {
                        *v *= *c;
                    }
                    m
                }),
                Op::AddBias { x, bias } => {
                    let (rows, cols) = self.shape(id);
                    let mut acc: Option<Matrix> = None;
                    if let Some(dx) = ddot[*x].as_ref() {
                        accumulate(&mut acc, dx, rows, cols);
                    }
                    if let Some(db) = ddot[*bias].as_ref() {
                        let mut m = Matrix::zeros(rows, cols);
                        for r in 0..rows {
                            for c in 0..cols {
                                m[(r, c)] = db[(0, c)];
                            }
                        }
                        accumulate(&mut acc, &m, rows, cols);
                    }
                    acc
                }
                Op::Silu { x } => {
                    let (rows, cols) = self.shape(*x);
                    let dxx = ddot[*x].as_ref();
                    let du = dot_u[*x].as_ref();
                    let dv = dot_v[*x].as_ref();
                    if dxx.is_none() && (du.is_none() || dv.is_none()) {
                        None
                    } else {
                        let mut m = Matrix::zeros(rows, cols);
                        for r in 0..rows {
                            for c in 0..cols {
                                let v = self.nodes[*x].value[(r, c)];
                                let s = sigmoid(v);
                                let sp = s * (1.0 - s);
                                let y1 = s + v * sp;
                                let y2 = 2.0 * sp + v * sp * (1.0 - 2.0 * s);
                                let second = dxx.map(|d| d[(r, c)]).unwrap_or(0.0);
                                let cross = du.map(|d| d[(r, c)]).unwrap_or(0.0)
                                    * dv.map(|d| d[(r, c)]).unwrap_or(0.0);
                                m[(r, c)] = y1 * second + y2 * cross;
                            }
                        }
                        Some(m)
                    }
                }
                Op::Hadamard { a, b } => {
                    let (rows, cols) = self.shape(id);
                    let mut acc: Option<Matrix> = None;
                    let mut add_product = |x: Option<&Matrix>, yv: &[f64]| {
                        if let Some(x) = x {
                            let mut m = x.clone();
                            for (v, s) in m.as_mut_slice().iter_mut().zip(yv) {
                                *v *= *s;
                            }
                            accumulate(&mut acc, &m, rows, cols);
                        }
                    };
                    add_product(ddot[*a].as_ref(), self.nodes[*b].value.as_slice());
                    add_product(ddot[*b].as_ref(), self.nodes[*a].value.as_slice());
                    for (p, q) in [(*a, *b), (*b, *a)] {
                        if let (Some(pu), Some(qv)) = (dot_u[p].as_ref(), dot_v[q].as_ref()) {
                            let mut m = pu.clone();
                            for (v, s) in m.as_mut_slice().iter_mut().zip(qv.as_slice()) {
                                *v *= *s;
                            }
                            accumulate(&mut acc, &m, rows, cols);
                        }
                    }
                    acc
                }
                Op::HadamardBroadcast { x, s } => {
                    let (rows, cols) = self.shape(id);
                    let mut acc: Option<Matrix> = None;
                    if let Some(dx) = ddot[*x].as_ref() {
                        let mut m = dx.clone();
                        for r in 0..rows {
                            let f = self.nodes[*s].value[(r, 0)];
                            for c in 0..cols {
                                m[(r, c)] *= f;
                            }
                        }
                        accumulate(&mut acc, &m, rows, cols);
                    }
                    if let Some(ds) = ddot[*s].as_ref() {
                        let mut m = Matrix::zeros(rows, cols);
                        for r in 0..rows {
                            let f = ds[(r, 0)];
                            for c in 0..cols {
                                m[(r, c)] = self.nodes[*x].value[(r, c)] * f;
                            }
                        }
                        accumulate(&mut acc, &m, rows, cols);
                    }
                    for (xd, sd) in [(dot_u[*x].as_ref(), dot_v[*s].as_ref()), (dot_v[*x].as_ref(), dot_u[*s].as_ref())] {
                        if let (Some(xd), Some(sd)) = (xd, sd) {
                            let mut m = Matrix::zeros(rows, cols);
                            for r in 0..rows {
                                let f = sd[(r, 0)];
                                for c in 0..cols {
                                    m[(r, c)] = xd[(r, c)] * f;
                                }
                            }
                            accumulate(&mut acc, &m, rows, cols);
                        }
                    }
                    acc
                }
                Op::SegmentSum { x, segments } => ddot[*x].as_ref().map(|dx| {
                    let (_, cols) = self.shape(*x);
                    let (out_rows, _) = self.shape(id);
                    let mut m = Matrix::zeros(out_rows, cols);
                    for (r, &seg) in segments.iter().enumerate() {
                        for c in 0..cols {
                            m[(seg, c)] += dx[(r, c)];
                        }
                    }
                    m
                }),
                Op::Gather { x, index } => ddot[*x].as_ref().map(|dx| {
                    let (_, cols) = self.shape(*x);
                    let mut m = Matrix::zeros(index.len(), cols);
                    for (r, &src) in index.iter().enumerate() {
                        for c in 0..cols {
                            m[(r, c)] = dx[(src, c)];
                        }
                    }
                    m
                }),
                Op::CgContract { a, b, table } => {
                    let (_, a_cols) = self.shape(*a);
                    let (_, b_cols) = self.shape(*b);
                    let broadcast_a = a_cols == 1 && b_cols != 1;
                    let pick = |m: Option<&Matrix>, j: usize, c: usize| -> f64 {
                        m.map(|d| if broadcast_a { d[(j, 0)] } else { d[(j, c)] })
                            .unwrap_or(0.0)
                    };
                    let (dda, ddb) = (ddot[*a].as_ref(), ddot[*b].as_ref());
                    let (au, av) = (dot_u[*a].as_ref(), dot_v[*a].as_ref());
                    let (bu, bv) = (dot_u[*b].as_ref(), dot_v[*b].as_ref());
                    if dda.is_none()
                        && ddb.is_none()
                        && (au.is_none() || bv.is_none())
                        && (av.is_none() || bu.is_none())
                    {
                        None
                    } else {
                        let (out_rows, _) = self.shape(id);
                        let mut m = Matrix::zeros(out_rows, b_cols);
                        for &(i, j, k, w) in &table.triples {
                            let (i, j, k) = (i as usize, j as usize, k as usize);
                            for c in 0..b_cols {
                                let a_val = if broadcast_a {
                                    self.nodes[*a].value[(j, 0)]
                                } else {
                                    self.nodes[*a].value[(j, c)]
                                };
                                let b_val = self.nodes[*b].value[(k, c)];
                                let term = pick(dda, j, c) * b_val
                                    + a_val * ddb.map(|d| d[(k, c)]).unwrap_or(0.0)
                                    + pick(au, j, c) * bv.map(|d| d[(k, c)]).unwrap_or(0.0)
                                    + pick(av, j, c) * bu.map(|d| d[(k, c)]).unwrap_or(0.0);
                                m[(i, c)] += w * term;
                            }
                        }
                        Some(m)
                    }
                }
                // STE convention again: the clamp is treated as exactly linear,
                // so it has no curvature to contribute at any order.
                Op::ClampSte { x, scale } => ddot[*x].as_ref().map(|dx| {
                    let mut m = dx.clone();
                    for v in m.as_mut_slice() {
                        *v *= *scale;
                    }
                    m
                }),
                Op::SmoothBound { x, scale, limit } => {
                    let (rows, cols) = self.shape(*x);
                    let dxx = ddot[*x].as_ref();
                    let du = dot_u[*x].as_ref();
                    let dv = dot_v[*x].as_ref();
                    if dxx.is_none() && (du.is_none() || dv.is_none()) {
                        None
                    } else {
                        let mut m = Matrix::zeros(rows, cols);
                        for r in 0..rows {
                            for c in 0..cols {
                                let (d1, d2) = smooth_bound_derivatives(
                                    self.nodes[*x].value[(r, c)],
                                    *scale,
                                    *limit,
                                );
                                let second = dxx.map(|d| d[(r, c)]).unwrap_or(0.0);
                                let cross = du.map(|d| d[(r, c)]).unwrap_or(0.0)
                                    * dv.map(|d| d[(r, c)]).unwrap_or(0.0);
                                m[(r, c)] = d1 * second + d2 * cross;
                            }
                        }
                        Some(m)
                    }
                }
                Op::Sum { x } => ddot[*x].as_ref().map(|dx| {
                    let total: f64 = dx.as_slice().iter().sum();
                    Matrix::from_vec(1, 1, vec![total]).expect("1x1")
                }),
            };
            if let Some(m) = value_ddot {
                let (rows, cols) = self.shape(id);
                accumulate(&mut ddot[id], &m, rows, cols);
            }
        }
        Ok(ddot)
    }

    pub fn forward_tangent(&self, seeds: &[(NodeId, Matrix)]) -> Result<Vec<Option<Matrix>>> {
        let mut dot: Vec<Option<Matrix>> = vec![None; self.nodes.len()];
        for (id, t) in seeds {
            let (rows, cols) = self.shape(*id);
            if t.rows() != rows || t.cols() != cols {
                return Err(Gfn2Error::InvalidInput(format!(
                    "forward_tangent: seed shape {}x{} does not match node {}x{}",
                    t.rows(),
                    t.cols(),
                    rows,
                    cols
                )));
            }
            accumulate(&mut dot[*id], t, rows, cols);
        }
        for id in 0..self.nodes.len() {
            let value_dot = match &self.nodes[id].op {
                Op::Leaf => continue,
                Op::MatMul { a, b } => {
                    let mut acc: Option<Matrix> = None;
                    if let Some(da) = dot[*a].as_ref() {
                        let m = da.matmul(&self.nodes[*b].value)?;
                        accumulate(&mut acc, &m, m.rows(), m.cols());
                    }
                    if let Some(db) = dot[*b].as_ref() {
                        let m = self.nodes[*a].value.matmul(db)?;
                        accumulate(&mut acc, &m, m.rows(), m.cols());
                    }
                    acc
                }
                Op::Add { a, b } => {
                    let mut acc: Option<Matrix> = None;
                    let (rows, cols) = self.shape(id);
                    if let Some(da) = dot[*a].as_ref() {
                        accumulate(&mut acc, da, rows, cols);
                    }
                    if let Some(db) = dot[*b].as_ref() {
                        accumulate(&mut acc, db, rows, cols);
                    }
                    acc
                }
                Op::Scale { x, c } => dot[*x].as_ref().map(|dx| {
                    let mut m = dx.clone();
                    for v in m.as_mut_slice() {
                        *v *= *c;
                    }
                    m
                }),
                Op::AddBias { x, bias } => {
                    let (rows, cols) = self.shape(id);
                    let mut acc: Option<Matrix> = None;
                    if let Some(dx) = dot[*x].as_ref() {
                        accumulate(&mut acc, dx, rows, cols);
                    }
                    if let Some(db) = dot[*bias].as_ref() {
                        let mut m = Matrix::zeros(rows, cols);
                        for r in 0..rows {
                            for c in 0..cols {
                                m[(r, c)] = db[(0, c)];
                            }
                        }
                        accumulate(&mut acc, &m, rows, cols);
                    }
                    acc
                }
                Op::Silu { x } => dot[*x].as_ref().map(|dx| {
                    let (rows, cols) = self.shape(*x);
                    let mut m = Matrix::zeros(rows, cols);
                    for r in 0..rows {
                        for c in 0..cols {
                            let v = self.nodes[*x].value[(r, c)];
                            let s = sigmoid(v);
                            m[(r, c)] = dx[(r, c)] * (s + v * s * (1.0 - s));
                        }
                    }
                    m
                }),
                Op::Hadamard { a, b } => {
                    let (rows, cols) = self.shape(id);
                    let mut acc: Option<Matrix> = None;
                    if let Some(da) = dot[*a].as_ref() {
                        let mut m = da.clone();
                        for (v, s) in m.as_mut_slice().iter_mut().zip(self.nodes[*b].value.as_slice())
                        {
                            *v *= *s;
                        }
                        accumulate(&mut acc, &m, rows, cols);
                    }
                    if let Some(db) = dot[*b].as_ref() {
                        let mut m = db.clone();
                        for (v, s) in m.as_mut_slice().iter_mut().zip(self.nodes[*a].value.as_slice())
                        {
                            *v *= *s;
                        }
                        accumulate(&mut acc, &m, rows, cols);
                    }
                    acc
                }
                Op::HadamardBroadcast { x, s } => {
                    let (rows, cols) = self.shape(id);
                    let mut acc: Option<Matrix> = None;
                    if let Some(dx) = dot[*x].as_ref() {
                        let mut m = dx.clone();
                        for r in 0..rows {
                            let f = self.nodes[*s].value[(r, 0)];
                            for c in 0..cols {
                                m[(r, c)] *= f;
                            }
                        }
                        accumulate(&mut acc, &m, rows, cols);
                    }
                    if let Some(ds) = dot[*s].as_ref() {
                        let mut m = Matrix::zeros(rows, cols);
                        for r in 0..rows {
                            let f = ds[(r, 0)];
                            for c in 0..cols {
                                m[(r, c)] = self.nodes[*x].value[(r, c)] * f;
                            }
                        }
                        accumulate(&mut acc, &m, rows, cols);
                    }
                    acc
                }
                Op::SegmentSum { x, segments } => dot[*x].as_ref().map(|dx| {
                    let (_, cols) = self.shape(*x);
                    let (out_rows, _) = self.shape(id);
                    let mut m = Matrix::zeros(out_rows, cols);
                    for (r, &seg) in segments.iter().enumerate() {
                        for c in 0..cols {
                            m[(seg, c)] += dx[(r, c)];
                        }
                    }
                    m
                }),
                Op::Gather { x, index } => dot[*x].as_ref().map(|dx| {
                    let (_, cols) = self.shape(*x);
                    let mut m = Matrix::zeros(index.len(), cols);
                    for (r, &src) in index.iter().enumerate() {
                        for c in 0..cols {
                            m[(r, c)] = dx[(src, c)];
                        }
                    }
                    m
                }),
                Op::CgContract { a, b, table } => {
                    let (_, a_cols) = self.shape(*a);
                    let (_, b_cols) = self.shape(*b);
                    let broadcast_a = a_cols == 1 && b_cols != 1;
                    let da = dot[*a].as_ref();
                    let db = dot[*b].as_ref();
                    if da.is_none() && db.is_none() {
                        None
                    } else {
                        let (out_rows, _) = self.shape(id);
                        let mut m = Matrix::zeros(out_rows, b_cols);
                        for &(i, j, k, w) in &table.triples {
                            let (i, j, k) = (i as usize, j as usize, k as usize);
                            for c in 0..b_cols {
                                let av = if broadcast_a {
                                    self.nodes[*a].value[(j, 0)]
                                } else {
                                    self.nodes[*a].value[(j, c)]
                                };
                                let bv = self.nodes[*b].value[(k, c)];
                                let dav = da
                                    .map(|d| if broadcast_a { d[(j, 0)] } else { d[(j, c)] })
                                    .unwrap_or(0.0);
                                let dbv = db.map(|d| d[(k, c)]).unwrap_or(0.0);
                                m[(i, c)] += w * (dav * bv + av * dbv);
                            }
                        }
                        Some(m)
                    }
                }
                // STE convention: the clamp backward is the constant `scale`,
                // so its tangent (second derivative) is exactly `scale * dx`
                // in the forward direction and zero curvature in the reverse
                // direction. The Hessian-vector product therefore inherits
                // the straight-through convention (documented; saturation is
                // rejected at evaluation time by the calculator).
                Op::ClampSte { x, scale } => dot[*x].as_ref().map(|dx| {
                    let mut m = dx.clone();
                    for v in m.as_mut_slice() {
                        *v *= *scale;
                    }
                    m
                }),
                Op::SmoothBound { x, scale, limit } => dot[*x].as_ref().map(|dx| {
                    let (rows, cols) = self.shape(*x);
                    let mut m = Matrix::zeros(rows, cols);
                    for r in 0..rows {
                        for c in 0..cols {
                            let (d1, _) =
                                smooth_bound_derivatives(self.nodes[*x].value[(r, c)], *scale, *limit);
                            m[(r, c)] = dx[(r, c)] * d1;
                        }
                    }
                    m
                }),
                Op::Sum { x } => dot[*x].as_ref().map(|dx| {
                    let total: f64 = dx.as_slice().iter().sum();
                    Matrix::from_vec(1, 1, vec![total]).expect("1x1")
                }),
            };
            if let Some(m) = value_dot {
                let (rows, cols) = self.shape(id);
                accumulate(&mut dot[id], &m, rows, cols);
            }
        }
        Ok(dot)
    }

    /// SECOND tangent of the reverse pass — forward-over-forward-over-reverse.
    ///
    /// Given the adjoint seeds and the forward value tangents along two
    /// directions plus their mixed second tangent (from
    /// [`Tape::forward_tangent`] twice and [`Tape::forward_tangent2`]),
    /// returns `(g, g_u, g_v, g_uv)`: the adjoints and their first and second
    /// directional derivatives. `g_uv` on an input leaf is one row of the
    /// THIRD derivative tensor, contracted with the adjoint seed and with the
    /// two directions.
    ///
    /// This is the encoder half of `E^xyz` group (7),
    /// `sum_th G_th d^3 theta_th / dR_a dR_b dR_c`: seed with the head
    /// gradients `G_th`, fix one direction, and sweep the other, which costs
    /// `3N` passes per fixed direction — the same order as the analytic
    /// Hessian's own encoder sweep, rather than the `(3N)^2` a pure
    /// forward-mode third derivative would need.
    ///
    /// Every arm is the product rule applied twice to the corresponding arm of
    /// [`Self::backward_with_tangent`]. For a bilinear node the adjoint of one
    /// input is linear in the OTHER input's value, so its second directional
    /// derivative picks up the four terms
    /// `G_uv b + G_u b_v + G_v b_u + G b_uv`; for an elementwise `phi` the
    /// adjoint carries `phi'` and the second derivative reaches `phi'''`.
    #[allow(clippy::type_complexity)]
    pub fn backward_with_two_tangents(
        &self,
        seeds: &[(NodeId, Matrix)],
        dot_u: &[Option<Matrix>],
        dot_v: &[Option<Matrix>],
        ddot_uv: &[Option<Matrix>],
    ) -> Result<(
        Vec<Option<Matrix>>,
        Vec<Option<Matrix>>,
        Vec<Option<Matrix>>,
        Vec<Option<Matrix>>,
    )> {
        let n = self.nodes.len();
        for (name, d) in [("dot_u", dot_u), ("dot_v", dot_v), ("ddot_uv", ddot_uv)] {
            if d.len() != n {
                return Err(Gfn2Error::InvalidInput(format!(
                    "backward_with_two_tangents: {name} has {} entries for {n} nodes",
                    d.len()
                )));
            }
        }
        let mut g: Vec<Option<Matrix>> = vec![None; n];
        let mut gu: Vec<Option<Matrix>> = vec![None; n];
        let mut gv: Vec<Option<Matrix>> = vec![None; n];
        let mut guv: Vec<Option<Matrix>> = vec![None; n];
        for (id, seed) in seeds {
            let (rows, cols) = self.shape(*id);
            if seed.rows() != rows || seed.cols() != cols {
                return Err(Gfn2Error::InvalidInput(
                    "backward_with_two_tangents: seed shape mismatch".to_string(),
                ));
            }
            accumulate(&mut g[*id], seed, rows, cols);
        }
        // Local views so each arm can read a possibly-absent tangent as zero
        // without allocating.
        let at = |m: Option<&Matrix>, r: usize, c: usize| m.map(|x| x[(r, c)]).unwrap_or(0.0);

        for id in (0..n).rev() {
            if g[id].is_none() && gu[id].is_none() && gv[id].is_none() && guv[id].is_none() {
                continue;
            }
            let (rows_id, cols_id) = self.shape(id);
            let zero = || Matrix::zeros(rows_id, cols_id);
            let og = g[id].clone().unwrap_or_else(zero);
            let ogu = gu[id].clone().unwrap_or_else(zero);
            let ogv = gv[id].clone().unwrap_or_else(zero);
            let oguv = guv[id].clone().unwrap_or_else(zero);

            match &self.nodes[id].op {
                Op::Leaf => {}
                Op::MatMul { a, b } => {
                    let sa = self.shape(*a);
                    let sb = self.shape(*b);
                    let (va, vb) = (&self.nodes[*a].value, &self.nodes[*b].value);
                    let bt = vb.transpose();
                    let at_ = va.transpose();
                    let tb = |m: Option<&Matrix>| m.map(|x| x.transpose());
                    let (bu, bv, buv) = (
                        tb(dot_u[*b].as_ref()),
                        tb(dot_v[*b].as_ref()),
                        tb(ddot_uv[*b].as_ref()),
                    );
                    let (au, av, auv) = (
                        tb(dot_u[*a].as_ref()),
                        tb(dot_v[*a].as_ref()),
                        tb(ddot_uv[*a].as_ref()),
                    );
                    // adjoint of A is  G . B^T
                    let acc = |dst: &mut Option<Matrix>,
                               terms: &[(&Matrix, Option<&Matrix>)],
                               base: &Matrix,
                               shape: (usize, usize)|
                     -> Result<()> {
                        let mut total = terms[0].0.matmul(base)?;
                        for (lhs, rhs) in &terms[1..] {
                            if let Some(rhs) = rhs {
                                let m = lhs.matmul(rhs)?;
                                for (x, y) in total.as_mut_slice().iter_mut().zip(m.as_slice()) {
                                    *x += *y;
                                }
                            }
                        }
                        accumulate(dst, &total, shape.0, shape.1);
                        Ok(())
                    };
                    acc(&mut g[*a], &[(&og, None)], &bt, sa)?;
                    acc(&mut gu[*a], &[(&ogu, None), (&og, bu.as_ref())], &bt, sa)?;
                    acc(&mut gv[*a], &[(&ogv, None), (&og, bv.as_ref())], &bt, sa)?;
                    acc(
                        &mut guv[*a],
                        &[
                            (&oguv, None),
                            (&ogu, bv.as_ref()),
                            (&ogv, bu.as_ref()),
                            (&og, buv.as_ref()),
                        ],
                        &bt,
                        sa,
                    )?;
                    // adjoint of B is  A^T . G
                    let accl = |dst: &mut Option<Matrix>,
                                terms: &[(Option<&Matrix>, &Matrix)],
                                base: &Matrix,
                                shape: (usize, usize)|
                     -> Result<()> {
                        let mut total = base.matmul(terms[0].1)?;
                        for (lhs, rhs) in &terms[1..] {
                            if let Some(lhs) = lhs {
                                let m = lhs.matmul(rhs)?;
                                for (x, y) in total.as_mut_slice().iter_mut().zip(m.as_slice()) {
                                    *x += *y;
                                }
                            }
                        }
                        accumulate(dst, &total, shape.0, shape.1);
                        Ok(())
                    };
                    accl(&mut g[*b], &[(None, &og)], &at_, sb)?;
                    accl(&mut gu[*b], &[(None, &ogu), (au.as_ref(), &og)], &at_, sb)?;
                    accl(&mut gv[*b], &[(None, &ogv), (av.as_ref(), &og)], &at_, sb)?;
                    accl(
                        &mut guv[*b],
                        &[
                            (None, &oguv),
                            (au.as_ref(), &ogv),
                            (av.as_ref(), &ogu),
                            (auv.as_ref(), &og),
                        ],
                        &at_,
                        sb,
                    )?;
                }
                Op::Add { a, b } => {
                    let (rows, cols) = self.shape(*a);
                    for (dst, src) in [
                        (&mut g, &og),
                        (&mut gu, &ogu),
                        (&mut gv, &ogv),
                        (&mut guv, &oguv),
                    ] {
                        accumulate(&mut dst[*a], src, rows, cols);
                        accumulate(&mut dst[*b], src, rows, cols);
                    }
                }
                Op::Scale { x, c } => {
                    let (rows, cols) = self.shape(*x);
                    for (dst, src) in [
                        (&mut g, &og),
                        (&mut gu, &ogu),
                        (&mut gv, &ogv),
                        (&mut guv, &oguv),
                    ] {
                        let mut m = src.clone();
                        for v in m.as_mut_slice() {
                            *v *= *c;
                        }
                        accumulate(&mut dst[*x], &m, rows, cols);
                    }
                }
                Op::AddBias { x, bias } => {
                    let (rows, cols) = self.shape(*x);
                    for (dst, src) in [
                        (&mut g, &og),
                        (&mut gu, &ogu),
                        (&mut gv, &ogv),
                        (&mut guv, &oguv),
                    ] {
                        accumulate(&mut dst[*x], src, rows, cols);
                        let mut gb = Matrix::zeros(1, cols);
                        for r in 0..rows {
                            for c in 0..cols {
                                gb[(0, c)] += src[(r, c)];
                            }
                        }
                        accumulate(&mut dst[*bias], &gb, 1, cols);
                    }
                }
                Op::Silu { x } | Op::SmoothBound { x, .. } => {
                    let (rows, cols) = self.shape(*x);
                    let smooth = match &self.nodes[id].op {
                        Op::SmoothBound { scale, limit, .. } => Some((*scale, *limit)),
                        _ => None,
                    };
                    let vx = &self.nodes[*x].value;
                    let (xu, xv, xuv) = (
                        dot_u[*x].as_ref(),
                        dot_v[*x].as_ref(),
                        ddot_uv[*x].as_ref(),
                    );
                    let mut mg = Matrix::zeros(rows, cols);
                    let mut mgu = Matrix::zeros(rows, cols);
                    let mut mgv = Matrix::zeros(rows, cols);
                    let mut mguv = Matrix::zeros(rows, cols);
                    for r in 0..rows {
                        for c in 0..cols {
                            let (p1, p2, p3) = match smooth {
                                Some((s, l)) => smooth_bound_derivatives3(vx[(r, c)], s, l),
                                None => silu_derivatives3(vx[(r, c)]),
                            };
                            let (du, dv, duv) = (at(xu, r, c), at(xv, r, c), at(xuv, r, c));
                            mg[(r, c)] = og[(r, c)] * p1;
                            mgu[(r, c)] = ogu[(r, c)] * p1 + og[(r, c)] * p2 * du;
                            mgv[(r, c)] = ogv[(r, c)] * p1 + og[(r, c)] * p2 * dv;
                            mguv[(r, c)] = oguv[(r, c)] * p1
                                + ogu[(r, c)] * p2 * dv
                                + ogv[(r, c)] * p2 * du
                                + og[(r, c)] * (p3 * du * dv + p2 * duv);
                        }
                    }
                    accumulate(&mut g[*x], &mg, rows, cols);
                    accumulate(&mut gu[*x], &mgu, rows, cols);
                    accumulate(&mut gv[*x], &mgv, rows, cols);
                    accumulate(&mut guv[*x], &mguv, rows, cols);
                }
                Op::Hadamard { a, b } => {
                    let (rows, cols) = self.shape(*a);
                    let (va, vb) = (&self.nodes[*a].value, &self.nodes[*b].value);
                    let mut out = [
                        (Matrix::zeros(rows, cols), Matrix::zeros(rows, cols)),
                        (Matrix::zeros(rows, cols), Matrix::zeros(rows, cols)),
                        (Matrix::zeros(rows, cols), Matrix::zeros(rows, cols)),
                        (Matrix::zeros(rows, cols), Matrix::zeros(rows, cols)),
                    ];
                    for r in 0..rows {
                        for c in 0..cols {
                            let (gg, ggu, ggv, gguv) =
                                (og[(r, c)], ogu[(r, c)], ogv[(r, c)], oguv[(r, c)]);
                            // Written out for both inputs rather than looped:
                            // the two are mirror images and this arm is hot.
                            let (bo, bu, bv2, buv) = (
                                vb[(r, c)],
                                at(dot_u[*b].as_ref(), r, c),
                                at(dot_v[*b].as_ref(), r, c),
                                at(ddot_uv[*b].as_ref(), r, c),
                            );
                            let (ao, au, av2, auv) = (
                                va[(r, c)],
                                at(dot_u[*a].as_ref(), r, c),
                                at(dot_v[*a].as_ref(), r, c),
                                at(ddot_uv[*a].as_ref(), r, c),
                            );
                            out[0].0[(r, c)] = gg * bo;
                            out[1].0[(r, c)] = ggu * bo + gg * bu;
                            out[2].0[(r, c)] = ggv * bo + gg * bv2;
                            out[3].0[(r, c)] = gguv * bo + ggu * bv2 + ggv * bu + gg * buv;
                            out[0].1[(r, c)] = gg * ao;
                            out[1].1[(r, c)] = ggu * ao + gg * au;
                            out[2].1[(r, c)] = ggv * ao + gg * av2;
                            out[3].1[(r, c)] = gguv * ao + ggu * av2 + ggv * au + gg * auv;
                        }
                    }
                    for (k, dst) in [&mut g, &mut gu, &mut gv, &mut guv].into_iter().enumerate() {
                        accumulate(&mut dst[*a], &out[k].0, rows, cols);
                        accumulate(&mut dst[*b], &out[k].1, rows, cols);
                    }
                }
                Op::HadamardBroadcast { x, s } => {
                    let (rows, cols) = self.shape(*x);
                    let (vx, vs) = (&self.nodes[*x].value, &self.nodes[*s].value);
                    let mut mx = [
                        Matrix::zeros(rows, cols),
                        Matrix::zeros(rows, cols),
                        Matrix::zeros(rows, cols),
                        Matrix::zeros(rows, cols),
                    ];
                    let mut ms = [
                        Matrix::zeros(rows, 1),
                        Matrix::zeros(rows, 1),
                        Matrix::zeros(rows, 1),
                        Matrix::zeros(rows, 1),
                    ];
                    for r in 0..rows {
                        let (so, su, sv, suv) = (
                            vs[(r, 0)],
                            at(dot_u[*s].as_ref(), r, 0),
                            at(dot_v[*s].as_ref(), r, 0),
                            at(ddot_uv[*s].as_ref(), r, 0),
                        );
                        for c in 0..cols {
                            let (gg, ggu, ggv, gguv) =
                                (og[(r, c)], ogu[(r, c)], ogv[(r, c)], oguv[(r, c)]);
                            mx[0][(r, c)] = gg * so;
                            mx[1][(r, c)] = ggu * so + gg * su;
                            mx[2][(r, c)] = ggv * so + gg * sv;
                            mx[3][(r, c)] = gguv * so + ggu * sv + ggv * su + gg * suv;
                            let (xo, xu, xv2, xuv) = (
                                vx[(r, c)],
                                at(dot_u[*x].as_ref(), r, c),
                                at(dot_v[*x].as_ref(), r, c),
                                at(ddot_uv[*x].as_ref(), r, c),
                            );
                            ms[0][(r, 0)] += gg * xo;
                            ms[1][(r, 0)] += ggu * xo + gg * xu;
                            ms[2][(r, 0)] += ggv * xo + gg * xv2;
                            ms[3][(r, 0)] += gguv * xo + ggu * xv2 + ggv * xu + gg * xuv;
                        }
                    }
                    for (k, dst) in [&mut g, &mut gu, &mut gv, &mut guv].into_iter().enumerate() {
                        accumulate(&mut dst[*x], &mx[k], rows, cols);
                        accumulate(&mut dst[*s], &ms[k], rows, 1);
                    }
                }
                Op::SegmentSum { x, segments } => {
                    let (rows, cols) = self.shape(*x);
                    for (dst, src) in [
                        (&mut g, &og),
                        (&mut gu, &ogu),
                        (&mut gv, &ogv),
                        (&mut guv, &oguv),
                    ] {
                        let mut m = Matrix::zeros(rows, cols);
                        for (r, &seg) in segments.iter().enumerate() {
                            for c in 0..cols {
                                m[(r, c)] = src[(seg, c)];
                            }
                        }
                        accumulate(&mut dst[*x], &m, rows, cols);
                    }
                }
                Op::Gather { x, index } => {
                    let (rows, cols) = self.shape(*x);
                    for (dst, src) in [
                        (&mut g, &og),
                        (&mut gu, &ogu),
                        (&mut gv, &ogv),
                        (&mut guv, &oguv),
                    ] {
                        let mut m = Matrix::zeros(rows, cols);
                        for (r, &s) in index.iter().enumerate() {
                            for c in 0..cols {
                                m[(s, c)] += src[(r, c)];
                            }
                        }
                        accumulate(&mut dst[*x], &m, rows, cols);
                    }
                }
                Op::CgContract { a, b, table } => {
                    let (a_rows, a_cols) = self.shape(*a);
                    let (b_rows, b_cols) = self.shape(*b);
                    let broadcast_a = a_cols == 1 && b_cols != 1;
                    let (va, vb) = (&self.nodes[*a].value, &self.nodes[*b].value);
                    let mut ma = [
                        Matrix::zeros(a_rows, a_cols),
                        Matrix::zeros(a_rows, a_cols),
                        Matrix::zeros(a_rows, a_cols),
                        Matrix::zeros(a_rows, a_cols),
                    ];
                    let mut mb = [
                        Matrix::zeros(b_rows, b_cols),
                        Matrix::zeros(b_rows, b_cols),
                        Matrix::zeros(b_rows, b_cols),
                        Matrix::zeros(b_rows, b_cols),
                    ];
                    for &(i, j, k, w) in &table.triples {
                        let (i, j, k) = (i as usize, j as usize, k as usize);
                        for c in 0..b_cols {
                            let ac = if broadcast_a { 0 } else { c };
                            let (gg, ggu, ggv, gguv) =
                                (og[(i, c)], ogu[(i, c)], ogv[(i, c)], oguv[(i, c)]);
                            let (ao, au, av2, auv) = (
                                va[(j, ac)],
                                at(dot_u[*a].as_ref(), j, ac),
                                at(dot_v[*a].as_ref(), j, ac),
                                at(ddot_uv[*a].as_ref(), j, ac),
                            );
                            let (bo, bu, bv2, buv) = (
                                vb[(k, c)],
                                at(dot_u[*b].as_ref(), k, c),
                                at(dot_v[*b].as_ref(), k, c),
                                at(ddot_uv[*b].as_ref(), k, c),
                            );
                            ma[0][(j, ac)] += w * gg * bo;
                            ma[1][(j, ac)] += w * (ggu * bo + gg * bu);
                            ma[2][(j, ac)] += w * (ggv * bo + gg * bv2);
                            ma[3][(j, ac)] +=
                                w * (gguv * bo + ggu * bv2 + ggv * bu + gg * buv);
                            mb[0][(k, c)] += w * gg * ao;
                            mb[1][(k, c)] += w * (ggu * ao + gg * au);
                            mb[2][(k, c)] += w * (ggv * ao + gg * av2);
                            mb[3][(k, c)] +=
                                w * (gguv * ao + ggu * av2 + ggv * au + gg * auv);
                        }
                    }
                    for (kk, dst) in [&mut g, &mut gu, &mut gv, &mut guv].into_iter().enumerate() {
                        accumulate(&mut dst[*a], &ma[kk], a_rows, a_cols);
                        accumulate(&mut dst[*b], &mb[kk], b_rows, b_cols);
                    }
                }
                Op::ClampSte { x, scale } => {
                    let (rows, cols) = self.shape(*x);
                    for (dst, src) in [
                        (&mut g, &og),
                        (&mut gu, &ogu),
                        (&mut gv, &ogv),
                        (&mut guv, &oguv),
                    ] {
                        let mut m = src.clone();
                        for v in m.as_mut_slice() {
                            *v *= *scale;
                        }
                        accumulate(&mut dst[*x], &m, rows, cols);
                    }
                }
                Op::Sum { x } => {
                    let (rows, cols) = self.shape(*x);
                    for (dst, src) in [
                        (&mut g, &og),
                        (&mut gu, &ogu),
                        (&mut gv, &ogv),
                        (&mut guv, &oguv),
                    ] {
                        let seed = src[(0, 0)];
                        let mut m = Matrix::zeros(rows, cols);
                        for v in m.as_mut_slice() {
                            *v = seed;
                        }
                        accumulate(&mut dst[*x], &m, rows, cols);
                    }
                }
            }
        }
        Ok((g, gu, gv, guv))
    }

    /// Tangent of the reverse pass (forward-over-reverse): given the primal
    /// adjoint seeds, their tangents, and the forward value tangents from
    /// [`Tape::forward_tangent`], returns `(adjoints, adjoint_tangents)`.
    /// The adjoint tangent of an input leaf is one Hessian-vector product
    /// row: `d/d eps [dL/d leaf]` along the seeded direction.
    pub fn backward_with_tangent(
        &self,
        seeds: &[(NodeId, Matrix)],
        seed_tangents: &[(NodeId, Matrix)],
        value_tangents: &[Option<Matrix>],
    ) -> Result<(Vec<Option<Matrix>>, Vec<Option<Matrix>>)> {
        if value_tangents.len() != self.nodes.len() {
            return Err(Gfn2Error::InvalidInput(
                "backward_with_tangent: value tangent length mismatch".to_string(),
            ));
        }
        let mut grads: Vec<Option<Matrix>> = vec![None; self.nodes.len()];
        let mut gdots: Vec<Option<Matrix>> = vec![None; self.nodes.len()];
        for (id, seed) in seeds {
            let (rows, cols) = self.shape(*id);
            if seed.rows() != rows || seed.cols() != cols {
                return Err(Gfn2Error::InvalidInput(
                    "backward_with_tangent: seed shape mismatch".to_string(),
                ));
            }
            accumulate(&mut grads[*id], seed, rows, cols);
        }
        for (id, seed) in seed_tangents {
            let (rows, cols) = self.shape(*id);
            if seed.rows() != rows || seed.cols() != cols {
                return Err(Gfn2Error::InvalidInput(
                    "backward_with_tangent: seed tangent shape mismatch".to_string(),
                ));
            }
            accumulate(&mut gdots[*id], seed, rows, cols);
        }
        let zero_like = |rows: usize, cols: usize| Matrix::zeros(rows, cols);
        for id in (0..self.nodes.len()).rev() {
            let g = grads[id].clone();
            let gd = gdots[id].clone();
            if g.is_none() && gd.is_none() {
                continue;
            }
            let (rows_id, cols_id) = self.shape(id);
            let g = g.unwrap_or_else(|| zero_like(rows_id, cols_id));
            let gd = gd.unwrap_or_else(|| zero_like(rows_id, cols_id));
            match &self.nodes[id].op {
                Op::Leaf => {}
                Op::MatMul { a, b } => {
                    let sa = self.shape(*a);
                    let sb = self.shape(*b);
                    let bt = self.nodes[*b].value.transpose();
                    let at = self.nodes[*a].value.transpose();
                    let ga = g.matmul(&bt)?;
                    let gb = at.matmul(&g)?;
                    accumulate(&mut grads[*a], &ga, sa.0, sa.1);
                    accumulate(&mut grads[*b], &gb, sb.0, sb.1);
                    // tangents: d(ga) = gd.B^T + g.(dB)^T ; d(gb) = dA^T.g + A^T.gd
                    let mut dga = gd.matmul(&bt)?;
                    if let Some(db) = value_tangents[*b].as_ref() {
                        let extra = g.matmul(&db.transpose())?;
                        for (v, s) in dga.as_mut_slice().iter_mut().zip(extra.as_slice()) {
                            *v += *s;
                        }
                    }
                    let mut dgb = at.matmul(&gd)?;
                    if let Some(da) = value_tangents[*a].as_ref() {
                        let extra = da.transpose().matmul(&g)?;
                        for (v, s) in dgb.as_mut_slice().iter_mut().zip(extra.as_slice()) {
                            *v += *s;
                        }
                    }
                    accumulate(&mut gdots[*a], &dga, sa.0, sa.1);
                    accumulate(&mut gdots[*b], &dgb, sb.0, sb.1);
                }
                Op::Add { a, b } => {
                    let (rows, cols) = self.shape(*a);
                    accumulate(&mut grads[*a], &g, rows, cols);
                    accumulate(&mut grads[*b], &g, rows, cols);
                    accumulate(&mut gdots[*a], &gd, rows, cols);
                    accumulate(&mut gdots[*b], &gd, rows, cols);
                }
                Op::Scale { x, c } => {
                    let (rows, cols) = self.shape(*x);
                    let mut gx = g.clone();
                    let mut gdx = gd.clone();
                    for v in gx.as_mut_slice() {
                        *v *= *c;
                    }
                    for v in gdx.as_mut_slice() {
                        *v *= *c;
                    }
                    accumulate(&mut grads[*x], &gx, rows, cols);
                    accumulate(&mut gdots[*x], &gdx, rows, cols);
                }
                Op::AddBias { x, bias } => {
                    let (rows, cols) = self.shape(*x);
                    accumulate(&mut grads[*x], &g, rows, cols);
                    accumulate(&mut gdots[*x], &gd, rows, cols);
                    let mut gb = Matrix::zeros(1, cols);
                    let mut gdb = Matrix::zeros(1, cols);
                    for r in 0..rows {
                        for c in 0..cols {
                            gb[(0, c)] += g[(r, c)];
                            gdb[(0, c)] += gd[(r, c)];
                        }
                    }
                    accumulate(&mut grads[*bias], &gb, 1, cols);
                    accumulate(&mut gdots[*bias], &gdb, 1, cols);
                }
                Op::Silu { x } => {
                    let (rows, cols) = self.shape(*x);
                    let vx = &self.nodes[*x].value;
                    let dx = value_tangents[*x].as_ref();
                    let mut gx = Matrix::zeros(rows, cols);
                    let mut gdx = Matrix::zeros(rows, cols);
                    for r in 0..rows {
                        for c in 0..cols {
                            let v = vx[(r, c)];
                            let s = sigmoid(v);
                            let sp = s * (1.0 - s);
                            let y1 = s + v * sp; // silu'
                            let spp = sp * (1.0 - 2.0 * s); // sigma''
                            let y2 = 2.0 * sp + v * spp; // silu''
                            gx[(r, c)] = g[(r, c)] * y1;
                            let vdot = dx.map(|d| d[(r, c)]).unwrap_or(0.0);
                            gdx[(r, c)] = gd[(r, c)] * y1 + g[(r, c)] * y2 * vdot;
                        }
                    }
                    accumulate(&mut grads[*x], &gx, rows, cols);
                    accumulate(&mut gdots[*x], &gdx, rows, cols);
                }
                Op::Hadamard { a, b } => {
                    let (rows, cols) = self.shape(*a);
                    let va = &self.nodes[*a].value;
                    let vb = &self.nodes[*b].value;
                    let da = value_tangents[*a].as_ref();
                    let db = value_tangents[*b].as_ref();
                    let mut ga = Matrix::zeros(rows, cols);
                    let mut gb = Matrix::zeros(rows, cols);
                    let mut gda = Matrix::zeros(rows, cols);
                    let mut gdb = Matrix::zeros(rows, cols);
                    for r in 0..rows {
                        for c in 0..cols {
                            let gv = g[(r, c)];
                            let gdv = gd[(r, c)];
                            let av = va[(r, c)];
                            let bv = vb[(r, c)];
                            let dav = da.map(|d| d[(r, c)]).unwrap_or(0.0);
                            let dbv = db.map(|d| d[(r, c)]).unwrap_or(0.0);
                            ga[(r, c)] = gv * bv;
                            gb[(r, c)] = gv * av;
                            gda[(r, c)] = gdv * bv + gv * dbv;
                            gdb[(r, c)] = gdv * av + gv * dav;
                        }
                    }
                    accumulate(&mut grads[*a], &ga, rows, cols);
                    accumulate(&mut grads[*b], &gb, rows, cols);
                    accumulate(&mut gdots[*a], &gda, rows, cols);
                    accumulate(&mut gdots[*b], &gdb, rows, cols);
                }
                Op::HadamardBroadcast { x, s } => {
                    let (rows, cols) = self.shape(*x);
                    let vx = &self.nodes[*x].value;
                    let vs = &self.nodes[*s].value;
                    let dxv = value_tangents[*x].as_ref();
                    let dsv = value_tangents[*s].as_ref();
                    let mut gx = Matrix::zeros(rows, cols);
                    let mut gs = Matrix::zeros(rows, 1);
                    let mut gdx = Matrix::zeros(rows, cols);
                    let mut gds = Matrix::zeros(rows, 1);
                    for r in 0..rows {
                        let f = vs[(r, 0)];
                        let df = dsv.map(|d| d[(r, 0)]).unwrap_or(0.0);
                        for c in 0..cols {
                            let gv = g[(r, c)];
                            let gdv = gd[(r, c)];
                            let xv = vx[(r, c)];
                            let dxvv = dxv.map(|d| d[(r, c)]).unwrap_or(0.0);
                            gx[(r, c)] = gv * f;
                            gdx[(r, c)] = gdv * f + gv * df;
                            gs[(r, 0)] += gv * xv;
                            gds[(r, 0)] += gdv * xv + gv * dxvv;
                        }
                    }
                    accumulate(&mut grads[*x], &gx, rows, cols);
                    accumulate(&mut grads[*s], &gs, rows, 1);
                    accumulate(&mut gdots[*x], &gdx, rows, cols);
                    accumulate(&mut gdots[*s], &gds, rows, 1);
                }
                Op::SegmentSum { x, segments } => {
                    let (rows, cols) = self.shape(*x);
                    let mut gx = Matrix::zeros(rows, cols);
                    let mut gdx = Matrix::zeros(rows, cols);
                    for (r, &seg) in segments.iter().enumerate() {
                        for c in 0..cols {
                            gx[(r, c)] = g[(seg, c)];
                            gdx[(r, c)] = gd[(seg, c)];
                        }
                    }
                    accumulate(&mut grads[*x], &gx, rows, cols);
                    accumulate(&mut gdots[*x], &gdx, rows, cols);
                }
                Op::Gather { x, index } => {
                    let (rows, cols) = self.shape(*x);
                    let mut gx = Matrix::zeros(rows, cols);
                    let mut gdx = Matrix::zeros(rows, cols);
                    for (r, &src) in index.iter().enumerate() {
                        for c in 0..cols {
                            gx[(src, c)] += g[(r, c)];
                            gdx[(src, c)] += gd[(r, c)];
                        }
                    }
                    accumulate(&mut grads[*x], &gx, rows, cols);
                    accumulate(&mut gdots[*x], &gdx, rows, cols);
                }
                Op::CgContract { a, b, table } => {
                    let (a_rows, a_cols) = self.shape(*a);
                    let (b_rows, b_cols) = self.shape(*b);
                    let broadcast_a = a_cols == 1 && b_cols != 1;
                    let va = &self.nodes[*a].value;
                    let vb = &self.nodes[*b].value;
                    let da = value_tangents[*a].as_ref();
                    let db = value_tangents[*b].as_ref();
                    let mut ga = Matrix::zeros(a_rows, a_cols);
                    let mut gb = Matrix::zeros(b_rows, b_cols);
                    let mut gda = Matrix::zeros(a_rows, a_cols);
                    let mut gdb = Matrix::zeros(b_rows, b_cols);
                    for &(i, j, k, w) in &table.triples {
                        let (i, j, k) = (i as usize, j as usize, k as usize);
                        for c in 0..b_cols {
                            let gi = g[(i, c)];
                            let gdi = gd[(i, c)];
                            let av = if broadcast_a { va[(j, 0)] } else { va[(j, c)] };
                            let bv = vb[(k, c)];
                            let dav = da
                                .map(|d| if broadcast_a { d[(j, 0)] } else { d[(j, c)] })
                                .unwrap_or(0.0);
                            let dbv = db.map(|d| d[(k, c)]).unwrap_or(0.0);
                            if broadcast_a {
                                ga[(j, 0)] += w * gi * bv;
                                gda[(j, 0)] += w * (gdi * bv + gi * dbv);
                            } else {
                                ga[(j, c)] += w * gi * bv;
                                gda[(j, c)] += w * (gdi * bv + gi * dbv);
                            }
                            gb[(k, c)] += w * gi * av;
                            gdb[(k, c)] += w * (gdi * av + gi * dav);
                        }
                    }
                    accumulate(&mut grads[*a], &ga, a_rows, a_cols);
                    accumulate(&mut grads[*b], &gb, b_rows, b_cols);
                    accumulate(&mut gdots[*a], &gda, a_rows, a_cols);
                    accumulate(&mut gdots[*b], &gdb, b_rows, b_cols);
                }
                Op::ClampSte { x, scale } => {
                    let (rows, cols) = self.shape(*x);
                    let mut gx = g.clone();
                    let mut gdx = gd.clone();
                    for v in gx.as_mut_slice() {
                        *v *= *scale;
                    }
                    for v in gdx.as_mut_slice() {
                        *v *= *scale;
                    }
                    accumulate(&mut grads[*x], &gx, rows, cols);
                    accumulate(&mut gdots[*x], &gdx, rows, cols);
                }
                Op::SmoothBound { x, scale, limit } => {
                    // Same shape as the `Silu` arm: the adjoint picks up `B'`
                    // and the adjoint TANGENT picks up `B'` plus the curvature
                    // term `B'' * xdot`, which is the whole difference between
                    // this op and the straight-through one at second order.
                    let (rows, cols) = self.shape(*x);
                    let vx = &self.nodes[*x].value;
                    let dx = value_tangents[*x].as_ref();
                    let mut gx = Matrix::zeros(rows, cols);
                    let mut gdx = Matrix::zeros(rows, cols);
                    for r in 0..rows {
                        for c in 0..cols {
                            let (d1, d2) = smooth_bound_derivatives(vx[(r, c)], *scale, *limit);
                            gx[(r, c)] = g[(r, c)] * d1;
                            let vdot = dx.map(|d| d[(r, c)]).unwrap_or(0.0);
                            gdx[(r, c)] = gd[(r, c)] * d1 + g[(r, c)] * d2 * vdot;
                        }
                    }
                    accumulate(&mut grads[*x], &gx, rows, cols);
                    accumulate(&mut gdots[*x], &gdx, rows, cols);
                }
                Op::Sum { x } => {
                    let (rows, cols) = self.shape(*x);
                    let seed = g[(0, 0)];
                    let seed_dot = gd[(0, 0)];
                    let mut gx = Matrix::zeros(rows, cols);
                    let mut gdx = Matrix::zeros(rows, cols);
                    for v in gx.as_mut_slice() {
                        *v = seed;
                    }
                    for v in gdx.as_mut_slice() {
                        *v = seed_dot;
                    }
                    accumulate(&mut grads[*x], &gx, rows, cols);
                    accumulate(&mut gdots[*x], &gdx, rows, cols);
                }
            }
        }
        Ok((grads, gdots))
    }
}

fn accumulate(slot: &mut Option<Matrix>, add: &Matrix, rows: usize, cols: usize) {
    match slot {
        Some(existing) => {
            for (v, s) in existing.as_mut_slice().iter_mut().zip(add.as_slice()) {
                *v += *s;
            }
        }
        None => {
            debug_assert_eq!((add.rows(), add.cols()), (rows, cols));
            *slot = Some(add.clone());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nn::rng::Pcg32;

    fn random_matrix(rng: &mut Pcg32, rows: usize, cols: usize) -> Matrix {
        let data = (0..rows * cols).map(|_| rng.normal() * 0.5).collect();
        Matrix::from_vec(rows, cols, data).unwrap()
    }

    /// `B(x)` alone, so the finite-difference references below never go
    /// through the tape they are checking.
    fn smooth_bound_value(x: f64, scale: f64, limit: f64) -> f64 {
        limit * (scale * x / limit).tanh()
    }

    /// The smooth bound's FIRST derivative is exact, including deep in the
    /// saturating regime where the hard clamp's straight-through convention
    /// is wrong by a factor of infinity (`scale` reported against a true `0`).
    ///
    /// Checked at inputs spanning four decades, so the assertion covers the
    /// linear interior, the knee and full saturation with one tolerance.
    #[test]
    fn smooth_bound_first_derivative_is_exact_everywhere() {
        let (scale, limit) = (1.0e-4, 0.5);
        for &x in &[0.0, 1.0e2, 2.5e3, 5.0e3, 2.0e4, -3.7e4, 1.0e5] {
            let mut tape = Tape::new();
            let leaf = tape.leaf(Matrix::from_vec(1, 1, vec![x]).unwrap());
            let out = tape.smooth_bound(leaf, scale, limit);
            let seed = Matrix::from_vec(1, 1, vec![1.0]).unwrap();
            let grads = tape.backward(&[(out, seed)]).unwrap();
            let analytic = grads[leaf].as_ref().unwrap()[(0, 0)];

            // Central difference of the value, with a step scaled to the
            // input so the ratio stays inside the FD floor at every decade.
            let h = 1.0_f64.max(x.abs()) * 1.0e-6;
            let fd = (smooth_bound_value(x + h, scale, limit)
                - smooth_bound_value(x - h, scale, limit))
                / (2.0 * h);
            let scale_ref = analytic.abs().max(fd.abs()).max(1.0e-30);
            assert!(
                (analytic - fd).abs() / scale_ref < 1.0e-6,
                "x = {x:.3e}: analytic {analytic:.12e} vs FD {fd:.12e}"
            );
        }
    }

    /// The SECOND derivative is exact too — the forward-over-reverse pass
    /// that the analytic NN Hessian's curvature block runs on.
    #[test]
    fn smooth_bound_second_derivative_is_exact_everywhere() {
        let (scale, limit) = (1.0e-4, 0.5);
        for &x in &[0.0_f64, 1.0e3, 5.0e3, 1.5e4, -2.2e4] {
            // d/dx of the first derivative, by central difference of the
            // analytic first derivative.
            let first = |v: f64| -> f64 {
                let mut tape = Tape::new();
                let leaf = tape.leaf(Matrix::from_vec(1, 1, vec![v]).unwrap());
                let out = tape.smooth_bound(leaf, scale, limit);
                let seed = Matrix::from_vec(1, 1, vec![1.0]).unwrap();
                let grads = tape.backward(&[(out, seed)]).unwrap();
                grads[leaf].as_ref().unwrap()[(0, 0)]
            };
            let h = 1.0_f64.max(x.abs()) * 1.0e-6;
            let fd = (first(x + h) - first(x - h)) / (2.0 * h);

            // ... against the closed form the tape's tangent pass uses.
            let (_, analytic) = smooth_bound_derivatives(x, scale, limit);
            let scale_ref = analytic.abs().max(fd.abs()).max(1.0e-30);
            assert!(
                (analytic - fd).abs() / scale_ref < 1.0e-5,
                "x = {x:.3e}: analytic {analytic:.12e} vs FD {fd:.12e}"
            );
        }
    }

    /// The two bounds are interchangeable where the network actually lives
    /// and differ only as the bound is approached — which is what makes
    /// `--bound tanh` a drop-in choice rather than a different model class.
    ///
    /// `tanh u = u - u^3/3 + O(u^5)`, so the relative gap at `|B| = f * limit`
    /// is `O(f^2)`: sub-percent below a tenth of the bound, and total at the
    /// bound itself, where the clamp stops moving and `tanh` does not.
    #[test]
    fn smooth_bound_agrees_with_the_clamp_until_the_bound_is_approached() {
        let (scale, limit) = (1.0e-4, 0.5);
        for &(fraction, tol) in &[(0.01_f64, 1.0e-4_f64), (0.1, 4.0e-3), (0.5, 1.0e-1)] {
            let x = fraction * limit / scale;
            let hard: f64 = (scale * x).clamp(-limit, limit);
            let soft = smooth_bound_value(x, scale, limit);
            assert!(
                (soft - hard).abs() / hard.abs() < tol,
                "at {:.0}% of the bound: clamp {hard:.9e} vs tanh {soft:.9e}",
                fraction * 100.0
            );
        }
        // Deep saturation. Mathematically `tanh` never reaches 1, but in f64
        // it does, at `|scale x / limit| >~ 19` where `1 - tanh u` drops below
        // the ulp of 1. That is NOT the clamp's problem returning by another
        // route: what makes the clamp unusable at the bound is that the value
        // stops moving while the straight-through slope stays at `scale`, so
        // the reported derivative describes a function the code is not
        // evaluating. Here the value and the slope saturate TOGETHER - at
        // f64 saturation the analytic derivative is exactly zero, which is the
        // true derivative of a function that is (numerically) constant there.
        // No convention is being papered over, so nothing downstream is lied
        // to.
        for &x in &[2.5e4_f64, 5.0e4] {
            let y = smooth_bound_value(x, scale, limit);
            assert!(y < limit, "expected strict interior at x = {x:.1e}: {y:.17e}");
            assert!(y > 0.499, "expected near-saturation at x = {x:.1e}: {y:.17e}");
            let (d1, _) = smooth_bound_derivatives(x, scale, limit);
            assert!(d1 > 0.0, "slope vanished before the value saturated");
        }
        for &x in &[1.0e5_f64, 1.0e9, 1.0e15] {
            let y = smooth_bound_value(x, scale, limit);
            let (d1, d2) = smooth_bound_derivatives(x, scale, limit);
            assert_eq!(y, limit, "f64 tanh should saturate at x = {x:.1e}");
            assert_eq!(d1, 0.0, "value saturated but slope did not, at x = {x:.1e}");
            assert_eq!(d2, 0.0, "value saturated but curvature did not");
        }
    }

    /// The three data-movement kernels (`gather`, `segment_sum`,
    /// `cg_contract`) were rewritten from per-element `[(r, c)]` indexing to
    /// row slices. That must not touch a single bit, forward OR backward, so
    /// they are pinned here against literal transcriptions of the indexed
    /// form.
    #[test]
    fn slice_kernels_match_indexed_reference_bitwise() {
        let mut rng = Pcg32::new(918_273, 7);
        let (rows, cols) = (9usize, 5usize);
        let x = random_matrix(&mut rng, rows, cols);
        let index: Arc<Vec<usize>> = Arc::new(vec![3, 0, 8, 8, 1, 5, 2, 2, 7, 4]);
        let segments: Arc<Vec<usize>> = Arc::new(vec![2, 0, 1, 1, 0, 2, 2, 0, 1, 2]);

        // gather
        let mut tape = Tape::new();
        let xid = tape.leaf(x.clone());
        let gathered = tape.gather(xid, index.clone()).unwrap();
        let mut want = Matrix::zeros(index.len(), cols);
        for (r, &src) in index.iter().enumerate() {
            for c in 0..cols {
                want[(r, c)] = x[(src, c)];
            }
        }
        assert_eq!(tape.value(gathered).as_slice(), want.as_slice());

        // segment_sum over the gathered rows
        let summed = tape.segment_sum(gathered, segments.clone(), 3).unwrap();
        let mut want_sum = Matrix::zeros(3, cols);
        for (r, &seg) in segments.iter().enumerate() {
            for c in 0..cols {
                want_sum[(seg, c)] += want[(r, c)];
            }
        }
        for (a, b) in tape
            .value(summed)
            .as_slice()
            .iter()
            .zip(want_sum.as_slice())
        {
            assert_eq!(a.to_bits(), b.to_bits());
        }

        // cg_contract, both the matched-channel and the 1-column broadcast form
        let triples: Vec<(u32, u32, u32, f64)> = vec![
            (0, 1, 2, 0.5),
            (1, 0, 0, -1.25),
            (2, 2, 1, 0.75),
            (0, 2, 2, 2.0),
            (1, 1, 1, -0.125),
        ];
        let table = Arc::new(CgTable {
            out_rows: 3,
            a_rows: 3,
            b_rows: 3,
            triples: triples.clone(),
        });
        let b_mat = random_matrix(&mut rng, 3, cols);
        let bid = tape.leaf(b_mat.clone());
        let cg = tape.cg_contract(summed, bid, table.clone()).unwrap();
        let a_mat = tape.value(summed).clone();
        let mut want_cg = Matrix::zeros(3, cols);
        for &(i, j, k, w) in &triples {
            let (i, j, k) = (i as usize, j as usize, k as usize);
            for c in 0..cols {
                want_cg[(i, c)] += w * a_mat[(j, c)] * b_mat[(k, c)];
            }
        }
        for (a, b) in tape.value(cg).as_slice().iter().zip(want_cg.as_slice()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }

        // A SEPARATE `b` leaf for the broadcast form: sharing one leaf would
        // make the two contractions' adjoints accumulate in tape order, which
        // is a property of the sweep, not of these kernels.
        let single = random_matrix(&mut rng, 3, 1);
        let sid = tape.leaf(single.clone());
        let b2_mat = random_matrix(&mut rng, 3, cols);
        let b2id = tape.leaf(b2_mat.clone());
        let cg_b = tape.cg_contract(sid, b2id, table.clone()).unwrap();
        let mut want_b = Matrix::zeros(3, cols);
        for &(i, j, k, w) in &triples {
            let (i, j, k) = (i as usize, j as usize, k as usize);
            for c in 0..cols {
                want_b[(i, c)] += w * single[(j, 0)] * b2_mat[(k, c)];
            }
        }
        for (a, b) in tape.value(cg_b).as_slice().iter().zip(want_b.as_slice()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }

        // ---- backward -------------------------------------------------
        let out = tape.add(cg, cg_b).unwrap();
        let seed = random_matrix(&mut rng, 3, cols);
        let grads = tape.backward(&[(out, seed.clone())]).unwrap();

        // reference adjoints of the cg_contract operands
        let mut ga_ref = Matrix::zeros(3, cols);
        let mut gb_ref = Matrix::zeros(3, cols);
        for &(i, j, k, w) in &triples {
            let (i, j, k) = (i as usize, j as usize, k as usize);
            for c in 0..cols {
                let gi = seed[(i, c)];
                ga_ref[(j, c)] += w * gi * b_mat[(k, c)];
                gb_ref[(k, c)] += w * gi * a_mat[(j, c)];
            }
        }
        let mut gs_ref = Matrix::zeros(3, 1);
        let mut gb2_ref = Matrix::zeros(3, cols);
        for &(i, j, k, w) in &triples {
            let (i, j, k) = (i as usize, j as usize, k as usize);
            for c in 0..cols {
                let gi = seed[(i, c)];
                gs_ref[(j, 0)] += w * gi * b2_mat[(k, c)];
                gb2_ref[(k, c)] += w * gi * single[(j, 0)];
            }
        }
        let gs = grads[sid].as_ref().unwrap();
        for (a, b) in gs.as_slice().iter().zip(gs_ref.as_slice()) {
            assert_eq!(a.to_bits(), b.to_bits(), "broadcast cg_contract d/da");
        }
        let gb = grads[bid].as_ref().unwrap();
        for (a, b) in gb.as_slice().iter().zip(gb_ref.as_slice()) {
            assert_eq!(a.to_bits(), b.to_bits(), "cg_contract d/db");
        }
        let gb2 = grads[b2id].as_ref().unwrap();
        for (a, b) in gb2.as_slice().iter().zip(gb2_ref.as_slice()) {
            assert_eq!(a.to_bits(), b.to_bits(), "broadcast cg_contract d/db");
        }
        // segment_sum / gather backward, chained from ga_ref
        let mut ggather_ref = Matrix::zeros(index.len(), cols);
        for (r, &seg) in segments.iter().enumerate() {
            for c in 0..cols {
                ggather_ref[(r, c)] = ga_ref[(seg, c)];
            }
        }
        let mut gx_ref = Matrix::zeros(rows, cols);
        for (r, &src) in index.iter().enumerate() {
            for c in 0..cols {
                gx_ref[(src, c)] += ggather_ref[(r, c)];
            }
        }
        let gx = grads[xid].as_ref().unwrap();
        for (a, b) in gx.as_slice().iter().zip(gx_ref.as_slice()) {
            assert_eq!(a.to_bits(), b.to_bits(), "gather/segment_sum backward");
        }
    }

    /// Build a small composite graph exercising every differentiable op and
    /// return (tape, leaf ids, output id). Structure:
    /// gather -> matmul -> add_bias -> silu -> hadamard_broadcast ->
    /// segment_sum -> cg_contract(with itself) -> clamp_ste(wide limit) ->
    /// scale -> add -> sum.
    fn composite(
        leaves: &[Matrix],
        segments: &Arc<Vec<usize>>,
        index: &Arc<Vec<usize>>,
        table: &Arc<CgTable>,
    ) -> (Tape, Vec<NodeId>, NodeId) {
        let mut tape = Tape::new();
        let ids: Vec<NodeId> = leaves.iter().map(|m| tape.leaf(m.clone())).collect();
        let gathered = tape.gather(ids[0], index.clone()).unwrap();
        let mm = tape.matmul(gathered, ids[1]).unwrap();
        let biased = tape.add_bias(mm, ids[2]).unwrap();
        let act = tape.silu(biased);
        let scaled_rows = tape.hadamard_broadcast(act, ids[3]).unwrap();
        let pooled = tape.segment_sum(scaled_rows, segments.clone(), 3).unwrap();
        let cg = tape.cg_contract(pooled, pooled, table.clone()).unwrap();
        let clamped = tape.clamp_ste(cg, 1.0, 1.0e6);
        let scaled = tape.scale(clamped, 0.7);
        let had = tape.hadamard(scaled, scaled).unwrap();
        let out = tape.sum(had);
        (tape, ids, out)
    }

    /// [`composite`] with the wide straight-through clamp replaced by the
    /// SMOOTH bound at a limit that actually bites, so the new op contributes
    /// real curvature (and, at third order, real `B'''`) instead of behaving
    /// like the identity.
    fn composite_smooth(
        leaves: &[Matrix],
        segments: &Arc<Vec<usize>>,
        index: &Arc<Vec<usize>>,
        table: &Arc<CgTable>,
    ) -> (Tape, Vec<NodeId>, NodeId) {
        let mut tape = Tape::new();
        let ids: Vec<NodeId> = leaves.iter().map(|m| tape.leaf(m.clone())).collect();
        let gathered = tape.gather(ids[0], index.clone()).unwrap();
        let mm = tape.matmul(gathered, ids[1]).unwrap();
        let biased = tape.add_bias(mm, ids[2]).unwrap();
        let act = tape.silu(biased);
        let scaled_rows = tape.hadamard_broadcast(act, ids[3]).unwrap();
        let pooled = tape.segment_sum(scaled_rows, segments.clone(), 3).unwrap();
        let cg = tape.cg_contract(pooled, pooled, table.clone()).unwrap();
        let bounded = tape.smooth_bound(cg, 0.6, 1.5);
        let scaled = tape.scale(bounded, 0.7);
        let had = tape.hadamard(scaled, scaled).unwrap();
        let out = tape.sum(had);
        (tape, ids, out)
    }

    fn second_order_fixture() -> (Vec<Matrix>, Arc<Vec<usize>>, Arc<Vec<usize>>, Arc<CgTable>) {
        let mut rng = Pcg32::new(20260908, 3);
        let leaves = vec![
            random_matrix(&mut rng, 5, 4),
            random_matrix(&mut rng, 4, 3),
            random_matrix(&mut rng, 1, 3),
            random_matrix(&mut rng, 6, 1),
        ];
        let segments = Arc::new(vec![0usize, 1, 1, 2, 0, 2]);
        let index = Arc::new(vec![4usize, 0, 2, 2, 1, 3]);
        let table = Arc::new(CgTable {
            out_rows: 2,
            a_rows: 3,
            b_rows: 3,
            triples: vec![
                (0, 0, 0, 1.0),
                (0, 1, 2, -0.5),
                (1, 2, 1, 0.25),
                (1, 0, 2, 0.75),
            ],
        });
        (leaves, segments, index, table)
    }

    /// `forward_tangent2` is the derivative of `forward_tangent`.
    ///
    /// Exercised over the composite graph, so every op's second-order rule is
    /// in the path at once: the bilinear product rule (`matmul`, `hadamard`,
    /// `hadamard_broadcast`, `cg_contract` — the last with the SAME node on
    /// both inputs, which is where a rule that forgets one of the two cross
    /// terms shows up), the elementwise chain rule (`silu`, `smooth_bound`)
    /// and the linear pass-throughs.
    ///
    /// The reference displaces the LEAVES along `v` and finite-differences the
    /// first-order pass along `u`, so the analytic second-order pass is never
    /// compared against itself.
    #[test]
    fn forward_tangent2_is_the_derivative_of_the_first_order_pass() {
        let (leaves, segments, index, table) = second_order_fixture();
        let mut rng = Pcg32::new(4_242, 11);
        let du: Vec<Matrix> = leaves
            .iter()
            .map(|m| random_matrix(&mut rng, m.rows(), m.cols()))
            .collect();
        let dv: Vec<Matrix> = leaves
            .iter()
            .map(|m| random_matrix(&mut rng, m.rows(), m.cols()))
            .collect();

        let (tape, ids, out) = composite_smooth(&leaves, &segments, &index, &table);
        let seed_u: Vec<(NodeId, Matrix)> =
            ids.iter().zip(&du).map(|(i, m)| (*i, m.clone())).collect();
        let seed_v: Vec<(NodeId, Matrix)> =
            ids.iter().zip(&dv).map(|(i, m)| (*i, m.clone())).collect();
        let dot_u = tape.forward_tangent(&seed_u).unwrap();
        let dot_v = tape.forward_tangent(&seed_v).unwrap();
        // The leaves move LINEARLY along v, so they carry no second tangent.
        let ddot = tape.forward_tangent2(&dot_u, &dot_v, &[]).unwrap();
        let analytic = ddot[out].as_ref().expect("mixed tangent")[(0, 0)];

        let step = 1.0e-6;
        let along_v = |eps: f64| -> f64 {
            let moved: Vec<Matrix> = leaves
                .iter()
                .zip(&dv)
                .map(|(m, d)| {
                    let mut x = m.clone();
                    for (a, b) in x.as_mut_slice().iter_mut().zip(d.as_slice()) {
                        *a += eps * *b;
                    }
                    x
                })
                .collect();
            let (t, i, o) = composite_smooth(&moved, &segments, &index, &table);
            let s: Vec<(NodeId, Matrix)> =
                i.iter().zip(&du).map(|(n, m)| (*n, m.clone())).collect();
            t.forward_tangent(&s).unwrap()[o].as_ref().expect("tangent")[(0, 0)]
        };
        let fd = (along_v(step) - along_v(-step)) / (2.0 * step);
        assert!(
            (analytic - fd).abs() <= 1.0e-6 * (1.0 + analytic.abs().max(fd.abs())),
            "analytic {analytic:.12e} vs FD {fd:.12e}"
        );
        assert!(
            analytic.abs() > 1.0e-3,
            "fixture is too flat to be a test: {analytic:.3e}"
        );

        // The mixed tangent is symmetric in its two directions.
        let swapped = tape.forward_tangent2(&dot_v, &dot_u, &[]).unwrap();
        let other = swapped[out].as_ref().expect("mixed tangent")[(0, 0)];
        assert!(
            (analytic - other).abs() <= 1.0e-12 * (1.0 + analytic.abs()),
            "d2/dudv {analytic:.15e} != d2/dvdu {other:.15e}"
        );
    }

    /// The `seeds_uv` channel: leaves that are themselves CURVED in the
    /// displacement carry a second tangent, and it must ride the same chain
    /// rule as the first-order one.
    ///
    /// This is not decoration — it is how the encoder's featurization
    /// curvature enters. The tape sees the radial and spherical-harmonic
    /// values as leaves, so their geometric second derivatives can only come
    /// in through this seed.
    #[test]
    fn forward_tangent2_carries_curved_leaves() {
        let (leaves, segments, index, table) = second_order_fixture();
        let mut rng = Pcg32::new(9_001, 5);
        let d: Vec<Matrix> = leaves
            .iter()
            .map(|m| random_matrix(&mut rng, m.rows(), m.cols()))
            .collect();
        let w: Vec<Matrix> = leaves
            .iter()
            .map(|m| random_matrix(&mut rng, m.rows(), m.cols()))
            .collect();

        // Leaf path x(eps) = x + eps d + eps^2/2 w, so dx/deps = d at eps = 0
        // and d2x/deps2 = w.
        let at = |eps: f64| -> Vec<Matrix> {
            leaves
                .iter()
                .enumerate()
                .map(|(k, m)| {
                    let mut x = m.clone();
                    for (j, a) in x.as_mut_slice().iter_mut().enumerate() {
                        *a += eps * d[k].as_slice()[j] + 0.5 * eps * eps * w[k].as_slice()[j];
                    }
                    x
                })
                .collect()
        };
        let value = |eps: f64| -> f64 {
            let (t, _, o) = composite_smooth(&at(eps), &segments, &index, &table);
            t.value(o)[(0, 0)]
        };

        let (tape, ids, out) = composite_smooth(&leaves, &segments, &index, &table);
        let seed_d: Vec<(NodeId, Matrix)> =
            ids.iter().zip(&d).map(|(i, m)| (*i, m.clone())).collect();
        let seed_w: Vec<(NodeId, Matrix)> =
            ids.iter().zip(&w).map(|(i, m)| (*i, m.clone())).collect();
        let dot = tape.forward_tangent(&seed_d).unwrap();
        let ddot = tape.forward_tangent2(&dot, &dot, &seed_w).unwrap();
        let analytic = ddot[out].as_ref().expect("second tangent")[(0, 0)];

        let h = 1.0e-4;
        let fd = (value(h) - 2.0 * value(0.0) + value(-h)) / (h * h);
        assert!(
            (analytic - fd).abs() <= 2.0e-5 * (1.0 + analytic.abs().max(fd.abs())),
            "analytic {analytic:.12e} vs FD {fd:.12e}"
        );

        // Dropping the leaf curvature changes the answer, so the seed is
        // load-bearing rather than a channel that happens to be zero.
        let without = tape.forward_tangent2(&dot, &dot, &[]).unwrap();
        let bare = without[out].as_ref().expect("second tangent")[(0, 0)];
        assert!(
            (bare - analytic).abs() > 1.0e-3 * (1.0 + analytic.abs()),
            "leaf second tangents made no difference: {bare:.6e} vs {analytic:.6e}"
        );
    }

    /// The third-order reverse pass: `g_uv` is the derivative of
    /// `backward_with_tangent`'s adjoint tangent along the second direction.
    ///
    /// Three things are pinned at once, and the first two matter as much as
    /// the third: the new pass must REPRODUCE the existing second-order one
    /// (`g` and `g_u`), because otherwise a third-order number could be right
    /// while the Hessian path it is supposed to extend quietly changed; and
    /// the mixed adjoint must be symmetric in the two directions.
    ///
    /// The reference displaces the leaves along `v` and finite-differences
    /// `backward_with_tangent` along `u`, so nothing is compared against
    /// itself.
    #[test]
    fn backward_with_two_tangents_extends_the_second_order_pass() {
        let (leaves, segments, index, table) = second_order_fixture();
        let mut rng = Pcg32::new(31_337, 2);
        let du: Vec<Matrix> = leaves
            .iter()
            .map(|m| random_matrix(&mut rng, m.rows(), m.cols()))
            .collect();
        let dv: Vec<Matrix> = leaves
            .iter()
            .map(|m| random_matrix(&mut rng, m.rows(), m.cols()))
            .collect();

        let (tape, ids, out) = composite_smooth(&leaves, &segments, &index, &table);
        let seed = Matrix::from_vec(1, 1, vec![1.0]).unwrap();
        let seed_u: Vec<(NodeId, Matrix)> =
            ids.iter().zip(&du).map(|(i, m)| (*i, m.clone())).collect();
        let seed_v: Vec<(NodeId, Matrix)> =
            ids.iter().zip(&dv).map(|(i, m)| (*i, m.clone())).collect();
        let dot_u = tape.forward_tangent(&seed_u).unwrap();
        let dot_v = tape.forward_tangent(&seed_v).unwrap();
        let ddot = tape.forward_tangent2(&dot_u, &dot_v, &[]).unwrap();

        let (g, gu, gv, guv) = tape
            .backward_with_two_tangents(&[(out, seed.clone())], &dot_u, &dot_v, &ddot)
            .unwrap();

        // (1) reproduces the existing passes.
        let plain = tape.backward(&[(out, seed.clone())]).unwrap();
        let (g2, gu2) = tape
            .backward_with_tangent(&[(out, seed.clone())], &[], &dot_u)
            .unwrap();
        for leaf in &ids {
            for (name, a, b) in [
                ("g vs backward", g[*leaf].as_ref(), plain[*leaf].as_ref()),
                ("g vs backward_with_tangent", g[*leaf].as_ref(), g2[*leaf].as_ref()),
                ("g_u", gu[*leaf].as_ref(), gu2[*leaf].as_ref()),
            ] {
                let (a, b) = (a.expect(name), b.expect(name));
                for (x, y) in a.as_slice().iter().zip(b.as_slice()) {
                    assert!(
                        (x - y).abs() <= 1.0e-12 * (1.0 + x.abs()),
                        "{name}: {x:.15e} vs {y:.15e}"
                    );
                }
            }
        }

        // (2) g_uv is the derivative of g_u along v.
        let step = 1.0e-6;
        let gu_at = |eps: f64| -> Vec<Matrix> {
            let moved: Vec<Matrix> = leaves
                .iter()
                .zip(&dv)
                .map(|(m, d)| {
                    let mut x = m.clone();
                    for (a, b) in x.as_mut_slice().iter_mut().zip(d.as_slice()) {
                        *a += eps * *b;
                    }
                    x
                })
                .collect();
            let (t, i, o) = composite_smooth(&moved, &segments, &index, &table);
            let su: Vec<(NodeId, Matrix)> =
                i.iter().zip(&du).map(|(n, m)| (*n, m.clone())).collect();
            let d = t.forward_tangent(&su).unwrap();
            let (_, gd) = t
                .backward_with_tangent(&[(o, seed.clone())], &[], &d)
                .unwrap();
            i.iter().map(|n| gd[*n].as_ref().unwrap().clone()).collect()
        };
        let plus = gu_at(step);
        let minus = gu_at(-step);
        let mut worst: f64 = 0.0;
        let mut biggest: f64 = 0.0;
        for (k, leaf) in ids.iter().enumerate() {
            let analytic = guv[*leaf].as_ref().expect("mixed adjoint");
            for j in 0..analytic.as_slice().len() {
                let fd = (plus[k].as_slice()[j] - minus[k].as_slice()[j]) / (2.0 * step);
                let a = analytic.as_slice()[j];
                biggest = biggest.max(a.abs());
                worst = worst.max((a - fd).abs() / (1.0 + a.abs().max(fd.abs())));
            }
        }
        println!("backward_with_two_tangents vs FD: worst relative {worst:.3e}, |g_uv|max {biggest:.3e}");
        assert!(worst < 5.0e-6, "worst relative deviation {worst:.3e}");
        assert!(biggest > 1.0e-2, "fixture too flat to test: {biggest:.3e}");

        // (3) symmetry in the two directions.
        let (_, _, _, guv_swapped) = tape
            .backward_with_two_tangents(&[(out, seed)], &dot_v, &dot_u, &ddot)
            .unwrap();
        for leaf in &ids {
            let a = guv[*leaf].as_ref().unwrap();
            let b = guv_swapped[*leaf].as_ref().unwrap();
            for (x, y) in a.as_slice().iter().zip(b.as_slice()) {
                assert!(
                    (x - y).abs() <= 1.0e-12 * (1.0 + x.abs()),
                    "asymmetric mixed adjoint: {x:.15e} vs {y:.15e}"
                );
            }
        }
        // g_v must equal g_u with the directions exchanged, which also
        // catches a rule that silently drops one of the two channels.
        let (_, gu_swapped, _, _) = tape
            .backward_with_two_tangents(
                &[(out, Matrix::from_vec(1, 1, vec![1.0]).unwrap())],
                &dot_v,
                &dot_u,
                &ddot,
            )
            .unwrap();
        for leaf in &ids {
            let a = gv[*leaf].as_ref().unwrap();
            let b = gu_swapped[*leaf].as_ref().unwrap();
            for (x, y) in a.as_slice().iter().zip(b.as_slice()) {
                assert!((x - y).abs() <= 1.0e-12 * (1.0 + x.abs()));
            }
        }
    }

    #[test]
    fn composite_gradcheck_matches_finite_difference() {
        let mut rng = Pcg32::new(20260821, 1);
        // leaves: node features (5x4), weight (4x3), bias (1x3), row scale (6x1)
        let leaves = vec![
            random_matrix(&mut rng, 5, 4),
            random_matrix(&mut rng, 4, 3),
            random_matrix(&mut rng, 1, 3),
            random_matrix(&mut rng, 6, 1),
        ];
        let segments = Arc::new(vec![0usize, 1, 1, 2, 0, 2]);
        let index = Arc::new(vec![4usize, 0, 2, 2, 1, 3]);
        let table = Arc::new(CgTable {
            out_rows: 2,
            a_rows: 3,
            b_rows: 3,
            triples: vec![
                (0, 0, 0, 1.0),
                (0, 1, 2, -0.5),
                (1, 2, 1, 0.25),
                (1, 0, 2, 0.75),
            ],
        });
        let (tape, ids, out) = composite(&leaves, &segments, &index, &table);
        let seed = Matrix::from_vec(1, 1, vec![1.0]).unwrap();
        let grads = tape.backward(&[(out, seed)]).unwrap();
        let step = 1.0e-6;
        for (leaf_pos, leaf) in leaves.iter().enumerate() {
            let analytic = grads[ids[leaf_pos]].as_ref().expect("leaf gradient");
            for idx in 0..leaf.as_slice().len() {
                let mut plus = leaves.clone();
                plus[leaf_pos].as_mut_slice()[idx] += step;
                let (tp, _, op) = composite(&plus, &segments, &index, &table);
                let fp = tp.value(op)[(0, 0)];
                let mut minus = leaves.clone();
                minus[leaf_pos].as_mut_slice()[idx] -= step;
                let (tm, _, om) = composite(&minus, &segments, &index, &table);
                let fm = tm.value(om)[(0, 0)];
                let fd = (fp - fm) / (2.0 * step);
                let ana = analytic.as_slice()[idx];
                assert!(
                    (fd - ana).abs() <= 1.0e-6 * (1.0 + fd.abs().max(ana.abs())),
                    "leaf {leaf_pos} entry {idx}: analytic {ana:.9e} vs FD {fd:.9e}"
                );
            }
        }
    }

    #[test]
    fn hvp_matches_fd_of_gradient() {
        // Forward-over-reverse HVP against the central FD of the reverse-mode
        // gradient, on the full composite graph.
        let mut rng = Pcg32::new(20260822, 3);
        let leaves = vec![
            random_matrix(&mut rng, 5, 4),
            random_matrix(&mut rng, 4, 3),
            random_matrix(&mut rng, 1, 3),
            random_matrix(&mut rng, 6, 1),
        ];
        let segments = Arc::new(vec![0usize, 1, 1, 2, 0, 2]);
        let index = Arc::new(vec![4usize, 0, 2, 2, 1, 3]);
        let table = Arc::new(CgTable {
            out_rows: 2,
            a_rows: 3,
            b_rows: 3,
            triples: vec![
                (0, 0, 0, 1.0),
                (0, 1, 2, -0.5),
                (1, 2, 1, 0.25),
                (1, 0, 2, 0.75),
            ],
        });
        let gradient = |leaves: &[Matrix]| -> Vec<Matrix> {
            let (tape, ids, out) = composite(leaves, &segments, &index, &table);
            let one = Matrix::from_vec(1, 1, vec![1.0]).unwrap();
            let grads = tape.backward(&[(out, one)]).unwrap();
            ids.iter()
                .map(|&id| {
                    grads[id].clone().unwrap_or_else(|| {
                        Matrix::zeros(tape.value(id).rows(), tape.value(id).cols())
                    })
                })
                .collect()
        };
        // direction: a tangent on leaf 0 and leaf 3 simultaneously
        let dir0 = random_matrix(&mut rng, 5, 4);
        let dir3 = random_matrix(&mut rng, 6, 1);
        let (tape, ids, out) = composite(&leaves, &segments, &index, &table);
        let tangents = tape
            .forward_tangent(&[(ids[0], dir0.clone()), (ids[3], dir3.clone())])
            .unwrap();
        let one = Matrix::from_vec(1, 1, vec![1.0]).unwrap();
        let (grads, gdots) = tape
            .backward_with_tangent(&[(out, one)], &[], &tangents)
            .unwrap();
        // consistency: the primal adjoints must equal plain backward
        let plain = gradient(&leaves);
        for (pos, &id) in ids.iter().enumerate() {
            if let Some(gm) = grads[id].as_ref() {
                assert!(gm.max_abs_diff(&plain[pos]) < 1.0e-14);
            }
        }
        // FD reference of the directional gradient derivative
        let eps = 1.0e-6;
        let mut plus = leaves.clone();
        let mut minus = leaves.clone();
        for (idx, v) in plus[0].as_mut_slice().iter_mut().enumerate() {
            *v += eps * dir0.as_slice()[idx];
        }
        for (idx, v) in plus[3].as_mut_slice().iter_mut().enumerate() {
            *v += eps * dir3.as_slice()[idx];
        }
        for (idx, v) in minus[0].as_mut_slice().iter_mut().enumerate() {
            *v -= eps * dir0.as_slice()[idx];
        }
        for (idx, v) in minus[3].as_mut_slice().iter_mut().enumerate() {
            *v -= eps * dir3.as_slice()[idx];
        }
        let gp = gradient(&plus);
        let gm = gradient(&minus);
        for (pos, &id) in ids.iter().enumerate() {
            let hvp = gdots[id].clone().unwrap_or_else(|| {
                Matrix::zeros(plain[pos].rows(), plain[pos].cols())
            });
            for k in 0..hvp.as_slice().len() {
                let fd = (gp[pos].as_slice()[k] - gm[pos].as_slice()[k]) / (2.0 * eps);
                let ana = hvp.as_slice()[k];
                assert!(
                    (fd - ana).abs() < 5.0e-6 * (1.0 + fd.abs().max(ana.abs())),
                    "leaf {pos} entry {k}: HVP {ana:.9e} vs FD {fd:.9e}"
                );
            }
        }
    }

    #[test]
    fn seed_tangents_are_linear_in_backward() {
        // With zero value tangents, the adjoint tangents must equal a plain
        // backward pass seeded with the seed tangents (linearity).
        let mut rng = Pcg32::new(77, 5);
        let x = random_matrix(&mut rng, 3, 3);
        let w = random_matrix(&mut rng, 3, 2);
        let mut tape = Tape::new();
        let xi = tape.leaf(x);
        let wi = tape.leaf(w);
        let mm = tape.matmul(xi, wi).unwrap();
        let act = tape.silu(mm);
        let s = tape.sum(act);
        let one = Matrix::from_vec(1, 1, vec![1.0]).unwrap();
        let half = Matrix::from_vec(1, 1, vec![0.5]).unwrap();
        let zero_tangents = vec![None; tape.len()];
        let (_, gdots) = tape
            .backward_with_tangent(&[(s, one)], &[(s, half.clone())], &zero_tangents)
            .unwrap();
        let plain = tape.backward(&[(s, half)]).unwrap();
        for id in [xi, wi] {
            let a = gdots[id].as_ref().unwrap();
            let b = plain[id].as_ref().unwrap();
            assert!(a.max_abs_diff(b) < 1.0e-15);
        }
    }

    #[test]
    fn cg_contract_broadcast_gradcheck() {
        let mut rng = Pcg32::new(4242, 2);
        let a = random_matrix(&mut rng, 3, 1);
        let b = random_matrix(&mut rng, 4, 5);
        let table = Arc::new(CgTable {
            out_rows: 2,
            a_rows: 3,
            b_rows: 4,
            triples: vec![
                (0, 0, 0, 0.8),
                (0, 2, 3, -1.1),
                (1, 1, 1, 0.4),
                (1, 2, 2, 0.9),
                (1, 0, 3, -0.3),
            ],
        });
        let build = |leaves: &[Matrix]| {
            let mut tape = Tape::new();
            let ai = tape.leaf(leaves[0].clone());
            let bi = tape.leaf(leaves[1].clone());
            let cg = tape.cg_contract(ai, bi, table.clone()).unwrap();
            let out = tape.sum(cg);
            (tape, vec![ai, bi], out)
        };
        let leaves = vec![a, b];
        let (tape, ids, out) = build(&leaves);
        assert_eq!(tape.value(ids[0]).cols(), 1);
        let one = Matrix::from_vec(1, 1, vec![1.0]).unwrap();
        let grads = tape.backward(&[(out, one)]).unwrap();
        let step = 1.0e-6;
        for (pos, leaf) in leaves.iter().enumerate() {
            let analytic = grads[ids[pos]].as_ref().unwrap();
            for idx in 0..leaf.as_slice().len() {
                let mut plus = leaves.clone();
                plus[pos].as_mut_slice()[idx] += step;
                let (tp, _, op) = build(&plus);
                let mut minus = leaves.clone();
                minus[pos].as_mut_slice()[idx] -= step;
                let (tm, _, om) = build(&minus);
                let fd = (tp.value(op)[(0, 0)] - tm.value(om)[(0, 0)]) / (2.0 * step);
                assert!(
                    (fd - analytic.as_slice()[idx]).abs() < 1.0e-7 * (1.0 + fd.abs()),
                    "leaf {pos} entry {idx}"
                );
            }
        }
    }

    #[test]
    fn multi_seed_backward_equals_sum_of_single_seeds() {
        let mut rng = Pcg32::new(99, 7);
        let x = random_matrix(&mut rng, 3, 3);
        let w = random_matrix(&mut rng, 3, 2);
        let mut tape = Tape::new();
        let xi = tape.leaf(x);
        let wi = tape.leaf(w);
        let mm = tape.matmul(xi, wi).unwrap();
        let act = tape.silu(mm);
        let s1 = tape.sum(mm);
        let s2 = tape.sum(act);
        let one = Matrix::from_vec(1, 1, vec![1.0]).unwrap();
        let both = tape
            .backward(&[(s1, one.clone()), (s2, one.clone())])
            .unwrap();
        let g1 = tape.backward(&[(s1, one.clone())]).unwrap();
        let g2 = tape.backward(&[(s2, one)]).unwrap();
        let combined = both[xi].as_ref().unwrap();
        let a = g1[xi].as_ref().unwrap();
        let b = g2[xi].as_ref().unwrap();
        for idx in 0..combined.as_slice().len() {
            let expect = a.as_slice()[idx] + b.as_slice()[idx];
            assert!((combined.as_slice()[idx] - expect).abs() < 1.0e-14);
        }
    }

    #[test]
    fn clamp_ste_passes_gradient_through_saturation() {
        let x = Matrix::from_vec(1, 2, vec![10.0, -10.0]).unwrap();
        let mut tape = Tape::new();
        let xi = tape.leaf(x);
        let clamped = tape.clamp_ste(xi, 1.0e-4, 0.5);
        // forward saturates well below |10 * 1e-4| ... actually 1e-3 < 0.5, use
        // a big input to hit the clamp:
        assert!((tape.value(clamped)[(0, 0)] - 1.0e-3).abs() < 1.0e-18);
        let big = Matrix::from_vec(1, 2, vec![1.0e5, -1.0e5]).unwrap();
        let mut tape2 = Tape::new();
        let bi = tape2.leaf(big);
        let cl = tape2.clamp_ste(bi, 1.0e-4, 0.5);
        assert_eq!(tape2.value(cl)[(0, 0)], 0.5);
        assert_eq!(tape2.value(cl)[(0, 1)], -0.5);
        let out = tape2.sum(cl);
        let one = Matrix::from_vec(1, 1, vec![1.0]).unwrap();
        let grads = tape2.backward(&[(out, one)]).unwrap();
        let g = grads[bi].as_ref().unwrap();
        // Straight-through: gradient is the scale even in saturation.
        assert_eq!(g[(0, 0)], 1.0e-4);
        assert_eq!(g[(0, 1)], 1.0e-4);
    }

    #[test]
    fn segment_sum_and_gather_shapes() {
        let x = Matrix::from_vec(4, 2, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]).unwrap();
        let mut tape = Tape::new();
        let xi = tape.leaf(x);
        let seg = tape
            .segment_sum(xi, Arc::new(vec![1usize, 0, 1, 1]), 2)
            .unwrap();
        assert_eq!(tape.value(seg)[(0, 0)], 3.0);
        assert_eq!(tape.value(seg)[(1, 0)], 1.0 + 5.0 + 7.0);
        let gathered = tape.gather(xi, Arc::new(vec![3usize, 3, 0])).unwrap();
        assert_eq!(tape.value(gathered).rows(), 3);
        assert_eq!(tape.value(gathered)[(0, 1)], 8.0);
        assert_eq!(tape.value(gathered)[(2, 0)], 1.0);
    }
}
