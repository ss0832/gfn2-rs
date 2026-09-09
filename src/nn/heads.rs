// SPDX-License-Identifier: GPL-3.0-or-later
//! **EXPERIMENTAL** parameter-shift prediction network (PSPN) heads for
//! NN-xTB: one independent 3-layer MLP per targeted parameter type
//! (Eq. 20-21 of the NN-xTB paper), with bounded additive shifts
//! `B(x) = clamp(c * x, [-limit, limit])` (straight-through backward) and
//! zero-initialized final layers so `Delta-p == 0` exactly at initialization
//! (elements never seen in training keep the GFN2 baseline).
//!
//! * Atom-wise heads read the per-atom invariant descriptor `z_a`.
//! * Global heads read the pooled descriptor concatenated with the total
//!   charge `Q` and the unpaired-electron count `M`.
//!
//! Heads produce dimensionless bounded shifts; the physical scaling (per
//! parameter-type RMS over the element baseline values, frozen into the
//! weight file) is applied by the overlay stage, not here.

use crate::error::{Gfn2Error, Result};
use crate::linalg::Matrix;
use crate::nn::paramset::ParamSet;
use crate::nn::rng::Pcg32;
use crate::nn::tape::{NodeId, Tape};

/// Bounded-shift constants from the paper: `B(x) = clamp(c x, [-1/2, 1/2])`.
pub const SHIFT_SCALE: f64 = 1.0e-4;
pub const SHIFT_LIMIT: f64 = 0.5;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HeadKind {
    /// Reads `z_a`, outputs one shift row per atom.
    AtomWise,
    /// Reads `[pooled z, Q, M]`, outputs a single shift row.
    Global,
}

/// Declaration of one head: `n_out` shift components of one parameter type.
#[derive(Clone, Debug)]
pub struct HeadSpec {
    pub name: String,
    pub kind: HeadKind,
    pub n_out: usize,
}

/// The PSPN head stack. Like the encoder, this owns no parameters — it
/// enumerates a deterministic schema into a [`ParamSet`] and binds them on a
/// tape at evaluation time.
/// Which bounded map closes every head.
///
/// Both send the raw head output to a parameter shift inside
/// `+-SHIFT_LIMIT` and agree to third order in a small argument
/// (`tanh u = u - u^3/3 + ...`), so a model is not silently different for
/// being trained under one or the other — but only one of them is
/// differentiable at the bound.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ShiftBound {
    /// `clamp(SHIFT_SCALE x, +-SHIFT_LIMIT)`, the NN-xTB paper's map, with the
    /// straight-through backward `dB/dx := SHIFT_SCALE`.
    ///
    /// Exact wherever the clamp is inactive, which is everywhere the
    /// saturation monitor reports below 1.0. AT the bound the true derivative
    /// is zero and the PES has a kink, so no derivative convention makes the
    /// Hessian or the third derivative exist there; reaching the bound is
    /// treated as out-of-domain by
    /// [`crate::nn::calculator::NnFallbackPolicy`] instead.
    #[default]
    Clamp,
    /// `SHIFT_LIMIT * tanh(SHIFT_SCALE x / SHIFT_LIMIT)` — analytic, so every
    /// derivative is exact everywhere and no straight-through convention is
    /// needed. The bound is approached and never met, so there is no kink to
    /// step on and the third derivative is defined at any head output.
    ///
    /// Not the paper's map, and not weight-compatible with [`Self::Clamp`] in
    /// the saturating regime: a model must be TRAINED under the bound it is
    /// evaluated with, which is why the choice is recorded in the `.gfn2nn`
    /// header rather than being a run-time flag.
    Tanh,
}

impl ShiftBound {
    /// Parse the CLI/header spelling.
    pub fn parse(name: &str) -> Result<Self> {
        match name {
            "clamp" => Ok(Self::Clamp),
            "tanh" => Ok(Self::Tanh),
            other => Err(Gfn2Error::InvalidInput(format!(
                "unknown head bound {other:?} (expected `clamp` or `tanh`)"
            ))),
        }
    }

    /// The spelling [`Self::parse`] accepts, and what the header stores.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Clamp => "clamp",
            Self::Tanh => "tanh",
        }
    }
}

pub struct HeadStack {
    pub descriptor_dim: usize,
    pub hidden: usize,
    pub specs: Vec<HeadSpec>,
    /// Bounded map closing every head. [`ShiftBound::Clamp`] unless
    /// [`HeadStack::with_bound`] says otherwise, so every existing caller and
    /// every model file written before this option keeps the paper's map.
    pub bound: ShiftBound,
}

impl HeadStack {
    pub fn new(descriptor_dim: usize, hidden: usize, specs: Vec<HeadSpec>) -> Result<Self> {
        if descriptor_dim == 0 || hidden == 0 {
            return Err(Gfn2Error::InvalidInput(
                "head stack needs nonzero descriptor and hidden dims".to_string(),
            ));
        }
        let mut seen = std::collections::HashSet::new();
        for s in &specs {
            if s.n_out == 0 {
                return Err(Gfn2Error::InvalidInput(format!(
                    "head {:?} has zero outputs",
                    s.name
                )));
            }
            if !seen.insert(s.name.clone()) {
                return Err(Gfn2Error::InvalidInput(format!(
                    "duplicate head name {:?}",
                    s.name
                )));
            }
        }
        Ok(Self {
            descriptor_dim,
            hidden,
            specs,
            bound: ShiftBound::default(),
        })
    }

    /// Same stack under a different bounded map.
    ///
    /// Consuming-builder rather than a `new` parameter so every existing call
    /// site keeps the paper's clamp without edit, and so choosing the smooth
    /// bound is always something a caller had to write down.
    pub fn with_bound(mut self, bound: ShiftBound) -> Self {
        self.bound = bound;
        self
    }

    fn input_dim(&self, kind: HeadKind) -> usize {
        match kind {
            HeadKind::AtomWise => self.descriptor_dim,
            HeadKind::Global => self.descriptor_dim + 2,
        }
    }

    /// Add every head tensor to `params` (hidden layers `N(0, 1/sqrt(fan))`,
    /// final layer and all biases zero — the zero final layer is the
    /// `Delta-p == 0` guarantee).
    pub fn init_params(&self, params: &mut ParamSet, rng: &mut Pcg32) -> Result<()> {
        for spec in &self.specs {
            let din = self.input_dim(spec.kind);
            let s1 = 1.0 / (din as f64).sqrt();
            let s2 = 1.0 / (self.hidden as f64).sqrt();
            params.add_normal(format!("head.{}.w1", spec.name), din, self.hidden, s1, rng)?;
            params.add_zeros(format!("head.{}.b1", spec.name), 1, self.hidden)?;
            params.add_normal(
                format!("head.{}.w2", spec.name),
                self.hidden,
                self.hidden,
                s2,
                rng,
            )?;
            params.add_zeros(format!("head.{}.b2", spec.name), 1, self.hidden)?;
            params.add_zeros(format!("head.{}.w3", spec.name), self.hidden, spec.n_out)?;
            params.add_zeros(format!("head.{}.b3", spec.name), 1, spec.n_out)?;
        }
        Ok(())
    }

    /// Evaluate one head on the tape. `input` must be `(n, input_dim)` for
    /// the head kind (`n` = atoms for atom-wise, 1 for global). Returns the
    /// bounded shift node `(n, n_out)`.
    pub fn forward_head(
        &self,
        tape: &mut Tape,
        spec: &HeadSpec,
        input: NodeId,
        params: &ParamSet,
        param_leaves: &[NodeId],
    ) -> Result<NodeId> {
        let leaf = |name: String| -> Result<NodeId> {
            params
                .position(&name)
                .map(|i| param_leaves[i])
                .ok_or_else(|| Gfn2Error::InvalidInput(format!("missing head parameter {name:?}")))
        };
        let w1 = leaf(format!("head.{}.w1", spec.name))?;
        let b1 = leaf(format!("head.{}.b1", spec.name))?;
        let w2 = leaf(format!("head.{}.w2", spec.name))?;
        let b2 = leaf(format!("head.{}.b2", spec.name))?;
        let w3 = leaf(format!("head.{}.w3", spec.name))?;
        let b3 = leaf(format!("head.{}.b3", spec.name))?;
        let h1 = tape.matmul(input, w1)?;
        let h1 = tape.add_bias(h1, b1)?;
        let h1 = tape.silu(h1);
        let h2 = tape.matmul(h1, w2)?;
        let h2 = tape.add_bias(h2, b2)?;
        let h2 = tape.silu(h2);
        let out = tape.matmul(h2, w3)?;
        let out = tape.add_bias(out, b3)?;
        Ok(match self.bound {
            ShiftBound::Clamp => tape.clamp_ste(out, SHIFT_SCALE, SHIFT_LIMIT),
            ShiftBound::Tanh => tape.smooth_bound(out, SHIFT_SCALE, SHIFT_LIMIT),
        })
    }

    /// Build the global-head input `[pooled z row, Q, M]` as a tape graph:
    /// pooled z is the column sum of `z_atom` (an all-ones matmul), and the
    /// two scalars are appended via a constant-leaf trick (a `(1, 2)` leaf
    /// scattered... kept simple: the caller passes them in a leaf).
    pub fn global_input(
        &self,
        tape: &mut Tape,
        z_atom: NodeId,
        charge: f64,
        unpaired: f64,
    ) -> Result<NodeId> {
        let n_atoms = tape.value(z_atom).rows();
        let d = tape.value(z_atom).cols();
        if d != self.descriptor_dim {
            return Err(Gfn2Error::InvalidInput(
                "global_input: descriptor width mismatch".to_string(),
            ));
        }
        // pooled = ones(1, n_atoms) . z_atom
        let ones = tape.leaf(Matrix::from_vec(1, n_atoms, vec![1.0; n_atoms])?);
        let pooled = tape.matmul(ones, z_atom)?; // (1, d)
        // widen to (1, d + 2): scatter columns via matmul with a fixed
        // selection matrix, then add the constant (Q, M) row.
        let mut widen = Matrix::zeros(d, d + 2);
        for i in 0..d {
            widen[(i, i)] = 1.0;
        }
        let widen = tape.leaf(widen);
        let wide = tape.matmul(pooled, widen)?;
        let mut qm = Matrix::zeros(1, d + 2);
        qm[(0, d)] = charge;
        qm[(0, d + 1)] = unpaired;
        let qm = tape.leaf(qm);
        tape.add(wide, qm)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stack() -> HeadStack {
        HeadStack::new(
            6,
            8,
            vec![
                HeadSpec {
                    name: "gam".to_string(),
                    kind: HeadKind::AtomWise,
                    n_out: 1,
                },
                HeadSpec {
                    name: "kss".to_string(),
                    kind: HeadKind::Global,
                    n_out: 3,
                },
            ],
        )
        .unwrap()
    }

    #[test]
    fn zero_initialized_heads_produce_zero_shift() {
        let stack = stack();
        let mut params = ParamSet::new();
        let mut rng = Pcg32::new(3, 1);
        stack.init_params(&mut params, &mut rng).unwrap();
        let mut tape = Tape::new();
        let leaves = params.leaves(&mut tape);
        let z = tape.leaf(
            Matrix::from_vec(4, 6, (0..24).map(|i| 0.3 * i as f64).collect()).unwrap(),
        );
        let atom_out = stack
            .forward_head(&mut tape, &stack.specs[0], z, &params, &leaves)
            .unwrap();
        assert!(tape
            .value(atom_out)
            .as_slice()
            .iter()
            .all(|&v| v == 0.0));
        let ginput = stack.global_input(&mut tape, z, -1.0, 2.0).unwrap();
        assert_eq!(tape.value(ginput).cols(), 8);
        assert_eq!(tape.value(ginput)[(0, 6)], -1.0);
        assert_eq!(tape.value(ginput)[(0, 7)], 2.0);
        let global_out = stack
            .forward_head(&mut tape, &stack.specs[1], ginput, &params, &leaves)
            .unwrap();
        assert!(tape
            .value(global_out)
            .as_slice()
            .iter()
            .all(|&v| v == 0.0));
    }

    #[test]
    fn nonzero_final_layer_is_bounded_and_differentiable() {
        let stack = stack();
        let mut params = ParamSet::new();
        let mut rng = Pcg32::new(4, 1);
        stack.init_params(&mut params, &mut rng).unwrap();
        // make the final layer huge to hit the clamp
        for v in params.get_mut("head.gam.w3").unwrap().as_mut_slice() {
            *v = 1.0e7;
        }
        let mut tape = Tape::new();
        let leaves = params.leaves(&mut tape);
        let z = tape.leaf(Matrix::from_vec(2, 6, vec![0.5; 12]).unwrap());
        let out = stack
            .forward_head(&mut tape, &stack.specs[0], z, &params, &leaves)
            .unwrap();
        for &v in tape.value(out).as_slice() {
            assert!(v.abs() <= SHIFT_LIMIT + 1.0e-15);
        }
        // STE gradient flows to w3 even at saturation
        let s = tape.sum(out);
        let one = Matrix::from_vec(1, 1, vec![1.0]).unwrap();
        let grads = tape.backward(&[(s, one)]).unwrap();
        let w3_pos = params.position("head.gam.w3").unwrap();
        let g = grads[leaves[w3_pos]].as_ref().unwrap();
        assert!(g.as_slice().iter().any(|&v| v != 0.0));
    }

    #[test]
    fn head_gradcheck_vs_finite_difference() {
        let stack = stack();
        let mut params = ParamSet::new();
        let mut rng = Pcg32::new(5, 1);
        stack.init_params(&mut params, &mut rng).unwrap();
        // small nonzero final layer so the clamp is in its LINEAR region
        // (the STE backward is exact only there; saturation is by design a
        // biased estimator).
        let mut r2 = Pcg32::new(6, 2);
        for v in params.get_mut("head.gam.w3").unwrap().as_mut_slice() {
            *v = r2.normal() * 0.5;
        }
        let z_data = Matrix::from_vec(3, 6, (0..18).map(|i| 0.1 * (i as f64) - 0.4).collect())
            .unwrap();
        let eval = |p: &ParamSet| {
            let mut t = Tape::new();
            let l = p.leaves(&mut t);
            let z = t.leaf(z_data.clone());
            let out = stack
                .forward_head(&mut t, &stack.specs[0], z, p, &l)
                .unwrap();
            let s = t.sum(out);
            t.value(s)[(0, 0)]
        };
        let mut tape = Tape::new();
        let leaves = params.leaves(&mut tape);
        let z = tape.leaf(z_data.clone());
        let out = stack
            .forward_head(&mut tape, &stack.specs[0], z, &params, &leaves)
            .unwrap();
        let s = tape.sum(out);
        let one = Matrix::from_vec(1, 1, vec![1.0]).unwrap();
        let grads = tape.backward(&[(s, one)]).unwrap();
        let step = 1.0e-6;
        for name in ["head.gam.w1", "head.gam.w2", "head.gam.w3", "head.gam.b2"] {
            let pos = params.position(name).unwrap();
            let n = params.get(name).unwrap().as_slice().len();
            for idx in [0, n / 2, n - 1] {
                let analytic = grads[leaves[pos]]
                    .as_ref()
                    .map(|m| m.as_slice()[idx])
                    .unwrap_or(0.0);
                params.get_mut(name).unwrap().as_mut_slice()[idx] += step;
                let fp = eval(&params);
                params.get_mut(name).unwrap().as_mut_slice()[idx] -= 2.0 * step;
                let fm = eval(&params);
                params.get_mut(name).unwrap().as_mut_slice()[idx] += step;
                let fd = (fp - fm) / (2.0 * step);
                assert!(
                    (fd - analytic).abs() < 1.0e-6 * (1.0 + fd.abs().max(analytic.abs())),
                    "{name}[{idx}]: analytic {analytic:.9e} vs FD {fd:.9e}"
                );
            }
        }
    }
}
