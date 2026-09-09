// SPDX-License-Identifier: GPL-3.0-or-later
//! **EXPERIMENTAL** optimizers for NN-xTB training: decoupled-weight-decay
//! Adam (AdamW) and the Muon momentum + Newton-Schulz orthogonalization
//! optimizer for 2-D weight matrices (hybrid: non-matrix tensors fall back to
//! AdamW, the standard Muon configuration).
//!
//! Everything is hand-written on `linalg::Matrix` (no new crates) and fully
//! deterministic: state updates are per-tensor in `ParamSet` order.

use crate::error::{Gfn2Error, Result};
use crate::linalg::Matrix;
use crate::nn::paramset::ParamSet;

#[derive(Clone, Copy, Debug)]
pub struct AdamWConfig {
    pub lr: f64,
    pub beta1: f64,
    pub beta2: f64,
    pub eps: f64,
    pub weight_decay: f64,
}

impl Default for AdamWConfig {
    fn default() -> Self {
        Self {
            lr: 1.0e-3,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1.0e-8,
            weight_decay: 1.0e-2,
        }
    }
}

/// AdamW with bias-corrected moments and decoupled weight decay.
pub struct AdamW {
    pub config: AdamWConfig,
    step: u64,
    m: Vec<Vec<f64>>,
    v: Vec<Vec<f64>>,
}

impl AdamW {
    pub fn new(config: AdamWConfig, params: &ParamSet) -> Self {
        let shapes: Vec<usize> = params
            .iter()
            .map(|(_, t)| t.rows() * t.cols())
            .collect();
        Self {
            config,
            step: 0,
            m: shapes.iter().map(|&n| vec![0.0; n]).collect(),
            v: shapes.iter().map(|&n| vec![0.0; n]).collect(),
        }
    }

    /// One update over every tensor. `grads[i]` must be `None` (skipped) or
    /// shaped like parameter `i`; `lr_scale[i]` optionally rescales the
    /// learning rate per tensor (encoder fine-tuning), default 1.
    pub fn step(
        &mut self,
        params: &mut ParamSet,
        grads: &[Option<Matrix>],
        lr_scale: Option<&[f64]>,
    ) -> Result<()> {
        if grads.len() != self.m.len() {
            return Err(Gfn2Error::InvalidInput(
                "AdamW: gradient list length mismatch".to_string(),
            ));
        }
        self.step += 1;
        let t = self.step as f64;
        let c = self.config;
        let bias1 = 1.0 - c.beta1.powf(t);
        let bias2 = 1.0 - c.beta2.powf(t);
        for (idx, (_, tensor)) in params.iter_mut().enumerate() {
            let Some(grad) = grads[idx].as_ref() else {
                continue;
            };
            if grad.rows() != tensor.rows() || grad.cols() != tensor.cols() {
                return Err(Gfn2Error::InvalidInput(format!(
                    "AdamW: gradient {idx} shape mismatch"
                )));
            }
            let scale = lr_scale.map(|s| s[idx]).unwrap_or(1.0);
            let lr = c.lr * scale;
            let m = &mut self.m[idx];
            let v = &mut self.v[idx];
            let w = tensor.as_mut_slice();
            for (i, &g) in grad.as_slice().iter().enumerate() {
                m[i] = c.beta1 * m[i] + (1.0 - c.beta1) * g;
                v[i] = c.beta2 * v[i] + (1.0 - c.beta2) * g * g;
                let mhat = m[i] / bias1;
                let vhat = v[i] / bias2;
                w[i] -= lr * (mhat / (vhat.sqrt() + c.eps) + c.weight_decay * w[i]);
            }
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug)]
pub struct MuonConfig {
    pub lr: f64,
    pub momentum: f64,
    pub weight_decay: f64,
    pub ns_iterations: usize,
    /// AdamW settings for the non-matrix parameters of the hybrid.
    pub fallback: AdamWConfig,
}

impl Default for MuonConfig {
    fn default() -> Self {
        Self {
            lr: 2.0e-2,
            momentum: 0.95,
            weight_decay: 1.0e-2,
            ns_iterations: 5,
            fallback: AdamWConfig::default(),
        }
    }
}

/// Quintic Newton-Schulz orthogonalization (Muon coefficients
/// `(3.4445, -4.7750, 2.0315)`): iterates `X <- a X + b (X X^T) X +
/// c (X X^T)^2 X` on the Frobenius-normalized input. Tall matrices are
/// transposed first so the `X X^T` Gram side is the smaller dimension.
pub fn newton_schulz_orthogonalize(g: &Matrix, iterations: usize) -> Result<Matrix> {
    const A: f64 = 3.4445;
    const B: f64 = -4.7750;
    const C: f64 = 2.0315;
    let transpose = g.rows() > g.cols();
    let mut x = if transpose { g.transpose() } else { g.clone() };
    let norm = x
        .as_slice()
        .iter()
        .map(|v| v * v)
        .sum::<f64>()
        .sqrt()
        .max(1.0e-30);
    for v in x.as_mut_slice() {
        *v /= norm;
    }
    for _ in 0..iterations {
        let gram = x.matmul(&x.transpose())?; // (r, r), r = min side
        let gram2 = gram.matmul(&gram)?;
        let bx = gram.matmul(&x)?;
        let cx = gram2.matmul(&x)?;
        let xs = x.as_slice();
        let mut next = Matrix::zeros(x.rows(), x.cols());
        {
            let n = next.as_mut_slice();
            let bs = bx.as_slice();
            let cs = cx.as_slice();
            for i in 0..n.len() {
                n[i] = A * xs[i] + B * bs[i] + C * cs[i];
            }
        }
        x = next;
    }
    Ok(if transpose { x.transpose() } else { x })
}

/// Hybrid Muon: matrices selected by `use_muon` get momentum SGD with
/// Newton-Schulz orthogonalized updates (scaled by `sqrt(max(1, rows/cols))`
/// per the reference implementation); everything else is AdamW.
pub struct Muon {
    pub config: MuonConfig,
    momentum: Vec<Vec<f64>>,
    use_muon: Vec<bool>,
    fallback: AdamW,
}

impl Muon {
    /// `selector` decides per parameter (by name and shape) whether Muon
    /// applies; the conventional choice is 2-D weight matrices excluding
    /// embeddings/gains/biases.
    pub fn new(
        config: MuonConfig,
        params: &ParamSet,
        selector: impl Fn(&str, usize, usize) -> bool,
    ) -> Self {
        let mut momentum = Vec::new();
        let mut use_muon = Vec::new();
        for (name, t) in params.iter() {
            let selected = t.rows() > 1 && t.cols() > 1 && selector(name, t.rows(), t.cols());
            use_muon.push(selected);
            momentum.push(if selected {
                vec![0.0; t.rows() * t.cols()]
            } else {
                Vec::new()
            });
        }
        Self {
            config,
            momentum,
            use_muon,
            fallback: AdamW::new(config.fallback, params),
        }
    }

    /// The default Muon selection: dense mixing/MLP matrices, not embeddings,
    /// per-element gains, biases or 1-row gain vectors.
    pub fn default_selector(name: &str, _rows: usize, _cols: usize) -> bool {
        !(name.contains("embed")
            || name.contains("gain")
            || name.contains(".b1")
            || name.contains(".b2")
            || name.contains(".b3"))
    }

    pub fn is_muon_managed(&self, idx: usize) -> Option<bool> {
        self.use_muon.get(idx).copied()
    }

    /// Update the AdamW fallback learning rate (the trainer's plateau
    /// scheduler drives both rates together).
    pub fn set_fallback_lr(&mut self, lr: f64) {
        self.fallback.config.lr = lr;
    }

    pub fn step(
        &mut self,
        params: &mut ParamSet,
        grads: &[Option<Matrix>],
        lr_scale: Option<&[f64]>,
    ) -> Result<()> {
        if grads.len() != self.use_muon.len() {
            return Err(Gfn2Error::InvalidInput(
                "Muon: gradient list length mismatch".to_string(),
            ));
        }
        // Muon-managed tensors first.
        let mut muon_updates: Vec<Option<Matrix>> = vec![None; grads.len()];
        for (idx, (_, tensor)) in params.iter().enumerate() {
            if !self.use_muon[idx] {
                continue;
            }
            let Some(grad) = grads[idx].as_ref() else {
                continue;
            };
            let buf = &mut self.momentum[idx];
            for (b, &g) in buf.iter_mut().zip(grad.as_slice()) {
                *b = self.config.momentum * *b + g;
            }
            let m = Matrix::from_vec(tensor.rows(), tensor.cols(), buf.clone())?;
            let ortho = newton_schulz_orthogonalize(&m, self.config.ns_iterations)?;
            muon_updates[idx] = Some(ortho);
        }
        for (idx, (_, tensor)) in params.iter_mut().enumerate() {
            let Some(update) = muon_updates[idx].take() else {
                continue;
            };
            let scale = lr_scale.map(|s| s[idx]).unwrap_or(1.0);
            let rows = tensor.rows() as f64;
            let cols = tensor.cols() as f64;
            let shape_scale = (rows / cols).max(1.0).sqrt();
            let lr = self.config.lr * scale;
            let w = tensor.as_mut_slice();
            for (i, &u) in update.as_slice().iter().enumerate() {
                w[i] -= lr * (shape_scale * u + self.config.weight_decay * w[i]);
            }
        }
        // Everything else via AdamW (masked gradients).
        let masked: Vec<Option<Matrix>> = grads
            .iter()
            .enumerate()
            .map(|(idx, g)| {
                if self.use_muon[idx] {
                    None
                } else {
                    g.clone()
                }
            })
            .collect();
        self.fallback.step(params, &masked, lr_scale)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nn::rng::Pcg32;

    fn random_matrix(rng: &mut Pcg32, rows: usize, cols: usize) -> Matrix {
        Matrix::from_vec(rows, cols, (0..rows * cols).map(|_| rng.normal()).collect()).unwrap()
    }

    #[test]
    fn adamw_first_step_matches_hand_computation() {
        let mut params = ParamSet::new();
        params
            .add("w", Matrix::from_vec(1, 2, vec![1.0, -2.0]).unwrap())
            .unwrap();
        let cfg = AdamWConfig {
            lr: 0.1,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1.0e-8,
            weight_decay: 0.01,
        };
        let mut opt = AdamW::new(cfg, &params);
        let g = Matrix::from_vec(1, 2, vec![0.5, -0.25]).unwrap();
        opt.step(&mut params, &[Some(g)], None).unwrap();
        // step 1: mhat = g, vhat = g^2  ->  update = lr*(g/(|g|+eps) + wd*w)
        let w = params.get("w").unwrap();
        let expect0 = 1.0 - 0.1 * (0.5 / (0.5 + 1.0e-8) + 0.01 * 1.0);
        let expect1 = -2.0 - 0.1 * (-0.25 / (0.25 + 1.0e-8) + 0.01 * -2.0);
        assert!((w[(0, 0)] - expect0).abs() < 1.0e-12);
        assert!((w[(0, 1)] - expect1).abs() < 1.0e-12);
    }

    #[test]
    fn newton_schulz_produces_near_orthogonal_factor() {
        let mut rng = Pcg32::new(77, 1);
        for &(r, c) in &[(6usize, 6usize), (4, 9), (9, 4)] {
            let g = random_matrix(&mut rng, r, c);
            let o = newton_schulz_orthogonalize(&g, 5).unwrap();
            assert_eq!((o.rows(), o.cols()), (r, c));
            // On the smaller side, O O^T ~ I.
            let gram = if r <= c {
                o.matmul(&o.transpose()).unwrap()
            } else {
                o.transpose().matmul(&o).unwrap()
            };
            let n = gram.rows();
            let mut max_dev = 0.0_f64;
            for i in 0..n {
                for j in 0..n {
                    let expect = if i == j { 1.0 } else { 0.0 };
                    max_dev = max_dev.max((gram[(i, j)] - expect).abs());
                }
            }
            // NOTE: Muon's quintic coefficients are deliberately NON-convergent
            // — they are tuned for maximum slope at zero, mapping every
            // singular value into a band around 1 after ~5 iterations rather
            // than converging to exact orthogonality (more iterations
            // oscillate inside the band instead of tightening). The reference
            // implementation accepts sigma in roughly [0.7, 1.3], i.e. gram
            // deviations of a few tenths; assert that band.
            assert!(
                max_dev < 0.7,
                "({r}x{c}) Newton-Schulz gram deviates by {max_dev}"
            );
            // The whole point versus the RAW momentum: the conditioning must
            // improve dramatically. Compare against the normalized input's
            // gram deviation (its smallest singular values are near zero, so
            // its gram is far from the identity).
            let norm = g.as_slice().iter().map(|v| v * v).sum::<f64>().sqrt();
            let mut gn = g.clone();
            for v in gn.as_mut_slice() {
                *v /= norm;
            }
            let gram_in = if r <= c {
                gn.matmul(&gn.transpose()).unwrap()
            } else {
                gn.transpose().matmul(&gn).unwrap()
            };
            let mut dev_in = 0.0_f64;
            for i in 0..n {
                for j in 0..n {
                    let expect = if i == j { 1.0 } else { 0.0 };
                    dev_in = dev_in.max((gram_in[(i, j)] - expect).abs());
                }
            }
            assert!(
                max_dev < 0.8 * dev_in,
                "({r}x{c}) orthogonalization did not improve conditioning: {max_dev} vs input {dev_in}"
            );
        }
    }

    #[test]
    fn optimizers_reduce_a_quadratic_loss() {
        // loss = 0.5 || W - T ||^2 with gradient W - T.
        let mut rng = Pcg32::new(88, 2);
        let target = random_matrix(&mut rng, 4, 4);
        let run = |use_muon: bool| -> f64 {
            let mut params = ParamSet::new();
            params.add("w", Matrix::zeros(4, 4)).unwrap();
            params.add("head.x.b1", Matrix::zeros(1, 4)).unwrap();
            let mut adam = AdamW::new(
                AdamWConfig {
                    lr: 0.05,
                    ..AdamWConfig::default()
                },
                &params,
            );
            let mut muon = Muon::new(
                MuonConfig {
                    lr: 0.05,
                    weight_decay: 0.0,
                    fallback: AdamWConfig {
                        lr: 0.05,
                        weight_decay: 0.0,
                        ..AdamWConfig::default()
                    },
                    ..MuonConfig::default()
                },
                &params,
                Muon::default_selector,
            );
            for _ in 0..200 {
                let w = params.get("w").unwrap();
                let mut g = w.clone();
                for (gv, tv) in g.as_mut_slice().iter_mut().zip(target.as_slice()) {
                    *gv -= tv;
                }
                let grads = vec![Some(g), None];
                if use_muon {
                    muon.step(&mut params, &grads, None).unwrap();
                } else {
                    adam.step(&mut params, &grads, None).unwrap();
                }
            }
            let w = params.get("w").unwrap();
            w.as_slice()
                .iter()
                .zip(target.as_slice())
                .map(|(a, b)| (a - b) * (a - b))
                .sum::<f64>()
                .sqrt()
        };
        let initial = target
            .as_slice()
            .iter()
            .map(|v| v * v)
            .sum::<f64>()
            .sqrt();
        let adam_final = run(false);
        let muon_final = run(true);
        assert!(adam_final < 0.05 * initial, "AdamW stalled: {adam_final}");
        assert!(muon_final < 0.20 * initial, "Muon stalled: {muon_final}");
    }

    #[test]
    fn steps_are_deterministic() {
        let mut rng = Pcg32::new(99, 1);
        let g = random_matrix(&mut rng, 3, 3);
        let run = || {
            let mut params = ParamSet::new();
            params.add("w", Matrix::zeros(3, 3)).unwrap();
            let mut opt = Muon::new(MuonConfig::default(), &params, Muon::default_selector);
            for _ in 0..5 {
                opt.step(&mut params, &[Some(g.clone())], None).unwrap();
            }
            params.get("w").unwrap().as_slice().to_vec()
        };
        let a = run();
        let b = run();
        assert_eq!(a, b);
    }
}
