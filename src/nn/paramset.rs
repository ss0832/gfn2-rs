// SPDX-License-Identifier: GPL-3.0-or-later
//! **EXPERIMENTAL** named, ordered parameter storage for the NN-xTB encoder
//! and heads.
//!
//! A [`ParamSet`] is an ordered list of named dense tensors. The order is the
//! canonical serialization/optimizer order (deterministic across runs); the
//! names key the model file and let the trainer address subsets (e.g. freeze
//! the encoder, scale head learning rates).

use crate::error::{Gfn2Error, Result};
use crate::linalg::Matrix;
use crate::nn::rng::Pcg32;
use crate::nn::tape::{NodeId, Tape};
use std::collections::HashMap;

#[derive(Clone, Debug, Default)]
pub struct ParamSet {
    entries: Vec<(String, Matrix)>,
    index: HashMap<String, usize>,
}

impl ParamSet {
    pub fn new() -> Self {
        Self::default()
    }

    /// Register a tensor; names must be unique.
    pub fn add(&mut self, name: impl Into<String>, tensor: Matrix) -> Result<usize> {
        let name = name.into();
        if self.index.contains_key(&name) {
            return Err(Gfn2Error::InvalidInput(format!(
                "duplicate parameter name {name:?}"
            )));
        }
        let pos = self.entries.len();
        self.index.insert(name.clone(), pos);
        self.entries.push((name, tensor));
        Ok(pos)
    }

    /// Convenience: add a `(rows x cols)` tensor initialized from `rng` as
    /// `N(0, 1) * scale`.
    pub fn add_normal(
        &mut self,
        name: impl Into<String>,
        rows: usize,
        cols: usize,
        scale: f64,
        rng: &mut Pcg32,
    ) -> Result<usize> {
        let data = (0..rows * cols).map(|_| rng.normal() * scale).collect();
        self.add(name, Matrix::from_vec(rows, cols, data)?)
    }

    /// Convenience: add an all-zero tensor (used for the zero-initialized
    /// final head layers that guarantee `Delta-p == 0` at start).
    pub fn add_zeros(&mut self, name: impl Into<String>, rows: usize, cols: usize) -> Result<usize> {
        self.add(name, Matrix::zeros(rows, cols))
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Total number of scalar parameters.
    pub fn n_scalars(&self) -> usize {
        self.entries
            .iter()
            .map(|(_, m)| m.rows() * m.cols())
            .sum()
    }

    pub fn position(&self, name: &str) -> Option<usize> {
        self.index.get(name).copied()
    }

    pub fn get(&self, name: &str) -> Result<&Matrix> {
        self.index
            .get(name)
            .map(|&i| &self.entries[i].1)
            .ok_or_else(|| Gfn2Error::InvalidInput(format!("unknown parameter {name:?}")))
    }

    pub fn get_mut(&mut self, name: &str) -> Result<&mut Matrix> {
        let idx = *self
            .index
            .get(name)
            .ok_or_else(|| Gfn2Error::InvalidInput(format!("unknown parameter {name:?}")))?;
        Ok(&mut self.entries[idx].1)
    }

    pub fn iter(&self) -> impl Iterator<Item = (&str, &Matrix)> {
        self.entries.iter().map(|(n, m)| (n.as_str(), m))
    }

    pub fn iter_mut(&mut self) -> impl Iterator<Item = (&str, &mut Matrix)> {
        self.entries.iter_mut().map(|(n, m)| (n.as_str(), m))
    }

    /// Register every tensor as a tape leaf, in order. The returned ids are
    /// parallel to the entry order; combined with [`ParamSet::position`] this
    /// maps parameter names to tape nodes for gradient extraction.
    pub fn leaves(&self, tape: &mut Tape) -> Vec<NodeId> {
        self.entries
            .iter()
            .map(|(_, m)| tape.leaf(m.clone()))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ordering_names_and_scalars() {
        let mut rng = Pcg32::new(1, 1);
        let mut p = ParamSet::new();
        p.add_normal("w1", 3, 4, 0.1, &mut rng).unwrap();
        p.add_zeros("w2", 2, 2).unwrap();
        assert_eq!(p.len(), 2);
        assert_eq!(p.n_scalars(), 16);
        assert_eq!(p.position("w2"), Some(1));
        assert!(p.get("w2").unwrap().as_slice().iter().all(|&v| v == 0.0));
        assert!(p.add_zeros("w1", 1, 1).is_err());
        let names: Vec<_> = p.iter().map(|(n, _)| n.to_string()).collect();
        assert_eq!(names, vec!["w1", "w2"]);
    }

    #[test]
    fn deterministic_initialization() {
        let mut a = ParamSet::new();
        let mut b = ParamSet::new();
        let mut ra = Pcg32::new(9, 3);
        let mut rb = Pcg32::new(9, 3);
        a.add_normal("w", 4, 4, 0.5, &mut ra).unwrap();
        b.add_normal("w", 4, 4, 0.5, &mut rb).unwrap();
        assert_eq!(
            a.get("w").unwrap().as_slice(),
            b.get("w").unwrap().as_slice()
        );
    }
}
