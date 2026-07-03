// SPDX-License-Identifier: GPL-3.0-or-later
//! Deterministic real-space pair-list utilities.
//!
//! The current implementation uses the existing triclinic-safe image enumeration
//! and stores the filtered pairs so expensive kernels can reuse distance, image
//! and displacement data.  The public type is intentionally independent of any
//! particular energy model, which keeps it usable for repulsion, CN, D4, local
//! SCC residuals and AES damping corrections.

use crate::error::{Gfn2Error, Result};
use crate::lattice::ImageOffset;
use crate::math::Vec3;
use crate::model::image_translations;
use crate::system::PeriodicSystem;

const DIST_EPS: f64 = 1.0e-12;

#[derive(Clone, Copy, Debug)]
pub struct NeighborPair {
    pub i: usize,
    pub j: usize,
    pub offset: ImageOffset,
    pub translation: Vec3,
    /// Displacement from atom i in the reference cell to atom j in `offset`.
    pub dr: Vec3,
    pub r: f64,
    pub r2: f64,
}

impl NeighborPair {
    #[inline]
    pub fn is_self_origin(self) -> bool {
        self.offset.is_origin() && self.i == self.j
    }
}

#[derive(Clone, Debug)]
pub struct NeighborList {
    pub cutoff: f64,
    pub skin: f64,
    pub pairs: Vec<NeighborPair>,
}

impl NeighborList {
    pub fn directed(system: &PeriodicSystem, cutoff: f64) -> Result<Self> {
        Self::directed_with_skin(system, cutoff, 0.0)
    }

    pub fn directed_with_skin(system: &PeriodicSystem, cutoff: f64, skin: f64) -> Result<Self> {
        if cutoff <= 0.0 {
            return Err(Gfn2Error::InvalidInput(
                "neighbor cutoff must be positive".to_string(),
            ));
        }
        if skin < 0.0 {
            return Err(Gfn2Error::InvalidInput(
                "neighbor skin must be non-negative".to_string(),
            ));
        }
        let list_cutoff = cutoff + skin;
        let cutoff2 = list_cutoff * list_cutoff;
        let mut pairs = Vec::new();
        for (offset, translation) in image_translations(system, list_cutoff) {
            for (i, atom_i) in system.atoms.iter().enumerate() {
                for (j, atom_j) in system.atoms.iter().enumerate() {
                    if offset.is_origin() && i == j {
                        continue;
                    }
                    let dr = atom_j.position + translation - atom_i.position;
                    let r2 = dr.norm2();
                    if r2 <= DIST_EPS * DIST_EPS || r2 > cutoff2 {
                        continue;
                    }
                    pairs.push(NeighborPair {
                        i,
                        j,
                        offset,
                        translation,
                        dr,
                        r: r2.sqrt(),
                        r2,
                    });
                }
            }
        }
        pairs.sort_by(|a, b| {
            a.r2.partial_cmp(&b.r2)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.i.cmp(&b.i))
                .then_with(|| a.j.cmp(&b.j))
                .then_with(|| a.offset.n.cmp(&b.offset.n))
        });
        Ok(Self {
            cutoff,
            skin,
            pairs,
        })
    }

    pub fn unique_origin_or_forward(system: &PeriodicSystem, cutoff: f64) -> Result<Self> {
        let directed = Self::directed(system, cutoff)?;
        let pairs = directed
            .pairs
            .into_iter()
            .filter(|p| {
                if p.offset.is_origin() {
                    p.i < p.j
                } else {
                    p.offset.n > [0, 0, 0]
                }
            })
            .collect();
        Ok(Self {
            cutoff,
            skin: 0.0,
            pairs,
        })
    }
}

pub fn directed_pairs(system: &PeriodicSystem, cutoff: f64) -> Result<Vec<NeighborPair>> {
    Ok(NeighborList::directed(system, cutoff)?.pairs)
}
