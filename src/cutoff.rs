// SPDX-License-Identifier: GPL-3.0-or-later
//! Cutoff utilities shared by short-range kernels.
//!
//! These are numerical setup controls.  They are deliberately kept out of the
//! GFN2 parameter parser because they are not method parameters in
//! `param_gfn2-xtb.txt`.

use crate::error::{Gfn2Error, Result};
use crate::lattice::ImageOffset;
use crate::math::Vec3;
use crate::pairlist::{
    all_center_short_range_neighbors, center_short_range_neighbors, directed_short_range_pairs,
};
use crate::system::PeriodicSystem;

#[derive(Clone, Copy, Debug)]
pub struct SmoothCutoff {
    pub cutoff: f64,
    pub width: f64,
}

impl SmoothCutoff {
    pub fn new(cutoff: f64, width: f64) -> Result<Self> {
        if cutoff <= 0.0 {
            return Err(Gfn2Error::InvalidInput(format!(
                "cutoff must be positive, got {cutoff}"
            )));
        }
        if width < 0.0 {
            return Err(Gfn2Error::InvalidInput(format!(
                "cutoff smoothing width must be non-negative, got {width}"
            )));
        }
        if width >= cutoff {
            return Err(Gfn2Error::InvalidInput(format!(
                "cutoff smoothing width {width} must be smaller than cutoff {cutoff}"
            )));
        }
        Ok(Self { cutoff, width })
    }

    /// Septic C3 switching function. It is one below cutoff-width and zero at
    /// the cutoff. A zero width recovers a hard cutoff.
    #[inline]
    pub fn value(self, r: f64) -> f64 {
        if r >= self.cutoff {
            return 0.0;
        }
        if self.width <= 0.0 || r <= self.cutoff - self.width {
            return 1.0;
        }
        let t = ((r - (self.cutoff - self.width)) / self.width).clamp(0.0, 1.0);
        let t2 = t * t;
        let t3 = t2 * t;
        let t4 = t2 * t2;
        let t5 = t4 * t;
        let t6 = t3 * t3;
        let t7 = t6 * t;
        1.0 - 35.0 * t4 + 84.0 * t5 - 70.0 * t6 + 20.0 * t7
    }

    /// Derivative dS/dr of [`Self::value`].
    #[inline]
    pub fn derivative(self, r: f64) -> f64 {
        if self.width <= 0.0 || r >= self.cutoff || r <= self.cutoff - self.width {
            return 0.0;
        }
        let t = ((r - (self.cutoff - self.width)) / self.width).clamp(0.0, 1.0);
        let t2 = t * t;
        let t3 = t2 * t;
        let t4 = t2 * t2;
        let t5 = t4 * t;
        let t6 = t3 * t3;
        (-140.0 * t3 + 420.0 * t4 - 420.0 * t5 + 140.0 * t6) / self.width
    }

    #[inline]
    pub fn value_derivative(self, r: f64) -> (f64, f64) {
        (self.value(r), self.derivative(r))
    }
}

#[derive(Clone, Copy, Debug)]
pub struct DirectedPair {
    pub i: usize,
    pub j: usize,
    pub offset: ImageOffset,
    pub translation: Vec3,
    pub dr: Vec3,
    pub r2: f64,
    pub r: f64,
}

/// Build a directed pair list over all image translations within `cutoff`.
/// Energies that previously used a directed loop should keep their 1/2 factor.
pub fn directed_pair_list(system: &PeriodicSystem, cutoff: f64) -> Result<Vec<DirectedPair>> {
    Ok(directed_short_range_pairs(system, cutoff)?
        .into_iter()
        .map(|p| DirectedPair {
            i: p.i,
            j: p.j,
            offset: p.offset,
            translation: p.translation,
            dr: p.dr,
            r2: p.r2,
            r: p.r,
        })
        .collect())
}

#[derive(Clone, Copy, Debug)]
pub struct CenterNeighbor {
    pub atom: usize,
    pub offset: ImageOffset,
    pub translation: Vec3,
    pub dr: Vec3,
    pub r2: f64,
    pub r: f64,
}

/// Directed neighbors of every home-cell center atom.  This is the cost-control
/// path used by three-body kernels; it avoids rebuilding the same image/cell-list
/// search separately for every center.
pub fn all_center_neighbors(
    system: &PeriodicSystem,
    cutoff: f64,
) -> Result<Vec<Vec<CenterNeighbor>>> {
    Ok(all_center_short_range_neighbors(system, cutoff)?
        .into_iter()
        .map(|list| {
            list.into_iter()
                .map(|p| CenterNeighbor {
                    atom: p.j,
                    offset: p.offset,
                    translation: p.translation,
                    dr: p.dr,
                    r2: p.r2,
                    r: p.r,
                })
                .collect()
        })
        .collect())
}

/// Neighbors of a home-cell center atom.  Used by three-body cutoffs to avoid
/// constructing O(N^3 * Nimage^2) candidates when the local coordination is small.
pub fn center_neighbors(
    system: &PeriodicSystem,
    center: usize,
    cutoff: f64,
) -> Result<Vec<CenterNeighbor>> {
    Ok(center_short_range_neighbors(system, center, cutoff)?
        .into_iter()
        .map(|p| CenterNeighbor {
            atom: p.j,
            offset: p.offset,
            translation: p.translation,
            dr: p.dr,
            r2: p.r2,
            r: p.r,
        })
        .collect())
}

/// Compatibility wrapper used by finite pair kernels. It has the same C3
/// septic form as [`SmoothCutoff`] but exposes helpers for applying the switch
/// to an energy and radial derivative.
#[derive(Clone, Copy, Debug)]
pub struct CutoffSwitch {
    pub inner: f64,
    pub outer: f64,
}

impl CutoffSwitch {
    pub fn new(outer: f64, width: f64) -> Self {
        let outer = outer.max(0.0);
        let width = width.max(0.0).min(outer);
        Self {
            inner: outer - width,
            outer,
        }
    }

    pub fn value_derivative(self, r: f64) -> (f64, f64) {
        if self.outer <= 0.0 {
            return (1.0, 0.0);
        }
        if r >= self.outer {
            return (0.0, 0.0);
        }
        if self.inner >= self.outer || r <= self.inner {
            return (1.0, 0.0);
        }
        let w = (self.outer - self.inner).max(1.0e-30);
        let x = ((r - self.inner) / w).clamp(0.0, 1.0);
        let x2 = x * x;
        let x3 = x2 * x;
        let x4 = x2 * x2;
        let x5 = x4 * x;
        let x6 = x3 * x3;
        let x7 = x6 * x;
        let s = 1.0 - 35.0 * x4 + 84.0 * x5 - 70.0 * x6 + 20.0 * x7;
        let ds = (-140.0 * x3 + 420.0 * x4 - 420.0 * x5 + 140.0 * x6) / w;
        (s, ds)
    }

    pub fn apply_energy(self, r: f64, energy: f64) -> f64 {
        self.value_derivative(r).0 * energy
    }

    pub fn apply_energy_derivative(self, r: f64, energy: f64, denergy_dr: f64) -> (f64, f64) {
        let (s, ds) = self.value_derivative(r);
        (s * energy, s * denergy_dr + ds * energy)
    }
}
