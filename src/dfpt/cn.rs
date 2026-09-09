// SPDX-License-Identifier: GPL-3.0-or-later
//! Site-resolved coordination-number geometry for the wavevector-resolved
//! force constants.
//!
//! The `q = 0` Hessian differentiates the CN through `Jet2`s in the
//! LATTICE-PERIODIC coordinates (every image of an atom moves together). A
//! phased displacement moves the image in cell `L` by `e^{iq.L}`, so the CN
//! chain needs the derivative of `CN_a` with respect to each neighbour SITE
//! `(c, L)` separately, plus the site cell to carry the phase. This module
//! keeps exactly that: per centre atom, its directed neighbour list with the
//! counting function's radial first and second derivatives.

use crate::coordination::{cn_radii_for_system, dexp_count_value_derivatives2};
use crate::error::{Gfn2Error, Result};
use crate::kpoints::KPoint;
use crate::lattice::ImageOffset;
use crate::math::Vec3;
use crate::pairlist::for_each_directed_short_range_pair;
use crate::params::Gfn2Parameters;
use crate::system::PeriodicSystem;

use super::complex::C64;
use super::kernel::q_phase;

const DIST_EPS: f64 = 1.0e-12;

/// One neighbour site `(atom, cell)` of a centre atom in the home cell.
#[derive(Clone, Copy, Debug)]
pub(crate) struct CnNeighbor {
    pub atom: usize,
    pub offset: ImageOffset,
    /// Unit vector from the centre to the neighbour site.
    pub unit: Vec3,
    pub r: f64,
    /// `dn/dr` and `d2n/dr2` of the counting function at `r`.
    pub n1: f64,
    pub n2: f64,
}

impl CnNeighbor {
    /// `d CN_centre / d r_site` — the gradient with respect to the NEIGHBOUR
    /// site's position.
    #[inline]
    pub(crate) fn gradient(&self) -> Vec3 {
        self.unit * self.n1
    }
    /// The `3x3` pair Hessian `n'' e e^T + (n'/r)(I - e e^T)`.
    pub(crate) fn pair_hessian(&self) -> [[f64; 3]; 3] {
        let e = self.unit.to_array();
        let mut h = [[0.0_f64; 3]; 3];
        for a in 0..3 {
            for b in 0..3 {
                let delta = if a == b { 1.0 } else { 0.0 };
                h[a][b] = self.n2 * e[a] * e[b] + (self.n1 / self.r) * (delta - e[a] * e[b]);
            }
        }
        h
    }
}

#[derive(Clone, Debug)]
pub(crate) struct CnGeometry {
    pub nat: usize,
    /// Directed neighbour list per centre atom (self-images included).
    pub neighbors: Vec<Vec<CnNeighbor>>,
    pub cn: Vec<f64>,
}

impl CnGeometry {
    /// Hard-cutoff GFN2 `dexp` coordination numbers with site-resolved
    /// derivatives. The cutoff policy mirrors the `q = 0` Hessian's CN chain
    /// (`hessian_pulay::cn_h0_hessian_with_density`), which is the oracle the
    /// phased chain reduces to.
    pub(crate) fn build(system: &PeriodicSystem, params: &Gfn2Parameters, cutoff: f64) -> Result<Self> {
        if !(cutoff > 0.0 && cutoff.is_finite()) {
            return Err(Gfn2Error::InvalidInput(
                "the phased CN chain needs a positive finite coordination cutoff".to_string(),
            ));
        }
        let nat = system.atoms.len();
        let radii = cn_radii_for_system(params, system)?;
        let mut neighbors = vec![Vec::new(); nat];
        let mut cn = vec![0.0_f64; nat];
        for_each_directed_short_range_pair(system, cutoff, |pair| {
            let rc = radii[pair.i] + radii[pair.j];
            if rc <= DIST_EPS || pair.r <= DIST_EPS {
                return Ok(());
            }
            let (value, n1, n2) = dexp_count_value_derivatives2(pair.r, rc);
            cn[pair.i] += value;
            neighbors[pair.i].push(CnNeighbor {
                atom: pair.j,
                offset: pair.offset,
                unit: pair.dr / pair.r,
                r: pair.r,
                n1,
                n2,
            });
            Ok(())
        })?;
        Ok(Self { nat, neighbors, cn })
    }

    /// `d CN_a / d r_a0`: minus the sum of the neighbour gradients.
    pub(crate) fn self_gradient(&self, a: usize) -> Vec3 {
        let mut g = Vec3::zero();
        for nb in &self.neighbors[a] {
            g -= nb.gradient();
        }
        g
    }

    /// `d CN_a / d u_c^(q)`: the response of `CN_a` (centre in the home cell)
    /// to displacing every image of atom `c` by `e^{iq.L}`. Table indexed
    /// `a * nat + c`.
    pub(crate) fn phased_gradient_table(&self, q: KPoint) -> Vec<[C64; 3]> {
        let nat = self.nat;
        let mut out = vec![[C64::zero(); 3]; nat * nat];
        for a in 0..nat {
            let g_self = self.self_gradient(a).to_array();
            for axis in 0..3 {
                out[a * nat + a][axis] = out[a * nat + a][axis].add(C64::real(g_self[axis]));
            }
            for nb in &self.neighbors[a] {
                let phase = C64::from_angle(q_phase(q, nb.offset));
                let g = nb.gradient().to_array();
                for axis in 0..3 {
                    out[a * nat + nb.atom][axis] =
                        out[a * nat + nb.atom][axis].add(phase.scale(g[axis]));
                }
            }
        }
        out
    }
}
