// SPDX-License-Identifier: GPL-3.0-or-later
//! Ground-state bands at every mesh point `k` and at its partner `k + q`.
//!
//! A `q`-point response couples `k` to `k + q` and nothing else, so every
//! response object lives on a PAIR of points. `k + q` is generally not on the
//! SCF mesh; its bands are the converged Fock diagonalised there, built by the
//! same routine that rebuilds the mesh bands
//! ([`crate::electronic::closed_shell_scf_points_at`]), so a commensurate `q`
//! lands on a mesh point's own bands exactly.
//!
//! # Occupations, and metals
//!
//! There are two fillings, chosen by the reference:
//!
//! * **Integer (insulator).** The `T = 0` closed-shell filling of the
//!   `nocc = N/2` lowest bands at every point. Here the module REFUSES a
//!   reference whose frontier gap across the union of the two point sets is
//!   not clearly open: at `T = 0` linear response is not the right object at a
//!   degeneracy (the denominator `e_r(k) - e_p(k+q)` collapses with nothing to
//!   cancel it), and a metallic or Jahn-Teller frontier walks into that
//!   without announcing itself.
//! * **Fermi-Dirac (metal, or any smeared reference), since v0.6.1.** Both
//!   point sets are filled at the SCF's OWN chemical potential
//!   ([`crate::occupations::occupations_at_fixed_fermi_level`]) rather than by
//!   band index — `k + q` is off the mesh, and re-bisecting `mu` there would
//!   put the two halves of every pair in different equilibria. No gap is
//!   required: a vanishing `e_r - e_p` is then accompanied by a vanishing
//!   `f_r - f_p`, and the response takes the smooth `df/deps` limit instead of
//!   dividing by zero (see [`super::response`]).
//!
//! The frontier gap is reported either way, so a caller can still see that its
//! reference is gapless.

use crate::basis::BasisSet;
use crate::electronic::{
    closed_shell_scf_points_at, scf_kpoint_list, ElectronicOptions, ElectronicResult,
    KPointGradientBands, KScfPoint,
};
use crate::error::{Gfn2Error, Result};
use crate::kpoints::KPoint;
use crate::model::Gfn2PbcModel;
use crate::system::PeriodicSystem;

use super::complex::{C64, CMat};

/// Occupations closer than this to neither `0` nor `2` are fractional.
const INTEGER_OCCUPATION_TOL: f64 = 1.0e-8;
/// The smallest frontier gap (Hartree) the response accepts.
pub(crate) const MIN_FRONTIER_GAP: f64 = 1.0e-6;

/// One point's bands in the standard convention: `coeff` is `nao x nband`
/// with band `p` in column `p`, and `density = C f C^H`.
#[derive(Clone, Debug)]
pub(crate) struct KPointBands {
    pub kpoint: KPoint,
    pub coeff: CMat,
    pub energies: Vec<f64>,
    pub occupations: Vec<f64>,
    /// `S(k)`.
    pub overlap: CMat,
    /// `P(k) = C f C^H`.
    pub density: CMat,
}

impl KPointBands {
    fn from_point(point: &KScfPoint) -> Result<Self> {
        let nao = point.matrices.overlap.re.rows();
        let nband = point.bands.len();
        let mut coeff = CMat::zeros(nao, nband);
        let mut scaled = CMat::zeros(nao, nband);
        let mut energies = Vec::with_capacity(nband);
        let mut occupations = Vec::with_capacity(nband);
        for (p, band) in point.bands.iter().enumerate() {
            if band.coeff_re.len() != nao || band.coeff_im.len() != nao {
                return Err(Gfn2Error::InvalidInput(
                    "k-point band coefficient length mismatch".to_string(),
                ));
            }
            for mu in 0..nao {
                coeff.set(mu, p, C64::new(band.coeff_re[mu], band.coeff_im[mu]));
                scaled.set(
                    mu,
                    p,
                    C64::new(band.coeff_re[mu], band.coeff_im[mu]).scale(band.occupation),
                );
            }
            energies.push(band.energy);
            occupations.push(band.occupation);
        }
        let density = scaled.mul_adjoint(&coeff)?;
        Ok(Self {
            kpoint: point.kpoint,
            coeff,
            energies,
            occupations,
            overlap: CMat {
                re: point.matrices.overlap.re.clone(),
                im: point.matrices.overlap.im.clone(),
            },
            density,
        })
    }
}

/// A mesh point and its `k + q` partner.
#[derive(Clone, Debug)]
pub(crate) struct KPair {
    pub k: KPointBands,
    pub kq: KPointBands,
    pub weight: f64,
    /// Electronic temperature in Hartree, or `0.0` for an integer-occupation
    /// (`T = 0`) reference. The response reads it to pick between the exact
    /// `T = 0` band-pair algebra and the Mermin difference quotients with
    /// their `df/deps` limits.
    pub kt: f64,
}

/// The whole response k-set.
#[derive(Clone, Debug)]
pub(crate) struct ResponseBands {
    pub pairs: Vec<KPair>,
    /// `min e_virtual - max e_occupied` over the union of both point sets.
    pub gap: f64,
    /// The mesh points with their occupations, in the crate's `KScfPoint`
    /// form, for the real-space pair contractions of the fixed-density block.
    pub mesh: KPointGradientBands,
}

/// The SCF mesh, unfolded. Time-reversal folding pairs `k` with `-k`; a
/// `q`-point response pairs `k` with `k + q`, a different pairing, so a folded
/// mesh is refused rather than silently averaged.
pub(crate) fn response_mesh(options: &ElectronicOptions) -> Result<Vec<KPoint>> {
    if options.kpoint_time_reversal {
        return Err(Gfn2Error::InvalidInput(
            "DFPT cannot use a time-reversal-folded mesh: folding merges k with -k, which is \
             exact for the ground state, but a q-point response relates k to k + q, so the two \
             halves of a folded pair are inequivalent. Set `kpoint_time_reversal = false`."
                .to_string(),
        ));
    }
    let mesh = options.kpoint_grid.unwrap_or([1, 1, 1]);
    scf_kpoint_list(mesh, options)
}

fn assign_integer_occupations(points: &mut [KScfPoint], nocc: usize) {
    for point in points {
        for (p, band) in point.bands.iter_mut().enumerate() {
            band.occupation = if p < nocc { 2.0 } else { 0.0 };
            band.alpha_occupation = 0.5 * band.occupation;
            band.beta_occupation = 0.5 * band.occupation;
        }
    }
}

/// Fill every band of every point from the Fermi-Dirac distribution at the
/// SCF's own `fermi_level`, on the spatial (`0..=2`) scale.
fn assign_fermi_occupations(
    points: &mut [KScfPoint],
    fermi_level: f64,
    electronic_temperature_kelvin: f64,
) {
    for point in points {
        let energies: Vec<f64> = point.bands.iter().map(|b| b.energy).collect();
        let occupations = crate::occupations::occupations_at_fixed_fermi_level(
            &energies,
            fermi_level,
            electronic_temperature_kelvin,
        );
        for (band, occ) in point.bands.iter_mut().zip(occupations) {
            band.occupation = occ;
            band.alpha_occupation = 0.5 * occ;
            band.beta_occupation = 0.5 * occ;
        }
    }
}

/// Smallest spectral spacing straddling `mu` over both point sets: the band
/// gap for a smeared insulator, and ~0 for a metal. Reported, never gated.
fn gap_across_fermi_level(points: &[KScfPoint], fermi_level: f64) -> f64 {
    let mut highest_below = f64::NEG_INFINITY;
    let mut lowest_above = f64::INFINITY;
    for point in points {
        for band in &point.bands {
            if band.energy <= fermi_level {
                highest_below = highest_below.max(band.energy);
            } else {
                lowest_above = lowest_above.min(band.energy);
            }
        }
    }
    if highest_below.is_finite() && lowest_above.is_finite() {
        lowest_above - highest_below
    } else {
        f64::INFINITY
    }
}

/// Build the bands at every `k` and `k + q`.
pub(crate) fn build_response_bands(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    electronic: &ElectronicResult,
    options: &ElectronicOptions,
    q: KPoint,
) -> Result<ResponseBands> {
    if electronic.unpaired_electrons != 0 || electronic.spin_polarization_energy != 0.0 {
        return Err(Gfn2Error::InvalidInput(
            "DFPT at non-zero q is implemented for closed-shell references only".to_string(),
        ));
    }
    // A Fermi-smeared (metallic, or simply hot) reference takes the Mermin
    // filling; anything with integer occupations keeps the T = 0 index
    // partition, bit for bit as before, so no gapped result moves.
    let smeared = electronic
        .occupations
        .iter()
        .any(|&o| o > INTEGER_OCCUPATION_TOL && (o - 2.0).abs() > INTEGER_OCCUPATION_TOL);
    if smeared && !(options.electronic_temperature > 0.0) {
        return Err(Gfn2Error::InvalidInput(
            "DFPT at non-zero q: the reference has fractional occupations but its \
             ElectronicOptions carry no electronic temperature, so there is no distribution to \
             fill k + q from. Pass the same electronic_temperature the SCF used."
                .to_string(),
        ));
    }
    let nelec = electronic.nelec;
    let nocc_f = 0.5 * nelec;
    if !smeared && (nocc_f - nocc_f.round()).abs() > 1.0e-8 {
        return Err(Gfn2Error::InvalidInput(format!(
            "DFPT needs an even closed-shell electron count, got {nelec}"
        )));
    }
    let nocc = if smeared {
        // Only the integer branch partitions by index.
        0
    } else {
        nocc_f.round() as usize
    };
    let kpoints = response_mesh(options)?;
    let shifted: Vec<KPoint> = kpoints
        .iter()
        .map(|k| KPoint {
            fractional: [
                k.fractional[0] + q.fractional[0],
                k.fractional[1] + q.fractional[1],
                k.fractional[2] + q.fractional[2],
            ],
            weight: k.weight,
        })
        .collect();
    let mut points_k = closed_shell_scf_points_at(system, model, electronic, options, &kpoints)?;
    let mut points_kq = closed_shell_scf_points_at(system, model, electronic, options, &shifted)?;
    let nband = points_k
        .first()
        .map(|p| p.bands.len())
        .ok_or_else(|| Gfn2Error::InvalidInput("DFPT: empty k-point set".to_string()))?;
    if nocc > nband {
        return Err(Gfn2Error::InvalidInput(format!(
            "DFPT: {nocc} occupied bands requested but only {nband} exist"
        )));
    }
    let gap = if smeared {
        assign_fermi_occupations(
            &mut points_k,
            electronic.fermi_level,
            options.electronic_temperature,
        );
        assign_fermi_occupations(
            &mut points_kq,
            electronic.fermi_level,
            options.electronic_temperature,
        );
        // The filling has to reproduce the reference's OWN electron count.
        // Nothing else checks that the temperature and chemical potential
        // handed in are the ones the SCF converged with, and getting them
        // wrong is silent: every band pair would then relate two states in
        // different equilibria. The crate's default electronic temperature is
        // 300 K, so "the caller forgot to pass the SCF's temperature" is a
        // live mistake rather than a hypothetical one.
        let electrons: f64 = kpoints
            .iter()
            .zip(points_k.iter())
            .map(|(kp, point)| {
                kp.weight * point.bands.iter().map(|b| b.occupation).sum::<f64>()
            })
            .sum();
        if (electrons - electronic.nelec).abs() > 1.0e-6 * electronic.nelec.abs().max(1.0) {
            return Err(Gfn2Error::InvalidInput(format!(
                "DFPT at non-zero q: filling the mesh at the reference's Fermi level \
                 ({:.6} Eh) and the ElectronicOptions' temperature ({:.1} K) gives {electrons:.6} \
                 electrons per cell, but the reference has {:.6}. The options handed to the \
                 response are not the ones the SCF was converged with, and the bands at k and \
                 k + q would sit in different equilibria.",
                electronic.fermi_level, options.electronic_temperature, electronic.nelec
            )));
        }
        // Reported so a caller can see its reference is gapless; NOT a gate.
        // The `T = 0` argument for refusing a small gap does not apply once
        // the occupations are smooth functions of the energy: a vanishing
        // `e_r - e_p` comes with a vanishing `f_r - f_p`, and the quotient
        // tends to `df/deps` rather than diverging.
        let mut g = gap_across_fermi_level(&points_k, electronic.fermi_level);
        g = g.min(gap_across_fermi_level(&points_kq, electronic.fermi_level));
        g
    } else {
        assign_integer_occupations(&mut points_k, nocc);
        assign_integer_occupations(&mut points_kq, nocc);
        let mut max_occ = f64::NEG_INFINITY;
        let mut min_virt = f64::INFINITY;
        for point in points_k.iter().chain(points_kq.iter()) {
            if nocc > 0 {
                max_occ = max_occ.max(point.bands[nocc - 1].energy);
            }
            if nocc < nband {
                min_virt = min_virt.min(point.bands[nocc].energy);
            }
        }
        let gap = if nocc == 0 || nocc == nband {
            f64::INFINITY
        } else {
            min_virt - max_occ
        };
        if !(gap > MIN_FRONTIER_GAP) {
            return Err(Gfn2Error::InvalidInput(format!(
                "DFPT: the frontier gap over the k and k+q point sets is {gap:.3e} Eh, below \
                 {MIN_FRONTIER_GAP:.0e}. Linear response at T = 0 is not the right object at a \
                 degenerate frontier (the CPHF denominator e_r(k) - e_p(k+q) collapses with \
                 nothing to cancel it); give the reference an electronic temperature, which \
                 routes it to the Mermin response, or choose a reference with a clear gap."
            )));
        }
        gap
    };

    let mut pairs = Vec::with_capacity(points_k.len());
    for (pk, pkq) in points_k.iter().zip(points_kq.iter()) {
        pairs.push(KPair {
            kt: if smeared {
                options.electronic_temperature * crate::occupations::BOLTZMANN_HARTREE_PER_KELVIN
            } else {
                0.0
            },
            k: KPointBands::from_point(pk)?,
            kq: KPointBands::from_point(pkq)?,
            weight: pk.kpoint.weight,
        });
    }
    Ok(ResponseBands {
        pairs,
        gap,
        mesh: KPointGradientBands {
            closed_or_common: points_k,
            beta: None,
        },
    })
}

/// Mulliken shell charges of the mesh density, `z_s - n_s` with
/// `n_s = sum_k w_k sum_{mu in s} Re[(P(k) S(k))_{mu mu}]`.
///
/// The rebuilt bands must reproduce the SCF's own shell charges; the caller
/// compares against `electronic.shell_charges` and refuses a mismatch, which
/// is what catches a Fock rebuilt from different ingredients than the SCF
/// converged.
pub(crate) fn mesh_shell_charges(bands: &ResponseBands, basis: &BasisSet) -> Result<Vec<f64>> {
    let nshell = basis.shells.len();
    let mut charges = vec![0.0_f64; nshell];
    for ao in &basis.aos {
        charges[ao.shell_index] += ao.reference_occ;
    }
    for pair in &bands.pairs {
        let ps = pair.k.density.mul(&pair.k.overlap)?;
        for (mu, ao) in basis.aos.iter().enumerate() {
            charges[ao.shell_index] -= pair.weight * ps.get(mu, mu).re;
        }
    }
    Ok(charges)
}
