// SPDX-License-Identifier: GPL-3.0-or-later
use crate::error::{Gfn2Error, Result};

pub const BOLTZMANN_HARTREE_PER_KELVIN: f64 = 3.166_811_563e-6;
const FERMI_DEGENERACY_TOL: f64 = 1.0e-10;

#[derive(Clone, Debug)]
pub struct OccupationResult {
    pub occupations: Vec<f64>,
    pub fermi_level: f64,
    pub entropy_term: f64,
}

#[derive(Clone, Debug)]
pub struct SpinOccupationResult {
    pub occupations: Vec<f64>,
    pub alpha_occupations: Vec<f64>,
    pub beta_occupations: Vec<f64>,
    pub fermi_level_alpha: f64,
    pub fermi_level_beta: f64,
    pub entropy_term: f64,
    pub n_alpha: f64,
    pub n_beta: f64,
    pub unpaired_electrons: usize,
    pub spin_multiplicity: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpinSpecification {
    pub unpaired_electrons: usize,
    pub multiplicity: usize,
}

pub fn resolve_spin_specification(
    nelec: f64,
    unpaired_electrons: Option<usize>,
    multiplicity: Option<usize>,
) -> Result<SpinSpecification> {
    if nelec < -1.0e-10 {
        return Err(Gfn2Error::InvalidInput(format!(
            "negative electron count {nelec}"
        )));
    }
    if (nelec - nelec.round()).abs() > 1.0e-8 {
        return Err(Gfn2Error::InvalidInput(format!(
            "spin specification requires an integer electron count, got {nelec}"
        )));
    }
    let n_total = nelec.round() as i64;
    let implied_uhf = multiplicity
        .map(|m| {
            m.checked_sub(1).ok_or_else(|| {
                Gfn2Error::InvalidInput("spin multiplicity must be >= 1".to_string())
            })
        })
        .transpose()?;
    if let (Some(u), Some(m_u)) = (unpaired_electrons, implied_uhf) {
        if u != m_u {
            return Err(Gfn2Error::InvalidInput(format!(
                "--uhf {u} conflicts with spin multiplicity {}; multiplicity implies --uhf {m_u}",
                multiplicity.unwrap()
            )));
        }
    }
    let uhf =
        unpaired_electrons
            .or(implied_uhf)
            .unwrap_or_else(|| if n_total % 2 == 0 { 0 } else { 1 });
    if (n_total - uhf as i64) % 2 != 0 {
        return Err(Gfn2Error::InvalidInput(format!(
            "electron count {n_total} and unpaired electron count {uhf} have inconsistent parity"
        )));
    }
    if uhf as i64 > n_total.abs() {
        return Err(Gfn2Error::InvalidInput(format!(
            "unpaired electron count {uhf} exceeds total electron count {n_total}"
        )));
    }
    Ok(SpinSpecification {
        unpaired_electrons: uhf,
        multiplicity: uhf + 1,
    })
}

pub fn closed_shell_aufbau(nelec: f64, norb: usize) -> Result<Vec<f64>> {
    if nelec < -1.0e-10 {
        return Err(Gfn2Error::InvalidInput(format!(
            "negative electron count {nelec}"
        )));
    }
    let mut left = nelec.max(0.0);
    let mut occ = vec![0.0; norb];
    for o in &mut occ {
        let fill = left.min(2.0);
        *o = fill;
        left -= fill;
        if left <= 1.0e-12 {
            break;
        }
    }
    if left > 1.0e-8 {
        return Err(Gfn2Error::InvalidInput(format!(
            "{nelec} electrons do not fit in {norb} closed-shell orbitals"
        )));
    }
    Ok(occ)
}

pub fn finite_temperature_occupations(
    eigenvalues: &[f64],
    nelec: f64,
    electronic_temperature_kelvin: f64,
) -> Result<OccupationResult> {
    if eigenvalues.is_empty() {
        return Err(Gfn2Error::InvalidInput(
            "cannot occupy an empty spectrum".to_string(),
        ));
    }
    if nelec < -1.0e-10 {
        return Err(Gfn2Error::InvalidInput(format!(
            "negative electron count {nelec}"
        )));
    }
    let max_electrons = 2.0 * eigenvalues.len() as f64;
    if nelec > max_electrons + 1.0e-8 {
        return Err(Gfn2Error::InvalidInput(format!(
            "{nelec} electrons do not fit in {} closed-shell orbitals",
            eigenvalues.len()
        )));
    }
    if electronic_temperature_kelvin <= 0.0 {
        let spin = zero_temperature_spin_channel(eigenvalues, 0.5 * nelec)?;
        let occupations = spin
            .occupations
            .iter()
            .map(|&f| 2.0 * f)
            .collect::<Vec<_>>();
        return Ok(OccupationResult {
            occupations,
            fermi_level: spin.fermi_level,
            entropy_term: 0.0,
        });
    }
    let spin =
        finite_temperature_spin_channel(eigenvalues, 0.5 * nelec, electronic_temperature_kelvin)?;
    let occupations = spin
        .occupations
        .iter()
        .map(|&f| 2.0 * f)
        .collect::<Vec<_>>();
    Ok(OccupationResult {
        occupations,
        fermi_level: spin.fermi_level,
        entropy_term: 2.0 * spin.entropy_term,
    })
}

pub fn spin_channel_occupations(
    eigenvalues: &[f64],
    nelec: f64,
    electronic_temperature_kelvin: f64,
) -> Result<OccupationResult> {
    let ch = finite_temperature_spin_channel(eigenvalues, nelec, electronic_temperature_kelvin)?;
    Ok(OccupationResult {
        occupations: ch.occupations,
        fermi_level: ch.fermi_level,
        entropy_term: ch.entropy_term,
    })
}

pub fn spin_resolved_occupations(
    eigenvalues: &[f64],
    nelec: f64,
    unpaired_electrons: Option<usize>,
    multiplicity: Option<usize>,
    electronic_temperature_kelvin: f64,
) -> Result<SpinOccupationResult> {
    if eigenvalues.is_empty() {
        return Err(Gfn2Error::InvalidInput(
            "cannot occupy an empty spectrum".to_string(),
        ));
    }
    if nelec < -1.0e-10 {
        return Err(Gfn2Error::InvalidInput(format!(
            "negative electron count {nelec}"
        )));
    }
    if (nelec - nelec.round()).abs() > 1.0e-8 {
        return Err(Gfn2Error::InvalidInput(format!(
            "spin-resolved occupations require an integer electron count, got {nelec}"
        )));
    }
    let n_total = nelec.round() as i64;
    let implied_uhf = multiplicity
        .map(|m| {
            m.checked_sub(1).ok_or_else(|| {
                Gfn2Error::InvalidInput("spin multiplicity must be >= 1".to_string())
            })
        })
        .transpose()?;
    if let (Some(u), Some(m_u)) = (unpaired_electrons, implied_uhf) {
        if u != m_u {
            return Err(Gfn2Error::InvalidInput(format!(
                "--uhf {u} conflicts with spin multiplicity {}; multiplicity implies --uhf {m_u}",
                multiplicity.unwrap()
            )));
        }
    }
    let uhf =
        unpaired_electrons
            .or(implied_uhf)
            .unwrap_or_else(|| if n_total % 2 == 0 { 0 } else { 1 });
    if (n_total - uhf as i64) % 2 != 0 {
        return Err(Gfn2Error::InvalidInput(format!(
            "electron count {n_total} and unpaired electron count {uhf} have inconsistent parity"
        )));
    }
    if uhf as i64 > n_total.abs() {
        return Err(Gfn2Error::InvalidInput(format!(
            "unpaired electron count {uhf} exceeds total electron count {n_total}"
        )));
    }
    let n_alpha_i = (n_total + uhf as i64) / 2;
    let n_beta_i = (n_total - uhf as i64) / 2;
    if n_beta_i < 0 {
        return Err(Gfn2Error::InvalidInput(format!(
            "unpaired electron count {uhf} leaves negative beta electron count"
        )));
    }
    let norb = eigenvalues.len();
    if n_alpha_i as usize > norb || n_beta_i as usize > norb {
        return Err(Gfn2Error::InvalidInput(format!(
            "alpha/beta electrons ({n_alpha_i}/{n_beta_i}) do not fit in {norb} orbitals"
        )));
    }
    let alpha = finite_temperature_spin_channel(
        eigenvalues,
        n_alpha_i as f64,
        electronic_temperature_kelvin,
    )?;
    let beta = finite_temperature_spin_channel(
        eigenvalues,
        n_beta_i as f64,
        electronic_temperature_kelvin,
    )?;
    let occupations = alpha
        .occupations
        .iter()
        .zip(beta.occupations.iter())
        .map(|(&a, &b)| a + b)
        .collect::<Vec<_>>();
    Ok(SpinOccupationResult {
        occupations,
        alpha_occupations: alpha.occupations,
        beta_occupations: beta.occupations,
        fermi_level_alpha: alpha.fermi_level,
        fermi_level_beta: beta.fermi_level,
        entropy_term: alpha.entropy_term + beta.entropy_term,
        n_alpha: n_alpha_i as f64,
        n_beta: n_beta_i as f64,
        unpaired_electrons: uhf,
        spin_multiplicity: uhf + 1,
    })
}

#[derive(Clone, Debug)]
struct SpinChannelOccupation {
    occupations: Vec<f64>,
    fermi_level: f64,
    entropy_term: f64,
}

fn finite_temperature_spin_channel(
    eigenvalues: &[f64],
    nelec: f64,
    electronic_temperature_kelvin: f64,
) -> Result<SpinChannelOccupation> {
    if nelec < -1.0e-10 {
        return Err(Gfn2Error::InvalidInput(format!(
            "negative spin-channel electron count {nelec}"
        )));
    }
    if nelec > eigenvalues.len() as f64 + 1.0e-8 {
        return Err(Gfn2Error::InvalidInput(format!(
            "{nelec} spin-channel electrons do not fit in {} orbitals",
            eigenvalues.len()
        )));
    }
    if electronic_temperature_kelvin <= 0.0 {
        return zero_temperature_spin_channel(eigenvalues, nelec);
    }
    let kt = electronic_temperature_kelvin * BOLTZMANN_HARTREE_PER_KELVIN;
    if kt <= 0.0 {
        return Err(Gfn2Error::InvalidInput(
            "electronic temperature produced non-positive kT".to_string(),
        ));
    }
    let emin = eigenvalues.iter().copied().fold(f64::INFINITY, f64::min);
    let emax = eigenvalues
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    let mut lo = emin - 100.0 * kt - 10.0;
    let mut hi = emax + 100.0 * kt + 10.0;
    for _ in 0..240 {
        let mid = 0.5 * (lo + hi);
        let n = eigenvalues
            .iter()
            .map(|&e| fermi_fraction(e, mid, kt))
            .sum::<f64>();
        if n < nelec {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let mu = 0.5 * (lo + hi);
    let mut occupations = Vec::with_capacity(eigenvalues.len());
    let mut entropy = 0.0;
    for &eps in eigenvalues {
        let f = fermi_fraction(eps, mu, kt);
        occupations.push(f);
        if f > 1.0e-14 && f < 1.0 - 1.0e-14 {
            entropy += -(f * f.ln() + (1.0 - f) * (1.0 - f).ln());
        }
    }
    Ok(SpinChannelOccupation {
        occupations,
        fermi_level: mu,
        entropy_term: -kt * entropy,
    })
}

fn zero_temperature_spin_channel(eigenvalues: &[f64], nelec: f64) -> Result<SpinChannelOccupation> {
    let weights = vec![1.0_f64; eigenvalues.len()];
    zero_temperature_weighted_spin_channel(eigenvalues, &weights, nelec)
}

fn fermi_fraction(eps: f64, mu: f64, kt: f64) -> f64 {
    let x = ((eps - mu) / kt).clamp(-80.0, 80.0);
    1.0 / (1.0 + x.exp())
}

/// Spatial-orbital occupations (`0..=2`) of `eigenvalues` at a **fixed**
/// chemical potential, instead of at the one that reproduces a given electron
/// count.
///
/// Every other routine here bisects `mu` from the spectrum it is handed. That
/// is right for an SCF, and wrong for a set of bands that shares an
/// equilibrium with one: the `q`-point response needs the filling of the bands
/// at `k + q`, which is not an SCF mesh point, and those bands belong to the
/// SAME grand-canonical equilibrium as the mesh. Re-bisecting `mu` from the
/// `k + q` spectrum alone would put them in a different one, so the response
/// would relate two states with different chemical potentials.
///
/// `electronic_temperature_kelvin <= 0` gives the step function, with a level
/// within [`FERMI_DEGENERACY_TOL`] of `mu` half filled.
pub fn occupations_at_fixed_fermi_level(
    eigenvalues: &[f64],
    fermi_level: f64,
    electronic_temperature_kelvin: f64,
) -> Vec<f64> {
    let kt = electronic_temperature_kelvin * BOLTZMANN_HARTREE_PER_KELVIN;
    eigenvalues
        .iter()
        .map(|&eps| {
            if kt <= 0.0 {
                if eps < fermi_level - FERMI_DEGENERACY_TOL {
                    2.0
                } else if eps > fermi_level + FERMI_DEGENERACY_TOL {
                    0.0
                } else {
                    1.0
                }
            } else {
                2.0 * fermi_fraction(eps, fermi_level, kt)
            }
        })
        .collect()
}

#[derive(Clone, Debug)]
pub struct WeightedSpinOccupationResult {
    /// Spin-summed occupation fraction for each weighted one-particle level.  The
    /// level contributes `weight[i] * occupations[i]` electrons to the cell.
    pub occupations: Vec<f64>,
    pub alpha_occupations: Vec<f64>,
    pub beta_occupations: Vec<f64>,
    pub fermi_level_alpha: f64,
    pub fermi_level_beta: f64,
    pub entropy_term: f64,
    pub n_alpha: f64,
    pub n_beta: f64,
    pub unpaired_electrons: usize,
    pub spin_multiplicity: usize,
}

/// Spin-resolved occupations for k-point or other weighted spectra.
///
/// Each entry represents one spatial one-particle state with integration weight
/// `weights[i]`.  A spin-channel occupation is in [0, 1], and the electron count
/// is the weighted sum over the corresponding occupations.  This avoids the
/// common PBC mistake of filling every k-point spectrum independently.
pub fn spin_resolved_weighted_occupations(
    eigenvalues: &[f64],
    weights: &[f64],
    nelec: f64,
    unpaired_electrons: Option<usize>,
    multiplicity: Option<usize>,
    electronic_temperature_kelvin: f64,
) -> Result<WeightedSpinOccupationResult> {
    if eigenvalues.is_empty() {
        return Err(Gfn2Error::InvalidInput(
            "cannot occupy an empty weighted spectrum".to_string(),
        ));
    }
    if eigenvalues.len() != weights.len() {
        return Err(Gfn2Error::InvalidInput(
            "weighted occupation length mismatch".to_string(),
        ));
    }
    if weights.iter().any(|w| !w.is_finite() || *w < 0.0) {
        return Err(Gfn2Error::InvalidInput(
            "k-point/state weights must be finite and non-negative".to_string(),
        ));
    }
    if nelec < -1.0e-10 {
        return Err(Gfn2Error::InvalidInput(format!(
            "negative electron count {nelec}"
        )));
    }
    if (nelec - nelec.round()).abs() > 1.0e-8 {
        return Err(Gfn2Error::InvalidInput(format!(
            "spin-resolved weighted occupations require an integer electron count, got {nelec}"
        )));
    }
    let n_total = nelec.round() as i64;
    let implied_uhf = multiplicity
        .map(|m| {
            m.checked_sub(1).ok_or_else(|| {
                Gfn2Error::InvalidInput("spin multiplicity must be >= 1".to_string())
            })
        })
        .transpose()?;
    if let (Some(u), Some(m_u)) = (unpaired_electrons, implied_uhf) {
        if u != m_u {
            return Err(Gfn2Error::InvalidInput(format!(
                "--uhf {u} conflicts with spin multiplicity {}; multiplicity implies --uhf {m_u}",
                multiplicity.unwrap()
            )));
        }
    }
    let uhf =
        unpaired_electrons
            .or(implied_uhf)
            .unwrap_or_else(|| if n_total % 2 == 0 { 0 } else { 1 });
    if (n_total - uhf as i64) % 2 != 0 {
        return Err(Gfn2Error::InvalidInput(format!(
            "electron count {n_total} and unpaired electron count {uhf} have inconsistent parity"
        )));
    }
    if uhf as i64 > n_total.abs() {
        return Err(Gfn2Error::InvalidInput(format!(
            "unpaired electron count {uhf} exceeds total electron count {n_total}"
        )));
    }
    let n_alpha_i = (n_total + uhf as i64) / 2;
    let n_beta_i = (n_total - uhf as i64) / 2;
    if n_beta_i < 0 {
        return Err(Gfn2Error::InvalidInput(format!(
            "unpaired electron count {uhf} leaves negative beta electron count"
        )));
    }
    let capacity: f64 = weights.iter().sum();
    if n_alpha_i as f64 > capacity + 1.0e-8 || n_beta_i as f64 > capacity + 1.0e-8 {
        return Err(Gfn2Error::InvalidInput(format!("alpha/beta electrons ({n_alpha_i}/{n_beta_i}) do not fit in weighted spectrum capacity {capacity:.8}")));
    }
    let alpha = finite_temperature_weighted_spin_channel(
        eigenvalues,
        weights,
        n_alpha_i as f64,
        electronic_temperature_kelvin,
    )?;
    let beta = finite_temperature_weighted_spin_channel(
        eigenvalues,
        weights,
        n_beta_i as f64,
        electronic_temperature_kelvin,
    )?;
    let occupations = alpha
        .occupations
        .iter()
        .zip(beta.occupations.iter())
        .map(|(&a, &b)| a + b)
        .collect::<Vec<_>>();
    Ok(WeightedSpinOccupationResult {
        occupations,
        alpha_occupations: alpha.occupations,
        beta_occupations: beta.occupations,
        fermi_level_alpha: alpha.fermi_level,
        fermi_level_beta: beta.fermi_level,
        entropy_term: alpha.entropy_term + beta.entropy_term,
        n_alpha: n_alpha_i as f64,
        n_beta: n_beta_i as f64,
        unpaired_electrons: uhf,
        spin_multiplicity: uhf + 1,
    })
}

/// Occupations for a single spin channel over a weighted spectrum.
///
/// This is used by spin-polarized k-point SCC where the alpha and beta
/// Hamiltonians have different eigenvalues.  Each occupation is a fraction in
/// [0,1] and contributes `weights[i] * occupations[i]` electrons.
pub fn weighted_spin_channel_occupations(
    eigenvalues: &[f64],
    weights: &[f64],
    nelec: f64,
    electronic_temperature_kelvin: f64,
) -> Result<OccupationResult> {
    if eigenvalues.is_empty() {
        return Err(Gfn2Error::InvalidInput(
            "cannot occupy an empty weighted spin-channel spectrum".to_string(),
        ));
    }
    if eigenvalues.len() != weights.len() {
        return Err(Gfn2Error::InvalidInput(
            "weighted spin-channel occupation length mismatch".to_string(),
        ));
    }
    let ch = finite_temperature_weighted_spin_channel(
        eigenvalues,
        weights,
        nelec,
        electronic_temperature_kelvin,
    )?;
    Ok(OccupationResult {
        occupations: ch.occupations,
        fermi_level: ch.fermi_level,
        entropy_term: ch.entropy_term,
    })
}

fn finite_temperature_weighted_spin_channel(
    eigenvalues: &[f64],
    weights: &[f64],
    nelec: f64,
    electronic_temperature_kelvin: f64,
) -> Result<SpinChannelOccupation> {
    if nelec < -1.0e-10 {
        return Err(Gfn2Error::InvalidInput(format!(
            "negative weighted spin-channel electron count {nelec}"
        )));
    }
    if eigenvalues.len() != weights.len() {
        return Err(Gfn2Error::InvalidInput(
            "weighted spin-channel length mismatch".to_string(),
        ));
    }
    if weights.iter().any(|w| !w.is_finite() || *w < 0.0) {
        return Err(Gfn2Error::InvalidInput(
            "weighted spin-channel weights must be finite and non-negative".to_string(),
        ));
    }
    let capacity = weights.iter().sum::<f64>();
    if nelec > capacity + 1.0e-8 {
        return Err(Gfn2Error::InvalidInput(format!(
            "{nelec} spin-channel electrons do not fit in weighted spectrum capacity {capacity:.8}"
        )));
    }
    if electronic_temperature_kelvin <= 0.0 {
        return zero_temperature_weighted_spin_channel(eigenvalues, weights, nelec);
    }
    let kt = electronic_temperature_kelvin * BOLTZMANN_HARTREE_PER_KELVIN;
    if kt <= 0.0 {
        return Err(Gfn2Error::InvalidInput(
            "electronic temperature produced non-positive kT".to_string(),
        ));
    }
    let emin = eigenvalues.iter().copied().fold(f64::INFINITY, f64::min);
    let emax = eigenvalues
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    let mut lo = emin - 100.0 * kt - 10.0;
    let mut hi = emax + 100.0 * kt + 10.0;
    for _ in 0..260 {
        let mid = 0.5 * (lo + hi);
        let n = eigenvalues
            .iter()
            .zip(weights.iter())
            .map(|(&e, &w)| w * fermi_fraction(e, mid, kt))
            .sum::<f64>();
        if n < nelec {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let mu = 0.5 * (lo + hi);
    let mut occupations = Vec::with_capacity(eigenvalues.len());
    let mut entropy = 0.0;
    for (&eps, &w) in eigenvalues.iter().zip(weights.iter()) {
        let f = fermi_fraction(eps, mu, kt);
        occupations.push(f);
        if f > 1.0e-14 && f < 1.0 - 1.0e-14 {
            entropy += w * (-(f * f.ln() + (1.0 - f) * (1.0 - f).ln()));
        }
    }
    Ok(SpinChannelOccupation {
        occupations,
        fermi_level: mu,
        entropy_term: -kt * entropy,
    })
}

fn zero_temperature_weighted_spin_channel(
    eigenvalues: &[f64],
    weights: &[f64],
    nelec: f64,
) -> Result<SpinChannelOccupation> {
    let mut order: Vec<usize> = (0..eigenvalues.len()).collect();
    order.sort_by(|&i, &j| {
        eigenvalues[i]
            .partial_cmp(&eigenvalues[j])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let mut occupations = vec![0.0; eigenvalues.len()];
    let mut left = nelec.max(0.0);
    let mut fermi = eigenvalues[order[0]];
    let mut cursor = 0usize;
    while cursor < order.len() && left > 1.0e-12 {
        let first = order[cursor];
        let e0 = eigenvalues[first];
        let mut end = cursor + 1;
        while end < order.len() && (eigenvalues[order[end]] - e0).abs() <= FERMI_DEGENERACY_TOL {
            end += 1;
        }
        let group = &order[cursor..end];
        let capacity = group.iter().map(|&idx| weights[idx]).sum::<f64>();
        if capacity > 0.0 {
            let fill = left.min(capacity);
            let fraction = (fill / capacity).clamp(0.0, 1.0);
            for &idx in group {
                if weights[idx] > 0.0 {
                    occupations[idx] = fraction;
                }
            }
            left -= fill;
            if fill > 1.0e-12 {
                fermi = e0;
            }
        }
        cursor = end;
    }
    if left > 1.0e-8 {
        return Err(Gfn2Error::InvalidInput(
            "spin-channel electrons do not fit in weighted spectrum".to_string(),
        ));
    }
    Ok(SpinChannelOccupation {
        occupations,
        fermi_level: fermi,
        entropy_term: 0.0,
    })
}
