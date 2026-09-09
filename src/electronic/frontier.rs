// SPDX-License-Identifier: GPL-3.0-or-later
//! Frontier orbital analysis: which level is the highest occupied one, which
//! is the lowest empty one, and how far apart they sit.
//!
//! The SCC drivers already produce everything this needs — orbital energies and
//! occupations, spin-resolved and, on the Bloch paths, k-resolved. What was
//! missing was a single definition of "HOMO" that holds across all of them, so
//! that the CLI, the Python bindings and the stability analysis do not each
//! invent their own.
//!
//! Three facts shape the definition:
//!
//! * **Occupations are fractional whenever the electronic temperature is not
//!   zero.** There is no exact boundary between occupied and empty, so the
//!   split is a threshold at half the channel's capacity, and
//!   [`FrontierChannel::integral_occupations`] says whether the threshold was
//!   a formality or a real judgement call.
//! * **The energies are not one sorted list on a k-point run.** They come
//!   grouped by k-point, each group sorted within itself. The frontier is
//!   therefore the highest occupied level *anywhere in the Brillouin zone*
//!   against the lowest empty level anywhere, which is the fundamental gap;
//!   [`FrontierChannel::homo_kpoint`] says where each one was found.
//! * **Alpha and beta share one set of energies unless the density is
//!   spin-polarized.** The spin-summed channel is offered only when they do,
//!   because a single "HOMO" for two different Hamiltonians is not a thing.

use crate::error::{Gfn2Error, Result};

/// Fraction of a channel's capacity at or above which a level counts as
/// occupied.
///
/// At half capacity the Fermi-Dirac factor is exactly one half, so this is the
/// Fermi level itself: the threshold is the chemical potential, not an
/// arbitrary cut. The comparison is inclusive, and carries
/// [`INTEGRAL_OCCUPATION_TOL`] of slack, because a singly occupied orbital of
/// an open-shell molecule sits at exactly one electron in the spin-summed
/// channel and calling that empty would put the HOMO below it.
const OCCUPIED_FRACTION: f64 = 0.5;

/// How far an occupation may sit from empty or full and still count as
/// integral.
pub const INTEGRAL_OCCUPATION_TOL: f64 = 1.0e-6;

/// Frontier levels of one occupation channel.
///
/// A channel is either one spin (capacity 1 electron per level) or the
/// spin-summed pair (capacity 2). Indices are flat into the channel's own
/// energy list, which runs k-point-major: level `i` sits at k-point
/// `i / n_bands`, band `i % n_bands`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FrontierChannel {
    /// Electrons one level of this channel holds when full: 1 or 2.
    pub capacity: f64,
    /// Bands per k-point.
    pub n_bands: usize,
    /// Number of k-points; 1 for a molecule or a Gamma-only cell.
    pub n_kpoints: usize,
    /// Flat index of the highest level carrying at least half its capacity.
    pub homo_index: Option<usize>,
    /// Flat index of the lowest level carrying less than half its capacity.
    pub lumo_index: Option<usize>,
    pub homo_energy: Option<f64>,
    pub lumo_energy: Option<f64>,
    /// `lumo_energy - homo_energy`, in hartree. `None` unless both exist.
    pub gap_hartree: Option<f64>,
    /// Number of levels above the threshold, counted over all k-points.
    pub n_occupied: usize,
    /// Sum of the occupations, ignoring k-point weights. Equals the electron
    /// count only for a single k-point.
    pub occupation_sum: f64,
    /// True when every occupation is within [`INTEGRAL_OCCUPATION_TOL`] of
    /// zero or of the capacity. False means smearing is active, or the gap
    /// collapsed, and the HOMO/LUMO split is a threshold rather than a fact.
    pub integral_occupations: bool,
}

impl FrontierChannel {
    /// k-point index the HOMO was found at.
    pub fn homo_kpoint(&self) -> Option<usize> {
        self.homo_index.map(|i| i / self.n_bands)
    }

    /// Band index of the HOMO within its k-point.
    pub fn homo_band(&self) -> Option<usize> {
        self.homo_index.map(|i| i % self.n_bands)
    }

    /// k-point index the LUMO was found at.
    pub fn lumo_kpoint(&self) -> Option<usize> {
        self.lumo_index.map(|i| i / self.n_bands)
    }

    /// Band index of the LUMO within its k-point.
    pub fn lumo_band(&self) -> Option<usize> {
        self.lumo_index.map(|i| i % self.n_bands)
    }

    /// True when the HOMO and the LUMO sit at different k-points, so the
    /// fundamental gap is indirect.
    pub fn gap_is_indirect(&self) -> Option<bool> {
        match (self.homo_kpoint(), self.lumo_kpoint()) {
            (Some(h), Some(l)) => Some(h != l),
            _ => None,
        }
    }
}

/// Frontier levels of a converged SCC solution, per spin channel.
#[derive(Clone, Debug, PartialEq)]
pub struct FrontierOrbitals {
    pub n_bands: usize,
    pub n_kpoints: usize,
    /// True when the alpha and beta Hamiltonians produced different orbital
    /// energies, i.e. the run was genuinely spin-polarized rather than merely
    /// open-shell by occupation.
    pub spin_polarized: bool,
    /// Spin-summed channel. `None` on a spin-polarized run, where the two
    /// spins do not share a level ladder.
    pub total: Option<FrontierChannel>,
    pub alpha: FrontierChannel,
    pub beta: FrontierChannel,
    pub fermi_level: f64,
    pub fermi_level_alpha: f64,
    pub fermi_level_beta: f64,
}

impl FrontierOrbitals {
    /// The gap a caller should quote: the spin-summed one when it exists,
    /// otherwise the smaller of the two spin gaps.
    pub fn gap_hartree(&self) -> Option<f64> {
        if let Some(total) = self.total.as_ref() {
            return total.gap_hartree;
        }
        match (self.alpha.gap_hartree, self.beta.gap_hartree) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (Some(a), None) => Some(a),
            (None, b) => b,
        }
    }
}

/// Locate the frontier of one channel.
///
/// `capacity` is 1 for a single spin and 2 for the spin-summed pair. The scan
/// is over all levels at once rather than per k-point, so the answer is the
/// fundamental gap and not the smallest vertical one.
pub(crate) fn analyze_channel(
    energies: &[f64],
    occupations: &[f64],
    capacity: f64,
    n_bands: usize,
) -> Result<FrontierChannel> {
    if n_bands == 0 {
        return Err(Gfn2Error::InvalidInput(
            "frontier orbital analysis needs a non-empty basis".to_string(),
        ));
    }
    if energies.len() != occupations.len() {
        return Err(Gfn2Error::InvalidInput(format!(
            "frontier orbital analysis got {} energies and {} occupations",
            energies.len(),
            occupations.len()
        )));
    }
    if energies.is_empty() || energies.len() % n_bands != 0 {
        return Err(Gfn2Error::InvalidInput(format!(
            "frontier orbital analysis got {} levels, which is not a positive multiple of the {n_bands} bands per k-point",
            energies.len()
        )));
    }
    // Half capacity, less the tolerance. A singly occupied orbital lands on
    // half capacity exactly in exact arithmetic and a few parts in 1e9 below
    // it after a finite-temperature fill, so an exact comparison would call the
    // same orbital occupied or empty depending on the electronic temperature.
    // The slack is 1e-6 of an electron, which only ever matters for a level
    // sitting on the Fermi level, where the gap is zero anyway.
    let threshold = capacity * OCCUPIED_FRACTION - INTEGRAL_OCCUPATION_TOL;
    let mut homo: Option<(usize, f64)> = None;
    let mut lumo: Option<(usize, f64)> = None;
    let mut n_occupied = 0usize;
    let mut occupation_sum = 0.0;
    let mut integral = true;
    for (index, (&energy, &occupation)) in energies.iter().zip(occupations.iter()).enumerate() {
        if !energy.is_finite() || !occupation.is_finite() {
            return Err(Gfn2Error::InvalidInput(format!(
                "non-finite orbital energy or occupation at level {index}"
            )));
        }
        occupation_sum += occupation;
        if occupation.abs() > INTEGRAL_OCCUPATION_TOL
            && (occupation - capacity).abs() > INTEGRAL_OCCUPATION_TOL
        {
            integral = false;
        }
        if occupation >= threshold {
            n_occupied += 1;
            // Strictly greater keeps the first of a degenerate pair, so the
            // answer does not depend on the order the k-points were solved in.
            if homo.is_none_or(|(_, best)| energy > best) {
                homo = Some((index, energy));
            }
        } else if lumo.is_none_or(|(_, best)| energy < best) {
            lumo = Some((index, energy));
        }
    }
    let gap_hartree = match (homo, lumo) {
        (Some((_, h)), Some((_, l))) => Some(l - h),
        _ => None,
    };
    Ok(FrontierChannel {
        capacity,
        n_bands,
        n_kpoints: energies.len() / n_bands,
        homo_index: homo.map(|(i, _)| i),
        lumo_index: lumo.map(|(i, _)| i),
        homo_energy: homo.map(|(_, e)| e),
        lumo_energy: lumo.map(|(_, e)| e),
        gap_hartree,
        n_occupied,
        occupation_sum,
        integral_occupations: integral,
    })
}

impl super::ElectronicResult {
    /// Frontier levels of this solution.
    ///
    /// Refused on the divide-and-conquer path: its eigenvalues are pooled from
    /// independent subsystem diagonalizations, so they are not bands of one
    /// Hamiltonian and a gap between two of them means nothing.
    pub fn frontier_orbitals(&self) -> Result<FrontierOrbitals> {
        if self.used_dc {
            return Err(Gfn2Error::InvalidInput(
                "frontier orbitals are not defined for a divide-and-conquer density: the levels \
                 are pooled from independent subsystem diagonalizations, not bands of one \
                 Hamiltonian"
                    .to_string(),
            ));
        }
        let n_bands = self.basis.len();
        let alpha = analyze_channel(
            &self.alpha_orbital_energies,
            &self.alpha_occupations,
            1.0,
            n_bands,
        )?;
        let beta = analyze_channel(
            &self.beta_orbital_energies,
            &self.beta_occupations,
            1.0,
            n_bands,
        )?;
        let spin_polarized = self.alpha_orbital_energies.len() != self.beta_orbital_energies.len()
            || self
                .alpha_orbital_energies
                .iter()
                .zip(self.beta_orbital_energies.iter())
                .any(|(a, b)| a != b);
        let total = if spin_polarized {
            None
        } else {
            Some(analyze_channel(
                &self.alpha_orbital_energies,
                &self.occupations,
                2.0,
                n_bands,
            )?)
        };
        Ok(FrontierOrbitals {
            n_bands,
            n_kpoints: alpha.n_kpoints,
            spin_polarized,
            total,
            alpha,
            beta,
            fermi_level: self.fermi_level,
            fermi_level_alpha: self.fermi_level_alpha,
            fermi_level_beta: self.fermi_level_beta,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two doubly occupied levels and two empty ones: the frontier is the
    /// boundary between them and the gap is their separation.
    #[test]
    fn a_closed_shell_ladder_puts_the_frontier_between_the_filled_and_empty_levels() {
        let energies = [-0.9, -0.5, 0.2, 0.7];
        let occupations = [2.0, 2.0, 0.0, 0.0];
        let channel = analyze_channel(&energies, &occupations, 2.0, 4).unwrap();
        assert_eq!(channel.homo_index, Some(1));
        assert_eq!(channel.lumo_index, Some(2));
        assert_eq!(channel.homo_energy, Some(-0.5));
        assert_eq!(channel.lumo_energy, Some(0.2));
        assert!((channel.gap_hartree.unwrap() - 0.7).abs() < 1.0e-15);
        assert_eq!(channel.n_occupied, 2);
        assert!(channel.integral_occupations);
        assert_eq!(channel.n_kpoints, 1);
        assert_eq!(channel.homo_kpoint(), Some(0));
        assert_eq!(channel.homo_band(), Some(1));
        assert_eq!(channel.gap_is_indirect(), Some(false));
    }

    /// Occupations that are neither 0 nor the capacity are reported as such.
    /// The threshold still splits the ladder, but the caller is told that the
    /// split is a convention.
    #[test]
    fn fractional_occupations_are_reported_and_still_split_at_the_fermi_level() {
        let energies = [-0.9, -0.02, 0.02, 0.7];
        let occupations = [2.0, 1.4, 0.6, 0.0];
        let channel = analyze_channel(&energies, &occupations, 2.0, 4).unwrap();
        assert!(!channel.integral_occupations);
        assert_eq!(channel.homo_index, Some(1));
        assert_eq!(channel.lumo_index, Some(2));
        assert_eq!(channel.n_occupied, 2);
        assert!((channel.occupation_sum - 4.0).abs() < 1.0e-15);
    }

    /// With two k-points the frontier is the highest occupied level anywhere
    /// against the lowest empty level anywhere, so an indirect gap is found
    /// even though neither k-point shows it on its own.
    #[test]
    fn the_gap_is_taken_across_k_points_and_flagged_when_indirect() {
        // Two bands at each of two k-points, stored k-point-major.
        let energies = [-0.9, 0.5, -0.6, 0.3];
        let occupations = [2.0, 0.0, 2.0, 0.0];
        let channel = analyze_channel(&energies, &occupations, 2.0, 2).unwrap();
        assert_eq!(channel.n_kpoints, 2);
        // HOMO is band 0 of k-point 1; LUMO is band 1 of k-point 1.
        assert_eq!(channel.homo_index, Some(2));
        assert_eq!(channel.homo_kpoint(), Some(1));
        assert_eq!(channel.homo_band(), Some(0));
        assert_eq!(channel.lumo_index, Some(3));
        assert_eq!(channel.lumo_kpoint(), Some(1));
        assert_eq!(channel.gap_is_indirect(), Some(false));
        // Move the conduction minimum to the other k-point: now it is indirect.
        let energies = [-0.9, 0.2, -0.6, 0.3];
        let channel = analyze_channel(&energies, &occupations, 2.0, 2).unwrap();
        assert_eq!(channel.homo_kpoint(), Some(1));
        assert_eq!(channel.lumo_kpoint(), Some(0));
        assert_eq!(channel.gap_is_indirect(), Some(true));
        assert!((channel.gap_hartree.unwrap() - 0.8).abs() < 1.0e-15);
    }

    /// A completely full channel has no LUMO and a completely empty one has no
    /// HOMO; neither is an error, and neither has a gap.
    #[test]
    fn a_saturated_or_empty_channel_has_no_gap() {
        let full = analyze_channel(&[-0.9, -0.5], &[1.0, 1.0], 1.0, 2).unwrap();
        assert_eq!(full.homo_index, Some(1));
        assert_eq!(full.lumo_index, None);
        assert_eq!(full.gap_hartree, None);
        assert_eq!(full.gap_is_indirect(), None);
        let empty = analyze_channel(&[-0.9, -0.5], &[0.0, 0.0], 1.0, 2).unwrap();
        assert_eq!(empty.homo_index, None);
        assert_eq!(empty.lumo_index, Some(0));
        assert_eq!(empty.gap_hartree, None);
    }

    /// The same occupation numbers mean different things in a one-spin channel
    /// and in the spin-summed pair, because the threshold scales with the
    /// capacity.
    #[test]
    fn the_threshold_follows_the_channel_capacity() {
        let energies = [-0.9, -0.5, 0.1];
        let occupations = [1.0, 0.6, 0.0];
        // Capacity 1: 0.6 is above half, so both lower levels are occupied.
        let one_spin = analyze_channel(&energies, &occupations, 1.0, 3).unwrap();
        assert_eq!(one_spin.n_occupied, 2);
        assert_eq!(one_spin.homo_index, Some(1));
        assert_eq!(one_spin.lumo_index, Some(2));
        // Capacity 2: 0.6 is below half, so only the lowest level is occupied.
        let summed = analyze_channel(&energies, &occupations, 2.0, 3).unwrap();
        assert_eq!(summed.n_occupied, 1);
        assert_eq!(summed.homo_index, Some(0));
        assert_eq!(summed.lumo_index, Some(1));
    }

    /// A doublet's singly occupied orbital carries exactly one electron in the
    /// spin-summed channel, which is exactly the threshold. It is the highest
    /// occupied orbital, not the lowest empty one.
    #[test]
    fn a_singly_occupied_orbital_is_the_homo_of_the_spin_summed_channel() {
        let energies = [-0.9, -0.5, -0.2, 0.4];
        let occupations = [2.0, 2.0, 1.0, 0.0];
        let summed = analyze_channel(&energies, &occupations, 2.0, 4).unwrap();
        assert_eq!(summed.n_occupied, 3);
        assert_eq!(summed.homo_index, Some(2));
        assert_eq!(summed.lumo_index, Some(3));
        assert!((summed.gap_hartree.unwrap() - 0.6).abs() < 1.0e-15);
        // One electron in a two-electron level is not an integral occupation
        // of that level, and the report says so.
        assert!(!summed.integral_occupations);
        // The alpha channel holds it fully and the beta channel does not, so
        // the spin-resolved picture is integral on both sides.
        let alpha = analyze_channel(&energies, &[1.0, 1.0, 1.0, 0.0], 1.0, 4).unwrap();
        let beta = analyze_channel(&energies, &[1.0, 1.0, 0.0, 0.0], 1.0, 4).unwrap();
        assert!(alpha.integral_occupations && beta.integral_occupations);
        assert_eq!(alpha.homo_index, Some(2));
        assert_eq!(beta.homo_index, Some(1));
        assert_eq!(beta.lumo_index, Some(2));
    }

    /// A finite-temperature fill lands the same singly occupied orbital a few
    /// parts in 1e9 below one electron. The verdict must not change with the
    /// electronic temperature.
    #[test]
    fn a_singly_occupied_orbital_survives_a_finite_temperature_fill() {
        let energies = [-0.9, -0.2, 0.4];
        for shortfall in [0.0, 1.0e-12, 1.0e-9, 1.0e-7] {
            let occupations = [2.0, 1.0 - shortfall, shortfall];
            let summed = analyze_channel(&energies, &occupations, 2.0, 3).unwrap();
            assert_eq!(summed.homo_index, Some(1), "shortfall {shortfall}");
            assert_eq!(summed.lumo_index, Some(2), "shortfall {shortfall}");
        }
        // Well below half capacity it is empty again, and then the orbital
        // below it is the HOMO.
        let summed = analyze_channel(&energies, &[2.0, 0.9, 0.1], 2.0, 3).unwrap();
        assert_eq!(summed.homo_index, Some(0));
        assert_eq!(summed.lumo_index, Some(1));
    }

    // -----------------------------------------------------------------------
    // Against converged solutions, not synthetic ladders.
    // -----------------------------------------------------------------------

    use crate::electronic::{run_electronic_core, ElectronicOptions};
    use crate::lattice::Lattice;
    use crate::math::{Mat3, Vec3};
    use crate::model::Gfn2PbcModel;
    use crate::params::Gfn2Parameters;
    use crate::system::{Atom, PeriodicSystem, ANGSTROM_TO_BOHR};

    fn atom(z: u8, x: f64, y: f64, z_coord: f64) -> Atom {
        Atom {
            z,
            position: Vec3::new(
                x * ANGSTROM_TO_BOHR,
                y * ANGSTROM_TO_BOHR,
                z_coord * ANGSTROM_TO_BOHR,
            ),
        }
    }

    fn water() -> PeriodicSystem {
        PeriodicSystem::new(
            vec![
                atom(8, 0.0, 0.0, 0.0),
                atom(1, 0.757, 0.586, 0.0),
                atom(1, -0.757, 0.586, 0.0),
            ],
            None,
        )
    }

    fn converge(system: &PeriodicSystem, options: ElectronicOptions) -> crate::ElectronicResult {
        let model = Gfn2PbcModel::new(Gfn2Parameters::bundled_gfn2().unwrap());
        let result = run_electronic_core(system, &model, options).unwrap();
        assert!(result.converged, "fixture SCC must converge");
        result
    }

    /// Water has eight valence electrons in this basis, so four levels are
    /// doubly occupied and the fourth of them is the HOMO. The gap is open and
    /// the Fermi level sits inside it.
    #[test]
    fn water_has_four_doubly_occupied_levels_and_an_open_gap() {
        let result = converge(
            &water(),
            ElectronicOptions {
                charge_tolerance: 1.0e-10,
                ..ElectronicOptions::default()
            },
        );
        let frontier = result.frontier_orbitals().unwrap();
        assert!(!frontier.spin_polarized);
        assert_eq!(frontier.n_kpoints, 1);
        assert_eq!(frontier.n_bands, result.basis.len());
        let total = frontier.total.expect("a closed shell has a summed channel");
        assert_eq!(total.n_occupied, 4, "8 electrons fill 4 levels");
        assert_eq!(total.homo_index, Some(3));
        assert_eq!(total.lumo_index, Some(4));
        assert!(total.integral_occupations);
        let gap = total.gap_hartree.unwrap();
        assert!(gap > 0.1, "water's frontier gap should be wide open, got {gap}");
        // The Fermi level of a gapped system lies between the two.
        assert!(total.homo_energy.unwrap() < result.fermi_level);
        assert!(result.fermi_level < total.lumo_energy.unwrap());
        // Alpha and beta agree exactly on a closed shell, and each holds half.
        assert_eq!(frontier.alpha, frontier.beta);
        assert_eq!(frontier.alpha.n_occupied, 4);
        assert_eq!(frontier.gap_hartree(), total.gap_hartree);
    }

    /// The planar methyl radical has an odd electron count and, unlike the
    /// hydroxyl radical, a non-degenerate singly occupied orbital (the
    /// out-of-plane p function), so the frontier is a clean one-level split
    /// rather than a half-filled degenerate pair.
    ///
    /// On the occupation-only open-shell path the two spins share one set of
    /// orbitals, so the split shows up in the occupations: alpha has one more
    /// occupied level than beta, and the level between them is the same
    /// orbital.
    #[test]
    fn the_methyl_radical_splits_the_frontier_between_the_spin_channels() {
        let r = 1.079;
        let system = PeriodicSystem::new(
            vec![
                atom(6, 0.0, 0.0, 0.0),
                atom(1, r, 0.0, 0.0),
                atom(1, -0.5 * r, 0.75_f64.sqrt() * r, 0.0),
                atom(1, -0.5 * r, -(0.75_f64.sqrt()) * r, 0.0),
            ],
            None,
        );
        let result = converge(
            &system,
            ElectronicOptions {
                charge_tolerance: 1.0e-10,
                unpaired_electrons: Some(1),
                ..ElectronicOptions::default()
            },
        );
        let frontier = result.frontier_orbitals().unwrap();
        assert!(
            !frontier.spin_polarized,
            "occupation-only open shell shares one set of orbital energies"
        );
        assert_eq!(
            frontier.alpha.n_occupied,
            frontier.beta.n_occupied + 1,
            "one unpaired electron"
        );
        // The alpha HOMO is the singly occupied orbital, and it is the beta
        // LUMO: same level, different channel.
        assert_eq!(frontier.alpha.homo_index, frontier.beta.lumo_index);
        assert!(frontier.alpha.integral_occupations && frontier.beta.integral_occupations);
        // The spin-summed channel exists here because the orbitals are shared,
        // and its HOMO is that same singly occupied level.
        let total = frontier.total.expect("shared orbitals give a summed channel");
        assert_eq!(total.homo_index, frontier.alpha.homo_index);
        assert!(
            !total.integral_occupations,
            "one electron in a two-electron level is not an integral occupation"
        );
    }

    /// On a k-point run every k-point contributes `n_bands` levels and the
    /// frontier is taken across all of them.
    #[test]
    fn a_hydrogen_chain_reports_one_band_block_per_k_point() {
        let a = 6.0;
        let lattice = Lattice::new(
            Mat3::from_columns(
                Vec3::new(a, 0.0, 0.0),
                Vec3::new(0.0, 14.0, 0.0),
                Vec3::new(0.0, 0.0, 14.0),
            ),
            [true, true, true],
        )
        .unwrap();
        let system = PeriodicSystem::new(
            vec![
                Atom {
                    z: 1,
                    position: Vec3::zero(),
                },
                Atom {
                    z: 1,
                    position: Vec3::new(1.4, 0.0, 0.0),
                },
            ],
            Some(lattice),
        );
        let result = converge(
            &system,
            ElectronicOptions {
                charge_tolerance: 1.0e-10,
                kpoint_grid: Some([4, 1, 1]),
                ..ElectronicOptions::default()
            },
        );
        let frontier = result.frontier_orbitals().unwrap();
        assert_eq!(frontier.n_bands, result.basis.len());
        assert!(
            frontier.n_kpoints > 1,
            "a 4x1x1 mesh must leave more than one k-point"
        );
        assert_eq!(
            result.alpha_orbital_energies.len(),
            frontier.n_bands * frontier.n_kpoints
        );
        let total = frontier.total.expect("closed shell");
        // Two electrons per cell, one occupied band, so exactly one level per
        // k-point is occupied.
        assert_eq!(total.n_occupied, frontier.n_kpoints);
        assert!(total.gap_hartree.unwrap() > 0.0);
        // Every level index resolves to a k-point inside the mesh.
        for index in [total.homo_index.unwrap(), total.lumo_index.unwrap()] {
            assert!(index / frontier.n_bands < frontier.n_kpoints);
        }
    }

    /// Mismatched lengths and level counts that do not divide by the band
    /// count are refused rather than silently reinterpreted.
    #[test]
    fn malformed_input_is_refused() {
        assert!(analyze_channel(&[-0.5], &[1.0, 1.0], 1.0, 1).is_err());
        assert!(analyze_channel(&[], &[], 1.0, 1).is_err());
        assert!(analyze_channel(&[-0.5, 0.1, 0.3], &[1.0, 0.0, 0.0], 1.0, 2).is_err());
        assert!(analyze_channel(&[-0.5], &[1.0], 1.0, 0).is_err());
        assert!(analyze_channel(&[f64::NAN], &[1.0], 1.0, 1).is_err());
    }
}
