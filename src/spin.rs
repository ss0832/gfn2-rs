// SPDX-License-Identifier: GPL-3.0-or-later
use crate::basis::BasisSet;
use crate::error::{Gfn2Error, Result};
use crate::linalg::Matrix;
use crate::params::AngularMomentum;
use crate::system::symbol_to_z;

const MAX_Z: usize = 86;
const NSHELL_TYPES: usize = 3;

/// Environment variable holding a spin-parameter file path.
pub const SPIN_PARAM_ENV: &str = "GFN2_SPIN_PARAM";

/// The bundled spGFN2-xTB spin-polarization constants.
///
/// Provenance: transcribed verbatim (conversion factor exactly 1.0) from the
/// `tblite` repository (<https://github.com/tblite/tblite>), file
/// `src/tblite/data/spin.f90`, commit
/// `66175172f1e80b899fd67f79128ee27b2be8dafa` (retrieved 2026-08-21). tblite is
/// LGPL-3.0-or-later, which is compatible with this crate's GPL-3.0-or-later
/// license; see `THIRD_PARTY_NOTICES.md`. Method reference: H. Neugebauer,
/// B. Baedorf, S. Ehlert, A. Hansen, S. Grimme, J. Comput. Chem. 44, 2120
/// (2023), DOI 10.1002/jcc.27185. The full provenance, unit argument, and
/// format description live in the header of `data/param_spin_gfn2.txt`.
///
/// Upstream notice (verbatim, `src/tblite/data/spin.f90`; see `NOTICE` § 2
/// and `LICENSES/LGPL-3.0-or-later.txt`):
///
/// ```text
/// ! This file is part of tblite.
/// ! SPDX-Identifier: LGPL-3.0-or-later
/// !
/// ! tblite is free software: you can redistribute it and/or modify it under
/// ! the terms of the GNU Lesser General Public License as published by
/// ! the Free Software Foundation, either version 3 of the License, or
/// ! (at your option) any later version.
/// !
/// ! tblite is distributed in the hope that it will be useful,
/// ! but WITHOUT ANY WARRANTY; without even the implied warranty of
/// ! MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
/// ! GNU Lesser General Public License for more details.
/// !
/// ! You should have received a copy of the GNU Lesser General Public License
/// ! along with tblite.  If not, see <https://www.gnu.org/licenses/>.
/// ```
pub const BUNDLED_SPIN_GFN2_PARAM_TEXT: &str = include_str!("../data/param_spin_gfn2.txt");

/// Where a spin-parameter set was resolved from. See [`resolve_spin_param_source`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SpinParamSource {
    /// An explicitly supplied path (e.g. CLI `--spin-param` or a Python kwarg).
    Explicit(String),
    /// The path taken from the `GFN2_SPIN_PARAM` environment variable.
    Environment(String),
    /// The constants bundled into the binary ([`BUNDLED_SPIN_GFN2_PARAM_TEXT`]).
    Bundled,
}

impl SpinParamSource {
    pub fn describe(&self) -> String {
        match self {
            Self::Explicit(path) => format!("explicit path `{path}`"),
            Self::Environment(path) => format!("{SPIN_PARAM_ENV} path `{path}`"),
            Self::Bundled => {
                "bundled param_spin_gfn2.txt (tblite spin.f90, 6617517)".to_string()
            }
        }
    }
}

/// Resolve which spin-parameter source to use: an explicit path wins, then the
/// `GFN2_SPIN_PARAM` environment variable, then the bundled constants.
pub fn resolve_spin_param_source(explicit: Option<&str>) -> SpinParamSource {
    if let Some(path) = explicit {
        let trimmed = path.trim();
        if !trimmed.is_empty() {
            return SpinParamSource::Explicit(trimmed.to_string());
        }
    }
    match std::env::var(SPIN_PARAM_ENV) {
        Ok(path) if !path.trim().is_empty() => SpinParamSource::Environment(path.trim().to_string()),
        _ => SpinParamSource::Bundled,
    }
}

/// Spin-polarization constants W^A_{ll'} in Hartree.
///
/// Since v0.5.0 these constants **are** bundled with the crate (they were
/// deliberately not embedded before): `data/param_spin_gfn2.txt` carries the
/// spGFN2-xTB table transcribed from tblite with full provenance in its header,
/// and [`SpinPolarizationParameters::load`] resolves
/// explicit path > `GFN2_SPIN_PARAM` > bundled, exactly mirroring
/// [`crate::params::Gfn2Parameters::load`]. `--spin-param` / `spin_param_path`
/// still work and take precedence, so a user-supplied table always wins.
///
/// The matrix is stored symmetrically for s, p, and d shells.
#[derive(Clone, Copy, Debug)]
pub struct SpinPolarizationParameters {
    values: [[[f64; NSHELL_TYPES]; NSHELL_TYPES]; MAX_Z + 1],
    present: [[[bool; NSHELL_TYPES]; NSHELL_TYPES]; MAX_Z + 1],
}

impl Default for SpinPolarizationParameters {
    fn default() -> Self {
        Self {
            values: [[[0.0; NSHELL_TYPES]; NSHELL_TYPES]; MAX_Z + 1],
            present: [[[false; NSHELL_TYPES]; NSHELL_TYPES]; MAX_Z + 1],
        }
    }
}

impl SpinPolarizationParameters {
    pub fn set(&mut self, z: u8, angular: AngularMomentum, value_hartree: f64) -> Result<()> {
        self.set_pair(z, angular, angular, value_hartree)
    }

    pub fn set_pair(
        &mut self,
        z: u8,
        lhs: AngularMomentum,
        rhs: AngularMomentum,
        value_hartree: f64,
    ) -> Result<()> {
        let i = angular_index(lhs)?;
        let j = angular_index(rhs)?;
        let zidx = z as usize;
        if zidx == 0 || zidx > MAX_Z {
            return Err(Gfn2Error::InvalidInput(format!(
                "spin-polarization parameter Z={z} is outside supported range 1..={MAX_Z}"
            )));
        }
        if !value_hartree.is_finite() {
            return Err(Gfn2Error::InvalidInput(format!(
                "non-finite spin-polarization parameter for Z={z} {lhs:?}-{rhs:?}"
            )));
        }
        self.values[zidx][i][j] = value_hartree;
        self.values[zidx][j][i] = value_hartree;
        self.present[zidx][i][j] = true;
        self.present[zidx][j][i] = true;
        Ok(())
    }

    pub fn get(&self, z: u8, angular: AngularMomentum) -> Result<f64> {
        self.get_pair(z, angular, angular)
    }

    pub fn get_pair(&self, z: u8, lhs: AngularMomentum, rhs: AngularMomentum) -> Result<f64> {
        let i = angular_index(lhs)?;
        let j = angular_index(rhs)?;
        let zidx = z as usize;
        if zidx == 0 || zidx > MAX_Z || !self.present[zidx][i][j] {
            return Err(Gfn2Error::InvalidInput(format!(
                "missing spin-polarization parameter for Z={z} {lhs:?}-{rhs:?}; the bundled table covers Z=1..={MAX_Z}, so supply the missing entry with --spin-param"
            )));
        }
        Ok(self.values[zidx][i][j])
    }

    pub fn require_basis_coverage(&self, basis: &BasisSet) -> Result<()> {
        let mut atom_shells: Vec<Vec<AngularMomentum>> =
            vec![Vec::new(); basis.reference_electrons.len()];
        for shell in &basis.shells {
            let list = &mut atom_shells[shell.atom_index];
            if !list.contains(&shell.angular) {
                list.push(shell.angular);
            }
        }
        for (atom_index, shells) in atom_shells.iter().enumerate() {
            if shells.is_empty() {
                continue;
            }
            let z = basis
                .shells
                .iter()
                .find(|sh| sh.atom_index == atom_index)
                .map(|sh| sh.z)
                .unwrap_or(0);
            for &li in shells {
                for &lj in shells {
                    self.get_pair(z, li, lj)?;
                }
            }
        }
        Ok(())
    }

    pub fn from_file(path: &str) -> Result<Self> {
        let text = std::fs::read_to_string(path)?;
        Self::from_str(&text)
    }

    /// Parse the spin constants bundled into the binary
    /// ([`BUNDLED_SPIN_GFN2_PARAM_TEXT`]; tblite `spin.f90`, commit `6617517`).
    pub fn bundled_spin_gfn2() -> Result<Self> {
        Self::from_str(BUNDLED_SPIN_GFN2_PARAM_TEXT)
    }

    /// Load spin constants with the standard resolution order:
    /// explicit path > `GFN2_SPIN_PARAM` environment variable > bundled table.
    pub fn load(explicit: Option<&str>) -> Result<Self> {
        match resolve_spin_param_source(explicit) {
            SpinParamSource::Explicit(path) | SpinParamSource::Environment(path) => {
                Self::from_file(&path)
            }
            SpinParamSource::Bundled => Self::bundled_spin_gfn2(),
        }
    }

    /// Parse spin-polarization constants.
    ///
    /// Supported line formats are:
    ///
    /// * `Element shell value`, where `shell` can be `s`, `p`, `d`, `ss`, `sp`,
    ///   `ps`, `pp`, `sd`, `ds`, `pd`, `dp`, or `dd`.
    /// * `Element s p d` for diagonal constants only. This is a shorthand and
    ///   will fail coverage checks for multi-shell atoms unless off-diagonal
    ///   constants are supplied elsewhere.
    /// * `Element ss sp pp sd pd dd` for the packed symmetric matrix.
    /// * `Element ss sp sd ps pp pd ds dp dd` for the full row-major 3x3 matrix.
    pub fn from_str(text: &str) -> Result<Self> {
        let mut out = Self::default();
        for (line_no, raw) in text.lines().enumerate() {
            let mut line = raw.trim().to_string();
            if let Some(pos) = line.find('#') {
                line.truncate(pos);
            }
            if let Some(pos) = line.find('!') {
                line.truncate(pos);
            }
            let toks: Vec<&str> = line.split_whitespace().collect();
            if toks.is_empty() {
                continue;
            }
            let z = symbol_to_z(toks[0]).ok_or_else(|| Gfn2Error::Parse {
                line: line_no + 1,
                message: format!("invalid element in spin parameter file: {}", toks[0]),
            })?;
            match toks.len() {
                3 => {
                    let (li, lj) = parse_shell_pair(toks[1], line_no + 1)?;
                    if let Some(value) = parse_spin_value(toks[2], line_no + 1)? {
                        out.set_pair(z, li, lj, value)?;
                    }
                }
                4 => {
                    let shells = [AngularMomentum::S, AngularMomentum::P, AngularMomentum::D];
                    for (i, l) in shells.iter().enumerate() {
                        if let Some(value) = parse_spin_value(toks[i + 1], line_no + 1)? {
                            out.set_pair(z, *l, *l, value)?;
                        }
                    }
                }
                7 => {
                    let entries = [
                        (AngularMomentum::S, AngularMomentum::S, toks[1]),
                        (AngularMomentum::S, AngularMomentum::P, toks[2]),
                        (AngularMomentum::P, AngularMomentum::P, toks[3]),
                        (AngularMomentum::S, AngularMomentum::D, toks[4]),
                        (AngularMomentum::P, AngularMomentum::D, toks[5]),
                        (AngularMomentum::D, AngularMomentum::D, toks[6]),
                    ];
                    for (li, lj, tok) in entries {
                        if let Some(value) = parse_spin_value(tok, line_no + 1)? { out.set_pair(z, li, lj, value)?; }
                    }
                }
                10 => {
                    let shells = [AngularMomentum::S, AngularMomentum::P, AngularMomentum::D];
                    let mut vals = [[None; NSHELL_TYPES]; NSHELL_TYPES];
                    let mut k = 1usize;
                    for i in 0..NSHELL_TYPES {
                        for j in 0..NSHELL_TYPES {
                            vals[i][j] = parse_spin_value(toks[k], line_no + 1)?;
                            k += 1;
                        }
                    }
                    for i in 0..NSHELL_TYPES {
                        if let Some(value) = vals[i][i] { out.set_pair(z, shells[i], shells[i], value)?; }
                    }
                    for i in 0..NSHELL_TYPES {
                        for j in (i + 1)..NSHELL_TYPES {
                            match (vals[i][j], vals[j][i]) {
                                (Some(a), Some(b)) if (a - b).abs() > 1.0e-12 => {
                                    return Err(Gfn2Error::Parse {
                                        line: line_no + 1,
                                        message: format!("spin-polarization matrix for Z={z} is not symmetric for {:?}-{:?}: {a} vs {b}", shells[i], shells[j]),
                                    });
                                }
                                (Some(a), Some(_)) | (Some(a), None) | (None, Some(a)) => out.set_pair(z, shells[i], shells[j], a)?,
                                (None, None) => {}
                            }
                        }
                    }
                }
                _ => return Err(Gfn2Error::Parse {
                    line: line_no + 1,
                    message: "spin parameter line must be 'Element shell value', 'Element s p d', 'Element ss sp pp sd pd dd', or 'Element ss sp sd ps pp pd ds dp dd'".to_string(),
                }),
            }
        }
        Ok(out)
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct SpinPolarizationOptions {
    pub enabled: bool,
    pub parameters: SpinPolarizationParameters,
}

#[derive(Clone, Debug)]
pub struct SpinPolarizationState {
    pub shell_magnetizations: Vec<f64>,
    pub shell_potentials: Vec<f64>,
    pub energy: f64,
}

pub fn shell_magnetizations_from_spin_density(
    basis: &BasisSet,
    overlap: &Matrix,
    spin_density: &Matrix,
) -> Result<Vec<f64>> {
    if overlap.rows() != basis.len()
        || overlap.cols() != basis.len()
        || spin_density.rows() != basis.len()
        || spin_density.cols() != basis.len()
    {
        return Err(Gfn2Error::InvalidInput(
            "spin-density Mulliken analysis shape mismatch".to_string(),
        ));
    }
    let mut out = vec![0.0; basis.shells.len()];
    let n = basis.len();
    for mu in 0..n {
        let shell = basis.aos[mu].shell_index;
        let mut pop = 0.0;
        for nu in 0..n {
            pop += spin_density[(mu, nu)] * overlap[(mu, nu)];
        }
        out[shell] += pop;
    }
    Ok(out)
}

pub fn spin_polarization_state(
    basis: &BasisSet,
    params: &SpinPolarizationParameters,
    shell_magnetizations: &[f64],
) -> Result<SpinPolarizationState> {
    if shell_magnetizations.len() != basis.shells.len() {
        return Err(Gfn2Error::InvalidInput(
            "spin-polarization shell vector length mismatch".to_string(),
        ));
    }
    let mut potentials = vec![0.0; basis.shells.len()];
    let mut energy = 0.0;
    let mut shells_by_atom: Vec<Vec<usize>> = vec![Vec::new(); basis.reference_electrons.len()];
    for (idx, shell) in basis.shells.iter().enumerate() {
        if shell.atom_index < shells_by_atom.len() {
            shells_by_atom[shell.atom_index].push(idx);
        }
    }
    for shell_indices in &shells_by_atom {
        for &a in shell_indices {
            let shell_a = &basis.shells[a];
            for &b in shell_indices {
                let shell_b = &basis.shells[b];
                let w = params.get_pair(shell_a.z, shell_a.angular, shell_b.angular)?;
                potentials[a] += w * shell_magnetizations[b];
                energy += 0.5 * w * shell_magnetizations[a] * shell_magnetizations[b];
            }
        }
    }
    Ok(SpinPolarizationState {
        shell_magnetizations: shell_magnetizations.to_vec(),
        shell_potentials: potentials,
        energy,
    })
}

pub fn apply_spin_polarization_fock(
    basis: &BasisSet,
    overlap: &Matrix,
    common_fock: &Matrix,
    shell_potentials: &[f64],
) -> Result<(Matrix, Matrix)> {
    if common_fock.rows() != basis.len()
        || common_fock.cols() != basis.len()
        || overlap.rows() != basis.len()
        || overlap.cols() != basis.len()
    {
        return Err(Gfn2Error::InvalidInput(
            "spin-polarization Fock shape mismatch".to_string(),
        ));
    }
    if shell_potentials.len() != basis.shells.len() {
        return Err(Gfn2Error::InvalidInput(
            "spin-polarization potential vector length mismatch".to_string(),
        ));
    }
    let mut alpha = common_fock.clone();
    let mut beta = common_fock.clone();
    let n = basis.len();
    for mu in 0..n {
        let p_mu = shell_potentials[basis.aos[mu].shell_index];
        for nu in mu..n {
            let p_nu = shell_potentials[basis.aos[nu].shell_index];
            let shift = 0.5 * (p_mu + p_nu) * overlap[(mu, nu)];
            alpha[(mu, nu)] += shift;
            beta[(mu, nu)] -= shift;
            if mu != nu {
                alpha[(nu, mu)] = alpha[(mu, nu)];
                beta[(nu, mu)] = beta[(mu, nu)];
            }
        }
    }
    Ok((alpha, beta))
}

fn angular_index(l: AngularMomentum) -> Result<usize> {
    match l {
        AngularMomentum::S => Ok(0),
        AngularMomentum::P => Ok(1),
        AngularMomentum::D => Ok(2),
        other => Err(Gfn2Error::InvalidInput(format!("spin-polarization parameters for {other:?} shells are not supported by the GFN2 minimal basis path"))),
    }
}

fn parse_shell_pair(tok: &str, line: usize) -> Result<(AngularMomentum, AngularMomentum)> {
    let lower = tok.to_ascii_lowercase();
    let chars: Vec<char> = lower.chars().collect();
    match chars.len() {
        1 => {
            let l = parse_l(&lower, line)?;
            Ok((l, l))
        }
        2 => {
            let li = AngularMomentum::from_char(chars[0]).ok_or_else(|| Gfn2Error::Parse {
                line,
                message: format!("invalid angular momentum token in spin parameter file: {tok}"),
            })?;
            let lj = AngularMomentum::from_char(chars[1]).ok_or_else(|| Gfn2Error::Parse {
                line,
                message: format!("invalid angular momentum token in spin parameter file: {tok}"),
            })?;
            angular_index(li)?;
            angular_index(lj)?;
            Ok((li, lj))
        }
        _ => Err(Gfn2Error::Parse {
            line,
            message: format!("invalid shell-pair token in spin parameter file: {tok}"),
        }),
    }
}

fn parse_l(tok: &str, line: usize) -> Result<AngularMomentum> {
    match tok.to_ascii_lowercase().as_str() {
        "s" | "0" => Ok(AngularMomentum::S),
        "p" | "1" => Ok(AngularMomentum::P),
        "d" | "2" => Ok(AngularMomentum::D),
        _ => Err(Gfn2Error::Parse {
            line,
            message: format!("invalid angular momentum token in spin parameter file: {tok}"),
        }),
    }
}

fn parse_spin_value(tok: &str, line: usize) -> Result<Option<f64>> {
    let lower = tok.to_ascii_lowercase();
    if matches!(lower.as_str(), "-" | "x" | "na" | "nan" | "none") {
        return Ok(None);
    }
    tok.parse::<f64>().map(Some).map_err(|_| Gfn2Error::Parse {
        line,
        message: format!("invalid spin-polarization value: {tok}"),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::electronic::{run_electronic_core, ElectronicOptions};
    use crate::lattice::Lattice;
    use crate::math::{Mat3, Vec3};
    use crate::model::Gfn2PbcModel;
    use crate::native_gradient::{native_analytic_gradient, NativeAnalyticGradientOptions};
    use crate::params::Gfn2Parameters;
    use crate::system::{Atom, PeriodicSystem, ANGSTROM_TO_BOHR as B};

    /// THE spin virial acceptance, against the oracle it actually
    /// differentiates: `E_spin = 1/2 m^T W m` at FROZEN spin density with only
    /// the overlap re-evaluated under strain. (The FD of the CONVERGED
    /// `spin_polarization_energy` component is deliberately NOT the oracle —
    /// it carries the density response, which cancels only in the total
    /// energy.) This is the test that caught the missing division by the cell
    /// volume: the raw walker accumulates the virial, the caller adds a
    /// stress, and the two differ by exactly `V = 729 bohr^3` here.
    #[test]
    fn spin_polarization_virial_matches_frozen_density_strain_fd() {
        let a = 9.0_f64;
        let lattice = Lattice::new(
            Mat3::from_columns(
                Vec3::new(a, 0.0, 0.0),
                Vec3::new(0.0, a, 0.0),
                Vec3::new(0.0, 0.0, a),
            ),
            [true, true, true],
        )
        .unwrap();
        let system = PeriodicSystem::new(
            vec![
                Atom {
                    z: 7,
                    position: Vec3::new(0.0, 0.0, 0.0),
                },
                Atom {
                    z: 8,
                    position: Vec3::new(1.19 * B, 0.0, 0.0),
                },
                Atom {
                    z: 8,
                    position: Vec3::new(-0.60 * B, 1.03 * B, 0.0),
                },
            ],
            Some(lattice),
        );
        let model = Gfn2PbcModel::new(Gfn2Parameters::bundled_gfn2().unwrap());
        let mut options = ElectronicOptions::default();
        options.unpaired_electrons = Some(1);
        options.charge_tolerance = 1.0e-11;
        options.integral_cutoff = 16.0;
        options.spin_polarization = SpinPolarizationOptions {
            enabled: true,
            parameters: SpinPolarizationParameters::bundled_spin_gfn2().unwrap(),
        };
        let electronic = run_electronic_core(&system, &model, options.clone()).unwrap();
        assert!(electronic.spin_polarization_energy != 0.0);
        let (_, analytic) = crate::native_gradient::spin_polarization_pulay_gradient_stress(
            &system,
            &electronic,
            &options.spin_polarization.parameters,
            model.cutoffs.integral,
            true,
        )
        .unwrap();
        let volume = system.lattice.as_ref().unwrap().volume();
        let spin_density = electronic.spin_density.as_ref().unwrap().clone();
        let strained = |i: usize, j: usize, h: f64| -> PeriodicSystem {
            let strain = |v: Vec3| -> Vec3 {
                let mut arr = v.to_array();
                arr[j] += h * v.to_array()[i];
                Vec3::new(arr[0], arr[1], arr[2])
            };
            let lat = system.lattice.as_ref().unwrap();
            PeriodicSystem::new(
                system
                    .atoms
                    .iter()
                    .map(|at| Atom {
                        z: at.z,
                        position: strain(at.position),
                    })
                    .collect(),
                Some(
                    Lattice::new(
                        Mat3::from_columns(
                            strain(lat.cell.col[0]),
                            strain(lat.cell.col[1]),
                            strain(lat.cell.col[2]),
                        ),
                        lat.periodic,
                    )
                    .unwrap(),
                ),
            )
        };
        // E_spin with the spin density frozen and only the overlap moving.
        let frozen_spin_energy = |sys: &PeriodicSystem| -> f64 {
            let basis =
                crate::basis::BasisSet::build(sys, &model.params, Default::default()).unwrap();
            let pairs = crate::electronic::precompute_ao_image_integral_pairs(
                sys,
                &model.params,
                &basis,
                crate::integrals::IntegralOptions {
                    cutoff: options.integral_cutoff,
                    screening_threshold: 0.0,
                },
            )
            .unwrap();
            let ints =
                crate::electronic::integral_matrices_from_image_pairs(basis.len(), &pairs);
            let nshell = basis.shells.len();
            let mut m = vec![0.0_f64; nshell];
            for mu in 0..basis.len() {
                let sh = basis.aos[mu].shell_index;
                for nu in 0..basis.len() {
                    m[sh] += spin_density[(mu, nu)] * ints.overlap[(mu, nu)];
                }
            }
            let kernel =
                crate::cphf::spin_shell_kernel(&basis, &options.spin_polarization.parameters)
                    .unwrap();
            let mut e = 0.0;
            for x in 0..nshell {
                for y in 0..nshell {
                    e += 0.5 * m[x] * kernel[(x, y)] * m[y];
                }
            }
            e
        };
        // The frozen functional must reproduce the converged spin energy at
        // the reference point, or it is differentiating the wrong object.
        assert!(
            (frozen_spin_energy(&system) - electronic.spin_polarization_energy).abs() < 1.0e-12
        );
        let h = 1.0e-4;
        let mut max_rel = 0.0_f64;
        for (i, j) in [(0usize, 0usize), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)] {
            let fd = (frozen_spin_energy(&strained(i, j, h))
                - frozen_spin_energy(&strained(i, j, -h)))
                / (2.0 * h * volume);
            let rel = (analytic[i][j] - fd).abs() / fd.abs().max(1.0e-9);
            println!(
                "spin virial[{i}][{j}]: analytic {:.9e} vs frozen-density FD {fd:.9e}",
                analytic[i][j]
            );
            max_rel = max_rel.max(rel);
        }
        assert!(
            max_rel < 1.0e-5,
            "spin virial vs frozen-density strain FD: max relative deviation {max_rel:.3e}"
        );
    }

    /// The TOTAL spin-polarized stress against the strain FD of the total
    /// energy. The residual here is set by the periodic stress machinery and
    /// the FD/SCC noise of this fixture, NOT by the spin term: the same
    /// fixture with spin polarization OFF lands on the same ~1.2e-6, which
    /// this test asserts explicitly so a future spin-term regression cannot
    /// hide inside the tolerance.
    #[test]
    fn spin_polarized_stress_matches_strain_fd() {
        let a = 9.0_f64;
        let lattice = Lattice::new(
            Mat3::from_columns(
                Vec3::new(a, 0.0, 0.0),
                Vec3::new(0.0, a, 0.0),
                Vec3::new(0.0, 0.0, a),
            ),
            [true, true, true],
        )
        .unwrap();
        // NO2 radical (one unpaired electron) in a cell: a genuinely
        // spin-polarized periodic reference.
        let system = PeriodicSystem::new(
            vec![
                Atom {
                    z: 7,
                    position: Vec3::new(0.0, 0.0, 0.0),
                },
                Atom {
                    z: 8,
                    position: Vec3::new(1.19 * B, 0.0, 0.0),
                },
                Atom {
                    z: 8,
                    position: Vec3::new(-0.60 * B, 1.03 * B, 0.0),
                },
            ],
            Some(lattice),
        );
        let model = Gfn2PbcModel::new(Gfn2Parameters::bundled_gfn2().unwrap());
        let mut options = ElectronicOptions::default();
        options.unpaired_electrons = Some(1);
        options.charge_tolerance = 1.0e-11;
        options.integral_cutoff = 16.0;
        options.spin_polarization = SpinPolarizationOptions {
            enabled: true,
            parameters: SpinPolarizationParameters::bundled_spin_gfn2().unwrap(),
        };
        let grad_options = NativeAnalyticGradientOptions {
            electronic: options.clone(),
            include_repulsion: true,
            include_scc: true,
            include_d4: true,
            include_aes: true,
            scf_tolerance_cap: 1.0e-11,
            compute_stress: true,
        };
        let analytic = native_analytic_gradient(&system, &model, grad_options).unwrap();
        assert!(
            analytic.electronic_result.spin_polarization_energy != 0.0,
            "the fixture must be spin-polarized"
        );
        let volume = system.lattice.as_ref().unwrap().volume();
        let strained = |i: usize, j: usize, h: f64| -> PeriodicSystem {
            let strain = |v: Vec3| -> Vec3 {
                let mut arr = v.to_array();
                arr[j] += h * v.to_array()[i];
                Vec3::new(arr[0], arr[1], arr[2])
            };
            let lat = system.lattice.as_ref().unwrap();
            let cell = Mat3::from_columns(
                strain(lat.cell.col[0]),
                strain(lat.cell.col[1]),
                strain(lat.cell.col[2]),
            );
            PeriodicSystem::new(
                system
                    .atoms
                    .iter()
                    .map(|at| Atom {
                        z: at.z,
                        position: strain(at.position),
                    })
                    .collect(),
                Some(Lattice::new(cell, lat.periodic).unwrap()),
            )
        };
        let energy_of = |sys: &PeriodicSystem| -> f64 {
            let mut o = options.clone();
            o.initial_atomic_charges =
                Some(analytic.electronic_result.atomic_charges.clone());
            o.initial_shell_charges = Some(analytic.electronic_result.shell_charges.clone());
            run_electronic_core(sys, &model, o).unwrap().total_energy
        };
        let h = 1.0e-4;
        let mut max_diff = 0.0_f64;
        for (i, j) in [(0usize, 0usize), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)] {
            let plus = energy_of(&strained(i, j, h));
            let minus = energy_of(&strained(i, j, -h));
            let fd = (plus - minus) / (2.0 * h * volume);
            let diff = (analytic.stress[i][j] - fd).abs();
            println!(
                "spin-polarized stress[{i}][{j}]: analytic {:.9e} vs strain FD {fd:.9e} \
                 (diff {diff:.2e})",
                analytic.stress[i][j]
            );
            max_diff = max_diff.max(diff);
        }
        // The same fixture WITHOUT spin polarization, to show the residual is
        // the machinery's, not the spin virial's.
        let mut plain_options = options.clone();
        plain_options.spin_polarization = SpinPolarizationOptions::default();
        let plain = native_analytic_gradient(
            &system,
            &model,
            NativeAnalyticGradientOptions {
                electronic: plain_options.clone(),
                include_repulsion: true,
                include_scc: true,
                include_d4: true,
                include_aes: true,
                scf_tolerance_cap: 1.0e-11,
                compute_stress: true,
            },
        )
        .unwrap();
        assert_eq!(plain.electronic_result.spin_polarization_energy, 0.0);
        let plain_energy_of = |sys: &PeriodicSystem| -> f64 {
            let mut o = plain_options.clone();
            o.initial_atomic_charges = Some(plain.electronic_result.atomic_charges.clone());
            o.initial_shell_charges = Some(plain.electronic_result.shell_charges.clone());
            run_electronic_core(sys, &model, o).unwrap().total_energy
        };
        let mut plain_diff = 0.0_f64;
        for (i, j) in [(0usize, 0usize), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)] {
            let fd = (plain_energy_of(&strained(i, j, h)) - plain_energy_of(&strained(i, j, -h)))
                / (2.0 * h * volume);
            plain_diff = plain_diff.max((plain.stress[i][j] - fd).abs());
        }
        println!(
            "spin-polarized stress residual {max_diff:.3e} vs spin-OFF baseline \
             {plain_diff:.3e} (same fixture, same FD protocol)"
        );
        assert!(
            max_diff < 3.0e-6,
            "spin-polarized stress vs strain FD: {max_diff:.3e} Eh/bohr^3"
        );
        // Turning spin polarization on must not make the stress WORSE than
        // the baseline: the spin virial is exact (see the frozen-density test
        // above), so any real regression in it would break this ratio.
        assert!(
            max_diff < 2.0 * plain_diff.max(1.0e-9),
            "spin polarization degraded the stress: {max_diff:.3e} vs baseline \
             {plain_diff:.3e}"
        );
    }

    #[test]
    fn bundled_spin_constants_parse_and_cover_h_to_rn() {
        let params = SpinPolarizationParameters::bundled_spin_gfn2().unwrap();
        for z in 1..=86u8 {
            for li in [AngularMomentum::S, AngularMomentum::P, AngularMomentum::D] {
                for lj in [AngularMomentum::S, AngularMomentum::P, AngularMomentum::D] {
                    assert!(
                        params.get_pair(z, li, lj).is_ok(),
                        "missing bundled spin constant for Z={z} {li:?}-{lj:?}"
                    );
                }
            }
        }

        // H, C, N, O s/p blocks must all be present (the light-element cases the
        // spin-polarized SCC exercises first).
        for z in [1u8, 6, 7, 8] {
            assert!(params.get(z, AngularMomentum::S).is_ok());
            assert!(params.get(z, AngularMomentum::P).is_ok());
            assert!(params
                .get_pair(z, AngularMomentum::S, AngularMomentum::P)
                .is_ok());
        }

        // Spot-checks transcribed from tblite src/tblite/data/spin.f90 at commit
        // 66175172f1e80b899fd67f79128ee27b2be8dafa (columns: ss, sp, pp, sd, pd, dd).
        //
        // line 40: -0.0716250_wp, 0.0000000_wp, ... (Z=1, H)
        assert_eq!(params.get(1, AngularMomentum::S).unwrap(), -0.0716250);
        // line 45: -0.0305000_wp,-0.0250250_wp,-0.0226750_wp, ... (Z=6, C)
        assert_eq!(params.get(6, AngularMomentum::S).unwrap(), -0.0305000);
        assert_eq!(
            params
                .get_pair(6, AngularMomentum::S, AngularMomentum::P)
                .unwrap(),
            -0.0250250
        );
        assert_eq!(params.get(6, AngularMomentum::P).unwrap(), -0.0226750);
        // line 47: -0.0350750_wp,-0.0295380_wp,-0.0278500_wp, ... (Z=8, O)
        assert_eq!(params.get(8, AngularMomentum::S).unwrap(), -0.0350750);
        assert_eq!(params.get(8, AngularMomentum::P).unwrap(), -0.0278500);
        // line 65: -0.0154000_wp,-0.0120250_wp,-0.0177500_wp,-0.0032880_wp,
        //          -0.0011630_wp,-0.0171250_wp (Z=26, Fe) - a d-block row.
        assert_eq!(params.get(26, AngularMomentum::D).unwrap(), -0.0171250);
        assert_eq!(
            params
                .get_pair(26, AngularMomentum::P, AngularMomentum::D)
                .unwrap(),
            -0.0011630
        );

        // The matrix is symmetric by construction.
        assert_eq!(
            params
                .get_pair(26, AngularMomentum::D, AngularMomentum::P)
                .unwrap(),
            params
                .get_pair(26, AngularMomentum::P, AngularMomentum::D)
                .unwrap()
        );
    }

    #[test]
    fn load_falls_back_to_the_bundled_spin_constants() {
        // A blank explicit path must not resolve; the env var wins when set.
        match resolve_spin_param_source(Some("  ")) {
            SpinParamSource::Bundled => {
                let params = SpinPolarizationParameters::load(Some("  ")).unwrap();
                assert_eq!(params.get(1, AngularMomentum::S).unwrap(), -0.0716250);
            }
            SpinParamSource::Environment(path) => {
                // Dev machines may still set GFN2_SPIN_PARAM; the env path must win.
                assert!(!path.trim().is_empty());
            }
            SpinParamSource::Explicit(_) => panic!("blank explicit path must not resolve"),
        }
    }

    /// H2O+ (charge +1, uhf 1) must converge on the spin-polarized SCC path with
    /// nothing but the bundled constants, and pick up a non-zero spin energy.
    #[test]
    fn h2o_cation_spin_polarized_scc_runs_with_bundled_constants() {
        let system = PeriodicSystem::new(
            vec![
                Atom {
                    z: 8,
                    position: Vec3::new(0.0, -0.0024138852 * B, 0.0),
                },
                Atom {
                    z: 1,
                    position: Vec3::new(0.7620624543 * B, 0.5872069426 * B, 0.0),
                },
                Atom {
                    z: 1,
                    position: Vec3::new(-0.7620624543 * B, 0.5872069426 * B, 0.0),
                },
            ],
            None,
        );
        let model = Gfn2PbcModel::new(Gfn2Parameters::bundled_gfn2().unwrap());

        let mut options = ElectronicOptions {
            charge: 1.0,
            unpaired_electrons: Some(1),
            max_scf: 300,
            charge_tolerance: 1.0e-8,
            ..Default::default()
        };
        options.spin_polarization = SpinPolarizationOptions {
            enabled: true,
            parameters: SpinPolarizationParameters::bundled_spin_gfn2().unwrap(),
        };

        let result = run_electronic_core(&system, &model, options).unwrap();
        assert!(result.converged, "spin-polarized SCC did not converge");
        assert!(
            result.spin_polarization_energy != 0.0,
            "spin-polarization energy is exactly zero: {}",
            result.spin_polarization_energy
        );
        // The spin term is stabilizing and small compared with the total energy.
        assert!(
            result.spin_polarization_energy < 0.0
                && result.spin_polarization_energy > -1.0,
            "implausible spin-polarization energy {}",
            result.spin_polarization_energy
        );
        assert!(result.total_energy.is_finite());
    }
}
