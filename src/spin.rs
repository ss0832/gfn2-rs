// SPDX-License-Identifier: GPL-3.0-or-later
use crate::basis::BasisSet;
use crate::error::{Gfn2Error, Result};
use crate::linalg::Matrix;
use crate::params::AngularMomentum;
use crate::system::symbol_to_z;

const MAX_Z: usize = 86;
const NSHELL_TYPES: usize = 3;

/// Spin-polarization constants W^A_{ll'} in Hartree.
///
/// These constants are intentionally not embedded in the crate. They are not part
/// of `param_gfn2-xtb.txt` and are therefore supplied explicitly with
/// `--spin-param`. The matrix is stored symmetrically for s, p, and d shells.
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
                "missing spin-polarization parameter for Z={z} {lhs:?}-{rhs:?}; provide it with --spin-param instead of relying on hidden constants"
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
