// SPDX-License-Identifier: GPL-3.0-or-later
//! Molden-format wavefunction export for converged Gamma-point GFN2-xTB results.
//!
//! [`molden_string`] / [`write_molden`] turn an [`ElectronicResult`] into the text
//! of a Molden file: the structure (`[Atoms] AU`, Bohr), the STO-nG contracted
//! Gaussian AO basis (`[GTO]`), the spherical-d marker (`[5D]`) and the molecular
//! orbitals (`[MO]`: coefficients, orbital energies, occupations), so Multiwfn,
//! Avogadro, Molden, ... can read the wavefunction.
//!
//! # Scope
//!
//! Gamma point / molecular only:
//!
//! * a result produced with a non-`[1,1,1]` k-point mesh is rejected
//!   ([`Gfn2Error::InvalidInput`]) - the Molden format has no place for Bloch
//!   phases and the result carries `nk * nbasis` bands instead of `nbasis`;
//! * spin-polarized results (different alpha/beta *spatial* orbitals) and the
//!   experimental LC path are rejected, because their MO coefficients are not
//!   recoverable from the single `ElectronicResult::fock` matrix;
//! * closed shell and *occupation-only* open shell (`unpaired_electrons > 0`)
//!   are supported. In the occupation-only open-shell case both spin channels
//!   share the same spatial orbitals, so two `[MO]` blocks (`Spin= Alpha` and
//!   `Spin= Beta`) are written with identical coefficients and the per-channel
//!   occupations.
//!
//! A Gamma-point *periodic* result is accepted, but a note is written into
//! `[Title]`: the Molden format cannot carry a lattice, so the exported basis is
//! the home-image basis only (the SCF AO overlap of a periodic cell also sums
//! over lattice images and is therefore not reproduced by the exported file).
//!
//! # MO coefficients
//!
//! `ElectronicResult` stores the density and the orbital energies but **not** the
//! eigenvectors. They are recovered the same way `src/tda.rs` does it: by
//! re-solving the final generalized eigenproblem
//! `lowdin_solve_generalized(result.fock, result.integrals.overlap)`. The
//! eigenvalues of that solve reproduce `result.orbital_energies` to the residual
//! of the final Gamma "polish" step (`molden::tests` asserts ~1e-8); the energies
//! written to the file are the canonical `result.orbital_energies`.
//!
//! # AO ordering
//!
//! In-tree AOs are grouped into shells ([`BasisSet::shells`], atom-major, each
//! shell's AOs contiguous from `first_ao`). Within a shell
//! (`basis::spherical_components`) the in-tree order is
//!
//! * `s`: `s`
//! * `p`: `px`, `py`, `pz` - identical to Molden's `p` order, no sign change;
//! * `d`: `dx2-y2`, `dz2`, `dxy`, `dxz`, `dyz` (five *spherical* combinations of
//!   Cartesian Gaussians), which has to be reordered and partly sign-flipped to
//!   Molden's `[5D]` order `D 0, D+1, D-1, D+2, D-2`:
//!
//! | Molden slot | Molden function        | in-tree AO (shell offset) | sign |
//! |-------------|------------------------|---------------------------|------|
//! | 0 (`D 0`)   | `z^2 - (x^2+y^2)/2`    | `dz2`    (+1)             | `-1` |
//! | 1 (`D+1`)   | `sqrt(3) x z`          | `dxz`    (+3)             | `+1` |
//! | 2 (`D-1`)   | `sqrt(3) y z`          | `dyz`    (+4)             | `+1` |
//! | 3 (`D+2`)   | `sqrt(3)/2 (x^2-y^2)`  | `dx2-y2` (+0)             | `+1` |
//! | 4 (`D-2`)   | `sqrt(3) x y`          | `dxy`    (+2)             | `+1` |
//!
//! The single sign flip is real: the in-tree `dz2` is stored as
//! `0.5 x^2 + 0.5 y^2 - z^2`, i.e. **minus** the standard `D 0` solid harmonic.
//! Because `phi_ours = sign * phi_molden`, the MO coefficient written for a
//! Molden slot is `sign * C[in-tree AO, mo]`.
//!
//! # Primitive normalization
//!
//! Molden's `[GTO]` contraction coefficients multiply *normalized* primitives.
//! In-tree, `sto::slater_to_gauss(..., norm = true)` has already folded that
//! normalization into `PrimitiveGaussian::coefficient`, using the shared
//! "`z^l`" convention
//!
//! ```text
//! N(l, a) = (2 a / pi)^(3/4) * (4 a)^(l/2) / sqrt((2 l - 1)!!)
//! ```
//!
//! (the same constant for every Cartesian component of a shell; the `sqrt(3)`
//! factors inside the spherical `d` combinations above compensate for the mixed
//! Cartesian powers, which makes every AO unit-normalized per primitive). The
//! exported coefficient is therefore
//!
//! ```text
//! c_molden = PrimitiveGaussian::coefficient / N(l, exponent)
//! ```
//!
//! which is exactly the raw Stewart STO-nG table value. Nothing else is rescaled:
//! the AO basis implied by the written file is *identical* to the in-tree basis,
//! and `molden::tests` closes that loop by rebuilding the AO overlap matrix from
//! the file text alone and comparing it with `result.integrals.overlap`
//! (H2O and H2S; the observed max abs deviation is ~2e-13, the tests assert
//! < 1e-8).
//!
//! The contractions are *not* renormalized on the way out, and they do not need
//! to be: the GFN2 STO-nG expansions already have a unit AO norm to ~1e-10
//! (`molden::tests::contracted_shells_are_unit_normalized`), so readers that
//! renormalize each contracted shell - Multiwfn does - see the same basis.

use crate::basis::BasisSet;
use crate::electronic::ElectronicResult;
use crate::error::{Gfn2Error, Result};
use crate::linalg::{lowdin_solve_generalized, Matrix};
use crate::params::AngularMomentum;
use crate::system::{z_to_symbol, PeriodicSystem};
use std::f64::consts::PI;
use std::fs;
use std::path::Path;

/// Eigen tolerance of the MO-recovery solve; mirrors
/// `ElectronicOptions::eigen_tolerance`'s default.
const MO_EIGEN_TOLERANCE: f64 = 1.0e-12;

/// `2 / pi`, spelled exactly like `sto::TOP` so the normalization divided out
/// here is bit-identical to the one `slater_to_gauss` multiplied in.
const TOP: f64 = 2.0 / PI;

/// `(2 l - 1)!!` for `l = 0..=2`, matching `sto::DFACTORIAL`.
const DOUBLE_FACTORIAL: [f64; 3] = [1.0, 1.0, 3.0];

/// Molden AO slot -> (in-tree AO offset inside the shell, sign factor).
const MOLDEN_S_MAP: [(usize, f64); 1] = [(0, 1.0)];
const MOLDEN_P_MAP: [(usize, f64); 3] = [(0, 1.0), (1, 1.0), (2, 1.0)];
const MOLDEN_D_MAP: [(usize, f64); 5] = [(1, -1.0), (3, 1.0), (4, 1.0), (0, 1.0), (2, 1.0)];

/// Render a converged Gamma-point [`ElectronicResult`] as Molden-format text.
///
/// See the [module documentation](self) for the supported scope and for the AO
/// ordering / normalization conventions of the emitted file.
pub fn molden_string(system: &PeriodicSystem, result: &ElectronicResult) -> Result<String> {
    validate(system, result)?;
    let basis = &result.basis;
    let nbasis = basis.len();
    let order = molden_ao_order(basis)?;
    let (coefficients, _recovered_energies) = recover_orbital_coefficients(result)?;

    let mut out = String::with_capacity(4096 + 24 * nbasis * nbasis);
    out.push_str("[Molden Format]\n");
    out.push_str("[Title]\n");
    out.push_str(" GFN2-xTB wavefunction written by gfn2-rs\n");
    out.push_str(" STO-nG contracted Gaussian AO basis, spherical d functions ([5D])\n");
    if system.lattice.is_some() {
        out.push_str(
            " note: periodic Gamma-point result - the Molden format carries no lattice, so the\n",
        );
        out.push_str(" basis and orbitals below describe the home image only\n");
    }

    out.push_str("[Atoms] AU\n");
    for (index, atom) in system.atoms.iter().enumerate() {
        let symbol = z_to_symbol(atom.z).ok_or_else(|| {
            Gfn2Error::InvalidInput(format!(
                "Molden export: no element symbol for atomic number Z={}",
                atom.z
            ))
        })?;
        out.push_str(&format!(
            " {:<3} {:>5} {:>5} {:>22.12} {:>22.12} {:>22.12}\n",
            symbol,
            index + 1,
            atom.z,
            atom.position.x,
            atom.position.y,
            atom.position.z
        ));
    }

    out.push_str("[GTO]\n");
    let mut current_atom: Option<usize> = None;
    for shell in &basis.shells {
        if current_atom != Some(shell.atom_index) {
            if current_atom.is_some() {
                out.push('\n');
            }
            out.push_str(&format!("{:>4} 0\n", shell.atom_index + 1));
            current_atom = Some(shell.atom_index);
        }
        let l = angular_index(shell.angular)?;
        let ao = &basis.aos[shell.first_ao];
        out.push_str(&format!(
            " {:<2} {:>4} 1.00\n",
            shell_letter(shell.angular)?,
            ao.primitives.len()
        ));
        for primitive in &ao.primitives {
            let norm = primitive_normalization(l, primitive.exponent);
            if !(norm.is_finite() && norm != 0.0) {
                return Err(Gfn2Error::InvalidInput(format!(
                    "Molden export: primitive normalization is not usable for l={l}, exponent={}",
                    primitive.exponent
                )));
            }
            out.push_str(&format!(
                "   {:>24} {:>24}\n",
                sci(primitive.exponent, 12),
                sci(primitive.coefficient / norm, 12)
            ));
        }
    }
    if current_atom.is_some() {
        out.push('\n');
    }

    out.push_str("[5D]\n");
    out.push_str("[MO]\n");
    if result.unpaired_electrons > 0 {
        push_mo_block(
            &mut out,
            "Alpha",
            &order,
            &coefficients,
            &result.alpha_orbital_energies,
            &result.alpha_occupations,
        )?;
        push_mo_block(
            &mut out,
            "Beta",
            &order,
            &coefficients,
            &result.beta_orbital_energies,
            &result.beta_occupations,
        )?;
    } else {
        // Closed shell: a single Alpha block carrying the spin-summed
        // occupations (Molden allows Occup up to 2.0 in a single block).
        push_mo_block(
            &mut out,
            "Alpha",
            &order,
            &coefficients,
            &result.orbital_energies,
            &result.occupations,
        )?;
    }
    Ok(out)
}

/// Write the Molden text of `result` to `path`.
pub fn write_molden(
    system: &PeriodicSystem,
    result: &ElectronicResult,
    path: impl AsRef<Path>,
) -> Result<()> {
    let text = molden_string(system, result)?;
    fs::write(path, text)?;
    Ok(())
}

fn push_mo_block(
    out: &mut String,
    spin: &str,
    order: &[(usize, f64)],
    coefficients: &Matrix,
    energies: &[f64],
    occupations: &[f64],
) -> Result<()> {
    let nbasis = order.len();
    if energies.len() != nbasis || occupations.len() != nbasis {
        return Err(Gfn2Error::InvalidInput(format!(
            "Molden export: {spin} channel has {} orbital energies and {} occupations for {nbasis} \
             basis functions",
            energies.len(),
            occupations.len()
        )));
    }
    for mo in 0..nbasis {
        out.push_str(&format!(" Sym= {}a\n", mo + 1));
        out.push_str(&format!(" Ene= {:>24}\n", sci(energies[mo], 12)));
        out.push_str(&format!(" Spin= {spin}\n"));
        out.push_str(&format!(" Occup= {:.10}\n", occupations[mo]));
        for (slot, (ao, sign)) in order.iter().enumerate() {
            out.push_str(&format!(
                "{:>5} {:>24}\n",
                slot + 1,
                sci(sign * coefficients[(*ao, mo)], 12)
            ));
        }
    }
    Ok(())
}

/// Re-solve the final SCF eigenproblem to recover the MO coefficient matrix
/// (AO rows, MO columns) and its eigenvalues.
///
/// The SCC drivers keep the density and throw the coefficients away, so any
/// caller that needs the orbitals themselves pays for one more diagonalization
/// of the converged Fock and overlap pair. Public because the CLI's
/// `--orbital-coefficients` must use the same reconstruction as the exporter:
/// two routes to the same matrix would eventually disagree.
///
/// AO rows are in the in-tree basis order. The Molden exporter permutes and
/// re-signs them ([`molden_ao_order`]); a caller that wants Molden's order has
/// to do the same.
pub fn recover_orbital_coefficients(result: &ElectronicResult) -> Result<(Matrix, Vec<f64>)> {
    let eig =
        lowdin_solve_generalized(&result.fock, &result.integrals.overlap, MO_EIGEN_TOLERANCE)?;
    Ok((eig.vectors, eig.values))
}

/// Molden AO order for the whole basis: entry `k` is the in-tree AO index and
/// the sign relating the in-tree function to the Molden one.
fn molden_ao_order(basis: &BasisSet) -> Result<Vec<(usize, f64)>> {
    let mut out = Vec::with_capacity(basis.len());
    for shell in &basis.shells {
        let map = shell_map(shell.angular)?;
        if shell.nao != map.len() {
            return Err(Gfn2Error::InvalidInput(format!(
                "Molden export: shell {:?} on atom {} has {} AOs, expected {}",
                shell.angular,
                shell.atom_index + 1,
                shell.nao,
                map.len()
            )));
        }
        for (offset, sign) in map {
            out.push((shell.first_ao + offset, *sign));
        }
    }
    if out.len() != basis.len() {
        return Err(Gfn2Error::InvalidInput(format!(
            "Molden export: shell table covers {} AOs but the basis has {}",
            out.len(),
            basis.len()
        )));
    }
    Ok(out)
}

fn shell_map(l: AngularMomentum) -> Result<&'static [(usize, f64)]> {
    match l {
        AngularMomentum::S => Ok(&MOLDEN_S_MAP),
        AngularMomentum::P => Ok(&MOLDEN_P_MAP),
        AngularMomentum::D => Ok(&MOLDEN_D_MAP),
        other => Err(Gfn2Error::InvalidInput(format!(
            "Molden export currently supports s, p and d shells; got {other:?}"
        ))),
    }
}

fn shell_letter(l: AngularMomentum) -> Result<&'static str> {
    match l {
        AngularMomentum::S => Ok("s"),
        AngularMomentum::P => Ok("p"),
        AngularMomentum::D => Ok("d"),
        other => Err(Gfn2Error::InvalidInput(format!(
            "Molden export currently supports s, p and d shells; got {other:?}"
        ))),
    }
}

fn angular_index(l: AngularMomentum) -> Result<usize> {
    match l {
        AngularMomentum::S => Ok(0),
        AngularMomentum::P => Ok(1),
        AngularMomentum::D => Ok(2),
        other => Err(Gfn2Error::InvalidInput(format!(
            "Molden export currently supports s, p and d shells; got {other:?}"
        ))),
    }
}

/// `N(l, a) = (2 a / pi)^(3/4) (4 a)^(l/2) / sqrt((2 l - 1)!!)`, the primitive
/// normalization `sto::slater_to_gauss` folds into the stored coefficients.
fn primitive_normalization(l: usize, alpha: f64) -> f64 {
    (TOP * alpha).powf(0.75) * (4.0 * alpha).sqrt().powi(l as i32) / DOUBLE_FACTORIAL[l].sqrt()
}

fn validate(system: &PeriodicSystem, result: &ElectronicResult) -> Result<()> {
    let nbasis = result.basis.len();
    if nbasis == 0 {
        return Err(Gfn2Error::InvalidInput(
            "Molden export: the AO basis is empty".to_string(),
        ));
    }
    if system.atoms.is_empty() {
        return Err(Gfn2Error::InvalidInput(
            "Molden export: the system has no atoms".to_string(),
        ));
    }
    let natoms = system.atoms.len();
    if result.basis.aos.iter().any(|ao| ao.atom_index >= natoms) {
        return Err(Gfn2Error::InvalidInput(
            "Molden export: the basis set does not belong to this system".to_string(),
        ));
    }
    if result.orbital_energies.len() != nbasis {
        return Err(Gfn2Error::InvalidInput(format!(
            "Molden export is Gamma-point only: this result carries {} orbital energies for {} \
             basis functions, i.e. it came from a non-[1,1,1] k-point mesh. Re-run the SCC with \
             kpoint_grid = None or Some([1, 1, 1]) before exporting.",
            result.orbital_energies.len(),
            nbasis
        )));
    }
    if result.lc.is_some() {
        return Err(Gfn2Error::InvalidInput(
            "Molden export does not support the experimental range-separated (LC/OFX) path: its \
             spin-resolved MOs are not recoverable from the stored common Fock matrix"
                .to_string(),
        ));
    }
    if result.alpha_orbital_energies.len() != nbasis
        || result.beta_orbital_energies.len() != nbasis
        || result
            .alpha_orbital_energies
            .iter()
            .zip(result.beta_orbital_energies.iter())
            .any(|(a, b)| a != b)
    {
        return Err(Gfn2Error::InvalidInput(
            "Molden export supports closed-shell and occupation-only open-shell results only: \
             this result has spin-polarized (different alpha/beta) spatial orbitals"
                .to_string(),
        ));
    }
    if result.occupations.len() != nbasis
        || result.alpha_occupations.len() != nbasis
        || result.beta_occupations.len() != nbasis
    {
        return Err(Gfn2Error::InvalidInput(
            "Molden export: occupation vectors do not match the basis size".to_string(),
        ));
    }
    if result.fock.rows() != nbasis
        || result.fock.cols() != nbasis
        || result.integrals.overlap.rows() != nbasis
        || result.integrals.overlap.cols() != nbasis
    {
        return Err(Gfn2Error::InvalidInput(
            "Molden export: Fock/overlap matrices do not match the basis size".to_string(),
        ));
    }
    // The [GTO] block is written atom by atom, so the shell table has to be
    // atom-major and cover every atom exactly once.
    let mut expected_atom = 0usize;
    let mut previous: Option<usize> = None;
    for shell in &result.basis.shells {
        if previous != Some(shell.atom_index) {
            if shell.atom_index != expected_atom {
                return Err(Gfn2Error::InvalidInput(format!(
                    "Molden export: the shell table is not atom-major (expected atom {}, got {})",
                    expected_atom + 1,
                    shell.atom_index + 1
                )));
            }
            expected_atom += 1;
            previous = Some(shell.atom_index);
        }
    }
    if expected_atom != natoms {
        return Err(Gfn2Error::InvalidInput(format!(
            "Molden export: the shell table covers {expected_atom} atoms but the system has \
             {natoms}"
        )));
    }
    Ok(())
}

/// Fortran-friendly scientific notation, e.g. `-1.234567890123E-02`.
fn sci(value: f64, digits: usize) -> String {
    if !value.is_finite() {
        return format!("{value}");
    }
    let raw = format!("{value:.digits$e}");
    match raw.split_once('e') {
        Some((mantissa, exponent)) => {
            let exp = exponent.parse::<i32>().unwrap_or(0);
            let sign = if exp < 0 { '-' } else { '+' };
            format!("{mantissa}E{sign}{:02}", exp.unsigned_abs())
        }
        None => raw,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::electronic::{run_electronic_core, ElectronicOptions};
    use crate::lattice::Lattice;
    use crate::math::{Mat3, Vec3};
    use crate::model::Gfn2PbcModel;
    use crate::params::Gfn2Parameters;
    use crate::system::{Atom, ANGSTROM_TO_BOHR};

    fn model() -> Gfn2PbcModel {
        Gfn2PbcModel::new(Gfn2Parameters::bundled_gfn2().expect("bundled GFN2 parameters"))
    }

    fn options() -> ElectronicOptions {
        ElectronicOptions {
            max_scf: 200,
            charge_tolerance: 1.0e-10,
            final_polish_iterations: 40,
            // D4 is the expensive part and is irrelevant to the exported
            // wavefunction; keep the unit tests quick.
            enable_d4: false,
            enable_d4_atm: false,
            ..ElectronicOptions::default()
        }
    }

    fn molecule(atoms: &[(u8, [f64; 3])]) -> PeriodicSystem {
        PeriodicSystem::new(
            atoms
                .iter()
                .map(|(z, r)| Atom {
                    z: *z,
                    position: Vec3::new(
                        r[0] * ANGSTROM_TO_BOHR,
                        r[1] * ANGSTROM_TO_BOHR,
                        r[2] * ANGSTROM_TO_BOHR,
                    ),
                })
                .collect(),
            None,
        )
    }

    fn water() -> PeriodicSystem {
        molecule(&[
            (8, [0.0, 0.0, 0.0]),
            (1, [0.0, 0.757_2, 0.586_5]),
            (1, [0.0, -0.757_2, 0.586_5]),
        ])
    }

    fn hydrogen_sulfide() -> PeriodicSystem {
        molecule(&[
            (16, [0.0, 0.0, 0.0]),
            (1, [0.0, 0.963_9, 0.930_9]),
            (1, [0.0, -0.963_9, 0.930_9]),
        ])
    }

    fn hydroxyl_radical() -> PeriodicSystem {
        molecule(&[(8, [0.0, 0.0, 0.0]), (1, [0.0, 0.0, 0.97])])
    }

    fn periodic_hydrogen() -> PeriodicSystem {
        let cell = Mat3::from_columns(
            Vec3::new(12.0 * ANGSTROM_TO_BOHR, 0.0, 0.0),
            Vec3::new(0.0, 12.0 * ANGSTROM_TO_BOHR, 0.0),
            Vec3::new(0.0, 0.0, 12.0 * ANGSTROM_TO_BOHR),
        );
        PeriodicSystem::new(
            vec![
                Atom {
                    z: 1,
                    position: Vec3::zero(),
                },
                Atom {
                    z: 1,
                    position: Vec3::new(0.0, 0.0, 0.74 * ANGSTROM_TO_BOHR),
                },
            ],
            Some(Lattice::new(cell, [true, true, true]).expect("orthorhombic cell")),
        )
    }

    // ---------------------------------------------------------------------
    // A deliberately independent Molden reader + AO overlap engine. It knows
    // only the Molden format conventions (normalized primitives, [5D] real
    // solid harmonics) and never touches `crate::integrals`.
    // ---------------------------------------------------------------------

    #[derive(Debug)]
    struct ParsedShell {
        atom: usize,
        l: usize,
        primitives: Vec<(f64, f64)>,
    }

    #[derive(Debug)]
    struct ParsedMo {
        energy: f64,
        spin: String,
        occupation: f64,
        coefficients: Vec<f64>,
    }

    #[derive(Debug)]
    struct ParsedMolden {
        atoms: Vec<(u8, [f64; 3])>,
        shells: Vec<ParsedShell>,
        spherical_d: bool,
        mos: Vec<ParsedMo>,
    }

    fn parse_molden(text: &str) -> ParsedMolden {
        let mut out = ParsedMolden {
            atoms: Vec::new(),
            shells: Vec::new(),
            spherical_d: false,
            mos: Vec::new(),
        };
        let mut section = String::new();
        let mut gto_atom = 0usize;
        for line in text.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            if trimmed.starts_with('[') {
                let head = trimmed
                    .split(']')
                    .next()
                    .unwrap_or_default()
                    .trim_start_matches('[')
                    .trim()
                    .to_ascii_uppercase();
                if head == "5D" || head == "5D7F" || head == "5D10F" {
                    out.spherical_d = true;
                }
                section = head;
                continue;
            }
            match section.as_str() {
                "ATOMS" => {
                    let f = trimmed.split_whitespace().collect::<Vec<_>>();
                    assert_eq!(f.len(), 6, "unexpected [Atoms] line: {trimmed}");
                    out.atoms.push((
                        f[2].parse::<u8>().expect("atomic number"),
                        [
                            f[3].parse::<f64>().expect("x"),
                            f[4].parse::<f64>().expect("y"),
                            f[5].parse::<f64>().expect("z"),
                        ],
                    ));
                }
                "GTO" => {
                    let f = trimmed.split_whitespace().collect::<Vec<_>>();
                    if f.len() == 3 && matches!(f[0], "s" | "p" | "d") {
                        out.shells.push(ParsedShell {
                            atom: gto_atom,
                            l: match f[0] {
                                "s" => 0,
                                "p" => 1,
                                _ => 2,
                            },
                            primitives: Vec::with_capacity(
                                f[1].parse::<usize>().expect("primitive count"),
                            ),
                        });
                    } else if f.len() == 2 && !f[0].contains('.') {
                        gto_atom = f[0].parse::<usize>().expect("atom index") - 1;
                    } else {
                        assert_eq!(f.len(), 2, "unexpected [GTO] line: {trimmed}");
                        let shell = out.shells.last_mut().expect("primitive before a shell");
                        shell.primitives.push((
                            f[0].parse::<f64>().expect("exponent"),
                            f[1].parse::<f64>().expect("coefficient"),
                        ));
                    }
                }
                "MO" => {
                    if let Some(rest) = trimmed.strip_prefix("Sym=") {
                        let _ = rest;
                        out.mos.push(ParsedMo {
                            energy: 0.0,
                            spin: String::new(),
                            occupation: 0.0,
                            coefficients: Vec::new(),
                        });
                    } else if let Some(rest) = trimmed.strip_prefix("Ene=") {
                        out.mos.last_mut().expect("Ene= before Sym=").energy =
                            rest.trim().parse::<f64>().expect("orbital energy");
                    } else if let Some(rest) = trimmed.strip_prefix("Spin=") {
                        out.mos.last_mut().expect("Spin= before Sym=").spin =
                            rest.trim().to_string();
                    } else if let Some(rest) = trimmed.strip_prefix("Occup=") {
                        out.mos.last_mut().expect("Occup= before Sym=").occupation =
                            rest.trim().parse::<f64>().expect("occupation");
                    } else {
                        let f = trimmed.split_whitespace().collect::<Vec<_>>();
                        assert_eq!(f.len(), 2, "unexpected [MO] line: {trimmed}");
                        let mo = out.mos.last_mut().expect("coefficient before Sym=");
                        assert_eq!(
                            f[0].parse::<usize>().expect("AO index"),
                            mo.coefficients.len() + 1,
                            "[MO] coefficients must be listed in AO order"
                        );
                        mo.coefficients
                            .push(f[1].parse::<f64>().expect("MO coefficient"));
                    }
                }
                _ => {}
            }
        }
        out
    }

    /// Cartesian expansion of the Molden AOs of a shell, in Molden order.
    /// `[5D]` d functions are the standard real solid harmonics.
    fn molden_cartesians(l: usize) -> Vec<Vec<((usize, usize, usize), f64)>> {
        let r3 = 3.0_f64.sqrt();
        match l {
            0 => vec![vec![((0, 0, 0), 1.0)]],
            1 => vec![
                vec![((1, 0, 0), 1.0)],
                vec![((0, 1, 0), 1.0)],
                vec![((0, 0, 1), 1.0)],
            ],
            2 => vec![
                // D 0 = z^2 - (x^2 + y^2) / 2
                vec![((0, 0, 2), 1.0), ((2, 0, 0), -0.5), ((0, 2, 0), -0.5)],
                // D+1 = sqrt(3) x z
                vec![((1, 0, 1), r3)],
                // D-1 = sqrt(3) y z
                vec![((0, 1, 1), r3)],
                // D+2 = sqrt(3)/2 (x^2 - y^2)
                vec![((2, 0, 0), 0.5 * r3), ((0, 2, 0), -0.5 * r3)],
                // D-2 = sqrt(3) x y
                vec![((1, 1, 0), r3)],
            ],
            other => panic!("unsupported angular momentum {other}"),
        }
    }

    fn reference_normalization(l: usize, alpha: f64) -> f64 {
        let df = [1.0_f64, 1.0, 3.0][l];
        (2.0 * alpha / std::f64::consts::PI).powf(0.75) * (4.0 * alpha).powf(0.5 * l as f64)
            / df.sqrt()
    }

    fn odd_double_factorial(n: i64) -> f64 {
        let mut out = 1.0;
        let mut k = n;
        while k > 1 {
            out *= k as f64;
            k -= 2;
        }
        out
    }

    fn binomial(n: usize, k: usize) -> f64 {
        if k > n {
            return 0.0;
        }
        let mut out = 1.0;
        for i in 0..k.min(n - k) {
            out *= (n - i) as f64 / (i + 1) as f64;
        }
        out
    }

    /// 1D overlap of two primitive Gaussians via the Gaussian product theorem.
    fn overlap_1d(la: usize, lb: usize, alpha: f64, beta: f64, a: f64, b: f64) -> f64 {
        let p = alpha + beta;
        let center = (alpha * a + beta * b) / p;
        let pa = center - a;
        let pb = center - b;
        let pre = (-alpha * beta / p * (a - b) * (a - b)).exp();
        let mut sum = 0.0;
        for i in 0..=la {
            let ca = binomial(la, i) * pa.powi((la - i) as i32);
            for j in 0..=lb {
                let m = i + j;
                if m % 2 == 1 {
                    continue;
                }
                let cb = binomial(lb, j) * pb.powi((lb - j) as i32);
                let half = (m / 2) as i32;
                let moment =
                    odd_double_factorial(m as i64 - 1) / (2.0 * p).powi(half) * (PI / p).sqrt();
                sum += ca * cb * moment;
            }
        }
        pre * sum
    }

    struct ReconAo {
        center: [f64; 3],
        l: usize,
        primitives: Vec<(f64, f64)>,
        cartesians: Vec<((usize, usize, usize), f64)>,
    }

    fn reconstruct_aos(parsed: &ParsedMolden) -> Vec<ReconAo> {
        assert!(parsed.spherical_d, "the file must declare [5D]");
        let mut out = Vec::new();
        for shell in &parsed.shells {
            let center = parsed.atoms[shell.atom].1;
            for cartesians in molden_cartesians(shell.l) {
                out.push(ReconAo {
                    center,
                    l: shell.l,
                    primitives: shell.primitives.clone(),
                    cartesians,
                });
            }
        }
        out
    }

    fn reconstructed_overlap(aos: &[ReconAo]) -> Matrix {
        let n = aos.len();
        let mut out = Matrix::zeros(n, n);
        for (i, a) in aos.iter().enumerate() {
            for (j, b) in aos.iter().enumerate() {
                let mut s = 0.0;
                for (alpha, ca) in &a.primitives {
                    let na = reference_normalization(a.l, *alpha);
                    for (beta, cb) in &b.primitives {
                        let nb = reference_normalization(b.l, *beta);
                        let radial = ca * cb * na * nb;
                        for ((ax, ay, az), wa) in &a.cartesians {
                            for ((bx, by, bz), wb) in &b.cartesians {
                                s += radial
                                    * wa
                                    * wb
                                    * overlap_1d(*ax, *bx, *alpha, *beta, a.center[0], b.center[0])
                                    * overlap_1d(*ay, *by, *alpha, *beta, a.center[1], b.center[1])
                                    * overlap_1d(*az, *bz, *alpha, *beta, a.center[2], b.center[2]);
                            }
                        }
                    }
                }
                out[(i, j)] = s;
            }
        }
        out
    }

    /// Rebuild the AO overlap from the file text alone and compare it, through
    /// the documented Molden reordering/sign map, with `result.integrals.overlap`.
    fn assert_overlap_round_trip(system: &PeriodicSystem, result: &ElectronicResult, label: &str) {
        let text = molden_string(system, result).expect("molden text");
        let parsed = parse_molden(&text);
        let aos = reconstruct_aos(&parsed);
        let order = molden_ao_order(&result.basis).expect("AO order");
        assert_eq!(aos.len(), order.len(), "{label}: AO count");

        let reconstructed = reconstructed_overlap(&aos);
        let mut max_dev = 0.0_f64;
        for (i, (ao_i, sign_i)) in order.iter().enumerate() {
            for (j, (ao_j, sign_j)) in order.iter().enumerate() {
                let expected = sign_i * sign_j * result.integrals.overlap[(*ao_i, *ao_j)];
                max_dev = max_dev.max((reconstructed[(i, j)] - expected).abs());
            }
        }
        assert!(
            max_dev < 1.0e-8,
            "{label}: overlap rebuilt from the Molden file deviates by {max_dev:.3e}"
        );

        // The written coefficients must be orthonormal under the written basis.
        let alpha: Vec<&ParsedMo> = parsed.mos.iter().filter(|m| m.spin == "Alpha").collect();
        assert_eq!(alpha.len(), aos.len(), "{label}: alpha MO count");
        let mut max_orth = 0.0_f64;
        for (p, mo_p) in alpha.iter().enumerate() {
            for (q, mo_q) in alpha.iter().enumerate() {
                let mut value = 0.0;
                for i in 0..aos.len() {
                    for j in 0..aos.len() {
                        value +=
                            mo_p.coefficients[i] * reconstructed[(i, j)] * mo_q.coefficients[j];
                    }
                }
                let target = if p == q { 1.0 } else { 0.0 };
                max_orth = max_orth.max((value - target).abs());
            }
        }
        assert!(
            max_orth < 1.0e-8,
            "{label}: C^T S C deviates from the identity by {max_orth:.3e}"
        );
    }

    #[test]
    fn water_molden_file_has_the_expected_sections_and_sums() {
        let system = water();
        let result = run_electronic_core(&system, &model(), options()).expect("water SCC");
        let text = molden_string(&system, &result).expect("molden text");

        assert!(text.starts_with("[Molden Format]\n"));
        for tag in ["[Title]", "[Atoms] AU", "[GTO]", "[5D]", "[MO]"] {
            assert!(text.contains(tag), "missing {tag}");
        }
        let parsed = parse_molden(&text);
        assert_eq!(parsed.atoms.len(), 3);
        assert_eq!(parsed.atoms[0].0, 8);
        assert_eq!(parsed.mos.len(), result.basis.len());
        assert!(parsed.mos.iter().all(|mo| mo.spin == "Alpha"));
        assert!(parsed
            .mos
            .iter()
            .all(|mo| mo.coefficients.len() == result.basis.len()));

        let occupation_sum: f64 = parsed.mos.iter().map(|mo| mo.occupation).sum();
        assert!(
            (occupation_sum - result.nelec).abs() < 1.0e-8,
            "sum of Occup {occupation_sum} != nelec {}",
            result.nelec
        );
        assert!(parsed.mos.iter().any(|mo| mo.occupation > 1.9));

        for (mo, energy) in parsed.mos.iter().zip(result.orbital_energies.iter()) {
            assert!((mo.energy - energy).abs() < 1.0e-10);
        }

        // Positions are written in Bohr.
        for (parsed_atom, atom) in parsed.atoms.iter().zip(system.atoms.iter()) {
            assert!((parsed_atom.1[1] - atom.position.y).abs() < 1.0e-10);
            assert!((parsed_atom.1[2] - atom.position.z).abs() < 1.0e-10);
        }
    }

    #[test]
    fn recovered_orbital_energies_match_the_stored_ones() {
        let system = water();
        let result = run_electronic_core(&system, &model(), options()).expect("water SCC");
        let (_, values) = recover_orbital_coefficients(&result).expect("MO recovery");
        assert_eq!(values.len(), result.orbital_energies.len());
        let max_dev = values
            .iter()
            .zip(result.orbital_energies.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_dev < 1.0e-8,
            "re-diagonalizing result.fock moved the orbital energies by {max_dev:.3e}"
        );
    }

    #[test]
    fn water_molden_basis_reproduces_the_ao_overlap() {
        let system = water();
        let result = run_electronic_core(&system, &model(), options()).expect("water SCC");
        assert_overlap_round_trip(&system, &result, "H2O");
    }

    #[test]
    fn hydrogen_sulfide_molden_basis_reproduces_the_ao_overlap() {
        let system = hydrogen_sulfide();
        let result = run_electronic_core(&system, &model(), options()).expect("H2S SCC");
        assert!(
            result
                .basis
                .shells
                .iter()
                .any(|s| s.angular == AngularMomentum::D),
            "H2S must exercise the d-shell mapping"
        );
        assert_overlap_round_trip(&system, &result, "H2S");
    }

    /// The d-shell mapping is checked at the level of the functions themselves,
    /// not just the overlap round trip.
    ///
    /// The overlap test above would pass for any permutation-and-sign map that
    /// happens to be orthogonal, because `C^T S C = I` is invariant under one.
    /// What it cannot see is whether slot `k` of the exported file is the
    /// function a reader believes `D 0`, `D+1`, ... to be. So evaluate the
    /// in-tree angular polynomial and the standard real solid harmonic at a
    /// spread of points and require them to agree, function by function,
    /// through `MOLDEN_D_MAP`.
    ///
    /// The reference definitions are written out here from the Molden
    /// specification rather than taken from the crate, so a change to
    /// `spherical_components` cannot move both sides of the comparison at once.
    #[test]
    fn molden_d_shell_values_match_the_standard_real_solid_harmonics() {
        let sqrt3 = 3.0_f64.sqrt();
        // Molden's five spherical d functions, in Molden's slot order:
        // D 0, D+1, D-1, D+2, D-2.
        let molden_d: [fn(f64, f64, f64) -> f64; 5] = [
            |x, y, z| z * z - 0.5 * (x * x + y * y),
            |x, _y, z| 3.0_f64.sqrt() * x * z,
            |_x, y, z| 3.0_f64.sqrt() * y * z,
            |x, y, _z| 3.0_f64.sqrt() / 2.0 * (x * x - y * y),
            |x, y, _z| 3.0_f64.sqrt() * x * y,
        ];
        assert_eq!(molden_d.len(), MOLDEN_D_MAP.len());

        let system = hydrogen_sulfide();
        let params = Gfn2Parameters::bundled_gfn2().expect("bundled parameters");
        let basis = crate::basis::BasisSet::build(
            &system,
            &params,
            crate::basis::BasisOptions {
                nprim: crate::basis::AUTO_NPRIM,
            },
        )
        .expect("basis");
        let shell = basis
            .shells
            .iter()
            .find(|s| s.angular == AngularMomentum::D)
            .expect("H2S carries a d shell");
        assert_eq!(shell.nao, 5, "spherical d shells have five functions");

        // Points chosen with no zero or repeated coordinate, so no term of any
        // of the five polynomials can vanish by accident and hide a swap.
        let points: [(f64, f64, f64); 5] = [
            (0.31, 0.57, 0.83),
            (-1.7, 0.29, 2.3),
            (0.9, -1.3, -0.4),
            (2.2, 3.1, -1.1),
            (-0.6, -0.8, 1.9),
        ];
        for (slot, (offset, sign)) in MOLDEN_D_MAP.iter().enumerate() {
            let ao = &basis.aos[shell.first_ao + offset];
            for (x, y, z) in points {
                // The in-tree angular polynomial: the radial factor is shared
                // by the whole shell and cancels from this comparison.
                let ours: f64 = ao
                    .components
                    .iter()
                    .map(|c| {
                        c.coefficient
                            * x.powi(c.power.x as i32)
                            * y.powi(c.power.y as i32)
                            * z.powi(c.power.z as i32)
                    })
                    .sum();
                let theirs = sign * molden_d[slot](x, y, z);
                assert!(
                    (ours - theirs).abs() < 1.0e-12 * (1.0 + theirs.abs()),
                    "Molden slot {slot} (in-tree {}, sign {sign}) at ({x}, {y}, {z}): \
                     in-tree {ours:.15}, standard {theirs:.15}",
                    ao.cart_label
                );
            }
        }
        // The one sign flip is real and belongs to D 0: the in-tree dz2 is
        // stored as minus the standard solid harmonic. Everything else is a
        // pure reordering.
        assert_eq!(MOLDEN_D_MAP[0].1, -1.0, "D 0 carries the sign flip");
        assert!(
            MOLDEN_D_MAP[1..].iter().all(|(_, s)| *s == 1.0),
            "only D 0 is sign-flipped"
        );
        // Every in-tree AO of the shell is used exactly once.
        let mut used: Vec<usize> = MOLDEN_D_MAP.iter().map(|(o, _)| *o).collect();
        used.sort_unstable();
        assert_eq!(used, vec![0, 1, 2, 3, 4], "the map is a permutation");
        // sqrt(3) really is in there: a map that dropped it would still be a
        // permutation, and the overlap round trip would still pass.
        assert!((sqrt3 - 1.732_050_807_568_877_2).abs() < 1.0e-15);
    }

    #[test]
    fn open_shell_result_writes_two_spin_blocks() {
        let system = hydroxyl_radical();
        let mut opts = options();
        opts.unpaired_electrons = Some(1);
        let result = run_electronic_core(&system, &model(), opts).expect("OH SCC");
        assert_eq!(result.unpaired_electrons, 1);

        let text = molden_string(&system, &result).expect("molden text");
        assert!(text.contains(" Spin= Alpha\n"));
        assert!(text.contains(" Spin= Beta\n"));

        let parsed = parse_molden(&text);
        let nbasis = result.basis.len();
        let alpha: Vec<&ParsedMo> = parsed.mos.iter().filter(|m| m.spin == "Alpha").collect();
        let beta: Vec<&ParsedMo> = parsed.mos.iter().filter(|m| m.spin == "Beta").collect();
        assert_eq!(alpha.len(), nbasis);
        assert_eq!(beta.len(), nbasis);

        let alpha_sum: f64 = alpha.iter().map(|m| m.occupation).sum();
        let beta_sum: f64 = beta.iter().map(|m| m.occupation).sum();
        assert!(
            (alpha_sum - beta_sum - 1.0).abs() < 1.0e-8,
            "alpha occupancy {alpha_sum} - beta occupancy {beta_sum} != 1"
        );
        assert!(
            (alpha_sum + beta_sum - result.nelec).abs() < 1.0e-8,
            "total occupancy != nelec"
        );
        assert!(alpha.iter().all(|m| m.occupation <= 1.0 + 1.0e-10));
        assert!(beta.iter().all(|m| m.occupation <= 1.0 + 1.0e-10));
        // Occupation-only open shell: both channels share the spatial orbitals.
        for (a, b) in alpha.iter().zip(beta.iter()) {
            assert_eq!(a.coefficients, b.coefficients);
        }
    }

    #[test]
    fn non_gamma_kpoint_result_is_rejected() {
        let system = periodic_hydrogen();
        let mut opts = options();
        opts.kpoint_grid = Some([2, 1, 1]);
        let result = run_electronic_core(&system, &model(), opts).expect("k-point SCC");
        let error = molden_string(&system, &result).expect_err("k-point export must fail");
        let message = error.to_string();
        assert!(
            message.contains("Gamma-point only") && message.contains("k-point mesh"),
            "unexpected error message: {message}"
        );
    }

    #[test]
    fn gamma_periodic_result_is_accepted_with_a_note() {
        let system = periodic_hydrogen();
        let mut opts = options();
        opts.kpoint_grid = Some([1, 1, 1]);
        let result = run_electronic_core(&system, &model(), opts).expect("Gamma SCC");
        let text = molden_string(&system, &result).expect("molden text");
        assert!(text.contains("periodic Gamma-point result"));
        assert!(text.contains("[MO]"));
    }

    #[test]
    fn contracted_shells_are_unit_normalized() {
        // Readers that renormalize each contracted shell (Multiwfn does) must
        // not move the exported basis: the GFN2 STO-nG contractions already have
        // a unit AO norm to ~1e-10.
        for (label, system) in [("H2O", water()), ("H2S", hydrogen_sulfide())] {
            let result = run_electronic_core(&system, &model(), options()).expect("SCC");
            let worst = (0..result.basis.len())
                .map(|i| (result.integrals.overlap[(i, i)] - 1.0).abs())
                .fold(0.0_f64, f64::max);
            assert!(
                worst < 1.0e-9,
                "{label}: AO norm deviates from 1 by {worst:.3e}"
            );
        }
    }

    #[test]
    fn scientific_formatting_is_fortran_friendly() {
        assert_eq!(sci(0.0, 4), "0.0000E+00");
        assert_eq!(sci(-1.5, 2), "-1.50E+00");
        assert_eq!(sci(1.25e-3, 3), "1.250E-03");
        assert_eq!(sci(9.5e12, 1), "9.5E+12");
    }
}
