// SPDX-License-Identifier: GPL-3.0-or-later
//! Runtime coverage validation for the intended GFN2-xTB element range.
//!
//! This module deliberately validates only the pieces required to decide whether
//! the Rust implementation can construct the native GFN2 model for H..Rn.  It
//! does not duplicate parameter values from `param_gfn2-xtb.txt`; it checks that
//! the loaded parameter file contains the element records and that the method
//! data held outside the legacy text file have usable entries for every element.

use crate::basis::{gfn2_number_of_primitives, neutral_valence_electrons};
use crate::d4_reference::{d4_r4r2_atom, has_d4_reference_data};
use crate::data_tables::{
    atomic_radius_bohr, multipole_radius_bohr_checked, multipole_valence_cn_checked, pauling_en,
    MAX_GFN2_Z,
};
use crate::error::{Gfn2Error, Result};
use crate::params::{AngularMomentum, Gfn2Parameters};
use crate::sto::slater_to_gauss;
use crate::system::{symbol_to_z, z_to_symbol};

#[derive(Clone, Debug)]
pub struct ElementCoverageItem {
    pub z: u8,
    pub symbol: &'static str,
    pub ao_raw: String,
    pub shell_count: usize,
    pub ao_count: usize,
    pub primitive_counts: Vec<usize>,
    pub shell_labels: Vec<String>,
}

#[derive(Clone, Debug)]
pub struct ElementCoverageReport {
    pub min_z: u8,
    pub max_z: u8,
    pub item_count: usize,
    pub total_shells: usize,
    pub total_aos_neutral_atom_set: usize,
    pub items: Vec<ElementCoverageItem>,
}

impl ElementCoverageReport {
    pub fn is_complete_h_to_rn(&self) -> bool {
        self.min_z == 1 && self.max_z == MAX_GFN2_Z as u8 && self.item_count == MAX_GFN2_Z
    }
}

/// Validate that the loaded GFN2-xTB parameter file and native support tables
/// cover every element from H (Z=1) through Rn (Z=86).
///
/// The checks are intentionally stricter than a parser smoke test:
///
/// * `$Z=1..86` must all be present in the loaded parameter set.
/// * each element record must contain at least one shell from `ao=`.
/// * native AO support must exist for every shell label occurring in the file.
/// * the GFN2 primitive-count rule and Stewart STO-nG tables must be able to
///   produce the contracted primitives for every shell.
/// * auxiliary non-parameter method tables used by this Rust implementation
///   must have finite, nonzero entries for H..Rn.
///
/// For H..Rn in the standard GFN2 parameter file this should pass with the
/// default `AUTO_NPRIM` rule.  Forcing `--nprim` is a test mode and can be more
/// restrictive, especially for the special 6s/6p STO-6G tables.
pub fn validate_h_to_rn_coverage(params: &Gfn2Parameters) -> Result<ElementCoverageReport> {
    let required_globals = [
        "ks", "kp", "kd", "ksd", "kpd", "kdiff", "enscale", "gam3s", "gam3p", "gam3d1", "gam3d2",
        "aesshift", "aesexp", "aesrmax", "alphaj", "a1", "a2", "s8", "s9", "aesdmp3", "aesdmp5",
    ];
    for key in required_globals {
        params.required_global(key)?;
    }
    params.multipole_damping()?;

    let mut items = Vec::with_capacity(MAX_GFN2_Z);
    let mut total_shells = 0usize;
    let mut total_aos = 0usize;

    for z in 1..=MAX_GFN2_Z as u8 {
        let symbol = z_to_symbol(z)
            .ok_or_else(|| Gfn2Error::InvalidInput(format!("missing element symbol for Z={z}")))?;
        let mapped = symbol_to_z(symbol).ok_or_else(|| {
            Gfn2Error::InvalidInput(format!(
                "element symbol {symbol} does not map back to Z={z}"
            ))
        })?;
        if mapped != z {
            return Err(Gfn2Error::InvalidInput(format!(
                "element symbol table mismatch: {symbol} maps to Z={mapped}, expected Z={z}"
            )));
        }
        if symbol_to_z(&z.to_string()) != Some(z) {
            return Err(Gfn2Error::InvalidInput(format!(
                "numeric atomic-number parsing failed for Z={z}"
            )));
        }
        let elem = params.element(z)?;
        if elem.shells.is_empty() {
            return Err(Gfn2Error::InvalidInput(format!(
                "GFN2 element Z={z} has no AO shells"
            )));
        }

        let radius = atomic_radius_bohr(z)?;
        let chi = pauling_en(z)?;
        let mp_radius = multipole_radius_bohr_checked(z)?;
        let mp_cn = multipole_valence_cn_checked(z)?;
        let ref_occ = neutral_valence_electrons(z);
        if !has_d4_reference_data(z) {
            return Err(Gfn2Error::InvalidInput(format!(
                "missing native DFT-D4 reference-state data for Z={z}"
            )));
        }
        let r4r2 = d4_r4r2_atom(z)?;
        if !r4r2.is_finite() || r4r2 <= 0.0 {
            return Err(Gfn2Error::InvalidInput(format!(
                "missing positive native DFT-D4 r4/r2 data for Z={z}"
            )));
        }
        if !radius.is_finite() || radius <= 0.0 {
            return Err(Gfn2Error::InvalidInput(format!(
                "missing positive atomic radius for Z={z}"
            )));
        }
        if !chi.is_finite() || chi <= 0.0 {
            return Err(Gfn2Error::InvalidInput(format!(
                "missing positive Pauling electronegativity for Z={z}"
            )));
        }
        if !mp_radius.is_finite() || mp_radius <= 0.0 {
            return Err(Gfn2Error::InvalidInput(format!(
                "missing positive multipole damping radius for Z={z}"
            )));
        }
        if !mp_cn.is_finite() || mp_cn <= 0.0 {
            return Err(Gfn2Error::InvalidInput(format!(
                "missing positive multipole valence CN for Z={z}"
            )));
        }
        if !ref_occ.is_finite() || ref_occ <= 0.0 {
            return Err(Gfn2Error::InvalidInput(format!(
                "missing positive reference occupation for Z={z}"
            )));
        }

        let mut primitive_counts = Vec::with_capacity(elem.shells.len());
        let mut shell_labels = Vec::with_capacity(elem.shells.len());
        let mut ao_count = 0usize;
        for shell in &elem.shells {
            match shell.l {
                AngularMomentum::S | AngularMomentum::P | AngularMomentum::D => {}
                AngularMomentum::F | AngularMomentum::G => {
                    return Err(Gfn2Error::InvalidInput(format!(
                        "native integral engine has no support for {l:?} shell in Z={z} ({label})",
                        l = shell.l,
                        label = shell.label.as_str(),
                    )));
                }
            }
            if !shell.level_ev.is_finite() || !shell.slater.is_finite() || shell.slater <= 0.0 {
                return Err(Gfn2Error::InvalidInput(format!(
                    "invalid level/slater data for Z={z} ({symbol}) shell {}",
                    shell.label
                )));
            }
            let nprim = gfn2_number_of_primitives(z, shell.principal_n, shell.l)?;
            let primitives =
                slater_to_gauss(nprim, shell.principal_n, shell.l, shell.slater, true)?;
            if primitives.len() != nprim
                || primitives.iter().any(|p| {
                    !p.exponent.is_finite() || p.exponent <= 0.0 || !p.coefficient.is_finite()
                })
            {
                return Err(Gfn2Error::InvalidInput(format!(
                    "invalid STO primitive expansion for Z={z} shell {}",
                    shell.label,
                )));
            }
            primitive_counts.push(nprim);
            shell_labels.push(format!("{}:{}:{nprim}G", shell.label, shell.l.key_suffix()));
            ao_count += shell.l.degeneracy();
        }

        total_shells += elem.shells.len();
        total_aos += ao_count;
        items.push(ElementCoverageItem {
            z,
            symbol,
            ao_raw: elem.ao_raw.clone(),
            shell_count: elem.shells.len(),
            ao_count,
            primitive_counts,
            shell_labels,
        });
    }

    Ok(ElementCoverageReport {
        min_z: 1,
        max_z: MAX_GFN2_Z as u8,
        item_count: items.len(),
        total_shells,
        total_aos_neutral_atom_set: total_aos,
        items,
    })
}
