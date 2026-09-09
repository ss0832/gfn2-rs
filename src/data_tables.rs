// SPDX-License-Identifier: GPL-3.0-or-later
//! Small method data tables used by the Rust implementation.
//!
//! Values that are available in `param_gfn2-xtb.txt` are intentionally not
//! duplicated here. This module contains compact method tables that are not
//! part of the legacy text parameter file.

use crate::error::{Gfn2Error, Result};

pub const MAX_GFN2_Z: usize = 86;

/// Legacy Bohr radius used by xtb's `xtb_mctc_convert` (`autoaa = 0.52917726`).
///
/// xtb converts its internal radii tables (`atomicRad`, `covalentRadD3`) with
/// this constant, not the modern CODATA value. Using the CODATA conversion here
/// introduced a systematic ~1e-7 offset in coordination numbers and the
/// CN-dependent H0 relative to the xtb reference implementation (caught by the
/// oracle tests in `tests/oracle_gfn2.rs`), so the table accessors below
/// deliberately match xtb's constant.
pub const XTB_LEGACY_ANGSTROM_TO_BOHR: f64 = 1.0 / 0.52917726;

/// Atomic radii in Angstrom, indexed by atomic number. Index 0 is unused.
pub const XTB_ATOMIC_RADII_ANGSTROM: [f64; 87] = [
    0.0, 0.32, 0.37, 1.3, 0.99, 0.84, 0.75, 0.71, 0.64, 0.6, 0.62, 1.6, 1.4, 1.24, 1.14, 1.09,
    1.04, 1.0, 1.01, 2.0, 1.74, 1.59, 1.48, 1.44, 1.3, 1.29, 1.24, 1.18, 1.17, 1.22, 1.2, 1.23,
    1.2, 1.2, 1.18, 1.17, 1.16, 2.15, 1.9, 1.76, 1.64, 1.56, 1.46, 1.38, 1.36, 1.34, 1.3, 1.36,
    1.4, 1.42, 1.4, 1.4, 1.37, 1.36, 1.36, 2.38, 2.06, 1.94, 1.84, 1.9, 1.88, 1.86, 1.85, 1.83,
    1.82, 1.81, 1.8, 1.79, 1.77, 1.77, 1.78, 1.74, 1.64, 1.58, 1.5, 1.41, 1.36, 1.32, 1.3, 1.3,
    1.32, 1.44, 1.45, 1.5, 1.42, 1.48, 1.46,
];

/// mctc-lib covalent radii in Angstrom used by `cn_count%dexp`.
///
/// The table follows mctc-lib v0.5.2 `mctc/data/covrad.f90`: Pyykko and
/// Atsumi 2009 covalent radii, with transition-metal values already reduced
/// by 10 %. `covalent_radius_d3_bohr` applies the D3 `4/3` scale used by
/// mctc's `get_covalent_rad`.
pub const MCTC_COVALENT_RADII_2009_ANGSTROM: [f64; 87] = [
    0.0, 0.32, 0.46, 1.20, 0.94, 0.77, 0.75, 0.71, 0.63, 0.64, 0.67, 1.40, 1.25, 1.13, 1.04, 1.10,
    1.02, 0.99, 0.96, 1.76, 1.54, 1.33, 1.22, 1.21, 1.10, 1.07, 1.04, 1.00, 0.99, 1.01, 1.09, 1.12,
    1.09, 1.15, 1.10, 1.14, 1.17, 1.89, 1.67, 1.47, 1.39, 1.32, 1.24, 1.15, 1.13, 1.13, 1.08, 1.15,
    1.23, 1.28, 1.26, 1.26, 1.23, 1.32, 1.31, 2.09, 1.76, 1.62, 1.47, 1.58, 1.57, 1.56, 1.55, 1.51,
    1.52, 1.51, 1.50, 1.49, 1.49, 1.48, 1.53, 1.46, 1.37, 1.31, 1.23, 1.18, 1.16, 1.11, 1.12, 1.13,
    1.32, 1.30, 1.30, 1.36, 1.31, 1.38, 1.42,
];

/// Standard relative atomic masses (amu), indexed by atomic number. Index 0 is
/// unused. Used for mass-weighting the Hessian to obtain vibrational frequencies.
pub const RELATIVE_ATOMIC_MASSES: [f64; 87] = [
    0.0,
    1.008,
    4.002602,
    6.94,
    9.0121831,
    10.81,
    12.011,
    14.007,
    15.999,
    18.998403163,
    20.1797,
    22.98976928,
    24.305,
    26.9815385,
    28.085,
    30.973761998,
    32.06,
    35.45,
    39.948,
    39.0983,
    40.078,
    44.955908,
    47.867,
    50.9415,
    51.9961,
    54.938044,
    55.845,
    58.933194,
    58.6934,
    63.546,
    65.38,
    69.723,
    72.63,
    74.921595,
    78.971,
    79.904,
    83.798,
    85.4678,
    87.62,
    88.90584,
    91.224,
    92.90637,
    95.95,
    98.0,
    101.07,
    102.9055,
    106.42,
    107.8682,
    112.414,
    114.818,
    118.71,
    121.76,
    127.6,
    126.90447,
    131.293,
    132.90545196,
    137.327,
    138.90547,
    140.116,
    140.90766,
    144.242,
    145.0,
    150.36,
    151.964,
    157.25,
    158.92535,
    162.5,
    164.93033,
    167.259,
    168.93422,
    173.045,
    174.9668,
    178.49,
    180.94788,
    183.84,
    186.207,
    190.23,
    192.217,
    195.084,
    196.966569,
    200.592,
    204.38,
    207.2,
    208.9804,
    209.0,
    210.0,
    222.0,
];

/// Relative atomic mass (amu) for atomic number `z` (1..=86). Returns 0.0 for
/// out-of-range inputs.
pub fn relative_atomic_mass(z: u8) -> f64 {
    RELATIVE_ATOMIC_MASSES
        .get(z as usize)
        .copied()
        .unwrap_or(0.0)
}

/// Multipole valence coordination numbers used by the GFN2 multipole model.
/// Index 0 is unused; entries beyond Z=86 are retained for completeness.
pub const XTB_MULTIPOLE_VALENCE_CN: [f64; 119] = [
    0.00000000, 1.0, 1.0, 1.0, 2.0, 3.0, 3.0, 3.0, 2.0, 1.0, 1.0, 1.0, 2.0, 3.0, 3.0, 3.0, 3.0,
    1.0, 1.0, 1.0, 2.0, 4.0, 4.0, 6.0, 6.0, 6.0, 6.0, 6.0, 4.0, 4.0, 2.0, 3.0, 3.0, 3.0, 3.0, 1.0,
    1.0, 1.0, 2.0, 4.0, 4.0, 6.0, 6.0, 6.0, 6.0, 6.0, 4.0, 4.0, 2.0, 3.0, 3.0, 3.0, 3.0, 1.0, 1.0,
    1.0, 2.0, 4.0, 6.0, 6.0, 6.0, 6.0, 6.0, 6.0, 6.0, 6.0, 6.0, 6.0, 6.0, 6.0, 6.0, 6.0, 4.0, 6.0,
    6.0, 6.0, 6.0, 6.0, 4.0, 4.0, 2.0, 3.0, 3.0, 3.0, 3.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
];

/// Multipole damping radii used by the GFN2 multipole model, in Bohr.
/// Index 0 is unused; entries beyond Z=86 are retained for completeness.
pub const XTB_MULTIPOLE_RADII_BOHR: [f64; 119] = [
    0.00000000, 1.4, 3.0, 5.0, 5.0, 5.0, 3.0, 1.9, 1.8, 2.4, 5.0, 5.0, 5.0, 5.0, 3.9, 2.1, 3.1,
    2.5, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 3.9, 4.0,
    5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0,
    5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0,
    5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0,
    5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0,
    5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0,
];

/// Pauling electronegativities. Index 0 is unused. Entries above Rn are
/// retained only as placeholder values.
pub const PAULING_EN: [f64; 119] = [
    0.0, 2.20, 3.00, 0.98, 1.57, 2.04, 2.55, 3.04, 3.44, 3.98, 4.50, 0.93, 1.31, 1.61, 1.90, 2.19,
    2.58, 3.16, 3.50, 0.82, 1.00, 1.36, 1.54, 1.63, 1.66, 1.55, 1.83, 1.88, 1.91, 1.90, 1.65, 1.81,
    2.01, 2.18, 2.55, 2.96, 3.00, 0.82, 0.95, 1.22, 1.33, 1.60, 2.16, 1.90, 2.20, 2.28, 2.20, 1.93,
    1.69, 1.78, 1.96, 2.05, 2.10, 2.66, 2.60, 0.79, 0.89, 1.10, 1.12, 1.13, 1.14, 1.15, 1.17, 1.18,
    1.20, 1.21, 1.22, 1.23, 1.24, 1.25, 1.26, 1.27, 1.30, 1.50, 2.36, 1.90, 2.20, 2.20, 2.28, 2.54,
    2.00, 1.62, 2.33, 2.02, 2.00, 2.20, 2.20, 1.50, 1.50, 1.50, 1.50, 1.50, 1.50, 1.50, 1.50, 1.50,
    1.50, 1.50, 1.50, 1.50, 1.50, 1.50, 1.50, 1.50, 1.50, 1.50, 1.50, 1.50, 1.50, 1.50, 1.50, 1.50,
    1.50, 1.50, 1.50, 1.50, 1.50, 1.50, 1.50,
];

pub fn pauling_en(z: u8) -> Result<f64> {
    let value = PAULING_EN.get(z as usize).copied().unwrap_or(-1.0);
    if value < 0.0 {
        return Err(Gfn2Error::InvalidInput(format!(
            "no Pauling electronegativity for Z={z}"
        )));
    }
    Ok(value)
}

pub fn atomic_radius_bohr(z: u8) -> Result<f64> {
    let value = XTB_ATOMIC_RADII_ANGSTROM
        .get(z as usize)
        .copied()
        .unwrap_or(0.0);
    if value <= 0.0 {
        return Err(Gfn2Error::InvalidInput(format!(
            "no xTB atomic radius for Z={z}"
        )));
    }
    Ok(value * XTB_LEGACY_ANGSTROM_TO_BOHR)
}

pub fn covalent_radius_d3_bohr(z: u8) -> Result<f64> {
    let value = MCTC_COVALENT_RADII_2009_ANGSTROM
        .get(z as usize)
        .copied()
        .unwrap_or(0.0);
    if value <= 0.0 {
        return Err(Gfn2Error::InvalidInput(format!(
            "no mctc covalent radius for Z={z}"
        )));
    }
    Ok((4.0 / 3.0) * value * XTB_LEGACY_ANGSTROM_TO_BOHR)
}

pub fn multipole_valence_cn(z: u8) -> f64 {
    XTB_MULTIPOLE_VALENCE_CN
        .get(z as usize)
        .copied()
        .unwrap_or(0.0)
}

pub fn multipole_radius_bohr(z: u8) -> f64 {
    XTB_MULTIPOLE_RADII_BOHR
        .get(z as usize)
        .copied()
        .unwrap_or(5.0)
}

pub fn multipole_valence_cn_checked(z: u8) -> Result<f64> {
    let value = XTB_MULTIPOLE_VALENCE_CN
        .get(z as usize)
        .copied()
        .unwrap_or(0.0);
    if z == 0 || z as usize > MAX_GFN2_Z || value <= 0.0 || !value.is_finite() {
        return Err(Gfn2Error::InvalidInput(format!(
            "no xTB multipole valence CN for Z={z}"
        )));
    }
    Ok(value)
}

pub fn multipole_radius_bohr_checked(z: u8) -> Result<f64> {
    let value = XTB_MULTIPOLE_RADII_BOHR
        .get(z as usize)
        .copied()
        .unwrap_or(0.0);
    if z == 0 || z as usize > MAX_GFN2_Z || value <= 0.0 || !value.is_finite() {
        return Err(Gfn2Error::InvalidInput(format!(
            "no xTB multipole radius for Z={z}"
        )));
    }
    Ok(value)
}
