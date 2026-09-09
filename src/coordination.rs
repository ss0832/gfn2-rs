// SPDX-License-Identifier: GPL-3.0-or-later
use crate::cutoff::SmoothCutoff;
use crate::data_tables::{covalent_radius_d3_bohr, pauling_en};
use crate::error::{Gfn2Error, Result};
use crate::math::{erf, Vec3};
use crate::pairlist::for_each_unique_short_range_pair;
use crate::system::PeriodicSystem;

const DIST_EPS: f64 = 1.0e-12;
const DEXP_KA: f64 = 10.0;
const DEXP_KB: f64 = 20.0;
const DEXP_R_SHIFT_BOHR: f64 = 2.0;

// DFT-D4 covalent coordination number (error-function counting with the
// electronegativity weighting from mctc-lib `erf_dftd4_ncoord`). This is the CN
// the D4 reference C6 interpolation (`d4_reference::REFCOVCN`) is keyed to, and
// is DISTINCT from the GFN2 H0 `dexp` CN above. Feeding the dexp CN to D4 makes
// the covCN systematically too high (no EN damping) and the C6 too small.
pub(crate) const D4_COVCN_KCN: f64 = 7.5;
pub(crate) const D4_COVCN_NORM_EXP: f64 = 1.0;
const D4_COVCN_K4: f64 = 4.10451;
const D4_COVCN_K5: f64 = 19.08857;
const D4_COVCN_K6: f64 = 2.0 * 11.28174 * 11.28174;

#[derive(Clone, Copy, Debug)]
pub struct CoordinationOptions {
    pub cutoff: f64,
    /// Smooth switching width below the cutoff in Bohr. Zero keeps a hard cutoff.
    pub smooth_width: f64,
    /// Retained for API compatibility. GFN2 DE-exp CN uses fixed mctc
    /// steepness values ka=10 and kb=20.
    pub steepness: f64,
}

impl Default for CoordinationOptions {
    fn default() -> Self {
        Self {
            cutoff: 30.0,
            smooth_width: 0.0,
            steepness: 16.0,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct CoordinationPairDerivative {
    pub i: usize,
    pub j: usize,
    pub r_ij: Vec3,
    pub dcn_dr: f64,
    pub value: f64,
}

#[derive(Clone, Debug)]
pub struct CoordinationDerivatives {
    pub cn: Vec<f64>,
    pub pairs: Vec<CoordinationPairDerivative>,
}

pub fn coordination_numbers(system: &PeriodicSystem, cutoff: f64) -> Result<Vec<f64>> {
    coordination_numbers_with_options(
        system,
        CoordinationOptions {
            cutoff,
            ..CoordinationOptions::default()
        },
    )
}

pub fn coordination_numbers_with_options(
    system: &PeriodicSystem,
    options: CoordinationOptions,
) -> Result<Vec<f64>> {
    Ok(coordination_with_derivatives(system, options)?.cn)
}

/// Per-atom GFN2 coordination-counting radii for one geometry: the NN-xTB
/// per-atom overlay values when installed (learnable `atom.rcov`), else the
/// D3 covalent radii table — bit-identically. Every GFN2 CN consumer that has
/// a parameter set in scope should build its radii through this helper and use
/// the `*_with_radii` builders below, so the learnable radius reaches the CN
/// values and every geometry-derivative jet consistently. The D4 covCN keeps
/// its own frozen radii on purpose (its reference weights are parametrized
/// against them).
pub fn cn_radii_for_system(
    params: &crate::params::Gfn2Parameters,
    system: &PeriodicSystem,
) -> Result<Vec<f64>> {
    system
        .atoms
        .iter()
        .enumerate()
        .map(|(i, atom)| params.cn_radius_for_atom(i, atom.z))
        .collect()
}

/// [`coordination_numbers`] with caller-supplied per-atom counting radii
/// (see [`cn_radii_for_system`]).
pub fn coordination_numbers_with_radii(
    system: &PeriodicSystem,
    cutoff: f64,
    radii: &[f64],
) -> Result<Vec<f64>> {
    coordination_numbers_with_options_and_radii(
        system,
        CoordinationOptions {
            cutoff,
            ..CoordinationOptions::default()
        },
        radii,
    )
}

/// [`coordination_numbers_with_options`] with caller-supplied per-atom
/// counting radii (see [`cn_radii_for_system`]).
pub fn coordination_numbers_with_options_and_radii(
    system: &PeriodicSystem,
    options: CoordinationOptions,
    radii: &[f64],
) -> Result<Vec<f64>> {
    Ok(coordination_with_derivatives_and_radii(system, options, radii)?.cn)
}

pub fn coordination_with_derivatives(
    system: &PeriodicSystem,
    options: CoordinationOptions,
) -> Result<CoordinationDerivatives> {
    let radii = system
        .atoms
        .iter()
        .map(|atom| covalent_radius_d3_bohr(atom.z))
        .collect::<Result<Vec<_>>>()?;
    coordination_with_derivatives_and_radii(system, options, &radii)
}

/// [`coordination_with_derivatives`] with caller-supplied per-atom counting
/// radii (see [`cn_radii_for_system`]).
pub fn coordination_with_derivatives_and_radii(
    system: &PeriodicSystem,
    options: CoordinationOptions,
    radii: &[f64],
) -> Result<CoordinationDerivatives> {
    let _profile = crate::profile::scope("coordination.dexp_with_derivatives");
    let no_cutoff_molecule =
        system.lattice.is_none() && (options.cutoff <= 0.0 || !options.cutoff.is_finite());
    if (options.cutoff <= 0.0 || !options.cutoff.is_finite()) && !no_cutoff_molecule {
        return Err(Gfn2Error::InvalidInput("coordination cutoff must be positive for periodic systems; use a positive cutoff or a non-periodic molecule with cutoff <= 0 for all-pair CN".to_string()));
    }
    if options.steepness <= 0.0 {
        return Err(Gfn2Error::InvalidInput(
            "coordination steepness must be positive".to_string(),
        ));
    }
    if radii.len() != system.atoms.len() {
        return Err(Gfn2Error::InvalidInput(format!(
            "coordination radii for {} atoms supplied to a {}-atom system",
            radii.len(),
            system.atoms.len()
        )));
    }
    let switch = if no_cutoff_molecule {
        None
    } else {
        Some(SmoothCutoff::new(
            options.cutoff,
            options.smooth_width.max(0.0),
        )?)
    };
    let nat = system.atoms.len();
    let mut cn = vec![0.0; nat];
    let mut pairs = Vec::new();
    for_each_unique_short_range_pair(system, options.cutoff, |pair| {
        let rc = radii[pair.i] + radii[pair.j];
        if rc <= DIST_EPS {
            return Ok(());
        }
        let (raw, draw_dr) = dexp_count_value_derivative(pair.r, rc);
        let (sw, dsw_dr) = switch
            .map(|s| s.value_derivative(pair.r))
            .unwrap_or((1.0, 0.0));
        if sw <= 0.0 {
            return Ok(());
        }
        let value = sw * raw;
        let dcn_dr = sw * draw_dr + dsw_dr * raw;
        if pair.i == pair.j {
            // A stored periodic self-image represents the +T and -T sites.  It
            // has no ordinary Cartesian force because the atom and its images
            // move together, but it does contribute to strain derivatives.  Keep
            // the doubled CN derivative in the derivative list so D4/CN stress
            // is not silently missing self-image response terms.
            cn[pair.i] += 2.0 * value;
            pairs.push(CoordinationPairDerivative {
                i: pair.i,
                j: pair.i,
                r_ij: pair.dr,
                dcn_dr: 2.0 * dcn_dr,
                value: 2.0 * value,
            });
        } else {
            cn[pair.i] += value;
            cn[pair.j] += value;
            pairs.push(CoordinationPairDerivative {
                i: pair.i,
                j: pair.j,
                r_ij: pair.dr,
                dcn_dr,
                value,
            });
        }
        Ok(())
    })?;
    Ok(CoordinationDerivatives { cn, pairs })
}

fn exp_count_value_derivative(k: f64, r: f64, r0: f64) -> (f64, f64) {
    let arg = (-k * (r0 / r - 1.0)).clamp(-80.0, 80.0);
    let expterm = arg.exp();
    let count = 1.0 / (1.0 + expterm);
    let derivative = if !(-80.0..=80.0).contains(&(-k * (r0 / r - 1.0))) {
        0.0
    } else {
        -k * r0 * expterm / (r * r * (1.0 + expterm) * (1.0 + expterm))
    };
    (count, derivative)
}

pub(crate) fn dexp_count_value_derivative(r: f64, rc: f64) -> (f64, f64) {
    let (a, da_dr) = exp_count_value_derivative(DEXP_KA, r, rc);
    let (b, db_dr) = exp_count_value_derivative(DEXP_KB, r, rc + DEXP_R_SHIFT_BOHR);
    (a * b, da_dr * b + a * db_dr)
}

/// One `exp` counting factor with its first AND second radial derivative:
/// `(c, dc/dr, d2c/dr2)`.
///
/// `c = 1/(1 + e^u)`, `u = -k (r0/r - 1)`, so `du/dr = k r0 / r^2`,
/// `d2u/dr2 = -2 k r0 / r^3`, `dc/du = -c(1-c)` and `d2c/du2 = (1-2c) c(1-c)`.
/// Outside the exponent clamp the factor is saturated and both derivatives
/// vanish, matching [`exp_count_value_derivative`].
fn exp_count_value_derivatives2(k: f64, r: f64, r0: f64) -> (f64, f64, f64) {
    let raw = -k * (r0 / r - 1.0);
    let arg = raw.clamp(-80.0, 80.0);
    let expterm = arg.exp();
    let c = 1.0 / (1.0 + expterm);
    if !(-80.0..=80.0).contains(&raw) {
        return (c, 0.0, 0.0);
    }
    let c1 = c * (1.0 - c);
    let dc_du = -c1;
    let d2c_du2 = (1.0 - 2.0 * c) * c1;
    let du_dr = k * r0 / (r * r);
    let d2u_dr2 = -2.0 * k * r0 / (r * r * r);
    (
        c,
        dc_du * du_dr,
        d2c_du2 * du_dr * du_dr + dc_du * d2u_dr2,
    )
}

/// The GFN2 `dexp` counting function with its first and second RADIAL
/// derivatives: `(f, df/dr, d2f/dr2)`.
///
/// `f` is the product of the two logistics [`dexp_count_value_derivative`]
/// multiplies, so the second derivative is the product rule
/// `a'' b + 2 a' b' + a b''`. Used by the wavevector-resolved (`q != 0`)
/// force-constant assembly in `dfpt`, whose coordination-number chain needs
/// the pair Hessian at every neighbour SITE rather than the lattice-periodic
/// `Jet2` the `q = 0` Hessian differentiates.
pub(crate) fn dexp_count_value_derivatives2(r: f64, rc: f64) -> (f64, f64, f64) {
    let (a, a1, a2) = exp_count_value_derivatives2(DEXP_KA, r, rc);
    let (b, b1, b2) = exp_count_value_derivatives2(DEXP_KB, r, rc + DEXP_R_SHIFT_BOHR);
    (a * b, a1 * b + a * b1, a2 * b + 2.0 * a1 * b1 + a * b2)
}

/// One `exp` counting factor with derivatives in BOTH of its arguments:
/// `(c, dc/dr, dc/dr0, d2c/dr dr0)`.
///
/// `c = 1/(1 + e^u)`, `u = -k (r0/r - 1)`, so with `c(1-c) = e^u/(1+e^u)^2`
/// (the form the existing value/derivative routine already uses implicitly):
///
/// ```text
/// dc/du   = -c(1-c)          d2c/du2 = (1-2c) c(1-c)
/// du/dr   =  k r0 / r^2      du/dr0  = -k/r      d2u/dr dr0 = k/r^2
/// ```
///
/// Outside the exponent clamp the factor is saturated and every derivative is
/// zero, matching [`exp_count_value_derivative`].
fn exp_count_radius_jet(k: f64, r: f64, r0: f64) -> ExpCountJet {
    let raw = -k * (r0 / r - 1.0);
    let arg = raw.clamp(-80.0, 80.0);
    let expterm = arg.exp();
    let c = 1.0 / (1.0 + expterm);
    if !(-80.0..=80.0).contains(&raw) {
        return ExpCountJet {
            c,
            ..ExpCountJet::default()
        };
    }
    let c1 = c * (1.0 - c);
    let du_dr = k * r0 / (r * r);
    let du_dr0 = -k / r;
    let d2u_dr_dr0 = k / (r * r);
    let dc_du = -c1;
    let d2c_du2 = (1.0 - 2.0 * c) * c1;
    ExpCountJet {
        c,
        c_r: dc_du * du_dr,
        c_r0: dc_du * du_dr0,
        c_r_r0: d2c_du2 * du_dr * du_dr0 + dc_du * d2u_dr_dr0,
        // `u` is LINEAR in `r0`, so `d2u/dr0^2 = 0` and only the `d2c/du2`
        // term survives.
        c_r0_r0: d2c_du2 * du_dr0 * du_dr0,
    }
}

/// One `exp` counting factor's value and derivatives in `(r, r0)`.
#[derive(Clone, Copy, Default)]
struct ExpCountJet {
    c: f64,
    c_r: f64,
    c_r0: f64,
    c_r_r0: f64,
    c_r0_r0: f64,
}

/// The GFN2 `dexp` counting function with derivatives in the pair distance and
/// in the PAIR RADIUS `rc = rcov_i + rcov_j`:
/// `(f, df/dr, df/drc, d2f/dr drc)`.
///
/// `f` is the PRODUCT of two logistics evaluated at DIFFERENT radii, `rc` and
/// `rc + 2` bohr. That is why the tempting shortcut `d/drc = -(r/rc) d/dr` —
/// which does hold for a single logistic — is WRONG here: each factor carries
/// its own `r0`, so the two `(r/r0)` ratios differ and the product rule must be
/// taken explicitly.
pub(crate) fn dexp_count_radius_jet(r: f64, rc: f64) -> (f64, f64, f64, f64, f64) {
    let a = exp_count_radius_jet(DEXP_KA, r, rc);
    let b = exp_count_radius_jet(DEXP_KB, r, rc + DEXP_R_SHIFT_BOHR);
    (
        a.c * b.c,
        a.c_r * b.c + a.c * b.c_r,
        a.c_r0 * b.c + a.c * b.c_r0,
        a.c_r_r0 * b.c + a.c_r0 * b.c_r + a.c_r * b.c_r0 + a.c * b.c_r_r0,
        a.c_r0_r0 * b.c + 2.0 * a.c_r0 * b.c_r0 + a.c * b.c_r0_r0,
    )
}

/// One pair's contribution to the coordination numbers' dependence on the
/// learnable counting radii (`atom.rcov`).
#[derive(Clone, Copy, Debug)]
pub struct CoordinationRadiusPair {
    pub i: usize,
    pub j: usize,
    pub r_ij: Vec3,
    /// `df/drc` with `rc = rcov_i + rcov_j`. Because `d rc/d rcov_i =
    /// d rc/d rcov_j = 1`, BOTH atoms of the pair receive this same partial.
    pub df_drc: f64,
    /// `d2f/dr drc` — the chain the Cartesian mixed block rides.
    pub d2f_dr_drc: f64,
    /// `d2f/drc2`. Since `rc = rcov_i + rcov_j` is linear in both radii with
    /// unit slope, this ONE number is every second radius partial of the pair:
    /// `d2f/drcov_i2 = d2f/drcov_i drcov_j = d2f/drcov_j2 = d2f/drc2`. It is
    /// what the frozen `rcov x rcov` corner of the Eq. 25 band family needs.
    /// The smooth cutoff carries no radius dependence, so it factors through
    /// unchanged.
    pub d2f_drc2: f64,
}

/// Per-pair derivatives of the GFN2 coordination numbers with respect to the
/// learnable per-atom counting radii, sharing the cutoff/switch conventions of
/// [`coordination_with_derivatives_and_radii`].
///
/// `CN_A = sum_B f(r_AB, rcov_A + rcov_B)`, so
/// `dCN_A/d rcov_C = sum_B (df_AB/drc)(delta_AC + delta_BC)`; a consumer that
/// holds a CN adjoint `g_A = dE/dCN_A` gets
/// `dE/d rcov_C = sum_{pairs containing C} (g_i + g_j) df/drc`.
pub fn coordination_radius_derivatives(
    system: &PeriodicSystem,
    options: CoordinationOptions,
    radii: &[f64],
) -> Result<Vec<CoordinationRadiusPair>> {
    let _profile = crate::profile::scope("coordination.radius_derivatives");
    let no_cutoff_molecule =
        system.lattice.is_none() && (options.cutoff <= 0.0 || !options.cutoff.is_finite());
    if (options.cutoff <= 0.0 || !options.cutoff.is_finite()) && !no_cutoff_molecule {
        return Err(Gfn2Error::InvalidInput(
            "coordination cutoff must be positive for periodic systems".to_string(),
        ));
    }
    if radii.len() != system.atoms.len() {
        return Err(Gfn2Error::InvalidInput(format!(
            "coordination radii for {} atoms supplied to a {}-atom system",
            radii.len(),
            system.atoms.len()
        )));
    }
    let switch = if no_cutoff_molecule {
        None
    } else {
        Some(SmoothCutoff::new(
            options.cutoff,
            options.smooth_width.max(0.0),
        )?)
    };
    let mut pairs = Vec::new();
    for_each_unique_short_range_pair(system, options.cutoff, |pair| {
        let rc = radii[pair.i] + radii[pair.j];
        if rc <= DIST_EPS {
            return Ok(());
        }
        let (_, _, df_drc, d2f_dr_drc, d2f_drc2) = dexp_count_radius_jet(pair.r, rc);
        let (sw, dsw_dr) = switch
            .map(|s| s.value_derivative(pair.r))
            .unwrap_or((1.0, 0.0));
        if sw <= 0.0 {
            return Ok(());
        }
        // The smooth cutoff multiplies the raw count and carries no radius
        // dependence of its own, so it factors through both entries.
        let doubling = if pair.i == pair.j { 2.0 } else { 1.0 };
        pairs.push(CoordinationRadiusPair {
            i: pair.i,
            j: pair.j,
            r_ij: pair.dr,
            df_drc: doubling * sw * df_drc,
            d2f_dr_drc: doubling * (sw * d2f_dr_drc + dsw_dr * df_drc),
            d2f_drc2: doubling * sw * d2f_drc2,
        });
        Ok(())
    })?;
    Ok(pairs)
}

/// Electronegativity damping factor of the DFT-D4 covalent CN counting function.
#[inline]
pub(crate) fn d4_covcn_en_factor(en_i: f64, en_j: f64) -> f64 {
    D4_COVCN_K4 * (-((en_i - en_j).abs() + D4_COVCN_K5).powi(2) / D4_COVCN_K6).exp()
}

/// Value and `d/dr` of the DFT-D4 error-function counting function (without the
/// geometry-independent EN factor): `0.5 (1 + erf(-kcn (r - rc)/rc^norm_exp))`.
#[inline]
fn d4_covcn_count_value_derivative(r: f64, rc: f64) -> (f64, f64) {
    let rcn = rc.powf(D4_COVCN_NORM_EXP);
    let arg = D4_COVCN_KCN * (r - rc) / rcn;
    let value = 0.5 * (1.0 + erf(-arg));
    let sqrtpi = std::f64::consts::PI.sqrt();
    let derivative = -(D4_COVCN_KCN * (-arg * arg).exp()) / (sqrtpi * rcn);
    (value, derivative)
}

/// DFT-D4 covalent coordination numbers with Cartesian/strain pair derivatives.
/// Mirrors [`coordination_with_derivatives`] but uses the error-function
/// counting + EN weighting required by the D4 reference C6 interpolation.
pub fn d4_covcn_with_derivatives(
    system: &PeriodicSystem,
    options: CoordinationOptions,
) -> Result<CoordinationDerivatives> {
    let _profile = crate::profile::scope("coordination.d4_covcn_with_derivatives");
    let no_cutoff_molecule =
        system.lattice.is_none() && (options.cutoff <= 0.0 || !options.cutoff.is_finite());
    if (options.cutoff <= 0.0 || !options.cutoff.is_finite()) && !no_cutoff_molecule {
        return Err(Gfn2Error::InvalidInput("coordination cutoff must be positive for periodic systems; use a positive cutoff or a non-periodic molecule with cutoff <= 0 for all-pair CN".to_string()));
    }
    let switch = if no_cutoff_molecule {
        None
    } else {
        Some(SmoothCutoff::new(
            options.cutoff,
            options.smooth_width.max(0.0),
        )?)
    };
    let nat = system.atoms.len();
    let radii = system
        .atoms
        .iter()
        .map(|atom| covalent_radius_d3_bohr(atom.z))
        .collect::<Result<Vec<_>>>()?;
    let en = system
        .atoms
        .iter()
        .map(|atom| pauling_en(atom.z))
        .collect::<Result<Vec<_>>>()?;
    let mut cn = vec![0.0; nat];
    let mut pairs = Vec::new();
    for_each_unique_short_range_pair(system, options.cutoff, |pair| {
        let rc = radii[pair.i] + radii[pair.j];
        if rc <= DIST_EPS {
            return Ok(());
        }
        let ef = d4_covcn_en_factor(en[pair.i], en[pair.j]);
        let (raw_c, draw_c_dr) = d4_covcn_count_value_derivative(pair.r, rc);
        let raw = ef * raw_c;
        let draw_dr = ef * draw_c_dr;
        let (sw, dsw_dr) = switch
            .map(|s| s.value_derivative(pair.r))
            .unwrap_or((1.0, 0.0));
        if sw <= 0.0 {
            return Ok(());
        }
        let value = sw * raw;
        let dcn_dr = sw * draw_dr + dsw_dr * raw;
        if pair.i == pair.j {
            cn[pair.i] += 2.0 * value;
            pairs.push(CoordinationPairDerivative {
                i: pair.i,
                j: pair.i,
                r_ij: pair.dr,
                dcn_dr: 2.0 * dcn_dr,
                value: 2.0 * value,
            });
        } else {
            cn[pair.i] += value;
            cn[pair.j] += value;
            pairs.push(CoordinationPairDerivative {
                i: pair.i,
                j: pair.j,
                r_ij: pair.dr,
                dcn_dr,
                value,
            });
        }
        Ok(())
    })?;
    Ok(CoordinationDerivatives { cn, pairs })
}

/// DFT-D4 covalent coordination numbers (values only).
pub fn d4_covcn_numbers_with_options(
    system: &PeriodicSystem,
    options: CoordinationOptions,
) -> Result<Vec<f64>> {
    Ok(d4_covcn_with_derivatives(system, options)?.cn)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::system::{Atom, ANGSTROM_TO_BOHR};

    #[test]
    fn h2_covalent_bond_has_xtb_like_coordination() {
        let system = PeriodicSystem::new(
            vec![
                Atom {
                    z: 1,
                    position: Vec3::zero(),
                },
                Atom {
                    z: 1,
                    position: Vec3::new(0.740 * ANGSTROM_TO_BOHR, 0.0, 0.0),
                },
            ],
            None,
        );
        let cn = coordination_numbers(&system, 30.0).unwrap();
        assert_eq!(cn.len(), 2);
        assert!((cn[0] - cn[1]).abs() < 1.0e-14);
        // Golden value updated for XTB_LEGACY_ANGSTROM_TO_BOHR in the radii
        // tables (v0.5.0): xtb converts covalentRadD3 with the legacy Bohr
        // radius, and the oracle CN test pins the periodic reference.
        assert!(
            (cn[0] - 0.822230128671679).abs() < 1.0e-12,
            "cn[0] = {:.15}",
            cn[0]
        );
    }

    fn hcn_molecule() -> PeriodicSystem {
        // Linear HCN: deliberately heteronuclear with a large H/N electronegativity
        // spread so the DFT-D4 EN damping makes covCN clearly distinct from the
        // unweighted GFN2 dexp CN.
        PeriodicSystem::new(
            vec![
                Atom {
                    z: 1,
                    position: Vec3::new(0.0, 0.0, 0.0),
                },
                Atom {
                    z: 6,
                    position: Vec3::new(1.064 * ANGSTROM_TO_BOHR, 0.0, 0.0),
                },
                Atom {
                    z: 7,
                    position: Vec3::new(2.215 * ANGSTROM_TO_BOHR, 0.0, 0.0),
                },
            ],
            None,
        )
    }

    /// Independent reference for the DFT-D4 erf + electronegativity-weighted
    /// coordination number. The counting function (`erf`) and every constant are
    /// hardcoded here, NOT imported from the module, so this guards against:
    ///   * a regression that feeds the GFN2 `dexp` Fermi CN into D4 (the bug fixed
    ///     in v0.3.1 — `dexp` has no EN damping and a different functional form), and
    ///   * silent drift of the kcn / k4 / k5 / k6 EN-damping constants.
    fn naive_d4_covcn(system: &PeriodicSystem) -> Vec<f64> {
        let kcn = 7.5_f64;
        let k4 = 4.10451_f64;
        let k5 = 19.08857_f64;
        let k6 = 2.0 * 11.28174 * 11.28174;
        let nat = system.atoms.len();
        let mut cn = vec![0.0_f64; nat];
        for i in 0..nat {
            for j in 0..nat {
                if i == j {
                    continue;
                }
                let rc = covalent_radius_d3_bohr(system.atoms[i].z).unwrap()
                    + covalent_radius_d3_bohr(system.atoms[j].z).unwrap();
                let en_i = pauling_en(system.atoms[i].z).unwrap();
                let en_j = pauling_en(system.atoms[j].z).unwrap();
                let ef = k4 * (-((en_i - en_j).abs() + k5).powi(2) / k6).exp();
                let r = (system.atoms[i].position - system.atoms[j].position).norm();
                let arg = kcn * (r - rc) / rc;
                cn[i] += ef * 0.5 * (1.0 + crate::math::erf(-arg));
            }
        }
        cn
    }

    #[test]
    fn d4_covcn_matches_independent_erf_en_reference() {
        let system = hcn_molecule();
        let covcn = d4_covcn_numbers_with_options(&system, CoordinationOptions::default()).unwrap();
        let reference = naive_d4_covcn(&system);
        assert_eq!(covcn.len(), reference.len());
        for (i, (&got, &want)) in covcn.iter().zip(reference.iter()).enumerate() {
            assert!(
                (got - want).abs() < 1.0e-12,
                "d4 covCN[{i}] = {got} does not match independent erf+EN reference {want}"
            );
        }
    }

    #[test]
    fn d4_covcn_differs_from_dexp_cn() {
        // Guards the specific v0.3.1 regression where D4 shared the H0 `dexp` CN.
        // The EN damping must make covCN materially smaller than the unweighted dexp
        // CN on a polar molecule; if the two ever coincide, D4 is using the wrong CN.
        let system = hcn_molecule();
        let covcn = d4_covcn_numbers_with_options(&system, CoordinationOptions::default()).unwrap();
        let dexp = coordination_numbers(&system, 30.0).unwrap();
        let max_gap = covcn
            .iter()
            .zip(dexp.iter())
            .map(|(c, d)| (c - d).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_gap > 0.1,
            "D4 covCN and GFN2 dexp CN are suspiciously close (max gap {max_gap:.3e}); \
             D4 may be using the dexp CN"
        );
    }

    #[test]
    fn d4_covcn_gradient_matches_finite_difference() {
        let system = hcn_molecule();
        let deriv = d4_covcn_with_derivatives(&system, CoordinationOptions::default()).unwrap();
        let nat = system.atoms.len();
        let step = 1.0e-5;
        let cn_at = |sys: &PeriodicSystem| -> Vec<f64> {
            d4_covcn_numbers_with_options(sys, CoordinationOptions::default()).unwrap()
        };
        // For each atom move, finite-difference every CN_b and compare against the
        // analytic radial pair derivatives. A stored pair (i, j) contributes its
        // radial derivative to CN_i and CN_j; moving the ket atom j along +r_ij/r
        // raises r (the bra atom i carries the opposite sign).
        let mut max_err = 0.0_f64;
        for atom in 0..nat {
            for axis in 0..3 {
                let mut plus = system.clone();
                let mut minus = system.clone();
                match axis {
                    0 => {
                        plus.atoms[atom].position.x += step;
                        minus.atoms[atom].position.x -= step;
                    }
                    1 => {
                        plus.atoms[atom].position.y += step;
                        minus.atoms[atom].position.y -= step;
                    }
                    _ => {
                        plus.atoms[atom].position.z += step;
                        minus.atoms[atom].position.z -= step;
                    }
                }
                let cp = cn_at(&plus);
                let cm = cn_at(&minus);
                for (b, (&p_b, &m_b)) in cp.iter().zip(cm.iter()).enumerate() {
                    let fd = (p_b - m_b) / (2.0 * step);
                    let mut an = 0.0_f64;
                    for pair in &deriv.pairs {
                        let r = pair.r_ij.norm();
                        if r <= DIST_EPS || (pair.i != b && pair.j != b) {
                            continue;
                        }
                        let comp = pair.dcn_dr * pair.r_ij.to_array()[axis] / r;
                        if atom == pair.j {
                            an += comp;
                        } else if atom == pair.i {
                            an -= comp;
                        }
                    }
                    max_err = max_err.max((fd - an).abs());
                }
            }
        }
        assert!(
            max_err < 1.0e-7,
            "d4 covCN analytic pair derivatives vs finite difference: {max_err:.3e}"
        );
    }
}
