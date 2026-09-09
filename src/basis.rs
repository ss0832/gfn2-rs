// SPDX-License-Identifier: GPL-3.0-or-later
use crate::error::{Gfn2Error, Result};
use crate::params::{AngularMomentum, Gfn2Parameters};
use crate::sto::{slater_to_gauss, PrimitiveGaussian};
use crate::system::PeriodicSystem;
use std::collections::HashMap;

// GFN2-xTB was parametrized with the older eV->Eh conversion (1/27.21138505),
// not the CODATA value. xtb/tblite both use this older constant deliberately
// ("for consistency"); the GFN2 self-energies and CN shifts were fit against it,
// so reproducing GFN2 requires the same factor (a ~4.4e-8 relative offset
// otherwise propagates into every H0 diagonal and CN shift).
//
// This is the SINGLE eV -> Hartree constant for every GFN2 *parameter* the
// crate converts: the H0 diagonal `hdiag_ha` below AND the coordination-number
// self-energy slope `dhdiag/dCN = -0.1 kcn EV_TO_HARTREE`. Both halves of
// `hdiag(CN) = hdiag_ha - 0.1 kcn CN EV_TO_HARTREE` must use it, in the SCF
// (`electronic::scc_common::ao_hdiag_with_cn`) and in every path that
// differentiates that H0: `native_gradient`, `cphf`, `electronic::bloch`,
// `hessian_pulay`, `third_derivatives::response3`, `nn::param_grad`. A single
// site on the CODATA value silently desynchronizes the analytic derivatives
// from the matrix the SCF actually built - see the CHANGELOG entry for the
// CN-shift unification.
//
// The CODATA value is still correct for REPORTING computed results in eV
// (`python.rs::HARTREE_TO_EV`); that is a unit conversion for output, not a
// parameter conversion, and must not be unified with this constant.
pub const EV_TO_HARTREE: f64 = 1.0 / 27.211_385_05;

/// `nprim = 0` means: use the standard GFN2-xTB primitive-count rule.
pub const AUTO_NPRIM: usize = 0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CartesianPower {
    pub x: usize,
    pub y: usize,
    pub z: usize,
}

impl CartesianPower {
    pub const fn new(x: usize, y: usize, z: usize) -> Self {
        Self { x, y, z }
    }
    pub fn total(self) -> usize {
        self.x + self.y + self.z
    }
}

#[derive(Clone, Copy, Debug)]
pub struct CartesianComponent {
    pub power: CartesianPower,
    pub coefficient: f64,
}

impl CartesianComponent {
    pub const fn new(power: CartesianPower, coefficient: f64) -> Self {
        Self { power, coefficient }
    }
}

#[derive(Clone, Debug)]
pub struct AOBasisFunction {
    pub atom_index: usize,
    pub z: u8,
    pub shell_index: usize,
    pub shell_param_index: usize,
    pub shell_label: String,
    pub angular: AngularMomentum,
    pub cart_label: &'static str,
    pub components: Vec<CartesianComponent>,
    pub hdiag_ev: f64,
    pub hdiag_ha: f64,
    pub slater: f64,
    pub principal_n: u8,
    pub nprim: usize,
    pub reference_occ: f64,
    /// Structural valence flag: true iff this is the first shell of its angular
    /// momentum on its atom (xtb `generateValenceShellData` rule). Used for the
    /// H0 shell-pair scaling (valence vs polarization branch); NOT the same as
    /// `reference_occ > 0` (e.g. main-group empty d-shells are valence here).
    pub is_valence: bool,
    pub poly_raw: Option<f64>,
    pub kcn_raw: Option<f64>,
    pub lpar_raw: Option<f64>,
    pub primitives: Vec<PrimitiveGaussian>,
}

#[derive(Clone, Debug)]
pub struct BasisShell {
    pub atom_index: usize,
    pub z: u8,
    pub shell_param_index: usize,
    pub first_ao: usize,
    pub nao: usize,
    pub label: String,
    pub angular: AngularMomentum,
    pub hdiag_ev: f64,
    pub hdiag_ha: f64,
    pub slater: f64,
    pub principal_n: u8,
    pub nprim: usize,
    pub reference_occ: f64,
    /// Structural valence flag (first shell of its angular momentum on the atom,
    /// xtb `generateValenceShellData` rule) for the H0 shell-pair scaling.
    pub is_valence: bool,
    pub poly_raw: Option<f64>,
    pub kcn_raw: Option<f64>,
    pub lpar_raw: Option<f64>,
}

#[derive(Clone, Copy, Debug)]
pub struct BasisOptions {
    /// Set to 0 for the standard GFN2 primitive-count rule; set 1..=6 only for testing.
    pub nprim: usize,
}
impl Default for BasisOptions {
    fn default() -> Self {
        Self { nprim: AUTO_NPRIM }
    }
}

#[derive(Clone, Debug)]
pub struct BasisSet {
    pub aos: Vec<AOBasisFunction>,
    pub shells: Vec<BasisShell>,
    pub reference_electrons: Vec<f64>,
    pub total_reference_electrons: f64,
}

impl BasisSet {
    pub fn build(
        system: &PeriodicSystem,
        params: &Gfn2Parameters,
        options: BasisOptions,
    ) -> Result<Self> {
        let mut aos = Vec::new();
        let mut shells_out = Vec::new();
        let mut reference_electrons = Vec::with_capacity(system.atoms.len());
        // Cache key: element Z, shell slot, primitive count.
        //
        // Sharing is only sound when the Slater exponents are element-wise. An
        // NN-xTB overlay makes them PER ATOM, so no two atoms could ever share
        // a template; keying on the atom index expressed that, but it also
        // meant every lookup missed while still paying `template.clone()` to
        // insert an entry nothing would ever read. The basis is rebuilt once
        // per finite-difference probe on the NN path, so that was a wasted
        // clone of the primitive/component vectors for every shell of every
        // probe. The cache is therefore simply DISABLED under an overlay.
        let template_cache: HashMap<
            (u8, usize, usize),
            (
                Vec<(&'static str, Vec<CartesianComponent>)>,
                usize,
                Vec<PrimitiveGaussian>,
                f64,
                f64,
            ),
        > = HashMap::new();
        // `None` disables the cache entirely (see above).
        let mut template_cache = if params.atom_overlay.is_some() {
            None
        } else {
            Some(template_cache)
        };
        for (atom_index, atom) in system.atoms.iter().enumerate() {
            let elem = params.element_for_atom(atom_index, atom.z)?;

            let mut atom_ref = 0.0;
            // First-occurrence-of-l tracker for the structural valence flag
            // (xtb `generateValenceShellData`): the first shell of each angular
            // momentum on the atom is valence, later same-l shells are not.
            let mut seen_l = [false; 5];
            for (shell_param_index, shell) in elem.shells.iter().enumerate() {
                let first_ao = aos.len();
                let l_index = match shell.l {
                    AngularMomentum::S => 0,
                    AngularMomentum::P => 1,
                    AngularMomentum::D => 2,
                    AngularMomentum::F => 3,
                    AngularMomentum::G => 4,
                };
                let is_valence = !seen_l[l_index];
                seen_l[l_index] = true;
                let cache_key = (atom.z, shell_param_index, options.nprim);
                let cached = template_cache
                    .as_ref()
                    .and_then(|c| c.get(&cache_key).cloned());
                let (components, nprim, base_primitives, shell_ref, per_ao_ref) =
                    match cached {
                        Some(template) => template,
                        None => {
                            let components = spherical_components(shell.l)?;
                            let nprim = if options.nprim == AUTO_NPRIM {
                                gfn2_number_of_primitives(atom.z, shell.principal_n, shell.l)?
                            } else {
                                options.nprim
                            };
                            let base_primitives = slater_to_gauss(
                                nprim,
                                shell.principal_n,
                                shell.l,
                                shell.slater,
                                true,
                            )?;
                            let shell_ref = gfn2_reference_occupation(atom.z, shell.l);
                            let per_ao_ref = if components.is_empty() {
                                0.0
                            } else {
                                shell_ref / components.len() as f64
                            };
                            let template =
                                (components, nprim, base_primitives, shell_ref, per_ao_ref);
                            if let Some(cache) = template_cache.as_mut() {
                                cache.insert(cache_key, template.clone());
                            }
                            template
                        }
                    };
                let shell_index = shells_out.len();
                for (cart_label, component_terms) in &components {
                    aos.push(AOBasisFunction {
                        atom_index,
                        z: atom.z,
                        shell_index,
                        shell_param_index,
                        shell_label: shell.label.clone(),
                        angular: shell.l,
                        cart_label: *cart_label,
                        components: component_terms.clone(),
                        hdiag_ev: shell.level_ev,
                        hdiag_ha: shell.level_ev * EV_TO_HARTREE,
                        slater: shell.slater,
                        principal_n: shell.principal_n,
                        nprim,
                        reference_occ: per_ao_ref,
                        is_valence,
                        poly_raw: shell.poly_raw,
                        kcn_raw: shell.kcn_raw,
                        lpar_raw: shell.lpar_raw,
                        primitives: base_primitives.clone(),
                    });
                }
                let nao = aos.len() - first_ao;
                shells_out.push(BasisShell {
                    atom_index,
                    z: atom.z,
                    shell_param_index,
                    first_ao,
                    nao,
                    label: shell.label.clone(),
                    angular: shell.l,
                    hdiag_ev: shell.level_ev,
                    hdiag_ha: shell.level_ev * EV_TO_HARTREE,
                    slater: shell.slater,
                    principal_n: shell.principal_n,
                    nprim,
                    reference_occ: shell_ref,
                    is_valence,
                    poly_raw: shell.poly_raw,
                    kcn_raw: shell.kcn_raw,
                    lpar_raw: shell.lpar_raw,
                });
                atom_ref += shell_ref;
            }
            reference_electrons.push(atom_ref);
        }
        let total_reference_electrons = reference_electrons.iter().sum();
        Ok(Self {
            aos,
            shells: shells_out,
            reference_electrons,
            total_reference_electrons,
        })
    }

    pub fn len(&self) -> usize {
        self.aos.len()
    }
    pub fn is_empty(&self) -> bool {
        self.aos.is_empty()
    }

    pub fn ao_reference_occupations(&self) -> Vec<f64> {
        self.aos.iter().map(|ao| ao.reference_occ).collect()
    }

    pub fn shell_of_ao(&self, ao: usize) -> &BasisShell {
        &self.shells[self.aos[ao].shell_index]
    }
}

pub fn gfn2_number_of_primitives(z: u8, principal_n: u8, l: AngularMomentum) -> Result<usize> {
    use AngularMomentum::*;
    let nprim = if z <= 2 {
        match l {
            S => 3,
            P => 4,
            D => 3,
            F => 4,
            G => 0,
        }
    } else {
        match l {
            S | P => {
                if principal_n > 5 {
                    6
                } else {
                    4
                }
            }
            D => 3,
            F => 4,
            G => 0,
        }
    };
    if nprim == 0 {
        return Err(Gfn2Error::InvalidInput(format!(
            "GFN2 primitive-count rule has no support for shell n={principal_n} l={l:?} on Z={z}"
        )));
    }
    Ok(nprim)
}

/// GFN2 reference occupation by angular shell. This table is part of the model
/// definition and is not present in `param_gfn2-xtb.txt`.
pub fn gfn2_reference_occupation(z: u8, l: AngularMomentum) -> f64 {
    let zi = z as usize;
    if zi >= GFN2_REFERENCE_OCC.len() {
        return 0.0;
    }
    match l {
        AngularMomentum::S => GFN2_REFERENCE_OCC[zi][0],
        AngularMomentum::P => GFN2_REFERENCE_OCC[zi][1],
        AngularMomentum::D => GFN2_REFERENCE_OCC[zi][2],
        AngularMomentum::F | AngularMomentum::G => 0.0,
    }
}

/// Neutral valence-electron count used as n0 for atom-resolved Mulliken charges.
pub fn neutral_valence_electrons(z: u8) -> f64 {
    let zi = z as usize;
    if zi >= GFN2_REFERENCE_OCC.len() {
        return z as f64;
    }
    GFN2_REFERENCE_OCC[zi].iter().sum()
}

fn spherical_components(
    l: AngularMomentum,
) -> Result<Vec<(&'static str, Vec<CartesianComponent>)>> {
    let sqrt3 = 3.0_f64.sqrt();
    let sqrt3_over_2 = sqrt3 / 2.0;
    match l {
        AngularMomentum::S => Ok(vec![(
            "s",
            vec![CartesianComponent::new(CartesianPower::new(0, 0, 0), 1.0)],
        )]),
        AngularMomentum::P => Ok(vec![
            (
                "px",
                vec![CartesianComponent::new(CartesianPower::new(1, 0, 0), 1.0)],
            ),
            (
                "py",
                vec![CartesianComponent::new(CartesianPower::new(0, 1, 0), 1.0)],
            ),
            (
                "pz",
                vec![CartesianComponent::new(CartesianPower::new(0, 0, 1), 1.0)],
            ),
        ]),
        // Six Cartesian d primitives are transformed to the five real spherical
        // d functions; mixed Cartesian terms carry sqrt(3).
        AngularMomentum::D => Ok(vec![
            (
                "dx2-y2",
                vec![
                    CartesianComponent::new(CartesianPower::new(2, 0, 0), sqrt3_over_2),
                    CartesianComponent::new(CartesianPower::new(0, 2, 0), -sqrt3_over_2),
                ],
            ),
            (
                "dz2",
                vec![
                    CartesianComponent::new(CartesianPower::new(2, 0, 0), 0.5),
                    CartesianComponent::new(CartesianPower::new(0, 2, 0), 0.5),
                    CartesianComponent::new(CartesianPower::new(0, 0, 2), -1.0),
                ],
            ),
            (
                "dxy",
                vec![CartesianComponent::new(CartesianPower::new(1, 1, 0), sqrt3)],
            ),
            (
                "dxz",
                vec![CartesianComponent::new(CartesianPower::new(1, 0, 1), sqrt3)],
            ),
            (
                "dyz",
                vec![CartesianComponent::new(CartesianPower::new(0, 1, 1), sqrt3)],
            ),
        ]),
        AngularMomentum::F | AngularMomentum::G => Err(Gfn2Error::InvalidInput(format!(
            "integral engine currently implements s, p, d shells; got {l:?}"
        ))),
    }
}

const GFN2_REFERENCE_OCC: [[f64; 3]; 87] = [
    [0.0, 0.0, 0.0],  // Z=0
    [1.0, 0.0, 0.0],  // Z=1
    [2.0, 0.0, 0.0],  // Z=2
    [1.0, 0.0, 0.0],  // Z=3
    [2.0, 0.0, 0.0],  // Z=4
    [2.0, 1.0, 0.0],  // Z=5
    [1.0, 3.0, 0.0],  // Z=6
    [1.5, 3.5, 0.0],  // Z=7
    [2.0, 4.0, 0.0],  // Z=8
    [2.0, 5.0, 0.0],  // Z=9
    [2.0, 6.0, 0.0],  // Z=10
    [1.0, 0.0, 0.0],  // Z=11
    [2.0, 0.0, 0.0],  // Z=12
    [2.0, 1.0, 0.0],  // Z=13
    [1.5, 2.5, 0.0],  // Z=14
    [1.5, 3.5, 0.0],  // Z=15
    [2.0, 4.0, 0.0],  // Z=16
    [2.0, 5.0, 0.0],  // Z=17
    [2.0, 6.0, 0.0],  // Z=18
    [1.0, 0.0, 0.0],  // Z=19
    [2.0, 0.0, 0.0],  // Z=20
    [1.0, 1.0, 1.0],  // Z=21
    [1.0, 1.0, 2.0],  // Z=22
    [1.0, 1.0, 3.0],  // Z=23
    [1.0, 1.0, 4.0],  // Z=24
    [1.0, 1.0, 5.0],  // Z=25
    [1.0, 1.0, 6.0],  // Z=26
    [1.0, 1.0, 7.0],  // Z=27
    [1.0, 1.0, 8.0],  // Z=28
    [1.0, 0.0, 10.0], // Z=29
    [2.0, 0.0, 0.0],  // Z=30
    [2.0, 1.0, 0.0],  // Z=31
    [1.5, 2.5, 0.0],  // Z=32
    [1.5, 3.5, 0.0],  // Z=33
    [2.0, 4.0, 0.0],  // Z=34
    [2.0, 5.0, 0.0],  // Z=35
    [2.0, 6.0, 0.0],  // Z=36
    [1.0, 0.0, 0.0],  // Z=37
    [2.0, 0.0, 0.0],  // Z=38
    [1.0, 1.0, 1.0],  // Z=39
    [1.0, 1.0, 2.0],  // Z=40
    [1.0, 1.0, 3.0],  // Z=41
    [1.0, 1.0, 4.0],  // Z=42
    [1.0, 1.0, 5.0],  // Z=43
    [1.0, 1.0, 6.0],  // Z=44
    [1.0, 1.0, 7.0],  // Z=45
    [1.0, 1.0, 8.0],  // Z=46
    [1.0, 0.0, 10.0], // Z=47
    [2.0, 0.0, 0.0],  // Z=48
    [2.0, 1.0, 0.0],  // Z=49
    [2.0, 2.0, 0.0],  // Z=50
    [2.0, 3.0, 0.0],  // Z=51
    [2.0, 4.0, 0.0],  // Z=52
    [2.0, 5.0, 0.0],  // Z=53
    [2.0, 6.0, 0.0],  // Z=54
    [1.0, 0.0, 0.0],  // Z=55
    [2.0, 0.0, 0.0],  // Z=56
    [1.0, 1.0, 1.0],  // Z=57
    [1.0, 1.0, 1.0],  // Z=58
    [1.0, 1.0, 1.0],  // Z=59
    [1.0, 1.0, 1.0],  // Z=60
    [1.0, 1.0, 1.0],  // Z=61
    [1.0, 1.0, 1.0],  // Z=62
    [1.0, 1.0, 1.0],  // Z=63
    [1.0, 1.0, 1.0],  // Z=64
    [1.0, 1.0, 1.0],  // Z=65
    [1.0, 1.0, 1.0],  // Z=66
    [1.0, 1.0, 1.0],  // Z=67
    [1.0, 1.0, 1.0],  // Z=68
    [1.0, 1.0, 1.0],  // Z=69
    [1.0, 1.0, 1.0],  // Z=70
    [1.0, 1.0, 1.0],  // Z=71
    [1.0, 1.0, 2.0],  // Z=72
    [1.0, 1.0, 3.0],  // Z=73
    [1.0, 1.0, 4.0],  // Z=74
    [1.0, 1.0, 5.0],  // Z=75
    [1.0, 1.0, 6.0],  // Z=76
    [1.0, 1.0, 7.0],  // Z=77
    [1.0, 1.0, 8.0],  // Z=78
    [1.0, 0.0, 10.0], // Z=79
    [2.0, 0.0, 0.0],  // Z=80
    [2.0, 1.0, 0.0],  // Z=81
    [2.0, 2.0, 0.0],  // Z=82
    [2.0, 3.0, 0.0],  // Z=83
    [2.0, 4.0, 0.0],  // Z=84
    [2.0, 5.0, 0.0],  // Z=85
    [2.0, 6.0, 0.0],  // Z=86
];
