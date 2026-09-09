// SPDX-License-Identifier: GPL-3.0-or-later
use crate::error::{Gfn2Error, Result};
use std::collections::{BTreeSet, HashMap};
use std::env;
use std::fs;
use std::path::Path;
use std::str::FromStr;

pub const GFN2_PARAM_ENV: &str = "GFN2_XTB_PARAM";

/// The bundled GFN2-xTB parameter file.
///
/// Provenance: copied verbatim from the `xtb` repository
/// (<https://github.com/grimme-lab/xtb>, tag `bleed`,
/// commit `2b5cd4829290775e575807daee21560f851ff7e1`), file `param_gfn2-xtb.txt`.
/// xtb is distributed under LGPL-3.0-or-later (dual GPL-3.0-or-later), which is
/// compatible with this crate's GPL-3.0-or-later license; see
/// `THIRD_PARTY_NOTICES.md`. Method reference: C. Bannwarth, S. Ehlert,
/// S. Grimme, J. Chem. Theory Comput. 15, 1652 (2019), DOI
/// 10.1021/acs.jctc.8b01176.
///
/// The parameter file itself carries no licence header, so the notice of the
/// xtb source that defines the method is retained here verbatim (see also
/// `NOTICE` § 1 and `LICENSES/LGPL-3.0-or-later.txt`). Upstream notice
/// (verbatim, `src/xtb/gfn2.f90` at the same commit):
///
/// ```text
/// ! This file is part of xtb.
/// !
/// ! Copyright (C) 2019-2020 Sebastian Ehlert
/// !
/// ! xtb is free software: you can redistribute it and/or modify it under
/// ! the terms of the GNU Lesser General Public License as published by
/// ! the Free Software Foundation, either version 3 of the License, or
/// ! (at your option) any later version.
/// !
/// ! xtb is distributed in the hope that it will be useful,
/// ! but WITHOUT ANY WARRANTY; without even the implied warranty of
/// ! MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
/// ! GNU Lesser General Public License for more details.
/// !
/// ! You should have received a copy of the GNU Lesser General Public License
/// ! along with xtb.  If not, see <https://www.gnu.org/licenses/>.
/// ```
pub const BUNDLED_GFN2_PARAM_TEXT: &str = include_str!("../data/param_gfn2-xtb.txt");

/// Environment variable holding an Ln-xTB overlay parameter-file path.
///
/// The Ln-xTB lanthanide re-parametrization is **not bundled**, unlike the
/// GFN2-xTB and spGFN2 parameter files above. Its values come from the
/// Supporting Information of a subscription journal article whose publisher's
/// terms of use prohibit incorporating downloaded material into a repository,
/// and this crate is published to GitHub, crates.io and PyPI - three
/// repositories. Attribution does not cure a contract term, so the numbers are
/// simply not redistributed. See `docs/lnxtb_licensing.md` for the full
/// assessment, including the finding that copyright in Supporting Information
/// stays with the AUTHOR (Wiley holds only a non-exclusive licence).
///
/// Users who have the article generate the file themselves with
/// `scripts/extract_lnxtb_params.py`, which reads Supporting Information
/// Table S62 - already printed in this exact `$Z=` format - and writes a file
/// for `--ln-xtb-param` / this variable.
///
/// Citation: Y.-Y. Zhang, "New Optimized Parameters of Extended Tight-Binding
/// Method Ln-xTB (Ln = La-Lu) to Explore Lanthanide Molecular Chemistry",
/// *J. Comput. Chem.* **47**(4), e70321 (2026), DOI 10.1002/jcc.70321.
pub const LNXTB_PARAM_ENV: &str = "GFN2_LNXTB_PARAM";

/// Where a parameter set was resolved from. See [`resolve_param_source`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ParamSource {
    /// An explicitly supplied path (e.g. CLI `--param` or a Python kwarg).
    Explicit(String),
    /// The path taken from the `GFN2_XTB_PARAM` environment variable.
    Environment(String),
    /// The parameter file bundled into the binary (see [`BUNDLED_GFN2_PARAM_TEXT`]).
    Bundled,
}

impl ParamSource {
    pub fn describe(&self) -> String {
        match self {
            Self::Explicit(path) => format!("explicit path `{path}`"),
            Self::Environment(path) => format!("{GFN2_PARAM_ENV} path `{path}`"),
            Self::Bundled => "bundled param_gfn2-xtb.txt (xtb tag `bleed`, 2b5cd48)".to_string(),
        }
    }
}

/// Resolve which parameter source to use: an explicit path wins, then the
/// `GFN2_XTB_PARAM` environment variable, then the bundled default.
pub fn resolve_param_source(explicit: Option<&str>) -> ParamSource {
    if let Some(path) = explicit {
        let trimmed = path.trim();
        if !trimmed.is_empty() {
            return ParamSource::Explicit(trimmed.to_string());
        }
    }
    match env::var(GFN2_PARAM_ENV) {
        Ok(path) if !path.trim().is_empty() => ParamSource::Environment(path.trim().to_string()),
        _ => ParamSource::Bundled,
    }
}

/// Legacy path-only resolution (explicit > environment). Errors when neither is
/// set; new code should prefer [`Gfn2Parameters::load`], which falls back to the
/// bundled parameter file instead of failing.
pub fn resolve_param_path(explicit: Option<&str>) -> Result<String> {
    if let Some(path) = explicit {
        let trimmed = path.trim();
        if !trimmed.is_empty() {
            return Ok(trimmed.to_string());
        }
    }
    env::var(GFN2_PARAM_ENV).map_err(|_| {
        Gfn2Error::InvalidInput(format!(
            "missing parameter file; pass --param FILE or set {GFN2_PARAM_ENV}"
        ))
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AngularMomentum {
    S,
    P,
    D,
    F,
    G,
}

impl AngularMomentum {
    pub fn from_char(c: char) -> Option<Self> {
        match c.to_ascii_lowercase() {
            's' => Some(Self::S),
            'p' => Some(Self::P),
            'd' => Some(Self::D),
            'f' => Some(Self::F),
            'g' => Some(Self::G),
            _ => None,
        }
    }
    pub fn key_suffix(self) -> &'static str {
        match self {
            Self::S => "S",
            Self::P => "P",
            Self::D => "D",
            Self::F => "F",
            Self::G => "G",
        }
    }
    pub fn degeneracy(self) -> usize {
        match self {
            Self::S => 1,
            Self::P => 3,
            Self::D => 5,
            Self::F => 7,
            Self::G => 9,
        }
    }
}

#[derive(Clone, Debug)]
pub struct ShellParam {
    pub label: String,
    pub principal_n: u8,
    pub l: AngularMomentum,
    pub level_ev: f64,
    pub slater: f64,
    pub kcn_raw: Option<f64>,
    pub poly_raw: Option<f64>,
    pub lpar_raw: Option<f64>,
    /// Shell-resolved multiplier on the third-order kernel `kappa_{a,l}`
    /// (the NN-xTB paper's learnable `K_{a,l}`). 1.0 in every parameter file
    /// (the file has no such column); only the NN overlay shifts it.
    pub third_scale: f64,
}

#[derive(Clone, Debug)]
pub struct ElementParam {
    pub z: u8,
    pub ao_raw: String,
    pub shells: Vec<ShellParam>,
    pub gam: f64,
    pub gam3_raw: f64,
    pub dpol_raw: f64,
    pub qpol_raw: f64,
    pub repa: f64,
    pub repb: f64,
    pub raw: HashMap<String, Vec<f64>>,
}

impl ElementParam {
    #[inline]
    pub fn gam3_model(&self) -> f64 {
        self.gam3_raw * 0.1
    }
    /// Shell-resolved third-order multiplier `K_{a,l}` for the first shell
    /// with angular momentum `l` (1.0 when the element has no such shell —
    /// the kernel for an absent shell is never evaluated).
    #[inline]
    pub fn third_order_scale_for(&self, l: AngularMomentum) -> f64 {
        self.shells
            .iter()
            .find(|s| s.l == l)
            .map(|s| s.third_scale)
            .unwrap_or(1.0)
    }
    #[inline]
    pub fn dipole_kernel_model(&self) -> f64 {
        self.dpol_raw * 0.01
    }
    #[inline]
    pub fn quadrupole_kernel_model(&self) -> f64 {
        self.qpol_raw * 0.01
    }
}

#[derive(Clone, Copy, Debug)]
pub struct MultipoleDamping {
    pub dmp3: f64,
    pub dmp5: f64,
    pub kexp: f64,
    pub shift: f64,
    pub rmax: f64,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum ParameterTarget {
    Global { key: String },
    Element { z: u8, key: String, index: usize },
    Pair { za: u8, zb: u8 },
}

impl ParameterTarget {
    pub fn value(&self, params: &Gfn2Parameters) -> Result<f64> {
        match self {
            Self::Global { key } => params.required_global(key),
            Self::Element { z, key, index } => params.get_element_value(*z, key, *index),
            Self::Pair { za, zb } => Ok(params.pair_scaling(*za, *zb)),
        }
    }

    pub fn set_value(&self, params: &mut Gfn2Parameters, value: f64) -> Result<()> {
        match self {
            Self::Global { key } => {
                params.set_global(key, value);
                Ok(())
            }
            Self::Element { z, key, index } => params.set_element_value(*z, key, *index, value),
            Self::Pair { za, zb } => {
                params.set_pair_scaling(*za, *zb, value);
                Ok(())
            }
        }
    }

    pub fn label(&self) -> String {
        match self {
            Self::Global { key } => format!("glob:{key}"),
            Self::Element { z, key, index } => format!("elem:{z}:{key}:{index}"),
            Self::Pair { za, zb } => format!("pair:{za}:{zb}"),
        }
    }
}

impl FromStr for ParameterTarget {
    type Err = Gfn2Error;

    fn from_str(spec: &str) -> Result<Self> {
        let parts = spec.split(':').collect::<Vec<_>>();
        match parts.as_slice() {
            ["glob", key] | ["global", key] => Ok(Self::Global {
                key: key.to_ascii_lowercase(),
            }),
            ["elem", z, key] | ["element", z, key] => Ok(Self::Element {
                z: parse_target_z(z)?,
                key: key.to_ascii_uppercase(),
                index: 0,
            }),
            ["elem", z, key, index] | ["element", z, key, index] => Ok(Self::Element {
                z: parse_target_z(z)?,
                key: key.to_ascii_uppercase(),
                index: parse_target_index(index)?,
            }),
            ["pair", za, zb] => Ok(Self::Pair {
                za: parse_target_z(za)?,
                zb: parse_target_z(zb)?,
            }),
            _ => Err(Gfn2Error::InvalidInput(format!(
                "invalid parameter target `{spec}`; use glob:name, elem:Z:KEY[:INDEX], or pair:ZA:ZB"
            ))),
        }
    }
}

/// **EXPERIMENTAL (NN-xTB)** per-atom parameter overlay: fully materialized
/// element blocks — the GFN2 baseline plus the network's environment-dependent
/// additive shifts — one per atom of a specific geometry.
///
/// With `atom_overlay == None`, every accessor returns the plain per-element
/// data bit-identically (the standard GFN2 path pays only an `Option`
/// discriminant check). Overlays are geometry-specific: they must be rebuilt
/// whenever the atom count or ordering changes, and consumers address them
/// through [`Gfn2Parameters::element_for_atom`].
///
/// Scope note (v0.5.0): the overlay carries the element-block parameters,
/// (via the cloned `globpar` of the overlaid parameter set) the global
/// scalings, the per-atom Pauling EN, and the four RADIUS classes
/// (`atom.rcov` / `atom.arad` / `atom.mprad` / `atom.mpvcn`). The radii do
/// not move the basis, so every derivative machine only needs to READ the
/// per-atom values — geometry derivatives at fixed radii are unchanged
/// calculus; only radius-direction second derivatives (the NN Hessian's
/// Eq. 25 radius families) are new calculus and are staged separately.
#[derive(Clone, Debug, Default)]
pub struct AtomOverlay {
    pub per_atom: Vec<ElementParam>,
    /// Per-atom Pauling electronegativities for the H0 `enscale` factor (the
    /// NN-xTB learnable `en`). Empty means "use the element table for every
    /// atom"; when populated it must hold one value per atom (the table value
    /// plus the head shift, so a zero shift is bit-identical to the table).
    pub per_atom_en: Vec<f64>,
    /// Per-atom coordination-number counting radii (the NN-xTB learnable
    /// `atom.rcov`; SI label `R_atom`). Baseline:
    /// [`crate::data_tables::covalent_radius_d3_bohr`]. Same
    /// empty-means-table / materialized-value contract as `per_atom_en`.
    /// Feeds the GFN2 CN only — the D4 covCN keeps its own frozen radii.
    pub per_atom_cn_radius: Vec<f64>,
    /// Per-atom H0 polynomial-scaling radii (the NN-xTB learnable
    /// `atom.arad`; SI label `R_cov`). Baseline:
    /// [`crate::data_tables::atomic_radius_bohr`].
    pub per_atom_poly_radius: Vec<f64>,
    /// Per-atom AES damping base radii (the NN-xTB learnable `atom.mprad`;
    /// SI label `R0`). Baseline:
    /// [`crate::data_tables::multipole_radius_bohr`].
    pub per_atom_multipole_radius: Vec<f64>,
    /// Per-atom AES damping valence coordination numbers (the NN-xTB
    /// learnable `atom.mpvcn`). Baseline:
    /// [`crate::data_tables::multipole_valence_cn`].
    pub per_atom_multipole_valence_cn: Vec<f64>,
}

#[derive(Clone, Debug, Default)]
pub struct Gfn2Parameters {
    pub info: HashMap<String, String>,
    pub globpar: HashMap<String, f64>,
    pub elements: HashMap<u8, ElementParam>,
    pub pairpar: HashMap<(u8, u8), f64>,
    /// Experimental NN-xTB per-atom overlay; `None` (the default) is the
    /// standard element-wise GFN2 parameterization.
    pub atom_overlay: Option<AtomOverlay>,
}

impl Gfn2Parameters {
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        Self::from_str(&fs::read_to_string(path)?)
    }

    /// Parse the parameter file bundled into the binary
    /// ([`BUNDLED_GFN2_PARAM_TEXT`]; xtb tag `bleed`, commit `2b5cd48`).
    pub fn bundled_gfn2() -> Result<Self> {
        Self::from_str(BUNDLED_GFN2_PARAM_TEXT)
    }

    /// Load parameters with the standard resolution order:
    /// explicit path > `GFN2_XTB_PARAM` environment variable > bundled default.
    pub fn load(explicit: Option<&str>) -> Result<Self> {
        match resolve_param_source(explicit) {
            ParamSource::Explicit(path) | ParamSource::Environment(path) => {
                Self::from_file(&path)
            }
            ParamSource::Bundled => Self::bundled_gfn2(),
        }
    }

    /// Load the Ln-xTB lanthanide overlay: an explicit path wins, then the
    /// `GFN2_LNXTB_PARAM` environment variable ([`LNXTB_PARAM_ENV`]).
    ///
    /// There is deliberately NO bundled fallback - see [`LNXTB_PARAM_ENV`] for
    /// why - so a caller that supplies neither gets an error naming both
    /// inputs and the generator script, rather than silently plain GFN2
    /// lanthanides that would look like a converged Ln-xTB result.
    pub fn load_lnxtb_overlay(explicit: Option<&str>) -> Result<Self> {
        let path = explicit
            .map(str::trim)
            .filter(|p| !p.is_empty())
            .map(str::to_string)
            .or_else(|| {
                std::env::var(LNXTB_PARAM_ENV)
                    .ok()
                    .map(|v| v.trim().to_string())
                    .filter(|v| !v.is_empty())
            })
            .ok_or_else(|| {
                Gfn2Error::InvalidInput(format!(
                    "Ln-xTB requested but no overlay parameter file was given. The Ln-xTB \
                     parameters are NOT bundled (their source article's publisher terms \
                     forbid redistributing them; see docs/lnxtb_licensing.md in the source \
                     repository, which a pip or crates.io install does not carry). Supply one \
                     with --ln-xtb-param PATH or the {LNXTB_PARAM_ENV} environment \
                     variable. To produce the file from your own copy of the article's \
                     Supporting Information, run scripts/extract_lnxtb_params.py from a \
                     checkout of the source repository; that script ships in no package, so \
                     a pip or crates.io install does not have it \
                     (Zhang, J. Comput. Chem. 47(4), e70321 (2026), DOI 10.1002/jcc.70321)."
                ))
            })?;
        Self::from_file(&path)
    }

    /// Replace the lanthanide blocks (Z=57-71) with the Ln-xTB
    /// re-parametrization. Call after loading the base GFN2-xTB parameters.
    ///
    /// 4f electrons are f-in-core. The Ln-xTB reference protocol (verified
    /// against the SI energies) sets the number of unpaired electrons to the
    /// Ln(III) 4f unpaired count, parity-floored for even-electron systems:
    /// La/Ce/Yb/Lu 0, Pr/Nd/Er/Tm 2, Pm/Sm/Dy/Ho 4, Eu/Gd/Tb 6.
    pub fn apply_lnxtb_overlay(&mut self, explicit: Option<&str>) -> Result<()> {
        let overlay = Self::load_lnxtb_overlay(explicit)?;
        self.apply_element_overlay(&overlay);
        Ok(())
    }

    /// Replace element blocks (and merge any `$globpar`/`$pairpar` entries) with
    /// the ones present in `overlay`. Elements absent from the overlay are kept
    /// unchanged. Used for drop-in re-parametrizations such as Ln-xTB.
    pub fn apply_element_overlay(&mut self, overlay: &Gfn2Parameters) {
        for (z, element) in &overlay.elements {
            self.elements.insert(*z, element.clone());
        }
        for (key, value) in &overlay.globpar {
            self.globpar.insert(key.clone(), *value);
        }
        for (pair, value) in &overlay.pairpar {
            self.pairpar.insert(*pair, *value);
        }
    }

    pub fn from_str(text: &str) -> Result<Self> {
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        enum Section {
            None,
            Info,
            Globpar,
            Pairpar,
            Element,
        }
        let mut out = Self::default();
        let mut section = Section::None;
        let mut builder: Option<ElementBuilder> = None;
        for (idx, raw_line) in text.lines().enumerate() {
            let line_no = idx + 1;
            let line = raw_line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            if line.starts_with("$info") {
                finish_element(&mut out, &mut builder, line_no)?;
                section = Section::Info;
                continue;
            }
            if line.starts_with("$globpar") {
                finish_element(&mut out, &mut builder, line_no)?;
                section = Section::Globpar;
                continue;
            }
            if line.starts_with("$pairpar") {
                finish_element(&mut out, &mut builder, line_no)?;
                section = Section::Pairpar;
                continue;
            }
            if line.starts_with("$Z=") {
                finish_element(&mut out, &mut builder, line_no)?;
                builder = Some(ElementBuilder::new(parse_z_header(line, line_no)?));
                section = Section::Element;
                continue;
            }
            if line.starts_with("$end") {
                finish_element(&mut out, &mut builder, line_no)?;
                section = Section::None;
                continue;
            }
            match section {
                Section::Info => parse_info_line(&mut out.info, line),
                Section::Globpar => parse_globpar_line(&mut out.globpar, line, line_no)?,
                Section::Pairpar => parse_pairpar_line(&mut out.pairpar, line, line_no)?,
                Section::Element => builder
                    .as_mut()
                    .ok_or_else(|| Gfn2Error::Parse {
                        line: line_no,
                        message: "element data encountered before $Z header".to_string(),
                    })?
                    .parse_line(line, line_no)?,
                Section::None => {
                    return Err(Gfn2Error::Parse {
                        line: line_no,
                        message: format!("data outside a section: {line}"),
                    })
                }
            }
        }
        finish_element(&mut out, &mut builder, text.lines().count())?;
        Ok(out)
    }

    pub fn element(&self, z: u8) -> Result<&ElementParam> {
        self.elements.get(&z).ok_or(Gfn2Error::MissingElement(z))
    }

    /// Element parameters for a specific ATOM of the current geometry.
    ///
    /// Identical to [`Gfn2Parameters::element`] unless an experimental NN-xTB
    /// [`AtomOverlay`] is installed, in which case the atom's materialized
    /// (baseline + shift) block is returned. Call sites that evaluate
    /// atom-resolved physics (basis construction, on-site hardness, third
    /// order, multipole kernels, repulsion) should use this accessor with the
    /// atom index; pair- or table-level lookups with no atom context keep
    /// using `element`.
    #[inline]
    pub fn element_for_atom(&self, atom_index: usize, z: u8) -> Result<&ElementParam> {
        if let Some(overlay) = &self.atom_overlay {
            return overlay.per_atom.get(atom_index).ok_or_else(|| {
                Gfn2Error::InvalidInput(format!(
                    "atom overlay has {} atoms but atom {atom_index} was requested",
                    overlay.per_atom.len()
                ))
            });
        }
        self.element(z)
    }

    /// Pauling electronegativity for one ATOM: the NN-xTB per-atom overlay
    /// value when present, else the element table
    /// ([`crate::data_tables::pauling_en`]). Every H0 `enscale` consumer must
    /// use this accessor (not the bare table) so the learnable `en` reaches
    /// the Hamiltonian consistently across SCF/gradient/CPHF/k-point paths.
    #[inline]
    pub fn pauling_en_for_atom(&self, atom_index: usize, z: u8) -> Result<f64> {
        if let Some(overlay) = &self.atom_overlay {
            if !overlay.per_atom_en.is_empty() {
                return overlay.per_atom_en.get(atom_index).copied().ok_or_else(|| {
                    Gfn2Error::InvalidInput(format!(
                        "atom overlay has {} EN values but atom {atom_index} was requested",
                        overlay.per_atom_en.len()
                    ))
                });
            }
        }
        crate::data_tables::pauling_en(z)
    }

    /// CN counting radius for one ATOM (learnable `atom.rcov`): overlay value
    /// when present, else [`crate::data_tables::covalent_radius_d3_bohr`].
    /// Every GFN2 coordination-number consumer (values AND geometry-derivative
    /// jets) must use this accessor; the D4 covCN keeps its own frozen radii.
    #[inline]
    pub fn cn_radius_for_atom(&self, atom_index: usize, z: u8) -> Result<f64> {
        if let Some(overlay) = &self.atom_overlay {
            if !overlay.per_atom_cn_radius.is_empty() {
                return overlay
                    .per_atom_cn_radius
                    .get(atom_index)
                    .copied()
                    .ok_or_else(|| {
                        Gfn2Error::InvalidInput(format!(
                            "atom overlay has {} CN radii but atom {atom_index} was requested",
                            overlay.per_atom_cn_radius.len()
                        ))
                    });
            }
        }
        crate::data_tables::covalent_radius_d3_bohr(z)
    }

    /// H0 polynomial-scaling radius for one ATOM (learnable `atom.arad`):
    /// overlay value when present, else
    /// [`crate::data_tables::atomic_radius_bohr`].
    #[inline]
    pub fn poly_radius_for_atom(&self, atom_index: usize, z: u8) -> Result<f64> {
        if let Some(overlay) = &self.atom_overlay {
            if !overlay.per_atom_poly_radius.is_empty() {
                return overlay
                    .per_atom_poly_radius
                    .get(atom_index)
                    .copied()
                    .ok_or_else(|| {
                        Gfn2Error::InvalidInput(format!(
                            "atom overlay has {} poly radii but atom {atom_index} was requested",
                            overlay.per_atom_poly_radius.len()
                        ))
                    });
            }
        }
        crate::data_tables::atomic_radius_bohr(z)
    }

    /// AES damping base radius for one ATOM (learnable `atom.mprad`): overlay
    /// value when present, else [`crate::data_tables::multipole_radius_bohr`].
    #[inline]
    pub fn multipole_radius_for_atom(&self, atom_index: usize, z: u8) -> Result<f64> {
        if let Some(overlay) = &self.atom_overlay {
            if !overlay.per_atom_multipole_radius.is_empty() {
                return overlay
                    .per_atom_multipole_radius
                    .get(atom_index)
                    .copied()
                    .ok_or_else(|| {
                        Gfn2Error::InvalidInput(format!(
                            "atom overlay has {} multipole radii but atom {atom_index} was \
                             requested",
                            overlay.per_atom_multipole_radius.len()
                        ))
                    });
            }
        }
        Ok(crate::data_tables::multipole_radius_bohr(z))
    }

    /// AES damping valence CN for one ATOM (learnable `atom.mpvcn`): overlay
    /// value when present, else [`crate::data_tables::multipole_valence_cn`].
    #[inline]
    pub fn multipole_valence_cn_for_atom(&self, atom_index: usize, z: u8) -> Result<f64> {
        if let Some(overlay) = &self.atom_overlay {
            if !overlay.per_atom_multipole_valence_cn.is_empty() {
                return overlay
                    .per_atom_multipole_valence_cn
                    .get(atom_index)
                    .copied()
                    .ok_or_else(|| {
                        Gfn2Error::InvalidInput(format!(
                            "atom overlay has {} multipole valence CNs but atom {atom_index} \
                             was requested",
                            overlay.per_atom_multipole_valence_cn.len()
                        ))
                    });
            }
        }
        Ok(crate::data_tables::multipole_valence_cn(z))
    }

    /// Optional pair-scaling factor for H0. Legacy `$pairpar` entries are
    /// symmetric; absent entries are the xTB default of 1.0.
    pub fn pair_scaling(&self, za: u8, zb: u8) -> f64 {
        let key = if za <= zb { (za, zb) } else { (zb, za) };
        self.pairpar.get(&key).copied().unwrap_or(1.0)
    }

    /// Return a global parameter from `$globpar`.
    ///
    /// Use this only for algorithmic optional knobs. Model parameters required by
    /// GFN2 should use `required_global`, so values that are present in
    /// `param_gfn2-xtb.txt` are not duplicated as Rust fallbacks.
    pub fn global(&self, key: &str, default: f64) -> f64 {
        self.globpar
            .get(&key.to_ascii_lowercase())
            .copied()
            .unwrap_or(default)
    }

    pub fn required_global(&self, key: &str) -> Result<f64> {
        self.globpar
            .get(&key.to_ascii_lowercase())
            .copied()
            .ok_or_else(|| {
                Gfn2Error::InvalidInput(format!("missing required $globpar entry `{key}`"))
            })
    }

    pub fn multipole_damping(&self) -> Result<MultipoleDamping> {
        Ok(MultipoleDamping {
            dmp3: self.required_global("aesdmp3")?,
            dmp5: self.required_global("aesdmp5")?,
            kexp: self.required_global("aesexp")?,
            shift: self.required_global("aesshift")?,
            rmax: self.required_global("aesrmax")?,
        })
    }

    pub fn set_global(&mut self, key: &str, value: f64) {
        self.globpar.insert(key.to_ascii_lowercase(), value);
    }

    pub fn set_pair_scaling(&mut self, za: u8, zb: u8, value: f64) {
        let key = if za <= zb { (za, zb) } else { (zb, za) };
        self.pairpar.insert(key, value);
    }

    pub fn global_parameter_targets(&self) -> Vec<ParameterTarget> {
        let mut keys = self.globpar.keys().cloned().collect::<Vec<_>>();
        keys.sort();
        keys.into_iter()
            .map(|key| ParameterTarget::Global { key })
            .collect()
    }

    pub fn element_parameter_targets(&self, z: u8) -> Result<Vec<ParameterTarget>> {
        let element = self.element(z)?;
        let mut targets = Vec::new();
        for key in preferred_element_key_order(element) {
            if let Some(values) = element.raw.get(&key) {
                for index in 0..values.len() {
                    targets.push(ParameterTarget::Element {
                        z,
                        key: key.clone(),
                        index,
                    });
                }
            }
        }
        Ok(targets)
    }

    pub fn element_parameter_targets_for(&self, elements: &[u8]) -> Result<Vec<ParameterTarget>> {
        let mut targets = Vec::new();
        for z in sorted_unique_elements(elements) {
            targets.extend(self.element_parameter_targets(z)?);
        }
        Ok(targets)
    }

    pub fn pair_parameter_targets_for(&self, elements: &[u8]) -> Vec<ParameterTarget> {
        let element_set = sorted_unique_elements(elements)
            .into_iter()
            .collect::<BTreeSet<_>>();
        let mut pairs = self
            .pairpar
            .keys()
            .copied()
            .filter(|(za, zb)| element_set.contains(za) && element_set.contains(zb))
            .collect::<Vec<_>>();
        pairs.sort();
        pairs
            .into_iter()
            .map(|(za, zb)| ParameterTarget::Pair { za, zb })
            .collect()
    }

    pub fn parameter_targets_for_elements(
        &self,
        elements: &[u8],
        include_global: bool,
        include_element: bool,
        include_pair: bool,
    ) -> Result<Vec<ParameterTarget>> {
        let mut targets = Vec::new();
        if include_global {
            targets.extend(self.global_parameter_targets());
        }
        if include_element {
            targets.extend(self.element_parameter_targets_for(elements)?);
        }
        if include_pair {
            targets.extend(self.pair_parameter_targets_for(elements));
        }
        Ok(targets)
    }

    pub fn all_parameter_targets(&self) -> Vec<ParameterTarget> {
        let mut targets = self.global_parameter_targets();
        let mut elements = self.elements.keys().copied().collect::<Vec<_>>();
        elements.sort();
        for z in elements {
            if let Ok(element_targets) = self.element_parameter_targets(z) {
                targets.extend(element_targets);
            }
        }
        let mut pairs = self.pairpar.keys().copied().collect::<Vec<_>>();
        pairs.sort();
        targets.extend(
            pairs
                .into_iter()
                .map(|(za, zb)| ParameterTarget::Pair { za, zb }),
        );
        targets
    }

    pub fn set_element_value(&mut self, z: u8, key: &str, index: usize, value: f64) -> Result<()> {
        let element = self
            .elements
            .get_mut(&z)
            .ok_or(Gfn2Error::MissingElement(z))?;
        let key_upper = key.to_ascii_uppercase();
        // `KCN*`, `POLY*` and `LPAR*` are single-valued per shell: only index 0 is
        // ever written through to the shell parameters below. A higher index used to
        // mutate `raw` and then silently drop the write, leaving `raw` and the shell
        // data out of sync. Reject it up front, before `raw` is touched.
        if index > 0 && is_single_valued_shell_key(&key_upper) {
            return Err(Gfn2Error::InvalidInput(format!(
                "parameter key {key} is single-valued; index {index} is out of range"
            )));
        }
        let raw_values = element.raw.get_mut(&key_upper).ok_or_else(|| {
            Gfn2Error::InvalidInput(format!("element Z={z} has no parameter `{key}`"))
        })?;
        if index >= raw_values.len() {
            return Err(Gfn2Error::InvalidInput(format!(
                "element Z={z} parameter `{key}` has no index {index}"
            )));
        }
        raw_values[index] = value;
        match (key_upper.as_str(), index) {
            ("GAM", 0) => element.gam = value,
            ("GAM3", 0) => element.gam3_raw = value,
            ("DPOL", 0) => element.dpol_raw = value,
            ("QPOL", 0) => element.qpol_raw = value,
            ("REPA", 0) => element.repa = value,
            ("REPB", 0) => element.repb = value,
            ("LEV", _) => {
                if let Some(shell) = element.shells.get_mut(index) {
                    shell.level_ev = value;
                }
            }
            ("EXP", _) => {
                if let Some(shell) = element.shells.get_mut(index) {
                    shell.slater = value;
                }
            }
            _ => {
                for shell in &mut element.shells {
                    let suffix = shell.l.key_suffix();
                    if key_upper == format!("KCN{suffix}") && index == 0 {
                        shell.kcn_raw = Some(value);
                    } else if key_upper == format!("POLY{suffix}") && index == 0 {
                        shell.poly_raw = Some(value);
                    } else if key_upper == format!("LPAR{suffix}") && index == 0 {
                        shell.lpar_raw = Some(value);
                    }
                }
            }
        }
        Ok(())
    }

    pub fn get_element_value(&self, z: u8, key: &str, index: usize) -> Result<f64> {
        let element = self.element(z)?;
        let key_upper = key.to_ascii_uppercase();
        let raw_values = element.raw.get(&key_upper).ok_or_else(|| {
            Gfn2Error::InvalidInput(format!("element Z={z} has no parameter `{key}`"))
        })?;
        raw_values.get(index).copied().ok_or_else(|| {
            Gfn2Error::InvalidInput(format!(
                "element Z={z} parameter `{key}` has no index {index}"
            ))
        })
    }

    pub fn to_param_file_string(&self) -> String {
        let mut out = String::new();
        if !self.info.is_empty() {
            out.push_str("$info\n");
            let mut keys = self.info.keys().collect::<Vec<_>>();
            keys.sort();
            for key in keys {
                out.push_str(key);
                let value = &self.info[key];
                if !value.is_empty() {
                    out.push(' ');
                    out.push_str(value);
                }
                out.push('\n');
            }
        }
        if !self.globpar.is_empty() {
            out.push_str("$globpar\n");
            let mut keys = self.globpar.keys().collect::<Vec<_>>();
            keys.sort();
            for key in keys {
                out.push_str(key);
                out.push(' ');
                out.push_str(&format_param_value(self.globpar[key]));
                out.push('\n');
            }
        }
        if !self.pairpar.is_empty() {
            out.push_str("$pairpar\n");
            let mut keys = self.pairpar.keys().copied().collect::<Vec<_>>();
            keys.sort();
            for (za, zb) in keys {
                out.push_str(&format!(
                    "{za:>3} {zb:>3} {}\n",
                    format_param_value(self.pairpar[&(za, zb)])
                ));
            }
        }
        let mut z_values = self.elements.keys().copied().collect::<Vec<_>>();
        z_values.sort();
        for z in z_values {
            let element = &self.elements[&z];
            out.push_str(&format!("$Z= {z}\n"));
            out.push_str(&format!("ao= {}\n", element.ao_raw));
            for key in preferred_element_key_order(element) {
                if let Some(values) = element.raw.get(&key) {
                    out.push_str(&key);
                    out.push_str("= ");
                    out.push_str(
                        &values
                            .iter()
                            .map(|v| format_param_value(*v))
                            .collect::<Vec<_>>()
                            .join(" "),
                    );
                    out.push('\n');
                }
            }
        }
        out.push_str("$end\n");
        out
    }
}

fn parse_target_z(text: &str) -> Result<u8> {
    text.parse::<u8>()
        .map_err(|_| Gfn2Error::InvalidInput(format!("invalid atomic number `{text}`")))
}

fn parse_target_index(text: &str) -> Result<usize> {
    text.parse::<usize>()
        .map_err(|_| Gfn2Error::InvalidInput(format!("invalid parameter index `{text}`")))
}

fn sorted_unique_elements(elements: &[u8]) -> Vec<u8> {
    elements
        .iter()
        .copied()
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect()
}

fn format_param_value(value: f64) -> String {
    if value == 0.0 {
        "0.0".to_string()
    } else {
        format!("{value:.16e}")
    }
}

fn preferred_element_key_order(element: &ElementParam) -> Vec<String> {
    let preferred = [
        "LEV", "EXP", "GAM", "GAM3", "KCNS", "KCNP", "KCND", "KCNN", "KCNF", "KCN", "DPOL", "QPOL",
        "REPA", "REPB", "POLYS", "POLYP", "POLYD", "POLYF", "LPARS", "LPARP", "LPARD", "LPARF",
    ];
    let mut keys = Vec::new();
    for key in preferred {
        if element.raw.contains_key(key) {
            keys.push(key.to_string());
        }
    }
    let mut rest = element.raw.keys().cloned().collect::<Vec<_>>();
    rest.sort();
    for key in rest {
        if !keys.contains(&key) {
            keys.push(key);
        }
    }
    keys
}

#[derive(Debug)]
struct ElementBuilder {
    z: u8,
    ao_raw: Option<String>,
    raw: HashMap<String, Vec<f64>>,
}
impl ElementBuilder {
    fn new(z: u8) -> Self {
        Self {
            z,
            ao_raw: None,
            raw: HashMap::new(),
        }
    }
    fn parse_line(&mut self, line: &str, line_no: usize) -> Result<()> {
        let (key, rest) = split_key_value(line, line_no)?;
        let key_upper = key.to_ascii_uppercase();
        if key_upper == "AO" {
            self.ao_raw = Some(rest.trim().to_string());
        } else {
            self.raw
                .insert(key_upper, parse_floats(rest, line_no, key)?);
        }
        Ok(())
    }
    fn build(self, line_no: usize) -> Result<ElementParam> {
        let ao_raw = self.ao_raw.ok_or_else(|| Gfn2Error::Parse {
            line: line_no,
            message: format!("element Z={} has no ao= entry", self.z),
        })?;
        let shell_labels = parse_ao_labels(&ao_raw, line_no)?;
        let levels = required(&self.raw, "LEV", self.z, line_no)?;
        let slaters = required(&self.raw, "EXP", self.z, line_no)?;
        if levels.len() != shell_labels.len() || slaters.len() != shell_labels.len() {
            return Err(Gfn2Error::Parse {
                line: line_no,
                message: format!(
                    "element Z={} has {} shells but {} lev and {} exp entries",
                    self.z,
                    shell_labels.len(),
                    levels.len(),
                    slaters.len()
                ),
            });
        }
        let mut shells = Vec::with_capacity(shell_labels.len());
        for (i, parsed) in shell_labels.into_iter().enumerate() {
            let suffix = parsed.l.key_suffix();
            shells.push(ShellParam {
                label: parsed.label,
                principal_n: parsed.n,
                l: parsed.l,
                level_ev: levels[i],
                slater: slaters[i],
                kcn_raw: first(&self.raw, &format!("KCN{suffix}")),
                poly_raw: first(&self.raw, &format!("POLY{suffix}")),
                lpar_raw: first(&self.raw, &format!("LPAR{suffix}")),
                third_scale: 1.0,
            });
        }
        Ok(ElementParam {
            z: self.z,
            ao_raw,
            shells,
            gam: required_scalar(&self.raw, "GAM", self.z, line_no)?,
            gam3_raw: required_scalar(&self.raw, "GAM3", self.z, line_no)?,
            dpol_raw: required_scalar(&self.raw, "DPOL", self.z, line_no)?,
            qpol_raw: required_scalar(&self.raw, "QPOL", self.z, line_no)?,
            repa: required_scalar(&self.raw, "REPA", self.z, line_no)?,
            repb: required_scalar(&self.raw, "REPB", self.z, line_no)?,
            raw: self.raw,
        })
    }
}

#[derive(Clone, Debug)]
struct ParsedShellLabel {
    label: String,
    n: u8,
    l: AngularMomentum,
}

fn finish_element(
    out: &mut Gfn2Parameters,
    builder: &mut Option<ElementBuilder>,
    line_no: usize,
) -> Result<()> {
    if let Some(b) = builder.take() {
        let elem = b.build(line_no)?;
        let z = elem.z;
        if out.elements.insert(z, elem).is_some() {
            return Err(Gfn2Error::Parse {
                line: line_no,
                message: format!("duplicate $Z= element block for Z={z}"),
            });
        }
    }
    Ok(())
}
fn parse_z_header(line: &str, line_no: usize) -> Result<u8> {
    let token = line
        .trim_start_matches("$Z=")
        .trim()
        .split_whitespace()
        .next()
        .ok_or_else(|| Gfn2Error::Parse {
            line: line_no,
            message: "empty $Z= header".to_string(),
        })?;
    token.parse::<u8>().map_err(|_| Gfn2Error::Parse {
        line: line_no,
        message: format!("invalid atomic number in header: {token}"),
    })
}
fn parse_info_line(info: &mut HashMap<String, String>, line: &str) {
    let mut parts = line.split_whitespace();
    if let Some(key) = parts.next() {
        info.insert(
            key.to_ascii_lowercase(),
            parts.collect::<Vec<_>>().join(" "),
        );
    }
}
fn parse_globpar_line(
    globpar: &mut HashMap<String, f64>,
    line: &str,
    line_no: usize,
) -> Result<()> {
    let mut parts = line.split_whitespace();
    let key = parts.next().ok_or_else(|| Gfn2Error::Parse {
        line: line_no,
        message: "empty global parameter line".to_string(),
    })?;
    let val = parts
        .next()
        .ok_or_else(|| Gfn2Error::Parse {
            line: line_no,
            message: format!("missing value for global parameter {key}"),
        })?
        .parse::<f64>()
        .map_err(|_| Gfn2Error::Parse {
            line: line_no,
            message: format!("invalid value for global parameter {key}"),
        })?;
    globpar.insert(key.to_ascii_lowercase(), val);
    Ok(())
}
fn parse_pairpar_line(
    pairpar: &mut HashMap<(u8, u8), f64>,
    line: &str,
    line_no: usize,
) -> Result<()> {
    let parts = line.split_whitespace().collect::<Vec<_>>();
    if parts.len() < 3 {
        return Ok(());
    }
    let a = parts[0].parse::<u8>().map_err(|_| Gfn2Error::Parse {
        line: line_no,
        message: "invalid pair atom A".to_string(),
    })?;
    let b = parts[1].parse::<u8>().map_err(|_| Gfn2Error::Parse {
        line: line_no,
        message: "invalid pair atom B".to_string(),
    })?;
    let v = parts[2].parse::<f64>().map_err(|_| Gfn2Error::Parse {
        line: line_no,
        message: "invalid pair value".to_string(),
    })?;
    pairpar.insert(if a <= b { (a, b) } else { (b, a) }, v);
    Ok(())
}
fn split_key_value<'a>(line: &'a str, line_no: usize) -> Result<(&'a str, &'a str)> {
    line.split_once('=')
        .map(|(k, v)| (k.trim(), v.trim()))
        .ok_or_else(|| Gfn2Error::Parse {
            line: line_no,
            message: format!("expected key=value entry: {line}"),
        })
}
fn parse_floats(rest: &str, line_no: usize, key: &str) -> Result<Vec<f64>> {
    rest.split_whitespace()
        .map(|t| {
            t.parse::<f64>().map_err(|_| Gfn2Error::Parse {
                line: line_no,
                message: format!("invalid float in {key}: {t}"),
            })
        })
        .collect()
}
fn parse_ao_labels(ao: &str, line_no: usize) -> Result<Vec<ParsedShellLabel>> {
    let chars = ao.trim().chars().collect::<Vec<_>>();
    let mut out = Vec::new();
    let mut i = 0;
    while i < chars.len() {
        if !chars[i].is_ascii_digit() {
            return Err(Gfn2Error::Parse {
                line: line_no,
                message: format!("expected principal quantum number in ao={ao}"),
            });
        }
        // Checked: this parses a USER-SUPPLIED parameter file, so a long digit
        // run must be a parse error rather than a debug panic / release wrap.
        let mut n: u32 = 0;
        while i < chars.len() && chars[i].is_ascii_digit() {
            let digit = chars[i]
                .to_digit(10)
                .expect("the loop condition just checked this is an ASCII digit");
            n = n
                .checked_mul(10)
                .and_then(|v| v.checked_add(digit))
                .ok_or_else(|| Gfn2Error::Parse {
                    line: line_no,
                    message: format!("principal quantum number overflows in ao={ao}"),
                })?;
            i += 1;
        }
        if i >= chars.len() {
            return Err(Gfn2Error::Parse {
                line: line_no,
                message: format!("missing angular momentum label in ao={ao}"),
            });
        }
        let l_char = chars[i];
        i += 1;
        let l = AngularMomentum::from_char(l_char).ok_or_else(|| Gfn2Error::Parse {
            line: line_no,
            message: format!("unsupported angular momentum label {l_char} in ao={ao}"),
        })?;
        let n_u8 = u8::try_from(n).map_err(|_| Gfn2Error::Parse {
            line: line_no,
            message: format!("principal quantum number too large in ao={ao}"),
        })?;
        out.push(ParsedShellLabel {
            label: format!("{}{}", n_u8, l_char.to_ascii_lowercase()),
            n: n_u8,
            l,
        });
    }
    if out.is_empty() {
        return Err(Gfn2Error::Parse {
            line: line_no,
            message: "empty ao= entry".to_string(),
        });
    }
    Ok(out)
}
fn required<'a>(
    raw: &'a HashMap<String, Vec<f64>>,
    key: &str,
    z: u8,
    line_no: usize,
) -> Result<&'a [f64]> {
    raw.get(key)
        .map(Vec::as_slice)
        .ok_or_else(|| Gfn2Error::Parse {
            line: line_no,
            message: format!("element Z={z} is missing required key {key}"),
        })
}
fn required_scalar(
    raw: &HashMap<String, Vec<f64>>,
    key: &str,
    z: u8,
    line_no: usize,
) -> Result<f64> {
    required(raw, key, z, line_no)?
        .first()
        .copied()
        .ok_or_else(|| Gfn2Error::Parse {
            line: line_no,
            message: format!("element Z={z} has empty required key {key}"),
        })
}
fn first(raw: &HashMap<String, Vec<f64>>, key: &str) -> Option<f64> {
    raw.get(key).and_then(|v| v.first()).copied()
}

/// True for the per-shell element keys that carry exactly one value: `KCN<l>`,
/// `POLY<l>` and `LPAR<l>` (`l` in s/p/d/f/g). Only index 0 of these is written
/// through to `ShellParam`, so any other index is out of range.
fn is_single_valued_shell_key(key_upper: &str) -> bool {
    ["KCN", "POLY", "LPAR"].iter().any(|prefix| {
        key_upper
            .strip_prefix(prefix)
            .is_some_and(|suffix| matches!(suffix, "S" | "P" | "D" | "F" | "G"))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const MINIMAL_PARAM: &str = r#"
$info
name minimal-roundtrip
$globpar
a1 0.42
a2 5.00
aesdmp3 3.0
aesdmp5 5.0
aesexp 2.0
aesshift 1.0
aesrmax 10.0
$pairpar
  1   8 1.234
$Z= 1
ao= 1s
lev= -10.0
exp= 1.1
gam= 0.5
gam3= 0.05
dpol= 2.0
qpol= 3.0
repa= 1.2
repb= 1.3
$Z= 8
ao= 2s2p
lev= -20.0 -10.0
exp= 2.1 1.7
gam= 0.7
gam3= 0.07
kcnS= 0.11
kcnP= 0.22
dpol= 4.0
qpol= 5.0
repa= 1.8
repb= 2.2
polyS= 0.33
polyP= 0.44
lparS= 0.55
lparP= 0.66
$end
"#;

    #[test]
    fn bundled_gfn2_parses_and_covers_h_to_rn() {
        let params = Gfn2Parameters::bundled_gfn2().unwrap();
        assert_eq!(params.info.get("name").map(String::as_str), Some("GFN2-xTB"));
        for z in 1..=86u8 {
            assert!(params.elements.contains_key(&z), "missing Z={z}");
        }
        assert!(params.required_global("a1").is_ok());
    }

    #[test]
    fn load_falls_back_to_bundled_when_nothing_is_set() {
        // Explicit empty string and (very likely) unset env for this key.
        match resolve_param_source(Some("  ")) {
            ParamSource::Bundled => {
                let params = Gfn2Parameters::load(Some("  ")).unwrap();
                assert!(params.elements.contains_key(&6));
            }
            ParamSource::Environment(path) => {
                // CI/dev machines may set GFN2_XTB_PARAM; the env path must win then.
                assert!(!path.trim().is_empty());
            }
            ParamSource::Explicit(_) => panic!("blank explicit path must not resolve"),
        }
    }

    #[test]
    fn set_element_value_rejects_out_of_range_single_valued_shell_keys() {
        let mut params = Gfn2Parameters::from_str(MINIMAL_PARAM).unwrap();
        // Index 0 is the only valid index for KCN*/POLY*/LPAR* and still works.
        params.set_element_value(8, "kcnS", 0, 0.5).unwrap();
        assert_eq!(params.get_element_value(8, "kcnS", 0).unwrap(), 0.5);
        assert_eq!(params.element(8).unwrap().shells[0].kcn_raw, Some(0.5));

        for key in ["kcnS", "polyP", "lparS"] {
            let err = params
                .set_element_value(8, key, 1, 1.0)
                .expect_err("index 1 must be rejected for a single-valued shell key");
            let message = err.to_string();
            assert!(
                message.contains("is single-valued") && message.contains(key),
                "unexpected error message: {message}"
            );
        }
        // The rejected write must not have touched the raw parameter table.
        assert_eq!(params.get_element_value(8, "polyP", 0).unwrap(), 0.44);
        assert!(params.get_element_value(8, "polyP", 1).is_err());
    }

    /// A SYNTHETIC lanthanide overlay in the Ln-xTB shape (`5d6s6p`, two
    /// elements). The values are invented and deliberately not the published
    /// ones: the Ln-xTB parameters are not redistributed by this project (see
    /// [`LNXTB_PARAM_ENV`]), and the wiring these tests guard - `5d6s6p` shell
    /// ordering, element replacement, everything else left alone - does not
    /// depend on WHICH numbers arrive. Using real values here would put the
    /// data back into the repository through the test suite.
    const SYNTHETIC_LN_OVERLAY: &str = r#"
$Z= 57
ao= 5d6s6p
lev= -1.0 -2.0 -3.0
exp= 1.5 1.25 1.125
gam= 0.11
gam3= 0.011
kcnD= 0.5
kcnS= 0.25
kcnP= 0.125
dpol= 0.9
qpol= 0.8
repa= 0.7
repb= 30.0
polyD= -1.5
polyS= -2.5
polyP= 3.5
lparP= -0.25
lparD= -0.5
$Z= 71
ao= 5d6s6p
lev= -4.0 -5.0 -6.0
exp= 2.5 2.25 2.125
gam= 0.22
gam3= 0.022
kcnD= 0.6
kcnS= 0.35
kcnP= 0.225
dpol= 1.9
qpol= 1.8
repa= 0.8
repb= 40.0
polyD= -2.5
polyS= -3.5
polyP= 4.5
lparP= -0.35
lparD= -0.6
$end
"#;

    /// The overlay PARSER must handle the `5d6s6p` shape Ln-xTB uses: three
    /// shells in d, s, p order, which is the one place the lanthanide blocks
    /// differ structurally from every main-group block.
    #[test]
    fn lanthanide_overlay_parses_the_5d6s6p_shell_shape() {
        let overlay = Gfn2Parameters::from_str(SYNTHETIC_LN_OVERLAY).unwrap();
        assert_eq!(overlay.elements.len(), 2);
        for z in [57u8, 71u8] {
            let el = overlay.element(z).unwrap();
            assert_eq!(el.shells.len(), 3, "Z={z} must have 5d6s6p shells");
            assert_eq!(el.shells[0].l, AngularMomentum::D);
            assert_eq!(el.shells[1].l, AngularMomentum::S);
            assert_eq!(el.shells[2].l, AngularMomentum::P);
        }
        // An element-only overlay carries no globals; `apply_element_overlay`
        // merges globals when present, so an accidental one would leak.
        assert!(overlay.globpar.is_empty());
        let la = overlay.element(57).unwrap();
        assert_eq!(la.shells[0].level_ev, -1.0);
        assert_eq!(la.shells[1].level_ev, -2.0);
        assert_eq!(la.shells[2].level_ev, -3.0);
        let lu = overlay.element(71).unwrap();
        assert_eq!(lu.shells[0].slater, 2.5);
        assert_eq!(lu.repb, 40.0);
    }

    /// Applying an overlay must replace exactly the listed elements and leave
    /// everything else - other elements AND the base globals - untouched.
    /// This is the regression guard for the `--ln-xtb` path; it used to run on
    /// the bundled Ln-xTB file and now runs on the synthetic one, which tests
    /// the same wiring.
    #[test]
    fn element_overlay_replaces_lanthanides_and_keeps_the_rest() {
        let mut params = Gfn2Parameters::bundled_gfn2().unwrap();
        let carbon_before = params.element(6).unwrap().clone();
        let la_gfn2_gam = params.element(57).unwrap().gam;
        let overlay = Gfn2Parameters::from_str(SYNTHETIC_LN_OVERLAY).unwrap();
        params.apply_element_overlay(&overlay);
        let la = params.element(57).unwrap();
        assert_eq!(la.gam, 0.11);
        assert_ne!(la.gam, la_gfn2_gam, "the overlay must change the La block");
        assert_eq!(params.element(6).unwrap().gam, carbon_before.gam);
        // Untouched lanthanides keep whatever the base had.
        assert_eq!(params.element(58).unwrap().shells.len(), 3);
        assert!(params.required_global("a1").is_ok());
    }

    /// Asking for Ln-xTB without a file must FAIL with an actionable message,
    /// never fall through to plain GFN2 lanthanides - a silent fallback would
    /// look exactly like a converged Ln-xTB result.
    #[test]
    fn lnxtb_overlay_without_a_file_fails_with_an_actionable_message() {
        // The environment is process-global; only assert on the explicit-path
        // branch when the variable happens to be set in this environment.
        if std::env::var(LNXTB_PARAM_ENV).is_ok() {
            return;
        }
        let err = Gfn2Parameters::load_lnxtb_overlay(None)
            .expect_err("no path and no environment variable must be an error");
        let message = err.to_string();
        for needle in [
            "--ln-xtb-param",
            LNXTB_PARAM_ENV,
            "extract_lnxtb_params.py",
            "10.1002/jcc.70321",
        ] {
            assert!(
                message.contains(needle),
                "the error must tell the user how to proceed; {needle:?} missing from: {message}"
            );
        }
    }

    #[test]
    fn element_overlay_replaces_only_listed_elements() {
        let mut base = Gfn2Parameters::from_str(MINIMAL_PARAM).unwrap();
        let overlay_text = r#"
$Z= 8
ao= 2s2p
lev= -21.5 -11.5
exp= 2.2 1.8
gam= 0.75
gam3= 0.08
dpol= 4.5
qpol= 5.5
repa= 1.9
repb= 2.3
$end
"#;
        let overlay = Gfn2Parameters::from_str(overlay_text).unwrap();
        let h_before = base.element(1).unwrap().clone();
        base.apply_element_overlay(&overlay);
        let o = base.element(8).unwrap();
        assert_eq!(o.gam, 0.75);
        assert_eq!(o.shells[0].level_ev, -21.5);
        // Untouched element and sections stay intact.
        assert_eq!(base.element(1).unwrap().gam, h_before.gam);
        assert_eq!(base.pair_scaling(1, 8), 1.234);
        assert!(base.required_global("a1").is_ok());
    }

    #[test]
    fn param_file_output_round_trips_global_element_and_pair_values() {
        let mut params = Gfn2Parameters::from_str(MINIMAL_PARAM).unwrap();
        params.set_global("a1", 0.123);
        params.set_pair_scaling(8, 1, 1.456);
        params.set_element_value(8, "LEV", 1, -9.5).unwrap();
        params.set_element_value(8, "KCNP", 0, 0.25).unwrap();

        let text = params.to_param_file_string();
        assert!(text.contains("$globpar\n"));
        assert!(text.contains("$pairpar\n"));
        assert!(text.contains("$Z= 1\n"));
        assert!(text.contains("$Z= 8\n"));
        assert!(text.ends_with("$end\n"));

        let reparsed = Gfn2Parameters::from_str(&text).unwrap();
        assert_eq!(reparsed.info["name"], "minimal-roundtrip");
        assert_eq!(reparsed.required_global("a1").unwrap(), 0.123);
        assert_eq!(reparsed.pair_scaling(1, 8), 1.456);
        assert_eq!(reparsed.get_element_value(8, "LEV", 1).unwrap(), -9.5);
        assert_eq!(reparsed.get_element_value(8, "KCNP", 0).unwrap(), 0.25);
        assert_eq!(reparsed.element(8).unwrap().shells.len(), 2);
    }

    #[test]
    fn active_parameter_targets_are_restricted_to_requested_elements() {
        let params = Gfn2Parameters::from_str(MINIMAL_PARAM).unwrap();
        let labels = params
            .parameter_targets_for_elements(&[8], true, true, true)
            .unwrap()
            .into_iter()
            .map(|target| target.label())
            .collect::<Vec<_>>();

        assert!(labels.iter().any(|label| label == "glob:a1"));
        assert!(labels.iter().any(|label| label == "elem:8:LEV:1"));
        assert!(labels.iter().any(|label| label == "elem:8:KCNP:0"));
        assert!(!labels.iter().any(|label| label.starts_with("elem:1:")));
        assert!(!labels.iter().any(|label| label == "pair:1:8"));
    }

    /// Gate for the experimental NN-xTB per-atom overlay: installing an overlay
    /// whose per-atom blocks are verbatim copies of the element blocks (a
    /// *zero* shift) must leave the whole GFN2 pipeline bit-for-bit unchanged.
    /// Any consumption site that still reads `element(z)` where it should read
    /// `element_for_atom(i, z)` would be invisible here, but any site that
    /// reads the *wrong* atom's block, or an overlay-blind cache, shows up
    /// immediately as a last-bit difference.
    #[test]
    fn zero_shift_overlay_is_bit_identical() {
        use crate::math::Vec3;
        use crate::system::{Atom, PeriodicSystem, ANGSTROM_TO_BOHR as B};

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

        let params = Gfn2Parameters::bundled_gfn2().unwrap();

        // Zero-shift overlay: one materialized block per atom, cloned verbatim
        // from the element table.
        let mut overlaid = params.clone();
        overlaid.atom_overlay = Some(AtomOverlay {
            per_atom: system
                .atoms
                .iter()
                .map(|atom| params.element(atom.z).unwrap().clone())
                .collect(),
            // Materialized per-atom EN with zero shift: the accessor must
            // return values bit-identical to the element table.
            per_atom_en: system
                .atoms
                .iter()
                .map(|atom| crate::data_tables::pauling_en(atom.z).unwrap() + 0.0)
                .collect(),
            // Materialized per-atom radii with zero shift: every radius
            // accessor must return values bit-identical to its table.
            per_atom_cn_radius: system
                .atoms
                .iter()
                .map(|atom| crate::data_tables::covalent_radius_d3_bohr(atom.z).unwrap() + 0.0)
                .collect(),
            per_atom_poly_radius: system
                .atoms
                .iter()
                .map(|atom| crate::data_tables::atomic_radius_bohr(atom.z).unwrap() + 0.0)
                .collect(),
            per_atom_multipole_radius: system
                .atoms
                .iter()
                .map(|atom| crate::data_tables::multipole_radius_bohr(atom.z) + 0.0)
                .collect(),
            per_atom_multipole_valence_cn: system
                .atoms
                .iter()
                .map(|atom| crate::data_tables::multipole_valence_cn(atom.z) + 0.0)
                .collect(),
        });
        assert_eq!(
            overlaid.atom_overlay.as_ref().unwrap().per_atom.len(),
            system.atoms.len()
        );

        let baseline_model = crate::model::Gfn2PbcModel::new(params);
        let overlay_model = crate::model::Gfn2PbcModel::new(overlaid);

        // --- SCF energy and charges ---
        let electronic_options = crate::electronic::ElectronicOptions::default();
        let baseline = crate::electronic::run_electronic_core(
            &system,
            &baseline_model,
            electronic_options.clone(),
        )
        .unwrap();
        let overlaid_result = crate::electronic::run_electronic_core(
            &system,
            &overlay_model,
            electronic_options,
        )
        .unwrap();

        assert_eq!(
            overlaid_result.total_energy.to_bits(),
            baseline.total_energy.to_bits(),
            "zero-shift overlay changed the total energy: {} vs {}",
            overlaid_result.total_energy,
            baseline.total_energy
        );
        assert_eq!(
            overlaid_result.atomic_charges.len(),
            baseline.atomic_charges.len()
        );
        for (i, (got, want)) in overlaid_result
            .atomic_charges
            .iter()
            .zip(baseline.atomic_charges.iter())
            .enumerate()
        {
            assert_eq!(
                got.to_bits(),
                want.to_bits(),
                "zero-shift overlay changed the charge on atom {i}: {got} vs {want}"
            );
        }

        // --- Native analytic gradient ---
        let gradient_options = crate::native_gradient::NativeAnalyticGradientOptions {
            compute_stress: false,
            ..Default::default()
        };
        let baseline_gradient = crate::native_gradient::native_analytic_gradient(
            &system,
            &baseline_model,
            gradient_options.clone(),
        )
        .unwrap();
        let overlaid_gradient = crate::native_gradient::native_analytic_gradient(
            &system,
            &overlay_model,
            gradient_options,
        )
        .unwrap();

        assert_eq!(
            overlaid_gradient.total_energy.to_bits(),
            baseline_gradient.total_energy.to_bits(),
            "zero-shift overlay changed the gradient-path total energy"
        );
        assert_eq!(
            overlaid_gradient.gradient.len(),
            baseline_gradient.gradient.len()
        );
        for (i, (got, want)) in overlaid_gradient
            .gradient
            .iter()
            .zip(baseline_gradient.gradient.iter())
            .enumerate()
        {
            for (component, (g, w)) in got
                .to_array()
                .iter()
                .zip(want.to_array().iter())
                .enumerate()
            {
                assert_eq!(
                    g.to_bits(),
                    w.to_bits(),
                    "zero-shift overlay changed gradient atom {i} component {component}: {g} vs {w}"
                );
            }
        }
    }
}
