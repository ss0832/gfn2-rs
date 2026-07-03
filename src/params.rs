// SPDX-License-Identifier: GPL-3.0-or-later
use crate::error::{Gfn2Error, Result};
use std::collections::{BTreeSet, HashMap};
use std::env;
use std::fs;
use std::path::Path;
use std::str::FromStr;

pub const GFN2_PARAM_ENV: &str = "GFN2_XTB_PARAM";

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

#[derive(Clone, Debug, Default)]
pub struct Gfn2Parameters {
    pub info: HashMap<String, String>,
    pub globpar: HashMap<String, f64>,
    pub elements: HashMap<u8, ElementParam>,
    pub pairpar: HashMap<(u8, u8), f64>,
}

impl Gfn2Parameters {
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        Self::from_str(&fs::read_to_string(path)?)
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
        let mut n: u32 = 0;
        while i < chars.len() && chars[i].is_ascii_digit() {
            n = n * 10 + chars[i].to_digit(10).unwrap();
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
}
