// SPDX-License-Identifier: GPL-3.0-or-later
// The numeric values and geometries below are LGPL-3.0-or-later material from
// xtb (see NOTICE § 1 and THIRD_PARTY_NOTICES.md § 5); test-only, never
// compiled into the library or the binaries.
// Oracle reference data transcribed from the xtb test suite.
// Source: https://github.com/grimme-lab/xtb  tag `bleed`,
// commit 2b5cd4829290775e575807daee21560f851ff7e1 (local clone),
// files test/unit/test_gfn2.f90, test/unit/molstock.f90,
//       test/unit/test_repulsion.f90, test/unit/test_coordinationnumber.f90,
//       test/unit/test_dftd4.f90
// xtb is distributed under LGPL-3.0-or-later (dual GPL-3.0-or-later);
// numeric reference values and test geometries are reproduced here with attribution.
// DO NOT EDIT VALUES BY HAND -- re-transcribe from the source if in doubt.
//
// See ORACLE_NOTES.md (same directory) for the xtb-side calculation settings
// required to reproduce every number below, and for the exact meaning of each
// scc_results energy component.
//
// This module is pure data: no external crates, no `std` beyond the prelude.

#![allow(dead_code)]
#![allow(clippy::excessive_precision)]
#![allow(clippy::approx_constant)]

// ===========================================================================
// Unit conversion constants
// ===========================================================================
//
// Two DIFFERENT bohr radii appear in the xtb test suite and they must not be
// mixed up:
//
//  * `xtb_mctc_convert` (src/mctc/convert.f90:25) uses the legacy Grimme-group
//    value `autoaa = 0.52917726`.  Used by test_repulsion.f90,
//    test_coordinationnumber.f90 and test_dftd4.f90.
//
//  * `mctc_io_convert` (mctc-lib, src/mctc/io/convert.f90:32) derives
//    `autoaa = bohr * 1e10` from CODATA-2018 constants, which evaluates to the
//    CODATA-2018 Bohr radius 0.529177210903 Angstrom (CODATA-2018
//    `atomic_unit_of_length = 5.29177210903e-11 m`).  Used by
//    test_gfn2.f90:test_gfn2_wbo.
//
// The relative difference is ~2.6e-8, which is large enough to matter for the
// 1e-8 energy thresholds of the WBO test, so the correct constant is applied
// per test below.

/// `xtb_mctc_convert::autoaa` (src/mctc/convert.f90:25).
pub const AUTOAA_XTB: f64 = 0.52917726;
/// `xtb_mctc_convert::aatoau` (src/mctc/convert.f90:26).
pub const AATOAU_XTB: f64 = 1.0 / AUTOAA_XTB;

/// `mctc_io_convert::autoaa` (mctc-lib), CODATA-2018 Bohr radius in Angstrom.
pub const AUTOAA_MCTC_CODATA2018: f64 = 0.529177210903;
/// `mctc_io_convert::aatoau` (mctc-lib).
pub const AATOAU_MCTC: f64 = 1.0 / AUTOAA_MCTC_CODATA2018;

// ===========================================================================
// Types
// ===========================================================================

/// A molecular structure used by an xtb unit test.
pub struct OracleMolecule {
    /// Short identifier (matches the xtb name where one exists).
    pub name: &'static str,
    /// Exact Fortran provenance, including the ORIGINAL coordinate units.
    pub source: &'static str,
    /// Atomic numbers, one per atom.
    pub numbers: &'static [u8],
    /// Coordinates in BOHR (already converted where the source used Angstrom).
    pub coords_bohr: &'static [[f64; 3]],
    /// Total molecular charge (`mol%chrg`).
    pub charge: f64,
    /// Number of unpaired electrons (`mol%uhf`).
    pub uhf: u32,
}

/// Reference energies for one single-point calculation.
///
/// All energies are in HARTREE except `hl_gap`, which xtb reports in
/// ELECTRON VOLT.  `gnorm` is `norm2(gradient)` in Hartree/Bohr.
pub struct EnergyRefs {
    pub e_total: Option<f64>,
    pub e_elec: Option<f64>,
    pub e_es: Option<f64>,
    pub e_aes: Option<f64>,
    pub e_axc: Option<f64>,
    pub e_disp: Option<f64>,
    pub e_rep: Option<f64>,
    pub gnorm: Option<f64>,
    pub hl_gap: Option<f64>,
    /// Base tolerance (`thr`) used by the xtb test for these values.
    pub thr: f64,
}

/// Pairing of a structure with its reference energies.
pub struct OracleCase {
    pub mol: &'static OracleMolecule,
    pub refs: EnergyRefs,
    /// Free-form note: solvation model, print level, deviations from defaults.
    pub note: &'static str,
}

/// A single reference value taken from a 1-D Fortran array.
///
/// `index1` is the ORIGINAL 1-based Fortran index -- subtract 1 for Rust.
pub struct ScalarRef {
    pub label: &'static str,
    pub index1: usize,
    pub value: f64,
    pub thr: f64,
}

/// A single reference value taken from a 2-D Fortran array `a(i1, j1)`.
///
/// `i1`/`j1` are the ORIGINAL 1-based Fortran indices, in Fortran order.
/// For `gradient(3, nat)` that means `i1` = cartesian component (1=x, 2=y,
/// 3=z) and `j1` = atom index.
pub struct PairRef {
    pub label: &'static str,
    pub i1: usize,
    pub j1: usize,
    pub value: f64,
    pub thr: f64,
}

/// Per-field tolerance that differs from `EnergyRefs::thr`.
pub struct ToleranceOverride {
    pub field: &'static str,
    pub thr: f64,
}

/// A periodic structure (3D) used by an xtb unit test.
pub struct PeriodicMolecule {
    pub name: &'static str,
    pub source: &'static str,
    pub numbers: &'static [u8],
    pub coords_bohr: &'static [[f64; 3]],
    /// Lattice VECTORS in bohr: `lattice_bohr[i]` is the i-th lattice vector,
    /// i.e. Fortran `mol%lattice(:, i+1)` (xtb stores vectors as columns).
    pub lattice_bohr: [[f64; 3]; 3],
    pub charge: f64,
    pub uhf: u32,
}

/// Coordination-number reference set for one CN flavour.
pub struct CnRefSet {
    /// `cnType` selector used by xtb: "exp", "erf", "cov" or "gfn".
    pub cn_type: &'static str,
    pub source: &'static str,
    /// Sparse CN reference values (1-based Fortran atom indices).
    pub cn: &'static [ScalarRef],
    /// `norm2(dcndr)` over the full (3, nat, nat) derivative array.
    pub dcndr_norm: f64,
    pub thr: f64,
}

// ===========================================================================
// test_gfn2.f90 : test_gfn2_scc   (lines 48-170)
// ===========================================================================
//
// H2O, neutral closed shell, driven through `scf` directly (NOT through
// TxTBCalculator).  Settings hard-coded in the subroutine:
//   et (electronic temperature) = 300.0 K   (lines 82)
//   maxiter                     = 50        (line 83)
//   prlevel                     = 2         (line 84)
//   restart                     = .false.   (line 86)
//   lgrad                       = .true.    (line 85)
//   acc (accuracy)              = 1.0       (line 87)
//   wfn%nel = 8, wfn%nopen = 0, initial charges wfn%q = mol%chrg/nat = 0
//   no solvation, no point charges
// Basis set checks in the same test: nshell = 4, nbf = 6, nao = 6.
//
// Coordinates are given in BOHR in the source.

pub static Z_GFN2_SCC_WATER: [u8; 3] = [8, 1, 1];

/// H2O coordinates, BOHR (test_gfn2.f90 lines 77-81).
pub static XYZ_GFN2_SCC_WATER: [[f64; 3]; 3] = [
    [0.00000000000000, 0.00000000000000, -0.73578586109551],
    [1.44183152868459, 0.00000000000000, 0.36789293054775],
    [-1.44183152868459, 0.00000000000000, 0.36789293054775],
];

pub static MOL_GFN2_SCC_WATER: OracleMolecule = OracleMolecule {
    name: "h2o",
    source: "test_gfn2.f90:test_gfn2_scc (lines 48-170); coordinates in BOHR in source",
    numbers: &Z_GFN2_SCC_WATER,
    coords_bohr: &XYZ_GFN2_SCC_WATER,
    charge: 0.0,
    uhf: 0,
};

/// Reference energies for H2O / GFN2-xTB.
/// test_gfn2.f90 lines 140-150.  Base `thr` = 1.0e-7; see
/// `GFN2_SCC_WATER_THR_OVERRIDES` for the three values checked with a
/// different tolerance.
pub static GFN2_SCC_WATER_REFS: EnergyRefs = EnergyRefs {
    e_total: Some(-5.070451355118),   // line 140, thr
    e_elec: Some(-5.104362813671),    // line 144, thr
    e_es: Some(0.031408028914),      // line 146, thr*10 (comment: "es and aes are not welldefined at this accuracy level")
    e_aes: Some(0.000563300591),     // line 147, thr*10
    e_axc: Some(-0.000813611055),     // line 148, thr
    e_disp: Some(-0.000141250480),    // line 149, thr
    e_rep: Some(0.033911458523),     // line 150, thr
    gnorm: Some(0.006457420125),     // line 141, thr
    hl_gap: Some(14.450372368833),   // line 143, thr=1.0e-4, VALUE IN ELECTRON VOLT
    thr: 1.0e-7,
};

/// Per-field tolerances that deviate from `GFN2_SCC_WATER_REFS.thr`.
pub static GFN2_SCC_WATER_THR_OVERRIDES: [ToleranceOverride; 3] = [
    ToleranceOverride { field: "hl_gap", thr: 1.0e-4 },
    ToleranceOverride { field: "e_es", thr: 1.0e-6 },
    ToleranceOverride { field: "e_aes", thr: 1.0e-6 },
];

/// Mulliken atomic charges `wfn%q` for H2O.  test_gfn2.f90 lines 152-153,
/// `thr2` = 1.0e-5.  Note line 153 only asserts q(3) == q(2) by symmetry.
pub static GFN2_SCC_WATER_Q: [ScalarRef; 2] = [
    ScalarRef { label: "wfn%q(2)", index1: 2, value: 0.28158903353422, thr: 1.0e-5 },
    ScalarRef { label: "wfn%q(3) == wfn%q(2)", index1: 3, value: 0.28158903353422, thr: 1.0e-5 },
];

/// Shell charge `wfn%qsh(1)` for H2O.  test_gfn2.f90 line 154, thr2 = 1.0e-5.
pub static GFN2_SCC_WATER_QSH: [ScalarRef; 1] = [
    ScalarRef { label: "wfn%qsh(1)", index1: 1, value: 0.25886041477578, thr: 1.0e-5 },
];

/// Cumulative atomic dipole moments `wfn%dipm(component, atom)`.
/// test_gfn2.f90 lines 155-156, thr2 = 1.0e-5.
pub static GFN2_SCC_WATER_DIPM: [PairRef; 2] = [
    PairRef { label: "wfn%dipm(2,2)", i1: 2, j1: 2, value: 0.00000000000000E+00, thr: 1.0e-5 },
    PairRef { label: "wfn%dipm(1,3)", i1: 1, j1: 3, value: -0.55238805565739E-01, thr: 1.0e-5 },
];

/// Cumulative atomic quadrupole moments `wfn%qp(component, atom)`; the six
/// components are stored in the xtb order xx, yy, zz, xy, xz, yz.
/// test_gfn2.f90 lines 157-158, thr2 = 1.0e-5.
pub static GFN2_SCC_WATER_QP: [PairRef; 2] = [
    PairRef { label: "wfn%qp(6,1)", i1: 6, j1: 1, value: 0.41207363331933E-01, thr: 1.0e-5 },
    PairRef { label: "wfn%qp(1,3)", i1: 1, j1: 3, value: 0.95084219046109E-01, thr: 1.0e-5 },
];

/// Orbital data for H2O.  test_gfn2.f90 lines 160-164.
/// `ihomo` = 4 (1-based MO index), `focc(ihomo)` = 2.0, `ihomoa == ihomob`.
/// `emo` is in ELECTRON VOLT.
pub static GFN2_SCC_WATER_IHOMO: usize = 4;
pub static GFN2_SCC_WATER_EMO_HOMO: ScalarRef = ScalarRef {
    label: "wfn%emo(wfn%ihomo) [eV]",
    index1: 4,
    value: -12.166283951806,
    thr: 1.0e-5,
};
/// Basis set dimensions asserted by test_gfn2.f90 lines 121-123.
pub static GFN2_SCC_WATER_NSHELL: usize = 4;
pub static GFN2_SCC_WATER_NBF: usize = 6;
pub static GFN2_SCC_WATER_NAO: usize = 6;

// ===========================================================================
// test_gfn2.f90 : test_gfn2_api   (lines 172-235)
// ===========================================================================
//
// C3H4 (propyne), neutral closed shell, run through
// `newXTBCalculator(env, mol, calc, method=2)` + `newWavefunction` +
// `calc%singlepoint(..., printlevel=2, restart=.false., ...)`.
//
// The `scc_options` literal in the test (lines 198-200) is declared but NEVER
// passed to the calculator; the effective settings are the calculator
// defaults:
//   accuracy = 1.0            (newXTBCalculator, calculator.f90:141)
//   etemp    = set%etemp    = 300.0 K   (setparam.f90:233)
//   maxiter  = set%maxscciter = 250     (setparam.f90:221)
//   no solvation, no point charges
// Initial charges come from `newWavefunction` -> EEQ (Goedecker 2019 charge
// model, `new_charge_model_2019` + `ncoord_erf` + `eeq_chrgeq`), which is the
// default guess (`set%guess_charges == p_guess_goedecker`).
//
// Coordinates are given in BOHR in the source.

pub static Z_GFN2_API_PROPYNE: [u8; 7] = [6, 6, 6, 1, 1, 1, 1];

/// C3H4 coordinates, BOHR (test_gfn2.f90 lines 190-197).
pub static XYZ_GFN2_API_PROPYNE: [[f64; 3]; 7] = [
    [0.00000000000000, 0.00000000000000, -1.79755622305860],
    [0.00000000000000, 0.00000000000000, 0.95338756106749],
    [0.00000000000000, 0.00000000000000, 3.22281255790261],
    [-0.96412815539807, -1.66991895015711, -2.53624948351102],
    [-0.96412815539807, 1.66991895015711, -2.53624948351102],
    [1.92825631079613, 0.00000000000000, -2.53624948351102],
    [0.00000000000000, 0.00000000000000, 5.23010455462158],
];

pub static MOL_GFN2_API_PROPYNE: OracleMolecule = OracleMolecule {
    name: "c3h4-propyne",
    source: "test_gfn2.f90:test_gfn2_api (lines 172-235); coordinates in BOHR in source",
    numbers: &Z_GFN2_API_PROPYNE,
    coords_bohr: &XYZ_GFN2_API_PROPYNE,
    charge: 0.0,
    uhf: 0,
};

/// test_gfn2.f90 lines 226-228, thr = 1.0e-9.
/// `gnorm` here is `norm2(gradient)` (identical to `res%gnorm`).
pub static GFN2_API_PROPYNE_REFS: EnergyRefs = EnergyRefs {
    e_total: Some(-8.3824793849585),
    e_elec: None,
    e_es: None,
    e_aes: None,
    e_axc: None,
    e_disp: None,
    e_rep: None,
    gnorm: Some(0.11544410028854E-01),
    hl_gap: Some(7.0005867526665), // ELECTRON VOLT
    thr: 1.0e-9,
};

/// Individual gradient components, `gradient(cart, atom)` in Hartree/Bohr.
/// test_gfn2.f90 lines 230-233, thr = 1.0e-9.
pub static GFN2_API_PROPYNE_GRADIENT: [PairRef; 4] = [
    PairRef { label: "gradient(2,3)", i1: 2, j1: 3, value: 0.00000000000000E+00, thr: 1.0e-9 },
    PairRef { label: "gradient(3,1)", i1: 3, j1: 1, value: -0.74649908147372E-03, thr: 1.0e-9 },
    PairRef { label: "gradient(1,4)", i1: 1, j1: 4, value: -0.28433755158510E-03, thr: 1.0e-9 },
    PairRef { label: "gradient(3,7)", i1: 3, j1: 7, value: 0.99750545315944E-02, thr: 1.0e-9 },
];

// ===========================================================================
// test_gfn2.f90 : test_gfn2_mindless_basic   (lines 667-742)
// ===========================================================================
//
// Ten 16-atom "mindless" benchmark structures (MB16-43 style), all run with
//   newXTBCalculator(env, mol, calc, 'param_gfn2-xtb.txt', 2)
//   newWavefunction(env, mol, calc, chk)            -> EEQ guess charges
//   calc%singlepoint(env, mol, chk, 2, .false., ...) -> printlevel = 2
// i.e. accuracy = 1.0, etemp = 300.0 K, maxiter = 250, no solvation.
// thr = 1.0e-8 for energy, norm2(gradient) and hl_gap.
//
// Geometries come from test/unit/molstock.f90 via `getMolecule`; all
// coordinates there are in BOHR and all structures are neutral (charge 0).
// Several carry unpaired electrons (`uhf`), noted per structure.

/// mindless01: Na H O H F H H O N H H Cl B B N Al  (molstock.f90 lines 66-90, BOHR)
pub static Z_MINDLESS01: [u8; 16] = [11, 1, 8, 1, 9, 1, 1, 8, 7, 1, 1, 17, 5, 5, 7, 13];
pub static XYZ_MINDLESS01: [[f64; 3]; 16] = [
    [-1.85528263484662, 3.58670515364616, -2.41763729306344],
    [4.40178023537845, 0.02338844412653, -4.95457749372945],
    [-2.98706033463438, 4.76252065456814, 1.27043301573532],
    [0.79980886075526, 1.41103455609189, -5.04655321620119],
    [-4.20647469409936, 1.84275767548460, 4.55038084858449],
    [-3.54356121843970, -3.18835665176557, 1.46240021785588],
    [2.70032160109941, 1.06818452504054, -1.73234650374438],
    [3.73114088824361, -2.07001543363453, 2.23160937604731],
    [-1.75306819230397, 0.35951417150421, 1.05323406177129],
    [5.41755788583825, -1.57881830078929, 1.75394002750038],
    [-2.23462868255966, -2.13856505054269, 4.10922285746451],
    [1.01565866207568, -3.21952154552768, -3.36050963020778],
    [2.42119255723593, 0.26626435093114, -3.91862474360560],
    [-3.02526098819107, 2.53667889095925, 2.31664984740423],
    [-2.00438948664892, -2.29235136977220, 2.19782807357059],
    [1.12226554109716, -1.36942007032045, 0.48455055461782],
];
pub static MOL_MINDLESS01: OracleMolecule = OracleMolecule {
    name: "mindless01",
    source: "molstock.f90:mindless01 (lines 66-90); coordinates in BOHR in source",
    numbers: &Z_MINDLESS01,
    coords_bohr: &XYZ_MINDLESS01,
    charge: 0.0,
    uhf: 0,
};

/// mindless02: H S B O Mg H H H Si H B Li F H H S  (molstock.f90 lines 92-117, BOHR)
pub static Z_MINDLESS02: [u8; 16] = [1, 16, 5, 8, 12, 1, 1, 1, 14, 1, 5, 3, 9, 1, 1, 16];
pub static XYZ_MINDLESS02: [[f64; 3]; 16] = [
    [-1.79537625851198, -3.77866422935275, -1.07883558363403],
    [-2.68278833302782, 0.38892666265890, 1.66214865238427],
    [0.11484649791305, 1.48857933226955, 3.65660396510375],
    [-1.07998879593946, -0.16259121615748, -4.55703065871422],
    [0.60302832999383, 4.08816149622342, -0.02589373148029],
    [-1.22534089315880, -1.79981382478068, -3.70773173318592],
    [-1.33460982049866, -4.24819082475503, 2.72791902701083],
    [-0.16278082578516, 2.41267994179303, 5.69030695190570],
    [2.87802444057103, -0.33120525058830, 1.88311373530297],
    [0.68489327931487, 0.32790204044961, -4.20547693710673],
    [-1.20919773588330, -2.87253762561437, 0.94064204223101],
    [-3.25572604597922, 2.21241092990940, -2.86715549314771],
    [-1.83147468262373, 5.20527293771933, -2.26976270603341],
    [4.90885865772880, -1.92576561961811, 2.99069919443735],
    [1.26806242248758, -2.60409341782411, 0.55162805282247],
    [4.11956976339902, 1.59892866766766, -1.39117477789609],
];
pub static MOL_MINDLESS02: OracleMolecule = OracleMolecule {
    name: "mindless02",
    source: "molstock.f90:mindless02 (lines 92-117); coordinates in BOHR in source",
    numbers: &Z_MINDLESS02,
    coords_bohr: &XYZ_MINDLESS02,
    charge: 0.0,
    uhf: 1,
};

/// mindless03: C O H Li Mg Al C H H H F S C H Na H  (molstock.f90 lines 119-143, BOHR)
pub static Z_MINDLESS03: [u8; 16] = [6, 8, 1, 3, 12, 13, 6, 1, 1, 1, 9, 16, 6, 1, 11, 1];
pub static XYZ_MINDLESS03: [[f64; 3]; 16] = [
    [-0.02148551327524, -0.67161751504297, -4.75078512817560],
    [1.37792545875526, -3.24818416423144, 3.83896600631495],
    [-2.23986953822894, 1.64550402751694, 3.42773272178522],
    [-0.87622711432790, -2.74068400827752, 1.43723692979592],
    [1.29492470653815, 1.86470311043681, -1.04536500695239],
    [-3.65768365013010, 0.45437052179208, -1.41566056087159],
    [-0.23245910487384, -1.83274112101585, -2.43395808606122],
    [0.30373451850419, -3.84228931776777, -2.44882782867802],
    [-3.36159503902161, 4.20056392581975, 1.63352684198071],
    [0.49372989648081, -1.56245253044952, -6.53610501083288],
    [4.38566058812996, 1.86127331114460, 0.56178822055152],
    [-1.17545963764009, 2.49456345795141, -4.90195191215762],
    [-1.86623614216854, 2.76329843590746, 1.71572598870213],
    [1.02361259176985, -4.24377370348987, 5.32418288889440],
    [4.71194535010347, -1.03648125005561, 3.35573062118779],
    [-0.16051737061546, 3.89394681976155, 2.23776331451663],
];
pub static MOL_MINDLESS03: OracleMolecule = OracleMolecule {
    name: "mindless03",
    source: "molstock.f90:mindless03 (lines 119-143); coordinates in BOHR in source",
    numbers: &Z_MINDLESS03,
    coords_bohr: &XYZ_MINDLESS03,
    charge: 0.0,
    uhf: 0,
};

/// mindless04: H B H F B H H Si H H C Al Si O H B  (molstock.f90 lines 145-169, BOHR)
pub static Z_MINDLESS04: [u8; 16] = [1, 5, 1, 9, 5, 1, 1, 14, 1, 1, 6, 13, 14, 8, 1, 5];
pub static XYZ_MINDLESS04: [[f64; 3]; 16] = [
    [-1.34544890768411, 2.85946545334720, 3.11183388215396],
    [-0.36293929605305, 4.15983774640545, 1.36413101934678],
    [-3.36268280924844, 4.92951597114402, -3.59085684882314],
    [3.78143178536443, -4.97181356229699, 1.59003443639387],
    [3.44227417874042, -3.46504338606415, 3.62082644591507],
    [1.88917586252014, 3.42088101960529, 1.28872629783483],
    [-0.32747529934233, -4.29711514977711, -3.55330460209973],
    [-3.58768360829779, -1.39509759062952, -1.10396714572410],
    [-0.39440896193088, 6.31837673143592, 1.99105318714945],
    [4.34376903295874, -4.12502353873667, 5.57829602371555],
    [-1.39570266622309, -2.60410756418652, -4.03149806979915],
    [0.21788515354592, 0.28610741675369, 1.29731097788136],
    [-2.00000183598828, 3.04473467156937, -2.00578147078785],
    [2.12833842504876, -1.30141517432227, 3.38069910888504],
    [-2.48411958079522, -2.81581487156584, -5.76829803496286],
    [-0.54241147261516, -0.04348817268188, -3.16920520707912],
];
pub static MOL_MINDLESS04: OracleMolecule = OracleMolecule {
    name: "mindless04",
    source: "molstock.f90:mindless04 (lines 145-169); coordinates in BOHR in source",
    numbers: &Z_MINDLESS04,
    coords_bohr: &XYZ_MINDLESS04,
    charge: 0.0,
    uhf: 0,
};

/// mindless05: B P H H B P H Cl N H P Si H H P N  (molstock.f90 lines 171-196, BOHR)
pub static Z_MINDLESS05: [u8; 16] = [5, 15, 1, 1, 5, 15, 1, 17, 7, 1, 15, 14, 1, 1, 15, 7];
pub static XYZ_MINDLESS05: [[f64; 3]; 16] = [
    [0.68391902268453, 0.21679405065309, -2.81441127558071],
    [-2.67199537993843, -3.97743927106200, 0.03497540139192],
    [2.02325266152397, -0.16048070975416, -0.41980608052722],
    [4.26224346168617, 3.65384961705338, -2.81836810458488],
    [-2.80378310343644, 1.84796600006216, 0.15107304476153],
    [1.58317082705122, 3.77079801391042, -2.86230158107979],
    [2.63670178694113, 3.13142099211650, 2.24139937019049],
    [-6.27112533979613, -3.92471014080274, 1.62562669834852],
    [-0.92594349239390, -2.94451283088352, 2.60616476876177],
    [-1.79532342290201, -1.56841672860834, 3.65515689388732],
    [-3.01460634915379, -0.47748181717446, -2.44834110183776],
    [2.18249449208515, -2.23505035804805, 1.77725119258081],
    [3.26068149442689, -4.54078259646428, 0.57204329987377],
    [1.73744972267909, -1.18654391698320, -4.24063427353503],
    [0.94405328902426, 4.99525793054843, 1.18501287451328],
    [-1.83118967048165, 3.39933176543682, 1.75515887283605],
];
pub static MOL_MINDLESS05: OracleMolecule = OracleMolecule {
    name: "mindless05",
    source: "molstock.f90:mindless05 (lines 171-196); coordinates in BOHR in source",
    numbers: &Z_MINDLESS05,
    coords_bohr: &XYZ_MINDLESS05,
    charge: 0.0,
    uhf: 1,
};

/// mindless06: B N H O B H Al H B Mg H H H H C H  (molstock.f90 lines 198-223, BOHR)
pub static Z_MINDLESS06: [u8; 16] = [5, 7, 1, 8, 5, 1, 13, 1, 5, 12, 1, 1, 1, 1, 6, 1];
pub static XYZ_MINDLESS06: [[f64; 3]; 16] = [
    [0.10912945825730, 1.64180252123600, 0.27838149792131],
    [-2.30085163837888, 0.87765138232225, -0.60457694150897],
    [2.78083551168063, 4.95421363506113, 0.40788634984219],
    [-5.36229602768251, -7.29510945515334, 0.06097106408867],
    [2.13846114572058, -0.99012126457352, 0.93647189687052],
    [0.09330150731888, -2.75648066796634, -3.70294675694565],
    [-1.52684105316140, -2.44981814860506, -1.02727325811774],
    [-0.45240334635443, 5.86105501765814, 0.30815308772432],
    [-3.95419048213910, -5.52061943693205, -0.31702321028260],
    [2.68706169520082, -0.13577304635533, -3.57041492458512],
    [-3.79914135008731, 2.06429808651079, -0.77285245656187],
    [0.89693752015341, 4.58640300917890, 3.09718012019731],
    [2.76317093138142, -0.62928000132252, 3.08807601371151],
    [1.00075543259914, -3.11885279872042, 1.08659460804098],
    [0.86969979951508, 4.43363816376984, 1.02355776570620],
    [4.05637089597643, -1.52300699610852, -0.29218485610105],
];
pub static MOL_MINDLESS06: OracleMolecule = OracleMolecule {
    name: "mindless06",
    source: "molstock.f90:mindless06 (lines 198-223); coordinates in BOHR in source",
    numbers: &Z_MINDLESS06,
    coords_bohr: &XYZ_MINDLESS06,
    charge: 0.0,
    uhf: 1,
};

/// mindless07: C H B H H Cl F N C H S H H O F Mg  (molstock.f90 lines 225-250, BOHR)
pub static Z_MINDLESS07: [u8; 16] = [6, 1, 5, 1, 1, 17, 9, 7, 6, 1, 16, 1, 1, 8, 9, 12];
pub static XYZ_MINDLESS07: [[f64; 3]; 16] = [
    [-3.75104222741336, -5.81308736205268, -1.22507366840233],
    [-1.45226572768296, -3.01878767879831, 2.38723142561073],
    [-1.99423317853240, -3.52953889999752, -1.30301724065129],
    [-4.33750965171233, -6.65936981001909, 0.55979831484564],
    [-4.51833920602637, -6.72398616322561, -2.90031439001886],
    [-1.25657105633503, -2.39389339457851, -4.58765484136593],
    [-0.14864209579028, 4.40065007854051, 1.35717716022989],
    [-0.91662354168326, -2.22680612180354, 0.71122632634918],
    [1.83282041695179, 5.36061635978157, 3.22095765094686],
    [0.66518416413161, 6.30980889882630, 4.62705414435961],
    [3.68701623423530, 2.79957532381681, 4.21336212424745],
    [1.69373321407504, 0.01030275402386, -3.74820290941150],
    [3.35791986589808, 2.52513229318111, -3.46078430541625],
    [2.79199182665654, 1.01759578021447, -2.59243571461852],
    [3.05358934464082, 7.15252337445235, 1.82164153773112],
    [1.29297161858681, 0.78926456763834, 0.91903438556425],
];
pub static MOL_MINDLESS07: OracleMolecule = OracleMolecule {
    name: "mindless07",
    source: "molstock.f90:mindless07 (lines 225-250); coordinates in BOHR in source",
    numbers: &Z_MINDLESS07,
    coords_bohr: &XYZ_MINDLESS07,
    charge: 0.0,
    uhf: 1,
};

/// mindless08: C O B F H Al H H O B Be C H H B F  (molstock.f90 lines 252-277, BOHR)
pub static Z_MINDLESS08: [u8; 16] = [6, 8, 5, 9, 1, 13, 1, 1, 8, 5, 4, 6, 1, 1, 5, 9];
pub static XYZ_MINDLESS08: [[f64; 3]; 16] = [
    [-1.27823293129313, 0.06442674490989, 2.76980447300615],
    [2.05039033278229, 0.64690940303039, -0.29571013189632],
    [-0.07388472989895, 2.46033979750309, -1.30590420482375],
    [1.10019432741349, 4.43501067437330, -2.64796515354449],
    [-1.89008873387150, 0.02064696008121, 4.74727599156952],
    [0.81013963557610, 1.41165582964016, -6.35835508532445],
    [2.51638337449170, 1.74086425451198, 3.45340860505386],
    [2.62048878651566, -1.58024532804571, 2.87415150030394],
    [-0.92472602392464, -3.37659091509259, -0.68138826965952],
    [-2.19962829538645, -2.53092502025386, 1.35654623095955],
    [0.92594749614406, -1.61669775704536, -1.93872059141561],
    [1.63141903847248, 0.18081362275364, 2.42899361614054],
    [-3.96336280784845, -3.68611886004249, 2.18920954455515],
    [-1.17097381446263, 1.08303722364990, -3.04753977323348],
    [-2.18263847972349, 2.31604957286801, 1.11461091308323],
    [2.02857282501340, -1.56917620284149, -4.65841766477431],
];
pub static MOL_MINDLESS08: OracleMolecule = OracleMolecule {
    name: "mindless08",
    source: "molstock.f90:mindless08 (lines 252-277); coordinates in BOHR in source",
    numbers: &Z_MINDLESS08,
    coords_bohr: &XYZ_MINDLESS08,
    charge: 0.0,
    uhf: 1,
};

/// mindless09: H H H H Li H C B H H Si H Cl F H B  (molstock.f90 lines 279-303, BOHR)
pub static Z_MINDLESS09: [u8; 16] = [1, 1, 1, 1, 3, 1, 6, 5, 1, 1, 14, 1, 17, 9, 1, 5];
pub static XYZ_MINDLESS09: [[f64; 3]; 16] = [
    [3.97360649552839, 1.71723751297383, -0.51862929250676],
    [0.16903666216522, 1.73154352333176, -0.40099024352959],
    [-3.94463844105182, -1.24346369608005, 0.09565841726334],
    [2.21647168119803, 4.10625979391554, 2.61391340002321],
    [-0.04488993380842, -2.16288302687041, 4.48488595610432],
    [3.52287141817194, -0.90500888687059, -5.00916337263077],
    [1.95336082370762, -0.83849036872324, -3.65515970516029],
    [2.05706981818495, 1.70095588601056, -2.06303335904159],
    [-6.40097100472159, -1.71072935987273, 3.14621771036234],
    [2.04751538182937, -2.55691868000982, -2.49926722310562],
    [2.03251078714394, 1.35094356516468, 2.02150308748654],
    [0.20477572129201, -0.93291693232462, -4.76431390827476],
    [-2.67673272939098, 1.40764602033672, 4.10347165469140],
    [-2.75901984658887, -3.73954809548334, 3.19373273207227],
    [1.96938102642596, 3.74070925169244, -3.03185101883736],
    [-4.32034786008576, -1.66533650719069, 2.28302516508337],
];
pub static MOL_MINDLESS09: OracleMolecule = OracleMolecule {
    name: "mindless09",
    source: "molstock.f90:mindless09 (lines 279-303); coordinates in BOHR in source",
    numbers: &Z_MINDLESS09,
    coords_bohr: &XYZ_MINDLESS09,
    charge: 0.0,
    uhf: 0,
};

/// mindless10: H Si H Cl C H F H C N B H Mg C H H  (molstock.f90 lines 305-330, BOHR)
pub static Z_MINDLESS10: [u8; 16] = [1, 14, 1, 17, 6, 1, 9, 1, 6, 7, 5, 1, 12, 6, 1, 1];
pub static XYZ_MINDLESS10: [[f64; 3]; 16] = [
    [3.57062307661218, -1.68792229443234, 2.78939425857465],
    [-2.08994110527129, 3.25317728228563, -0.42147881550833],
    [2.13532981939105, -1.71356933061236, -2.49234593851880],
    [-2.46885241522113, -4.41076598859264, -0.58746410797603],
    [3.86605901148259, -0.50808683490216, 1.10929274542242],
    [-4.57284898019279, -1.54920337824862, -2.63711913350102],
    [-4.99945502320431, 0.09990896897876, -3.20268495970371],
    [1.63618508154720, 2.66791559582643, -3.16904643876699],
    [-2.28445827511587, 0.42792856662334, 2.04433546457507],
    [0.78486183614848, 1.96692225005484, -1.58921219981020],
    [-0.92003258313224, -1.56076484060483, 0.46494611026243],
    [-1.07970143095156, 1.19037461384346, 3.56880222429743],
    [3.27327901654007, 3.47628642644825, 1.85050408639730],
    [1.64922592697103, -0.66726875777723, -0.77306391492380],
    [5.67004330685832, -1.05218123504276, 0.25282456342591],
    [-4.17031726246173, 0.06724895615223, 2.79231605575371],
];
pub static MOL_MINDLESS10: OracleMolecule = OracleMolecule {
    name: "mindless10",
    source: "molstock.f90:mindless10 (lines 305-330); coordinates in BOHR in source",
    numbers: &Z_MINDLESS10,
    coords_bohr: &XYZ_MINDLESS10,
    charge: 0.0,
    uhf: 1,
};

/// GFN2-xTB single-point references for the ten mindless structures.
/// test_gfn2.f90 lines 667-742 (ref_energies / ref_gnorms / ref_hlgaps),
/// thr = 1.0e-8.  `hl_gap` is in ELECTRON VOLT, `gnorm` = norm2(gradient).
pub static GFN2_MINDLESS_BASIC: [OracleCase; 10] = [
    OracleCase {
        mol: &MOL_MINDLESS01,
        refs: EnergyRefs {
            e_total: Some(-30.348902328339),
            e_elec: None, e_es: None, e_aes: None, e_axc: None,
            e_disp: None, e_rep: None,
            gnorm: Some(0.06081938165963),
            hl_gap: Some(2.2611412120964),
            thr: 1.0e-8,
        },
        note: "gas phase, acc=1.0, etemp=300 K, maxiter=250, printlevel=2, uhf=0",
    },
    OracleCase {
        mol: &MOL_MINDLESS02,
        refs: EnergyRefs {
            e_total: Some(-24.069929673504),
            e_elec: None, e_es: None, e_aes: None, e_axc: None,
            e_disp: None, e_rep: None,
            gnorm: Some(0.05480379303387),
            hl_gap: Some(1.2455369848896),
            thr: 1.0e-8,
        },
        note: "gas phase, acc=1.0, etemp=300 K, maxiter=250, printlevel=2, uhf=1",
    },
    OracleCase {
        mol: &MOL_MINDLESS03,
        refs: EnergyRefs {
            e_total: Some(-23.718708414840),
            e_elec: None, e_es: None, e_aes: None, e_axc: None,
            e_disp: None, e_rep: None,
            gnorm: Some(0.04179957306749),
            hl_gap: Some(0.1490345448030),
            thr: 1.0e-8,
        },
        note: "gas phase, acc=1.0, etemp=300 K, maxiter=250, printlevel=2, uhf=0",
    },
    OracleCase {
        mol: &MOL_MINDLESS04,
        refs: EnergyRefs {
            e_total: Some(-22.751497890244),
            e_elec: None, e_es: None, e_aes: None, e_axc: None,
            e_disp: None, e_rep: None,
            gnorm: Some(0.06932568214054),
            hl_gap: Some(1.2694246332861),
            thr: 1.0e-8,
        },
        note: "gas phase, acc=1.0, etemp=300 K, maxiter=250, printlevel=2, uhf=0",
    },
    OracleCase {
        mol: &MOL_MINDLESS05,
        refs: EnergyRefs {
            e_total: Some(-27.735987617741),
            e_elec: None, e_es: None, e_aes: None, e_axc: None,
            e_disp: None, e_rep: None,
            gnorm: Some(0.05133081215262),
            hl_gap: Some(2.2362028272626),
            thr: 1.0e-8,
        },
        note: "gas phase, acc=1.0, etemp=300 K, maxiter=250, printlevel=2, uhf=1",
    },
    OracleCase {
        mol: &MOL_MINDLESS06,
        refs: EnergyRefs {
            e_total: Some(-18.559531652263),
            e_elec: None, e_es: None, e_aes: None, e_axc: None,
            e_disp: None, e_rep: None,
            gnorm: Some(0.05897000784363),
            hl_gap: Some(2.6053844166160),
            thr: 1.0e-8,
        },
        note: "gas phase, acc=1.0, etemp=300 K, maxiter=250, printlevel=2, uhf=1",
    },
    OracleCase {
        mol: &MOL_MINDLESS07,
        refs: EnergyRefs {
            e_total: Some(-33.423246445911),
            e_elec: None, e_es: None, e_aes: None, e_axc: None,
            e_disp: None, e_rep: None,
            gnorm: Some(0.04600837003153),
            hl_gap: Some(2.6312636988491),
            thr: 1.0e-8,
        },
        note: "gas phase, acc=1.0, etemp=300 K, maxiter=250, printlevel=2, uhf=1",
    },
    OracleCase {
        mol: &MOL_MINDLESS08,
        refs: EnergyRefs {
            e_total: Some(-29.982410709899),
            e_elec: None, e_es: None, e_aes: None, e_axc: None,
            e_disp: None, e_rep: None,
            gnorm: Some(0.06088718433105),
            hl_gap: Some(0.8502228061534),
            thr: 1.0e-8,
        },
        note: "gas phase, acc=1.0, etemp=300 K, maxiter=250, printlevel=2, uhf=1",
    },
    OracleCase {
        mol: &MOL_MINDLESS09,
        refs: EnergyRefs {
            e_total: Some(-20.549458882257),
            e_elec: None, e_es: None, e_aes: None, e_axc: None,
            e_disp: None, e_rep: None,
            gnorm: Some(0.05314451272641),
            hl_gap: Some(3.2960732039022),
            thr: 1.0e-8,
        },
        note: "gas phase, acc=1.0, etemp=300 K, maxiter=250, printlevel=2, uhf=0",
    },
    OracleCase {
        mol: &MOL_MINDLESS10,
        refs: EnergyRefs {
            e_total: Some(-25.648093031152),
            e_elec: None, e_es: None, e_aes: None, e_axc: None,
            e_disp: None, e_rep: None,
            gnorm: Some(0.04588800056975),
            hl_gap: Some(0.4185654147579),
            thr: 1.0e-8,
        },
        note: "gas phase, acc=1.0, etemp=300 K, maxiter=250, printlevel=2, uhf=1",
    },
];

// ===========================================================================
// test_gfn2.f90 : test_gfn2_dmetal   (lines 831-901)
// ===========================================================================
//
// Fe(CO)5, neutral closed shell.  Three passes over the SAME structure:
//   iMol = 1 : gas phase
//   iMol = 2 : GBSA(still kernel) in CH2Cl2   (alpb = .false.)
//   iMol = 3 : ALPB(still kernel) in CH2Cl2   (alpb = .true.)
// via `addSolvationModel(env, calc, TSolvInput(solvent='ch2cl2',
//        alpb = iMol==3, kernel = gbKernel%still))`.
//
// NOTE: printlevel passed to `singlepoint` is 1 here (not 2).  Everything else
// is the calculator default: accuracy = 1.0, etemp = 300.0 K, maxiter = 250.
// thr = 1.0e-8.
//
// ONLY case 1 is a pure gas-phase GFN2 reference; cases 2 and 3 additionally
// require the GBSA/ALPB implicit solvation model with xtb's ch2cl2 parameters.

/// Fe(CO)5: fe c c c c c o o o o o  (molstock.f90 lines 992-1011, BOHR)
pub static Z_FECO5: [u8; 11] = [26, 6, 6, 6, 6, 6, 8, 8, 8, 8, 8];
pub static XYZ_FECO5: [[f64; 3]; 11] = [
    [-0.00000000000000, 0.00414196770719, 0.00000003847382],
    [0.00000000000000, 3.39649674965194, -0.00000185125214],
    [2.92058469648008, -1.71911047193131, 0.00000192819978],
    [-2.92058469648008, -1.71911047193131, 0.00000192819978],
    [0.00000000000000, 0.02144618830643, 3.39858524690276],
    [-0.00000000000000, 0.02144618830643, -3.39858516995512],
    [0.00000000000000, 5.64401208242199, -0.00000185125214],
    [4.85252146340858, -2.86696025455742, 0.00000003847382],
    [-4.85252146340858, -2.86696025455742, 0.00000003847382],
    [0.00000000000000, 0.03728587128806, 5.63976243880901],
    [-0.00000000000000, 0.03728776101402, -5.63976236186137],
];
pub static MOL_FECO5: OracleMolecule = OracleMolecule {
    name: "feco5",
    source: "molstock.f90:feco5 (lines 992-1011); coordinates in BOHR in source",
    numbers: &Z_FECO5,
    coords_bohr: &XYZ_FECO5,
    charge: 0.0,
    uhf: 0,
};

/// test_gfn2.f90 lines 831-901 (ref_energies / ref_gnorms / ref_hlgaps),
/// thr = 1.0e-8.  `hl_gap` in ELECTRON VOLT.
pub static GFN2_DMETAL: [OracleCase; 3] = [
    OracleCase {
        mol: &MOL_FECO5,
        refs: EnergyRefs {
            e_total: Some(-34.066853522474),
            e_elec: None, e_es: None, e_aes: None, e_axc: None,
            e_disp: None, e_rep: None,
            gnorm: Some(0.26985488354859),
            hl_gap: Some(2.9239308006972),
            thr: 1.0e-8,
        },
        note: "gas phase, acc=1.0, etemp=300 K, maxiter=250, printlevel=1",
    },
    OracleCase {
        mol: &MOL_FECO5,
        refs: EnergyRefs {
            e_total: Some(-34.078580189077),
            e_elec: None, e_es: None, e_aes: None, e_axc: None,
            e_disp: None, e_rep: None,
            gnorm: Some(0.26591831790033),
            hl_gap: Some(2.9163891345974),
            thr: 1.0e-8,
        },
        note: "GBSA (still kernel) in ch2cl2, alpb=false; otherwise as case 1",
    },
    OracleCase {
        mol: &MOL_FECO5,
        refs: EnergyRefs {
            e_total: Some(-34.078529449408),
            e_elec: None, e_es: None, e_aes: None, e_axc: None,
            e_disp: None, e_rep: None,
            gnorm: Some(0.26613440125774),
            hl_gap: Some(2.9168589130125),
            thr: 1.0e-8,
        },
        note: "ALPB (still kernel) in ch2cl2, alpb=true; otherwise as case 1",
    },
];

// ===========================================================================
// test_gfn2.f90 : test_gfn2_wbo   (lines 987-1091)
// ===========================================================================
//
// Wiberg-Mayer bond orders for two hexacyanido complexes.
//
// !! UNIT TRAP !!  `getMolecule` returns these two structures with the
// molstock literals interpreted as BOHR, but the test immediately rescales
// them with `mol%xyz = mol%xyz * aatoau` using `mctc_io_convert::aatoau`
// (mctc-lib / CODATA-2018).  The molstock literals are therefore ANGSTROM and
// the bohr values below are `literal * AATOAU_MCTC`.
//
// Both cases:
//   newXTBCalculator(env, mol, calc, 'param_gfn2-xtb.txt', 2)
//   newWavefunction(env, mol, calc, chk)              -> EEQ guess charges
//   calc%singlepoint(env, mol, chk, 2, .false., ...)  -> printlevel = 2
//   accuracy = 1.0, etemp = 300.0 K, maxiter = 250, no solvation
//   thr = 1.0e-8
//
// [Co(CN)6]^3-  is closed shell (uhf = 0) -> `get_wiberg`.
// [Fe(CN)6]^4-  is set up with uhf = 4    -> `get_unrestricted_wiberg`.
// Atom order in both structures: metal, then the six C, then the six N.

/// [Co(CN)6]3-: co c c c c c c n n n n n n  (molstock.f90 lines 1067-1089, ANGSTROM in source)
pub static Z_CO_CNX6: [u8; 13] = [27, 6, 6, 6, 6, 6, 6, 7, 7, 7, 7, 7, 7];
/// Coordinates converted to BOHR with the mctc-lib (CODATA-2018) constant.
pub static XYZ_CO_CNX6: [[f64; 3]; 13] = [
    [1.94877666423787 * AATOAU_MCTC, 0.19317347093307 * AATOAU_MCTC, -0.18341814349628 * AATOAU_MCTC],
    [1.81797069098334 * AATOAU_MCTC, 2.09322297545391 * AATOAU_MCTC, -0.13557960699323 * AATOAU_MCTC],
    [3.84410529185707 * AATOAU_MCTC, 0.32638512462790 * AATOAU_MCTC, -0.32326617548606 * AATOAU_MCTC],
    [0.05351867320654 * AATOAU_MCTC, 0.05921970587159 * AATOAU_MCTC, -0.04456772850566 * AATOAU_MCTC],
    [2.07888638555554 * AATOAU_MCTC, -1.70686814314262 * AATOAU_MCTC, -0.23025590574619 * AATOAU_MCTC],
    [2.09136372684550 * AATOAU_MCTC, 0.15595598873397 * AATOAU_MCTC, 1.71598181170762 * AATOAU_MCTC],
    [1.80637191292446 * AATOAU_MCTC, 0.23061626304675 * AATOAU_MCTC, -2.08282495154360 * AATOAU_MCTC],
    [5.00922648908409 * AATOAU_MCTC, 0.40491540990094 * AATOAU_MCTC, -0.40959258032660 * AATOAU_MCTC],
    [-1.11165037804906 * AATOAU_MCTC, -0.02302956650778 * AATOAU_MCTC, 0.03747983755938 * AATOAU_MCTC],
    [1.73422256026807 * AATOAU_MCTC, 3.26080060741577 * AATOAU_MCTC, -0.10606602566732 * AATOAU_MCTC],
    [2.15910094532487 * AATOAU_MCTC, -2.87478868845240 * AATOAU_MCTC, -0.25552216296531 * AATOAU_MCTC],
    [2.18240567286263 * AATOAU_MCTC, 0.13350207175117 * AATOAU_MCTC, 2.88316823771709 * AATOAU_MCTC],
    [1.71548136489902 * AATOAU_MCTC, 0.25339478036763 * AATOAU_MCTC, -3.25001660625405 * AATOAU_MCTC],
];
pub static MOL_CO_CNX6: OracleMolecule = OracleMolecule {
    name: "co_cnx6",
    source: "molstock.f90:co_cnx6 (lines 1067-1089), coordinates in ANGSTROM in source; scaled by mctc_io_convert::aatoau in test_gfn2.f90:test_gfn2_wbo (line 1028)",
    numbers: &Z_CO_CNX6,
    coords_bohr: &XYZ_CO_CNX6,
    charge: -3.0,
    uhf: 0,
};

/// [Fe(CN)6]4-: fe c c c c c c n n n n n n  (molstock.f90 lines 1091-1114, ANGSTROM in source)
pub static Z_FE_CNX6: [u8; 13] = [26, 6, 6, 6, 6, 6, 6, 7, 7, 7, 7, 7, 7];
/// Coordinates converted to BOHR with the mctc-lib (CODATA-2018) constant.
pub static XYZ_FE_CNX6: [[f64; 3]; 13] = [
    [1.94840992315069 * AATOAU_MCTC, 0.19244055581557 * AATOAU_MCTC, -0.18393767617093 * AATOAU_MCTC],
    [1.78272604464510 * AATOAU_MCTC, 2.62293683490692 * AATOAU_MCTC, -0.10723975007002 * AATOAU_MCTC],
    [4.32689647736570 * AATOAU_MCTC, 0.35980495482330 * AATOAU_MCTC, -0.35944563157517 * AATOAU_MCTC],
    [-0.43003654695118 * AATOAU_MCTC, 0.02471213925081 * AATOAU_MCTC, -0.00863311985379 * AATOAU_MCTC],
    [2.11416222449034 * AATOAU_MCTC, -2.23778736891213 * AATOAU_MCTC, -0.26000826782577 * AATOAU_MCTC],
    [2.12989310575441 * AATOAU_MCTC, 0.16148305276099 * AATOAU_MCTC, 2.24615988473859 * AATOAU_MCTC],
    [1.76690913095287 * AATOAU_MCTC, 0.22401331347493 * AATOAU_MCTC, -2.61356432743079 * AATOAU_MCTC],
    [5.49819068007791 * AATOAU_MCTC, 0.44208319690825 * AATOAU_MCTC, -0.44642524573858 * AATOAU_MCTC],
    [-1.60132363118181 * AATOAU_MCTC, -0.05824176614676 * AATOAU_MCTC, 0.07779983551021 * AATOAU_MCTC],
    [1.70181293250445 * AATOAU_MCTC, 3.79667254862885 * AATOAU_MCTC, -0.08319943830802 * AATOAU_MCTC],
    [2.19561869833960 * AATOAU_MCTC, -3.41158489904539 * AATOAU_MCTC, -0.27871155631627 * AATOAU_MCTC],
    [2.21856307276739 * AATOAU_MCTC, 0.13465068747712 * AATOAU_MCTC, 3.41927390294530 * AATOAU_MCTC],
    [1.67795788808459 * AATOAU_MCTC, 0.25531675005748 * AATOAU_MCTC, -3.78654860990502 * AATOAU_MCTC],
];
pub static MOL_FE_CNX6: OracleMolecule = OracleMolecule {
    name: "fe_cnx6",
    source: "molstock.f90:fe_cnx6 (lines 1091-1114), coordinates in ANGSTROM in source; scaled by mctc_io_convert::aatoau in test_gfn2.f90:test_gfn2_wbo (line 1062)",
    numbers: &Z_FE_CNX6,
    coords_bohr: &XYZ_FE_CNX6,
    charge: -4.0,
    uhf: 4,
};

/// test_gfn2.f90 lines 1047-1049 (RHF) and 1081-1083 (UHF), thr = 1.0e-8.
pub static GFN2_WBO: [OracleCase; 2] = [
    OracleCase {
        mol: &MOL_CO_CNX6,
        refs: EnergyRefs {
            e_total: Some(-34.191439852632),
            e_elec: None, e_es: None, e_aes: None, e_axc: None,
            e_disp: None, e_rep: None,
            gnorm: Some(0.041770673817),
            hl_gap: Some(3.769023080904),
            thr: 1.0e-8,
        },
        note: "closed shell (RHF); gas phase, acc=1.0, etemp=300 K, maxiter=250, printlevel=2",
    },
    OracleCase {
        mol: &MOL_FE_CNX6,
        refs: EnergyRefs {
            e_total: Some(-33.314958144107),
            e_elec: None, e_es: None, e_aes: None, e_axc: None,
            e_disp: None, e_rep: None,
            gnorm: Some(0.018945181484),
            hl_gap: Some(1.805948321662),
            thr: 1.0e-8,
        },
        note: "restricted open shell, uhf=4 (UHF Wiberg); gas phase, acc=1.0, etemp=300 K, maxiter=250, printlevel=2",
    },
];

/// Wiberg-Mayer bond orders `chk%wfn%wbo(i, j)` for [Co(CN)6]3-.
/// test_gfn2.f90 lines 1052-1054, thr = 1.0e-8.  Indices are 1-based.
pub static GFN2_WBO_CO_CNX6: [PairRef; 3] = [
    PairRef { label: "wbo(1,2)", i1: 1, j1: 2, value: 0.889766438284303, thr: 1.0e-8 },
    PairRef { label: "wbo(3,4)", i1: 3, j1: 4, value: 1.728632460261216E-002, thr: 1.0e-8 },
    PairRef { label: "wbo(2,10)", i1: 2, j1: 10, value: 2.73380919723017, thr: 1.0e-8 },
];

/// Wiberg-Mayer bond orders `chk%wfn%wbo(i, j)` for [Fe(CN)6]4- (uhf = 4).
/// test_gfn2.f90 lines 1087-1089, thr = 1.0e-8.  Indices are 1-based.
pub static GFN2_WBO_FE_CNX6: [PairRef; 3] = [
    PairRef { label: "wbo(1,2)", i1: 1, j1: 2, value: 0.587095913328687, thr: 1.0e-8 },
    PairRef { label: "wbo(3,4)", i1: 3, j1: 4, value: 3.798539382576892E-002, thr: 1.0e-8 },
    PairRef { label: "wbo(2,10)", i1: 2, j1: 10, value: 2.81892857328157, thr: 1.0e-8 },
];

// ===========================================================================
// test_repulsion.f90 : test_repulsion_cluster   (lines 39-150)
// ===========================================================================
//
// Isolated GFN2-xTB repulsion energy of caffeine (24 atoms), evaluated with
//   call initGFN2(rep)                        -> TRepulsionData for GFN2
//   call repulsionEnGrad(mol, rep, trans, 40.0_wp, energy, gradient, sigma)
// with `trans(3,1) = 0.0` (a single, zero lattice translation = molecular)
// and a real-space cutoff of 40.0 BOHR.
// This is exactly the quantity reported as `scc_results%e_rep`.
// thr = 1.0e-9.  Coordinates are in BOHR in the source.
//
// (The companion `test_repulsion_pbc3d` case is GFN1 + periodic and is not
//  transcribed here; see ORACLE_NOTES.md.)

pub static Z_REPULSION_CAFFEINE: [u8; 24] = [6, 7, 6, 7, 6, 6, 6, 8, 7, 6, 8, 7, 6, 6, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1];
/// Caffeine coordinates, BOHR (test_repulsion.f90 lines 54-79).
pub static XYZ_REPULSION_CAFFEINE: [[f64; 3]; 24] = [
    [2.02799738646442, 0.09231312124713, -0.14310895950963],
    [4.75011007621000, 0.02373496014051, -0.14324124033844],
    [6.33434307654413, 2.07098865582721, -0.14235306905930],
    [8.72860718071825, 1.38002919517619, -0.14265542523943],
    [8.65318821103610, -1.19324866489847, -0.14231527453678],
    [6.23857175648671, -2.08353643730276, -0.14218299370797],
    [5.63266886875962, -4.69950321056008, -0.13940509630299],
    [3.44931709749015, -5.48092386085491, -0.14318454855466],
    [7.77508917214346, -6.24427872938674, -0.13107140408805],
    [10.30229550927022, -5.39739796609292, -0.13672168520430],
    [12.07410272485492, -6.91573621641911, -0.13666499342053],
    [10.70038521493902, -2.79078533715849, -0.14148379504141],
    [13.24597858727017, -1.76969072232377, -0.14218299370797],
    [7.40891694074004, -8.95905928176407, -0.11636933482904],
    [1.38702118184179, 2.05575746325296, -0.14178615122154],
    [1.34622199478497, -0.86356704498496, 1.55590600570783],
    [1.34624089204623, -0.86133716815647, -1.84340893849267],
    [5.65596919189118, 4.00172183859480, -0.14131371969009],
    [14.67430918222276, -3.26230980007732, -0.14344911021228],
    [13.50897177220290, -0.60815166181684, 1.54898960808727],
    [13.50780014200488, -0.60614855212345, -1.83214617078268],
    [5.41408424778406, -9.49239668625902, -0.11022772492007],
    [8.31919801555568, -9.74947502841788, 1.56539243085954],
    [8.31511620712388, -9.76854236502758, -1.79108242206824],
];
pub static MOL_REPULSION_CAFFEINE: OracleMolecule = OracleMolecule {
    name: "caffeine",
    source: "test_repulsion.f90:test_repulsion_cluster (lines 39-150); coordinates in BOHR in source",
    numbers: &Z_REPULSION_CAFFEINE,
    coords_bohr: &XYZ_REPULSION_CAFFEINE,
    charge: 0.0,
    uhf: 0,
};

/// GFN2 repulsion energy of caffeine, cutoff 40.0 bohr.
/// test_repulsion.f90 line 109, thr = 1.0e-9.
pub static GFN2_REPULSION_CAFFEINE: EnergyRefs = EnergyRefs {
    e_total: None, e_elec: None, e_es: None, e_aes: None, e_axc: None,
    e_disp: None,
    e_rep: Some(0.49222837261241),
    gnorm: None, hl_gap: None,
    thr: 1.0e-9,
};
/// Real-space cutoff used by `repulsionEnGrad` in this test, in bohr.
pub static GFN2_REPULSION_CUTOFF_BOHR: f64 = 40.0;

// ===========================================================================
// Shared 32-atom structure (C12 H16 O4)
// ===========================================================================
//
// The very same coordinate block appears verbatim in
//   test_coordinationnumber.f90 (both subroutines, lines 52-90 / 169-207)
//   test_repulsion.f90:test_repulsion_pbc3d      (lines 171-209)
//   test_dftd4.f90 (all four subroutines, e.g. lines 64-102)
// and has been verified byte-identical across all of them by the transcription
// script.
//
// The Fortran literals are ANGSTROM and are scaled by
// `xtb_mctc_convert::aatoau` (autoaa = 0.52917726) -- NOT the mctc-lib
// constant.  The bohr values below are `literal * AATOAU_XTB`.
//
// Whether the structure is treated as PERIODIC depends on the test:
//   * test_coordinationnumber.f90 : periodic, `init(mol, at, xyz, lattice=lattice)`
//   * test_repulsion.f90:pbc3d    : periodic
//   * test_dftd4 2-body tests     : periodic
//   * test_dftd4 3-body tests     : MOLECULAR -- `init(mol, at, xyz)` is called
//     WITHOUT the lattice (test_dftd4.f90 lines 562 and 745), even though a
//     `lattice` parameter is declared in those subroutines.

pub static Z_CELL32: [u8; 32] = [8, 8, 8, 8, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1];
/// 32-atom coordinates, BOHR (Angstrom literals * AATOAU_XTB).
pub static XYZ_CELL32: [[f64; 3]; 32] = [
    [4.5853168464880421 * AATOAU_XTB, 4.9392326929575878 * AATOAU_XTB, 4.1894081210748118 * AATOAU_XTB],
    [5.8862267152491423 * AATOAU_XTB, 1.1425258978245871 * AATOAU_XTB, 6.5015058204768126 * AATOAU_XTB],
    [1.4284279616220412 * AATOAU_XTB, 4.6017511285540875 * AATOAU_XTB, 3.1465884436348119 * AATOAU_XTB],
    [2.3323404704521411 * AATOAU_XTB, 1.4471801154820869 * AATOAU_XTB, 0.7121932185858125 * AATOAU_XTB],
    [4.7333543155561415 * AATOAU_XTB, 2.7747291872305868 * AATOAU_XTB, 3.1951352976178122 * AATOAU_XTB],
    [5.6617754419101418 * AATOAU_XTB, 2.2133191164485870 * AATOAU_XTB, 2.1235404838618126 * AATOAU_XTB],
    [5.3107598618381422 * AATOAU_XTB, 2.6902988056185868 * AATOAU_XTB, 0.7384466319968125 * AATOAU_XTB],
    [4.4947071071761426 * AATOAU_XTB, 3.9530790692635867 * AATOAU_XTB, 0.6801776747598124 * AATOAU_XTB],
    [4.8005171923760424 * AATOAU_XTB, 4.9185102874975870 * AATOAU_XTB, 1.8186363449528122 * AATOAU_XTB],
    [4.6951362687070421 * AATOAU_XTB, 4.2781752812835867 * AATOAU_XTB, 3.1816411821728123 * AATOAU_XTB],
    [1.3838574419160412 * AATOAU_XTB, 5.2817805008910863 * AATOAU_XTB, 4.1482702947948136 * AATOAU_XTB],
    [1.0268974195990415 * AATOAU_XTB, 4.7234752637800881 * AATOAU_XTB, 5.4989995400388123 * AATOAU_XTB],
    [2.0852659694760409 * AATOAU_XTB, 5.0956317453800875 * AATOAU_XTB, 6.5351699846458127 * AATOAU_XTB],
    [2.3344644666691412 * AATOAU_XTB, -0.0736561690909131 * AATOAU_XTB, 6.4245628001158135 * AATOAU_XTB],
    [2.4894017448231409 * AATOAU_XTB, 0.6213510313930869 * AATOAU_XTB, 5.0967297417158131 * AATOAU_XTB],
    [1.5745272273791413 * AATOAU_XTB, 0.1243470825760870 * AATOAU_XTB, 3.9731040773988129 * AATOAU_XTB],
    [5.8221065925130420 * AATOAU_XTB, 5.3013563342055878 * AATOAU_XTB, 1.7264876737078123 * AATOAU_XTB],
    [3.4487807319551416 * AATOAU_XTB, 3.6355832152975864 * AATOAU_XTB, 0.7429568016758125 * AATOAU_XTB],
    [4.8499393376520423 * AATOAU_XTB, 3.4713855169305874 * AATOAU_XTB, 6.4691872586348129 * AATOAU_XTB],
    [0.2495364434351412 * AATOAU_XTB, 2.4795455690160870 * AATOAU_XTB, 2.1043557230378123 * AATOAU_XTB],
    [5.6691068338331423 * AATOAU_XTB, 1.1234174220755870 * AATOAU_XTB, 2.1414388326468128 * AATOAU_XTB],
    [3.7072009289431418 * AATOAU_XTB, 2.4357632918535872 * AATOAU_XTB, 3.0094700999208119 * AATOAU_XTB],
    [4.1414520030430415 * AATOAU_XTB, 5.7877262477775879 * AATOAU_XTB, 1.7803680119358125 * AATOAU_XTB],
    [5.0142851411171421 * AATOAU_XTB, 2.4165926460955873 * AATOAU_XTB, 4.1857610486448129 * AATOAU_XTB],
    [3.0280930003030413 * AATOAU_XTB, 4.6201081184690871 * AATOAU_XTB, 6.2533190952188136 * AATOAU_XTB],
    [0.5863628696651412 * AATOAU_XTB, 0.5757236365910867 * AATOAU_XTB, 4.1021714214668128 * AATOAU_XTB],
    [2.3776130524831411 * AATOAU_XTB, 1.6969724987740866 * AATOAU_XTB, 5.2327688986668139 * AATOAU_XTB],
    [1.9486148363011413 * AATOAU_XTB, 0.4390675147070869 * AATOAU_XTB, 2.9999022491838123 * AATOAU_XTB],
    [3.5312997625581413 * AATOAU_XTB, 0.4467415528495868 * AATOAU_XTB, 4.8114121395028135 * AATOAU_XTB],
    [6.5089895990100421 * AATOAU_XTB, 5.2100409408535882 * AATOAU_XTB, 6.0066553789008132 * AATOAU_XTB],
    [0.9001165013630412 * AATOAU_XTB, 3.6420787128610868 * AATOAU_XTB, 5.4413106648508132 * AATOAU_XTB],
    [1.6012116650460413 * AATOAU_XTB, 5.6845471271780879 * AATOAU_XTB, 0.7675566847298124 * AATOAU_XTB],
];

/// Lattice vectors in BOHR.  `LATTICE_CELL32[i]` is Fortran
/// `lattice(:, i+1)`, i.e. the i-th lattice vector (xtb stores vectors as
/// columns of `mol%lattice`).
pub static LATTICE_CELL32: [[f64; 3]; 3] = [
    [6.4411018522600 * AATOAU_XTB, 0.0492571261505 * AATOAU_XTB, 0.2192046129910 * AATOAU_XTB],
    [0.0462076831749 * AATOAU_XTB, 6.6435057067500 * AATOAU_XTB, 0.1670513770770 * AATOAU_XTB],
    [0.2262248220170 * AATOAU_XTB, -0.9573234940220 * AATOAU_XTB, 6.7608039126200 * AATOAU_XTB],
];

pub static MOL_CELL32_PERIODIC: PeriodicMolecule = PeriodicMolecule {
    name: "cell32",
    source: "test_coordinationnumber.f90:test_ncoord_pbc3d_latticepoints (lines 39-153); coordinates and lattice in ANGSTROM in source, scaled by xtb_mctc_convert::aatoau",
    numbers: &Z_CELL32,
    coords_bohr: &XYZ_CELL32,
    lattice_bohr: LATTICE_CELL32,
    charge: 0.0,
    uhf: 0,
};

/// The same structure treated as an isolated cluster (used by the D4
/// three-body tests, which call `init(mol, at, xyz)` without a lattice).
pub static MOL_CELL32_MOLECULAR: OracleMolecule = OracleMolecule {
    name: "cell32-molecular",
    source: "test_dftd4.f90:test_dftd4_pbc3d_threebody_neighs/_latp (lines 471-651 / 654-834); coordinates in ANGSTROM in source, scaled by xtb_mctc_convert::aatoau; NOTE the subroutines declare a lattice but call init(mol, at, xyz) without it",
    numbers: &Z_CELL32,
    coords_bohr: &XYZ_CELL32,
    charge: 0.0,
    uhf: 0,
};

// ===========================================================================
// test_coordinationnumber.f90 : test_ncoord_pbc3d_latticepoints (lines 39-153)
// ===========================================================================
//
// Coordination numbers of the 32-atom cell above, evaluated PERIODICALLY with
//   call init_l(latp, env, mol, 40.0_wp)
//   call latp%getLatticePoints(trans, 40.0_wp)
//   call getCoordinationNumber(mol, trans, 40.0_wp, cnType%<flavour>, cn, dcndr, dcndL)
// i.e. a real-space cutoff of 40.0 BOHR in every case.  thr = 1.0e-10.
//
// The identical reference values are re-checked with a neighbour list in
// test_ncoord_pbc3d_neighbourlist (lines 156-276).
//
// cnType flavours (src/disp/coordinationnumber.F90:41-58, 186-199).  All four
// use the D3 covalent radii (`covalentRadD3`); only `cov` applies the Pauling
// electronegativity scaling (`enscale = .true.`):
//   exp (=1) -> original DFT-D3 exponential counting function,  kcn = 16.0
//   erf (=2) -> faster-decaying error-function CN,               kcn =  7.5
//   cov (=3) -> erf CN + EN covalency correction,                kcn =  7.5
//               (this is the CN fed into the D4 dispersion inside GFN2)
//   gfn (=4) -> long-ranged D3-type CN (`gfnCount`),             kcn = 10.0
//               (used for the GFN2 Hamiltonian self-energies)
//
// `dcndr_norm` is `norm2(dcndr)` over the full (3, nat, nat) array.

/// cnType%exp: original DFT-D3 exponential CN, kcn = 16.0
pub static CN_EXP_REFS: [ScalarRef; 6] = [
    ScalarRef { label: "cn(1)", index1: 1, value: 1.0644889257925, thr: 1.0e-10 },
    ScalarRef { label: "cn(2)", index1: 2, value: 1.0631767469669, thr: 1.0e-10 },
    ScalarRef { label: "cn(11)", index1: 11, value: 3.1006970695816, thr: 1.0e-10 },
    ScalarRef { label: "cn(18)", index1: 18, value: 1.0075732171735, thr: 1.0e-10 },
    ScalarRef { label: "cn(19)", index1: 19, value: 1.0059732047433, thr: 1.0e-10 },
    ScalarRef { label: "cn(26)", index1: 26, value: 1.0076129647756, thr: 1.0e-10 },
];

/// cnType%erf: faster-decaying error-function CN, kcn = 7.5
pub static CN_ERF_REFS: [ScalarRef; 7] = [
    ScalarRef { label: "cn(4)", index1: 4, value: 1.0017771035280, thr: 1.0e-10 },
    ScalarRef { label: "cn(8)", index1: 8, value: 3.9823122257845, thr: 1.0e-10 },
    ScalarRef { label: "cn(12)", index1: 12, value: 3.9825267700108, thr: 1.0e-10 },
    ScalarRef { label: "cn(14)", index1: 14, value: 2.9944763199487, thr: 1.0e-10 },
    ScalarRef { label: "cn(15)", index1: 15, value: 3.9804643916712, thr: 1.0e-10 },
    ScalarRef { label: "cn(16)", index1: 16, value: 3.9809919526339, thr: 1.0e-10 },
    ScalarRef { label: "cn(31)", index1: 31, value: 0.9937992456497, thr: 1.0e-10 },
];

/// cnType%cov: erf CN + Pauling-EN covalency correction, kcn = 7.5 -- the CN used by D4 inside GFN2
pub static CN_COV_REFS: [ScalarRef; 6] = [
    ScalarRef { label: "cn(9)", index1: 9, value: 3.8048129507609, thr: 1.0e-10 },
    ScalarRef { label: "cn(13)", index1: 13, value: 3.8069332740701, thr: 1.0e-10 },
    ScalarRef { label: "cn(20)", index1: 20, value: 0.9239504636072, thr: 1.0e-10 },
    ScalarRef { label: "cn(21)", index1: 21, value: 0.9245161490576, thr: 1.0e-10 },
    ScalarRef { label: "cn(22)", index1: 22, value: 0.9236911432582, thr: 1.0e-10 },
    ScalarRef { label: "cn(30)", index1: 30, value: 0.9241833212868, thr: 1.0e-10 },
];

/// cnType%gfn: long-ranged D3-type CN, kcn = 10.0 -- used for the GFN2 Hamiltonian self-energies
pub static CN_GFN_REFS: [ScalarRef; 6] = [
    ScalarRef { label: "cn(3)", index1: 3, value: 1.1819234421527, thr: 1.0e-10 },
    ScalarRef { label: "cn(5)", index1: 5, value: 4.2453004956734, thr: 1.0e-10 },
    ScalarRef { label: "cn(10)", index1: 10, value: 3.3142686980438, thr: 1.0e-10 },
    ScalarRef { label: "cn(23)", index1: 23, value: 1.0257176118018, thr: 1.0e-10 },
    ScalarRef { label: "cn(24)", index1: 24, value: 1.0254266219049, thr: 1.0e-10 },
    ScalarRef { label: "cn(32)", index1: 32, value: 1.0249293241088, thr: 1.0e-10 },
];

pub static CN_REF_SETS: [CnRefSet; 4] = [
    CnRefSet {
        cn_type: "exp",
        source: "test_coordinationnumber.f90:test_ncoord_pbc3d_latticepoints",
        cn: &CN_EXP_REFS,
        dcndr_norm: 1.0111771304250,
        thr: 1.0e-10,
    },
    CnRefSet {
        cn_type: "erf",
        source: "test_coordinationnumber.f90:test_ncoord_pbc3d_latticepoints",
        cn: &CN_ERF_REFS,
        dcndr_norm: 0.56981134655575,
        thr: 1.0e-10,
    },
    CnRefSet {
        cn_type: "cov",
        source: "test_coordinationnumber.f90:test_ncoord_pbc3d_latticepoints",
        cn: &CN_COV_REFS,
        dcndr_norm: 0.53663107191832,
        thr: 1.0e-10,
    },
    CnRefSet {
        cn_type: "gfn",
        source: "test_coordinationnumber.f90:test_ncoord_pbc3d_latticepoints",
        cn: &CN_GFN_REFS,
        dcndr_norm: 2.9659913317090,
        thr: 1.0e-10,
    },
];
/// Real-space cutoff used for all four CN flavours, in bohr.
pub static CN_CUTOFF_BOHR: f64 = 40.0;

// ===========================================================================
// test_dftd4.f90
// ===========================================================================
//
// !! IMPORTANT !!  None of the DFT-D4 unit tests in test_dftd4.f90 uses
// GFN2-xTB charges or the GFN2 D4 damping parameters.  They all use the
// PBE-D4 damping set
//     s6 = 1.0, s8 = 0.95948085, a1 = 0.38574991, a2 = 4.80688534
// with the D4 reference model built by
//     newD4Model(dispm, g_a = 3.0, g_c = 2.0, refqmode = p_refq_goedecker)
// and a Gaussian weighting exponent wf = 6.0.
// They are transcribed anyway because they exercise exactly the D4 machinery
// that GFN2 reuses (see ORACLE_NOTES.md).
//
// The two THREE-BODY (ATM) cases are the most self-contained ones: they need
// no atomic charges at all, only the `cov` coordination number.

/// PBE-D4 damping parameters used by every case in test_dftd4.f90.
pub struct D4Params {
    pub s6: f64,
    pub s8: f64,
    pub a1: f64,
    pub a2: f64,
    pub s9: f64,
    /// Charge-scaling exponent of the D4 reference model.
    pub g_a: f64,
    /// Charge-scaling chemical-hardness factor of the D4 reference model.
    pub g_c: f64,
    /// Gaussian weighting exponent for the reference CN interpolation.
    pub wf: f64,
}

/// test_dftd4.f90 lines 103-108 (two-body cases, s9 = 0).
pub static D4_PBE_TWOBODY: D4Params = D4Params {
    s6: 1.0,
    s8: 0.95948085,
    a1: 0.38574991,
    a2: 4.80688534,
    s9: 0.0,
    g_a: 3.0,
    g_c: 2.0,
    wf: 6.0,
};

/// test_dftd4.f90 lines 533-538 / 716-721 (three-body cases, s9 = 1).
pub static D4_PBE_THREEBODY: D4Params = D4Params {
    s6: 1.0,
    s8: 0.95948085,
    a1: 0.38574991,
    a2: 4.80688534,
    s9: 1.0,
    g_a: 3.0,
    g_c: 2.0,
    wf: 6.0,
};

/// Two-body D4 energy of the PERIODIC 32-atom cell (`MOL_CELL32_PERIODIC`).
///
/// Pipeline (test_dftd4.f90 lines 157-166 / 372-381):
///   CN(erf, cutoff 40 bohr) -> cutCoordinationNumber(maxCN = 8.0)
///   -> getENCharges (EEQ electronegativity-equilibration charges)
///   -> CN(cov, cutoff 40 bohr)
///   -> d4_gradient(..., cutoff 60 bohr)
/// Identical value from the neighbour-list (line 168) and lattice-point
/// (line 383) code paths.  thr = 1.0e-10.
pub static D4_CELL32_TWOBODY_ENERGY: f64 = -0.73670210332109E-01;
pub static D4_CELL32_TWOBODY_GNORM: f64 = 0.67876404541808E-03;
pub static D4_CELL32_TWOBODY_THR: f64 = 1.0e-10;
pub static D4_CELL32_TWOBODY_CN_CUTOFF_BOHR: f64 = 40.0;
pub static D4_CELL32_TWOBODY_DISP_CUTOFF_BOHR: f64 = 60.0;
pub static D4_CELL32_TWOBODY_MAX_CN: f64 = 8.0;

/// Selected two-body gradient components, `gradient(cart, atom)`.
/// test_dftd4.f90 lines 171-173 (neighbour list) -- the lattice-point variant
/// (lines 386-388) differs only in the last digit of gradient(2,7)
/// (0.85632660892001E-04).
pub static D4_CELL32_TWOBODY_GRADIENT: [PairRef; 3] = [
    PairRef { label: "gradient(1,3)", i1: 1, j1: 3, value: -0.48796348327688E-04, thr: 1.0e-10 },
    PairRef { label: "gradient(2,7)", i1: 2, j1: 7, value: 0.85632660892000E-04, thr: 1.0e-10 },
    PairRef { label: "gradient(3,12)", i1: 3, j1: 12, value: 0.15057422955536E-04, thr: 1.0e-10 },
];

/// Three-body (ATM) D4 energy of the MOLECULAR 32-atom cluster
/// (`MOL_CELL32_MOLECULAR`), neighbour-list code path.
///
/// Pipeline (test_dftd4.f90 lines 573-582):
///   CN(cov, cutoff 15 bohr) -> d4_atm_gradient(..., neighbour list @ 15 bohr)
/// No atomic charges enter the ATM term.  thr = 1.0e-10.
pub static D4_CELL32_ATM_NEIGHS_ENERGY: f64 = 0.44030151321408E-03;
pub static D4_CELL32_ATM_NEIGHS_GNORM: f64 = 0.54938536852646E-04;

/// Three-body (ATM) D4 energy of the same cluster, lattice-point code path
/// (test_dftd4.f90 lines 756-765; `d4_atm_gradient(..., trans, ..., 15.0_wp, ...)`).
/// The tiny difference from the neighbour-list value is a cutoff-handling
/// artefact inside xtb, not a different physical quantity.
pub static D4_CELL32_ATM_LATP_ENERGY: f64 = 0.44070137748975E-03;
pub static D4_CELL32_ATM_LATP_GNORM: f64 = 0.54976067894467E-04;

pub static D4_CELL32_ATM_THR: f64 = 1.0e-10;
pub static D4_CELL32_ATM_CUTOFF_BOHR: f64 = 15.0;

/// Selected ATM gradient components, neighbour-list path
/// (test_dftd4.f90 lines 586-588).
pub static D4_CELL32_ATM_NEIGHS_GRADIENT: [PairRef; 3] = [
    PairRef { label: "gradient(1,3)", i1: 1, j1: 3, value: -0.44803663456486E-05, thr: 1.0e-10 },
    PairRef { label: "gradient(2,7)", i1: 2, j1: 7, value: -0.11366396738396E-05, thr: 1.0e-10 },
    PairRef { label: "gradient(3,12)", i1: 3, j1: 12, value: -0.76710649053134E-05, thr: 1.0e-10 },
];

/// Selected ATM gradient components, lattice-point path
/// (test_dftd4.f90 lines 770-772).
pub static D4_CELL32_ATM_LATP_GRADIENT: [PairRef; 3] = [
    PairRef { label: "gradient(1,3)", i1: 1, j1: 3, value: -0.44417914354499E-05, thr: 1.0e-10 },
    PairRef { label: "gradient(2,7)", i1: 2, j1: 7, value: -0.11543946516301E-05, thr: 1.0e-10 },
    PairRef { label: "gradient(3,12)", i1: 3, j1: 12, value: -0.76778342664578E-05, thr: 1.0e-10 },
];

// ===========================================================================
// Convenience index
// ===========================================================================

/// Every gas-phase GFN2-xTB single-point case with a total-energy reference.
/// (Solvated cases from `GFN2_DMETAL` indices 1 and 2 are deliberately
/// excluded -- they need GBSA/ALPB.)
pub static GFN2_GAS_PHASE_CASES: [OracleCase; 14] = [
    OracleCase {
        mol: &MOL_GFN2_SCC_WATER,
        refs: EnergyRefs {
            e_total: Some(-5.070451355118),
            e_elec: Some(-5.104362813671),
            e_es: Some(0.031408028914),
            e_aes: Some(0.000563300591),
            e_axc: Some(-0.000813611055),
            e_disp: Some(-0.000141250480),
            e_rep: Some(0.033911458523),
            gnorm: Some(0.006457420125),
            hl_gap: Some(14.450372368833),
            thr: 1.0e-7,
        },
        note: "test_gfn2_scc; direct scf() call: et=300 K, maxiter=50, acc=1.0, prlevel=2, SAD guess q=0",
    },
    OracleCase {
        mol: &MOL_GFN2_API_PROPYNE,
        refs: EnergyRefs {
            e_total: Some(-8.3824793849585),
            e_elec: None, e_es: None, e_aes: None, e_axc: None,
            e_disp: None, e_rep: None,
            gnorm: Some(0.11544410028854E-01),
            hl_gap: Some(7.0005867526665),
            thr: 1.0e-9,
        },
        note: "test_gfn2_api; calculator defaults: acc=1.0, etemp=300 K, maxiter=250, EEQ guess",
    },
    OracleCase {
        mol: &MOL_MINDLESS01,
        refs: EnergyRefs {
            e_total: Some(-30.348902328339),
            e_elec: None, e_es: None, e_aes: None, e_axc: None,
            e_disp: None, e_rep: None,
            gnorm: Some(0.06081938165963),
            hl_gap: Some(2.2611412120964),
            thr: 1.0e-8,
        },
        note: "test_gfn2_mindless_basic; acc=1.0, etemp=300 K, maxiter=250, uhf=0",
    },
    OracleCase {
        mol: &MOL_MINDLESS02,
        refs: EnergyRefs {
            e_total: Some(-24.069929673504),
            e_elec: None, e_es: None, e_aes: None, e_axc: None,
            e_disp: None, e_rep: None,
            gnorm: Some(0.05480379303387),
            hl_gap: Some(1.2455369848896),
            thr: 1.0e-8,
        },
        note: "test_gfn2_mindless_basic; acc=1.0, etemp=300 K, maxiter=250, uhf=1",
    },
    OracleCase {
        mol: &MOL_MINDLESS03,
        refs: EnergyRefs {
            e_total: Some(-23.718708414840),
            e_elec: None, e_es: None, e_aes: None, e_axc: None,
            e_disp: None, e_rep: None,
            gnorm: Some(0.04179957306749),
            hl_gap: Some(0.1490345448030),
            thr: 1.0e-8,
        },
        note: "test_gfn2_mindless_basic; acc=1.0, etemp=300 K, maxiter=250, uhf=0",
    },
    OracleCase {
        mol: &MOL_MINDLESS04,
        refs: EnergyRefs {
            e_total: Some(-22.751497890244),
            e_elec: None, e_es: None, e_aes: None, e_axc: None,
            e_disp: None, e_rep: None,
            gnorm: Some(0.06932568214054),
            hl_gap: Some(1.2694246332861),
            thr: 1.0e-8,
        },
        note: "test_gfn2_mindless_basic; acc=1.0, etemp=300 K, maxiter=250, uhf=0",
    },
    OracleCase {
        mol: &MOL_MINDLESS05,
        refs: EnergyRefs {
            e_total: Some(-27.735987617741),
            e_elec: None, e_es: None, e_aes: None, e_axc: None,
            e_disp: None, e_rep: None,
            gnorm: Some(0.05133081215262),
            hl_gap: Some(2.2362028272626),
            thr: 1.0e-8,
        },
        note: "test_gfn2_mindless_basic; acc=1.0, etemp=300 K, maxiter=250, uhf=1",
    },
    OracleCase {
        mol: &MOL_MINDLESS06,
        refs: EnergyRefs {
            e_total: Some(-18.559531652263),
            e_elec: None, e_es: None, e_aes: None, e_axc: None,
            e_disp: None, e_rep: None,
            gnorm: Some(0.05897000784363),
            hl_gap: Some(2.6053844166160),
            thr: 1.0e-8,
        },
        note: "test_gfn2_mindless_basic; acc=1.0, etemp=300 K, maxiter=250, uhf=1",
    },
    OracleCase {
        mol: &MOL_MINDLESS07,
        refs: EnergyRefs {
            e_total: Some(-33.423246445911),
            e_elec: None, e_es: None, e_aes: None, e_axc: None,
            e_disp: None, e_rep: None,
            gnorm: Some(0.04600837003153),
            hl_gap: Some(2.6312636988491),
            thr: 1.0e-8,
        },
        note: "test_gfn2_mindless_basic; acc=1.0, etemp=300 K, maxiter=250, uhf=1",
    },
    OracleCase {
        mol: &MOL_MINDLESS08,
        refs: EnergyRefs {
            e_total: Some(-29.982410709899),
            e_elec: None, e_es: None, e_aes: None, e_axc: None,
            e_disp: None, e_rep: None,
            gnorm: Some(0.06088718433105),
            hl_gap: Some(0.8502228061534),
            thr: 1.0e-8,
        },
        note: "test_gfn2_mindless_basic; acc=1.0, etemp=300 K, maxiter=250, uhf=1",
    },
    OracleCase {
        mol: &MOL_MINDLESS09,
        refs: EnergyRefs {
            e_total: Some(-20.549458882257),
            e_elec: None, e_es: None, e_aes: None, e_axc: None,
            e_disp: None, e_rep: None,
            gnorm: Some(0.05314451272641),
            hl_gap: Some(3.2960732039022),
            thr: 1.0e-8,
        },
        note: "test_gfn2_mindless_basic; acc=1.0, etemp=300 K, maxiter=250, uhf=0",
    },
    OracleCase {
        mol: &MOL_MINDLESS10,
        refs: EnergyRefs {
            e_total: Some(-25.648093031152),
            e_elec: None, e_es: None, e_aes: None, e_axc: None,
            e_disp: None, e_rep: None,
            gnorm: Some(0.04588800056975),
            hl_gap: Some(0.4185654147579),
            thr: 1.0e-8,
        },
        note: "test_gfn2_mindless_basic; acc=1.0, etemp=300 K, maxiter=250, uhf=1",
    },
    OracleCase {
        mol: &MOL_FECO5,
        refs: EnergyRefs {
            e_total: Some(-34.066853522474),
            e_elec: None, e_es: None, e_aes: None, e_axc: None,
            e_disp: None, e_rep: None,
            gnorm: Some(0.26985488354859),
            hl_gap: Some(2.9239308006972),
            thr: 1.0e-8,
        },
        note: "test_gfn2_dmetal case 1 (gas phase); acc=1.0, etemp=300 K, maxiter=250, printlevel=1",
    },
    OracleCase {
        mol: &MOL_CO_CNX6,
        refs: EnergyRefs {
            e_total: Some(-34.191439852632),
            e_elec: None, e_es: None, e_aes: None, e_axc: None,
            e_disp: None, e_rep: None,
            gnorm: Some(0.041770673817),
            hl_gap: Some(3.769023080904),
            thr: 1.0e-8,
        },
        note: "test_gfn2_wbo RHF; charge -3; acc=1.0, etemp=300 K, maxiter=250",
    },
];

