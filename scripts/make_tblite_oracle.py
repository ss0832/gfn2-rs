#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Build the tblite oracle structure set: chemically sensible molecules
constructed from textbook bond lengths and angles, plus random displacements
of each.

The geometries are CONSTRUCTED here, from the internal coordinates written in
`MOLECULES` below, rather than taken from any benchmark set. That keeps the
oracle's structures free of third-party geometry data: only the reference
ENERGIES come from tblite. Nothing here is a stationary point of GFN2 - the
bond lengths are textbook values, not optimized ones - and the displaced
variants are further off still, which is the point: a single-point energy at a
minimum exercises far less of the potential energy surface than one on its
flank.

Displacements are drawn from a fixed-seed generator, so the whole set is
reproducible byte for byte.

Usage:
    python make_oracle_structures.py --out DIR
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import subprocess

import numpy as np

BOHR = 0.52917721090380  # not used here; coordinates are written in Angstrom


def diatomic(a: str, b: str, r: float):
    return [(a, (0.0, 0.0, 0.0)), (b, (0.0, 0.0, r))]


def linear(symbols, bonds):
    """Chain along z: symbols[0] at the origin, each next atom `bonds[i]` on."""
    out = []
    z = 0.0
    for i, s in enumerate(symbols):
        if i > 0:
            z += bonds[i - 1]
        out.append((s, (0.0, 0.0, z)))
    return out


def bent(centre: str, ligand: str, r: float, angle_deg: float):
    """`ligand-centre-ligand` in the xz plane, centre at the origin."""
    half = math.radians(angle_deg) / 2.0
    return [
        (centre, (0.0, 0.0, 0.0)),
        (ligand, (r * math.sin(half), 0.0, r * math.cos(half))),
        (ligand, (-r * math.sin(half), 0.0, r * math.cos(half))),
    ]


def planar3(centre: str, ligand: str, r: float):
    out = [(centre, (0.0, 0.0, 0.0))]
    for k in range(3):
        a = 2.0 * math.pi * k / 3.0
        out.append((ligand, (r * math.cos(a), r * math.sin(a), 0.0)))
    return out


def pyramidal3(centre: str, ligand: str, r: float, angle_deg: float):
    """XY3 with a Y-X-Y angle; the C3 axis is z."""
    # Solve for the polar angle theta from the ligand-ligand angle.
    cos_yxy = math.cos(math.radians(angle_deg))
    # cos(YXY) = cos^2(theta) + sin^2(theta) cos(120 deg)
    #          = cos^2(theta) - 0.5 sin^2(theta)
    # => cos^2(theta) = (cos(YXY) + 0.5) / 1.5
    cos2 = (cos_yxy + 0.5) / 1.5
    cos2 = min(max(cos2, 0.0), 1.0)
    theta = math.acos(math.sqrt(cos2))
    out = [(centre, (0.0, 0.0, 0.0))]
    for k in range(3):
        a = 2.0 * math.pi * k / 3.0
        out.append(
            (
                ligand,
                (
                    r * math.sin(theta) * math.cos(a),
                    r * math.sin(theta) * math.sin(a),
                    r * math.cos(theta),
                ),
            )
        )
    return out


TETRA = [
    (1.0, 1.0, 1.0),
    (1.0, -1.0, -1.0),
    (-1.0, 1.0, -1.0),
    (-1.0, -1.0, 1.0),
]


def tetrahedral4(centre: str, ligand: str, r: float):
    scale = r / math.sqrt(3.0)
    return [(centre, (0.0, 0.0, 0.0))] + [
        (ligand, (scale * v[0], scale * v[1], scale * v[2])) for v in TETRA
    ]


def methyl_x(x: str, r_cx: float, r_ch: float, tail=None):
    """H3C-X along +z, with an optional extra atom bonded to X."""
    atoms = [("C", (0.0, 0.0, 0.0)), (x, (0.0, 0.0, r_cx))]
    # Three hydrogens on the -z side, tetrahedral about C.
    theta = math.radians(180.0 - 109.5)
    for k in range(3):
        a = 2.0 * math.pi * k / 3.0
        atoms.append(
            (
                "H",
                (
                    r_ch * math.sin(theta) * math.cos(a),
                    r_ch * math.sin(theta) * math.sin(a),
                    r_ch * math.cos(theta),
                ),
            )
        )
    if tail is not None:
        sym, r_xh, angle = tail
        t = math.radians(180.0 - angle)
        atoms.append(
            (
                sym,
                (r_xh * math.sin(t), 0.0, r_cx - r_xh * math.cos(t)),
            )
        )
    return atoms


def ethane_like(r_cc: float, r_ch: float, angle_deg: float, staggered: bool = True):
    atoms = [("C", (0.0, 0.0, 0.0)), ("C", (0.0, 0.0, r_cc))]
    theta = math.radians(180.0 - angle_deg)
    for k in range(3):
        a = 2.0 * math.pi * k / 3.0
        atoms.append(
            (
                "H",
                (
                    r_ch * math.sin(theta) * math.cos(a),
                    r_ch * math.sin(theta) * math.sin(a),
                    r_ch * math.cos(theta),
                ),
            )
        )
    offset = math.pi / 3.0 if staggered else 0.0
    for k in range(3):
        a = 2.0 * math.pi * k / 3.0 + offset
        atoms.append(
            (
                "H",
                (
                    r_ch * math.sin(theta) * math.cos(a),
                    r_ch * math.sin(theta) * math.sin(a),
                    r_cc - r_ch * math.cos(theta),
                ),
            )
        )
    return atoms


def ethylene(r_cc: float, r_ch: float, angle_deg: float):
    half = r_cc / 2.0
    t = math.radians(angle_deg)
    dx = r_ch * math.sin(t - math.pi / 2.0)
    dz = r_ch * math.cos(t - math.pi / 2.0)
    return [
        ("C", (0.0, 0.0, -half)),
        ("C", (0.0, 0.0, half)),
        ("H", (dz, 0.0, -half - dx)),
        ("H", (-dz, 0.0, -half - dx)),
        ("H", (dz, 0.0, half + dx)),
        ("H", (-dz, 0.0, half + dx)),
    ]


def formaldehyde(r_co: float, r_ch: float, angle_deg: float):
    half = math.radians(angle_deg) / 2.0
    return [
        ("C", (0.0, 0.0, 0.0)),
        ("O", (0.0, 0.0, r_co)),
        ("H", (r_ch * math.sin(half), 0.0, -r_ch * math.cos(half))),
        ("H", (-r_ch * math.sin(half), 0.0, -r_ch * math.cos(half))),
    ]


def peroxide_like(centre: str, r_xx: float, r_xh: float, angle_deg: float, dihedral_deg: float):
    """H-X-X-H with a dihedral, the X-X bond along z."""
    half = r_xx / 2.0
    t = math.radians(180.0 - angle_deg)
    d = math.radians(dihedral_deg)
    return [
        (centre, (0.0, 0.0, -half)),
        (centre, (0.0, 0.0, half)),
        ("H", (r_xh * math.sin(t), 0.0, -half - r_xh * math.cos(t))),
        (
            "H",
            (
                r_xh * math.sin(t) * math.cos(d),
                r_xh * math.sin(t) * math.sin(d),
                half + r_xh * math.cos(t),
            ),
        ),
    ]


def hydrazine(r_nn: float, r_nh: float, angle_deg: float, dihedral_deg: float):
    half = r_nn / 2.0
    t = math.radians(180.0 - angle_deg)
    d = math.radians(dihedral_deg)
    atoms = [("N", (0.0, 0.0, -half)), ("N", (0.0, 0.0, half))]
    for sign in (1.0, -1.0):
        a = sign * math.radians(55.0)
        atoms.append(
            (
                "H",
                (
                    r_nh * math.sin(t) * math.cos(a),
                    r_nh * math.sin(t) * math.sin(a),
                    -half - r_nh * math.cos(t),
                ),
            )
        )
    for sign in (1.0, -1.0):
        a = sign * math.radians(55.0) + d
        atoms.append(
            (
                "H",
                (
                    r_nh * math.sin(t) * math.cos(a),
                    r_nh * math.sin(t) * math.sin(a),
                    half + r_nh * math.cos(t),
                ),
            )
        )
    return atoms


def methyl_nh2(r_cn: float, r_ch: float, r_nh: float, angle_deg: float):
    """H3C-NH2: a methyl group along -z from C, two hydrogens on N."""
    atoms = [("C", (0.0, 0.0, 0.0)), ("N", (0.0, 0.0, r_cn))]
    theta = math.radians(180.0 - 109.5)
    for k in range(3):
        a = 2.0 * math.pi * k / 3.0
        atoms.append(
            (
                "H",
                (
                    r_ch * math.sin(theta) * math.cos(a),
                    r_ch * math.sin(theta) * math.sin(a),
                    r_ch * math.cos(theta),
                ),
            )
        )
    t = math.radians(180.0 - angle_deg)
    for sign in (1.0, -1.0):
        atoms.append(
            (
                "H",
                (
                    sign * r_nh * math.sin(t) * math.cos(math.radians(60.0)),
                    sign * r_nh * math.sin(t) * math.sin(math.radians(60.0)),
                    r_cn - r_nh * math.cos(t),
                ),
            )
        )
    return atoms


def benzene(r_cc: float, r_ch: float):
    atoms = []
    ring = r_cc
    for k in range(6):
        a = 2.0 * math.pi * k / 6.0
        atoms.append(("C", (ring * math.cos(a), ring * math.sin(a), 0.0)))
    for k in range(6):
        a = 2.0 * math.pi * k / 6.0
        rr = ring + r_ch
        atoms.append(("H", (rr * math.cos(a), rr * math.sin(a), 0.0)))
    return atoms


# name -> (atoms, charge, unpaired electrons)
MOLECULES = {
    "h2": (diatomic("H", "H", 0.741), 0, 0),
    "lih": (diatomic("Li", "H", 1.595), 0, 0),
    "hf": (diatomic("H", "F", 0.917), 0, 0),
    "hcl": (diatomic("H", "Cl", 1.275), 0, 0),
    "hbr": (diatomic("H", "Br", 1.414), 0, 0),
    "hi": (diatomic("H", "I", 1.609), 0, 0),
    "n2": (diatomic("N", "N", 1.098), 0, 0),
    "co": (diatomic("C", "O", 1.128), 0, 0),
    "f2": (diatomic("F", "F", 1.412), 0, 0),
    "cl2": (diatomic("Cl", "Cl", 1.988), 0, 0),
    "br2": (diatomic("Br", "Br", 2.281), 0, 0),
    "i2": (diatomic("I", "I", 2.666), 0, 0),
    "nacl": (diatomic("Na", "Cl", 2.361), 0, 0),
    "beh2": (linear(["H", "Be", "H"], [1.334, 1.334]), 0, 0),
    "mgh2": (linear(["H", "Mg", "H"], [1.703, 1.703]), 0, 0),
    "znh2": (linear(["H", "Zn", "H"], [1.535, 1.535]), 0, 0),
    "zncl2": (linear(["Cl", "Zn", "Cl"], [2.072, 2.072]), 0, 0),
    "co2": (linear(["O", "C", "O"], [1.160, 1.160]), 0, 0),
    "cs2": (linear(["S", "C", "S"], [1.553, 1.553]), 0, 0),
    "hcn": (linear(["H", "C", "N"], [1.065, 1.153]), 0, 0),
    "c2h2": (linear(["H", "C", "C", "H"], [1.061, 1.203, 1.061]), 0, 0),
    "h2o": (bent("O", "H", 0.958, 104.5), 0, 0),
    "h2s": (bent("S", "H", 1.336, 92.1), 0, 0),
    "so2": (bent("S", "O", 1.431, 119.5), 0, 0),
    "bh3": (planar3("B", "H", 1.190), 0, 0),
    "alh3": (planar3("Al", "H", 1.586), 0, 0),
    "bf3": (planar3("B", "F", 1.313), 0, 0),
    "nh3": (pyramidal3("N", "H", 1.012, 106.7), 0, 0),
    "ph3": (pyramidal3("P", "H", 1.420, 93.5), 0, 0),
    "ash3": (pyramidal3("As", "H", 1.511, 92.1), 0, 0),
    "ch4": (tetrahedral4("C", "H", 1.087), 0, 0),
    "sih4": (tetrahedral4("Si", "H", 1.480), 0, 0),
    "geh4": (tetrahedral4("Ge", "H", 1.525), 0, 0),
    "ccl4": (tetrahedral4("C", "Cl", 1.767), 0, 0),
    "ticl4": (tetrahedral4("Ti", "Cl", 2.170), 0, 0),
    "nh4_cation": (tetrahedral4("N", "H", 1.028), 1, 0),
    "bh4_anion": (tetrahedral4("B", "H", 1.236), -1, 0),
    "ch3f": (methyl_x("F", 1.383, 1.095), 0, 0),
    "ch3cl": (methyl_x("Cl", 1.785, 1.090), 0, 0),
    "ch3oh": (methyl_x("O", 1.427, 1.094, tail=("H", 0.956, 108.5)), 0, 0),
    "ch3nh2": (methyl_nh2(1.471, 1.093, 1.010, 110.3), 0, 0),
    # d-block probes. All are closed-shell d0 (or d10 for Zn), so no
    # spin-polarization convention can enter the comparison.
    "sccl3": (planar3("Sc", "Cl", 2.290), 0, 0),
    "ticl4": (tetrahedral4("Ti", "Cl", 2.170), 0, 0),
    "tif4": (tetrahedral4("Ti", "F", 1.754), 0, 0),
    "tibr4": (tetrahedral4("Ti", "Br", 2.339), 0, 0),
    "zrcl4": (tetrahedral4("Zr", "Cl", 2.320), 0, 0),
    "hfcl4": (tetrahedral4("Hf", "Cl", 2.316), 0, 0),
    "vocl3": (
        [
            ("V", (0.0, 0.0, 0.0)),
            ("O", (0.0, 0.0, 1.570)),
            ("Cl", (2.030, 0.0, -0.520)),
            ("Cl", (-1.015, 1.758, -0.520)),
            ("Cl", (-1.015, -1.758, -0.520)),
        ],
        0,
        0,
    ),
    "ch3sh": (methyl_x("S", 1.819, 1.091, tail=("H", 1.336, 96.5)), 0, 0),
    "c2h6": (ethane_like(1.531, 1.096, 111.2), 0, 0),
    "c2h4": (ethylene(1.339, 1.085, 121.3), 0, 0),
    "ch2o": (formaldehyde(1.208, 1.116, 116.5), 0, 0),
    "h2o2": (peroxide_like("O", 1.452, 0.965, 100.0, 113.7), 0, 0),
    "n2h4": (hydrazine(1.447, 1.008, 109.2, 91.0), 0, 0),
    "c6h6": (benzene(1.397, 1.084), 0, 0),
}

# Root-mean-square displacement (Angstrom) of each generated variant. Variant 0
# is the constructed geometry itself.
DISPLACEMENTS = [0.0, 0.06, 0.13, 0.24]


def write_xyz(path: pathlib.Path, atoms, comment: str) -> None:
    lines = [str(len(atoms)), comment]
    for sym, (x, y, z) in atoms:
        lines.append(f"{sym:<3s} {x:>18.12f} {y:>18.12f} {z:>18.12f}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


RUST_HEADER = '''// SPDX-License-Identifier: GPL-3.0-or-later
// GENERATED FILE - regenerate with `python scripts/make_tblite_oracle.py`.
//
// Reference GFN2-xTB total energies from tblite and, as an independent second
// opinion, from xtb. Both are LGPL-3.0-or-later; the numbers are reproduced
// here with attribution (THIRD_PARTY_NOTICES.md section 6). Test-only:
// `tests/` ships in the crate and the archive, not in the wheel.
//
// The GEOMETRIES are not third-party data. `scripts/make_tblite_oracle.py`
// constructs them from the textbook internal coordinates written in that
// script and then displaces them with a fixed-seed generator, so the set
// carries no benchmark-database provenance. None is a stationary point of
// GFN2: `_v0` uses textbook bond lengths, `_v1`..`_v3` add root-mean-square
// displacements of 0.06, 0.13 and 0.24 Angstrom.

/// One reference: name, formal charge, unpaired electrons, atoms as
/// `(Z, x, y, z)` in ANGSTROM, and the two reference total energies in Hartree.
pub struct TbliteReference {
    pub name: &'static str,
    pub charge: f64,
    pub uhf: usize,
    pub atoms: &'static [(u8, f64, f64, f64)],
    pub tblite_total_energy: f64,
    pub xtb_total_energy: f64,
}

'''

ELEMENTS = [
    "", "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne", "Na", "Mg", "Al", "Si", "P", "S",
    "Cl", "Ar", "K", "Ca", "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn", "Ga", "Ge",
    "As", "Se", "Br", "Kr", "Rb", "Sr", "Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd",
    "In", "Sn", "Sb", "Te", "I", "Xe", "Cs", "Ba", "La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd",
    "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu", "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg",
    "Tl", "Pb", "Bi", "Po", "At", "Rn",
]


def run_reference(command: list[str], path: pathlib.Path, charge: int, uhf: int, pattern) -> float | None:
    """Run one reference program on `path`, returning its total energy."""
    cmd = [c.format(file=str(path), charge=charge, uhf=uhf) for c in command]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
    return pattern(proc.stdout + proc.stderr)


def tblite_energy(text: str):
    for line in reversed(text.splitlines()):
        if line.strip().startswith("total energy"):
            return float(line.split()[2])
    return None


def xtb_energy(text: str):
    for line in reversed(text.splitlines()):
        if "TOTAL ENERGY" in line:
            return float(line.split()[3])
    return None


def emit_rust(out: pathlib.Path, index, tblite, xtb, rust: pathlib.Path) -> int:
    body = []
    n = 0
    for entry in index:
        name = entry["name"]
        if name not in tblite or name not in xtb:
            continue
        lines = (out / f"{name}.xyz").read_text(encoding="utf-8").splitlines()
        body.append(f'    TbliteReference {{\n        name: "{name}",')
        body.append(f"        charge: {float(entry['charge']):.1f},")
        body.append(f"        uhf: {entry['uhf']},")
        body.append("        atoms: &[")
        for line in lines[2:]:
            parts = line.split()
            if len(parts) != 4:
                continue
            # The coordinate TOKENS go through verbatim: the reference energy
            # belongs to the geometry the reference program parsed out of the
            # .xyz, so the Rust literal has to be the same decimal string. An
            # oracle whose structure has drifted from the one that was computed
            # pins nothing.
            body.append(f"            ({ELEMENTS.index(parts[0])}, {parts[1]}, {parts[2]}, {parts[3]}),")
        body.append("        ],")
        body.append(f"        tblite_total_energy: {tblite[name]:.14e},")
        body.append(f"        xtb_total_energy: {xtb[name]:.14e},")
        body.append("    },")
        n += 1
    text = RUST_HEADER
    text += f"/// {n} references.\n"
    text += "pub const TBLITE_REFERENCES: &[TbliteReference] = &[\n"
    text += "\n".join(body)
    text += "\n];\n"
    rust.write_text(text, encoding="utf-8", newline="\n")
    return n


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True, help="directory for the generated .xyz files")
    ap.add_argument("--seed", type=int, default=20260907)
    ap.add_argument(
        "--tblite",
        nargs="+",
        default=None,
        help="tblite command; {file} {charge} {uhf} are substituted. Example: "
        "--tblite tblite run --method gfn2 --charge {charge} --spin {uhf} {file}",
    )
    ap.add_argument("--xtb", nargs="+", default=None, help="xtb command, same substitutions")
    ap.add_argument("--emit", default=None, help="write tests/oracle/tblite_data.rs here")
    args = ap.parse_args()
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    index = []
    for name in sorted(MOLECULES):
        atoms, charge, uhf = MOLECULES[name]
        base = np.array([p for _, p in atoms], dtype=float)
        symbols = [s for s, _ in atoms]
        for variant, amplitude in enumerate(DISPLACEMENTS):
            if amplitude == 0.0:
                coords = base
            else:
                # Fixed-seed Gaussian displacement, scaled so the RMS
                # displacement per atom is `amplitude`.
                noise = rng.normal(size=base.shape)
                noise *= amplitude / math.sqrt(3.0)
                coords = base + noise
            label = f"{name}_v{variant}"
            displaced = [(symbols[i], tuple(coords[i])) for i in range(len(symbols))]
            write_xyz(
                out / f"{label}.xyz",
                displaced,
                f"{label} charge={charge} uhf={uhf} rms_displacement_angstrom={amplitude}",
            )
            index.append(
                {
                    "name": label,
                    "charge": charge,
                    "uhf": uhf,
                    "displacement": amplitude,
                    "natoms": len(symbols),
                }
            )
    (out / "index.json").write_text(json.dumps(index, indent=1), encoding="utf-8")
    print(f"{len(index)} structures from {len(MOLECULES)} molecules -> {out}")

    if args.tblite is None and args.xtb is None:
        return 0
    tblite: dict[str, float] = {}
    xtb: dict[str, float] = {}
    for entry in index:
        path = out / f"{entry['name']}.xyz"
        if args.tblite:
            e = run_reference(args.tblite, path, entry["charge"], entry["uhf"], tblite_energy)
            if e is not None:
                tblite[entry["name"]] = e
            else:
                print(f"  tblite failed: {entry['name']}")
        if args.xtb:
            e = run_reference(args.xtb, path, entry["charge"], entry["uhf"], xtb_energy)
            if e is not None:
                xtb[entry["name"]] = e
            else:
                print(f"  xtb failed: {entry['name']}")
    print(f"tblite: {len(tblite)} energies, xtb: {len(xtb)} energies")
    if args.emit:
        n = emit_rust(out, index, tblite, xtb, pathlib.Path(args.emit))
        print(f"wrote {args.emit} with {n} references")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
