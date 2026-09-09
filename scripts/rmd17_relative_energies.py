#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Build conformer-energy `$reaction` records for force frames already in the
NN-xTB dataset, from the rMD17 reference energies.

Why this exists
---------------
`forces*.gfn2ds` carries 2150 structures that feed ONLY the
force loss: they have `forces_eh_bohr=` and take part in no `$reaction`, so
their reference ENERGIES were never used.  For frames of the same molecule the
energy DIFFERENCE is a pure conformational energy — exactly the observable the
model is weakest on (ACONF 8.6x worse than plain GFN2, SCONF 1.4x).  The data
is already there; it was simply not wired into the energy loss.

The dataset format has no per-structure energy field, and should not: an
absolute total energy is not comparable across methods.  A relative energy is,
and the format already expresses one — as a `$reaction`.  So this script emits
reactions over structures that ALREADY EXIST, adding no new geometry and no new
SCC work per structure.

Provenance and matching
-----------------------
The dataset's ethanol frames came from BOTNet-datasets, which drew them from
rMD17; the BOTNet frame index is not the rMD17 index, so frames are matched by
COORDINATES against `rmd17_<molecule>.npz`.  The match is reported with its
worst coordinate deviation — a match is only accepted below `--tol` (default
1e-6 A), which is far tighter than any two distinct MD frames.

Both datasets are PBE/def2-SVP, the same level as the `forces_eh_bohr=` values
already in the file, so the energies are consistent with the forces in use.
rMD17 energies are in kcal/mol, which is what `energy_kcal=` wants.

Usage
-----
    python scripts/rmd17_relative_energies.py \
        --dataset my_dataset \
        --rmd17 <dir with rmd17_ethanol.npz> \
        --molecule ethanol \
        -o rmd17_conformers.gfn2ds
"""

from __future__ import annotations

import argparse
import pathlib
import re
import sys

import numpy as np

ATOM_LINE = re.compile(r"^\s*([A-Z][a-z]?)\s+(-?[\d.]+)\s+(-?[\d.]+)\s+(-?[\d.]+)\s*$")
ANGSTROM_TO_BOHR = 1.8897261246257702


def parse_structures(paths, prefix):
    """Yield (name, coords_angstrom) for every `$structure` whose name starts
    with `prefix`.  Coordinates are converted to angstrom when the record says
    `unit= bohr`."""
    out = []
    for path in paths:
        name = unit = None
        coords = []
        in_structure = False
        for raw in path.read_text(encoding="utf-8").splitlines():
            if raw.startswith("$structure"):
                in_structure, name, unit, coords = True, None, None, []
                continue
            if raw.startswith("$end"):
                if in_structure and name and name.startswith(prefix):
                    xyz = np.array(coords, dtype=float)
                    if unit == "bohr":
                        xyz = xyz / ANGSTROM_TO_BOHR
                    out.append((name, xyz))
                in_structure = False
                continue
            if not in_structure:
                continue
            if raw.startswith("name="):
                name = raw[5:].strip()
            elif raw.startswith("unit="):
                unit = raw[5:].strip()
            else:
                m = ATOM_LINE.match(raw)
                if m:
                    coords.append([float(m.group(2)), float(m.group(3)), float(m.group(4))])
    return out


def match_frames(structures, coords, tol):
    """Coordinate-match each structure to an rMD17 frame index.

    Compared in chunks: the full (100000, N, 3) reference against one structure
    at a time is a few hundred MB of temporaries otherwise."""
    matched, unmatched = [], []
    flat = coords.reshape(len(coords), -1)
    for name, xyz in structures:
        if xyz.shape != coords.shape[1:]:
            unmatched.append((name, "atom count mismatch"))
            continue
        target = xyz.reshape(-1)
        best_k, best_d = -1, np.inf
        for start in range(0, len(flat), 20000):
            block = flat[start : start + 20000]
            dev = np.abs(block - target[None, :]).max(axis=1)
            k = int(dev.argmin())
            if dev[k] < best_d:
                best_d, best_k = float(dev[k]), start + k
        if best_d <= tol:
            matched.append((name, best_k, best_d))
        else:
            unmatched.append((name, f"nearest frame {best_k} deviates {best_d:.3e} A"))
    return matched, unmatched


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, help="directory of .gfn2ds files")
    ap.add_argument("--rmd17", required=True, help="directory holding rmd17_<molecule>.npz")
    ap.add_argument("--molecule", default="ethanol")
    ap.add_argument("--prefix", default=None, help="structure-name prefix (default force_<molecule>_rmd17)")
    ap.add_argument("--tol", type=float, default=1.0e-6, help="max coordinate deviation for a match, angstrom")
    ap.add_argument("--pairing", choices=("chain", "star"), default="chain",
                    help="chain: consecutive frames, each structure in <=2 reactions (default). "
                         "star: every frame against the lowest-energy one — wider energy span, "
                         "but one structure is shared by every reaction, which leaks across a "
                         "reaction-level train/holdout split")
    ap.add_argument("--weight", type=float, default=1.0)
    ap.add_argument("-o", "--out", required=True)
    args = ap.parse_args()

    prefix = args.prefix or f"force_{args.molecule}_rmd17"
    ds = pathlib.Path(args.dataset)
    sources = sorted(ds.glob("forces*.gfn2ds"))
    if not sources:
        print(f"error: no forces*.gfn2ds under {ds}", file=sys.stderr)
        return 1
    structures = parse_structures(sources, prefix)
    if not structures:
        print(f"error: no structure named {prefix}* in {[p.name for p in sources]}", file=sys.stderr)
        return 1
    print(f"{len(structures)} structures matching {prefix}*")

    npz = pathlib.Path(args.rmd17) / f"rmd17_{args.molecule}.npz"
    if not npz.exists():
        print(f"error: {npz} not found", file=sys.stderr)
        return 1
    ref = np.load(npz)
    coords, energies = ref["coords"], ref["energies"]
    print(f"rmd17 reference: {coords.shape[0]} frames of {coords.shape[1]} atoms")

    matched, unmatched = match_frames(structures, coords, args.tol)
    print(f"matched {len(matched)} / {len(structures)} within {args.tol:g} A")
    if matched:
        worst = max(d for _, _, d in matched)
        print(f"worst accepted deviation: {worst:.3e} A")
    for name, why in unmatched[:10]:
        print(f"  UNMATCHED {name}: {why}")
    if len(unmatched) > 10:
        print(f"  ... and {len(unmatched) - 10} more")
    if not matched:
        return 1

    e = {name: float(energies[k]) for name, k, _ in matched}
    names = [name for name, _, _ in matched]
    pairs = []
    if args.pairing == "chain":
        pairs = [(names[i], names[i + 1]) for i in range(len(names) - 1)]
    else:
        base = min(names, key=lambda n: e[n])
        pairs = [(base, n) for n in names if n != base]

    deltas = [e[b] - e[a] for a, b in pairs]
    arr = np.array(deltas)
    print(f"{len(pairs)} reactions; |dE| mean {np.abs(arr).mean():.3f}  max {np.abs(arr).max():.3f} kcal/mol")

    header = [
        f"# rmd17_conformers.gfn2ds -- relative CONFORMER energies over force frames",
        f"#   already present in forces*.gfn2ds.  Generated by",
        f"#   scripts/rmd17_relative_energies.py --molecule {args.molecule} --pairing {args.pairing}.",
        f"# No new structures: every species below is an existing $structure whose",
        f"#   reference energy was previously unused (those records feed only the",
        f"#   force loss).  Energies are rMD17 ({npz.name}) at PBE/def2-SVP, the same",
        f"#   level as the forces_eh_bohr= values already in those records, matched",
        f"#   frame-by-frame on COORDINATES to within {args.tol:g} A.",
        f"# Source: rMD17, Christensen & von Lilienfeld, Mach. Learn.: Sci. Technol. 1,",
        f"#   045018 (2020); figshare doi:10.6084/m9.figshare.12672038.",
    ]
    if args.pairing == "star":
        header.append("# PAIRING=star: every reaction shares the lowest-energy frame, which LEAKS")
        header.append("#   across a reaction-level train/holdout split.  Prefer --pairing chain.")
    provenance = (
        f"rMD17 {npz.name} 'energies' array (kcal/mol), figshare "
        f"doi:10.6084/m9.figshare.12672038; original: A. S. Christensen and "
        f"O. A. von Lilienfeld, Mach. Learn.: Sci. Technol. 1, 045018 (2020), "
        f"DOI 10.1088/2632-2153/abba6f. Both species are existing $structure "
        f"records from forces*.gfn2ds, matched frame-by-frame to that array on "
        f"COORDINATES to within {args.tol:g} A by "
        f"scripts/rmd17_relative_energies.py; no geometry is introduced here."
    )
    ref_method = (
        "relative conformational energy of two MD snapshots of the same "
        "molecule, PBE/def2-SVP (the rMD17 recomputation of MD17) -- the same "
        "level as the forces_eh_bohr= values already carried by these "
        "structures. NOTE these are 500 K MD frames, not optimized conformer "
        "minima, so the differences include strain as well as conformation."
    )
    lines = header + [""]
    for a, b in pairs:
        lines += [
            "$reaction",
            f"name= rel_{args.molecule}_{a.rsplit('_', 1)[-1]}_{b.rsplit('_', 1)[-1]}",
            f"provenance= {provenance}",
            f"ref_method= {ref_method}",
            f"species= {a}:-1, {b}:+1",
            f"energy_kcal= {e[b] - e[a]:.6f}",
            f"weight= {args.weight}",
            "$end",
            "",
        ]
    out = pathlib.Path(args.out)
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {out} ({len(pairs)} reactions)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
