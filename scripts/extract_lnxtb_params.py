#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Build the Ln-xTB lanthanide parameter file from your own copy of the article.

The Ln-xTB parameters (Z=57-71) are NOT bundled with gfn2-rs. They come from the
Supporting Information of a subscription journal article whose publisher's terms
of use forbid incorporating downloaded material into a repository, and gfn2-rs is
published to GitHub, crates.io and PyPI. Attribution does not cure a contract
term, so the numbers are simply not redistributed. See `docs/lnxtb_licensing.md`
for the full assessment -- including the finding, read directly from Wiley's
Copyright Transfer Agreement, that copyright in Supporting Information is
*excluded* from the assignment to the publisher and stays with the author.

If you have the article, this script turns its Supporting Information into a file
you can pass to ``--ln-xtb-param`` (or point ``GFN2_LNXTB_PARAM`` at). It ships no
parameter values itself -- only the extraction procedure.

    Yang-Yang Zhang, "New Optimized Parameters of Extended Tight-binding Method
    Ln-xTB (Ln = La-Lu) to Explore Lanthanide Molecular Chemistry",
    J. Comput. Chem. 47(4), e70321 (2026).  DOI 10.1002/jcc.70321

Why this is reliable: SI Part H, Table S62 already prints the parameters in
exactly the xtb ``$Z=`` parameter-file syntax this script emits, as real text
rather than an image. The extraction is therefore a transcription, not an
interpretation.

Usage
-----
    python extract_lnxtb_params.py --si jcc70321-sup-0002-datas2.pdf -o param_lnxtb.txt

``--si`` accepts the SI **PDF** (needs the third-party ``pypdf`` package) or a
plain-text dump you produced with any tool, which keeps a dependency-free path
open::

    pdftotext -layout jcc70321-sup-0002-datas2.pdf si.txt
    python extract_lnxtb_params.py --si si.txt -o param_lnxtb.txt

Verifying
---------
``--verify-against FILE`` compares the extracted blocks with an existing
parameter file and reports every differing value. Use it to check this script
against a transcription you already trust.

This script writes nothing anywhere except the file named by ``-o``.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

# Z=57..71, La..Lu.
LANTHANIDES = {
    57: "La", 58: "Ce", 59: "Pr", 60: "Nd", 61: "Pm", 62: "Sm", 63: "Eu",
    64: "Gd", 65: "Tb", 66: "Dy", 67: "Ho", 68: "Er", 69: "Tm", 70: "Yb",
    71: "Lu",
}

# Keys Table S62 prints for every lanthanide block, in the order the emitted
# file uses. `lev`/`exp` carry one value per shell (5d, 6s, 6p); the rest are
# scalars.
VECTOR_KEYS = ("lev", "exp")
SCALAR_KEYS = (
    "GAM", "GAM3", "KCNS", "KCNP", "KCND", "DPOL", "QPOL", "REPA", "REPB",
    "POLYS", "POLYP", "POLYD", "LPARP", "LPARD",
)
N_SHELLS = 3

# The SI is typeset, so minus signs are en/em dashes and the Unicode MINUS SIGN
# rather than ASCII hyphen -- including inside exponents, where `-2e-05` prints
# as `–2e–05`. Normalizing these is the single most important step;
# without it every negative parameter silently fails to parse.
DASHES = "‐‑‒–—―−⁃﹣－"
DASH_RE = re.compile(f"[{DASHES}]")

Z_OPEN_RE = re.compile(r"^\$Z\s*=\s*(\d+)\s*$")
END_RE = re.compile(r"^\$end\s*$")
KEY_RE = re.compile(r"^([A-Za-z][A-Za-z0-9]*)\s*=\s*(.*)$")


class ExtractionError(RuntimeError):
    """Raised for any input this script will not silently guess about."""


def normalize(text: str) -> str:
    """ASCII-ify typographic dashes and collapse non-breaking spaces."""
    return DASH_RE.sub("-", text.replace(" ", " ").replace(" ", " "))


def read_source(path: Path) -> str:
    """The SI as text, from a PDF (via pypdf) or from a text dump."""
    if path.suffix.lower() != ".pdf":
        return path.read_text(encoding="utf-8", errors="replace")
    try:
        from pypdf import PdfReader  # type: ignore
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise ExtractionError(
            f"reading {path.name} needs the 'pypdf' package (pip install pypdf).\n"
            "Alternatively extract the text yourself and pass that file instead:\n"
            "    pdftotext -layout <si.pdf> si.txt\n"
            "    python extract_lnxtb_params.py --si si.txt -o param_lnxtb.txt"
        ) from exc
    reader = PdfReader(str(path))
    return "\n".join((page.extract_text() or "") for page in reader.pages)


def scan_blocks(text: str) -> list[tuple[int, dict[str, list[str]]]]:
    """Every ``$Z= .. $end`` lanthanide block, in document order.

    Duplicates are KEPT rather than merged. The SI genuinely contains two Ce
    blocks -- Table S62 tabulates Ln-xTB for all fifteen lanthanides, and a
    later table gives a separate Ce(VI) re-optimization for the ``Ln-xTB*``
    method ("Ln-xTB* method is more accurate than the Ln-xTB method for
    Ce(VI)-containing molecules", SI page S107). Collapsing them silently would
    pick one oxidation state's parameters at random.

    Blocks for other elements are ignored rather than rejected: the SI carries
    other tables, and a text dump may interleave page furniture.
    """
    found: list[tuple[int, dict[str, list[str]]]] = []
    current_z: int | None = None
    current: dict[str, list[str]] = {}
    for raw in normalize(text).splitlines():
        line = raw.strip()
        if not line:
            continue
        opened = Z_OPEN_RE.match(line)
        if opened:
            current_z = int(opened.group(1))
            current = {}
            continue
        if current_z is None:
            continue
        if END_RE.match(line):
            if current_z in LANTHANIDES:
                found.append((current_z, current))
            current_z, current = None, {}
            continue
        keyed = KEY_RE.match(line)
        if keyed:
            current[keyed.group(1)] = keyed.group(2).split()
    return found


def select_blocks(
    found: list[tuple[int, dict[str, list[str]]]], ce6: bool
) -> tuple[dict[int, dict[str, list[str]]], list[int]]:
    """Table S62's fifteen blocks, plus the Z values that had a later variant.

    First occurrence wins, because Table S62 comes first and is the only table
    covering all fifteen elements. With ``ce6`` the LAST block for each repeated
    Z wins instead, which selects the Ln-xTB* Ce(VI) re-optimization.
    """
    blocks: dict[int, dict[str, list[str]]] = {}
    duplicates: list[int] = []
    for z, block in found:
        if z in blocks:
            duplicates.append(z)
            if ce6:
                blocks[z] = block
            continue
        blocks[z] = block
    return blocks, sorted(set(duplicates))


def parse_blocks(text: str) -> dict[int, dict[str, list[str]]]:
    """First-occurrence view of [`scan_blocks`], for comparing two files."""
    return select_blocks(scan_blocks(text), ce6=False)[0]


def validate(blocks: dict[int, dict[str, list[str]]]) -> None:
    """Fail loudly on anything incomplete; a half-extracted file is worse than none."""
    missing_elements = sorted(set(LANTHANIDES) - set(blocks))
    if missing_elements:
        names = ", ".join(f"{z} ({LANTHANIDES[z]})" for z in missing_elements)
        raise ExtractionError(
            f"only {len(blocks)} of 15 lanthanide blocks were found; missing: {names}.\n"
            "Table S62 is in Part H of the Supporting Information (around pages "
            "S94-S107). If you passed a text dump, check it covers those pages."
        )
    for z in sorted(blocks):
        block = blocks[z]
        where = f"Z={z} ({LANTHANIDES[z]})"
        ao = block.get("ao")
        if ao != ["5d6s6p"]:
            raise ExtractionError(f"{where}: expected 'ao= 5d6s6p', got {ao!r}")
        for key in VECTOR_KEYS:
            values = block.get(key)
            if values is None:
                raise ExtractionError(f"{where}: missing '{key}='")
            if len(values) != N_SHELLS:
                raise ExtractionError(
                    f"{where}: '{key}=' has {len(values)} values, expected {N_SHELLS} "
                    f"(5d 6s 6p): {values!r}"
                )
        for key in SCALAR_KEYS:
            values = block.get(key)
            if values is None:
                raise ExtractionError(f"{where}: missing '{key}='")
            if len(values) != 1:
                raise ExtractionError(
                    f"{where}: '{key}=' has {len(values)} values, expected 1: {values!r}"
                )
        for key, values in block.items():
            if key == "ao":
                continue
            for value in values:
                try:
                    float(value)
                except ValueError as exc:
                    raise ExtractionError(
                        f"{where}: '{key}=' value {value!r} is not a number. If it "
                        "looks like a number, a dash character was not normalized -- "
                        "please report the exact bytes."
                    ) from exc


def render(blocks: dict[int, dict[str, list[str]]], source: str) -> str:
    """The parameter file, in the same canonical form gfn2-rs' parser reads."""
    out = [
        "# Ln-xTB re-optimized lanthanide parameters (La-Lu, Z=57-71) for the",
        "# GFN2-xTB Hamiltonian, extracted from the Supporting Information of:",
        "#",
        "#   Yang-Yang Zhang, \"New Optimized Parameters of Extended Tight-binding",
        "#   Method Ln-xTB (Ln = La-Lu) to Explore Lanthanide Molecular Chemistry\",",
        "#   Journal of Computational Chemistry 47(4), e70321 (2026).",
        "#   DOI 10.1002/jcc.70321   <https://doi.org/10.1002/jcc.70321>",
        "#",
        "# PLEASE CITE THAT PAPER if you use these parameters.",
        "#",
        f"# Generated by scripts/extract_lnxtb_params.py from: {source}",
        "#",
        "# This file was produced from YOUR copy of the article's Supporting",
        "# Information and is not redistributed by gfn2-rs. Do not commit it to a",
        "# public repository -- see docs/lnxtb_licensing.md.",
        "#",
        "# 4f electrons are f-in-core. The reference protocol sets the unpaired-",
        "# electron count to the Ln(III) 4f unpaired count, parity-floored:",
        "#   La/Ce/Yb/Lu 0, Pr/Nd/Er/Tm 2, Pm/Sm/Dy/Ho 4, Eu/Gd/Tb 6.",
        "",
    ]
    for z in sorted(blocks):
        block = blocks[z]
        out.append(f"$Z= {z}")
        out.append("ao=5d6s6p")
        for key in VECTOR_KEYS:
            out.append(f"{key}= " + " ".join(block[key]))
        for key in SCALAR_KEYS:
            out.append(f"{key}= {block[key][0]}")
        out.append("$end")
    return "\n".join(out) + "\n"


def verify_against(blocks: dict[int, dict[str, list[str]]], reference: Path) -> int:
    """Compare extracted values with an existing parameter file. Returns a count."""
    other = parse_blocks(reference.read_text(encoding="utf-8", errors="replace"))
    differences = 0
    for z in sorted(set(blocks) | set(other)):
        mine, theirs = blocks.get(z), other.get(z)
        if mine is None or theirs is None:
            print(f"  Z={z}: present in only one file")
            differences += 1
            continue
        for key in sorted(set(mine) | set(theirs)):
            a, b = mine.get(key), theirs.get(key)
            if a == b:
                continue
            if a is not None and b is not None and len(a) == len(b):
                # Compare numerically so formatting alone is not a difference.
                try:
                    if all(float(x) == float(y) for x, y in zip(a, b) if key != "ao"):
                        continue
                except ValueError:
                    pass
            print(f"  Z={z} {key}: extracted {a!r} vs reference {b!r}")
            differences += 1
    return differences


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--si",
        required=True,
        type=Path,
        help="the article's Supporting Information: the PDF (needs pypdf), or a text dump",
    )
    parser.add_argument(
        "-o", "--out", type=Path, help="write the parameter file here (default: stdout)"
    )
    parser.add_argument(
        "--verify-against",
        type=Path,
        help="compare the extracted values with an existing parameter file and report differences",
    )
    parser.add_argument(
        "--ce6",
        action="store_true",
        help=(
            "use the Ln-xTB* Ce(VI) re-optimization for cerium instead of the "
            "Table S62 Ce block. The SI states Ln-xTB* is more accurate for "
            "Ce(VI)-containing molecules; every other element is unaffected"
        ),
    )
    args = parser.parse_args(argv[1:])

    if not args.si.is_file():
        print(f"error: no such file: {args.si}", file=sys.stderr)
        return 2
    try:
        found = scan_blocks(read_source(args.si))
        blocks, duplicates = select_blocks(found, ce6=args.ce6)
        validate(blocks)
    except ExtractionError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    n_values = sum(
        len(v) for block in blocks.values() for k, v in block.items() if k != "ao"
    )
    print(
        f"extracted {len(blocks)} lanthanide blocks, {n_values} values, from {args.si.name}",
        file=sys.stderr,
    )
    if duplicates:
        names = ", ".join(f"Z={z} ({LANTHANIDES[z]})" for z in duplicates)
        chosen = "the LATER (Ln-xTB*) block" if args.ce6 else "the Table S62 block"
        print(
            f"note: the Supporting Information tabulates more than one block for "
            f"{names}; used {chosen}. The SI's second cerium block is the Ln-xTB* "
            f"Ce(VI) re-optimization -- pass --ce6 to select it instead.",
            file=sys.stderr,
        )

    if args.verify_against:
        if not args.verify_against.is_file():
            print(f"error: no such file: {args.verify_against}", file=sys.stderr)
            return 2
        print(f"comparing with {args.verify_against}:", file=sys.stderr)
        differences = verify_against(blocks, args.verify_against)
        if differences:
            print(f"{differences} difference(s)", file=sys.stderr)
            return 1
        print("  identical", file=sys.stderr)

    text = render(blocks, args.si.name)
    if args.out:
        args.out.write_text(text, encoding="utf-8")
        print(f"wrote {args.out}", file=sys.stderr)
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
