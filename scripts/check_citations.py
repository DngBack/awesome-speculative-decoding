#!/usr/bin/env python3
"""Cross-check \\cite keys in paper/sections/*.tex against paper/refs.bib.

refs.bib is generated from data/papers.yaml, so citation keys change whenever the
corpus changes. This guards the .tex sources against silently rotting into a wall
of [?] marks, and -- more usefully -- suggests the correct key for any miss by
fuzzy-matching against paper titles.

Exit status is non-zero when a cited key is missing, so it can gate `make paper`.

Usage:  python scripts/check_citations.py [--suggest]
"""

from __future__ import annotations

import argparse
import difflib
import re
import sys
from collections import defaultdict

import yaml

from common import DATA, PAPER, ROOT

CITE_RE = re.compile(r"\\cite[tp]?\*?(?:\[[^\]]*\])*\{([^}]*)\}")
BIB_RE = re.compile(r"@\w+\{([^,]+),")
TITLE_RE = re.compile(r"title\s*=\s*\{+(.+?)\}+\s*,\s*$", re.MULTILINE)


def bib_keys_and_titles() -> tuple[set[str], dict[str, str]]:
    bib = (PAPER / "refs.bib").read_text(encoding="utf-8")
    keys = set(BIB_RE.findall(bib))
    titles: dict[str, str] = {}
    for block in bib.split("@")[1:]:
        km = BIB_RE.search("@" + block)
        tm = TITLE_RE.search(block)
        if km and tm:
            titles[km.group(1)] = re.sub(r"[{}]", "", tm.group(1))
    return keys, titles


def cited() -> dict[str, list[str]]:
    """key -> [files citing it]"""
    out: dict[str, list[str]] = defaultdict(list)
    for tex in sorted((PAPER / "sections").glob("*.tex")) + [PAPER / "main.tex"]:
        if not tex.exists():
            continue
        for m in CITE_RE.finditer(tex.read_text(encoding="utf-8")):
            for key in m.group(1).split(","):
                key = key.strip()
                if key:
                    out[key].append(tex.name)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--suggest", action="store_true",
                    help="propose the closest bib key for each missing citation")
    args = ap.parse_args()

    if not (PAPER / "refs.bib").exists():
        sys.exit("paper/refs.bib missing -- run `make bib` first")

    keys, titles = bib_keys_and_titles()
    used = cited()
    missing = {k: v for k, v in used.items() if k not in keys}
    unused = keys - set(used)

    print(f"bib entries : {len(keys)}")
    print(f"cited keys  : {len(used)}")
    print(f"missing     : {len(missing)}")
    print(f"uncited     : {len(unused)}")

    if missing:
        # title -> key map lets us suggest by paper title as well as by key shape
        print("\nMISSING citation keys:")
        for k in sorted(missing):
            where = ", ".join(sorted(set(missing[k])))
            print(f"  {k:38s} <- {where}")
            if args.suggest:
                near = difflib.get_close_matches(k, keys, n=3, cutoff=0.55)
                if near:
                    for n in near:
                        print(f"      ? {n:36s} {titles.get(n, '')[:58]}")
                else:
                    print("      ? no close key; check data/citekeys.yaml")

    if unused and args.suggest:
        print(f"\n{len(unused)} bib entries are never cited (harmless; "
              f"plainnat omits them from the printed bibliography).")

    sys.exit(1 if missing else 0)


if __name__ == "__main__":
    main()
