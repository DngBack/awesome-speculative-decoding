#!/usr/bin/env python3
"""Emit paper/refs.bib from data/papers.yaml.

Only papers that are curated, landmark, or above a citation floor are exported --
the survey cites a readable subset, not all ~2k harvested records.

Citation keys are deterministic (firstauthor+year+firstword) so that re-running
the pipeline does not churn the .tex sources.

Usage:  python scripts/build_bib.py [--min-citations 15]
"""

from __future__ import annotations

import argparse
import re
import unicodedata
from collections import defaultdict

import yaml

from common import DATA, PAPER

STOP = {"a", "an", "the", "on", "of", "for", "and", "in", "to", "with", "via", "is", "are"}


def ascii_fold(s: str) -> str:
    return unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()


def cite_key(p: dict, taken: set[str]) -> str:
    authors = p.get("authors") or []
    last = ascii_fold(authors[0].split()[-1]).lower() if authors else "anon"
    last = re.sub(r"[^a-z]", "", last) or "anon"
    year = str(p.get("year") or "n.d.")
    words = [w for w in re.findall(r"[A-Za-z]+", ascii_fold(p["title"]).lower())
             if w not in STOP]
    word = words[0] if words else "paper"
    base = f"{last}{year}{word}"
    key, i = base, 1
    while key in taken:
        i += 1
        key = f"{base}{chr(ord('a') + i - 2)}"
    taken.add(key)
    return key


def esc(s: str) -> str:
    """Escape the LaTeX specials that actually occur in paper titles."""
    if not s:
        return ""
    s = s.replace("&amp;", "&").replace("\\", " ")
    for ch in "&%$#_{}":
        s = s.replace(ch, "\\" + ch)
    s = s.replace("~", "\\textasciitilde{}").replace("^", "\\textasciicircum{}")
    return re.sub(r"\s+", " ", s).strip()


def brace_caps(title: str) -> str:
    """Protect acronyms/model names from BibTeX lowercasing."""
    def repl(m: re.Match) -> str:
        w = m.group(0)
        return "{" + w + "}" if (len(w) > 1 and w[1:] != w[1:].lower()) else w
    return re.sub(r"\S+", repl, title)


# The harvester caps stored authors at this many; a list at the cap was almost
# certainly truncated, so it must render as "et al." rather than implying the
# last name stored is the last author.
AUTHOR_CAP = 25
AUTHOR_SHOW = 8


def entry(p: dict, key: str) -> str:
    authors = p.get("authors") or []
    if len(authors) >= AUTHOR_CAP:
        auth = " and ".join(authors[:AUTHOR_SHOW] + ["others"])
    elif authors:
        auth = " and ".join(authors)
    else:
        auth = "Anonymous"
    title = brace_caps(esc(p["title"]))
    venue = (p.get("venue") or "").strip()
    is_preprint = (not venue) or "arxiv" in venue.lower() or "preprint" in venue.lower()

    # Entries from data/seed_pending.yaml have no catalogue identifier. Emit them
    # with an explicit note so an unverified reference is visible in the rendered
    # PDF rather than passing as an ordinary citation.
    if not p.get("verified", True):
        fields = [("title", f"{{{title}}}"), ("author", f"{{{auth}}}"),
                  ("year", f"{{{p.get('year') or ''}}}")]
        if venue:
            fields.append(("howpublished", f"{{{esc(venue)}}}"))
        fields.append(("note", "{Identifier pending catalogue resolution}"))
        body = ",\n  ".join(f"{k} = {v}" for k, v in fields)
        return f"@misc{{{key},\n  {body}\n}}\n"

    fields: list[tuple[str, str]] = [("title", f"{{{title}}}"), ("author", f"{{{auth}}}")]
    if is_preprint and p.get("arxiv"):
        kind = "misc"
        fields.append(("year", f"{{{p.get('year') or ''}}}"))
        fields.append(("eprint", f"{{{p['arxiv']}}}"))
        fields.append(("archivePrefix", "{arXiv}"))
        fields.append(("primaryClass", "{cs.CL}"))
        # plainnat ignores eprint/archivePrefix on @misc, so without this the
        # arXiv id never reaches the rendered bibliography.
        fields.append(("note", f"{{arXiv:{p['arxiv']}}}"))
    else:
        kind = "inproceedings" if p.get("venue") else "article"
        fields.append(("booktitle" if kind == "inproceedings" else "journal",
                       f"{{{esc(venue) or 'Preprint'}}}"))
        fields.append(("year", f"{{{p.get('year') or ''}}}"))
        if p.get("doi"):
            fields.append(("doi", f"{{{p['doi']}}}"))
        if p.get("arxiv"):
            fields.append(("eprint", f"{{{p['arxiv']}}}"))
            fields.append(("note", f"{{arXiv:{p['arxiv']}}}"))
    body = ",\n  ".join(f"{k} = {v}" for k, v in fields)
    return f"@{kind}{{{key},\n  {body}\n}}\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-citations", type=int, default=15)
    ap.add_argument("--max-per-category", type=int, default=14)
    args = ap.parse_args()

    with (DATA / "papers.yaml").open(encoding="utf-8") as fh:
        papers = yaml.safe_load(fh) or []

    # keep curated + landmark unconditionally; otherwise the best of each category
    by_cat: dict[str, list[dict]] = defaultdict(list)
    selected: list[dict] = []
    for p in papers:
        if p.get("curated") or p.get("landmark"):
            selected.append(p)
        elif (p.get("citations") or 0) >= args.min_citations and p.get("primary"):
            by_cat[p["primary"]].append(p)
    for cat, lst in by_cat.items():
        lst.sort(key=lambda p: -(p.get("citations") or 0))
        selected.extend(lst[: args.max_per_category])

    seen, taken, out = set(), set(), []
    keymap: dict[str, str] = {}
    for p in sorted(selected, key=lambda p: (p.get("year") or 0, p["title"])):
        t = p["title"].lower().strip()
        if t in seen:
            continue
        seen.add(t)
        k = cite_key(p, taken)
        keymap[p["title"]] = k
        out.append(entry(p, k))

    PAPER.mkdir(parents=True, exist_ok=True)
    bib = PAPER / "refs.bib"
    header = ("% GENERATED by scripts/build_bib.py from data/papers.yaml -- do not edit.\n"
              f"% {len(out)} entries.\n\n")
    bib.write_text(header + "\n".join(out), encoding="utf-8")

    with (DATA / "citekeys.yaml").open("w", encoding="utf-8") as fh:
        yaml.safe_dump(keymap, fh, allow_unicode=True, sort_keys=True)

    print(f"wrote {len(out)} bib entries -> paper/refs.bib")
    print("citation keys -> data/citekeys.yaml")


if __name__ == "__main__":
    main()
