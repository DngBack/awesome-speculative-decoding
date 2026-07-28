#!/usr/bin/env python3
"""Resolve the curated seed list against the harvested corpus and emit papers.yaml.

`data/seed.yaml` deliberately carries **titles only**. This script matches each
seed title to a harvested OpenAlex record to obtain authoritative identifiers
(arXiv id, DOI, venue, year, citations, authors). Seed titles that cannot be
matched locally are looked up directly against the OpenAlex title index; ones
that still fail are written to `data/seed_unresolved.yaml` for manual attention
rather than being silently dropped or filled in with guessed identifiers.

Output: data/papers.yaml -- the single source of truth for README + LaTeX.

Usage:  python scripts/merge_seed.py [--no-network]
"""

from __future__ import annotations

import argparse
import difflib
import json
from datetime import date

import yaml

from common import DATA, http_get, norm_title, read_jsonl

FUZZY_THRESHOLD = 0.86
READING_TIERS = {"core", "recommended"}


def load_seed() -> list[dict]:
    with (DATA / "seed.yaml").open(encoding="utf-8") as fh:
        seeds = yaml.safe_load(fh) or []
    for seed in seeds:
        tier = seed.get("reading")
        if tier is not None and tier not in READING_TIERS:
            raise ValueError(
                f"{seed.get('title', '<untitled>')}: reading must be one of "
                f"{sorted(READING_TIERS)}, got {tier!r}"
            )
        if tier == "core" and not seed.get("first_public"):
            raise ValueError(
                f"{seed.get('title', '<untitled>')}: core reading requires first_public"
            )
        if seed.get("first_public"):
            try:
                date.fromisoformat(str(seed["first_public"]))
            except ValueError as exc:
                raise ValueError(
                    f"{seed.get('title', '<untitled>')}: first_public must be YYYY-MM-DD"
                ) from exc
        if seed.get("reading_for") is not None and not isinstance(seed["reading_for"], list):
            raise ValueError(
                f"{seed.get('title', '<untitled>')}: reading_for must be a list"
            )
    return seeds


def load_arxiv_fallback() -> dict[str, dict]:
    """Records recovered from arXiv by scripts/resolve_arxiv.py, keyed by title.

    These are seeds OpenAlex could not supply -- usually because they predate the
    sweep window. Shaped to match a harvested record so they drop straight into
    the same code path.
    """
    path = DATA / "resolved_arxiv.yaml"
    if not path.exists():
        return {}
    with path.open(encoding="utf-8") as fh:
        rows = yaml.safe_load(fh) or []
    out: dict[str, dict] = {}
    for r in rows:
        out[norm_title(r["title"])] = {
            "source": "arxiv",
            "openalex_id": None,
            "title": r["title"],
            "norm_title": norm_title(r["title"]),
            "year": r.get("year"),
            "date": None,
            "citations": 0,          # arXiv exposes no citation count
            "venue": None,
            "doi": None,
            "arxiv": r.get("arxiv"),
            "url": r.get("url"),
            "authors": r.get("authors") or [],
            "abstract": r.get("abstract") or "",
            "topics": [],
        }
    return out


def index(records: list[dict]) -> dict[str, dict]:
    idx: dict[str, dict] = {}
    for r in records:
        key = r.get("norm_title") or norm_title(r.get("title", ""))
        if key and key not in idx:
            idx[key] = r
    return idx


def fuzzy_lookup(target: str, idx: dict[str, dict]) -> tuple[dict | None, float]:
    """Best fuzzy match, with a containment shortcut for subtitle drift."""
    if target in idx:
        return idx[target], 1.0
    # Titles often differ only by a trailing subtitle; accept containment either way.
    for key, rec in idx.items():
        if len(key) > 25 and (key.startswith(target[:60]) or target.startswith(key[:60])):
            return rec, 0.95
    best = difflib.get_close_matches(target, idx.keys(), n=1, cutoff=FUZZY_THRESHOLD)
    if best:
        ratio = difflib.SequenceMatcher(None, target, best[0]).ratio()
        return idx[best[0]], ratio
    return None, 0.0


def openalex_title_search(title: str) -> dict | None:
    """Targeted lookup for a seed paper missing from the sweep.

    Reached for two reasons: the paper predates the sweep window (the 2018
    precursors), or the sweep phrase never matched it. Backoff is deliberately
    patient -- there are only a handful of these, and a landmark paper silently
    absent from the survey is far worse than a slow build.
    """
    from harvest_openalex import FIELDS, deinvert, best_url, find_arxiv, venue_of
    try:
        body = http_get(
            "https://api.openalex.org/works",
            {"filter": f'title.search:"{title}"', "per-page": 5,
             "select": FIELDS, "mailto": "phhuyam@gmail.com"},
            retries=6, backoff=25,
        )
    except RuntimeError:
        return None
    results = json.loads(body).get("results", [])
    tgt = norm_title(title)
    for w in results:
        cand = w.get("title") or w.get("display_name") or ""
        if difflib.SequenceMatcher(None, tgt, norm_title(cand)).ratio() < 0.8:
            continue
        return {
            "source": "openalex-direct",
            "openalex_id": (w.get("id") or "").rsplit("/", 1)[-1],
            "title": cand.replace("&amp;", "&"),
            "norm_title": norm_title(cand),
            "year": w.get("publication_year"),
            "date": w.get("publication_date"),
            "citations": w.get("cited_by_count", 0),
            "venue": venue_of(w),
            "doi": (w.get("doi") or "").replace("https://doi.org/", "") or None,
            "arxiv": find_arxiv(w),
            "url": best_url(w),
            "authors": [a["author"]["display_name"]
                        for a in (w.get("authorships") or [])[:25] if a.get("author")],
            "abstract": deinvert(w.get("abstract_inverted_index"))[:4000],
            "topics": [t.get("display_name") for t in (w.get("topics") or [])[:3]],
        }
    return None


def load_pending() -> dict[str, dict]:
    """Hand-entered stand-ins for seeds no resolver could reach.

    These carry title/authors/year only -- never an arXiv id or DOI, which must
    come from a catalogue. They are marked ``verified: False`` so build_bib.py
    can flag them visibly in the rendered bibliography, and they are still
    reported in seed_unresolved.yaml so the debt stays visible.
    """
    path = DATA / "seed_pending.yaml"
    if not path.exists():
        return {}
    with path.open(encoding="utf-8") as fh:
        rows = yaml.safe_load(fh) or []
    out: dict[str, dict] = {}
    for r in rows:
        out[norm_title(r["title"])] = {
            "source": "pending",
            "openalex_id": None,
            "title": r["title"],
            "norm_title": norm_title(r["title"]),
            "year": r.get("year"),
            "date": None,
            "citations": 0,
            "venue": r.get("venue"),
            "doi": None,
            "arxiv": None,
            "url": None,
            "authors": r.get("authors") or [],
            "abstract": "",
            "topics": [],
            "verified": False,
        }
    return out


def to_entry(rec: dict, seed: dict | None) -> dict:
    """Project a harvested record into the papers.yaml schema."""
    entry = {
        "title": rec["title"],
        "year": rec.get("year"),
        "date": rec.get("date"),
        "authors": rec.get("authors") or [],
        "venue": rec.get("venue") or None,
        "arxiv": rec.get("arxiv"),
        "doi": rec.get("doi"),
        "url": rec.get("url"),
        "openalex_id": rec.get("openalex_id"),
        "citations": rec.get("citations") or 0,
        "primary": rec.get("primary"),
        "secondary": rec.get("secondary") or [],
        "flags": rec.get("flags") or [],
        "confidence": rec.get("confidence", 0),
        "curated": False,
        "landmark": False,
        "note": None,
        # False only for hand-entered stand-ins from data/seed_pending.yaml.
        "verified": rec.get("verified", True),
    }
    if seed:
        entry["curated"] = True
        entry["landmark"] = bool(seed.get("landmark"))
        entry["note"] = seed.get("note")
        # Editorial reading-guide metadata. Unlike ``landmark`` (historical
        # impact), ``reading`` answers the practical question "what should I
        # read, and in which branch?". Keep absent fields out of the generated
        # corpus so hundreds of automated records do not gain empty boilerplate.
        if seed.get("reading"):
            entry["reading"] = seed["reading"]
            entry["reading_for"] = seed.get("reading_for") or [seed["primary"]]
            entry["reading_note"] = seed.get("reading_note") or seed.get("note")
            entry["first_public"] = seed.get("first_public")
            if seed.get("timeline_label"):
                entry["timeline_label"] = seed["timeline_label"]
        if seed.get("primary"):          # hand assignment overrides the classifier
            entry["primary"] = seed["primary"]
            entry["secondary"] = [c for c in entry["secondary"] if c != seed["primary"]]
    return entry


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-network", action="store_true",
                    help="skip targeted OpenAlex lookups for unmatched seeds")
    args = ap.parse_args()

    relevant = read_jsonl(DATA / "relevant.jsonl")
    review = read_jsonl(DATA / "needs_review.jsonl")
    dropped = read_jsonl(DATA / "dropped.jsonl")
    # Curated seeds may name a paper the automated gate rejected (a model report
    # whose abstract never says "speculative decoding", say). A human naming a
    # paper explicitly outranks the keyword filter, so index the drops too --
    # they are reachable only by exact seed match, never by the bulk path below.
    idx = index(relevant + review + dropped)
    print(f"corpus index: {len(idx)} titles "
          f"({len(relevant)} relevant, {len(review)} review, {len(dropped)} dropped)")

    seeds = load_seed()
    entries: dict[str, dict] = {}
    unresolved: list[dict] = []
    matched_keys: set[str] = set()

    arxiv_fallback = load_arxiv_fallback()
    if arxiv_fallback:
        print(f"arXiv fallback available for {len(arxiv_fallback)} title(s)")
    pending = load_pending()
    if pending:
        print(f"{len(pending)} unverified pending entry/entries (no catalogue id)")

    for seed in seeds:
        tgt = norm_title(seed["title"])
        rec, score = fuzzy_lookup(tgt, idx)
        origin = "sweep"
        # Prefer the local arXiv fallback over another slow OpenAlex round-trip.
        if rec is None:
            rec, score = fuzzy_lookup(tgt, arxiv_fallback)
            origin = "arxiv"
        if rec is None and not args.no_network:
            rec, origin = openalex_title_search(seed["title"]), "direct"
            score = 1.0 if rec else 0.0
        if rec is None:
            rec, origin = pending.get(tgt), "pending"
            score = 1.0 if rec else 0.0
        if rec is None:
            unresolved.append({"title": seed["title"], "primary": seed.get("primary")})
            print(f"  UNRESOLVED  {seed['title'][:70]}", flush=True)
            continue
        if origin == "pending":
            # Still record it as unresolved: the citation works, but the entry
            # carries no catalogue identifier and must be chased down later.
            unresolved.append({"title": seed["title"], "primary": seed.get("primary")})
        matched_keys.add(rec.get("norm_title") or norm_title(rec["title"]))
        entry = to_entry(rec, seed)
        entries[norm_title(entry["title"])] = entry
        flag = "" if score >= 0.99 else f"  (fuzzy {score:.2f} via {origin})"
        print(f"  ok  {entry['title'][:62]:64s} arXiv:{entry['arxiv'] or '-':<11}{flag}", flush=True)

    # everything else that passed the relevance + confidence gate
    for rec in relevant:
        key = rec.get("norm_title") or norm_title(rec["title"])
        if key in entries or key in matched_keys:
            continue
        entries[key] = to_entry(rec, None)

    papers = sorted(entries.values(),
                    key=lambda e: (not e["landmark"], not e["curated"],
                                   -(e["citations"] or 0), e["title"]))

    out = DATA / "papers.yaml"
    with out.open("w", encoding="utf-8") as fh:
        fh.write("# GENERATED by scripts/merge_seed.py -- safe to hand-edit.\n")
        fh.write("# Re-running the pipeline preserves hand edits only if you also\n")
        fh.write("# update data/seed.yaml; see README 'Contributing'.\n")
        yaml.safe_dump(papers, fh, allow_unicode=True, sort_keys=False, width=100)

    unresolved_path = DATA / "seed_unresolved.yaml"
    if unresolved:
        with unresolved_path.open("w", encoding="utf-8") as fh:
            yaml.safe_dump(unresolved, fh, allow_unicode=True, sort_keys=False)
    elif unresolved_path.exists():
        # Do not leave a stale resolver queue after every seed has been found.
        unresolved_path.unlink()

    print(f"\nwrote {len(papers)} papers -> {out.relative_to(out.parent.parent)}")
    print(f"  curated={sum(1 for p in papers if p['curated'])}"
          f"  landmark={sum(1 for p in papers if p['landmark'])}"
          f"  unresolved={len(unresolved)}")


if __name__ == "__main__":
    main()
