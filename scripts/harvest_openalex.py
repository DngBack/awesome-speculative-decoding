#!/usr/bin/env python3
"""Harvest speculative-decoding candidates from OpenAlex.

Runs a set of quoted phrase queries over title+abstract, paginates with a
cursor, and writes deduplicated records to data/candidates_openalex.jsonl.

Usage:  python scripts/harvest_openalex.py [--since 2022-01-01]
"""

from __future__ import annotations

import argparse
import json
import time

from common import DATA, arxiv_id_of, http_get, norm_title, read_jsonl, write_jsonl

API = "https://api.openalex.org/works"

# Quoted phrases -> OpenAlex does true phrase matching only inside quotes.
QUERIES = [
    # core terminology
    '"speculative decoding"',
    '"speculative sampling"',
    '"speculative execution" "language model"',
    '"speculative inference" "language model"',
    '"self-speculative decoding"',
    '"draft model" "large language model"',
    '"draft and verify"',
    '"draft-then-verify"',
    '"drafter" "verifier" "language model"',
    # named families / mechanisms
    '"Medusa" "decoding heads"',
    '"EAGLE" "speculative"',
    '"lookahead decoding"',
    '"blockwise parallel decoding"',
    '"parallel decoding" "large language model"',
    '"multi-token prediction"',
    '"token tree" "verification"',
    '"tree attention" "decoding"',
    '"n-gram" "speculative"',
    '"retrieval" "speculative decoding"',
    '"early exit" "large language model" "inference"',
    '"layer skip" "large language model"',
    '"cascade" "speculative"',
    '"acceptance rate" "draft tokens"',
    '"lossless acceleration" "large language model"',
    # adjacent / applications
    '"speculative decoding" "serving"',
    '"speculative decoding" "batch"',
    '"speculative decoding" "long context"',
    '"speculative decoding" "multimodal"',
    '"speculative decoding" "diffusion"',
    '"speculative decoding" "reasoning"',
    '"speculative decoding" "quantization"',
    '"speculative decoding" "edge"',
]

FIELDS = ",".join([
    "id", "doi", "title", "display_name", "publication_year", "publication_date",
    "type", "cited_by_count", "authorships", "primary_location", "locations",
    "best_oa_location", "abstract_inverted_index", "referenced_works_count",
    "topics", "keywords", "ids",
])


def deinvert(inv: dict | None) -> str:
    """OpenAlex stores abstracts as an inverted index; rebuild the text."""
    if not inv:
        return ""
    positions: list[tuple[int, str]] = []
    for word, idxs in inv.items():
        for i in idxs:
            positions.append((i, word))
    positions.sort()
    return " ".join(w for _, w in positions)


def venue_of(work: dict) -> str:
    loc = work.get("primary_location") or {}
    src = loc.get("source") or {}
    return src.get("display_name") or ""


def best_url(work: dict) -> str:
    for key in ("best_oa_location", "primary_location"):
        loc = work.get(key) or {}
        for field in ("landing_page_url", "pdf_url"):
            if loc.get(field):
                return loc[field]
    return (work.get("ids") or {}).get("doi") or work.get("id", "")


def find_arxiv(work: dict) -> str | None:
    for loc in [work.get("primary_location"), work.get("best_oa_location"),
                *(work.get("locations") or [])]:
        if not loc:
            continue
        for field in ("landing_page_url", "pdf_url"):
            got = arxiv_id_of(loc.get(field) or "")
            if got:
                return got
    return None


def merge(prev: dict, new: dict) -> None:
    """Fold a duplicate record into ``prev`` in place.

    OpenAlex indexes the arXiv preprint and the camera-ready version as two
    distinct works, so citations must be summed rather than overwritten and we
    prefer the peer-reviewed venue / earliest date / richest abstract.
    """
    prev["citations"] = (prev.get("citations") or 0) + (new.get("citations") or 0)
    if new["matched_query"] not in prev["matched_query"]:
        prev["matched_query"] += f" | {new['matched_query']}"
    # prefer a real venue over "arXiv (Cornell University)"
    if _is_preprint_venue(prev.get("venue")) and not _is_preprint_venue(new.get("venue")):
        prev["venue"] = new["venue"]
        prev["doi"] = new.get("doi") or prev.get("doi")
        prev["type"] = new.get("type") or prev.get("type")
    # keep the arXiv id and the earliest date (first public appearance)
    prev["arxiv"] = prev.get("arxiv") or new.get("arxiv")
    if new.get("date") and (not prev.get("date") or new["date"] < prev["date"]):
        prev["date"], prev["year"] = new["date"], new["year"]
    if len(new.get("abstract") or "") > len(prev.get("abstract") or ""):
        prev["abstract"] = new["abstract"]
    if len(new.get("authors") or []) > len(prev.get("authors") or []):
        prev["authors"] = new["authors"]
    prev["topics"] = prev.get("topics") or new.get("topics")


def _is_preprint_venue(venue: str | None) -> bool:
    v = (venue or "").lower()
    return (not v) or "arxiv" in v or "preprint" in v or "researchsquare" in v


def harvest(query: str, since: str, per_page: int = 200, pace: float = 0.4,
            retries: int = 6, backoff: float = 4.0) -> list[dict]:
    rows, cursor, page = [], "*", 0
    while cursor:
        params = {
            "filter": f"title_and_abstract.search:{query},from_publication_date:{since}",
            "per-page": per_page,
            "cursor": cursor,
            "select": FIELDS,
            "mailto": "phhuyam@gmail.com",
        }
        body = http_get(API, params, retries=retries, backoff=backoff)
        data = json.loads(body)
        if page == 0:
            print(f"  total={data['meta']['count']}", flush=True)
        for w in data.get("results", []):
            rows.append({
                "source": "openalex",
                "openalex_id": (w.get("id") or "").rsplit("/", 1)[-1],
                "title": (w.get("title") or w.get("display_name") or "").replace("&amp;", "&"),
                "norm_title": norm_title(w.get("title") or w.get("display_name") or ""),
                "year": w.get("publication_year"),
                "date": w.get("publication_date"),
                "type": w.get("type"),
                "citations": w.get("cited_by_count", 0),
                "venue": venue_of(w),
                "doi": (w.get("doi") or "").replace("https://doi.org/", "") or None,
                "arxiv": find_arxiv(w),
                "url": best_url(w),
                "authors": [a["author"]["display_name"]
                            for a in (w.get("authorships") or [])[:25]
                            if a.get("author")],
                "abstract": deinvert(w.get("abstract_inverted_index"))[:4000],
                "topics": [t.get("display_name") for t in (w.get("topics") or [])[:3]],
                "matched_query": query,
            })
        cursor = (data.get("meta") or {}).get("next_cursor")
        page += 1
        if not data.get("results"):
            break
        time.sleep(pace)  # be polite
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--since", default="2022-01-01")
    ap.add_argument("--out", default=str(DATA / "candidates_openalex.jsonl"))
    ap.add_argument("--pace", type=float, default=0.4,
                    help="seconds between page requests")
    ap.add_argument("--retries", type=int, default=6)
    ap.add_argument("--backoff", type=float, default=4.0)
    ap.add_argument("--only", default=None,
                    help="comma-separated substrings; run only matching queries")
    ap.add_argument("--merge", action="store_true",
                    help="fold results into an existing --out file instead of replacing it")
    args = ap.parse_args()

    from pathlib import Path
    out_path = Path(args.out)

    seen: dict[str, dict] = {}
    if args.merge:
        for r in read_jsonl(out_path):
            seen[r.get("norm_title") or r.get("openalex_id")] = r
        print(f"merging into existing corpus of {len(seen)}")

    queries = QUERIES
    if args.only:
        needles = [s.strip().lower() for s in args.only.split(",") if s.strip()]
        queries = [q for q in QUERIES if any(n in q.lower() for n in needles)]
        print(f"running {len(queries)} of {len(QUERIES)} queries")

    failed: list[str] = []
    for q in queries:
        print(f"[openalex] {q}", flush=True)
        try:
            rows = harvest(q, args.since, pace=args.pace,
                           retries=args.retries, backoff=args.backoff)
        except RuntimeError as exc:
            print(f"  !! skipping query: {exc}", flush=True)
            failed.append(q)
            continue
        new = 0
        for r in rows:
            key = r["norm_title"] or r["openalex_id"]
            if key in seen:
                merge(seen[key], r)
            else:
                seen[key] = r
                new += 1
        print(f"  +{new} new (corpus={len(seen)})", flush=True)

    rows = sorted(seen.values(), key=lambda r: (-(r["citations"] or 0), r["title"]))
    write_jsonl(out_path, rows)
    if failed:
        print(f"\n{len(failed)} queries failed (rate limiting). Re-run them with:")
        print(f"  python scripts/harvest_openalex.py --merge --pace 4 --backoff 30 \\")
        print(f"      --only '{','.join(q.strip(chr(34))[:24] for q in failed[:6])}'")


if __name__ == "__main__":
    main()
