#!/usr/bin/env python3
"""Fallback resolver: look up unresolved seed titles on the arXiv API.

`merge_seed.py` resolves curated seeds against OpenAlex. Two cases defeat it --
papers published before the sweep window (the 2018 precursors) and papers
OpenAlex has not yet indexed -- and OpenAlex rate limiting can defeat it for
transient reasons. arXiv is an independent service with independent limits, so
trying it second recovers most of the remainder.

The point of having two resolvers is that no identifier in this repository is
ever typed in from memory: an entry either comes back from a catalogue or it is
reported as unresolved.

Reads  data/seed_unresolved.yaml  (written by merge_seed.py)
Writes data/resolved_arxiv.yaml   (merged in by merge_seed.py on the next run)

Usage:  python scripts/resolve_arxiv.py [--pace 6]
"""

from __future__ import annotations

import argparse
import difflib
import re
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

import yaml

from common import DATA, USER_AGENT, norm_title

API = "https://export.arxiv.org/api/query"
NS = {"a": "http://www.w3.org/2005/Atom"}
MATCH_THRESHOLD = 0.82


def fetch(title: str, retries: int = 8, backoff: float = 12.0) -> str | None:
    params = urllib.parse.urlencode({
        "search_query": f'ti:"{title}"',
        "max_results": 5,
        "sortBy": "relevance",
    })
    url = f"{API}?{params}"
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            body = urllib.request.urlopen(req, timeout=60).read().decode("utf-8", "replace")
            if "Rate exceeded" in body[:300]:
                raise RuntimeError("rate exceeded (body)")
            return body
        except Exception as exc:  # noqa: BLE001 - network layer
            wait = backoff * (attempt + 1)
            print(f"    ! {type(exc).__name__}: {exc} (retry in {wait:.0f}s)", flush=True)
            time.sleep(wait)
    return None


def parse(body: str, want: str) -> dict | None:
    try:
        root = ET.fromstring(body)
    except ET.ParseError:
        return None
    target = norm_title(want)
    best, best_score = None, 0.0
    for entry in root.findall("a:entry", NS):
        title = (entry.findtext("a:title", "", NS) or "").strip()
        score = difflib.SequenceMatcher(None, target, norm_title(title)).ratio()
        if score > best_score:
            raw_id = entry.findtext("a:id", "", NS) or ""
            m = re.search(r"arxiv\.org/abs/([^v]+?)(?:v\d+)?$", raw_id.strip())
            best_score = score
            best = {
                "title": re.sub(r"\s+", " ", title),
                "arxiv": m.group(1) if m else None,
                "year": int((entry.findtext("a:published", "", NS) or "0000")[:4]) or None,
                "authors": [a.findtext("a:name", "", NS)
                            for a in entry.findall("a:author", NS)],
                "url": raw_id.strip(),
                "abstract": re.sub(r"\s+", " ",
                                   (entry.findtext("a:summary", "", NS) or "")).strip()[:4000],
                "match_score": round(best_score, 3),
            }
    return best if best_score >= MATCH_THRESHOLD else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pace", type=float, default=6.0,
                    help="seconds between queries (arXiv asks for >=3)")
    args = ap.parse_args()

    src = DATA / "seed_unresolved.yaml"
    if not src.exists():
        print("nothing to do: data/seed_unresolved.yaml not present")
        return
    with src.open(encoding="utf-8") as fh:
        pending = yaml.safe_load(fh) or []
    print(f"resolving {len(pending)} unresolved seed(s) against arXiv")

    resolved, still_missing = [], []
    for item in pending:
        title = item["title"]
        print(f"  [arxiv] {title[:66]}", flush=True)
        body = fetch(title)
        hit = parse(body, title) if body else None
        if hit:
            hit["primary"] = item.get("primary")
            hit["source"] = "arxiv"
            resolved.append(hit)
            print(f"    ok  arXiv:{hit['arxiv']}  ({hit['match_score']})", flush=True)
        else:
            still_missing.append(item)
            print("    UNRESOLVED", flush=True)
        time.sleep(args.pace)

    with (DATA / "resolved_arxiv.yaml").open("w", encoding="utf-8") as fh:
        yaml.safe_dump(resolved, fh, allow_unicode=True, sort_keys=False)
    print(f"\nresolved {len(resolved)}, still missing {len(still_missing)}")
    print("wrote data/resolved_arxiv.yaml -- re-run `make merge` to fold it in")


if __name__ == "__main__":
    main()
