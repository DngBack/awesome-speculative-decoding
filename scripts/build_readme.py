#!/usr/bin/env python3
"""Render README.md (the awesome list) from data/papers.yaml.

The README is fully generated -- edit data/seed.yaml or data/papers.yaml, never
README.md directly.

Usage:  python scripts/build_readme.py
"""

from __future__ import annotations

from collections import Counter, defaultdict

import yaml

from common import DATA, ROOT

# (section title, [(category id, heading, blurb), ...]) -- mirrors notes/taxonomy.md
SECTIONS: list[tuple[str, list[tuple[str, str, str]]]] = [
    ("Foundations & Surveys", [
        ("survey", "Surveys & Position Papers", "Prior overviews of the field."),
        ("verify-lossless", "Lossless Acceptance", "The rejection-sampling rule that makes speculation exact, and its analyses."),
    ]),
    ("Drafting: Where Proposals Come From", [
        ("draft-independent", "Independent Draft Models", "A separate smaller model proposes; the classic two-model setup."),
        ("draft-self", "Self-Drafting", "The target model drafts for itself via early exit, layer skipping, or Jacobi iteration."),
        ("draft-heads", "Auxiliary Prediction Heads", "Lightweight heads on the target's hidden states (Medusa, EAGLE, and descendants)."),
        ("draft-retrieval", "Retrieval, N-gram & Model-Free", "Proposals copied from the prompt or a datastore; no draft forward pass at all."),
        ("draft-mtp", "Multi-Token Prediction Objectives", "Pretraining the model to emit several tokens per step."),
        ("draft-cascade", "Cascades & Hierarchies", "Three or more tiers; drafters that themselves speculate."),
    ]),
    ("Verification: What Gets Committed", [
        ("verify-tree", "Token-Tree Verification", "Verify many branches at once under a tree attention mask."),
        ("verify-relaxed", "Relaxed & Lossy Acceptance", "Trading exact distribution preservation for more accepted tokens."),
        ("verify-multidraft", "Multi-Draft & Optimal Acceptance", "Several proposals per step; the optimal rule is an optimal-transport problem."),
    ]),
    ("Training & Aligning Drafters", [
        ("train-distill", "Distillation", "Acceptance rate is an alignment metric, so distil the drafter toward the target."),
        ("train-online", "Online & Test-Time Adaptation", "Adapt the drafter to the live query distribution."),
        ("train-arch", "Drafter Architecture", "Capacity, latency, and design-space choices."),
    ]),
    ("Systems, Serving & Hardware", [
        ("sys-batching", "Batching, Scheduling & Throughput", "Speculation spends FLOPs to buy latency; the trade inverts at large batch."),
        ("sys-distributed", "Distributed & Pipelined Serving", "Overlapping draft and verify across devices."),
        ("sys-memory", "KV Cache, Offloading & Quantization", "How speculation composes with the other memory optimisations."),
        ("sys-edge", "On-Device & Edge", "Where the memory-bound argument is strongest."),
        ("sys-impl", "Production Implementations", "vLLM, TensorRT-LLM, SGLang, llama.cpp, and friends."),
    ]),
    ("Applications & Modalities", [
        ("app-longcontext", "Long Context", "Where speculation becomes attractive again at large batch."),
        ("app-multimodal", "Multimodal, Speech & Video", ""),
        ("app-reasoning", "Reasoning & Test-Time Compute", ""),
        ("app-agents", "Agents, Tool Use & Structured Output", ""),
        ("app-rag", "Retrieval-Augmented Generation", ""),
        ("app-diffusion", "Diffusion & Non-Autoregressive Models", ""),
        ("app-moe", "Mixture-of-Experts Targets", ""),
        ("app-domain", "Domain-Specific Applications", "Translation, code, biomedical, recommendation."),
    ]),
    ("Theory & Evaluation", [
        ("theory-analysis", "Speedup Models & Analysis", "Expected acceptance length, optimal draft length."),
        ("theory-optimal", "Optimality & Limits", ""),
        ("eval-benchmark", "Benchmarks & Measurement", "Wall-clock versus block-efficiency, and how to compare fairly."),
    ]),
]

FLAG_BADGE = {
    "lossless": "lossless",
    "training-free": "training-free",
    "tree": "tree",
    "adaptive": "adaptive",
}

MAX_PER_SECTION = 40  # keep the list readable; the full corpus lives in data/

READING_LABEL = {
    "core": "Must read",
    "recommended": "Editorial pick",
}
READING_ORDER = {tier: i for i, tier in enumerate(READING_LABEL)}

# Some taxonomy branches are better learned from living software than from a
# paper. Keep that exception explicit instead of promoting a weak paper merely
# to make every category look symmetrical.
NON_PAPER_GUIDANCE = {
    "sys-impl": (
        "This branch changes faster than papers can track it. Start with the current "
        "vLLM, TensorRT-LLM, SGLang, llama.cpp, or Hugging Face documentation for "
        "your stack, then use the papers below for implementation case studies."
    ),
}


def load() -> list[dict]:
    with (DATA / "papers.yaml").open(encoding="utf-8") as fh:
        return yaml.safe_load(fh) or []


def link_for(p: dict) -> str:
    if p.get("arxiv"):
        return f"https://arxiv.org/abs/{p['arxiv']}"
    if p.get("url"):
        return p["url"]
    if p.get("doi"):
        return f"https://doi.org/{p['doi']}"
    return ""


def fmt(p: dict) -> str:
    url = link_for(p)
    title = p["title"].replace("[", "(").replace("]", ")").strip()
    head = f"[{title}]({url})" if url else f"**{title}**"

    bits = []
    if p.get("year"):
        bits.append(str(p["year"]))
    venue = (p.get("venue") or "").strip()
    if venue and "arxiv" not in venue.lower():
        bits.append(venue if len(venue) <= 42 else venue[:39] + "...")
    elif p.get("arxiv"):
        bits.append("arXiv")
    meta = " · ".join(bits)

    badges = "".join(f" `{FLAG_BADGE[f]}`" for f in p.get("flags", []) if f in FLAG_BADGE)
    # Stars are reserved for the reading guide; use a distinct mark for
    # historical landmarks so the two concepts cannot be confused.
    star = "◆ " if p.get("landmark") else ""

    line = f"- {star}{head}"
    if meta:
        line += f" — *{meta}*"
    if badges:
        line += badges
    if p.get("note"):
        line += f"\n  <br/>{p['note']}"
    return line


def compact_link(p: dict, label: str | None = None) -> str:
    """A short paper link for the reading guide and horizontal timeline."""
    title = (label or p["title"]).replace("[", "(").replace("]", ")").strip()
    url = link_for(p)
    return f"[{title}]({url})" if url else f"**{title}**"


def reading_sort_key(p: dict) -> tuple:
    return (READING_ORDER.get(p.get("reading"), 99),
            p.get("first_public") or p.get("date") or f"{p.get('year') or 9999}-12-31",
            p["title"])


def main() -> None:
    papers = load()
    by_cat: dict[str, list[dict]] = defaultdict(list)
    reading_by_cat: dict[str, list[dict]] = defaultdict(list)
    known_categories = {cid for _, cats in SECTIONS for cid, _, _ in cats}
    for p in papers:
        if p.get("primary"):
            by_cat[p["primary"]].append(p)
        if p.get("reading") in READING_LABEL:
            for cid in p.get("reading_for") or [p.get("primary")]:
                if cid:
                    if cid not in known_categories:
                        raise ValueError(f"{p['title']}: unknown reading_for category {cid!r}")
                    reading_by_cat[cid].append(p)
    for lst in by_cat.values():
        lst.sort(key=lambda p: (not p.get("landmark"), not p.get("curated"),
                                -(p.get("citations") or 0), p["title"]))
    for lst in reading_by_cat.values():
        lst.sort(key=reading_sort_key)

    core_path = sorted(
        (p for p in papers if p.get("reading") == "core"),
        key=lambda p: (p.get("first_public") or p.get("date")
                       or f"{p.get('year') or 9999}-12-31", p["title"]),
    )

    years = Counter(p["year"] for p in papers if p.get("year"))
    n_cur = sum(1 for p in papers if p.get("curated"))
    span = f"{min(years)}–{max(years)}" if years else "n/a"
    dates = sorted(d for d in (p.get("date") for p in papers) if d)
    snapshot = dates[-1] if dates else None

    L: list[str] = []
    A = L.append
    A("# Awesome Speculative Decoding [![Awesome](https://awesome.re/badge.svg)](https://awesome.re)")
    A("")
    A("> A curated, **data-driven** reading list on speculative decoding for large language models —")
    A("> the draft-then-verify family of methods that accelerates autoregressive generation without")
    A("> (necessarily) changing what the model would have said.")
    A("")
    A(f"**{len(papers)} papers** ({span}), {n_cur} hand-annotated. The corpus is harvested")
    A("programmatically from OpenAlex, filtered for relevance, and classified against the taxonomy in")
    A("[notes/taxonomy.md](notes/taxonomy.md) — so it is reproducible and re-runnable rather than a")
    A("snapshot of one person's reading. This list is the companion artifact to a survey paper;")
    A("the LaTeX source lives in [paper/](paper/).")
    A("")
    A("⭐ **Start here** · ⭐⭐ **Must read** · ⭐⭐⭐ **Add-on** · ◆ historical landmark")
    A("")
    A("---")
    A("")
    A("## The one-paragraph version")
    A("")
    A("Autoregressive decoding is **memory-bandwidth-bound**: generating one token requires streaming")
    A("every weight of the model through the memory hierarchy, so the arithmetic units sit mostly idle.")
    A("Scoring *many* tokens in one forward pass costs almost the same wall-clock time as scoring one.")
    A("Speculative decoding exploits exactly this: a cheap **drafter** guesses the next few tokens, the")
    A("expensive **target** model verifies them all in a single pass, and an **acceptance rule** commits")
    A("the longest correct prefix. With the rejection-sampling rule of Leviathan et al. and Chen et al.,")
    A("the committed text is distributed *identically* to ordinary sampling from the target — the speedup")
    A("is free of quality cost. Research since then has been a search along three axes: making drafts")
    A("cheaper, making them more likely to be accepted, and making the whole thing survive contact with")
    A("a real batched serving system.")
    A("")
    A("## Contents")
    A("")
    A("- [Reading Guide & Timeline](#reading-guide--timeline)")
    for section, cats in SECTIONS:
        anchor = section.lower().replace(" & ", "--").replace(" ", "-").replace(":", "").replace(",", "")
        A(f"- [{section}](#{anchor})")
        for cid, heading, _ in cats:
            n = len(by_cat.get(cid, []))
            if n:
                sub = heading.lower().replace(" & ", "--").replace(" ", "-").replace(",", "").replace("-ngram", "-n-gram")
                A(f"  - [{heading}](#{sub}) ({n})")
    A("- [Statistics](#statistics)")
    A("- [Contributing](#contributing)")
    A("")
    A("---")
    A("")

    A("## Reading Guide & Timeline")
    A("")
    A("Follow the must-read line from left to right, then use the short picks inside each category.")
    A("")
    if core_path:
        timeline = []
        for p in core_path:
            date = p.get("first_public") or p.get("date") or str(p.get("year") or "n.d.")
            stamp = date[:7] if len(date) >= 7 else date
            timeline.append(f"**{stamp}** {compact_link(p, p.get('timeline_label'))}")
        A("**⭐⭐ Must-read timeline, by first public appearance:**")
        A("")
        A(" → ".join(timeline))
        A("")
    A("---")
    A("")

    for section, cats in SECTIONS:
        if not any(by_cat.get(cid) for cid, _, _ in cats):
            continue
        A(f"## {section}")
        A("")
        for cid, heading, blurb in cats:
            items = by_cat.get(cid, [])
            if not items:
                continue
            A(f"### {heading}")
            A("")
            if blurb:
                A(f"*{blurb}*")
                A("")
            picks = reading_by_cat.get(cid, [])
            if picks:
                A("> **Reading picks**")
                A(">")
                has_core = any(p.get("reading") == "core" for p in picks)
                first_recommendation = True
                for p in picks:
                    if p.get("reading") == "core":
                        stars = "⭐⭐"
                    elif not has_core and first_recommendation:
                        stars = "⭐"
                        first_recommendation = False
                    else:
                        stars = "⭐⭐⭐"
                        first_recommendation = False
                    A(f"> - {stars} {compact_link(p)}")
                A("")
            elif cid in NON_PAPER_GUIDANCE:
                A("> **Implementation-first reading**")
                A(">")
                A(f"> {NON_PAPER_GUIDANCE[cid]}")
                A("")

            picked_primary_titles = {
                p["title"] for p in picks if p.get("primary") == cid
            }
            remaining = [p for p in items if p["title"] not in picked_primary_titles]
            if remaining:
                A("**More papers in this category**")
                A("")
            for p in remaining[:MAX_PER_SECTION]:
                A(fmt(p))
            if len(remaining) > MAX_PER_SECTION:
                A(f"- *… and {len(remaining) - MAX_PER_SECTION} more in "
                  f"[`data/papers.yaml`](data/papers.yaml) under `primary: {cid}`.*")
            A("")

    A("## Statistics")
    A("")
    A("Papers per year (by first public appearance):")
    A("")
    A("| Year | Papers | |")
    A("|------|--------|---|")
    last = max(years) if years else None
    for y in sorted(years):
        bar = "█" * max(1, round(years[y] / max(years.values()) * 40))
        partial = " *(partial)*" if y == last else ""
        A(f"| {y}{partial} | {years[y]} | `{bar}` |")
    A("")
    if snapshot:
        A(f"> The corpus snapshot ends **{snapshot}**, so {last} is a partial year and is")
        A("> further under-counted by catalogue indexing lag — treat its row as a lower bound.")
        A("")
    A("Papers per taxonomy branch:")
    A("")
    A("| Category | Papers |")
    A("|----------|--------|")
    for section, cats in SECTIONS:
        for cid, heading, _ in cats:
            n = len(by_cat.get(cid, []))
            if n:
                A(f"| `{cid}` — {heading} | {n} |")
    A("")
    A("Regenerate with `make stats` (writes figures to [paper/figures/](paper/figures/)).")
    A("")
    A("## Contributing")
    A("")
    A("This README is **generated** — please do not edit it directly.")
    A("")
    A("- To add a paper with an annotation, append it to [`data/seed.yaml`](data/seed.yaml)")
    A("  (title + `primary` category + optional `note`), then run `make all`. Identifiers are")
    A("  resolved automatically from OpenAlex, so you never transcribe an arXiv id by hand.")
    A("- To fix a classification, edit [`data/papers.yaml`](data/papers.yaml) and run `make readme`.")
    A("- To change the taxonomy, edit [`notes/taxonomy.md`](notes/taxonomy.md) *and* the rule table in")
    A("  [`scripts/classify.py`](scripts/classify.py) — they are kept deliberately in sync by hand.")
    A("")
    A("```bash")
    A("make harvest   # sweep OpenAlex          -> data/candidates_openalex.jsonl")
    A("make classify  # relevance + taxonomy    -> data/relevant.jsonl")
    A("make merge     # resolve curated seeds   -> data/papers.yaml")
    A("make readme    # render this file")
    A("make paper     # build the survey PDF")
    A("```")
    A("")
    A("## License")
    A("")
    A("[Apache-2.0](LICENSE) for the code; the bibliography is factual metadata.")
    A("")

    out = ROOT / "README.md"
    out.write_text("\n".join(L), encoding="utf-8")
    print(f"wrote {out.relative_to(ROOT)}  ({len(papers)} papers, "
          f"{sum(len(v) for v in by_cat.values())} categorised)")


if __name__ == "__main__":
    main()
