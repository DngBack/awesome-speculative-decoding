# Contributing

This repository is a **generated artifact**, not a hand-maintained list. Almost
everything you can see — `README.md`, `paper/refs.bib`, the figures, the counts quoted
in the survey — is produced by the pipeline in [`scripts/`](scripts/). Editing those
files directly means your change is silently discarded on the next rebuild.

## The pipeline

```
OpenAlex sweep ──► candidates_openalex.jsonl   (scripts/harvest_openalex.py)
       │
       ├─ relevance gate + keyword taxonomy ──► relevant.jsonl
       │                                        needs_review.jsonl
       │                                        dropped.jsonl        (scripts/classify.py)
       │
       ├─ curated seed overlay ──────────────► papers.yaml           (scripts/merge_seed.py)
       │      └─ arXiv fallback for misses                           (scripts/resolve_arxiv.py)
       │
       └─ papers.yaml ──┬─► README.md                                (scripts/build_readme.py)
                        ├─► paper/refs.bib + data/citekeys.yaml      (scripts/build_bib.py)
                        └─► figures + generated_stats.tex            (scripts/stats.py)
```

```bash
make help       # list targets
make all        # classify → merge → readme → bib → stats  (no network)
make harvest    # re-sweep OpenAlex (slow; rate-limited in practice)
make gapfill    # retry only the queries that got rate-limited, merging in
make resolve    # arXiv fallback for seeds OpenAlex could not find
make check      # verify every \cite key resolves
make paper      # build paper/main.pdf (gated on `make check`)
```

## Adding a paper

Append it to [`data/seed.yaml`](data/seed.yaml) with a **title only**:

```yaml
- title: "Exact Title As Published"
  primary: draft-heads          # a category id from notes/taxonomy.md
  note: "One sentence on why it matters."   # optional; shown in the README
  landmark: true                # optional; marks it ⭐
```

Then `make merge readme`. Identifiers (arXiv id, DOI, venue, year, authors, citation
count) are resolved automatically against OpenAlex, falling back to arXiv.

**Do not hand-write arXiv ids or DOIs.** The title-only convention is deliberate: it
guarantees no identifier in this repository was transcribed from memory. Anything the
resolvers cannot find is reported in `data/seed_unresolved.yaml` rather than guessed
at.

## Fixing a classification

The keyword rules will misfile papers — that is expected, and it is why the curated
overlay exists. Two ways to correct one:

- **Preferred:** add it to `data/seed.yaml` with the right `primary`. Hand assignment
  always overrides the classifier, and the fix survives a re-harvest.
- **Quick:** edit `data/papers.yaml` directly and run `make readme bib stats`. This is
  lost on the next `make merge`, so use it only to check something.

## Changing the taxonomy

Category ids are stable identifiers — they appear in `data/papers.yaml`, README
anchors, and LaTeX labels. Renaming one is a breaking change. To add or change a
category you must update all three of:

1. [`notes/taxonomy.md`](notes/taxonomy.md) — the human-readable definition
2. `RULES` in [`scripts/classify.py`](scripts/classify.py) — the keyword rules
3. `SECTIONS` in [`scripts/build_readme.py`](scripts/build_readme.py) — placement and order

plus `BRANCH` in [`scripts/stats.py`](scripts/stats.py) if you add a top-level branch.
These are kept in sync by hand on purpose: the taxonomy is an editorial judgement, and
a schema that could drift silently would be worse than one that fails loudly.

## Working on the survey

Prose lives in [`paper/sections/`](paper/sections/). Two rules keep it honest:

- **Never hard-code a corpus number.** Use the macros in `paper/generated_stats.tex`
  (`\NPapers`, `\NSys`, `\PctDraft`, …), which `scripts/stats.py` regenerates from
  `data/papers.yaml`. If a claim about the corpus cannot be written as a macro, it is
  probably a claim the data does not support.
- **Run `make check` before committing.** Citation keys are derived from the corpus,
  so they change when the corpus does; the checker reports every unresolved `\cite`
  and suggests the closest valid key.

## Known limitations

Please do not report these as bugs; they are documented trade-offs (see §4.2 of the
survey):

- OpenAlex indexing of very recent preprints lags by weeks to months, so the most
  recent months are always under-counted.
- The relevance gate is keyword-based. It has both false positives (a handful of
  tangential papers survive) and false negatives (work using vocabulary we did not
  query is invisible to it).
- Citation counts come from OpenAlex and undercount arXiv-only preprints.
