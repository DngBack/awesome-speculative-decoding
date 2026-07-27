.PHONY: all harvest gapfill classify merge resolve readme bib stats check paper \
        clean distclean help
.DEFAULT_GOAL := help

PY      ?= python3
SCRIPTS := scripts
SINCE   ?= 2022-01-01

help:  ## Show this help
	@grep -hE '^[a-z-]+:.*?## ' $(MAKEFILE_LIST) \
	  | awk 'BEGIN{FS=":.*?## "}{printf "  \033[36m%-10s\033[0m %s\n", $$1, $$2}'

all: classify merge readme bib stats  ## Rebuild everything from the existing harvest

harvest:  ## Sweep OpenAlex (slow, network, ~15 min)
	$(PY) $(SCRIPTS)/harvest_openalex.py --since $(SINCE)

gapfill:  ## Re-run only rate-limited queries, merging into the existing corpus
	$(PY) $(SCRIPTS)/harvest_openalex.py --merge --pace 5 --backoff 45

classify:  ## Relevance filter + taxonomy labelling
	$(PY) $(SCRIPTS)/classify.py

merge:  ## Resolve curated seeds -> data/papers.yaml
	$(PY) $(SCRIPTS)/merge_seed.py

resolve:  ## Fall back to arXiv for seeds OpenAlex could not resolve
	$(PY) $(SCRIPTS)/resolve_arxiv.py
	$(PY) $(SCRIPTS)/merge_seed.py

readme:  ## Render README.md from data/papers.yaml
	$(PY) $(SCRIPTS)/build_readme.py

bib:  ## Render paper/refs.bib from data/papers.yaml
	$(PY) $(SCRIPTS)/build_bib.py

stats:  ## Bibliometrics -> figures + data/stats.json
	$(PY) $(SCRIPTS)/stats.py

check:  ## Verify every \cite key in the .tex resolves in refs.bib
	$(PY) $(SCRIPTS)/check_citations.py --suggest

paper: bib stats check  ## Build the survey PDF (fails if a citation is unresolved)
	cd paper && pdflatex -interaction=nonstopmode -halt-on-error main.tex >/dev/null \
	  && bibtex main >/dev/null \
	  && pdflatex -interaction=nonstopmode -halt-on-error main.tex >/dev/null \
	  && pdflatex -interaction=nonstopmode -halt-on-error main.tex >/dev/null
	@echo "built paper/main.pdf"

clean:  ## Remove LaTeX build artefacts
	rm -f paper/*.aux paper/*.bbl paper/*.blg paper/*.log paper/*.out paper/*.toc

distclean: clean  ## Also remove harvested data (forces a re-harvest)
	rm -f data/candidates_*.jsonl data/relevant.jsonl data/dropped.jsonl \
	      data/needs_review.jsonl data/stats.json
