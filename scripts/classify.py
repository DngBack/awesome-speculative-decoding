#!/usr/bin/env python3
"""Filter harvested candidates for relevance and assign taxonomy labels.

Two stages:

1. **Relevance gate.** The raw OpenAlex sweep pulls in CPU branch-speculation,
   finance ("speculative prices") and molecular-biology papers that share our
   keywords. A paper is kept only if it shows evidence of *both* the LLM/decoding
   context and the speculative/draft mechanism, and trips no hard exclusion.

2. **Taxonomy labelling.** Weighted keyword rules score each category from
   notes/taxonomy.md. Highest-scoring category becomes `primary`; anything within
   `SECONDARY_RATIO` of it becomes `secondary`. Low-confidence rows are written to
   data/needs_review.jsonl for manual triage.

Rules are a first pass. `data/papers.yaml` is hand-editable and always wins.

Usage:  python scripts/classify.py
"""

from __future__ import annotations

import re
from pathlib import Path

from common import DATA, read_jsonl, write_jsonl

# --------------------------------------------------------------------------- #
# 1. relevance gate
# --------------------------------------------------------------------------- #

# Evidence that we are in the neural-sequence-generation world at all.
CONTEXT = [
    "large language model", "language model", "llm", "transformer", "gpt", "llama",
    "decoding", "autoregressive", "token", "inference acceleration", "text generation",
    "seq2seq", "sequence-to-sequence", "neural machine translation", "vision-language",
    "diffusion model", "chatbot", "instruction", "prompt",
]

# STRONG: essentially conclusive on their own -- this vocabulary is not used
# outside the draft-then-verify literature.
MECH_STRONG = [
    "speculative decoding", "speculative sampling", "self-speculative",
    "draft model", "draft token", "drafter", "draft and verify", "draft-then-verify",
    "draft then verify", "draft tree", "lookahead decoding", "jacobi decoding",
    "blockwise parallel", "token tree", "tree attention", "lossless acceleration",
    "assisted generation", "acceptance rate", "accepted tokens", "acceptance length",
    "medusa", "eagle",
]

# WEAK: real signals in this field, but each is also standard vocabulary
# elsewhere. "verification" belongs to self-consistency and fact-checking work;
# "multi-token prediction" is used loosely for any multi-step generation
# ("CoT requires multi-step prompting and multi-token prediction"). Papers
# resting on these alone must additionally show an efficiency motive.
MECH_WEAK = [
    "multi-token prediction", "multi token prediction", "speculative execution",
    "speculative inference", "speculative generation", "parallel decoding",
    "early exit", "early-exit", "layer skip", "layerskip", "non-autoregressive",
    "verification", "verifier", "verify", "target model", "small model", "n-gram",
    "prediction head", "decoding head",
]

# Evidence that the paper is about *going faster*. Speculative decoding is an
# efficiency technique; work that merely borrows the vocabulary is usually not.
SPEED = [
    "speedup", "speed-up", "latency", "throughput", "acceleration", "accelerate",
    "accelerating", "faster", "inference cost", "efficient inference",
    "inference efficiency", "wall-clock", "tokens per second", "decoding speed",
    "inference speed", "memory-bound", "memory bandwidth", "real-time",
]

# Hard exclusions: unmistakable other-field vocabulary. Matched on word
# boundaries -- a plain substring test finds "rna" inside "journal" and
# "moe" inside "modes", which silently drops legitimate papers.
EXCLUDE = [
    "superscalar", "branch predictor", "out-of-order execution", "cache coherence",
    "instruction set architecture", "microarchitecture", "spectre", "meltdown",
    "rna", "protein", "genome", "gene expression", "nucleotide", "molecular",
    "stock market", "asset price", "financial market", "housing bubble",
    "galaxies", "astrophysic", "seismic", "clinical trial", "patients",
    "randomized controlled", "questionnaire", "students", "pedagog",
    "hallucination", "systematic review of the literature",
]
EXCLUDE_RE = [(e, re.compile(r"\b" + re.escape(e) + r"\b")) for e in EXCLUDE]

# Catalogue spam. Zenodo and similar open deposit servers carry SEO junk whose
# titles collide with model names -- "Black Eagle CBD Gummies" scores an "eagle"
# hit. These veto unconditionally.
JUNK = re.compile(
    r"\b(?:gummies|cbd|hoax|scam|male enhancement|weight loss pills|keto|"
    r"casino|betting|crypto giveaway|buy now|order now|official website|"
    r"side.effects|price for sale|shark tank)\b")

# OpenAlex work types that are not papers. Software/dataset deposits are usually
# the artifact accompanying a paper we already have, so keeping them
# double-counts; abstracts are not literature.
BAD_TYPES = {"software", "dataset", "conference-abstract", "peer-review",
             "editorial", "erratum", "letter", "grant", "retraction"}

# Model names that are also ordinary English words. Treated as conclusive only
# when the text independently shows it is about decoding.
AMBIGUOUS_NAMES = {"eagle", "medusa"}
DECODE_CTX = re.compile(
    r"\b(?:decod|draft|speculat|token|inference|autoregress|llm|"
    r"language model)\w*", re.I)

MIN_YEAR = 2018  # Blockwise Parallel Decoding (Stern et al.) is the earliest precursor


def relevance(rec: dict) -> tuple[bool, str]:
    """Return (keep, reason)."""
    text = f"{rec.get('title', '')} {rec.get('abstract', '')}".lower()
    if not text.strip():
        return False, "empty"
    year = rec.get("year") or 0
    if year < MIN_YEAR:
        return False, f"pre-{MIN_YEAR}"

    if JUNK.search(text):
        return False, "spam"
    if (rec.get("type") or "") in BAD_TYPES:
        return False, f"bad-type:{rec['type']}"

    strong = [m for m in MECH_STRONG if m in text]
    # "eagle"/"medusa" only count when the surrounding text is about decoding.
    if not DECODE_CTX.search(text):
        strong = [m for m in strong if m not in AMBIGUOUS_NAMES]
    weak = [m for m in MECH_WEAK if m in text]
    speed = [s for s in SPEED if s in text]
    ctx = [c for c in CONTEXT if c in text]
    hard = [e for e, pat in EXCLUDE_RE if pat.search(text)]

    # An exclusion only vetoes when the speculative signal is not overwhelming:
    # on-device or biomedical SD papers legitimately use the other vocabulary.
    if hard and len(strong) < 2:
        return False, f"excluded:{hard[0]}"
    # One stray context word is not evidence of an NLP paper.
    if len(ctx) < 2:
        return False, "no-llm-context"
    if not strong and len(weak) < 2:
        return False, "no-mechanism"
    # Weak-only evidence must be backed by an efficiency motive and a solid
    # context signal. This is what separates genuine parallel-decoding work from
    # self-verification reasoning papers that merely reuse the words.
    if not strong and not speed:
        return False, "no-speed-motive"
    if not strong and len(ctx) < 3:
        return False, "weak-signal"
    return True, (f"ctx={len(ctx)},strong={len(strong)},"
                  f"weak={len(weak)},speed={len(speed)}")


# --------------------------------------------------------------------------- #
# 2. taxonomy rules  (category -> [(weight, regex), ...])
# --------------------------------------------------------------------------- #

def _r(*words: str) -> str:
    return r"\b(?:" + "|".join(words) + r")\b"


RULES: dict[str, list[tuple[int, str]]] = {
    "draft-independent": [
        (3, _r("draft model", "draft models", "smaller model as", "small draft")),
        (2, _r("independent drafter", "separate draft", "target model", "assistant model")),
        (2, r"speculative (?:decoding|sampling) with a (?:small|smaller)"),
    ],
    "draft-self": [
        (4, _r("self-speculative", "self speculative")),
        (3, _r("layer skip", "layerskip", "layer skipping", "early exit", "early-exit")),
        (3, _r("jacobi", "lookahead decoding", "self-drafting", "self-draft")),
        (2, _r("intermediate layer", "subnetwork", "sub-network", "exit layer")),
    ],
    "draft-heads": [
        (4, _r("medusa", "eagle", "hydra", "redrafter", "recurrent drafter")),
        (3, _r("decoding heads", "prediction heads", "draft heads", "additional heads")),
        (3, _r("feature-level", "feature level autoregression", "hidden state")),
        (2, _r("lightweight head", "extra head", "head")),
    ],
    "draft-retrieval": [
        (4, _r("retrieval-based speculative", "prompt lookup", "rest", "datastore")),
        (3, _r("n-gram", "ngram", "suffix automaton", "copy from", "reference text")),
        (3, _r("retrieval", "retrieve")),
        (2, _r("training-free", "model-free", "no additional training")),
    ],
    "draft-mtp": [
        (4, _r("multi-token prediction", "multi token prediction", "mtp")),
        (3, _r("blockwise parallel", "block-wise parallel", "parallel decoding heads")),
        (2, _r("predict multiple tokens", "future tokens", "pretraining objective")),
    ],
    "draft-cascade": [
        (4, _r("cascade", "cascaded", "staged speculative", "hierarchical draft")),
        (2, _r("multi-level", "multi-stage", "three-model")),
    ],
    "verify-lossless": [
        (4, _r("lossless", "distribution-preserving", "unchanged distribution")),
        (3, _r("rejection sampling", "modified rejection", "exactness", "provably")),
        (2, _r("identical output", "same distribution", "guarantee")),
    ],
    "verify-tree": [
        (4, _r("token tree", "tree attention", "tree-based", "tree structure", "tree draft")),
        (3, _r("draft tree", "tree verification", "topology", "branch")),
        (2, _r("multiple candidates", "candidate set")),
    ],
    "verify-relaxed": [
        (4, _r("typical acceptance", "relaxed acceptance", "lossy", "tolerance")),
        (3, _r("judge", "quality-latency", "approximate verification", "threshold")),
        (2, _r("trade-off between quality", "slight degradation")),
    ],
    "verify-multidraft": [
        (4, _r("multi-draft", "multiple drafts", "optimal transport", "spectr")),
        (2, _r("multiple draft models", "ensemble of drafters")),
    ],
    "train-distill": [
        (4, _r("distillation", "distill", "distillspec", "knowledge distillation")),
        (2, _r("train the draft", "training the drafter", "alignment of draft")),
    ],
    "train-online": [
        (4, _r("online speculative", "online learning", "test-time adaptation", "on-the-fly")),
        (3, _r("adapt", "adaptive", "continual", "query distribution")),
    ],
    "train-arch": [
        (3, _r("architecture search", "drafter architecture", "model selection")),
        (2, _r("capacity", "design space")),
    ],
    "sys-batching": [
        (4, _r("batch size", "batching", "continuous batching", "throughput", "scheduling")),
        (3, _r("serving system", "serving", "goodput", "request")),
        (2, _r("compute-bound", "memory-bound", "arithmetic intensity", "utilization")),
    ],
    "sys-distributed": [
        (4, _r("pipeline parallel", "distributed", "disaggregat", "multi-gpu", "multi gpu")),
        (3, _r("tensor parallel", "cluster", "overlap")),
    ],
    "sys-memory": [
        (4, _r("kv cache", "key-value cache", "offload", "offloading", "quantization", "quantized")),
        (3, _r("memory footprint", "memory bandwidth", "sparse attention")),
    ],
    "sys-edge": [
        (4, _r("on-device", "edge device", "edge", "mobile", "smartphone", "embedded")),
        (3, _r("resource-constrained", "cpu", "npu", "consumer gpu")),
    ],
    "sys-impl": [
        (4, _r("vllm", "tensorrt", "sglang", "llama\\.cpp", "deepspeed", "huggingface")),
        (2, _r("open-source implementation", "framework", "library")),
    ],
    "app-longcontext": [
        (4, _r("long context", "long-context", "long sequence", "triforce", "magicdec")),
        (3, _r("context length", "128k", "long generation")),
    ],
    "app-multimodal": [
        (4, _r("multimodal", "multi-modal", "vision-language", "vision language", "image")),
        (4, _r("speech", "text-to-speech", "tts", "asr", "audio", "video")),
    ],
    "app-reasoning": [
        (4, _r("reasoning", "chain-of-thought", "chain of thought", "test-time compute")),
        (3, _r("math", "problem solving", "reward model", "o1", "thinking")),
    ],
    "app-agents": [
        (4, _r("agent", "agentic", "tool use", "tool calling", "function call")),
        (3, _r("structured output", "constrained decoding", "json", "grammar")),
    ],
    "app-rag": [
        (4, _r("retrieval-augmented", "retrieval augmented", "rag")),
    ],
    "app-diffusion": [
        (4, _r("diffusion language model", "diffusion llm", "discrete diffusion")),
        (3, _r("diffusion", "non-autoregressive", "masked language model decoding")),
    ],
    "app-moe": [
        (4, _r("mixture-of-experts", "mixture of experts", "moe", "expert routing")),
    ],
    "app-domain": [
        (3, _r("machine translation", "code generation", "code completion", "biomedical")),
        (3, _r("recommendation", "recommender", "grammatical error", "summarization")),
    ],
    "theory-analysis": [
        (4, _r("theoretical analysis", "expected acceptance", "acceptance length", "speedup model")),
        (3, _r("optimal draft length", "analysis of", "we prove", "upper bound", "closed-form")),
    ],
    "theory-optimal": [
        (4, _r("optimal transport", "optimality", "information-theoretic", "provably optimal")),
        (3, _r("lower bound", "optimal policy", "optimal acceptance")),
    ],
    "eval-benchmark": [
        (4, _r("benchmark", "spec-bench", "specbench", "evaluation framework", "leaderboard")),
        (3, _r("systematic evaluation", "empirical study", "comparison of")),
    ],
    "survey": [
        (6, _r("survey", "systematic review", "literature review", "overview of", "taxonomy")),
        (3, _r("we review", "this paper reviews", "position paper")),
    ],
}

# Cross-cutting flags.
FLAGS: dict[str, str] = {
    "lossless": _r("lossless", "distribution-preserving", "without any loss", "unchanged distribution"),
    "training-free": _r("training-free", "training free", "no additional training", "plug-and-play", "plug and play"),
    "tree": _r("token tree", "tree attention", "tree-based", "draft tree", "tree verification"),
    "adaptive": _r("adaptive", "dynamically adjust", "dynamic", "on-the-fly"),
    "open-source": _r("github\\.com", "open-source", "open source", "code is available", "publicly available"),
}

SECONDARY_RATIO = 0.6
MIN_CONFIDENCE = 4


def label(rec: dict) -> dict:
    text = f"{rec.get('title', '')} {rec.get('title', '')} {rec.get('abstract', '')}".lower()
    scores: dict[str, int] = {}
    for cat, rules in RULES.items():
        s = sum(w for w, pat in rules if re.search(pat, text))
        if s:
            scores[cat] = s
    if not scores:
        return {"primary": None, "secondary": [], "flags": [], "confidence": 0, "scores": {}}

    ranked = sorted(scores.items(), key=lambda kv: -kv[1])
    top_cat, top_score = ranked[0]
    secondary = [c for c, s in ranked[1:] if s >= top_score * SECONDARY_RATIO][:4]
    flags = [f for f, pat in FLAGS.items() if re.search(pat, text)]
    return {
        "primary": top_cat,
        "secondary": secondary,
        "flags": flags,
        "confidence": top_score,
        "scores": dict(ranked[:8]),
    }


def main() -> None:
    cands = read_jsonl(DATA / "candidates_openalex.jsonl")
    print(f"loaded {len(cands)} candidates")

    kept, dropped, review = [], [], []
    for rec in cands:
        ok, reason = relevance(rec)
        if not ok:
            dropped.append({**rec, "drop_reason": reason})
            continue
        rec = {**rec, **label(rec)}
        rec["relevance"] = reason
        (review if rec["confidence"] < MIN_CONFIDENCE else kept).append(rec)

    kept.sort(key=lambda r: (-(r["citations"] or 0), r["title"]))
    write_jsonl(DATA / "relevant.jsonl", kept)
    write_jsonl(DATA / "needs_review.jsonl", review)
    write_jsonl(DATA / "dropped.jsonl", dropped)

    print(f"\nkept={len(kept)}  needs_review={len(review)}  dropped={len(dropped)}")
    from collections import Counter
    print("\nprimary category distribution:")
    for cat, n in Counter(r["primary"] for r in kept).most_common():
        print(f"  {n:5d}  {cat}")
    print("\ntop drop reasons:")
    for reason, n in Counter(r["drop_reason"].split(":")[0] for r in dropped).most_common(8):
        print(f"  {n:5d}  {reason}")


if __name__ == "__main__":
    main()
