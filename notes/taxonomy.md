# Taxonomy of Speculative Decoding Research

This file is the **single source of truth** for the category schema. It is consumed by
`scripts/classify.py` (keyword rules), `scripts/build_readme.py` (section order and
headings) and mirrored by the section structure of the survey in `paper/`.

Category ids are stable, kebab-case, and **must not be renamed** once assigned — the
ids appear in `data/papers.yaml`, in the README anchors, and in the LaTeX labels.

---

## 0. The unifying abstraction

Every method in this corpus instantiates the same three-stage loop. We use this
decomposition as the top level of the taxonomy because it is what makes otherwise
unrelated-looking papers comparable.

Given a target model `p` (expensive, the one whose output distribution we care about)
and a context `x`:

1. **Draft.** A proposal mechanism `q` emits `γ` candidate continuations — a chain
   `(t₁ … t_γ)` or, more generally, a **token tree**. `q` may be a small model, the
   target model itself under a cheaper execution path, a retrieval index, or a set of
   auxiliary prediction heads.
2. **Verify.** The target model scores *all* candidate positions in **one** forward
   pass. This is the source of the speedup: LLM decoding is memory-bandwidth-bound, so
   scoring `γ+1` positions costs roughly the same wall-clock as scoring one.
3. **Accept.** An acceptance rule commits a prefix of the candidate and resamples at
   the first rejection. The rule determines whether the method is
   **distribution-preserving** (lossless) or **relaxed** (lossy but faster).

The central quantity is the **expected accepted length** `E[τ]` (also called block
efficiency). The idealised speedup is

```
speedup  =  E[τ]  /  (1 + γ·c)
```

where `c` is the cost of one draft step relative to one target step. Every axis of the
taxonomy below is, ultimately, an attempt to move one of these three terms:
raise `E[τ]`, lower `c`, or lower the number of wasted draft steps `γ − τ`.

---

## A. `drafting` — Where do proposals come from?

The most active axis. Determines `c` and, jointly with training, `E[τ]`.

| id | Name | Idea | Representative work |
|----|------|------|---------------------|
| `draft-independent` | Independent draft model | A separate, smaller LM from the same family/tokenizer proposes tokens. | Leviathan et al.; Chen et al. (speculative sampling) |
| `draft-self` | Self-drafting / parameter sharing | The target model drafts for itself via a cheaper execution path: layer skipping, early exit, Jacobi iteration. | Draft&Verify, LayerSkip, Lookahead Decoding, SWIFT |
| `draft-heads` | Auxiliary prediction heads | Lightweight heads on the target's last hidden state predict several future tokens; feature-level autoregression. | Medusa, EAGLE-1/2/3, Hydra, ReDrafter |
| `draft-retrieval` | Retrieval / n-gram / model-free | Proposals copied from the prompt, a datastore, or an n-gram model. Zero draft FLOPs, zero training. | LLMA, REST, Prompt Lookup, SAM-Decoding, Token Recycling |
| `draft-mtp` | Multi-token prediction objectives | The model is *pretrained* to emit several tokens per step, making it its own drafter. | Blockwise Parallel Decoding, MTP, DeepSeek-V3 MTP |
| `draft-cascade` | Cascades & hierarchies | More than two model tiers; drafters that themselves speculate. | Staged Speculative, Cascade Speculative Drafting |

## B. `verification` — What gets committed?

| id | Name | Idea | Representative work |
|----|------|------|---------------------|
| `verify-lossless` | Distribution-preserving acceptance | Modified rejection sampling; provably identical to sampling from `p`. | Leviathan et al.; Chen et al. |
| `verify-tree` | Token-tree verification | Verify many candidate branches at once under a block-causal ("tree") attention mask; tree shape becomes a design variable. | SpecInfer, Medusa, EAGLE-2, Sequoia |
| `verify-relaxed` | Relaxed / lossy acceptance | Trade exactness for throughput: typical acceptance, tolerance thresholds, learned judges. | Medusa typical acceptance, BiLD, Judge Decoding |
| `verify-multidraft` | Multi-draft & optimal acceptance | Several independent drafts per step; the optimal rule is an optimal-transport problem. | Multi-draft speculative sampling, SpecTr |

## C. `training` — Making the drafter agree with the target

Acceptance rate is an *alignment* metric, not an accuracy metric — this is why plain
off-the-shelf small models under-perform purpose-trained drafters.

| id | Name |
|----|------|
| `train-distill` | Knowledge distillation of drafters (DistillSpec, and the EAGLE/Medusa training recipes) |
| `train-online` | Online / test-time adaptation to the live query distribution (Online Speculative Decoding) |
| `train-arch` | Drafter architecture design & search, capacity/latency trade-off |

## D. `systems` — Serving, batching, hardware

The axis most often missed by algorithm papers, and where most deployment surprises live.

| id | Name | Key tension |
|----|------|-------------|
| `sys-batching` | Batching & scheduling | Speculation spends FLOPs to buy latency. At large batch sizes serving is already compute-bound, so the gain shrinks and can invert. Adaptive `γ` is the fix. |
| `sys-distributed` | Distributed / pipelined / disaggregated serving | Overlapping draft and verify across devices. |
| `sys-memory` | KV cache, offloading, quantization | SD interacts with every other memory optimisation, sometimes multiplicatively. |
| `sys-edge` | On-device & edge | Small memory budget makes the memory-bound argument even stronger. |
| `sys-impl` | Production implementations | vLLM, TensorRT-LLM, SGLang, llama.cpp, HF assisted generation. |

## E. `applications` — Beyond plain text decoding

| id | Name |
|----|------|
| `app-longcontext` | Long context (SD becomes attractive *again* at long sequence + large batch: TriForce, MagicDec) |
| `app-multimodal` | Vision-language, video, speech/TTS/ASR |
| `app-reasoning` | Reasoning, chain-of-thought, test-time compute |
| `app-agents` | Agents, tool use, structured/constrained output |
| `app-rag` | Retrieval-augmented generation workloads |
| `app-diffusion` | Diffusion LLMs and non-autoregressive generation |
| `app-moe` | Mixture-of-Experts targets |
| `app-domain` | Domain-specific: translation, code, biomedical, recommendation |

## F. `theory` — Analysis, limits, evaluation

| id | Name |
|----|------|
| `theory-analysis` | Speedup models, optimal draft length `γ`, acceptance-length bounds |
| `theory-optimal` | Optimality results (optimal transport, information-theoretic limits) |
| `eval-benchmark` | Benchmarks and measurement methodology (Spec-Bench); wall-clock vs. block-efficiency pitfalls |
| `survey` | Prior surveys and position papers |

---

## Cross-cutting labels (not mutually exclusive)

Applied *in addition* to the primary category:

- `lossless` — proves or claims exact distribution preservation
- `training-free` — no drafter training required
- `tree` — uses tree-structured candidates
- `adaptive` — adapts `γ`, tree shape, or drafter at run time
- `open-source` — has a public implementation

## Classification policy

- Every paper gets **exactly one** `primary` category (used for README section placement
  and for the taxonomy figure) and any number of `secondary` categories.
- When a paper spans axes (common — e.g. EAGLE-2 is both `draft-heads` and
  `verify-tree`), the primary is the axis carrying its **main claimed contribution**.
- `scripts/classify.py` proposes labels by keyword rules and writes a confidence score;
  anything below threshold lands in `data/needs_review.jsonl` for manual triage. Rules
  are a *first pass*, never the final word — `data/papers.yaml` is hand-editable and
  always wins.

## Editorial reading guide (orthogonal to taxonomy)

Taxonomy placement and reading priority are deliberately separate. A paper may have
one primary category yet be recommended in several branches through `reading_for`.
Likewise, `landmark: true` records historical impact but does not automatically make a
paper the best pedagogical entry point.

- ⭐ — the first recommended entry point when a branch has no core paper.
- ⭐⭐ (`reading: core`) — must-read work on the short chronological timeline.
- ⭐⭐⭐ — subsequent `reading: recommended` papers: useful add-ons and follow-ups.
- `first_public` — date of the first public version, used only for chronological
  ordering; it must not be replaced by a later venue publication date.

These fields are hand-curated in `data/seed.yaml`. Citation counts and the automated
classifier never assign reading priority.
