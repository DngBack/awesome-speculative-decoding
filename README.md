# Awesome Speculative Decoding [![Awesome](https://awesome.re/badge.svg)](https://awesome.re)

> A curated, **data-driven** reading list on speculative decoding for large language models —
> the draft-then-verify family of methods that accelerates autoregressive generation without
> (necessarily) changing what the model would have said.

**745 papers** (2018–2026), 52 hand-annotated. The corpus is harvested
programmatically from OpenAlex, filtered for relevance, and classified against the taxonomy in
[notes/taxonomy.md](notes/taxonomy.md) — so it is reproducible and re-runnable rather than a
snapshot of one person's reading. This list is the companion artifact to a survey paper;
the LaTeX source lives in [paper/](paper/).

⭐ **Start here** · ⭐⭐ **Must read** · ⭐⭐⭐ **Add-on** · ◆ historical landmark

---

## The one-paragraph version

Autoregressive decoding is **memory-bandwidth-bound**: generating one token requires streaming
every weight of the model through the memory hierarchy, so the arithmetic units sit mostly idle.
Scoring *many* tokens in one forward pass costs almost the same wall-clock time as scoring one.
Speculative decoding exploits exactly this: a cheap **drafter** guesses the next few tokens, the
expensive **target** model verifies them all in a single pass, and an **acceptance rule** commits
the longest correct prefix. With the rejection-sampling rule of Leviathan et al. and Chen et al.,
the committed text is distributed *identically* to ordinary sampling from the target — the speedup
is free of quality cost. Research since then has been a search along three axes: making drafts
cheaper, making them more likely to be accepted, and making the whole thing survive contact with
a real batched serving system.

## Contents

- [Reading Guide & Timeline](#reading-guide--timeline)
- [Foundations & Surveys](#foundations--surveys)
  - [Surveys & Position Papers](#surveys--position-papers) (18)
  - [Lossless Acceptance](#lossless-acceptance) (34)
- [Drafting: Where Proposals Come From](#drafting-where-proposals-come-from)
  - [Independent Draft Models](#independent-draft-models) (120)
  - [Self-Drafting](#self-drafting) (37)
  - [Auxiliary Prediction Heads](#auxiliary-prediction-heads) (52)
  - [Retrieval, N-gram & Model-Free](#retrieval-n-gram--model-free) (22)
  - [Multi-Token Prediction Objectives](#multi-token-prediction-objectives) (27)
  - [Cascades & Hierarchies](#cascades--hierarchies) (7)
- [Verification: What Gets Committed](#verification-what-gets-committed)
  - [Token-Tree Verification](#token-tree-verification) (36)
  - [Relaxed & Lossy Acceptance](#relaxed--lossy-acceptance) (12)
  - [Multi-Draft & Optimal Acceptance](#multi-draft--optimal-acceptance) (5)
- [Training & Aligning Drafters](#training--aligning-drafters)
  - [Distillation](#distillation) (19)
  - [Online & Test-Time Adaptation](#online--test-time-adaptation) (5)
  - [Drafter Architecture](#drafter-architecture) (1)
- [Systems, Serving & Hardware](#systems-serving--hardware)
  - [Batching, Scheduling & Throughput](#batching-scheduling--throughput) (121)
  - [Distributed & Pipelined Serving](#distributed--pipelined-serving) (13)
  - [KV Cache, Offloading & Quantization](#kv-cache-offloading--quantization) (42)
  - [On-Device & Edge](#on-device--edge) (36)
  - [Production Implementations](#production-implementations) (10)
- [Applications & Modalities](#applications--modalities)
  - [Long Context](#long-context) (9)
  - [Multimodal, Speech & Video](#multimodal-speech--video) (36)
  - [Reasoning & Test-Time Compute](#reasoning--test-time-compute) (40)
  - [Agents, Tool Use & Structured Output](#agents-tool-use--structured-output) (6)
  - [Retrieval-Augmented Generation](#retrieval-augmented-generation) (2)
  - [Diffusion & Non-Autoregressive Models](#diffusion--non-autoregressive-models) (12)
  - [Mixture-of-Experts Targets](#mixture-of-experts-targets) (4)
  - [Domain-Specific Applications](#domain-specific-applications) (3)
- [Theory & Evaluation](#theory--evaluation)
  - [Speedup Models & Analysis](#speedup-models--analysis) (5)
  - [Optimality & Limits](#optimality--limits) (3)
  - [Benchmarks & Measurement](#benchmarks--measurement) (8)
- [Statistics](#statistics)
- [Contributing](#contributing)

---

## Reading Guide & Timeline

Follow the must-read line from left to right, then use the short picks inside each category.

**⭐⭐ Must-read timeline, by first public appearance:**

**2018-11** [Blockwise](https://arxiv.org/abs/1811.03115) → **2022-03** [SpecDec](https://arxiv.org/abs/2203.16487) → **2022-11** [Exact SD](https://arxiv.org/abs/2211.17192) → **2023-05** [SpecInfer](https://arxiv.org/abs/2305.09781) → **2023-09** [Draft & Verify](https://arxiv.org/abs/2309.08168) → **2023-10** [DistillSpec](https://arxiv.org/abs/2310.08461) → **2023-10** [Batching × SD](https://arxiv.org/abs/2310.18813) → **2023-11** [REST](https://arxiv.org/abs/2311.08252) → **2024-01** [Medusa](https://arxiv.org/abs/2401.10774) → **2024-01** [EAGLE](https://arxiv.org/abs/2401.15077) → **2024-04** [TriForce](https://arxiv.org/abs/2404.11912) → **2024-04** [MTP](https://arxiv.org/abs/2404.19737)

---

## Foundations & Surveys

### Surveys & Position Papers

*Prior overviews of the field.*

> **Reading picks**
>
> - ⭐ [Unlocking Efficiency in Large Language Model Inference: A Comprehensive Survey of Speculative Decoding](https://arxiv.org/abs/2401.07851)

**More papers in this category**

- [Beyond the Speculative Game: A Survey of Speculative Execution in Large Language Models](https://arxiv.org/abs/2404.14897) — *2024 · arXiv*
- [Efficient Inference for Edge Large Language Models: A Survey](https://doi.org/10.26599/tst.2025.9010166) — *2025 · Tsinghua Science & Technology*
- [Collaborative Inference and Learning between Edge SLMs and Cloud LLMs: A Survey of Algorithms, Execution, and Open Challenges](https://arxiv.org/abs/2507.16731) — *2025 · arXiv* `adaptive`
- [A Comparative Survey of Inference Acceleration for DLLMs against AR-LLMs: No Free Lunch](https://doi.org/10.20944/preprints202605.0776.v1) — *2026 · Preprints.org*
- [A Comprehensive Survey of Accelerated Generation Techniques in Large Language Models](https://arxiv.org/abs/2405.13019) — *2024 · arXiv*
- [Accelerating Inference in Diffusion Large Language Models: A Survey](https://doi.org/10.36227/techrxiv.177102145.58136415/v1) — *2026* `adaptive`
- [Adaptive Computation in the LLM Era : A Unified Survey of Routing, Cascades, and Test-Time Scaling](https://doi.org/10.33774/coe-2026-6fbrv) — *2026* `adaptive`
- [Benchmarking the Energy Savings with Speculative Decoding Strategies](https://arxiv.org/abs/2602.09113) — *2026 · Open MIND*
- [Closer Look at Efficient Inference Methods: A Survey of Speculative Decoding](https://arxiv.org/abs/2411.13157) — *2024 · arXiv*
- [DESIGNING HIGH-LOAD SYSTEMS WITH LARGE LANGUAGE MODELS UNDER INFERENCE](https://arxiv.org/abs/9976.2025) — *2025 · SOFT MEASUREMENTS AND COMPUTING* `adaptive`
- [From Tensor Buffer to Distributed Memory Hierarchy: A Survey of KV Cache Management for LLM Serving](https://arxiv.org/abs/2607.02574) — *2026 · arXiv*
- [I/o for LLM inference: a survey of storage and memory bottlenecks](https://doi.org/10.1007/s10462-026-11651-1) — *2026 · Artificial Intelligence Review*
- [Impact of Sequence Length Divergence on Speculative Decoding Efficiency with Fine-Tuned vs. Generic Drafters](https://doi.org/10.5281/zenodo.20636502) — *2026 · Zenodo (CERN European Organization for ...*
- [Minimizing Response Latency in LLM-Based Agent Systems: A Comprehensive Survey](https://doi.org/10.1109/access.2026.3664226) — *2026 · IEEE Access* `adaptive`
- [Mitigating Disparate Speed-Up Rates in Speculative Decoding for Multitask Models via Drafter Fine-Tuning](https://doi.org/10.5281/zenodo.20636458) — *2026 · Zenodo (CERN European Organization for ...*
- [Semantic Similarity of Fine-Tuning Data and Speculative Decoding Degradation in Qwen2.5 Multitask Instruction-Following](https://doi.org/10.5281/zenodo.20636506) — *2026 · Zenodo (CERN European Organization for ...*
- [Speculative Decoding and Beyond: An In-Depth Survey of Techniques](https://arxiv.org/abs/2502.19732) — *2025 · arXiv*

### Lossless Acceptance

*The rejection-sampling rule that makes speculation exact, and its analyses.*

> **Reading picks**
>
> - ⭐⭐ [Fast Inference from Transformers via Speculative Decoding](https://arxiv.org/abs/2211.17192)
> - ⭐⭐⭐ [Accelerating Large Language Model Decoding with Speculative Sampling](https://arxiv.org/abs/2302.01318)

**More papers in this category**

- [Speculative Decoding via Early-exiting for Faster LLM Inference with Thompson Sampling Control Mechanism](https://arxiv.org/abs/2406.03853) — *2024 · arXiv* `lossless`
- [BiTA: Bi-directional tuning for lossless acceleration in large language models](https://arxiv.org/abs/2401.12522) — *2024 · Expert Systems with Applications* `lossless` `tree`
- [Efficient Inference for Large Language Model-based Generative Recommendation](https://arxiv.org/abs/2410.05165) — *2024 · arXiv* `lossless`
- [Chimera: A Lossless Decoding Method for Accelerating Large Language Models Inference by Fusing all Tokens](https://arxiv.org/abs/2402.15758) — *2024 · arXiv* `lossless`
- [Generation Meets Verification: Accelerating Large Language Model Inference with Smart Parallel Auto-Correct Decoding](https://arxiv.org/abs/2402.11809) — *2024 · arXiv* `lossless`
- [Lossless Acceleration of Large Language Model via Adaptive N-gram Parallel Decoding](https://arxiv.org/abs/2404.08698) — *2024 · arXiv* `lossless` `training-free` `adaptive`
- [Scaling LLM Speculative Decoding: Non-Autoregressive Forecasting in Large-Batch Scenarios](https://arxiv.org/abs/2511.20340) — *2025 · Proceedings of the AAAI Conference on A...* `lossless` `tree`
- [A Practical Investigation of Training-free Relaxed Speculative Decoding](https://arxiv.org/abs/2607.08690) — *2026 · arXiv* `lossless` `training-free`
- [Accelerating LLM Inference with Lossless Speculative Decoding Algorithms for Heterogeneous Vocabularies](https://arxiv.org/abs/2502.05202) — *2025 · arXiv* `lossless`
- [AdaEAGLE: Optimizing Speculative Decoding via Explicit Modeling of Adaptive Draft Structures](https://arxiv.org/abs/2412.18910) — *2024 · arXiv* `lossless` `adaptive`
- [Amortized Computation: A Theory of Inference, Search, and Policy Improvement](https://doi.org/10.5281/zenodo.20467097) — *2026 · Zenodo (CERN European Organization for ...* `lossless` `adaptive`
- [Block Verification Accelerates Speculative Decoding](https://arxiv.org/abs/2403.10444) — *2024 · arXiv* `lossless`
- [Boosting Lossless Speculative Decoding via Feature Sampling and Partial Alignment Distillation](https://arxiv.org/abs/2408.15562) — *2024 · arXiv* `lossless`
- [Distributed Generative Inference of LLM at Internet Scales with Multi-Dimensional Communication Optimization](https://arxiv.org/abs/2604.21072) — *2026 · arXiv* `lossless` `adaptive`
- [Distributed Speculative Inference (DSI): Speculation Parallelism for Provably Faster Lossless Language Model Inference](https://arxiv.org/abs/2405.14105) — *2024 · arXiv* `lossless`
- [EasySpec: Layer-Parallel Speculative Decoding for Efficient Multi-GPU Utilization](https://arxiv.org/abs/2502.02493) — *2025 · arXiv* `lossless` `training-free`
- [FREE: Uncertainty-Aware Autoregression for Parallel Diffusion Transformers](https://arxiv.org/abs/2511.20390) — *2025 · arXiv* `lossless`
- [From Quarter to All: Accelerating Speculative LLM Decoding via Floating-Point Exponent Remapping and Parameter Sharing](https://arxiv.org/abs/2510.18525) — *2025 · arXiv* `lossless`
- [HSD: Training-Free Acceleration for Document Parsing Vision-Language Models with Hierarchical Speculative Decoding](https://arxiv.org/abs/2602.12957) — *2026 · Open MIND* `lossless` `training-free`
- [Lossless Acceleration of Large Language Models with Hierarchical Drafting based on Temporal Locality in Speculative Decoding](https://arxiv.org/abs/2502.05609) — *2025 · arXiv* `lossless`
- [Lossless but Not Free: An Empirical Anatomy of Speculative Decoding on Consumer Hardware](https://arxiv.org/abs/2607.17283) — *2026 · arXiv* `lossless`
- [Multi-Token Residual Prediction](https://arxiv.org/abs/2605.18817) — *2026 · arXiv* `lossless` `adaptive`
- [Overcoming Joint Intractability with Lossless Hierarchical Speculative Decoding](https://arxiv.org/abs/2601.05724) — *2026 · arXiv* `lossless`
- [ParallelVLM: Lossless Video-LLM Acceleration with Visual Alignment Aware Parallel Speculative Decoding](https://arxiv.org/abs/2603.19610) — *2026 · arXiv* `lossless` `training-free`
- [READER: Retrieval-Assisted Drafter for Efficient LLM Inference](https://arxiv.org/abs/2508.09072) — *2025 · arXiv* `lossless`
- [Sparse-to-Dense: A Free Lunch for Lossless Acceleration of Video Understanding in LLMs](https://arxiv.org/abs/2505.19155) — *2025 · arXiv* `lossless` `training-free`
- [TAPS: Target-Aware Prefix Tree Selection for Diffusion-Drafted Speculative Decoding](https://arxiv.org/abs/2606.00487) — *2026 · arXiv* `lossless` `tree`
- [TS-DP: Reinforcement Speculative Decoding For Temporal Adaptive Diffusion Policy Acceleration](https://arxiv.org/abs/2512.15773) — *2025 · arXiv* `lossless` `adaptive`
- [TokenSwift: Lossless Acceleration of Ultra Long Sequence Generation](https://arxiv.org/abs/2502.18890) — *2025 · arXiv* `lossless` `adaptive`
- [Towards Better & Faster Autoregressive Image Generation: From the Perspective of Entropy](https://arxiv.org/abs/2510.09012) — *2025 · arXiv* `lossless` `adaptive`
- [UniSpec: Training-Free Speculative Decoding for Robust LLM Acceleration Across Languages and Hardware](https://doi.org/10.18653/v1/2026.acl-long.285) — *2026 · Underline Science Inc.* `lossless` `training-free`
- [UniVer: A Unified Perspective for Multi-step and Multi-draft Speculative Decoding](https://arxiv.org/abs/2605.04543) — *2026 · arXiv* `lossless` `tree` `adaptive`

## Drafting: Where Proposals Come From

### Independent Draft Models

*A separate smaller model proposes; the classic two-model setup.*

> **Reading picks**
>
> - ⭐⭐ [Speculative Decoding: Exploiting Speculative Execution for Accelerating Seq2seq Generation](https://arxiv.org/abs/2203.16487)

**More papers in this category**

- [Distributed Adaptive Speculative Decoding: Accelerating Large Language Model Inference With Context-Aware Draft Selection](https://doi.org/10.1109/isdfs69419.2026.11459120) — *2026* `adaptive`
- [SW-SpeedDLM: Sliding Window Speculative Decoding for Diffusion Language Models Under Long Context Constraints](https://doi.org/10.3390/math14122137) — *2026 · Mathematics*
- [FlexSpec: Frozen Drafts Meet Evolving Targets in Edge-Cloud Collaborative LLM Speculative Decoding](https://arxiv.org/abs/2601.00644) — *2026 · IEEE Transactions on Mobile Computing* `adaptive`
- [RASD: Retrieval-Augmented Speculative Decoding](https://arxiv.org/abs/2503.03434) — *2025 · arXiv*
- [Dovetail: A CPU/GPU Heterogeneous Speculative Decoding for LLM inference](https://arxiv.org/abs/2412.18934) — *2024 · Open MIND* `lossless` `adaptive`
- [Hierarchical Speculative Decoding with Dynamic Window](https://doi.org/10.18653/v1/2025.findings-naacl.462) — *2025* `adaptive`
- [SpecDec++: Boosting Speculative Decoding via Adaptive Candidate Lengths](https://arxiv.org/abs/2405.19715) — *2024 · arXiv* `adaptive`
- [Towards Fast Multilingual LLM Inference: Speculative Decoding and Specialized Drafters](https://arxiv.org/abs/2406.16758) — *2024 · arXiv*
- [Accelerating Autoregressive Speech Synthesis Inference With Speech Speculative Decoding](https://arxiv.org/abs/2505.15380) — *2025 · arXiv*
- [Draft Model Knows When to Stop: Self-Verification Speculative Decoding for Long-Form Generation](https://arxiv.org/abs/2411.18462) — *2024 · Open MIND* `training-free` `adaptive`
- [SpecVLM: Enhancing Speculative Decoding of Video LLMs via Verifier-Guided Token Pruning](https://arxiv.org/abs/2508.16201) — *2025 · Open MIND* `training-free`
- [SpecBranch: Speculative Decoding via Hybrid Drafting and Rollback-Aware Branch Parallelism](https://arxiv.org/abs/2506.01979) — *2025 · arXiv* `adaptive`
- [Speculative Verification: Exploiting Information Gain for Speculative Decoding](https://doi.org/10.18653/v1/2026.findings-acl.1809) — *2026 · Underline Science Inc.*
- [3-Model Speculative Decoding](https://arxiv.org/abs/2510.12966) — *2025 · arXiv*
- [A 28nm Speculative-Decoding LLM Processor Achieving 105-to-685µs/Token Latency for Billion-Parameter Models](https://doi.org/10.1109/isscc49663.2026.11408953) — *2026*
- [A Drop-In Solution for On-the-Fly Adaptation of Speculative Decoding in Large Language Models](https://doi.org/10.18653/v1/2025.acl-long.482) — *2025* `adaptive`
- [AASD: Accelerate Inference by Aligning Speculative Decoding in Multimodal Large Language Models](https://figshare.com/articles/conference_contribution/AASD_Accelerate_Inference_by_Aligning_Speculative_Decoding_in_Multimodal_Large_Language_Models/30397582) — *2025*
- [Accelerated Diffusion Models via Speculative Sampling](https://arxiv.org/abs/2501.05370) — *2025 · arXiv*
- [Accelerated Test-Time Scaling with Model-Free Speculative Sampling](https://arxiv.org/abs/2506.04708) — *2025 · Open MIND* `training-free` `adaptive`
- [Accelerating Greedy Coordinate Gradient and General Prompt Optimization via Probe Sampling](https://arxiv.org/abs/2403.01251) — *2024 · arXiv*
- [Accelerating RL Post-Training Rollouts via System-Integrated Speculative Decoding](https://arxiv.org/abs/2604.26779) — *2026 · arXiv* `lossless`
- [Accelerating Speculative Decoding with Block Diffusion Draft Trees](https://arxiv.org/abs/2604.12989) — *2026 · arXiv* `tree`
- [Accelerating inference in genomic and proteomic foundation models via speculative decoding](https://doi.org/10.64898/2026.01.13.699044) — *2026 · bioRxiv (Cold Spring Harbor Laboratory)*
- [Acceptance-Guided Adaptive Speculative Decoding for Efficient Large Language Model Inference](https://doi.org/10.1109/icassp55912.2026.11463423) — *2026* `adaptive`
- [Accepted Prefixes Are Not All You Need: A Negative Result on PEFT-Based Block-Diffusion Drafting](https://arxiv.org/abs/2607.12422) — *2026 · arXiv*
- [AdaEDL: Early Draft Stopping for Speculative Decoding of Large Language Models via an Entropy-based Lower Bound on Token Acceptance Probability](https://arxiv.org/abs/2410.18351) — *2024 · arXiv* `training-free` `adaptive`
- [AdaFlash: Adaptive Speculative Decoding via On-Policy Distilled Diffusion Drafters](https://arxiv.org/abs/2607.19223) — *2026 · arXiv* `adaptive`
- [AdaSD: Adaptive Speculative Decoding for Efficient Language Model Inference](https://arxiv.org/abs/2512.11280) — *2025 · arXiv* `adaptive`
- [AdaSPEC: Selective Knowledge Distillation for Efficient Speculative Decoders](https://arxiv.org/abs/2510.19779) — *2025 · arXiv*
- [Arbitrage: Efficient Reasoning via Advantage-Aware Speculation](https://arxiv.org/abs/2512.05033) — *2025 · arXiv*
- [Balancing Coverage and Draft Latency in Vocabulary Trimming for Faster Speculative Decoding](https://arxiv.org/abs/2603.05210) — *2026 · Open MIND*
- [Beyond the Target: From Imitation to Collaboration in Speculative Decoding](https://arxiv.org/abs/2605.24793) — *2026 · arXiv*
- [BlockPilot: Instance-Adaptive Policy Learning for Diffusion-based Speculative Decoding](https://arxiv.org/abs/2606.31315) — *2026 · arXiv* `lossless` `training-free` `adaptive`
- [CARD: A cache-assisted parallel speculative decoding framework via query-and-correct paradigm for accelerating LLM inference](https://arxiv.org/abs/2508.04462) — *2026 · High-Confidence Computing*
- [ConFu: Contemplate the Future for Better Speculative Sampling](https://arxiv.org/abs/2603.08899) — *2026 · arXiv* `adaptive`
- [ConfSpec: Efficient Step-Level Speculative Reasoning via Confidence-Gated Verification](https://arxiv.org/abs/2602.18447) — *2026 · Open MIND*
- [Context-Aware Assistant Selection for Improved Inference Acceleration with Large Language Models](https://arxiv.org/abs/2408.08470) — *2024 · arXiv*
- [Cross-Family Speculative Decoding for Polish Language Models on Apple~Silicon: An Empirical Evaluation of Bielik~11B with UAG-Extended MLX-LM](https://arxiv.org/abs/2604.16368) — *2026 · arXiv*
- [Cross-Family Speculative Prefill: Training-Free Long-Context Compression with Small Draft Models](https://arxiv.org/abs/2603.02631) — *2026 · arXiv* `training-free`
- [DART: Diffusion-Inspired Speculative Decoding for Fast LLM Inference](https://arxiv.org/abs/2601.19278) — *2026 · Open MIND* `lossless`
- *… and 79 more in [`data/papers.yaml`](data/papers.yaml) under `primary: draft-independent`.*

### Self-Drafting

*The target model drafts for itself via early exit, layer skipping, or Jacobi iteration.*

> **Reading picks**
>
> - ⭐⭐ [Draft& Verify: Lossless Large Language Model Acceleration via Self-Speculative Decoding](https://arxiv.org/abs/2309.08168)
> - ⭐⭐⭐ [Break the Sequential Dependency of LLM Inference Using Lookahead Decoding](https://arxiv.org/abs/2402.02057)
> - ⭐⭐⭐ [LayerSkip: Enabling Early Exit Inference and Self-Speculative Decoding](https://arxiv.org/abs/2404.16710)

**More papers in this category**

- [CLLMs: Consistency Large Language Models](https://arxiv.org/abs/2403.00835) — *2024 · arXiv*
- [Kangaroo: Lossless Self-Speculative Decoding via Double Early Exiting](https://arxiv.org/abs/2404.18911) — *2024 · arXiv* `lossless`
- [SWIFT: On-the-Fly Self-Speculative Decoding for LLM Inference Acceleration](https://arxiv.org/abs/2410.06916) — *2024 · arXiv* `training-free` `adaptive`
- [KNN-SSD: Enabling Dynamic Self-Speculative Decoding via Nearest Neighbor Layer Set Optimization](https://arxiv.org/abs/2505.16162) — *2025 · Underline Science Inc.* `adaptive`
- [S3D: A Simple and Cost-Effective Self-Speculative Decoding Scheme for Low-Memory GPUs](https://arxiv.org/abs/2405.20314) — *2024 · arXiv*
- [CLaSp: In-Context Layer Skip for Self-Speculative Decoding](https://arxiv.org/abs/2505.24196) — *2025 · arXiv* `training-free` `adaptive`
- [Draft on the Fly: Adaptive Self-Speculative Decoding using Cosine Similarity](https://arxiv.org/abs/2410.01028) — *2024 · arXiv* `training-free` `adaptive`
- [Kangaroo: Lossless Self-Speculative Decoding for Accelerating LLMs via Double Early Exiting](https://doi.org/10.52202/079017-0381) — *2024* `lossless`
- [Accelerating Large Language Model Inference with Self-Supervised Early Exits](https://arxiv.org/abs/2407.21082) — *2024 · arXiv* `adaptive`
- [Accelerating Speculative Diffusions via Block Verification](https://arxiv.org/abs/2606.13426) — *2026 · arXiv* `training-free`
- [Cassandra: Enabling Reasoning LLMs at Edge via Self-Speculative Decoding](https://arxiv.org/abs/2605.26558) — *2026 · arXiv* `lossless` `training-free`
- [Component-Aware Self-Speculative Decoding in Hybrid Language Models](https://arxiv.org/abs/2605.01106) — *2026 · arXiv*
- [ConfLayers: Adaptive Confidence-based Layer Skipping for Self-Speculative Decoding](https://arxiv.org/abs/2604.14612) — *2026 · arXiv* `training-free` `adaptive`
- [DEL: Context-Aware Dynamic Exit Layer for Efficient Self-Speculative Decoding](https://arxiv.org/abs/2504.05598) — *2025 · arXiv* `training-free` `adaptive`
- [Experience-Driven Dynamic Exits for LLMs with Reinforcement Learning](https://arxiv.org/abs/2606.03113) — *2026 · arXiv* `adaptive`
- [Fast SceneScript: Fast and Accurate Language-Based 3D Scene Understanding via Multi-Token Prediction](https://arxiv.org/abs/2512.05597) — *2025 · arXiv*
- [FastVLM: Self-Speculative Decoding for Fast Vision-Language Model Inference](https://doi.org/10.18653/v1/2025.ijcnlp-long.64) — *2025 · Open MIND*
- [Faster Language Models with Better Multi-Token Prediction Using Tensor Decomposition](https://arxiv.org/abs/2410.17765) — *2024 · arXiv*
- [FractalLLM: Lossless Self-Speculative Decoding with Layer Embedded Self-Compression](https://doi.org/10.18653/v1/2025.findings-emnlp.1286) — *2025* `lossless`
- [Gearbx: Entropy-Routed Dynamic Quantization for LLM Inference](https://doi.org/10.5281/zenodo.21385978) — *2026 · Zenodo (CERN European Organization for ...* `adaptive`
- [M2R2: Mixture of Multi-Rate Residuals for Efficient Transformer Inference](https://arxiv.org/abs/2502.02040) — *2025 · arXiv*
- [MTEDS: Memory and Time Efficient Speculative Decoding with Dynamic Sparsity and Bypass Scheduling](https://doi.org/10.1109/icassp55912.2026.11465010) — *2026* `adaptive`
- [Next-Latent Prediction Transformers Learn Compact World Models](https://arxiv.org/abs/2511.05963) — *2025 · arXiv*
- [Pre-Training Curriculum for Multi-Token Prediction in Language Models](https://arxiv.org/abs/2505.22757) — *2025 · arXiv*
- [Quasar: Quantized Self-Speculative Acceleration for Rapid Inference via Memory-Efficient Verification](https://arxiv.org/abs/2603.01399) — *2026 · arXiv* `training-free`
- [RAD: Redundancy-Aware Distillation for Hybrid Models via Self-Speculative Decoding](https://arxiv.org/abs/2505.22135) — *2025 · arXiv*
- [S2D2: Fast Decoding for Diffusion LLMs via Training-Free Self-Speculation](https://arxiv.org/abs/2603.25702) — *2026 · arXiv* `training-free` `adaptive`
- [SNLP: Layer-Parallel Inference via Structured Newton Corrections](https://arxiv.org/abs/2605.17842) — *2026 · arXiv*
- [SPORK: Self-Speculative Forking to Accelerate Agentic LLM Inference](https://arxiv.org/abs/2607.03333) — *2026 · arXiv* `training-free`
- [Self Speculative Decoding for Diffusion Large Language Models](https://arxiv.org/abs/2510.04147) — *2025 · arXiv* `lossless`
- [Self-Speculative Decoding for On-device MoE Acceleration](https://doi.org/10.1145/3774904.3792218) — *2026* `lossless` `adaptive`
- [Self-Speculative Masked Diffusions](https://arxiv.org/abs/2510.03929) — *2025 · arXiv*
- [SpecBound: Adaptive Bounded Self-Speculation with Layer-wise Confidence Calibration](https://arxiv.org/abs/2604.12247) — *2026 · arXiv* `adaptive`
- [Unlocking the Edge deployment and ondevice acceleration of multi-LoRA enabled one-for-all foundational LLM](https://arxiv.org/abs/2604.18655) — *2026 · Underline Science Inc.* `tree` `adaptive`

### Auxiliary Prediction Heads

*Lightweight heads on the target's hidden states (Medusa, EAGLE, and descendants).*

> **Reading picks**
>
> - ⭐⭐ [Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads](https://arxiv.org/abs/2401.10774)
> - ⭐⭐ [EAGLE: Speculative Sampling Requires Rethinking Feature Uncertainty](https://arxiv.org/abs/2401.15077)
> - ⭐⭐⭐ [EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test](https://arxiv.org/abs/2503.01840)

**More papers in this category**

- [Falcon: Faster and Parallel Inference of Large Language Models Through Enhanced Semi-Autoregressive Drafting and Custom-Designed Decoding Tree](https://arxiv.org/abs/2412.12639) — *2024 · Proceedings of the AAAI Conference on A...* `lossless`
- [Hydra: Sequentially-Dependent Draft Heads for Medusa Decoding](https://arxiv.org/abs/2402.05109) — *2024 · arXiv*
- [Recurrent Drafter for Fast Speculative Decoding in Large Language Models](https://arxiv.org/abs/2403.09919) — *2024 · arXiv* `tree` `adaptive`
- [ResDecode: Accelerating Large Language Models Inference via Residual Decoding Heads](https://doi.org/10.26599/bdma.2024.9020074) — *2025 · Big Data Mining and Analytics*
- [AdaSpec: Adaptive Multilingual Speculative Decoding with Self-Synthesized Language-Aware Training and Vocabulary Simplification](https://doi.org/10.1609/aaai.v40i36.40307) — *2026 · Proceedings of the AAAI Conference on A...* `adaptive`
- [Dynamic Depth Decoding: Faster Speculative Decoding for LLMs](https://arxiv.org/abs/2409.00142) — *2024 · arXiv* `lossless` `tree` `adaptive`
- [A Markov Categorical Framework for Language Modeling](https://arxiv.org/abs/2507.19247) — *2025 · arXiv*
- [Acceleration Multiple Heads Decoding for LLM via Dynamic Tree Attention](https://arxiv.org/abs/2502.05947) — *2025 · arXiv* `tree` `adaptive`
- [Amphista: Bi-directional Multi-head Decoding for Accelerating LLM Inference](https://arxiv.org/abs/2406.13170) — *2024 · arXiv*
- [Boosting the Performance of Tree-Based Speculative Decoding of LLMs on FPGAs](https://doi.org/10.23919/date69613.2026.11539704) — *2026* `tree`
- [C2T: A Classifier-Based Tree Construction Method in Speculative Decoding](https://arxiv.org/abs/2502.13652) — *2025 · arXiv* `adaptive`
- [CORAL: Learning Consistent Representations across Multi-step Training with Lighter Speculative Drafter](https://arxiv.org/abs/2502.16880) — *2025 · arXiv*
- [Cerberus: Efficient Inference with Adaptive Parallel Decoding and Sequential Knowledge Enhancement](https://arxiv.org/abs/2410.13344) — *2024 · arXiv* `adaptive`
- [Clover: Regressive Lightweight Speculative Decoding with Sequential Knowledge](https://arxiv.org/abs/2405.00263) — *2024 · arXiv*
- [ComplianceNLP: Knowledge-Graph-Augmented RAG for Multi-Framework Regulatory Gap Detection](https://arxiv.org/abs/2604.23585) — *2026 · arXiv*
- [Cross-Attention Speculative Decoding](https://arxiv.org/abs/2505.24544) — *2025 · arXiv*
- [Draft Model Knows When to Stop: A Self-Verification Length Policy for Speculative Decoding](https://doi.org/10.32388/i3vw8j) — *2024 · Qeios* `training-free` `adaptive`
- [EAGLIZE: Improving Stability of Knowledge Distillation](https://doi.org/10.1109/iceic69189.2026.11386186) — *2026* `adaptive`
- [Efficient Speculative Decoding for Llama at Scale: Challenges and Solutions](https://arxiv.org/abs/2508.08192) — *2025 · arXiv* `tree`
- [EvoSpec: Evolving Speculative Decoding via Real-Time Vocabulary and Parameter Adaptation](https://arxiv.org/abs/2605.27390) — *2026 · arXiv* `adaptive`
- [FR-Spec: Accelerating Large-Vocabulary Language Models via Frequency-Ranked Speculative Sampling](https://arxiv.org/abs/2502.14856) — *2025 · arXiv*
- [Fail Fast, Win Big: Rethinking the Drafting Strategy in Speculative Decoding via Diffusion LLMs](https://arxiv.org/abs/2512.20573) — *2025 · Open MIND* `lossless`
- [FastEagle: Cascaded Drafting for Accelerating Speculative Decoding](https://arxiv.org/abs/2509.20416) — *2026 · arXiv* `lossless` `tree`
- [Gumiho: A Hybrid Architecture to Prioritize Early Tokens in Speculative Decoding](https://arxiv.org/abs/2503.10135) — *2025 · arXiv*
- [HeteroSpec: Leveraging Contextual Heterogeneity for Efficient Speculative Decoding](https://doi.org/10.48448/br3g-j424) — *2026 · Underline Science Inc.* `adaptive`
- [KOALA: Enhancing Speculative Decoding for LLM via Multi-Layer Draft Heads with Adversarial Learning](https://arxiv.org/abs/2408.08146) — *2024 · arXiv*
- [KVSpec: Efficient KV-Cache Reuse for Speculative Decoding](https://doi.org/10.1109/cbase67452.2025.11335478) — *2025*
- [Learning Harmonized Representations for Speculative Sampling](https://arxiv.org/abs/2408.15766) — *2024 · arXiv*
- [MARS: Enabling Autoregressive Models Multi-Token Generation](https://arxiv.org/abs/2604.07023) — *2026 · arXiv*
- [Mixture of Attentions For Speculative Decoding](https://arxiv.org/abs/2410.03804) — *2024 · arXiv*
- [MoE-Spec: Expert Budgeting for Efficient Speculative Decoding](https://arxiv.org/abs/2602.16052) — *2026 · Open MIND* `training-free`
- [NanoSpec: Accelerating Speculative Decoding using Minimalist In-Context Vocabularies](https://arxiv.org/abs/2605.26444) — *2026 · arXiv* `training-free`
- [Note on Martingale Theory and Applications](https://arxiv.org/abs/2602.05774) — *2026 · arXiv* `adaptive`
- [P-EAGLE: Parallel-Drafting EAGLE with Scalable Training](https://arxiv.org/abs/2602.01469) — *2026 · Open MIND*
- [PARD: Accelerating LLM Inference with Low-Cost PARallel Draft Model Adaptation](https://arxiv.org/abs/2504.18583) — *2025 · arXiv*
- [PLD+: Accelerating LLM Inference by Leveraging Language Model Artifacts](https://arxiv.org/abs/2412.01447) — *2024 · arXiv*
- [Pair-In, Pair-Out: Latent Multi-Token Prediction for Efficient LLMs](https://arxiv.org/abs/2605.27255) — *2026 · arXiv*
- [SlimSpec: Low-Rank Draft LM-Head for Accelerated Speculative Decoding](https://arxiv.org/abs/2605.10453) — *2026 · arXiv* `adaptive`
- [SpecBlock: Block-Iterative Speculative Decoding with Dynamic Tree Drafting](https://arxiv.org/abs/2605.07243) — *2026 · arXiv* `tree` `adaptive`
- [SpecLA: Efficient Speculative Decoding for Linear-Attention Models](https://arxiv.org/abs/2607.16673) — *2026 · arXiv*
- *… and 9 more in [`data/papers.yaml`](data/papers.yaml) under `primary: draft-heads`.*

### Retrieval, N-gram & Model-Free

*Proposals copied from the prompt or a datastore; no draft forward pass at all.*

> **Reading picks**
>
> - ⭐⭐ [REST: Retrieval-Based Speculative Decoding](https://arxiv.org/abs/2311.08252)
> - ⭐⭐⭐ [Inference with Reference: Lossless Acceleration of Large Language Models](https://arxiv.org/abs/2304.04487)

**More papers in this category**

- [Ouroboros: Generating Longer Drafts Phrase by Phrase for Faster Speculative Decoding](https://arxiv.org/abs/2402.13720) — *2024 · arXiv* `training-free`
- [SAM Decoding: Speculative Decoding via Suffix Automaton](https://arxiv.org/abs/2411.10666) — *2024 · arXiv* `lossless` `adaptive`
- [Turning Trash into Treasure: Accelerating Inference of Large Language Models with Token Recycling](https://arxiv.org/abs/2408.08696) — *2024 · arXiv* `lossless` `training-free` `tree`
- [Efficiency Unleashed: Inference Acceleration for LLM-based Recommender Systems with Speculative Decoding](https://arxiv.org/abs/2408.05676) — *2024 · arXiv* `lossless`
- [A-IO: Adaptive Inference Orchestration for Memory-Bound NPUs](https://arxiv.org/abs/2604.09752) — *2026 · arXiv* `adaptive`
- [AdaPLD: Adaptive Retrieval and Reuse for Efficient Model-Free Speculative Decoding](https://arxiv.org/abs/2606.05742) — *2026 · arXiv* `training-free` `adaptive`
- [Breaking Codebook Redundancy for Faster Autoregressive Image Generation with Retrieval-Augmented Speculative Decoding](https://doi.org/10.1109/icassp55912.2026.11461425) — *2026* `training-free`
- [CREST: Effectively Compacting a Datastore For Retrieval-Based Speculative Decoding](https://arxiv.org/abs/2408.04678) — *2024 · arXiv*
- [DReSD: Dense Retrieval for Speculative Decoding](https://doi.org/10.18653/v1/2025.findings-acl.1017) — *2025*
- [Draft Less, Retrieve More: Hybrid Tree Construction for Speculative Decoding](https://arxiv.org/abs/2605.20104) — *2026 · arXiv* `lossless` `training-free` `adaptive`
- [Faster In-Context Learning for LLMs via N-Gram Trie Speculative Decoding](https://doi.org/10.18653/v1/2025.emnlp-main.911) — *2025 · Open MIND*
- [Goose: Anisotropic Speculation Trees for Training-Free Speculative Decoding](https://arxiv.org/abs/2604.02047) — *2026 · arXiv* `lossless` `training-free` `adaptive`
- [LogitSpec: Accelerating Retrieval-based Speculative Decoding via Next Next Token Speculation](https://arxiv.org/abs/2507.01449) — *2026 · arXiv* `training-free`
- [RACER: Retrieval-Augmented Contextual Rapid Speculative Decoding](https://arxiv.org/abs/2604.14885) — *2026 · Underline Science Inc.* `training-free`
- [Retrieval-Based Speculative Decoding For Autoregressive Speech Synthesis](https://doi.org/10.1109/icassp55912.2026.11461456) — *2026* `training-free` `tree`
- [SENSE: Semantic Embedding Navigation with Soft-gated Evaluation for Retrieval-based Speculative Decoding](https://arxiv.org/abs/2606.00021) — *2026 · arXiv* `training-free`
- [SSSD: Simply-Scalable Speculative Decoding](https://arxiv.org/abs/2411.05894) — *2026 · Underline Science Inc.* `training-free`
- [Task-Centric Acceleration of Small-Language Models](https://arxiv.org/abs/2602.24174) — *2026 · Open MIND* `training-free` `adaptive`
- [ToolSpec: Accelerating Tool Calling via Schema-Aware and Retrieval-Augmented Speculative Decoding](https://arxiv.org/abs/2604.13519) — *2026 · arXiv* `training-free`
- [Well Begun is Half Done: Low-resource Preference Alignment by Weak-to-Strong Decoding](https://arxiv.org/abs/2506.07434) — *2025 · arXiv*

### Multi-Token Prediction Objectives

*Pretraining the model to emit several tokens per step.*

> **Reading picks**
>
> - ⭐⭐ [Blockwise Parallel Decoding for Deep Autoregressive Models](https://arxiv.org/abs/1811.03115)
> - ⭐⭐ [Better & Faster Large Language Models via Multi-token Prediction](https://arxiv.org/abs/2404.19737)
> - ⭐⭐⭐ [DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437)

**More papers in this category**

- [Accelerating Codec-based Speech Synthesis with Multi-Token Prediction and Speculative Decoding](https://arxiv.org/abs/2410.13839) — *2024 · arXiv*
- [MiMo-V2-Flash Technical Report](https://arxiv.org/abs/2601.02780) — *2026 · arXiv*
- [AI Model Spotlight: ** NVIDIA Nemotron 3 Super](https://myweirdprompts.com/episode/nvidia-nemotron-3-super) — *2026 · Open MIND* `adaptive`
- [Attention Drift: What Autoregressive Speculative Decoding Models Learn](https://arxiv.org/abs/2605.09992) — *2026 · arXiv*
- [Breaking Entropy Bounds: Accelerating RL Training via MTP with Rejection Sampling](https://arxiv.org/abs/2606.12370) — *2026 · arXiv*
- [DynaMo: Accelerating Language Model Inference with Dynamic Multi-Token Sampling](https://arxiv.org/abs/2405.00888) — *2024 · arXiv* `adaptive`
- [Efficient Training-Free Multi-Token Prediction via Embedding-Space Probing](https://arxiv.org/abs/2603.17942) — *2026 · arXiv* `lossless` `training-free` `tree` `adaptive`
- [Exploring and Improving Drafts in Blockwise Parallel Decoding](https://arxiv.org/abs/2404.09221) — *2024 · arXiv*
- [Fast and Expressive Multi-Byte Prediction with Probabilistic Circuits](https://arxiv.org/abs/2511.11346) — *2025 · arXiv*
- [FastMTP: Accelerating LLM Inference with Enhanced Multi-Token Prediction](https://arxiv.org/abs/2509.18362) — *2025 · arXiv* `lossless` `adaptive`
- [HPD-Parsing: Hierarchical Parallel Document Parsing](https://arxiv.org/abs/2607.18839) — *2026 · arXiv*
- [Llasa+: Free Lunch for Accelerated and Streaming Llama-Based Speech Synthesis](https://arxiv.org/abs/2508.06262) — *2025 · arXiv* `training-free`
- [MTP-RL: Acceleration of Reinforcement Learning Rollouts with Policy-Aligned Multi-Token Prediction](https://doi.org/10.18653/v1/2026.findings-acl.1871) — *2026 · Underline Science Inc.*
- [Multi-Token Prediction via Self-Distillation](https://arxiv.org/abs/2602.06019) — *2026 · Open MIND*
- [Nemotron 3 Super: Open, Efficient Mixture-of-Experts Hybrid Mamba-Transformer Model for Agentic Reasoning](https://arxiv.org/abs/2604.12374) — *2026 · arXiv*
- [Nemotron-Labs-Diffusion: A Tri-Mode Language Model Unifying Autoregressive, Diffusion, and Self-Speculation Decoding](https://arxiv.org/abs/2607.05722) — *2026 · arXiv*
- [P-MTP: Efficient Document Parsing via Multi-Token Prediction with Progressive Depth Scaling](https://arxiv.org/abs/2606.24447) — *2026 · arXiv* `adaptive`
- [Reinforcement Speculative Decoding for Fast Ranking](https://arxiv.org/abs/2505.20316) — *2025 · DR-NTU (Nanyang Technological University)*
- [SJD++: Improved Speculative Jacobi Decoding for Training-free Acceleration of Discrete Auto-regressive Text-to-Image Generation](https://arxiv.org/abs/2512.07503) — *2025 · IEEE Transactions on Pattern Analysis a...* `training-free`
- [Self-Distillation for Multi-Token Prediction](https://arxiv.org/abs/2603.23911) — *2026 · arXiv*
- [Speculative Pipeline Decoding: Higher-Accruacy and Zero-Bubble Speculation via Pipeline Parallelism](https://arxiv.org/abs/2605.30852) — *2026 · arXiv*
- [TextSeal: A Localized LLM Watermark for Provenance & Distillation Protection](https://arxiv.org/abs/2605.12456) — *2026 · arXiv*
- [Windowed-MTP: Removing the Full-Context Draft-KV Tax at Million-Token Context](https://arxiv.org/abs/2607.21535) — *2026 · arXiv* `lossless` `training-free`
- [Your LLM Knows the Future: Uncovering Its Multi-Token Prediction Potential](https://arxiv.org/abs/2507.11851) — *2025 · arXiv* `lossless`

### Cascades & Hierarchies

*Three or more tiers; drafters that themselves speculate.*

> **Reading picks**
>
> - ⭐ [Accelerating LLM Inference with Staged Speculative Decoding](https://arxiv.org/abs/2308.04623)

**More papers in this category**

- [Cascade Speculative Drafting for Even Faster LLM Inference](https://arxiv.org/abs/2312.11462) — *2023 · arXiv*
- [CASCADE: Context-Aware Relaxation for Speculative Image Decoding](https://arxiv.org/abs/2605.07230) — *2026 · arXiv* `tree`
- [D^2SD: Accelerating Speculative Decoding with Dual Diffusion Draft Models](https://arxiv.org/abs/2606.04446) — *2026 · arXiv*
- [Focus Session: Hardware and Software Techniques for Accelerating Multimodal Foundation Models](https://arxiv.org/abs/2604.21952) — *2026 · arXiv*
- [RLM-Cascade: Response-Level Speculative Decoding for Cost-Efficient LLM API Serving](https://arxiv.org/abs/2606.22840) — *2026 · arXiv*
- [SENTRY-DVL (v1.1.1): A Cascaded Hybrid Guardrail Architecture for Fact-Verification and Regulatory Compliance under the EU AI Act](https://doi.org/10.5281/zenodo.20542813) — *2026 · Zenodo (CERN European Organization for ...*

## Verification: What Gets Committed

### Token-Tree Verification

*Verify many branches at once under a tree attention mask.*

> **Reading picks**
>
> - ⭐⭐ [SpecInfer: Accelerating Generative Large Language Model Serving with Tree-based Speculative Inference and Verification](https://arxiv.org/abs/2305.09781)
> - ⭐⭐⭐ [Sequoia: Scalable, Robust, and Hardware-aware Speculative Decoding](https://arxiv.org/abs/2402.12374)
> - ⭐⭐⭐ [EAGLE-2: Faster Inference of Language Models with Dynamic Draft Trees](https://arxiv.org/abs/2406.16858)

**More papers in this category**

- [SpecInfer: Accelerating Large Language Model Serving with Tree-based Speculative Inference and Verification](https://doi.org/10.1145/3620666.3651335) — *2024* `tree`
- [OPT-Tree: Speculative Decoding with Adaptive Draft Tree Structure](https://arxiv.org/abs/2406.17276) — *2024 · Transactions of the Association for Com...* `lossless` `tree` `adaptive`
- [Dynamic-Width Speculative Beam Decoding for LLM Inference](https://doi.org/10.1609/aaai.v39i23.34690) — *2025 · Proceedings of the AAAI Conference on A...* `tree` `adaptive`
- [ProPD: Dynamic Token Tree Pruning and Generation for LLM Parallel Decoding](https://arxiv.org/abs/2402.13485) — *2024 · arXiv* `tree` `adaptive`
- [DySpec: Faster speculative decoding with dynamic token tree structure](https://arxiv.org/abs/2410.11744) — *2024 · World Wide Web* `tree` `adaptive`
- [Improving Multi-candidate Speculative Decoding](https://arxiv.org/abs/2409.10644) — *2024 · arXiv* `tree` `adaptive`
- [SpecMamba: Accelerating Mamba Inference on FPGA with Speculative Decoding](https://doi.org/10.1109/iccad66269.2025.11240945) — *2025* `tree`
- [ASDT: Adaptive Speculative Decoding Tree Based on Token Acceptance Feedback](https://doi.org/10.1109/aibdf67964.2025.11440682) — *2025* `training-free` `tree` `adaptive`
- [Bastion: Budget-Aware Speculative Decoding with Tree-structured Block Diffusion Drafting](https://arxiv.org/abs/2605.29727) — *2026 · arXiv* `training-free` `tree` `adaptive`
- [Cost-Aware Diffusion Draft Trees for Speculative Decoding](https://arxiv.org/abs/2606.01813) — *2026 · arXiv* `tree`
- [DIAA: A Decoding-Efficient Inference Acceleration Approach for On-Device Large Language Models](https://doi.org/10.1609/aaai.v40i31.39789) — *2026 · Proceedings of the AAAI Conference on A...* `training-free` `tree` `adaptive`
- [DeFT: Decoding with Flash Tree-attention for Efficient Tree-structured LLM Inference](https://arxiv.org/abs/2404.00242) — *2024 · arXiv* `tree`
- [Dynamic-Width Speculative Beam Decoding for Efficient LLM Inference](https://arxiv.org/abs/2409.16560) — *2024 · arXiv* `tree` `adaptive`
- [EntMTP: Accelerating LLM Inference with Entropy Guided Multi Token Prediction](https://arxiv.org/abs/2606.27550) — *2026 · arXiv* `training-free` `tree`
- [Jakiro: Boosting Speculative Decoding with Decoupled Multi-Head via MoE](https://arxiv.org/abs/2502.06282) — *2025 · arXiv* `tree`
- [JetFlow: Breaking the Scaling Ceiling of Speculative Decoding with Parallel Tree Drafting](https://arxiv.org/abs/2606.18394) — *2026 · arXiv* `tree`
- [JetSpec: Breaking the Scaling Ceiling of Speculative Decoding with Parallel Tree Drafting](https://arxiv.org/abs/2606.18394) — *2026 · arXiv* `tree`
- [Make Some Noise: Unlocking Language Model Parallel Inference Capability through Noisy Training](https://arxiv.org/abs/2406.17404) — *2024 · arXiv* `tree`
- [Making Every Verified Token Count: Adaptive Verification for MoE Speculative Decoding](https://arxiv.org/abs/2605.00342) — *2026 · arXiv* `lossless` `training-free` `tree` `adaptive`
- [ONE-PASS: Single Forward Pass Decoding for Listwise Reranking](https://doi.org/10.1145/3774904.3792243) — *2026* `tree`
- [Parallel Decoding via Hidden Transfer for Lossless Large Language Model Acceleration](https://arxiv.org/abs/2404.12022) — *2024 · arXiv* `lossless` `tree`
- [Re-SpS: A Reinforcement Learning Approach to Speculative Sampling](https://doi.org/10.1609/aaai.v40i39.40625) — *2026 · Proceedings of the AAAI Conference on A...* `tree`
- [Recursive Speculative Decoding: Accelerating LLM Inference via Sampling Without Replacement](https://arxiv.org/abs/2402.14160) — *2024 · arXiv* `tree`
- [SAGE: Accelerating Vision-Language Models via Entropy-Guided Adaptive Speculative Decoding](https://arxiv.org/abs/2602.00523) — *2026 · Open MIND* `lossless` `adaptive`
- [STree: Speculative Tree Decoding for Hybrid State-Space Models](https://arxiv.org/abs/2505.14969) — *2025 · arXiv* `tree`
- [SpecASR: Accelerating LLM-based Automatic Speech Recognition via Speculative Decoding](https://doi.org/10.1109/dac63849.2025.11132579) — *2025* `lossless` `tree` `adaptive`
- [Speculative Sampling with Reinforcement Learning](https://arxiv.org/abs/2601.12212) — *2026 · arXiv* `tree`
- [SuperSpec: Enhanced Verification and Sampling for End-to-End LLM Speculative Decoding](https://arxiv.org/abs/2025.00064) — *2025 · arXiv* `tree` `adaptive`
- [TALON: Confidence-Aware Speculative Decoding with Adaptive Token Trees](https://arxiv.org/abs/2601.07353) — *2026 · arXiv* `training-free` `tree` `adaptive`
- [Tree Attention: Topology-aware Decoding for Long-Context Attention on GPU clusters](https://arxiv.org/abs/2408.04093) — *2024 · arXiv* `tree`
- [TreeFlash: Parallel AR-Approximation for Faster Speculative Decoding](https://arxiv.org/abs/2606.03819) — *2026 · arXiv* `tree`
- [Unlocking Parallelism in Autoregressive Language Models via Speculative Decoding with Progressive Tree Drafting](https://arxiv.org/abs/2607.10661) — *2026 · arXiv* `training-free`
- [Yggdrasil: Bridging Dynamic Speculation and Static Runtime for Latency-Optimal Tree-Based LLM Decoding](https://arxiv.org/abs/2512.23858) — *2025 · arXiv* `tree` `adaptive`

### Relaxed & Lossy Acceptance

*Trading exact distribution preservation for more accepted tokens.*

> **Reading picks**
>
> - ⭐ [Speculative Decoding with Big Little Decoder](https://arxiv.org/abs/2302.07863)

**More papers in this category**

- [Fast and High-Quality Auto-Regressive Speech Synthesis via Speculative Decoding](https://arxiv.org/abs/2410.21951) — *2024 · arXiv*
- [LANTERN++: Enhancing Relaxed Speculative Decoding with Static Tree Drafting for Visual Auto-regressive Models](https://arxiv.org/abs/2502.06352) — *2025 · arXiv* `adaptive`
- [AutoJudge: Judge Decoding Without Manual Annotation](https://arxiv.org/abs/2504.20039) — *2025 · arXiv*
- [Cactus: Accelerating Auto-Regressive Decoding with Constrained Acceptance Speculative Sampling](https://arxiv.org/abs/2604.04987) — *2026 · arXiv*
- [Efficient Adaptive Rejection Sampling for Accelerating Speculative Decoding in Large Language Models](https://arxiv.org/abs/2512.13194) — *2025 · arXiv* `adaptive`
- [HeiSD: Hybrid Speculative Decoding for Embodied Vision-Language-Action Models with Kinematic Awareness](https://arxiv.org/abs/2603.17573) — *2026 · arXiv*
- [LANTERN: Accelerating Visual Autoregressive Models with Relaxed Speculative Decoding](https://arxiv.org/abs/2410.03355) — *2024 · arXiv*
- [List-Level Distribution Coupling with Applications to Speculative Decoding and Lossy Compression](https://arxiv.org/abs/2506.05632) — *2025 · arXiv*
- [Self-Speculative Decoding for LLM-based ASR with CTC Encoder Drafts](https://arxiv.org/abs/2603.11243) — *2026 · arXiv*
- [Spec-VLA: Speculative Decoding for Vision-Language-Action Models with Relaxed Acceptance](https://arxiv.org/abs/2507.22424) — *2025 · Open MIND*
- [When Is a Draft Accepted? A Theory of Acceptance in Speculative Decoding](https://arxiv.org/abs/2606.30265) — *2026 · arXiv* `lossless` `tree`

### Multi-Draft & Optimal Acceptance

*Several proposals per step; the optimal rule is an optimal-transport problem.*

> **Reading picks**
>
> - ⭐ [SpecTr: Fast Speculative Decoding via Optimal Transport](https://arxiv.org/abs/2310.15141)

**More papers in this category**

- [Multi-candidate Speculative Decoding](https://arxiv.org/abs/2401.06706) — *2024 · Lecture notes in computer science*
- [Action Deviation-Aware Inference for Low-Latency Wireless Robots](https://arxiv.org/abs/2510.02851) — *2025 · arXiv*
- [SpecHub: Provable Acceleration to Multi-Draft Speculative Decoding](https://arxiv.org/abs/2411.05289) — *2024 · arXiv*
- [TABED: Test-Time Adaptive Ensemble Drafting for Robust Speculative Decoding in LVLMs](https://arxiv.org/abs/2601.20357) — *2026 · Open MIND* `training-free` `adaptive`

## Training & Aligning Drafters

### Distillation

*Acceptance rate is an alignment metric, so distil the drafter toward the target.*

> **Reading picks**
>
> - ⭐⭐ [DistillSpec: Improving Speculative Decoding via Knowledge Distillation](https://arxiv.org/abs/2310.08461)
> - ⭐⭐⭐ [FastDraft: How to Train Your Draft](https://arxiv.org/abs/2411.11055)

**More papers in this category**

- [The Mamba in the Llama: Distilling and Accelerating Hybrid Models](https://arxiv.org/abs/2408.15237) — *2024 · arXiv*
- [LoRAExit: Empowering Dynamic Modulation of LLMs in Resource-limited Settings using Low-rank Adapters](https://doi.org/10.18653/v1/2024.findings-emnlp.539) — *2024* `adaptive`
- [Seedream 4.0: Toward Next-generation Multimodal Image Generation](https://arxiv.org/abs/2509.20427) — *2025 · arXiv*
- [48 - Steering Pretrained Drafters During Speculative Decoding](https://doi.org/10.48448/tw54-wt98) — *2026 · Open MIND* `adaptive`
- [Clover-2: Accurate Inference for Regressive Lightweight Speculative Decoding](https://arxiv.org/abs/2408.00264) — *2024 · arXiv*
- [DREAM-S: Speculative Decoding with Searchable Drafting and Target-Aware Refinement for Multimodal Generation](https://arxiv.org/abs/2606.00535) — *2026 · Underline Science Inc.* `adaptive`
- [Direct Alignment of Draft Model for Speculative Decoding with Chat-Fine-Tuned LLMs](https://arxiv.org/abs/2403.00858) — *2024 · arXiv*
- [Drift-AR: Single-Step Visual Autoregressive Generation via Anti-Symmetric Drifting](https://arxiv.org/abs/2603.28049) — *2026 · arXiv*
- [Knowledge Distillation with Training Wheels](https://arxiv.org/abs/2502.17717) — *2025 · Communications in computer and informat...*
- [Playing with Transformer at 30+ FPS via Next-Frame Diffusion](https://arxiv.org/abs/2506.01380) — *2025 · arXiv*
- [Provenance Generalization and Verification Scaling for Neural Network Forensics](https://doi.org/10.5281/zenodo.18872072) — *2026 · Zenodo (CERN European Organization for ...* `adaptive`
- [Quantize the Target, Quantize the Drafter: Efficient Inference with Qwen3.5-4B](https://arxiv.org/abs/2607.04244) — *2026 · arXiv*
- [SOAEsV2-7B/72B: Full-Pipeline Optimization for State-Owned Enterprise LLMs via Continual Pre-Training, Domain-Progressive SFT and Distillation-Enhanced Speculative Decoding](https://arxiv.org/abs/2505.04723) — *2025 · Communications in computer and informat...*
- [Self-Data Distillation for Recovering Quality in Pruned Large Language Models](https://arxiv.org/abs/2410.09982) — *2024 · arXiv*
- [Speculative Decoding Across Languages](https://arxiv.org/abs/2605.30580) — *2026 · arXiv*
- [Steering Pretrained Drafters during Speculative Decoding](https://arxiv.org/abs/2511.09844) — *2025 · Underline Science Inc.* `adaptive`
- [TIGER: Text-Conditioned Visual Gated Routing with Acceptance Alignment for Multimodal Speculative Decoding](https://arxiv.org/abs/2607.11131) — *2026 · arXiv*
- [Training-Free Tokenizer Transplantation via Orthogonal Matching Pursuit](https://arxiv.org/abs/2506.06607) — *2025 · arXiv* `training-free`

### Online & Test-Time Adaptation

*Adapt the drafter to the live query distribution.*

> **Reading picks**
>
> - ⭐ [Online Speculative Decoding](https://arxiv.org/abs/2310.07177)

**More papers in this category**

- [BanditSpec: Adaptive Speculative Decoding via Bandit Algorithms](https://arxiv.org/abs/2505.15141) — *2025 · arXiv* `training-free` `adaptive`
- [CAS-Spec: Cascade Adaptive Self-Speculative Decoding for On-the-Fly Lossless Inference Acceleration of LLMs](https://arxiv.org/abs/2510.26843) — *2025 · arXiv* `lossless` `tree` `adaptive`
- [Draft, Verify, and Improve: Toward Training-Aware Speculative Decoding](https://arxiv.org/abs/2510.05421) — *2025 · arXiv* `lossless`
- [SpecFuse: Ensembling Large Language Models via Next-Segment Prediction](https://arxiv.org/abs/2412.07380) — *2024 · arXiv* `training-free` `adaptive`

### Drafter Architecture

*Capacity, latency, and design-space choices.*

> **Reading picks**
>
> - ⭐ [EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test](https://arxiv.org/abs/2503.01840)

**More papers in this category**

- [Adaptive Tree-of-Thoughts with Eagle3-Accelerated GPT-120B: A Resilient Inference Architecture for Competition Mathematical Reasoning](https://doi.org/10.5281/zenodo.19699458) — *2026 · Zenodo (CERN European Organization for ...* `adaptive`

## Systems, Serving & Hardware

### Batching, Scheduling & Throughput

*Speculation spends FLOPs to buy latency; the trade inverts at large batch.*

> **Reading picks**
>
> - ⭐⭐ [The Synergy of Speculative Decoding and Batching in Serving Large Language Models](https://arxiv.org/abs/2310.18813)
> - ⭐⭐⭐ [Decoding Speculative Decoding](https://arxiv.org/abs/2402.01528)
> - ⭐⭐⭐ [TurboSpec: Closed-loop Speculation Control System for Optimizing LLM Serving Goodput](https://arxiv.org/abs/2406.14066)

**More papers in this category**

- [PAPI: Exploiting Dynamic Parallelism in Large Language Model Decoding with a Processing-In-Memory-Enabled Computing System](https://doi.org/10.1145/3676641.3716009) — *2025* `adaptive`
- [PipeInfer: Accelerating LLM Inference using Asynchronous Pipelined Speculation](https://arxiv.org/abs/2024.00046) — *2024 · arXiv*
- [SLED: A Speculative LLM Decoding Framework for Efficient Edge Serving](https://arxiv.org/abs/2506.09397) — *2025 · arXiv*
- [SpecEE: Accelerating Large Language Model Inference with Speculative Early Exiting](https://arxiv.org/abs/2504.08850) — *2025 · arXiv*
- [SkipDecode: Autoregressive Skip Decoding with Batching and Caching for Efficient LLM Inference](https://arxiv.org/abs/2307.02628) — *2023 · arXiv*
- [MoE-Inference-Bench: Performance Evaluation of Mixture of Expert Large Language and Vision Models](https://doi.org/10.1145/3731599.3767706) — *2025*
- [Hardware-Aware Parallel Prompt Decoding for Memory-Efficient Acceleration of LLM Inference](https://arxiv.org/abs/2405.18628) — *2024 · Open MIND* `adaptive`
- [PipeSpec: Breaking Stage Dependencies in Hierarchical LLM Decoding](https://arxiv.org/abs/2505.01572) — *2025 · arXiv*
- [3D-TokSIM: Stacking 3D Memory with Token-Stationary Compute-in-Memory for Speculative LLM Inference](https://doi.org/10.1109/dac63849.2025.11132883) — *2025*
- [BASS: Batched Attention-optimized Speculative Sampling](https://arxiv.org/abs/2404.15778) — *2024 · arXiv*
- [Quantize-Sample-and-Verify: LLM Acceleration via Adaptive Edge-Cloud Speculative Decoding](https://arxiv.org/abs/2507.00605) — *2025 · IEEE Communications Letters* `adaptive`
- [Towards Efficient LLM Inference via Collective and Adaptive Speculative Decoding](https://doi.org/10.1145/3712285.3759834) — *2025* `adaptive`
- [A Practical Tensor-Network Compression Pipeline for Production-Scale Large Language Models](https://arxiv.org/abs/2602.01613) — *2026 · Open MIND*
- [A cognitive synergetic hierarchical framework for UAV swarm combat via speculative inference and role-decoupled reinforcement learning](https://doi.org/10.3389/fnbot.2026.1799054) — *2026 · Frontiers in Neurorobotics*
- [APAR: LLMs Can Do Auto-Parallel Auto-Regressive Decoding](https://arxiv.org/abs/2401.06761) — *2024 · arXiv*
- [Accelerated AI Inference via Dynamic Execution Methods](https://arxiv.org/abs/2411.00853) — *2024 · arXiv* `adaptive`
- [Accelerating Diffusion LLMs via Adaptive Parallel Decoding](https://arxiv.org/abs/2506.00413) — *2025 · arXiv* `adaptive`
- [Accelerating Large Language Model Inference via Early-Exiting Algorithms](https://arxiv.org/abs/2509.05915) — *2025 · arXiv* `adaptive`
- [Accelerating Large-Scale Reasoning Model Inference with Sparse Self-Speculative Decoding](https://arxiv.org/abs/2512.01278) — *2025 · arXiv* `adaptive`
- [AdaDecode: Accelerating LLM Decoding with Adaptive Layer Parallelism](https://arxiv.org/abs/2506.03700) — *2025 · arXiv* `adaptive`
- [AdaServe: Accelerating Multi-SLO LLM Serving with SLO-Customized Speculative Decoding](https://arxiv.org/abs/2501.12162) — *2025 · arXiv*
- [Adaptive Draft Sequence Length: Enhancing Speculative Decoding Throughput on PIM-Enabled Systems](https://doi.org/10.1109/hpca68181.2026.11408598) — *2026* `adaptive`
- [Adaptive Repetition Controller (ARC): Decode-Time Behavioral Probes for Controllable and Efficient LLM Inference](https://doi.org/10.5281/zenodo.18311070) — *2026 · Zenodo (CERN European Organization for ...* `adaptive`
- [Adaptive hybrid speculative decoding for accelerating large language model inference](https://doi.org/10.1016/j.neucom.2026.133760) — *2026 · Neurocomputing* `adaptive`
- [An Interpretable Latency Model for Speculative Decoding in LLM Serving](https://arxiv.org/abs/2605.15051) — *2026 · arXiv*
- [Arctic Inference with Shift Parallelism: Fast and Efficient Open Source Inference System for Enterprise AI](https://arxiv.org/abs/2507.11830) — *2025 · arXiv* `adaptive`
- [BitLM: Unlocking Multi-Token Language Generation with Bitwise Continuous Diffusion](https://arxiv.org/abs/2605.11577) — *2026 · arXiv*
- [BubbleSpec: Turning Long-Tail Bubbles into Speculative Rollout Drafts for Synchronous Reinforcement Learning](https://arxiv.org/abs/2605.08862) — *2026 · arXiv*
- [Budget-Obedient Hysteretic Gating for LLM Inference](https://doi.org/10.5281/zenodo.18124785) — *2026 · Zenodo (CERN European Organization for ...* `adaptive`
- [Calibrated Speculative Decoding: Frequency-Guided Candidate Selection for Efficient Inference](https://arxiv.org/abs/2604.13634) — *2026 · Underline Science Inc.* `training-free`
- [CoVSpec: Efficient Device-Edge Co-Inference for Vision-Language Models via Speculative Decoding](https://arxiv.org/abs/2605.02218) — *2026 · arXiv* `training-free` `adaptive`
- [Collaborative Speculative Inference for Efficient LLM Inference Serving](https://arxiv.org/abs/2503.10325) — *2025 · arXiv* `adaptive`
- [ConfigSpec: Profiling-Based Configuration Selection for Distributed Edge--Cloud Speculative LLM Serving](https://arxiv.org/abs/2604.09722) — *2026 · arXiv*
- [Continuous Discovery of Vulnerabilities in LLM Serving Systems with Fuzzing](https://arxiv.org/abs/2605.11202) — *2026 · arXiv*
- [Counting What You Have Not Yet Said](https://doi.org/10.5281/zenodo.20672258) — *2026 · Zenodo (CERN European Organization for ...* `adaptive`
- [DSD: A Distributed Speculative Decoding Solution for Edge-Cloud Agile Large Model Serving](https://arxiv.org/abs/2511.21669) — *2025 · arXiv* `adaptive`
- [DSpark: Confidence-Scheduled Speculative Decoding with Semi-Autoregressive Generation](https://arxiv.org/abs/2607.05147) — *2026 · arXiv* `adaptive`
- [DeltaCert: Calibrated Divergence Certification for LLM Serving Systems](https://doi.org/10.5281/zenodo.21479357) — *2026 · Zenodo (CERN European Organization for ...*
- [DiP-SD: Distributed Pipelined Speculative Decoding for Efficient LLM Inference at the Edge](https://arxiv.org/abs/2604.20919) — *2026 · arXiv*
- [Distilling Large Language Models for Network Active Queue Management](https://arxiv.org/abs/2501.16734) — *2025 · arXiv* `adaptive`
- *… and 78 more in [`data/papers.yaml`](data/papers.yaml) under `primary: sys-batching`.*

### Distributed & Pipelined Serving

*Overlapping draft and verify across devices.*

> **Reading picks**
>
> - ⭐ [PEARL: Parallel Speculative Decoding with Adaptive Draft Length](https://arxiv.org/abs/2408.11850)

**More papers in this category**

- [Demystifying AI Platform Design for Distributed Inference of Next-Generation LLM models](https://arxiv.org/abs/2406.01698) — *2024 · arXiv*
- [Compression with distributional and sequential constraints](https://hdl.handle.net/10044/1/127068) — *2025 · Open MIND*
- [DSSD: Efficient Edge-Device LLM Deployment and Collaborative Inference via Distributed Split Speculative Decoding](https://arxiv.org/abs/2507.12000) — *2025 · arXiv*
- [EdgeSpec: Distributed Speculative Decoding for Large Language Models at Edge](https://doi.org/10.1109/infocom59046.2026.11571680) — *2026*
- [GAPI: Graph-Aware Prefill Interleaving for Knowledge Graph-Augmented LLM Inference in Explainable Education Policy Analysis](https://doi.org/10.1109/icaiset66439.2026.11541801) — *2026*
- [Jupiter: Fast and Resource-Efficient Collaborative Inference of Generative LLMs on Edge Devices](https://arxiv.org/abs/2504.08242) — *2025 · arXiv*
- [Real-Time Messaging with Hybrid-State Architectures: Optimizing Latency and Cost in Generative AI-Enhanced Real-Time Messaging at the Edge](https://doi.org/10.22399/ijcesen.5000) — *2026 · International Journal of Computational ...* `adaptive`
- [Rethinking Speculative Decoding: Distributed Inference Roles for Quality-Latency Tradeoffs under LLM-as-a-Judge Evaluation](https://doi.org/10.13140/rg.2.2.16125.73443) — *2026*
- [SpecSteer: Synergizing Local Context and Global Reasoning for Efficient Personalized Generation](https://arxiv.org/abs/2603.16219) — *2026 · arXiv*
- [The Disparate Impacts of Speculative Decoding](https://arxiv.org/abs/2510.02128) — *2025 · arXiv*
- [ULTIMATE GENESIS AI v7.4](https://doi.org/10.5281/zenodo.18174353) — *2026 · Zenodo (CERN European Organization for ...*
- [WISV: Wireless-Informed Semantic Verification for Distributed Speculative Decoding in Device-Edge LLM Inference](https://arxiv.org/abs/2604.17701) — *2026 · arXiv*

### KV Cache, Offloading & Quantization

*How speculation composes with the other memory optimisations.*

> **Reading picks**
>
> - ⭐ [SpecExec: Massively Parallel Speculative Decoding for Interactive LLM Inference on Consumer Devices](https://arxiv.org/abs/2406.02532)
> - ⭐⭐⭐ [QSpec: Speculative Decoding with Complementary Quantization Schemes](https://arxiv.org/abs/2410.11305)

**More papers in this category**

- [Disaggregated Speculative Decoding for Carbon-Efficient LLM Serving](https://doi.org/10.1109/lca.2025.3630094) — *2025 · IEEE Computer Architecture Letters*
- [AutoChemSchematic AI: Agentic Physics-Aware Automation for Chemical Manufacturing Scale-Up](https://arxiv.org/abs/2505.24584) — *2025 · arXiv*
- [31.1 A 14.08-to-135.69Token/s ReRAM-on-Logic Stacked Outlier-Free Large-Language-Model Accelerator with Block-Clustered Weight-Compression and Adaptive Parallel-Speculative-Decoding](https://arxiv.org/abs/2605.09375) — *2026 · arXiv* `adaptive`
- [AdaptiveSD A Stability-Aware, Runtime-Adaptive Speculative Decoding Framework with Multi-Policy Orchestration for CPU-Constrained LLM Inference](https://arxiv.org/abs/2607.03876) — *2026 · arXiv* `adaptive`
- [An Adaptive Parallel Layer-Skipping Framework for Large Language Model Inference Speedup With Speculative Decoding](https://doi.org/10.23919/ics.2025.3575371) — *2025 · Integrated Circuits and Systems* `adaptive`
- [BranchKV: Branch-Aware Copy-on-Write Memory Management for Speculative LLM Inference](https://github.com/KandakatlaChandramouli/BranchKV) — *2026 · Open MIND*
- [CATS: Cascaded Adaptive Tree Speculation for Memory-Limited LLM Inference Acceleration](https://arxiv.org/abs/2605.11186) — *2026 · arXiv* `adaptive`
- [Causal Topologies for Edge Computing: Intrinsic Efficiency and Deep Intelligence Beyond the Transformer Paradigm](https://doi.org/10.5281/zenodo.19668796) — *2026 · Zenodo (CERN European Organization for ...* `adaptive`
- [Communication-Efficient Speculative Decoding for Large Language Models Inference](https://doi.org/10.1109/icct67417.2025.11374072) — *2025*
- [Copy-as-Decode: Grammar-Constrained Parallel Prefill for LLM Editing](https://arxiv.org/abs/2604.18170) — *2026 · arXiv*
- [Do we really Need More Parameters, or the Right Parameters? A Comparative Study of AI Text Humanization Across Model Scales](https://doi.org/10.5281/zenodo.19909935) — *2026 · Zenodo (CERN European Organization for ...*
- [Draft-based Approximate Inference for LLMs](https://arxiv.org/abs/2506.08373) — *2025 · arXiv*
- [Entropy-Guided Dynamic Expert Selection in Mixture-of-Experts Models](https://github.com/Gabrobals/sbm-efficient) — *2026 · Zenodo (CERN European Organization for ...* `adaptive`
- [Ep. 267: Decoding the Transformer: From Attention to Inference](https://doi.org/10.5281/zenodo.19358701) — *2026 · Zenodo (CERN European Organization for ...*
- [Ep. 633: Memory Wars: The Future of Local Agentic AI](https://doi.org/10.5281/zenodo.19360569) — *2026 · Zenodo (CERN European Organization for ...*
- [HAMburger: Accelerating LLM Inference via Token Smashing](https://arxiv.org/abs/2505.20438) — *2025 · arXiv*
- [HYBRID METHODS FOR STABILIZING THE GENERATION OF STRUCTURED DATA BY SMALL LANGUAGE MODELS IN INTERACTIVE REAL-TIME SYSTEMS](https://doi.org/10.33042/3083-6727-2026-1-196-34-41) — *2026 · Municipal economy of cities* `adaptive`
- [INFERENCE ENGINE — A Creative Research Document](https://doi.org/10.5281/zenodo.20090447) — *2026 · Zenodo (CERN European Organization for ...*
- [Inference-Time Efficiency as a Structural Variable: How Commitment Boundaries, KV Cache Economics, Speculative Verification, Reward-Channel Addiction, and Deliberative Hybridization Jointly Constrain the Design Space of Scalable Language Model Deployment](https://doi.org/10.5281/zenodo.20731131) — *2026 · Zenodo (CERN European Organization for ...*
- [LLMs on a Budget? Say HOLA](https://arxiv.org/abs/2506.18952) — *2025 · Open MIND*
- [Leveraging Speculative Sampling and KV-Cache Optimizations Together for Generative AI using OpenVINO](https://arxiv.org/abs/2311.04951) — *2023 · arXiv* `adaptive`
- [Local-First AI Inference: Architectural Patterns for Fully Offline LLM Deployment — API Gateway, AI Routing, Distributed Systems, Sovereign AI, and Post-Cloud Architecture (Api-Oss-Fixed)](https://doi.org/10.5281/zenodo.20775808) — *2026 · Zenodo (CERN European Organization for ...* `adaptive`
- [MAXTOKEN A Unified Framework for Unbounded Output Generation and Repository-Scale Code Understanding](https://doi.org/10.5281/zenodo.20360523) — *2026 · Zenodo (CERN European Organization for ...* `adaptive`
- [MiniCPM4: Ultra-Efficient LLMs on End Devices](https://arxiv.org/abs/2506.07900) — *2025 · arXiv*
- [MoE-SpAc: Efficient MoE Inference Based on Speculative Activation Utility in Heterogeneous Edge Scenarios](https://arxiv.org/abs/2603.09983) — *2026 · arXiv* `adaptive`
- [Multi-Tenant Edge-Cloud Hybrid LLM Serving using Speculative Decoding and Quantization](https://doi.org/10.21203/rs.3.rs-10319218/v1) — *2026 · Research Square*
- [Proofread: Fixes All Errors with One Tap](https://arxiv.org/abs/2406.04523) — *2024 · arXiv*
- [QuickSilver -- Speeding up LLM Inference through Dynamic Token Halting, KV Skipping, Contextual Token Fusion, and Adaptive Matryoshka Quantization](https://arxiv.org/abs/2506.22396) — *2025 · arXiv* `adaptive`
- [Real-time RTF on consumer GPUs](https://doi.org/10.5281/zenodo.20240885) — *2026 · Zenodo (CERN European Organization for ...*
- [SLM-Fusion: A Unified Framework for Model Merging, Routing, and Multi-Model Orchestration](https://doi.org/10.1109/acoit66109.2025.11436985) — *2025* `adaptive`
- [SPIRe: Boosting LLM Inference Throughput with Speculative Decoding](https://arxiv.org/abs/2504.06419) — *2025 · arXiv*
- [SpecAttn: Co-Designing Sparse Attention with Self-Speculative Decoding](https://arxiv.org/abs/2602.07223) — *2026 · arXiv* `lossless`
- [SpecAttn: Speculating Sparse Attention](https://arxiv.org/abs/2510.27641) — *2025 · arXiv* `training-free` `adaptive`
- [Spectra: An Asymmetric-Precision Speculative Decoding LLM Accelerator with Product Quantization and Reconfigurable Flip-Flop Buffers in 28Nm CMOS](https://doi.org/10.1109/vlsitechnologyandcir65830.2026.11577608) — *2026*
- [Speculative Decoding Meets Quantization: Compatibility Evaluation and Hierarchical Framework Design](https://arxiv.org/abs/2505.22179) — *2025 · arXiv*
- [Streaming-dLLM: Accelerating Diffusion LLMs via Suffix Pruning and Dynamic Decoding](https://arxiv.org/abs/2601.17917) — *2026 · Open MIND* `training-free` `adaptive`
- [Systematic Evaluation of Evaluation Protocol Factors Explaining Divergent Qwen2.5 Performance on the Ruler Benchmark](https://doi.org/10.5281/zenodo.20636375) — *2026 · Zenodo (CERN European Organization for ...* `adaptive`
- [The Speed of Thought: Inside the New Era of Inference](https://doi.org/10.5281/zenodo.19183785) — *2026 · Zenodo (CERN European Organization for ...*
- [Vegas: Self-Speculative Decoding with Verification-Guided Sparse Attention](https://arxiv.org/abs/2602.07223) — *2026 · Open MIND* `lossless`
- [Whisper-Flash: Continuous Manifold Decoding and the Branching Ceiling in Speculative ASR](https://doi.org/10.5281/zenodo.21323156) — *2026 · Zenodo (CERN European Organization for ...* `adaptive`

### On-Device & Edge

*Where the memory-bound argument is strongest.*

> **Reading picks**
>
> - ⭐ [LLMCad: Fast and Scalable On-device Large Language Model Inference](https://arxiv.org/abs/2309.04255)

**More papers in this category**

- [EdgeLLM: Fast On-Device LLM Inference With Speculative Decoding](https://doi.org/10.1109/tmc.2024.3513457) — *2024 · IEEE Transactions on Mobile Computing* `tree` `adaptive`
- [Communication-Efficient Collaborative LLM Inference via Distributed Speculative Decoding](https://doi.org/10.1109/wcsp68525.2025.1010651) — *2025*
- [MatFormer: Nested Transformer for Elastic Inference](https://arxiv.org/abs/2310.07707) — *2023 · arXiv* `adaptive`
- [Edge-side NPU inference optimization: Adaptation research of multimodal large models on qualcomm platforms](https://doi.org/10.1177/1088467x251342172) — *2025 · Intelligent Data Analysis*
- [A Pipelined Collaborative Speculative Decoding Framework for Efficient Edge-Cloud LLM Inference](https://arxiv.org/abs/2603.19133) — *2026 · arXiv* `training-free`
- [AHASD: Asynchronous Heterogeneous Architecture for LLM Adaptive Drafting Speculative Decoding on Mobile Devices](https://arxiv.org/abs/2604.25326) — *2026 · arXiv* `adaptive`
- [Accelerating Inference in Lightweight Language Models Using Speculative Decoding and Quantization](https://doi.org/10.1109/icecst66106.2025.11307590) — *2025*
- [Accelerating Mobile Language Model via Speculative Decoding and NPU-Coordinated Execution](https://arxiv.org/abs/2510.15312) — *2025 · arXiv*
- [Agent-X: Full Pipeline Acceleration of On-device AI Agents](https://arxiv.org/abs/2605.10380) — *2026 · arXiv*
- [An Empirical Study of Speculative Decoding for Small Language Models](https://doi.org/10.48448/59x1-pc95) — *2026 · Underline Science Inc.*
- [Area- and Utilization-Efficient LLM Accelerator With Fused Speculative Decoding for Edge-Side Inference](https://doi.org/10.1109/tvlsi.2026.3659893) — *2026 · IEEE Transactions on Very Large Scale I...*
- [Collaborative Edge Inference for Large Language Models with Speculative Decoding](https://doi.org/10.1109/icc59461.2026.11587792) — *2026*
- [Collaborative Large Language Model Inference via Resource-Aware Parallel Speculative Decoding](https://arxiv.org/abs/2511.01695) — *2025 · arXiv*
- [Collaborative Multi-Device Edge Inference for Vision-Language Models with Speculative Decoding](https://doi.org/10.1109/pimrc62392.2025.11275395) — *2025*
- [Compiler-Assisted Speculative Sampling for Accelerated LLM Inference on Heterogeneous Edge Devices](https://arxiv.org/abs/2602.08060) — *2026 · Open MIND*
- [Edge-Cloud Collaborative Speech Emotion Captioning via Token-Level Speculative Decoding in Audio-Language Models](https://arxiv.org/abs/2603.11397) — *2026 · arXiv*
- [Efficient LLM Inference Over Heterogeneous Edge Networks With Speculative Decoding](https://doi.org/10.1109/tcomm.2026.3712530) — *2026 · IEEE Transactions on Communications*
- [Efficient On-Device Diffusion LLM Inference with Mobile NPU](https://arxiv.org/abs/2606.13740) — *2026 · arXiv*
- [Efficient and Privacy Aware Edge Cloud Collaborative Inference for Large Language Models](https://arxiv.org/abs/2607.13093) — *2026 · arXiv* `adaptive`
- [Energy-Efficient Wireless LLM Inference via Uncertainty and Importance-Aware Speculative Decoding](https://arxiv.org/abs/2508.12590) — *2025 · arXiv*
- [Ep. 477: Can Your Phone Actually Think Without the Cloud?](https://doi.org/10.5281/zenodo.19359831) — *2026 · Zenodo (CERN European Organization for ...*
- [Fast and Cost-effective Speculative Edge-Cloud Decoding with Early Exits](https://arxiv.org/abs/2505.21594) — *2025 · arXiv*
- [FiRST: Finetuning Router-Selective Transformers for Input-Adaptive Latency Reduction](https://arxiv.org/abs/2410.12513) — *2024 · Open MIND* `adaptive`
- [GELATO: Generative Entropy- and Lyapunov-based Adaptive Token Offloading for Device-Edge Speculative LLM Inference](https://arxiv.org/abs/2605.10124) — *2026 · arXiv* `adaptive`
- [Ghidorah: Fast LLM Inference on Edge with Speculative Decoding and Hetero-Core Parallelism](https://arxiv.org/abs/2025.00043) — *2025 · arXiv*
- [Knowledge Distillation for Large Language Models: A Survey with a Case Study for Human-Robot Interaction and Edge Deployment](https://doi.org/10.1109/ichora69329.2026.11537268) — *2026*
- [Lever: Speculative LLM Inference on Smartphones](https://arxiv.org/abs/2605.16786) — *2026 · arXiv*
- [LiteVLM: A Low-Latency Vision-Language Model Inference Pipeline for Resource-Constrained Environments](https://arxiv.org/abs/2506.07416) — *2025 · arXiv*
- [Memory-Efficient Speculative Decoding for Large Language Model Inference on Commodity GPUs](https://doi.org/10.1109/csnt69054.2026.11502509) — *2026*
- [Model-Free Speculative Decoding for Transformer-Based ASR with Token Map Drafting](https://doi.org/10.23919/eusipco63237.2025.11226729) — *2025*
- [PELM: Power Efficient On-Device LLM Inference with Speculative Decoding and Dynamic Voltage Frequency Scaling](https://doi.org/10.1145/3774906.3802783) — *2026* `adaptive`
- [Prada: Black-Box LLM Adaptation with Private Data on Resource-Constrained Devices](https://arxiv.org/abs/2503.14932) — *2025 · arXiv*
- [Spec-LLaVA: Accelerating Vision-Language Models with Dynamic Tree-Based Speculative Decoding](https://arxiv.org/abs/2509.11961) — *2025 · arXiv* `lossless` `tree` `adaptive`
- [SpecMemo: Speculative Decoding is in Your Pocket](https://arxiv.org/abs/2506.01986) — *2025 · arXiv*
- [WiP: Efficient Speculative Decoding for AI PCs via Hierarchical N-Gram Retrieval](https://doi.org/10.1145/3737902.3768352) — *2025*

### Production Implementations

*vLLM, TensorRT-LLM, SGLang, llama.cpp, and friends.*

> **Implementation-first reading**
>
> This branch changes faster than papers can track it. Start with the current vLLM, TensorRT-LLM, SGLang, llama.cpp, or Hugging Face documentation for your stack, then use the papers below for implementation case studies.

**More papers in this category**

- [Breaking the Reward Barrier: Accelerating Tree-of-Thought Reasoning via Speculative Exploration](https://arxiv.org/abs/2605.10195) — *2026 · arXiv* `tree` `adaptive`
- [Dynamic K Mechanism for Accelerating Speculative Decoding in vLLM](https://doi.org/10.1109/icecai66283.2025.11170671) — *2025* `adaptive`
- [Fast-dDrive: Efficient Block-Diffusion VLM for Autonomous Driving](https://arxiv.org/abs/2605.23163) — *2026 · arXiv*
- [Guess-Verify-Refine: Data-Aware Top-K for Sparse-Attention Decoding on Blackwell via Temporal Correlation](https://arxiv.org/abs/2604.22312) — *2026 · arXiv*
- [Hayula Research Paper](https://doi.org/10.5281/zenodo.21537215) — *2026 · Zenodo (CERN European Organization for ...*
- [Local LLM Inference for Privacy-Preserving Browser Intelligence: Architecture and Optimization — Browser Engine, Privacy, Web, Sovereign AI, and Post-Cloud Architecture (Kathon)](https://doi.org/10.5281/zenodo.20776224) — *2026 · Zenodo (CERN European Organization for ...*
- [MineDraft: A Framework for Batch Parallel Speculative Decoding](https://arxiv.org/abs/2603.18016) — *2026 · arXiv*
- [SpecForge: A Flexible and Efficient Open-Source Training Framework for Speculative Decoding](https://arxiv.org/abs/2603.18567) — *2026 · arXiv*
- [Trees from Marginals: Autoregressive drafting with factorized priors](https://arxiv.org/abs/2607.06763) — *2026 · arXiv*
- [When RL Meets Adaptive Speculative Training: A Unified Training-Serving System](https://arxiv.org/abs/2602.06932) — *2026 · Open MIND* `adaptive`

## Applications & Modalities

### Long Context

*Where speculation becomes attractive again at large batch.*

> **Reading picks**
>
> - ⭐⭐ [TriForce: Lossless Acceleration of Long Sequence Generation with Hierarchical Speculative Decoding](https://arxiv.org/abs/2404.11912)
> - ⭐⭐⭐ [MagicDec: Breaking the Latency-Throughput Tradeoff for Long Context Generation with Speculative Decoding](https://arxiv.org/abs/2408.11049)

**More papers in this category**

- [Accelerate Speculative Decoding with Sparse Computation in Verification](https://arxiv.org/abs/2512.21911) — *2025 · arXiv*
- [BudgetDraft: Acceptance-Aware Multi-View Training for Sparse-KV Speculative Decoding](https://arxiv.org/abs/2606.00144) — *2026 · arXiv*
- [KVBuffer: IO-aware Serving for Linear Attention](https://arxiv.org/abs/2605.19049) — *2026 · arXiv*
- [KnapSpec: Self-Speculative Decoding via Adaptive Layer Selection as a Knapsack Problem](https://arxiv.org/abs/2602.20217) — *2026 · Open MIND* `training-free` `adaptive`
- [OWL: Overcoming Window Length-Dependence in Speculative Decoding for Long-Context Inputs](https://arxiv.org/abs/2510.07535) — *2025 · arXiv*
- [SpecPV: Improving Self-Speculative Decoding for Long-Context Generation via Partial Verification](https://arxiv.org/abs/2512.02337) — *2025 · arXiv*
- [SpecPrefill: Speculative Sparse Prefill for Efficient Long-Context LLM Inference on Apple Silicon](https://github.com/waybarrios/vllm-mlx/pull/180) — *2026 · Open MIND*

### Multimodal, Speech & Video

> **Reading picks**
>
> - ⭐ [Faster Speech-LLaMA Inference with Multi-token Prediction](https://arxiv.org/abs/2409.08148)

**More papers in this category**

- [<i>SEC</i> : Enabling MLLMs for Low-Latency IoT Video Analysis via Semantic-Aware Edge–Cloud Collaboration](https://doi.org/10.1109/jiot.2026.3669144) — *2026 · IEEE Internet of Things Journal* `tree` `adaptive`
- [Adaptive Two-Layer Inspection Framework for Mitigating Security Risks in Large-Scale Vertical Domain Language Models](https://doi.org/10.1109/ispce-asia69076.2025.11312923) — *2025* `adaptive`
- [Algorithms and Systems for Efficient Inference in Generative AI](https://doi.org/10.48448/2fjv-1r53) — *2026 · Underline Science Inc.*
- [AngelSlim: A more accessible, comprehensive, and efficient toolkit for large model compression](https://arxiv.org/abs/2602.21233) — *2026 · Open MIND* `training-free` `adaptive`
- [Annealed Relaxation of Speculative Decoding for Faster Autoregressive Image Generation](https://arxiv.org/abs/2601.09212) — *2026 · Proceedings of the AAAI Conference on A...*
- [Breaking Block Boundaries: Anchor-based History-stable Decoding for Diffusion Large Language Models](https://arxiv.org/abs/2604.08964) — *2026 · Underline Science Inc.* `training-free` `adaptive`
- [CSD: Content-aware Speculative Decoding for Efficient Image Generation](https://arxiv.org/abs/2606.27829) — *2026 · arXiv*
- [CoSense-LLM: Semantics at the Edge with Cost- and Uncertainty-Aware Cloud-Edge Cooperation](https://arxiv.org/abs/2510.19670) — *2025 · arXiv*
- [Continuous Speculative Decoding for Autoregressive Image Generation](https://arxiv.org/abs/2411.11925) — *2024 · arXiv*
- [Ep. 132: Can AI Map Your House Just by Looking Around?](https://doi.org/10.5281/zenodo.19357869) — *2026 · Zenodo (CERN European Organization for ...*
- [Fast Inference of Visual Autoregressive Model with Adjacency-Adaptive Dynamical Draft Trees](https://arxiv.org/abs/2512.21857) — *2025 · arXiv* `tree` `adaptive`
- [FastV-RAG: Towards Fast and Fine-Grained Video QA with Retrieval-Augmented Generation](https://arxiv.org/abs/2601.01513) — *2026 · Underline Science Inc.*
- [Faster Than Thought: The Engineering Behind Real-Time AI](https://doi.org/10.5281/zenodo.19235447) — *2026 · Zenodo (CERN European Organization for ...*
- [Faster and Better LLMs via Latency-Aware Test-Time Scaling](https://arxiv.org/abs/2505.19634) — *2025 · Open MIND*
- [Grouped Speculative Decoding for Autoregressive Image Generation](https://arxiv.org/abs/2025.01426) — *2025 · arXiv*
- [H2E: Human-to-Expert AI Governance Through Geometric Safety Manifolds Technical Status Report & Roadmap — UNESCO Resilient AI Challenge](https://doi.org/10.5281/zenodo.20076356) — *2026 · Zenodo (CERN European Organization for ...*
- [HIPPO: Accelerating Video Large Language Models Inference via Holistic-aware Parallel Speculative Decoding](https://arxiv.org/abs/2601.08273) — *2026 · arXiv*
- [HiViS: Hiding Visual Tokens from the Drafter for Speculative Decoding in Vision-Language Models](https://arxiv.org/abs/2509.23928) — *2025 · arXiv*
- [KERV: Kinematic-Rectified Speculative Decoding for Embodied VLA Models](https://arxiv.org/abs/2603.01581) — *2026 · arXiv*
- [Multi-Scale Local Speculative Decoding for Image Generation](https://arxiv.org/abs/2601.05149) — *2026 · arXiv*
- [Non-autoregressive speech translation with understanding, translation, reordering and LLM-augmented correction](https://doi.org/10.1108/atsip-09-2025-0097) — *2026 · APSIPA Transactions on Signal and Infor...* `training-free`
- [On Speculative Decoding for Multimodal Large Language Models](https://arxiv.org/abs/2404.08856) — *2024 · arXiv*
- [PredGen: Accelerated Inference of Large Language Models through Input-Time Speculation for Real-Time Speech Interaction](https://arxiv.org/abs/2506.15556) — *2025 · arXiv*
- [Reasoning-aware Speculative Decoding for Efficient Vision-Language-Action Models in Autonomous Driving](https://arxiv.org/abs/2606.31160) — *2026 · arXiv*
- [SSD: Spatially Speculative Decoding Accelerates Autoregressive Image Generation](https://arxiv.org/abs/2606.20543) — *2026 · arXiv*
- [See the Forest for the Trees: Loosely Speculative Decoding via Visual-Semantic Guidance for Efficient Inference of Video LLMs](https://arxiv.org/abs/2604.05650) — *2026 · Underline Science Inc.* `training-free`
- [Small Drafts, Big Verdict: Information-Intensive Visual Reasoning via Speculation](https://arxiv.org/abs/2510.20812) — *2025 · arXiv* `training-free`
- [Sparrow: Text-Anchored Window Attention with Visual-Semantic Glimpsing for Speculative Decoding in Video LLMs](https://arxiv.org/abs/2602.15318) — *2026 · Underline Science Inc.*
- [SpeCa: Accelerating Diffusion Transformers with Speculative Feature Caching](https://arxiv.org/abs/2509.11628) — *2025 · arXiv* `adaptive`
- [SpecFLASH: A Latent-Guided Semi-autoregressive Speculative Decoding Framework for Efficient Multimodal Generation](https://arxiv.org/abs/2505.12728) — *2025 · arXiv*
- [SpecVLM: Fast Speculative Decoding in Vision-Language Models](https://arxiv.org/abs/2509.11815) — *2025 · arXiv* `lossless` `adaptive`
- [Speculative Decoding Reimagined for Multimodal Large Language Models](https://arxiv.org/abs/2505.14260) — *2025 · arXiv*
- [Speculative Decoding for Autoregressive Video Generation](https://arxiv.org/abs/2604.17397) — *2026 · arXiv* `training-free`
- [Speculative Decoding for Multimodal Models: A Survey](https://doi.org/10.20944/preprints202603.2344.v2) — *2026 · Preprints.org*
- [ViDA: Lossless VideoQA Acceleration via Selective Sparse Self-Speculation With Parallel Computational Load Management](https://doi.org/10.1109/tpds.2026.3683867) — *2026 · IEEE Transactions on Parallel and Distr...* `lossless` `adaptive`

### Reasoning & Test-Time Compute

> **Reading picks**
>
> - ⭐ [Reward-Guided Speculative Decoding for Efficient LLM Reasoning](https://arxiv.org/abs/2501.19324)

**More papers in this category**

- [SAIL: Redesigning Collaborative Language Inference with a Single Server-to-Mobile Handoff](https://doi.org/10.1145/3745756.3809224) — *2026* `adaptive`
- [$\texttt{SPECS}$: Faster Test-Time Scaling through Speculative Drafts](https://arxiv.org/abs/2506.15733) — *2025 · arXiv*
- [ATTS: Asynchronous Test-Time Scaling via Conformal Prediction](https://arxiv.org/abs/2509.15148) — *2025 · arXiv* `adaptive`
- [Aggressive Speculative Decoding for Efficient Chain-of-Thought Reasoning](https://doi.org/10.26599/tst.2026.9010003) — *2025 · Tsinghua Science & Technology*
- [Beat the long tail: Distribution-Aware Speculative Decoding for RL Training](https://arxiv.org/abs/2511.13841) — *2025 · arXiv* `adaptive`
- [Beyond Tokens: Semantic-Aware Speculative Decoding for Efficient Inference by Probing Internal States](https://arxiv.org/abs/2602.03708) — *2026 · Open MIND*
- [CoTu at EXACT 2026: Neuro-Symbolic Reasoning for Transparent Educational QA](https://arxiv.org/abs/2607.14735) — *2026 · arXiv*
- [Democratizing LLM Efficiency: From Hyperscale Optimizations to Universal Deployability](https://arxiv.org/abs/2511.20662) — *2025 · Proceedings of the AAAI Conference on A...* `adaptive`
- [Free Draft-and-Verification: Toward Lossless Parallel Decoding for Diffusion Large Language Models](https://arxiv.org/abs/2510.00294) — *2025 · arXiv* `lossless`
- [Guided Speculative Inference for Efficient Test-Time Alignment of LLMs](https://arxiv.org/abs/2506.04118) — *2025 · arXiv*
- [HyperDFlash: Hyper-Connection-Aligned Block Speculative Decoding with Gated Residual Reduction](https://arxiv.org/abs/2606.26744) — *2026 · arXiv*
- [Imbuing Large Language Models with Bidirectional Logic for Robust Chain Repair](https://arxiv.org/abs/2606.05030) — *2026 · arXiv*
- [Interpretable Contrastive Monte Carlo Tree Search Reasoning](https://arxiv.org/abs/2410.01707) — *2024 · arXiv*
- [LLM Foundations Applied: Optimizing Large Language Models for Apple M2 Ultra Consumer Hardware](https://doi.org/10.5281/zenodo.21274422) — *2026 · Zenodo (CERN European Organization for ...*
- [Less Experts, Faster Decoding: Cost-Aware Speculative Decoding for Mixture-of-Experts](https://arxiv.org/abs/2607.12696) — *2026 · arXiv* `adaptive`
- [LongSpec: Long-Context Lossless Speculative Decoding with Efficient Drafting and Verification](https://arxiv.org/abs/2502.17421) — *2026 · Underline Science Inc.* `lossless` `tree`
- [Look Before You Leap: A Lookahead Reasoning Quality Gate for Speculative Decoding](https://doi.org/10.18653/v1/2026.eacl-long.367) — *2026*
- [Mellum2 Technical Report](https://arxiv.org/abs/2605.31268) — *2026 · arXiv*
- [Opus 4.8: What Actually Changed Under the Hood](https://myweirdprompts.com/episode/anthropic-opus-4-8-update) — *2026 · Open MIND* `adaptive`
- [PSD: Pushing the Pareto Frontier of Diffusion LLMs via Parallel Speculative Decoding](https://arxiv.org/abs/2605.15609) — *2026 · arXiv* `training-free` `adaptive`
- [RelayGen: Intra-Generation Model Switching for Efficient Reasoning](https://arxiv.org/abs/2602.06454) — *2026 · Open MIND* `training-free`
- [Revisiting Judge Decoding from First Principles via Training-Free Distributional Divergence](https://arxiv.org/abs/2601.04766) — *2026 · arXiv* `training-free`
- [Root Defence Strategies: Ensuring Safety of LLM at the Decoding Level](https://arxiv.org/abs/2410.06809) — *2024 · arXiv*
- [Root Defense Strategies: Ensuring Safety of LLM at the Decoding Level](https://doi.org/10.18653/v1/2025.acl-long.97) — *2025*
- [S$^4$C: Speculative Sampling with Syntactic and Semantic Coherence for Efficient Inference of Large Language Models](https://arxiv.org/abs/2506.14158) — *2025 · arXiv*
- [SEED: Accelerating Reasoning Tree Construction via Scheduled Speculative Decoding](https://arxiv.org/abs/2406.18200) — *2024 · arXiv* `training-free`
- [SLOs-Serve: Optimized Serving of Multi-SLO LLMs](https://arxiv.org/abs/2504.08784) — *2025 · arXiv* `adaptive`
- [SPEC-RL: Accelerating On-Policy Reinforcement Learning with Speculative Rollouts](https://arxiv.org/abs/2509.23232) — *2025 · arXiv*
- [SSR: Speculative Parallel Scaling Reasoning in Test-time](https://arxiv.org/abs/2505.15340) — *2025 · arXiv* `training-free`
- [Scaling Up, Speeding Up: A Benchmark of Speculative Decoding for Efficient LLM Test-Time Scaling](https://arxiv.org/abs/2509.04474) — *2025 · arXiv*
- [Sharded Inference of a 229B-Parameter MoE over the Public Internet at Interactive Speed](https://doi.org/10.5281/zenodo.21178430) — *2026 · Zenodo (CERN European Organization for ...*
- [Sherlock: Reliable and Efficient Agentic Workflow Execution](https://arxiv.org/abs/2511.00330) — *2025 · arXiv*
- [SpecCoT: Accelerating Chain-of-Thought Reasoning through Speculative Exploration](https://doi.org/10.18653/v1/2025.findings-emnlp.1326) — *2025 · Open MIND*
- [SpecExit: Accelerating Large Reasoning Model via Speculative Exit](https://arxiv.org/abs/2509.24248) — *2025 · arXiv*
- [SpecReason: Fast and Accurate Inference-Time Compute via Speculative Reasoning](https://arxiv.org/abs/2504.07891) — *2025 · arXiv*
- [Speculative Thinking: Enhancing Small-Model Reasoning with Large Model Guidance at Inference Time](https://arxiv.org/abs/2504.12329) — *2025 · arXiv* `training-free`
- [T-pro 2.0: An Efficient Russian Hybrid-Reasoning Model and Playground](https://arxiv.org/abs/2512.10430) — *2025 · Underline Science Inc.*
- [TAPS: Task Aware Proposal Distributions for Speculative Sampling](https://arxiv.org/abs/2603.27027) — *2026 · arXiv* `tree`
- [The honest machine proposing a hybrid verification model for AI-assisted academic research](https://openalex.org/W7169637144) — *2026 · The International Islamic University Ma...*

### Agents, Tool Use & Structured Output

> **Reading picks**
>
> - ⭐ [Speculative Actions: A Lossless Framework for Faster Agentic Systems](https://arxiv.org/abs/2510.04371)

**More papers in this category**

- [ARC: Decode-Time Behavioral Control and Guarded Self-Optimization in Large Language Models](https://doi.org/10.5281/zenodo.18321444) — *2026 · Zenodo (CERN European Organization for ...* `adaptive`
- [Cache Hit Rate as a Primary Cost Predictor in Production LLM Systems: Context Complexity Over Task Complexity](https://doi.org/10.5281/zenodo.19432934) — *2026 · Zenodo (CERN European Organization for ...*
- [Hybrid Verified Decoding: Learning to Allocate Verification in Speculative Decoding](https://arxiv.org/abs/2606.01019) — *2026 · arXiv*
- [Precompiled KV Memory Modules: Relocatable, Composable Agent Memory for LLM Inference Runtimes](https://doi.org/10.5281/zenodo.21499494) — *2026 · Zenodo (CERN European Organization for ...*
- [Scaling Embeddings Outperforms Scaling Experts in Language Models](https://arxiv.org/abs/2601.21204) — *2026 · Open MIND*

### Retrieval-Augmented Generation

> **Reading picks**
>
> - ⭐ [Speculative RAG: Enhancing Retrieval Augmented Generation through Drafting](https://arxiv.org/abs/2407.08223)

**More papers in this category**

- [Speculative Retrieval-Augmented Generation for Cost-Efficient Large Language Model Inference](https://doi.org/10.55041/isjem07213) — *2026 · International Scientific Journal of Eng...*

### Diffusion & Non-Autoregressive Models

> **Reading picks**
>
> - ⭐ [Speculative Diffusion Decoding: Accelerating Language Generation through Diffusion](https://arxiv.org/abs/2408.05636)

**More papers in this category**

- [DiffuSpec: Unlocking Diffusion Language Models for Speculative Decoding](https://arxiv.org/abs/2510.02358) — *2026 · arXiv* `adaptive`
- [Diffusion Language Model Parallel Decoding via Product-of-Experts Bridge](https://arxiv.org/abs/2606.08048) — *2026 · arXiv*
- [Dynamic-dLLM: Dynamic Cache-Budget and Adaptive Parallel Decoding for Training-Free Acceleration of Diffusion LLM](https://arxiv.org/abs/2606.26120) — *2026 · arXiv* `training-free` `adaptive`
- [Factorization-Error-Free Discrete Diffusion Language Model via Speculative Decoding](https://arxiv.org/abs/2605.14305) — *2026 · arXiv*
- [Fast-dLLM: Training-free Acceleration of Diffusion LLM by Enabling KV Cache and Parallel Decoding](https://arxiv.org/abs/2505.22618) — *2025 · arXiv* `training-free`
- [Inverse Speculation: Structural Anchoring from Diffusion Language Models for Edge-Scale Generation](https://doi.org/10.5281/zenodo.18638098) — *2026 · Open MIND*
- [Rejection Mixing: Fast Semantic Propagation of Mask Tokens for Efficient DLLM Inference](https://arxiv.org/abs/2602.22868) — *2026 · Open MIND* `training-free`
- [Reviving Any-Subset Autoregressive Models with Principled Parallel Sampling and Speculative Decoding](https://arxiv.org/abs/2504.20456) — *2025 · arXiv*
- [SpecDiff-2: Scaling Diffusion Drafter Alignment For Faster Speculative Decoding](https://arxiv.org/abs/2511.00606) — *2025 · arXiv* `lossless`
- [Structuring The Future: Diffusion LLM Speculative Decoding via Calibrated Draft Graphs](https://arxiv.org/abs/2509.18085) — *2025 · arXiv* `adaptive`
- [TEAM: Temporal-Spatial Consistency Guided Expert Activation for MoE Diffusion Language Model Acceleration](https://arxiv.org/abs/2602.08404) — *2026 · Open MIND* `training-free`

### Mixture-of-Experts Targets

> **Reading picks**
>
> - ⭐⭐ [EAGLE: Speculative Sampling Requires Rethinking Feature Uncertainty](https://arxiv.org/abs/2401.15077)

**More papers in this category**

- [D-cut: Adaptive Verification Depth Pruning for Batched Speculative Decoding](https://arxiv.org/abs/2607.14647) — *2026 · arXiv* `adaptive`
- [Duo-LLM: A Framework for Studying Adaptive Computation in Large Language Models](https://arxiv.org/abs/2410.10846) — *2024 · arXiv* `adaptive`
- [Lyapunov Stability Envelopes for Speculative Decoding — Rejection-Rate Compliance for Deterministic AI Systems](https://doi.org/10.5281/zenodo.19750948) — *2026 · Zenodo (CERN European Organization for ...*
- [Streaming Mixture-of-Experts Inference on Consumer Apple Silicon: A Measured Map of What Works and What Doesn't](https://doi.org/10.5281/zenodo.21551119) — *2026 · Zenodo (CERN European Organization for ...*

### Domain-Specific Applications

*Translation, code, biomedical, recommendation.*

> **Reading picks**
>
> - ⭐ [FastDraft: How to Train Your Draft](https://arxiv.org/abs/2411.11055)

**More papers in this category**

- [Alignment-Augmented Speculative Decoding with Alignment Sampling and Conditional Verification](https://arxiv.org/abs/2505.13204) — *2025 · Open MIND* `training-free` `adaptive`
- [Confidence-Modulated Speculative Decoding for Large Language Models](https://arxiv.org/abs/2508.15371) — *2025 · arXiv*

## Theory & Evaluation

### Speedup Models & Analysis

*Expected acceptance length, optimal draft length.*

> **Reading picks**
>
> - ⭐⭐ [The Synergy of Speculative Decoding and Batching in Serving Large Language Models](https://arxiv.org/abs/2310.18813)

**More papers in this category**

- [Diffusion Models are Secretly Exchangeable: Parallelizing DDPMs via Autospeculation](https://arxiv.org/abs/2505.03983) — *2025 · arXiv*
- [GRIFFIN: Effective Token Alignment for Faster Speculative Decoding](https://arxiv.org/abs/2502.11018) — *2025 · arXiv*
- [Speculative Decoding: Performance or Illusion?](https://arxiv.org/abs/2601.11580) — *2025 · arXiv*
- [Speeding up Speculative Decoding via Sequential Approximate Verification](https://arxiv.org/abs/2502.04557) — *2025 · arXiv*
- [Think Before You Accept: Semantic Reflective Verification for Faster Speculative Decoding](https://arxiv.org/abs/2505.18629) — *2025 · arXiv* `training-free`

### Optimality & Limits

> **Reading picks**
>
> - ⭐ [SpecTr: Fast Speculative Decoding via Optimal Transport](https://arxiv.org/abs/2310.15141)
> - ⭐⭐⭐ [Multi-Draft Speculative Sampling: Canonical Decomposition and Theoretical Limits](https://arxiv.org/abs/2410.18234)

**More papers in this category**

- [Coupling without Communication and Drafter-Invariant Speculative Decoding](https://arxiv.org/abs/2408.07978) — *2024 · arXiv*
- [Towards Optimal Multi-draft Speculative Decoding](https://arxiv.org/abs/2502.18779) — *2025 · arXiv*

### Benchmarks & Measurement

*Wall-clock versus block-efficiency, and how to compare fairly.*

> **Reading picks**
>
> - ⭐ [Unlocking Efficiency in Large Language Model Inference: A Comprehensive Survey of Speculative Decoding](https://arxiv.org/abs/2401.07851)
> - ⭐⭐⭐ [Decoding Speculative Decoding](https://arxiv.org/abs/2402.01528)

**More papers in this category**

- [Accelerating PayPal's Commerce Agent with Speculative Decoding: An Empirical Study on EAGLE3 with Fine-Tuned Nemotron Models](https://arxiv.org/abs/2604.19767) — *2026 · arXiv*
- [Acceptance Dynamics Across Cognitive Domains in Speculative Decoding](https://arxiv.org/abs/2604.14682) — *2026 · arXiv* `tree`
- [An Empirical Study of Speculative Decoding on Software Engineering Tasks](https://arxiv.org/abs/2604.26469) — *2026 · arXiv* `lossless`
- [Balancing Latency and Accuracy of Code Completion via Local-Cloud Model Cascading](https://arxiv.org/abs/2603.05974) — *2026 · Open MIND*
- [Entropy Adaptive Decoding: Dynamic Model Switching for Efficient Inference](https://arxiv.org/abs/2502.06833) — *2025 · arXiv* `adaptive`
- [Parallel Token Prediction for Language Models](https://arxiv.org/abs/2512.21323) — *2025 · Open MIND*
- [Spec-AUF: Accept-Until-Fail Training under Train-Inference Misalignment for Masked Block Drafters](https://arxiv.org/abs/2607.01893) — *2026 · arXiv*
- [Uncertainty-Aware Speculative Decoding for Diffusion Language Models in Long Document Generation](https://doi.org/10.54097/w9c56t64) — *2026 · Jisuanji shenghuojia.*

## Statistics

Papers per year (by first public appearance):

| Year | Papers | |
|------|--------|---|
| 2018 | 1 | `█` |
| 2022 | 2 | `█` |
| 2023 | 16 | `██` |
| 2024 | 113 | `████████████` |
| 2025 | 244 | `██████████████████████████` |
| 2026 *(partial)* | 369 | `████████████████████████████████████████` |

> The corpus snapshot ends **2026-07-25**, so 2026 is a partial year and is
> further under-counted by catalogue indexing lag — treat its row as a lower bound.

Papers per taxonomy branch:

| Category | Papers |
|----------|--------|
| `survey` — Surveys & Position Papers | 18 |
| `verify-lossless` — Lossless Acceptance | 34 |
| `draft-independent` — Independent Draft Models | 120 |
| `draft-self` — Self-Drafting | 37 |
| `draft-heads` — Auxiliary Prediction Heads | 52 |
| `draft-retrieval` — Retrieval, N-gram & Model-Free | 22 |
| `draft-mtp` — Multi-Token Prediction Objectives | 27 |
| `draft-cascade` — Cascades & Hierarchies | 7 |
| `verify-tree` — Token-Tree Verification | 36 |
| `verify-relaxed` — Relaxed & Lossy Acceptance | 12 |
| `verify-multidraft` — Multi-Draft & Optimal Acceptance | 5 |
| `train-distill` — Distillation | 19 |
| `train-online` — Online & Test-Time Adaptation | 5 |
| `train-arch` — Drafter Architecture | 1 |
| `sys-batching` — Batching, Scheduling & Throughput | 121 |
| `sys-distributed` — Distributed & Pipelined Serving | 13 |
| `sys-memory` — KV Cache, Offloading & Quantization | 42 |
| `sys-edge` — On-Device & Edge | 36 |
| `sys-impl` — Production Implementations | 10 |
| `app-longcontext` — Long Context | 9 |
| `app-multimodal` — Multimodal, Speech & Video | 36 |
| `app-reasoning` — Reasoning & Test-Time Compute | 40 |
| `app-agents` — Agents, Tool Use & Structured Output | 6 |
| `app-rag` — Retrieval-Augmented Generation | 2 |
| `app-diffusion` — Diffusion & Non-Autoregressive Models | 12 |
| `app-moe` — Mixture-of-Experts Targets | 4 |
| `app-domain` — Domain-Specific Applications | 3 |
| `theory-analysis` — Speedup Models & Analysis | 5 |
| `theory-optimal` — Optimality & Limits | 3 |
| `eval-benchmark` — Benchmarks & Measurement | 8 |

Regenerate with `make stats` (writes figures to [paper/figures/](paper/figures/)).

## License

[Apache-2.0](LICENSE) for the code; the bibliography is factual metadata.
