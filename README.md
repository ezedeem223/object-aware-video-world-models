# Object-Aware Autoregressive Video World Models

**Discrete Representation Learning · Action-Conditioned Dynamics · Differentiable Closed-Loop Learning · Efficient Inference**

[![Evidence & Source Checks](https://github.com/ezedeem223/object-aware-video-world-models/actions/workflows/cpu.yml/badge.svg?branch=main&event=workflow_dispatch)](https://github.com/ezedeem223/object-aware-video-world-models/actions/workflows/cpu.yml)
[![MIT license](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Release](https://img.shields.io/github/v/release/ezedeem223/object-aware-video-world-models?label=release)](https://github.com/ezedeem223/object-aware-video-world-models/releases/tag/v0.1.0)
[![PyTorch](https://img.shields.io/badge/framework-PyTorch-ee4c2c.svg)](https://pytorch.org/)
[![Python 3.11+ source/evidence](https://img.shields.io/badge/source%2Fevidence-Python%203.11%2B-3776ab.svg)](REPRODUCIBILITY.md)

[Research report](docs/RESEARCH_REPORT_EN.pdf) · [One-page brief](docs/RESEARCH_BRIEF_EN.pdf) · [Architecture](docs/ARCHITECTURE.md) · [Implementation](docs/IMPLEMENTATION.md) · [Results](results/README.md) · [Reproducibility](REPRODUCIBILITY.md)

Recovering visual detail and predicting how that detail evolves are distinct challenges. This independent study investigates their relationship through a compact, action-conditioned autoregressive video model in **Pong**, used as a controlled experimental setting.

The implemented pipeline connects object-aware discrete representations, frame-parallel causal Transformers and differentiable generated-history training. Exact source-dependency algorithms, distributed optimization and measured cached inference support the experiments. Evaluation separates reconstruction fidelity, action responsiveness and free-running forecasting error.

- **60.24% lower ball reconstruction MAE** after decoder refinement with the encoder and FSQ frozen (R3 → R4).
- **2.23 million parameters** in the experimental R4 codec plus C3/C4 dynamics system.
- **16,384 retained global dynamics updates** across the C3 → C4 training lineage on two T4 GPUs.
- **44.42 generated frames per summed measured request-second** for C4: 55 H32 requests, 1,760 frames, cold requests included.

**Scope:** exposed-TRAIN feasibility. R4 met all recorded representation criteria. C4 improved selected action-response signals but **was not adopted** because the joint dynamics criteria failed. Held-out generalization is not established.

![Compact pipeline: observed frames become discrete context; predicted IDs feed later predictions, while decoded RGB is output only](docs/figures/overview.svg)

[Full-size overview](docs/figures/overview.svg) · [Detailed architecture and training paths](docs/ARCHITECTURE.md). Within a frame, 64 visual IDs are predicted in parallel; frames remain autoregressive in time. This dependency structure is not a measured serial-to-parallel speedup.

## Research findings

**Fine-object representation improved.** Frozen-latent decoder refinement reduced ball MAE from 0.030410 to 0.012090 and background MAE from 0.005140 to 0.003114. R4 passed 10 original representation conditions and six preservation checks on fixed exposed support. These are true-code reconstructions, not forecasts.

**Action responsiveness and accurate motion separated.** Assignment gain rose from 0.00000635 to 0.00741952 and signed-effect improvement from 0.00000856 to 0.00672172. H8 token-change recall increased from 21.79% to 38.82%. However, C4 ball error worsened versus C3, player error remained worse than C0, and absolute matched error failed. Sensitivity and token changes do not establish faithful physical motion.

**Successful verification retained unsuccessful scientific outcomes.** The exact source graph was certified over 780 finite root pairs, yet independent source-family coverage remained insufficient. Saved-output verification checked 49,739 scalar comparisons without retraining. All 39 evaluated C4 action pairs were exposed during training. [Comparators, denominators and failures](results/README.md) remain alongside favorable results.

![Reconstruction errors for D2, R3 and R4 on three explicitly separate zero-based MAE scales](docs/figures/representation_tradeoff.svg)

[Full-size representation plot](docs/figures/representation_tradeoff.svg). R4 recovers foreground detail; D2 still has lower background and whole-image errors. Reconstruction quality alone cannot qualify future dynamics.

## Six technical contributions

### Exact Data & Algorithm Engineering

Necessary-condition KD-tree filtering preserves complete predicates, literal missingness and earliest witnesses. A separately implemented integer-interval checker verifies the finite dependency graph. Bounded dense partitions and deterministic action/state alignment make the evidence auditable. Verification succeeded; source-coverage qualification did not. [Algorithms, symbols and certificate scope](docs/IMPLEMENTATION.md#exact-data-and-algorithm-engineering).

### Object-Aware Discrete Representation Learning

Collapse forensics, continuous/discrete controls, TRAIN-only mature-feature fitting and staged adaptation preceded the FSQ route. Object-aware supervision then enabled a qualified decoder refinement with frozen token identity. [Representation implementation and history](docs/IMPLEMENTATION.md#object-aware-discrete-representation-learning).

### Frame-Parallel Autoregressive Generative Modeling

A four-layer block-causal Transformer predicts next visual IDs with spatial/type/time encodings, action conditioning and generated-only context. Reward/end heads use action positions. [Generation classes and shape contracts](docs/IMPLEMENTATION.md#frame-parallel-autoregressive-generative-modeling).

### Differentiable & Distributed Learning Systems

Functional recurrent KV graphs, hard-forward surrogate gradients and frozen-decoder input gradients support generated-history learning. Global distributed denominators, safe accumulation and exact optimizer/sampler/rank-RNG continuation preserve logical updates. [Objectives, synchronization and restore](docs/IMPLEMENTATION.md#differentiable-and-distributed-learning-systems).

### Computational Efficiency & Inference Engineering

Complete-block caching and measured re-prime costs explain recursive operation. Historical CPU benchmarks, final GPU requests and disposable single/dual-device profiles retain separate model, hardware and timing boundaries. [Cache and profiling evidence](docs/IMPLEMENTATION.md#computational-efficiency-and-inference-engineering).

### Counterfactual Evaluation & Experimental Science

Matched/swapped comparisons, positive/null controls, family→parent→arm reductions and multi-horizon diagnostics distinguish response from accuracy. Exposure, missingness and failed adoption remain explicit. [Evaluation and verification implementations](docs/IMPLEMENTATION.md#counterfactual-evaluation-and-experimental-science).

## Explore, inspect and reproduce

**Explore the evidence now.** From the extracted source root, Python 3.11+ is sufficient; no Torch, weights or installation is needed:

```sh
python -I -B tools/render_evidence_table.py --input results/AGGREGATE_EVIDENCE.csv --output AGGREGATE_REVIEW.md
python -I -B tools/render_result_table.py
```

The first writes a new Markdown file and reports **189 existing aggregate rows**. The second prints the preserved 13 highlights and four teacher groups. They render saved evidence, not model predictions or new scientific scores. [Exact earlier validation scope](docs/LOCAL_RUNTIME_VALIDATION.md) is reused; it closed across separate attempts.

**Inspect the implementation.** The [code map](docs/IMPLEMENTATION.md) links algorithms, classes, losses, configs and verifiers. Numerical source is preserved. Historical representation branches are distinguished from the code available here.

**Reproduce model execution with the required assets.** [Reproducibility](REPRODUCIBILITY.md) and the [CPU guide](docs/CPU_QUICKSTART.md) separate standard-library contracts, historical restricted C0 compatibility and full scientific replication. Weights/raw data are not publicly supplied. No complete neural runtime, universal portability or independent replication is claimed.

## Research context and contribution

The study integrates credited ideas from [IRIS](https://openreview.net/forum?id=vhFu1Acb0xb), [FSQ](https://arxiv.org/abs/2309.15505) and [parallel observation prediction](https://proceedings.mlr.press/v235/cohen24b.html), with a pinned, attributed [Simulusion foundation](sources/upstream.json). The Transformer here is not REM's RetNet. These references are methodological context, not reproduced benchmark results.

Mohamad Sabbagh directed the research priorities, operated the accelerator experiments and reviewed the results. The [contribution and provenance record](docs/CONTRIBUTIONS_AND_PROVENANCE.md) distinguishes project-specific algorithms and integration from the credited methods and Simulusion foundation.

R4 is the qualified representation; C0 remains the registered presentation reference and uses a separate historical D1 interface. C3/C4 are completed experimental dynamics candidates. [Model](MODEL_CARD.md), [data](DATA_CARD.md), [access](docs/EVIDENCE_ACCESS.md) and [release status](docs/RELEASE_STATUS.md) define their boundaries. This source-and-evidence release uses [MIT](LICENSE) for material the owner has authority to license, with [upstream notices and asset exclusions](NOTICE). Restricted game/model assets are withheld. The manual hosted check covers saved evidence and source contracts only; Python 3.11+ denotes the declared source/evidence requirement, not full neural-runtime validation. [Citation](CITATION.cff) identifies the software separately from its sources.
