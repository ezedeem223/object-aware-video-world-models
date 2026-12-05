# Implementation and evidence map

[Architecture](ARCHITECTURE.md) · [Scientific history](SCIENTIFIC_HISTORY.md) · [Canonical results](../results/README.md) · [Access levels](EVIDENCE_ACCESS.md)

The links below lead to actual source symbols, fixed configurations and verification
implementations. Code presence, historical execution and scientific qualification
are separate. The current source preserves all 166 Python byte identities from
the completed candidate. No new model or scientific operation accompanies this map.

## Exact Data and Algorithm Engineering

Problem: recover exact source dependencies without an unbounded all-pairs search.
Mechanism: [`match`](../pollux/quality_recovery/r1_main40_saved_exact_recovery_index.py#L56)
uses necessary six-coordinate KD-tree filtering;
[`exact`](../pollux/quality_recovery/r1_main40_saved_exact_recovery_index.py#L32)
and [`witness`](../pollux/quality_recovery/r1_main40_saved_exact_recovery_index.py#L37)
retain the full predicate and earliest witness. The
[`cold verify`](../pollux/quality_recovery/r1_main40_saved_exact_recovery_cold_index.py#L70)
uses a different integer-interval search; [`brute_force`](../pollux/quality_recovery/r1_main40_saved_exact_recovery_cold_index.py#L185)
provides its small reference. Finite result: 780 pairs/25 edges, zero false/missed
edges under that certificate; six eligible DEV families versus eight required.
The graph is verified, not globally source-independent or scientifically sufficient.
Literal-999 handling, integer bounds, bounded dense bins, connected components
and action/restore clocks are substantive project-specific integration.

## Object-Aware Discrete Representation Learning

Problem: global reconstruction averages concealed small-object loss. Inspect
[`FSQ`](../pollux/quality_recovery/d2c2/codec.py#L20),
[`D2 codec`](../pollux/quality_recovery/d2c2/codec.py#L62),
[object losses](../pollux/quality_recovery/d2c2/losses.py) and
[`assert_partition`](../pollux/quality_recovery/r02/model.py#L30)/
[`decoder_path`](../pollux/quality_recovery/r02/model.py#L51).
The qualified R4 repair freezes encoder/FSQ while refining the decoder; ball
reconstruction improves 60.24% and all 10+6 conditions pass on exposed TRAIN.
The [history](SCIENTIFIC_HISTORY.md) retains continuous controls, mature-feature
fitting, staged transfer and the earlier failed decoder intervention. The public
continuous/discrete-transfer __init__ files are interface markers, not the full
historical training implementation; that evidence remains archived privately.
Token identity does not prove predictive sufficiency of physical state.

## Frame-Parallel Autoregressive Generative Modeling

Problem: predict action-conditioned next frames recursively without future-source
leakage. [`block_mask`](../pollux/quality_recovery/d2c2/dynamics.py#L22), the
[`C2 implementation class`](../pollux/quality_recovery/d2c2/dynamics.py#L52) and
[`Session`](../pollux/quality_recovery/c3/generation.py#L11) implement spatial/type/
time alignment, 64 parallel visual readouts, action-position heads and generated-ID
feedback. [Architecture config](../configs/reference/ARCHITECTURE.json) fixes
four layers/width 128/four heads/FF512 and 20 complete 65-position blocks. C3/C4
actually trained 8,192+8,192 global updates in one lineage. A class called C2 does
not establish a retained C2 experiment; C0 uses a separate 16-ID/vocabulary 64 route.

## Differentiable and Distributed Learning Systems

Problem: preserve useful recurrent credit and the registered global objective.
[`GraphCache`](../pollux/quality_recovery/c4/differentiable.py#L36),
[`hard_embedding`](../pollux/quality_recovery/c4/differentiable.py#L56),
[`hard_quantized`](../pollux/quality_recovery/c4/differentiable.py#L76) and
[`PairedSession`](../pollux/quality_recovery/c4/differentiable.py#L176) retain
functional K/V graph history, discrete forward values and frozen-decoder input
gradients. [`base_objective`](../pollux/quality_recovery/c4/objectives.py#L66),
[`auxiliary_objective`](../pollux/quality_recovery/c4/objectives.py#L106),
[`local_pair_denominators`](../pollux/quality_recovery/c4/learning.py#L22) and
[`make_step`](../pollux/quality_recovery/c4/learning.py#L45) implement global masses,
DDP compensation and synchronized accumulation. [Frozen objective definitions](../configs/reference/C4_OBJECTIVES.json)
are separate from inference. [`save`/`restore`](../pollux/quality_recovery/c4/checkpoint.py#L6)
cover model, 180 optimizer leaves, sampler and rank RNG at 4,096. This is bounded
two-rank FP32 evidence, not multinode, multi-seed or all-hardware determinism.

## Computational Efficiency and Inference Engineering

Problem: bound recursive context and measure actual completed outputs.
[`Session`](../pollux/quality_recovery/c3/generation.py#L11) manages re-prime and
KV state; [evaluation](../pollux/quality_recovery/c3/evaluation.py) records the GPU
request scope. C4 returns 1,760 frames/55 H32 requests at 44.42 frames per summed
request-second, cold included; regular/re-prime medians differ. Historical one-thread
TF4000/D1 CPU benchmarks and disposable single/dual D2/C2 profiles are [separate results](../results/README.md).
The CPU benchmark's full historical implementation is archived, not exposed as
a complete runnable path here. A5/FP32 profile references in
[dual_native.py](../pollux/quality_recovery/d2c2/dual_native.py) are engineering
fixtures, not retained training or an isolated causal two-GPU speedup.

## Counterfactual Evaluation and Experimental Science

Problem: distinguish branch response from accurate generated motion.
[`score`](../pollux/quality_recovery/c4/evaluation.py#L40),
[`pair`](../pollux/quality_recovery/c4/verification.py#L34),
[`macro`](../pollux/quality_recovery/c4/verification.py#L50) and
[`verify`](../pollux/quality_recovery/c4/verification.py#L65) separate matched/swapped
and signed effects, family→parent→arm reductions and independent saved arithmetic.
49,739 checked scalar comparisons are not independent samples or retrained seeds.
All 39 evaluated action pairs were exposed. C4 passed six individual conditions but
failed the joint predictive/action decisions; action sensitivity does not qualify
physical faithfulness. [Full results and missingness](../results/README.md) retain
the unfavorable C0/C3/C4 comparisons.

## All 21 contribution units: navigation and scope

The CAP identifiers below preserve the private 21-unit index. They are documentation
units, not 21 inventions, experiments or personal-skill certifications. Detailed
implementation/history and the canonical CL claims establish their actual scope.

- **CAP-01 — Exact dependency graph.** [r1_main40_saved_exact_recovery_index.py](../pollux/quality_recovery/r1_main40_saved_exact_recovery_index.py); finite saved source execution.
- **CAP-02 — Independent interval verification.** [r1_main40_saved_exact_recovery_cold_index.py](../pollux/quality_recovery/r1_main40_saved_exact_recovery_cold_index.py); independent finite saved verification.
- **CAP-03 — Temporal and restore alignment.** [r1_main_runtime.py](../pollux/quality_recovery/r1_main_runtime.py); historical execution reported.
- **CAP-04 — Collapse and continuous controls.** [historical representation record](SCIENTIFIC_HISTORY.md); Historical execution; public interface marker only, full original implementation restricted.
- **CAP-05 — TRAIN-only mature feature fitting.** [historical representation record](SCIENTIFIC_HISTORY.md); Historical execution; public interface marker only, full original implementation restricted.
- **CAP-06 — Measurement correction.** [history and evidence scope](SCIENTIFIC_HISTORY.md); Historical archived implementation/results; not a full public runtime.
- **CAP-07 — Object-aware frozen-latent repair.** [model.py](../pollux/quality_recovery/r02/model.py); retained training and verified reconstruction.
- **CAP-08 — Frame-parallel block-causal generation.** [dynamics.py](../pollux/quality_recovery/d2c2/dynamics.py); executed model and source.
- **CAP-09 — Generated-only context.** [generation.py](../pollux/quality_recovery/d2c2/generation.py); executed inference.
- **CAP-10 — Functional differentiable KV cache.** [differentiable.py](../pollux/quality_recovery/c4/differentiable.py); executed disposable checks and retained training.
- **CAP-11 — Hard-forward surrogate and inverse FSQ.** [differentiable.py](../pollux/quality_recovery/c4/differentiable.py); executed numerical engineering.
- **CAP-12 — Frozen-decoder input gradients.** [differentiable.py](../pollux/quality_recovery/c4/differentiable.py); executed numerical engineering.
- **CAP-13 — Distributed global denominators.** [objectives.py](../pollux/quality_recovery/c4/objectives.py); executed distributed training.
- **CAP-14 — Collective safety and continuation.** [checkpoint.py](../pollux/quality_recovery/c4/checkpoint.py); executed and verified.
- **CAP-15 — Historical CPU request benchmark.** [history and evidence scope](SCIENTIFIC_HISTORY.md); Historical archived implementation/results; not a full public runtime.
- **CAP-16 — Separate GPU request measurement.** [evaluation.py](../pollux/quality_recovery/c3/evaluation.py); native gpu inference measurement.
- **CAP-17 — Disposable topology comparison.** [dual_native.py](../pollux/quality_recovery/d2c2/dual_native.py); disposable engineering profile.
- **CAP-18 — Matched action and null controls.** [evaluation.py](../pollux/quality_recovery/c4/evaluation.py); retained model evaluation.
- **CAP-19 — Teacher and horizon diagnostics.** [verification.py](../pollux/quality_recovery/c4/verification.py); saved output evidence and derived arithmetic.
- **CAP-20 — Independent saved verification.** [verification.py](../pollux/quality_recovery/c4/verification.py); independent saved arithmetic.
- **CAP-21 — Environment and technical runtime recovery.** [c0_technical_h1.py](../tools/c0_technical_h1.py); reused actual technical validation.

## Detailed retained mechanisms and measurement scopes

The following detailed account is preserved from the completed source candidate. Its headings are subordinate to the six-pillar navigation above.

### Data and algorithms

[`prepare`, `match`, `exact`, `witness`](../pollux/quality_recovery/r1_main40_saved_exact_recovery_index.py) implement the primary finite dependency graph. Eligible 21-frame/action and 64-frame/natural windows retain separate domains. A six-coordinate cKDTree query at Chebyshev radius one is a necessary filter only: every survivor still receives the complete coordinate predicate. The -999 missing sentinel is literal, not a wildcard. Proven integer bounds avoid overflow; ordering preserves the original earliest existential witness. Dense bins are processed in bounded 64-candidate blocks, never discarded.

[`verify`, `_full`, `_witness`, `brute_force`](../pollux/quality_recovery/r1_main40_saved_exact_recovery_cold_index.py) independently implement eight-coordinate sorted-integer interval postings, full wider-integer comparisons, eligibility and witness semantics. Shared IO/serialization primitives are disclosed. The completed primary used 231,051 projection queries, 2,953 full exact predicates and 39,673 subpartition records. All 780 unordered root pairs and 25 graph edges were checked, with zero false/missed edges in that finite certificate. This is custom exact algorithm engineering, not invention of KD trees or proof of global source independence. The final MAIN40 source gate remained UNDERCOVERED: six eligible DEV families versus eight required. R1-S later had seven, still below eight.

Source alignment was also substantive: wrapper action clocks, frameskip boundaries, state/RNG/history restoration and native-to-RGB64 geometry were audited. A post-restore RAM access could expose stale state; successor alignment and replay evidence separated that observation behavior from physical transitions. Six microstep tapes validated 192 four-frame endpoints and six final states; this is a finite alignment proof, not a global collision-physics certificate.

### Representation learning

The history includes a collapsed VQ baseline, several controls, a continuous representation control, TRAIN-only MiniBatchKMeans fitting on mature features, staged discrete adaptation and later FSQ/object-aware recovery. It is not simply a VQ-to-FSQ substitution. Early low global MAE concealed missing foreground objects. A corrected full-width measurement admitted 1,803 cases and recovered all 31 positive anchors that a central border crop had excluded. Token distinction alone did not establish ball fidelity. A prior retained decoder attempt completed but did not meet its representation gate; its negative result remains distinct from later qualified R4.

Inspect [`losses.py`](../pollux/quality_recovery/d2c2/losses.py), [`r02/model.py`](../pollux/quality_recovery/r02/model.py), the R01/R02 GPU runtime files and [scientific history](SCIENTIFIC_HISTORY.md). Historical early representation implementation outside this bounded source surface is archived privately, not represented as a new public runtime dependency.

### Generative modeling

[`d2c2/dynamics.py`](../pollux/quality_recovery/d2c2/dynamics.py) and the C3/C4 execution modules implement frame-parallel action conditioning. [`c4/attention.py`](../pollux/quality_recovery/c4/attention.py) routes attention by context; [`c4/differentiable.py`](../pollux/quality_recovery/c4/differentiable.py) implements the training-only recurrent graph. [Architecture](ARCHITECTURE.md) explains block alignment and generated-only rollover. Historical TF4000 training completed 4,000 updates with a learned video representation; that early result does not establish robust long-horizon motion.

### Distributed and numerical engineering

Inspect `GraphCache`, `hard_embedding`, `hard_quantized` and the functional attention path in [`differentiable.py`](../pollux/quality_recovery/c4/differentiable.py); loss numerators/denominators in [`objectives.py`](../pollux/quality_recovery/c4/objectives.py); global scheduling in [`learning.py`](../pollux/quality_recovery/c4/learning.py); and exact state handling in [`checkpoint.py`](../pollux/quality_recovery/c4/checkpoint.py). The corresponding tensor/diagnostic modules contain the registered numerical references.

Executed disposable checks demonstrated late-to-early gradient connectivity, distinct action paths and replica consistency. They did not themselves train a better model. Batch 2 versus two Batch 1 requests produced exact IDs with maximum RGB difference 8.940696716308594e-7. Exact scheduled continuation and parity checks distinguish reference update shapes and tail batches; no hidden optimizer operations are counted as retained global updates. Full replay includes sampler and rank RNG, rather than model weights alone.

### Efficient inference

Historical Phase 7 measured the TF4000/D1 model on one i5-12450H CPU thread in FP32: 240 primary requests, 4,480 frames. H8/H16/H32 aggregate throughput was 17.327291/18.301179/15.182809 frames per summed request-second. The decoder dominated the traced CPU workload at about 62%; that campaign concluded NO_OPTIMIZATION_JUSTIFIED. The instrumented trace was excluded from primary latency.

Later C4 GPU requests used a different model, interface and instrumentation: 55 H32 requests, 1,760 returned frames, 39.622185622 summed request-seconds, 44.42 frames/request-second. Median step latency was 18.2503 ms, p90 28.0926 ms; cold/outlier maximum 774.872 ms remains reported. Regular versus re-prime medians were 17.3561 versus 27.3411 ms. No CPU→GPU speedup is calculated across these workloads. Playback at 70 ms/frame is a visualization choice, not inference latency.

The separate disposable single/dual profile measured D2 0.199241410→0.167331388 s/update (1.19070×) and C2 0.137041205→0.096789437 (1.41587×). CPU allocation also changed from one to two; these are verified topology comparisons, not isolated causal accelerator effects or retained training outcomes.

### Experimental science and reproducibility

The evaluation separates true-code reconstruction, teacher forcing, free-running object MAE, paired matched/swapped assignment, signed deltas and ball-specific null controls. Family→parent→arm reductions do not turn repeated frames into independent samples. All 39 C4 pairs were exposed. Independent saved-output verification compared 49,739 scalar items, with maximum pixel-scalar disagreement zero and teacher-NLL difference 1.0183718757161841e-8. It independently checked saved arithmetic; it did not repeat training.

C4 improved some teacher/action signals while worsening ball prediction. Gradient clipping affected 345/512 paired events and 0/7,680 ordinary events; this suggests an optimization diagnostic, not proof that clipping caused the failures. C4 remains NOT_ADOPTED. Reproducibility is supported by source identities, exact continuations, guardrails, environment recovery and checks, while unrestricted independent scientific replication is not established.
