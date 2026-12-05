# Expansion-to-value map

The three target research axes are next-frame prediction, interactive conditioning, and efficiency. The work below is an independent Pong feasibility study aligned with those questions. Stages are not all successful, and stage count is not a measure of research quality.

| Transition | Limitation and actual change | Executed evidence and value | Negative result / scope |
|---|---|---|---|
| D1/768 and TF4000 foundation | Original discrete codec and serial visual-token prediction; fixed episode/action/owner contracts | A trained original representation, retained Transformer training, exact restoration, saved generation and evaluation established the operational baseline | TF4000 is the early 4,000-update model, not C0. A pilot or successful restore is not proof of visual quality. Historical Q6 collision support remains rejected/unqualified |
| D1 to D2 | Increased spatial grid from 16 to 64 IDs/frame and vocabulary from 64 to 512; changed codec and fit | A full-capacity RGB64 CNN-FSQ-CNN implementation and actual fit; low background/whole error | D2 passed 4/10 representation conditions and lost small foreground objects. Architecture/capacity/training changed together, so capacity alone is not causally isolated |
| D2 to R3 | Same recorded architecture/schedule, bundled object/core/context supervision | Ball reconstruction improved markedly; R3 passed 9/10 original conditions | Background failed. Individual loss terms were not isolated; reconstruction is not motion prediction |
| R3 to R4 | Freeze encoder/FSQ; refine 739,203 decoder parameters under background balance and unchanged supervision | 2,793 global updates, 44,686 draws, two active T4 ranks; ball MAE 0.0304095 to 0.0120899, background 0.00514039 to 0.00311369; A5 10/10 and preservation 6/6 | Exposed TRAIN only; no extra information introduced into frozen tokens. Exact identity verified on 127 registered rows, 16 available fixture rows, and overlapping cache, not an unavailable historical full cache. D2 remains better on static background alone |
| C0 and matched C1 | Original D1 representation; native CE versus the one registered event-weighted factor | Actual 8,192-update matched runs, from the same original initialization, with exact midpoint continuation; genuine generated outputs | Matched objective comparison does not repair an inadequate representation. Preserve each negative qualification and all exposure caveats. These models are not TF4000 |
| C0/C1 to C3 | Qualified R4 and new four-layer frame-parallel dynamics, 64 visual predictions per frame, block-causal context, reward/end heads and complete-block cache | 8,192 actual dynamics updates; lower ball/static/whole errors than C0 on the registered comparison; working source-prime-only H32 path | Player error high and action assignment almost zero. Representation/interface changed, so teacher accuracy and wall time do not form a fair isolated cross-stage comparison |
| C3 to C4 | Same architecture and fixed R4; warm-start C3 with fresh optimizer; bundled object-normalized CE, hard-forward closed-loop, signed counterfactual/temporal and latent-assignment objectives | 8,192 further global updates, 512 paired events; increased assignment/signed-effect signals; fewer exactly zero contrasts; no extra inference parameters | Ball worsened, player and matched error failed bounds; predictive/action conjunctions false, NO_UPGRADE. All 39 evaluation contrasts exposed. No isolated loss attribution or optimality claim |
| Execution and audit | DDP parity/replay, exact Adam/RNG/sampler state, authenticated runtime supervision, streaming progress, saved-output verification | Actual two-active-T4 operation, exact continuation, usable checkpoints and generated outputs; 49,739 saved comparisons verified | Comparison count is not independent sample size. These are engineering/reliability results, not independent experimental replication or an all-version GPU bill |

## Attribution and actual owner contribution

Mohamad Sabbagh directed this independent project, requested and reviewed scientific changes, approved bounded experiments, operated accelerator runs, and reviewed the evidence and interpretation. The documented contribution is research leadership, experimental operation and result review; project-specific algorithms, integration and analysis are mapped to their implementation and evidence below.

The original foundation uses the MIT-licensed Simulusion project by Param Thakkar, pinned at `4637ad570797ac39bd4c539af3782eb2c3fad8e5`. IRIS, FSQ, and parallel observation prediction are prior methods and receive their research citations. The project-specific model interfaces, representation supervision/refinement, closed-loop intervention, distributed execution and evaluation/audit infrastructure are identified by source and receipts. Reuse permission does not turn an upstream method into a new invention by the applicant.

## Architectural schematic (not a measured image)

```mermaid
flowchart LR
    O[Observed RGB64 prefix] --> E[Frozen R4 encoder and FSQ]
    E --> Z[64 discrete IDs per frame; vocabulary 512]
    A[Registered actions] --> T[4-layer frame-parallel dynamics]
    Z --> T
    T --> N[Next 64 IDs; reward/end heads]
    N --> D[Frozen R4 decoder]
    D --> V[Generated RGB64 frame]
    N --> H[Generated-history cache; complete-block re-prime]
    H --> T
```

This describes C3/C4. C0's registered default uses the older D1/768 serial interface. No future source RGB is fed back during generation. The sequential dependency change is architectural; no 16x/64x wall-clock speedup is inferred.
