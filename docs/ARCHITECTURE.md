# Architecture and executed interfaces

![Detailed architecture: predicted discrete IDs feed later context; decoder RGB is output only; training gradients are separate](figures/architecture.svg)

[Full-size technical diagram](figures/architecture.svg) · [Compact overview](figures/overview.svg).
The compact overview introduces the inference path; the technical diagram and
sections below distinguish the training graph, cache, readouts and separate C0 route.

## R4 representation

The codec maps 64×64 RGB through a 554,051-parameter encoder to an 8×8 grid of three scalar channels. FSQ levels [8,8,8] define an implicit 512-entry vocabulary, giving 64 raster-ordered IDs per frame. The 739,203-parameter decoder maps the inverse-FSQ grid back to RGB. Total codec capacity is 1,293,254 parameters. FSQ is an established quantizer, not a project invention. Its finite vocabulary does not by itself prove preservation of small moving objects.

R3 trained the complete codec with object-aware supervision. R4 froze the exact encoder and FSQ and refined only the decoder for 2,793 global updates, preserving token identity. Its ninth loss term used verified-nonobject support on 22,252 owners; the inherited eight supervision vectors remained unchanged. Ninety-one projected-overlap owners were excluded from the new term only. R4 passed all ten A5 conditions and six preservation checks on exposed TRAIN. This is reconstruction qualification, not a prediction certificate.

## Action-conditioned frame prediction

The C3/C4 dynamics implementation has 937,221 parameters: four Transformer layers, width 128, four heads and feedforward width 512. A complete context block has 64 visual positions and one action position. Twenty blocks yield 1,300 positions. Spatial/type and temporal positions maintain token meaning. Attention is block causal: next-frame outputs cannot inspect future blocks. Same-cell visual heads predict all 64 next IDs in parallel; action-position heads predict reward and termination. This is a Transformer implementation informed by parallel-observation methods; it is not the REM RetNet architecture.

Generation starts from five observed frames and four past actions. A supplied action completes the next input block. Generated IDs become the following visual input; decoded RGB is output only. No source-future RGB, reward, emulator state or teacher target is fed back. At H17 the runtime reconstructs context from generated complete blocks; H22–H32 have subsequent re-primes, giving 12 re-primes in an H32 request. Context grows back to its 20-block ceiling. The bounded KV payload is 5,324,800 bytes for B1 FP32; temporary activations and allocator overhead are separate.

## Differentiable closed-loop training

The ordinary teacher objective is supplemented at registered paired events by unrolls through the model's own hard selections. A hard selected embedding receives an exactly zero forward correction, `soft - stop_gradient(soft)`, so the forward trajectory remains discrete while the backward path reaches logits. The dense surrogate uses a detached embedding table; selected rows retain their ordinary embedding gradient. An exact FSQ inverse lookup provides hard-forward quantized values. Numeric distances between arbitrary code IDs are never treated as geometry.

The training-only GraphCache stores functional tuples of K/V tensors. It preserves graph history and avoids detached or in-place cache writes across the registered unroll. Evaluation mode makes paired dropout deterministic while autograd remains enabled. The R4 weights remain frozen, but the decoder input stays differentiable. This differs from putting the entire decoder inside no_grad, which would sever the useful input gradient. Production inference continues to use its validated cache route; training autograd instrumentation is not a new inference architecture.

## Two-rank update and continuation

Each global update preserves the registered effective batch and FP32 objective. Ordinary/object and fourteen paired denominator quantities are reduced before forward passes; rank compensation accounts for DDP averaging. The first microbatch wraps both forward and backward in no_sync. Paired work runs inside the second outer DDP forward, avoiding rank-dependent hidden collectives at variable horizons. One gradient clip at 10 and one native AdamW update finish a logical global update. Coordinated finite/failure checks prevent one rank waiting on a collective after its peer exits.

The scheduled midpoint at 4,096 restores model state, all 180 optimizer-state leaves, sampler cursors and each rank's RNG state in a fresh process. C4 adds 8,192 retained updates to C3's 8,192; these are one warm-start lineage, not independent seeds. C4 used fresh AdamW at 3e-5. A class named C2 in the implementation is historical naming; it does not mean the conditional retained C2 experiment ran after failed D2.

## Historical C0 route

C0 is a separate 920,005-parameter serial-token dynamics interface over D1's 16 IDs and vocabulary 64. It remains the registered presentation default. The [historical C0 record](C0_HISTORICAL_ROUTE_EN.md) and controller explain its train_first, train_second, evaluate, reference and verify roles. C0 is not silently presented as the R4/64-ID route, nor as a scientifically qualified universal model.

See [implementation symbols](IMPLEMENTATION.md), [canonical numeric evidence](../results/README.md) and the [model card](../MODEL_CARD.md). Source docstrings may describe a function's prospective state at authoring time; current execution claims require the later bound receipts, not a changed historical source comment.
