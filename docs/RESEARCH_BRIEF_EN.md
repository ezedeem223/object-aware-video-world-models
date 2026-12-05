# Object-Aware Autoregressive Video World Models
Research brief | Mohamad Sabbagh | December 2026

[Repository and source](https://github.com/ezedeem223/object-aware-video-world-models) · Software v0.1.0

**Question.** Can a compact discrete video model preserve small moving objects, respond to actions and generate efficiently from its own outputs?

**Built and executed.** A 1.293 M-parameter CNN–FSQ–CNN codec and 0.937 M-parameter four-layer frame-parallel Transformer; actual representation/dynamics training, generated-only cached rollouts, two-T4 FP32 execution, exact optimizer/sampler/rank-RNG continuation and fixed counterfactual evaluation. C3 and C4 completed 16,384 combined retained dynamics updates in one lineage.

**Strongest measured result.** R4 refined only the decoder with encoder/FSQ frozen. Ball reconstruction MAE fell 0.0304095→0.0120899 (**60.24%**), background 0.00514039→0.00311369 (**39.43%**);10/10 original conditions and 6/6 preservation checks passed. This is qualified true-code reconstruction on exposed TRAIN, not future-motion prediction.

**Substantive engineering.** Exact finite source-dependency graphs combine necessary KD-tree filtering with complete predicates/earliest witnesses and independent integer-interval verification of 780 pairs. Source-clock/state alignment, TRAIN-only mature-feature fitting and staged representation recovery support the model. Functional differentiable KV caches, hard-forward surrogate gradients, frozen-decoder input gradients and globally normalized DDP support full recurrent training. They are project-specific integrations of credited methods, not claims to have invented those methods.

**Measured operation.** C4 returned 1,760 frames in 55 H32 requests at 44.42 frames per summed request-second; median decoded step 18.2503 ms, p90 28.0926 ms, cold/outlier maximum 774.872 ms. Historical one-thread CPU TF4000/D1 benchmarks are retained separately; no incompatible CPU/GPU speedup is claimed.

**The hard result.** Assignment gain 0.00000635→0.00741952 and signed effect 0.00000856→0.00672172 crossed their individual bounds. Ball error worsened and player/matched conditions failed: **C 4_COMPLETE_NOT_ADOPTED / NO_UPGRADE**. R4 remains qualified; C0 remains the registered presentation default. All 39 evaluated C4 pairs were auxiliary-exposed; support is 55 arms/20 parents/9 families, 31 positive contrasts/16 parents/7 families and 8 ball-null anchors. This does not establish held-out physical fidelity.

**Inspect now.** Editable/PDF research report, architecture and implementation maps, complete aggregate CSV, standard-library evidence view, source/runtime status, model/data cards and claim IDs. Native game images, weights/data and private receipts require owner review. Independent saved verification checked 49,739 scalar items; it did not repeat training. MIT covers eligible released source; third-party notices and restricted-asset exclusions remain applicable.

**Contribution.** Research priorities, experimental operation and evidence review led by Mohamad Sabbagh; project-specific algorithms, integration and experiments retain their evidence, failures and upstream attribution. The artifact supports practical discussion of representation, recursive prediction, action diagnostics and inference cost.
