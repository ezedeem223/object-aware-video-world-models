# Object-Aware Autoregressive Video World Models
Discrete representations, action-conditioned dynamics and measured inference

[Repository and source](https://github.com/ezedeem223/object-aware-video-world-models) · Software v0.1.0

**Mohamad Sabbagh | Independent research implementation | December 2026**

## Research question and main result

Can a compact video world model retain a small moving object, respond to actions and stay efficient when it generates recursively? This study connects source-dependency qualification, learned discrete representations, action-conditioned Transformers and controlled evaluation in Pong. Its strongest measured result is a frozen-interface decoder repair: **ball reconstruction MAE decreased 60.24%** from R3 to R4, with all ten original representation conditions and six preservation checks satisfied. The subsequent closed-loop dynamics intervention completed but was **not adopted** because ball, player and matched-error requirements failed.

![Executed interfaces and generated-ID feedback](figures/architecture.svg)

## What was built and executed

The R4 codec has 1,293,254 parameters, including a 554,051-parameter encoder and 739,203-parameter decoder. FSQ[8,8,8] maps RGB64 to an 8×8 grid of 64 IDs from vocabulary 512. C3/C4 use a four-layer, width 128, four-head Transformer with 937,221 parameters: 2,230,475 parameters in the combined system. Visual positions and the action position share a block-causal temporal context. Sixty-four next visual IDs are predicted in parallel. Generated IDs feed the next block; decoded RGB is output, never future-source feedback.

C3 completed 8,192 scratch dynamics updates. C4 then completed 8,192 warm-start updates on two active T4 ranks in FP32, with exact scheduled midpoint continuation. These 16,384 combined updates are one lineage, not independent seeds. C0 remains a separate historical D1/vocabulary 64/16-ID presentation route. A class named C2 is used in the larger implementation; the conditional retained C2 experiment did not run after D2 failed.

## Evidence boundary

The fixed ordinary cohort has 55 arms, 20 parents and 9 families; positive action support has 31 contrasts, 16 parents and 7 families; ball-null support has 8 anchors. All 39 evaluated C4 pairs were exposed to its auxiliary objective. Scores use the original family→parent→arm hierarchy. This is exposed-TRAIN feasibility, not held-out generalization. Native result IDs are CL-01–CL-36; the full aggregate table preserves unfavorable and undefined values. Source, architecture and numerical engineering are documented alongside the scientific failures.

<!-- PAGE -->

## Representation recovery was a sequence of controlled failures

Early VQ collapse survived several controls despite favorable whole-image error. Continuous controls, corrected native object masks and TRAIN-only mature-feature fitting distinguished representation capacity from early centroid fitting. The historical D1 route fitted 98,304 latent vectors with 64 features each from 6,144 TRAIN frames, then used staged discrete adaptation. Later full-capacity D2 reduced background error but failed foreground qualification. R3 recovered foreground objects, yet failed its unchanged background condition. R4 therefore froze the encoder/FSQ and refined the decoder, retaining the original token interface.

![Representation improvement and the D2 static-background counterexample](figures/representation_tradeoff.svg)

| True-code error, lower better | D2 | R3 | R4 |
|---|---:|---:|---:|
| Ball | 0.189727 | 0.030410 | 0.012090 |
| Background | 0.001528 | 0.005140 | 0.003114 |
| Whole image | 0.002550 | 0.005197 | 0.003154 |
| Positive matched MAE | 0.078404 | 0.013947 | 0.008037 |

R4 trained only the decoder for 2,793 global updates. A ninth verified-nonobject loss used 22,252 owners; the inherited eight supervision vectors and all scientific thresholds stayed unchanged. Ball and background errors decreased 60.24299% and 39.42695% relative to R3. D2 still has lower background/whole-image errors, demonstrating why a single global score is inadequate. R4's result establishes better reconstruction from retained codes on this support; it does not prove full physical-state observability or predictable latent dynamics. CL-01–CL-04,CL-13,CL-21; EV-R4-SUM/GATE/FIT/VERIFY.

Measurement integrity mattered. An earlier EX-B central horizontal ball crop excluded 291 cases, including all 31 positive anchors. Correcting to full native width admitted 1,803 measurable cases without new inference. The prior decoder intervention still failed its gate. Distinct positive-anchor codes, including Hamming distances 2–7, did not themselves establish faithful reconstructed balls. Later R4 success does not erase those earlier negative results.

The exact source graph is a complementary contribution. Six-coordinate KD-tree filtering preserved full predicates, literal missingness and earliest witnesses. An independently implemented integer-interval checker verified all 780 finite root pairs and 25 edges with zero false/missed edges in that certificate. The original DEV-family coverage nevertheless remained below its requirement. Successful algorithm verification is not automatic source qualification.

<!-- PAGE -->

## Action sensitivity improved; accurate dynamics remained unresolved

C4 supplements teacher forcing with full-gradient unrolls on registered action pairs. A hard-forward surrogate propagates gradients through logits; a functional KV cache preserves recurrent graphs. Frozen R4 weights still transmit gradients to decoder inputs. Global DDP denominators are reduced before forwards, paired work stays inside the registered synchronization route, and continuation restores model, Adam, sampler and per-rank RNG state. These mechanisms were executed and checked, not merely proposed. They integrate established methods; no worldwide novelty claim is made.

![Regional prediction errors retain the C0 comparator and C4 failures](figures/forecast_regional_tradeoff.svg)

| Fixed forecast/action measure | C0 | C3 | C4 | C4 condition |
|---|---:|---:|---:|---|
| H8 ball MAE | .189633 | .166974 | .183460 | FAIL;≤.170670 |
| H8 player MAE | .067858 | .154629 | .133956 | FAIL;≤.071780 |
| H8 opponent MAE | .067784 | .085943 | .066109 | PASS |
| Positive matched MAE | .080564 | .078514 | .075969 | FAIL;≤.073855 |
| Assignment gain | .004502 | .00000635 | .007420 | PASS;≥.003972 |
| Signed-effect improvement | .006331 | .00000856 | .006722 | PASS;≥1/255 |

C4 ball error worsened 9.8737% relative to C3. Improved branch contrast cannot substitute for correct motion. No ball-null anchor was flagged among 8 exposed anchors; this does not mean zero scene effects or zero hallucination. C0 null is UNDEFINED in this core comparison; a historical 0.375 result belongs to a separate scope. Both original predictive and action conjunctions remain false. CL-05–CL-11; EV-C4-SUM/GATE/SEAL.

Teacher marked-token correctness improved 659/1,868→898/1,868, while persistent correctness regressed 47,792/50,869→46,560/50,869 and overall 60,796/102,400→60,358/102,400. Unweighted NLL worsened while weighted NLL improved. At H8, pooled source-change recall rose 21.79%→38.82%, with false positives 54→83. These are conditional/token diagnostics, not physical tracking. Clipping affected 345/512 paired versus 0/7,680 ordinary events; its causal role is untested. CL-26,CL-27,CL-36; complete counts in the additive evidence table.

<!-- PAGE -->

## Efficiency and verification

The final C4 suite completed 55 H32 requests, returning 1,760 frames in 39.622185622 summed request-seconds: **44.42 frames/request-second**, cold included. Median decoded step latency was 18.2503 ms, p90 28.0926 ms and maximum 774.872 ms. Regular/re-prime medians were 17.3561/27.3411 ms. H32 uses 12 re-primes, with a 5,324,800-byte bounded KV payload. These are GPU request measurements, not real-time human-play certification or a speedup over C3. CL-18–CL-20.

![GPU measured latency retains cold/outlier and re-prime behavior](figures/measured_latency.svg)

Historical Phase 7 is separate: TF4000/D1 on one i5-12450H CPU thread in FP32 completed 240 primary requests/4,480 frames. H8/H16/H32 throughput was 17.327291/18.301179/15.182809 frames/request-second. Component profiling found about 62% decoder cost and concluded NO_OPTIMIZATION_JUSTIFIED. Later disposable topology measurements compared one GPU/CPU with two GPUs/CPUs: D2 1.19070× and C2 1.41587× throughput ratios. Different models, CPU allocation and boundaries prevent a causal cross-device claim.

C4 head/tail workers measured 562.739204162+634.542581755=1,197.281785917 seconds. Doubling that for two active workers gives about 0.66516 nominal device-hours, not provider billing. The broader conservative planning account is 88,386.832 device-seconds, including opaque allocations; exact billed use is unknown. Independent saved-output verification compared 49,739 scalar items; maximum pixel-scalar disagreement was 0 and teacher-NLL difference 1.0183718757161841 e-8. This independently verifies saved arithmetic, not training replication. CL-16–CL-18,CL-29.

## Interpretation, access and contribution

The project demonstrates actual training, a qualified frozen-interface representation repair, full-gradient action-oriented learning, two-rank numerical engineering and transparent failure analysis. It does not establish robust physical prediction, unseen-source generalization, camera/text-conditioned video, policy learning or general robotics transfer. The next scientific question is whether representation, objective and exposure effects can be separated on independently qualified trajectories; no additional experiment is proposed or executed in this release.

The source-and-evidence release includes architecture/implementation maps, exact manifests, legacy and additive CSV interfaces, model/data cards and historical runtime validation. Weights, raw observations, game imagery and private receipts remain restricted. Public plots are factual diagrams, not generated-game footage. The private review covers 62 saved visual assets and preserves first-positive, first-null and H32-failure examples. The root MIT license and retained notices cover eligible source; restricted asset clearance remains separate.

Mohamad Sabbagh directed the research priorities and experiments and reviewed the results. Established origins include IRIS-inspired Simulusion components, FSQ and parallel-observation prediction; their code/license boundaries are retained. References: Micheli et al., IRIS, ICLR 2023; Mentzer et al., FSQ, 2023; Cohen et al., Parallel Observation Prediction, ICML 2024. This is an independent research artifact, not a peer-reviewed paper. Full precision and evidence access are in results/ and docs/CLAIMS_EVIDENCE_MATRIX.md.
