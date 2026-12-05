# Model card

**Identity: ** independent compact discrete Pong world-model study. **Version: ** research software 0.1.0; repository finish dated 5 December 2026, through the same historical C4 outcome. No new weights were trained during delivery.

## Components and roles

- D1/768: original 16-ID/vocabulary-64 representation. TF4000 is a separate early trained dynamics checkpoint and is not C0.
- R4: adopted CNN-FSQ-CNN representation on exposed TRAIN, 1,293,254 parameters, 64 IDs/frame/vocabulary 512. Decoder-only refinement from R3; encoder/FSQ frozen.
- C0: original registered presentation default, not a universally qualified model.
- C3/C4: trained experimental four-layer dynamics, 937,221 parameters. C4 warm-started C3 with fresh optimizer and completed 8,192 further global updates. No new inference parameters from the C4 objectives.

## Intended use

Research inspection of video representation, action conditioning, recursive generation, runtime and failure diagnosis in a compact Pong setting. The model is not qualified for robotics, navigation, physical control, safety-critical simulation or deployment as a reliable general world model.

## Results

R4: all ten original representation and six preservation checks pass. R3-to-R4 ball reconstruction MAE decreased 0.0304095285 to 0.0120899193; background 0.0051403935 to 0.0031136929. True source IDs are used, so this is reconstruction.

C4: assignment/signed-effect metrics passed individually; absolute matched, ball and player conditions failed. Original predictive and action conjunctions are false; stricter ball preservation failed. Final status is **C4_COMPLETE_NOT_ADOPTED / NO_UPGRADE**. Whole/background and some object/action point estimates improve without establishing correct future motion.

## Data and evaluation

All claims are TRAIN_FEASIBILITY_ONLY. Representation fit: 22,343 canonical owners. Final dynamics evaluation: 55 H32 requests; positive action support 31 contrasts/16 parents/seven families; null support eight anchors. All 39 evaluated action contrasts had auxiliary training exposure. Native hierarchical aggregation differs from pooled token diagnostics. DEV/FINAL and independent generalization were not evaluated.

## Reproducibility and limitations

Exact checkpoint/optimizer/RNG continuation and independent saved-output arithmetic verification have historical receipts. The source-only finish reuses exact prior runtime/aggregate receipts and records current static identities separately; no neural tests were rerun. No independent full training reproduction, public unrestricted scientific rerun, validated physical tracking or fair cross-stage speedup is established. See the claims matrix and limitations for every denominator and bound.

## Ownership and access

Project led by Mohamad Sabbagh; prior methods and software components remain attributed. Weights remain private pending asset-specific rights and owner authorization. Source-code permission does not automatically cover game-derived inputs, weights or generated media.
