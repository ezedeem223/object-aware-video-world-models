"""Reject static reconstructions even when background-dominated MAE improves."""
import hashlib
import numpy as np
from pollux.offline import BACKGROUND


def ball_evidence(actual, predicted, masks):
    bg = BACKGROUND[None, :, None, None]
    masks = np.asarray(masks, dtype=bool)[:, None]
    denominator = max(1e-8, float((np.maximum((actual - bg).min(1, keepdims=True), 0) * masks).sum()))
    signals = np.maximum((predicted - bg).min(1, keepdims=True), 0)
    own = float((signals * masks).sum()) / denominator
    shuffled = float((np.roll(signals, 1, axis=0) * masks).sum()) / denominator
    return {"ball_signal_recovery": own, "ball_signal_recovery_shuffled": shuffled,
            "ball_signal_matched_minus_shuffled": own - shuffled,
            "unique_reconstructed_frames": len({hashlib.sha256(np.ascontiguousarray(frame).tobytes()).hexdigest()
                                                 for frame in predicted})}


def viability_checks(report):
    initial, final = report["initial_validation"], report["final_validation"]
    return {"finite_gradients": bool(report["all_gradients_finite_positive"]),
            "vocabulary_not_collapsed": final["used_codes"] >= 4,
            "input_dependent_token_grids": final.get("unique_token_grids", 0) >= 4,
            "global_mae_improved": final["global_mae"] < initial["global_mae"],
            "ball_beats_background_by_10pct": final["ball_mae"] < .9 * final["ball_background_baseline_mae"],
            "ball_signal_recovery_at_least_25pct": final["ball_signal_recovery"] >= .25,
            "ball_signal_depends_on_matching_input": final.get("ball_signal_matched_minus_shuffled", 0) >= .1}


def matches_uploaded_recipe(report, capsule, expected_model):
    expected_source = {k: v for k, v in capsule["source_files"].items()
                       if k.startswith("pollux/") or k == "scripts/readiness_gpu.py"}
    return (expected_model is not None and report["config"]["model"] == expected_model and
            report["identity"]["source_sha256_lf"] == expected_source)
