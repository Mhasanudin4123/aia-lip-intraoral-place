"""Score the locked GroupNorm Task A sensitivity after all 50 folds finish."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import latih_50fold_taskA as taska
from nilai_ulang_macro_f1_hadir import paired, speaker_cluster_pooled_ci

ROOT = Path(r"<PROJECT_ROOT>/P4_KingSaud")
OUT = ROOT / "hasil" / "groupnorm_taskA"
PROTOCOL = OUT / "protokol_terkunci.json"
BN = {
    "audio": ROOT / "hasil" / "taskA_50" / "encoder_audio.json",
    "joint_masked": ROOT / "hasil" / "mask_utama_audio_tetap" / "taskA_joint.json",
    "joint_unmasked": ROOT / "hasil" / "taskA_50" / "encoder_joint.json",
    "mouth_masked": ROOT / "hasil" / "mask_utama" / "taskA_mouth.json",
    "mouth_unmasked": ROOT / "hasil" / "taskA_50" / "encoder_mouth.json",
}


def load_rows(path: Path) -> list[dict]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    folds = payload["folds"]
    if len(folds) != 50:
        raise SystemExit(f"{path} has {len(folds)} folds")
    rows = []
    for fold in folds:
        y_true = np.asarray(fold["y_true"], np.int64)
        y_pred = np.asarray(fold["y_pred"], np.int64)
        metrics = taska.fold_metrics(y_true, y_pred)
        rows.append(
            {
                "fold": int(fold["fold"]),
                "speaker": str(fold["test_speaker"]),
                "y_true": y_true,
                "y_pred": y_pred,
                **metrics,
            }
        )
    return rows


def arm_summary(rows: list[dict], pooled_seed: int) -> dict:
    acc = np.asarray([r["place_accuracy"] for r in rows], np.float64)
    f1 = np.asarray([r["macro_f1"] for r in rows], np.float64)
    y_true = np.concatenate([r["y_true"] for r in rows])
    y_pred = np.concatenate([r["y_pred"] for r in rows])
    pooled = speaker_cluster_pooled_ci(rows, pooled_seed)
    return {
        "fold_mean_pct": round(100.0 * float(acc.mean()), 2),
        "sd_pct": round(100.0 * float(acc.std(ddof=1)), 2),
        "pooled_pct": round(100.0 * float(np.mean(y_true == y_pred)), 2),
        "fold_macro_f1": round(float(f1.mean()), 3),
        "pooled_macro_f1": round(float(pooled["pooled_macro_f1"]), 3),
        "pooled_macro_f1_ci": [round(v, 3) for v in pooled["cluster_ci_95"]],
        "alveolar_to_labial": f"{int(np.sum((y_true == 1) & (y_pred == 0)))}/{int(np.sum(y_true == 1))}",
        "n_correct": int(np.sum(y_true == y_pred)),
        "fold_accuracy": acc.tolist(),
        "fold_macro_f1_values": f1.tolist(),
        "speakers": [r["speaker"] for r in rows],
    }


def contrast(left: dict, right: dict, seed: int) -> dict:
    acc = paired(left["fold_accuracy"], right["fold_accuracy"], seed)
    f1 = paired(left["fold_macro_f1_values"], right["fold_macro_f1_values"], seed)
    return {
        "accuracy_points": round(100.0 * acc["mean_delta"], 2),
        "accuracy_d": round(acc["cohens_d"], 2),
        "accuracy_p": round(acc["wilcoxon_p"], 3),
        "accuracy_ci_points": [round(100.0 * acc["cluster_ci_95"][0], 2), round(100.0 * acc["cluster_ci_95"][1], 2)],
        "macro_f1": round(f1["mean_delta"], 3),
        "macro_f1_d": round(f1["cohens_d"], 2),
        "macro_f1_p": round(f1["wilcoxon_p"], 3),
        "macro_f1_ci": [round(v, 3) for v in f1["cluster_ci_95"]],
        "equation_2": bool(acc["ci_entirely_above_zero"] and f1["mean_delta"] >= 0.05),
        "boot_seed": seed,
    }


def verdict(gn_gap: dict, bn_gap_points: float = -2.23) -> str:
    lo, hi = gn_gap["accuracy_ci_points"]
    gap = gn_gap["accuracy_points"]
    includes_zero = lo <= 0.0 <= hi
    smaller = abs(gap) < abs(bn_gap_points)
    if includes_zero and smaller:
        return "batchnorm_artifact_supported"
    if (not includes_zero) and hi < 0:
        return "batchnorm_not_sole_cause"
    return "inconclusive"


def main() -> None:
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    if protocol.get("locked_before_scoring") is not True:
        raise SystemExit("protocol lock missing")
    seeds = protocol["bootstrap"]
    gn = {arm: arm_summary(load_rows(OUT / f"{arm}.json"), seeds["pooled_macro_f1"]) for arm in BN}
    bn = {arm: arm_summary(load_rows(path), seeds["pooled_macro_f1"]) for arm, path in BN.items()}
    for arm in BN:
        if gn[arm]["speakers"] != bn[arm]["speakers"]:
            raise SystemExit(f"{arm} speaker order drifted")
    contrasts = {
        "gn_joint_masked_minus_unmasked": contrast(
            gn["joint_masked"], gn["joint_unmasked"], seeds["joint_masked_minus_unmasked"]
        ),
        "gn_joint_masked_minus_audio": contrast(
            gn["joint_masked"], gn["audio"], seeds["joint_masked_minus_audio"]
        ),
        "gn_joint_unmasked_minus_audio": contrast(
            gn["joint_unmasked"], gn["audio"], seeds["joint_unmasked_minus_audio"]
        ),
        "gn_mouth_masked_minus_unmasked": contrast(
            gn["mouth_masked"], gn["mouth_unmasked"], seeds["mouth_masked_minus_unmasked"]
        ),
        "bn_joint_masked_minus_unmasked": contrast(bn["joint_masked"], bn["joint_unmasked"], 20261234),
    }
    report = {
        "protocol": str(PROTOCOL),
        "bn_arms": {k: {kk: vv for kk, vv in v.items() if kk not in {"fold_accuracy", "fold_macro_f1_values", "speakers"}} for k, v in bn.items()},
        "gn_arms": {k: {kk: vv for kk, vv in v.items() if kk not in {"fold_accuracy", "fold_macro_f1_values", "speakers"}} for k, v in gn.items()},
        "contrasts": contrasts,
        "verdict": verdict(contrasts["gn_joint_masked_minus_unmasked"]),
        "support_rule": protocol["support_rule_locked_before_scoring"],
    }
    (OUT / "ringkasan.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
