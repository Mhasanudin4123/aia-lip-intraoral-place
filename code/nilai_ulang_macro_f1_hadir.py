"""Rescore fold macro-F1 on classes present in each held-out speaker.

The published fold macro-F1 averages three place bins and writes 0 for an
absent bin. Balanced accuracy already averages only the bins present in
that fold (Supplementary Table S3). This script keeps the stored
predictions and recomputes:

  * fold macro-F1 over classes with support > 0 in y_true
  * pooled out-of-fold macro-F1 on all 814 clips
  * 95% speaker-cluster bootstrap intervals (10,000 resamples)

Predictions are not retrained. Seeds of the published fold-cluster
contrasts are reused. Pooled intervals use seed 20261255.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score
from scipy.stats import wilcoxon

ROOT = Path(r"<PROJECT_ROOT>/P4_KingSaud")
HASIL = ROOT / "hasil"
OUT = HASIL / "macro_f1_hadir"
N_BOOT = 10_000
POOLED_SEED = 20261255
LABELS = (0, 1, 2)
PLACE_OF_CLASS = np.asarray([0, 0, 1, 2, 1], dtype=np.int64)


def load_folds(path: Path, five_way: bool = False) -> list[dict]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    folds = payload["folds"]
    if len(folds) != 50:
        raise SystemExit(f"{path} has {len(folds)} folds")
    rows = []
    for fold in folds:
        y_true = np.asarray(fold["y_true"], np.int64)
        if five_way or (y_true.size and int(y_true.max()) > 2):
            y_true = PLACE_OF_CLASS[y_true]
        if "y_pred" in fold:
            y_pred = np.asarray(fold["y_pred"], np.int64)
            if y_pred.size and int(y_pred.max()) > 2:
                y_pred = PLACE_OF_CLASS[y_pred]
        else:
            y_pred = np.asarray(fold["proba"], np.float64).argmax(1)
        if len(y_true) != len(y_pred):
            raise SystemExit(f"{path.name} fold {fold['fold']} length mismatch")
        if y_true.size and (int(y_true.max()) > 2 or int(y_pred.max()) > 2):
            raise SystemExit(f"{path.name} fold {fold['fold']} is not a three-bin place ledger")
        rows.append(
            {
                "fold": int(fold["fold"]),
                "speaker": str(fold["test_speaker"]),
                "y_true": y_true,
                "y_pred": y_pred,
                "stored_macro_f1": float(fold["macro_f1"]) if "macro_f1" in fold else None,
                "stored_accuracy": float(fold["place_accuracy"]) if "place_accuracy" in fold else None,
                "stored_balanced": float(fold["balanced_accuracy"]) if "balanced_accuracy" in fold else None,
            }
        )
    return rows


def present_labels(y_true: np.ndarray) -> list[int]:
    return [k for k in LABELS if np.any(y_true == k)]


def macro_f1_absent_zero(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(f1_score(y_true, y_pred, average="macro", labels=list(LABELS), zero_division=0))


def macro_f1_present(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    present = present_labels(y_true)
    if not present:
        raise SystemExit("a fold has no labelled clip")
    return float(f1_score(y_true, y_pred, average="macro", labels=present, zero_division=0))


def balanced_present(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    recalls = []
    for k in present_labels(y_true):
        denom = int(np.sum(y_true == k))
        recalls.append(float(np.sum((y_true == k) & (y_pred == k)) / denom))
    return float(np.mean(recalls))


def paired(a, b, boot_seed: int) -> dict:
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    delta = a - b
    sd = float(delta.std(ddof=1))
    rng = np.random.default_rng(boot_seed)
    draws = rng.integers(0, len(delta), size=(N_BOOT, len(delta)))
    means = delta[draws].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    if np.allclose(delta, 0):
        p = 1.0
    else:
        p = float(wilcoxon(a, b, zero_method="wilcox", alternative="two-sided").pvalue)
    return {
        "mean_delta": float(delta.mean()),
        "sd_delta": sd,
        "cohens_d": float(delta.mean() / (sd + 1e-12)),
        "wilcoxon_p": p,
        "cluster_ci_95": [float(lo), float(hi)],
        "ci_entirely_above_zero": bool(lo > 0),
        "n_folds": int(len(delta)),
        "n_boot": N_BOOT,
        "boot_seed": boot_seed,
    }


def confusion_counts(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    counts = np.zeros((3, 3), np.int64)
    for truth, guess in zip(y_true, y_pred):
        counts[int(truth), int(guess)] += 1
    return counts


def macro_f1_from_confusion(counts: np.ndarray) -> float:
    scores = []
    for k in LABELS:
        tp = float(counts[k, k])
        fp = float(counts[:, k].sum() - counts[k, k])
        fn = float(counts[k, :].sum() - counts[k, k])
        denom = 2.0 * tp + fp + fn
        scores.append(0.0 if denom == 0.0 else (2.0 * tp / denom))
    return float(np.mean(scores))


def speaker_cluster_pooled_ci(rows: list[dict], seed: int) -> dict:
    y_all = np.concatenate([r["y_true"] for r in rows])
    p_all = np.concatenate([r["y_pred"] for r in rows])
    point = macro_f1_absent_zero(y_all, p_all)
    per_speaker = np.stack([confusion_counts(r["y_true"], r["y_pred"]) for r in rows], axis=0)
    rng = np.random.default_rng(seed)
    n = len(rows)
    stats = np.empty(N_BOOT, np.float64)
    missing = 0
    for i in range(N_BOOT):
        idx = rng.integers(0, n, size=n)
        counts = per_speaker[idx].sum(axis=0)
        if np.any(counts.sum(axis=1) == 0):
            missing += 1
        stats[i] = macro_f1_from_confusion(counts)
    lo, hi = np.quantile(stats, [0.025, 0.975])
    check = macro_f1_from_confusion(confusion_counts(y_all, p_all))
    if abs(check - point) > 1e-12:
        raise SystemExit("confusion macro-F1 drifted from sklearn")
    return {
        "pooled_macro_f1": float(point),
        "cluster_ci_95": [float(lo), float(hi)],
        "n_boot": N_BOOT,
        "boot_seed": seed,
        "replicates_missing_a_class": int(missing),
        "n_clips": int(len(y_all)),
        "n_correct": int(np.sum(y_all == p_all)),
        "pooled_accuracy": float(np.mean(y_all == p_all)),
    }


def score_arm(rows: list[dict], pooled_seed: int) -> dict:
    old = np.asarray([macro_f1_absent_zero(r["y_true"], r["y_pred"]) for r in rows], np.float64)
    new = np.asarray([macro_f1_present(r["y_true"], r["y_pred"]) for r in rows], np.float64)
    acc = np.asarray([float(np.mean(r["y_true"] == r["y_pred"])) for r in rows], np.float64)
    bal = np.asarray([balanced_present(r["y_true"], r["y_pred"]) for r in rows], np.float64)
    n_present = np.asarray([len(present_labels(r["y_true"])) for r in rows], np.int64)
    stored = [r["stored_macro_f1"] for r in rows]
    stored_ok = all(v is not None for v in stored) and np.allclose(old, stored, atol=1e-12)
    y_all = np.concatenate([r["y_true"] for r in rows])
    p_all = np.concatenate([r["y_pred"] for r in rows])
    pooled = speaker_cluster_pooled_ci(rows, pooled_seed)
    return {
        "n_folds": 50,
        "n_clips": int(len(y_all)),
        "speaker_equal_accuracy": float(acc.mean()),
        "speaker_equal_accuracy_sd": float(acc.std(ddof=1)),
        "speaker_equal_balanced_accuracy": float(bal.mean()),
        "speaker_equal_balanced_accuracy_sd": float(bal.std(ddof=1)),
        "old_fold_macro_f1": float(old.mean()),
        "old_fold_macro_f1_sd": float(old.std(ddof=1)),
        "new_fold_macro_f1": float(new.mean()),
        "new_fold_macro_f1_sd": float(new.std(ddof=1)),
        "folds_with_two_classes": int(np.sum(n_present == 2)),
        "folds_with_one_class": int(np.sum(n_present == 1)),
        "folds_with_three_classes": int(np.sum(n_present == 3)),
        "stored_macro_f1_matches_absent_zero": bool(stored_ok),
        "pooled_accuracy": float(np.mean(y_all == p_all)),
        "n_correct": int(np.sum(y_all == p_all)),
        "alveolar_to_labial": int(np.sum((y_all == 1) & (p_all == 0))),
        "alveolar_n": int(np.sum(y_all == 1)),
        "labiodental_n": int(np.sum(y_all == 2)),
        "pooled": pooled,
        "fold_macro_f1_present": new.tolist(),
        "fold_macro_f1_absent_zero": old.tolist(),
        "fold_accuracy": acc.tolist(),
        "fold_balanced_accuracy": bal.tolist(),
        "n_classes_present": n_present.tolist(),
        "speakers": [r["speaker"] for r in rows],
    }


def always_labial_rows(source: list[dict]) -> list[dict]:
    rows = []
    for row in source:
        rows.append(
            {
                "fold": row["fold"],
                "speaker": row["speaker"],
                "y_true": row["y_true"],
                "y_pred": np.zeros_like(row["y_true"]),
                "stored_macro_f1": None,
                "stored_accuracy": None,
                "stored_balanced": None,
            }
        )
    return rows


def public_arm(arm: dict) -> dict:
    skip = {
        "fold_macro_f1_present",
        "fold_macro_f1_absent_zero",
        "fold_accuracy",
        "fold_balanced_accuracy",
        "n_classes_present",
        "speakers",
    }
    return {k: v for k, v in arm.items() if k not in skip}


def round_paper(arm: dict) -> dict:
    return {
        "fold_mean_pct": round(arm["speaker_equal_accuracy"] * 100, 2),
        "sd_pct": round(arm["speaker_equal_accuracy_sd"] * 100, 2),
        "pooled_pct": round(arm["pooled_accuracy"] * 100, 2),
        "old_fold_macro_f1": round(arm["old_fold_macro_f1"], 3),
        "new_fold_macro_f1": round(arm["new_fold_macro_f1"], 3),
        "new_fold_macro_f1_sd": round(arm["new_fold_macro_f1_sd"], 3),
        "balanced_accuracy": round(arm["speaker_equal_balanced_accuracy"], 3),
        "balanced_sd": round(arm["speaker_equal_balanced_accuracy_sd"], 3),
        "pooled_macro_f1": round(arm["pooled"]["pooled_macro_f1"], 3),
        "pooled_macro_f1_ci": [round(v, 3) for v in arm["pooled"]["cluster_ci_95"]],
        "alveolar_to_labial": f"{arm['alveolar_to_labial']}/{arm['alveolar_n']}",
        "n_correct": arm["n_correct"],
    }


def round_contrast(row: dict, kind: str) -> dict:
    if kind == "accuracy":
        return {
            "points": round(row["mean_delta"] * 100, 2),
            "d": round(row["cohens_d"], 2),
            "p": round(row["wilcoxon_p"], 3),
            "ci_points": [round(v * 100, 2) for v in row["cluster_ci_95"]],
        }
    if kind == "count":
        return {
            "mean_delta": round(row["mean_delta"], 2),
            "d": round(row["cohens_d"], 2),
            "p": round(row["wilcoxon_p"], 3),
            "ci": [round(v, 2) for v in row["cluster_ci_95"]],
        }
    p = row["wilcoxon_p"]
    return {
        "mean_delta": round(row["mean_delta"], 3),
        "d": round(row["cohens_d"], 2),
        "p": "< 0.001" if p < 0.001 else round(p, 3),
        "ci": [round(v, 3) for v in row["cluster_ci_95"]],
        "raw_p": p,
        "raw_delta": row["mean_delta"],
        "raw_ci": row["cluster_ci_95"],
    }


def contrast_block(left: dict, right: dict, seed: int) -> dict:
    acc = paired(left["fold_accuracy"], right["fold_accuracy"], seed)
    old = paired(left["fold_macro_f1_absent_zero"], right["fold_macro_f1_absent_zero"], seed)
    new = paired(left["fold_macro_f1_present"], right["fold_macro_f1_present"], seed)
    bal = paired(left["fold_balanced_accuracy"], right["fold_balanced_accuracy"], seed)
    err_l = []
    err_r = []
    # alveolar-to-labial is reconstructed from stored predictions in the caller if needed
    return {
        "accuracy": acc,
        "old_macro_f1": old,
        "new_macro_f1": new,
        "balanced_accuracy": bal,
        "paper_accuracy": round_contrast(acc, "accuracy"),
        "paper_old_macro_f1": round_contrast(old, "f1"),
        "paper_new_macro_f1": round_contrast(new, "f1"),
        "equation_2_old": bool(acc["cluster_ci_95"][0] > 0 and old["mean_delta"] >= 0.05),
        "equation_2_new": bool(acc["cluster_ci_95"][0] > 0 and new["mean_delta"] >= 0.05),
    }


def class_audit(rows: list[dict]) -> dict:
    missing = {0: 0, 1: 0, 2: 0}
    speakers_missing_f = []
    n_f = []
    for row in rows:
        present = set(present_labels(row["y_true"]))
        for k in LABELS:
            if k not in present:
                missing[k] += 1
        n = int(np.sum(row["y_true"] == 2))
        n_f.append(n)
        if n == 0:
            speakers_missing_f.append(row["speaker"])
    return {
        "folds_missing_labial": missing[0],
        "folds_missing_alveolar": missing[1],
        "folds_missing_labiodental": missing[2],
        "labiodental_clips": int(sum(n_f)),
        "speakers_with_labiodental": int(sum(n > 0 for n in n_f)),
        "speakers_without_labiodental": speakers_missing_f,
        "n_clips": int(sum(len(r["y_true"]) for r in rows)),
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    paths = {
        "t7_audio": HASIL / "taskA_50" / "encoder_audio.json",
        "t7_mouth": HASIL / "mask_utama" / "taskA_mouth.json",
        "t7_joint": HASIL / "mask_utama_audio_tetap" / "taskA_joint.json",
        "t7c_mouth": HASIL / "ablasi_crop_tanpa_vektor" / "taskA_mouth.json",
        "t7c_joint": HASIL / "ablasi_crop_tanpa_vektor" / "taskA_joint.json",
        "t8_audio": HASIL / "onset_pool" / "taskA_audio.json",
        "t8_mouth": HASIL / "onset_pool" / "taskA_mouth.json",
        "t8_joint": HASIL / "mask_utama_audio_tetap" / "onset_taskA_joint.json",
        "t9_audio": HASIL / "oacma" / "taskA_audio.json",
        "t9_mouth": HASIL / "oacma" / "taskA_mouth.json",
        "t9_joint": HASIL / "oacma" / "taskA_joint.json",
        "t10_mouth3d": HASIL / "taskA_50" / "mouth3d.json",
        "t10_c96_i1": HASIL / "unifikasi_50" / "crop96_iter1.json",
        "t10_c96_i2": HASIL / "unifikasi_50" / "crop96_iter2.json",
        "t10_c96_pool": HASIL / "unifikasi_50" / "crop96_pool.json",
        "t10_frontend": HASIL / "unifikasi_50" / "frontend.json",
        "t11_audio": HASIL / "ablasi_tanpa_terapis" / "audio.json",
        "t11_mouth": HASIL / "mask_utama" / "taskB_mouth.json",
        "t11_joint": HASIL / "mask_utama_audio_tetap" / "taskB_joint.json",
        "t12_film": HASIL / "unifikasi_50" / "film.json",
        "t12_gated": HASIL / "unifikasi_50" / "gated.json",
        "unmasked_joint": HASIL / "taskA_50" / "encoder_joint.json",
        "unmasked_mouth": HASIL / "taskA_50" / "encoder_mouth.json",
    }
    print("loading ledgers", flush=True)
    loaded = {
        name: load_folds(path, five_way=(name == "t11_audio"))
        for name, path in paths.items()
    }
    loaded["always_labial"] = always_labial_rows(loaded["t7_audio"])

    # Confirm Table 11 audio ledger by accuracy.
    t11_audio_acc = float(np.mean([np.mean(r["y_true"] == r["y_pred"]) for r in loaded["t11_audio"]]))

    arms = {}
    for name, rows in loaded.items():
        print(f"scoring {name}", flush=True)
        arms[name] = score_arm(rows, POOLED_SEED)
    audit_a = class_audit(loaded["t7_audio"])
    audit_b = class_audit(loaded["t11_audio"])

    contrasts = {
        "t7_joint_minus_audio": contrast_block(arms["t7_joint"], arms["t7_audio"], 20261238),
        "t7_mouth_minus_audio": contrast_block(arms["t7_mouth"], arms["t7_audio"], 20261232),
        "t7_mouth_minus_always": contrast_block(arms["t7_mouth"], arms["always_labial"], 20261231),
        "t7_mouth3d_minus_always": contrast_block(arms["t10_mouth3d"], arms["always_labial"], 20261231),
        "t7c_joint_minus_audio": contrast_block(arms["t7c_joint"], arms["t7_audio"], 20261250),
        "t7_joint_minus_t7c_joint": contrast_block(arms["t7_joint"], arms["t7c_joint"], 20261251),
        "t7_mouth_minus_t7c_mouth": contrast_block(arms["t7_mouth"], arms["t7c_mouth"], 20261252),
        "t7c_mouth_minus_audio": contrast_block(arms["t7c_mouth"], arms["t7_audio"], 20261253),
        "t7c_joint_minus_mouth": contrast_block(arms["t7c_joint"], arms["t7c_mouth"], 20261254),
        "t8_joint_minus_audio": contrast_block(arms["t8_joint"], arms["t8_audio"], 20261239),
        "t8_mouth_minus_audio": contrast_block(arms["t8_mouth"], arms["t8_audio"], 20261235),
        "t9_joint_minus_audio": contrast_block(arms["t9_joint"], arms["t9_audio"], 20261241),
        "t9_mouth_minus_audio": contrast_block(arms["t9_mouth"], arms["t9_audio"], 20261241),
        "t11_joint_minus_audio": contrast_block(arms["t11_joint"], arms["t11_audio"], 20261240),
        "t11_mouth_minus_audio": contrast_block(arms["t11_mouth"], arms["t11_audio"], 20261233),
        "t12_film_minus_audio": contrast_block(arms["t12_film"], arms["t7_audio"], 20261242),
        "t12_gated_minus_audio": contrast_block(arms["t12_gated"], arms["t7_audio"], 20261243),
        "t12_film_minus_concat": contrast_block(arms["t12_film"], arms["t7_joint"], 20261242),
        "t12_gated_minus_concat": contrast_block(arms["t12_gated"], arms["t7_joint"], 20261243),
        "unmasked_joint_minus_audio": contrast_block(arms["unmasked_joint"], arms["t7_audio"], 20261230),
        "masked_joint_minus_unmasked": contrast_block(arms["t7_joint"], arms["unmasked_joint"], 20261234),
    }

    paper = {
        "class_audit_task_a": audit_a,
        "class_audit_task_b": {
            **audit_b,
            "speakers_without_labiodental": audit_b["speakers_without_labiodental"],
        },
        "t11_audio_speaker_equal_accuracy": t11_audio_acc,
        "arms": {name: round_paper(arm) for name, arm in arms.items()},
        "contrasts": {
            name: {
                "accuracy": block["paper_accuracy"],
                "old_macro_f1": block["paper_old_macro_f1"],
                "new_macro_f1": block["paper_new_macro_f1"],
                "equation_2_old": block["equation_2_old"],
                "equation_2_new": block["equation_2_new"],
            }
            for name, block in contrasts.items()
        },
    }

    payload = {
        "definition": {
            "old_fold_macro_f1": "mean of three bins; absent bin scores 0",
            "new_fold_macro_f1": "mean of bins with support > 0 in that held-out speaker",
            "pooled_macro_f1": "macro-F1 of all 814 out-of-fold predictions, three bins",
            "pooled_bootstrap": "speaker-cluster percentile interval, 10,000 resamples, seed 20261255",
        },
        "class_audit_task_a": audit_a,
        "class_audit_task_b": audit_b,
        "arms": {name: public_arm(arm) for name, arm in arms.items()},
        "contrasts": contrasts,
        "paper": paper,
    }
    (OUT / "ringkasan.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    (OUT / "kertas.json").write_text(json.dumps(paper, indent=2), encoding="utf-8")
    print(json.dumps(paper, indent=2))


if __name__ == "__main__":
    main()
