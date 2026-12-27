"""Table 7 mouth and joint arms with the corrected lip geometry (sensitivity).

Only the crop and c1 are replaced. Audio features, colour proxies c2-c4, the
stored empty-frame mask, speaker splits, seeds, CMVN, optimiser and Equation (2)
are those of Table 7. The audio arm reads neither input and is not retrained.
The protocol file is written before the first fold is scored.

  python latih_landmark_penuh.py --reproduce 3   # stored inputs, first 3 folds
  python latih_landmark_penuh.py                 # corrected inputs, 50 folds
  python latih_landmark_penuh.py --score
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, r"<PROJECT_ROOT>/P1_Inass\Scripts")

import numpy as np
import torch
from sklearn.metrics import f1_score

import latih_cmvn_dalam as inner
import latih_ablasi_seragam as base
import latih_joint_audio_tetap as joint_keep
import latih_mask_utama as mask_utama
from latih_mask_empty import load_cohort

OUT = HERE / "landmark_penuh"
ARCHIVE = OUT / "arsip_geometri.npz"
STORED_LEDGERS = {
    "audio": HERE / "cmvn_dalam" / "taskA_50" / "encoder_audio.json",
    "mouth": HERE / "cmvn_dalam" / "mask_utama" / "taskA_mouth.json",
    "joint": HERE / "cmvn_dalam" / "mask_utama_audio_tetap" / "taskA_joint.json",
}
SEEDS = {
    "joint_minus_audio": 20261270,
    "mouth_minus_audio": 20261271,
    "joint_corrected_minus_stored": 20261303,
    "mouth_corrected_minus_stored": 20261304,
}
POOLED_SEED = 20261288
F1_GAIN_MIN = 0.05


def write_protocol() -> None:
    path = OUT / "protokol_terkunci.json"
    if path.exists():
        return
    path.write_text(json.dumps({
        "locked_before_scoring": True,
        "status": "post hoc sensitivity; Table 7 stays the primary locked result",
        "change": "crop centre and width, and c1, use the 40 Face Mesh lip indices",
        "unchanged": ["audio inputs", "c2-c4", "empty-frame mask", "splits", "seeds", "inner-training-only CMVN", "Equation (2)"],
        "arms_retrained": ["mouth", "joint"],
        "bootstrap_seeds": SEEDS,
    }, indent=2), encoding="utf-8")


def cohort_for(corrected: bool) -> dict:
    cohort = load_cohort()
    if corrected:
        z = np.load(ARCHIVE, allow_pickle=True)
        stored_sha = np.load(base.ARCHIVE, allow_pickle=True)["sha256"].astype(str)
        source = np.load(r"<PROJECT_ROOT>/P1_Inass\p0_output\features_mouth_roi_intraoral_50hz_loso51.npz", allow_pickle=True)
        if not np.array_equal(z["sha256"].astype(str), stored_sha):
            raise SystemExit("clip order differs from the training archive")
        if not np.array_equal(source["mouth_roi"][:, : cohort["roi"].shape[1]], cohort["roi"]):
            raise SystemExit("training crop differs from the crop that was re-extracted")
        t = cohort["roi"].shape[1]
        intra = cohort["intra"].copy()
        intra[:, :t, 0] = z["lip_ratio"][:, :t]
        cohort["roi"], cohort["intra"] = z["mouth_roi"][:, :t], intra
    return cohort


def train(corrected: bool, max_folds: int) -> None:
    folder = OUT / ("latih" if corrected else "reproduksi")
    for name, module in (("mouth", mask_utama), ("joint", joint_keep)):
        module.OUT = folder / name
        module.OUT.mkdir(parents=True, exist_ok=True)
    cohort = cohort_for(corrected)
    mask_utama.train_visual("taskA", "mouth", cohort["y_pure"], cohort, max_folds)
    joint_keep.train(cohort, max_folds)


def folds_of(path: Path):
    rows = json.loads(path.read_text(encoding="utf-8"))["folds"]
    true = [np.asarray(r["y_true"]) for r in rows]
    pred = [np.asarray(r["proba"]).argmax(1) for r in rows]
    return rows, true, pred


def arm(path: Path) -> dict:
    rows, true, pred = folds_of(path)
    acc = np.array([(t == p).mean() for t, p in zip(true, pred)])
    f1 = np.array([f1_score(t, p, labels=sorted(set(t.tolist())), average="macro", zero_division=0) for t, p in zip(true, pred)])
    a, b = np.concatenate(true), np.concatenate(pred)
    rng = np.random.default_rng(POOLED_SEED)
    boot = []
    for _ in range(10_000):
        pick = rng.integers(0, len(true), len(true))
        boot.append(f1_score(np.concatenate([true[i] for i in pick]), np.concatenate([pred[i] for i in pick]), average="macro", zero_division=0))
    return {
        "acc": acc, "f1": f1, "speakers": [r["test_speaker"] for r in rows],
        "public": {
            "n_folds": len(rows), "n_clips": int(len(a)),
            "fold_mean_pct": round(100 * float(acc.mean()), 2), "sd_pct": round(100 * float(acc.std(ddof=1)), 2),
            "pooled_pct": round(100 * float((a == b).mean()), 2), "fold_macro_f1": round(float(f1.mean()), 3),
            "pooled_macro_f1": round(float(f1_score(a, b, average="macro")), 3),
            "pooled_macro_f1_ci": [round(float(v), 3) for v in np.percentile(boot, [2.5, 97.5])],
            "alveolar_to_labial": f"{int(((a == 1) & (b == 0)).sum())}/{int((a == 1).sum())}",
        },
    }


def score() -> None:
    arms = {f"{k}_stored": arm(v) for k, v in STORED_LEDGERS.items()}
    arms["mouth_corrected"] = arm(OUT / "latih" / "mouth" / "taskA_mouth.json")
    arms["joint_corrected"] = arm(OUT / "latih" / "joint" / "taskA_joint.json")
    order = arms["audio_stored"]["speakers"]
    if any(x["speakers"] != order or x["public"]["n_folds"] != 50 for x in arms.values()):
        raise SystemExit("fold order or fold count differs")
    pairs = {
        "joint_minus_audio": ("joint_corrected", "audio_stored"),
        "mouth_minus_audio": ("mouth_corrected", "audio_stored"),
        "joint_corrected_minus_stored": ("joint_corrected", "joint_stored"),
        "mouth_corrected_minus_stored": ("mouth_corrected", "mouth_stored"),
        "stored_joint_minus_audio_check": ("joint_stored", "audio_stored"),
    }
    contrasts = {}
    for name, (left, right) in pairs.items():
        seed = SEEDS.get(name, SEEDS["joint_minus_audio"])
        contrasts[name] = {m: base.paired(arms[left][k], arms[right][k], seed) for m, k in (("accuracy", "acc"), ("macro_f1", "f1"))}
    main = contrasts["joint_minus_audio"]
    passed = bool(main["accuracy"]["ci_entirely_above_zero"] and main["macro_f1"]["mean_delta"] >= F1_GAIN_MIN)
    report = {"equation_2_passed": passed, "arms": {k: v["public"] for k, v in arms.items()}, "contrasts": contrasts}
    (OUT / "ringkasan.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


def check_reproduction(n: int) -> None:
    for name, file in (("mouth", "taskA_mouth.json"), ("joint", "taskA_joint.json")):
        new = json.loads((OUT / "reproduksi" / name / file).read_text(encoding="utf-8"))["folds"][:n]
        old = json.loads(STORED_LEDGERS[name].read_text(encoding="utf-8"))["folds"][:n]
        gap = max(float(np.abs(np.asarray(a["proba"]) - np.asarray(b["proba"])).max()) for a, b in zip(new, old))
        same = all(a["y_pred"] == b["y_pred"] for a, b in zip(new, old))
        print(f"reproduce {name}: predictions_identical={same} max_proba_gap={gap:.6f}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reproduce", type=int, default=0)
    parser.add_argument("--score", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.score:
        score()
        return
    if torch.__version__ != inner.REQUIRED_TORCH or not torch.cuda.is_available():
        raise SystemExit("need the locked PyTorch build with CUDA")
    inner.patch_cmvn()
    if args.reproduce:
        train(False, args.reproduce)
        check_reproduction(args.reproduce)
        return
    write_protocol()
    train(True, 0)
    score()


if __name__ == "__main__":
    main()
