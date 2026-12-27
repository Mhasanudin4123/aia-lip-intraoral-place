"""Table 7 and the Auto-AVSR arms with one fold per child (45 children).

Five children were later found to own two folders each. The two folder names are
merged before any split, so no child is on both sides of a fold. Features, crop,
architectures, inner-training-only CMVN, and Equation (2) are unchanged. Seeds
are 42 plus the index in the merged alphabetical roster.

  python latih_per_anak.py           # train and score
  python latih_per_anak.py --score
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

import latih_cmvn_dalam as inner
import latih_50fold_taskA as taska
import latih_ablasi_seragam as base
import latih_fusi_autoavsr_whisper as fusi
import latih_joint_audio_tetap as joint_keep
import latih_mask_empty
import latih_mask_utama as mask_utama
import latih_unifikasi_50fold as uni

OUT = HERE / "per_anak"
SAME_CHILD = {}  # redacted: maps folder names of the same child (private)
N_CHILD = 45
BOOT_SEED = 20261307
THERAPIST = base.THERAPIST_NAME
LEDGERS = {
    "audio": OUT / "t7" / "encoder_audio.json",
    "mouth": OUT / "mouth" / "taskA_mouth.json",
    "joint": OUT / "joint" / "taskA_joint.json",
    "head": OUT / "head" / "frontend.json",
    "fa_audio": OUT / "fusi" / "audio.json",
    "fa_visual": OUT / "fusi" / "visual.json",
    "fa_fusion": OUT / "fusi" / "fusion.json",
}

_load_cohort = latih_mask_empty.load_cohort
_load_arrays = base.load_arrays


def merge(speakers: np.ndarray) -> np.ndarray:
    return np.asarray([SAME_CHILD.get(str(s), str(s)) for s in speakers])


def cohort_by_child() -> dict:
    cohort = _load_cohort()
    missing = set(SAME_CHILD) | set(SAME_CHILD.values())
    missing -= set(cohort["speakers"].tolist())
    if missing:
        raise SystemExit(f"folder names not found: {sorted(missing)}")
    cohort["speakers"] = merge(cohort["speakers"])
    return cohort


def arrays_by_child():
    arrays = list(_load_arrays())
    arrays[5] = merge(arrays[5])
    return tuple(arrays)


def roster(speakers: np.ndarray) -> list[str]:
    unique = [str(s) for s in sorted(np.unique(speakers))]
    if len(unique) != N_CHILD + 1 or THERAPIST not in unique:
        raise SystemExit(f"expected {N_CHILD} children plus the therapist, found {len(unique)} groups")
    if set(SAME_CHILD) & set(unique):
        raise SystemExit("an unmerged folder name is still present")
    if int(np.sum(speakers != THERAPIST)) != 814:
        raise SystemExit("expected 814 clips without the therapist")
    return unique


def assert_clean(speakers, tr_idx, va_idx, test_idx, kept) -> None:
    seen = [set(speakers[i].tolist()) for i in (tr_idx, va_idx, test_idx)]
    if seen[0] & seen[1] or seen[0] & seen[2] or seen[1] & seen[2]:
        raise SystemExit("child overlap across train, validation, and test")
    if set().union(*seen) != set(kept) or THERAPIST in set().union(*seen):
        raise SystemExit("fold roster is wrong")
    if len(tr_idx) + len(va_idx) + len(test_idx) != 814 or len(seen[2]) != 1:
        raise SystemExit("fold does not partition the 814 clips")


def patch() -> None:
    inner.patch_cmvn()
    taska.roster = roster
    taska.assert_clean = assert_clean
    base.load_arrays = arrays_by_child
    fusi.load_cohort = cohort_by_child
    taska.OUT = OUT / "t7"
    mask_utama.OUT = OUT / "mouth"
    joint_keep.OUT = OUT / "joint"
    uni.OUT = OUT / "head"
    fusi.OUT = OUT / "fusi"
    fusi.PROTOCOL = fusi.OUT / "protokol_terkunci.json"
    for module in (taska, mask_utama, joint_keep, uni, fusi):
        module.OUT.mkdir(parents=True, exist_ok=True)


def write_protocol() -> None:
    path = OUT / "protokol_terkunci.json"
    if path.exists():
        return
    path.write_text(json.dumps({
        "locked_before_scoring": True,
        "status": "correction of speaker leakage found after the folder-level results were scored",
        "change": "two folders of the same child are one group in every split, CMVN and bootstrap",
        "merged": SAME_CHILD,
        "n_folds": N_CHILD,
        "arms": sorted(LEDGERS),
        "gain_rule": "Equation (2): accuracy 95% fold-cluster CI above zero AND mean macro-F1 gain >= 0.05",
        "bootstrap_seed": BOOT_SEED,
    }, indent=2), encoding="utf-8")


def train() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    write_protocol()
    cohort = cohort_by_child()
    unique = roster(cohort["speakers"])
    taska.train_encoder("audio", cohort["y_pure"], cohort["speakers"], unique, base.environment(), 0)
    mask_utama.train_visual("taskA", "mouth", cohort["y_pure"], cohort, 0)
    joint_keep.train(cohort, 0)
    uni.train_frontend(cohort, 0)
    fusi.train(0)


def block(name: str, folds: list) -> dict:
    if len(folds) != N_CHILD:
        raise SystemExit(f"{name} has {len(folds)} folds")
    rows, true, pred = [], [], []
    for f in folds:
        yt, yp = np.asarray(f["y_true"]), np.asarray(f["proba"]).argmax(1)
        rows.append({**f, **taska.fold_metrics(yt, yp)})
        true.append(yt)
        pred.append(yp)
    return taska.arm_block(name, rows, np.concatenate(true), np.concatenate(pred))


def score() -> None:
    folds = {k: json.loads(p.read_text(encoding="utf-8"))["folds"] for k, p in LEDGERS.items()}
    average = []
    for a, v in zip(folds["audio"], folds["head"]):
        if a["test_speaker"] != v["test_speaker"] or a["y_true"] != v["y_true"]:
            raise SystemExit("late fusion order mismatch")
        proba = (np.asarray(a["proba"]) + np.asarray(v["proba"])) / 2
        average.append({"test_speaker": v["test_speaker"], "y_true": v["y_true"], "proba": proba.tolist()})
    folds["late"] = average
    arms = {k: block(k, f) for k, f in folds.items()}
    order = arms["audio"]["test_speaker"]
    if any(a["test_speaker"] != order for a in arms.values()):
        raise SystemExit("child order drifted")
    pairs = [
        ("joint", "audio"), ("mouth", "audio"), ("fa_fusion", "fa_audio"), ("fa_fusion", "fa_visual"),
        ("fa_visual", "fa_audio"), ("fa_fusion", "audio"), ("fa_fusion", "joint"), ("fa_fusion", "head"),
        ("head", "audio"), ("late", "audio"),
    ]
    summary = {"n_folds": N_CHILD, "arms": {k: taska.public(v) for k, v in arms.items()}, "contrasts": {}}
    for left, right in pairs:
        c = taska.contrast(arms, left, right, BOOT_SEED)
        c["equation_2_passed"] = bool(
            c["speaker_equal_accuracy"]["ci_entirely_above_zero"]
            and c["macro_f1"]["mean_delta"] >= base.F1_GAIN_MIN
        )
        summary["contrasts"][f"{left}-{right}"] = c
    (OUT / "ringkasan.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    for name, a in summary["arms"].items():
        print(f"SKOR {name:10s} acc={a['speaker_equal_accuracy']*100:.2f} sd={a['speaker_equal_accuracy_sd']*100:.2f} "
              f"f1={a['speaker_equal_macro_f1']:.3f} bacc={a['speaker_equal_balanced_accuracy']:.3f} "
              f"pooled={a['pooled_accuracy']*100:.2f} pF1={a['pooled_macro_f1']:.3f} "
              f"alv2lab={a['alveolar_to_labial']}/{a['alveolar_n']}")
    for name, c in summary["contrasts"].items():
        s, f = c["speaker_equal_accuracy"], c["macro_f1"]
        lo, hi = s["cluster_ci_95"]
        flo, fhi = f["cluster_ci_95"]
        print(f"BEDA {name:20s} dacc={s['mean_delta']*100:+.2f} [{lo*100:+.2f},{hi*100:+.2f}] p={s['wilcoxon_p']:.4f} "
              f"d={s['cohens_d']:.2f} dF1={f['mean_delta']:+.3f} [{flo:+.3f},{fhi:+.3f}] eq2={c['equation_2_passed']}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--score", action="store_true")
    args = parser.parse_args()
    if not args.score:
        if torch.__version__ != inner.REQUIRED_TORCH or not torch.cuda.is_available():
            raise SystemExit("need the locked PyTorch build with CUDA")
        patch()
        train()
    score()


if __name__ == "__main__":
    main()
