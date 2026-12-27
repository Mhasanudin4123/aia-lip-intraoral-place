"""Auto-AVSR head, visual arm and fusion with the corrected mouth crop (sensitivity).

Only the frontend input changes: the 64x64 crop taken with the full 40-point lip
set. Frontend weights, head, fusion architecture, splits, seeds, empty-frame
mask, CMVN and Equation (2) are those of the stored run. The fusion audio arm
and the Table 7 audio arm read no crop and are not retrained.

  python latih_fusi_landmark.py --reproduce 3   # stored inputs, first 3 folds
  python latih_fusi_landmark.py                 # corrected inputs, 50 folds
  python latih_fusi_landmark.py --score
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
import latih_fusi_autoavsr_whisper as fusi
import latih_unifikasi_50fold as uni
import loso51_autoavsr_frontend_place as avsr
import latih_ablasi_seragam as base
from latih_mask_empty import load_cohort

OUT = HERE / "landmark_penuh" / "autoavsr"
CROPS = HERE / "landmark_penuh" / "arsip_geometri.npz"
STORED_FEATS = avsr.FEAT_NPZ
NEW_FEATS = OUT / "autoavsr_feats_penuh.npz"
STORED = {
    "head": HERE / "cmvn_dalam" / "unifikasi_50" / "frontend.json",
    "audio": HERE / "fusi_autoavsr" / "audio.json",
    "visual": HERE / "fusi_autoavsr" / "visual.json",
    "fusion": HERE / "fusi_autoavsr" / "fusion.json",
    "audio_t7": HERE / "cmvn_dalam" / "taskA_50" / "encoder_audio.json",
    "joint_t7": HERE / "cmvn_dalam" / "mask_utama_audio_tetap" / "taskA_joint.json",
}
CLEAN = [HERE / "audio_bersih" / f"clean_s{i}.json" for i in range(3)]
JOINT_CORRECTED = HERE / "landmark_penuh" / "latih" / "joint" / "taskA_joint.json"
BOOT_SEED = 20261306


def write_protocol() -> None:
    path = OUT / "protokol_terkunci.json"
    if path.exists():
        return
    path.write_text(json.dumps({
        "locked_before_scoring": True,
        "status": "post hoc sensitivity of the post hoc Auto-AVSR results",
        "change": "frontend reads the crop centred and sized with the 40 Face Mesh lip indices",
        "arms_retrained": ["frontend head", "fusion visual", "fusion"],
        "not_retrained": ["fusion audio", "Table 7 audio"],
        "primary_contrast": "corrected fusion minus same-architecture audio",
        "gain_rule": "Equation (2): accuracy 95% fold-cluster CI above zero AND mean macro-F1 gain >= 0.05",
        "bootstrap_seed": BOOT_SEED,
    }, indent=2), encoding="utf-8")


def extract() -> None:
    """Check that the stored crop reproduces the stored features, then encode the new crop."""
    device = torch.device("cuda")
    model, digest = avsr.load_frontend(device)
    stored = np.load(STORED_FEATS)
    if str(stored["sha256"]) != digest:
        raise SystemExit("frontend weights differ from the stored run")
    source = np.load(base.ARCHIVE, allow_pickle=True)
    z = np.load(avsr.ARCHIVE, allow_pickle=True)
    lengths = z["lengths"].astype(np.int32)
    if not np.array_equal(z["sha256"].astype(str), source["sha256"].astype(str)):
        raise SystemExit("clip order differs between the two archives")
    crops = np.load(CROPS, allow_pickle=True)
    if not np.array_equal(crops["sha256"].astype(str), source["sha256"].astype(str)):
        raise SystemExit("corrected crops follow a different clip order")
    pick = np.arange(0, len(lengths), 45)
    avsr.FEAT_NPZ = OUT / "cek_reproduksi_feats.npz"
    again = avsr.extract_features(model, z["mouth_roi"][pick], lengths[pick], device, digest)
    gap = max(
        float(np.abs(again[j, : lengths[i]].astype(np.float32) - stored["feats"][i, : lengths[i]].astype(np.float32)).max())
        for j, i in enumerate(pick)
    )
    print(f"reproduce features: clips={len(pick)} max_abs_gap={gap:.6f}", flush=True)
    avsr.FEAT_NPZ = NEW_FEATS
    avsr.extract_features(model, crops["mouth_roi"], lengths, device, digest)


def train(feats: Path, folder: Path, max_folds: int) -> None:
    uni.FEAT_NPZ = feats
    uni.OUT = folder / "head"
    uni.OUT.mkdir(parents=True, exist_ok=True)
    fusi.OUT = folder / "fusi"
    fusi.OUT.mkdir(parents=True, exist_ok=True)
    fusi.PROTOCOL = fusi.OUT / "protokol_terkunci.json"
    fusi.ARMS = ("visual", "fusion")
    uni.train_frontend(load_cohort(), max_folds)
    fusi.train(max_folds)


def check_reproduction(n: int) -> None:
    folder = OUT / "reproduksi"
    for name, new_path in (("head", folder / "head" / "frontend.json"),
                           ("visual", folder / "fusi" / "visual.json"),
                           ("fusion", folder / "fusi" / "fusion.json")):
        new = json.loads(new_path.read_text(encoding="utf-8"))["folds"][:n]
        old = json.loads(STORED[name].read_text(encoding="utf-8"))["folds"][:n]
        gap = max(float(np.abs(np.asarray(a["proba"]) - np.asarray(b["proba"])).max()) for a, b in zip(new, old))
        same = all(
            np.array_equal(np.asarray(a["proba"]).argmax(1), np.asarray(b["proba"]).argmax(1))
            for a, b in zip(new, old)
        )
        print(f"reproduce {name}: predictions_identical={same} max_proba_gap={gap:.6f}", flush=True)


def average(audio_folds, head_folds):
    out = []
    for a, v in zip(audio_folds, head_folds):
        if a["test_speaker"] != v["test_speaker"] or a["y_true"] != v["y_true"]:
            raise SystemExit("late fusion order mismatch")
        proba = (np.asarray(a["proba"]) + np.asarray(v["proba"])) / 2
        out.append({"test_speaker": v["test_speaker"], "y_true": v["y_true"], "proba": proba.tolist()})
    return out


def score() -> None:
    folds = lambda p: json.loads(p.read_text(encoding="utf-8"))["folds"]
    arms = {name: fusi.block(name, path) for name, path in STORED.items()}
    new = {
        "head_new": OUT / "latih" / "head" / "frontend.json",
        "visual_new": OUT / "latih" / "fusi" / "visual.json",
        "fusion_new": OUT / "latih" / "fusi" / "fusion.json",
        "joint_new": JOINT_CORRECTED,
    }
    arms.update({name: fusi.block(name, path) for name, path in new.items()})
    arms["late"] = fusi.block("late", average(folds(STORED["audio_t7"]), folds(STORED["head"])))
    arms["late_new"] = fusi.block("late_new", average(folds(STORED["audio_t7"]), folds(new["head_new"])))
    for i, path in enumerate(CLEAN):
        arms[f"clean_s{i}"] = fusi.block(f"clean_s{i}", path)
    order = arms["audio_t7"]["test_speaker"]
    if any(a["test_speaker"] != order for a in arms.values()):
        raise SystemExit("speaker order drifted")
    pairs = [
        ("fusion_new", "audio"), ("fusion_new", "visual_new"), ("visual_new", "audio"),
        ("fusion_new", "audio_t7"), ("fusion_new", "joint_t7"), ("fusion_new", "joint_new"),
        ("fusion_new", "head_new"), ("late_new", "audio_t7"), ("head_new", "audio_t7"),
        ("fusion_new", "fusion"), ("visual_new", "visual"), ("head_new", "head"), ("late_new", "late"),
        ("fusion_new", "clean_s0"), ("fusion_new", "clean_s1"), ("fusion_new", "clean_s2"),
        ("fusion", "audio"),
    ]
    summary = {"arms": {k: fusi.taska.public(v) for k, v in arms.items()}, "contrasts": {}}
    for left, right in pairs:
        c = fusi.taska.contrast(arms, left, right, BOOT_SEED)
        c["equation_2_passed"] = bool(
            c["speaker_equal_accuracy"]["ci_entirely_above_zero"]
            and c["macro_f1"]["mean_delta"] >= base.F1_GAIN_MIN
        )
        summary["contrasts"][f"{left}-{right}"] = c
    (OUT / "ringkasan.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    for name, a in summary["arms"].items():
        print(f"{name:11s} acc={a['speaker_equal_accuracy']*100:.2f} sd={a['speaker_equal_accuracy_sd']*100:.2f} "
              f"f1={a['speaker_equal_macro_f1']:.3f} bacc={a['speaker_equal_balanced_accuracy']:.3f} "
              f"pooled={a.get('pooled_accuracy', 0)*100:.2f} pF1={a['pooled_macro_f1']:.3f} "
              f"alv2lab={a['alveolar_to_labial']}/{a['alveolar_n']} lab={a['labial_recall_n']} "
              f"alv={a['alveolar_recall_n']} f={a['labiodental_recall_n']}")
    for name, c in summary["contrasts"].items():
        s, f = c["speaker_equal_accuracy"], c["macro_f1"]
        lo, hi = s["cluster_ci_95"]
        flo, fhi = f["cluster_ci_95"]
        print(f"{name:22s} dacc={s['mean_delta']*100:+.2f} [{lo*100:+.2f},{hi*100:+.2f}] p={s['wilcoxon_p']:.4f} "
              f"d={s['cohens_d']:.2f} dF1={f['mean_delta']:+.3f} [{flo:+.3f},{fhi:+.3f}] eq2={c['equation_2_passed']}")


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
        extract()
        train(STORED_FEATS, OUT / "reproduksi", args.reproduce)
        check_reproduction(args.reproduce)
        return
    write_protocol()
    train(NEW_FEATS, OUT / "latih", 0)
    score()


if __name__ == "__main__":
    main()
