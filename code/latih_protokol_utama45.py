"""Unified Task A protocol: 45 child-grouped folds, 40-point lip geometry,
GroupNorm(2) visual stem, and an audio control that never executes the stem.

No earlier run combined all four changes. Ledgers go to hasil/protokol_utama45/
and no earlier ledger is overwritten. The protocol file is written before the
first fold is trained.

  python latih_protokol_utama45.py --smoke     # 1 epoch, 1 fold, nothing saved
  python latih_protokol_utama45.py             # encoder arms, then Auto-AVSR arms
  python latih_protokol_utama45.py --score
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, r"<PROJECT_ROOT>/P1_Inass\Scripts")

import numpy as np
import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader

import latih_per_anak as anak
import latih_landmark_penuh as geo
import cmvn_dalam as lock
import latih_50fold_taskA as taska
import latih_ablasi_seragam as base
import latih_fusi_autoavsr_whisper as fusi
import latih_groupnorm_taskA as groupnorm
import latih_joint_audio_tetap as joint
import latih_mask_utama as mouth
import latih_unifikasi_50fold as uni

OUT = HERE / "protokol_utama45"
FEATS_40 = HERE / "landmark_penuh" / "autoavsr" / "autoavsr_feats_penuh.npz"
BOOT_SEED = 20261310
# name: (kind, seed offset, stored vector zeroed)
RUNS = {
    "audio": ("audio", 0, False),
    "mouth": ("mouth", 0, False),
    "joint": ("joint", 0, False),
    "mouth_crop_only": ("mouth", 0, True),
    "joint_crop_only": ("joint", 0, True),
    "audio_s1": ("audio", 1000, False),
    "audio_s2": ("audio", 2000, False),
}


def cohort_unified() -> dict:
    cohort = geo.cohort_for(True)
    cohort["speakers"] = anak.merge(cohort["speakers"])
    return cohort


def write_protocol() -> None:
    path = OUT / "protokol_terkunci.json"
    if path.is_file():
        return
    path.write_text(json.dumps({
        "locked_before_scoring": True,
        "locked_on": datetime.now().isoformat(timespec="seconds"),
        "status": "post hoc unification; chosen after the folder-split, child-split, "
                  "GroupNorm, stem-free and lip-geometry results had all been seen",
        "split": "45 child-grouped folds, therapist excluded, seeds 42 + merged roster index",
        "geometry": "40 Face Mesh lip indices for crop centre, crop width and c1",
        "stem": "GroupNorm(num_groups=2), 76,719 parameters",
        "audio_control": "every frame withheld from the visual stem (h_v exactly zero)",
        "cmvn": "inner_training_only",
        "gain_rule": "Equation (2): accuracy 95% fold-cluster CI above zero AND mean macro-F1 gain >= 0.05",
        "primary_contrast": "joint minus audio",
        "runs": {k: list(v) for k, v in RUNS.items()},
        "autoavsr_arms": ["head", "fusi/audio", "fusi/visual", "fusi/fusion"],
        "report_all_runs": True,
        "bootstrap_seed": BOOT_SEED,
    }, indent=2), encoding="utf-8")


def train_encoder_arms(smoke: bool) -> None:
    device = torch.device("cuda")
    cohort = cohort_unified()
    speakers, lengths, y = cohort["speakers"], cohort["lengths"], cohort["y_pure"]
    unique = anak.roster(speakers)
    kept = [s for s in unique if s != base.THERAPIST_NAME]
    seed_of = {s: base.SEED0 + i for i, s in enumerate(unique)}
    all_empty = np.ones_like(cohort["empty"])
    epochs = 1 if smoke else base.EPOCHS
    for run, (kind, offset, zero_vector) in RUNS.items():
        path = OUT / f"{run}.json"
        folds = []
        if path.is_file() and not smoke:
            folds = json.loads(path.read_text(encoding="utf-8"))["folds"]
        for fi, test_spk in enumerate(kept[:1] if smoke else kept):
            if fi < len(folds):
                continue
            started = time.perf_counter()
            seed = seed_of[test_spk]
            base.seed_all(seed + offset)
            te = np.flatnonzero(speakers == test_spk)
            pool = np.flatnonzero((speakers != test_spk) & (speakers != base.THERAPIST_NAME))
            tr, va = base.split_inner(pool, speakers, 0.2, seed)
            anak.assert_clean(speakers, tr, va, te, kept)
            ac, fo, io = base.normalize(
                kind, cohort["acoustic"], cohort["formants"], cohort["intra"], lengths,
                speakers, tr, te, np.concatenate([tr, va, te]),
            )
            if zero_vector:
                io = np.zeros_like(io, dtype=np.float32)
            if kind == "mouth":
                model = mouth.StemMaskedPlace50Encoder()
                pack = lambda idx: mouth.MaskPack(ac, fo, cohort["roi"], io, lengths, cohort["empty"], y, idx, "mouth")
                collate, epoch_fn = mouth.collate_mask, mouth.run_epoch
            else:
                model = joint.AudioRetainedJointEncoder()
                empty = all_empty if kind == "audio" else cohort["empty"]
                pack = lambda idx: joint.JointPack(ac, fo, cohort["roi"], io, lengths, empty, y, idx)
                collate, epoch_fn = joint.collate_joint, joint.run_epoch
            model = groupnorm.use_groupnorm(model).to(device)
            opt = AdamW(model.parameters(), lr=base.LR, weight_decay=base.WD)
            scaler = torch.amp.GradScaler("cuda")
            weights = base.class_weights(y[tr], 3)
            loader = lambda idx, shuffle: DataLoader(
                pack(idx), base.BATCH, shuffle, collate_fn=collate, pin_memory=True
            )
            tr_l, va_l, te_l = loader(tr, True), loader(va, False), loader(te, False)
            best, state, stale, best_ep = np.inf, None, 0, 0
            for ep in range(1, epochs + 1):
                epoch_fn(model, tr_l, opt, weights, device, True, scaler)
                loss = epoch_fn(model, va_l, opt, weights, device, False)[0]
                if loss < best - 1e-6:
                    best, best_ep, stale = loss, ep, 0
                    state = {k: p.detach().cpu().clone() for k, p in model.state_dict().items()}
                else:
                    stale += 1
                    if stale >= base.PATIENCE:
                        break
            if state is None:
                raise SystemExit(f"{run} fold {fi + 1}: no validation loss")
            model.load_state_dict(state)
            _, yt, logits = epoch_fn(model, te_l, opt, weights, device, False)
            if not np.array_equal(yt, y[te]):
                raise SystemExit("prediction order mismatch")
            proba = base.softmax(logits)
            acc = float(np.mean(proba.argmax(1) == yt))
            print(f"{run} fold {fi + 1}/{len(kept)} ep={best_ep} acc={acc:.4f} "
                  f"{time.perf_counter() - started:.1f}s", flush=True)
            if smoke:
                continue
            folds.append({
                "fold": fi + 1, "seed": int(seed + offset), "test_speaker": test_spk,
                "selected_epoch": best_ep, "y_true": yt.astype(int).tolist(),
                "proba": np.round(proba, 6).tolist(),
            })
            path.write_text(json.dumps({
                "run": run, "torch": torch.__version__,
                "folds_completed": len(folds), "folds": folds,
            }), encoding="utf-8")


def train_autoavsr_arms() -> None:
    # CMVN is already patched in main(); patching twice would wrap it twice.
    anak.inner.patch_cmvn = lambda: None
    anak.patch()
    uni.FEAT_NPZ = FEATS_40
    uni.OUT = OUT / "head"
    fusi.OUT = OUT / "fusi"
    fusi.PROTOCOL = fusi.OUT / "protokol_terkunci.json"
    for module in (uni, fusi):
        module.OUT.mkdir(parents=True, exist_ok=True)
    uni.train_frontend(anak.cohort_by_child(), 0)
    fusi.train(0)


def score() -> None:
    paths = {run: OUT / f"{run}.json" for run in RUNS}
    paths.update({
        "head": OUT / "head" / "frontend.json",
        "fa_audio": OUT / "fusi" / "audio.json",
        "fa_visual": OUT / "fusi" / "visual.json",
        "fa_fusion": OUT / "fusi" / "fusion.json",
    })
    folds = {k: json.loads(p.read_text(encoding="utf-8"))["folds"] for k, p in paths.items()}
    late = []
    for a, v in zip(folds["audio"], folds["head"]):
        if a["test_speaker"] != v["test_speaker"] or a["y_true"] != v["y_true"]:
            raise SystemExit("late fusion order mismatch")
        late.append({"test_speaker": v["test_speaker"], "y_true": v["y_true"],
                     "proba": ((np.asarray(a["proba"]) + np.asarray(v["proba"])) / 2).tolist()})
    folds["late"] = late
    arms = {k: anak.block(k, f) for k, f in folds.items()}
    order = arms["audio"]["test_speaker"]
    if any(a["test_speaker"] != order for a in arms.values()):
        raise SystemExit("child order drifted")
    pairs = [("joint", "audio"), ("mouth", "audio"), ("joint_crop_only", "audio"),
             ("joint", "joint_crop_only"), ("mouth", "mouth_crop_only"),
             ("joint", "audio_s1"), ("joint", "audio_s2"),
             ("fa_fusion", "fa_audio"), ("fa_fusion", "fa_visual"), ("fa_fusion", "audio"),
             ("fa_fusion", "audio_s1"), ("fa_fusion", "audio_s2"), ("fa_fusion", "joint"),
             ("head", "audio"), ("late", "audio")]
    summary = {"n_folds": anak.N_CHILD, "arms": {k: taska.public(v) for k, v in arms.items()}, "contrasts": {}}
    for left, right in pairs:
        c = taska.contrast(arms, left, right, BOOT_SEED)
        c["equation_2_passed"] = bool(
            c["speaker_equal_accuracy"]["ci_entirely_above_zero"]
            and c["macro_f1"]["mean_delta"] >= base.F1_GAIN_MIN
        )
        summary["contrasts"][f"{left}-{right}"] = c
    (OUT / "ringkasan.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    for name, a in summary["arms"].items():
        print(f"SKOR {name:16s} acc={a['speaker_equal_accuracy']*100:.2f} sd={a['speaker_equal_accuracy_sd']*100:.2f} "
              f"f1={a['speaker_equal_macro_f1']:.3f} bacc={a['speaker_equal_balanced_accuracy']:.3f} "
              f"pooled={a['pooled_accuracy']*100:.2f} pF1={a['pooled_macro_f1']:.3f} "
              f"alv2lab={a['alveolar_to_labial']}/{a['alveolar_n']}")
    for name, c in summary["contrasts"].items():
        s, f = c["speaker_equal_accuracy"], c["macro_f1"]
        lo, hi = s["cluster_ci_95"]
        flo, fhi = f["cluster_ci_95"]
        print(f"BEDA {name:28s} dacc={s['mean_delta']*100:+.2f} [{lo*100:+.2f},{hi*100:+.2f}] "
              f"p={s['wilcoxon_p']:.4f} d={s['cohens_d']:.2f} dF1={f['mean_delta']:+.3f} "
              f"[{flo:+.3f},{fhi:+.3f}] eq2={c['equation_2_passed']}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--score", action="store_true")
    args = parser.parse_args()
    if args.score:
        score()
        return
    if torch.__version__ != anak.inner.REQUIRED_TORCH or not torch.cuda.is_available():
        raise SystemExit("need the locked PyTorch build with CUDA")
    OUT.mkdir(parents=True, exist_ok=True)
    anak.inner.patch_cmvn()
    if args.smoke:
        train_encoder_arms(True)
        return
    write_protocol()
    train_encoder_arms(False)
    train_autoavsr_arms()
    score()


if __name__ == "__main__":
    main()
