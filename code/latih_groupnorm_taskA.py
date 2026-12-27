"""Retrain the Task A matched encoder after replacing BatchNorm2d with GroupNorm.

Locked in hasil/groupnorm_taskA/protokol_terkunci.json before any fold is scored.
The visual stem keeps 76,719 parameters. GroupNorm uses num_groups=2.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.utils.data import DataLoader

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, r"<PROJECT_ROOT>/P1_Inass\Scripts")

import latih_50fold_taskA as taska
import latih_ablasi_seragam as base
from latih_joint_audio_tetap import AudioRetainedJointEncoder, JointPack, collate_joint
from latih_joint_audio_tetap import run_epoch as run_epoch_joint
from latih_mask_empty import load_cohort
from latih_mask_utama import MaskPack, StemMaskedPlace50Encoder, collate_mask
from latih_mask_utama import run_epoch as run_epoch_mask
from loso51_two_stage_place50_arm import Place50Encoder, collate, run_epoch

ROOT = base.ROOT
OUT = ROOT / "hasil" / "groupnorm_taskA"
PROTOCOL = OUT / "protokol_terkunci.json"
THERAPIST = base.THERAPIST_NAME
REQUIRED_TORCH = "2.6.0+cu124"
GROUPS = 2
LOCKED_PARAMS = 76719
ARMS = (
    "audio",
    "joint_unmasked",
    "joint_masked",
    "mouth_unmasked",
    "mouth_masked",
)


def use_groupnorm(model: nn.Module) -> nn.Module:
    cnn = model.visual.cnn
    if not isinstance(cnn[1], nn.BatchNorm2d) or not isinstance(cnn[4], nn.BatchNorm2d):
        raise SystemExit("visual stem BatchNorm2d layers were not found")
    model.visual.cnn = nn.Sequential(
        cnn[0],
        nn.GroupNorm(GROUPS, 4),
        cnn[2],
        cnn[3],
        nn.GroupNorm(GROUPS, 8),
        cnn[5],
        cnn[6],
    )
    if any(isinstance(module, nn.BatchNorm2d) for module in model.modules()):
        raise SystemExit("BatchNorm2d remains after the GroupNorm swap")
    n_params = sum(p.numel() for p in model.parameters())
    if n_params != LOCKED_PARAMS:
        raise SystemExit(f"parameter count {n_params} != {LOCKED_PARAMS}")
    return model


def ledger_path(arm: str) -> Path:
    return OUT / f"{arm}.json"


def read_folds(arm: str) -> list:
    path = ledger_path(arm)
    if not path.is_file():
        return []
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("arm") != arm:
        raise SystemExit(f"{path.name} arm mismatch")
    if payload.get("normalization") != "GroupNorm2":
        raise SystemExit(f"{path.name} is not a GroupNorm ledger")
    if payload.get("torch") != REQUIRED_TORCH:
        raise SystemExit(f"{path.name} torch build drifted")
    return list(payload.get("folds", []))


def write_ledger(arm: str, folds: list, extra: dict) -> None:
    payload = {
        "arm": arm,
        "cohort": "taskA",
        "label_set": "task_a_purified",
        "normalization": "GroupNorm2",
        "n_params": LOCKED_PARAMS,
        "torch": REQUIRED_TORCH,
        "therapist_excluded_from_all_splits": True,
        "folds_completed": len(folds),
        "folds": folds,
        **extra,
    }
    ledger_path(arm).write_text(json.dumps(payload), encoding="utf-8")


def make_model(arm: str) -> nn.Module:
    if arm == "joint_masked":
        model = AudioRetainedJointEncoder()
    elif arm == "mouth_masked":
        model = StemMaskedPlace50Encoder()
    elif arm in ("audio", "joint_unmasked", "mouth_unmasked"):
        model = Place50Encoder()
    else:
        raise ValueError(arm)
    return use_groupnorm(model)


def train_arm(arm: str, cohort: dict, max_folds: int) -> None:
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    if protocol.get("locked_before_scoring") is not True:
        raise SystemExit("protocol lock is missing")
    device = torch.device("cuda")
    speakers = cohort["speakers"]
    y_place = cohort["y_pure"]
    unique = taska.roster(speakers)
    kept = [s for s in unique if s != THERAPIST]
    if max_folds:
        kept = kept[:max_folds]
    folds = read_folds(arm)
    print(f"resume {arm} from {len(folds)} folds", flush=True)
    seed_of = {spk: base.SEED0 + fi for fi, spk in enumerate(unique)}
    extra = {
        "audio": {"mode": "audio", "empty_frame_rule": "unmasked_zero_visual_input"},
        "joint_unmasked": {"mode": "joint", "empty_frame_rule": "unmasked"},
        "joint_masked": {
            "mode": "joint",
            "empty_frame_rule": "stem_only_audio_retained",
        },
        "mouth_unmasked": {"mode": "mouth", "empty_frame_rule": "unmasked"},
        "mouth_masked": {"mode": "mouth", "empty_frame_rule": "stem_and_temporal"},
    }[arm]
    for fi, test_spk in enumerate(kept):
        if fi < len(folds):
            continue
        started = time.perf_counter()
        seed = seed_of[test_spk]
        base.seed_all(seed)
        test_idx = np.flatnonzero(speakers == test_spk)
        pool = np.flatnonzero((speakers != test_spk) & (speakers != THERAPIST))
        tr_idx, va_idx = base.split_inner(pool, speakers, 0.2, seed)
        if max_folds:
            if np.any(speakers[np.concatenate([tr_idx, va_idx, test_idx])] == THERAPIST):
                raise SystemExit("therapist clip entered a partial fold")
        else:
            taska.assert_clean(speakers, tr_idx, va_idx, test_idx, [s for s in unique if s != THERAPIST])
        apply_idx = np.concatenate([tr_idx, va_idx, test_idx])
        mode = extra["mode"]
        ac_n, fo_n, io_n = base.normalize(
            mode, cohort["acoustic"], cohort["formants"], cohort["intra"], cohort["lengths"],
            speakers, tr_idx, test_idx, apply_idx,
        )
        model = make_model(arm).to(device)
        opt = AdamW(model.parameters(), lr=base.LR, weight_decay=base.WD)
        scaler = torch.amp.GradScaler("cuda", enabled=True)
        weights = base.class_weights(y_place[tr_idx], 3)
        if arm == "joint_masked":
            pack = lambda idx: JointPack(
                ac_n, fo_n, cohort["roi"], io_n, cohort["lengths"], cohort["empty"], y_place, idx
            )
            collate_fn = collate_joint
            epoch_fn = run_epoch_joint
        elif arm == "mouth_masked":
            pack = lambda idx: MaskPack(
                ac_n, fo_n, cohort["roi"], io_n, cohort["lengths"], cohort["empty"], y_place, idx, "mouth"
            )
            collate_fn = collate_mask
            epoch_fn = run_epoch_mask
        else:
            pack = lambda idx, mode=mode: base.ModePack(
                ac_n, fo_n, cohort["roi"], io_n, cohort["lengths"], y_place, idx, mode
            )
            collate_fn = collate
            epoch_fn = run_epoch
        loaders = {
            "tr": DataLoader(pack(tr_idx), base.BATCH, True, collate_fn=collate_fn, pin_memory=True),
            "va": DataLoader(pack(va_idx), base.BATCH, False, collate_fn=collate_fn, pin_memory=True),
            "te": DataLoader(pack(test_idx), base.BATCH, False, collate_fn=collate_fn, pin_memory=True),
        }
        best_loss, best_state, stale, best_ep = np.inf, None, 0, 0
        for ep in range(1, base.EPOCHS + 1):
            epoch_fn(model, loaders["tr"], opt, weights, device, True, scaler)
            va_loss, _, _ = epoch_fn(model, loaders["va"], opt, weights, device, False)
            if va_loss < best_loss - 1e-6:
                best_loss, best_ep, stale = va_loss, ep, 0
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                stale += 1
                if stale >= base.PATIENCE:
                    break
        if best_state is None:
            raise SystemExit(f"{arm} fold {fi + 1} produced no validation loss")
        model.load_state_dict(best_state)
        _, yt, logits = epoch_fn(model, loaders["te"], opt, weights, device, False)
        if not np.array_equal(yt, y_place[test_idx]):
            raise SystemExit(f"{arm} fold {fi + 1} prediction order mismatch")
        proba = base.softmax(logits)
        pred = proba.argmax(1)
        metrics = taska.fold_metrics(yt, pred)
        elapsed = time.perf_counter() - started
        print(
            f"{arm} fold {fi + 1}/{len(kept)} seed={seed} ep={best_ep} "
            f"acc={metrics['place_accuracy']:.4f} f1={metrics['macro_f1']:.4f} "
            f"alv2lab={metrics['alveolar_to_labial']}/{metrics['n_alveolar']} {elapsed:.1f}s",
            flush=True,
        )
        folds.append(
            {
                "fold": fi + 1,
                "seed": int(seed),
                "test_speaker": test_spk,
                "n_test": metrics["n_test"],
                "n_train": int(len(tr_idx)),
                "n_inner_validation": int(len(va_idx)),
                "therapist_clips_in_train": 0,
                "therapist_clips_in_inner_validation": 0,
                "therapist_clips_in_test": 0,
                "selected_epoch": int(best_ep),
                "n_params": LOCKED_PARAMS,
                "empty_frames_in_test": int(cohort["empty"][test_idx].sum()),
                "place_accuracy": metrics["place_accuracy"],
                "macro_f1": metrics["macro_f1"],
                "balanced_accuracy": metrics["balanced_accuracy"],
                "alveolar_to_labial": metrics["alveolar_to_labial"],
                "n_alveolar": metrics["n_alveolar"],
                "y_true": yt.astype(int).tolist(),
                "y_pred": pred.astype(int).tolist(),
                "proba": np.round(proba, 6).tolist(),
            }
        )
        write_ledger(arm, folds, extra)
        del model
        torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--max-folds", type=int, default=0)
    args = parser.parse_args()
    if torch.__version__ != REQUIRED_TORCH:
        raise SystemExit(f"expected torch {REQUIRED_TORCH}, found {torch.__version__}")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required")
    OUT.mkdir(parents=True, exist_ok=True)
    cohort = load_cohort()
    train_arm(args.arm, cohort, args.max_folds)


if __name__ == "__main__":
    main()
