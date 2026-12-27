"""Crop-only ablation of Table 7: zero the stored vector and retrain.

Locked in hasil/ablasi_crop_tanpa_vektor/protokol_terkunci.json before any
fold of this run is scored. Table 7 remains the primary test. Equation (2)
is unchanged and is not applied as a replacement of Table 7.

The Table 7 mouth arm is (V, C, 0). The Table 7 joint arm is (V, C, A).
This run retrains (V, 0, 0) and (V, 0, A) on the same 50 Task A folds,
with the same empty-frame masks, seeds, and 76,719-parameter encoder.
The stored vector is replaced by exact zeros after the Table 7
normalization. The 4-to-8 map stays, so the parameter count does not move.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, r"<PROJECT_ROOT>/P1_Inass\Scripts")

import latih_50fold_taskA as taska
import latih_ablasi_seragam as base
from latih_joint_audio_tetap import (
    AudioRetainedJointEncoder,
    JointPack,
    collate_joint,
    run_epoch as run_joint_epoch,
)
from latih_mask_empty import load_cohort
from latih_mask_utama import (
    MaskPack,
    StemMaskedPlace50Encoder,
    audio_rows,
    collate_mask,
    empty_audit,
    run_epoch as run_mouth_epoch,
)

ROOT = base.ROOT
OUT = ROOT / "hasil" / "ablasi_crop_tanpa_vektor"
PROTOCOL = OUT / "protokol_terkunci.json"
THERAPIST = base.THERAPIST_NAME
REQUIRED_TORCH = "2.6.0+cu124"
AUDIO_LEDGER = ROOT / "hasil" / "taskA_50" / "encoder_audio.json"
MOUTH_LEDGER = ROOT / "hasil" / "mask_utama" / "taskA_mouth.json"
JOINT_LEDGER = ROOT / "hasil" / "mask_utama_audio_tetap" / "taskA_joint.json"
BOOT = {
    "joint_crop_only_minus_audio": 20261250,
    "table7_joint_minus_joint_crop_only": 20261251,
    "table7_mouth_minus_mouth_crop_only": 20261252,
    "mouth_crop_only_minus_audio": 20261253,
    "joint_crop_only_minus_mouth_crop_only": 20261254,
}


def load_protocol() -> dict:
    if not PROTOCOL.is_file():
        raise SystemExit("protocol lock is missing")
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    if protocol.get("locked_before_scoring") is not True:
        raise SystemExit("protocol is not locked before scoring")
    if protocol.get("table_7_remains_primary") is not True:
        raise SystemExit("protocol must keep Table 7 as the primary test")
    if protocol.get("equation_2_unchanged") is not True:
        raise SystemExit("Equation (2) must stay unchanged")
    seeds = protocol.get("bootstrap_seeds", {})
    for seed, name in (
        (20261250, "joint_crop_only_minus_audio"),
        (20261251, "table7_joint_minus_joint_crop_only"),
        (20261252, "table7_mouth_minus_mouth_crop_only"),
        (20261253, "mouth_crop_only_minus_audio"),
        (20261254, "joint_crop_only_minus_mouth_crop_only"),
    ):
        if str(seed) not in seeds:
            raise SystemExit(f"bootstrap seed {seed} for {name} is not locked")
        if BOOT[name] != seed:
            raise SystemExit(f"bootstrap seed drifted for {name}")
    return protocol


def zero_stored_vector(intra: np.ndarray) -> np.ndarray:
    io = np.zeros_like(intra, dtype=np.float32)
    if io.shape != intra.shape or io.shape[-1] != 4:
        raise SystemExit(f"stored vector shape drifted: {intra.shape}")
    if float(np.max(np.abs(io))) != 0.0:
        raise SystemExit("stored vector was not replaced by exact zeros")
    return io


def ledger_path(mode: str) -> Path:
    return OUT / f"taskA_{mode}.json"


def read_folds(mode: str) -> list:
    path = ledger_path(mode)
    if not path.is_file():
        return []
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("mode") != mode:
        raise SystemExit(f"{path.name} mode mismatch")
    if payload.get("stored_vector") != "zeroed":
        raise SystemExit(f"{path.name} did not zero the stored vector")
    if payload.get("torch") != REQUIRED_TORCH:
        raise SystemExit(f"{path.name} was written with a different PyTorch")
    expected_rule = "stem_and_temporal" if mode == "mouth" else "stem_only_audio_retained"
    if payload.get("empty_frame_rule") != expected_rule:
        raise SystemExit(f"{path.name} used a different mask")
    return list(payload.get("folds", []))


def write_folds(mode: str, folds: list, n_params: int) -> None:
    if mode == "mouth":
        rule = "stem_and_temporal"
        definition = (
            "an all-zero 64x64 crop does not enter either visual convolution or either "
            "batch-normalization layer; the frame is then removed from the depthwise "
            "kernel, Transformer attention, and the masked mean; the stored vector is exact zero"
        )
        architecture = "StemMaskedPlace50Encoder"
        inputs = "(V, 0, 0)"
    else:
        rule = "stem_only_audio_retained"
        definition = (
            "an all-zero 64x64 crop does not enter either visual convolution or either "
            "batch-normalization layer; the acoustic state at that frame is retained; "
            "the temporal mask is the stored clip length; the stored vector is exact zero"
        )
        architecture = "AudioRetainedJointEncoder"
        inputs = "(V, 0, A)"
    ledger_path(mode).write_text(
        json.dumps(
            {
                "cohort": "taskA",
                "mode": mode,
                "input": inputs,
                "label_set": "task_a_purified",
                "empty_frame_rule": rule,
                "mask_definition": definition,
                "stored_vector": "zeroed",
                "audio_arm_retrained": False,
                "architecture": architecture,
                "n_params": int(n_params),
                "torch": REQUIRED_TORCH,
                "folds_completed": len(folds),
                "folds": folds,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def check_ablation(cohort: dict) -> dict:
    audit = empty_audit(cohort)
    io_zero = zero_stored_vector(cohort["intra"])
    if float(np.max(np.abs(cohort["intra"]))) == 0.0:
        raise SystemExit("the archive stored vector is already all zeros")
    mouth = StemMaskedPlace50Encoder()
    joint = AudioRetainedJointEncoder()
    n_mouth = sum(p.numel() for p in mouth.parameters())
    n_joint = sum(p.numel() for p in joint.parameters())
    if n_mouth != base.LOCKED_PARAMS or n_joint != base.LOCKED_PARAMS:
        raise SystemExit(f"parameter count drifted: mouth {n_mouth}, joint {n_joint}")
    holders = np.flatnonzero(cohort["empty"].any(1) & (cohort["speakers"] != THERAPIST))[:8]
    if len(holders) < 8:
        raise SystemExit("not enough retained clips with an empty frame")
    y = cohort["y_pure"]
    mouth_pack = MaskPack(
        cohort["acoustic"],
        cohort["formants"],
        cohort["roi"],
        io_zero,
        cohort["lengths"],
        cohort["empty"],
        y,
        holders,
        "mouth",
    )
    mouth_batch = collate_mask([mouth_pack[i] for i in range(len(mouth_pack))])
    if float(mouth_batch[3].abs().max()) != 0.0:
        raise SystemExit("mouth crop-only batch still carries the stored vector")
    visual_mask = mouth_batch[-1]
    seen = {"calls": 0, "frames": 0, "zeros": 0}

    def hook(_module, inputs, _output):
        x = inputs[0]
        seen["calls"] += 1
        seen["frames"] += int(x.shape[0])
        seen["zeros"] += int((x.flatten(1).abs().sum(1) == 0).sum())

    handle = mouth.visual.cnn[0].register_forward_hook(hook)
    mouth.train()
    logits = mouth(*mouth_batch[:4], visual_mask)
    logits.sum().backward()
    handle.remove()
    if seen["calls"] != 1 or seen["frames"] != int(visual_mask.sum()) or seen["zeros"] != 0:
        raise SystemExit(f"mouth stem mask failed: {seen}")
    joint_pack = JointPack(
        cohort["acoustic"],
        cohort["formants"],
        cohort["roi"],
        io_zero,
        cohort["lengths"],
        cohort["empty"],
        y,
        holders,
    )
    joint_batch = collate_joint([joint_pack[i] for i in range(len(joint_pack))])
    if float(joint_batch[3].abs().max()) != 0.0:
        raise SystemExit("joint crop-only batch still carries the stored vector")
    time_mask = joint_batch[-2]
    stem_mask = joint_batch[-1]
    if int(time_mask.sum()) <= int(stem_mask.sum()):
        raise SystemExit("joint crop-only mask did not retain any empty-crop timestep")
    joint.eval()
    with torch.no_grad():
        joint_logits = joint(*joint_batch[:4], time_mask, stem_mask)
    if not torch.isfinite(joint_logits).all():
        raise SystemExit("joint crop-only logits are not finite")
    report = {
        "empty_audit": audit,
        "stored_vector_max_abs_after_zeroing": 0.0,
        "archive_stored_vector_max_abs": float(np.max(np.abs(cohort["intra"]))),
        "mouth_params": n_mouth,
        "joint_params": n_joint,
        "mouth_stem_frames": seen["frames"],
        "mouth_stem_all_zero_frames": seen["zeros"],
        "joint_temporal_frames": int(time_mask.sum()),
        "joint_empty_timesteps_retained_for_audio": int(time_mask.sum() - stem_mask.sum()),
        "logits_finite": True,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "cek_ablasi.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    return report


def train_arm(mode: str, cohort: dict, max_folds: int) -> None:
    device = torch.device("cuda")
    speakers = cohort["speakers"]
    y_place = cohort["y_pure"]
    unique = taska.roster(speakers)
    kept = [s for s in unique if s != THERAPIST]
    if max_folds:
        kept = kept[:max_folds]
    folds = read_folds(mode)
    print(f"resume taskA/{mode} crop-only from {len(folds)} folds", flush=True)
    seed_of = {spk: base.SEED0 + fi for fi, spk in enumerate(unique)}
    acoustic, formants, intra = cohort["acoustic"], cohort["formants"], cohort["intra"]
    lengths = cohort["lengths"]
    encoder_cls = StemMaskedPlace50Encoder if mode == "mouth" else AudioRetainedJointEncoder
    n_params = sum(p.numel() for p in encoder_cls().parameters())
    if n_params != base.LOCKED_PARAMS:
        raise SystemExit(f"{mode} encoder drifted: {n_params}")
    norm_mode = "mouth" if mode == "mouth" else "joint"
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
        ac_n, fo_n, io_n = base.normalize(
            norm_mode, acoustic, formants, intra, lengths, speakers, tr_idx, test_idx, apply_idx
        )
        io_n = zero_stored_vector(io_n)
        model = encoder_cls().to(device)
        opt = AdamW(model.parameters(), lr=base.LR, weight_decay=base.WD)
        scaler = torch.amp.GradScaler("cuda", enabled=True)
        weights = base.class_weights(y_place[tr_idx], 3)
        if mode == "mouth":
            pack = lambda idx: MaskPack(
                ac_n, fo_n, cohort["roi"], io_n, lengths, cohort["empty"], y_place, idx, "mouth"
            )
            collate = collate_mask
            run_epoch = run_mouth_epoch
        else:
            pack = lambda idx: JointPack(
                ac_n, fo_n, cohort["roi"], io_n, lengths, cohort["empty"], y_place, idx
            )
            collate = collate_joint
            run_epoch = run_joint_epoch
        loaders = {
            "tr": DataLoader(pack(tr_idx), base.BATCH, True, collate_fn=collate, pin_memory=True),
            "va": DataLoader(pack(va_idx), base.BATCH, False, collate_fn=collate, pin_memory=True),
            "te": DataLoader(pack(test_idx), base.BATCH, False, collate_fn=collate, pin_memory=True),
        }
        best_loss, best_state, stale, best_ep = np.inf, None, 0, 0
        for ep in range(1, base.EPOCHS + 1):
            run_epoch(model, loaders["tr"], opt, weights, device, True, scaler)
            va_loss, _, _ = run_epoch(model, loaders["va"], opt, weights, device, False)
            if va_loss < best_loss - 1e-6:
                best_loss, best_ep, stale = va_loss, ep, 0
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                stale += 1
                if stale >= base.PATIENCE:
                    break
        if best_state is None:
            raise SystemExit(f"taskA/{mode} crop-only fold {fi + 1} produced no validation loss")
        model.load_state_dict(best_state)
        _, yt, logits = run_epoch(model, loaders["te"], opt, weights, device, False)
        if not np.array_equal(yt, y_place[test_idx]):
            raise SystemExit(f"taskA/{mode} crop-only fold {fi + 1} prediction order mismatch")
        proba = base.softmax(logits)
        pred = proba.argmax(1)
        metrics = taska.fold_metrics(yt, pred)
        elapsed = time.perf_counter() - started
        print(
            f"taskA/{mode} crop-only fold {fi + 1}/{len(kept)} seed={seed} ep={best_ep} "
            f"acc={metrics['place_accuracy']:.4f} f1={metrics['macro_f1']:.4f} "
            f"empty={int(cohort['empty'][test_idx].sum())} {elapsed:.1f}s",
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
                "n_params": int(n_params),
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
        write_folds(mode, folds, n_params)
        del model
        torch.cuda.empty_cache()


def arm_from_rows(name: str, rows: list) -> dict:
    y_true = np.concatenate([np.asarray(r["y_true"], np.int64) for r in rows])
    y_pred = np.concatenate([np.asarray(r["y_pred"], np.int64) for r in rows])
    checked = []
    for row in rows:
        metrics = taska.fold_metrics(np.asarray(row["y_true"], np.int64), np.asarray(row["y_pred"], np.int64))
        if abs(metrics["place_accuracy"] - float(row["place_accuracy"])) > 1e-9:
            raise SystemExit(f"{name} fold {row['fold']} accuracy does not match stored labels")
        item = dict(row)
        item.update(metrics)
        checked.append(item)
    return taska.arm_block(name, checked, y_true, y_pred)


def load_finished(path: Path, expected_rule: str | None = None) -> list:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("folds_completed") != 50:
        raise SystemExit(f"{path} needs 50 folds")
    if payload.get("n_params") != base.LOCKED_PARAMS:
        raise SystemExit(f"{path} parameter count drifted")
    if expected_rule is not None and payload.get("empty_frame_rule") != expected_rule:
        raise SystemExit(f"{path} mask rule drifted")
    return payload["folds"]


def paper_round(summary: dict) -> dict:
    def pct(x):
        return round(float(x) * 100, 2)

    def num(x, nd):
        return round(float(x), nd)

    arms = {}
    for name, arm in summary["arms"].items():
        arms[name] = {
            "fold_mean_pct": pct(arm["speaker_equal_accuracy"]),
            "sd_pct": pct(arm["speaker_equal_accuracy_sd"]),
            "pooled_pct": pct(arm["pooled_accuracy"]),
            "fold_macro_f1": num(arm["speaker_equal_macro_f1"], 3),
            "fold_balanced_accuracy": num(arm["speaker_equal_balanced_accuracy"], 3),
            "alveolar_to_labial": f"{arm['alveolar_to_labial']}/{arm['alveolar_n']}",
            "n_correct": arm["n_correct"],
        }
    contrasts = {}
    for name, block in summary["contrasts"].items():
        acc = block["speaker_equal_accuracy"]
        f1 = block["macro_f1"]
        contrasts[name] = {
            "accuracy_delta_points": pct(acc["mean_delta"]),
            "accuracy_d": num(acc["cohens_d"], 2),
            "accuracy_p": num(acc["wilcoxon_p"], 3),
            "accuracy_ci_points": [pct(acc["cluster_ci_95"][0]), pct(acc["cluster_ci_95"][1])],
            "accuracy_ci_entirely_above_zero": acc["ci_entirely_above_zero"],
            "macro_f1_delta": num(f1["mean_delta"], 3),
            "macro_f1_d": num(f1["cohens_d"], 2),
            "macro_f1_p": num(f1["wilcoxon_p"], 3),
            "macro_f1_ci": [num(f1["cluster_ci_95"][0], 3), num(f1["cluster_ci_95"][1], 3)],
            "boot_seed": acc["boot_seed"],
        }
    return {"arms": arms, "contrasts": contrasts}


def compare(audit: dict) -> dict:
    protocol = load_protocol()
    audio = audio_rows("taskA")
    mouth_table7 = load_finished(MOUTH_LEDGER, "stem_and_temporal")
    joint_table7 = load_finished(JOINT_LEDGER, "stem_only_audio_retained")
    mouth_crop = load_finished(ledger_path("mouth"), "stem_and_temporal")
    joint_crop = load_finished(ledger_path("joint"), "stem_only_audio_retained")
    arms = {
        "audio": arm_from_rows("audio", audio),
        "mouth_table7": arm_from_rows("mouth_table7", mouth_table7),
        "joint_table7": arm_from_rows("joint_table7", joint_table7),
        "mouth_crop_only": arm_from_rows("mouth_crop_only", mouth_crop),
        "joint_crop_only": arm_from_rows("joint_crop_only", joint_crop),
    }
    order = arms["audio"]["test_speaker"]
    for name, arm in arms.items():
        if arm["test_speaker"] != order:
            raise SystemExit(f"{name} speaker order drifted")
        if THERAPIST in arm["test_speaker"]:
            raise SystemExit(f"{name} still tests the therapist folder")
    contrasts = {
        "joint_crop_only_minus_audio": taska.contrast(
            arms, "joint_crop_only", "audio", BOOT["joint_crop_only_minus_audio"]
        ),
        "table7_joint_minus_joint_crop_only": taska.contrast(
            arms, "joint_table7", "joint_crop_only", BOOT["table7_joint_minus_joint_crop_only"]
        ),
        "table7_mouth_minus_mouth_crop_only": taska.contrast(
            arms, "mouth_table7", "mouth_crop_only", BOOT["table7_mouth_minus_mouth_crop_only"]
        ),
        "mouth_crop_only_minus_audio": taska.contrast(
            arms, "mouth_crop_only", "audio", BOOT["mouth_crop_only_minus_audio"]
        ),
        "joint_crop_only_minus_mouth_crop_only": taska.contrast(
            arms, "joint_crop_only", "mouth_crop_only", BOOT["joint_crop_only_minus_mouth_crop_only"]
        ),
    }
    crop_vs_audio = contrasts["joint_crop_only_minus_audio"]
    crop_would_meet_equation_2 = bool(
        crop_vs_audio["speaker_equal_accuracy"]["ci_entirely_above_zero"]
        and crop_vs_audio["macro_f1"]["mean_delta"] >= base.F1_GAIN_MIN
    )
    summary = {
        "analysis": "clean_50_fold_taskA_crop_without_stored_vector",
        "cohort": "taskA",
        "table_7_remains_primary": True,
        "equation_2_unchanged": True,
        "equation_2_applied_as_replacement_of_table_7": False,
        "crop_only_joint_would_meet_equation_2_against_audio": crop_would_meet_equation_2,
        "audio_arm_retrained": False,
        "audio_ledger": str(AUDIO_LEDGER),
        "mouth_table7_ledger": str(MOUTH_LEDGER),
        "joint_table7_ledger": str(JOINT_LEDGER),
        "protocol": str(PROTOCOL),
        "locked_before_scoring": protocol["locked_before_scoring"],
        "empty_audit": audit,
        "arms": {name: taska.public(arm) for name, arm in arms.items()},
        "contrasts": contrasts,
    }
    summary["paper"] = paper_round(summary)
    (OUT / "taskA_ringkasan.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary["paper"], indent=2), flush=True)
    print("crop_only_joint_would_meet_equation_2_against_audio", crop_would_meet_equation_2, flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", choices=("mouth", "joint", "both"), default="both")
    parser.add_argument("--max-folds", type=int, default=0)
    parser.add_argument("--compare-only", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    load_protocol()
    if torch.__version__ != REQUIRED_TORCH:
        raise SystemExit(f"need {REQUIRED_TORCH}, found {torch.__version__}")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required")
    cohort = load_cohort()
    audit = empty_audit(cohort)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "audit_empty.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    if args.check:
        check_ablation(cohort)
        return
    if args.compare_only:
        compare(audit)
        return
    modes = ("mouth", "joint") if args.arm == "both" else (args.arm,)
    for mode in modes:
        train_arm(mode, cohort, args.max_folds)
    if not args.max_folds and set(modes) == {"mouth", "joint"}:
        compare(audit)


if __name__ == "__main__":
    main()
