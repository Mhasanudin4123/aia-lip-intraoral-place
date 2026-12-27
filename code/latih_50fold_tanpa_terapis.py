"""Clean 50-fold retraining with the therapist folder removed from every split.

Supplementary Table S3 dropped the therapist folder only when the 51-fold
ledgers were scored. This script refits the three matched Place50Encoder arms
after those clips are removed from the roster. A therapist-labeled clip cannot
be a training item, an inner-validation item, or a test item.

Each retained speaker keeps the seed already stored for it in the 51-fold
ledger (42 plus its zero-based index in the original alphabetical roster).
The inner split is redrawn with that seed on the reduced speaker list.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader

import latih_ablasi_seragam as base

OUT = base.ROOT / "hasil" / "ablasi_tanpa_terapis"
THERAPIST = base.THERAPIST_NAME
BOOT_SEED = base.THERAPIST_SEED
MODES = base.MODES


def roster(speakers: np.ndarray) -> tuple[list[str], int]:
    unique = [str(s) for s in sorted(np.unique(speakers))]
    if THERAPIST not in unique:
        raise SystemExit(f"{THERAPIST} is not a speaker in the feature archive")
    n_clips = int(np.sum(speakers == THERAPIST))
    if n_clips != 81:
        raise SystemExit(f"expected 81 {THERAPIST} clips, found {n_clips}")
    kept = [s for s in unique if s != THERAPIST]
    if len(unique) != 51 or len(kept) != 50:
        raise SystemExit(f"expected 51 speakers and 50 after exclusion, found {len(unique)} and {len(kept)}")
    if int(np.sum(speakers != THERAPIST)) != 814:
        raise SystemExit("expected 814 clips after the therapist folder is removed")
    return unique, n_clips


def audit_original_pools(speakers: np.ndarray, unique: list[str]) -> dict:
    """Replay the 51-fold inner split and count where the therapist clips went."""
    train_folds = 0
    val_folds = 0
    test_folds = 0
    for fi, test_spk in enumerate(unique):
        seed = base.SEED0 + fi
        pool = np.flatnonzero(speakers != test_spk)
        tr_idx, va_idx = base.split_inner(pool, speakers, 0.2, seed)
        n_tr = int(np.sum(speakers[tr_idx] == THERAPIST))
        n_va = int(np.sum(speakers[va_idx] == THERAPIST))
        n_te = int(np.sum(speakers == test_spk) if test_spk == THERAPIST else 0)
        if test_spk == THERAPIST:
            test_folds += 1
            if n_tr or n_va:
                raise SystemExit("therapist test fold also kept therapist clips in the pool")
        elif n_tr and not n_va:
            train_folds += 1
        elif n_va and not n_tr:
            val_folds += 1
        else:
            raise SystemExit(f"fold {fi + 1} did not assign the therapist speaker to one split")
        if n_tr not in (0, 81) or n_va not in (0, 81):
            raise SystemExit("therapist clips were split across train and validation")
    if train_folds + val_folds + test_folds != 51:
        raise SystemExit("contamination audit did not cover 51 folds")
    return {
        "analysis": "replay_of_51_fold_inner_split",
        "retrained": False,
        "therapist_speaker": THERAPIST,
        "therapist_clips": 81,
        "folds_as_test": test_folds,
        "folds_with_therapist_clips_in_training": train_folds,
        "folds_with_therapist_clips_in_inner_validation": val_folds,
        "note": (
            "On every fold that did not hold out the therapist folder, all 81 clips "
            "entered either training or inner validation. Scoring them out afterwards "
            "does not remove them from those pools."
        ),
    }


def assert_clean(speakers, tr_idx, va_idx, test_idx, kept: list[str]) -> None:
    parts = (tr_idx, va_idx, test_idx)
    for idx in parts:
        if np.any(speakers[idx] == THERAPIST):
            raise SystemExit("therapist clip entered a split")
    seen = [set(speakers[idx].tolist()) for idx in parts]
    if seen[0] & seen[1] or seen[0] & seen[2] or seen[1] & seen[2]:
        raise SystemExit("speaker overlap across train, validation, and test")
    if set().union(*seen) != set(kept):
        raise SystemExit("a retained speaker is missing from the fold")
    if len(tr_idx) + len(va_idx) + len(test_idx) != 814:
        raise SystemExit("fold does not partition the 814 retained clips")
    n_tr = len(seen[0])
    n_va = len(seen[1])
    if n_tr != 39 or n_va != 10 or len(seen[2]) != 1:
        raise SystemExit(f"unexpected speaker counts train={n_tr} val={n_va} test={len(seen[2])}")


def ledger_path(mode: str) -> Path:
    return OUT / f"{mode}.json"


def read_folds(mode: str, stamp: dict) -> list:
    path = ledger_path(mode)
    if not path.is_file():
        return []
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("environment", {}).get("torch") != stamp["torch"]:
        raise SystemExit(f"{path.name} was written with a different PyTorch and will not be resumed")
    if payload.get("environment", {}).get("feature_archive_sha256") != stamp["feature_archive_sha256"]:
        raise SystemExit(f"{path.name} does not match the feature archive")
    if payload.get("mode") != mode or payload.get("therapist_excluded_from_all_splits") is not True:
        raise SystemExit(f"{path.name} is not a clean therapist-excluded ledger")
    return payload.get("folds", [])


def write_folds(mode: str, stamp: dict, folds: list, n_params: int, audit: dict) -> None:
    zeroed = {
        "audio": "mouth crop and four intra-oral ratios",
        "mouth": "Whisper-last frames and seven formants",
        "joint": "none",
    }[mode]
    ledger_path(mode).write_text(
        json.dumps(
            {
                "mode": mode,
                "input": {"audio": "(0, 0, A)", "mouth": "(V, C, 0)", "joint": "(V, C, A)"}[mode],
                "trained_from_scratch": True,
                "therapist_excluded_from_all_splits": True,
                "excluded_speaker": THERAPIST,
                "excluded_clips": 81,
                "retained_speakers": 50,
                "retained_clips": 814,
                "seed_policy": (
                    "seed = 42 + zero-based index of the test speaker in the original "
                    "51-speaker alphabetical roster"
                ),
                "architecture": "Place50Encoder",
                "n_params": int(n_params),
                "zeroed_input": zeroed,
                "outputs": list(base.PLACE_NAMES),
                "contamination_audit": audit,
                "environment": stamp,
                "folds_completed": len(folds),
                "folds": folds,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def train_mode(mode: str, max_folds: int, stamp: dict, audit: dict, unique: list[str]) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise SystemExit("refusing to retrain the sensitivity on CPU")
    acoustic, formants, roi, intra, lengths, speakers, labels, y, y_place = base.load_arrays()
    n_params = sum(p.numel() for p in base.Place50Encoder().parameters())
    if n_params != base.LOCKED_PARAMS:
        raise SystemExit(f"Place50Encoder drifted: {n_params} parameters, locked count is {base.LOCKED_PARAMS}")
    full, _ = roster(speakers)
    if full != unique:
        raise SystemExit("speaker roster changed between the audit and training")
    kept = [s for s in unique if s != THERAPIST]
    if max_folds:
        kept = kept[:max_folds]

    folds = read_folds(mode, stamp)
    if len(folds) > len(kept):
        raise SystemExit(f"{mode} ledger has more folds than this run")
    print(f"resume {mode} from {len(folds)} clean folds on {device}", flush=True)

    seed_of = {spk: base.SEED0 + fi for fi, spk in enumerate(unique)}
    for fi, test_spk in enumerate(kept):
        if fi < len(folds):
            continue
        started = time.perf_counter()
        seed = seed_of[test_spk]
        base.seed_all(seed)
        test_idx = np.flatnonzero(speakers == test_spk)
        pool = np.flatnonzero((speakers != test_spk) & (speakers != THERAPIST))
        tr_idx, va_idx = base.split_inner(pool, speakers, 0.2, seed)
        retained = [s for s in unique if s != THERAPIST]
        if max_folds:
            present = {str(s) for s in speakers[np.concatenate([tr_idx, va_idx, test_idx])]}
            if THERAPIST in present:
                raise SystemExit("therapist clip entered a partial fold")
            if test_spk not in present or len(present) != 50:
                raise SystemExit("partial fold does not partition the 50 retained speakers")
        else:
            assert_clean(speakers, tr_idx, va_idx, test_idx, retained)
        apply_idx = np.concatenate([tr_idx, va_idx, test_idx])
        ac_n, fo_n, io_n = base.normalize(
            mode, acoustic, formants, intra, lengths, speakers, tr_idx, test_idx, apply_idx
        )
        model = base.Place50Encoder().to(device)
        opt = AdamW(model.parameters(), lr=base.LR, weight_decay=base.WD)
        scaler = torch.amp.GradScaler("cuda", enabled=True)
        w = base.class_weights(y_place[tr_idx], 3)
        pack = lambda idx, mode=mode: base.ModePack(ac_n, fo_n, roi, io_n, lengths, y_place, idx, mode)
        loaders = {
            "tr": DataLoader(pack(tr_idx), base.BATCH, True, collate_fn=base.collate),
            "va": DataLoader(pack(va_idx), base.BATCH, False, collate_fn=base.collate),
            "te": DataLoader(pack(test_idx), base.BATCH, False, collate_fn=base.collate),
        }
        best_loss, best_state, stale, best_ep = np.inf, None, 0, 0
        for ep in range(1, base.EPOCHS + 1):
            base.run_epoch(model, loaders["tr"], opt, w, device, True, scaler)
            va_loss, _, _ = base.run_epoch(model, loaders["va"], opt, w, device, False)
            if va_loss < best_loss - 1e-6:
                best_loss, best_ep, stale = va_loss, ep, 0
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                stale += 1
                if stale >= base.PATIENCE:
                    break
        if best_state is None:
            raise SystemExit(f"{mode} fold {fi + 1} produced no validation loss")
        model.load_state_dict(best_state)
        _, yt, logits = base.run_epoch(model, loaders["te"], opt, w, device, False)
        proba = base.softmax(logits)
        if not np.array_equal(yt, y_place[test_idx]):
            raise SystemExit(f"fold {fi + 1} prediction order mismatch")
        metrics = base.fold_metrics(y[test_idx], proba)
        elapsed = time.perf_counter() - started
        print(
            f"{mode} fold {fi + 1}/{len(kept)} seed={seed} ep={best_ep} "
            f"n_tr={len(tr_idx)} n_va={len(va_idx)} n_te={len(test_idx)} "
            f"acc={metrics['place_accuracy']:.4f} f1={metrics['macro_f1']:.4f} "
            f"alv2lab={metrics['alveolar_to_labial']}/{metrics['n_alveolar']} "
            f"{elapsed:.1f}s",
            flush=True,
        )
        folds.append(
            {
                "fold": fi + 1,
                "seed": int(seed),
                "original_roster_index": int(unique.index(test_spk)),
                "test_speaker": test_spk,
                "n_test": metrics["n_test"],
                "n_train": int(len(tr_idx)),
                "n_inner_validation": int(len(va_idx)),
                "n_train_speakers": 39,
                "n_inner_validation_speakers": 10,
                "therapist_clips_in_train": 0,
                "therapist_clips_in_inner_validation": 0,
                "therapist_clips_in_test": 0,
                "selected_epoch": int(best_ep),
                "n_params": int(n_params),
                "place_accuracy": metrics["place_accuracy"],
                "macro_f1": metrics["macro_f1"],
                "alveolar_to_labial": metrics["alveolar_to_labial"],
                "n_alveolar": metrics["n_alveolar"],
                "y_true": y[test_idx].tolist(),
                "proba": np.round(proba, 6).tolist(),
            }
        )
        write_folds(mode, stamp, folds, n_params, audit)
        del model
        torch.cuda.empty_cache()


def paper_numbers(summary: dict) -> dict:
    def pct(x, nd=2):
        return round(float(x) * 100, nd)

    def num(x, nd):
        return round(float(x), nd)

    arms = {}
    for name, arm in summary["arms"].items():
        arms[name] = {
            "fold_mean_pct": pct(arm["speaker_equal_accuracy"]),
            "sd_pct": pct(arm["speaker_equal_accuracy_sd"]),
            "pooled_pct": pct(arm["pooled_accuracy"]),
            "fold_macro_f1": num(arm["speaker_equal_macro_f1"], 3),
            "alveolar_to_labial": f"{arm['alveolar_to_labial']}/{arm['alveolar_n']}",
            "n_correct": arm["n_correct"],
            "n_clips": arm["n_clips"],
        }
    contrasts = {}
    for name, block in summary["contrasts"].items():
        contrasts[name] = {}
        for metric, row in block.items():
            if metric == "speaker_equal_accuracy":
                contrasts[name][metric] = {
                    "points": pct(row["mean_delta"]),
                    "d": num(row["cohens_d"], 2),
                    "p": num(row["wilcoxon_p"], 3),
                    "ci_points": [pct(row["cluster_ci_95"][0]), pct(row["cluster_ci_95"][1])],
                }
            elif metric == "macro_f1":
                contrasts[name][metric] = {
                    "mean_delta": num(row["mean_delta"], 3),
                    "d": num(row["cohens_d"], 2),
                    "p": num(row["wilcoxon_p"], 3),
                    "ci": [num(row["cluster_ci_95"][0], 3), num(row["cluster_ci_95"][1], 3)],
                }
            else:
                contrasts[name][metric] = {
                    "mean_delta": num(row["mean_delta"], 2),
                    "d": num(row["cohens_d"], 2),
                    "p": num(row["wilcoxon_p"], 3),
                    "ci": [num(row["cluster_ci_95"][0], 2), num(row["cluster_ci_95"][1], 2)],
                }
    return {"arms": arms, "contrasts": contrasts, "equation_2_passed": summary["equation_2_passed"]}


def compare(stamp: dict, audit: dict) -> None:
    payloads = {}
    arms = {}
    for mode in MODES:
        payload = json.loads(ledger_path(mode).read_text(encoding="utf-8"))
        if payload["folds_completed"] != 50:
            raise SystemExit(f"{mode} needs 50 clean folds before the comparison")
        if payload.get("therapist_excluded_from_all_splits") is not True:
            raise SystemExit(f"{mode} ledger is not marked clean")
        payloads[mode] = payload
        y_true, y_pred = base.predictions(payload)
        arms[mode] = base.arm_summary(mode, payload["folds"], y_true, y_pred)
        if any(row["therapist_clips_in_train"] or row["therapist_clips_in_inner_validation"] or row["therapist_clips_in_test"] for row in payload["folds"]):
            raise SystemExit(f"{mode} ledger records a therapist clip inside a split")
        if sum(row["n_test"] for row in payload["folds"]) != 814:
            raise SystemExit(f"{mode} does not cover 814 test clips")
    speakers = arms["audio"]["test_speaker"]
    for mode in MODES:
        if arms[mode]["test_speaker"] != speakers:
            raise SystemExit(f"{mode} speaker order drifted")
        if THERAPIST in arms[mode]["test_speaker"]:
            raise SystemExit(f"{mode} still tests the therapist folder")
    if not np.array_equal(base.predictions(payloads["audio"])[0], base.predictions(payloads["joint"])[0]):
        raise SystemExit("place labels are not aligned across arms")
    contrasts = {
        "joint_minus_audio": base.contrast_block(arms, "joint", "audio", BOOT_SEED),
        "mouth_minus_audio": base.contrast_block(arms, "mouth", "audio", BOOT_SEED),
    }
    crop = contrasts["joint_minus_audio"]
    passed = bool(
        crop["speaker_equal_accuracy"]["ci_entirely_above_zero"]
        and crop["macro_f1"]["mean_delta"] >= base.F1_GAIN_MIN
    )
    summary = {
        "analysis": "clean_50_fold_retraining_excluding_therapist_folder",
        "retrained": True,
        "therapist_excluded_from": ["training", "inner_validation", "testing"],
        "architecture": "Place50Encoder",
        "n_params": base.LOCKED_PARAMS,
        "trained_from_scratch": True,
        "arms_trained_together": list(MODES),
        "environment": stamp,
        "contamination_audit": audit,
        "pass_rule": {
            "contrast": "joint_minus_audio",
            "accuracy_cluster_ci_entirely_above_zero": True,
            "macro_f1_mean_delta_at_least": base.F1_GAIN_MIN,
            "boot_seed": BOOT_SEED,
            "n_boot": base.N_BOOT,
            "applied_to_folds": 50,
        },
        "equation_2_passed": passed,
        "arms": {name: base.public_arm(arms[name]) for name in MODES},
        "contrasts": contrasts,
    }
    summary["paper_rounding"] = paper_numbers(summary)
    (OUT / "ringkasan.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({"equation_2_passed": passed, "paper_rounding": summary["paper_rounding"]}, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", choices=("audio", "mouth", "joint", "all"), default="all")
    parser.add_argument("--max-folds", type=int, default=0)
    parser.add_argument("--compare-only", action="store_true")
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    stamp = base.environment()
    (OUT / "lingkungan.json").write_text(json.dumps(stamp, indent=2), encoding="utf-8")
    speakers = np.load(base.ARCHIVE, allow_pickle=True)["speakers"].astype(str)
    unique, _ = roster(speakers)
    audit = audit_original_pools(speakers, unique)
    (OUT / "audit_kontaminasi.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps(audit, indent=2), flush=True)
    if args.audit_only:
        return
    if not args.compare_only:
        modes = MODES if args.arm == "all" else (args.arm,)
        for mode in modes:
            train_mode(mode, args.max_folds, stamp, audit, unique)
    if args.compare_only or (args.arm == "all" and not args.max_folds):
        compare(stamp, audit)


if __name__ == "__main__":
    main()
