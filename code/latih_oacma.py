"""Train onset-aware cross-modal attention on the clean 50-fold Task A cohort.

Locked in hasil/oacma/protokol_terkunci.json before any fold of this run is
scored. Equation (2) is unchanged. Table 7 remains the primary concatenation
test. This reading replaces Equation (8) with audio-to-visual attention and
a learnable bias on stored frames 0-3.

The three arms share one 84,912-parameter module. The audio arm is retrained
because Equation (2) compares crop retained with crop replaced by zeros under
one architecture. Empty crops never enter the visual stem. The joint and
audio arms keep every stored acoustic frame.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.optim import AdamW
from torch.utils.data import DataLoader

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import latih_50fold_taskA as taska
import latih_ablasi_seragam as base
from latih_mask_empty import EXPECTED_EMPTY_CLIPS, EXPECTED_EMPTY_FRAMES, load_cohort
from latih_mask_utama import empty_audit
from oacma import ONSET_FRAMES, OACMAPlace50, count_parameters

ROOT = base.ROOT
OUT = ROOT / "hasil" / "oacma"
PROTOCOL = OUT / "protokol_terkunci.json"
THERAPIST = base.THERAPIST_NAME
REQUIRED_TORCH = "2.6.0+cu124"
BOOT_SEED = 20261241
LOCKED_PARAMS = 84912
MODES = ("audio", "mouth", "joint")


class ArmPack:
    def __init__(self, ac, fo, roi, intra, lengths, empty, y_place, indices, mode):
        self.ac = ac
        self.fo = fo
        self.roi = roi
        self.intra = intra
        self.lengths = lengths
        self.empty = empty
        self.y = y_place
        self.indices = np.asarray(indices, np.int64)
        if mode not in MODES:
            raise ValueError(mode)
        self.mode = mode

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        idx = int(self.indices[i])
        t = int(self.lengths[idx])
        time_keep = torch.ones(t, dtype=torch.bool)
        stem_keep = torch.from_numpy(~self.empty[idx, :t])
        if int(stem_keep.sum()) < 1:
            raise RuntimeError(f"clip {idx} has no non-empty crop")
        if self.mode == "audio":
            acoustic = torch.from_numpy(self.ac[idx, :t].astype(np.float32))
            formants = torch.from_numpy(self.fo[idx, :t].astype(np.float32))
            roi = torch.zeros(t, 64, 64)
            intra = torch.zeros(t, 4)
            vis_keep = torch.zeros(t, dtype=torch.bool)
            arm_time = time_keep
        elif self.mode == "mouth":
            acoustic = torch.zeros(t, 384)
            formants = torch.zeros(t, 7)
            roi = torch.from_numpy(self.roi[idx, :t].astype(np.float32) / 255.0)
            intra = torch.from_numpy(self.intra[idx, :t].astype(np.float32))
            vis_keep = stem_keep
            arm_time = stem_keep
        else:
            acoustic = torch.from_numpy(self.ac[idx, :t].astype(np.float32))
            formants = torch.from_numpy(self.fo[idx, :t].astype(np.float32))
            roi = torch.from_numpy(self.roi[idx, :t].astype(np.float32) / 255.0)
            intra = torch.from_numpy(self.intra[idx, :t].astype(np.float32))
            vis_keep = stem_keep
            arm_time = time_keep
        y = torch.tensor(int(self.y[idx]), dtype=torch.long)
        return acoustic, formants, roi, intra, y, arm_time, vis_keep


def collate_arm(batch):
    ac, fo, roi, intra, ys, times, vis = zip(*batch)
    lens = [int(k.shape[0]) for k in times]
    t_max, b = max(lens), len(batch)
    a = torch.zeros(b, t_max, 384)
    f = torch.zeros(b, t_max, 7)
    r = torch.zeros(b, t_max, 64, 64)
    io = torch.zeros(b, t_max, 4)
    time_mask = torch.zeros(b, t_max, dtype=torch.bool)
    vis_mask = torch.zeros(b, t_max, dtype=torch.bool)
    for i, t in enumerate(lens):
        a[i, :t] = ac[i]
        f[i, :t] = fo[i]
        r[i, :t] = roi[i]
        io[i, :t] = intra[i]
        time_mask[i, :t] = times[i]
        vis_mask[i, :t] = vis[i]
    return a, f, r, io, torch.stack(ys), time_mask, vis_mask


def n_params() -> int:
    params = count_parameters(OACMAPlace50())
    if params != LOCKED_PARAMS:
        raise SystemExit(f"parameter count {params} != {LOCKED_PARAMS}")
    return params


def ledger_path(mode: str) -> Path:
    return OUT / f"taskA_{mode}.json"


def read_folds(path: Path, mode: str) -> list:
    if not path.is_file():
        return []
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("cohort") != "taskA" or payload.get("mode") != mode:
        raise SystemExit(f"{path.name} cohort or mode mismatch")
    if payload.get("fusion") != "onset_aware_cross_modal_attention":
        raise SystemExit(f"{path.name} used a different fusion")
    if payload.get("torch") != REQUIRED_TORCH:
        raise SystemExit(f"{path.name} was written with a different PyTorch")
    if payload.get("n_params") != LOCKED_PARAMS:
        raise SystemExit(f"{path.name} parameter count drifted")
    return payload.get("folds", [])


def write_folds(path: Path, mode: str, folds: list, params: int) -> None:
    path.write_text(
        json.dumps(
            {
                "cohort": "taskA",
                "mode": mode,
                "label_set": "task_a_purified",
                "fusion": "onset_aware_cross_modal_attention",
                "onset_window": "first four stored frames, 0-80 ms",
                "pooling": "masked_mean",
                "empty_frame_rule": {
                    "audio": "no_visual_keys",
                    "mouth": "stem_and_temporal",
                    "joint": "stem_only_audio_retained",
                }[mode],
                "audio_arm_retrained": True,
                "architecture": "OACMAPlace50",
                "n_params": int(params),
                "torch": REQUIRED_TORCH,
                "folds_completed": len(folds),
                "folds": folds,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def onset_mass(attn: torch.Tensor, time_mask: torch.Tensor) -> torch.Tensor:
    # attn: B, heads, Tq, Tk
    steps = torch.arange(attn.size(-1), device=attn.device)
    onset = steps < ONSET_FRAMES
    mass = attn[..., onset].sum(dim=-1)
    valid = time_mask[:, None, :].to(dtype=mass.dtype)
    denom = valid.sum(dim=-1).clamp_min(1.0) * attn.size(1)
    return (mass * valid).sum(dim=(1, 2)) / denom.squeeze(-1)


def run_epoch(model, loader, opt, weights, device, train, scaler=None):
    model.train(train)
    total, n = 0.0, 0
    logits_all, y_all, mass_all = [], [], []
    use_amp = device.type == "cuda"
    for a, f, r, io, y, time_mask, vis_mask in loader:
        tensors = [a, f, r, io, y, time_mask, vis_mask]
        a, f, r, io, y, time_mask, vis_mask = [t.to(device, non_blocking=True) for t in tensors]
        with torch.amp.autocast("cuda", enabled=use_amp):
            encoded = model.encode(a, f, r, io, time_mask, vis_mask)
            logits = encoded["logits"]
            loss = F.cross_entropy(logits, y, weight=weights.to(device))
        if train:
            opt.zero_grad(set_to_none=True)
            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                opt.step()
        total += float(loss.item()) * len(y)
        n += len(y)
        logits_all.append(logits.detach().float().cpu().numpy())
        y_all.append(y.detach().cpu().numpy())
        mass_all.append(onset_mass(encoded["attn"].detach().float(), time_mask).cpu().numpy())
    return (
        total / max(n, 1),
        np.concatenate(y_all),
        np.concatenate(logits_all),
        np.concatenate(mass_all),
    )


def train_arm(mode: str, y_place: np.ndarray, cohort: dict, max_folds: int) -> None:
    device = torch.device("cuda")
    params = n_params()
    speakers = cohort["speakers"]
    unique = taska.roster(speakers)
    kept = [s for s in unique if s != THERAPIST]
    if max_folds:
        kept = kept[:max_folds]
    path = ledger_path(mode)
    folds = read_folds(path, mode)
    print(f"resume taskA/{mode} from {len(folds)} folds params={params}", flush=True)
    seed_of = {spk: base.SEED0 + fi for fi, spk in enumerate(unique)}
    acoustic, formants, intra = cohort["acoustic"], cohort["formants"], cohort["intra"]
    lengths = cohort["lengths"]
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
            mode, acoustic, formants, intra, lengths, speakers, tr_idx, test_idx, apply_idx
        )
        model = OACMAPlace50().to(device)
        opt = AdamW(model.parameters(), lr=base.LR, weight_decay=base.WD)
        scaler = torch.amp.GradScaler("cuda", enabled=True)
        weights = base.class_weights(y_place[tr_idx], 3)
        pack = lambda idx, mode=mode: ArmPack(
            ac_n, fo_n, cohort["roi"], io_n, lengths, cohort["empty"], y_place, idx, mode
        )
        loaders = {
            "tr": DataLoader(pack(tr_idx), base.BATCH, True, collate_fn=collate_arm, pin_memory=True),
            "va": DataLoader(pack(va_idx), base.BATCH, False, collate_fn=collate_arm, pin_memory=True),
            "te": DataLoader(pack(test_idx), base.BATCH, False, collate_fn=collate_arm, pin_memory=True),
        }
        best_loss, best_state, stale, best_ep = np.inf, None, 0, 0
        for ep in range(1, base.EPOCHS + 1):
            run_epoch(model, loaders["tr"], opt, weights, device, True, scaler)
            va_loss, _, _, _ = run_epoch(model, loaders["va"], opt, weights, device, False)
            if va_loss < best_loss - 1e-6:
                best_loss, best_ep, stale = va_loss, ep, 0
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                stale += 1
                if stale >= base.PATIENCE:
                    break
        if best_state is None:
            raise SystemExit(f"taskA/{mode} fold {fi + 1} produced no validation loss")
        model.load_state_dict(best_state)
        _, yt, logits, mass = run_epoch(model, loaders["te"], opt, weights, device, False)
        if not np.array_equal(yt, y_place[test_idx]):
            raise SystemExit(f"taskA/{mode} fold {fi + 1} prediction order mismatch")
        proba = base.softmax(logits)
        pred = proba.argmax(1)
        metrics = taska.fold_metrics(yt, pred)
        elapsed = time.perf_counter() - started
        print(
            f"taskA/{mode} fold {fi + 1}/{len(kept)} seed={seed} ep={best_ep} "
            f"acc={metrics['place_accuracy']:.4f} f1={metrics['macro_f1']:.4f} "
            f"onset_mass={float(mass.mean()):.3f} {elapsed:.1f}s",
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
                "n_params": int(params),
                "onset_bias": float(model.cross.onset_bias.detach().cpu()),
                "onset_mass_mean": float(mass.mean()),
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
        write_folds(path, mode, folds, params)
        del model
        torch.cuda.empty_cache()


def arm_from_rows(name: str, rows: list) -> dict:
    true_all = [np.asarray(r["y_true"], np.int64) for r in rows]
    pred_all = [np.asarray(r["y_pred"], np.int64) for r in rows]
    packed = []
    for row, yt, yp in zip(rows, true_all, pred_all):
        metrics = taska.fold_metrics(yt, yp)
        if abs(metrics["place_accuracy"] - float(row["place_accuracy"])) > 1e-9:
            raise SystemExit(f"{name} fold {row['fold']} accuracy does not match stored labels")
        packed.append({**row, **metrics})
    block = taska.arm_block(name, packed, np.concatenate(true_all), np.concatenate(pred_all))
    block["onset_mass_mean"] = float(np.mean([r["onset_mass_mean"] for r in rows]))
    block["onset_bias_mean"] = float(np.mean([r["onset_bias"] for r in rows]))
    return block


def compare(audit: dict) -> dict:
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    if protocol.get("bootstrap_seed") != BOOT_SEED or protocol.get("locked_before_scoring") is not True:
        raise SystemExit("protocol lock is missing or the bootstrap seed drifted")
    rows = {}
    for mode in MODES:
        payload = json.loads(ledger_path(mode).read_text(encoding="utf-8"))
        if payload.get("folds_completed") != 50:
            raise SystemExit(f"taskA/{mode} needs 50 folds")
        rows[mode] = payload["folds"]
    arms = {name: arm_from_rows(name, rows[name]) for name in MODES}
    order = arms["audio"]["test_speaker"]
    for mode in ("mouth", "joint"):
        if arms[mode]["test_speaker"] != order:
            raise SystemExit(f"taskA/{mode} speaker order drifted")
        if THERAPIST in arms[mode]["test_speaker"]:
            raise SystemExit(f"taskA/{mode} still tests the therapist folder")
    crop = taska.contrast(arms, "joint", "audio", BOOT_SEED)
    mouth_gap = taska.contrast(arms, "mouth", "audio", BOOT_SEED)
    passed = bool(
        crop["speaker_equal_accuracy"]["ci_entirely_above_zero"]
        and crop["macro_f1"]["mean_delta"] >= base.F1_GAIN_MIN
    )
    summary = {
        "analysis": "clean_50_fold_taskA_onset_aware_cross_modal_attention",
        "cohort": "taskA",
        "fusion": "onset_aware_cross_modal_attention",
        "onset_window": "first four stored frames, 0-80 ms",
        "pooling": "masked_mean",
        "audio_arm_retrained": True,
        "boot_seed": BOOT_SEED,
        "equation_2_passed": passed,
        "pass_rule": {
            "contrast": "joint_minus_audio",
            "accuracy_cluster_ci_entirely_above_zero": True,
            "macro_f1_mean_delta_at_least": base.F1_GAIN_MIN,
            "boot_seed": BOOT_SEED,
            "n_boot": base.N_BOOT,
            "applied_to_folds": 50,
            "rule_changed_after_seeing_results": False,
        },
        "empty_audit": audit,
        "n_params": n_params(),
        "arms": {
            name: {
                **taska.public(arms[name]),
                "onset_mass_mean": arms[name]["onset_mass_mean"],
                "onset_bias_mean": arms[name]["onset_bias_mean"],
            }
            for name in MODES
        },
        "contrasts": {"joint_minus_audio": crop, "mouth_minus_audio": mouth_gap},
    }
    summary["paper_rounding"] = taska.paper_numbers(
        {
            "arms": summary["arms"],
            "contrasts": summary["contrasts"],
            "equation_2_passed": passed,
        }
    )
    (OUT / "taskA_ringkasan.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({"equation_2_passed": passed, "paper_rounding": summary["paper_rounding"]}, indent=2), flush=True)
    return summary


def check_model(cohort: dict) -> None:
    audit = empty_audit(cohort)
    model = OACMAPlace50()
    params = n_params()
    holders = np.flatnonzero(cohort["empty"].any(1) & (cohort["speakers"] != THERAPIST))[:8]
    y = cohort["y_pure"]
    reports = {}
    for mode in MODES:
        pack = ArmPack(
            cohort["acoustic"],
            cohort["formants"],
            cohort["roi"],
            cohort["intra"],
            cohort["lengths"],
            cohort["empty"],
            y,
            holders,
            mode,
        )
        batch = collate_arm([pack[i] for i in range(len(pack))])
        time_mask, vis_mask = batch[-2], batch[-1]
        model.train()
        encoded = model.encode(*batch[:4], time_mask, vis_mask)
        encoded["logits"].sum().backward()
        if not torch.isfinite(encoded["logits"]).all():
            raise SystemExit(f"{mode} logits are not finite")
        reports[mode] = {
            "time_frames": int(time_mask.sum()),
            "visual_frames": int(vis_mask.sum()),
            "logits": list(encoded["logits"].shape),
            "onset_bias_grad": None if model.cross.onset_bias.grad is None else float(model.cross.onset_bias.grad),
        }
        model.zero_grad(set_to_none=True)
    if reports["audio"]["visual_frames"] != 0:
        raise SystemExit("audio arm still has visual keys")
    if reports["joint"]["time_frames"] <= reports["joint"]["visual_frames"]:
        raise SystemExit("joint arm did not retain empty-crop timesteps")
    print(json.dumps({"empty_audit": audit, "n_params": params, "arms": reports}, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", choices=("audio", "mouth", "joint", "both", "all"), default="all")
    parser.add_argument("--max-folds", type=int, default=0)
    parser.add_argument("--compare-only", action="store_true")
    parser.add_argument("--check-model", action="store_true")
    args = parser.parse_args()
    if not PROTOCOL.is_file():
        raise SystemExit("locked protocol is missing")
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    if protocol.get("locked_before_scoring") is not True or protocol.get("bootstrap_seed") != BOOT_SEED:
        raise SystemExit("protocol lock drifted")
    cohort = load_cohort()
    audit = empty_audit(cohort)
    if int(cohort["empty"].sum()) != EXPECTED_EMPTY_FRAMES:
        raise SystemExit("empty-frame count drifted")
    if int(cohort["empty"].any(1).sum()) != EXPECTED_EMPTY_CLIPS:
        raise SystemExit("empty-clip count drifted")
    if args.check_model:
        check_model(cohort)
        return
    if torch.__version__ != REQUIRED_TORCH:
        raise SystemExit(f"need {REQUIRED_TORCH}, found {torch.__version__}")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "audit_empty.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    modes = MODES if args.arm in ("all", "both") else (args.arm,)
    if args.compare_only:
        compare(audit)
        return
    for mode in modes:
        train_arm(mode, cohort["y_pure"], cohort, args.max_folds)
    if args.max_folds:
        return
    if set(modes) == set(MODES):
        compare(audit)


if __name__ == "__main__":
    main()
