"""Corrected Task A joint arm: empty crops leave the visual stem, audio stays.

Locked in hasil/mask_utama_audio_tetap/protokol_terkunci.json before any fold
of this run is scored. Equation (2) is unchanged.

The previous primary joint arm removed each all-zero crop from the visual
stem and then also removed that timestep from the temporal path. The audio
arm kept every stored acoustic frame. Joint minus audio therefore did not
isolate the crop. This run keeps the stem mask and restores the acoustic
state. The temporal mask is the stored clip length, matching the audio arm.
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
from latih_mask_empty import load_cohort
from latih_mask_utama import audio_rows, empty_audit
from loso51_two_stage_place50_arm import Place50Encoder

ROOT = base.ROOT
OUT = ROOT / "hasil" / "mask_utama_audio_tetap"
PROTOCOL = OUT / "protokol_terkunci.json"
THERAPIST = base.THERAPIST_NAME
REQUIRED_TORCH = "2.6.0+cu124"
BOOT_SEED = 20261238
AUDIO_LEDGER = ROOT / "hasil" / "taskA_50" / "encoder_audio.json"
MOUTH_LEDGER = ROOT / "hasil" / "mask_utama" / "taskA_mouth.json"
OLD_JOINT = ROOT / "hasil" / "mask_utama" / "taskA_joint.json"


class AudioRetainedJointEncoder(Place50Encoder):
    """76,719 parameters. Empty crops skip the stem. Audio stays on every frame."""

    def forward(self, acoustic, formants, roi, intra, time_mask, stem_mask):
        if time_mask.dtype != torch.bool or stem_mask.dtype != torch.bool:
            raise RuntimeError("masks must be boolean")
        if bool((stem_mask & ~time_mask).any()):
            raise RuntimeError("a stem frame sits outside the clip length")
        a = self.audio_norm(
            self.audio_fuse(torch.cat([self.whisper_proj(acoustic), self.formant_proj(formants)], -1))
        )
        b, t, h, w = roi.shape
        flat = stem_mask.reshape(-1)
        v = a.new_zeros(b, t, a.shape[-1])
        if bool(flat.any()):
            roi_v = roi.reshape(b * t, h, w)[flat].unsqueeze(1)
            intra_v = intra.reshape(b * t, intra.shape[-1])[flat].unsqueeze(1)
            coded = self.visual(roi_v, intra_v).squeeze(1).to(dtype=a.dtype)
            idx = flat.nonzero(as_tuple=False).squeeze(1)
            v = v.reshape(b * t, a.shape[-1]).index_copy(0, idx, coded).view(b, t, a.shape[-1])
        h = self.fuse_norm(self.fuse(torch.cat([a, v], -1)))
        gate = time_mask.to(dtype=h.dtype).unsqueeze(-1)
        h = h * gate
        h = h + self.dw(h.transpose(1, 2)).transpose(1, 2)
        h = h * gate
        h = self.encoder(h, src_key_padding_mask=~time_mask)
        h = self.norm(h)
        pooled = (h * gate).sum(1) / gate.sum(1).clamp_min(1.0)
        return self.head(pooled)


class JointPack:
    def __init__(self, ac, fo, roi, intra, lengths, empty, y_place, indices):
        self.ac = ac
        self.fo = fo
        self.roi = roi
        self.intra = intra
        self.lengths = lengths
        self.empty = empty
        self.y = y_place
        self.indices = np.asarray(indices, np.int64)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        idx = int(self.indices[i])
        t = int(self.lengths[idx])
        acoustic = torch.from_numpy(self.ac[idx, :t].astype(np.float32))
        formants = torch.from_numpy(self.fo[idx, :t].astype(np.float32))
        roi = torch.from_numpy(self.roi[idx, :t].astype(np.float32) / 255.0)
        intra = torch.from_numpy(self.intra[idx, :t].astype(np.float32))
        time_keep = torch.ones(t, dtype=torch.bool)
        stem_keep = torch.from_numpy(~self.empty[idx, :t])
        y = torch.tensor(int(self.y[idx]), dtype=torch.long)
        return acoustic, formants, roi, intra, y, time_keep, stem_keep


def collate_joint(batch):
    ac, fo, roi, intra, ys, times, stems = zip(*batch)
    lens = [int(k.shape[0]) for k in times]
    t_max, b = max(lens), len(batch)
    a = torch.zeros(b, t_max, 384)
    f = torch.zeros(b, t_max, 7)
    r = torch.zeros(b, t_max, 64, 64)
    io = torch.zeros(b, t_max, 4)
    time_mask = torch.zeros(b, t_max, dtype=torch.bool)
    stem_mask = torch.zeros(b, t_max, dtype=torch.bool)
    for i, t in enumerate(lens):
        a[i, :t] = ac[i]
        f[i, :t] = fo[i]
        r[i, :t] = roi[i]
        io[i, :t] = intra[i]
        time_mask[i, :t] = times[i]
        stem_mask[i, :t] = stems[i]
    return a, f, r, io, torch.stack(ys), time_mask, stem_mask


def run_epoch(model, loader, opt, weights, device, train, scaler=None):
    model.train(train)
    total, n = 0.0, 0
    logits_all, y_all = [], []
    use_amp = device.type == "cuda"
    for a, f, r, io, y, time_mask, stem_mask in loader:
        tensors = [a, f, r, io, y, time_mask, stem_mask]
        a, f, r, io, y, time_mask, stem_mask = [t.to(device, non_blocking=True) for t in tensors]
        with torch.amp.autocast("cuda", enabled=use_amp):
            logits = model(a, f, r, io, time_mask, stem_mask)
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
    return total / max(n, 1), np.concatenate(y_all), np.concatenate(logits_all)


def ledger_path() -> Path:
    return OUT / "taskA_joint.json"


def read_folds() -> list:
    path = ledger_path()
    if not path.exists():
        return []
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("empty_frame_rule") != "stem_only_audio_retained":
        raise SystemExit("joint ledger used a different mask")
    if payload.get("torch") != REQUIRED_TORCH:
        raise SystemExit("joint ledger torch build drifted")
    return list(payload.get("folds", []))


def write_ledger(folds: list) -> None:
    payload = {
        "cohort": "taskA",
        "mode": "joint",
        "label_set": "task_a_purified",
        "empty_frame_rule": "stem_only_audio_retained",
        "mask_definition": (
            "an all-zero 64x64 crop does not enter either visual convolution or either "
            "batch-normalization layer; the acoustic state at that frame is retained; "
            "the temporal mask is the stored clip length"
        ),
        "audio_arm_retrained": False,
        "architecture": "AudioRetainedJointEncoder",
        "n_params": 76719,
        "torch": REQUIRED_TORCH,
        "folds_completed": len(folds),
        "folds": folds,
    }
    ledger_path().write_text(json.dumps(payload), encoding="utf-8")


def check_mask(cohort: dict) -> None:
    device = torch.device("cuda")
    model = AudioRetainedJointEncoder().to(device).eval()
    holders = np.flatnonzero(cohort["empty"].any(1) & (cohort["speakers"] != THERAPIST))[:8]
    if len(holders) < 8:
        raise SystemExit("not enough retained clips with an empty frame")
    pack = JointPack(
        cohort["acoustic"],
        cohort["formants"],
        cohort["roi"],
        cohort["intra"],
        cohort["lengths"],
        cohort["empty"],
        cohort["y_pure"],
        holders,
    )
    batch = collate_joint([pack[i] for i in range(len(pack))])
    time_mask = batch[-2]
    stem_mask = batch[-1]
    if int(time_mask.sum()) <= int(stem_mask.sum()):
        raise SystemExit("the corrected joint mask did not retain any empty-crop timestep")
    seen = {"calls": 0, "frames": 0, "zeros": 0}

    def hook(_module, inputs, _output):
        x = inputs[0]
        seen["calls"] += 1
        seen["frames"] += int(x.shape[0])
        seen["zeros"] += int((x.flatten(1).abs().sum(1) == 0).sum())

    handle = model.visual.cnn[0].register_forward_hook(hook)
    with torch.no_grad():
        logits = model(*[t.to(device) for t in batch[:4]], time_mask.to(device), stem_mask.to(device))
    handle.remove()
    expected = int(stem_mask.sum())
    if seen["calls"] != 1 or seen["frames"] != expected or seen["zeros"] != 0:
        raise SystemExit(f"stem mask failed: {seen} expected {expected}")
    if not torch.isfinite(logits).all():
        raise SystemExit("corrected joint logits are not finite")
    report = {
        "stem_frames": seen["frames"],
        "stem_all_zero_frames": seen["zeros"],
        "temporal_frames": int(time_mask.sum()),
        "empty_timesteps_retained_for_audio": int(time_mask.sum() - stem_mask.sum()),
        "logits_finite": True,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "cek_mask.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report), flush=True)


def train(cohort: dict, max_folds: int) -> None:
    device = torch.device("cuda")
    speakers = cohort["speakers"]
    y_place = cohort["y_pure"]
    unique = taska.roster(speakers)
    kept = [s for s in unique if s != THERAPIST]
    if max_folds:
        kept = kept[:max_folds]
    folds = read_folds()
    print(f"resume taskA/joint from {len(folds)} folds", flush=True)
    seed_of = {spk: base.SEED0 + fi for fi, spk in enumerate(unique)}
    acoustic, formants, intra = cohort["acoustic"], cohort["formants"], cohort["intra"]
    lengths = cohort["lengths"]
    n_params = sum(p.numel() for p in AudioRetainedJointEncoder().parameters())
    if n_params != 76719:
        raise SystemExit(f"parameter count {n_params} != 76719")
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
            "joint", acoustic, formants, intra, lengths, speakers, tr_idx, test_idx, apply_idx
        )
        model = AudioRetainedJointEncoder().to(device)
        opt = AdamW(model.parameters(), lr=base.LR, weight_decay=base.WD)
        scaler = torch.amp.GradScaler("cuda", enabled=True)
        weights = base.class_weights(y_place[tr_idx], 3)
        pack = lambda idx: JointPack(
            ac_n, fo_n, cohort["roi"], io_n, lengths, cohort["empty"], y_place, idx
        )
        loaders = {
            "tr": DataLoader(pack(tr_idx), base.BATCH, True, collate_fn=collate_joint, pin_memory=True),
            "va": DataLoader(pack(va_idx), base.BATCH, False, collate_fn=collate_joint, pin_memory=True),
            "te": DataLoader(pack(test_idx), base.BATCH, False, collate_fn=collate_joint, pin_memory=True),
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
            raise SystemExit(f"taskA/joint fold {fi + 1} produced no validation loss")
        model.load_state_dict(best_state)
        _, yt, logits = run_epoch(model, loaders["te"], opt, weights, device, False)
        if not np.array_equal(yt, y_place[test_idx]):
            raise SystemExit(f"taskA/joint fold {fi + 1} prediction order mismatch")
        proba = base.softmax(logits)
        pred = proba.argmax(1)
        metrics = taska.fold_metrics(yt, pred)
        elapsed = time.perf_counter() - started
        print(
            f"taskA/joint fold {fi + 1}/{len(kept)} seed={seed} ep={best_ep} "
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
        write_ledger(folds)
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


def compare(audit: dict) -> dict:
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    if protocol.get("bootstrap_seed") != BOOT_SEED or protocol.get("locked_before_scoring") is not True:
        raise SystemExit("protocol lock is missing or the bootstrap seed drifted")
    audio = audio_rows("taskA")
    mouth_payload = json.loads(MOUTH_LEDGER.read_text(encoding="utf-8"))
    joint_payload = json.loads(ledger_path().read_text(encoding="utf-8"))
    if mouth_payload.get("folds_completed") != 50 or joint_payload.get("folds_completed") != 50:
        raise SystemExit("mouth and corrected joint need 50 folds")
    if joint_payload.get("empty_frame_rule") != "stem_only_audio_retained":
        raise SystemExit("corrected joint ledger rule drifted")
    arms = {
        "audio": arm_from_rows("audio", audio),
        "mouth": arm_from_rows("mouth", mouth_payload["folds"]),
        "joint": arm_from_rows("joint", joint_payload["folds"]),
    }
    order = arms["audio"]["test_speaker"]
    for mode in ("mouth", "joint"):
        if arms[mode]["test_speaker"] != order:
            raise SystemExit(f"{mode} speaker order drifted")
        if THERAPIST in arms[mode]["test_speaker"]:
            raise SystemExit(f"{mode} still tests the therapist folder")
    crop = taska.contrast(arms, "joint", "audio", BOOT_SEED)
    mouth_gap = taska.contrast(arms, "mouth", "audio", BOOT_SEED)
    passed = bool(
        crop["speaker_equal_accuracy"]["ci_entirely_above_zero"]
        and crop["macro_f1"]["mean_delta"] >= base.F1_GAIN_MIN
    )
    old = json.loads(OLD_JOINT.read_text(encoding="utf-8"))
    old_joint = arm_from_rows("joint_dropped_audio", old["folds"])
    summary = {
        "analysis": "clean_50_fold_taskA_stem_mask_audio_retained",
        "cohort": "taskA",
        "empty_frame_rule": "stem_only_audio_retained",
        "empty_frames_excluded_from_visual_stem": True,
        "acoustic_frames_retained_on_empty_crops": True,
        "audio_arm_retrained": False,
        "audio_ledger": str(AUDIO_LEDGER),
        "mouth_ledger": str(MOUTH_LEDGER),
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
        "arms": {name: taska.public(arms[name]) for name in ("audio", "mouth", "joint")},
        "contrasts": {"joint_minus_audio": crop, "mouth_minus_audio": mouth_gap},
        "previous_joint_that_dropped_acoustic_frames": taska.public(old_joint),
    }
    summary["paper"] = taska.paper_numbers(summary)
    (OUT / "taskA_ringkasan.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary["paper"], indent=2), flush=True)
    print("equation_2_passed", passed, flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-folds", type=int, default=0)
    parser.add_argument("--compare-only", action="store_true")
    parser.add_argument("--check-mask", action="store_true")
    args = parser.parse_args()
    if not PROTOCOL.exists():
        raise SystemExit("protocol lock is missing")
    cohort = load_cohort()
    audit = empty_audit(cohort)
    if args.check_mask:
        if torch.__version__ != REQUIRED_TORCH:
            raise SystemExit(f"need {REQUIRED_TORCH}, found {torch.__version__}")
        if not torch.cuda.is_available():
            raise SystemExit("CUDA is required")
        check_mask(cohort)
        return
    if torch.__version__ != REQUIRED_TORCH:
        raise SystemExit(f"need {REQUIRED_TORCH}, found {torch.__version__}")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "audit_empty.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    if args.compare_only:
        compare(audit)
        return
    train(cohort, args.max_folds)
    if not args.max_folds:
        compare(audit)


if __name__ == "__main__":
    main()
