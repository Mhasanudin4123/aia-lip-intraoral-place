"""Retrain the remaining joint arms that dropped acoustic frames on empty crops.

Locked in hasil/mask_utama_audio_tetap/protokol_lanjutan.json before scoring.
Equation (2) is unchanged. Audio and mouth ledgers are reused. Only the joint
arm is retrained, with the stem mask and with every stored acoustic frame kept.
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
from latih_joint_audio_tetap import JointPack, collate_joint, run_epoch
from latih_mask_empty import load_cohort
from latih_mask_utama import arm_from_rows, audio_rows, empty_audit
from latih_onset_pool import OnsetPoolPlace50Encoder

ROOT = base.ROOT
OUT = ROOT / "hasil" / "mask_utama_audio_tetap"
PROTOCOL = OUT / "protokol_lanjutan.json"
THERAPIST = base.THERAPIST_NAME
REQUIRED_TORCH = "2.6.0+cu124"
ONSET_SEED = 20261239
TASKB_SEED = 20261240


class AudioRetainedOnsetEncoder(OnsetPoolPlace50Encoder):
    def encode(self, acoustic, formants, roi, intra, time_mask, stem_mask):
        if time_mask.dtype != torch.bool or stem_mask.dtype != torch.bool:
            raise RuntimeError("masks must be boolean")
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
        fused = self.fuse_norm(self.fuse(torch.cat([a, v], -1)))
        gate = time_mask.to(dtype=fused.dtype).unsqueeze(-1)
        fused = fused * gate
        fused = fused + self.dw(fused.transpose(1, 2)).transpose(1, 2)
        fused = fused * gate
        fused = self.encoder(fused, src_key_padding_mask=~time_mask)
        fused = self.norm(fused)
        pooled, alpha, onset_mass = self.pool(fused, time_mask)
        return pooled, alpha, onset_mass

    def forward(self, acoustic, formants, roi, intra, time_mask, stem_mask):
        pooled, _alpha, _mass = self.encode(acoustic, formants, roi, intra, time_mask, stem_mask)
        return self.head(pooled)


def run_onset_epoch(model, loader, opt, weights, device, train, scaler=None):
    model.train(train)
    total, n = 0.0, 0
    use_amp = device.type == "cuda"
    for a, f, r, io, y, time_mask, stem_mask in loader:
        tensors = [a, f, r, io, y, time_mask, stem_mask]
        a, f, r, io, y, time_mask, stem_mask = [t.to(device, non_blocking=True) for t in tensors]
        with torch.amp.autocast("cuda", enabled=use_amp):
            logits = model(a, f, r, io, time_mask, stem_mask)
            loss = F.cross_entropy(logits, y, weight=weights.to(device))
        if train:
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        total += float(loss.item()) * len(y)
        n += len(y)
    return total / max(n, 1)


@torch.no_grad()
def score_onset(model, loader, device):
    model.eval()
    logits_all, y_all, mass_all = [], [], []
    for a, f, r, io, y, time_mask, stem_mask in loader:
        tensors = [a, f, r, io, y, time_mask, stem_mask]
        a, f, r, io, y, time_mask, stem_mask = [t.to(device, non_blocking=True) for t in tensors]
        with torch.amp.autocast("cuda", enabled=True):
            pooled, _alpha, onset_mass = model.encode(a, f, r, io, time_mask, stem_mask)
            logits = model.head(pooled)
        logits_all.append(logits.detach().float().cpu().numpy())
        y_all.append(y.detach().cpu().numpy())
        mass_all.append(onset_mass.detach().float().cpu().numpy())
    return np.concatenate(y_all), np.concatenate(logits_all), np.concatenate(mass_all)


def read_joint(path: Path, rule: str) -> list:
    if not path.exists():
        return []
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("empty_frame_rule") != rule or payload.get("torch") != REQUIRED_TORCH:
        raise SystemExit(f"{path.name} protocol drifted")
    return list(payload.get("folds", []))


def write_joint(path: Path, cohort: str, rule: str, folds: list, extra: dict) -> None:
    payload = {
        "cohort": cohort,
        "mode": "joint",
        "empty_frame_rule": rule,
        "audio_arm_retrained": False,
        "torch": REQUIRED_TORCH,
        "folds_completed": len(folds),
        "folds": folds,
        **extra,
    }
    path.write_text(json.dumps(payload), encoding="utf-8")


def train_joint(cohort, y_place, path, rule, extra, model_factory, onset: bool, max_folds: int) -> None:
    device = torch.device("cuda")
    speakers = cohort["speakers"]
    unique = taska.roster(speakers)
    kept = [s for s in unique if s != THERAPIST]
    if max_folds:
        kept = kept[:max_folds]
    folds = read_joint(path, rule)
    print(f"resume {path.name} from {len(folds)} folds", flush=True)
    seed_of = {spk: base.SEED0 + fi for fi, spk in enumerate(unique)}
    acoustic, formants, intra = cohort["acoustic"], cohort["formants"], cohort["intra"]
    lengths = cohort["lengths"]
    probe = model_factory()
    n_params = sum(p.numel() for p in probe.parameters())
    del probe
    for fi, test_spk in enumerate(kept):
        if fi < len(folds):
            continue
        started = time.perf_counter()
        seed = seed_of[test_spk]
        base.seed_all(seed)
        test_idx = np.flatnonzero(speakers == test_spk)
        pool = np.flatnonzero((speakers != test_spk) & (speakers != THERAPIST))
        tr_idx, va_idx = base.split_inner(pool, speakers, 0.2, seed)
        taska.assert_clean(speakers, tr_idx, va_idx, test_idx, [s for s in unique if s != THERAPIST])
        apply_idx = np.concatenate([tr_idx, va_idx, test_idx])
        ac_n, fo_n, io_n = base.normalize(
            "joint", acoustic, formants, intra, lengths, speakers, tr_idx, test_idx, apply_idx
        )
        model = model_factory().to(device)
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
            if onset:
                run_onset_epoch(model, loaders["tr"], opt, weights, device, True, scaler)
                va_loss = run_onset_epoch(model, loaders["va"], opt, weights, device, False)
            else:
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
            raise SystemExit(f"{path.name} fold {fi + 1} produced no validation loss")
        model.load_state_dict(best_state)
        if onset:
            yt, logits, onset_mass = score_onset(model, loaders["te"], device)
        else:
            _, yt, logits = run_epoch(model, loaders["te"], opt, weights, device, False)
            onset_mass = None
        if not np.array_equal(yt, y_place[test_idx]):
            raise SystemExit(f"{path.name} fold {fi + 1} prediction order mismatch")
        proba = base.softmax(logits)
        pred = proba.argmax(1)
        metrics = taska.fold_metrics(yt, pred)
        elapsed = time.perf_counter() - started
        mass_txt = "" if onset_mass is None else f" onset_mass={float(onset_mass.mean()):.3f}"
        print(
            f"{path.stem} fold {fi + 1}/{len(kept)} seed={seed} ep={best_ep} "
            f"acc={metrics['place_accuracy']:.4f} f1={metrics['macro_f1']:.4f}{mass_txt} {elapsed:.1f}s",
            flush=True,
        )
        row = {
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
        if onset:
            row["onset_bias"] = float(model.pool.onset_bias.detach().cpu())
            row["onset_mass_mean"] = float(onset_mass.mean())
        folds.append(row)
        write_joint(path, extra["cohort"], rule, folds, extra)
        del model
        torch.cuda.empty_cache()


def summarize(audio_rows_in, mouth_rows, joint_rows, boot_seed, extra_joint=None) -> dict:
    arms = {
        "audio": arm_from_rows("audio", audio_rows_in),
        "mouth": arm_from_rows("mouth", mouth_rows),
        "joint": arm_from_rows("joint", joint_rows),
    }
    order = arms["audio"]["test_speaker"]
    for mode in ("mouth", "joint"):
        if arms[mode]["test_speaker"] != order:
            raise SystemExit(f"{mode} speaker order drifted")
    crop = taska.contrast(arms, "joint", "audio", boot_seed)
    mouth_gap = taska.contrast(arms, "mouth", "audio", boot_seed)
    passed = bool(
        crop["speaker_equal_accuracy"]["ci_entirely_above_zero"]
        and crop["macro_f1"]["mean_delta"] >= base.F1_GAIN_MIN
    )
    summary = {
        "boot_seed": boot_seed,
        "equation_2_passed": passed,
        "arms": {name: taska.public(arms[name]) for name in ("audio", "mouth", "joint")},
        "contrasts": {"joint_minus_audio": crop, "mouth_minus_audio": mouth_gap},
    }
    if extra_joint:
        for key, value in extra_joint.items():
            summary["arms"]["joint"][key] = value
    summary["paper"] = taska.paper_numbers(summary)
    return summary


def compare_onset() -> dict:
    audio = json.loads((ROOT / "hasil" / "onset_pool" / "taskA_audio.json").read_text(encoding="utf-8"))
    mouth = json.loads((ROOT / "hasil" / "onset_pool" / "taskA_mouth.json").read_text(encoding="utf-8"))
    joint = json.loads((OUT / "onset_taskA_joint.json").read_text(encoding="utf-8"))
    if joint.get("folds_completed") != 50:
        raise SystemExit("onset joint needs 50 folds")
    mass = float(np.mean([r["onset_mass_mean"] for r in joint["folds"]]))
    bias = float(np.mean([r["onset_bias"] for r in joint["folds"]]))
    summary = summarize(audio["folds"], mouth["folds"], joint["folds"], ONSET_SEED, {
        "onset_mass_mean": mass,
        "onset_bias_mean": bias,
    })
    summary["analysis"] = "clean_50_fold_taskA_onset_pool_audio_retained"
    (OUT / "onset_taskA_ringkasan.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary["paper"], indent=2), flush=True)
    print("onset_mass", round(mass, 3), "equation_2_passed", summary["equation_2_passed"], flush=True)
    return summary


def compare_taskb() -> dict:
    mouth = json.loads((ROOT / "hasil" / "mask_utama" / "taskB_mouth.json").read_text(encoding="utf-8"))
    joint = json.loads((OUT / "taskB_joint.json").read_text(encoding="utf-8"))
    if joint.get("folds_completed") != 50:
        raise SystemExit("taskB joint needs 50 folds")
    summary = summarize(audio_rows("taskB"), mouth["folds"], joint["folds"], TASKB_SEED)
    summary["analysis"] = "clean_50_fold_taskB_stem_mask_audio_retained"
    (OUT / "taskB_ringkasan.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary["paper"], indent=2), flush=True)
    print("taskB equation_2_passed", summary["equation_2_passed"], flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--job", choices=("onset", "taskB", "both"), default="both")
    parser.add_argument("--compare-only", action="store_true")
    parser.add_argument("--max-folds", type=int, default=0)
    args = parser.parse_args()
    if not PROTOCOL.exists():
        raise SystemExit("continuation protocol lock is missing")
    if torch.__version__ != REQUIRED_TORCH or not torch.cuda.is_available():
        raise SystemExit("need CUDA and PyTorch 2.6.0+cu124")
    cohort = load_cohort()
    empty_audit(cohort)
    from latih_joint_audio_tetap import AudioRetainedJointEncoder

    if args.job in ("onset", "both") and not args.compare_only:
        train_joint(
            cohort,
            cohort["y_pure"],
            OUT / "onset_taskA_joint.json",
            "stem_only_audio_retained",
            {
                "cohort": "taskA",
                "pooling": "onset_anchored_gated_attention",
                "n_params": 80880,
                "architecture": "AudioRetainedOnsetEncoder",
            },
            AudioRetainedOnsetEncoder,
            True,
            args.max_folds,
        )
    if args.job in ("taskB", "both") and not args.compare_only and not args.max_folds:
        train_joint(
            cohort,
            cohort["y_route"],
            OUT / "taskB_joint.json",
            "stem_only_audio_retained",
            {"cohort": "taskB", "n_params": 76719, "architecture": "AudioRetainedJointEncoder", "label_set": "task_b_routing"},
            AudioRetainedJointEncoder,
            False,
            0,
        )
    if args.max_folds:
        return
    if args.job in ("onset", "both"):
        compare_onset()
    if args.job in ("taskB", "both"):
        compare_taskb()


if __name__ == "__main__":
    main()
