"""Audio-only baseline that never executes the visual stem (Task A, 50 folds).

clean: forward of the Table 7 joint arm (AudioRetainedJointEncoder) with every
       frame masked out of the stem, so h_v is exactly zero and padding is
       zeroed as in the joint arm. Seed offsets 0, 1000, 2000 keep the split.
oldpad: Place50Encoder (the Table 7 audio forward) with h_v forced to zero.
       Separates stem removal from the padding difference.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.utils.data import DataLoader

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, r"<PROJECT_ROOT>/P1_Inass\Scripts")

import cmvn_dalam as lock
import latih_50fold_taskA as taska
import latih_ablasi_seragam as base
import latih_unifikasi_50fold as uni
from latih_joint_audio_tetap import AudioRetainedJointEncoder, JointPack, collate_joint, run_epoch
from latih_mask_empty import load_cohort
from loso51_two_stage_place50_arm import Place50Encoder

C = lock.OUT
OUT = C.parent / "audio_bersih"
PROTOCOL = OUT / "protokol_terkunci.json"
BOOT_SEED = 20261291
RUNS = {"clean_s0": 0, "oldpad_s0": 0, "clean_s1": 1000, "clean_s2": 2000}
REFERENCE_ARMS = {
    "audio_t7_bn": C / "taskA_50" / "encoder_audio.json",
    "audio_gn": C / "groupnorm_taskA" / "audio.json",
    "joint_t7_bn": C / "mask_utama_audio_tetap" / "taskA_joint.json",
    "joint_gn": C / "groupnorm_taskA" / "joint_masked.json",
    "joint_croponly": C / "ablasi_crop_tanpa_vektor" / "taskA_joint.json",
    "gated": C / "unifikasi_50" / "gated.json",
    "film": C / "unifikasi_50" / "film.json",
    "fusion_avsr": C.parent / "fusi_autoavsr" / "fusion.json",
}


class NoStem(nn.Module):
    def forward(self, roi, intra):
        return roi.new_zeros(roi.shape[0], roi.shape[1], 64)


class OldPad(nn.Module):
    """Place50Encoder audio forward, adapted to the joint loader signature."""

    def __init__(self):
        super().__init__()
        self.net = Place50Encoder()
        self.net.visual = NoStem()

    def forward(self, a, f, r, io, time_mask, stem_mask):
        return self.net(a, f, r, io, time_mask)


def checks():
    """Padding dependence of the two forwards, at initialisation."""
    torch.manual_seed(0)
    a, f = torch.randn(1, 20, 384), torch.randn(1, 20, 7)
    r, io = torch.zeros(1, 20, 64, 64), torch.zeros(1, 20, 4)
    out = {}
    for name, model in (("joint_forward", AudioRetainedJointEncoder()), ("audio_t7_forward", OldPad())):
        model.eval()
        logits = []
        for length in (20, 60):
            pad = lambda x: torch.cat([x, x.new_zeros(1, length - 20, *x.shape[2:])], 1)
            tm = torch.zeros(1, length, dtype=torch.bool)
            tm[:, :20] = True
            with torch.no_grad():
                logits.append(model(pad(a), pad(f), pad(r), pad(io), tm, torch.zeros_like(tm)))
        out[name] = float((logits[0] - logits[1]).abs().max())
    return out


def train(max_folds):
    device = torch.device("cuda")
    if not PROTOCOL.is_file():
        OUT.mkdir(parents=True, exist_ok=True)
        PROTOCOL.write_text(json.dumps({
            "locked_before_scoring": True,
            "locked_on": datetime.now().isoformat(timespec="seconds"),
            "status": "correction of the audio-only control, chosen after Table 7 was seen",
            "primary_contrast": "Table 7 BatchNorm joint minus clean_s0",
            "gain_rule": "Equation (2): accuracy 95% fold-cluster CI above zero AND mean macro-F1 gain >= 0.05",
            "report_all_runs": True,
            "runs": RUNS,
            "bootstrap_seed": BOOT_SEED,
            "padding_check_max_logit_change": checks(),
        }, indent=2), encoding="utf-8")
    cohort = load_cohort()
    speakers, lengths, y = cohort["speakers"], cohort["lengths"], cohort["y_pure"]
    unique, kept, seed_of = uni.kept_speakers(speakers)
    if max_folds:
        kept = kept[:max_folds]
    skip_all = np.ones_like(cohort["empty"])
    for run, offset in RUNS.items():
        path = OUT / f"{run}.json"
        folds = json.loads(path.read_text(encoding="utf-8"))["folds"] if path.is_file() else []
        for fi, test_spk in enumerate(kept):
            if fi < len(folds):
                continue
            started = time.perf_counter()
            seed = seed_of[test_spk]
            tr, va, te = uni.fold_split(speakers, test_spk, seed, unique, max_folds)
            apply_idx = np.concatenate([tr, va, te])
            ac, fo, _ = lock.normalize_inner(
                "audio", cohort["acoustic"], cohort["formants"], cohort["intra"],
                lengths, speakers, tr, te, apply_idx,
            )
            base.seed_all(seed + offset)
            model = (OldPad() if run.startswith("oldpad") else AudioRetainedJointEncoder()).to(device)
            opt = AdamW(model.parameters(), lr=base.LR, weight_decay=base.WD)
            scaler = torch.amp.GradScaler("cuda")
            weights = base.class_weights(y[tr], 3)
            loader = lambda idx, shuffle: DataLoader(
                JointPack(ac, fo, cohort["roi"], cohort["intra"], lengths, skip_all, y, idx),
                base.BATCH, shuffle, collate_fn=collate_joint, pin_memory=True,
            )
            tr_l, va_l, te_l = loader(tr, True), loader(va, False), loader(te, False)
            best, state, stale, best_ep = np.inf, None, 0, 0
            for ep in range(1, base.EPOCHS + 1):
                run_epoch(model, tr_l, opt, weights, device, True, scaler)
                loss = run_epoch(model, va_l, opt, weights, device, False)[0]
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
            _, yt, logits = run_epoch(model, te_l, opt, weights, device, False)
            if not np.array_equal(yt, y[te]):
                raise SystemExit("prediction order mismatch")
            proba = base.softmax(logits)
            acc = float(np.mean(proba.argmax(1) == yt))
            folds.append({
                "fold": fi + 1, "seed": int(seed + offset), "test_speaker": test_spk,
                "selected_epoch": best_ep, "y_true": yt.astype(int).tolist(),
                "proba": np.round(proba, 6).tolist(),
            })
            path.write_text(json.dumps({
                "run": run, "torch": torch.__version__, "folds_completed": len(folds), "folds": folds,
            }), encoding="utf-8")
            print(f"{run} fold {fi + 1}/{len(kept)} ep={best_ep} acc={acc:.4f} "
                  f"{time.perf_counter() - started:.1f}s", flush=True)


def block(name, path):
    folds = json.loads(path.read_text(encoding="utf-8"))["folds"]
    if len(folds) != 50:
        raise SystemExit(f"{name}: {len(folds)} folds")
    rows, true, pred = [], [], []
    for f in folds:
        yt = np.asarray(f["y_true"])
        if yt.max() > 2:
            raise SystemExit(f"{name}: not place labels")
        yp = np.asarray(f["proba"]).argmax(1)
        rows.append({**f, **taska.fold_metrics(yt, yp)})
        true.append(yt)
        pred.append(yp)
    arm = taska.arm_block(name, rows, np.concatenate(true), np.concatenate(pred))
    arm["labels"] = np.concatenate(true).tolist()
    return arm


def score():
    paths = {**REFERENCE_ARMS, **{run: OUT / f"{run}.json" for run in RUNS}}
    arms = {name: block(name, path) for name, path in paths.items()}
    ref = arms["audio_t7_bn"]
    for name, arm in arms.items():
        if arm["test_speaker"] != ref["test_speaker"] or arm["labels"] != ref["labels"]:
            raise SystemExit(f"{name} is not aligned with Table 7")
    pairs = [("audio_gn", "audio_t7_bn"), ("oldpad_s0", "audio_t7_bn"),
             ("clean_s0", "oldpad_s0"), ("clean_s0", "audio_t7_bn")]
    for clean in ("clean_s0", "clean_s1", "clean_s2"):
        pairs += [(j, clean) for j in ("joint_t7_bn", "joint_gn", "joint_croponly", "gated", "film", "fusion_avsr")]
    summary = {"arms": {}, "contrasts": {}, "padding_check": checks()}
    for name, arm in arms.items():
        summary["arms"][name] = {k: v for k, v in taska.public(arm).items() if k != "labels"}
    for left, right in pairs:
        c = taska.contrast(arms, left, right, BOOT_SEED)
        c["equation_2_passed"] = bool(
            c["speaker_equal_accuracy"]["ci_entirely_above_zero"]
            and c["macro_f1"]["mean_delta"] >= base.F1_GAIN_MIN
        )
        summary["contrasts"][f"{left}-{right}"] = c
    (OUT / "ringkasan.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("padding_check", summary["padding_check"])
    for name, a in summary["arms"].items():
        print(f"{name:15s} acc={a['speaker_equal_accuracy']*100:.2f} sd={a['speaker_equal_accuracy_sd']*100:.2f} "
              f"pooled={a['pooled_accuracy']*100:.2f} f1={a['speaker_equal_macro_f1']:.3f} "
              f"pF1={a['pooled_macro_f1']:.3f} bacc={a['speaker_equal_balanced_accuracy']:.3f} "
              f"alv2lab={a['alveolar_to_labial']}/{a['alveolar_n']}")
    for name, c in summary["contrasts"].items():
        s, f = c["speaker_equal_accuracy"], c["macro_f1"]
        lo, hi = s["cluster_ci_95"]
        flo, fhi = f["cluster_ci_95"]
        print(f"{name:28s} dacc={s['mean_delta']*100:+.2f} [{lo*100:+.2f},{hi*100:+.2f}] p={s['wilcoxon_p']:.3f} "
              f"d={s['cohens_d']:.2f} dF1={f['mean_delta']:+.3f} [{flo:+.3f},{fhi:+.3f}] "
              f"pF1={f['wilcoxon_p']:.3f} eq2={c['equation_2_passed']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-folds", type=int, default=0)
    args = parser.parse_args()
    train(args.max_folds)
    if not args.max_folds:
        score()
