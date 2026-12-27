"""Frozen Auto-AVSR frontend + frozen Whisper-Tiny fusion on Task A (50 folds).

Post hoc capacity sensitivity, added after the frontend-only score was seen.
Table 7 stays the locked primary test. Three arms share one architecture,
split, seed, class weights and inner-training-only CMVN: audio, visual,
fusion. The protocol file is written before the first fold is trained.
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
from torch.utils.data import DataLoader, Dataset

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, r"<PROJECT_ROOT>/P1_Inass\Scripts")

import cmvn_dalam as lock
import latih_50fold_taskA as taska
import latih_ablasi_seragam as base
import latih_unifikasi_50fold as uni
from latih_joint_audio_tetap import AudioRetainedJointEncoder, run_epoch
from latih_mask_empty import load_cohort

OUT = lock.OUT.parent / "fusi_autoavsr"
PROTOCOL = OUT / "protokol_terkunci.json"
ARMS = ("audio", "visual", "fusion")
BOOT_SEED = 20261290
AUDIO_T7 = lock.OUT / "taskA_50" / "encoder_audio.json"
JOINT_T7 = lock.OUT / "mask_utama_audio_tetap" / "taskA_joint.json"
FRONTEND_T10 = lock.OUT / "unifikasi_50" / "frontend.json"


class Fusion(AudioRetainedJointEncoder):
    """Matched trunk; the 64x64 stem is replaced by a 512->64 projection."""

    def __init__(self):
        super().__init__()
        del self.visual
        self.visual_proj = nn.Sequential(
            nn.Linear(512, 64, bias=False), nn.LayerNorm(64), nn.Dropout(0.1)
        )
        self.arm = "fusion"

    def forward(self, acoustic, formants, feats, time_mask, stem_mask):
        a = self.audio_norm(
            self.audio_fuse(torch.cat([self.whisper_proj(acoustic), self.formant_proj(formants)], -1))
        )
        if self.arm == "visual":
            a = torch.zeros_like(a)
            time_mask = stem_mask
        if self.arm == "audio":
            v = torch.zeros_like(a)
        else:
            v = self.visual_proj(feats) * stem_mask.unsqueeze(-1).to(a.dtype)
        h = self.fuse_norm(self.fuse(torch.cat([a, v], -1)))
        gate = time_mask.to(dtype=h.dtype).unsqueeze(-1)
        h = h * gate
        h = h + self.dw(h.transpose(1, 2)).transpose(1, 2)
        h = h * gate
        h = self.encoder(h, src_key_padding_mask=~time_mask)
        h = self.norm(h)
        return self.head((h * gate).sum(1) / gate.sum(1).clamp_min(1.0))


class Pack(Dataset):
    def __init__(self, ac, fo, feats, lengths, empty, y, idx):
        self.ac, self.fo, self.feats = ac, fo, feats
        self.lengths, self.empty, self.y = lengths, empty, y
        self.idx = np.asarray(idx, np.int64)

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        k = int(self.idx[i])
        t = int(self.lengths[k])
        return (
            torch.from_numpy(self.ac[k, :t].astype(np.float32)),
            torch.from_numpy(self.fo[k, :t].astype(np.float32)),
            torch.from_numpy(self.feats[k, :t].astype(np.float32)),
            int(self.y[k]),
            torch.from_numpy(~self.empty[k, :t]),
        )


def collate(batch):
    b, t_max = len(batch), max(len(item[4]) for item in batch)
    a, f = torch.zeros(b, t_max, 384), torch.zeros(b, t_max, 7)
    v = torch.zeros(b, t_max, 512)
    time_mask = torch.zeros(b, t_max, dtype=torch.bool)
    stem_mask = torch.zeros(b, t_max, dtype=torch.bool)
    for i, (ac, fo, feats, _, keep) in enumerate(batch):
        t = len(keep)
        a[i, :t], f[i, :t], v[i, :t] = ac, fo, feats
        time_mask[i, :t] = True
        stem_mask[i, :t] = keep
    y = torch.tensor([item[3] for item in batch])
    # run_epoch expects (a, f, roi, intra, y, time_mask, stem_mask)
    return a, f, v, torch.zeros(1), y, time_mask, stem_mask


class Adapter(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, a, f, v, _unused, time_mask, stem_mask):
        return self.net(a, f, v, time_mask, stem_mask)


def write_protocol():
    if PROTOCOL.is_file():
        return
    OUT.mkdir(parents=True, exist_ok=True)
    PROTOCOL.write_text(json.dumps({
        "locked_before_scoring": True,
        "locked_on": datetime.now().isoformat(timespec="seconds"),
        "status": "post hoc capacity sensitivity, added after the frontend-only score was seen",
        "primary_contrast": "fusion minus audio, same architecture",
        "gain_rule": "Equation (2): accuracy 95% fold-cluster CI above zero AND mean macro-F1 gain >= 0.05",
        "secondary_contrast": "fusion minus visual, same architecture",
        "arms": list(ARMS),
        "cmvn": "inner_training_only",
        "empty_frames": "visual code zero; acoustic state kept; visual arm drops the frame",
        "bootstrap_seed": BOOT_SEED,
    }, indent=2), encoding="utf-8")


def train(max_folds):
    device = torch.device("cuda")
    write_protocol()
    cohort = load_cohort()
    feats = np.load(uni.FEAT_NPZ)["feats"]
    speakers, lengths, y = cohort["speakers"], cohort["lengths"], cohort["y_pure"]
    unique, kept, seed_of = uni.kept_speakers(speakers)
    if max_folds:
        kept = kept[:max_folds]
    ledgers = {}
    for arm in ARMS:
        path = OUT / f"{arm}.json"
        ledgers[arm] = json.loads(path.read_text(encoding="utf-8"))["folds"] if path.is_file() else []
    cmvn = lock.wrap_cmvn_seq(uni.frontend_cmvn)

    for fi, test_spk in enumerate(kept):
        todo = [arm for arm in ARMS if fi >= len(ledgers[arm])]
        if not todo:
            continue
        seed = seed_of[test_spk]
        tr, va, te = uni.fold_split(speakers, test_spk, seed, unique, max_folds)
        apply_idx = np.concatenate([tr, va, te])
        ac, fo, _ = lock.normalize_inner(
            "audio", cohort["acoustic"], cohort["formants"], cohort["intra"],
            lengths, speakers, tr, te, apply_idx,
        )
        vis = cmvn(feats.astype(np.float32), lengths, speakers, tr, apply_idx)
        loader = lambda idx, shuffle: DataLoader(
            Pack(ac, fo, vis, lengths, cohort["empty"], y, idx),
            base.BATCH, shuffle, collate_fn=collate,
        )
        for arm in todo:
            started = time.perf_counter()
            base.seed_all(seed)
            net = Fusion()
            net.arm = arm
            model = Adapter(net).to(device)
            opt = AdamW(model.parameters(), lr=base.LR, weight_decay=base.WD)
            scaler = torch.amp.GradScaler("cuda")
            weights = base.class_weights(y[tr], 3)
            loaders = {"tr": loader(tr, True), "va": loader(va, False), "te": loader(te, False)}
            best, state, stale, best_ep = np.inf, None, 0, 0
            for ep in range(1, base.EPOCHS + 1):
                run_epoch(model, loaders["tr"], opt, weights, device, True, scaler)
                loss = run_epoch(model, loaders["va"], opt, weights, device, False)[0]
                if loss < best - 1e-6:
                    best, best_ep, stale = loss, ep, 0
                    state = {k: p.detach().cpu().clone() for k, p in model.state_dict().items()}
                else:
                    stale += 1
                    if stale >= base.PATIENCE:
                        break
            if state is None:
                raise SystemExit(f"{arm} fold {fi + 1}: no validation loss")
            model.load_state_dict(state)
            _, yt, logits = run_epoch(model, loaders["te"], opt, weights, device, False)
            if not np.array_equal(yt, y[te]):
                raise SystemExit("prediction order mismatch")
            proba = base.softmax(logits)
            m = taska.fold_metrics(yt, proba.argmax(1))
            ledgers[arm].append({
                "fold": fi + 1, "seed": int(seed), "test_speaker": test_spk,
                "selected_epoch": best_ep, "y_true": yt.astype(int).tolist(),
                "proba": np.round(proba, 6).tolist(),
            })
            (OUT / f"{arm}.json").write_text(json.dumps({
                "arm": arm, "torch": torch.__version__,
                "n_params": sum(p.numel() for p in net.parameters()),
                "folds_completed": len(ledgers[arm]), "folds": ledgers[arm],
            }), encoding="utf-8")
            print(f"fold {fi + 1}/{len(kept)} {arm} ep={best_ep} acc={m['place_accuracy']:.4f} "
                  f"f1={m['macro_f1']:.4f} {time.perf_counter() - started:.1f}s", flush=True)


def block(name, path_or_folds):
    folds = path_or_folds
    if isinstance(path_or_folds, Path):
        folds = json.loads(path_or_folds.read_text(encoding="utf-8"))["folds"]
    if len(folds) != 50:
        raise SystemExit(f"{name} has {len(folds)} folds, need 50")
    rows, true, pred = [], [], []
    for f in folds:
        yt = np.asarray(f["y_true"])
        if yt.max() > 2:
            raise SystemExit(f"{name}: labels are not place labels")
        yp = np.asarray(f["proba"]).argmax(1)
        rows.append({**f, **taska.fold_metrics(yt, yp)})
        true.append(yt)
        pred.append(yp)
    return taska.arm_block(name, rows, np.concatenate(true), np.concatenate(pred))


def late_fusion():
    a = json.loads(AUDIO_T7.read_text(encoding="utf-8"))["folds"]
    v = json.loads(FRONTEND_T10.read_text(encoding="utf-8"))["folds"]
    out = []
    for fa, fv in zip(a, v):
        if fa["test_speaker"] != fv["test_speaker"]:
            raise SystemExit("speaker order mismatch in late fusion")
        yt = fv["y_true"]
        if fa["y_true"] != yt:
            raise SystemExit("clip order or labels differ between the two ledgers")
        proba = (np.asarray(fa["proba"]) + np.asarray(fv["proba"])) / 2
        out.append({"test_speaker": fv["test_speaker"], "y_true": yt, "proba": proba.tolist()})
    return out


def score():
    arms = {
        "audio_t7": block("audio_t7", AUDIO_T7),
        "joint_t7": block("joint_t7", JOINT_T7),
        "frontend_t10": block("frontend_t10", FRONTEND_T10),
        "late_fusion": block("late_fusion", late_fusion()),
    }
    pairs = [("frontend_t10", "audio_t7"), ("frontend_t10", "joint_t7"),
             ("late_fusion", "audio_t7"), ("late_fusion", "frontend_t10")]
    if all((OUT / f"{a}.json").is_file() for a in ARMS):
        for a in ARMS:
            arms[a] = block(a, OUT / f"{a}.json")
        pairs += [("fusion", "audio"), ("fusion", "visual"), ("visual", "audio"),
                  ("fusion", "audio_t7"), ("fusion", "joint_t7"), ("fusion", "frontend_t10")]
    order = arms["audio_t7"]["test_speaker"]
    for name, arm in arms.items():
        if arm["test_speaker"] != order:
            raise SystemExit(f"{name} speaker order drifted")
    summary = {"arms": {k: taska.public(v) for k, v in arms.items()}, "contrasts": {}}
    for left, right in pairs:
        c = taska.contrast(arms, left, right, BOOT_SEED)
        c["equation_2_passed"] = bool(
            c["speaker_equal_accuracy"]["ci_entirely_above_zero"]
            and c["macro_f1"]["mean_delta"] >= base.F1_GAIN_MIN
        )
        summary["contrasts"][f"{left}-{right}"] = c
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "ringkasan.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    for name, a in summary["arms"].items():
        print(f"{name:13s} acc={a['speaker_equal_accuracy']*100:.2f} f1={a['speaker_equal_macro_f1']:.3f} "
              f"bacc={a['speaker_equal_balanced_accuracy']:.3f} pooledF1={a['pooled_macro_f1']:.3f} "
              f"alv2lab={a['alveolar_to_labial']}/{a['alveolar_n']} "
              f"rec_lab={a['labial_recall_n']}/{a['labial_n']} rec_alv={a['alveolar_recall_n']}/{a['alveolar_n']} "
              f"rec_f={a['labiodental_recall_n']}/{a['labiodental_n']} sd={a['speaker_equal_accuracy_sd']*100:.2f}")
    for name, c in summary["contrasts"].items():
        s, f, bal = c["speaker_equal_accuracy"], c["macro_f1"], c["balanced_accuracy"]
        lo, hi = s["cluster_ci_95"]
        flo, fhi = f["cluster_ci_95"]
        print(f"{name:26s} dacc={s['mean_delta']*100:+.2f} [{lo*100:+.2f},{hi*100:+.2f}] "
              f"p={s['wilcoxon_p']:.3f} d={s['cohens_d']:.2f} dF1={f['mean_delta']:+.3f} "
              f"[{flo:+.3f},{fhi:+.3f}] pF1={f['wilcoxon_p']:.3f} dBA={bal['mean_delta']:+.3f} "
              f"eq2={c['equation_2_passed']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-folds", type=int, default=0)
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    if not args.score_only:
        train(args.max_folds)
    if not args.max_folds:
        score()
