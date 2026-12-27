"""Color and 4x4 grid stems under the current protocol.

45 child-grouped folds, inner-training-only CMVN, BatchNorm2d stem, empty
frames withheld from the stem. The earlier runs in grid_spasial/ and
warna_spasial/ refit CMVN on the held-out speaker and are superseded.

The 1x1 grayscale comparator is the child-grouped Table 7 (per_anak/).
Writes only to hasil/warna_grid45/.

  python latih_warna_grid45.py            # train (resumable), then score
  python latih_warna_grid45.py --score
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
import latih_warna_spasial as warna
import latih_50fold_taskA as taska
import latih_ablasi_seragam as base

OUT = HERE / "warna_grid45"
BOOT_SEED = 20261320
# name: (crop space, channels, pool, per-utterance normalisation)
SETTINGS = {
    "gray_4x4": ("gray", 1, 4, False),
    "lab_4x4": ("lab", 3, 4, False),
    "rgbn_4x4": ("rgb", 3, 4, True),
    "lab_1x1": ("lab", 3, 1, False),
}
MODES = ("joint", "mouth")
REFERENCES = {
    "t7_audio": HERE / "per_anak" / "t7" / "encoder_audio.json",
    "t7_joint": HERE / "per_anak" / "joint" / "taskA_joint.json",
    "t7_mouth": HERE / "per_anak" / "mouth" / "taskA_mouth.json",
    "stemfree_audio": HERE / "protokol_utama45" / "audio.json",
}


class Pack(warna.ColorPack):
    """ColorPack that can standardise each channel over one utterance's non-empty frames."""

    def __init__(self, *args, standardise: bool):
        super().__init__(*args)
        self.standardise = standardise

    def __getitem__(self, i):
        item = list(super().__getitem__(i))
        if self.standardise:
            roi, keep = item[2], item[6]
            valid = roi[keep]
            mean = valid.mean(dim=(0, 1, 2), keepdim=True)
            std = valid.std(dim=(0, 1, 2), keepdim=True).clamp_min(1e-6)
            item[2] = (roi - mean) / std
        return tuple(item)


def write_protocol() -> None:
    path = OUT / "protokol_terkunci.json"
    if path.is_file():
        return
    path.write_text(json.dumps({
        "locked_before_scoring": True,
        "locked_on": datetime.now().isoformat(timespec="seconds"),
        "status": "post hoc; chosen after the two-pass-CMVN color and grid scores had been seen",
        "split": "45 child-grouped folds, therapist excluded, seeds 42 + merged roster index",
        "cmvn": "inner_training_only",
        "stem": "BatchNorm2d; empty frames withheld from the stem",
        "settings": {k: list(v) for k, v in SETTINGS.items()},
        "modes": list(MODES),
        "comparators": {k: str(v.relative_to(HERE)) for k, v in REFERENCES.items()},
        "primary_contrast": "joint minus t7_audio, Equation (2)",
        "also_reported": ["joint minus stemfree_audio", "joint minus t7_joint", "mouth minus t7_mouth"],
        "gain_rule": "accuracy 95% fold-cluster CI above zero AND mean macro-F1 gain >= 0.05",
        "report_all_settings": True,
        "bootstrap_seed": BOOT_SEED,
    }, indent=2), encoding="utf-8")


def train() -> None:
    device = torch.device("cuda")
    cohort = anak.cohort_by_child()
    speakers, lengths, y = cohort["speakers"], cohort["lengths"], cohort["y_pure"]
    unique = anak.roster(speakers)
    kept = [s for s in unique if s != base.THERAPIST_NAME]
    seed_of = {s: base.SEED0 + i for i, s in enumerate(unique)}
    crops = {"gray": cohort["roi"]}
    for mode in MODES:
        for name, (space, channels, pool_size, standardise) in SETTINGS.items():
            if space not in crops:
                crops[space] = warna.load_crops(space, lengths)
            path = OUT / f"{name}_{mode}.json"
            folds = json.loads(path.read_text(encoding="utf-8"))["folds"] if path.is_file() else []
            for fi, test_spk in enumerate(kept):
                if fi < len(folds):
                    continue
                started = time.perf_counter()
                seed = seed_of[test_spk]
                base.seed_all(seed)
                te = np.flatnonzero(speakers == test_spk)
                rest = np.flatnonzero((speakers != test_spk) & (speakers != base.THERAPIST_NAME))
                tr, va = base.split_inner(rest, speakers, 0.2, seed)
                anak.assert_clean(speakers, tr, va, te, kept)
                ac, fo, io = base.normalize(
                    mode, cohort["acoustic"], cohort["formants"], cohort["intra"], lengths,
                    speakers, tr, te, np.concatenate([tr, va, te]),
                )
                model = warna.ColorPlaceEncoder(channels, pool_size).to(device)
                opt = AdamW(model.parameters(), lr=base.LR, weight_decay=base.WD)
                scaler = torch.amp.GradScaler("cuda")
                weights = base.class_weights(y[tr], 3)

                def loader(idx, shuffle):
                    pack = Pack(ac, fo, crops[space], io, lengths, cohort["empty"], y, idx, mode,
                                standardise=standardise)
                    return DataLoader(pack, base.BATCH, shuffle, collate_fn=warna.collate_color,
                                      pin_memory=True)

                tr_l, va_l, te_l = loader(tr, True), loader(va, False), loader(te, False)
                best, state, stale, best_ep = np.inf, None, 0, 0
                for ep in range(1, base.EPOCHS + 1):
                    warna.run_epoch(model, tr_l, opt, weights, device, True, scaler)
                    loss = warna.run_epoch(model, va_l, opt, weights, device, False)[0]
                    if loss < best - 1e-6:
                        best, best_ep, stale = loss, ep, 0
                        state = {k: p.detach().cpu().clone() for k, p in model.state_dict().items()}
                    else:
                        stale += 1
                        if stale >= base.PATIENCE:
                            break
                if state is None:
                    raise SystemExit(f"{name}/{mode} fold {fi + 1}: no validation loss")
                model.load_state_dict(state)
                _, yt, logits = warna.run_epoch(model, te_l, opt, weights, device, False)
                if not np.array_equal(yt, y[te]):
                    raise SystemExit("prediction order mismatch")
                proba = base.softmax(logits)
                acc = float(np.mean(proba.argmax(1) == yt))
                print(f"{name}/{mode} fold {fi + 1}/{len(kept)} ep={best_ep} acc={acc:.4f} "
                      f"{time.perf_counter() - started:.1f}s", flush=True)
                folds.append({
                    "fold": fi + 1, "seed": int(seed), "test_speaker": test_spk,
                    "selected_epoch": best_ep, "y_true": yt.astype(int).tolist(),
                    "proba": np.round(proba, 6).tolist(),
                })
                path.write_text(json.dumps({
                    "setting": name, "mode": mode, "torch": torch.__version__,
                    "n_params": warna.n_params(channels, pool_size),
                    "folds_completed": len(folds), "folds": folds,
                }), encoding="utf-8")
            score()


def score() -> None:
    paths = dict(REFERENCES)
    paths.update({f"{n}_{m}": OUT / f"{n}_{m}.json" for n in SETTINGS for m in MODES})
    arms = {}
    for key, path in paths.items():
        if not path.is_file():
            continue
        folds = json.loads(path.read_text(encoding="utf-8"))["folds"]
        if len(folds) == anak.N_CHILD:
            arms[key] = anak.block(key, folds)
    order = arms["t7_audio"]["test_speaker"]
    if any(a["test_speaker"] != order for a in arms.values()):
        raise SystemExit("child order drifted")
    summary = {"n_folds": anak.N_CHILD, "arms": {k: taska.public(v) for k, v in arms.items()}, "contrasts": {}}
    pairs = [(f"{n}_joint", ref) for n in SETTINGS for ref in ("t7_audio", "stemfree_audio", "t7_joint")]
    pairs += [(f"{n}_mouth", "t7_mouth") for n in SETTINGS]
    for left, right in pairs:
        if left not in arms or right not in arms:
            continue
        c = taska.contrast(arms, left, right, BOOT_SEED)
        c["equation_2_passed"] = bool(
            c["speaker_equal_accuracy"]["ci_entirely_above_zero"]
            and c["macro_f1"]["mean_delta"] >= base.F1_GAIN_MIN
        )
        summary["contrasts"][f"{left}-{right}"] = c
        s, f = c["speaker_equal_accuracy"], c["macro_f1"]
        lo, hi = s["cluster_ci_95"]
        print(f"BEDA {left}-{right} dacc={s['mean_delta'] * 100:+.2f} [{lo * 100:+.2f},{hi * 100:+.2f}] "
              f"dF1={f['mean_delta']:+.3f} eq2={c['equation_2_passed']}", flush=True)
    (OUT / "ringkasan.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--score", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.score:
        score()
        return
    if torch.__version__ != anak.inner.REQUIRED_TORCH or not torch.cuda.is_available():
        raise SystemExit("need the locked PyTorch build with CUDA")
    anak.inner.patch_cmvn()
    write_protocol()
    train()


if __name__ == "__main__":
    main()
