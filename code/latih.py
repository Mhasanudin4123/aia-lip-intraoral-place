"""Unified 45-fold protocol and its three seeds on the re-extracted crops.

Training code is latih_protokol_utama45.py and latih_multiseed45.py, unchanged.
Only the crop archive (one detector per clip) and the output folder differ.
Arms that never read a crop (audio seeds) are retrained too, so that every
ledger in hasil/reset_pelacak/utama45/ comes from the same run.

  python latih.py --smoke     # 1 epoch, 1 fold, nothing saved
  python latih.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, r"<PROJECT_ROOT>/P1_Inass\Scripts")

import numpy as np
import torch

import latih_multiseed45 as multi
import latih_protokol_utama45 as p
import loso51_autoavsr_frontend_place as avsr

ARCHIVE = HERE / "arsip_bersih.npz"
OUT = HERE / "utama45"
FEATS = HERE / "autoavsr_feats_bersih.npz"
_original = p.anak._load_cohort


def clean_cohort(*_args) -> dict:
    cohort = _original()
    z = np.load(ARCHIVE)
    if not np.array_equal(z["lengths"], cohort["lengths"]):
        raise SystemExit("clip order differs from the training archive")
    t = cohort["roi"].shape[1]
    intra = cohort["intra"].copy()
    intra[:, :t] = z["intra_oral"][:, :t]
    intra[:, :t, 0] = z["ratio40"][:, :t]
    roi = z["roi40"][:, :t]
    inside = np.arange(cohort["empty"].shape[1])[None] < cohort["lengths"][:, None]
    empty = np.zeros_like(cohort["empty"])
    empty[:, :t] = roi.reshape(len(roi), t, -1).max(2) == 0
    cohort["roi"], cohort["intra"], cohort["empty"] = roi, intra, empty & inside
    return cohort


def encode_features() -> None:
    if FEATS.is_file():
        return
    device = torch.device("cuda")
    model, digest = avsr.load_frontend(device)
    if str(np.load(avsr.FEAT_NPZ)["sha256"]) != digest:
        raise SystemExit("frontend weights differ from the stored run")
    z = np.load(ARCHIVE)
    avsr.FEAT_NPZ = FEATS
    avsr.extract_features(model, z["roi40"], z["lengths"].astype(np.int32), device, digest)
    del model
    torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if torch.__version__ != p.anak.inner.REQUIRED_TORCH or not torch.cuda.is_available():
        raise SystemExit("need the locked PyTorch build with CUDA")
    OUT.mkdir(parents=True, exist_ok=True)
    encode_features()

    p.geo.cohort_for = clean_cohort
    p.anak._load_cohort = clean_cohort
    p.OUT = OUT
    p.FEATS_40 = FEATS
    multi.OUT = OUT
    multi.PROTOCOL = OUT / "protokol_multiseed.json"
    runs = dict(p.RUNS)

    p.anak.inner.patch_cmvn()
    if args.smoke:
        p.train_encoder_arms(True)
        return
    p.write_protocol()
    multi.write_protocol()
    p.train_encoder_arms(False)
    p.train_autoavsr_arms()
    p.score()

    p.anak.inner.patch_cmvn = lambda: None
    multi.train()
    p.RUNS = runs
    multi.score()


if __name__ == "__main__":
    main()

