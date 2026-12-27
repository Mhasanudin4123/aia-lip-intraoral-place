"""Child-grouped retraining with the identity manifest (42 groups) and 5 seeds.

Reuses the unified protocol (latih_protokol_utama45.py on the repaired crops).
Only the child grouping, the number of seeds, and the output folder change.
Ledgers go to hasil/utama_anak42/ (or anak37/); nothing earlier is overwritten.
Folder names are read from the private manifest at run time and are not written
to the protocol file. Ledgers contain folder names: do not publish them as is.

  .\\VE_KingSaud\\Scripts\\python.exe revisi_JKSU\\penghambat_20261225\\latih_anak42.py --dry-run
  ... --smoke          1 fold, 1 epoch per arm, nothing saved
  ...                  full run (resumable)
  ... --conservative   37-group leakage sensitivity
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
INASS = Path(r"<PROJECT_ROOT>/P1_Inass")
OFFSETS = (0, 1000, 2000, 3000, 4000)


def merge_map(column: str) -> tuple[dict, int]:
    z = np.load(INASS / "p0_output" / "features_mouth_roi_intraoral_50hz_loso51.npz", allow_pickle=True)
    rows = {r["sha256"]: r for r in
            csv.DictReader(open(INASS / "manifest" / "manifest_internal.csv", encoding="utf-8-sig"))}
    votes = collections.defaultdict(collections.Counter)
    for sha, folder in zip(z["sha256"].astype(str), z["speakers"].astype(str)):
        if "terapis" not in folder.lower():
            votes[folder][rows[sha][column]] += 1
    members = collections.defaultdict(list)
    for folder in sorted(votes):
        members[votes[folder].most_common(1)[0][0]].append(folder)
    mapping = {f: fs[0] for fs in members.values() for f in fs[1:]}
    return mapping, len(members)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--conservative", action="store_true")
    args = ap.parse_args()
    column = "participant_group_conservative" if args.conservative else "participant_group"
    mapping, n = merge_map(column)
    print(f"{column}: {n} child groups, {len(mapping)} folder names merged into another")
    if args.dry_run:
        return

    hasil = ROOT / "hasil"
    sys.path[:0] = [str(hasil / "reset_pelacak"), str(hasil), str(INASS / "Scripts")]
    import torch
    import latih as clean          # hasil/reset_pelacak/latih.py
    import latih_multiseed45 as multi
    import latih_protokol_utama45 as p

    if torch.__version__ != p.anak.inner.REQUIRED_TORCH or not torch.cuda.is_available():
        raise SystemExit("need the locked PyTorch build with CUDA")
    p.anak.SAME_CHILD, p.anak.N_CHILD = mapping, n
    out = hasil / f"utama_anak{n}"
    out.mkdir(parents=True, exist_ok=True)
    clean.encode_features()
    p.geo.cohort_for = clean.clean_cohort
    p.anak._load_cohort = clean.clean_cohort
    p.OUT = multi.OUT = out
    p.FEATS_40 = clean.FEATS
    multi.OFFSETS = OFFSETS
    base_runs = dict(p.RUNS)

    p.anak.inner.patch_cmvn()
    if args.smoke:
        p.train_encoder_arms(True)
        return

    protocol = out / "protokol_terkunci.json"
    if not protocol.is_file():
        protocol.write_text(json.dumps({
            "locked_on": datetime.now().isoformat(timespec="seconds"),
            "status": "post hoc; written after folder-split and 45-child results were seen",
            "split": f"{n} child groups from the identity manifest ({column}), therapist excluded",
            "seed_offsets": list(OFFSETS),
            "primary_contrast": "joint minus audio, fold metrics averaged over seeds",
            "gain_rule": "Equation (2)",
            "all_other_contrasts": "exploratory",
        }, indent=2), encoding="utf-8")

    p.train_encoder_arms(False)
    p.train_autoavsr_arms()
    p.score()

    # extra seeds; CMVN is already patched
    p.RUNS = {f"{arm}_s{k}": (arm, off, False)
              for k, off in enumerate(OFFSETS) if k
              for arm in ("audio", "mouth", "joint")}
    p.train_encoder_arms(False)
    original = p.base.seed_all
    for k, off in enumerate(OFFSETS):
        if not k:
            continue
        p.fusi.OUT = out / f"fusi_s{k}"
        p.fusi.PROTOCOL = p.fusi.OUT / "protokol_terkunci.json"
        p.fusi.OUT.mkdir(parents=True, exist_ok=True)
        p.base.seed_all = lambda s, shift=off: original(s + shift)
        try:
            p.fusi.train(0)
        finally:
            p.base.seed_all = original
    p.RUNS = base_runs
    multi.score()


if __name__ == "__main__":
    main()
