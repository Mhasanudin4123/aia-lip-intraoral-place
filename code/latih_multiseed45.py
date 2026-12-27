"""Three training seeds for every main arm on the 45 child-grouped folds.

Waits for latih_protokol_utama45.py (seed offset 0 for all arms, plus audio
seeds 1000 and 2000), then trains offsets 1000 and 2000 for mouth, joint and the
Auto-AVSR fusion arms. The seed offset changes initialisation and batch order
only; the outer folds and the inner-validation children stay the same.

  python latih_multiseed45.py           # wait, train, score
  python latih_multiseed45.py --score
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime

import numpy as np

import latih_protokol_utama45 as p

OUT = p.OUT
PROTOCOL = OUT / "protokol_multiseed.json"
FIRST_LOG = p.HERE / "protokol_utama45.log"
OFFSETS = (0, 1000, 2000)
BOOT_SEED = 20261311
WAIT_LIMIT_S = 10 * 3600
ENCODER = {"audio": "audio", "mouth": "mouth", "joint": "joint"}
FUSION = {"fa_audio": "audio", "fa_visual": "visual", "fa_fusion": "fusion"}


def ledger(arm: str, offset: int):
    k = offset // 1000
    if arm in ENCODER:
        return OUT / (f"{arm}.json" if k == 0 else f"{arm}_s{k}.json")
    return OUT / ("fusi" if k == 0 else f"fusi_s{k}") / f"{FUSION[arm]}.json"


def write_protocol() -> None:
    if PROTOCOL.is_file():
        return
    OUT.mkdir(parents=True, exist_ok=True)
    PROTOCOL.write_text(json.dumps({
        "locked_on": datetime.now().isoformat(timespec="seconds"),
        "written": "before any final score of the unified 45-fold run was computed",
        "seed_offsets": list(OFFSETS),
        "arms": list(ENCODER) + list(FUSION),
        "aggregation": "for each child fold, each metric is averaged over the three seeds; "
                       "paired bootstrap and Wilcoxon then use the 45 fold means (never 135 rows)",
        "primary_contrasts": ["joint-audio", "fa_fusion-fa_audio"],
        "gain_rule": "Equation (2) on the seed-averaged fold values",
        "also_reported": "Equation (2) separately for each seed offset",
        "no_seed_selection": True,
        "probability_ensembling": False,
        "bootstrap_seed": BOOT_SEED,
    }, indent=2), encoding="utf-8")


def wait_for_first_run() -> None:
    start = time.time()
    while not (OUT / "ringkasan.json").is_file():
        if FIRST_LOG.is_file() and "Traceback" in FIRST_LOG.read_text(encoding="utf-16", errors="ignore"):
            raise SystemExit("the first run failed; extra seeds not started")
        if time.time() - start > WAIT_LIMIT_S:
            raise SystemExit("timed out waiting for the first run")
        time.sleep(60)
    time.sleep(30)


def train() -> None:
    p.anak.inner.patch_cmvn()

    p.RUNS = {
        f"{arm}_s{k}": (arm, 1000 * k, False) for k in (1, 2) for arm in ("mouth", "joint")
    }
    p.train_encoder_arms(False)

    p.anak.inner.patch_cmvn = lambda: None
    p.anak.patch()
    p.uni.FEAT_NPZ = p.FEATS_40
    original = p.base.seed_all
    for k in (1, 2):
        p.fusi.OUT = OUT / f"fusi_s{k}"
        p.fusi.PROTOCOL = p.fusi.OUT / "protokol_terkunci.json"
        p.fusi.OUT.mkdir(parents=True, exist_ok=True)
        p.base.seed_all = lambda s, shift=1000 * k: original(s + shift)
        try:
            p.fusi.train(0)
        finally:
            p.base.seed_all = original


def score() -> None:
    arms, per_seed = {}, {}
    order = truth = None
    for arm in list(ENCODER) + list(FUSION):
        blocks = []
        for offset in OFFSETS:
            folds = json.loads(ledger(arm, offset).read_text(encoding="utf-8"))["folds"]
            block = p.anak.block(arm, folds)
            names, labels = block["test_speaker"], [f["y_true"] for f in folds]
            if order is None:
                order, truth = names, labels
            if names != order or labels != truth:
                raise SystemExit(f"{arm} offset {offset}: folds are not aligned")
            blocks.append(block)
            per_seed[(arm, offset)] = block
        mean = {
            key: np.mean([b[key] for b in blocks], axis=0).tolist()
            for key in ("fold_accuracy", "fold_macro_f1", "fold_balanced_accuracy", "fold_alveolar_to_labial")
        }
        for key in ("speaker_equal_accuracy", "speaker_equal_macro_f1", "speaker_equal_balanced_accuracy",
                    "pooled_accuracy", "pooled_macro_f1", "alveolar_to_labial"):
            values = [b[key] for b in blocks]
            mean[key] = float(np.mean(values))
            mean[f"{key}_per_seed"] = [float(v) for v in values]
            mean[f"{key}_seed_sd"] = float(np.std(values, ddof=1))
        mean["speaker_equal_accuracy_sd"] = float(np.std(mean["fold_accuracy"], ddof=1))
        arms[arm] = mean

    def test(source, left, right):
        c = p.taska.contrast(source, left, right, BOOT_SEED)
        c["equation_2_passed"] = bool(
            c["speaker_equal_accuracy"]["ci_entirely_above_zero"]
            and c["macro_f1"]["mean_delta"] >= p.base.F1_GAIN_MIN
        )
        return c

    pairs = [("joint", "audio"), ("mouth", "audio"), ("fa_fusion", "fa_audio"),
             ("fa_fusion", "fa_visual"), ("fa_fusion", "audio"), ("fa_fusion", "joint")]
    summary = {"arms": arms, "contrasts": {}, "per_seed": {}}
    for left, right in pairs:
        name = f"{left}-{right}"
        summary["contrasts"][name] = test(arms, left, right)
        summary["per_seed"][name] = [
            test({left: per_seed[(left, o)], right: per_seed[(right, o)]}, left, right) for o in OFFSETS
        ]
    (OUT / "ringkasan_multiseed.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    for name, a in arms.items():
        print(f"RATA {name:10s} acc={a['speaker_equal_accuracy']*100:.2f} "
              f"seed_sd={a['speaker_equal_accuracy_seed_sd']*100:.2f} f1={a['speaker_equal_macro_f1']:.3f} "
              f"bacc={a['speaker_equal_balanced_accuracy']:.3f} alv2lab={a['alveolar_to_labial']:.1f}")
    for name, c in summary["contrasts"].items():
        s, f = c["speaker_equal_accuracy"], c["macro_f1"]
        lo, hi = s["cluster_ci_95"]
        seeds = summary["per_seed"][name]
        deltas = [x["speaker_equal_accuracy"]["mean_delta"] * 100 for x in seeds]
        print(f"UJI {name:20s} dacc={s['mean_delta']*100:+.2f} [{lo*100:+.2f},{hi*100:+.2f}] "
              f"dF1={f['mean_delta']:+.3f} eq2={c['equation_2_passed']} "
              f"per_seed={min(deltas):+.2f}..{max(deltas):+.2f} "
              f"eq2_per_seed={[x['equation_2_passed'] for x in seeds]}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--score", action="store_true")
    args = parser.parse_args()
    if not args.score:
        write_protocol()
        wait_for_first_run()
        train()
    score()
