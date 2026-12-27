"""Score the inner-training-only CMVN 50-fold ledgers.

Reads hasil/cmvn_dalam/protokol_terkunci.json. Equation (2) is unchanged.
Fold macro-F1 averages only the place bins present in the held-out speaker.
The mouth-only 3D head is reused: it already used Pass 1 only.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import cmvn_dalam as lock
import latih_50fold_taskA as taska
from latih_ablasi_seragam import PLACE_OF_CLASS
from nilai_ulang_macro_f1_hadir import paired, speaker_cluster_pooled_ci

ROOT = Path(r"<PROJECT_ROOT>/P4_KingSaud")
OUT = lock.OUT
OLD_MOUTH3D = ROOT / "hasil" / "taskA_50" / "mouth3d.json"
N_BOOT = 10_000

# Contrasts absent from the training lock, declared here before scoring.
EXTRA_SEEDS = {
    "mouth_minus_always_labial": 20261231,
    "unmasked_joint_minus_audio": 20261289,
    "masked_minus_unmasked_joint": 20261290,
    "groupnorm_unmasked_joint_minus_audio": 20261291,
    "groupnorm_masked_minus_unmasked_mouth": 20261292,
    "acoustic_minus_compose": 20261286,
}


def load_rows(path: Path) -> list[dict]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    folds = payload["folds"]
    if len(folds) != 50:
        raise SystemExit(f"{path} has {len(folds)} folds")
    # Task B audio stores five-way pair ids. A held-out speaker can lack
    # classes 3 and 4, so a per-fold max<=2 test would leave those labels
    # unmapped. Detect five-way labels once for the whole ledger.
    five_way = any(int(np.asarray(fold["y_true"]).max()) > 2 for fold in folds if len(fold["y_true"]))
    rows = []
    for fold in folds:
        y_true = np.asarray(fold["y_true"], np.int64)
        if "y_pred" in fold:
            y_pred = np.asarray(fold["y_pred"], np.int64)
        else:
            y_pred = np.asarray(fold["proba"], np.float64).argmax(1)
        if five_way and y_true.size:
            y_true = PLACE_OF_CLASS[y_true]
        if y_pred.size and int(y_pred.max()) > 2:
            y_pred = PLACE_OF_CLASS[y_pred]
        if y_true.size and (int(y_true.max()) > 2 or int(y_pred.max()) > 2):
            raise SystemExit(f"{path.name} fold {fold['fold']} is not a place ledger")
        metrics = taska.fold_metrics(y_true, y_pred)
        rows.append(
            {
                "fold": int(fold["fold"]),
                "speaker": str(fold["test_speaker"]),
                "y_true": y_true,
                "y_pred": y_pred,
                **metrics,
            }
        )
    return rows


def always_labial(rows: list[dict]) -> list[dict]:
    out = []
    for row in rows:
        y_pred = np.zeros_like(row["y_true"])
        out.append({**row, "y_pred": y_pred, **taska.fold_metrics(row["y_true"], y_pred)})
    return out


def arm_summary(rows: list[dict], pooled_seed: int) -> dict:
    acc = np.asarray([r["place_accuracy"] for r in rows], np.float64)
    f1 = np.asarray([r["macro_f1"] for r in rows], np.float64)
    bal = np.asarray([r["balanced_accuracy"] for r in rows], np.float64)
    y_true = np.concatenate([r["y_true"] for r in rows])
    y_pred = np.concatenate([r["y_pred"] for r in rows])
    pooled = speaker_cluster_pooled_ci(rows, pooled_seed)
    return {
        "fold_mean_pct": round(100.0 * float(acc.mean()), 2),
        "sd_pct": round(100.0 * float(acc.std(ddof=1)), 2),
        "pooled_pct": round(100.0 * float(np.mean(y_true == y_pred)), 2),
        "fold_macro_f1": round(float(f1.mean()), 3),
        "fold_macro_f1_sd": round(float(f1.std(ddof=1)), 3),
        "balanced_accuracy": round(float(bal.mean()), 3),
        "balanced_accuracy_sd": round(float(bal.std(ddof=1)), 3),
        "pooled_macro_f1": round(float(pooled["pooled_macro_f1"]), 3),
        "pooled_macro_f1_ci": [round(v, 3) for v in pooled["cluster_ci_95"]],
        "alveolar_to_labial": f"{int(np.sum((y_true == 1) & (y_pred == 0)))}/{int(np.sum(y_true == 1))}",
        "alveolar_to_labial_n": int(np.sum((y_true == 1) & (y_pred == 0))),
        "alveolar_n": int(np.sum(y_true == 1)),
        "n_correct": int(np.sum(y_true == y_pred)),
        "n_clips": int(len(y_true)),
        "fold_accuracy": acc.tolist(),
        "fold_macro_f1_values": f1.tolist(),
        "fold_balanced": bal.tolist(),
        "fold_alv": [int(r["alveolar_to_labial"]) for r in rows],
        "speakers": [r["speaker"] for r in rows],
    }


def contrast(left: dict, right: dict, seed: int) -> dict:
    acc = paired(left["fold_accuracy"], right["fold_accuracy"], seed)
    f1 = paired(left["fold_macro_f1_values"], right["fold_macro_f1_values"], seed)
    bal = paired(left["fold_balanced"], right["fold_balanced"], seed)
    alv = paired(left["fold_alv"], right["fold_alv"], seed)
    p = acc["wilcoxon_p"]
    return {
        "accuracy_points": round(100.0 * acc["mean_delta"], 2),
        "accuracy_d": round(acc["cohens_d"], 2),
        "accuracy_p": "< 0.001" if p < 0.001 else round(p, 3),
        "accuracy_ci_points": [
            round(100.0 * acc["cluster_ci_95"][0], 2),
            round(100.0 * acc["cluster_ci_95"][1], 2),
        ],
        "macro_f1": round(f1["mean_delta"], 3),
        "macro_f1_d": round(f1["cohens_d"], 2),
        "macro_f1_p": "< 0.001" if f1["wilcoxon_p"] < 0.001 else round(f1["wilcoxon_p"], 3),
        "macro_f1_ci": [round(v, 3) for v in f1["cluster_ci_95"]],
        "balanced_accuracy": round(bal["mean_delta"], 3),
        "balanced_p": "< 0.001" if bal["wilcoxon_p"] < 0.001 else round(bal["wilcoxon_p"], 3),
        "balanced_ci": [round(v, 3) for v in bal["cluster_ci_95"]],
        "alveolar_to_labial": round(alv["mean_delta"], 2),
        "alveolar_to_labial_p": "< 0.001" if alv["wilcoxon_p"] < 0.001 else round(alv["wilcoxon_p"], 3),
        "alveolar_to_labial_ci": [round(v, 2) for v in alv["cluster_ci_95"]],
        "equation_2": bool(acc["ci_entirely_above_zero"] and f1["mean_delta"] >= 0.05),
        "boot_seed": seed,
        "raw_accuracy_delta": acc["mean_delta"],
        "raw_macro_f1_delta": f1["mean_delta"],
    }


def cluster_ci(values, seed: int) -> list[float]:
    values = np.asarray(values, np.float64)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(values), size=(N_BOOT, len(values)))
    means = values[draws].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return [float(lo), float(hi)]


def slim(summary: dict) -> dict:
    drop = {
        "fold_accuracy",
        "fold_macro_f1_values",
        "fold_balanced",
        "fold_alv",
        "speakers",
    }
    return {k: v for k, v in summary.items() if k not in drop}


def require_complete() -> None:
    needed = [
        OUT / "taskA_50" / "encoder_audio.json",
        OUT / "mask_utama" / "taskA_mouth.json",
        OUT / "mask_utama_audio_tetap" / "taskA_joint.json",
        OUT / "taskA_50" / "encoder_mouth.json",
        OUT / "taskA_50" / "encoder_joint.json",
        OUT / "ablasi_crop_tanpa_vektor" / "taskA_mouth.json",
        OUT / "ablasi_crop_tanpa_vektor" / "taskA_joint.json",
        OUT / "groupnorm_taskA" / "audio.json",
        OUT / "groupnorm_taskA" / "joint_masked.json",
        OUT / "groupnorm_taskA" / "joint_unmasked.json",
        OUT / "groupnorm_taskA" / "mouth_masked.json",
        OUT / "groupnorm_taskA" / "mouth_unmasked.json",
        OUT / "onset_pool" / "taskA_audio.json",
        OUT / "onset_pool" / "taskA_mouth.json",
        OUT / "mask_utama_audio_tetap" / "onset_taskA_joint.json",
        OUT / "oacma" / "taskA_audio.json",
        OUT / "oacma" / "taskA_mouth.json",
        OUT / "oacma" / "taskA_joint.json",
        OUT / "unifikasi_50" / "film.json",
        OUT / "unifikasi_50" / "gated.json",
        OUT / "unifikasi_50" / "frontend.json",
        OUT / "unifikasi_50" / "crop96_iter1.json",
        OUT / "unifikasi_50" / "crop96_iter2.json",
        OUT / "unifikasi_50" / "crop96_pool.json",
        OUT / "ablasi_tanpa_terapis" / "audio.json",
        OUT / "mask_utama" / "taskB_mouth.json",
        OUT / "mask_utama_audio_tetap" / "taskB_joint.json",
        OUT / "unifikasi_50" / "acoustic_five.json",
        OUT / "unifikasi_50" / "manner_labial.json",
        OUT / "unifikasi_50" / "manner_alveolar.json",
        OUT / "unifikasi_50" / "five_way.json",
        OLD_MOUTH3D,
    ]
    missing = [str(p) for p in needed if not p.is_file()]
    if missing:
        raise SystemExit("missing ledgers:\n" + "\n".join(missing))
    for path in needed:
        if path.name == "five_way.json":
            payload = json.loads(path.read_text(encoding="utf-8"))
            if len(payload["folds"]) != 50:
                raise SystemExit(f"{path} is incomplete")
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        if len(payload["folds"]) != 50:
            raise SystemExit(f"{path} has {len(payload['folds'])} folds")


def five_way_block() -> dict:
    payload = json.loads((OUT / "unifikasi_50" / "five_way.json").read_text(encoding="utf-8"))
    folds = payload["folds"]
    acc = np.asarray([f["accuracy"] for f in folds], np.float64)
    oracle = np.asarray([f["oracle_accuracy"] for f in folds], np.float64)
    acoustic = np.asarray([f["acoustic_accuracy"] for f in folds], np.float64)
    seeds = lock.require_protocol()["bootstrap_seeds"]
    summary = payload["summary"]
    return {
        "compose_fold_mean_pct": round(100.0 * float(acc.mean()), 2),
        "compose_sd_pct": round(100.0 * float(acc.std(ddof=1)), 2),
        "compose_pooled_pct": round(100.0 * float(summary["compose_pooled"]), 2),
        "compose_macro_f1": round(float(summary["compose_macro_f1"]), 3),
        "compose_ci_pct": [round(100.0 * v, 2) for v in cluster_ci(acc, seeds["five_way_compose"])],
        "acoustic_fold_mean_pct": round(100.0 * float(acoustic.mean()), 2),
        "acoustic_sd_pct": round(100.0 * float(acoustic.std(ddof=1)), 2),
        "acoustic_pooled_pct": round(100.0 * float(summary["acoustic_pooled"]), 2),
        "acoustic_ci_pct": [round(100.0 * v, 2) for v in cluster_ci(acoustic, seeds["five_way_compose"])],
        "ceiling_fold_mean_pct": round(100.0 * float(oracle.mean()), 2),
        "ceiling_sd_pct": round(100.0 * float(oracle.std(ddof=1)), 2),
        "ceiling_pooled_pct": round(100.0 * float(summary["ceiling_pooled"]), 2),
        "ceiling_ci_pct": [round(100.0 * v, 2) for v in cluster_ci(oracle, seeds["true_place_ceiling"])],
        "labial_manner_recall_pct": round(100.0 * float(summary["labial_manner_recall"]), 2),
        "alveolar_manner_recall_pct": round(100.0 * float(summary["alveolar_manner_recall"]), 2),
        "n_labial_routing": int(summary["n_labial_routing"]),
        "n_alveolar_routing": int(summary["n_alveolar_routing"]),
        "compose_minus_acoustic": paired(acc, acoustic, EXTRA_SEEDS["acoustic_minus_compose"]),
    }


def frontend_ci(rows: list[dict], seed: int) -> list[float]:
    acc = [r["place_accuracy"] for r in rows]
    return [round(100.0 * v, 2) for v in cluster_ci(acc, seed)]


def main() -> None:
    protocol = lock.require_protocol()
    require_complete()
    seeds = protocol["bootstrap_seeds"]
    pooled = seeds["pooled_macro_f1"]

    paths = {
        "audio": OUT / "taskA_50" / "encoder_audio.json",
        "mouth": OUT / "mask_utama" / "taskA_mouth.json",
        "joint": OUT / "mask_utama_audio_tetap" / "taskA_joint.json",
        "mouth_unmasked": OUT / "taskA_50" / "encoder_mouth.json",
        "joint_unmasked": OUT / "taskA_50" / "encoder_joint.json",
        "crop_mouth": OUT / "ablasi_crop_tanpa_vektor" / "taskA_mouth.json",
        "crop_joint": OUT / "ablasi_crop_tanpa_vektor" / "taskA_joint.json",
        "gn_audio": OUT / "groupnorm_taskA" / "audio.json",
        "gn_joint": OUT / "groupnorm_taskA" / "joint_masked.json",
        "gn_joint_unmasked": OUT / "groupnorm_taskA" / "joint_unmasked.json",
        "gn_mouth": OUT / "groupnorm_taskA" / "mouth_masked.json",
        "gn_mouth_unmasked": OUT / "groupnorm_taskA" / "mouth_unmasked.json",
        "onset_audio": OUT / "onset_pool" / "taskA_audio.json",
        "onset_mouth": OUT / "onset_pool" / "taskA_mouth.json",
        "onset_joint": OUT / "mask_utama_audio_tetap" / "onset_taskA_joint.json",
        "oacma_audio": OUT / "oacma" / "taskA_audio.json",
        "oacma_mouth": OUT / "oacma" / "taskA_mouth.json",
        "oacma_joint": OUT / "oacma" / "taskA_joint.json",
        "film": OUT / "unifikasi_50" / "film.json",
        "gated": OUT / "unifikasi_50" / "gated.json",
        "frontend": OUT / "unifikasi_50" / "frontend.json",
        "crop96_iter1": OUT / "unifikasi_50" / "crop96_iter1.json",
        "crop96_iter2": OUT / "unifikasi_50" / "crop96_iter2.json",
        "crop96_pool": OUT / "unifikasi_50" / "crop96_pool.json",
        "taskb_audio": OUT / "ablasi_tanpa_terapis" / "audio.json",
        "taskb_mouth": OUT / "mask_utama" / "taskB_mouth.json",
        "taskb_joint": OUT / "mask_utama_audio_tetap" / "taskB_joint.json",
        "mouth3d": OLD_MOUTH3D,
    }
    rows = {name: load_rows(path) for name, path in paths.items()}
    for name, block in rows.items():
        if block[0]["speaker"] != rows["audio"][0]["speaker"]:
            raise SystemExit(f"{name} speaker order drifted")
    arms = {name: arm_summary(block, pooled) for name, block in rows.items()}
    always = arm_summary(always_labial(rows["audio"]), pooled)

    contrasts = {
        "table7_joint_minus_audio": contrast(arms["joint"], arms["audio"], seeds["table7_joint_minus_audio"]),
        "table7_mouth_minus_audio": contrast(arms["mouth"], arms["audio"], seeds["table7_mouth_minus_audio"]),
        "mouth_minus_always_labial": contrast(arms["mouth"], always, EXTRA_SEEDS["mouth_minus_always_labial"]),
        "crop_only_joint_minus_audio": contrast(arms["crop_joint"], arms["audio"], seeds["crop_only_joint_minus_audio"]),
        "table7_joint_minus_crop_only_joint": contrast(
            arms["joint"], arms["crop_joint"], seeds["table7_joint_minus_crop_only_joint"]
        ),
        "table7_mouth_minus_crop_only_mouth": contrast(
            arms["mouth"], arms["crop_mouth"], seeds["table7_mouth_minus_crop_only_mouth"]
        ),
        "crop_only_mouth_minus_audio": contrast(arms["crop_mouth"], arms["audio"], 20261253),
        "unmasked_joint_minus_audio": contrast(
            arms["joint_unmasked"], arms["audio"], EXTRA_SEEDS["unmasked_joint_minus_audio"]
        ),
        "masked_minus_unmasked_joint": contrast(
            arms["joint"], arms["joint_unmasked"], EXTRA_SEEDS["masked_minus_unmasked_joint"]
        ),
        "groupnorm_masked_joint_minus_audio": contrast(
            arms["gn_joint"], arms["gn_audio"], seeds["groupnorm_masked_joint_minus_audio"]
        ),
        "groupnorm_unmasked_joint_minus_audio": contrast(
            arms["gn_joint_unmasked"], arms["gn_audio"], EXTRA_SEEDS["groupnorm_unmasked_joint_minus_audio"]
        ),
        "groupnorm_masked_minus_unmasked_joint": contrast(
            arms["gn_joint"], arms["gn_joint_unmasked"], seeds["groupnorm_masked_minus_unmasked_joint"]
        ),
        "groupnorm_masked_minus_unmasked_mouth": contrast(
            arms["gn_mouth"], arms["gn_mouth_unmasked"], EXTRA_SEEDS["groupnorm_masked_minus_unmasked_mouth"]
        ),
        "onset_joint_minus_audio": contrast(arms["onset_joint"], arms["onset_audio"], seeds["onset_joint_minus_audio"]),
        "onset_mouth_minus_audio": contrast(arms["onset_mouth"], arms["onset_audio"], seeds["onset_joint_minus_audio"]),
        "oacma_joint_minus_audio": contrast(arms["oacma_joint"], arms["oacma_audio"], seeds["oacma_joint_minus_audio"]),
        "oacma_mouth_minus_audio": contrast(arms["oacma_mouth"], arms["oacma_audio"], seeds["oacma_joint_minus_audio"]),
        "film_minus_audio": contrast(arms["film"], arms["audio"], seeds["film_minus_audio"]),
        "gated_minus_audio": contrast(arms["gated"], arms["audio"], seeds["gated_minus_audio"]),
        "gated_minus_concat": contrast(arms["gated"], arms["joint"], seeds["gated_minus_audio"]),
        "film_minus_concat": contrast(arms["film"], arms["joint"], seeds["film_minus_audio"]),
        "taskb_joint_minus_audio": contrast(arms["taskb_joint"], arms["taskb_audio"], seeds["taskb_joint_minus_audio"]),
        "taskb_mouth_minus_audio": contrast(arms["taskb_mouth"], arms["taskb_audio"], seeds["taskb_joint_minus_audio"]),
    }

    paper = {
        "cmvn": protocol["cmvn"],
        "equation_2_unchanged": True,
        "pooled_macro_f1_seed": pooled,
        "always_labial": slim(always),
        "arms": {name: slim(arm) for name, arm in arms.items()},
        "frontend_accuracy_ci_pct": frontend_ci(rows["frontend"], seeds["frontend"]),
        "crop96_accuracy_ci_pct": {
            "iter1": frontend_ci(rows["crop96_iter1"], seeds["crop96_iter1"]),
            "iter2": frontend_ci(rows["crop96_iter2"], seeds["crop96_iter2"]),
            "pool": frontend_ci(rows["crop96_pool"], seeds["crop96_pool"]),
        },
        "contrasts": {
            name: {k: v for k, v in row.items() if not k.startswith("raw_")} for name, row in contrasts.items()
        },
        "five_way": five_way_block(),
        "mouth3d_retrained": False,
        "mouth3d_reason": "Pass 1 only in the original ledger",
    }
    # five-way paired contrast rounding
    fw = paper["five_way"]["compose_minus_acoustic"]
    paper["five_way"]["compose_minus_acoustic"] = {
        "accuracy_points": round(100.0 * fw["mean_delta"], 2),
        "d": round(fw["cohens_d"], 2),
        "p": "< 0.001" if fw["wilcoxon_p"] < 0.001 else round(fw["wilcoxon_p"], 3),
        "ci_points": [round(100.0 * fw["cluster_ci_95"][0], 2), round(100.0 * fw["cluster_ci_95"][1], 2)],
        "boot_seed": EXTRA_SEEDS["acoustic_minus_compose"],
    }
    (OUT / "kertas.json").write_text(json.dumps(paper, indent=2), encoding="utf-8")
    brief = {
        "table7_audio": paper["arms"]["audio"]["fold_mean_pct"],
        "table7_mouth": paper["arms"]["mouth"]["fold_mean_pct"],
        "table7_joint": paper["arms"]["joint"]["fold_mean_pct"],
        "equation_2_batchnorm": paper["contrasts"]["table7_joint_minus_audio"]["equation_2"],
        "equation_2_groupnorm": paper["contrasts"]["groupnorm_masked_joint_minus_audio"]["equation_2"],
        "joint_minus_audio_points": paper["contrasts"]["table7_joint_minus_audio"]["accuracy_points"],
        "joint_minus_audio_f1": paper["contrasts"]["table7_joint_minus_audio"]["macro_f1"],
    }
    print(json.dumps(brief, indent=2), flush=True)


if __name__ == "__main__":
    main()
