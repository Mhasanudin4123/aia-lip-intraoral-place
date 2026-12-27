"""Retrain the PyTorch rows of Table 7 under PyTorch 2.6.0+cu124.

The five trained PyTorch rows are the mouth-only 3D head, the audiovisual
place encoder, and the three 96x96 readings. The lip-landmark row is the
stored NumPy geometry stage. It does not execute a CUDA kernel, so this
script reads that ledger and does not retrain it.

Outputs stay in hasil/table7_cu124. The P1_Inass ledgers are not opened
for writing. A second launch resumes any row whose fold file is incomplete.
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon
from sklearn.metrics import balanced_accuracy_score, f1_score

ROOT = Path(r"<PROJECT_ROOT>/P4_KingSaud")
SCRIPTS = Path(r"<PROJECT_ROOT>/P1_Inass\Scripts")
PRIOR = Path(r"<PROJECT_ROOT>/P1_Inass\p0_output")
OUT = ROOT / "hasil" / "table7_cu124"
REQUIRED_TORCH = "2.6.0+cu124"
PLACE_OF_CLASS = np.asarray([0, 0, 1, 2, 1], dtype=np.int64)
NAMES = ("labial", "alveolar", "labiodental")
CLASSES = ("B_P", "M_N", "D_N", "P_F", "T_D")
N_BOOT = 10_000
BOOT_SEED = 20261126
ACOUSTIC_SEED = 20261128
LOCKED = {
    "mouth": 142_419,
    "audiovisual": 76_719,
    "crop96": 125_751,
    "pooling": 129_315,
}


def guard(path: Path) -> Path:
    resolved = path.resolve()
    root = OUT.resolve()
    if resolved != root and root not in resolved.parents:
        raise SystemExit(f"refusing to write outside {root}: {resolved}")
    if "P1_Inass" in str(resolved):
        raise SystemExit(f"refusing to write into P1_Inass: {resolved}")
    return resolved


def stamp() -> dict:
    import torch

    return {
        "python": platform.python_version(),
        "executable": sys.executable,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "cuda_available": bool(torch.cuda.is_available()),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "required_torch": REQUIRED_TORCH,
        "amp": "torch.amp.autocast cuda, as in the original trainers",
        "lip_landmarks": "numpy geometry stage, not retrained",
        "original_ledgers": "not overwritten",
    }


def require_torch():
    import torch

    if torch.__version__ != REQUIRED_TORCH:
        raise SystemExit(f"need {REQUIRED_TORCH}, found {torch.__version__}")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required")
    if torch.cuda.get_device_name(0).find("3050") < 0:
        print(f"warning: expected RTX 3050, found {torch.cuda.get_device_name(0)}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    guard(OUT / "lingkungan.json").write_text(json.dumps(stamp(), indent=2), encoding="utf-8")
    print(json.dumps(stamp(), indent=2), flush=True)


def run_mouth() -> None:
    import torch
    sys.path.insert(0, str(SCRIPTS))
    import loso51_mouth_roi_3dcnn_arm as arm

    count = sum(p.numel() for p in arm.PlaceVisualModel().parameters())
    if count != LOCKED["mouth"]:
        raise SystemExit(f"mouth-only parameter count {count} != {LOCKED['mouth']}")
    destination = guard(OUT / "mouth_only.json")
    arm.OUT_SUMMARY = guard(OUT / "mouth_only_summary.json")
    print(f"mouth-only params={count}", flush=True)
    sys.argv = ["loso51_mouth_roi_3dcnn_arm.py", "--place-only", "--out", str(destination)]
    started = time.perf_counter()
    arm.main()
    print(f"mouth-only done in {(time.perf_counter() - started) / 60:.1f} min", flush=True)
    del torch


def run_audiovisual() -> None:
    sys.path.insert(0, str(SCRIPTS))
    import loso51_two_stage_place50_arm as arm

    count = sum(p.numel() for p in arm.Place50Encoder().parameters())
    if count != LOCKED["audiovisual"]:
        raise SystemExit(f"audiovisual parameter count {count} != {LOCKED['audiovisual']}")
    arm.OUT_PLACE = guard(OUT / "audiovisual.json")
    arm.OUT_JSON = guard(OUT / "audiovisual_compose.json")
    arm.OUT_SUMMARY = guard(OUT / "audiovisual_compose_summary.json")
    print(f"audiovisual params={count}", flush=True)
    started = time.perf_counter()
    arm.train_place(0)
    arm.compose()
    print(f"audiovisual done in {(time.perf_counter() - started) / 60:.1f} min", flush=True)


def run_crop96(iteration: int) -> None:
    sys.path.insert(0, str(SCRIPTS))
    import loso51_place96_only_arm as arm
    import torch

    count = arm.n_parameters()
    if count != LOCKED["crop96"]:
        raise SystemExit(f"96x96 parameter count {count} != {LOCKED['crop96']}")
    arm.OUT = OUT
    if iteration == 1:
        arm.STTE_JSON = guard(OUT / "crop96_iter1.json")
        arm.SUMMARY_JSON = guard(OUT / "crop96_iter1_summary.json")
    else:
        guard(OUT / "loso51_place96_iter2_STTE.json")
        guard(OUT / "loso51_place96_iter2_summary.json")
    print(f"96x96 iteration {iteration} params={count}", flush=True)
    started = time.perf_counter()
    arm.train(0, torch.device("cuda"), iteration)
    print(f"96x96 iteration {iteration} done in {(time.perf_counter() - started) / 60:.1f} min", flush=True)


def run_pooling() -> None:
    sys.path.insert(0, str(SCRIPTS))
    import loso51_place96_repr_arm as arm
    import torch

    count = arm.n_parameters()
    if count != LOCKED["pooling"]:
        raise SystemExit(f"layer-pooling parameter count {count} != {LOCKED['pooling']}")
    arm.STTE_JSON = guard(OUT / "crop96_pooling.json")
    arm.SUMMARY_JSON = guard(OUT / "crop96_pooling_summary.json")
    print(f"layer pooling params={count}", flush=True)
    started = time.perf_counter()
    arm.train(0, torch.device("cuda"))
    print(f"layer pooling done in {(time.perf_counter() - started) / 60:.1f} min", flush=True)


def load_folds(path: Path):
    payload = json.loads(path.read_text(encoding="utf-8"))
    folds = payload["folds"]
    if len(folds) != 51:
        raise SystemExit(f"{path.name} has {len(folds)} folds")
    five_way = max(int(np.max(fold["y_true"])) for fold in folds) > 2
    rows = []
    for fold in folds:
        y = np.asarray(fold["y_true"], np.int64)
        if five_way:
            y = PLACE_OF_CLASS[y]
        if "y_pred" in fold:
            pred = np.asarray(fold["y_pred"], np.int64)
        else:
            pred = np.asarray(fold["proba"], np.float64).argmax(1)
        if len(y) != len(pred):
            raise SystemExit(f"{path.name} fold {fold['fold']} length mismatch")
        rows.append((str(fold["test_speaker"]), y, pred))
    return rows


def fold_scores(y, pred):
    return {
        "macro_f1": float(
            f1_score(
                y,
                pred,
                average="macro",
                labels=[k for k in (0, 1, 2) if np.any(np.asarray(y) == k)],
                zero_division=0,
            )
        ),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "accuracy": float(np.mean(y == pred)),
    }


def speaker_equal(rows):
    scores = [fold_scores(y, pred) for _, y, pred in rows]
    out = {}
    for key in ("macro_f1", "balanced_accuracy", "accuracy"):
        values = np.asarray([item[key] for item in scores], np.float64)
        out[key] = {"mean": float(values.mean()), "sd": float(values.std(ddof=1)), "folds": values.tolist()}
    return out


def pooled(rows):
    y = np.concatenate([row[1] for row in rows])
    pred = np.concatenate([row[2] for row in rows])
    per = f1_score(y, pred, average=None, labels=[0, 1, 2], zero_division=0)
    confusion = np.zeros((3, 3), dtype=int)
    for true, guess in zip(y, pred):
        confusion[int(true), int(guess)] += 1
    return {
        "n": int(len(y)),
        "pooled_accuracy": float(np.mean(y == pred)),
        "pooled_macro_f1": float(f1_score(y, pred, average="macro", labels=[0, 1, 2], zero_division=0)),
        "per_bin_f1": {name: float(value) for name, value in zip(NAMES, per)},
        "alveolar_to_labial": int(np.sum((y == 1) & (pred == 0))),
        "confusion": confusion.tolist(),
        "recall_counts": {
            name: {"correct": int(confusion[i, i]), "n": int(confusion[i].sum())}
            for i, name in enumerate(NAMES)
        },
    }


def paired(a, b, seed: int):
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    delta = a - b
    sd = float(delta.std(ddof=1))
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(delta), size=(N_BOOT, len(delta)))
    means = delta[draws].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    if np.allclose(delta, 0):
        p = 1.0
    else:
        p = float(wilcoxon(a, b, zero_method="wilcox", alternative="two-sided").pvalue)
    return {
        "mean_delta": float(delta.mean()),
        "cohens_d": float(delta.mean() / (sd + 1e-12)),
        "wilcoxon_p": p,
        "cluster_ci_95": [float(lo), float(hi)],
    }


def mean_ci(values, seed: int):
    values = np.asarray(values, np.float64)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(values), size=(N_BOOT, len(values)))
    lo, hi = np.quantile(values[draws].mean(axis=1), [0.025, 0.975])
    return [float(lo), float(hi)]


def pct(value: float) -> float:
    return round(value * 100.0, 2)


def f3(value: float) -> float:
    return round(value, 3)


def ptext(value: float) -> str:
    if value < 0.001:
        return "<0.001"
    return f"{value:.3f}"


def score() -> None:
    sources = {
        "mouth_only": OUT / "mouth_only.json",
        "lip_landmarks": PRIOR / "loso51_two_stage_place.json",
        "audiovisual": OUT / "audiovisual.json",
        "crop96_iter1": OUT / "crop96_iter1.json",
        "crop96_iter2": OUT / "loso51_place96_iter2_STTE.json",
        "crop96_pooling": OUT / "crop96_pooling.json",
    }
    for name, path in sources.items():
        if not path.is_file():
            raise SystemExit(f"missing {name}: {path}")
    loaded = {name: load_folds(path) for name, path in sources.items()}
    speakers = [row[0] for row in loaded["audiovisual"]]
    for name, rows in loaded.items():
        if [row[0] for row in rows] != speakers:
            raise SystemExit(f"{name} speaker order differs")
    base = [(spk, y, np.zeros_like(y)) for spk, y, _ in loaded["audiovisual"]]
    systems = {"always_labial": base, **loaded}
    report = {}
    for name, rows in systems.items():
        report[name] = {"speaker_equal": speaker_equal(rows), "pooled": pooled(rows)}
    order = (
        "mouth_only",
        "lip_landmarks",
        "audiovisual",
        "crop96_iter1",
        "crop96_iter2",
        "crop96_pooling",
    )
    contrasts = {}
    for name in order:
        contrasts[name] = {
            "minus_always_labial": {
                key: paired(
                    report[name]["speaker_equal"][key]["folds"],
                    report["always_labial"]["speaker_equal"][key]["folds"],
                    BOOT_SEED,
                )
                for key in ("macro_f1", "balanced_accuracy")
            },
            "minus_lip_landmarks": {
                key: paired(
                    report[name]["speaker_equal"][key]["folds"],
                    report["lip_landmarks"]["speaker_equal"][key]["folds"],
                    BOOT_SEED,
                )
                for key in ("macro_f1", "balanced_accuracy")
            },
        }
    compose_path = OUT / "audiovisual_compose.json"
    acoustic_path = PRIOR / "loso51_acoustic_five.json"
    five_way = None
    if compose_path.is_file() and acoustic_path.is_file():
        compose = json.loads(compose_path.read_text(encoding="utf-8"))["folds"]
        acoustic = json.loads(acoustic_path.read_text(encoding="utf-8"))["folds"]
        if len(compose) != 51 or len(acoustic) != 51:
            raise SystemExit("five-way ledgers are incomplete")
        for left, right in zip(compose, acoustic):
            if left["test_speaker"] != right["test_speaker"] or left["y_true"] != right["y_true"]:
                raise SystemExit("compose and acoustic fold alignment failed")
        acc = np.asarray([fold["accuracy"] for fold in compose], np.float64)
        y_true = np.concatenate([np.asarray(fold["y_true"], np.int64) for fold in compose])
        y_pred = np.concatenate([np.asarray(fold["y_pred"], np.int64) for fold in compose])
        recalls = {}
        counts = {}
        for index, name in enumerate(CLASSES):
            mask = y_true == index
            counts[name] = {"correct": int(np.sum(y_pred[mask] == index)), "n": int(mask.sum())}
            recalls[name] = float(np.mean(y_pred[mask] == index)) if mask.any() else 0.0
        five_way = {
            "speaker_equal": float(acc.mean()),
            "sd": float(acc.std(ddof=1)),
            "cluster_ci_95": mean_ci(acc, ACOUSTIC_SEED),
            "pooled_accuracy": float(np.mean(y_true == y_pred)),
            "pooled_macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
            "per_class_recall": recalls,
            "per_class_counts": counts,
            "minus_acoustic": paired([fold["accuracy"] for fold in compose], [fold["accuracy"] for fold in acoustic], ACOUSTIC_SEED),
        }
    payload = {"environment": stamp() if False else json.loads((OUT / "lingkungan.json").read_text(encoding="utf-8")), "rows": {}, "contrasts": contrasts, "five_way": five_way}
    lines = []
    for name in ("always_labial",) + order:
        block = report[name]
        row = {
            "fold_mean_pct": pct(block["speaker_equal"]["accuracy"]["mean"]),
            "fold_sd_pct": pct(block["speaker_equal"]["accuracy"]["sd"]),
            "macro_f1": f3(block["speaker_equal"]["macro_f1"]["mean"]),
            "macro_f1_sd": f3(block["speaker_equal"]["macro_f1"]["sd"]),
            "balanced_accuracy": f3(block["speaker_equal"]["balanced_accuracy"]["mean"]),
            "balanced_accuracy_sd": f3(block["speaker_equal"]["balanced_accuracy"]["sd"]),
            "pooled_pct": pct(block["pooled"]["pooled_accuracy"]),
            "alveolar_to_labial": block["pooled"]["alveolar_to_labial"],
            "per_bin_f1": {key: f3(value) for key, value in block["pooled"]["per_bin_f1"].items()},
            "confusion": block["pooled"]["confusion"],
            "recall_counts": block["pooled"]["recall_counts"],
        }
        payload["rows"][name] = row
        lines.append(
            f"{name:16} mean {row['fold_mean_pct']:.2f} sd {row['fold_sd_pct']:.2f} "
            f"F1 {row['macro_f1']:.3f} bal {row['balanced_accuracy']:.3f} "
            f"pool {row['pooled_pct']:.2f} err {row['alveolar_to_labial']}/308"
        )
    guard(OUT / "skor_table7.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("\n".join(lines), flush=True)
    if five_way is not None:
        delta = five_way["minus_acoustic"]
        print(
            "compose "
            f"{pct(five_way['speaker_equal']):.2f} sd {pct(five_way['sd']):.2f} "
            f"pool {pct(five_way['pooled_accuracy']):.2f} "
            f"delta_pp {delta['mean_delta'] * 100:.2f} p {ptext(delta['wilcoxon_p'])}",
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--only",
        default="all",
        choices=("all", "mouth", "audiovisual", "crop96_1", "crop96_2", "pooling", "score"),
    )
    args = parser.parse_args()
    if args.only != "score":
        require_torch()
    else:
        OUT.mkdir(parents=True, exist_ok=True)
    jobs = {
        "mouth": run_mouth,
        "audiovisual": run_audiovisual,
        "crop96_1": lambda: run_crop96(1),
        "crop96_2": lambda: run_crop96(2),
        "pooling": run_pooling,
    }
    if args.only == "all":
        for name in ("audiovisual", "mouth", "crop96_1", "crop96_2", "pooling"):
            print(f"\n=== {name} ===", flush=True)
            jobs[name]()
        score()
    elif args.only == "score":
        score()
    else:
        jobs[args.only]()


if __name__ == "__main__":
    main()
