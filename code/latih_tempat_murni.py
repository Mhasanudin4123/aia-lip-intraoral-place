"""Train the place heads on purified phoneme place.

Purified place is the phoneme named in the file stem:
labial /b, p, m/, alveolar /t, d, n/, labiodental /f/.
The folder routing bins stay the labels of Equation (5) and are not used here.

Outputs stay in hasil/tempat_murni. Ledgers under P1_Inass are not opened
for writing. A second launch resumes any incomplete fold file.
"""
from __future__ import annotations

import inspect
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.stats import wilcoxon
from sklearn.metrics import balanced_accuracy_score, f1_score
from torch.optim import AdamW
from torch.utils.data import DataLoader

ROOT = Path(r"<PROJECT_ROOT>/P4_KingSaud")
SCRIPTS = Path(r"<PROJECT_ROOT>/P1_Inass\Scripts")
PRIOR = Path(r"<PROJECT_ROOT>/P1_Inass\p0_output")
OUT = ROOT / "hasil" / "tempat_murni"
sys.path.insert(0, str(ROOT / "hasil"))
sys.path.insert(0, str(SCRIPTS))

from expr01_pure_place_cohens_d import phoneme_of  # noqa: E402
from latih_ablasi_seragam import (  # noqa: E402
    ARCHIVE,
    BATCH,
    EPOCHS,
    LOCKED_PARAMS,
    LR,
    PATIENCE,
    PLACE_NAMES,
    REFERENCE,
    SEED0,
    WD,
    ModePack,
    Place50Encoder,
    class_weights,
    collate,
    environment,
    load_arrays,
    normalize,
    run_epoch,
    seed_all,
    softmax,
    split_inner,
)

PURIFIED = {"B": 0, "P": 0, "M": 0, "T": 1, "D": 1, "N": 1, "F": 2}
EXPECTED = {"B": 113, "P": 198, "M": 143, "T": 95, "D": 123, "N": 160, "F": 63}
BOOT_SEED = 20261226
CROP_SEED = 20261227
REQUIRED_TORCH = "2.6.0+cu124"
NAMES = ("labial", "alveolar", "labiodental")


def guard(path: Path) -> Path:
    resolved = path.resolve()
    root = OUT.resolve()
    if resolved != root and root not in resolved.parents:
        raise SystemExit(f"refusing to write outside {root}: {resolved}")
    if "P1_Inass" in str(resolved):
        raise SystemExit(f"refusing to write into P1_Inass: {resolved}")
    return resolved


def pure_labels(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    archive = np.load(path, allow_pickle=True)
    sha = np.asarray(archive["sha256"]).astype(str)
    letters = []
    for clip, pair in zip(archive["paths"].astype(str), archive["labels"].astype(str)):
        letter, _ok = phoneme_of(str(clip), str(pair))
        letters.append(letter)
    letters = np.asarray(letters)
    if len(sha) != 895 or len(set(sha.tolist())) != 895:
        raise SystemExit(f"{path.name} does not hold 895 unique clips")
    counts = {ch: int((letters == ch).sum()) for ch in EXPECTED}
    if counts != EXPECTED:
        raise SystemExit(f"purified counts drifted in {path.name}: {counts}")
    place = np.asarray([PURIFIED[ch] for ch in letters], dtype=np.int64)
    return sha, letters, place


def align(target_sha: np.ndarray, source_sha: np.ndarray, source_place: np.ndarray) -> np.ndarray:
    index = {value: i for i, value in enumerate(source_sha.tolist())}
    if len(index) != len(source_sha):
        raise SystemExit("duplicate source hash")
    try:
        order = np.asarray([index[value] for value in target_sha.tolist()], dtype=np.int64)
    except KeyError as exc:
        raise SystemExit("archive hashes do not match") from exc
    return source_place[order]


def require_torch() -> None:
    if torch.__version__ != REQUIRED_TORCH:
        raise SystemExit(f"need {REQUIRED_TORCH}, found {torch.__version__}")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required")
    OUT.mkdir(parents=True, exist_ok=True)


def install(module, function_name: str, source_line: str, replacement: str) -> None:
    function = getattr(module, function_name)
    try:
        source = inspect.getsource(function)
    except OSError:
        names = set(function.__code__.co_names)
        constants = set(function.__code__.co_consts)
        if "PURE_PLACE" in names or 378 in constants:
            return
        raise
    if source_line not in source:
        if replacement in source:
            return
        raise SystemExit(f"{function_name} has no line: {source_line}")
    source = source.replace(source_line, replacement)
    exec(source, module.__dict__)


def train_place50(mode: str, y_place: np.ndarray) -> None:
    device = torch.device("cuda")
    acoustic, formants, roi, intra, lengths, speakers, labels, y, _routing = load_arrays()
    if len(y_place) != len(y):
        raise SystemExit("purified label length mismatch")
    n_params = sum(p.numel() for p in Place50Encoder().parameters())
    if n_params != LOCKED_PARAMS:
        raise SystemExit(f"Place50Encoder drifted: {n_params}")
    ref = json.loads(Path(REFERENCE).read_text(encoding="utf-8"))["models"]["STTE-k3"]["folds"]
    unique = [str(s) for s in sorted(np.unique(speakers))]
    if unique != [fold["test_speaker"] for fold in ref]:
        raise SystemExit("speaker order mismatch")
    destination = guard(OUT / f"place50_{mode}.json")
    folds = []
    if destination.is_file():
        payload = json.loads(destination.read_text(encoding="utf-8"))
        if payload.get("label_set") != "purified" or payload.get("mode") != mode:
            raise SystemExit(f"{destination.name} is not a purified {mode} ledger")
        folds = payload.get("folds", [])
    stamp = environment()
    stamp["label_set"] = "purified_phoneme_place"
    stamp["torch_required"] = REQUIRED_TORCH
    print(f"resume place50 {mode} from {len(folds)} folds", flush=True)
    for fi, test_spk in enumerate(unique):
        if fi < len(folds):
            continue
        started = time.perf_counter()
        seed = SEED0 + fi
        seed_all(seed)
        test_idx = np.flatnonzero(speakers == test_spk)
        pool = np.flatnonzero(speakers != test_spk)
        tr_idx, va_idx = split_inner(pool, speakers, 0.2, seed)
        apply_idx = np.concatenate([tr_idx, va_idx, test_idx])
        ac_n, fo_n, io_n = normalize(
            mode, acoustic, formants, intra, lengths, speakers, tr_idx, test_idx, apply_idx
        )
        model = Place50Encoder().to(device)
        opt = AdamW(model.parameters(), lr=LR, weight_decay=WD)
        scaler = torch.amp.GradScaler("cuda", enabled=True)
        weights = class_weights(y_place[tr_idx], 3)
        pack = lambda idx, mode=mode: ModePack(ac_n, fo_n, roi, io_n, lengths, y_place, idx, mode)
        loaders = {
            "tr": DataLoader(pack(tr_idx), BATCH, True, collate_fn=collate),
            "va": DataLoader(pack(va_idx), BATCH, False, collate_fn=collate),
            "te": DataLoader(pack(test_idx), BATCH, False, collate_fn=collate),
        }
        best_loss, best_state, stale, best_ep = np.inf, None, 0, 0
        for ep in range(1, EPOCHS + 1):
            run_epoch(model, loaders["tr"], opt, weights, device, True, scaler)
            va_loss, _, _ = run_epoch(model, loaders["va"], opt, weights, device, False)
            if va_loss < best_loss - 1e-6:
                best_loss, best_ep, stale = va_loss, ep, 0
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                stale += 1
                if stale >= PATIENCE:
                    break
        if best_state is None:
            raise SystemExit(f"{mode} fold {fi + 1} produced no validation loss")
        model.load_state_dict(best_state)
        _, yt, logits = run_epoch(model, loaders["te"], opt, weights, device, False)
        if not np.array_equal(y[test_idx], np.asarray(ref[fi]["y_true"], np.int64)):
            raise SystemExit(f"fold {fi + 1} pair labels differ from the frozen ledger")
        if not np.array_equal(yt, y_place[test_idx]):
            raise SystemExit(f"fold {fi + 1} prediction order mismatch")
        proba = softmax(logits)
        pred = proba.argmax(1)
        elapsed = time.perf_counter() - started
        print(
            f"place50 {mode} fold {fi + 1}/51 ep={best_ep} "
            f"acc={float(np.mean(yt == pred)):.4f} {elapsed:.1f}s",
            flush=True,
        )
        folds.append(
            {
                "fold": fi + 1,
                "seed": seed,
                "test_speaker": test_spk,
                "n_test": int(len(test_idx)),
                "selected_epoch": best_ep,
                "n_params": int(n_params),
                "y_true": yt.tolist(),
                "y_pred": pred.astype(int).tolist(),
                "proba": np.round(proba, 6).tolist(),
            }
        )
        destination.write_text(
            json.dumps(
                {
                    "mode": mode,
                    "label_set": "purified",
                    "outputs": list(PLACE_NAMES),
                    "n_params": int(n_params),
                    "environment": stamp,
                    "folds_completed": len(folds),
                    "folds": folds,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        del model
        torch.cuda.empty_cache()


def run_mouth(y_place: np.ndarray) -> None:
    import loso51_mouth_roi_3dcnn_arm as arm

    count = sum(p.numel() for p in arm.PlaceVisualModel().parameters())
    if count != 142_419:
        raise SystemExit(f"mouth parameter count {count}")
    arm.PURE_PLACE = y_place
    arm.OUT_SUMMARY = guard(OUT / "mouth3d_summary.json")
    install(arm, "main", "y_place = PLACE_OF_CLASS[y]", "y_place = PURE_PLACE")
    sys.argv = ["loso51_mouth_roi_3dcnn_arm.py", "--place-only", "--out", str(guard(OUT / "mouth3d.json"))]
    print("mouth 3d", flush=True)
    started = time.perf_counter()
    arm.main()
    print(f"mouth 3d done in {(time.perf_counter() - started) / 60:.1f} min", flush=True)


def run_landmarks(y_place: np.ndarray) -> None:
    import loso51_two_stage_arm as arm

    arm.PURE_PLACE = y_place
    arm.STAGE_JSON["place"] = guard(OUT / "landmarks.json")
    install(arm, "run_stage", "target = PLACE_OF_CLASS[y]", "target = PURE_PLACE")
    print("lip landmarks", flush=True)
    started = time.perf_counter()
    arm.run_stage("place", 0)
    print(f"landmarks done in {(time.perf_counter() - started) / 60:.1f} min", flush=True)


def run_crop96(iteration: int, y_place: np.ndarray) -> None:
    import loso51_place96_only_arm as arm

    count = arm.n_parameters()
    if count != 125_751:
        raise SystemExit(f"96x96 parameter count {count}")
    arm.PURE_PLACE = y_place
    arm.OUT = OUT
    if iteration == 1:
        arm.STTE_JSON = guard(OUT / "crop96_iter1.json")
        arm.SUMMARY_JSON = guard(OUT / "crop96_iter1_summary.json")
    install(arm, "train", "y = PLACE_OF_CLASS[y5]", "y = PURE_PLACE")
    install(arm, "summarize", "if n_alv != 308:", "if n_alv != 378:")
    print(f"96x96 iteration {iteration}", flush=True)
    started = time.perf_counter()
    arm.train(0, torch.device("cuda"), iteration)
    print(f"96x96 iteration {iteration} done in {(time.perf_counter() - started) / 60:.1f} min", flush=True)


def run_pooling(y_place: np.ndarray) -> None:
    import loso51_place96_repr_arm as arm

    count = arm.n_parameters()
    if count != 129_315:
        raise SystemExit(f"pooling parameter count {count}")
    arm.PURE_PLACE = y_place
    arm.STTE_JSON = guard(OUT / "crop96_pooling.json")
    arm.SUMMARY_JSON = guard(OUT / "crop96_pooling_summary.json")
    install(arm, "train", "y = PLACE_OF_CLASS[y5]", "y = PURE_PLACE")
    install(arm, "summarize", "if n_alv != 308:", "if n_alv != 378:")
    print("layer pooling", flush=True)
    started = time.perf_counter()
    arm.train(0, torch.device("cuda"))
    print(f"layer pooling done in {(time.perf_counter() - started) / 60:.1f} min", flush=True)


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


def paired(a, b, seed: int) -> dict:
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    delta = a - b
    sd = float(delta.std(ddof=1))
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(delta), size=(10_000, len(delta)))
    lo, hi = np.quantile(delta[draws].mean(axis=1), [0.025, 0.975])
    p = 1.0 if np.allclose(delta, 0) else float(wilcoxon(a, b, zero_method="wilcox", alternative="two-sided").pvalue)
    return {
        "mean_delta": float(delta.mean()),
        "cohens_d": float(delta.mean() / (sd + 1e-12)),
        "wilcoxon_p": p,
        "cluster_ci_95": [float(lo), float(hi)],
    }


def rows_from(path: Path, speakers: np.ndarray, y_place: np.ndarray) -> list:
    payload = json.loads(path.read_text(encoding="utf-8"))
    folds = payload["folds"]
    if len(folds) != 51:
        raise SystemExit(f"{path.name} has {len(folds)} folds")
    rows = []
    for fold in folds:
        idx = np.flatnonzero(speakers == fold["test_speaker"])
        if len(idx) != int(fold["n_test"]):
            raise SystemExit(f"{path.name} fold {fold['fold']} length mismatch")
        pred = np.asarray(fold["y_pred"], np.int64) if "y_pred" in fold else np.asarray(fold["proba"]).argmax(1)
        if len(pred) != len(idx):
            raise SystemExit(f"{path.name} prediction length mismatch")
        truth = y_place[idx]
        rows.append((str(fold["test_speaker"]), truth, pred))
    return rows


def score(groups: dict) -> None:
    sources = {
        "mouth3d": OUT / "mouth3d.json",
        "landmarks": OUT / "landmarks.json",
        "audio": OUT / "place50_audio.json",
        "mouth": OUT / "place50_mouth.json",
        "joint": OUT / "place50_joint.json",
        "crop96_iter1": OUT / "crop96_iter1.json",
        "crop96_iter2": OUT / "loso51_place96_iter2_STTE.json",
        "crop96_pooling": OUT / "crop96_pooling.json",
    }
    group_of = {
        "mouth3d": "mouth",
        "landmarks": "landmarks",
        "audio": "bidi",
        "mouth": "bidi",
        "joint": "bidi",
        "crop96_iter1": "crop96",
        "crop96_iter2": "crop96",
        "crop96_pooling": "crop96",
    }
    loaded = {
        name: rows_from(path, groups[group_of[name]][0], groups[group_of[name]][1])
        for name, path in sources.items()
    }
    speaker_order = [row[0] for row in loaded["joint"]]
    for name, rows in loaded.items():
        if [row[0] for row in rows] != speaker_order:
            raise SystemExit(f"{name} speaker order differs")
    always = [(spk, y, np.zeros_like(y)) for spk, y, _pred in loaded["joint"]]
    systems = {"always_labial": always, **loaded}
    report = {}
    for name, rows in systems.items():
        scores = [fold_scores(y, pred) for _spk, y, pred in rows]
        block = {}
        for key in ("macro_f1", "balanced_accuracy", "accuracy"):
            values = np.asarray([item[key] for item in scores], np.float64)
            block[key] = {"mean": float(values.mean()), "sd": float(values.std(ddof=1)), "folds": values.tolist()}
        truth = np.concatenate([row[1] for row in rows])
        pred = np.concatenate([row[2] for row in rows])
        confusion = np.zeros((3, 3), dtype=int)
        for true, guess in zip(truth, pred):
            confusion[int(true), int(guess)] += 1
        block["pooled"] = {
            "accuracy": float(np.mean(truth == pred)),
            "macro_f1": float(f1_score(truth, pred, average="macro", labels=[0, 1, 2], zero_division=0)),
            "per_bin_f1": {
                name: float(value)
                for name, value in zip(NAMES, f1_score(truth, pred, average=None, labels=[0, 1, 2], zero_division=0))
            },
            "alveolar_to_labial": int(np.sum((truth == 1) & (pred == 0))),
            "n_alveolar": int(np.sum(truth == 1)),
            "n_labial": int(np.sum(truth == 0)),
            "confusion": confusion.tolist(),
        }
        report[name] = block
    contrasts = {}
    for name in ("mouth3d", "landmarks", "audio", "mouth", "joint", "crop96_iter1", "crop96_iter2", "crop96_pooling"):
        contrasts[name] = {
            "minus_always": {
                key: paired(report[name][key]["folds"], report["always_labial"][key]["folds"], BOOT_SEED)
                for key in ("macro_f1", "balanced_accuracy", "accuracy")
            }
        }
    contrasts["joint_minus_audio"] = {
        key: paired(report["joint"][key]["folds"], report["audio"][key]["folds"], CROP_SEED)
        for key in ("macro_f1", "balanced_accuracy", "accuracy")
    }
    guard(OUT / "skor_tempat_murni.json").write_text(
        json.dumps({"label_set": "purified", "boot_seed": BOOT_SEED, "crop_seed": CROP_SEED, "systems": report, "contrasts": contrasts}, indent=2),
        encoding="utf-8",
    )
    for name in ("always_labial", "mouth3d", "landmarks", "audio", "mouth", "joint", "crop96_iter1", "crop96_iter2", "crop96_pooling"):
        row = report[name]
        print(
            f"{name} mean {row['accuracy']['mean']*100:.2f} sd {row['accuracy']['sd']*100:.2f} "
            f"F1 {row['macro_f1']['mean']:.3f} bal {row['balanced_accuracy']['mean']:.3f} "
            f"pool {row['pooled']['accuracy']*100:.2f} err {row['pooled']['alveolar_to_labial']}/{row['pooled']['n_alveolar']}",
            flush=True,
        )
    gain = contrasts["joint_minus_audio"]["accuracy"]
    print(
        f"joint-audio {gain['mean_delta']*100:.2f} p {gain['wilcoxon_p']:.4f} "
        f"ci {gain['cluster_ci_95'][0]*100:.2f} {gain['cluster_ci_95'][1]*100:.2f} "
        f"f1 {contrasts['joint_minus_audio']['macro_f1']['mean_delta']:.3f}",
        flush=True,
    )


def main() -> None:
    require_torch()
    source_sha, _letters, source_place = pure_labels(PRIOR / "features_mouth_roi_intraoral_50hz_loso51.npz")
    bidi_sha, _, _ = pure_labels(ARCHIVE)
    place50 = align(bidi_sha, source_sha, source_place)
    bidi = np.load(ARCHIVE, allow_pickle=True)
    if not np.array_equal(bidi["sha256"].astype(str), bidi_sha):
        raise SystemExit("bidi hash order drifted")
    archives = {
        "mouth": PRIOR / "features_mouth_roi_intraoral_50hz_loso51.npz",
        "landmarks": PRIOR / "features_cross_whisper_sync_t20_549d_loso51.npz",
        "crop96": PRIOR / "features_place96_50hz_loso51.npz",
    }
    aligned = {}
    speakers = {}
    for name, path in archives.items():
        sha, _letters, _place = pure_labels(path)
        archive = np.load(path, allow_pickle=True)
        aligned[name] = align(archive["sha256"].astype(str), source_sha, source_place)
        speakers[name] = archive["speakers"].astype(str)
        if not np.array_equal(aligned[name], align(sha, source_sha, source_place)):
            raise SystemExit(f"{name} alignment drifted")
    print(
        "purified labial/alveolar/labiodental",
        int((source_place == 0).sum()),
        int((source_place == 1).sum()),
        int((source_place == 2).sum()),
        flush=True,
    )
    for mode in ("audio", "mouth", "joint"):
        train_place50(mode, place50)
    run_mouth(aligned["mouth"])
    run_landmarks(aligned["landmarks"])
    run_crop96(1, aligned["crop96"])
    run_crop96(2, aligned["crop96"])
    run_pooling(aligned["crop96"])
    score(
        {
            "bidi": (bidi["speakers"].astype(str), place50),
            "mouth": (speakers["mouth"], aligned["mouth"]),
            "landmarks": (speakers["landmarks"], aligned["landmarks"]),
            "crop96": (speakers["crop96"], aligned["crop96"]),
        }
    )


if __name__ == "__main__":
    main()
