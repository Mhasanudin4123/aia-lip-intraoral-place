"""FiLM and gated-fusion sensitivities on the matched place encoder.

Equation (8) joins the acoustic and visual streams by a bias-free linear map
on their concatenation. These two arms replace that map and keep every other
choice: the same streams, the same 76,719-parameter budget, the same 51
leave-one-speaker-out folds, and the same seeds, inner splits, loss, and
early stopping. The audio arm already stored for Table 8 is the Equation (2)
comparator and is not retrained.

FiLM lets the visual stream scale and shift the acoustic stream. Its two
64-by-64 maps are initialized at zero, so the modulated state equals the
acoustic state at step 0. The gated arm mixes the two streams with a
feature-wise sigmoid gate. Its map keeps the default initialization of the
concatenation layer.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.optim import AdamW
from torch.utils.data import DataLoader

import latih_ablasi_seragam as base

OUT = base.ROOT / "hasil" / "fusi_kondisional"
AUDIO_LEDGER = base.OUT / "audio.json"
CONCAT_LEDGER = base.OUT / "joint.json"
OPERATORS = ("film", "gated")
FILM_SEED = 20261216
GATED_SEED = 20261217
D = 64


class _Trunk(base.Place50Encoder):
    def _acoustic(self, acoustic, formants):
        return self.audio_norm(
            self.audio_fuse(torch.cat([self.whisper_proj(acoustic), self.formant_proj(formants)], -1))
        )

    def _pool(self, h, mask):
        h = h + self.dw(h.transpose(1, 2)).transpose(1, 2)
        h = self.encoder(h, src_key_padding_mask=~mask)
        h = self.norm(h)
        w = mask.float().unsqueeze(-1)
        return self.head((h * w).sum(1) / w.sum(1).clamp_min(1.0))


class Place50FiLM(_Trunk):
    """Visual FiLM of the acoustic stream. Parameter count matches Equation (8)."""

    def __init__(self):
        super().__init__()
        self.fuse = nn.Linear(D, D, bias=False)
        self.film_beta = nn.Linear(D, D, bias=False)
        nn.init.zeros_(self.fuse.weight)
        nn.init.zeros_(self.film_beta.weight)

    def forward(self, acoustic, formants, roi, intra, mask):
        a = self._acoustic(acoustic, formants)
        v = self.visual(roi, intra)
        gamma = 1.0 + self.fuse(v)
        beta = self.film_beta(v)
        h = self.fuse_norm(gamma * a + beta)
        return self._pool(h, mask)


class Place50Gated(_Trunk):
    """Feature-wise gate between the acoustic and visual streams."""

    def forward(self, acoustic, formants, roi, intra, mask):
        a = self._acoustic(acoustic, formants)
        v = self.visual(roi, intra)
        gate = torch.sigmoid(self.fuse(torch.cat([a, v], -1)))
        h = self.fuse_norm(gate * a + (1.0 - gate) * v)
        return self._pool(h, mask)


BUILDERS = {"film": Place50FiLM, "gated": Place50Gated}


def assert_budget(name: str) -> int:
    model = BUILDERS[name]()
    n_params = sum(p.numel() for p in model.parameters())
    if n_params != base.LOCKED_PARAMS:
        raise SystemExit(f"{name} has {n_params} parameters, locked count is {base.LOCKED_PARAMS}")
    fusion = int(model.fuse.weight.numel())
    if hasattr(model, "film_beta"):
        fusion += int(model.film_beta.weight.numel())
    if fusion != 8192:
        raise SystemExit(f"{name} fusion uses {fusion} parameters, expected 8192")
    return n_params


def ledger_path(name: str) -> Path:
    return OUT / f"{name}.json"


def read_folds(name: str, stamp: dict) -> list:
    path = ledger_path(name)
    if not path.is_file():
        return []
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("environment", {}).get("torch") != stamp["torch"]:
        raise SystemExit(f"{path.name} was written with a different PyTorch and will not be resumed")
    if payload.get("environment", {}).get("feature_archive_sha256") != stamp["feature_archive_sha256"]:
        raise SystemExit(f"{path.name} does not match the feature archive")
    if payload.get("operator") != name:
        raise SystemExit(f"{path.name} operator mismatch")
    return payload.get("folds", [])


def write_folds(name: str, stamp: dict, folds: list, n_params: int) -> None:
    ledger_path(name).write_text(
        json.dumps(
            {
                "operator": name,
                "input": "(V, C, A)",
                "trained_from_scratch": True,
                "replaces": "Equation (8) concatenation map",
                "architecture": {"film": "Place50FiLM", "gated": "Place50Gated"}[name],
                "n_params": int(n_params),
                "fusion_params": 8192,
                "bias_free": True,
                "film_init": "zero" if name == "film" else None,
                "outputs": list(base.PLACE_NAMES),
                "environment": stamp,
                "folds_completed": len(folds),
                "folds": folds,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def train_operator(name: str, max_folds: int, stamp: dict) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise SystemExit("refusing to train the fusion sensitivity on CPU")
    n_params = assert_budget(name)
    acoustic, formants, roi, intra, lengths, speakers, labels, y, y_place = base.load_arrays()
    ref = json.loads(Path(base.REFERENCE).read_text(encoding="utf-8"))["models"]["STTE-k3"]["folds"]
    unique = [str(s) for s in sorted(np.unique(speakers))]
    if max_folds:
        unique = unique[:max_folds]
    if unique != [f["test_speaker"] for f in ref[: len(unique)]]:
        raise SystemExit("speaker order mismatch")
    folds = read_folds(name, stamp)
    if len(folds) > len(unique):
        raise SystemExit(f"{name} ledger has more folds than this run")
    print(f"resume {name} from {len(folds)} folds on {device}", flush=True)
    builder = BUILDERS[name]
    for fi, test_spk in enumerate(unique):
        if fi < len(folds):
            continue
        started = time.perf_counter()
        seed = base.SEED0 + fi
        base.seed_all(seed)
        test_idx = np.flatnonzero(speakers == test_spk)
        pool = np.flatnonzero(speakers != test_spk)
        tr_idx, va_idx = base.split_inner(pool, speakers, 0.2, seed)
        apply_idx = np.concatenate([tr_idx, va_idx, test_idx])
        ac_n, fo_n, io_n = base.normalize(
            "joint", acoustic, formants, intra, lengths, speakers, tr_idx, test_idx, apply_idx
        )
        model = builder().to(device)
        opt = AdamW(model.parameters(), lr=base.LR, weight_decay=base.WD)
        scaler = torch.amp.GradScaler("cuda", enabled=True)
        w = base.class_weights(y_place[tr_idx], 3)
        pack = lambda idx: base.ModePack(ac_n, fo_n, roi, io_n, lengths, y_place, idx, "joint")
        loaders = {
            "tr": DataLoader(pack(tr_idx), base.BATCH, True, collate_fn=base.collate),
            "va": DataLoader(pack(va_idx), base.BATCH, False, collate_fn=base.collate),
            "te": DataLoader(pack(test_idx), base.BATCH, False, collate_fn=base.collate),
        }
        best_loss, best_state, stale, best_ep = np.inf, None, 0, 0
        for ep in range(1, base.EPOCHS + 1):
            base.run_epoch(model, loaders["tr"], opt, w, device, True, scaler)
            va_loss, _, _ = base.run_epoch(model, loaders["va"], opt, w, device, False)
            if va_loss < best_loss - 1e-6:
                best_loss, best_ep, stale = va_loss, ep, 0
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                stale += 1
                if stale >= base.PATIENCE:
                    break
        if best_state is None:
            raise SystemExit(f"{name} fold {fi + 1} produced no validation loss")
        model.load_state_dict(best_state)
        _, yt, logits = base.run_epoch(model, loaders["te"], opt, w, device, False)
        proba = base.softmax(logits)
        if not np.array_equal(y[test_idx], np.asarray(ref[fi]["y_true"], np.int64)):
            raise SystemExit(f"fold {fi + 1} label mismatch vs nested ledger")
        if not np.array_equal(yt, y_place[test_idx]):
            raise SystemExit(f"fold {fi + 1} prediction order mismatch")
        metrics = base.fold_metrics(y[test_idx], proba)
        elapsed = time.perf_counter() - started
        print(
            f"{name} fold {fi + 1}/{len(unique)} seed={seed} ep={best_ep} "
            f"acc={metrics['place_accuracy']:.4f} f1={metrics['macro_f1']:.4f} "
            f"alv2lab={metrics['alveolar_to_labial']}/{metrics['n_alveolar']} "
            f"{elapsed:.1f}s",
            flush=True,
        )
        folds.append(
            {
                "fold": fi + 1,
                "seed": int(seed),
                "test_speaker": test_spk,
                "n_test": metrics["n_test"],
                "n_train": int(len(tr_idx)),
                "n_inner_validation": int(len(va_idx)),
                "selected_epoch": int(best_ep),
                "n_params": int(n_params),
                "place_accuracy": metrics["place_accuracy"],
                "macro_f1": metrics["macro_f1"],
                "alveolar_to_labial": metrics["alveolar_to_labial"],
                "n_alveolar": metrics["n_alveolar"],
                "y_true": y[test_idx].tolist(),
                "proba": np.round(proba, 6).tolist(),
            }
        )
        write_folds(name, stamp, folds, n_params)
        del model
        torch.cuda.empty_cache()


def load_arm(path: Path, expected: int | None = None):
    payload = json.loads(path.read_text(encoding="utf-8"))
    if expected is not None and payload["folds_completed"] != expected:
        raise SystemExit(f"{path.name} has {payload['folds_completed']} folds, expected {expected}")
    y_true, y_pred = base.predictions(payload)
    arm = base.arm_summary(path.stem, payload["folds"], y_true, y_pred)
    return payload, arm


def paper_row(block: dict, kind: str) -> dict:
    if kind == "accuracy":
        return {
            "points": round(float(block["mean_delta"]) * 100, 2),
            "d": round(float(block["cohens_d"]), 2),
            "p": round(float(block["wilcoxon_p"]), 3),
            "ci_points": [round(float(x) * 100, 2) for x in block["cluster_ci_95"]],
        }
    if kind == "f1":
        return {
            "mean_delta": round(float(block["mean_delta"]), 3),
            "d": round(float(block["cohens_d"]), 2),
            "p": round(float(block["wilcoxon_p"]), 3),
            "ci": [round(float(x), 3) for x in block["cluster_ci_95"]],
        }
    return {
        "mean_delta": round(float(block["mean_delta"]), 2),
        "d": round(float(block["cohens_d"]), 2),
        "p": round(float(block["wilcoxon_p"]), 3),
        "ci": [round(float(x), 2) for x in block["cluster_ci_95"]],
    }


def compare(stamp: dict) -> None:
    _, audio = load_arm(AUDIO_LEDGER, 51)
    _, concat = load_arm(CONCAT_LEDGER, 51)
    if audio["test_speaker"] != concat["test_speaker"]:
        raise SystemExit("stored audio and concatenation folds are not paired")
    seeds = {"film": FILM_SEED, "gated": GATED_SEED}
    operators = {}
    for name in OPERATORS:
        payload, arm = load_arm(ledger_path(name), 51)
        if arm["test_speaker"] != audio["test_speaker"]:
            raise SystemExit(f"{name} speaker order does not match the audio arm")
        if payload["n_params"] != base.LOCKED_PARAMS:
            raise SystemExit(f"{name} parameter count drifted")
        versus_audio = base.contrast_block({"op": arm, "audio": audio}, "op", "audio", seeds[name])
        versus_concat = base.contrast_block({"op": arm, "concat": concat}, "op", "concat", seeds[name])
        passed = bool(
            versus_audio["speaker_equal_accuracy"]["ci_entirely_above_zero"]
            and versus_audio["macro_f1"]["mean_delta"] >= base.F1_GAIN_MIN
        )
        operators[name] = {
            "arm": base.public_arm(arm),
            "versus_audio": versus_audio,
            "versus_concatenation": versus_concat,
            "equation_2_passed": passed,
            "boot_seed": seeds[name],
            "paper": {
                "fold_mean_pct": round(arm["speaker_equal_accuracy"] * 100, 2),
                "sd_pct": round(arm["speaker_equal_accuracy_sd"] * 100, 2),
                "pooled_pct": round(arm["pooled_accuracy"] * 100, 2),
                "fold_macro_f1": round(arm["speaker_equal_macro_f1"], 3),
                "alveolar_to_labial": f"{arm['alveolar_to_labial']}/{arm['alveolar_n']}",
                "versus_audio": {
                    "accuracy": paper_row(versus_audio["speaker_equal_accuracy"], "accuracy"),
                    "macro_f1": paper_row(versus_audio["macro_f1"], "f1"),
                    "alveolar_to_labial": paper_row(versus_audio["alveolar_to_labial"], "count"),
                },
                "versus_concatenation": {
                    "accuracy": paper_row(versus_concat["speaker_equal_accuracy"], "accuracy"),
                },
            },
        }
    summary = {
        "analysis": "film_and_gated_fusion_on_matched_encoder",
        "protocol": "51-fold leave-one-speaker-out, seeds 42 + fold index, Equation (2)",
        "audio_comparator": str(AUDIO_LEDGER),
        "concatenation_comparator": str(CONCAT_LEDGER),
        "n_params": base.LOCKED_PARAMS,
        "fusion_params": 8192,
        "environment": stamp,
        "operators": operators,
    }
    (OUT / "ringkasan.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    brief = {
        name: {
            "equation_2_passed": operators[name]["equation_2_passed"],
            "paper": operators[name]["paper"],
        }
        for name in OPERATORS
    }
    print(json.dumps(brief, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", choices=("film", "gated", "all"), default="all")
    parser.add_argument("--max-folds", type=int, default=0)
    parser.add_argument("--compare-only", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    stamp = base.environment()
    (OUT / "lingkungan.json").write_text(json.dumps(stamp, indent=2), encoding="utf-8")
    for name in OPERATORS:
        assert_budget(name)
    if not args.compare_only:
        names = OPERATORS if args.arm == "all" else (args.arm,)
        for name in names:
            train_operator(name, args.max_folds, stamp)
    if args.compare_only or (args.arm == "all" and not args.max_folds):
        compare(stamp)


if __name__ == "__main__":
    main()
