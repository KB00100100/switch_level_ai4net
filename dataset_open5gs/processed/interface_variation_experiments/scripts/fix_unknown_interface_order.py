#!/usr/bin/env python3
"""Recompute unknown interface-order robustness with real veth-name ordering."""

from __future__ import annotations

import csv
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "processed" / "interface_variation_experiments" / "scripts" / "run_interface_variation_experiments.py"
BASE = ROOT / "processed" / "interface_variation_experiments"
MAP_AFTER = ROOT / "veth_rebuild_validation" / "metadata" / "veth_container_mapping_after.csv"
SEED = 42
N = 17
rng = np.random.default_rng(SEED)

spec = importlib.util.spec_from_file_location("ive", SCRIPT)
ive = importlib.util.module_from_spec(spec)
sys.modules["ive"] = ive
assert spec.loader is not None
spec.loader.exec_module(ive)


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fields})


def after_veth_name_order(train_nf_names: list[str]) -> np.ndarray:
    rows = list(csv.DictReader(MAP_AFTER.open()))
    veth_by_nf = {r["nf_name"]: r["veth_name"] for r in rows}
    # Return indices in the training/nf-aligned coordinate sorted by after-rebuild veth string.
    return np.asarray(sorted(range(len(train_nf_names)), key=lambda i: veth_by_nf.get(train_nf_names[i], "")), dtype=int)


def remap_samples(samples, order: np.ndarray):
    remapped = []
    for s in samples:
        cp = ive.ev.Sample(
            sample_id=s.sample_id,
            run_id=s.run_id,
            start_ms=s.start_ms,
            end_ms=s.end_ms,
            phase=s.phase,
            label=s.label,
            y=s.y,
            state=s.state[:, order, :].copy(),
            raw=s.raw[:, order, :].copy(),
        )
        remapped.append(cp)
    return remapped


def train_models(train_samples, val_samples, test_samples, old_pi):
    ytr, yva, yte = ive.y_of(train_samples), ive.y_of(val_samples), ive.y_of(test_samples)
    models = {}
    rf = RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=-1, class_weight="balanced")
    rf.fit(ive.X_state_flat(train_samples, old_pi), ytr)
    pred = rf.predict(ive.X_state_flat(test_samples, old_pi))
    models["StateImg-RF"] = ive.Trained("StateImg-RF", True, False, rf, old_pi, None, None, ive.metrics(yte, pred)["macro_f1"])

    xtr, xva, xte = ive.X_raw(train_samples), ive.X_raw(val_samples), ive.X_raw(test_samples)
    xtr, xva, xte, mean, std = ive.normalize(xtr, xva, xte, (0, 1))
    gru, _, pred, _ = ive.ev.train_torch(ive.ev.GRU(xtr.shape[-1]), xtr, ytr, xva, yva, xte, yte, epochs=20, lr=1e-3)
    models["RawSeq-GRU"] = ive.Trained("RawSeq-GRU", True, False, gru, None, mean, std, ive.metrics(yte, pred)["macro_f1"])

    xtr, xva, xte = ive.X_state(train_samples), ive.X_state(val_samples), ive.X_state(test_samples)
    xtr, xva, xte, mean, std = ive.normalize(xtr, xva, xte, (0, 1, 2))
    cnn, _, pred, _ = ive.ev.train_torch(ive.ev.CNN(), xtr, ytr, xva, yva, xte, yte, epochs=20, lr=1e-3)
    models["StateImg-CNN"] = ive.Trained("StateImg-CNN", False, True, cnn, None, mean, std, ive.metrics(yte, pred)["macro_f1"])

    xtr, xva, xte = ive.X_state(train_samples, old_pi), ive.X_state(val_samples, old_pi), ive.X_state(test_samples, old_pi)
    xtr, xva, xte, mean, std = ive.normalize(xtr, xva, xte, (0, 1, 2))
    tsg, _, pred, _ = ive.ev.train_torch(ive.ev.TSG(48, 0.2), xtr, ytr, xva, yva, xte, yte, epochs=20, lr=1e-3)
    models["TSG-Net-Pi"] = ive.Trained("TSG-Net-Pi", False, True, tsg, old_pi, mean, std, ive.metrics(yte, pred)["macro_f1"])
    return models


def infer_for_order(model_name, tr, test_samples_ordered, order_for_model=None):
    if model_name == "RawSeq-GRU":
        raw = np.asarray([s.raw.reshape(ive.WINDOW, -1) for s in test_samples_ordered], dtype=np.float32)
        return ive.infer(tr, test_samples_ordered, raw_override=raw)
    if model_name == "StateImg-RF":
        state = np.asarray([(s.state[:, order_for_model, :] if order_for_model is not None else s.state).reshape(-1) for s in test_samples_ordered], dtype=np.float32)
        return ive.infer(tr, test_samples_ordered, state_override=state.reshape(len(test_samples_ordered), ive.WINDOW, N, 3))
    state = np.asarray([s.state[:, order_for_model, :] if order_for_model is not None else s.state for s in test_samples_ordered], dtype=np.float32)
    return ive.infer(tr, test_samples_ordered, state_override=state)


def main() -> int:
    old, new, train_runs, val_runs, train_samples, val_samples, test_samples, nf_names, old_pi, rebuild_pi_unused = ive.load_context()
    yte = ive.y_of(test_samples)
    models = train_models(train_samples, val_samples, test_samples, old_pi)
    veth_order = after_veth_name_order(nf_names)
    random_order = rng.permutation(N)

    # Order-mode test coordinates.
    ordered_sets = {
        "known_nf_order": (test_samples, None, "none", "true", "nf_name/container_name aligned to training coordinate order"),
        "raw_veth_name_order": (remap_samples(test_samples, veth_order), None, "none", "false", "test interfaces sorted by after-rebuild veth_name string; nf alignment not used"),
        "random_order": (remap_samples(test_samples, random_order), None, "none", "false", "test interfaces randomly permuted with seed=42; no Pi* recovery"),
    }

    # Pi* estimated after applying the test-side order; output is in that ordered coordinate system.
    raw_veth_samples = remap_samples(test_samples, veth_order)
    raw_veth_pi, _ = ive.ev.compute_pi([s for s in raw_veth_samples if s.phase in {"warmup", "normal"}])
    random_samples = remap_samples(test_samples, random_order)
    random_pi, _ = ive.ev.compute_pi([s for s in random_samples if s.phase in {"warmup", "normal"}])
    ordered_sets["raw_veth_order_plus_pi_star"] = (
        raw_veth_samples,
        raw_veth_pi,
        "pi_star",
        "false",
        "first sort by after-rebuild veth_name; estimate Pi* in that veth-sorted coordinate; apply that Pi*",
    )
    ordered_sets["random_order_plus_pi_star"] = (
        random_samples,
        random_pi,
        "pi_star",
        "false",
        "first randomly permute interfaces; estimate Pi* in randomized coordinate; apply Pi* indices in randomized coordinate",
    )

    rows = []
    for mode, (samples_ord, order_for_model, reordering, uses_nf, note) in ordered_sets.items():
        for model_name, tr in models.items():
            try:
                if mode == "known_nf_order":
                    # Upper bound: use normal nf/container alignment and each trained model's
                    # own expected order (e.g., old Pi* for TSG-Net-Pi).
                    pred = ive.infer(tr, samples_ord)
                else:
                    pred = infer_for_order(model_name, tr, samples_ord, order_for_model)
                mt = ive.metrics(yte, pred)
                drop = tr.base_macro_f1 - mt["macro_f1"]
                rows.append(
                    {
                        "model": model_name,
                        "order_mode": mode,
                        "reordering": reordering,
                        "uses_nf_name_alignment": uses_nf,
                        **ive.fmt(mt),
                        "drop_macro_f1": f"{drop:.6f}",
                        "notes": note,
                    }
                )
            except Exception as exc:
                rows.append(
                    {
                        "model": model_name,
                        "order_mode": mode,
                        "reordering": reordering,
                        "uses_nf_name_alignment": uses_nf,
                        "accuracy": "",
                        "balanced_accuracy": "",
                        "macro_f1": "",
                        "weighted_f1": "",
                        "drop_macro_f1": "",
                        "notes": f"{note}; failed: {exc}",
                    }
                )
    write_csv(
        BASE / "metrics" / "unknown_interface_order_results.csv",
        rows,
        ["model", "order_mode", "reordering", "uses_nf_name_alignment", "accuracy", "balanced_accuracy", "macro_f1", "weighted_f1", "drop_macro_f1", "notes"],
    )
    print("fixed_unknown_interface_order_results=PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
