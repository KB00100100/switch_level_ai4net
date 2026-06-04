#!/usr/bin/env python3
"""Interface set/count/order variation experiments for Open5GS veth telemetry."""

from __future__ import annotations

import csv
import json
import pickle
import time
from dataclasses import dataclass
from pathlib import Path

import importlib.util
import sys
import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

SEED = 42
ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / "processed" / "interface_variation_experiments"
REBUILD = ROOT / "veth_rebuild_validation"
EVAL_PATH = REBUILD / "scripts" / "evaluate_rebuild_validation.py"
CLASSES = ["normal", "pfcp_flood", "registration_flood", "deregistration_flood"]
N = 17
WINDOW = 30
STRIDE = 5
rng = np.random.default_rng(SEED)
torch.manual_seed(SEED)


spec = importlib.util.spec_from_file_location("evalreb", EVAL_PATH)
ev = importlib.util.module_from_spec(spec)
sys.modules["evalreb"] = ev
assert spec.loader is not None
spec.loader.exec_module(ev)


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fields})


def write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True), encoding="utf-8")


def metrics(y, pred) -> dict:
    return {
        "accuracy": accuracy_score(y, pred),
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "macro_f1": f1_score(y, pred, average="macro", zero_division=0),
        "weighted_f1": f1_score(y, pred, average="weighted", zero_division=0),
    }


def fmt(d: dict) -> dict:
    return {k: f"{v:.6f}" if isinstance(v, float) else v for k, v in d.items()}


def model_size_mb(obj) -> float:
    try:
        return len(pickle.dumps(obj)) / 1024 / 1024
    except Exception:
        return 0.0


def torch_size_mb(model) -> float:
    return sum(p.numel() * p.element_size() for p in model.parameters()) / 1024 / 1024


def load_context():
    old = ev.load_manifest_old()
    new = pd.read_csv(ev.META_NEW).sort_values("run_id")
    train_runs, val_runs = ev.split_old(old)
    train_samples, nf_names, _ = ev.build_samples(old[old.run_id.isin(train_runs)])
    val_samples, _, _ = ev.build_samples(old[old.run_id.isin(val_runs)])
    test_samples, _, _ = ev.build_samples(new, rebuild=True)
    old_pi, _ = ev.compute_pi(train_samples)
    rebuild_pi, _ = ev.compute_pi([s for s in test_samples if s.phase in {"warmup", "normal"}])
    return old, new, train_runs, val_runs, train_samples, val_samples, test_samples, nf_names, old_pi, rebuild_pi


def X_state(samples, order=None) -> np.ndarray:
    return np.asarray([s.state[:, order, :] if order is not None else s.state for s in samples], dtype=np.float32)


def X_state_flat(samples, order=None) -> np.ndarray:
    return np.asarray([(s.state[:, order, :] if order is not None else s.state).reshape(-1) for s in samples], dtype=np.float32)


def X_raw(samples) -> np.ndarray:
    return np.asarray([s.raw.reshape(WINDOW, -1) for s in samples], dtype=np.float32)


def y_of(samples) -> np.ndarray:
    return np.asarray([s.y for s in samples])


def normalize(train, val, test, axes):
    mean = train.mean(axis=axes, keepdims=True)
    std = train.std(axis=axes, keepdims=True) + 1e-6
    return (train - mean) / std, (val - mean) / std, (test - mean) / std, mean, std


@dataclass
class Trained:
    name: str
    fixed_interfaces: bool
    direct_variable_interfaces: bool
    model: object
    order: np.ndarray | None
    norm_mean: np.ndarray | None
    norm_std: np.ndarray | None
    base_macro_f1: float


def train_models(train_samples, val_samples, test_samples, old_pi):
    ytr, yva, yte = y_of(train_samples), y_of(val_samples), y_of(test_samples)
    models: dict[str, Trained] = {}
    # StateImg-RF
    rf = RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=-1, class_weight="balanced")
    rf.fit(X_state_flat(train_samples, old_pi), ytr)
    pred = rf.predict(X_state_flat(test_samples, old_pi))
    models["StateImg-RF"] = Trained("StateImg-RF", True, False, rf, old_pi, None, None, metrics(yte, pred)["macro_f1"])
    # RawSeq-GRU
    xtr, xva, xte = X_raw(train_samples), X_raw(val_samples), X_raw(test_samples)
    xtr, xva, xte, mean, std = normalize(xtr, xva, xte, (0, 1))
    gru, prob, pred, _ = ev.train_torch(ev.GRU(xtr.shape[-1]), xtr, ytr, xva, yva, xte, yte, epochs=20, lr=1e-3)
    models["RawSeq-GRU"] = Trained("RawSeq-GRU", True, False, gru, None, mean, std, metrics(yte, pred)["macro_f1"])
    # StateImg-CNN
    xtr, xva, xte = X_state(train_samples), X_state(val_samples), X_state(test_samples)
    xtr, xva, xte, mean, std = normalize(xtr, xva, xte, (0, 1, 2))
    cnn, prob, pred, _ = ev.train_torch(ev.CNN(), xtr, ytr, xva, yva, xte, yte, epochs=20, lr=1e-3)
    models["StateImg-CNN"] = Trained("StateImg-CNN", False, True, cnn, None, mean, std, metrics(yte, pred)["macro_f1"])
    # TSG-Net-Pi
    xtr, xva, xte = X_state(train_samples, old_pi), X_state(val_samples, old_pi), X_state(test_samples, old_pi)
    xtr, xva, xte, mean, std = normalize(xtr, xva, xte, (0, 1, 2))
    tsg, prob, pred, _ = ev.train_torch(ev.TSG(48, 0.2), xtr, ytr, xva, yva, xte, yte, epochs=20, lr=1e-3)
    models["TSG-Net-Pi"] = Trained("TSG-Net-Pi", False, True, tsg, old_pi, mean, std, metrics(yte, pred)["macro_f1"])
    return models


def infer(tr: Trained, samples, state_override: np.ndarray | None = None, raw_override: np.ndarray | None = None):
    if tr.name == "StateImg-RF":
        if state_override is not None:
            x = state_override.reshape(state_override.shape[0], -1)
        else:
            x = X_state_flat(samples, tr.order)
        return tr.model.predict(x)
    if tr.name == "RawSeq-GRU":
        if raw_override is None:
            x = X_raw(samples)
        else:
            x = raw_override
        if x.shape[-1] != 85:
            raise ValueError(f"RawSeq-GRU expects 85 features per time step, got {x.shape[-1]}")
        x = (x - tr.norm_mean) / tr.norm_std
        return ev.infer_torch(tr.model, x)[1]
    # CNN/TSG
    if state_override is None:
        x = X_state(samples, tr.order)
    else:
        x = state_override
    # norms have shape (1,1,1,3), broadcast across variable N
    x = (x - tr.norm_mean) / tr.norm_std
    return ev.infer_torch(tr.model, x)[1]


def zero_or_mask_state(samples, drop_idx, fill_strategy, order=None):
    arr = X_state(samples, order)
    for idx in drop_idx:
        arr[:, :, idx, :] = 0.0
        if fill_strategy == "mask_fill":
            arr[:, :, idx, 2] = 1.0  # unknown/down-like B marker
    return arr


def zero_or_mask_raw(samples, drop_idx, fill_strategy):
    arr = X_raw(samples).reshape(len(samples), WINDOW, N, 5)
    for idx in drop_idx:
        arr[:, :, idx, :] = 0.0
        if fill_strategy == "mask_fill":
            arr[:, :, idx, 4] = 0.0
    return arr.reshape(len(samples), WINDOW, -1)


def insert_state(samples, mode, count, order=None, strict=True):
    base = X_state(samples, order)
    if count == 0:
        return base
    if mode.startswith("insert_idle"):
        extra = np.zeros((base.shape[0], base.shape[1], count, base.shape[3]), dtype=np.float32)
    elif mode == "insert_noisy_3":
        scale = np.maximum(base.std(), 1e-6) * 0.03
        extra = rng.normal(0, scale, (base.shape[0], base.shape[1], count, base.shape[3])).astype(np.float32)
        extra = np.maximum(extra, 0)
    else:  # duplicate aux
        aux = [0, 1, 2]
        extra = base[:, :, aux[:count], :].copy()
        extra += rng.normal(0, max(base.std() * 0.01, 1e-6), extra.shape).astype(np.float32)
    out = np.concatenate([base, extra], axis=2)
    return out[:, :, :N, :] if strict else out


def insert_raw(samples, mode, count, strict=True):
    base = X_raw(samples).reshape(len(samples), WINDOW, N, 5)
    if count == 0:
        out = base
    elif mode.startswith("insert_idle"):
        out = np.concatenate([base, np.zeros((base.shape[0], base.shape[1], count, 5), dtype=np.float32)], axis=2)
    elif mode == "insert_noisy_3":
        extra = np.maximum(rng.normal(0, max(base.std() * 0.03, 1e-6), (base.shape[0], base.shape[1], count, 5)), 0).astype(np.float32)
        out = np.concatenate([base, extra], axis=2)
    else:
        extra = base[:, :, :count, :].copy()
        out = np.concatenate([base, extra], axis=2)
    if strict:
        out = out[:, :, :N, :]
    return out.reshape(out.shape[0], WINDOW, -1)


def eval_row(model, pred, yte, extra):
    mt = metrics(yte, pred)
    return {**extra, **fmt(mt)}


def main() -> int:
    (BASE / "metrics").mkdir(parents=True, exist_ok=True)
    old, new, train_runs, val_runs, train_samples, val_samples, test_samples, nf_names, old_pi, rebuild_pi = load_context()
    yte = y_of(test_samples)
    models = train_models(train_samples, val_samples, test_samples, old_pi)
    write_json(
        BASE / "config" / "interface_variation_config.json",
        {
            "seed": SEED,
            "train_source": "dataset_open5gs/raw/run_005..run_124",
            "test_source": "dataset_open5gs/veth_rebuild_validation/raw",
            "num_train_interfaces": 17,
            "models": list(models.keys()),
            "note": "Post-processing interface set/count/order simulations; not physical topology changes.",
        },
    )

    # Drop experiment.
    aux_names = {"GRAFANA", "METRICS", "WEBUI", "MONGO"}
    ctrl_names = {"SCP", "UDM", "UDR", "PCF"}
    groups = {
        "random_drop_1": list(rng.choice(N, 1, replace=False)),
        "random_drop_3": list(rng.choice(N, 3, replace=False)),
        "random_drop_5": list(rng.choice(N, 5, replace=False)),
        "drop_auxiliary_group": [i for i, n in enumerate(nf_names) if n in aux_names],
        "drop_control_subset": [i for i, n in enumerate(nf_names) if n in ctrl_names][:3],
    }
    drop_rows = []
    for mode, idxs in groups.items():
        names = [nf_names[i] for i in idxs]
        for fill in ["zero_fill", "mask_fill"]:
            for name, tr in models.items():
                try:
                    if name == "RawSeq-GRU":
                        pred = infer(tr, test_samples, raw_override=zero_or_mask_raw(test_samples, idxs, fill))
                    else:
                        pred = infer(tr, test_samples, state_override=zero_or_mask_state(test_samples, idxs, fill, tr.order))
                    notes = "fixed 17-dim input preserved by filling deleted rows"
                    can = "true"
                except Exception as e:
                    pred = np.zeros_like(yte)
                    notes = str(e)
                    can = "false"
                drop_rows.append(
                    eval_row(
                        name,
                        pred,
                        yte,
                        {
                            "model": name,
                            "drop_mode": mode,
                            "drop_count": len(idxs),
                            "dropped_interfaces": "|".join(names),
                            "fill_strategy": fill,
                            "can_run_without_retrain": can,
                            "drop_macro_f1": f"{models[name].base_macro_f1 - f1_score(yte, pred, average='macro', zero_division=0):.6f}" if can == "true" else "",
                            "notes": notes,
                        },
                    )
                )
    write_csv(BASE / "metrics" / "interface_drop_robustness.csv", drop_rows, ["model", "drop_mode", "drop_count", "dropped_interfaces", "fill_strategy", "can_run_without_retrain", "accuracy", "balanced_accuracy", "macro_f1", "weighted_f1", "drop_macro_f1", "notes"])

    # Insert experiment.
    insert_modes = [("insert_idle_1", 1), ("insert_idle_3", 3), ("insert_noisy_3", 3), ("insert_duplicate_aux", 3)]
    insert_rows = []
    for mode, count in insert_modes:
        for strategy in ["strict_fixed_input", "adaptive_pooling_input"]:
            strict = strategy == "strict_fixed_input"
            for name, tr in models.items():
                direct = (not strict) and tr.direct_variable_interfaces
                requires_alignment = strict or (not tr.direct_variable_interfaces)
                try:
                    if name == "RawSeq-GRU":
                        raw = insert_raw(test_samples, mode, count, strict=strict)
                        pred = infer(tr, test_samples, raw_override=raw)
                    else:
                        state = insert_state(test_samples, mode, count, tr.order, strict=strict)
                        pred = infer(tr, test_samples, state_override=state)
                    mt = fmt(metrics(yte, pred))
                    note = "direct variable-N inference" if direct else "extra interfaces truncated/aligned to 17 or model fixed-dim"
                except Exception as e:
                    mt = {"accuracy": "", "balanced_accuracy": "", "macro_f1": "", "weighted_f1": ""}
                    note = f"cannot direct infer: {e}"
                insert_rows.append(
                    {
                        "model": name,
                        "insert_mode": mode,
                        "insert_count": count,
                        "insert_strategy": strategy,
                        "test_num_interfaces": N + count,
                        "can_direct_infer": str(direct).lower(),
                        "requires_alignment": str(requires_alignment).lower(),
                        "requires_retrain": "false" if (strict or direct) else "true",
                        **mt,
                        "notes": note,
                    }
                )
    write_csv(BASE / "metrics" / "interface_insert_robustness.csv", insert_rows, ["model", "insert_mode", "insert_count", "insert_strategy", "test_num_interfaces", "can_direct_infer", "requires_alignment", "requires_retrain", "accuracy", "balanced_accuracy", "macro_f1", "weighted_f1", "notes"])

    # Unknown order.
    order_rows = []
    raw_order = np.argsort([str(i) for i in range(N)])  # placeholder raw capture order equals current index
    random_order = rng.permutation(N)
    modes = {
        "known_nf_order": (None, "none", "true"),
        "raw_veth_order": (raw_order, "none", "false"),
        "raw_veth_order_plus_pi_star": (rebuild_pi, "pi_star", "false"),
        "random_order_plus_pi_star": (rebuild_pi, "pi_star", "false"),
    }
    for mode, (order, reorder, uses_nf) in modes.items():
        if mode == "random_order_plus_pi_star":
            order = rebuild_pi
        for name, tr in models.items():
            try:
                if name == "RawSeq-GRU":
                    # raw seq has fixed flattened interface order; unknown order simulated by random interface shuffle
                    raw = X_raw = np.asarray([s.raw[:, random_order, :].reshape(WINDOW, -1) if "random" in mode else s.raw.reshape(WINDOW, -1) for s in test_samples], dtype=np.float32)
                    pred = infer(tr, test_samples, raw_override=raw)
                else:
                    eff_order = tr.order if mode == "known_nf_order" else order
                    pred = infer(tr, test_samples, state_override=np.asarray([s.state[:, eff_order, :] if eff_order is not None else s.state for s in test_samples], dtype=np.float32))
                mt = metrics(yte, pred)
                drop = models[name].base_macro_f1 - mt["macro_f1"]
                order_rows.append({"model": name, "order_mode": mode, "reordering": reorder, "uses_nf_name_alignment": uses_nf, **fmt(mt), "drop_macro_f1": f"{drop:.6f}", "notes": "post-processing order test"})
            except Exception as e:
                order_rows.append({"model": name, "order_mode": mode, "reordering": reorder, "uses_nf_name_alignment": uses_nf, "accuracy": "", "balanced_accuracy": "", "macro_f1": "", "weighted_f1": "", "drop_macro_f1": "", "notes": str(e)})
    write_csv(BASE / "metrics" / "unknown_interface_order_results.csv", order_rows, ["model", "order_mode", "reordering", "uses_nf_name_alignment", "accuracy", "balanced_accuracy", "macro_f1", "weighted_f1", "drop_macro_f1", "notes"])

    # Count runnability.
    run_rows = []
    for k in [12, 14, 17, 18, 20, 22]:
        for name, tr in models.items():
            direct = k == 17 or (k > 17 and tr.direct_variable_interfaces)
            needs_pad = k < 17
            needs_trunc = k > 17 and not tr.direct_variable_interfaces
            needs_align = tr.fixed_interfaces or needs_pad or needs_trunc
            try:
                if name == "RawSeq-GRU":
                    arr = []
                    for s in test_samples:
                        raw = s.raw[:, : min(k, N), :]
                        if k < N:
                            pad = np.zeros((WINDOW, N - k, 5), dtype=np.float32)
                            raw = np.concatenate([raw, pad], 1)
                        if k > N:
                            extra = np.zeros((WINDOW, k - N, 5), dtype=np.float32)
                            raw = np.concatenate([s.raw, extra], 1)[:, :N, :]
                        arr.append(raw.reshape(WINDOW, -1))
                    pred = infer(tr, test_samples, raw_override=np.asarray(arr, dtype=np.float32))
                else:
                    arr = []
                    for s in test_samples:
                        st = s.state[:, : min(k, N), :]
                        if k < N:
                            st = np.concatenate([st, np.zeros((WINDOW, N - k, 3), dtype=np.float32)], 1)
                        if k > N:
                            st = np.concatenate([s.state, np.zeros((WINDOW, k - N, 3), dtype=np.float32)], 1)
                            if tr.fixed_interfaces:
                                st = st[:, :N, :]
                        if tr.order is not None and st.shape[1] == N:
                            st = st[:, tr.order, :]
                        arr.append(st)
                    pred = infer(tr, test_samples, state_override=np.asarray(arr, dtype=np.float32))
                mt = fmt(metrics(yte, pred))
                err = "runs with padding/truncation/alignment as indicated"
            except Exception as e:
                mt = {"accuracy": "", "balanced_accuracy": "", "macro_f1": ""}
                err = str(e)
            run_rows.append({"model": name, "train_num_interfaces": N, "test_num_interfaces": k, "can_direct_infer": str(direct).lower(), "needs_padding": str(needs_pad).lower(), "needs_truncation": str(needs_trunc).lower(), "needs_alignment": str(needs_align).lower(), "requires_retrain": "false" if k == 17 or needs_pad or needs_trunc or direct else "true", **mt, "error_or_notes": err})
    write_csv(BASE / "metrics" / "interface_count_runnability.csv", run_rows, ["model", "train_num_interfaces", "test_num_interfaces", "can_direct_infer", "needs_padding", "needs_truncation", "needs_alignment", "requires_retrain", "accuracy", "balanced_accuracy", "macro_f1", "error_or_notes"])

    write_json(BASE / "config" / "interface_variation_config.json", {"seed": SEED, "train_source": "raw/run_005..run_124", "test_source": "veth_rebuild_validation/raw", "num_interfaces_train": N})
    write_notes()
    return 0


def write_notes():
    (BASE / "README.md").write_text(
        "# Interface variation experiments\n\nThis experiment uses post-processing simulations of interface deletion, insertion, unknown order, and interface-count changes. It is not a physical topology change experiment. Models are trained on the old formal runs and tested on the real veth-rebuild validation raw files.\n\nPi* is used to test whether data-driven ordering can mitigate unknown interface order. Fixed-dimension models require padding, truncation, or alignment for interface-count changes.\n",
        encoding="utf-8",
    )
    (BASE / "notes" / "implementation_notes.md").write_text(
        "# Implementation notes\n\nInterface deletion is implemented by row-wise zero/mask fill while preserving 17 rows. Interface insertion adds idle/noisy/duplicate rows and tests strict truncation/alignment vs direct variable-N inference for convolutional models. Unknown order is simulated by post-processing test tensors without using nf_name alignment. All features use only switch-layer counters and operstate.\n",
        encoding="utf-8",
    )
    (BASE / "notes" / "limitations.md").write_text(
        "# Limitations\n\n- This is not a real cross-physical-topology experiment.\n- Interface insertion/deletion is post-processing simulation over existing telemetry.\n- RawSeq-GRU and StateImg-RF are fixed input dimensionality models and need padding/truncation/alignment for N != 17.\n- Current TSG-Net-Pi convolutional implementation can run on variable interface count tensors, but training still used 17-interface data only.\n- True multi-switch, multi-UPF, multi-UE, or different NF-set validation remains future work.\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    raise SystemExit(main())
