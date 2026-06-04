#!/usr/bin/env python3
"""Train and serialize final formal-experiment models.

This script reads raw/ and metadata/ without modifying them. It writes model
artifacts under processed/formal_experiments/models/.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


SEED = 42
ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "processed" / "formal_experiments" / "scripts" / "generate_missing_experiments.py"
OUT = ROOT / "processed" / "formal_experiments" / "models"


def load_generator_module():
    spec = importlib.util.spec_from_file_location("formal_generator", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules["formal_generator"] = module
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def metrics_dict(y_true, pred):
    return {
        "accuracy": float(accuracy_score(y_true, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, pred)),
        "macro_f1": float(f1_score(y_true, pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, pred, average="weighted", zero_division=0)),
    }


def sklearn_fit_save(name, model, x_train, y_train, x_test, y_test, feature_spec, extra_manifest):
    started = time.perf_counter()
    model.fit(x_train, y_train)
    train_ms = (time.perf_counter() - started) * 1000
    pred = model.predict(x_test)
    artifact = OUT / f"{name}.joblib"
    joblib.dump(model, artifact)
    return {
        "model_id": name,
        "artifact": str(artifact.relative_to(ROOT)),
        "framework": "sklearn",
        "model_class": type(model).__name__,
        "feature_spec": feature_spec,
        "train_ms": train_ms,
        **metrics_dict(y_test, pred),
        **extra_manifest,
    }


def torch_save(name, model, input_shape, normalization, metrics, feature_spec, extra_manifest):
    import torch

    artifact = OUT / f"{name}.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "model_class": type(model).__name__,
            "input_shape": input_shape,
            "normalization": normalization,
            "classes": gen.CLASSES,
            "seed": SEED,
            "feature_spec": feature_spec,
        },
        artifact,
    )
    return {
        "model_id": name,
        "artifact": str(artifact.relative_to(ROOT)),
        "framework": "pytorch",
        "model_class": type(model).__name__,
        "feature_spec": feature_spec,
        "input_shape": list(input_shape),
        **metrics,
        **extra_manifest,
    }


def state_tensor(sample_list, order=None):
    return np.asarray([s.state[:, order, :] if order is not None else s.state for s in sample_list], dtype=np.float32)


def normalize_channels(x_train, x_val, x_test):
    mean = x_train.mean(axis=(0, 1, 2), keepdims=True)
    std = x_train.std(axis=(0, 1, 2), keepdims=True) + 1e-6
    return (x_train - mean) / std, (x_val - mean) / std, (x_test - mean) / std, {"mean": mean.tolist(), "std": std.tolist()}


def normalize_sequence(x_train, x_val, x_test):
    mean = x_train.mean(axis=(0, 1), keepdims=True)
    std = x_train.std(axis=(0, 1), keepdims=True) + 1e-6
    return (x_train - mean) / std, (x_val - mean) / std, (x_test - mean) / std, {"mean": mean.tolist(), "std": std.tolist()}


def main() -> int:
    global gen
    gen = load_generator_module()
    if not gen.TORCH_AVAILABLE:
        raise SystemExit("PyTorch is required for serializing deep models")

    np.random.seed(SEED)
    gen.torch.manual_seed(SEED)
    gen.torch.set_num_threads(2)
    OUT.mkdir(parents=True, exist_ok=True)

    manifest = gen.load_manifest()
    train_runs, val_runs, test_runs = gen.run_level_split(manifest)
    samples, nf_names, veth_names = gen.build_windows(manifest)
    sim, q = gen.compute_interface_similarity(samples, train_runs)
    pi_star, fiedler = gen.spectral_order(sim)

    train_samples = [s for s in samples if s.run_id in train_runs]
    val_samples = [s for s in samples if s.run_id in val_runs]
    test_samples = [s for s in samples if s.run_id in test_runs]
    y_train = np.asarray([s.y for s in train_samples], dtype=np.int64)
    y_val = np.asarray([s.y for s in val_samples], dtype=np.int64)
    y_test = np.asarray([s.y for s in test_samples], dtype=np.int64)

    extra_manifest = {
        "seed": SEED,
        "window_sec": gen.WINDOW,
        "stride_sec": gen.STRIDE,
        "classes": gen.CLASSES,
        "train_runs": sorted(train_runs),
        "val_runs": sorted(val_runs),
        "test_runs": sorted(test_runs),
        "uses_tx_rx_up_only": True,
    }

    model_rows = []

    x_train = np.asarray([gen.hand_features_from_tensor(s.tensor) for s in train_samples], dtype=np.float32)
    x_test = np.asarray([gen.hand_features_from_tensor(s.tensor) for s in test_samples], dtype=np.float32)
    model_rows.append(
        sklearn_fit_save(
            "logistic_hand_stat",
            make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=SEED)),
            x_train,
            y_train,
            x_test,
            y_test,
            "hand_window_stats_tx_rx_up",
            extra_manifest,
        )
    )
    model_rows.append(
        sklearn_fit_save(
            "random_forest_hand_stat",
            RandomForestClassifier(n_estimators=160, random_state=SEED, n_jobs=-1, class_weight="balanced"),
            x_train,
            y_train,
            x_test,
            y_test,
            "hand_window_stats_tx_rx_up",
            extra_manifest,
        )
    )

    x_train_raw = np.asarray([gen.raw_flat(s) for s in train_samples], dtype=np.float32)
    x_test_raw = np.asarray([gen.raw_flat(s) for s in test_samples], dtype=np.float32)
    model_rows.append(
        sklearn_fit_save(
            "mlp_raw_timeseries",
            make_pipeline(
                StandardScaler(),
                MLPClassifier(hidden_layer_sizes=(96,), max_iter=250, random_state=SEED, early_stopping=True),
            ),
            x_train_raw,
            y_train,
            x_test_raw,
            y_test,
            "raw_delta_tx_rx_up_flat",
            extra_manifest,
        )
    )

    x_train_pi = np.asarray([gen.state_flat(s, pi_star, "RGB") for s in train_samples], dtype=np.float32)
    x_test_pi = np.asarray([gen.state_flat(s, pi_star, "RGB") for s in test_samples], dtype=np.float32)
    model_rows.append(
        sklearn_fit_save(
            "random_forest_state_pi_star",
            RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=-1, class_weight="balanced"),
            x_train_pi,
            y_train,
            x_test_pi,
            y_test,
            "state_RGB_pi_star_flat",
            extra_manifest,
        )
    )

    xtr_cnn, xva_cnn, xte_cnn, norm_cnn = normalize_channels(
        state_tensor(train_samples, None), state_tensor(val_samples, None), state_tensor(test_samples, None)
    )
    metrics, pred, prob, model, emb = gen.torch_fit_eval(
        gen.SimpleCNN(), xtr_cnn, y_train, xva_cnn, y_val, xte_cnn, y_test, epochs=14, batch_size=128
    )
    model_rows.append(torch_save("cnn_state_rgb", model, xtr_cnn.shape[1:], norm_cnn, metrics, "state_RGB_no_reorder", extra_manifest))

    xtr_pi, xva_pi, xte_pi, norm_pi = normalize_channels(
        state_tensor(train_samples, pi_star), state_tensor(val_samples, pi_star), state_tensor(test_samples, pi_star)
    )
    metrics, pred, prob, model, emb = gen.torch_fit_eval(
        gen.SimpleCNN(), xtr_pi, y_train, xva_pi, y_val, xte_pi, y_test, epochs=14, batch_size=128
    )
    model_rows.append(torch_save("cnn_state_rgb_pi_star", model, xtr_pi.shape[1:], norm_pi, metrics, "state_RGB_pi_star", extra_manifest))

    metrics, pred, prob, model, emb = gen.torch_fit_eval(
        gen.TemporalAttentionNet(num_interfaces=len(pi_star)),
        xtr_pi,
        y_train,
        xva_pi,
        y_val,
        xte_pi,
        y_test,
        epochs=14,
        batch_size=128,
    )
    model_rows.append(
        torch_save(
            "cnn_attention_state_rgb_pi_star",
            model,
            xtr_pi.shape[1:],
            norm_pi,
            metrics,
            "state_RGB_pi_star_temporal_attention",
            extra_manifest,
        )
    )

    xtr_gru = np.asarray([s.tensor[:, :, :3].reshape(gen.WINDOW, -1) for s in train_samples], dtype=np.float32)
    xva_gru = np.asarray([s.tensor[:, :, :3].reshape(gen.WINDOW, -1) for s in val_samples], dtype=np.float32)
    xte_gru = np.asarray([s.tensor[:, :, :3].reshape(gen.WINDOW, -1) for s in test_samples], dtype=np.float32)
    xtr_gru, xva_gru, xte_gru, norm_gru = normalize_sequence(xtr_gru, xva_gru, xte_gru)
    metrics, pred, prob, model, emb = gen.torch_fit_eval(
        gen.RawGRU(input_dim=xtr_gru.shape[-1]), xtr_gru, y_train, xva_gru, y_val, xte_gru, y_test, epochs=14, batch_size=128
    )
    model_rows.append(torch_save("gru_raw_timeseries", model, xtr_gru.shape[1:], norm_gru, metrics, "raw_delta_tx_rx_up_sequence", extra_manifest))

    preprocessing = {
        "seed": SEED,
        "window_sec": gen.WINDOW,
        "stride_sec": gen.STRIDE,
        "classes": gen.CLASSES,
        "nf_names": nf_names,
        "veth_names_reference": veth_names,
        "pi_star_order": pi_star.tolist(),
        "pi_star_nf_order": [nf_names[i] for i in pi_star],
        "pi_star_veth_reference_order": [veth_names[i] for i in pi_star],
        "fiedler_values": fiedler.tolist(),
        "similarity_matrix": sim.tolist(),
        "interface_descriptor_q": q.tolist(),
        "normalization": {
            "cnn_state_rgb": norm_cnn,
            "cnn_state_rgb_pi_star": norm_pi,
            "gru_raw_timeseries": norm_gru,
        },
        "splits": {
            "train_runs": sorted(train_runs),
            "val_runs": sorted(val_runs),
            "test_runs": sorted(test_runs),
        },
    }
    (OUT / "preprocessing.json").write_text(json.dumps(preprocessing, indent=2), encoding="utf-8")
    (OUT / "pi_star_order.json").write_text(
        json.dumps(
            {
                "ranked_indices": pi_star.tolist(),
                "nf_names": [nf_names[i] for i in pi_star],
                "veth_names_reference": [veth_names[i] for i in pi_star],
                "fiedler_values_ranked": [float(fiedler[i]) for i in pi_star],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (OUT / "model_manifest.json").write_text(json.dumps({"models": model_rows}, indent=2), encoding="utf-8")
    print(f"saved_models={len(model_rows)}")
    for row in model_rows:
        print(row["model_id"], row["artifact"], f"macro_f1={row['macro_f1']:.6f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
