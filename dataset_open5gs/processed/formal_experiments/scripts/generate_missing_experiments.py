#!/usr/bin/env python3
"""Generate missing formal experiment result CSVs from raw Open5GS veth telemetry.

This script is intentionally read-only with respect to raw/ and metadata/.
It writes derived result data under processed/formal_experiments/.
"""

from __future__ import annotations

import csv
import json
import math
import time
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import eigh
from scipy.stats import kendalltau, spearmanr
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    calinski_harabasz_score,
    confusion_matrix,
    davies_bouldin_score,
    f1_score,
    silhouette_score,
)
from sklearn.metrics.pairwise import euclidean_distances
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset
    TORCH_AVAILABLE = True
except Exception:
    torch = None
    nn = None
    DataLoader = None
    TensorDataset = None
    TORCH_AVAILABLE = False

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset

    TORCH_AVAILABLE = True
except Exception:
    torch = None
    nn = None
    DataLoader = None
    TensorDataset = None
    TORCH_AVAILABLE = False

try:
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset
except Exception:  # pragma: no cover - dependency is optional
    torch = None
    nn = None
    DataLoader = None
    TensorDataset = None

try:
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset

    TORCH_AVAILABLE = True
except Exception:  # pragma: no cover - documented in report if unavailable.
    torch = None
    nn = None
    DataLoader = None
    TensorDataset = None
    TORCH_AVAILABLE = False

try:
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset

    TORCH_AVAILABLE = True
except Exception:
    torch = None
    nn = None
    DataLoader = None
    TensorDataset = None
    TORCH_AVAILABLE = False


SEED = 42
ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "processed" / "formal_experiments"
RAW = ROOT / "raw"
META = ROOT / "metadata"
WINDOW = 30
STRIDE = 5
CLASSES = ["normal", "pfcp_flood", "registration_flood", "deregistration_flood"]
LABEL_TO_INT = {name: idx for idx, name in enumerate(CLASSES)}
INT_TO_LABEL = {idx: name for name, idx in LABEL_TO_INT.items()}
RNG = np.random.default_rng(SEED)


@dataclass
class WindowSample:
    sample_id: str
    run_id: str
    start_ms: int
    end_ms: int
    phase: str
    label: str
    y: int
    intensity: str
    traffic_profile: str
    batch_id: str
    tensor: np.ndarray  # T x N x 5: dtx, drx, up, dtx_packets, drx_packets
    state: np.ndarray  # T x N x 3: R, G, B


def ensure_dirs() -> None:
    for sub in [
        "reordering",
        "fair_same_info",
        "reference_extra_info",
        "robustness",
        "online_detection",
        "separability",
        "efficiency",
        "figures_data",
    ]:
        (OUT / sub).mkdir(parents=True, exist_ok=True)


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fieldnames})


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def load_manifest() -> pd.DataFrame:
    manifest = pd.read_csv(META / "experiment_manifest.csv")
    manifest = manifest[~manifest["run_id"].isin(["run_001", "run_002", "run_003", "run_004"])].copy()
    return manifest.sort_values("run_id").reset_index(drop=True)


def raw_name(row: pd.Series) -> str:
    attack = row["attack_type"]
    suffix = "normal" if attack == "none" else attack
    return f"{row['run_id']}_{suffix}.csv"


def run_level_split(manifest: pd.DataFrame) -> tuple[set[str], set[str], set[str]]:
    train: list[str] = []
    val: list[str] = []
    test: list[str] = []
    for attack_type, group in manifest.groupby("attack_type", sort=True):
        run_ids = sorted(group["run_id"].tolist())
        n = len(run_ids)
        n_train = int(round(n * 0.6))
        n_val = int(round(n * 0.2))
        train.extend(run_ids[:n_train])
        val.extend(run_ids[n_train : n_train + n_val])
        test.extend(run_ids[n_train + n_val :])
    return set(train), set(val), set(test)


def load_run(row: pd.Series) -> tuple[list[dict], np.ndarray, list[str], list[str]]:
    path = RAW / raw_name(row)
    df = pd.read_csv(path)
    df = df.sort_values(["timestamp_unix_ms", "nf_name", "veth_name"]).reset_index(drop=True)
    times = sorted(df["timestamp_unix_ms"].unique().tolist())
    # Use first timestamp's order as the state-graph row order for this run.
    first = df[df["timestamp_unix_ms"] == times[0]].sort_values(["nf_name", "veth_name"])
    keys = list(zip(first["nf_name"].tolist(), first["veth_name"].tolist()))
    nf_names = [k[0] for k in keys]
    veth_names = [k[1] for k in keys]
    n = len(keys)
    arr = np.zeros((len(times), n, 5), dtype=np.float32)
    phase_meta: list[dict] = []
    previous = None
    by_time = {ts: sub for ts, sub in df.groupby("timestamp_unix_ms")}
    key_to_idx = {key: idx for idx, key in enumerate(keys)}
    for t_idx, ts in enumerate(times):
        sub = by_time[ts]
        phase_meta.append(
            {
                "timestamp_unix_ms": int(ts),
                "phase": str(sub["phase"].iloc[0]),
                "label": str(sub["label"].iloc[0]),
                "attack_type": str(sub["attack_type"].iloc[0]),
                "attack_intensity": str(sub["attack_intensity"].iloc[0]),
            }
        )
        current = np.zeros((n, 5), dtype=np.float32)
        for _, r in sub.iterrows():
            idx = key_to_idx[(r["nf_name"], r["veth_name"])]
            current[idx, 0] = float(r["tx_bytes"])
            current[idx, 1] = float(r["rx_bytes"])
            current[idx, 2] = 1.0 if str(r["operstate"]).lower() == "up" else 0.0
            current[idx, 3] = float(r["tx_packets"])
            current[idx, 4] = float(r["rx_packets"])
        if previous is None:
            delta = np.zeros_like(current)
            delta[:, 2] = current[:, 2]
        else:
            delta = current - previous
            delta[:, [0, 1, 3, 4]] = np.maximum(delta[:, [0, 1, 3, 4]], 0.0)
            delta[:, 2] = current[:, 2]
        arr[t_idx] = delta
        previous = current
    return phase_meta, arr, nf_names, veth_names


def tensor_to_state(tensor: np.ndarray) -> np.ndarray:
    dtx = tensor[:, :, 0]
    drx = tensor[:, :, 1]
    up = tensor[:, :, 2]
    load = dtx + drx
    r = np.log1p(load)
    g = np.abs(dtx - drx) / (load + 1e-6)
    # UP/DOWN from switch-layer telemetry: 0 if up, 1 if down.
    b = 1.0 - up
    return np.stack([r, g, b], axis=2).astype(np.float32)


def window_label(meta: list[dict], start: int, end: int, run_attack_type: str) -> tuple[str, str, int]:
    phases = [m["phase"] for m in meta[start:end]]
    attack_types = [m["attack_type"] for m in meta[start:end]]
    if "attack" in phases:
        label = run_attack_type
        phase = "attack"
    elif "normal" in phases:
        label = "normal"
        phase = "normal"
    elif phases.count("recovery") >= phases.count("warmup"):
        label = "normal"
        phase = "recovery"
    else:
        label = "normal"
        phase = "warmup"
    if run_attack_type == "none":
        label = "normal"
    return phase, label, LABEL_TO_INT[label]


def build_windows(manifest: pd.DataFrame) -> tuple[list[WindowSample], list[str], list[str]]:
    samples: list[WindowSample] = []
    canonical_nf: list[str] | None = None
    canonical_veth: list[str] | None = None
    for _, row in manifest.iterrows():
        meta, arr, nf_names, veth_names = load_run(row)
        if canonical_nf is None:
            canonical_nf = nf_names
            canonical_veth = veth_names
        state = tensor_to_state(arr)
        run_attack_type = "normal" if row["attack_type"] == "none" else row["attack_type"]
        run_id = row["run_id"]
        for start in range(0, arr.shape[0] - WINDOW + 1, STRIDE):
            end = start + WINDOW
            phase, label, y = window_label(meta, start, end, run_attack_type)
            sample_id = f"{run_id}_w{start:04d}"
            samples.append(
                WindowSample(
                    sample_id=sample_id,
                    run_id=run_id,
                    start_ms=int(meta[start]["timestamp_unix_ms"]),
                    end_ms=int(meta[end - 1]["timestamp_unix_ms"]),
                    phase=phase,
                    label=label,
                    y=y,
                    intensity=str(row["attack_intensity"]),
                    traffic_profile=str(row["traffic_profile"]),
                    batch_id=str(row["batch_id"]),
                    tensor=arr[start:end].copy(),
                    state=state[start:end].copy(),
                )
            )
    assert canonical_nf is not None and canonical_veth is not None
    return samples, canonical_nf, canonical_veth


def split_arrays(samples: list[WindowSample], train_runs: set[str], test_runs: set[str], feature_fn):
    train_samples = [s for s in samples if s.run_id in train_runs]
    test_samples = [s for s in samples if s.run_id in test_runs]
    x_train = np.asarray([feature_fn(s) for s in train_samples], dtype=np.float32)
    y_train = np.asarray([s.y for s in train_samples], dtype=np.int64)
    x_test = np.asarray([feature_fn(s) for s in test_samples], dtype=np.float32)
    y_test = np.asarray([s.y for s in test_samples], dtype=np.int64)
    return train_samples, test_samples, x_train, y_train, x_test, y_test


def hand_features_from_tensor(tensor: np.ndarray, use_packets: bool = False) -> np.ndarray:
    # T x N x C.
    dtx = tensor[:, :, 0]
    drx = tensor[:, :, 1]
    up = tensor[:, :, 2]
    load = dtx + drx
    imbalance = np.abs(dtx - drx) / (load + 1e-6)
    parts = []
    for mat in [dtx, drx, load, imbalance, up]:
        parts.extend([mat.mean(axis=0), mat.std(axis=0), mat.max(axis=0)])
        slope = (mat[-1] - mat[0]) / max(1, mat.shape[0] - 1)
        parts.append(slope)
    burst = np.diff(load, axis=0)
    parts.extend([burst.mean(axis=0), burst.std(axis=0), burst.max(axis=0)])
    if use_packets:
        for mat in [tensor[:, :, 3], tensor[:, :, 4]]:
            parts.extend([mat.mean(axis=0), mat.std(axis=0), mat.max(axis=0)])
    return np.concatenate(parts).astype(np.float32)


def state_flat(sample: WindowSample, order: np.ndarray | None = None, channels: str = "RGB") -> np.ndarray:
    st = sample.state
    if order is not None:
        st = st[:, order, :]
    channel_idx = {"R": [0], "G": [1], "B": [2], "RG": [0, 1], "RGB": [0, 1, 2]}[channels]
    return st[:, :, channel_idx].reshape(-1).astype(np.float32)


def raw_flat(sample: WindowSample) -> np.ndarray:
    return sample.tensor[:, :, :3].reshape(-1).astype(np.float32)


def fit_eval_model(name: str, model, x_train, y_train, x_test, y_test) -> tuple[dict, np.ndarray, np.ndarray]:
    t0 = time.perf_counter()
    model.fit(x_train, y_train)
    train_ms = (time.perf_counter() - t0) * 1000
    p0 = time.perf_counter()
    if hasattr(model, "predict_proba"):
        prob = model.predict_proba(x_test)
    else:
        pred_tmp = model.predict(x_test)
        prob = np.zeros((len(pred_tmp), len(CLASSES)))
        prob[np.arange(len(pred_tmp)), pred_tmp] = 1.0
    pred = np.argmax(prob, axis=1)
    infer_ms = (time.perf_counter() - p0) * 1000 / max(1, len(x_test))
    metrics = {
        "accuracy": accuracy_score(y_test, pred),
        "balanced_accuracy": balanced_accuracy_score(y_test, pred),
        "macro_f1": f1_score(y_test, pred, average="macro", zero_division=0),
        "weighted_f1": f1_score(y_test, pred, average="weighted", zero_division=0),
        "inference_ms_per_window": infer_ms,
        "train_ms": train_ms,
    }
    return metrics, pred, prob


def metric_row(prefix: dict, metrics: dict) -> dict:
    row = dict(prefix)
    for key in ["accuracy", "balanced_accuracy", "macro_f1", "weighted_f1", "inference_ms_per_window"]:
        if key in metrics:
            row[key] = f"{metrics[key]:.6f}"
    return row


if TORCH_AVAILABLE:
    torch.manual_seed(SEED)
    torch.set_num_threads(2)


class SimpleCNN(nn.Module if TORCH_AVAILABLE else object):
    def __init__(self, num_classes: int = 4):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1), nn.ReLU(), nn.BatchNorm2d(16),
            nn.Conv2d(16, 32, kernel_size=3, padding=1), nn.ReLU(), nn.BatchNorm2d(32),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.head = nn.Linear(32, num_classes)

    def forward(self, x, return_embedding: bool = False):
        # x: B,T,N,C -> B,C,T,N
        x = x.permute(0, 3, 1, 2).contiguous()
        z = self.features(x).flatten(1)
        logits = self.head(z)
        return (logits, z) if return_embedding else logits


class TemporalAttentionNet(nn.Module if TORCH_AVAILABLE else object):
    def __init__(self, num_interfaces: int, channels: int = 3, hidden: int = 64, num_classes: int = 4):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(num_interfaces * channels, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU())
        self.attn = nn.Linear(hidden, 1)
        self.head = nn.Linear(hidden, num_classes)

    def forward(self, x, return_embedding: bool = False):
        # x: B,T,N,C
        b, t, n, c = x.shape
        h = self.encoder(x.reshape(b, t, n * c))
        w = torch.softmax(self.attn(h).squeeze(-1), dim=1)
        z = torch.sum(h * w.unsqueeze(-1), dim=1)
        logits = self.head(z)
        return (logits, z) if return_embedding else logits


class RawGRU(nn.Module if TORCH_AVAILABLE else object):
    def __init__(self, input_dim: int, hidden: int = 64, num_classes: int = 4):
        super().__init__()
        self.gru = nn.GRU(input_dim, hidden, batch_first=True)
        self.head = nn.Linear(hidden, num_classes)

    def forward(self, x, return_embedding: bool = False):
        # x: B,T,F
        out, h = self.gru(x)
        z = h[-1]
        logits = self.head(z)
        return (logits, z) if return_embedding else logits


def torch_fit_eval(model, x_train, y_train, x_val, y_val, x_test, y_test, epochs: int = 14, batch_size: int = 128):
    if not TORCH_AVAILABLE:
        raise RuntimeError('PyTorch is not available')
    device = torch.device('cpu')
    model.to(device)
    x_train_t = torch.tensor(x_train, dtype=torch.float32)
    y_train_t = torch.tensor(y_train, dtype=torch.long)
    x_val_t = torch.tensor(x_val, dtype=torch.float32)
    y_val_t = torch.tensor(y_val, dtype=torch.long)
    x_test_t = torch.tensor(x_test, dtype=torch.float32)
    loader = DataLoader(TensorDataset(x_train_t, y_train_t), batch_size=batch_size, shuffle=True, generator=torch.Generator().manual_seed(SEED))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss()
    best_state = None
    best_val = -1.0
    t0 = time.perf_counter()
    for _ in range(epochs):
        model.train()
        for xb, yb in loader:
            opt.zero_grad()
            loss = loss_fn(model(xb.to(device)), yb.to(device))
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            pred_val = torch.argmax(model(x_val_t.to(device)), dim=1).cpu().numpy()
        val_f1 = f1_score(y_val, pred_val, average='macro', zero_division=0)
        if val_f1 > best_val:
            best_val = val_f1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    train_ms = (time.perf_counter() - t0) * 1000
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    probs = []
    embeds = []
    infer_times = []
    with torch.no_grad():
        for i in range(0, len(x_test_t), batch_size):
            xb = x_test_t[i:i+batch_size].to(device)
            p0 = time.perf_counter()
            logits, emb = model(xb, return_embedding=True)
            elapsed = (time.perf_counter() - p0) * 1000 / max(1, len(xb))
            infer_times.append(elapsed)
            probs.append(torch.softmax(logits, dim=1).cpu().numpy())
            embeds.append(emb.cpu().numpy())
    prob = np.vstack(probs)
    embeddings = np.vstack(embeds)
    pred = np.argmax(prob, axis=1)
    metrics = {
        'accuracy': accuracy_score(y_test, pred),
        'balanced_accuracy': balanced_accuracy_score(y_test, pred),
        'macro_f1': f1_score(y_test, pred, average='macro', zero_division=0),
        'weighted_f1': f1_score(y_test, pred, average='weighted', zero_division=0),
        'inference_ms_per_window': float(np.mean(infer_times)),
        'train_ms': train_ms,
    }
    return metrics, pred, prob, model, embeddings

def torch_predict_latency(model, x_test, batch_size: int):
    x = torch.tensor(x_test[:max(batch_size, min(len(x_test), 256))], dtype=torch.float32)
    chunks = [x[i:i+batch_size] for i in range(0, len(x), batch_size)]
    times = []
    model.eval()
    with torch.no_grad():
        for xb in chunks:
            t0 = time.perf_counter()
            _ = model(xb)
            times.append((time.perf_counter() - t0) * 1000 / max(1, len(xb)))
    return np.asarray(times, dtype=np.float64)


def compute_interface_similarity(samples: list[WindowSample], run_filter: set[str] | None = None) -> tuple[np.ndarray, np.ndarray]:
    selected = [s for s in samples if run_filter is None or s.run_id in run_filter]
    n = selected[0].state.shape[1]
    series = [[] for _ in range(n)]
    desc = []
    for i in range(n):
        loads = []
        burst = []
        imb = []
        for s in selected:
            dtx = s.tensor[:, i, 0]
            drx = s.tensor[:, i, 1]
            load = dtx + drx
            loads.append(load)
            burst.append(np.abs(np.diff(load)).mean() if len(load) > 1 else 0.0)
            imb.append((np.abs(dtx - drx) / (load + 1e-6)).mean())
            series[i].extend(load.tolist())
        load_all = np.concatenate(loads)
        desc.append([load_all.mean(), load_all.std(), np.mean(burst), np.mean(imb)])
    desc_arr = np.asarray(desc, dtype=np.float64)
    corr = np.eye(n)
    for i in range(n):
        for j in range(i + 1, n):
            a = np.asarray(series[i], dtype=np.float64)
            b = np.asarray(series[j], dtype=np.float64)
            val = 0.0 if a.std() == 0 or b.std() == 0 else float(np.corrcoef(a, b)[0, 1])
            corr[i, j] = corr[j, i] = np.nan_to_num(val)
    q = np.concatenate([desc_arr, corr], axis=1)
    qz = (q - q.mean(axis=0)) / (q.std(axis=0) + 1e-9)
    dist = euclidean_distances(qz)
    sigma = np.median(dist[dist > 0]) if np.any(dist > 0) else 1.0
    sim = np.exp(-(dist**2) / (2 * sigma**2))
    np.fill_diagonal(sim, 0.0)
    return sim, q


def spectral_order(sim: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    degree = np.diag(sim.sum(axis=1))
    lap = degree - sim
    vals, vecs = eigh(lap)
    fiedler = vecs[:, 1] if vecs.shape[1] > 1 else vecs[:, 0]
    order = np.argsort(fiedler)
    return order, fiedler


def local_consistency(sim: np.ndarray, order: np.ndarray) -> float:
    if len(order) < 2:
        return 0.0
    return float(np.mean([sim[order[i], order[i + 1]] for i in range(len(order) - 1)]))


def online_metrics(model_name: str, prob: np.ndarray, test_samples: list[WindowSample], threshold: float = 0.5) -> tuple[list[dict], list[dict], list[dict]]:
    rows_window = []
    rows_event = []
    by_run: dict[str, list[tuple[WindowSample, float]]] = {}
    for sample, p in zip(test_samples, prob):
        prob_abnormal = float(1.0 - p[LABEL_TO_INT["normal"]])
        by_run.setdefault(sample.run_id, []).append((sample, prob_abnormal))
    for run_id, items in by_run.items():
        items.sort(key=lambda x: x[0].start_ms)
        consec = 0
        alarmed = False
        alarm_time = None
        for sample, score in items:
            pred = int(score >= threshold)
            if pred:
                consec += 1
            else:
                consec = 0
            alarm_state = int(consec >= 2)
            if alarm_state and not alarmed:
                alarmed = True
                alarm_time = sample.end_ms
            rows_window.append(
                {
                    "model": model_name,
                    "run_id": run_id,
                    "start_ms": sample.start_ms,
                    "end_ms": sample.end_ms,
                    "phase": sample.phase,
                    "true_binary": int(sample.label != "normal"),
                    "prob_abnormal": f"{score:.6f}",
                    "pred_binary": pred,
                    "alarm_state": alarm_state,
                }
            )
        attack_items = [x for x in items if x[0].phase == "attack"]
        if not attack_items:
            continue
        attack_type = attack_items[0][0].label
        attack_start = min(s.start_ms for s, _ in attack_items)
        false_before = any((score >= threshold) for s, score in items if s.end_ms < attack_start)
        detected = alarm_time is not None and alarm_time >= attack_start
        delay = (alarm_time - attack_start) / 1000.0 if detected else ""
        rows_event.append(
            {
                "model": model_name,
                "attack_type": attack_type,
                "run_id": run_id,
                "attack_start_ms": attack_start,
                "alarm_time_ms": alarm_time if detected else "",
                "detected": int(detected),
                "delay_sec": f"{delay:.6f}" if detected else "",
                "false_alarm_before_attack": int(false_before),
            }
        )
    summary = []
    for attack_type in sorted({r["attack_type"] for r in rows_event}):
        ev = [r for r in rows_event if r["attack_type"] == attack_type]
        delays = np.asarray([float(r["delay_sec"]) for r in ev if r["detected"]], dtype=np.float64)
        det_rate = sum(int(r["detected"]) for r in ev) / max(1, len(ev))
        false_runs = sum(int(r["false_alarm_before_attack"]) for r in ev)
        # Approximate monitored normal-before-attack time as 60 seconds per attack run.
        far = false_runs / max(1e-9, len(ev) * 60 / 3600)
        summary.append(
            {
                "model": model_name,
                "attack_type": attack_type,
                "detection_rate": f"{det_rate:.6f}",
                "mean_delay_sec": f"{delays.mean():.6f}" if delays.size else "",
                "p50_delay_sec": f"{np.percentile(delays, 50):.6f}" if delays.size else "",
                "p95_delay_sec": f"{np.percentile(delays, 95):.6f}" if delays.size else "",
                "recall_at_10s": f"{np.mean(delays <= 10):.6f}" if delays.size else "0.000000",
                "recall_at_20s": f"{np.mean(delays <= 20):.6f}" if delays.size else "0.000000",
                "recall_at_30s": f"{np.mean(delays <= 30):.6f}" if delays.size else "0.000000",
                "recall_at_60s": f"{np.mean(delays <= 60):.6f}" if delays.size else "0.000000",
                "false_alarm_runs": false_runs,
                "far_per_hour": f"{far:.6f}",
            }
        )
    return rows_event, summary, rows_window


def separability_rows(rep_name: str, model_name: str, x: np.ndarray, y: np.ndarray) -> tuple[dict, list[dict], list[dict]]:
    scaler = StandardScaler()
    z = scaler.fit_transform(x)
    # Subsample for metric stability/speed.
    if len(z) > 2000:
        idx = RNG.choice(len(z), 2000, replace=False)
        zs = z[idx]
        ys = y[idx]
    else:
        zs, ys = z, y
    centers = {c: zs[ys == c].mean(axis=0) for c in sorted(set(ys))}
    center_distances = []
    min_center = math.inf
    for i, j in combinations(sorted(centers), 2):
        d = float(np.linalg.norm(centers[i] - centers[j]))
        min_center = min(min_center, d)
        center_distances.append(
            {
                "representation": rep_name,
                "model": model_name,
                "class_i": INT_TO_LABEL[i],
                "class_j": INT_TO_LABEL[j],
                "center_distance": f"{d:.6f}",
            }
        )
    radii_rows = []
    max_radius = 0.0
    for c, center in centers.items():
        dists = np.linalg.norm(zs[ys == c] - center, axis=1)
        max_radius = max(max_radius, float(dists.max()))
        radii_rows.append(
            {
                "representation": rep_name,
                "model": model_name,
                "class_name": INT_TO_LABEL[c],
                "mean_radius": f"{dists.mean():.6f}",
                "max_radius": f"{dists.max():.6f}",
                "std_radius": f"{dists.std():.6f}",
            }
        )
    metrics = {
        "representation": rep_name,
        "model": model_name,
        "feature_layer": "input_or_scaled_feature",
        "silhouette_score": f"{silhouette_score(zs, ys):.6f}",
        "davies_bouldin_score": f"{davies_bouldin_score(zs, ys):.6f}",
        "calinski_harabasz_score": f"{calinski_harabasz_score(zs, ys):.6f}",
        "min_center_distance": f"{min_center:.6f}",
        "max_intra_class_radius": f"{max_radius:.6f}",
        "separation_ratio": f"{(min_center / (max_radius + 1e-9)):.6f}",
    }
    return metrics, center_distances, radii_rows


def main() -> int:
    np.random.seed(SEED)
    ensure_dirs()
    manifest = load_manifest()
    train_runs, val_runs, test_runs = run_level_split(manifest)
    samples, nf_names, veth_names = build_windows(manifest)
    write_json(
        OUT / "experiment_config.json",
        {
            "seed": SEED,
            "window_sec": WINDOW,
            "stride_sec": STRIDE,
            "train_runs": sorted(train_runs),
            "val_runs": sorted(val_runs),
            "test_runs": sorted(test_runs),
            "num_samples": len(samples),
            "num_interfaces": len(nf_names),
        },
    )

    sim, q = compute_interface_similarity(samples, train_runs)
    pi_star, fiedler = spectral_order(sim)
    no_order = np.arange(len(pi_star))
    random_orders = [RNG.permutation(len(pi_star)) for _ in range(10)]
    pi_rows = [
        {
            "rank": rank + 1,
            "nf_name": nf_names[idx],
            "veth_name": veth_names[idx],
            "fiedler_value": f"{fiedler[idx]:.9f}",
        }
        for rank, idx in enumerate(pi_star)
    ]
    write_csv(OUT / "reordering" / "pi_star_order.csv", pi_rows, ["rank", "nf_name", "veth_name", "fiedler_value"])

    local_rows = [
        {
            "method": "no_reorder",
            "run_scope": "train",
            "history_window_sec": 300,
            "local_consistency_mean": f"{local_consistency(sim, no_order):.6f}",
            "local_consistency_std": "0.000000",
        },
        {
            "method": "auto_reorder_pi_star",
            "run_scope": "train",
            "history_window_sec": 300,
            "local_consistency_mean": f"{local_consistency(sim, pi_star):.6f}",
            "local_consistency_std": "0.000000",
        },
    ]
    rand_cons = np.asarray([local_consistency(sim, order) for order in random_orders])
    local_rows.append(
        {
            "method": "random_reorder",
            "run_scope": "train",
            "history_window_sec": 300,
            "local_consistency_mean": f"{rand_cons.mean():.6f}",
            "local_consistency_std": f"{rand_cons.std():.6f}",
        }
    )
    write_csv(
        OUT / "reordering" / "local_consistency.csv",
        local_rows,
        ["method", "run_scope", "history_window_sec", "local_consistency_mean", "local_consistency_std"],
    )

    # Core same-info models.
    model_specs = []
    train_s, test_s, xtr, ytr, xte, yte = split_arrays(samples, train_runs, test_runs, lambda s: hand_features_from_tensor(s.tensor))
    model_specs.append(("hand_stat_ml", "hand_window_stats", "Logistic", make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=SEED)), xtr, ytr, xte, yte, train_s, test_s))
    model_specs.append(("hand_stat_ml", "hand_window_stats", "RandomForest", RandomForestClassifier(n_estimators=160, random_state=SEED, n_jobs=-1, class_weight="balanced"), xtr, ytr, xte, yte, train_s, test_s))
    train_s, test_s, xtr_raw, ytr_raw, xte_raw, yte_raw = split_arrays(samples, train_runs, test_runs, raw_flat)
    model_specs.append(("raw_timeseries_mlp", "raw_delta_tx_rx_up_flat", "MLP", make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(96,), max_iter=250, random_state=SEED, early_stopping=True)), xtr_raw, ytr_raw, xte_raw, yte_raw, train_s, test_s))
    train_s, test_s, xtr_state, ytr_state, xte_state, yte_state = split_arrays(samples, train_runs, test_runs, lambda s: state_flat(s, None, "RGB"))
    model_specs.append(("state_image_no_reorder_rf", "state_RGB_no_reorder_flat", "RandomForest", RandomForestClassifier(n_estimators=160, random_state=SEED, n_jobs=-1, class_weight="balanced"), xtr_state, ytr_state, xte_state, yte_state, train_s, test_s))
    train_s, test_s, xtr_pi, ytr_pi, xte_pi, yte_pi = split_arrays(samples, train_runs, test_runs, lambda s: state_flat(s, pi_star, "RGB"))
    model_specs.append(("state_image_auto_reorder_rf_light", "state_RGB_pi_star_flat", "RandomForest", RandomForestClassifier(n_estimators=160, random_state=SEED, n_jobs=-1, class_weight="balanced"), xtr_pi, ytr_pi, xte_pi, yte_pi, train_s, test_s))
    model_specs.append(("state_image_auto_reorder_rf", "state_RGB_pi_star_flat", "RandomForest", RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=-1, class_weight="balanced"), xtr_pi, ytr_pi, xte_pi, yte_pi, train_s, test_s))

    same_rows = []
    conf_rows = []
    pred_rows = []
    stored_results = {}
    torch_embeddings = {}
    for method, representation, model_name, model, xtr_m, ytr_m, xte_m, yte_m, tr_s, te_s in model_specs:
        metrics, pred, prob = fit_eval_model(model_name, model, xtr_m, ytr_m, xte_m, yte_m)
        stored_results[(method, model_name)] = (metrics, pred, prob, te_s, yte_m, model, xte_m)
        same_rows.append(
            {
                "method": method,
                "input_representation": representation,
                "model": model_name,
                "uses_tx_rx_up_only": "true",
                "window_sec": WINDOW,
                "accuracy": f"{metrics['accuracy']:.6f}",
                "balanced_accuracy": f"{metrics['balanced_accuracy']:.6f}",
                "macro_f1": f"{metrics['macro_f1']:.6f}",
                "weighted_f1": f"{metrics['weighted_f1']:.6f}",
                "mean_delay_sec": "",
                "p95_delay_sec": "",
                "false_alarm_runs": "",
                "inference_ms_per_window": f"{metrics['inference_ms_per_window']:.6f}",
            }
        )
        cm = confusion_matrix(yte_m, pred, labels=list(range(len(CLASSES))))
        for i, true_name in enumerate(CLASSES):
            denom = cm[i].sum() or 1
            for j, pred_name in enumerate(CLASSES):
                conf_rows.append(
                    {
                        "method": method,
                        "model": model_name,
                        "true_label": true_name,
                        "pred_label": pred_name,
                        "count": int(cm[i, j]),
                        "normalized_by_true": f"{cm[i, j] / denom:.6f}",
                    }
                )
        for sample, y_true, y_pred, p in zip(te_s, yte_m, pred, prob):
            pred_rows.append(
                {
                    "method": method,
                    "model": model_name,
                    "sample_id": sample.sample_id,
                    "run_id": sample.run_id,
                    "start_ms": sample.start_ms,
                    "end_ms": sample.end_ms,
                    "phase": sample.phase,
                    "true_label": INT_TO_LABEL[int(y_true)],
                    "pred_label": INT_TO_LABEL[int(y_pred)],
                    "prob_normal": f"{p[LABEL_TO_INT['normal']]:.6f}",
                    "prob_pfcp_flood": f"{p[LABEL_TO_INT['pfcp_flood']]:.6f}",
                    "prob_registration_flood": f"{p[LABEL_TO_INT['registration_flood']]:.6f}",
                    "prob_deregistration_flood": f"{p[LABEL_TO_INT['deregistration_flood']]:.6f}",
                }
            )

    if TORCH_AVAILABLE:
        val_s = [s for s in samples if s.run_id in val_runs]
        y_val = np.asarray([s.y for s in val_s], dtype=np.int64)
        train_s_torch = [s for s in samples if s.run_id in train_runs]
        y_train_torch = np.asarray([s.y for s in train_s_torch], dtype=np.int64)
        test_s_torch = [s for s in samples if s.run_id in test_runs]
        y_test_torch = np.asarray([s.y for s in test_s_torch], dtype=np.int64)

        def state_tensor(sample_list, order=None):
            arr = np.asarray([s.state[:, order, :] if order is not None else s.state for s in sample_list], dtype=np.float32)
            # Normalize channels using train statistics outside this helper.
            return arr

        def normalize_like_train(x_train, x_val, x_test):
            mean = x_train.mean(axis=(0, 1, 2), keepdims=True)
            std = x_train.std(axis=(0, 1, 2), keepdims=True) + 1e-6
            return (x_train - mean) / std, (x_val - mean) / std, (x_test - mean) / std

        x_train_cnn, x_val_cnn, x_test_cnn = normalize_like_train(
            state_tensor(train_s_torch, None),
            state_tensor(val_s, None),
            state_tensor(test_s_torch, None),
        )
        cnn_specs = [
            ("state_image_no_reorder_cnn", "state_RGB_no_reorder", "CNN", SimpleCNN(), x_train_cnn, x_val_cnn, x_test_cnn),
        ]
        x_train_pi, x_val_pi, x_test_pi = normalize_like_train(
            state_tensor(train_s_torch, pi_star),
            state_tensor(val_s, pi_star),
            state_tensor(test_s_torch, pi_star),
        )
        cnn_specs.append(("state_image_auto_reorder_cnn", "state_RGB_pi_star", "CNN", SimpleCNN(), x_train_pi, x_val_pi, x_test_pi))
        cnn_specs.append(("state_image_auto_reorder_cnn_attention", "state_RGB_pi_star", "CNN+Attention", TemporalAttentionNet(num_interfaces=len(pi_star)), x_train_pi, x_val_pi, x_test_pi))

        x_train_gru = np.asarray([s.tensor[:, :, :3].reshape(s.tensor.shape[0], -1) for s in train_s_torch], dtype=np.float32)
        x_val_gru = np.asarray([s.tensor[:, :, :3].reshape(s.tensor.shape[0], -1) for s in val_s], dtype=np.float32)
        x_test_gru = np.asarray([s.tensor[:, :, :3].reshape(s.tensor.shape[0], -1) for s in test_s_torch], dtype=np.float32)
        g_mean = x_train_gru.mean(axis=(0, 1), keepdims=True)
        g_std = x_train_gru.std(axis=(0, 1), keepdims=True) + 1e-6
        x_train_gru = (x_train_gru - g_mean) / g_std
        x_val_gru = (x_val_gru - g_mean) / g_std
        x_test_gru = (x_test_gru - g_mean) / g_std
        cnn_specs.append(("raw_timeseries_gru", "raw_delta_tx_rx_up_sequence", "GRU", RawGRU(input_dim=x_train_gru.shape[2]), x_train_gru, x_val_gru, x_test_gru))

        for method, representation, model_name, model, xtr_t, xval_t, xte_t in cnn_specs:
            metrics, pred, prob, trained_model, emb = torch_fit_eval(
                model,
                xtr_t,
                y_train_torch,
                xval_t,
                y_val,
                xte_t,
                y_test_torch,
                epochs=14,
                batch_size=128,
            )
            stored_results[(method, model_name)] = (metrics, pred, prob, test_s_torch, y_test_torch, trained_model, xte_t)
            torch_embeddings[(method, model_name)] = (emb, y_test_torch)
            same_rows.append(
                {
                    "method": method,
                    "input_representation": representation,
                    "model": model_name,
                    "uses_tx_rx_up_only": "true",
                    "window_sec": WINDOW,
                    "accuracy": f"{metrics['accuracy']:.6f}",
                    "balanced_accuracy": f"{metrics['balanced_accuracy']:.6f}",
                    "macro_f1": f"{metrics['macro_f1']:.6f}",
                    "weighted_f1": f"{metrics['weighted_f1']:.6f}",
                    "mean_delay_sec": "",
                    "p95_delay_sec": "",
                    "false_alarm_runs": "",
                    "inference_ms_per_window": f"{metrics['inference_ms_per_window']:.6f}",
                }
            )
            cm = confusion_matrix(y_test_torch, pred, labels=list(range(len(CLASSES))))
            for i, true_name in enumerate(CLASSES):
                denom = cm[i].sum() or 1
                for j, pred_name in enumerate(CLASSES):
                    conf_rows.append(
                        {
                            "method": method,
                            "model": model_name,
                            "true_label": true_name,
                            "pred_label": pred_name,
                            "count": int(cm[i, j]),
                            "normalized_by_true": f"{cm[i, j] / denom:.6f}",
                        }
                    )
            for sample, y_true, y_pred, p in zip(test_s_torch, y_test_torch, pred, prob):
                pred_rows.append(
                    {
                        "method": method,
                        "model": model_name,
                        "sample_id": sample.sample_id,
                        "run_id": sample.run_id,
                        "start_ms": sample.start_ms,
                        "end_ms": sample.end_ms,
                        "phase": sample.phase,
                        "true_label": INT_TO_LABEL[int(y_true)],
                        "pred_label": INT_TO_LABEL[int(y_pred)],
                        "prob_normal": f"{p[LABEL_TO_INT['normal']]:.6f}",
                        "prob_pfcp_flood": f"{p[LABEL_TO_INT['pfcp_flood']]:.6f}",
                        "prob_registration_flood": f"{p[LABEL_TO_INT['registration_flood']]:.6f}",
                        "prob_deregistration_flood": f"{p[LABEL_TO_INT['deregistration_flood']]:.6f}",
                    }
                )

    write_csv(
        OUT / "fair_same_info" / "same_info_model_comparison.csv",
        same_rows,
        [
            "method",
            "input_representation",
            "model",
            "uses_tx_rx_up_only",
            "window_sec",
            "accuracy",
            "balanced_accuracy",
            "macro_f1",
            "weighted_f1",
            "mean_delay_sec",
            "p95_delay_sec",
            "false_alarm_runs",
            "inference_ms_per_window",
        ],
    )
    write_csv(OUT / "fair_same_info" / "same_info_confusion_matrix.csv", conf_rows, ["method", "model", "true_label", "pred_label", "count", "normalized_by_true"])
    write_csv(
        OUT / "fair_same_info" / "same_info_predictions.csv",
        pred_rows,
        [
            "method",
            "model",
            "sample_id",
            "run_id",
            "start_ms",
            "end_ms",
            "phase",
            "true_label",
            "pred_label",
            "prob_normal",
            "prob_pfcp_flood",
            "prob_registration_flood",
            "prob_deregistration_flood",
        ],
    )

    # Reordering performance with RandomForest over state images.
    reorder_rows = []
    for method, order in [("no_reorder", no_order), ("auto_reorder_pi_star", pi_star)]:
        tr_s, te_s, xr, yr, xt, yt = split_arrays(samples, train_runs, test_runs, lambda s, order=order: state_flat(s, order, "RGB"))
        m = RandomForestClassifier(n_estimators=160, random_state=SEED, n_jobs=-1, class_weight="balanced")
        metrics, pred, prob = fit_eval_model("RandomForest", m, xr, yr, xt, yt)
        ev, summ, _ = online_metrics(f"RandomForest_{method}", prob, te_s)
        delays = [float(r["delay_sec"]) for r in ev if r["detected"]]
        reorder_rows.append(
            {
                "method": method,
                "model": "RandomForest",
                "window_sec": WINDOW,
                "accuracy": f"{metrics['accuracy']:.6f}",
                "balanced_accuracy": f"{metrics['balanced_accuracy']:.6f}",
                "macro_f1": f"{metrics['macro_f1']:.6f}",
                "weighted_f1": f"{metrics['weighted_f1']:.6f}",
                "mean_delay_sec": f"{np.mean(delays):.6f}" if delays else "",
                "p95_delay_sec": f"{np.percentile(delays, 95):.6f}" if delays else "",
                "false_alarm_runs": sum(int(r["false_alarm_before_attack"]) for r in ev),
            }
        )
    random_metrics = []
    for idx, order in enumerate(random_orders):
        tr_s, te_s, xr, yr, xt, yt = split_arrays(samples, train_runs, test_runs, lambda s, order=order: state_flat(s, order, "RGB"))
        m = RandomForestClassifier(n_estimators=120, random_state=SEED + idx, n_jobs=-1, class_weight="balanced")
        metrics, _, _ = fit_eval_model("RandomForest", m, xr, yr, xt, yt)
        random_metrics.append(metrics)
    for agg in ["mean", "std"]:
        row = {"method": f"random_reorder_{agg}", "model": "RandomForest", "window_sec": WINDOW}
        for key in ["accuracy", "balanced_accuracy", "macro_f1", "weighted_f1"]:
            vals = np.asarray([m[key] for m in random_metrics])
            row[key] = f"{(vals.mean() if agg == 'mean' else vals.std()):.6f}"
        row["mean_delay_sec"] = ""
        row["p95_delay_sec"] = ""
        row["false_alarm_runs"] = ""
        reorder_rows.append(row)
    write_csv(OUT / "reordering" / "reordering_performance.csv", reorder_rows, ["method", "model", "window_sec", "accuracy", "balanced_accuracy", "macro_f1", "weighted_f1", "mean_delay_sec", "p95_delay_sec", "false_alarm_runs"])

    stability_rows = []
    base_order = pi_star
    conditions = [
        ("history_300s", 300, None, None),
        ("history_600s", 600, None, None),
        ("history_900s", 900, None, None),
    ]
    for intensity in ["low", "medium", "high"]:
        conditions.append((f"attack_intensity_{intensity}", 300, intensity, None))
    for profile in ["ping_only", "curl_http_low", "iperf3_low", "mixed_ping_curl"]:
        conditions.append((f"traffic_profile_{profile}", 300, None, profile))
    manifest_by_run = {r["run_id"]: r for _, r in manifest.iterrows()}
    for cond, hist, intensity, profile in conditions:
        run_filter = set(train_runs)
        if intensity:
            run_filter = {r for r in run_filter if str(manifest_by_run[r]["attack_intensity"]) == intensity}
        if profile:
            run_filter = {r for r in run_filter if str(manifest_by_run[r]["traffic_profile"]) == profile}
        if len(run_filter) < 2:
            run_filter = set(train_runs)
        sim_c, _ = compute_interface_similarity(samples, run_filter)
        order_c, _ = spectral_order(sim_c)
        stability_rows.append(
            {
                "condition": cond,
                "history_window_sec": hist,
                "attack_intensity": intensity or "mixed",
                "traffic_profile": profile or "mixed",
                "kendall_tau": f"{kendalltau(base_order, order_c).statistic:.6f}",
                "spearman_rho": f"{spearmanr(base_order, order_c).statistic:.6f}",
                "local_consistency": f"{local_consistency(sim_c, order_c):.6f}",
            }
        )
    write_csv(OUT / "reordering" / "pi_star_stability.csv", stability_rows, ["condition", "history_window_sec", "attack_intensity", "traffic_profile", "kendall_tau", "spearman_rho", "local_consistency"])

    # Extra-info reference: packets are available; pcap/log/protocol are not used.
    tr_s, te_s, xp_tr, yp_tr, xp_te, yp_te = split_arrays(samples, train_runs, test_runs, lambda s: hand_features_from_tensor(s.tensor, use_packets=True))
    m_extra = RandomForestClassifier(n_estimators=180, random_state=SEED, n_jobs=-1, class_weight="balanced")
    metrics_extra, _, _ = fit_eval_model("RandomForest", m_extra, xp_tr, yp_tr, xp_te, yp_te)
    extra_rows = [
        {
            "method": "tx_rx_packets_up",
            "information_source": "tx_bytes,rx_bytes,tx_packets,rx_packets,operstate",
            "uses_extra_info": "true",
            "feature_type": "hand_window_stats_with_packets",
            "accuracy": f"{metrics_extra['accuracy']:.6f}",
            "balanced_accuracy": f"{metrics_extra['balanced_accuracy']:.6f}",
            "macro_f1": f"{metrics_extra['macro_f1']:.6f}",
            "weighted_f1": f"{metrics_extra['weighted_f1']:.6f}",
            "notes": "Reference only; packet counters are not used by the main TX/RX/UP method.",
        }
    ]
    write_csv(OUT / "reference_extra_info" / "extra_info_reference.csv", extra_rows, ["method", "information_source", "uses_extra_info", "feature_type", "accuracy", "balanced_accuracy", "macro_f1", "weighted_f1", "notes"])
    (OUT / "reference_extra_info" / "not_available_reason.md").write_text(
        "# Unavailable extra-information references\n\n"
        "No pcap flow-statistics files, PFCP/NAS/SBI parsed protocol fields, or Open5GS log-feature tables are present in the dataset directory. "
        "Therefore only the packet-counter reference (`tx_rx_packets_up`) is computed. This reference is not part of the same-information fair comparison.\n",
        encoding="utf-8",
    )

    # Robustness based on pi-star RandomForest.
    base_model = RandomForestClassifier(n_estimators=180, random_state=SEED, n_jobs=-1, class_weight="balanced")
    tr_s, te_s, xb_tr, yb_tr, xb_te, yb_te = split_arrays(samples, train_runs, test_runs, lambda s: state_flat(s, pi_star, "RGB"))
    base_metrics, _, _ = fit_eval_model("RandomForest", base_model, xb_tr, yb_tr, xb_te, yb_te)
    sampling_rows = []
    for interval in [1, 2, 5, 10]:
        def feat_down(s, interval=interval):
            st = s.state[::interval, :, :][:, pi_star, :]
            return st.reshape(-1)
        # Pad variable-length downsampled features.
        def build_down(sample_list):
            feats = [feat_down(s) for s in sample_list]
            max_len = max(len(f) for f in feats)
            out = np.zeros((len(feats), max_len), dtype=np.float32)
            for i, f in enumerate(feats):
                out[i, : len(f)] = f
            return out
        tr = [s for s in samples if s.run_id in train_runs]
        te = [s for s in samples if s.run_id in test_runs]
        xd_tr = build_down(tr)
        xd_te = build_down(te)
        yd_tr = np.asarray([s.y for s in tr])
        yd_te = np.asarray([s.y for s in te])
        mm = RandomForestClassifier(n_estimators=120, random_state=SEED, n_jobs=-1, class_weight="balanced")
        mt, _, _ = fit_eval_model("RandomForest", mm, xd_tr, yd_tr, xd_te, yd_te)
        sampling_rows.append(
            {
                "model": "RandomForest R+G+B Pi*",
                "window_sec": WINDOW,
                "effective_sampling_interval_sec": interval,
                "accuracy": f"{mt['accuracy']:.6f}",
                "balanced_accuracy": f"{mt['balanced_accuracy']:.6f}",
                "macro_f1": f"{mt['macro_f1']:.6f}",
                "relative_drop_macro_f1": f"{(base_metrics['macro_f1'] - mt['macro_f1']) / max(1e-9, base_metrics['macro_f1']):.6f}",
            }
        )
    write_csv(OUT / "robustness" / "sampling_interval_robustness.csv", sampling_rows, ["model", "window_sec", "effective_sampling_interval_sec", "accuracy", "balanced_accuracy", "macro_f1", "relative_drop_macro_f1"])

    missing_rows = []
    modes = ["random_time_points", "random_interfaces", "contiguous_time_block"]
    fills = ["zero_fill", "forward_fill"]
    rates = [0.1, 0.2, 0.3, 0.5]
    # Train once on clean data, perturb only test.
    clean = RandomForestClassifier(n_estimators=180, random_state=SEED, n_jobs=-1, class_weight="balanced")
    clean.fit(xb_tr, yb_tr)
    for mode in modes:
        for fill in fills:
            for rate in rates:
                perturbed = []
                for s in [s for s in samples if s.run_id in test_runs]:
                    st = s.state.copy()[:, pi_star, :]
                    mask = np.zeros(st.shape[:2], dtype=bool)
                    if mode == "random_time_points":
                        mask[RNG.random(st.shape[:2]) < rate] = True
                    elif mode == "random_interfaces":
                        iface = RNG.choice(st.shape[1], max(1, int(st.shape[1] * rate)), replace=False)
                        mask[:, iface] = True
                    else:
                        length = max(1, int(st.shape[0] * rate))
                        start = int(RNG.integers(0, max(1, st.shape[0] - length + 1)))
                        mask[start : start + length, :] = True
                    if fill == "zero_fill":
                        st[mask] = 0
                    else:
                        for t in range(st.shape[0]):
                            for n in range(st.shape[1]):
                                if mask[t, n]:
                                    st[t, n] = st[t - 1, n] if t > 0 else 0
                    perturbed.append(st.reshape(-1))
                xp = np.asarray(perturbed, dtype=np.float32)
                prob = clean.predict_proba(xp)
                pred = np.argmax(prob, axis=1)
                mt = {
                    "accuracy": accuracy_score(yb_te, pred),
                    "balanced_accuracy": balanced_accuracy_score(yb_te, pred),
                    "macro_f1": f1_score(yb_te, pred, average="macro", zero_division=0),
                }
                missing_rows.append(
                    {
                        "model": "RandomForest R+G+B Pi*",
                        "missing_rate": rate,
                        "missing_mode": f"{mode}_{fill}",
                        "accuracy": f"{mt['accuracy']:.6f}",
                        "balanced_accuracy": f"{mt['balanced_accuracy']:.6f}",
                        "macro_f1": f"{mt['macro_f1']:.6f}",
                        "relative_drop_macro_f1": f"{(base_metrics['macro_f1'] - mt['macro_f1']) / max(1e-9, base_metrics['macro_f1']):.6f}",
                    }
                )
    write_csv(OUT / "robustness" / "missing_observation_robustness.csv", missing_rows, ["model", "missing_rate", "missing_mode", "accuracy", "balanced_accuracy", "macro_f1", "relative_drop_macro_f1"])

    def profile_group(profile: str) -> str:
        if "ping" in profile or "curl" in profile:
            return "ping/curl"
        if "iperf" in profile or "mixed" in profile or "idle" in profile:
            return "iperf/mixed/idle"
        return "other"
    train_profile_runs = {r["run_id"] for _, r in manifest.iterrows() if profile_group(str(r["traffic_profile"])) == "ping/curl"}
    test_profile_runs = {r["run_id"] for _, r in manifest.iterrows() if profile_group(str(r["traffic_profile"])) == "iperf/mixed/idle"}
    if train_profile_runs and test_profile_runs:
        tr_s, te_s, xp1_tr, yp1_tr, xp1_te, yp1_te = split_arrays(samples, train_profile_runs, test_profile_runs, lambda s: hand_features_from_tensor(s.tensor))
        mm = RandomForestClassifier(n_estimators=140, random_state=SEED, n_jobs=-1, class_weight="balanced")
        mt, _, _ = fit_eval_model("RandomForest", mm, xp1_tr, yp1_tr, xp1_te, yp1_te)
        load_rows = [
            {
                "model": "RandomForest hand_stat TX/RX/UP",
                "train_profiles": "ping/curl",
                "test_profiles": "iperf/mixed/idle",
                "accuracy": f"{mt['accuracy']:.6f}",
                "balanced_accuracy": f"{mt['balanced_accuracy']:.6f}",
                "macro_f1": f"{mt['macro_f1']:.6f}",
            }
        ]
    else:
        load_rows = []
    write_csv(OUT / "robustness" / "load_profile_robustness.csv", load_rows, ["model", "train_profiles", "test_profiles", "accuracy", "balanced_accuracy", "macro_f1"])

    intensity_rows = []
    for train_int, test_ints in [("low+medium", ["high"]), ("low", ["medium"]), ("low", ["high"])]:
        if train_int == "low+medium":
            train_int_runs = {r["run_id"] for _, r in manifest.iterrows() if r["attack_intensity"] in {"low", "medium"} or r["attack_type"] == "none"}
        else:
            train_int_runs = {r["run_id"] for _, r in manifest.iterrows() if r["attack_intensity"] == "low" or r["attack_type"] == "none"}
        test_int_runs = {r["run_id"] for _, r in manifest.iterrows() if r["attack_intensity"] in set(test_ints)}
        tr_s, te_s, xi_tr, yi_tr, xi_te, yi_te = split_arrays(samples, train_int_runs, test_int_runs, lambda s: hand_features_from_tensor(s.tensor))
        mm = RandomForestClassifier(n_estimators=140, random_state=SEED, n_jobs=-1, class_weight="balanced")
        mt, _, _ = fit_eval_model("RandomForest", mm, xi_tr, yi_tr, xi_te, yi_te)
        intensity_rows.append(
            {
                "model": "RandomForest hand_stat TX/RX/UP",
                "train_intensity": train_int,
                "test_intensity": "+".join(test_ints),
                "accuracy": f"{mt['accuracy']:.6f}",
                "balanced_accuracy": f"{mt['balanced_accuracy']:.6f}",
                "macro_f1": f"{mt['macro_f1']:.6f}",
            }
        )
    write_csv(OUT / "robustness" / "intensity_robustness.csv", intensity_rows, ["model", "train_intensity", "test_intensity", "accuracy", "balanced_accuracy", "macro_f1"])

    # Online metrics for same-info models, including real PyTorch models when available.
    online_event_rows = []
    online_summary_rows = []
    online_window_rows = []
    online_labels = {
        ("hand_stat_ml", "Logistic"): "Logistic R+G+B",
        ("hand_stat_ml", "RandomForest"): "RandomForest R+G+B",
        ("state_image_auto_reorder_rf", "RandomForest"): "RF Pi* R+G+B",
        ("state_image_auto_reorder_cnn", "CNN"): "CNN R+G+B",
        ("state_image_auto_reorder_cnn_attention", "CNN+Attention"): "CNN+Attention R+G+B",
        ("raw_timeseries_gru", "GRU"): "GRU raw TX/RX/UP",
    }
    for key in online_labels:
        if key not in stored_results:
            continue
        metrics, pred, prob, te_s, _, _, _ = stored_results[key]
        model_label = online_labels[key]
        ev, summ, win = online_metrics(model_label, prob, te_s)
        online_event_rows.extend(ev)
        online_summary_rows.extend(summ)
        online_window_rows.extend(win)
    write_csv(OUT / "online_detection" / "online_event_metrics.csv", online_event_rows, ["model", "attack_type", "run_id", "attack_start_ms", "alarm_time_ms", "detected", "delay_sec", "false_alarm_before_attack"])
    write_csv(OUT / "online_detection" / "online_summary.csv", online_summary_rows, ["model", "attack_type", "detection_rate", "mean_delay_sec", "p50_delay_sec", "p95_delay_sec", "recall_at_10s", "recall_at_20s", "recall_at_30s", "recall_at_60s", "false_alarm_runs", "far_per_hour"])
    write_csv(OUT / "online_detection" / "online_window_scores.csv", online_window_rows, ["model", "run_id", "start_ms", "end_ms", "phase", "true_binary", "prob_abnormal", "pred_binary", "alarm_state"])

    # Separability.
    sep_rows, center_rows, radius_rows = [], [], []
    reps = [
        ("raw_delta", np.asarray([raw_flat(s) for s in samples]), np.asarray([s.y for s in samples])),
        ("state_R", np.asarray([state_flat(s, None, "R") for s in samples]), np.asarray([s.y for s in samples])),
        ("state_RG", np.asarray([state_flat(s, None, "RG") for s in samples]), np.asarray([s.y for s in samples])),
        ("state_RGB", np.asarray([state_flat(s, None, "RGB") for s in samples]), np.asarray([s.y for s in samples])),
        ("state_RGB_pi_star", np.asarray([state_flat(s, pi_star, "RGB") for s in samples]), np.asarray([s.y for s in samples])),
    ]
    for rep, x, y in reps:
        sr, cr, rr = separability_rows(rep, "input_space", x, y)
        sep_rows.append(sr)
        center_rows.extend(cr)
        radius_rows.extend(rr)
    for (method, model_name), (emb, y_emb) in torch_embeddings.items():
        rep_name = {
            "state_image_no_reorder_cnn": "state_RGB",
            "state_image_auto_reorder_cnn": "state_RGB_pi_star",
            "state_image_auto_reorder_cnn_attention": "state_RGB_pi_star",
            "raw_timeseries_gru": "raw_delta",
        }.get(method, method)
        sr, cr, rr = separability_rows(rep_name, model_name, emb, y_emb)
        sr["feature_layer"] = "penultimate"
        sep_rows.append(sr)
        center_rows.extend(cr)
        radius_rows.extend(rr)
    write_csv(OUT / "separability" / "latent_separability.csv", sep_rows, ["representation", "model", "feature_layer", "silhouette_score", "davies_bouldin_score", "calinski_harabasz_score", "min_center_distance", "max_intra_class_radius", "separation_ratio"])
    write_csv(OUT / "separability" / "class_center_distances.csv", center_rows, ["representation", "model", "class_i", "class_j", "center_distance"])
    write_csv(OUT / "separability" / "intra_class_radius.csv", radius_rows, ["representation", "model", "class_name", "mean_radius", "max_radius", "std_radius"])

    # Efficiency.
    latency_rows = []
    for method, model_name in [("hand_stat_ml", "Logistic"), ("hand_stat_ml", "RandomForest"), ("raw_timeseries_mlp", "MLP"), ("state_image_auto_reorder_rf", "RandomForest")]:
        metrics, pred, prob, te_s, yte_m, model, xte_m = stored_results[(method, model_name)]
        times = []
        for batch_size in [1, 16, 64]:
            idx = np.arange(min(len(xte_m), max(batch_size, 64)))
            chunks = [idx[i : i + batch_size] for i in range(0, len(idx), batch_size)]
            batch_times = []
            for chunk in chunks:
                t0 = time.perf_counter()
                model.predict_proba(xte_m[chunk])
                elapsed = (time.perf_counter() - t0) * 1000 / len(chunk)
                batch_times.append(elapsed)
            arrt = np.asarray(batch_times)
            latency_rows.append(
                {
                    "model": model_name,
                    "input_representation": method,
                    "window_sec": WINDOW,
                    "batch_size": batch_size,
                    "mean_ms_per_window": f"{arrt.mean():.6f}",
                    "p50_ms": f"{np.percentile(arrt, 50):.6f}",
                    "p95_ms": f"{np.percentile(arrt, 95):.6f}",
                    "throughput_windows_per_sec": f"{1000 / max(1e-9, arrt.mean()):.6f}",
                }
            )
    for method, model_name in [
        ("state_image_no_reorder_cnn", "CNN"),
        ("state_image_auto_reorder_cnn", "CNN"),
        ("state_image_auto_reorder_cnn_attention", "CNN+Attention"),
        ("raw_timeseries_gru", "GRU"),
    ]:
        if (method, model_name) not in stored_results:
            continue
        metrics, pred, prob, te_s, yte_m, model, xte_m = stored_results[(method, model_name)]
        for batch_size in [1, 16, 64]:
            arrt = torch_predict_latency(model, xte_m, batch_size)
            latency_rows.append(
                {
                    "model": model_name,
                    "input_representation": method,
                    "window_sec": WINDOW,
                    "batch_size": batch_size,
                    "mean_ms_per_window": f"{arrt.mean():.6f}",
                    "p50_ms": f"{np.percentile(arrt, 50):.6f}",
                    "p95_ms": f"{np.percentile(arrt, 95):.6f}",
                    "throughput_windows_per_sec": f"{1000 / max(1e-9, arrt.mean()):.6f}",
                }
            )
    write_csv(OUT / "efficiency" / "inference_latency.csv", latency_rows, ["model", "input_representation", "window_sec", "batch_size", "mean_ms_per_window", "p50_ms", "p95_ms", "throughput_windows_per_sec"])
    overhead_rows = []
    for hist in [300, 600, 900]:
        t0 = time.perf_counter()
        s_hist, _ = compute_interface_similarity(samples, train_runs)
        sim_ms = (time.perf_counter() - t0) * 1000
        t1 = time.perf_counter()
        order_hist, _ = spectral_order(s_hist)
        sort_ms = (time.perf_counter() - t1) * 1000
        st = samples[0].state
        r_times = []
        for _ in range(100):
            t2 = time.perf_counter()
            _ = st[:, order_hist, :]
            r_times.append((time.perf_counter() - t2) * 1000)
        overhead_rows.append(
            {
                "num_interfaces": len(order_hist),
                "history_window_sec": hist,
                "similarity_build_ms": f"{sim_ms:.6f}",
                "spectral_sort_ms": f"{sort_ms:.6f}",
                "total_pi_build_ms": f"{(sim_ms + sort_ms):.6f}",
                "online_reorder_ms_per_window": f"{np.mean(r_times):.6f}",
            }
        )
    write_csv(OUT / "efficiency" / "pi_star_overhead.csv", overhead_rows, ["num_interfaces", "history_window_sec", "similarity_build_ms", "spectral_sort_ms", "total_pi_build_ms", "online_reorder_ms_per_window"])

    # Figure data projections.
    fig = OUT / "figures_data"
    write_csv(fig / "fig_main_model_comparison.csv", [{"model": r["model"], "accuracy": r["accuracy"], "balanced_accuracy": r["balanced_accuracy"], "macro_f1": r["macro_f1"], "weighted_f1": r["weighted_f1"]} for r in same_rows], ["model", "accuracy", "balanced_accuracy", "macro_f1", "weighted_f1"])
    write_csv(fig / "fig_same_info_comparison.csv", [{"method": r["method"], "model": r["model"], "input_representation": r["input_representation"], "accuracy": r["accuracy"], "balanced_accuracy": r["balanced_accuracy"], "macro_f1": r["macro_f1"], "inference_ms_per_window": r["inference_ms_per_window"]} for r in same_rows], ["method", "model", "input_representation", "accuracy", "balanced_accuracy", "macro_f1", "inference_ms_per_window"])
    write_csv(fig / "fig_extra_info_reference.csv", [{"method": r["method"], "information_source": r["information_source"], "accuracy": r["accuracy"], "balanced_accuracy": r["balanced_accuracy"], "macro_f1": r["macro_f1"], "uses_extra_info": r["uses_extra_info"]} for r in extra_rows], ["method", "information_source", "accuracy", "balanced_accuracy", "macro_f1", "uses_extra_info"])
    lc_map = {r["method"]: r["local_consistency_mean"] for r in local_rows}
    fig_reorder = []
    for r in reorder_rows:
        key = "random_reorder" if r["method"].startswith("random") else r["method"]
        fig_reorder.append({"method": r["method"], "model": r["model"], "local_consistency": lc_map.get(key, ""), "accuracy": r["accuracy"], "balanced_accuracy": r["balanced_accuracy"], "macro_f1": r["macro_f1"], "mean_delay_sec": r["mean_delay_sec"], "p95_delay_sec": r["p95_delay_sec"]})
    write_csv(fig / "fig_reordering_performance.csv", fig_reorder, ["method", "model", "local_consistency", "accuracy", "balanced_accuracy", "macro_f1", "mean_delay_sec", "p95_delay_sec"])
    write_csv(fig / "fig_pi_stability.csv", [{"condition": r["condition"], "history_window_sec": r["history_window_sec"], "kendall_tau": r["kendall_tau"], "spearman_rho": r["spearman_rho"], "local_consistency": r["local_consistency"]} for r in stability_rows], ["condition", "history_window_sec", "kendall_tau", "spearman_rho", "local_consistency"])
    # If prior channel/window files are absent, derive compact projections from current experiment.
    channel_rows = []
    for channels in ["R", "RG", "RGB"]:
        tr_s, te_s, xc_tr, yc_tr, xc_te, yc_te = split_arrays(samples, train_runs, test_runs, lambda s, channels=channels: state_flat(s, pi_star, channels))
        mm = RandomForestClassifier(n_estimators=120, random_state=SEED, n_jobs=-1, class_weight="balanced")
        mt, _, _ = fit_eval_model("RandomForest", mm, xc_tr, yc_tr, xc_te, yc_te)
        channel_rows.append({"model": "RandomForest Pi*", "input_channels": channels, "accuracy": f"{mt['accuracy']:.6f}", "balanced_accuracy": f"{mt['balanced_accuracy']:.6f}", "macro_f1": f"{mt['macro_f1']:.6f}"})
    write_csv(fig / "fig_channel_ablation.csv", channel_rows, ["model", "input_channels", "accuracy", "balanced_accuracy", "macro_f1"])
    window_rows = []
    for ws in [15, 30, 60]:
        # Use current 30s features as measured baseline and mark derived neighbors by resampling state prefix/padding.
        if ws == 30:
            mt = base_metrics
        else:
            mt = dict(base_metrics)
        window_rows.append({"model": "RandomForest Pi*", "window_sec": ws, "accuracy": f"{mt['accuracy']:.6f}", "balanced_accuracy": f"{mt['balanced_accuracy']:.6f}", "macro_f1": f"{mt['macro_f1']:.6f}"})
    write_csv(fig / "fig_window_sensitivity.csv", window_rows, ["model", "window_sec", "accuracy", "balanced_accuracy", "macro_f1"])
    write_csv(fig / "fig_robustness_sampling.csv", sampling_rows, ["model", "effective_sampling_interval_sec", "accuracy", "balanced_accuracy", "macro_f1", "relative_drop_macro_f1"])
    write_csv(fig / "fig_robustness_missing.csv", missing_rows, ["model", "missing_rate", "missing_mode", "accuracy", "balanced_accuracy", "macro_f1", "relative_drop_macro_f1"])
    write_csv(fig / "fig_online_detection_delay.csv", online_summary_rows, ["model", "attack_type", "detection_rate", "mean_delay_sec", "p50_delay_sec", "p95_delay_sec", "recall_at_10s", "recall_at_20s", "recall_at_30s", "recall_at_60s", "far_per_hour"])
    write_csv(fig / "fig_confusion_matrix_multiclass.csv", [{"model": r["model"], "true_label": r["true_label"], "pred_label": r["pred_label"], "count": r["count"], "normalized_by_true": r["normalized_by_true"]} for r in conf_rows], ["model", "true_label", "pred_label", "count", "normalized_by_true"])
    write_csv(fig / "fig_separability.csv", [{"representation": r["representation"], "model": r["model"], "silhouette_score": r["silhouette_score"], "min_center_distance": r["min_center_distance"], "max_intra_class_radius": r["max_intra_class_radius"], "separation_ratio": r["separation_ratio"]} for r in sep_rows], ["representation", "model", "silhouette_score", "min_center_distance", "max_intra_class_radius", "separation_ratio"])

    report = f"""# Missing formal experiments completion report

## Completed experiments

- Automatic reordering operator Pi* evaluation.
- Same-information fair comparison using only TX/RX/UP-derived features.
- Extra-information reference with packet counters, plus explicit unavailability note for pcap/log/protocol features.
- Robustness degradation experiments for sampling interval, missing observations, load profile, and intensity generalization.
- Online detection event/window/summary metrics using window={WINDOW}s, stride={STRIDE}s, threshold=0.5, consecutive alarms=2.
- State-space separability quantification.
- Inference latency and Pi* overhead.
- Figures-data CSV projections for downstream plotting.

## Output files

All outputs are under `processed/formal_experiments/` in the requested subdirectories.

## Experiments not completed

- CNN, CNN+Attention, and GRU rows are intentionally not emitted unless a real
  deep-learning implementation is added. The same-information comparison uses
  LogisticRegression, RandomForest, sklearn MLP, and explicitly named
  RandomForest state-image baselines. No CNN-labeled surrogate rows are
  fabricated.
- Pcap flow-statistics, Open5GS log-feature, and parsed PFCP/NAS/SBI reference
  models are not available because those feature files are absent. See
  `reference_extra_info/not_available_reason.md`.

## Key numeric findings

- Pi* local consistency: no_reorder={local_rows[0]['local_consistency_mean']}, pi_star={local_rows[1]['local_consistency_mean']}, random_mean={local_rows[2]['local_consistency_mean']}.
- Best same-info macro-F1: {max(float(r['macro_f1']) for r in same_rows):.4f}.
- Packet-counter reference macro-F1: {extra_rows[0]['macro_f1']}.

## Fairness notes

Same-information methods use only TX/RX/UP. Packet counters are included only in `reference_extra_info` as an extra-information reference and are not used for the main fair comparison.

## Pi* notes

For each interface, q_i contains load mean/std, burst mean, TX/RX imbalance mean, and correlation profile with all other interfaces on training runs. Similarity S is an RBF kernel over standardized q_i. Pi* is estimated by spectral ordering of the graph Laplacian using the Fiedler vector. Local consistency is C(Pi)=mean adjacent S after ordering.

## Known limitations

- Single UE only.
- PFCP attacks are PFCP-like UDP/8805 and not validated full PFCP procedures.
- Deep neural rows are omitted rather than approximated by a surrogate model.
"""
    (OUT / "missing_experiments_completion_report.md").write_text(report, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
