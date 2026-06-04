#!/usr/bin/env python3
"""Train on old formal runs and evaluate on real veth-rebuild validation runs."""

from __future__ import annotations

import csv
import json
import pickle
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.linalg import eigh
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support
from sklearn.metrics.pairwise import euclidean_distances
from torch.utils.data import DataLoader, TensorDataset

SEED = 42
ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "veth_rebuild_validation"
RAW_OLD = ROOT / "raw"
RAW_NEW = BASE / "raw"
META_OLD = ROOT / "metadata" / "experiment_manifest.csv"
META_NEW = BASE / "metadata" / "experiment_manifest_rebuild.csv"
OUT = BASE / "processed"
CLASSES = ["normal", "pfcp_flood", "registration_flood", "deregistration_flood"]
Y = {c: i for i, c in enumerate(CLASSES)}
N = 17
WINDOW = 30
STRIDE = 5
torch.manual_seed(SEED)
torch.set_num_threads(2)
RNG = np.random.default_rng(SEED)


@dataclass
class Sample:
    sample_id: str
    run_id: str
    start_ms: int
    end_ms: int
    phase: str
    label: str
    y: int
    state: np.ndarray
    raw: np.ndarray


def mkdirs():
    for d in ["metrics", "config", "notes"]:
        (OUT / d).mkdir(parents=True, exist_ok=True)


def write_csv(path: Path, rows: list[dict], fields: list[str]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fields})


def write_json(path: Path, obj: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True), encoding="utf-8")


def suffix(attack_type: str) -> str:
    return "normal" if attack_type == "none" else attack_type


def load_manifest_old():
    df = pd.read_csv(META_OLD)
    df = df[~df.run_id.isin(["run_001", "run_002", "run_003", "run_004"])].copy()
    return df.sort_values("run_id").reset_index(drop=True)


def split_old(mani):
    tr, va = [], []
    for _, g in mani.groupby("attack_type", sort=True):
        runs = sorted(g.run_id.tolist())
        ntr = int(round(len(runs) * 0.75))
        tr += runs[:ntr]
        va += runs[ntr:]
    return set(tr), set(va)


def raw_path(row, rebuild=False):
    if rebuild:
        return RAW_NEW / f"{row.run_id}_{suffix(row.attack_type)}.csv"
    return RAW_OLD / f"{row.run_id}_{suffix(row.attack_type)}.csv"


def load_run(row, rebuild=False):
    df = pd.read_csv(raw_path(row, rebuild))
    df = df.sort_values(["timestamp_unix_ms", "nf_name", "veth_name"])
    times = sorted(df.timestamp_unix_ms.unique())
    first = df[df.timestamp_unix_ms == times[0]].sort_values(["nf_name", "veth_name"])
    keys = list(zip(first.nf_name, first.veth_name))
    key_to_idx = {k: i for i, k in enumerate(keys)}
    nf = [k[0] for k in keys]
    veth = [k[1] for k in keys]
    arr = np.zeros((len(times), len(keys), 5), dtype=np.float32)
    meta = []
    prev = None
    for ti, ts in enumerate(times):
        sub = df[df.timestamp_unix_ms == ts]
        meta.append({"ts": int(ts), "phase": str(sub.phase.iloc[0])})
        cur = np.zeros((len(keys), 5), dtype=np.float32)
        for _, r in sub.iterrows():
            idx = key_to_idx[(r.nf_name, r.veth_name)]
            cur[idx] = [float(r.tx_bytes), float(r.rx_bytes), float(r.tx_packets), float(r.rx_packets), 1.0 if str(r.operstate).lower() == "up" else 0.0]
        if prev is None:
            delta = np.zeros_like(cur)
            delta[:, 4] = cur[:, 4]
        else:
            delta = cur - prev
            delta[:, :4] = np.maximum(delta[:, :4], 0)
            delta[:, 4] = cur[:, 4]
        arr[ti] = delta
        prev = cur
    return meta, arr, nf, veth


def make_state(raw):
    dtx, drx, dtxp, drxp, up = [raw[:, :, i] for i in range(5)]
    byte_load = dtx + drx
    pkt_load = dtxp + drxp
    avg_pkt = byte_load / (pkt_load + 1e-6)
    byte_imb = np.abs(dtx - drx) / (byte_load + 1e-6)
    pkt_imb = np.abs(dtxp - drxp) / (pkt_load + 1e-6)
    burst = np.zeros_like(byte_load)
    burst[1:] = np.abs(byte_load[1:] - byte_load[:-1])
    r = np.log1p(byte_load)
    g = np.log1p(pkt_load) + 0.15 * np.log1p(avg_pkt)
    b = byte_imb + 0.5 * pkt_imb + 0.05 * np.log1p(burst) + (1.0 - up)
    return np.stack([r, g, b], -1).astype(np.float32)


def build_samples(mani, rebuild=False, no_cross=True):
    samples, nf0, veth0 = [], None, None
    for _, row in mani.iterrows():
        meta, raw, nf, veth = load_run(row, rebuild)
        if nf0 is None:
            nf0, veth0 = nf, veth
        st = make_state(raw)
        label_run = "normal" if row.attack_type == "none" else row.attack_type
        for start in range(0, raw.shape[0] - WINDOW + 1, STRIDE):
            end = start + WINDOW
            phases = [m["phase"] for m in meta[start:end]]
            if no_cross and len(set(phases)) > 1:
                continue
            phase = phases[0] if no_cross else ("attack" if "attack" in phases else phases[-1])
            label = label_run if phase == "attack" and label_run != "normal" else "normal"
            samples.append(Sample(f"{row.run_id}_w{start:04d}", row.run_id, meta[start]["ts"], meta[end - 1]["ts"], phase, label, Y[label], st[start:end].copy(), raw[start:end].copy()))
    return samples, nf0, veth0


def compute_pi(samples):
    n = samples[0].state.shape[1]
    series, desc = [[] for _ in range(n)], []
    for i in range(n):
        loads, bursts, imbs = [], [], []
        for s in samples:
            dtx, drx = s.raw[:, i, 0], s.raw[:, i, 1]
            load = dtx + drx
            loads.append(load)
            bursts.append(float(np.abs(np.diff(load)).mean()))
            imbs.append(float((np.abs(dtx - drx) / (load + 1e-6)).mean()))
            series[i].extend(load.tolist())
        la = np.concatenate(loads)
        desc.append([la.mean(), la.std(), np.mean(bursts), np.mean(imbs)])
    corr = np.eye(n)
    for i in range(n):
        for j in range(i + 1, n):
            a, b = np.asarray(series[i]), np.asarray(series[j])
            corr[i, j] = corr[j, i] = 0 if a.std() == 0 or b.std() == 0 else np.nan_to_num(np.corrcoef(a, b)[0, 1])
    q = np.concatenate([np.asarray(desc), corr], 1)
    qz = (q - q.mean(0)) / (q.std(0) + 1e-9)
    dist = euclidean_distances(qz)
    sig = np.median(dist[dist > 0]) if np.any(dist > 0) else 1
    sim = np.exp(-(dist**2) / (2 * sig**2))
    np.fill_diagonal(sim, 0)
    vals, vec = eigh(np.diag(sim.sum(1)) - sim)
    return np.argsort(vec[:, 1]), sim


def lc(sim, order):
    return float(np.mean([sim[order[i], order[i + 1]] for i in range(len(order) - 1)]))


def xy(samples, runs, kind, order=None):
    ss = [s for s in samples if s.run_id in runs] if runs is not None else list(samples)
    y = np.asarray([s.y for s in ss])
    if kind == "raw_seq":
        x = np.asarray([s.raw.reshape(WINDOW, -1) for s in ss], dtype=np.float32)
    elif kind == "state_tensor":
        x = np.asarray([s.state[:, order, :] if order is not None else s.state for s in ss], dtype=np.float32)
    elif kind == "state_flat":
        x = np.asarray([(s.state[:, order, :] if order is not None else s.state).reshape(-1) for s in ss], dtype=np.float32)
    else:
        raise ValueError(kind)
    return ss, x, y


def scale_train(xtr, xva, xte, axes):
    mean = xtr.mean(axis=axes, keepdims=True)
    std = xtr.std(axis=axes, keepdims=True) + 1e-6
    return (xtr - mean) / std, (xva - mean) / std, (xte - mean) / std


class GRU(nn.Module):
    def __init__(self, dim, hidden=64):
        super().__init__()
        self.gru = nn.GRU(dim, hidden, batch_first=True)
        self.head = nn.Linear(hidden, 4)

    def forward(self, x):
        _, h = self.gru(x)
        return self.head(h[-1])


class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(), nn.BatchNorm2d(16), nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d((1, 1)))
        self.head = nn.Linear(32, 4)

    def forward(self, x):
        x = x.permute(0, 3, 1, 2).contiguous()
        return self.head(self.net(x).flatten(1))


class TSG(nn.Module):
    def __init__(self, hidden=64, dropout=0.2):
        super().__init__()
        self.gate = nn.Sequential(nn.Linear(3, 12), nn.ReLU(), nn.Linear(12, 3))
        self.dw = nn.Conv2d(3, 3, 3, padding=1, groups=3)
        self.pw = nn.Conv2d(3, hidden, 1)
        self.drop = nn.Dropout(dropout)
        self.temporal = nn.Conv2d(hidden, hidden, (5, 1), padding=(2, 0))
        self.attn = nn.Linear(hidden, 1)
        self.head = nn.Linear(hidden, 4)

    def forward(self, x):
        w = torch.softmax(self.gate(x.mean((1, 2))), dim=1).view(-1, 1, 1, 3)
        x = (x * w).permute(0, 3, 1, 2).contiguous()
        z = torch.relu(self.pw(torch.relu(self.dw(x))))
        z = self.drop(torch.relu(self.temporal(z))).mean(3).permute(0, 2, 1)
        a = torch.softmax(self.attn(z).squeeze(-1), dim=1)
        return self.head((z * a.unsqueeze(-1)).sum(1))


def train_torch(model, xtr, ytr, xva, yva, xte, yte, epochs=24, lr=1e-3, class_weighted=True, patience=5):
    loader = DataLoader(TensorDataset(torch.tensor(xtr, dtype=torch.float32), torch.tensor(ytr, dtype=torch.long)), batch_size=128, shuffle=True, generator=torch.Generator().manual_seed(SEED))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    if class_weighted:
        counts = np.bincount(ytr, minlength=4)
        weights = counts.sum() / np.maximum(counts, 1)
        loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(weights / weights.mean(), dtype=torch.float32))
    else:
        loss_fn = nn.CrossEntropyLoss()
    best, best_f1, stale = None, -1, 0
    for _ in range(epochs):
        model.train()
        for xb, yb in loader:
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
        pred_va = infer_torch(model, xva)[1]
        vf1 = f1_score(yva, pred_va, average="macro", zero_division=0)
        if vf1 > best_f1:
            best_f1, stale = vf1, 0
            best = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= patience:
                break
    if best:
        model.load_state_dict(best)
    prob, pred = infer_torch(model, xte)
    return model, prob, pred, best_f1


def infer_torch(model, x):
    model.eval()
    with torch.no_grad():
        prob = torch.softmax(model(torch.tensor(x, dtype=torch.float32)), 1).numpy()
    return prob, prob.argmax(1)


def metric(y, pred):
    return {
        "accuracy": accuracy_score(y, pred),
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "macro_f1": f1_score(y, pred, average="macro", zero_division=0),
        "weighted_f1": f1_score(y, pred, average="weighted", zero_division=0),
    }


def fmt(d):
    return {k: f"{v:.6f}" if isinstance(v, float) else v for k, v in d.items()}


def size_mb(obj):
    return len(pickle.dumps(obj)) / 1024 / 1024


def torch_size(model):
    buf = pickle.dumps({k: v.detach().numpy() for k, v in model.state_dict().items()})
    return len(buf) / 1024 / 1024


def per_class_rows(model, reorder, pi_source, y, pred):
    p, r, f, sup = precision_recall_fscore_support(y, pred, labels=range(4), zero_division=0)
    return [{"model": model, "reordering": reorder, "pi_source": pi_source, "class": CLASSES[i], "precision": f"{p[i]:.6f}", "recall": f"{r[i]:.6f}", "f1": f"{f[i]:.6f}", "support": int(sup[i])} for i in range(4)]


def cm_rows(model, reorder, pi_source, y, pred):
    cm = confusion_matrix(y, pred, labels=range(4))
    rows = []
    for i in range(4):
        denom = cm[i].sum() or 1
        for j in range(4):
            rows.append({"model": model, "reordering": reorder, "pi_source": pi_source, "true_label": CLASSES[i], "pred_label": CLASSES[j], "count": int(cm[i, j]), "normalized_by_true": f"{cm[i, j]/denom:.6f}"})
    return rows


def online(prob, samples, model, reorder, pi_source):
    events = []
    for rid in sorted({s.run_id for s in samples}):
        idxs = [i for i, s in enumerate(samples) if s.run_id == rid]
        attack = [samples[i] for i in idxs if samples[i].phase == "attack"]
        if not attack:
            continue
        start = min(s.start_ms for s in attack)
        c, alarm, false = 0, None, False
        for i in idxs:
            s = samples[i]
            pa = 1 - prob[i, Y["normal"]]
            pred = pa >= 0.5
            c = c + 1 if pred else 0
            if pred and s.end_ms < start:
                false = True
            if c >= 2 and alarm is None:
                alarm = s.end_ms
        det = alarm is not None and alarm >= start
        events.append({"attack_type": attack[0].label, "delay": (alarm - start) / 1000 if det else None, "det": det, "false": false})
    rows = []
    for at in sorted({e["attack_type"] for e in events}):
        ev = [e for e in events if e["attack_type"] == at]
        delays = np.asarray([e["delay"] for e in ev if e["det"]], dtype=float)
        rows.append({"model": model, "reordering": reorder, "pi_source": pi_source, "attack_type": at, "detection_rate": f"{sum(e['det'] for e in ev)/len(ev):.6f}", "mean_delay_sec": f"{delays.mean():.6f}", "p95_delay_sec": f"{np.percentile(delays,95):.6f}", "recall_at_10s": f"{np.mean(delays<=10):.6f}", "recall_at_20s": f"{np.mean(delays<=20):.6f}", "recall_at_30s": f"{np.mean(delays<=30):.6f}", "recall_at_60s": f"{np.mean(delays<=60):.6f}", "far_per_hour": f"{sum(e['false'] for e in ev)/(len(ev)*30/3600):.6f}"})
    return rows


def main():
    old = load_manifest_old()
    new = pd.read_csv(META_NEW).sort_values("run_id")
    train_runs, val_runs = split_old(old)
    train_samples, _, _ = build_samples(old[old.run_id.isin(train_runs)])
    val_samples, _, _ = build_samples(old[old.run_id.isin(val_runs)])
    test_samples, _, _ = build_samples(new, rebuild=True)
    old_pi, old_sim = compute_pi(train_samples)
    rebuild_pi, rebuild_sim = compute_pi([s for s in test_samples if s.phase in {"warmup", "normal"}])

    def X(samples, kind, order=None):
        if kind == "raw":
            return np.asarray([s.raw.reshape(WINDOW, -1) for s in samples], dtype=np.float32)
        if kind == "state":
            return np.asarray([s.state[:, order, :] if order is not None else s.state for s in samples], dtype=np.float32)
        if kind == "flat":
            return np.asarray([(s.state[:, order, :] if order is not None else s.state).reshape(-1) for s in samples], dtype=np.float32)
    ytr = np.asarray([s.y for s in train_samples])
    yva = np.asarray([s.y for s in val_samples])
    yte = np.asarray([s.y for s in test_samples])

    results, perclass, cms, online_rows = [], [], [], []
    model_manifest = {}

    def add_result(name, reorder, pi_source, pred, prob, inf, size, params):
        mt = metric(yte, pred)
        results.append({"model": name, "reordering": reorder, "pi_source": pi_source, **fmt(mt), "inference_ms_per_window": f"{inf:.6f}", "model_size_MB": f"{size:.6f}", "num_parameters": params})
        perclass.extend(per_class_rows(name, reorder, pi_source, yte, pred))
        cms.extend(cm_rows(name, reorder, pi_source, yte, pred))
        online_rows.extend(online(prob, test_samples, name, reorder, pi_source))
        model_manifest[name] = {"macro_f1": mt["macro_f1"], "pi_source": pi_source, "reordering": reorder}

    # RF
    rf = RandomForestClassifier(n_estimators=240, random_state=SEED, n_jobs=-1, class_weight="balanced")
    xtr, xte = X(train_samples, "flat", old_pi), X(test_samples, "flat", old_pi)
    rf.fit(xtr, ytr)
    t0 = time.perf_counter()
    prob = rf.predict_proba(xte)
    inf = (time.perf_counter() - t0) * 1000 / len(xte)
    add_result("StateImg-RF", "pi_star", "old_pi_star", prob.argmax(1), prob, inf, size_mb(rf), "")

    # GRU
    xtr, xva, xte = X(train_samples, "raw"), X(val_samples, "raw"), X(test_samples, "raw")
    mean, std = xtr.mean((0, 1), keepdims=True), xtr.std((0, 1), keepdims=True) + 1e-6
    xtr, xva, xte = (xtr - mean) / std, (xva - mean) / std, (xte - mean) / std
    gru, prob, pred, _ = train_torch(GRU(xtr.shape[-1]), xtr, ytr, xva, yva, xte, yte, epochs=24, lr=1e-3)
    t0 = time.perf_counter(); prob, pred = infer_torch(gru, xte); inf = (time.perf_counter()-t0)*1000/len(xte)
    add_result("RawSeq-GRU", "none", "none", pred, prob, inf, torch_size(gru), sum(p.numel() for p in gru.parameters()))

    # CNN none and Pi
    for name, order, source in [("StateImg-CNN", None, "none"), ("StateImg-CNN-Pi", old_pi, "old_pi_star")]:
        xtr, xva, xte = X(train_samples, "state", order), X(val_samples, "state", order), X(test_samples, "state", order)
        mean, std = xtr.mean((0, 1, 2), keepdims=True), xtr.std((0, 1, 2), keepdims=True) + 1e-6
        xtr, xva, xte = (xtr - mean) / std, (xva - mean) / std, (xte - mean) / std
        cnn, prob, pred, _ = train_torch(CNN(), xtr, ytr, xva, yva, xte, yte, epochs=24, lr=1e-3)
        t0 = time.perf_counter(); prob, pred = infer_torch(cnn, xte); inf = (time.perf_counter()-t0)*1000/len(xte)
        add_result(name, "none" if order is None else "pi_star", source, pred, prob, inf, torch_size(cnn), sum(p.numel() for p in cnn.parameters()))

    # TSG tuning
    tuning_rows = []
    best = None
    for re_name, order, source in [("none", None, "none"), ("pi_star", old_pi, "old_pi_star")]:
        for lr in [1e-3, 5e-4, 1e-4]:
            for hidden in [32, 48, 64]:
                for dropout in ([0.2] if re_name == "none" else [0.1, 0.2]):
                    xtr, xva, xte = X(train_samples, "state", order), X(val_samples, "state", order), X(test_samples, "state", order)
                    mean, std = xtr.mean((0, 1, 2), keepdims=True), xtr.std((0, 1, 2), keepdims=True) + 1e-6
                    xtrn, xvan, xten = (xtr - mean) / std, (xva - mean) / std, (xte - mean) / std
                    print(f"tuning TSG reordering={re_name} lr={lr} hidden={hidden} dropout={dropout}", flush=True)
                    model, prob, pred, val_f1 = train_torch(TSG(hidden, dropout), xtrn, ytr, xvan, yva, xten, yte, epochs=30, lr=lr, class_weighted=True, patience=5)
                    test_f1 = f1_score(yte, pred, average="macro", zero_division=0)
                    tuning_rows.append({"model": "TSG-Net", "reordering": re_name, "epochs": 30, "lr": lr, "hidden_channels": hidden, "dropout": dropout, "class_weighted": "true", "val_macro_f1": f"{val_f1:.6f}", "test_macro_f1": f"{test_f1:.6f}", "notes": "veth rebuild tuning"})
                    if source == "old_pi_star" and (best is None or val_f1 > best[0]):
                        best = (val_f1, model, prob, pred, xten, mean, std, hidden, dropout, lr)
    write_csv(OUT / "metrics" / "tsgnet_tuning_results.csv", tuning_rows, ["model", "reordering", "epochs", "lr", "hidden_channels", "dropout", "class_weighted", "val_macro_f1", "test_macro_f1", "notes"])
    _, tsg, prob, pred, xte_best, _, _, hidden, dropout, lr = best
    t0 = time.perf_counter(); prob, pred = infer_torch(tsg, xte_best); inf = (time.perf_counter()-t0)*1000/len(xte_best)
    add_result("TSG-Net-Pi", "pi_star", "old_pi_star", pred, prob, inf, torch_size(tsg), sum(p.numel() for p in tsg.parameters()))

    # Rebuild Pi consistency: train CNN/TSG with old train and evaluate three orders.
    pi_rows = []
    for label, order, sim in [("none", None, old_sim), ("old_pi_star", old_pi, old_sim), ("rebuild_pi_star", rebuild_pi, rebuild_sim)]:
        xtr, xva, xte = X(train_samples, "state", order), X(val_samples, "state", order), X(test_samples, "state", order)
        mean, std = xtr.mean((0, 1, 2), keepdims=True), xtr.std((0, 1, 2), keepdims=True) + 1e-6
        xtr, xva, xte = (xtr - mean) / std, (xva - mean) / std, (xte - mean) / std
        cnn, probc, predc, _ = train_torch(CNN(), xtr, ytr, xva, yva, xte, yte, epochs=12)
        tsg2, probt, predt, _ = train_torch(TSG(48, 0.2), xtr, ytr, xva, yva, xte, yte, epochs=12)
        order_for_lc = np.arange(N) if order is None else order
        pi_rows.append({"pi_source": label, "local_consistency": f"{lc(sim, order_for_lc):.6f}", "macro_f1_cnn": f"{f1_score(yte, predc, average='macro', zero_division=0):.6f}", "macro_f1_tsgnet": f"{f1_score(yte, predt, average='macro', zero_division=0):.6f}", "notes": "old train, rebuild test"})
    write_csv(OUT / "metrics" / "rebuild_pi_consistency.csv", pi_rows, ["pi_source", "local_consistency", "macro_f1_cnn", "macro_f1_tsgnet", "notes"])

    write_csv(OUT / "metrics" / "veth_rebuild_validation_results.csv", results, ["model", "reordering", "pi_source", "accuracy", "balanced_accuracy", "macro_f1", "weighted_f1", "inference_ms_per_window", "model_size_MB", "num_parameters"])
    write_csv(OUT / "metrics" / "veth_rebuild_per_class_metrics.csv", perclass, ["model", "reordering", "pi_source", "class", "precision", "recall", "f1", "support"])
    write_csv(OUT / "metrics" / "veth_rebuild_confusion_matrix.csv", cms, ["model", "reordering", "pi_source", "true_label", "pred_label", "count", "normalized_by_true"])
    write_csv(OUT / "metrics" / "rebuild_online_detection_results.csv", online_rows, ["model", "reordering", "pi_source", "attack_type", "detection_rate", "mean_delay_sec", "p95_delay_sec", "recall_at_10s", "recall_at_20s", "recall_at_30s", "recall_at_60s", "far_per_hour"])
    # Copy mapping change summary into processed metrics.
    import shutil
    shutil.copy(BASE / "metadata" / "veth_mapping_change_summary.csv", OUT / "metrics" / "veth_mapping_change_summary.csv")
    write_json(OUT / "config" / "rebuild_split_config.json", {"train_source": "dataset_open5gs/raw run_005..run_124", "test_source": "veth_rebuild_validation/raw", "seed": SEED})
    write_json(OUT / "config" / "rebuild_experiment_config.json", {"window_sec": WINDOW, "stride_sec": STRIDE, "sampling_interval_sec": 1, "classes": CLASSES})
    write_json(OUT / "models" / "model_manifest.json", model_manifest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
