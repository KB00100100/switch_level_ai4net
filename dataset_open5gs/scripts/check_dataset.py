#!/usr/bin/env python3
"""Validate Open5GS veth telemetry dataset files."""

from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path


RAW_FIELDS = [
    "timestamp_unix_ms",
    "run_id",
    "scenario_id",
    "phase",
    "label",
    "attack_type",
    "attack_intensity",
    "container_name",
    "nf_name",
    "bridge_name",
    "veth_name",
    "operstate",
    "tx_bytes",
    "rx_bytes",
    "tx_packets",
    "rx_packets",
]

MAPPING_FIELDS = [
    "run_id",
    "container_name",
    "nf_name",
    "bridge_name",
    "veth_name",
    "container_ifname",
    "container_ifindex",
    "host_ifindex",
    "ipv4",
    "mac",
]

LABELS = {"normal", "abnormal"}
ATTACK_TYPES = {"none", "pfcp_flood", "registration_flood", "deregistration_flood"}
ATTACK_INTENSITIES = {"none", "low", "medium", "high", "unknown"}
PHASES = {"warmup", "normal", "attack", "recovery"}
EXPECTED_VETHS = 17

MANIFEST_FIELDS = [
    "run_id",
    "scenario_id",
    "start_time_unix_ms",
    "end_time_unix_ms",
    "label",
    "attack_type",
    "attack_intensity",
    "ue_count",
    "traffic_profile",
    "sampling_interval_ms",
    "batch_id",
    "collection_date",
    "duration_sec",
    "notes",
]

SCENARIO_FIELDS = [
    "run_id",
    "phase",
    "start_time_unix_ms",
    "end_time_unix_ms",
    "label",
    "attack_type",
]


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def require_header(path: Path, expected: list[str]) -> None:
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader, [])
    if header != expected:
        raise SystemExit(f"{path}: invalid header\nexpected={expected}\nactual={header}")


def validate_raw(path: Path) -> tuple[int, dict[str, dict[str, int]], dict[str, object]]:
    require_header(path, RAW_FIELDS)
    rows = read_csv(path)
    if not rows:
        raise SystemExit(f"{path}: no data rows")

    per_veth: dict[str, list[dict[str, str]]] = defaultdict(list)
    changes: dict[str, dict[str, int]] = defaultdict(lambda: {"tx_delta": 0, "rx_delta": 0, "samples": 0})
    timestamps: dict[int, set[str]] = defaultdict(set)
    phases: set[str] = set()
    labels: set[str] = set()
    attack_types: set[str] = set()
    intensities: set[str] = set()
    run_ids: set[str] = set()
    scenario_ids: set[str] = set()

    last_ts = None
    for row in rows:
        if row["label"] not in LABELS:
            raise SystemExit(f"{path}: invalid label {row['label']}")
        if row["attack_type"] not in ATTACK_TYPES:
            raise SystemExit(f"{path}: invalid attack_type {row['attack_type']}")
        if row["attack_intensity"] not in ATTACK_INTENSITIES:
            raise SystemExit(f"{path}: invalid attack_intensity {row['attack_intensity']}")
        if row["phase"] not in PHASES:
            raise SystemExit(f"{path}: invalid phase {row['phase']}")

        ts = int(row["timestamp_unix_ms"])
        if last_ts is not None and ts < last_ts:
            raise SystemExit(f"{path}: timestamp decreased at {ts}")
        last_ts = ts

        for field in ("tx_bytes", "rx_bytes", "tx_packets", "rx_packets"):
            value = int(row[field])
            if value < 0:
                raise SystemExit(f"{path}: negative {field}={value}")

        per_veth[row["veth_name"]].append(row)
        timestamps[ts].add(row["veth_name"])
        phases.add(row["phase"])
        labels.add(row["label"])
        attack_types.add(row["attack_type"])
        intensities.add(row["attack_intensity"])
        run_ids.add(row["run_id"])
        scenario_ids.add(row["scenario_id"])

    if len(run_ids) != 1:
        raise SystemExit(f"{path}: expected one run_id, got {sorted(run_ids)}")
    if len(scenario_ids) != 1:
        raise SystemExit(f"{path}: expected one scenario_id, got {sorted(scenario_ids)}")
    if len(per_veth) != EXPECTED_VETHS:
        raise SystemExit(f"{path}: expected {EXPECTED_VETHS} veths, got {len(per_veth)}")

    sample_sizes = Counter(len(names) for names in timestamps.values())
    unified_sample_rounds = sample_sizes == Counter({EXPECTED_VETHS: len(timestamps)})
    if not unified_sample_rounds:
        # Legacy phase-1 runs were collected before same-round timestamp unification.
        # Keep validating monotonic counters and per-interface sample counts for them.
        print(f"warning: {path}: non-unified legacy timestamps: {dict(sample_sizes)}")

    for veth, vrows in per_veth.items():
        vrows.sort(key=lambda r: int(r["timestamp_unix_ms"]))
        changes[veth]["samples"] = len(vrows)
        if unified_sample_rounds and len(vrows) != len(timestamps):
            raise SystemExit(f"{path}: veth {veth} has {len(vrows)} samples, expected {len(timestamps)}")
        last_tx = int(vrows[0]["tx_bytes"])
        last_rx = int(vrows[0]["rx_bytes"])
        for row in vrows[1:]:
            tx = int(row["tx_bytes"])
            rx = int(row["rx_bytes"])
            if tx < last_tx:
                raise SystemExit(f"{path}: tx_bytes decreased for {veth}")
            if rx < last_rx:
                raise SystemExit(f"{path}: rx_bytes decreased for {veth}")
            changes[veth]["tx_delta"] += tx - last_tx
            changes[veth]["rx_delta"] += rx - last_rx
            last_tx, last_rx = tx, rx

    summary = {
        "run_id": next(iter(run_ids)),
        "scenario_id": next(iter(scenario_ids)),
        "start_time_unix_ms": min(timestamps),
        "end_time_unix_ms": max(timestamps),
        "sample_count": len(timestamps) if unified_sample_rounds else min(len(vrows) for vrows in per_veth.values()),
        "unified_sample_rounds": unified_sample_rounds,
        "phases": phases,
        "labels": labels,
        "attack_types": attack_types,
        "intensities": intensities,
    }
    return len(rows), dict(changes), summary


def validate_metadata(dataset: Path) -> tuple[dict[str, dict[str, str]], list[dict[str, str]]]:
    manifest = dataset / "metadata" / "experiment_manifest.csv"
    scenarios = dataset / "metadata" / "scenarios.csv"
    require_header(manifest, MANIFEST_FIELDS)
    require_header(scenarios, SCENARIO_FIELDS)
    manifest_rows = read_csv(manifest)
    scenario_rows = read_csv(scenarios)
    manifest_by_run = {row["run_id"]: row for row in manifest_rows}
    if len(manifest_by_run) != len(manifest_rows):
        raise SystemExit(f"{manifest}: duplicate run_id")
    return manifest_by_run, scenario_rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-dir", default=str(Path(__file__).resolve().parents[1]))
    args = parser.parse_args()

    dataset = Path(args.dataset_dir)
    mapping = dataset / "metadata" / "veth_container_mapping.csv"
    require_header(mapping, MAPPING_FIELDS)
    mapping_rows = read_csv(mapping)
    if not mapping_rows:
        raise SystemExit(f"{mapping}: no mapping rows")
    manifest_by_run, scenario_rows = validate_metadata(dataset)
    scenarios_by_run: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in scenario_rows:
        scenarios_by_run[row["run_id"]].append(row)

    raw_files = sorted((dataset / "raw").glob("run_*.csv"))
    if not raw_files:
        raise SystemExit(f"{dataset / 'raw'}: no raw run CSV files")

    print(f"mapping_rows={len(mapping_rows)}")
    class_counts: Counter[str] = Counter()
    intensity_counts: Counter[tuple[str, str]] = Counter()
    profile_counts: Counter[tuple[str, str]] = Counter()
    batch_counts: Counter[str] = Counter()
    for raw in raw_files:
        row_count, changes, summary = validate_raw(raw)
        run_id = str(summary["run_id"])
        if run_id not in manifest_by_run:
            raise SystemExit(f"{raw}: missing manifest row for {run_id}")
        if run_id not in scenarios_by_run:
            raise SystemExit(f"{raw}: missing scenarios rows for {run_id}")

        manifest_row = manifest_by_run[run_id]
        class_counts[manifest_row["attack_type"]] += 1
        intensity_counts[(manifest_row["attack_type"], manifest_row["attack_intensity"])] += 1
        profile_counts[(manifest_row["attack_type"], manifest_row["traffic_profile"])] += 1
        batch_counts[manifest_row.get("batch_id", "") or "unknown"] += 1
        for field in ("ue_count", "traffic_profile", "sampling_interval_ms"):
            if not manifest_row.get(field):
                raise SystemExit(f"{raw}: manifest has empty {field}")
        if "batch_id" in manifest_row and "collection_date" in manifest_row and "duration_sec" in manifest_row:
            if not manifest_row["batch_id"] or not manifest_row["collection_date"] or not manifest_row["duration_sec"]:
                raise SystemExit(f"{raw}: manifest batch/date/duration fields must not be empty")

        raw_start = int(summary["start_time_unix_ms"])
        raw_end = int(summary["end_time_unix_ms"])
        if int(manifest_row["start_time_unix_ms"]) != raw_start or int(manifest_row["end_time_unix_ms"]) != raw_end:
            raise SystemExit(f"{raw}: manifest time range does not match raw timestamps")

        raw_phase_ranges: dict[str, list[int]] = defaultdict(list)
        for row in read_csv(raw):
            raw_phase_ranges[row["phase"]].append(int(row["timestamp_unix_ms"]))
        for scenario in scenarios_by_run[run_id]:
            phase = scenario["phase"]
            if phase not in raw_phase_ranges:
                raise SystemExit(f"{raw}: scenario phase {phase} not present in raw")
            if int(scenario["start_time_unix_ms"]) != min(raw_phase_ranges[phase]):
                raise SystemExit(f"{raw}: scenario start mismatch for phase {phase}")
            if int(scenario["end_time_unix_ms"]) != max(raw_phase_ranges[phase]):
                raise SystemExit(f"{raw}: scenario end mismatch for phase {phase}")

        active = {
            veth: stats
            for veth, stats in changes.items()
            if stats["tx_delta"] > 0 or stats["rx_delta"] > 0
        }
        print(
            f"{raw.name}: rows={row_count}, samples={summary['sample_count']}, "
            f"veths={len(changes)}, active_veths={len(active)}, phases={','.join(sorted(summary['phases']))}"
        )
        for veth, stats in sorted(active.items()):
            print(
                f"  {veth}: samples={stats['samples']} "
                f"tx_delta={stats['tx_delta']} rx_delta={stats['rx_delta']}"
            )

    print("class_counts=" + ",".join(f"{k}:{v}" for k, v in sorted(class_counts.items())))
    print(
        "intensity_counts="
        + ",".join(f"{attack}/{intensity}:{count}" for (attack, intensity), count in sorted(intensity_counts.items()))
    )
    print("batch_counts=" + ",".join(f"{batch}:{count}" for batch, count in sorted(batch_counts.items())))
    print(
        "traffic_profile_counts="
        + ",".join(f"{attack}/{profile}:{count}" for (attack, profile), count in sorted(profile_counts.items()))
    )
    print("dataset_check=PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
