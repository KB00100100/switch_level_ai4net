#!/usr/bin/env python3
"""Collect raw host-side veth counters for Open5GS Docker containers."""

from __future__ import annotations

import argparse
import csv
import json
import signal
import sys
import time
from pathlib import Path


FIELDNAMES = [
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

VALID_LABELS = {"normal", "abnormal"}
VALID_ATTACK_TYPES = {"none", "pfcp_flood", "registration_flood", "deregistration_flood"}
VALID_ATTACK_INTENSITIES = {"none", "low", "medium", "high", "unknown"}
VALID_PHASES = {"warmup", "normal", "attack", "recovery"}

STOP = False


def handle_signal(signum, frame):  # noqa: ARG001
    global STOP
    STOP = True


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mapping", required=True, help="metadata/veth_container_mapping.csv")
    parser.add_argument("--output", required=True, help="raw/run_xxx_yyy.csv")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--scenario-id", required=True)
    parser.add_argument("--phase", default="normal", choices=sorted(VALID_PHASES))
    parser.add_argument("--label", default="normal", choices=sorted(VALID_LABELS))
    parser.add_argument("--attack-type", default="none", choices=sorted(VALID_ATTACK_TYPES))
    parser.add_argument(
        "--attack-intensity",
        default="none",
        choices=sorted(VALID_ATTACK_INTENSITIES),
    )
    parser.add_argument("--duration-sec", type=float, default=60.0)
    parser.add_argument("--sampling-interval-ms", type=int, default=1000)
    parser.add_argument(
        "--segments",
        help=(
            "Optional JSON list of phase segments. Each item must include duration_sec, "
            "phase, label, attack_type, and attack_intensity. When set, segment "
            "labels override --phase/--label/--attack-type/--attack-intensity."
        ),
    )
    return parser.parse_args()


def read_text(path: Path, default: str = "") -> str:
    try:
        return path.read_text(encoding="utf-8").strip()
    except FileNotFoundError:
        return default


def read_counter(veth_name: str, counter_name: str) -> int:
    value = read_text(Path("/sys/class/net") / veth_name / "statistics" / counter_name, "0")
    try:
        return int(value)
    except ValueError:
        return 0


def read_mapping(path: Path, run_id: str) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    selected = [row for row in rows if row.get("run_id") == run_id]
    return selected or rows


def parse_segments(args: argparse.Namespace) -> list[dict[str, object]]:
    if not args.segments:
        return [
            {
                "duration_sec": args.duration_sec,
                "phase": args.phase,
                "label": args.label,
                "attack_type": args.attack_type,
                "attack_intensity": args.attack_intensity,
            }
        ]

    try:
        segments = json.loads(args.segments)
    except json.JSONDecodeError as exc:
        raise SystemExit(f"--segments is not valid JSON: {exc}") from exc
    if not isinstance(segments, list) or not segments:
        raise SystemExit("--segments must be a non-empty JSON list")

    parsed: list[dict[str, object]] = []
    for idx, segment in enumerate(segments, start=1):
        if not isinstance(segment, dict):
            raise SystemExit(f"--segments item {idx} is not an object")
        try:
            duration_sec = float(segment["duration_sec"])
            phase = str(segment["phase"])
            label = str(segment["label"])
            attack_type = str(segment["attack_type"])
            attack_intensity = str(segment["attack_intensity"])
        except KeyError as exc:
            raise SystemExit(f"--segments item {idx} missing key: {exc}") from exc
        if duration_sec <= 0:
            raise SystemExit(f"--segments item {idx} has non-positive duration_sec")
        if phase not in VALID_PHASES:
            raise SystemExit(f"--segments item {idx} invalid phase: {phase}")
        if label not in VALID_LABELS:
            raise SystemExit(f"--segments item {idx} invalid label: {label}")
        if attack_type not in VALID_ATTACK_TYPES:
            raise SystemExit(f"--segments item {idx} invalid attack_type: {attack_type}")
        if attack_intensity not in VALID_ATTACK_INTENSITIES:
            raise SystemExit(f"--segments item {idx} invalid attack_intensity: {attack_intensity}")
        parsed.append(
            {
                "duration_sec": duration_sec,
                "phase": phase,
                "label": label,
                "attack_type": attack_type,
                "attack_intensity": attack_intensity,
            }
        )
    return parsed


def segment_for_elapsed(segments: list[dict[str, object]], elapsed: float) -> dict[str, object] | None:
    cursor = 0.0
    for segment in segments:
        cursor += float(segment["duration_sec"])
        if elapsed < cursor:
            return segment
    return None


def collect_row(
    mapping_row: dict[str, str],
    args: argparse.Namespace,
    timestamp_ms: int,
    segment: dict[str, object],
) -> dict[str, object]:
    veth_name = mapping_row["veth_name"]
    operstate = read_text(Path("/sys/class/net") / veth_name / "operstate", "unknown") or "unknown"
    return {
        "timestamp_unix_ms": timestamp_ms,
        "run_id": args.run_id,
        "scenario_id": args.scenario_id,
        "phase": segment["phase"],
        "label": segment["label"],
        "attack_type": segment["attack_type"],
        "attack_intensity": segment["attack_intensity"],
        "container_name": mapping_row["container_name"],
        "nf_name": mapping_row["nf_name"],
        "bridge_name": mapping_row["bridge_name"],
        "veth_name": veth_name,
        "operstate": operstate,
        "tx_bytes": read_counter(veth_name, "tx_bytes"),
        "rx_bytes": read_counter(veth_name, "rx_bytes"),
        "tx_packets": read_counter(veth_name, "tx_packets"),
        "rx_packets": read_counter(veth_name, "rx_packets"),
    }


def main() -> int:
    args = parse_args()
    signal.signal(signal.SIGINT, handle_signal)
    signal.signal(signal.SIGTERM, handle_signal)

    interval_sec = args.sampling_interval_ms / 1000.0
    if interval_sec <= 0:
        raise SystemExit("--sampling-interval-ms must be positive")
    segments = parse_segments(args)
    total_duration_sec = sum(float(segment["duration_sec"]) for segment in segments)

    mapping_rows = read_mapping(Path(args.mapping), args.run_id)
    if not mapping_rows:
        raise SystemExit(f"No rows found in mapping file: {args.mapping}")

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    start_monotonic = time.monotonic()
    next_sample = start_monotonic
    sample_count = 0

    with output_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDNAMES)
        writer.writeheader()
        while not STOP:
            now = time.monotonic()
            elapsed = now - start_monotonic
            segment = segment_for_elapsed(segments, elapsed)
            if elapsed >= total_duration_sec or segment is None:
                break
            if now < next_sample:
                time.sleep(min(next_sample - now, 0.05))
                continue

            timestamp_ms = int(time.time() * 1000)
            for mapping_row in mapping_rows:
                writer.writerow(collect_row(mapping_row, args, timestamp_ms, segment))
            fh.flush()

            sample_count += 1
            next_sample = start_monotonic + sample_count * interval_sec

    print(f"Wrote {output_path} using {len(mapping_rows)} interfaces")
    return 0


if __name__ == "__main__":
    sys.exit(main())
