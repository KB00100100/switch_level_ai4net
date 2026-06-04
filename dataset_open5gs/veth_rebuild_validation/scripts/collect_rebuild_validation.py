#!/usr/bin/env python3
"""Collect small validation set after real Docker/veth rebuild."""

from __future__ import annotations

import csv
import json
import os
import signal
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "veth_rebuild_validation"
RAW = BASE / "raw"
META = BASE / "metadata"
MAPPING = META / "veth_container_mapping_after.csv"
COLLECT = ROOT / "scripts" / "collect_veth_stats.py"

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
    "notes",
]
SCENARIO_FIELDS = ["run_id", "phase", "start_time_unix_ms", "end_time_unix_ms", "label", "attack_type"]


@dataclass(frozen=True)
class Plan:
    num: int
    attack_type: str
    intensity: str
    profile: str

    @property
    def run_id(self) -> str:
        return f"rebuild_run_{self.num:03d}"

    @property
    def suffix(self) -> str:
        return "normal" if self.attack_type == "none" else self.attack_type

    @property
    def raw_path(self) -> Path:
        return RAW / f"{self.run_id}_{self.suffix}.csv"

    @property
    def scenario_id(self) -> str:
        token = self.profile if self.attack_type == "none" else self.intensity
        return f"veth_rebuild_{self.suffix}_{token}_{self.num:03d}"


def plans() -> list[Plan]:
    return [
        Plan(1, "none", "none", "ping_only"),
        Plan(2, "none", "none", "curl_http_low"),
        Plan(3, "none", "none", "iperf3_low"),
        Plan(4, "pfcp_flood", "low", "pfcp_like_udp_8805_pps_200"),
        Plan(5, "pfcp_flood", "medium", "pfcp_like_udp_8805_pps_500"),
        Plan(6, "pfcp_flood", "high", "pfcp_like_udp_8805_pps_1000"),
        Plan(7, "registration_flood", "low", "ueransim_restart_low"),
        Plan(8, "registration_flood", "medium", "ueransim_restart_medium"),
        Plan(9, "registration_flood", "high", "ueransim_restart_high"),
        Plan(10, "deregistration_flood", "low", "nr_cli_deregister_low"),
        Plan(11, "deregistration_flood", "medium", "nr_cli_deregister_medium"),
        Plan(12, "deregistration_flood", "high", "nr_cli_deregister_high"),
    ]


def bg_command(plan: Plan) -> str:
    total = 180
    if plan.attack_type == "none":
        if plan.profile == "ping_only":
            return f"sudo docker exec nr_ue ping -I uesimtun0 -i 1 -c {total + 5} 8.8.8.8 >/dev/null || true"
        if plan.profile == "curl_http_low":
            return f"end=$((SECONDS+{total})); while [ $SECONDS -lt $end ]; do sudo docker exec nr_ue curl --interface uesimtun0 -L --max-time 8 -o /dev/null -s http://example.com/ || true; sleep 8; done"
        if plan.profile == "iperf3_low":
            return (
                "host_ip=$(hostname -I | awk '{print $1}'); "
                f"end=$((SECONDS+{total})); while [ $SECONDS -lt $end ]; do "
                "timeout 20 iperf3 -s -1 >/tmp/rebuild_iperf3_server.log 2>&1 & server_pid=$!; sleep 1; "
                "ue_ip=$(sudo docker exec nr_ue sh -lc \"ip -4 -o addr show dev uesimtun0 | awk '{print \\$4}' | cut -d/ -f1\" 2>/dev/null || true); "
                "if [ -n \"$ue_ip\" ]; then sudo docker exec nr_ue iperf3 -c $host_ip -B \"$ue_ip\" -t 10 -b 512K >/dev/null 2>&1 || true; fi; "
                "wait $server_pid 2>/dev/null || true; sleep 5; done"
            )
    if plan.attack_type == "pfcp_flood":
        pps = {"low": 200, "medium": 500, "high": 1000}[plan.intensity]
        return f"sleep 30; {ROOT}/scripts/pfcp_like_flood.py --targets 172.22.0.7:8805 172.22.0.8:8805 --duration-sec 120 --pps {pps} --payload-bytes 96; sleep 30"
    if plan.attack_type == "registration_flood":
        stop, run = {"low": ("1", "5"), "medium": ("1", "3"), "high": ("0.5", "1.8")}[plan.intensity]
        return f"sleep 30; DURATION_SEC=120 STOP_SLEEP_SEC={stop} RUN_SLEEP_SEC={run} {ROOT}/scripts/run_ueransim_registration_loop.sh; sleep 30"
    if plan.attack_type == "deregistration_flood":
        sleep_sec = {"low": "5", "medium": "3", "high": "1.5"}[plan.intensity]
        iterations = max(1, int(120 / float(sleep_sec)))
        return f"sleep 30; ITERATIONS={iterations} SLEEP_SEC={sleep_sec} {ROOT}/scripts/run_ueransim_deregistration_loop.sh; sleep 30"
    raise ValueError(plan)


def segments(plan: Plan) -> list[dict]:
    if plan.attack_type == "none":
        return [
            {"duration_sec": 30, "phase": "warmup", "label": "normal", "attack_type": "none", "attack_intensity": "none"},
            {"duration_sec": 120, "phase": "normal", "label": "normal", "attack_type": "none", "attack_intensity": "none"},
            {"duration_sec": 30, "phase": "recovery", "label": "normal", "attack_type": "none", "attack_intensity": "none"},
        ]
    return [
        {"duration_sec": 30, "phase": "warmup", "label": "normal", "attack_type": "none", "attack_intensity": "none"},
        {"duration_sec": 120, "phase": "attack", "label": "abnormal", "attack_type": plan.attack_type, "attack_intensity": plan.intensity},
        {"duration_sec": 30, "phase": "recovery", "label": "normal", "attack_type": "none", "attack_intensity": "none"},
    ]


def restore_ue() -> None:
    subprocess.run(
        [
            "sudo",
            "docker",
            "exec",
            "nr_ue",
            "sh",
            "-lc",
            "if ! pgrep -a nr-ue >/dev/null || ! ip -4 -o addr show dev uesimtun0 >/dev/null 2>&1; then pkill -TERM nr-ue 2>/dev/null || true; sleep 1; cd /UERANSIM/build && ./nr-ue -c ../config/ueransim-ue.yaml >/tmp/nr-ue-rebuild-restore.log 2>&1 & fi",
        ],
        check=False,
    )
    time.sleep(8)


def read_rows(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_metadata(plan: Plan) -> None:
    rows = read_rows(plan.raw_path)
    start = min(int(r["timestamp_unix_ms"]) for r in rows)
    end = max(int(r["timestamp_unix_ms"]) for r in rows)
    label = "normal" if plan.attack_type == "none" else "abnormal"
    manifest_path = META / "experiment_manifest_rebuild.csv"
    scenario_path = META / "scenarios_rebuild.csv"
    manifest = read_rows(manifest_path) if manifest_path.exists() else []
    manifest = [r for r in manifest if r["run_id"] != plan.run_id]
    manifest.append(
        {
            "run_id": plan.run_id,
            "scenario_id": plan.scenario_id,
            "start_time_unix_ms": str(start),
            "end_time_unix_ms": str(end),
            "label": label,
            "attack_type": "none" if plan.attack_type == "none" else plan.attack_type,
            "attack_intensity": "none" if plan.attack_type == "none" else plan.intensity,
            "ue_count": "1",
            "traffic_profile": plan.profile,
            "sampling_interval_ms": "1000",
            "notes": "real Docker compose down/up veth rebuild validation set",
        }
    )
    manifest.sort(key=lambda r: r["run_id"])
    with manifest_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS)
        w.writeheader()
        w.writerows(manifest)
    scenarios = read_rows(scenario_path) if scenario_path.exists() else []
    scenarios = [r for r in scenarios if r["run_id"] != plan.run_id]
    for phase in ["warmup", "normal", "attack", "recovery"]:
        phase_rows = [r for r in rows if r["phase"] == phase]
        if not phase_rows:
            continue
        scenarios.append(
            {
                "run_id": plan.run_id,
                "phase": phase,
                "start_time_unix_ms": str(min(int(r["timestamp_unix_ms"]) for r in phase_rows)),
                "end_time_unix_ms": str(max(int(r["timestamp_unix_ms"]) for r in phase_rows)),
                "label": phase_rows[0]["label"],
                "attack_type": phase_rows[0]["attack_type"],
            }
        )
    scenarios.sort(key=lambda r: (r["run_id"], {"warmup": 0, "normal": 1, "attack": 1, "recovery": 2}.get(r["phase"], 9)))
    with scenario_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=SCENARIO_FIELDS)
        w.writeheader()
        w.writerows(scenarios)


def collect(plan: Plan) -> None:
    if plan.raw_path.exists():
        print(f"skip existing {plan.raw_path.name}", flush=True)
        return
    print(f"=== {plan.run_id} {plan.attack_type} {plan.intensity} {plan.profile} ===", flush=True)
    restore_ue()
    proc = subprocess.Popen(["bash", "-lc", bg_command(plan)], preexec_fn=os.setsid)
    try:
        subprocess.run(
            [
                "sudo",
                str(COLLECT),
                "--mapping",
                str(MAPPING),
                "--output",
                str(plan.raw_path),
                "--run-id",
                plan.run_id,
                "--scenario-id",
                plan.scenario_id,
                "--segments",
                json.dumps(segments(plan), separators=(",", ":")),
                "--sampling-interval-ms",
                "1000",
            ],
            check=True,
        )
    finally:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
        restore_ue()
    write_metadata(plan)


def main() -> int:
    RAW.mkdir(exist_ok=True)
    for plan in plans():
        collect(plan)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
