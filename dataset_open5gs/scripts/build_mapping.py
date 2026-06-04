#!/usr/bin/env python3
"""Build Docker container to host-side veth mapping for Open5GS datasets."""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import subprocess
import sys
from pathlib import Path


FIELDS = [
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


NF_ALIASES = {
    "amf": "AMF",
    "smf": "SMF",
    "upf": "UPF",
    "nrf": "NRF",
    "ausf": "AUSF",
    "udm": "UDM",
    "udr": "UDR",
    "pcf": "PCF",
    "nssf": "NSSF",
    "bsf": "BSF",
    "scp": "SCP",
    "webui": "WEBUI",
    "mongo": "MONGO",
    "metrics": "METRICS",
    "grafana": "GRAFANA",
    "nr_gnb": "NR_GNB",
    "nr-gnb": "NR_GNB",
    "nr_ue": "NR_UE",
    "nr-ue": "NR_UE",
}


def run_json(command: list[str]) -> object:
    result = subprocess.run(command, check=True, text=True, capture_output=True)
    return json.loads(result.stdout)


def run_text(command: list[str]) -> str:
    result = subprocess.run(command, check=True, text=True, capture_output=True)
    return result.stdout


def docker_cmd() -> list[str]:
    if os.geteuid() == 0:
        return ["docker"]
    return ["sudo", "docker"]


def list_containers(network: str | None) -> list[str]:
    cmd = docker_cmd() + ["ps", "--format", "{{.Names}}"]
    names = [line.strip() for line in run_text(cmd).splitlines() if line.strip()]
    if not network:
        return names

    selected: list[str] = []
    for name in names:
        info = inspect_container(name)
        if network in info.get("NetworkSettings", {}).get("Networks", {}):
            selected.append(name)
    return selected


def inspect_container(name: str) -> dict:
    payload = run_json(docker_cmd() + ["inspect", name])
    if not payload:
        raise RuntimeError(f"docker inspect returned no data for {name}")
    return payload[0]


def host_ifindex_to_name() -> dict[int, str]:
    mapping: dict[int, str] = {}
    for entry in Path("/sys/class/net").iterdir():
        try:
            ifindex = int((entry / "ifindex").read_text().strip())
        except (OSError, ValueError):
            continue
        mapping[ifindex] = entry.name
    return mapping


def container_interfaces(pid: int) -> list[dict[str, str]]:
    # Reading /sys/class/net after only nsenter-ing the network namespace still
    # observes the host mount namespace. Use iproute2 inside the netns instead.
    output = run_text(["sudo", "nsenter", "-t", str(pid), "-n", "ip", "-o", "link", "show"])
    rows: list[dict[str, str]] = []
    for line in output.splitlines():
        match = re.match(
            r"^\s*(?P<ifindex>\d+):\s+(?P<ifname>[^:@]+)(?:@if(?P<host_ifindex>\d+))?:.*link/\S+\s+(?P<mac>[0-9a-fA-F:]{17})",
            line,
        )
        if not match:
            continue
        ifname = match.group("ifname")
        if ifname == "lo":
            continue
        rows.append(
            {
                "container_ifname": ifname,
                "container_ifindex": match.group("ifindex"),
                "host_ifindex": match.group("host_ifindex") or "",
                "mac": match.group("mac").lower(),
            }
        )
    return rows


def normalize_nf_name(container_name: str) -> str:
    key = container_name.lower().replace("open5gs-", "").replace("open5gs_", "")
    return NF_ALIASES.get(key, key.upper())


def network_by_mac(info: dict) -> dict[str, dict]:
    networks = info.get("NetworkSettings", {}).get("Networks", {})
    by_mac: dict[str, dict] = {}
    for name, data in networks.items():
        mac = str(data.get("MacAddress", "")).lower()
        if mac:
            by_mac[mac] = {"name": name, "data": data}
    return by_mac


def build_rows(run_id: str, network: str | None) -> list[dict[str, str]]:
    host_indexes = host_ifindex_to_name()
    rows: list[dict[str, str]] = []
    for container_name in list_containers(network):
        info = inspect_container(container_name)
        state = info.get("State", {})
        pid = int(state.get("Pid") or 0)
        if pid <= 0:
            continue
        by_mac = network_by_mac(info)
        for iface in container_interfaces(pid):
            net = by_mac.get(iface["mac"], {})
            bridge_name = net.get("name", "")
            if network and bridge_name != network:
                continue
            net_data = net.get("data", {})
            host_ifindex_text = iface["host_ifindex"]
            host_ifindex = int(host_ifindex_text) if host_ifindex_text else -1
            rows.append(
                {
                    "run_id": run_id,
                    "container_name": container_name,
                    "nf_name": normalize_nf_name(container_name),
                    "bridge_name": bridge_name,
                    "veth_name": host_indexes.get(host_ifindex, ""),
                    "container_ifname": iface["container_ifname"],
                    "container_ifindex": iface["container_ifindex"],
                    "host_ifindex": host_ifindex_text,
                    "ipv4": str(net_data.get("IPAddress", "")),
                    "mac": iface["mac"],
                }
            )
    return sorted(rows, key=lambda row: (row["bridge_name"], row["nf_name"], row["container_name"], row["container_ifname"]))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default="run_001")
    parser.add_argument("--network", default="docker_open5gs_default")
    parser.add_argument("--output", default="../metadata/veth_container_mapping.csv")
    args = parser.parse_args()

    rows = build_rows(args.run_id, args.network)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    missing = [row for row in rows if not row["veth_name"]]
    print(f"wrote {len(rows)} mapping rows to {output}")
    if missing:
        print(f"warning: {len(missing)} rows did not resolve host veth names", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
