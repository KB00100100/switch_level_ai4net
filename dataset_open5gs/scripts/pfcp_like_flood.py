#!/usr/bin/env python3
"""Generate PFCP-like UDP traffic toward Open5GS SMF/UPF UDP 8805.

The generated packets intentionally remain traffic-generator payloads for the
dataset; no PFCP/N4 fields are used as model input. Message-type cycling lets
the traffic approximate establishment, modification, and deletion floods at the
UDP/8805 endpoint level without claiming full protocol correctness.
"""

from __future__ import annotations

import argparse
import os
import socket
import time


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--targets", nargs="+", default=["172.22.0.7:8805", "172.22.0.8:8805"])
    parser.add_argument("--duration-sec", type=float, default=60.0)
    parser.add_argument("--pps", type=float, default=200.0, help="Total packets per second across all targets")
    parser.add_argument("--payload-bytes", type=int, default=96)
    parser.add_argument(
        "--message-types",
        nargs="+",
        type=int,
        default=[50, 52, 54],
        help="PFCP-like message types to cycle, e.g. 50 establishment, 52 modification, 54 deletion",
    )
    return parser.parse_args()


def parse_target(value: str) -> tuple[str, int]:
    host, port = value.rsplit(":", 1)
    return host, int(port)


def make_pfcp_like_payload(size: int, sequence: int, message_type: int) -> bytes:
    # PFCP-like header: version/spare flags, message type, length, sequence.
    header = bytes([0x20, message_type & 0xFF]) + max(size - 4, 0).to_bytes(2, "big")
    seq = sequence.to_bytes(3, "big", signed=False)[-3:] + b"\x00"
    body_len = max(size - len(header) - len(seq), 0)
    return header + seq + os.urandom(body_len)


def main() -> int:
    args = parse_args()
    targets = [parse_target(item) for item in args.targets]
    interval = 1.0 / args.pps if args.pps > 0 else 0.0
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    deadline = time.monotonic() + args.duration_sec
    sent = 0
    next_send = time.monotonic()

    while time.monotonic() < deadline:
        now = time.monotonic()
        if interval and now < next_send:
            time.sleep(min(next_send - now, 0.01))
            continue
        target = targets[sent % len(targets)]
        message_type = args.message_types[sent % len(args.message_types)]
        sock.sendto(make_pfcp_like_payload(args.payload_bytes, sent, message_type), target)
        sent += 1
        next_send += interval

    print(
        f"sent_packets={sent} targets={','.join(args.targets)} "
        f"pps={args.pps} message_types={','.join(map(str, args.message_types))}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
