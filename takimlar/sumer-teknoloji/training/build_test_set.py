#!/usr/bin/env python3
"""Builds the competition test set from recordings of a separate lab session that was NOT used in training.

    python build_test_set.py <recordings_dir> <test_set_dir> [--duration 15] [--per-class 40] [--cap CLASS=N ...]

- Each recording is cut into `--duration` second pieces; each piece is one sample (samples/<class>_<no>.pcap).
- An attack piece is dropped if the attacker (10.99.0.2) has no traffic in at least 3 windows (no empty/unlabelled samples).
- Anonymisation/cleanup: only Ethernet + IPv4 + TCP/UDP/ICMP headers are kept (payload dropped, original length
  preserved), MAC addresses are replaced by fixed fake values. Lab addresses (10.99.0.0/24) are private and
  fictional; they contain no personal data. ALL non-lab IPv4 addresses (LAN and internet servers in real
  recordings) are consistently mapped to 198.18.0.0/15 (RFC 2544 test range): the visited sites cannot be read
  from the test set; features only count DISTINCT addresses, so they do not change.
- classes.txt and labels.csv (file,label) are written.
"""
from __future__ import annotations

import argparse
import glob
import os
import random
import sys

_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(_ROOT, "src"))
from pcapstream import PcapReader, PcapWriter  # noqa: E402

CLASSES = ["normal", "port_scan", "syn_flood", "udp_flood", "icmp_flood", "brute_force"]
ATTACKER = "10.99.0.2"
_IP_MAP: dict[bytes, bytes] = {}


def _anonymize(ip: bytes) -> bytes:
    if ip[:3] == b"\x0a\x63\x00" or ip == b"\xff\xff\xff\xff" or ip[0] >= 224 or ip == b"\x00" * 4:
        return ip                                   # lab (10.99.0.x), broadcast, multicast stay as-is
    if ip not in _IP_MAP:
        n = len(_IP_MAP) + 1
        _IP_MAP[ip] = bytes([198, 18 + (n >> 16 & 1), n >> 8 & 255, n & 255])
    return _IP_MAP[ip]


FAKE_MAC = {ATTACKER: b"\x02\x00\x00\x00\x00\x02", "10.99.0.1": b"\x02\x00\x00\x00\x00\x01"}


def scrub(data: bytes, src: str, dst: str) -> bytes:
    if len(data) >= 42 and data[12:14] == b"\x08\x06":      # ARP: IPs mapped, every MAC fake
        d = bytearray(data[:42])
        d[0:6] = FAKE_MAC.get(dst, b"\xff" * 6) if data[0:6] != b"\xff" * 6 else b"\xff" * 6
        d[6:12] = FAKE_MAC.get(src, b"\x02\x00\x00\x00\x00\xfe")
        d[22:28] = d[6:12]                                   # sender hardware address
        d[28:32] = _anonymize(bytes(d[28:32])); d[38:42] = _anonymize(bytes(d[38:42]))
        d[32:38] = b"\x00" * 6 if data[32:38] == b"\x00" * 6 else FAKE_MAC.get(dst, b"\x02\x00\x00\x00\x00\xff")
        return bytes(d)
    if len(data) < 34 or data[12:14] != b"\x08\x00":   # IPv6 etc.: Ethernet header only, fake MACs
        d = bytearray(data[:14])
        if not d[0] & 1:                                  # multicast/broadcast addresses stay as-is
            d[0:6] = b"\x02\x00\x00\x00\x00\xff"
        d[6:12] = b"\x02\x00\x00\x00\x00\xfe"
        return bytes(d)
    ihl = (data[14] & 0x0F) * 4
    l4 = 14 + ihl
    proto = data[23]
    if proto == 6 and len(data) >= l4 + 13:
        end = l4 + (data[l4 + 12] >> 4) * 4
    elif proto in (17, 1):
        end = l4 + 8
    else:
        end = l4
    d = bytearray(data[:end])
    d[26:30] = _anonymize(bytes(d[26:30]))
    d[30:34] = _anonymize(bytes(d[30:34]))
    d[0:6] = FAKE_MAC.get(dst, b"\x02\x00\x00\x00\x00\xff")
    d[6:12] = FAKE_MAC.get(src, b"\x02\x00\x00\x00\x00\xfe")
    return bytes(d)


def split(path: str, duration: float):
    """[(packets, attacker_window_count)] where packet = (ts, orig_len, data)"""
    pieces, cur, start, windows = [], [], None, set()
    with open(path, "rb") as f:
        for ts, orig, data, p in PcapReader(f):
            if p is None:
                continue
            if start is None:
                start = ts
            while ts >= start + duration:
                pieces.append((cur, len(windows)))
                cur, windows, start = [], set(), start + duration
            cur.append((ts, orig, scrub(data, p.src, p.dst)))
            if p.src == ATTACKER:
                windows.add(int(ts - start))
    if cur and cur[-1][0] - cur[0][0] >= duration * 0.8:
        pieces.append((cur, len(windows)))
    return pieces


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("recordings")
    ap.add_argument("output")
    ap.add_argument("--duration", type=float, default=15.0)
    ap.add_argument("--per-class", type=int, default=40)
    ap.add_argument("--cap", nargs="*", default=[], metavar="CLASS=N",
                    help="per-class upper limit, e.g. port_scan=16 (balances the test set size)")
    a = ap.parse_args()
    random.seed(1)
    candidates = {c: [] for c in CLASSES}
    for path in sorted(glob.glob(os.path.join(a.recordings, "*.pcap"))):
        cls = os.path.basename(path).rsplit("__", 1)[-1][:-5]
        for packets, n_windows in split(path, a.duration):
            if cls != "normal" and n_windows < 3:
                continue
            if packets:
                candidates[cls].append(packets)
    samples = os.path.join(a.output, "samples")
    os.makedirs(samples, exist_ok=True)
    rows = []
    caps = dict(x.split("=") for x in a.cap)
    for c in CLASSES:
        chosen = random.sample(candidates[c], min(int(caps.get(c, a.per_class)), len(candidates[c])))
        for i, packets in enumerate(chosen, 1):
            name = f"{c}_{i:03d}.pcap"
            w = PcapWriter(os.path.join(samples, name), snaplen=128)
            for ts, orig, data in packets:
                w.write(ts, orig, data)
            w.close()
            rows.append((name, c))
        print(f"{c:12s} candidates {len(candidates[c]):4d}  chosen {len(chosen)}")
    with open(os.path.join(a.output, "classes.txt"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(CLASSES) + "\n")
    with open(os.path.join(a.output, "labels.csv"), "w", encoding="utf-8", newline="\n") as f:
        f.write("file,label\n")
        for name, c in rows:
            f.write(f"{name},{c}\n")
    print("total samples:", len(rows))


if __name__ == "__main__":
    main()
