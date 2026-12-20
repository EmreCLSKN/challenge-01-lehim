"""Per-source-IP feature extraction over 1-second windows.

IMPORTANT: the SAME class is used for training (training/dataset.py) and at run time.
If you change the feature list you must retrain the model.
"""
from __future__ import annotations

import math
from collections import defaultdict

from pcapstream import ACK, FIN, RST, SYN, Packet

FEATURE_NAMES = [
    "pkts",                # packets sent in the window
    "bytes",               # bytes sent
    "mean_len",            # mean packet length
    "std_len",             # packet length std
    "uniq_dst_ips",        # distinct destination IPs
    "uniq_dst_ports",      # distinct destination ports (port scan)
    "uniq_src_ports",      # distinct source ports (flood / random ports)
    "tcp_ratio",
    "udp_ratio",
    "icmp_ratio",
    "syn",                 # SYN without ACK = new connection attempt
    "synack",
    "rst",
    "fin",
    "syn_ratio",           # syn / tcp
    "rst_in",              # RSTs received by this IP (failed connections)
    "max_syn_same_dport",  # most new connections to a single destination port (brute force)
    "icmp_echo_req",       # ICMP echo requests sent (ping) — separates the attacker from the responder
    "icmp_echo_rep",       # ICMP echo replies sent             — the victim of a ping flood sends these
    "icmp_unreach",        # "unreachable" messages sent (reply of a UDP flood/scan victim)
    "arp",                 # ARP packets sent (host discovery on a LAN is done with ARP)
    "tcp_ackless",         # TCP without ACK and SYN (FIN/NULL/XMAS scans; never in a normal session)
    "unreach_in",          # "unreachable" messages received (a UDP scanner gets these; a flood victim does not)
]


class _IpStats:
    __slots__ = ("pkts", "bytes", "sq", "dst_ips", "dst_ports", "src_ports", "tcp", "udp",
                 "icmp", "syn", "synack", "rst", "fin", "rst_in", "syn_dports",
                 "echo_req", "echo_rep", "unreach", "arp", "ackless",
                 "unreach_in")

    def __init__(self):
        self.pkts = self.bytes = self.sq = 0
        self.tcp = self.udp = self.icmp = 0
        self.syn = self.synack = self.rst = self.fin = self.rst_in = 0
        self.echo_req = self.echo_rep = self.unreach = self.arp = self.ackless = self.unreach_in = 0
        self.dst_ips, self.dst_ports, self.src_ports = set(), set(), set()
        self.syn_dports = defaultdict(int)

    def features(self) -> dict:
        n = self.pkts or 1
        mean = self.bytes / n
        var = max(self.sq / n - mean * mean, 0.0)
        return {
            "pkts": self.pkts,
            "bytes": self.bytes,
            "mean_len": round(mean, 1),
            "std_len": round(math.sqrt(var), 1),
            "uniq_dst_ips": len(self.dst_ips),
            "uniq_dst_ports": len(self.dst_ports),
            "uniq_src_ports": len(self.src_ports),
            "tcp_ratio": round(self.tcp / n, 3),
            "udp_ratio": round(self.udp / n, 3),
            "icmp_ratio": round(self.icmp / n, 3),
            "syn": self.syn,
            "synack": self.synack,
            "rst": self.rst,
            "fin": self.fin,
            "syn_ratio": round(self.syn / self.tcp, 3) if self.tcp else 0.0,
            "rst_in": self.rst_in,
            "max_syn_same_dport": max(self.syn_dports.values(), default=0),
            "icmp_echo_req": self.echo_req,
            "icmp_echo_rep": self.echo_rep,
            "icmp_unreach": self.unreach,
            "arp": self.arp,
            "tcp_ackless": self.ackless,
            "unreach_in": self.unreach_in,
        }


class WindowAggregator:
    """Splits packets into windows; on_window(dict) is called whenever a window closes."""

    MAX_EMPTY_FILL = 30   # emit at most this many empty windows for a long gap

    def __init__(self, window: float = 1.0, on_window=None):
        self.window = window
        self.on_window = on_window or (lambda w: None)
        self.start: float | None = None
        self.last_wall = 0.0
        self._reset()

    def _reset(self):
        self.ips: dict[str, _IpStats] = defaultdict(_IpStats)
        self.total = {"pkts": 0, "bytes": 0, "TCP": 0, "UDP": 0, "ICMP": 0, "ARP": 0, "OTHER": 0}

    def add(self, p: Packet, wall: float = 0.0):
        self.last_wall = wall
        if self.start is None:
            self.start = math.floor(p.ts / self.window) * self.window
        if p.ts >= self.start + self.window:
            self._close()
            self.start += self.window
            gaps = 0
            while p.ts >= self.start + self.window:
                if gaps >= self.MAX_EMPTY_FILL:
                    self.start = math.floor(p.ts / self.window) * self.window
                    break
                self._close()     # empty window (so the chart shows 0)
                self.start += self.window
                gaps += 1

        t = self.total
        t["pkts"] += 1
        t["bytes"] += p.length
        t[p.proto] = t.get(p.proto, 0) + 1
        if not p.src:
            return

        s = self.ips[p.src]
        s.pkts += 1
        s.bytes += p.length
        s.sq += p.length * p.length
        s.dst_ips.add(p.dst)
        if p.proto == "TCP":
            s.tcp += 1
            s.dst_ports.add(p.dport)
            s.src_ports.add(p.sport)
            f = p.flags
            if f & SYN and not f & ACK:
                s.syn += 1
                s.syn_dports[p.dport] += 1
            elif f & SYN and f & ACK:
                s.synack += 1
            if f & RST:
                s.rst += 1
                self.ips[p.dst].rst_in += 1 if p.dst else 0
            if f & FIN:
                s.fin += 1
            if not f & ACK and not f & SYN:
                s.ackless += 1
        elif p.proto == "UDP":
            s.udp += 1
            s.dst_ports.add(p.dport)
            s.src_ports.add(p.sport)
        elif p.proto == "ICMP":
            s.icmp += 1
            if p.flags == 8:
                s.echo_req += 1
            elif p.flags == 0:
                s.echo_rep += 1
            elif p.flags == 3:
                s.unreach += 1
                if p.dst:
                    self.ips[p.dst].unreach_in += 1
        elif p.proto == "ARP":
            s.arp += 1

    def tick(self, wall: float):
        """In live mode, closes the open window when traffic stops."""
        if self.start is not None and wall - self.last_wall > self.window * 1.5:
            self._close()
            self.start = None

    def flush(self):
        if self.start is not None:
            self._close()
            self.start = None

    def _close(self):
        ips = []
        for ip, st in self.ips.items():
            if st.pkts == 0:      # IP that only received RSTs and sent nothing
                continue
            ips.append({"ip": ip, **st.features()})
        ips.sort(key=lambda r: r["pkts"], reverse=True)
        self.on_window({"t": self.start, "total": dict(self.total), "ips": ips})
        self._reset()
