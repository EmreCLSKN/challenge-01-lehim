"""Minimal dependency-free streaming pcap reader/writer and header parser.

Only header fields are parsed (IP addresses, ports, protocol, TCP flags); payloads are never used.
The same code handles live capture streams and recorded .pcap files.
"""
from __future__ import annotations

import socket
import struct
from dataclasses import dataclass

# TCP flags
FIN, SYN, RST, PSH, ACK = 0x01, 0x02, 0x04, 0x08, 0x10


@dataclass(slots=True)
class Packet:
    ts: float          # timestamp (s, board clock)
    length: int        # original packet length (bytes)
    proto: str         # TCP / UDP / ICMP / ARP / OTHER
    src: str = ""
    dst: str = ""
    sport: int = 0
    dport: int = 0
    flags: int = 0     # TCP flags; for ICMP the ICMP type (v6 types are mapped to their v4 equivalent)


def _read_exact(f, n: int) -> bytes | None:
    buf = b""
    while len(buf) < n:
        chunk = f.read(n - len(buf))
        if not chunk:
            return None
        buf += chunk
    return buf


class PcapReader:
    """Reads pcap from a file-like object. `header` is kept so a recording file can be started from it."""

    def __init__(self, f):
        self.f = f
        hdr = _read_exact(f, 24)
        if hdr is None:
            raise EOFError("could not read pcap header (empty stream)")
        magic = hdr[:4]
        if magic in (b"\xd4\xc3\xb2\xa1", b"\x4d\x3c\xb2\xa1"):
            self.endian = "<"
        elif magic in (b"\xa1\xb2\xc3\xd4", b"\xa1\xb2\x3c\x4d"):
            self.endian = ">"
        else:
            raise ValueError("not a valid pcap stream (pcapng is not supported)")
        self.nano = magic in (b"\x4d\x3c\xb2\xa1", b"\xa1\xb2\x3c\x4d")
        self.linktype = struct.unpack(self.endian + "I", hdr[20:24])[0] & 0x0FFFFFFF
        self.header = hdr

    def __iter__(self):
        """Yields (ts, orig_len, data, Packet | None)."""
        rec_fmt = self.endian + "IIII"
        div = 1e9 if self.nano else 1e6
        while True:
            rh = _read_exact(self.f, 16)
            if rh is None:
                return
            sec, frac, incl, orig = struct.unpack(rec_fmt, rh)
            if incl > 262144:
                raise ValueError("corrupt pcap record")
            data = _read_exact(self.f, incl)
            if data is None:
                return
            ts = sec + frac / div
            yield ts, orig, data, parse_frame(self.linktype, data, ts, orig)


class PcapWriter:
    """Writes classic Wireshark-compatible pcap (Ethernet, microsecond timestamps)."""

    def __init__(self, path: str, snaplen: int = 128, linktype: int = 1):
        self.f = open(path, "wb")
        self.snaplen = snaplen
        self.count = 0
        self.f.write(struct.pack("<IHHiIII", 0xA1B2C3D4, 2, 4, 0, 0, snaplen, linktype))

    def write(self, ts: float, orig_len: int, data: bytes):
        data = data[: self.snaplen]
        sec = int(ts)
        usec = int(round((ts - sec) * 1e6))
        if usec >= 1_000_000:
            sec, usec = sec + 1, usec - 1_000_000
        self.f.write(struct.pack("<IIII", sec, usec, len(data), orig_len) + data)
        self.count += 1

    def close(self):
        self.f.close()


def parse_frame(linktype: int, d: bytes, ts: float, orig_len: int) -> Packet | None:
    try:
        if linktype == 1:            # Ethernet
            if len(d) < 14:
                return None
            etype = struct.unpack("!H", d[12:14])[0]
            off = 14
            while etype in (0x8100, 0x88A8) and len(d) >= off + 4:   # VLAN
                etype = struct.unpack("!H", d[off + 2:off + 4])[0]
                off += 4
        elif linktype == 113:        # Linux "cooked" (SLL), -i any
            etype = struct.unpack("!H", d[14:16])[0]
            off = 16
        elif linktype == 276:        # SLL2
            etype = struct.unpack("!H", d[0:2])[0]
            off = 20
        elif linktype in (12, 101):  # Raw IP
            etype = 0x0800 if (d[0] >> 4) == 4 else 0x86DD
            off = 0
        else:
            return Packet(ts, orig_len, "OTHER")

        if etype == 0x0800:          # IPv4
            ihl = (d[off] & 0x0F) * 4
            proto = d[off + 9]
            frag_off = struct.unpack("!H", d[off + 6:off + 8])[0] & 0x1FFF
            src = socket.inet_ntoa(d[off + 12:off + 16])
            dst = socket.inet_ntoa(d[off + 16:off + 20])
            l4 = off + ihl
            if frag_off:             # fragment: no L4 header
                return Packet(ts, orig_len, "OTHER", src, dst)
        elif etype == 0x86DD:        # IPv6 (extension headers are not skipped)
            proto = d[off + 6]
            src = socket.inet_ntop(socket.AF_INET6, d[off + 8:off + 24])
            dst = socket.inet_ntop(socket.AF_INET6, d[off + 24:off + 40])
            l4 = off + 40
        elif etype == 0x0806:        # ARP
            src = socket.inet_ntoa(d[off + 14:off + 18]) if len(d) >= off + 28 else ""
            dst = socket.inet_ntoa(d[off + 24:off + 28]) if len(d) >= off + 28 else ""
            return Packet(ts, orig_len, "ARP", src, dst)
        else:
            return Packet(ts, orig_len, "OTHER")

        if proto == 6 and len(d) >= l4 + 14:
            sport, dport = struct.unpack("!HH", d[l4:l4 + 4])
            return Packet(ts, orig_len, "TCP", src, dst, sport, dport, d[l4 + 13])
        if proto == 17 and len(d) >= l4 + 4:
            sport, dport = struct.unpack("!HH", d[l4:l4 + 4])
            return Packet(ts, orig_len, "UDP", src, dst, sport, dport)
        if proto in (1, 58):
            icmp_type = d[l4] if len(d) > l4 else 255
            if proto == 58:          # ICMPv6: 128 echo request, 129 echo reply, 1 unreachable
                icmp_type = {128: 8, 129: 0, 1: 3}.get(icmp_type, 255)
            return Packet(ts, orig_len, "ICMP", src, dst, flags=icmp_type)
        return Packet(ts, orig_len, "OTHER", src, dst)
    except (IndexError, struct.error, OSError, ValueError):
        return None
