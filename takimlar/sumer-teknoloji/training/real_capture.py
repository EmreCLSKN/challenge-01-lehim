#!/usr/bin/env python3
"""Records real 'normal' traffic (the user's OWN browser traffic through a SOCKS proxy; root on the board).
Only packets to/from the board's OWN IP are kept (broadcasts of other devices on the LAN are dropped); the
ZeroTier tunnel (every zerotier-one port), SSH (22) and the panel port are dropped. NATed flows of other
devices on the AP (wlan0) are dropped too: remote endpoints (ip, port) seen on wlan0 are not recorded on eth0.
128 bytes: headers only.
    real_capture.py <iface> <output.pcap> <seconds> <panel_port>"""
import fcntl
import os
import select
import socket
import struct
import subprocess
import sys
import time

_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(_ROOT, "src"))
from pcapstream import PcapWriter, parse_frame  # noqa: E402

iface, path, duration, panel = sys.argv[1], sys.argv[2], float(sys.argv[3]), int(sys.argv[4])
s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
own_ip = socket.inet_ntoa(fcntl.ioctl(s.fileno(), 0x8915, struct.pack("256s", iface.encode()[:15]))[20:24])
s.close()
zt = subprocess.run("ss -lunp | grep zerotier", shell=True, capture_output=True, text=True).stdout
SKIP_PORTS = {9993, 22, panel} | {int(x.split()[3].rsplit(":", 1)[1]) for x in zt.splitlines() if x.strip()}
print("skipped ports:", sorted(SKIP_PORTS))
ap_endpoints = set()
ap = socket.socket(socket.AF_PACKET, socket.SOCK_RAW, socket.ntohs(3))
ap.bind(("wlan0", 0))
ap.setblocking(False)

s = socket.socket(socket.AF_PACKET, socket.SOCK_RAW, socket.ntohs(3))
s.bind((iface, 0))
s.settimeout(0.5)
s.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 8 << 20)
w = PcapWriter(path, snaplen=128)
end = time.time() + duration
n = skipped = 0
while time.time() < end:
    ready, _, _ = select.select([s, ap], [], [], 0.5)
    if ap in ready:
        while True:
            try:
                a = ap.recv(65535)
            except BlockingIOError:
                break
            q = parse_frame(1, a[:128], 0, len(a))
            if q is not None and q.src.startswith("10.42.0.") and q.src != "10.42.0.1":
                ap_endpoints.add((q.dst, q.dport))
            elif q is not None and q.dst.startswith("10.42.0.") and q.dst != "10.42.0.1":
                ap_endpoints.add((q.src, q.sport))
    if s not in ready:
        continue
    d, addr = s.recvfrom(65535)
    ts = time.time()
    p = parse_frame(1, d[:128], ts, len(d))
    if p is None or own_ip not in (p.src, p.dst) or p.proto == "ARP":
        skipped += 1
        continue
    if p.proto in ("TCP", "UDP") and (p.sport in SKIP_PORTS or p.dport in SKIP_PORTS):
        skipped += 1
        continue
    remote = (p.dst, p.dport) if p.src == own_ip else (p.src, p.sport)
    if remote in ap_endpoints or (p.proto == "ICMP" and any(u[0] == remote[0] for u in ap_endpoints)):
        skipped += 1
        continue
    w.write(ts, len(d), d)
    n += 1
w.close()
print(f"recorded {n} packets, skipped {skipped}, AP device endpoints {len(ap_endpoints)}")
