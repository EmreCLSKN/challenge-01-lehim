#!/usr/bin/env python3
"""Captures an interface with AF_PACKET for a fixed time and writes a pcap (128 bytes: headers only).
    lab_capture.py <iface> <output.pcap> <seconds>"""
import os
import socket
import sys
import time

_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(_ROOT, "src"))
from pcapstream import PcapWriter  # noqa: E402

iface, path, duration = sys.argv[1], sys.argv[2], float(sys.argv[3])
s = socket.socket(socket.AF_PACKET, socket.SOCK_RAW, socket.ntohs(3))
s.bind((iface, 0))
s.settimeout(0.5)
s.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 8 << 20)
w = PcapWriter(path, snaplen=128)
end = time.time() + duration
while time.time() < end:
    try:
        d, addr = s.recvfrom(65535)
    except socket.timeout:
        continue
    # On a veth end every packet is seen exactly ONCE: either from the peer (HOST) or sent from this end
    # (OUTGOING). Both are kept: the victim's replies (SYN-ACK/RST, echo reply, "unreachable") are also seen
    # by the live panel.
    w.write(time.time(), len(d), d)
w.close()
