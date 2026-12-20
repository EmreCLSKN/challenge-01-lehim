#!/usr/bin/env python3
"""'Normal' user traffic in the lab. Each run picks a random user profile; the profile sets the probabilities of
browsing (HTTP page + sub-resources), DNS-like queries, occasional ping, large file download and a continuous
UDP stream like live video / a video call. This way heavy but legitimate traffic (watching video, downloading)
is also represented in the 'normal' class.
Duration is limited externally (timeout).   python3 lab_normal.py <targets: 10.99.0.1,10.99.0.10-40>
With a target list, some actions go to several "servers" (like a real browser)."""
import random
import socket
import subprocess
import sys
import time
import urllib.request


def parse_targets(t):
    out = []
    for part in t.split(","):
        prefix, last = part.rsplit(".", 1)
        if "-" in last:
            a, b = map(int, last.split("-"))
            out += [f"{prefix}.{i}" for i in range(a, b + 1)]
        else:
            out.append(part)
    return out


TARGETS = parse_targets(sys.argv[1])
MAIN = TARGETS[0]
PROFILES = {                     # browse, dns, ping, download, stream
    "browsing":  (0.60, 0.33, 0.05, 0.02, 0.00),
    "video":     (0.15, 0.15, 0.00, 0.05, 0.65),
    "download":  (0.25, 0.20, 0.00, 0.55, 0.00),
    "mixed":     (0.40, 0.25, 0.05, 0.15, 0.15),
    "idle":      (0.30, 0.60, 0.10, 0.00, 0.00),
}
# set of servers the user "visits" in this session (1 to 12)
SERVERS = random.sample(TARGETS, min(len(TARGETS), random.choice([1, 1, 3, 6, 12])))
name = random.choice(list(PROFILES)); probs = PROFILES[name]
pace = {"idle": 4.0}.get(name, random.choice([0.3, 1.0, 2.0]))


def browse():
    for _ in range(random.randint(1, 8)):
        urllib.request.urlopen(f"http://{random.choice(SERVERS)}/", timeout=2).read()
        time.sleep(random.uniform(0.02, 0.3))


def dns():
    u = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); u.settimeout(1)
    for _ in range(random.randint(1, 4)):
        u.sendto(random.randbytes(random.randint(28, 60)), (MAIN, 53))
        try:
            u.recv(512)
        except socket.timeout:
            pass
    u.close()


def ping():
    subprocess.run(["ping", "-c", str(random.randint(1, 3)), "-i", "0.5", random.choice(SERVERS)],
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def download():
    c = socket.create_connection((random.choice(SERVERS), 8080), timeout=5)
    c.sendall(f"{random.randint(1, 30)}\n".encode())
    while c.recv(262144):
        pass
    c.close()


def stream():
    """Starts a client stream and sends low-rate feedback (RTCP/ACK-like) for its duration."""
    u = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); u.settimeout(0.2)
    pps, secs = random.randint(50, 900), random.uniform(5, 25)
    server = random.choice(SERVERS)
    u.sendto(f"S {pps} {secs:.1f} {random.randint(900, 1350)}".encode(), (server, 5004))
    end = time.monotonic() + secs
    while time.monotonic() < end:
        try:
            u.recv(2048)
        except socket.timeout:
            pass
        if random.random() < 0.05:
            u.sendto(random.randbytes(random.randint(40, 120)), (server, 5004 + 1))
    u.close()


ACTIONS = (browse, dns, ping, download, stream)
while True:
    try:
        random.choices(ACTIONS, weights=probs)[0]()
    except OSError:
        pass
    time.sleep(random.expovariate(1 / pace))
