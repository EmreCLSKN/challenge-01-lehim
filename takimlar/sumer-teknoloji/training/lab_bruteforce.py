#!/usr/bin/env python3
"""Brute-force CONNECTION PATTERN: opens N short sessions per second to the fake service on the lab victim
(reads the greeting line, sends one line, closes). Contains no real credentials and no exploit.
    lab_bruteforce.py <target> <port> <sessions_per_s>"""
import random
import socket
import sys
import time

target, port, rate = sys.argv[1], int(sys.argv[2]), float(sys.argv[3])
while True:
    t0 = time.time()
    try:
        c = socket.create_connection((target, port), timeout=2)
        c.recv(64)
        c.sendall(b"attempt-%d\r\n" % random.randint(0, 99999))
        c.recv(64)
        c.close()
    except OSError:
        pass
    time.sleep(max(0.0, random.expovariate(rate) - (time.time() - t0)))
