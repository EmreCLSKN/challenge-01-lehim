#!/usr/bin/env python3
"""Simple services on the lab victim: TCP 22 (SSH-like greeting line), UDP 53 (echoing),
UDP 5004 (constant-rate "video stream" on request) and TCP 8080 (large file download on request)."""
import socket
import threading
import time


def tcp_greeter(port=22):
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s.bind(("", port)); s.listen(512)
    while True:
        c, _ = s.accept()
        try:
            c.settimeout(2)
            c.sendall(b"SSH-2.0-T3Lab_1.0\r\n")
            c.recv(256)
            c.sendall(b"Permission denied\r\n")
        except OSError:
            pass
        finally:
            c.close()


def udp_echo(port=53):
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.bind(("", port))
    while True:
        d, a = s.recvfrom(2048)
        s.sendto(d[:64], a)


def stream(port=5004):
    """Request b"S <pps> <seconds> <size>" -> sends UDP packets at that rate to the requester (like live video/a call)."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.bind(("", port))

    def send(a, pps, secs, size):
        o = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        end = time.monotonic() + secs; gap = 1.0 / pps; payload = bytes(size)
        while time.monotonic() < end:
            try:
                o.sendto(payload, a)
            except OSError:
                pass
            time.sleep(gap)
        o.close()
    while True:
        d, a = s.recvfrom(256)
        try:
            _, pps, secs, size = d.split()
            threading.Thread(target=send, args=(a, min(int(pps), 2000), min(float(secs), 60), min(int(size), 1400)),
                             daemon=True).start()
        except ValueError:
            pass


def download(port=8080):
    """Sends as many MB as the client asks for (first line: number of MB)."""
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s.bind(("", port)); s.listen(64)

    def serve(c):
        try:
            mb = min(int(c.recv(32).strip() or 1), 200)
            block = bytes(65536)
            for _ in range(mb * 16):
                c.sendall(block)
        except (OSError, ValueError):
            pass
        finally:
            c.close()
    while True:
        c, _ = s.accept()
        threading.Thread(target=serve, args=(c,), daemon=True).start()


threading.Thread(target=udp_echo, daemon=True).start()
threading.Thread(target=stream, daemon=True).start()
threading.Thread(target=download, daemon=True).start()
tcp_greeter()
