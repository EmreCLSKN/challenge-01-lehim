"""Read the jury's fixed-size, 8-bit grayscale PNGs without a vision runtime."""

import struct
import zlib
from pathlib import Path

import numpy as np


def _paeth(a, b, c):
    pa, pb, pc = abs(b - c), abs(a - c), abs(a + b - 2 * c)
    if pa <= pb and pa <= pc:
        return a
    return b if pb <= pc else c


def _pixels(raw, size):
    out = np.empty((size, size), dtype=np.uint8)
    prev = bytearray(size)
    for y in range(size):
        start = y * (size + 1)
        mode = raw[start]
        if mode > 4:
            raise ValueError("Invalid PNG row filter")
        row = bytearray(raw[start + 1 : start + size + 1])
        if mode:
            left = corner = 0
            for x, up in enumerate(prev):
                if mode == 1:
                    predictor = left
                elif mode == 2:
                    predictor = up
                elif mode == 3:
                    predictor = (left + up) // 2
                else:
                    predictor = _paeth(left, up, corner)
                row[x] = left = (row[x] + predictor) & 255
                corner = up
        out[y] = row
        prev = row
    return out


def read_gray(path: Path, size: int):
    # Bound both the input and inflated payload before allocating image storage.
    limit = 1024 * 1024
    with path.open("rb") as stream:
        data = stream.read(limit + 1)
    if len(data) > limit or not data.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError("Invalid PNG signature or size")
    pos = 8
    payload = bytearray()
    ended = False
    while pos + 12 <= len(data):
        length, tag = struct.unpack_from(">I4s", data, pos)
        end = pos + length + 8
        if (
            end + 4 > len(data)
            or zlib.crc32(data[pos + 4 : end]) != struct.unpack_from(">I", data, end)[0]
        ):
            raise ValueError("Truncated PNG or CRC mismatch")
        chunk = data[pos + 8 : end]
        if pos == 8:
            if tag != b"IHDR" or chunk != struct.pack(
                ">IIBBBBB", size, size, 8, 0, 0, 0, 0
            ):
                raise ValueError("Expected non-interlaced 8-bit grayscale jury crop")
        elif tag == b"IDAT" and not ended:
            payload.extend(chunk)
        elif tag == b"IEND":
            if length or end + 4 != len(data) or not payload:
                raise ValueError("Invalid PNG end")
            break
        elif not tag[0] & 32 or tag == b"IDAT":
            raise ValueError("Unsupported critical chunk or separated image data")
        elif payload:
            ended = True
        pos = end + 4
    else:
        raise ValueError("Missing PNG end")
    expected = size * (size + 1)
    decoder = zlib.decompressobj()
    try:
        raw = decoder.decompress(payload, expected + 1)
    except zlib.error as exc:
        raise ValueError("Invalid compressed PNG data") from exc
    if len(raw) != expected or not decoder.eof or decoder.unused_data:
        raise ValueError("Invalid PNG payload length")
    return _pixels(raw, size)
