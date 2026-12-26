"""Extract Blender's uncompressed single or multipart float Object Index scanlines."""

import struct

import numpy as np


def read_ids(path):
    data = path.read_bytes()

    def integer(i):
        return struct.unpack_from("<i", data, i)[0]

    multi = bool(integer(4) & 4096)
    if integer(0) != 20000630:
        raise ValueError("Expected EXR")
    offset = 8
    parts = []
    while data[offset]:
        header = {}
        while data[offset]:
            end = data.index(b"\0", offset)
            key = data[offset:end]
            offset = data.index(b"\0", end + 1) + 1
            n = integer(offset)
            offset += 4
            header[key] = data[offset : offset + n]
            offset += n
        parts.append(header)
        offset += 1
        if not multi:
            break
    if not multi:
        x, y, w, hmax = struct.unpack("<4i", header[b"dataWindow"])
        channels = header[b"channels"]
        q = 0
        names = []
        while channels[q]:
            end = channels.index(b"\0", q)
            names.append(channels[q:end])
            if struct.unpack_from("<i", channels, end + 1)[0] != 2:
                raise ValueError("Expected float EXR")
            q = end + 17
        label = next(
            i
            for i, n in enumerate(names)
            if n.endswith((b".IndexOB.X", b".Object Index.X"))
        )
        if x or y or header[b"compression"] != b"\0":
            raise ValueError("Unsupported EXR")
        ids = np.empty((hmax + 1, w + 1), np.float32)
        for addr in np.frombuffer(data, "<u8", hmax + 1, offset).tolist():
            line, n = struct.unpack_from("<ii", data, addr)
            if n != 4 * len(names) * (w + 1):
                raise ValueError("Invalid scanline")
            ids[line] = np.frombuffer(
                data, "<f4", w + 1, addr + 8 + label * 4 * (w + 1)
            )
        if not np.isin(ids, [0, 1, 2, 3, 4]).all():
            raise ValueError("Invalid IDs")
        return ids.astype("uint8")
    offset += 1
    for i, h in enumerate(parts):
        count = struct.unpack("<i", h[b"chunkCount"])[0]
        if b"Object Index.X" in h[b"channels"]:
            x, y, w, hmax = struct.unpack("<4i", h[b"dataWindow"])
            if x or y or hmax + 1 != count or h[b"compression"] != b"\x00":
                raise ValueError("Expected uncompressed scanlines")
            ids = np.empty((count, w + 1), np.float32)
            for addr in np.frombuffer(data, "<u8", count, offset).tolist():
                part, line, n = struct.unpack_from("<iii", data, addr)
                if part != i or n != 4 * (w + 1):
                    raise ValueError("Unexpected EXR layout")
                ids[line] = np.frombuffer(data, "<f4", w + 1, addr + 12)
            if not np.isin(ids, [0, 1, 2, 3, 4]).all():
                raise ValueError("Invalid labels")
            return ids.astype("uint8")
        offset += count * 8
    raise ValueError("Missing index pass")
