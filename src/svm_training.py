"""Shared cached C++ SVM fitting and hard-negative feature merging."""

import hashlib
import json
import struct
import numpy as np
from improve import dump
from pipeline import invoke


def fit(cache, model, cost, binary):
    digest = hashlib.sha256()
    for path in [cache, binary]:
        with path.open("rb") as source:
            for block in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(block)
    digest.update(str(cost).encode())
    key = digest.hexdigest()
    receipt = model.with_suffix(".fit.json")
    if model.exists() and receipt.exists():
        d = json.loads(receipt.read_text())
        if d["identity"] == key and d["sha256"] == hashlib.sha256(model.read_bytes()).hexdigest():
            return d["result"]
    print("Fit", model.name, cost, flush=True)
    stats = json.loads(invoke(binary, "fit", cache, model, cost))
    dump(
        receipt,
        {
            "identity": key,
            "result": stats,
            "sha256": hashlib.sha256(model.read_bytes()).hexdigest(),
        },
    )
    print(stats, flush=True)
    return stats


def merge_negative(base, mined, destination):
    marker = 0x484F474645415431
    parts = []
    for path in [base, mined]:
        with path.open("rb") as f:
            magic, n, d = struct.unpack("QQQ", f.read(24))
        assert magic == marker and d == 1764
        labels = np.memmap(path, dtype=np.int32, mode="r", offset=24, shape=(n,))
        features = np.memmap(path, dtype=np.float32, mode="r", offset=24 + n * 4, shape=(n, 1764))
        indices = np.arange(n) if path == base else np.flatnonzero(labels == -1)
        parts.append((labels, features, indices))
    total = sum(len(ids) for _, _, ids in parts)
    with destination.open("wb") as f:
        f.write(struct.pack("QQQ", marker, total, 1764))
        for labels, _, ids in parts:
            f.write(labels[ids].tobytes())
        for _, features, ids in parts:
            for start in range(0, len(ids), 256):
                f.write(features[ids[start : start + 256]].tobytes())
    return total
