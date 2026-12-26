"""Interleave spatial ranks without changing the four seed vertices."""

import ctypes as ct
import hashlib
from math import gcd

import numpy as np

POLICIES = ("input", "reverse", "rotate", "golden", "stripe")


def spread(x):
    # Insert two zero bits between each of the ten low bits.
    x = (x | (x << 16)) & 0x030000FF
    x = (x | (x << 8)) & 0x0300F00F
    x = (x | (x << 4)) & 0x030C30C3
    return (x | (x << 2)) & 0x09249249


def spatial(p):
    lo = p.min(axis=0)
    extent = max(float((p.max(axis=0) - lo).max()), 1e-30)
    xyz = ((p - lo) * (1023.0 / extent)).clip(0, 1023).astype("u4")
    x, y, z = spread(xyz).T
    return np.argsort(x | (y << 1) | (z << 2), kind="stable")


def ranks(n, policy):
    if policy == "golden":
        step = max(1, round(n * 0.6180339887498949))
        while gcd(step, n) != 1:
            step += 1
        return np.arange(n) * step % n
    if policy == "stripe":
        m = (n + 255) // 256
        rank = np.arange(m * 256).reshape(256, m).T.ravel()
    elif policy in ("reverse", "rotate"):
        bits = (n - 1).bit_length()
        j = np.arange(1 << bits, dtype="u4")
        if policy == "rotate":
            # Change the first three reversed bits between adjacent
            # blocks of 256. XOR leaves the block number unchanged,
            # so this is a permutation before dropping padded ranks.
            j ^= (j >> 8) & 7
        rank = np.zeros_like(j)
        for _ in range(bits):
            rank = (rank << 1) | (j & 1)
            j >>= 1
    else:
        raise ValueError("unknown spatial schedule")
    return rank[rank < n]


def order(seed, policy):
    ids = np.arange(len(seed), dtype="i4")
    if policy != "input" and len(seed) > 4:
        ids[4:] = 4 + spatial(seed[4:])[ranks(len(seed) - 4, policy)]
    return ids


def validate_seed(seed):
    from .stream import positions

    if (
        not isinstance(seed, np.ndarray)
        or seed.ndim != 2
        or seed.dtype not in (np.dtype("f4"), np.dtype("f8"))
        or not 4 <= len(seed) <= 40000
    ):
        raise ValueError("expected one XYZ seed frame")
    positions(seed, len(seed), 1, seed.dtype)


def plan(seed):
    """Build a fixed device permutation from a single caller-order frame."""
    validate_seed(seed)
    return order(seed, "rotate").astype("u2")


class NativePlan:
    """Load the optional host planner once, before opening sessions."""

    def __init__(self, library):
        path = library.resolve(strict=True)
        fn = ct.CDLL(str(path)).trx_plan
        fn.argtypes = [ct.c_void_p, ct.c_size_t, ct.c_uint32, ct.c_void_p]
        fn.restype = ct.c_bool
        self._plan = fn
        self.digest = hashlib.sha256(path.read_bytes()).hexdigest()

    def __call__(self, seed):
        validate_seed(seed)
        ids = np.zeros(len(seed), dtype="u2")
        if not self._plan(
            seed.ctypes.data, len(seed), 8 * seed.itemsize, ids.ctypes.data
        ):
            raise ValueError("invalid spatial plan")
        return ids
