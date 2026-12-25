"""ctypes wrapper around kernel.c. Compiled on first use into a content-addressed cache."""
from __future__ import annotations

import ctypes as C
import hashlib
import os
import shutil
import subprocess
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SRC = Path(__file__).with_name("kernel.c")
FLAGS = ["-O3", "-march=native", "-shared", "-fPIC", "-std=gnu11"]
BASE = {"random": 0, "balanced": 1, "eig_model": 2, "eig_total": 3, "replay": 4}
STATS = ("glr", "log_e", "log_bf", "oracle", "mse")
_lib = None
_lock = threading.Lock()


def _load():
    with _lock:
        return _load_unlocked()


def _load_unlocked():
    global _lib
    if _lib is None:
        cc = shutil.which("gcc") or shutil.which("cc") or shutil.which("clang")
        if not cc:
            raise RuntimeError("A C compiler (gcc/clang) is required for the simulation kernel")
        tag = hashlib.sha256(SRC.read_bytes() + " ".join(FLAGS).encode()).hexdigest()[:16]
        cache = Path(os.environ.get("PRL_CACHE", Path.home() / ".cache" / "prl"))
        cache.mkdir(parents=True, exist_ok=True)
        so = cache / f"kernel-{tag}.so"
        if not so.exists():
            tmp = so.with_suffix(f".{os.getpid()}.tmp")
            subprocess.run([cc, *FLAGS, str(SRC), "-o", str(tmp), "-lm"], check=True)
            os.replace(tmp, so)
        lib = C.CDLL(str(so))
        lib.simulate.restype = C.c_int
        _lib = lib
    return _lib


@dataclass
class Batch:
    pm: np.ndarray      # N x checkpoints x models
    stats: np.ndarray   # N x checkpoints x len(STATS)
    n: np.ndarray       # N x checkpoints x designs
    k: np.ndarray       # N x checkpoints x designs (successes)
    best: np.ndarray    # N x checkpoints (index of the best-fitting grid hypothesis)
    seq: np.ndarray     # N x T
    y: np.ndarray       # N x T

    def stat(self, name: str) -> np.ndarray:
        return self.stats[:, :, STATS.index(name)]


@dataclass(frozen=True)
class Policy:
    """A base rule, overridden with probability eps by another rule."""
    name: str
    base: str
    eps: float = 0.0
    override: str = "random"
    yoke_to: str | None = None   # name of the policy whose sequences are replayed


def simulate(P, mid, ptrue, T, policy: Policy, checkpoints, seed, replay=None) -> Batch:
    P = np.ascontiguousarray(P, float); mid = np.ascontiguousarray(mid, np.int32)
    ptrue = np.ascontiguousarray(np.atleast_2d(ptrue), float)
    G, D = P.shape; M = int(mid.max()) + 1; N = len(ptrue)
    if ptrue.shape[1] != D or D > 255:
        raise ValueError("ptrue must be N x D with D <= 255")
    if not (0 < P.min() and P.max() < 1 and 0 < ptrue.min() and ptrue.max() < 1):
        raise ValueError("probabilities must be strictly inside (0, 1)")
    ck = np.array(checkpoints, np.int32)
    if (np.diff(ck) <= 0).any() or ck[-1] > T or ck[0] < 1:
        raise ValueError("checkpoints must increase and lie in 1..T")
    if policy.base == "replay":
        if replay is None or replay.shape != (N, T):
            raise ValueError("replay policy needs an N x T sequence array")
        replay = np.ascontiguousarray(replay, np.uint8)
    pm = np.zeros((N, len(ck), M)); st = np.zeros((N, len(ck), len(STATS)))
    n = np.zeros((N, len(ck), D), np.int32)
    k = np.zeros_like(n); best = np.zeros((N, len(ck)), np.int32)
    seq = np.zeros((N, T), np.uint8); y = np.zeros((N, T), np.uint8)
    ptr = lambda a: None if a is None else a.ctypes.data_as(C.c_void_p)
    rc = _load().simulate(G, D, M, ptr(P), ptr(mid), ptr(ptrue), T, BASE[policy.base],
                          C.c_double(policy.eps), BASE[policy.override], ptr(replay), len(ck), ptr(ck),
                          N, C.c_uint64(int(seed) & (2**64 - 1)), ptr(pm), ptr(st), ptr(n), ptr(k), ptr(best), ptr(seq), ptr(y))
    if rc:
        raise MemoryError("kernel allocation failed")
    return Batch(pm, st, n, k, best, seq, y)
