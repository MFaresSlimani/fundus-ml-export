"""Latency and size numbers for each exported file."""

from __future__ import annotations

import statistics
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np


def time_fn(fn: Callable[[], object], warmup: int = 3, runs: int = 20) -> dict[str, float]:
    for _ in range(warmup):
        fn()
    samples = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - t0) * 1000)
    samples.sort()
    return {
        "p50_ms": statistics.median(samples),
        "p90_ms": samples[int(0.9 * (len(samples) - 1))],
        "mean_ms": statistics.fmean(samples),
    }


def size_mb(path: Path) -> float:
    return path.stat().st_size / 1_000_000


def random_input(h: int, w: int, c: int = 3, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).standard_normal((1, h, w, c)).astype(np.float32)
