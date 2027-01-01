"""Plan how many runs a comparison needs, then judge the results against a threshold fixed in advance."""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import List, Sequence

import numpy as np
from scipy import stats


def power(effect: float, sd: float, n: int, alpha: float = 0.05) -> float:
    """Two-sided two-sample t-test with n runs per arm."""
    if n < 2 or sd <= 0:
        return 0.0
    df = 2 * n - 2
    shift = abs(effect) / (sd * math.sqrt(2 / n))
    crit = stats.t.ppf(1 - alpha / 2, df)
    upper = float(stats.nct.sf(crit, df, shift))
    lower = float(stats.nct.cdf(-crit, df, shift))
    # scipy returns nan far out in either tail, where the answer is known: the upper tail is 1, the lower 0.
    upper = upper if math.isfinite(upper) else float(shift > crit)
    return min(1.0, upper + (lower if math.isfinite(lower) else 0.0))


def runs_needed(effect: float, sd: float, alpha: float = 0.05, target: float = 0.8, cap: int = 2000) -> int | None:
    """Smallest n per arm reaching the target power, or None beyond the cap."""
    if effect == 0 or sd <= 0 or power(effect, sd, cap, alpha) < target:
        return None
    lo, hi = 2, cap
    while lo < hi:
        mid = (lo + hi) // 2
        lo, hi = (lo, mid) if power(effect, sd, mid, alpha) >= target else (mid + 1, hi)
    return lo


def parse_numbers(text: str) -> List[float]:
    out = []
    for tok in re.split(r"[\s,;，；、]+", text.strip()):
        if tok:
            value = float(tok)  # a typo must surface, not be skipped
            if not math.isfinite(value):
                raise ValueError(tok)
            out.append(value)
    return out


@dataclass
class Verdict:
    mean_a: float
    mean_b: float
    gain: float  # improvement of B over A in the chosen direction
    low: float
    high: float
    p: float
    n_a: int
    n_b: int
    label: str  # supported | too_small | against | inconclusive


def judge(a: Sequence[float], b: Sequence[float], threshold: float, higher_is_better: bool, alpha: float = 0.05) -> Verdict:
    """Welch interval for B's improvement over A, compared with the smallest gain that matters."""
    x, y = np.asarray(a, float), np.asarray(b, float)
    if len(x) < 2 or len(y) < 2:
        raise ValueError("need at least two runs per arm")
    sign = 1.0 if higher_is_better else -1.0
    gain = sign * float(y.mean() - x.mean())
    va, vb = x.var(ddof=1) / len(x), y.var(ddof=1) / len(y)
    se = math.sqrt(va + vb)
    if se == 0:
        low = high = gain
        p = 1.0 if gain == 0 else 0.0
    else:
        df = (va + vb) ** 2 / (va ** 2 / (len(x) - 1) + vb ** 2 / (len(y) - 1))
        half = float(stats.t.ppf(1 - alpha / 2, df)) * se
        low, high = gain - half, gain + half
        p = float(2 * stats.t.sf(abs(gain) / se, df))
    if low >= threshold and low > 0:
        label = "supported"
    elif high < 0:
        label = "against"
    elif high < threshold:
        label = "too_small"
    else:
        label = "inconclusive"
    return Verdict(float(x.mean()), float(y.mean()), gain, low, high, p, len(x), len(y), label)
