"""Paired statistics in the standard library only: exact McNemar and a seeded paired bootstrap."""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TypeVar

T = TypeVar("T")

BOOTSTRAP_SEED = 20261206
BOOTSTRAP_RESAMPLES = 10_000


@dataclass(frozen=True)
class McNemar:
    a_only: int  # prompts where only build A has the property
    b_only: int  # prompts where only build B has the property
    p_value: float  # exact two-sided binomial test on the discordant pairs


def mcnemar_exact(a: Sequence[bool], b: Sequence[bool]) -> McNemar:
    if len(a) != len(b):
        raise ValueError("paired sequences differ in length")
    a_only = sum(1 for x, y in zip(a, b, strict=True) if x and not y)
    b_only = sum(1 for x, y in zip(a, b, strict=True) if y and not x)
    n = a_only + b_only
    if n == 0:
        return McNemar(a_only, b_only, 1.0)
    k = min(a_only, b_only)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return McNemar(a_only, b_only, min(1.0, 2 * tail))


def bootstrap_ci(
    rows: Sequence[T],
    statistic: Callable[[Sequence[T]], float],
    *,
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
    level: float = 0.95,
) -> tuple[float, float]:
    """Percentile CI of ``statistic`` over prompts resampled with replacement (paired: a row is a
    prompt with both builds' outcomes, so the pairing is kept)."""
    n = len(rows)
    if n == 0:
        return (math.nan, math.nan)
    rng = random.Random(seed)
    values = []
    for _ in range(resamples):
        sample = [rows[rng.randrange(n)] for _ in range(n)]
        values.append(statistic(sample))
    values.sort()
    lo_idx = int(math.floor((1 - level) / 2 * resamples))
    hi_idx = int(math.ceil((1 + level) / 2 * resamples)) - 1
    return (values[lo_idx], values[min(hi_idx, resamples - 1)])
