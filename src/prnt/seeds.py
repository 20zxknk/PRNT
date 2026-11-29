"""Frozen, hash-verified Balatro evaluation seed splits and statistical helpers.

Following AlphaDefect (arXiv:2611.31076), we keep three strictly disjoint seed panels:
- DEV_500:    Routine validation & hyperparameter tuning.
- TEST_1000:  Paired ablation checks & milestone gates (never tune on this).
- FINAL_3000: Final locked benchmark evaluation (never tune on this).

All seeds are standard 8-character uppercase Balatro seeds from the game's
35-character seed alphabet (omitting '0' to match Balatro's seed generator).
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass

# Balatro's valid 8-char seed alphabet (digits 1-9 + A-Z, 35 symbols; Balatro excludes '0').
BALATRO_SEED_ALPHABET = "123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
SEED_LEN = 8


def _generate_split(split_tag: str, count: int) -> tuple[str, ...]:
    """Derive `count` unique Balatro seeds from a domain-separated SHA-256 stream."""
    seeds: list[str] = []
    seen: set[str] = set()
    counter = 0
    alpha_len = len(BALATRO_SEED_ALPHABET)

    while len(seeds) < count:
        # The "balatro-rl:v1" tag predates the PRNT name; changing it would change every split.
        digest = hashlib.sha256(f"balatro-rl:v1:{split_tag}:{counter}".encode()).digest()
        counter += 1
        # Rejection-free unbiased mapping: 35^8 < 2^42, extract 64-bit int and take base-35 digits.
        # 2^64 % 35^8 is negligible (<1e-7 bias), and we hash domain-separated counters.
        val = int.from_bytes(digest[:8], "big")
        chars = []
        for _ in range(SEED_LEN):
            val, rem = divmod(val, alpha_len)
            chars.append(BALATRO_SEED_ALPHABET[rem])
        seed = "".join(chars)
        if seed not in seen:
            seen.add(seed)
            seeds.append(seed)
    return tuple(seeds)


def split_sha256(seeds: tuple[str, ...]) -> str:
    """Stable SHA-256 digest over a seed split."""
    return hashlib.sha256("\n".join(seeds).encode("ascii")).hexdigest()


DEV_500: tuple[str, ...] = _generate_split("DEV-500", 500)
TEST_1000: tuple[str, ...] = _generate_split("TEST-1000", 1000)
FINAL_3000: tuple[str, ...] = _generate_split("FINAL-3000", 3000)

EXPECTED_SPLIT_SHA256: dict[str, str] = {
    "DEV-500": "10fcff2ca50a7c9819b06d4476f929207cde968da56f7c957bc230c1b64ee0ee",
    "TEST-1000": "6bdf029f4d06e74c57cc6cb361d3e561a28f4cb18ec178b21a3a335a62e5c428",
    "FINAL-3000": "35e78474b0bf88dedee95f1ce0456818ba3d5618f4fc8942595fde598fff66ac",
}

SPLIT_MAP: dict[str, tuple[str, ...]] = {
    "DEV-500": DEV_500,
    "TEST-1000": TEST_1000,
    "FINAL-3000": FINAL_3000,
}

# Short names accepted by the command-line scripts.
SPLIT_ALIASES: dict[str, str] = {"dev": "DEV-500", "test": "TEST-1000", "final": "FINAL-3000"}


@dataclass(frozen=True)
class WilsonCI:
    wins: int
    total: int
    rate: float
    low: float
    high: float

    def format_pct(self) -> str:
        return (
            f"{100 * self.rate:.2f}% "
            f"({100 * self.low:.2f}%–{100 * self.high:.2f}%, {self.wins}/{self.total})"
        )


def wilson_ci(wins: int, total: int, z: float = 1.959963984540054) -> WilsonCI:
    """Compute a two-sided Wilson score confidence interval (default 95%)."""
    if total <= 0:
        raise ValueError("total must be positive")
    if not (0 <= wins <= total):
        raise ValueError("wins must be in [0, total]")
    p = wins / total
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total)
    return WilsonCI(
        wins=wins,
        total=total,
        rate=p,
        low=0.0 if wins == 0 else max(0.0, center - half),
        high=1.0 if wins == total else min(1.0, center + half),
    )


@dataclass(frozen=True)
class McNemarResult:
    b_only_wins: int  # B won, A lost
    a_only_wins: int  # A won, B lost
    delta_pp: float  # (rate_B - rate_A) in percentage points
    p_value: float  # Exact two-sided binomial p-value


def mcnemar_exact(outcomes_a: list[bool], outcomes_b: list[bool]) -> McNemarResult:
    """Exact two-sided McNemar test on paired binary run outcomes over identical seeds."""
    if len(outcomes_a) != len(outcomes_b) or not outcomes_a:
        raise ValueError("outcomes_a and outcomes_b must be non-empty and equal length")

    b_only = sum((not a) and b for a, b in zip(outcomes_a, outcomes_b, strict=True))
    a_only = sum(a and (not b) for a, b in zip(outcomes_a, outcomes_b, strict=True))
    n = b_only + a_only
    delta_pp = 100.0 * (sum(outcomes_b) - sum(outcomes_a)) / len(outcomes_a)

    if n == 0:
        return McNemarResult(b_only_wins=0, a_only_wins=0, delta_pp=delta_pp, p_value=1.0)

    k = min(a_only, b_only)
    # Exact two-sided binomial p-value for Bin(n, 0.5)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2**n)
    p_val = min(1.0, 2.0 * tail)
    return McNemarResult(
        b_only_wins=b_only,
        a_only_wins=a_only,
        delta_pp=delta_pp,
        p_value=p_val,
    )
