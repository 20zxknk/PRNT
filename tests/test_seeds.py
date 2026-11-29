"""Tests for frozen evaluation seed splits and statistical helpers."""

from __future__ import annotations

from prnt.seeds import (
    BALATRO_SEED_ALPHABET,
    DEV_500,
    EXPECTED_SPLIT_SHA256,
    FINAL_3000,
    SEED_LEN,
    SPLIT_MAP,
    TEST_1000,
    mcnemar_exact,
    split_sha256,
    wilson_ci,
)


def test_split_sizes_and_format() -> None:
    assert len(DEV_500) == 500
    assert len(TEST_1000) == 1000
    assert len(FINAL_3000) == 3000

    alphabet = set(BALATRO_SEED_ALPHABET)
    for split in (DEV_500, TEST_1000, FINAL_3000):
        assert len(set(split)) == len(split)
        for seed in split:
            assert len(seed) == SEED_LEN
            assert set(seed) <= alphabet
            assert "0" not in seed


def test_splits_are_strictly_disjoint() -> None:
    s_dev = set(DEV_500)
    s_test = set(TEST_1000)
    s_final = set(FINAL_3000)
    assert s_dev.isdisjoint(s_test)
    assert s_dev.isdisjoint(s_final)
    assert s_test.isdisjoint(s_final)


def test_split_hashes_are_deterministic() -> None:
    # Verify frozen splits match their locked SHA-256 digests.
    for name, expected in EXPECTED_SPLIT_SHA256.items():
        assert split_sha256(SPLIT_MAP[name]) == expected


def test_wilson_ci_bounds() -> None:
    ci_zero = wilson_ci(0, 100)
    assert ci_zero.rate == 0.0
    assert ci_zero.low == 0.0
    assert 0.0 < ci_zero.high < 0.05

    ci_half = wilson_ci(500, 1000)
    assert ci_half.rate == 0.5
    assert 0.46 < ci_half.low < 0.48
    assert 0.52 < ci_half.high < 0.54

    ci_full = wilson_ci(100, 100)
    assert ci_full.rate == 1.0
    assert ci_full.high == 1.0


def test_mcnemar_exact() -> None:
    # Identical outcomes -> p = 1.0
    same = [True, False, True, False]
    res_same = mcnemar_exact(same, same)
    assert res_same.p_value == 1.0
    assert res_same.delta_pp == 0.0

    # 20 discordant pairs all favoring B -> p = 2 * 2^-20 < 1e-5
    a = [False] * 20 + [True] * 30
    b = [True] * 20 + [True] * 30
    res = mcnemar_exact(a, b)
    assert res.b_only_wins == 20
    assert res.a_only_wins == 0
    assert res.delta_pp == 40.0
    assert res.p_value < 1e-5
