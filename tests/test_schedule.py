import pytest

from vxlm.schedule import get_lr


def test_warmup_is_linear_and_reaches_peak():
    assert get_lr(1, 100, 1.0, warmup_steps=10) == pytest.approx(0.1)
    assert get_lr(10, 100, 1.0, warmup_steps=10) == pytest.approx(1.0)


def test_decay_ends_at_floor():
    assert get_lr(100, 100, 1.0, warmup_steps=10, min_lr_ratio=0.1) == pytest.approx(0.1)


def test_decay_midpoint_is_halfway_between_peak_and_floor():
    assert get_lr(55, 100, 1.0, warmup_steps=10, min_lr_ratio=0.1) == pytest.approx(0.55)


def test_lr_never_increases_after_warmup():
    lrs = [get_lr(s, 200, 1e-3, warmup_steps=20) for s in range(20, 201)]
    assert all(a >= b - 1e-12 for a, b in zip(lrs, lrs[1:]))


def test_no_warmup_starts_at_peak():
    assert get_lr(1, 100, 1.0, warmup_steps=0) == pytest.approx(1.0, rel=1e-3)


def test_zero_or_degenerate_horizons_do_not_divide_by_zero():
    assert get_lr(1, 0, 1.0) == pytest.approx(0.1)
    assert get_lr(1, 10, 1.0, warmup_steps=10) == pytest.approx(0.1)
