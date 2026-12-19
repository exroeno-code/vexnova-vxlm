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


def test_zero_horizon_returns_floor_without_division():
    assert get_lr(1, 0, 1.0) == pytest.approx(0.1)


def test_warmup_must_end_before_decay_horizon():
    with pytest.raises(ValueError, match="smaller than max_steps"):
        get_lr(1, 10, 1.0, warmup_steps=10)


@pytest.mark.parametrize("ratio", [-0.1, 1.1, float("nan"), float("inf")])
def test_invalid_min_lr_ratio_is_rejected(ratio):
    with pytest.raises(ValueError, match="min_lr_ratio"):
        get_lr(1, 100, 1.0, min_lr_ratio=ratio)
