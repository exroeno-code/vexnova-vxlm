"""Learning-rate schedules for VXLM training."""

import math


def get_lr(
    step: int,
    max_steps: int,
    learning_rate: float,
    warmup_steps: int = 0,
    min_lr_ratio: float = 0.1,
) -> float:
    """Linearly warm up, then cosine-decay to the configured learning-rate floor.

    step is 1-based. A non-positive training horizon returns the floor.
    """
    if not isinstance(learning_rate, (int, float)) or isinstance(learning_rate, bool):
        raise ValueError("learning_rate must be a finite positive number")
    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("learning_rate must be a finite positive number")
    if not isinstance(min_lr_ratio, (int, float)) or isinstance(min_lr_ratio, bool):
        raise ValueError("min_lr_ratio must be between 0 and 1")
    if not math.isfinite(min_lr_ratio) or not 0 <= min_lr_ratio <= 1:
        raise ValueError("min_lr_ratio must be between 0 and 1")
    if not isinstance(step, int) or isinstance(step, bool) or step < 1:
        raise ValueError("step must be a positive 1-based integer")
    if not isinstance(max_steps, int) or isinstance(max_steps, bool):
        raise ValueError("max_steps must be an integer")
    if not isinstance(warmup_steps, int) or isinstance(warmup_steps, bool) or warmup_steps < 0:
        raise ValueError("warmup_steps must be a non-negative integer")

    min_lr = learning_rate * min_lr_ratio
    if max_steps <= 0:
        return min_lr
    if warmup_steps >= max_steps:
        raise ValueError("warmup_steps must be smaller than max_steps")
    if step >= max_steps:
        return min_lr
    if warmup_steps > 0 and step <= warmup_steps:
        return learning_rate * step / warmup_steps

    decay_steps = max_steps - warmup_steps
    progress = (step - warmup_steps) / decay_steps
    coeff = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + coeff * (learning_rate - min_lr)
