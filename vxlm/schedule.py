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

    The step argument is 1-based, matching the training loop.
    """
    min_lr = learning_rate * min_lr_ratio
    if max_steps <= 0 or step >= max_steps:
        return min_lr
    if warmup_steps > 0 and step <= warmup_steps:
        return learning_rate * step / warmup_steps
    decay_steps = max_steps - warmup_steps
    if decay_steps <= 0:
        return min_lr
    progress = (step - warmup_steps) / decay_steps
    coeff = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + coeff * (learning_rate - min_lr)
