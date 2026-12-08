"""Bonus S4: Dr. GRPO objective variant (unnormalized group advantages + fixed-length loss)."""

import math


def _is_strict_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def dr_grpo_advantages(rewards: list[float], G: int) -> list[float]:
    """Compute Dr. GRPO advantages: center by group mean without dividing by group std.

    Removes difficulty bias where groups with small reward variance get amplified gradients.
    """
    if not isinstance(rewards, list) or not _is_strict_int(G) or G < 1 or len(rewards) % G != 0:
        raise ValueError("Invalid rewards or G")
    vals = []
    for r in rewards:
        if not _is_finite_number(r):
            raise ValueError("Rewards must be finite numbers")
        vals.append(float(r))

    out: list[float] = []
    for start in range(0, len(vals), G):
        group = vals[start : start + G]
        mean_g = sum(group) / G
        out.extend(r - mean_g for r in group)
    return out


def dr_grpo_aggregate_loss(
    per_token: list[list[float]],
    mask: list[list[int]],
    max_len: int = 128,
) -> float:
    """Aggregate masked token losses by dividing by constant (num_sequences * max_len).

    Removes both per-sequence length bias (GRPO) and batch-length variance (DAPO).
    """
    if not _is_strict_int(max_len) or max_len < 1:
        raise ValueError("max_len must be a positive int")
    if not isinstance(per_token, list) or not isinstance(mask, list) or len(per_token) != len(mask):
        raise ValueError("per_token and mask must be lists of equal length")
    if not per_token:
        return 0.0

    total = 0.0
    for row_losses, row_mask in zip(per_token, mask):
        if len(row_losses) != len(row_mask):
            raise ValueError("Row length mismatch")
        for loss_val, m in zip(row_losses, row_mask):
            if not _is_finite_number(loss_val):
                raise ValueError("Token loss must be finite")
            if not _is_strict_int(m) or m not in (0, 1):
                raise ValueError("Mask must be int 0 or 1")
            if m == 1:
                total += float(loss_val)

    return total / (len(per_token) * max_len)
