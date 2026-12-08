"""Tests and hand-worked comparison for Bonus S4 (Dr. GRPO vs GRPO/DAPO)."""

import pytest

from rlvr.objectives import aggregate_loss, group_advantages
from submission.stretch.dr_grpo import dr_grpo_advantages, dr_grpo_aggregate_loss


def test_dr_grpo_advantages_hand_example():
    # Two groups (G=4):
    #   Group 1 (balanced, std=0.577): [1, 0, 0, 1] -> mean = 0.5 -> Dr. GRPO: [+0.5, -0.5, -0.5, +0.5]
    #   Group 2 (mostly easy, std=0.500): [1, 1, 1, 0] -> mean = 0.75 -> Dr. GRPO: [+0.25, +0.25, +0.25, -0.75]
    rewards = [1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0]
    dr_adv = dr_grpo_advantages(rewards, G=4)
    assert dr_adv == pytest.approx([0.5, -0.5, -0.5, 0.5, 0.25, 0.25, 0.25, -0.75])

    # Compare with standard group-normalized GRPO (scale="group"):
    grpo_adv, _ = group_advantages(rewards, G=4, scale="group")
    # In GRPO, the single mistake in Group 2 (-0.75 / 0.5 = -1.5) gets larger magnitude than Group 1 (-0.866).
    assert abs(grpo_adv[-1]) > abs(grpo_adv[1])


def test_dr_grpo_aggregate_loss_hand_example():
    # Toy batch: seq 0 has 1 token (-1), seq 1 has 3 active tokens (1, 1, 1) and 1 masked (5).
    tokens = [[-1.0], [1.0, 1.0, 1.0, 5.0]]
    mask = [[1], [1, 1, 1, 0]]

    # Hand-calculated values:
    #   GRPO:    ((-1/1) + (3/3)) / 2 = 0.0
    #   DAPO:    (-1 + 1 + 1 + 1) / 4 = 0.5
    #   Dr.GRPO: (-1 + 1 + 1 + 1) / (2 * 4) = 0.25  (with max_len=4)
    assert aggregate_loss(tokens, mask, "grpo") == pytest.approx(0.0)
    assert aggregate_loss(tokens, mask, "dapo") == pytest.approx(0.5)
    assert dr_grpo_aggregate_loss(tokens, mask, max_len=4) == pytest.approx(0.25)
