"""Training algorithms, rollout buffers, and reward shaping utilities."""

from poke_harness.training.ppo import (
    PPOConfig,
    PPOTrainer,
    RolloutBatch,
    RolloutBuffer,
    compute_board_potential,
    compute_team_board_potential,
    compute_turn_reward,
)
from poke_harness.training.selfplay import SelfPlayPoolPlayer, SnapshotPool

__all__ = [
    "PPOConfig",
    "PPOTrainer",
    "RolloutBatch",
    "RolloutBuffer",
    "SelfPlayPoolPlayer",
    "SnapshotPool",
    "compute_board_potential",
    "compute_team_board_potential",
    "compute_turn_reward",
]
