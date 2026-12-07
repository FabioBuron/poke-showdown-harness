"""PyTorch Actor-Critic network with action masking and checkpoint utilities."""

from __future__ import annotations

import math
from pathlib import Path

import torch
from torch import nn
from torch.distributions import Categorical

from poke_harness.core.actions import ACTION_SPACE_SIZE
from poke_harness.core.features import FEATURE_DIM


class ActorCriticNet(nn.Module):
    """Shared-trunk MLP Actor-Critic network with legal-action logit masking."""

    def __init__(
        self,
        input_dim: int = FEATURE_DIM,
        action_dim: int = ACTION_SPACE_SIZE,
        hidden_sizes: tuple[int, ...] = (128, 128),
    ) -> None:
        super().__init__()
        if not hidden_sizes:
            raise ValueError("hidden_sizes must be non-empty")

        self.input_dim = input_dim
        self.action_dim = action_dim
        self.hidden_sizes = tuple(hidden_sizes)

        layers: list[nn.Module] = []
        in_dim = input_dim
        for hidden_dim in self.hidden_sizes:
            linear = nn.Linear(in_dim, hidden_dim)
            nn.init.orthogonal_(linear.weight, gain=math.sqrt(2.0))
            nn.init.constant_(linear.bias, 0.0)
            layers.append(linear)
            layers.append(nn.Tanh())
            in_dim = hidden_dim

        self.trunk = nn.Sequential(*layers)
        self.actor_head = nn.Linear(in_dim, action_dim)
        self.critic_head = nn.Linear(in_dim, 1)

        nn.init.orthogonal_(self.actor_head.weight, gain=0.01)
        nn.init.constant_(self.actor_head.bias, 0.0)
        nn.init.orthogonal_(self.critic_head.weight, gain=1.0)
        nn.init.constant_(self.critic_head.bias, 0.0)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return raw policy logits ``(B, action_dim)`` and state values ``(B,)``."""
        features = self.trunk(x)
        logits = self.actor_head(features)
        value = self.critic_head(features).squeeze(-1)
        return logits, value

    def _mask_logits(
        self,
        logits: torch.Tensor,
        action_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Apply boolean action mask to logits, raising if any row has no legal actions."""
        mask = action_mask.to(device=logits.device, dtype=torch.bool)
        if not mask.any(dim=-1).all():
            raise ValueError("action_mask must contain at least one legal (True) action per row")
        return logits.masked_fill(~mask, -1e9)

    def get_distribution(
        self,
        x: torch.Tensor,
        action_mask: torch.Tensor,
    ) -> Categorical:
        """Compute masked ``Categorical`` action distribution for observations ``x``."""
        logits, _ = self.forward(x)
        return Categorical(logits=self._mask_logits(logits, action_mask))

    def act(
        self,
        x: torch.Tensor,
        action_mask: torch.Tensor,
        deterministic: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Select actions, log-probabilities, and state values in a single forward pass."""
        logits, value = self.forward(x)
        masked_logits = self._mask_logits(logits, action_mask)
        dist = Categorical(logits=masked_logits)
        if deterministic:
            action = torch.argmax(masked_logits, dim=-1)
        else:
            action = dist.sample()
        log_prob = dist.log_prob(action)
        return action, log_prob, value

    def evaluate_actions(
        self,
        x: torch.Tensor,
        action_mask: torch.Tensor,
        actions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Evaluate log-probabilities, distribution entropy, and state values for actions."""
        logits, values = self.forward(x)
        masked_logits = self._mask_logits(logits, action_mask)
        dist = Categorical(logits=masked_logits)
        return dist.log_prob(actions), dist.entropy(), values


def save_checkpoint(path: str | Path, model: ActorCriticNet) -> None:
    """Save model architecture config and state dict to ``path``."""
    ckpt_path = Path(path)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "config": {
            "input_dim": model.input_dim,
            "action_dim": model.action_dim,
            "hidden_sizes": list(model.hidden_sizes),
        },
        "state_dict": model.state_dict(),
    }
    torch.save(payload, ckpt_path)


def load_checkpoint(
    path: str | Path,
    device: str | torch.device = "cpu",
) -> ActorCriticNet:
    """Load an ``ActorCriticNet`` checkpoint from ``path`` onto ``device`` in eval mode."""
    payload = torch.load(Path(path), map_location=device, weights_only=True)
    config = payload["config"]
    model = ActorCriticNet(
        input_dim=config["input_dim"],
        action_dim=config["action_dim"],
        hidden_sizes=tuple(config["hidden_sizes"]),
    )
    model.load_state_dict(payload["state_dict"])
    model.to(device)
    model.eval()
    return model
