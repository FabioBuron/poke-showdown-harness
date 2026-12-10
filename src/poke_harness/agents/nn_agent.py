"""Neural-network HarnessPlayer backed by a trained ActorCriticNet checkpoint."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from poke_env.battle import AbstractBattle

from poke_harness.agents.nn_model import EnsemblePolicyNet, load_checkpoint
from poke_harness.core.features import encode_battle_state_for_dim
from poke_harness.core.harness import AgentDecision, HarnessPlayer
from poke_harness.core.state import BattleState, cleanup_battle_history
from poke_harness.core.storage import MetricsStore


class NNHarnessPlayer(HarnessPlayer):
    """HarnessPlayer that selects actions using a trained ActorCriticNet policy."""

    def __init__(
        self,
        agent_name: str,
        metrics_store: MetricsStore | None,
        checkpoint_path: str | Path,
        deterministic: bool = True,
        device: str = "cpu",
        **kwargs: Any,
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path)
        self.deterministic = deterministic
        self.device = torch.device(device)
        self.model = load_checkpoint(self.checkpoint_path, device=self.device)
        self.model.eval()
        super().__init__(agent_name=agent_name, metrics_store=metrics_store, **kwargs)

    def select_action(
        self,
        state: BattleState,
        legal_action_ids: list[str],
        action_mask: list[bool],
    ) -> AgentDecision:
        """Select a legal action using the loaded ActorCriticNet policy."""
        if not legal_action_ids or not any(action_mask):
            return AgentDecision(action_id=None, used_fallback=True)

        if isinstance(self.model, EnsemblePolicyNet):
            mask_tensor = torch.as_tensor(action_mask, dtype=torch.bool, device=self.device)
            with torch.inference_mode():
                probs = self.model.select_probs_from_state(state, mask_tensor)
                if self.deterministic:
                    action_idx = int(
                        probs.masked_fill(~mask_tensor, -1.0).argmax(dim=-1).item()
                    )
                else:
                    action_idx = int(torch.distributions.Categorical(probs=probs).sample().item())
        else:
            obs = encode_battle_state_for_dim(state, self.model.feature_dim)
            obs_tensor = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
            mask_tensor = torch.as_tensor(action_mask, dtype=torch.bool, device=self.device).unsqueeze(0)

            with torch.inference_mode():
                action_t, _, _ = self.model.act(
                    obs_tensor,
                    mask_tensor,
                    deterministic=self.deterministic,
                )

            action_idx = int(action_t.item())
        slot_to_id = dict(zip((i for i, ok in enumerate(action_mask) if ok), legal_action_ids))
        chosen_id = slot_to_id.get(action_idx)
        if chosen_id is None:
            return AgentDecision(action_id=None, used_fallback=True)

        return AgentDecision(
            action_id=chosen_id,
            retries=0,
            used_fallback=False,
            input_tokens=0,
            output_tokens=0,
        )

    def _battle_finished_callback(self, battle: AbstractBattle) -> None:
        try:
            super()._battle_finished_callback(battle)
        finally:
            cleanup_battle_history(getattr(battle, "battle_tag", None))
