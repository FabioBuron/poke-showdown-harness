"""PyTorch Actor-Critic networks with action masking and checkpoint utilities."""

from __future__ import annotations

import math
import os
import shutil
import uuid
from pathlib import Path

import torch
from torch import nn
from torch.distributions import Categorical

from poke_harness.core.actions import ACTION_SPACE_SIZE
from poke_harness.core.features import (
    BENCH_FEAT_DIM,
    BENCH_SLOTS,
    CONTEXT_DIM,
    FEATURE_DIM,
    HISTORY_FEAT_DIM,
    HISTORY_SLOTS,
    MOVE_FEAT_DIM,
    MOVE_SLOTS,
    OPP_BENCH_FEAT_DIM,
    OPP_BENCH_SLOTS,
    PRIV_FEAT_DIM,
    PRIV_SLOTS,
)


def _ortho_linear(in_features: int, out_features: int, gain: float) -> nn.Linear:
    """Create a ``nn.Linear`` layer with orthogonal weight init and zero bias."""
    layer = nn.Linear(in_features, out_features)
    nn.init.orthogonal_(layer.weight, gain=gain)
    nn.init.constant_(layer.bias, 0.0)
    return layer


def _zero_bias_linear(in_features: int, out_features: int) -> nn.Linear:
    """Create a ``nn.Linear`` layer with zero-initialized bias."""
    layer = nn.Linear(in_features, out_features)
    nn.init.constant_(layer.bias, 0.0)
    return layer


def _masked_max_pool(emb: torch.Tensor, exists: torch.Tensor) -> torch.Tensor:
    """Max-pool ``emb`` ``(B, S, H)`` over slots where ``exists`` ``(B, S)`` is True.

    Rows with no existing slots return exact zeros without ``-1e9`` or ``NaN`` leakage.
    """
    masked = emb.masked_fill(~exists.unsqueeze(-1), -1e9)
    max_vals = masked.max(dim=1).values
    has_any = exists.any(dim=1, keepdim=True)
    return torch.where(has_any, max_vals, torch.zeros_like(max_vals))


def _masked_mean_pool(emb: torch.Tensor, exists: torch.Tensor) -> torch.Tensor:
    """Mean-pool ``emb`` ``(B, S, D)`` over slots where ``exists`` ``(B, S)`` is True.

    Rows with no existing slots return exact 0.0 and finite gradients.
    """
    mask = exists.unsqueeze(-1).to(dtype=emb.dtype)
    counts = mask.sum(dim=1)
    safe_sum = (emb * mask).sum(dim=1)
    mean = safe_sum / counts.clamp(min=1.0)
    return torch.where(counts > 0.0, mean, torch.zeros_like(mean))


class _ActorCriticBase(nn.Module):
    """Shared masked-action distribution, sampling, and evaluation methods."""

    input_dim: int

    @property
    def feature_dim(self) -> int:
        return self.input_dim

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
        privileged_x: torch.Tensor | None = None,
    ) -> Categorical:
        """Compute masked ``Categorical`` action distribution for observations ``x``."""
        logits, _ = self.forward(x, privileged_x=privileged_x)
        return Categorical(logits=self._mask_logits(logits, action_mask))

    def act(
        self,
        x: torch.Tensor,
        action_mask: torch.Tensor,
        deterministic: bool = False,
        privileged_x: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Select actions, log-probabilities, and state values in a single forward pass."""
        logits, value = self.forward(x, privileged_x=privileged_x)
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
        privileged_x: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Evaluate log-probabilities, distribution entropy, and state values for actions."""
        logits, values = self.forward(x, privileged_x=privileged_x)
        masked_logits = self._mask_logits(logits, action_mask)
        dist = Categorical(logits=masked_logits)
        return dist.log_prob(actions), dist.entropy(), values


class ActorCriticNet(_ActorCriticBase):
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
            layers.append(_ortho_linear(in_dim, hidden_dim, gain=math.sqrt(2.0)))
            layers.append(nn.Tanh())
            in_dim = hidden_dim

        self.trunk = nn.Sequential(*layers)
        self.actor_head = _ortho_linear(in_dim, action_dim, gain=0.01)
        self.critic_head = _ortho_linear(in_dim, 1, gain=1.0)

    def forward(
        self,
        x: torch.Tensor,
        privileged_x: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return raw policy logits ``(B, action_dim)`` and state values ``(B,)``."""
        del privileged_x
        features = self.trunk(x)
        logits = self.actor_head(features)
        value = self.critic_head(features).squeeze(-1)
        return logits, value


class SlotActorCriticNet(_ActorCriticBase):
    """Slot-equivariant Actor-Critic network with shared move and bench encoders."""

    def __init__(
        self,
        hidden_dim: int = 128,
        context_dim: int = CONTEXT_DIM,
        move_slots: int = MOVE_SLOTS,
        move_dim: int = MOVE_FEAT_DIM,
        bench_slots: int = BENCH_SLOTS,
        bench_dim: int = BENCH_FEAT_DIM,
        opp_bench_slots: int = OPP_BENCH_SLOTS,
        opp_bench_dim: int = OPP_BENCH_FEAT_DIM,
        history_slots: int | None = None,
        history_dim: int | None = None,
    ) -> None:
        super().__init__()
        if hidden_dim <= 0:
            raise ValueError("hidden_dim must be positive")

        resolved_history_slots = (
            (HISTORY_SLOTS if (opp_bench_slots > 0 and opp_bench_dim == OPP_BENCH_FEAT_DIM) else 0)
            if history_slots is None
            else history_slots
        )
        resolved_history_dim = (
            (HISTORY_FEAT_DIM if resolved_history_slots > 0 else 0)
            if history_dim is None
            else history_dim
        )

        self.hidden_dim = hidden_dim
        self.context_dim = context_dim
        self.move_slots = move_slots
        self.move_dim = move_dim
        self.bench_slots = bench_slots
        self.bench_dim = bench_dim
        self.opp_bench_slots = opp_bench_slots
        self.opp_bench_dim = opp_bench_dim
        self.history_slots = resolved_history_slots
        self.history_dim = resolved_history_dim
        self.input_dim = (
            context_dim
            + move_slots * move_dim
            + bench_slots * bench_dim
            + opp_bench_slots * opp_bench_dim
            + resolved_history_slots * resolved_history_dim
        )
        self.action_dim = move_slots + bench_slots

        hidden_gain = math.sqrt(2.0)
        self.context_encoder = nn.Sequential(
            _ortho_linear(context_dim, hidden_dim, gain=hidden_gain),
            nn.Tanh(),
            _ortho_linear(hidden_dim, hidden_dim, gain=hidden_gain),
            nn.Tanh(),
        )
        self.move_encoder = nn.Sequential(
            _ortho_linear(hidden_dim + move_dim, hidden_dim, gain=hidden_gain),
            nn.Tanh(),
            _ortho_linear(hidden_dim, hidden_dim, gain=hidden_gain),
            nn.Tanh(),
        )
        self.move_actor_head = nn.Sequential(
            _ortho_linear(3 * hidden_dim, hidden_dim, gain=hidden_gain),
            nn.Tanh(),
            _ortho_linear(hidden_dim, 1, gain=0.01),
        )
        self.bench_encoder = nn.Sequential(
            _ortho_linear(hidden_dim + bench_dim, hidden_dim, gain=hidden_gain),
            nn.Tanh(),
            _ortho_linear(hidden_dim, hidden_dim, gain=hidden_gain),
            nn.Tanh(),
        )
        self.bench_actor_head = nn.Sequential(
            _ortho_linear(3 * hidden_dim, hidden_dim, gain=hidden_gain),
            nn.Tanh(),
            _ortho_linear(hidden_dim, 1, gain=0.01),
        )
        self.critic_head = nn.Sequential(
            _ortho_linear(3 * hidden_dim, hidden_dim, gain=hidden_gain),
            nn.Tanh(),
            _ortho_linear(hidden_dim, 1, gain=1.0),
        )

    def forward(
        self,
        x: torch.Tensor,
        privileged_x: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return raw policy logits and state values for 1D or batched 2D observations."""
        del privileged_x
        squeeze_output = x.ndim == 1
        if squeeze_output:
            x = x.unsqueeze(0)

        batch_size = x.shape[0]
        moves_end = self.context_dim + self.move_slots * self.move_dim
        bench_end = moves_end + self.bench_slots * self.bench_dim

        ctx_in = x[:, : self.context_dim]
        moves_in = x[:, self.context_dim : moves_end].reshape(
            batch_size, self.move_slots, self.move_dim
        )
        bench_in = x[:, moves_end:bench_end].reshape(
            batch_size, self.bench_slots, self.bench_dim
        )

        ctx = self.context_encoder(ctx_in)

        ctx_moves = ctx.unsqueeze(1).expand(-1, self.move_slots, -1)
        move_emb = self.move_encoder(torch.cat([ctx_moves, moves_in], dim=-1))

        ctx_bench = ctx.unsqueeze(1).expand(-1, self.bench_slots, -1)
        bench_emb = self.bench_encoder(torch.cat([ctx_bench, bench_in], dim=-1))

        move_exists = moves_in[:, :, 0] > 0.5
        bench_exists = bench_in[:, :, 0] > 0.5
        move_pool = _masked_max_pool(move_emb, move_exists)
        bench_pool = _masked_max_pool(bench_emb, bench_exists)

        move_ctx_in = torch.cat(
            [
                move_emb,
                move_pool.unsqueeze(1).expand(-1, self.move_slots, -1),
                bench_pool.unsqueeze(1).expand(-1, self.move_slots, -1),
            ],
            dim=-1,
        )
        move_logits = self.move_actor_head(move_ctx_in).squeeze(-1)

        bench_ctx_in = torch.cat(
            [
                bench_emb,
                move_pool.unsqueeze(1).expand(-1, self.bench_slots, -1),
                bench_pool.unsqueeze(1).expand(-1, self.bench_slots, -1),
            ],
            dim=-1,
        )
        bench_logits = self.bench_actor_head(bench_ctx_in).squeeze(-1)

        logits = torch.cat([move_logits, bench_logits], dim=-1)

        critic_in = torch.cat([ctx, move_pool, bench_pool], dim=-1)
        value = self.critic_head(critic_in).squeeze(-1)

        if squeeze_output:
            return logits.squeeze(0), value.squeeze(0)
        return logits, value


class EntityTransformerNet(_ActorCriticBase):
    """Permutation-equivariant Transformer Actor-Critic over battle entities."""

    def __init__(
        self,
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 2,
        ffn_dim: int | None = None,
        context_dim: int = CONTEXT_DIM,
        move_slots: int = MOVE_SLOTS,
        move_dim: int = MOVE_FEAT_DIM,
        bench_slots: int = BENCH_SLOTS,
        bench_dim: int = BENCH_FEAT_DIM,
        opp_bench_slots: int = OPP_BENCH_SLOTS,
        opp_bench_dim: int = OPP_BENCH_FEAT_DIM,
        history_slots: int = HISTORY_SLOTS,
        history_dim: int = HISTORY_FEAT_DIM,
        use_privileged_critic: bool = False,
        priv_slots: int = PRIV_SLOTS,
        priv_dim: int = PRIV_FEAT_DIM,
    ) -> None:
        super().__init__()
        if d_model <= 0:
            raise ValueError("d_model must be positive")
        if n_heads <= 0:
            raise ValueError("n_heads must be positive")
        if n_layers <= 0:
            raise ValueError("n_layers must be positive")
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        resolved_ffn_dim = 2 * d_model if ffn_dim is None else ffn_dim
        if resolved_ffn_dim <= 0:
            raise ValueError("ffn_dim must be positive")
        if history_slots < 0:
            raise ValueError("history_slots must be non-negative")
        if history_slots > 0 and history_dim <= 0:
            raise ValueError("history_dim must be positive when history_slots > 0")
        if priv_slots <= 0:
            raise ValueError("priv_slots must be positive")
        if priv_dim <= 0:
            raise ValueError("priv_dim must be positive")

        self.d_model = d_model
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.ffn_dim = resolved_ffn_dim
        self.context_dim = context_dim
        self.move_slots = move_slots
        self.move_dim = move_dim
        self.bench_slots = bench_slots
        self.bench_dim = bench_dim
        self.opp_bench_slots = opp_bench_slots
        self.opp_bench_dim = opp_bench_dim
        self.history_slots = history_slots
        self.history_dim = history_dim
        self.use_privileged_critic = use_privileged_critic
        self.priv_slots = priv_slots
        self.priv_dim = priv_dim
        self.input_dim = (
            context_dim
            + move_slots * move_dim
            + bench_slots * bench_dim
            + opp_bench_slots * opp_bench_dim
            + history_slots * history_dim
        )
        self.action_dim = move_slots + bench_slots

        self.ctx_proj = nn.Sequential(
            _zero_bias_linear(context_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            _zero_bias_linear(d_model, d_model),
        )
        self.move_proj = nn.Sequential(
            _zero_bias_linear(move_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            _zero_bias_linear(d_model, d_model),
        )
        self.bench_proj = nn.Sequential(
            _zero_bias_linear(bench_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            _zero_bias_linear(d_model, d_model),
        )
        self.opp_bench_proj = nn.Sequential(
            _zero_bias_linear(opp_bench_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            _zero_bias_linear(d_model, d_model),
        )

        if history_slots > 0:
            self.history_proj: nn.Module | None = nn.Sequential(
                _zero_bias_linear(history_dim, d_model),
                nn.LayerNorm(d_model),
                nn.GELU(),
            )
            self.history_pos_emb: nn.Embedding | None = nn.Embedding(history_slots, d_model)
            self.register_buffer(
                "history_pos_ids",
                torch.arange(history_slots, dtype=torch.long),
                persistent=False,
            )
            self.entity_type_emb = nn.Embedding(5, d_model)
            entity_type_ids = (
                [0]
                + [1] * move_slots
                + [2] * bench_slots
                + [3] * opp_bench_slots
                + [4] * history_slots
            )
        else:
            self.history_proj = None
            self.history_pos_emb = None
            self.entity_type_emb = nn.Embedding(4, d_model)
            entity_type_ids = (
                [0]
                + [1] * move_slots
                + [2] * bench_slots
                + [3] * opp_bench_slots
            )

        self.register_buffer(
            "entity_type_ids",
            torch.tensor(entity_type_ids, dtype=torch.long),
            persistent=False,
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=resolved_ffn_dim,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=n_layers,
            norm=nn.LayerNorm(d_model),
            enable_nested_tensor=False,
        )

        self.move_actor_head = nn.Sequential(
            _zero_bias_linear(d_model, d_model),
            nn.GELU(),
            _ortho_linear(d_model, 1, gain=0.01),
        )
        self.bench_actor_head = nn.Sequential(
            _zero_bias_linear(d_model, d_model),
            nn.GELU(),
            _ortho_linear(d_model, 1, gain=0.01),
        )

        base_critic_blocks = 5 if history_slots > 0 else 4
        if use_privileged_critic:
            self.priv_encoder: nn.Module | None = nn.Sequential(
                _zero_bias_linear(priv_dim, d_model),
                nn.LayerNorm(d_model),
                nn.GELU(),
                _zero_bias_linear(d_model, d_model),
            )
            critic_in_dim = (base_critic_blocks + 1) * d_model
        else:
            self.priv_encoder = None
            critic_in_dim = base_critic_blocks * d_model
        self.critic_head = nn.Sequential(
            _zero_bias_linear(critic_in_dim, d_model),
            nn.GELU(),
            _ortho_linear(d_model, 1, gain=1.0),
        )

    def forward(
        self,
        x: torch.Tensor,
        privileged_x: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return raw policy logits and state values for 1D or batched 2D observations."""
        squeeze_output = x.ndim == 1
        if squeeze_output:
            x = x.unsqueeze(0)

        batch_size = x.shape[0]
        moves_end = self.context_dim + self.move_slots * self.move_dim
        bench_end = moves_end + self.bench_slots * self.bench_dim
        opp_bench_end = bench_end + self.opp_bench_slots * self.opp_bench_dim

        ctx_in = x[:, : self.context_dim]
        moves_in = x[:, self.context_dim : moves_end].reshape(
            batch_size, self.move_slots, self.move_dim
        )
        bench_in = x[:, moves_end:bench_end].reshape(
            batch_size, self.bench_slots, self.bench_dim
        )
        opp_bench_in = x[:, bench_end:opp_bench_end].reshape(
            batch_size, self.opp_bench_slots, self.opp_bench_dim
        )

        ctx_tok = self.ctx_proj(ctx_in).unsqueeze(1)
        move_tok = self.move_proj(moves_in)
        bench_tok = self.bench_proj(bench_in)
        opp_tok = self.opp_bench_proj(opp_bench_in)

        move_exists = moves_in[:, :, 0] > 0.5
        bench_exists = bench_in[:, :, 0] > 0.5
        opp_exists = opp_bench_in[:, :, 0] > 0.5
        ctx_pad = torch.zeros(
            (batch_size, 1), dtype=torch.bool, device=ctx_tok.device
        )

        if self.history_slots > 0:
            assert self.history_proj is not None
            assert self.history_pos_emb is not None
            hist_in = x[:, opp_bench_end:].reshape(
                batch_size, self.history_slots, self.history_dim
            )
            hist_tok = self.history_proj(hist_in) + self.history_pos_emb(
                self.history_pos_ids
            ).unsqueeze(0)
            hist_exists = hist_in[:, :, 0] > 0.5
            tokens = torch.cat([ctx_tok, move_tok, bench_tok, opp_tok, hist_tok], dim=1)
            mask_parts = [ctx_pad, ~move_exists, ~bench_exists, ~opp_exists, ~hist_exists]
        else:
            hist_exists = None
            tokens = torch.cat([ctx_tok, move_tok, bench_tok, opp_tok], dim=1)
            mask_parts = [ctx_pad, ~move_exists, ~bench_exists, ~opp_exists]

        tokens = tokens + self.entity_type_emb(self.entity_type_ids).unsqueeze(0)
        src_key_padding_mask = torch.cat(mask_parts, dim=1)

        h = self.transformer(tokens, src_key_padding_mask=src_key_padding_mask)

        move_start = 1
        bench_start = move_start + self.move_slots
        opp_start = bench_start + self.bench_slots
        hist_start = opp_start + self.opp_bench_slots

        ctx_out = h[:, 0]
        move_out = h[:, move_start:bench_start]
        bench_out = h[:, bench_start:opp_start]
        opp_out = h[:, opp_start:hist_start]

        move_logits = self.move_actor_head(move_out).squeeze(-1)
        bench_logits = self.bench_actor_head(bench_out).squeeze(-1)
        logits = torch.cat([move_logits, bench_logits], dim=-1)

        move_pool = _masked_mean_pool(move_out, move_exists)
        bench_pool = _masked_mean_pool(bench_out, bench_exists)
        opp_pool = _masked_mean_pool(opp_out, opp_exists)
        critic_parts = [ctx_out, move_pool, bench_pool, opp_pool]
        if self.history_slots > 0:
            assert hist_exists is not None
            hist_out = h[:, hist_start:]
            hist_pool = _masked_mean_pool(hist_out, hist_exists)
            critic_parts.append(hist_pool)

        if self.use_privileged_critic:
            assert self.priv_encoder is not None
            if privileged_x is None:
                priv_pool = torch.zeros_like(ctx_out)
            else:
                priv_tensor = privileged_x
                if priv_tensor.ndim == 1:
                    priv_tensor = priv_tensor.unsqueeze(0)
                priv_tensor = priv_tensor.to(device=x.device, dtype=x.dtype)
                priv_in = priv_tensor.reshape(batch_size, self.priv_slots, self.priv_dim)
                priv_exists = priv_in[:, :, 0] > 0.5
                priv_pool = _masked_mean_pool(self.priv_encoder(priv_in), priv_exists)
            critic_parts.append(priv_pool)

        critic_in = torch.cat(critic_parts, dim=-1)
        value = self.critic_head(critic_in).squeeze(-1)

        if squeeze_output:
            return logits.squeeze(0), value.squeeze(0)
        return logits, value


PolicyNet = ActorCriticNet | SlotActorCriticNet | EntityTransformerNet


def save_checkpoint(path: str | Path, model: PolicyNet) -> None:
    """Save model architecture config and CPU state dict to ``path``."""
    ckpt_path = Path(path)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    cpu_state_dict = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    if isinstance(model, EntityTransformerNet):
        payload = {
            "arch": "transformer",
            "config": {
                "feature_dim": model.input_dim,
                "d_model": model.d_model,
                "n_heads": model.n_heads,
                "n_layers": model.n_layers,
                "ffn_dim": model.ffn_dim,
                "context_dim": model.context_dim,
                "move_slots": model.move_slots,
                "move_dim": model.move_dim,
                "bench_slots": model.bench_slots,
                "bench_dim": model.bench_dim,
                "opp_bench_slots": model.opp_bench_slots,
                "opp_bench_dim": model.opp_bench_dim,
                "history_slots": model.history_slots,
                "history_dim": model.history_dim,
                "use_privileged_critic": model.use_privileged_critic,
                "priv_slots": model.priv_slots,
                "priv_dim": model.priv_dim,
            },
            "state_dict": cpu_state_dict,
        }
    elif isinstance(model, SlotActorCriticNet):
        payload = {
            "arch": "slot",
            "config": {
                "feature_dim": model.input_dim,
                "hidden_dim": model.hidden_dim,
                "context_dim": model.context_dim,
                "move_slots": model.move_slots,
                "move_dim": model.move_dim,
                "bench_slots": model.bench_slots,
                "bench_dim": model.bench_dim,
                "opp_bench_slots": model.opp_bench_slots,
                "opp_bench_dim": model.opp_bench_dim,
                "history_slots": model.history_slots,
                "history_dim": model.history_dim,
                "cross_context": True,
            },
            "state_dict": cpu_state_dict,
        }
    else:
        payload = {
            "arch": "mlp",
            "config": {
                "input_dim": model.input_dim,
                "action_dim": model.action_dim,
                "hidden_sizes": list(model.hidden_sizes),
            },
            "state_dict": cpu_state_dict,
        }
    torch.save(payload, ckpt_path)


def load_checkpoint(
    path: str | Path,
    device: str | torch.device = "cpu",
) -> PolicyNet:
    """Load an Actor-Critic checkpoint from ``path`` onto ``device`` in eval mode."""
    payload = torch.load(Path(path), map_location=device, weights_only=True)
    arch = payload.get("arch", "mlp")
    config = payload["config"]
    if arch == "transformer":
        model: PolicyNet = EntityTransformerNet(
            d_model=config["d_model"],
            n_heads=config["n_heads"],
            n_layers=config["n_layers"],
            ffn_dim=config.get("ffn_dim"),
            context_dim=config["context_dim"],
            move_slots=config["move_slots"],
            move_dim=config["move_dim"],
            bench_slots=config["bench_slots"],
            bench_dim=config["bench_dim"],
            opp_bench_slots=config.get("opp_bench_slots", OPP_BENCH_SLOTS),
            opp_bench_dim=config.get("opp_bench_dim", OPP_BENCH_FEAT_DIM),
            history_slots=config.get("history_slots", 0),
            history_dim=config.get("history_dim", 0),
            use_privileged_critic=config.get("use_privileged_critic", False),
            priv_slots=config.get("priv_slots", PRIV_SLOTS),
            priv_dim=config.get("priv_dim", PRIV_FEAT_DIM),
        )
    elif arch == "slot":
        if not config.get("cross_context", False):
            raise ValueError(
                "Incompatible legacy SlotActorCriticNet checkpoint without cross_context=True"
            )
        model = SlotActorCriticNet(
            hidden_dim=config["hidden_dim"],
            context_dim=config["context_dim"],
            move_slots=config["move_slots"],
            move_dim=config["move_dim"],
            bench_slots=config["bench_slots"],
            bench_dim=config["bench_dim"],
            opp_bench_slots=config.get("opp_bench_slots", 0),
            opp_bench_dim=config.get("opp_bench_dim", 0),
            history_slots=config.get("history_slots", 0),
            history_dim=config.get("history_dim", 0),
        )
    elif arch == "mlp":
        model = ActorCriticNet(
            input_dim=config["input_dim"],
            action_dim=config["action_dim"],
            hidden_sizes=tuple(config["hidden_sizes"]),
        )
    else:
        raise ValueError(f"Unsupported checkpoint architecture: {arch!r}")
    model.load_state_dict(payload["state_dict"])
    model.to(device)
    model.eval()
    return model


def atomic_backup_checkpoint(
    src_path: str | Path,
    backup_dir: str | Path | None,
) -> Path | None:
    """Atomically copy ``src_path`` into ``backup_dir`` via a temp file + os.replace."""
    if backup_dir is None:
        return None
    src = Path(src_path)
    dst_dir = Path(backup_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)
    dst = dst_dir / src.name
    tmp = dst_dir / f".{src.name}.{uuid.uuid4().hex[:8]}.tmp"
    try:
        shutil.copy2(src, tmp)
        os.replace(tmp, dst)
    except BaseException:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise
    return dst
