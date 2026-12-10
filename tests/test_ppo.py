from __future__ import annotations

import importlib.util
import io
import math
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from poke_harness.agents.nn_model import (
    ActorCriticNet,
    EntityTransformerNet,
    SlotActorCriticNet,
    save_checkpoint,
)
from poke_harness.core.actions import ACTION_SPACE_SIZE
from poke_harness.core.features import (
    BENCH_FEAT_DIM,
    BENCH_SLOTS,
    CONTEXT_DIM,
    FEATURE_DIM,
    MOVE_FEAT_DIM,
    MOVE_SLOTS,
    PRIV_DIM,
    PRIV_FEAT_DIM,
    PRIV_SLOTS,
)
from poke_harness.core.state import (
    ActivePokemonState,
    BattleState,
    BenchPokemonState,
    OpponentBenchPokemonState,
)
from poke_harness.training.ppo import (
    PPOConfig,
    PPOTrainer,
    RolloutBatch,
    RolloutBuffer,
    compute_board_potential,
    compute_team_board_potential,
    compute_turn_reward,
    resolve_device,
)


def _make_active(
    *,
    species: str = "tauros",
    hp_fraction: float = 1.0,
    status: str | None = None,
) -> ActivePokemonState:
    return ActivePokemonState(
        species=species,
        hp_fraction=hp_fraction,
        types=["normal"],
        status=status,
        boosts={},
        base_speed=110,
    )


def _make_bench(count: int, *, fainted_count: int = 0) -> list[BenchPokemonState]:
    bench: list[BenchPokemonState] = []
    for idx in range(count):
        is_fainted = idx < fainted_count
        bench.append(
            BenchPokemonState(
                species=f"mon{idx}",
                hp_fraction=0.0 if is_fainted else 1.0,
                types=["normal"],
                status=None,
                fainted=is_fainted,
                offensive_multiplier=1.0,
                defensive_multiplier=1.0,
                can_switch=not is_fainted,
            )
        )
    return bench


def _make_state(
    *,
    my_hp: float = 1.0,
    opp_hp: float = 1.0,
    my_status: str | None = None,
    opp_status: str | None = None,
    my_bench_alive: int = 5,
    my_bench_fainted: int = 0,
    opp_remaining: int = 6,
    turn: int = 1,
) -> BattleState:
    return BattleState(
        turn=turn,
        my_active=_make_active(hp_fraction=my_hp, status=my_status),
        my_moves=[],
        my_bench=_make_bench(
            my_bench_alive + my_bench_fainted,
            fainted_count=my_bench_fainted,
        ),
        opponent_active=_make_active(
            species="chansey", hp_fraction=opp_hp, status=opp_status
        ),
        opponent_remaining_pokemon=opp_remaining,
        force_switch=False,
    )


class PBRSTests(unittest.TestCase):
    def test_status_severity_ordering_and_case_insensitivity(self) -> None:
        base = compute_board_potential(_make_state(opp_status=None))
        pot_slp = compute_board_potential(_make_state(opp_status="slp"))
        pot_frz = compute_board_potential(_make_state(opp_status="FRZ"))
        pot_par = compute_board_potential(_make_state(opp_status="Par"))
        pot_psn = compute_board_potential(_make_state(opp_status="psn"))
        pot_brn = compute_board_potential(_make_state(opp_status="BRN"))
        pot_tox = compute_board_potential(_make_state(opp_status="tox"))

        self.assertGreater(pot_frz, pot_slp)
        self.assertAlmostEqual(pot_psn, pot_brn, places=12)
        self.assertAlmostEqual(pot_psn, pot_tox, places=12)
        self.assertGreater(pot_slp, pot_par)
        self.assertGreater(pot_par, pot_psn)
        self.assertGreater(pot_psn, base)

    def test_losing_pokemon_lowers_potential(self) -> None:
        full_team = _make_state(my_bench_alive=5, my_bench_fainted=0, opp_remaining=6)
        lost_one = _make_state(my_bench_alive=4, my_bench_fainted=1, opp_remaining=6)
        self.assertLess(
            compute_board_potential(lost_one),
            compute_board_potential(full_team),
        )

    def test_potential_strictly_bounded_in_extreme_states(self) -> None:
        extreme_pos = _make_state(
            my_hp=10.0,
            opp_hp=0.0,
            opp_status="SLP",
            my_bench_alive=15,
            opp_remaining=0,
        )
        extreme_neg = _make_state(
            my_hp=0.0,
            opp_hp=10.0,
            my_status="FRZ",
            my_bench_alive=0,
            my_bench_fainted=6,
            opp_remaining=20,
        )
        pot_pos = compute_board_potential(extreme_pos)
        pot_neg = compute_board_potential(extreme_neg)
        self.assertGreaterEqual(pot_pos, -0.35)
        self.assertLessEqual(pot_pos, 0.35)
        self.assertEqual(pot_pos, 0.35)
        self.assertGreaterEqual(pot_neg, -0.35)
        self.assertLessEqual(pot_neg, 0.35)
        self.assertEqual(pot_neg, -0.35)

    def test_pbrs_anti_farming_invariance(self) -> None:
        state_a = _make_state(
            my_hp=0.85,
            opp_hp=0.60,
            my_status="PAR",
            opp_status=None,
            my_bench_alive=4,
            my_bench_fainted=1,
            opp_remaining=5,
        )
        state_b = _make_state(
            my_hp=0.45,
            opp_hp=0.90,
            my_status=None,
            opp_status="SLP",
            my_bench_alive=3,
            my_bench_fainted=2,
            opp_remaining=4,
        )
        cycle_sum = compute_turn_reward(state_a, state_b, False, None) + compute_turn_reward(
            state_b, state_a, False, None
        )
        self.assertAlmostEqual(cycle_sum, 0.0, places=12)

    def test_compute_turn_reward_shaping_zero_and_outcomes(self) -> None:
        state_a = _make_state(my_hp=1.0, opp_hp=1.0, opp_status=None)
        state_b = _make_state(my_hp=0.7, opp_hp=0.4, opp_status="SLP")

        self.assertEqual(
            compute_turn_reward(state_a, state_b, False, None, shaping_weight=0.0),
            0.0,
        )
        self.assertEqual(
            compute_turn_reward(state_a, state_b, True, True, shaping_weight=0.0),
            1.0,
        )
        self.assertEqual(
            compute_turn_reward(state_a, state_b, True, False, shaping_weight=0.0),
            -1.0,
        )
        self.assertEqual(
            compute_turn_reward(None, state_b, False, None, shaping_weight=1.0),
            0.0,
        )

        sleep_reward = compute_turn_reward(
            _make_state(opp_status=None),
            _make_state(opp_status="SLP"),
            battle_finished=False,
            won=None,
            shaping_weight=1.0,
        )
        self.assertGreater(sleep_reward, 0.0)

        win_reward = compute_turn_reward(
            state_a,
            _make_state(my_hp=0.9, opp_hp=0.0, opp_remaining=0),
            battle_finished=True,
            won=True,
        )
        loss_reward = compute_turn_reward(
            state_a,
            _make_state(my_hp=0.0, my_bench_alive=0, my_bench_fainted=5, opp_hp=0.9),
            battle_finished=True,
            won=False,
        )
        # Terminal absorbing potential Phi(s_T) = 0.0 -> shaping = 0.0 - Phi(state_a)
        expected_terminal_shaping = -compute_board_potential(state_a)
        self.assertAlmostEqual(win_reward, 1.0 + expected_terminal_shaping, places=12)
        self.assertAlmostEqual(loss_reward, -1.0 + expected_terminal_shaping, places=12)

        # Verify telescoping over a multi-step episode ending in terminal state:
        # sum of shaping terms == -Phi(s_0)
        s0 = _make_state(my_hp=1.0, opp_hp=1.0)
        s1 = _make_state(my_hp=0.8, opp_hp=0.4, opp_status="SLP")
        s2 = _make_state(my_hp=0.8, opp_hp=0.0, opp_remaining=0)
        total_shaping = (
            compute_turn_reward(s0, s1, battle_finished=False, won=None)
            + (compute_turn_reward(s1, s2, battle_finished=True, won=True) - 1.0)
        )
        self.assertAlmostEqual(total_shaping, -compute_board_potential(s0), places=12)
        self.assertGreater(win_reward, 0.9)
        self.assertLess(loss_reward, -0.9)


class RolloutBufferTests(unittest.TestCase):
    def test_gae_normalization_shapes_and_episode_boundary(self) -> None:
        buf = RolloutBuffer()
        obs = np.zeros(FEATURE_DIM, dtype=np.float32)
        mask = np.ones(ACTION_SPACE_SIZE, dtype=bool)

        # Episode 1: steps 0, 1 (done=True at step 1)
        # Episode 2: steps 2, 3 (done=False at step 3, bootstrapped with last_value=0.5)
        transitions = [
            (0.1, 0.2, False),
            (1.0, 0.3, True),
            (0.2, 0.4, False),
            (0.5, 0.6, False),
        ]
        for idx, (reward, value, done) in enumerate(transitions):
            buf.add(obs + idx, mask, idx % ACTION_SPACE_SIZE, -1.0, reward, value, done)

        gamma = 0.99
        gae_lambda = 0.95
        last_value = 0.5
        returns, advantages = buf.compute_returns_and_advantages(
            last_value=last_value, gamma=gamma, gae_lambda=gae_lambda
        )

        self.assertEqual(returns.shape, (4,))
        self.assertEqual(advantages.shape, (4,))
        self.assertEqual(returns.dtype, np.float32)
        self.assertEqual(advantages.dtype, np.float32)
        self.assertTrue(np.isfinite(returns).all())
        self.assertTrue(np.isfinite(advantages).all())

        # Normalized advantages have mean ~0 and std ~1.
        self.assertAlmostEqual(float(advantages.mean()), 0.0, places=5)
        self.assertAlmostEqual(float(advantages.std()), 1.0, places=5)

        # Verify Episode 1 return at t=1 does NOT include Episode 2 values (done=True).
        # At t=1: delta_1 = 1.0 - 0.3 = 0.7 -> return_1 = adv_1 + val_1 = 0.7 + 0.3 = 1.0.
        self.assertAlmostEqual(float(returns[1]), 1.0, places=5)
        # At t=0: delta_0 = 0.1 + 0.99*0.3 - 0.2 = 0.197; adv_0 = 0.197 + 0.99*0.95*0.7 = 0.85535
        # return_0 = 0.85535 + 0.2 = 1.05535.
        expected_ret0 = (0.1 + gamma * 0.3 - 0.2) + gamma * gae_lambda * 0.7 + 0.2
        self.assertAlmostEqual(float(returns[0]), expected_ret0, places=5)

        batches = list(buf.iter_minibatches(batch_size=2))
        self.assertEqual(len(batches), 2)
        for batch in batches:
            self.assertIsInstance(batch, RolloutBatch)
            self.assertEqual(batch.obs.dtype, torch.float32)
            self.assertEqual(batch.masks.dtype, torch.bool)
            self.assertEqual(batch.actions.dtype, torch.int64)
            self.assertEqual(batch.old_log_probs.dtype, torch.float32)
            self.assertEqual(batch.returns.dtype, torch.float32)
            self.assertEqual(batch.advantages.dtype, torch.float32)
            self.assertEqual(batch.obs.shape, (2, FEATURE_DIM))
            self.assertEqual(batch.masks.shape, (2, ACTION_SPACE_SIZE))


class PPOTrainerTests(unittest.TestCase):
    def test_update_changes_weights_and_returns_finite_metrics(self) -> None:
        torch.manual_seed(42)
        np.random.seed(42)

        model = ActorCriticNet(hidden_sizes=(64, 64))
        trainer = PPOTrainer(
            model,
            config=PPOConfig(epochs=3, batch_size=8, lr=1e-3),
            device="cpu",
        )
        initial_params = [p.detach().clone() for p in model.parameters()]

        buf = RolloutBuffer()
        for step in range(24):
            obs = np.random.rand(FEATURE_DIM).astype(np.float32)
            mask = np.zeros(ACTION_SPACE_SIZE, dtype=bool)
            mask[:4] = True
            with torch.no_grad():
                obs_t = torch.as_tensor(obs).unsqueeze(0)
                mask_t = torch.as_tensor(mask).unsqueeze(0)
                act_t, logp_t, val_t = model.act(obs_t, mask_t, deterministic=False)
            done = step in (11, 23)
            reward = 1.0 if done else 0.05
            buf.add(
                obs,
                mask,
                int(act_t.item()),
                float(logp_t.item()),
                reward,
                float(val_t.item()),
                done,
            )

        metrics = trainer.update(buf, last_value=0.0)
        self.assertEqual(
            set(metrics.keys()),
            {
                "policy_loss",
                "value_loss",
                "entropy",
                "total_loss",
                "kl_ref",
                "approx_kl",
                "aux_loss",
            },
        )
        for key, value in metrics.items():
            self.assertIsInstance(value, float, msg=f"{key} should be float")
            self.assertTrue(math.isfinite(value), msg=f"{key} is not finite: {value}")

        any_changed = any(
            not torch.equal(before, after.detach())
            for before, after in zip(initial_params, model.parameters(), strict=True)
        )
        self.assertTrue(any_changed, "Expected PPO update to modify model parameters")

    def test_empty_buffer_update_returns_zeros(self) -> None:
        model = ActorCriticNet(hidden_sizes=(32,))
        trainer = PPOTrainer(model)
        buf = RolloutBuffer()
        metrics = trainer.update(buf)
        self.assertEqual(
            metrics,
            {
                "policy_loss": 0.0,
                "value_loss": 0.0,
                "entropy": 0.0,
                "total_loss": 0.0,
                "kl_ref": 0.0,
                "approx_kl": 0.0,
                "aux_loss": 0.0,
            },
        )

    def test_all_forced_batch_skips_actor_loss_trains_critic_without_nan(self) -> None:
        torch.manual_seed(11)
        model = SlotActorCriticNet(hidden_dim=32)
        trainer = PPOTrainer(
            model,
            PPOConfig(epochs=2, batch_size=4, entropy_coef=0.05),
            device="cpu",
        )
        initial_move_head = [p.detach().clone() for p in model.move_actor_head.parameters()]
        initial_critic = [p.detach().clone() for p in model.critic_head.parameters()]

        buf = RolloutBuffer()
        forced_mask = np.array([True] + [False] * 8, dtype=bool)
        for i in range(6):
            obs = np.random.rand(FEATURE_DIM).astype(np.float32)
            buf.add(obs, forced_mask, 0, 0.0, 1.0 if i == 5 else 0.0, 0.0, i == 5)

        metrics = trainer.update(buf, last_value=0.0)
        for k, v in metrics.items():
            self.assertTrue(math.isfinite(v), msg=f"{k} not finite: {v}")
        self.assertEqual(metrics["policy_loss"], 0.0)
        self.assertEqual(metrics["entropy"], 0.0)
        self.assertGreater(metrics["value_loss"], 0.0)

        # Actor head weights unchanged when there are zero decision turns
        for before, after in zip(
            initial_move_head, model.move_actor_head.parameters(), strict=True
        ):
            self.assertTrue(torch.equal(before, after.detach()))
        # Critic head weights updated
        self.assertTrue(
            any(
                not torch.equal(before, after.detach())
                for before, after in zip(
                    initial_critic, model.critic_head.parameters(), strict=True
                )
            )
        )

    def test_forced_turns_excluded_from_policy_loss_and_entropy(self) -> None:
        torch.manual_seed(29)
        model = SlotActorCriticNet(hidden_dim=32)
        trainer = PPOTrainer(
            model,
            PPOConfig(epochs=1, batch_size=8, entropy_coef=0.02),
            device="cpu",
        )
        buf = RolloutBuffer()
        decision_mask = np.array([True, True] + [False] * 7, dtype=bool)
        forced_mask = np.array([True] + [False] * 8, dtype=bool)
        for i in range(8):
            obs = np.random.rand(FEATURE_DIM).astype(np.float32)
            mask = decision_mask if i < 4 else forced_mask
            with torch.no_grad():
                act_t, logp_t, val_t = model.act(
                    torch.as_tensor(obs).unsqueeze(0),
                    torch.as_tensor(mask).unsqueeze(0),
                )
            buf.add(
                obs,
                mask,
                int(act_t.item()),
                float(logp_t.item()),
                0.2 if i % 2 == 0 else -0.1,
                float(val_t.item()),
                i == 7,
            )

        metrics = trainer.update(buf, last_value=0.0)
        self.assertTrue(math.isfinite(metrics["policy_loss"]))
        self.assertGreater(metrics["entropy"], 0.5)  # 2-option decisions -> ~ln(2)=0.693, not diluted by 0.0 forced turns

    def test_rollout_batch_old_values_and_config_validation(self) -> None:
        buf = RolloutBuffer()
        obs = np.zeros(FEATURE_DIM, dtype=np.float32)
        mask = np.ones(ACTION_SPACE_SIZE, dtype=bool)
        buf.add(obs, mask, 0, -1.0, 0.5, 0.25, False)
        buf.add(obs, mask, 1, -1.0, 1.0, 0.75, True)
        buf.compute_returns_and_advantages(last_value=0.0, gamma=0.99, gae_lambda=0.95)
        batches = list(buf.iter_minibatches(batch_size=2))
        self.assertEqual(len(batches), 1)
        assert batches[0].old_values is not None
        self.assertEqual(sorted(batches[0].old_values.tolist()), [0.25, 0.75])

        with self.assertRaises(ValueError):
            PPOConfig(value_loss_type="smooth_l1")
        with self.assertRaises(ValueError):
            PPOConfig(value_clip_eps=-0.1)
        with self.assertRaises(ValueError):
            PPOConfig(kl_ref_coef=-0.01)
        with self.assertRaises(ValueError):
            PPOConfig(target_kl=-0.05)
        with self.assertRaises(ValueError):
            PPOConfig(aux_loss_coef=-0.1)

    def test_huber_and_clipped_value_loss(self) -> None:
        import copy

        torch.manual_seed(33)
        base_model = ActorCriticNet(hidden_sizes=(32,))
        obs = np.random.rand(8, FEATURE_DIM).astype(np.float32)
        mask = np.array([True, True] + [False] * 7, dtype=bool)

        def _make_buf() -> RolloutBuffer:
            b = RolloutBuffer()
            for i in range(8):
                b.add(obs[i], mask, 0, -0.7, 10.0 if i == 7 else 0.0, -5.0, i == 7)
            return b

        # Huber (delta=0.5) yields smaller value_loss than MSE on large errors
        m_mse = copy.deepcopy(base_model)
        m_huber = copy.deepcopy(base_model)
        t_mse = PPOTrainer(m_mse, PPOConfig(epochs=1, batch_size=8, value_loss_type="mse"))
        t_huber = PPOTrainer(m_huber, PPOConfig(epochs=1, batch_size=8, value_loss_type="huber"))
        met_mse = t_mse.update(_make_buf(), last_value=0.0)
        met_huber = t_huber.update(_make_buf(), last_value=0.0)
        self.assertLess(met_huber["value_loss"], met_mse["value_loss"])

        # Value clipping around old_values takes max(unclipped, clipped) >= unclipped
        m_clip = copy.deepcopy(base_model)
        m_noclip = copy.deepcopy(base_model)
        buf_clip = _make_buf()
        buf_noclip = _make_buf()
        # Run 2 epochs with high lr so predicted values drift away from old_values (-5.0)
        t_noclip = PPOTrainer(m_noclip, PPOConfig(epochs=1, batch_size=8, lr=0.0, value_clip_eps=0.0))
        t_clip = PPOTrainer(m_clip, PPOConfig(epochs=1, batch_size=8, lr=0.0, value_clip_eps=0.1))
        met_noclip = t_noclip.update(buf_noclip, last_value=0.0)
        met_clip = t_clip.update(buf_clip, last_value=0.0)
        # Since initial model output ~0.0 and old_values=-5.0, clipped prediction is -4.9 -> huge clipped error
        self.assertGreater(met_clip["value_loss"], met_noclip["value_loss"])

    def test_kl_ref_masked_regularization_zero_grad_and_actor_invariance(self) -> None:
        import copy

        torch.manual_seed(55)
        model = EntityTransformerNet(
            d_model=32, n_heads=4, n_layers=1, use_privileged_critic=True
        )
        ref_same = copy.deepcopy(model)
        trainer_same = PPOTrainer(
            model,
            PPOConfig(epochs=1, batch_size=8, lr=0.0, kl_ref_coef=0.1),
            device="cpu",
            ref_model=ref_same,
        )
        buf = RolloutBuffer()
        obs_batch = torch.rand(8, FEATURE_DIM)
        moves_end = CONTEXT_DIM + MOVE_SLOTS * MOVE_FEAT_DIM
        bench_end = moves_end + BENCH_SLOTS * BENCH_FEAT_DIM
        obs_batch[:, CONTEXT_DIM:moves_end].reshape(8, MOVE_SLOTS, MOVE_FEAT_DIM)[:, :, 0] = 1.0
        obs_batch[:, moves_end:bench_end].reshape(8, BENCH_SLOTS, BENCH_FEAT_DIM)[:, :, 0] = 1.0
        priv_a = torch.rand(8, PRIV_DIM)
        priv_b = torch.rand(8, PRIV_DIM)
        mask = np.array([True, True, False, False, True, False, False, False, False], dtype=bool)
        for i in range(8):
            buf.add(
                obs_batch[i].numpy(),
                mask,
                0,
                -1.0,
                0.5 if i == 7 else 0.0,
                0.0,
                i == 7,
                priv_obs=priv_a[i].numpy(),
            )
        met_same = trainer_same.update(buf, last_value=0.0)
        self.assertAlmostEqual(met_same["kl_ref"], 0.0, places=5)

        # Different ref_model -> positive kl_ref, ref_model untouched & zero grad, Actor invariant to priv_obs
        ref_diff = EntityTransformerNet(
            d_model=32, n_heads=4, n_layers=1, use_privileged_critic=True
        )
        ref_before = [p.detach().clone() for p in ref_diff.parameters()]
        m_a = copy.deepcopy(model)
        m_b = copy.deepcopy(model)
        t_a = PPOTrainer(m_a, PPOConfig(epochs=1, batch_size=8, lr=1e-3, kl_ref_coef=0.2), ref_model=ref_diff)
        t_b = PPOTrainer(m_b, PPOConfig(epochs=1, batch_size=8, lr=1e-3, kl_ref_coef=0.2), ref_model=copy.deepcopy(ref_diff))

        def _make_priv_buf(priv_tensor: torch.Tensor) -> RolloutBuffer:
            b = RolloutBuffer()
            for i in range(8):
                b.add(
                    obs_batch[i].numpy(),
                    mask,
                    0,
                    -1.0,
                    0.5 if i == 7 else 0.0,
                    0.0,
                    i == 7,
                    priv_obs=priv_tensor[i].numpy(),
                )
            b.compute_returns_and_advantages(0.0, 0.99, 0.95)
            return b

        torch.manual_seed(99)
        met_a = t_a.update(_make_priv_buf(priv_a), last_value=0.0)
        torch.manual_seed(99)
        met_b = t_b.update(_make_priv_buf(priv_b), last_value=0.0)

        self.assertGreater(met_a["kl_ref"], 0.0)
        self.assertAlmostEqual(met_a["kl_ref"], met_b["kl_ref"], places=6)
        # ref_model parameters must never require grad, get .grad, or change
        for p_before, p_after in zip(ref_before, ref_diff.parameters(), strict=True):
            self.assertFalse(p_after.requires_grad)
            self.assertIsNone(p_after.grad)
            self.assertTrue(torch.equal(p_before, p_after))

    def test_target_kl_early_stopping(self) -> None:
        torch.manual_seed(61)
        model = ActorCriticNet(hidden_sizes=(32,))
        trainer = PPOTrainer(
            model,
            PPOConfig(epochs=10, batch_size=8, lr=5e-2, target_kl=1e-7),
            device="cpu",
        )
        buf = RolloutBuffer()
        mask = np.array([True, True, False, False, False, False, False, False, False], dtype=bool)
        for i in range(16):
            obs = np.random.rand(FEATURE_DIM).astype(np.float32)
            with torch.inference_mode():
                act_t, lp_t, val_t = model.act(torch.as_tensor(obs).unsqueeze(0), torch.as_tensor(mask).unsqueeze(0))
            buf.add(obs, mask, int(act_t.item()), float(lp_t.item()), 1.0 if i == 15 else -0.5, float(val_t.item()), i == 15)

        step_calls = 0
        orig_step = trainer.optimizer.step

        def counting_step(*args, **kwargs):
            nonlocal step_calls
            step_calls += 1
            return orig_step(*args, **kwargs)

        with patch.object(trainer.optimizer, "step", side_effect=counting_step):
            metrics = trainer.update(buf, last_value=0.0)

        # 16 samples / batch_size 8 = 2 steps per epoch -> stops after epoch 1 (2 steps < 20 steps)
        self.assertLess(step_calls, 20)
        self.assertEqual(step_calls, 2)
        self.assertGreater(metrics["approx_kl"], 1.5 * 1e-7)

    def test_aux_opponent_modeling_loss_in_ppo_update(self) -> None:
        from poke_harness.core.features import HISTORY_FEAT_DIM, HISTORY_SLOTS

        torch.manual_seed(88)
        model_on = EntityTransformerNet(
            d_model=32,
            n_heads=4,
            n_layers=1,
            use_attn_pool=True,
            use_swiglu=True,
            use_aux_heads=True,
        )
        model_off = EntityTransformerNet(
            d_model=32,
            n_heads=4,
            n_layers=1,
            use_attn_pool=True,
            use_swiglu=True,
            use_aux_heads=True,
        )
        model_off.load_state_dict(model_on.state_dict())
        assert model_off.aux_opp_head is not None
        aux_before_off = [p.detach().clone() for p in model_off.aux_opp_head.parameters()]

        hist0_start = FEATURE_DIM - HISTORY_SLOTS * HISTORY_FEAT_DIM
        moves_end = CONTEXT_DIM + MOVE_SLOTS * MOVE_FEAT_DIM
        bench_end = moves_end + BENCH_SLOTS * BENCH_FEAT_DIM

        def _make_aux_buf() -> RolloutBuffer:
            buf = RolloutBuffer()
            mask = np.array([True, True] + [False] * 7, dtype=bool)
            for t in range(8):
                obs = np.zeros(FEATURE_DIM, dtype=np.float32)
                obs[CONTEXT_DIM:moves_end].reshape(MOVE_SLOTS, MOVE_FEAT_DIM)[:, 0] = 1.0
                obs[moves_end:bench_end].reshape(BENCH_SLOTS, BENCH_FEAT_DIM)[:, 0] = 1.0
                if t > 0 and t != 4:
                    obs[hist0_start + 0] = 1.0  # hist_exists
                    obs[hist0_start + 5] = 1.0 if (t % 2 == 1) else 0.0  # opp_was_switch
                    obs[hist0_start + 8] = 0.25 if (t % 2 == 0) else 0.0  # opp_dmg_dealt_frac
                with torch.inference_mode():
                    act_t, lp_t, val_t = model_on.act(
                        torch.as_tensor(obs).unsqueeze(0),
                        torch.as_tensor(mask).unsqueeze(0),
                    )
                done = t in (3, 7)
                buf.add(
                    obs,
                    mask,
                    int(act_t.item()),
                    float(lp_t.item()),
                    1.0 if done else 0.0,
                    float(val_t.item()),
                    done,
                )
            return buf

        buf_on = _make_aux_buf()
        buf_on.compute_returns_and_advantages(0.0, 0.99, 0.95)
        full_batch = next(buf_on.iter_minibatches(batch_size=8))
        assert full_batch.aux_mask is not None
        # t=0,1,2 have valid next-step history (t=3 is done=True -> masked; t=4,5,6 valid; t=7 done=True -> masked)
        self.assertEqual(int(full_batch.aux_mask.sum().item()), 6)

        trainer_on = PPOTrainer(
            model_on,
            PPOConfig(epochs=2, batch_size=8, lr=1e-3, aux_loss_coef=0.5),
            device="cpu",
        )
        assert model_on.aux_opp_head is not None
        aux_before_on = [p.detach().clone() for p in model_on.aux_opp_head.parameters()]
        met_on = trainer_on.update(buf_on, last_value=0.0)
        self.assertTrue(math.isfinite(met_on["aux_loss"]))
        self.assertGreater(met_on["aux_loss"], 0.0)
        for p in model_on.aux_opp_head.parameters():
            self.assertIsNotNone(p.grad)
            assert p.grad is not None
            self.assertGreater(float(p.grad.abs().sum().item()), 0.0)
        self.assertTrue(
            any(
                not torch.equal(b, a.detach())
                for b, a in zip(aux_before_on, model_on.aux_opp_head.parameters(), strict=True)
            )
        )

        # When aux_loss_coef=0.0, aux_opp_head is untouched and aux_loss==0.0
        trainer_off = PPOTrainer(
            model_off,
            PPOConfig(epochs=2, batch_size=8, lr=1e-3, aux_loss_coef=0.0),
            device="cpu",
        )
        met_off = trainer_off.update(_make_aux_buf(), last_value=0.0)
        self.assertEqual(met_off["aux_loss"], 0.0)
        for b, a in zip(aux_before_off, model_off.aux_opp_head.parameters(), strict=True):
            self.assertIsNone(a.grad)
            self.assertTrue(torch.equal(b, a.detach()))

    def test_aux_mask_excludes_forced_switch_transitions(self) -> None:
        from poke_harness.core.features import HISTORY_FEAT_DIM, HISTORY_SLOTS

        hist0_start = FEATURE_DIM - HISTORY_SLOTS * HISTORY_FEAT_DIM
        buf = RolloutBuffer()
        mask = np.array([True, True] + [False] * 7, dtype=bool)
        # 4-step trajectory:
        # t=0 (normal) -> t=1 (forced switch, obs[0]=1.0) -> t=2 (normal) -> t=3 (normal, done=True)
        # Transition 0->1 is masked (next is force_switch), 1->2 is masked (curr is force_switch),
        # only transition 2->3 is valid (total valid == 1).
        for t in range(4):
            obs = np.zeros(FEATURE_DIM, dtype=np.float32)
            obs[0] = 1.0 if t == 1 else 0.0
            if t > 0:
                obs[hist0_start + 0] = 1.0
                obs[hist0_start + 5] = 1.0
                obs[hist0_start + 8] = 0.4
            done = t == 3
            buf.add(obs, mask, 0, -0.5, 0.0, 0.0, done)

        buf.compute_returns_and_advantages(0.0, 0.99, 0.95)
        batch = next(buf.iter_minibatches(batch_size=4))
        assert batch.aux_mask is not None
        self.assertEqual(int(batch.aux_mask.sum().item()), 1)

        # If t=2 is also done=True with t=1 forced switch (0->1 and 1->2), zero valid aux targets remain.
        buf_all_masked = RolloutBuffer()
        for t in range(3):
            obs = np.zeros(FEATURE_DIM, dtype=np.float32)
            obs[0] = 1.0 if t == 1 else 0.0
            if t > 0:
                obs[hist0_start + 0] = 1.0
            buf_all_masked.add(obs, mask, 0, -0.5, 0.0, 0.0, t == 2)
        buf_all_masked.compute_returns_and_advantages(0.0, 0.99, 0.95)
        batch_zero = next(buf_all_masked.iter_minibatches(batch_size=3))
        assert batch_zero.aux_mask is not None
        self.assertEqual(int(batch_zero.aux_mask.sum().item()), 0)


def _load_train_ppo_module():
    script_path = Path(__file__).resolve().parent.parent / "scripts" / "train_ppo.py"
    spec = importlib.util.spec_from_file_location("train_ppo_script", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["train_ppo_script"] = module
    spec.loader.exec_module(module)
    return module


class TrainPPOScriptTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.train_ppo = _load_train_ppo_module()

    def test_build_unique_accounts_distinct_and_valid_length(self) -> None:
        tr1, op1 = self.train_ppo.build_unique_accounts()
        tr2, op2 = self.train_ppo.build_unique_accounts()

        names = [tr1.username, op1.username, tr2.username, op2.username]
        for name in names:
            self.assertLessEqual(len(name), 18)
            self.assertGreater(len(name), 0)
        self.assertEqual(len(set(names)), 4)

    def test_build_or_load_model_resumes_architecture_and_weights(self) -> None:
        torch.manual_seed(7)
        original = ActorCriticNet(hidden_sizes=(64, 32))
        x = torch.randn(4, FEATURE_DIM)
        original.eval()
        with torch.no_grad():
            orig_logits, orig_values = original(x)

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_path = Path(tmpdir) / "resume.pt"
            save_checkpoint(ckpt_path, original)

            with redirect_stdout(io.StringIO()):
                loaded = self.train_ppo.build_or_load_model(
                    hidden_sizes=(128, 128),
                    init_from=ckpt_path,
                    device="cpu",
                )

            self.assertTrue(loaded.training)
            self.assertEqual(loaded.hidden_sizes, (64, 32))
            loaded.eval()
            with torch.no_grad():
                loaded_logits, loaded_values = loaded(x)

            self.assertTrue(torch.allclose(orig_logits, loaded_logits))
            self.assertTrue(torch.allclose(orig_values, loaded_values))

    def test_parse_args_init_from_and_save_every(self) -> None:
        args = self.train_ppo.parse_args(
            ["--init-from", "models/base.pt", "--save-every", "25"]
        )
        self.assertEqual(args.init_from, "models/base.pt")
        self.assertEqual(args.save_every, 25)

        args_zero = self.train_ppo.parse_args(["--save-every", "0"])
        self.assertEqual(args_zero.save_every, 0)

        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            self.train_ppo.parse_args(["--save-every", "-1"])

    def test_rolling_window_50_and_periodic_save_every(self) -> None:
        from poke_env import AccountConfiguration, LocalhostServerConfiguration

        model = ActorCriticNet(hidden_sizes=(32,))
        trainer = PPOTrainer(model, device="cpu")
        buf = RolloutBuffer()

        with tempfile.TemporaryDirectory() as tmpdir:
            save_path = Path(tmpdir) / "periodic.pt"
            player = self.train_ppo.PPOTrainingPlayer(
                trainer=trainer,
                buffer=buf,
                rollout_steps=512,
                total_episodes=60,
                log_interval=60,
                save_path=save_path,
                save_every=25,
                battle_format="gen1randombattle",
                server_configuration=LocalhostServerConfiguration,
                account_configuration=AccountConfiguration("TestTr1", None),
                start_listening=False,
            )
            self.assertEqual(player._recent_wins.maxlen, 50)

            stdout = io.StringIO()
            with (
                patch("poke_env.player.Player._battle_finished_callback", return_value=None),
                redirect_stdout(stdout),
            ):
                for ep in range(1, 56):
                    # First 10 episodes are losses, next 45 are wins.
                    won = ep > 10
                    battle = SimpleNamespace(battle_tag=f"b-{ep}", won=won)
                    player._battle_finished_callback(battle)
                    if ep == 24:
                        self.assertFalse(save_path.exists())
                    elif ep == 25:
                        self.assertTrue(save_path.exists())

            self.assertEqual(player.episodes_finished, 55)
            self.assertEqual(player.total_wins, 45)
            # Last 50 episodes: eps 6..55 -> 5 losses (6..10), 45 wins (11..55) -> 45/50 = 90.0%.
            self.assertEqual(len(player._recent_wins), 50)
            self.assertEqual(sum(player._recent_wins), 45)
            output = stdout.getvalue()
            self.assertIn("Episode 25/60 | recent_wr=60.0% | total_wr=60.0%", output)
            self.assertIn("Episode 50/60 | recent_wr=80.0% | total_wr=80.0%", output)

    def test_concurrent_battles_buffer_contiguous_trajectories(self) -> None:
        from poke_env import AccountConfiguration, LocalhostServerConfiguration

        model = ActorCriticNet(hidden_sizes=(32,))
        trainer = PPOTrainer(model, config=PPOConfig(lr=3e-4), device="cpu")
        buf = RolloutBuffer()
        player = self.train_ppo.PPOTrainingPlayer(
            trainer=trainer,
            buffer=buf,
            rollout_steps=512,
            total_episodes=10,
            log_interval=10,
            save_every=0,
            initial_lr=3e-4,
            min_lr=3e-5,
            battle_format="gen1randombattle",
            server_configuration=LocalhostServerConfiguration,
            account_configuration=AccountConfiguration("TestConc", None),
            start_listening=False,
        )

        def fake_extract(battle: SimpleNamespace) -> BattleState:
            return _make_state(
                my_hp=1.0 - 0.1 * battle.turn,
                opp_hp=1.0 - 0.15 * battle.turn,
                turn=battle.turn,
            )

        def fake_encode(state: BattleState) -> np.ndarray:
            arr = np.zeros(FEATURE_DIM, dtype=np.float32)
            arr[0] = float(state.turn)
            return arr

        def fake_mask(battle: SimpleNamespace) -> list[bool]:
            mask = [False] * ACTION_SPACE_SIZE
            # Distinct legal action per battle so action indices also identify the battle.
            mask[0 if battle.battle_tag == "battle-1" else 1] = True
            return mask

        b1_t1 = SimpleNamespace(battle_tag="battle-1", turn=1, won=None)
        b2_t1 = SimpleNamespace(battle_tag="battle-2", turn=1, won=None)
        b1_t2 = SimpleNamespace(battle_tag="battle-1", turn=2, won=None)
        b2_t2 = SimpleNamespace(battle_tag="battle-2", turn=2, won=None)
        b1_t3 = SimpleNamespace(battle_tag="battle-1", turn=3, won=None)
        b1_end = SimpleNamespace(battle_tag="battle-1", turn=3, won=True)
        b2_t3 = SimpleNamespace(battle_tag="battle-2", turn=3, won=None)
        b2_t4 = SimpleNamespace(battle_tag="battle-2", turn=4, won=None)
        b2_end = SimpleNamespace(battle_tag="battle-2", turn=4, won=False)

        # Encode battle marker into obs[1] via turn-tagged state:
        # We can distinguish battles by wrapping encode_battle_state with the battle tag
        # or using distinct turn offsets (battle-1: turns 1,2,3; battle-2: turns 101,102,103,104).
        b2_t1.turn = 101
        b2_t2.turn = 102
        b2_t3.turn = 103
        b2_t4.turn = 104
        b2_end.turn = 104

        with (
            patch.object(self.train_ppo, "extract_battle_state", side_effect=fake_extract),
            patch.object(self.train_ppo, "_extract_final_battle_state", side_effect=fake_extract),
            patch.object(
                self.train_ppo,
                "encode_battle_state_for_dim",
                side_effect=lambda s, _dim: fake_encode(s),
            ),
            patch.object(self.train_ppo, "get_action_mask", side_effect=fake_mask),
            patch.object(
                self.train_ppo,
                "action_index_to_order",
                side_effect=lambda battle, idx: f"{battle.battle_tag}:{idx}",
            ),
            patch("poke_env.player.Player._battle_finished_callback", return_value=None),
            redirect_stdout(io.StringIO()),
        ):
            # Interleave battle-1 and battle-2 turns
            player.choose_move(b1_t1)
            player.choose_move(b2_t1)
            player.choose_move(b1_t2)
            player.choose_move(b2_t2)
            player.choose_move(b1_t3)

            # Buffer must remain empty until a battle finishes
            self.assertEqual(len(buf), 0)

            # Finish battle-1 (won=True)
            player._battle_finished_callback(b1_end)
            self.assertEqual(len(buf), 3)
            self.assertEqual([obs[0] for obs in buf._obs], [1.0, 2.0, 3.0])
            self.assertEqual(buf._actions, [0, 0, 0])
            self.assertEqual(buf._dones, [False, False, True])

            # Play another turn of battle-2, buffer still only has battle-1
            player.choose_move(b2_t3)
            player.choose_move(b2_t4)
            self.assertEqual(len(buf), 3)

            # Finish battle-2 (won=False)
            player._battle_finished_callback(b2_end)
            self.assertEqual(len(buf), 7)
            self.assertEqual(
                [obs[0] for obs in buf._obs],
                [1.0, 2.0, 3.0, 101.0, 102.0, 103.0, 104.0],
            )
            self.assertEqual(buf._actions, [0, 0, 0, 1, 1, 1, 1])
            self.assertEqual(
                buf._dones,
                [False, False, True, False, False, False, True],
            )

    def test_compute_linear_lr_and_run_update_annealing(self) -> None:
        from poke_env import AccountConfiguration, LocalhostServerConfiguration

        fn = self.train_ppo.compute_linear_lr
        self.assertAlmostEqual(fn(3e-4, 3e-5, 0, 100), 3e-4)
        self.assertAlmostEqual(fn(3e-4, 3e-5, 50, 100), (3e-4 + 3e-5) / 2.0)
        self.assertAlmostEqual(fn(3e-4, 3e-5, 100, 100), 3e-5)
        self.assertAlmostEqual(fn(3e-4, 3e-5, 150, 100), 3e-5)
        self.assertAlmostEqual(fn(3e-4, 3e-5, -10, 100), 3e-4)

        model = ActorCriticNet(hidden_sizes=(32,))
        trainer = PPOTrainer(model, config=PPOConfig(lr=3e-4), device="cpu")
        buf = RolloutBuffer()
        player = self.train_ppo.PPOTrainingPlayer(
            trainer=trainer,
            buffer=buf,
            rollout_steps=512,
            total_episodes=100,
            initial_lr=3e-4,
            min_lr=1e-4,
            battle_format="gen1randombattle",
            server_configuration=LocalhostServerConfiguration,
            account_configuration=AccountConfiguration("TestLR", None),
            start_listening=False,
        )
        player.episodes_finished = 50
        player._run_update(last_value=0.0)
        self.assertAlmostEqual(trainer.optimizer.param_groups[0]["lr"], 2e-4)
        self.assertAlmostEqual(player.current_lr, 2e-4)

    def test_parse_args_concurrent_and_lr_flags(self) -> None:
        defaults = self.train_ppo.parse_args([])
        self.assertEqual(defaults.max_concurrent, 8)
        self.assertAlmostEqual(defaults.lr, 3e-4)
        self.assertAlmostEqual(defaults.min_lr, 3e-5)

        custom = self.train_ppo.parse_args(
            ["--max-concurrent", "4", "--lr", "2e-4", "--min-lr", "1e-5"]
        )
        self.assertEqual(custom.max_concurrent, 4)
        self.assertAlmostEqual(custom.lr, 2e-4)
        self.assertAlmostEqual(custom.min_lr, 1e-5)

        for bad_argv in (
            ["--max-concurrent", "0"],
            ["--lr", "0"],
            ["--lr", "-1e-4"],
            ["--min-lr", "-1e-5"],
            ["--lr", "1e-4", "--min-lr", "2e-4"],
        ):
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                self.train_ppo.parse_args(bad_argv)

    def test_parse_args_ppo_hyperparam_flags(self) -> None:
        defaults = self.train_ppo.parse_args([])
        self.assertEqual(defaults.batch_size, 64)
        self.assertAlmostEqual(defaults.entropy_coef, 0.01)
        self.assertEqual(defaults.epochs, 4)

        custom = self.train_ppo.parse_args(
            ["--batch-size", "256", "--entropy-coef", "0.015", "--epochs", "6"]
        )
        self.assertEqual(custom.batch_size, 256)
        self.assertAlmostEqual(custom.entropy_coef, 0.015)
        self.assertEqual(custom.epochs, 6)

        for bad_argv in (
            ["--batch-size", "0"],
            ["--epochs", "0"],
            ["--entropy-coef", "-0.1"],
        ):
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                self.train_ppo.parse_args(bad_argv)

    def test_slot_arch_ppo_update_parse_args_and_resume(self) -> None:
        torch.manual_seed(17)
        np.random.seed(17)

        args = self.train_ppo.parse_args(["--arch", "slot", "--hidden-sizes", "128"])
        self.assertEqual(args.arch, "slot")
        self.assertEqual(self.train_ppo._parse_hidden_sizes(args.hidden_sizes), (128,))

        model = self.train_ppo.build_or_load_model((128,), arch="slot")
        self.assertIsInstance(model, SlotActorCriticNet)
        self.assertEqual(model.hidden_dim, 128)

        trainer = PPOTrainer(
            model,
            config=PPOConfig(epochs=2, batch_size=8, lr=1e-3),
            device="cpu",
        )
        initial_params = [p.detach().clone() for p in model.parameters()]

        buf = RolloutBuffer()
        for step in range(16):
            obs = np.random.rand(FEATURE_DIM).astype(np.float32)
            mask = np.zeros(ACTION_SPACE_SIZE, dtype=bool)
            mask[:4] = True
            with torch.no_grad():
                obs_t = torch.as_tensor(obs).unsqueeze(0)
                mask_t = torch.as_tensor(mask).unsqueeze(0)
                act_t, logp_t, val_t = model.act(obs_t, mask_t, deterministic=False)
            done = step in (7, 15)
            buf.add(
                obs,
                mask,
                int(act_t.item()),
                float(logp_t.item()),
                1.0 if done else 0.05,
                float(val_t.item()),
                done,
            )

        metrics = trainer.update(buf, last_value=0.0)
        for key, value in metrics.items():
            self.assertTrue(math.isfinite(value), msg=f"{key} is not finite: {value}")

    def test_pbrs_shaping_scale_zero_preserves_terminal_rewards(self) -> None:
        s1 = _make_state(my_hp=1.0, opp_hp=1.0)
        s2 = _make_state(my_hp=1.0, opp_hp=0.2)
        non_term = compute_turn_reward(s1, s2, battle_finished=False, won=None, shaping_scale=0.0)
        self.assertEqual(non_term, 0.0)
        win_rew = compute_turn_reward(s1, s2, battle_finished=True, won=True, shaping_scale=0.0)
        self.assertEqual(win_rew, 1.0)
        loss_rew = compute_turn_reward(s1, s2, battle_finished=True, won=False, shaping_scale=0.0)
        self.assertEqual(loss_rew, -1.0)
        self.assertEqual(resolve_device("cpu"), "cpu")
        self.assertIn(resolve_device("auto"), ("cpu", "cuda"))

    def test_ppo_update_with_privileged_critic_and_priv_obs(self) -> None:
        torch.manual_seed(21)
        model = EntityTransformerNet(
            d_model=32, n_heads=4, n_layers=1, use_privileged_critic=True
        )
        trainer = PPOTrainer(
            model=model,
            config=PPOConfig(lr=1e-3, epochs=1, batch_size=8, entropy_coef=0.01),
            device="cpu",
        )
        buf = RolloutBuffer()
        obs_batch = torch.rand(16, FEATURE_DIM)
        moves_end = CONTEXT_DIM + MOVE_SLOTS * MOVE_FEAT_DIM
        bench_end = moves_end + BENCH_SLOTS * BENCH_FEAT_DIM
        obs_batch[:, CONTEXT_DIM:moves_end].reshape(16, MOVE_SLOTS, MOVE_FEAT_DIM)[:, :, 0] = 1.0
        obs_batch[:, moves_end:bench_end].reshape(16, BENCH_SLOTS, BENCH_FEAT_DIM)[:, :, 0] = 1.0
        priv_batch = torch.rand(16, PRIV_SLOTS, PRIV_FEAT_DIM)
        priv_batch[:, :, 0] = 1.0
        priv_flat = priv_batch.reshape(16, PRIV_DIM)
        mask_t = torch.tensor(
            [True, True, False, False, True, False, False, False, False],
            dtype=torch.bool,
        )
        for idx in range(16):
            obs = obs_batch[idx]
            priv = priv_flat[idx]
            with torch.no_grad():
                act_t, lp_t, val_t = model.act(
                    obs.unsqueeze(0),
                    mask_t.unsqueeze(0),
                    privileged_x=priv.unsqueeze(0),
                )
            buf.add(
                obs.numpy(),
                mask_t.numpy(),
                int(act_t.item()),
                float(lp_t.item()),
                1.0 if idx == 15 else 0.0,
                float(val_t.item()),
                idx == 15,
                priv_obs=priv.numpy(),
            )

        # Capture priv_encoder params before update
        assert model.priv_encoder is not None
        before = [p.detach().clone() for p in model.priv_encoder.parameters()]
        metrics = trainer.update(buf, last_value=0.0)
        for key, value in metrics.items():
            self.assertTrue(math.isfinite(value), msg=f"{key} is not finite: {value}")
        after = list(model.priv_encoder.parameters())
        self.assertTrue(any(not torch.equal(b, a) for b, a in zip(before, after)))
        self.assertTrue(
            any(
                not torch.equal(before, after.detach())
                for before, after in zip(initial_params, model.parameters(), strict=True)
            )
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_path = Path(tmpdir) / "slot_resume.pt"
            save_checkpoint(ckpt_path, model)
            with redirect_stdout(io.StringIO()) as buf_out:
                resumed = self.train_ppo.build_or_load_model(
                    (128,), init_from=ckpt_path, device="cpu", arch="mlp"
                )
            self.assertIsInstance(resumed, SlotActorCriticNet)
            self.assertTrue(resumed.training)
            self.assertIn("arch=slot, hidden_dim=128", buf_out.getvalue())

    def test_transformer_ppo_update_and_cli_flags(self) -> None:
        from poke_harness.agents.nn_model import EntityTransformerNet
        from poke_harness.core.features import (
            BENCH_FEAT_DIM,
            BENCH_SLOTS,
            CONTEXT_DIM,
            MOVE_FEAT_DIM,
            MOVE_SLOTS,
        )

        args = self.train_ppo.parse_args(
            ["--arch", "transformer", "--hidden-sizes", "64", "--n-heads", "4", "--n-layers", "2"]
        )
        self.assertEqual(args.arch, "transformer")
        self.assertEqual(args.n_heads, 4)
        self.assertEqual(args.n_layers, 2)

        model = self.train_ppo.build_or_load_model(
            (64,),
            device="cpu",
            arch=args.arch,
            n_heads=args.n_heads,
            n_layers=args.n_layers,
        )
        self.assertIsInstance(model, EntityTransformerNet)
        self.assertEqual(model.d_model, 64)
        self.assertEqual(model.n_heads, 4)
        self.assertEqual(model.n_layers, 2)

        trainer = PPOTrainer(
            model=model,
            config=PPOConfig(lr=1e-3, epochs=2, batch_size=8, entropy_coef=0.01),
            device="cpu",
        )
        buf = RolloutBuffer()
        torch.manual_seed(11)
        obs_batch = torch.rand(16, FEATURE_DIM)
        moves_end = CONTEXT_DIM + MOVE_SLOTS * MOVE_FEAT_DIM
        bench_end = moves_end + BENCH_SLOTS * BENCH_FEAT_DIM
        obs_batch[:, CONTEXT_DIM:moves_end].reshape(16, MOVE_SLOTS, MOVE_FEAT_DIM)[:, :, 0] = 1.0
        obs_batch[:, moves_end:bench_end].reshape(16, BENCH_SLOTS, BENCH_FEAT_DIM)[:, :, 0] = 1.0
        mask_t = torch.tensor(
            [True, True, False, False, True, False, False, False, False],
            dtype=torch.bool,
        )
        for idx in range(16):
            obs = obs_batch[idx]
            with torch.no_grad():
                act_t, lp_t, val_t = model.act(obs.unsqueeze(0), mask_t.unsqueeze(0))
            buf.add(
                obs.numpy(),
                mask_t.numpy(),
                int(act_t.item()),
                float(lp_t.item()),
                0.2 if idx == 15 else 0.0,
                float(val_t.item()),
                idx == 15,
            )

        metrics = trainer.update(buf, last_value=0.0)
        for key, value in metrics.items():
            self.assertTrue(math.isfinite(value), msg=f"{key} is not finite: {value}")

    def test_pbrs_shaping_scale_zero_preserves_terminal_rewards(self) -> None:
        s1 = _make_state(my_hp=1.0, opp_hp=1.0)
        s2 = _make_state(my_hp=1.0, opp_hp=0.2)
        non_term = compute_turn_reward(s1, s2, battle_finished=False, won=None, shaping_scale=0.0)
        self.assertEqual(non_term, 0.0)
        win_rew = compute_turn_reward(s1, s2, battle_finished=True, won=True, shaping_scale=0.0)
        self.assertEqual(win_rew, 1.0)
        loss_rew = compute_turn_reward(s1, s2, battle_finished=True, won=False, shaping_scale=0.0)
        self.assertEqual(loss_rew, -1.0)
        self.assertEqual(resolve_device("cpu"), "cpu")
        self.assertIn(resolve_device("auto"), ("cpu", "cuda"))

    def test_ppo_update_with_privileged_critic_and_priv_obs(self) -> None:
        torch.manual_seed(21)
        model = EntityTransformerNet(
            d_model=32, n_heads=4, n_layers=1, use_privileged_critic=True
        )
        trainer = PPOTrainer(
            model=model,
            config=PPOConfig(lr=1e-3, epochs=1, batch_size=8, entropy_coef=0.01),
            device="cpu",
        )
        buf = RolloutBuffer()
        obs_batch = torch.rand(16, FEATURE_DIM)
        moves_end = CONTEXT_DIM + MOVE_SLOTS * MOVE_FEAT_DIM
        bench_end = moves_end + BENCH_SLOTS * BENCH_FEAT_DIM
        obs_batch[:, CONTEXT_DIM:moves_end].reshape(16, MOVE_SLOTS, MOVE_FEAT_DIM)[:, :, 0] = 1.0
        obs_batch[:, moves_end:bench_end].reshape(16, BENCH_SLOTS, BENCH_FEAT_DIM)[:, :, 0] = 1.0
        priv_batch = torch.rand(16, PRIV_SLOTS, PRIV_FEAT_DIM)
        priv_batch[:, :, 0] = 1.0
        priv_flat = priv_batch.reshape(16, PRIV_DIM)
        mask_t = torch.tensor(
            [True, True, False, False, True, False, False, False, False],
            dtype=torch.bool,
        )
        for idx in range(16):
            obs = obs_batch[idx]
            priv = priv_flat[idx]
            with torch.no_grad():
                act_t, lp_t, val_t = model.act(
                    obs.unsqueeze(0),
                    mask_t.unsqueeze(0),
                    privileged_x=priv.unsqueeze(0),
                )
            buf.add(
                obs.numpy(),
                mask_t.numpy(),
                int(act_t.item()),
                float(lp_t.item()),
                1.0 if idx == 15 else 0.0,
                float(val_t.item()),
                idx == 15,
                priv_obs=priv.numpy(),
            )

        # Capture priv_encoder params before update
        assert model.priv_encoder is not None
        before = [p.detach().clone() for p in model.priv_encoder.parameters()]
        metrics = trainer.update(buf, last_value=0.0)
        for key, value in metrics.items():
            self.assertTrue(math.isfinite(value), msg=f"{key} is not finite: {value}")
        after = list(model.priv_encoder.parameters())
        self.assertTrue(any(not torch.equal(b, a) for b, a in zip(before, after)))

    def test_seed_pool_backup_dir_and_colab_artifacts_valid(self) -> None:
        import importlib.util
        import json
        import subprocess
        import sys
        import tempfile

        from poke_harness.agents.nn_model import atomic_backup_checkpoint

        script_path = Path(__file__).resolve().parent.parent / "scripts" / "train_ppo.py"
        spec = importlib.util.spec_from_file_location("train_ppo_cli_test", script_path)
        assert spec is not None and spec.loader is not None
        train_ppo = importlib.util.module_from_spec(spec)
        sys.modules["train_ppo_cli_test"] = train_ppo
        spec.loader.exec_module(train_ppo)

        args = train_ppo.parse_args(
            [
                "--seed-pool",
                "models/nn_trans_tiny.pt",
                "models/nn_medium_sp2.pt",
                "--backup-dir",
                "/tmp/backups",
            ]
        )
        self.assertEqual(
            args.seed_pool,
            ["models/nn_trans_tiny.pt", "models/nn_medium_sp2.pt"],
        )
        self.assertEqual(args.backup_dir, "/tmp/backups")
        self.assertIsNone(atomic_backup_checkpoint("models/nn_trans_tiny.pt", None))

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_root = Path(tmpdir)
            src = tmp_root / "ckpt.pt"
            src.write_bytes(b"checkpoint-bytes-123")
            backup_dir = tmp_root / "nested" / "backups"
            dst = atomic_backup_checkpoint(src, backup_dir)
            assert dst is not None
            self.assertEqual(dst, backup_dir / "ckpt.pt")
            self.assertEqual(dst.read_bytes(), b"checkpoint-bytes-123")
            leftover_tmp = [p for p in backup_dir.iterdir() if p.name.endswith(".tmp")]
            self.assertEqual(leftover_tmp, [])

        repo_root = Path(__file__).resolve().parent.parent
        nb_path = repo_root / "notebooks" / "train_colab_gpu.ipynb"
        nb_data = json.loads(nb_path.read_text(encoding="utf-8"))
        self.assertEqual(nb_data["nbformat"], 4)
        self.assertEqual(nb_data["nbformat_minor"], 5)
        self.assertGreaterEqual(len(nb_data["cells"]), 3)

        proc = subprocess.run(
            [
                "bash",
                "-n",
                str(repo_root / "scripts" / "colab_setup.sh"),
                str(repo_root / "scripts" / "run_colab_pipeline.sh"),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)

    def test_parse_args_showdown_ports_and_validation(self) -> None:
        defaults = self.train_ppo.parse_args([])
        self.assertEqual(defaults.showdown_ports, "8001")
        self.assertEqual(self.train_ppo._resolve_ports(defaults), [8001])

        multi = self.train_ppo.parse_args(["--showdown-ports", "8001,8002,8003,8004"])
        self.assertEqual(multi.showdown_ports, "8001,8002,8003,8004")
        self.assertEqual(self.train_ppo._resolve_ports(multi), [8001, 8002, 8003, 8004])

        single_override = self.train_ppo.parse_args(["--port", "8005"])
        self.assertEqual(self.train_ppo._resolve_ports(single_override), [8005])

        for bad in (
            ["--showdown-ports", ""],
            ["--showdown-ports", "8001,8001"],
            ["--showdown-ports", "abc"],
        ):
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                self.train_ppo.parse_args(bad)

    def test_stability_cli_flags_ref_model_and_single_port_annealing(self) -> None:
        from poke_env import AccountConfiguration, LocalhostServerConfiguration

        args = self.train_ppo.parse_args(
            [
                "--gamma",
                "0.995",
                "--gae-lambda",
                "0.92",
                "--value-loss-type",
                "huber",
                "--value-clip-eps",
                "0.2",
                "--entropy-coef",
                "0.03",
                "--entropy-end",
                "0.005",
                "--kl-ref-coef",
                "0.05",
                "--kl-ref-end",
                "0.01",
                "--target-kl",
                "0.03",
            ]
        )
        self.assertAlmostEqual(args.gamma, 0.995)
        self.assertAlmostEqual(args.gae_lambda, 0.92)
        self.assertEqual(args.value_loss_type, "huber")
        self.assertAlmostEqual(args.value_clip_eps, 0.2)
        self.assertAlmostEqual(args.entropy_coef, 0.03)
        self.assertAlmostEqual(args.entropy_end, 0.005)
        self.assertAlmostEqual(args.kl_ref_coef, 0.05)
        self.assertAlmostEqual(args.kl_ref_end, 0.01)
        self.assertAlmostEqual(args.target_kl, 0.03)
        self.assertIsNone(args.kl_ref_model)

        for bad in (
            ["--gamma", "1.1"],
            ["--gae-lambda", "-0.1"],
            ["--value-loss-type", "l1"],
            ["--value-clip-eps", "-0.1"],
            ["--entropy-end", "-0.1"],
            ["--kl-ref-coef", "-0.1"],
            ["--kl-ref-end", "-0.1"],
            ["--target-kl", "-0.1"],
        ):
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                self.train_ppo.parse_args(bad)

        # When --kl-ref-coef > 0 and --kl-ref-model omitted, clones initial model weights as frozen ref_model
        with redirect_stdout(io.StringIO()):
            _, model, trainer = self.train_ppo._build_trainer_for_args(args)
        self.assertIsNotNone(trainer.ref_model)
        self.assertIsNot(trainer.ref_model, model)
        assert trainer.ref_model is not None
        for p in trainer.ref_model.parameters():
            self.assertFalse(p.requires_grad)

        # When --kl-ref-model is specified, loads that checkpoint
        with tempfile.TemporaryDirectory() as tmpdir:
            ref_ckpt = Path(tmpdir) / "ref.pt"
            ref_net = ActorCriticNet(hidden_sizes=(32, 32))
            save_checkpoint(ref_ckpt, ref_net)
            args_ckpt = self.train_ppo.parse_args(
                [
                    "--hidden-sizes",
                    "32,32",
                    "--kl-ref-coef",
                    "0.04",
                    "--kl-ref-model",
                    str(ref_ckpt),
                    "--device",
                    "cpu",
                ]
            )
            with redirect_stdout(io.StringIO()):
                _, _, trainer_ckpt = self.train_ppo._build_trainer_for_args(args_ckpt)
            self.assertIsNotNone(trainer_ckpt.ref_model)
            assert trainer_ckpt.ref_model is not None
            for p_ref, p_loaded in zip(ref_net.parameters(), trainer_ckpt.ref_model.parameters(), strict=True):
                self.assertTrue(torch.equal(p_ref, p_loaded))

        # Single-port PPOTrainingPlayer annealing & logging for kl_ref and ent_c
        buf = RolloutBuffer()
        player = self.train_ppo.PPOTrainingPlayer(
            trainer=trainer,
            buffer=buf,
            rollout_steps=512,
            total_episodes=100,
            log_interval=1,
            save_every=0,
            entropy_start=0.03,
            entropy_end=0.01,
            kl_ref_start=0.05,
            kl_ref_end=0.01,
            battle_format="gen1randombattle",
            server_configuration=LocalhostServerConfiguration,
            account_configuration=AccountConfiguration("TestSched", None),
            start_listening=False,
        )
        player.episodes_finished = 50
        player._run_update(last_value=0.0)
        self.assertAlmostEqual(trainer.config.entropy_coef, 0.02, places=6)
        self.assertAlmostEqual(trainer.config.kl_ref_coef, 0.03, places=6)

        out = io.StringIO()
        with (
            patch("poke_env.player.Player._battle_finished_callback", return_value=None),
            redirect_stdout(out),
        ):
            player._battle_finished_callback(SimpleNamespace(battle_tag="b-sched", won=True))
        logs = out.getvalue()
        self.assertIn("kl_ref=", logs)
        self.assertIn("ent_c=", logs)

    def test_bundle2_cli_flags_build_model_and_config(self) -> None:
        args = self.train_ppo.parse_args(
            [
                "--arch",
                "transformer",
                "--hidden-sizes",
                "64",
                "--n-heads",
                "4",
                "--n-layers",
                "2",
                "--attn-pool",
                "--swiglu",
                "--aux-heads",
                "--aux-loss-coef",
                "0.2",
                "--device",
                "cpu",
            ]
        )
        self.assertTrue(args.attn_pool)
        self.assertTrue(args.swiglu)
        self.assertTrue(args.aux_heads)
        self.assertAlmostEqual(args.aux_loss_coef, 0.2)

        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            self.train_ppo.parse_args(["--aux-loss-coef", "-0.1"])

        with redirect_stdout(io.StringIO()):
            _, model, trainer = self.train_ppo._build_trainer_for_args(args)
        self.assertIsInstance(model, EntityTransformerNet)
        assert isinstance(model, EntityTransformerNet)
        self.assertTrue(model.use_attn_pool)
        self.assertTrue(model.use_swiglu)
        self.assertTrue(model.use_aux_heads)
        self.assertAlmostEqual(trainer.config.aux_loss_coef, 0.2)

    def test_team_board_potential_hp_status_clipping_and_terminal(self) -> None:
        base_state = BattleState(
            turn=5,
            my_active=ActivePokemonState(
                species="starmie",
                hp_fraction=0.8,
                types=["water", "psychic"],
                status=None,
                boosts={},
                base_speed=115,
            ),
            my_moves=[],
            my_bench=[
                BenchPokemonState(
                    species="chansey",
                    hp_fraction=0.5,
                    types=["normal"],
                    status=None,
                    fainted=False,
                    offensive_multiplier=1.0,
                    defensive_multiplier=1.0,
                    can_switch=True,
                )
            ],
            opponent_active=ActivePokemonState(
                species="tauros",
                hp_fraction=0.8,
                types=["normal"],
                status=None,
                boosts={},
                base_speed=110,
            ),
            opponent_remaining_pokemon=2,
            force_switch=False,
            opp_unrevealed_count=0,
            opponent_bench=[
                OpponentBenchPokemonState(
                    species="snorlax",
                    hp_fraction=0.5,
                    is_fainted=False,
                )
            ],
        )
        phi_base = compute_team_board_potential(base_state)
        self.assertAlmostEqual(phi_base, 0.0, places=6)

        # Higher own bench HP increases team potential (basic potential ignores bench HP)
        higher_bench_hp = base_state.model_copy(
            update={
                "my_bench": [
                    base_state.my_bench[0].model_copy(update={"hp_fraction": 1.0})
                ]
            }
        )
        self.assertGreater(compute_team_board_potential(higher_bench_hp), phi_base)
        self.assertAlmostEqual(
            compute_board_potential(higher_bench_hp),
            compute_board_potential(base_state),
            places=6,
        )

        # Status on opponent bench increases potential; status on own bench decreases it
        opp_slept = base_state.model_copy(
            update={
                "opponent_bench": [
                    base_state.opponent_bench[0].model_copy(update={"is_incapacitated": True})
                ]
            }
        )
        my_para = base_state.model_copy(
            update={
                "my_bench": [
                    base_state.my_bench[0].model_copy(update={"status": "par"})
                ]
            }
        )
        self.assertGreater(compute_team_board_potential(opp_slept), phi_base)
        self.assertLess(compute_team_board_potential(my_para), phi_base)

        # Unrevealed opponent mons count as full 1.0 HP
        with_unrevealed = base_state.model_copy(
            update={"opponent_remaining_pokemon": 3, "opp_unrevealed_count": 1}
        )
        self.assertLess(compute_team_board_potential(with_unrevealed), phi_base)

        # Bounded strictly in [-0.35, 0.35]
        extreme_high = base_state.model_copy(
            update={
                "my_bench": [
                    base_state.my_bench[0].model_copy(update={"hp_fraction": 1.0})
                    for _ in range(5)
                ],
                "opponent_remaining_pokemon": 1,
                "opponent_bench": [],
            }
        )
        extreme_low = base_state.model_copy(
            update={
                "my_bench": [],
                "opponent_remaining_pokemon": 6,
                "opp_unrevealed_count": 5,
            }
        )
        self.assertAlmostEqual(compute_team_board_potential(extreme_high), 0.35, places=6)
        self.assertAlmostEqual(compute_team_board_potential(extreme_low), -0.35, places=6)

        # Absorbing terminal potential Phi(s_T) = 0.0 holds for team mode
        r_term = compute_turn_reward(
            higher_bench_hp,
            base_state,
            battle_finished=True,
            won=True,
            shaping_weight=1.0,
            shaping_scale=0.5,
            pbrs_mode="team",
        )
        expected_phi = compute_team_board_potential(higher_bench_hp)
        self.assertAlmostEqual(r_term, 1.0 + 0.5 * (0.0 - expected_phi), places=6)

        with self.assertRaises(ValueError):
            compute_turn_reward(base_state, base_state, False, None, pbrs_mode="bad")
        with self.assertRaises(ValueError):
            PPOConfig(pbrs_mode="bad")

    def test_value_norm_variance_scaled_value_loss(self) -> None:
        import copy

        torch.manual_seed(77)
        base_model = ActorCriticNet(hidden_sizes=(32,))
        obs = np.random.rand(8, FEATURE_DIM).astype(np.float32)
        mask = np.array([True, True] + [False] * 7, dtype=bool)

        def _make_buf(reward_scale: float) -> RolloutBuffer:
            b = RolloutBuffer()
            for i in range(8):
                r = reward_scale * (1.0 if i % 2 == 0 else -1.0)
                b.add(obs[i], mask, 0, -0.7, r, 0.0, i == 7)
            return b

        t_raw = PPOTrainer(
            copy.deepcopy(base_model),
            PPOConfig(epochs=1, batch_size=8, lr=0.0, value_norm=False),
        )
        t_norm = PPOTrainer(
            copy.deepcopy(base_model),
            PPOConfig(epochs=1, batch_size=8, lr=0.0, value_norm=True),
        )
        met_raw = t_raw.update(_make_buf(10.0), last_value=0.0)
        met_norm = t_norm.update(_make_buf(10.0), last_value=0.0)
        self.assertEqual(t_norm._ret_count, 8)
        self.assertGreater(t_norm._ret_var, 1.0)
        self.assertLess(met_norm["value_loss"], met_raw["value_loss"])

        # Constant returns -> std clamped >= 0.1, finite value_loss
        b_const = RolloutBuffer()
        for i in range(4):
            b_const.add(obs[i], mask, 0, -0.7, 0.0, 0.0, i == 3)
        t_const = PPOTrainer(
            copy.deepcopy(base_model),
            PPOConfig(epochs=1, batch_size=4, lr=0.0, value_norm=True),
        )
        met_const = t_const.update(b_const, last_value=0.0)
        self.assertTrue(math.isfinite(met_const["value_loss"]))

    def test_bundle3_cli_flags_and_nn_opponent(self) -> None:
        from poke_env import AccountConfiguration, LocalhostServerConfiguration
        from poke_harness.training.selfplay import SelfPlayPoolPlayer

        with tempfile.TemporaryDirectory() as tmpdir:
            opp_ckpt = Path(tmpdir) / "opp.pt"
            save_checkpoint(opp_ckpt, ActorCriticNet(hidden_sizes=(32,)))

            args = self.train_ppo.parse_args(
                [
                    "--opponent",
                    f"nn:{opp_ckpt}",
                    "--pbrs-mode",
                    "team",
                    "--value-norm",
                    "--hidden-sizes",
                    "32",
                    "--device",
                    "cpu",
                ]
            )
            self.assertEqual(args.opponent, f"nn:{opp_ckpt}")
            self.assertEqual(args.pbrs_mode, "team")
            self.assertTrue(args.value_norm)

            with redirect_stdout(io.StringIO()):
                _, _, trainer = self.train_ppo._build_trainer_for_args(args)
            self.assertEqual(trainer.config.pbrs_mode, "team")
            self.assertTrue(trainer.config.value_norm)

            opp_player = self.train_ppo.build_opponent(
                f"nn:{opp_ckpt}",
                battle_format="gen1randombattle",
                server_configuration=LocalhostServerConfiguration,
                account_configuration=AccountConfiguration("TestNNOpp", None),
                start_listening=False,
            )
            self.assertIsInstance(opp_player, SelfPlayPoolPlayer)
            self.assertTrue(opp_player.deterministic)

        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            self.train_ppo.parse_args(["--opponent", "nn:/nonexistent/opp.pt"])


if __name__ == "__main__":
    unittest.main()
