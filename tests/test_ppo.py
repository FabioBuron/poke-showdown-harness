from __future__ import annotations

import math
import unittest

import numpy as np
import torch

from poke_harness.agents.nn_model import ActorCriticNet
from poke_harness.core.actions import ACTION_SPACE_SIZE
from poke_harness.core.features import FEATURE_DIM
from poke_harness.core.state import (
    ActivePokemonState,
    BattleState,
    BenchPokemonState,
)
from poke_harness.training.ppo import (
    PPOConfig,
    PPOTrainer,
    RolloutBatch,
    RolloutBuffer,
    compute_board_potential,
    compute_turn_reward,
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

        self.assertAlmostEqual(pot_slp, pot_frz, places=12)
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
        self.assertGreaterEqual(pot_pos, -0.5)
        self.assertLessEqual(pot_pos, 0.5)
        self.assertEqual(pot_pos, 0.5)
        self.assertGreaterEqual(pot_neg, -0.5)
        self.assertLessEqual(pot_neg, 0.5)
        self.assertEqual(pot_neg, -0.5)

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
            {"policy_loss", "value_loss", "entropy", "total_loss"},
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
            },
        )


if __name__ == "__main__":
    unittest.main()
