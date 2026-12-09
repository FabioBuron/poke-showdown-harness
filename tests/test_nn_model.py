from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch
from torch import nn

from poke_harness.agents.nn_agent import NNHarnessPlayer
from poke_harness.agents.nn_model import (
    ActorCriticNet,
    EntityTransformerNet,
    SlotActorCriticNet,
    load_checkpoint,
    save_checkpoint,
)
from poke_harness.core.actions import ACTION_SPACE_SIZE
from poke_harness.core.features import (
    BENCH_FEAT_DIM,
    BENCH_SLOTS,
    CONTEXT_DIM,
    FEATURE_DIM,
    FEATURE_DIM_V2,
    FEATURE_DIM_V3,
    HISTORY_FEAT_DIM,
    HISTORY_SLOTS,
    MOVE_FEAT_DIM,
    MOVE_SLOTS,
    OPP_BENCH_FEAT_DIM,
    OPP_BENCH_SLOTS,
    PRIV_DIM,
    PRIV_FEAT_DIM,
    PRIV_SLOTS,
)
from poke_harness.core.state import (
    ActivePokemonState,
    BattleState,
    BenchPokemonState,
    MoveInfo,
    OpponentBenchPokemonState,
)


class ActorCriticNetTests(unittest.TestCase):
    def test_empty_hidden_sizes_raises(self) -> None:
        with self.assertRaises(ValueError):
            ActorCriticNet(hidden_sizes=())

    def test_shapes_across_batches_and_architectures(self) -> None:
        torch.manual_seed(42)
        for hidden_sizes in ((64, 64), (256, 128, 64)):
            model = ActorCriticNet(hidden_sizes=hidden_sizes)
            for batch_size in (1, 16):
                x = torch.randn(batch_size, FEATURE_DIM)
                mask = torch.ones(batch_size, ACTION_SPACE_SIZE, dtype=torch.bool)

                logits, values = model(x)
                self.assertEqual(logits.shape, (batch_size, ACTION_SPACE_SIZE))
                self.assertEqual(values.shape, (batch_size,))

                for deterministic in (False, True):
                    actions, log_probs, act_values = model.act(
                        x, mask, deterministic=deterministic
                    )
                    self.assertEqual(actions.shape, (batch_size,))
                    self.assertEqual(log_probs.shape, (batch_size,))
                    self.assertEqual(act_values.shape, (batch_size,))

                eval_log_probs, entropy, eval_values = model.evaluate_actions(
                    x, mask, actions
                )
                self.assertEqual(eval_log_probs.shape, (batch_size,))
                self.assertEqual(entropy.shape, (batch_size,))
                self.assertEqual(eval_values.shape, (batch_size,))

    def test_action_masking_single_and_two_legal_slots(self) -> None:
        torch.manual_seed(123)
        model = ActorCriticNet(hidden_sizes=(64, 64))
        x = torch.randn(4, FEATURE_DIM)

        for legal_slots in ([3], [1, 7]):
            mask = torch.zeros(4, ACTION_SPACE_SIZE, dtype=torch.bool)
            mask[:, legal_slots] = True

            dist = model.get_distribution(x, mask)
            illegal_slots = [i for i in range(ACTION_SPACE_SIZE) if i not in legal_slots]
            self.assertTrue(torch.equal(dist.probs[:, illegal_slots], torch.zeros(4, len(illegal_slots))))

            # 100 stochastic samples must never pick an illegal slot.
            for _ in range(100):
                sampled, _, _ = model.act(x, mask, deterministic=False)
                for action in sampled.tolist():
                    self.assertIn(action, legal_slots)

            # Deterministic action must be legal and match argmax over masked logits.
            det_actions, _, _ = model.act(x, mask, deterministic=True)
            with torch.no_grad():
                logits, _ = model(x)
                expected_det = torch.argmax(logits.masked_fill(~mask, -1e9), dim=-1)
            self.assertTrue(torch.equal(det_actions, expected_det))
            for action in det_actions.tolist():
                self.assertIn(action, legal_slots)

            # evaluate_actions produces finite outputs; 1 legal slot has ~0 entropy.
            log_probs, entropy, values = model.evaluate_actions(x, mask, det_actions)
            self.assertTrue(torch.isfinite(log_probs).all())
            self.assertTrue(torch.isfinite(entropy).all())
            self.assertTrue(torch.isfinite(values).all())
            if len(legal_slots) == 1:
                self.assertTrue(torch.allclose(entropy, torch.zeros_like(entropy), atol=1e-6))

    def test_all_false_mask_raises_value_error(self) -> None:
        model = ActorCriticNet()
        x = torch.randn(2, FEATURE_DIM)
        mask = torch.ones(2, ACTION_SPACE_SIZE, dtype=torch.bool)
        mask[1, :] = False

        with self.assertRaises(ValueError):
            model.get_distribution(x, mask)
        with self.assertRaises(ValueError):
            model.act(x, mask)
        with self.assertRaises(ValueError):
            model.evaluate_actions(x, mask, torch.zeros(2, dtype=torch.long))

    def test_checkpoint_save_and_load_roundtrip(self) -> None:
        torch.manual_seed(7)
        hidden_sizes = (256, 128, 64)
        model = ActorCriticNet(hidden_sizes=hidden_sizes)
        model.eval()
        x = torch.randn(5, FEATURE_DIM)
        with torch.no_grad():
            expected_logits, expected_values = model(x)

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_path = Path(tmpdir) / "nested" / "actor_critic.pt"
            save_checkpoint(ckpt_path, model)
            loaded = load_checkpoint(ckpt_path, device="cpu")

        self.assertEqual(loaded.input_dim, FEATURE_DIM)
        self.assertEqual(loaded.action_dim, ACTION_SPACE_SIZE)
        self.assertEqual(loaded.hidden_sizes, hidden_sizes)
        self.assertFalse(loaded.training)

        with torch.no_grad():
            loaded_logits, loaded_values = loaded(x)
        self.assertTrue(torch.allclose(loaded_logits, expected_logits))
        self.assertTrue(torch.allclose(loaded_values, expected_values))

    def test_orthogonal_init_biases_are_zero(self) -> None:
        model = ActorCriticNet(hidden_sizes=(256, 128, 64))
        linear_layers = [m for m in model.modules() if isinstance(m, nn.Linear)]
        self.assertEqual(len(linear_layers), 5)  # 3 trunk + actor + critic
        for layer in linear_layers:
            self.assertTrue(torch.equal(layer.bias, torch.zeros_like(layer.bias)))


class SlotActorCriticNetTests(unittest.TestCase):
    @staticmethod
    def _make_structured_obs(batch_size: int = 4) -> torch.Tensor:
        x = torch.randn(batch_size, FEATURE_DIM)
        moves_end = CONTEXT_DIM + MOVE_SLOTS * MOVE_FEAT_DIM
        bench_end = moves_end + BENCH_SLOTS * BENCH_FEAT_DIM
        opp_bench_end = bench_end + OPP_BENCH_SLOTS * OPP_BENCH_FEAT_DIM
        moves = x[:, CONTEXT_DIM:moves_end].reshape(batch_size, MOVE_SLOTS, MOVE_FEAT_DIM)
        bench = x[:, moves_end:bench_end].reshape(batch_size, BENCH_SLOTS, BENCH_FEAT_DIM)
        opp_bench = x[:, bench_end:opp_bench_end].reshape(
            batch_size, OPP_BENCH_SLOTS, OPP_BENCH_FEAT_DIM
        )
        history = x[:, opp_bench_end:].reshape(
            batch_size, HISTORY_SLOTS, HISTORY_FEAT_DIM
        )
        moves[:, :, 0] = 1.0
        bench[:, :, 0] = 1.0
        opp_bench[:, :, 0] = 1.0
        history[:, :, 0] = 1.0
        return x

    @staticmethod
    def _swap_move_slots(x: torch.Tensor, slot_a: int, slot_b: int) -> torch.Tensor:
        out = x.clone()
        single = out.ndim == 1
        if single:
            out = out.unsqueeze(0)
        moves_end = CONTEXT_DIM + MOVE_SLOTS * MOVE_FEAT_DIM
        moves = out[:, CONTEXT_DIM:moves_end].reshape(out.shape[0], MOVE_SLOTS, MOVE_FEAT_DIM)
        tmp = moves[:, slot_a, :].clone()
        moves[:, slot_a, :] = moves[:, slot_b, :]
        moves[:, slot_b, :] = tmp
        return out.squeeze(0) if single else out

    @staticmethod
    def _swap_bench_slots(x: torch.Tensor, slot_a: int, slot_b: int) -> torch.Tensor:
        out = x.clone()
        single = out.ndim == 1
        if single:
            out = out.unsqueeze(0)
        moves_end = CONTEXT_DIM + MOVE_SLOTS * MOVE_FEAT_DIM
        bench_end = moves_end + BENCH_SLOTS * BENCH_FEAT_DIM
        bench = out[:, moves_end:bench_end].reshape(
            out.shape[0], BENCH_SLOTS, BENCH_FEAT_DIM
        )
        tmp = bench[:, slot_a, :].clone()
        bench[:, slot_a, :] = bench[:, slot_b, :]
        bench[:, slot_b, :] = tmp
        return out.squeeze(0) if single else out

    def test_non_positive_hidden_dim_raises(self) -> None:
        for bad_dim in (0, -8):
            with self.assertRaises(ValueError):
                SlotActorCriticNet(hidden_dim=bad_dim)

    def test_move_slot_equivariance_1d_and_batched(self) -> None:
        torch.manual_seed(11)
        model = SlotActorCriticNet(hidden_dim=64)
        model.eval()

        # Batched input
        x_batch = self._make_structured_obs(batch_size=5)
        x_swapped = self._swap_move_slots(x_batch, 0, 2)
        with torch.no_grad():
            logits, values = model(x_batch)
            logits_swapped, values_swapped = model(x_swapped)

        self.assertEqual(logits.shape, (5, ACTION_SPACE_SIZE))
        self.assertEqual(values.shape, (5,))
        self.assertTrue(torch.allclose(logits_swapped[:, 0], logits[:, 2], atol=1e-6))
        self.assertTrue(torch.allclose(logits_swapped[:, 2], logits[:, 0], atol=1e-6))
        self.assertTrue(torch.allclose(logits_swapped[:, [1, 3]], logits[:, [1, 3]], atol=1e-6))
        self.assertTrue(torch.allclose(logits_swapped[:, 4:], logits[:, 4:], atol=1e-6))
        self.assertTrue(torch.allclose(values_swapped, values, atol=1e-6))

        # 1D input
        x_1d = x_batch[0]
        x_1d_swapped = self._swap_move_slots(x_1d, 0, 2)
        with torch.no_grad():
            logits_1d, value_1d = model(x_1d)
            logits_1d_swapped, value_1d_swapped = model(x_1d_swapped)

        self.assertEqual(logits_1d.shape, (ACTION_SPACE_SIZE,))
        self.assertEqual(value_1d.shape, ())
        self.assertTrue(torch.allclose(logits_1d_swapped[0], logits_1d[2], atol=1e-6))
        self.assertTrue(torch.allclose(logits_1d_swapped[2], logits_1d[0], atol=1e-6))
        self.assertTrue(torch.allclose(value_1d_swapped, value_1d, atol=1e-6))

    def test_bench_slot_equivariance(self) -> None:
        torch.manual_seed(19)
        model = SlotActorCriticNet(hidden_dim=64)
        model.eval()

        x = self._make_structured_obs(batch_size=4)
        x_swapped = self._swap_bench_slots(x, 0, 4)
        with torch.no_grad():
            logits, values = model(x)
            logits_swapped, values_swapped = model(x_swapped)

        self.assertTrue(torch.allclose(logits_swapped[:, 4], logits[:, 8], atol=1e-6))
        self.assertTrue(torch.allclose(logits_swapped[:, 8], logits[:, 4], atol=1e-6))
        self.assertTrue(torch.allclose(logits_swapped[:, :4], logits[:, :4], atol=1e-6))
        self.assertTrue(torch.allclose(logits_swapped[:, 5:8], logits[:, 5:8], atol=1e-6))
        self.assertTrue(torch.allclose(values_swapped, values, atol=1e-6))

    def test_zero_bench_and_zero_move_edge_cases_forward_and_backward(self) -> None:
        torch.manual_seed(23)
        model = SlotActorCriticNet(hidden_dim=64)
        moves_end = CONTEXT_DIM + MOVE_SLOTS * MOVE_FEAT_DIM

        # Case 1: Zero bench slots (all 5 bench slots zeroed, exists=0)
        bench_end = moves_end + BENCH_SLOTS * BENCH_FEAT_DIM
        x_zero_bench = self._make_structured_obs(batch_size=3)
        x_zero_bench[:, moves_end:bench_end] = 0.0
        mask_moves_only = torch.zeros(3, ACTION_SPACE_SIZE, dtype=torch.bool)
        mask_moves_only[:, :4] = True

        # Case 2: Zero move slots (force_switch, all 4 move slots exists=0)
        x_zero_moves = self._make_structured_obs(batch_size=3)
        x_zero_moves[:, 0] = 1.0  # force_switch
        x_zero_moves[:, CONTEXT_DIM:moves_end] = 0.0
        mask_bench_only = torch.zeros(3, ACTION_SPACE_SIZE, dtype=torch.bool)
        mask_bench_only[:, 4:] = True

        for x_case, mask_case in (
            (x_zero_bench, mask_moves_only),
            (x_zero_moves, mask_bench_only),
        ):
            model.zero_grad()
            logits, values = model(x_case)
            self.assertTrue(torch.isfinite(logits).all())
            self.assertTrue(torch.isfinite(values).all())
            self.assertTrue((values.abs() < 1e3).all())

            actions, log_probs, act_values = model.act(x_case, mask_case, deterministic=False)
            self.assertTrue(torch.isfinite(log_probs).all())
            self.assertTrue(torch.isfinite(act_values).all())

            eval_lp, entropy, eval_val = model.evaluate_actions(x_case, mask_case, actions)
            loss = -(eval_lp.mean() + entropy.mean()) + eval_val.pow(2).mean()
            loss.backward()

            for name, param in model.named_parameters():
                if param.grad is not None:
                    self.assertTrue(
                        torch.isfinite(param.grad).all(),
                        msg=f"Non-finite gradient in {name}",
                    )

    def test_action_masking_on_slot_model(self) -> None:
        torch.manual_seed(123)
        model = SlotActorCriticNet(hidden_dim=64)
        x = self._make_structured_obs(batch_size=4)

        for legal_slots in ([2], [1, 7]):
            mask = torch.zeros(4, ACTION_SPACE_SIZE, dtype=torch.bool)
            mask[:, legal_slots] = True

            dist = model.get_distribution(x, mask)
            illegal_slots = [i for i in range(ACTION_SPACE_SIZE) if i not in legal_slots]
            self.assertTrue(
                torch.equal(dist.probs[:, illegal_slots], torch.zeros(4, len(illegal_slots)))
            )

            for _ in range(100):
                sampled, _, _ = model.act(x, mask, deterministic=False)
                for action in sampled.tolist():
                    self.assertIn(action, legal_slots)

            det_actions, _, _ = model.act(x, mask, deterministic=True)
            with torch.no_grad():
                logits, _ = model(x)
                expected_det = torch.argmax(logits.masked_fill(~mask, -1e9), dim=-1)
            self.assertTrue(torch.equal(det_actions, expected_det))

    def test_slot_checkpoint_roundtrip_and_legacy_mlp_compat(self) -> None:
        torch.manual_seed(31)
        slot_model = SlotActorCriticNet(hidden_dim=64)
        slot_model.eval()
        x = self._make_structured_obs(batch_size=4)
        with torch.no_grad():
            expected_logits, expected_values = slot_model(x)

        with tempfile.TemporaryDirectory() as tmpdir:
            slot_path = Path(tmpdir) / "slot_ckpt.pt"
            save_checkpoint(slot_path, slot_model)
            payload = torch.load(slot_path, map_location="cpu", weights_only=True)
            self.assertEqual(payload["config"]["feature_dim"], FEATURE_DIM)
            self.assertTrue(payload["config"]["cross_context"])

            loaded_slot = load_checkpoint(slot_path, device="cpu")

            self.assertIsInstance(loaded_slot, SlotActorCriticNet)
            self.assertEqual(loaded_slot.hidden_dim, 64)
            self.assertEqual(loaded_slot.input_dim, FEATURE_DIM)
            self.assertEqual(loaded_slot.action_dim, ACTION_SPACE_SIZE)
            self.assertFalse(loaded_slot.training)
            with torch.no_grad():
                loaded_logits, loaded_values = loaded_slot(x)
            self.assertTrue(torch.allclose(loaded_logits, expected_logits))
            self.assertTrue(torch.allclose(loaded_values, expected_values))

            # Legacy MLP checkpoint with NO "arch" key
            mlp_model = ActorCriticNet(hidden_sizes=(32, 32))
            mlp_model.eval()
            with torch.no_grad():
                mlp_logits, mlp_values = mlp_model(x)
            legacy_path = Path(tmpdir) / "legacy_mlp.pt"
            torch.save(
                {
                    "config": {
                        "input_dim": mlp_model.input_dim,
                        "action_dim": mlp_model.action_dim,
                        "hidden_sizes": list(mlp_model.hidden_sizes),
                    },
                    "state_dict": mlp_model.state_dict(),
                },
                legacy_path,
            )
            loaded_mlp = load_checkpoint(legacy_path, device="cpu")
            self.assertIsInstance(loaded_mlp, ActorCriticNet)
            with torch.no_grad():
                loaded_mlp_logits, loaded_mlp_values = loaded_mlp(x)
            self.assertTrue(torch.allclose(loaded_mlp_logits, mlp_logits))
            self.assertTrue(torch.allclose(loaded_mlp_values, mlp_values))

    def test_cross_slot_interaction_moves_and_bench(self) -> None:
        torch.manual_seed(42)
        model = SlotActorCriticNet(hidden_dim=64)
        model.eval()
        x = self._make_structured_obs(batch_size=2)

        moves_start = CONTEXT_DIM
        bench_start = CONTEXT_DIM + MOVE_SLOTS * MOVE_FEAT_DIM

        x_mod_bench = x.clone()
        x_mod_bench[:, bench_start + 1 : bench_start + BENCH_FEAT_DIM] += 0.35

        x_mod_move = x.clone()
        x_mod_move[:, moves_start + 1 : moves_start + MOVE_FEAT_DIM] += 0.35

        with torch.no_grad():
            base_logits, _ = model(x)
            bench_mod_logits, _ = model(x_mod_bench)
            move_mod_logits, _ = model(x_mod_move)

        # Changing bench features must change move logits (0..3)
        self.assertFalse(
            torch.allclose(base_logits[:, :MOVE_SLOTS], bench_mod_logits[:, :MOVE_SLOTS])
        )
        # Changing move features must change bench logits (4..8)
        self.assertFalse(
            torch.allclose(base_logits[:, MOVE_SLOTS:], move_mod_logits[:, MOVE_SLOTS:])
        )


class EntityTransformerNetTests(unittest.TestCase):
    @staticmethod
    def _make_obs(batch_size: int = 4) -> torch.Tensor:
        return SlotActorCriticNetTests._make_structured_obs(batch_size=batch_size)

    @staticmethod
    def _swap_opp_bench_slots(x: torch.Tensor, slot_a: int, slot_b: int) -> torch.Tensor:
        out = x.clone()
        single = out.ndim == 1
        if single:
            out = out.unsqueeze(0)
        bench_end = CONTEXT_DIM + MOVE_SLOTS * MOVE_FEAT_DIM + BENCH_SLOTS * BENCH_FEAT_DIM
        opp_bench_end = bench_end + OPP_BENCH_SLOTS * OPP_BENCH_FEAT_DIM
        opp = out[:, bench_end:opp_bench_end].reshape(
            out.shape[0], OPP_BENCH_SLOTS, OPP_BENCH_FEAT_DIM
        )
        tmp = opp[:, slot_a, :].clone()
        opp[:, slot_a, :] = opp[:, slot_b, :]
        opp[:, slot_b, :] = tmp
        return out.squeeze(0) if single else out

    def test_move_bench_and_opp_bench_permutation_equivariance(self) -> None:
        torch.manual_seed(17)
        model = EntityTransformerNet(d_model=64, n_heads=4, n_layers=2)
        model.eval()
        x = self._make_obs(batch_size=3)

        with torch.no_grad():
            logits, values = model(x)

        # Move swap 0 <-> 2
        x_move_swap = SlotActorCriticNetTests._swap_move_slots(x, 0, 2)
        with torch.no_grad():
            logits_ms, values_ms = model(x_move_swap)
        self.assertTrue(torch.allclose(logits_ms[:, 0], logits[:, 2], atol=1e-5))
        self.assertTrue(torch.allclose(logits_ms[:, 2], logits[:, 0], atol=1e-5))
        self.assertTrue(torch.allclose(logits_ms[:, 4:9], logits[:, 4:9], atol=1e-5))
        self.assertTrue(torch.allclose(values_ms, values, atol=1e-5))

        # Bench swap 0 <-> 4
        x_bench_swap = SlotActorCriticNetTests._swap_bench_slots(x, 0, 4)
        with torch.no_grad():
            logits_bs, values_bs = model(x_bench_swap)
        self.assertTrue(torch.allclose(logits_bs[:, 4], logits[:, 8], atol=1e-5))
        self.assertTrue(torch.allclose(logits_bs[:, 8], logits[:, 4], atol=1e-5))
        self.assertTrue(torch.allclose(logits_bs[:, 0:4], logits[:, 0:4], atol=1e-5))
        self.assertTrue(torch.allclose(values_bs, values, atol=1e-5))

        # Opponent bench swap 0 <-> 3: all action logits & value invariant
        x_opp_swap = self._swap_opp_bench_slots(x, 0, 3)
        with torch.no_grad():
            logits_os, values_os = model(x_opp_swap)
        self.assertTrue(torch.allclose(logits_os, logits, atol=1e-5))
        self.assertTrue(torch.allclose(values_os, values, atol=1e-5))

    def test_zero_own_bench_and_zero_opp_bench_finite_forward_and_backward(self) -> None:
        torch.manual_seed(29)
        model = EntityTransformerNet(d_model=64, n_heads=4, n_layers=2)
        moves_end = CONTEXT_DIM + MOVE_SLOTS * MOVE_FEAT_DIM

        x = self._make_obs(batch_size=3)
        x[:, moves_end:] = 0.0  # 0 own bench AND 0 opp bench
        mask = torch.zeros(3, ACTION_SPACE_SIZE, dtype=torch.bool)
        mask[:, :4] = True

        model.zero_grad()
        logits, values = model(x)
        self.assertTrue(torch.isfinite(logits).all())
        self.assertTrue(torch.isfinite(values).all())

        actions, log_probs, act_values = model.act(x, mask, deterministic=False)
        self.assertTrue(torch.isfinite(log_probs).all())
        self.assertTrue(torch.isfinite(act_values).all())

        eval_lp, entropy, eval_val = model.evaluate_actions(x, mask, actions)
        loss = -(eval_lp.mean() + entropy.mean()) + eval_val.pow(2).mean()
        loss.backward()

        for name, param in model.named_parameters():
            if param.requires_grad:
                self.assertIsNotNone(param.grad, msg=f"Missing grad for {name}")
                self.assertTrue(
                    torch.isfinite(param.grad).all(),
                    msg=f"Non-finite grad for {name}",
                )

        # Also check 1D observation support
        logits_1d, val_1d = model(x[0])
        self.assertEqual(logits_1d.shape, (ACTION_SPACE_SIZE,))
        self.assertEqual(val_1d.ndim, 0)

    def test_transformer_checkpoint_roundtrip(self) -> None:
        torch.manual_seed(7)
        model = EntityTransformerNet(d_model=128, n_heads=4, n_layers=2)
        model.eval()
        self.assertEqual(model.feature_dim, FEATURE_DIM)
        x = self._make_obs(batch_size=2)
        with torch.no_grad():
            expected_logits, expected_values = model(x)

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_path = Path(tmpdir) / "transformer.pt"
            save_checkpoint(ckpt_path, model)
            loaded = load_checkpoint(ckpt_path, device="cpu")

        self.assertIsInstance(loaded, EntityTransformerNet)
        self.assertEqual(loaded.feature_dim, FEATURE_DIM)
        self.assertFalse(loaded.training)
        with torch.no_grad():
            loaded_logits, loaded_values = loaded(x)
        self.assertTrue(torch.allclose(loaded_logits, expected_logits))
        self.assertTrue(torch.allclose(loaded_values, expected_values))

    def test_legacy_v2_checkpoint_compatibility(self) -> None:
        legacy_path = Path("models/nn_medium_sp2.pt")
        if not legacy_path.exists():
            self.skipTest("models/nn_medium_sp2.pt not present on disk")

        player = NNHarnessPlayer(
            agent_name="legacy-v2-test",
            metrics_store=None,
            checkpoint_path=legacy_path,
            deterministic=True,
            start_listening=False,
        )
        self.assertEqual(player.model.feature_dim, FEATURE_DIM_V2)

        state = BattleState(
            turn=4,
            my_active=ActivePokemonState(
                species="tauros",
                hp_fraction=0.9,
                types=["normal"],
                status=None,
                boosts={},
                base_speed=110,
                has_reflect=True,
            ),
            my_moves=[
                MoveInfo(
                    id="bodyslam",
                    type="normal",
                    category="physical",
                    base_power=85,
                    accuracy=100.0,
                    type_multiplier=1.0,
                    is_stab=True,
                    expected_damage=0.45,
                    pp_fraction=0.8,
                )
            ],
            my_bench=[
                BenchPokemonState(
                    species="chansey",
                    hp_fraction=1.0,
                    types=["normal"],
                    status=None,
                    fainted=False,
                    offensive_multiplier=1.0,
                    defensive_multiplier=1.0,
                    can_switch=True,
                )
            ],
            opponent_active=ActivePokemonState(
                species="snorlax",
                hp_fraction=0.8,
                types=["normal"],
                status=None,
                boosts={},
                base_speed=30,
            ),
            opponent_remaining_pokemon=5,
            force_switch=False,
            opponent_has_freeze=True,
            opp_unrevealed_count=2,
            opponent_bench=[
                OpponentBenchPokemonState(
                    species="starmie",
                    hp_fraction=1.0,
                    is_fainted=False,
                )
            ],
        )
        mask = [True, False, False, False, True, False, False, False, False]
        decision = player.select_action(state, ["bodyslam", "switch chansey"], mask)
        self.assertFalse(decision.used_fallback)
        self.assertIn(decision.action_id, {"bodyslam", "switch chansey"})


class PrivilegedEntityTransformerTests(unittest.TestCase):
    def _sample_obs(self, batch_size: int = 4) -> torch.Tensor:
        torch.manual_seed(123)
        x = torch.rand(batch_size, FEATURE_DIM)
        moves_end = CONTEXT_DIM + MOVE_SLOTS * MOVE_FEAT_DIM
        bench_end = moves_end + BENCH_SLOTS * BENCH_FEAT_DIM
        opp_bench_end = bench_end + OPP_BENCH_SLOTS * OPP_BENCH_FEAT_DIM
        x[:, CONTEXT_DIM:moves_end].reshape(batch_size, MOVE_SLOTS, MOVE_FEAT_DIM)[:, :, 0] = 1.0
        x[:, moves_end:bench_end].reshape(batch_size, BENCH_SLOTS, BENCH_FEAT_DIM)[:, :, 0] = 1.0
        x[:, bench_end:opp_bench_end].reshape(batch_size, OPP_BENCH_SLOTS, OPP_BENCH_FEAT_DIM)[:, :, 0] = 1.0
        x[:, opp_bench_end:].reshape(batch_size, HISTORY_SLOTS, HISTORY_FEAT_DIM)[:, :, 0] = 1.0
        return x

    def _sample_priv(self, batch_size: int = 4, seed: int = 7) -> torch.Tensor:
        g = torch.Generator().manual_seed(seed)
        priv = torch.rand(batch_size, PRIV_SLOTS, PRIV_FEAT_DIM, generator=g)
        priv[:, :, 0] = 1.0
        return priv.reshape(batch_size, PRIV_DIM)

    def test_zero_cheating_actor_and_critic_sensitivity(self) -> None:
        torch.manual_seed(0)
        model = EntityTransformerNet(d_model=64, n_heads=4, n_layers=2, use_privileged_critic=True)
        model.eval()
        x = self._sample_obs(4)
        priv_a = self._sample_priv(4, seed=1)
        priv_b = self._sample_priv(4, seed=99)

        with torch.no_grad():
            logits_a, val_a = model(x, privileged_x=priv_a)
            logits_b, val_b = model(x, privileged_x=priv_b)
            logits_none, val_none = model(x, privileged_x=None)

        # Actor logits MUST be bit-for-bit identical regardless of privileged_x
        self.assertTrue(torch.equal(logits_a, logits_b))
        self.assertTrue(torch.equal(logits_a, logits_none))
        # Critic values MUST differ meaningfully
        self.assertFalse(torch.allclose(val_a, val_b, atol=1e-5))
        self.assertFalse(torch.allclose(val_a, val_none, atol=1e-5))

    def test_privileged_x_none_works_across_api_methods(self) -> None:
        model = EntityTransformerNet(d_model=32, n_heads=4, n_layers=1, use_privileged_critic=True)
        model.eval()
        x = self._sample_obs(2)
        mask = torch.tensor(
            [[True, True, False, False, True, False, False, False, False]] * 2,
            dtype=torch.bool,
        )
        dist = model.get_distribution(x, mask, privileged_x=None)
        self.assertEqual(dist.logits.shape, (2, ACTION_SPACE_SIZE))
        act, lp, val = model.act(x, mask, deterministic=True, privileged_x=None)
        self.assertEqual(act.shape, (2,))
        self.assertEqual(lp.shape, (2,))
        self.assertEqual(val.shape, (2,))
        lp2, ent, val2 = model.evaluate_actions(x, mask, act, privileged_x=None)
        self.assertTrue(torch.allclose(val, val2))
        self.assertTrue(torch.isfinite(lp2).all() and torch.isfinite(ent).all())

    def test_permutation_equivariance_and_priv_slot_invariance(self) -> None:
        torch.manual_seed(5)
        model = EntityTransformerNet(d_model=64, n_heads=4, n_layers=2, use_privileged_critic=True)
        model.eval()
        x = self._sample_obs(2)
        priv = self._sample_priv(2, seed=17)

        # Permute move slots, own bench slots, opp bench slots, and priv slots
        move_perm = torch.tensor([2, 0, 3, 1])
        bench_perm = torch.tensor([3, 1, 4, 0, 2])
        opp_perm = torch.tensor([4, 2, 0, 3, 1])
        priv_perm = torch.tensor([5, 2, 0, 4, 1, 3])

        x_perm = x.clone()
        moves_end = CONTEXT_DIM + MOVE_SLOTS * MOVE_FEAT_DIM
        bench_end = moves_end + BENCH_SLOTS * BENCH_FEAT_DIM
        opp_bench_end = bench_end + OPP_BENCH_SLOTS * OPP_BENCH_FEAT_DIM
        x_perm[:, CONTEXT_DIM:moves_end] = (
            x[:, CONTEXT_DIM:moves_end]
            .reshape(2, MOVE_SLOTS, MOVE_FEAT_DIM)[:, move_perm, :]
            .reshape(2, -1)
        )
        x_perm[:, moves_end:bench_end] = (
            x[:, moves_end:bench_end]
            .reshape(2, BENCH_SLOTS, BENCH_FEAT_DIM)[:, bench_perm, :]
            .reshape(2, -1)
        )
        x_perm[:, bench_end:opp_bench_end] = (
            x[:, bench_end:opp_bench_end]
            .reshape(2, OPP_BENCH_SLOTS, OPP_BENCH_FEAT_DIM)[:, opp_perm, :]
            .reshape(2, -1)
        )
        priv_perm_t = (
            priv.reshape(2, PRIV_SLOTS, PRIV_FEAT_DIM)[:, priv_perm, :]
            .reshape(2, PRIV_DIM)
        )

        with torch.no_grad():
            logits, val = model(x, privileged_x=priv)
            logits_p, val_p = model(x_perm, privileged_x=priv_perm_t)

        self.assertTrue(torch.allclose(logits_p[:, :MOVE_SLOTS], logits[:, move_perm], atol=1e-5))
        self.assertTrue(
            torch.allclose(
                logits_p[:, MOVE_SLOTS:],
                logits[:, MOVE_SLOTS + bench_perm],
                atol=1e-5,
            )
        )
        self.assertTrue(torch.allclose(val, val_p, atol=1e-5))

    def test_checkpoint_roundtrip_and_legacy_default(self) -> None:
        model = EntityTransformerNet(d_model=64, n_heads=4, n_layers=2, use_privileged_critic=True)
        x = self._sample_obs(2)
        priv = self._sample_priv(2, seed=3)
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "priv.pt"
            save_checkpoint(ckpt, model)
            loaded = load_checkpoint(ckpt, device="cpu")
            self.assertIsInstance(loaded, EntityTransformerNet)
            assert isinstance(loaded, EntityTransformerNet)
            self.assertTrue(loaded.use_privileged_critic)
            model.eval()
            with torch.no_grad():
                l1, v1 = model(x, privileged_x=priv)
                l2, v2 = loaded(x, privileged_x=priv)
            self.assertTrue(torch.allclose(l1, l2, atol=1e-6))
            self.assertTrue(torch.allclose(v1, v2, atol=1e-6))

            # Simulate legacy v3 transformer checkpoint without use_privileged_critic or history_slots keys
            legacy_model = EntityTransformerNet(
                d_model=64,
                n_heads=4,
                n_layers=2,
                history_slots=0,
                history_dim=0,
                use_privileged_critic=False,
            )
            legacy_ckpt = Path(tmp) / "legacy.pt"
            payload = {
                "arch": "transformer",
                "config": {
                    "feature_dim": legacy_model.input_dim,
                    "d_model": 64,
                    "n_heads": 4,
                    "n_layers": 2,
                    "ffn_dim": 128,
                    "context_dim": CONTEXT_DIM,
                    "move_slots": MOVE_SLOTS,
                    "move_dim": MOVE_FEAT_DIM,
                    "bench_slots": BENCH_SLOTS,
                    "bench_dim": BENCH_FEAT_DIM,
                    "opp_bench_slots": OPP_BENCH_SLOTS,
                    "opp_bench_dim": OPP_BENCH_FEAT_DIM,
                },
                "state_dict": legacy_model.state_dict(),
            }
            torch.save(payload, legacy_ckpt)
            loaded_legacy = load_checkpoint(legacy_ckpt, device="cpu")
            assert isinstance(loaded_legacy, EntityTransformerNet)
            self.assertFalse(loaded_legacy.use_privileged_critic)

    def test_v4_19_tokens_history_order_sensitivity_and_existing_v3_v2_checkpoints(self) -> None:
        torch.manual_seed(99)
        model = EntityTransformerNet(d_model=64, n_heads=4, n_layers=2, use_privileged_critic=True)
        model.eval()
        self.assertEqual(model.feature_dim, FEATURE_DIM)
        self.assertEqual(model.entity_type_emb.num_embeddings, 5)
        self.assertEqual(model.entity_type_ids.numel(), 19)
        self.assertIsNotNone(model.history_proj)
        self.assertIsNotNone(model.history_pos_emb)

        x = self._sample_obs(batch_size=2)
        priv = self._sample_priv(batch_size=2, seed=5)
        hist_start = (
            CONTEXT_DIM
            + MOVE_SLOTS * MOVE_FEAT_DIM
            + BENCH_SLOTS * BENCH_FEAT_DIM
            + OPP_BENCH_SLOTS * OPP_BENCH_FEAT_DIM
        )
        # Swap history t-1 (slot 0) and t-2 (slot 1): outputs MUST differ via temporal pos emb
        x_hist_swapped = x.clone()
        hist = x_hist_swapped[:, hist_start:].reshape(2, HISTORY_SLOTS, HISTORY_FEAT_DIM)
        t0 = hist[:, 0, :].clone()
        hist[:, 0, :] = hist[:, 1, :]
        hist[:, 1, :] = t0

        with torch.no_grad():
            logits, val = model(x, privileged_x=priv)
            logits_hs, val_hs = model(x_hist_swapped, privileged_x=priv)
        self.assertFalse(torch.allclose(logits, logits_hs, atol=1e-5))
        self.assertFalse(torch.allclose(val, val_hs, atol=1e-5))

        # Verify existing v3 & v2 checkpoints on disk load & run forward pass cleanly
        v3_ckpt = Path("models/nn_trans_medium_v2.pt")
        if v3_ckpt.exists():
            m_v3 = load_checkpoint(v3_ckpt, device="cpu")
            self.assertEqual(m_v3.feature_dim, FEATURE_DIM_V3)
            assert isinstance(m_v3, EntityTransformerNet)
            self.assertEqual(m_v3.history_slots, 0)
            self.assertEqual(m_v3.entity_type_ids.numel(), 15)
            with torch.no_grad():
                l3, v3 = m_v3(torch.zeros(2, FEATURE_DIM_V3))
            self.assertEqual(l3.shape, (2, ACTION_SPACE_SIZE))
            self.assertEqual(v3.shape, (2,))

        v2_ckpt = Path("models/nn_medium_sp2.pt")
        if v2_ckpt.exists():
            m_v2 = load_checkpoint(v2_ckpt, device="cpu")
            self.assertEqual(m_v2.feature_dim, FEATURE_DIM_V2)
            with torch.no_grad():
                l2, v2 = m_v2(torch.zeros(2, FEATURE_DIM_V2))
            self.assertEqual(l2.shape, (2, ACTION_SPACE_SIZE))
            self.assertEqual(v2.shape, (2,))


if __name__ == "__main__":
    unittest.main()
