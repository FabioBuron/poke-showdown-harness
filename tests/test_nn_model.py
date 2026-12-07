from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch
from torch import nn

from poke_harness.agents.nn_model import (
    ActorCriticNet,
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
    MOVE_FEAT_DIM,
    MOVE_SLOTS,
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
        moves = x[:, CONTEXT_DIM:moves_end].reshape(batch_size, MOVE_SLOTS, MOVE_FEAT_DIM)
        bench = x[:, moves_end:].reshape(batch_size, BENCH_SLOTS, BENCH_FEAT_DIM)
        moves[:, :, 0] = 1.0
        bench[:, :, 0] = 1.0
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
        bench = out[:, moves_end:].reshape(out.shape[0], BENCH_SLOTS, BENCH_FEAT_DIM)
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
        x_zero_bench = self._make_structured_obs(batch_size=3)
        x_zero_bench[:, moves_end:] = 0.0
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


if __name__ == "__main__":
    unittest.main()
