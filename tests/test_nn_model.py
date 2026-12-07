from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch
from torch import nn

from poke_harness.agents.nn_model import (
    ActorCriticNet,
    load_checkpoint,
    save_checkpoint,
)
from poke_harness.core.actions import ACTION_SPACE_SIZE
from poke_harness.core.features import FEATURE_DIM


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


if __name__ == "__main__":
    unittest.main()
