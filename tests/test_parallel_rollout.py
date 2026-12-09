from __future__ import annotations

import io
import multiprocessing as mp
import tempfile
import unittest
from contextlib import redirect_stdout
from multiprocessing.connection import Connection
from pathlib import Path
from typing import Any

import numpy as np
import torch

from poke_harness.agents.nn_model import EntityTransformerNet, load_checkpoint
from poke_harness.core.actions import ACTION_SPACE_SIZE
from poke_harness.core.features import FEATURE_DIM, PRIV_DIM
from poke_harness.training.parallel_rollout import (
    ParallelRolloutCoordinator,
    build_model_from_spec,
    extract_model_spec,
    pack_episode,
    parse_showdown_ports,
)
from poke_harness.training.ppo import PPOConfig, PPOTrainer


def _mock_spawn_worker(
    worker_id: int,
    port: int,
    cmd_conn: Connection,
    res_conn: Connection,
    config: dict[str, Any],
) -> None:
    """Top-level picklable mock worker for ``spawn`` multi-process coordinator tests."""
    del port
    model = build_model_from_spec(config["model_spec"], device="cpu")
    model.load_state_dict(config["initial_state_dict"])
    model.eval()
    cached_version = int(config.get("policy_version", 0))
    rng = np.random.default_rng(1000 + worker_id)

    res_conn.send(("ready", worker_id))

    while True:
        cmd, payload = cmd_conn.recv()
        if cmd == "stop":
            break
        if cmd != "run_chunk":
            raise ValueError(f"Unknown mock command: {cmd!r}")

        policy_ver = int(payload["policy_version"])
        new_sd = payload.get("policy_state_dict")
        if new_sd is not None and policy_ver != cached_version:
            model.load_state_dict(new_sd)
            model.eval()
            cached_version = policy_ver

        chunk_n = int(payload["chunk_n"])
        opp_kind = str(payload["opp_kind"])
        snap_tag = payload.get("snap_tag")

        episodes = []
        wins = 0
        for ep_idx in range(chunk_n):
            transitions = []
            won = (ep_idx + worker_id) % 2 == 0
            if won:
                wins += 1
            for step in range(3):
                obs = rng.random(FEATURE_DIM, dtype=np.float32)
                priv = rng.random(PRIV_DIM, dtype=np.float32)
                mask = np.zeros(ACTION_SPACE_SIZE, dtype=bool)
                mask[:4] = True
                with torch.no_grad():
                    act_t, lp_t, val_t = model.act(
                        torch.as_tensor(obs).unsqueeze(0),
                        torch.as_tensor(mask).unsqueeze(0),
                        deterministic=False,
                        privileged_x=torch.as_tensor(priv).unsqueeze(0),
                    )
                done = step == 2
                reward = (1.0 if won else -1.0) if done else 0.02
                transitions.append(
                    (
                        obs,
                        priv,
                        mask,
                        int(act_t.item()),
                        float(lp_t.item()),
                        float(reward),
                        float(val_t.item()),
                        done,
                    )
                )
            episodes.append(pack_episode(transitions))

        res_conn.send(
            (
                "chunk_done",
                {
                    "episodes": episodes,
                    "wins": wins,
                    "games": chunk_n,
                    "opp_kind": opp_kind,
                    "snap_tag": snap_tag,
                },
            )
        )


def _failing_spawn_worker(
    worker_id: int,
    port: int,
    cmd_conn: Connection,
    res_conn: Connection,
    config: dict[str, Any],
) -> None:
    del port, cmd_conn, config
    if worker_id == 0:
        res_conn.send(("error", "Simulated worker crash on startup"))
        return
    res_conn.send(("ready", worker_id))


class TestParallelRollout(unittest.TestCase):
    def test_parse_showdown_ports_valid_and_invalid(self) -> None:
        self.assertEqual(parse_showdown_ports("8001"), [8001])
        self.assertEqual(
            parse_showdown_ports("8001, 8002,8003 ,8004"),
            [8001, 8002, 8003, 8004],
        )
        for bad in ("", "   ", "8001,", "8001,8001", "0,8001", "65536", "abc", "-1"):
            with self.assertRaises(ValueError):
                parse_showdown_ports(bad)

    def test_extract_and_build_model_spec_roundtrip(self) -> None:
        model = EntityTransformerNet(
            d_model=32, n_heads=4, n_layers=1, use_privileged_critic=True
        )
        spec = extract_model_spec(model)
        rebuilt = build_model_from_spec(spec, device="cpu")
        self.assertIsInstance(rebuilt, EntityTransformerNet)
        assert isinstance(rebuilt, EntityTransformerNet)
        self.assertEqual(rebuilt.feature_dim, FEATURE_DIM)
        self.assertEqual(rebuilt.history_slots, 4)
        self.assertTrue(rebuilt.use_privileged_critic)

    def test_spawn_multi_worker_coordinator_selfplay_ppo_and_sync(self) -> None:
        torch.manual_seed(7)
        model = EntityTransformerNet(
            d_model=32, n_heads=4, n_layers=1, use_privileged_critic=True
        )
        initial_params = [p.detach().clone() for p in model.parameters()]
        trainer = PPOTrainer(
            model=model,
            config=PPOConfig(lr=1e-3, epochs=1, batch_size=8, entropy_coef=0.01),
            device="cpu",
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            save_path = tmp / "multi_shard.pt"
            backup_dir = tmp / "backups"
            coord = ParallelRolloutCoordinator(
                ports=[8101, 8102],
                trainer=trainer,
                total_episodes=20,
                rollout_steps=12,
                max_concurrent=4,
                opponent="selfplay",
                save_path=save_path,
                save_every=10,
                backup_dir=backup_dir,
                initial_lr=1e-3,
                min_lr=1e-4,
                pbrs_start=0.5,
                pbrs_end=0.0,
                selfplay_chunk=4,
                anchor_prob=0.5,
                snapshot_every=10,
                pool_size=6,
                latest_prob=0.5,
                pool_mode="pfsp",
                pfsp_power=2.0,
                worker_target=_mock_spawn_worker,
                seed=42,
            )

            out_buf = io.StringIO()
            with redirect_stdout(out_buf):
                summary = coord.run()

            self.assertFalse(summary["interrupted"])
            self.assertEqual(summary["episodes_finished"], 20)
            self.assertGreaterEqual(coord.updates_completed, 2)
            self.assertGreaterEqual(coord.policy_version, 2)
            self.assertEqual(len(coord._anchor_wins) + len(coord._pool_wins), 20)
            self.assertGreater(len(coord._anchor_wins), 0)
            self.assertGreater(len(coord._pool_wins), 0)
            self.assertIsNotNone(coord.pool)
            assert coord.pool is not None
            self.assertGreaterEqual(len(coord.pool), 2)

            # Weights updated & checkpoint saved + backed up
            self.assertTrue(
                any(
                    not torch.equal(b, a.detach())
                    for b, a in zip(initial_params, model.parameters(), strict=True)
                )
            )
            self.assertTrue(save_path.is_file())
            self.assertTrue((backup_dir / "multi_shard.pt").is_file())
            loaded = load_checkpoint(save_path, device="cpu")
            self.assertEqual(loaded.feature_dim, FEATURE_DIM)

            logs = out_buf.getvalue()
            self.assertIn("anchor_wr=", logs)
            self.assertIn("pool_wr=", logs)
            self.assertIn("Training complete:", logs)

    def test_worker_startup_error_fails_cleanly_without_hanging(self) -> None:
        model = EntityTransformerNet(d_model=32, n_heads=4, n_layers=1)
        trainer = PPOTrainer(model=model, device="cpu")
        with tempfile.TemporaryDirectory() as tmpdir:
            coord = ParallelRolloutCoordinator(
                ports=[8201, 8202],
                trainer=trainer,
                total_episodes=4,
                rollout_steps=64,
                max_concurrent=2,
                opponent="heuristic",
                save_path=Path(tmpdir) / "err.pt",
                worker_target=_failing_spawn_worker,
            )
            with self.assertRaises(RuntimeError) as ctx:
                coord.run()
            self.assertIn("Simulated worker crash", str(ctx.exception))
            self.assertEqual(mp.active_children(), [])


if __name__ == "__main__":
    unittest.main()
