from __future__ import annotations

import importlib.util
import logging
import math
import multiprocessing as mp
import sys
import unittest
from multiprocessing.connection import Connection
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from poke_harness.core.actions import ACTION_SPACE_SIZE
from poke_harness.core.features import FEATURE_DIM, PRIV_DIM
from poke_env.battle import Battle, Move, Pokemon
from poke_env.player import Player
from poke_env.player.battle_order import DefaultBattleOrder


def _load_pretrain_bc_module():
    script_path = Path(__file__).resolve().parent.parent / "scripts" / "pretrain_bc.py"
    spec = importlib.util.spec_from_file_location("pretrain_bc_script", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["pretrain_bc_script"] = module
    spec.loader.exec_module(module)
    return module


def _mock_bc_worker(
    worker_id: int,
    port: int,
    res_conn: Connection,
    config: dict[str, Any],
) -> None:
    """Top-level picklable mock worker for multi-shard BC collection tests."""
    del port
    n_eps = int(config["episodes"])
    is_distill = str(config["teacher"]) != "heuristic"
    rng = np.random.default_rng(500 + worker_id)

    steps_per_ep = 3
    n_steps = n_eps * steps_per_ep
    obs = rng.random((n_steps, FEATURE_DIM), dtype=np.float32)
    priv_obs = rng.random((n_steps, PRIV_DIM), dtype=np.float32)
    masks = np.zeros((n_steps, ACTION_SPACE_SIZE), dtype=bool)
    masks[:, :4] = True
    targets = np.full((n_steps,), worker_id % 4, dtype=np.int64)
    if is_distill:
        teacher_probs = np.zeros((n_steps, ACTION_SPACE_SIZE), dtype=np.float32)
        teacher_probs[:, :4] = 0.25
    else:
        teacher_probs = np.empty((0, ACTION_SPACE_SIZE), dtype=np.float32)
    returns = np.full((n_steps,), float(worker_id + 1), dtype=np.float32)
    episode_lengths = np.full((n_eps,), steps_per_ep, dtype=np.int64)

    res_conn.send(
        (
            "ok",
            {
                "obs": obs,
                "priv_obs": priv_obs,
                "masks": masks,
                "targets": targets,
                "teacher_probs": teacher_probs,
                "returns": returns,
                "episode_lengths": episode_lengths,
            },
        )
    )


class PretrainBCTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.pretrain_bc = _load_pretrain_bc_module()

    def test_compute_masked_bc_loss_zero_illegal_grad_and_no_nan(self) -> None:
        logits = torch.tensor(
            [
                [1.0, 2.0, -0.5, 1e6, -1e6, 0.3, 0.0, 0.0, 0.0],
                [0.5, -1e9, 1e9, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            ],
            dtype=torch.float32,
            requires_grad=True,
        )
        masks = torch.tensor(
            [
                [True, True, True, False, False, True, False, False, False],
                [True, False, False, False, False, False, False, False, False],
            ],
            dtype=torch.bool,
        )
        targets = torch.tensor([1, 0], dtype=torch.long)

        loss, entropy = self.pretrain_bc.compute_masked_bc_loss(
            logits, masks, targets, label_smoothing=0.08
        )
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(torch.isfinite(entropy))
        loss.backward()

        assert logits.grad is not None
        self.assertTrue(torch.isfinite(logits.grad).all())
        # Illegal positions must receive exact 0.0 gradient
        self.assertTrue(torch.equal(logits.grad[~masks], torch.zeros_like(logits.grad[~masks])))

        # Row 1 has K=1 legal action -> entropy is 0.0, loss is 0.0; Row 0 has K=4 -> target prob 0.92, others 0.08/3
        row0_logits = logits.detach()[0, masks[0]]
        row0_log_probs = F.log_softmax(row0_logits, dim=-1)
        expected_target = torch.tensor([0.08 / 3.0, 0.92, 0.08 / 3.0, 0.08 / 3.0])
        self.assertAlmostEqual(float(expected_target.sum().item()), 1.0, places=6)
        expected_row0_loss = float(-(expected_target * row0_log_probs).sum().item())
        self.assertAlmostEqual(float(loss.item()), expected_row0_loss / 2.0, places=5)

    def test_order_to_action_index_moves_switches_and_force_switch(self) -> None:
        battle = Battle(
            "battle-gen1randombattle-bcmap",
            "player1",
            logging.getLogger("test_pretrain_bc"),
            gen=1,
        )
        m0 = Move("thunderbolt", gen=1)
        m1 = Move("thunderwave", gen=1)
        p_active = Pokemon(gen=1, species="jolteon")
        p_active._moves = {"thunderbolt": m0, "thunderwave": m1}
        p_active._active = True

        p_bench0 = Pokemon(gen=1, species="snorlax")
        p_bench1 = Pokemon(gen=1, species="chansey")
        opp = Pokemon(gen=1, species="starmie")
        opp._active = True

        battle._team = {
            "p1: Jolteon": p_active,
            "p1: Snorlax": p_bench0,
            "p1: Chansey": p_bench1,
        }
        battle._available_moves = [m0, m1]
        battle._available_switches = [p_bench0, p_bench1]
        battle._opponent_team = {"p2: Starmie": opp}
        battle._force_switch = False

        self.assertEqual(
            self.pretrain_bc.order_to_action_index(battle, Player.create_order(m0)), 0
        )
        self.assertEqual(
            self.pretrain_bc.order_to_action_index(battle, Player.create_order(m1)), 1
        )
        self.assertEqual(
            self.pretrain_bc.order_to_action_index(battle, Player.create_order(p_bench0)), 4
        )
        self.assertEqual(
            self.pretrain_bc.order_to_action_index(battle, Player.create_order(p_bench1)), 5
        )
        self.assertIsNone(
            self.pretrain_bc.order_to_action_index(battle, DefaultBattleOrder())
        )

        battle._force_switch = True
        self.assertIsNone(
            self.pretrain_bc.order_to_action_index(battle, Player.create_order(m0))
        )
        self.assertEqual(
            self.pretrain_bc.order_to_action_index(battle, Player.create_order(p_bench1)), 5
        )

    def test_parse_args_accepts_transformer_flags(self) -> None:
        args = self.pretrain_bc.parse_args(
            [
                "--arch",
                "transformer",
                "--hidden-dim",
                "128",
                "--n-heads",
                "4",
                "--n-layers",
                "2",
                "--teacher",
                "nn:models/nn_medium_sp2.pt",
                "--distill-temp",
                "1.15",
                "--privileged-critic",
                "--attn-pool",
                "--swiglu",
                "--aux-heads",
                "--heuristic-mix",
                "0.25",
                "--device",
                "cpu",
            ]
        )
        self.assertEqual(args.arch, "transformer")
        self.assertEqual(args.hidden_dim, 128)
        self.assertEqual(args.n_heads, 4)
        self.assertEqual(args.n_layers, 2)
        self.assertEqual(args.teacher, "nn:models/nn_medium_sp2.pt")
        self.assertAlmostEqual(args.distill_temp, 1.15)
        self.assertTrue(args.privileged_critic)
        self.assertTrue(args.attn_pool)
        self.assertTrue(args.swiglu)
        self.assertTrue(args.aux_heads)
        self.assertAlmostEqual(args.heuristic_mix, 0.25)
        self.assertEqual(args.device, "cpu")

        for bad in (
            ["--teacher", "bad"],
            ["--teacher", "nn:"],
            ["--distill-temp", "0.0"],
            ["--heuristic-mix", "-0.1"],
            ["--heuristic-mix", "1.1"],
        ):
            with self.assertRaises(SystemExit):
                self.pretrain_bc.parse_args(bad)

    def test_compute_masked_kl_distill_loss_illegal_zero_grad_and_zero_kl_on_match(self) -> None:
        logits = torch.tensor(
            [
                [1.5, 0.5, -0.5, 1e5, -1e5, 0.2, 0.0, 0.0, 0.0],
                [0.4, -1e8, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            ],
            dtype=torch.float32,
            requires_grad=True,
        )
        masks = torch.tensor(
            [
                [True, True, True, False, False, True, False, False, False],
                [True, False, False, False, False, False, False, False, False],
            ],
            dtype=torch.bool,
        )
        with torch.no_grad():
            matched_probs = F.softmax(logits.masked_fill(~masks, -1e9), dim=-1)
            matched_probs = torch.where(masks, matched_probs, torch.zeros_like(matched_probs))

        ce, kl, ent = self.pretrain_bc.compute_masked_kl_distill_loss(
            logits, masks, matched_probs
        )
        self.assertTrue(torch.isfinite(ce) and torch.isfinite(kl) and torch.isfinite(ent))
        self.assertGreaterEqual(float(kl.item()), 0.0)
        self.assertAlmostEqual(float(kl.item()), 0.0, places=5)

        ce.backward()
        assert logits.grad is not None
        self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertTrue(torch.equal(logits.grad[~masks], torch.zeros_like(logits.grad[~masks])))

    def test_parse_teacher_spec_and_heterogeneous_ensemble_probs(self) -> None:
        import numpy as np

        from poke_harness.agents.nn_model import EntityTransformerNet, SlotActorCriticNet
        from poke_harness.core.features import (
            BENCH_FEAT_DIM_V2,
            CONTEXT_DIM_V2,
            MOVE_FEAT_DIM_V2,
        )
        from poke_harness.core.state import (
            ActivePokemonState,
            BattleState,
            BenchPokemonState,
            OpponentBenchPokemonState,
        )

        self.assertEqual(
            self.pretrain_bc.parse_teacher_spec("heuristic"),
            ("heuristic", []),
        )
        self.assertEqual(
            self.pretrain_bc.parse_teacher_spec(
                "nn:models/a.pt , nn:models/b.pt"
            ),
            ("nn", ["models/a.pt", "models/b.pt"]),
        )
        for bad in ("", "nn:", "nn:models/a.pt,bad", "nn:models/a.pt,"):
            with self.assertRaises(ValueError):
                self.pretrain_bc.parse_teacher_spec(bad)

        t_156 = SlotActorCriticNet(
            hidden_dim=16,
            context_dim=CONTEXT_DIM_V2,
            move_dim=MOVE_FEAT_DIM_V2,
            bench_dim=BENCH_FEAT_DIM_V2,
            opp_bench_slots=0,
            opp_bench_dim=0,
        )
        t_233 = EntityTransformerNet(d_model=16, n_heads=2, n_layers=1)

        state = BattleState(
            turn=3,
            my_active=ActivePokemonState(
                species="pikachu",
                hp_fraction=0.75,
                types=["Electric"],
                status=None,
                boosts={},
                base_speed=90,
            ),
            opponent_active=ActivePokemonState(
                species="gyarados",
                hp_fraction=0.5,
                types=["Water", "Flying"],
                status=None,
                boosts={},
                base_speed=81,
            ),
            my_moves=[],
            my_bench=[
                BenchPokemonState(
                    species="snorlax",
                    hp_fraction=1.0,
                    types=["Normal"],
                    status=None,
                    fainted=False,
                    offensive_multiplier=1.0,
                    defensive_multiplier=1.0,
                    can_switch=True,
                ),
            ],
            opponent_remaining_pokemon=6,
            opponent_bench=[
                OpponentBenchPokemonState(
                    species="alakazam",
                    hp_fraction=0.8,
                    is_fainted=False,
                ),
            ],
            force_switch=False,
        )
        mask = np.array([True, True, False, False, True, False, False, False, False], dtype=bool)
        action_idx, probs = self.pretrain_bc.compute_ensemble_teacher_probs(
            [t_156, t_233],
            state,
            mask,
            distill_temp=1.1,
            device="cpu",
        )
        self.assertTrue(mask[action_idx])
        self.assertEqual(probs.shape, (9,))
        self.assertAlmostEqual(float(probs[mask].sum()), 1.0, places=5)
        self.assertTrue(np.all(probs[~mask] == 0.0))

    def test_parse_showdown_ports_and_aggregate_split(self) -> None:
        args = self.pretrain_bc.parse_args(["--showdown-ports", "8001,8002,8003,8004"])
        self.assertEqual(args.showdown_ports, "8001,8002,8003,8004")
        self.assertEqual(self.pretrain_bc._resolve_ports(args), [8001, 8002, 8003, 8004])

        port_override = self.pretrain_bc.parse_args(["--port", "8009"])
        self.assertEqual(self.pretrain_bc._resolve_ports(port_override), [8009])

        for bad in (
            ["--showdown-ports", ""],
            ["--showdown-ports", "8001,8001"],
            ["--showdown-ports", "bad"],
        ):
            with self.assertRaises(SystemExit):
                self.pretrain_bc.parse_args(bad)

        # Test aggregation & episode-preserving train/val split (distill mode)
        p0 = {
            "obs": np.ones((4, FEATURE_DIM), dtype=np.float32),
            "priv_obs": np.ones((4, PRIV_DIM), dtype=np.float32),
            "masks": np.ones((4, ACTION_SPACE_SIZE), dtype=bool),
            "targets": np.zeros((4,), dtype=np.int64),
            "teacher_probs": np.full((4, ACTION_SPACE_SIZE), 1.0 / ACTION_SPACE_SIZE, dtype=np.float32),
            "returns": np.array([1.0, 1.0, -1.0, -1.0], dtype=np.float32),
            "episode_lengths": np.array([2, 2], dtype=np.int64),
        }
        p1 = {
            "obs": np.zeros((3, FEATURE_DIM), dtype=np.float32),
            "priv_obs": np.zeros((3, PRIV_DIM), dtype=np.float32),
            "masks": np.ones((3, ACTION_SPACE_SIZE), dtype=bool),
            "targets": np.ones((3,), dtype=np.int64),
            "teacher_probs": np.full((3, ACTION_SPACE_SIZE), 1.0 / ACTION_SPACE_SIZE, dtype=np.float32),
            "returns": np.array([0.5, 0.5, 0.5], dtype=np.float32),
            "episode_lengths": np.array([3], dtype=np.int64),
        }
        agg = self.pretrain_bc.aggregate_shard_payloads([p0, p1], is_distill=True)
        self.assertEqual(agg["obs"].shape, (7, FEATURE_DIM))
        self.assertEqual(agg["teacher_probs"].shape, (7, ACTION_SPACE_SIZE))
        self.assertEqual(agg["episode_lengths"].tolist(), [2, 2, 3])

        train_t, val_t, n_tr_ep, n_val_ep = self.pretrain_bc._split_payload_train_val(
            agg, val_split=0.33, seed=42, is_distill=True
        )
        self.assertEqual(n_tr_ep + n_val_ep, 3)
        self.assertEqual(train_t[0].shape[0] + val_t[0].shape[0], 7)
        self.assertEqual(train_t[3].dtype, torch.float32)

    def test_collect_episodes_multi_shard_spawn_with_mock_worker(self) -> None:
        args = self.pretrain_bc.parse_args(
            [
                "--episodes",
                "10",
                "--showdown-ports",
                "8101,8102,8103",
                "--teacher",
                "nn:models/fake.pt",
            ]
        )
        payload = self.pretrain_bc.collect_episodes_multi_shard(
            args, [8101, 8102, 8103], worker_target=_mock_bc_worker
        )
        # 10 episodes split across 3 workers (4 + 3 + 3), 3 steps each = 30 transitions
        self.assertEqual(payload["episode_lengths"].tolist(), [3] * 10)
        self.assertEqual(payload["obs"].shape, (30, FEATURE_DIM))
        self.assertEqual(payload["priv_obs"].shape, (30, PRIV_DIM))
        self.assertEqual(payload["masks"].shape, (30, ACTION_SPACE_SIZE))
        self.assertEqual(payload["targets"].shape, (30,))
        self.assertEqual(payload["teacher_probs"].shape, (30, ACTION_SPACE_SIZE))
        self.assertEqual(payload["returns"].shape, (30,))
        self.assertEqual(mp.active_children(), [])

    def test_compute_ensemble_teacher_probs_supports_ensemble_policy_net(self) -> None:
        from poke_harness.agents.nn_model import (
            EnsemblePolicyNet,
            EntityTransformerNet,
            SlotActorCriticNet,
        )
        from poke_harness.core.features import (
            BENCH_FEAT_DIM_V2,
            CONTEXT_DIM_V2,
            MOVE_FEAT_DIM_V2,
            encode_battle_state_for_dim,
        )
        from poke_harness.core.state import (
            ActivePokemonState,
            BattleState,
            BenchPokemonState,
            MoveInfo,
            OpponentBenchPokemonState,
        )

        class _HugeIllegalLogitsModel(torch.nn.Module):
            def __init__(self, feature_dim: int, legal_logits: list[float]) -> None:
                super().__init__()
                self.feature_dim = feature_dim
                self.action_dim = ACTION_SPACE_SIZE
                self._logits = torch.tensor(
                    [
                        legal_logits[0],
                        legal_logits[1],
                        1e6,
                        -1e6,
                        legal_logits[4],
                        1e6,
                        0.0,
                        0.0,
                        0.0,
                    ],
                    dtype=torch.float32,
                )

            def forward(
                self,
                x: torch.Tensor,
                privileged_x: torch.Tensor | None = None,
            ) -> tuple[torch.Tensor, torch.Tensor]:
                del privileged_x
                bs = 1 if x.ndim == 1 else x.shape[0]
                logits = self._logits.unsqueeze(0).expand(bs, -1)
                vals = torch.zeros((bs,), dtype=torch.float32)
                if x.ndim == 1:
                    return logits.squeeze(0), vals.squeeze(0)
                return logits, vals

        state = BattleState(
            turn=4,
            my_active=ActivePokemonState(
                species="pikachu",
                hp_fraction=0.75,
                types=["electric"],
                status=None,
                boosts={},
                base_speed=90,
            ),
            opponent_active=ActivePokemonState(
                species="gyarados",
                hp_fraction=0.5,
                types=["water", "flying"],
                status=None,
                boosts={},
                base_speed=81,
            ),
            my_moves=[
                MoveInfo(
                    id="thunderbolt",
                    type="electric",
                    category="special",
                    base_power=95,
                    accuracy=1.0,
                    type_multiplier=4.0,
                    is_stab=True,
                ),
                MoveInfo(
                    id="thunderwave",
                    type="electric",
                    category="status",
                    base_power=0,
                    accuracy=1.0,
                    type_multiplier=1.0,
                    is_stab=False,
                    inflicts_paralyze=True,
                ),
            ],
            my_bench=[
                BenchPokemonState(
                    species="snorlax",
                    hp_fraction=1.0,
                    types=["normal"],
                    status=None,
                    fainted=False,
                    offensive_multiplier=1.0,
                    defensive_multiplier=1.0,
                    can_switch=True,
                ),
            ],
            opponent_remaining_pokemon=6,
            opponent_bench=[
                OpponentBenchPokemonState(
                    species="alakazam",
                    hp_fraction=0.8,
                    is_fainted=False,
                ),
            ],
            force_switch=False,
        )
        mask = np.array(
            [True, True, False, False, True, False, False, False, False],
            dtype=bool,
        )
        mask_t = torch.as_tensor(mask, dtype=torch.bool).unsqueeze(0)

        m_a = _HugeIllegalLogitsModel(
            FEATURE_DIM, [2.0, 0.5, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0]
        )
        m_b = _HugeIllegalLogitsModel(
            FEATURE_DIM, [-0.5, 1.5, 0.0, 0.0, 0.2, 0.0, 0.0, 0.0, 0.0]
        )
        ens_homo = EnsemblePolicyNet([m_a, m_b], weights=[0.7, 0.3])  # type: ignore[list-item]
        distill_temp = 1.1

        act_idx, probs_homo = self.pretrain_bc.compute_ensemble_teacher_probs(
            [ens_homo],
            state,
            mask,
            distill_temp=distill_temp,
            device="cpu",
        )
        with torch.no_grad():
            pa = F.softmax(
                m_a(torch.zeros((1, FEATURE_DIM)))[0].masked_fill(~mask_t, -1e9)
                / distill_temp,
                dim=-1,
            )
            pb = F.softmax(
                m_b(torch.zeros((1, FEATURE_DIM)))[0].masked_fill(~mask_t, -1e9)
                / distill_temp,
                dim=-1,
            )
            expected = (0.7 * pa + 0.3 * pb).squeeze(0).numpy()
        self.assertTrue(mask[act_idx])
        self.assertAlmostEqual(float(probs_homo.sum()), 1.0, places=6)
        self.assertTrue(np.all(probs_homo[~mask] == 0.0))
        self.assertTrue(np.allclose(probs_homo, expected, atol=1e-6))

        t_156 = SlotActorCriticNet(
            hidden_dim=16,
            context_dim=CONTEXT_DIM_V2,
            move_dim=MOVE_FEAT_DIM_V2,
            bench_dim=BENCH_FEAT_DIM_V2,
            opp_bench_slots=0,
            opp_bench_dim=0,
        )
        t_351 = EntityTransformerNet(d_model=16, n_heads=2, n_layers=1)
        ens_hetero = EnsemblePolicyNet([t_156, t_351], weights=[0.4, 0.6])
        self.assertEqual(ens_hetero.feature_dim, -1)

        act_h, probs_hetero = self.pretrain_bc.compute_ensemble_teacher_probs(
            [ens_hetero],
            state,
            mask,
            distill_temp=distill_temp,
            device="cpu",
        )
        self.assertTrue(mask[act_h])
        self.assertAlmostEqual(float(probs_hetero[mask].sum()), 1.0, places=5)
        self.assertTrue(np.all(probs_hetero[~mask] == 0.0))

        # Mixed teacher list: [EnsemblePolicyNet, single PolicyNet]
        single_351 = EntityTransformerNet(d_model=16, n_heads=2, n_layers=1)
        act_mix, probs_mix = self.pretrain_bc.compute_ensemble_teacher_probs(
            [ens_hetero, single_351],
            state,
            mask,
            distill_temp=distill_temp,
            device="cpu",
        )
        with torch.inference_mode():
            p_ens = ens_hetero.select_probs_from_state(
                state, mask_t, temperature=distill_temp
            ).squeeze(0)
            s_obs = torch.as_tensor(
                encode_battle_state_for_dim(state, single_351.feature_dim),
                dtype=torch.float32,
            ).unsqueeze(0)
            s_logits, _ = single_351(s_obs)
            p_single = F.softmax(
                s_logits.masked_fill(~mask_t, -1e9) / distill_temp, dim=-1
            ).squeeze(0)
            expected_mix = (0.5 * (p_ens + p_single)).numpy()
        self.assertTrue(mask[act_mix])
        self.assertAlmostEqual(float(probs_mix[mask].sum()), 1.0, places=5)
        self.assertTrue(np.all(probs_mix[~mask] == 0.0))
        self.assertTrue(np.allclose(probs_mix, expected_mix, atol=1e-6))


if __name__ == "__main__":
    unittest.main()
