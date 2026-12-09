from __future__ import annotations

import importlib.util
import random
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from poke_env import AccountConfiguration, LocalhostServerConfiguration
from poke_env.battle import Move, Pokemon
from poke_env.player.battle_order import BattleOrder

from poke_harness.agents.nn_model import (
    ActorCriticNet,
    EntityTransformerNet,
    SlotActorCriticNet,
)
from poke_harness.core.actions import ACTION_SPACE_SIZE, action_index_to_order
from poke_harness.core.features import (
    BENCH_FEAT_DIM_V2,
    CONTEXT_DIM_V2,
    FEATURE_DIM,
    FEATURE_DIM_V2,
    MOVE_FEAT_DIM_V2,
)
from poke_harness.training.selfplay import (
    SelfPlayPoolPlayer,
    SnapshotPool,
    clone_state_dict_cpu,
)


def _load_train_ppo_module():
    script_path = Path(__file__).resolve().parent.parent / "scripts" / "train_ppo.py"
    spec = importlib.util.spec_from_file_location("train_ppo_script", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["train_ppo_script"] = module
    spec.loader.exec_module(module)
    return module


def _make_pokemon(
    species: str,
    *,
    move_ids: list[str] | None = None,
    hp: str = "100/100",
    active: bool = False,
) -> Pokemon:
    pokemon = Pokemon(gen=1, species=species)
    for move_id in move_ids or []:
        pokemon._moves[move_id] = Move(move_id, gen=1)
    pokemon.set_hp(hp)
    pokemon._active = active
    return pokemon


def _make_battle() -> SimpleNamespace:
    pikachu = _make_pokemon(
        "pikachu",
        move_ids=["thunderbolt", "thunderwave"],
        hp="80/100",
        active=True,
    )
    snorlax = _make_pokemon("snorlax", move_ids=["bodyslam"], hp="100/100")
    opp_active = _make_pokemon("gyarados", hp="50/100", active=True)
    return SimpleNamespace(
        battle_tag="battle-gen1randombattle-sp-1",
        turn=1,
        active_pokemon=pikachu,
        opponent_active_pokemon=opp_active,
        available_moves=[Move("thunderbolt", gen=1), Move("thunderwave", gen=1)],
        available_switches=[snorlax],
        team={"p1: Pikachu": pikachu, "p1: Snorlax": snorlax},
        opponent_team={"p2: Gyarados": opp_active},
        force_switch=False,
        won=None,
        opponent_username="opponent-bot",
        max_team_size=6,
    )


class TestSnapshotPool(unittest.TestCase):
    def test_validation_rejects_invalid_args(self) -> None:
        with self.assertRaises(ValueError):
            SnapshotPool(max_size=0)
        with self.assertRaises(ValueError):
            SnapshotPool(latest_prob=-0.1)
        with self.assertRaises(ValueError):
            SnapshotPool(latest_prob=1.1)

    def test_preserves_anchor_and_caps_at_max_size(self) -> None:
        pool = SnapshotPool(max_size=3, latest_prob=0.5)
        for i in range(6):
            pool.add({"w": torch.tensor([float(i)])}, tag=f"ep{i}")

        self.assertEqual(len(pool), 3)
        tags = [tag for tag, _ in pool.entries]
        self.assertEqual(tags, ["ep0", "ep4", "ep5"])
        self.assertEqual(pool.entries[0][1]["w"].item(), 0.0)
        self.assertEqual(pool.entries[-1][1]["w"].item(), 5.0)

    def test_sample_probabilities_and_mutation_isolation(self) -> None:
        rng = random.Random(42)

        pool_latest = SnapshotPool(max_size=4, latest_prob=1.0)
        for i in range(4):
            pool_latest.add({"w": torch.tensor([float(i)])}, tag=f"ep{i}")

        sampled_tags = {pool_latest.sample(rng)[0] for _ in range(20)}
        self.assertEqual(sampled_tags, {"ep3"})

        pool_uniform = SnapshotPool(max_size=4, latest_prob=0.0)
        for i in range(4):
            pool_uniform.add({"w": torch.tensor([float(i)])}, tag=f"ep{i}")

        uniform_tags = {pool_uniform.sample(rng)[0] for _ in range(100)}
        self.assertEqual(uniform_tags, {"ep0", "ep1", "ep2", "ep3"})

        # Mutating returned state_dict or source model weights must not mutate pool
        model = ActorCriticNet(hidden_sizes=(16,))
        pool_iso = SnapshotPool(max_size=4, latest_prob=1.0)
        pool_iso.add(model.state_dict(), tag="ep0_init")
        first_key = next(iter(model.state_dict()))
        orig_val = pool_iso.entries[0][1][first_key].clone()

        with torch.no_grad():
            for param in model.parameters():
                param.fill_(9.0)

        _, sampled_sd = pool_iso.sample(rng)
        sampled_sd[first_key].fill_(-7.0)

        self.assertTrue(torch.equal(pool_iso.entries[0][1][first_key], orig_val))

    def test_empty_pool_sample_raises(self) -> None:
        pool = SnapshotPool()
        with self.assertRaises(RuntimeError):
            pool.sample(random.Random(0))


class TestSelfPlayPoolPlayer(unittest.TestCase):
    def test_load_snapshot_updates_weights_keeps_eval_and_respects_mask(self) -> None:
        model_a = SlotActorCriticNet(hidden_dim=16)
        model_b = SlotActorCriticNet(hidden_dim=16)
        with torch.no_grad():
            for p in model_a.parameters():
                p.zero_()
            for p in model_b.parameters():
                p.fill_(0.25)
            # Bias move logits strongly in model_b
            model_b.move_actor_head[-1].bias.fill_(5.0)
            model_b.bench_actor_head[-1].bias.fill_(-5.0)

        player = SelfPlayPoolPlayer(
            model=model_a,
            deterministic=True,
            device="cpu",
            battle_format="gen1randombattle",
            server_configuration=LocalhostServerConfiguration,
            account_configuration=AccountConfiguration("SpTest1", None),
            start_listening=False,
        )

        self.assertFalse(player.model.training)
        self.assertTrue(all(not p.requires_grad for p in player.model.parameters()))

        obs = np.zeros(FEATURE_DIM, dtype=np.float32)
        mask = np.zeros(ACTION_SPACE_SIZE, dtype=bool)
        mask[0] = True
        mask[1] = True

        with torch.no_grad():
            logits_before, _ = player.model(torch.from_numpy(obs).unsqueeze(0))

        player.load_snapshot(clone_state_dict_cpu(model_b.state_dict()))

        self.assertFalse(player.model.training)
        self.assertTrue(all(not p.requires_grad for p in player.model.parameters()))

        with torch.no_grad():
            logits_after, _ = player.model(torch.from_numpy(obs).unsqueeze(0))
        self.assertFalse(torch.allclose(logits_before, logits_after))

        # Mask only allows index 4 (a switch) -> must choose index 4 despite move bias
        battle = _make_battle()
        only_switch_mask = np.zeros(ACTION_SPACE_SIZE, dtype=bool)
        only_switch_mask[4] = True
        with (
            patch("poke_harness.training.selfplay.get_action_mask", return_value=only_switch_mask),
            patch(
                "poke_harness.training.selfplay.action_index_to_order",
                wraps=action_index_to_order,
            ) as mock_order,
        ):
            order = player.choose_move(battle)
        self.assertIsInstance(order, BattleOrder)
        mock_order.assert_called_once()
        self.assertEqual(mock_order.call_args[0][1], 4)


class TestTrainPPOSelfPlayCLI(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.train_ppo = _load_train_ppo_module()

    def test_parse_args_selfplay_flags_and_validation(self) -> None:
        args = self.train_ppo.parse_args(
            [
                "--opponent",
                "selfplay",
                "--anchor-prob",
                "0.3",
                "--selfplay-chunk",
                "50",
                "--snapshot-every",
                "250",
                "--pool-size",
                "8",
                "--latest-prob",
                "0.75",
                "--selfplay-deterministic",
            ]
        )
        self.assertEqual(args.opponent, "selfplay")
        self.assertAlmostEqual(args.anchor_prob, 0.3)
        self.assertEqual(args.selfplay_chunk, 50)
        self.assertEqual(args.snapshot_every, 250)
        self.assertEqual(args.pool_size, 8)
        self.assertAlmostEqual(args.latest_prob, 0.75)
        self.assertTrue(args.selfplay_deterministic)

        for bad_argv in (
            ["--anchor-prob", "-0.1"],
            ["--anchor-prob", "1.1"],
            ["--selfplay-chunk", "0"],
            ["--snapshot-every", "0"],
            ["--pool-size", "0"],
            ["--latest-prob", "-0.1"],
            ["--latest-prob", "1.1"],
        ):
            with self.assertRaises(SystemExit):
                self.train_ppo.parse_args(bad_argv)

    def test_build_selfplay_accounts_unique(self) -> None:
        tr, an, sp = self.train_ppo.build_selfplay_accounts()
        self.assertTrue(tr.username.startswith("Tr"))
        self.assertTrue(an.username.startswith("An"))
        self.assertTrue(sp.username.startswith("Sp"))
        self.assertEqual(len({tr.username, an.username, sp.username}), 3)

    def test_pfsp_prioritizes_hard_opponents_and_cli_flags(self) -> None:
        pool = SnapshotPool(max_size=5, latest_prob=0.0, mode="pfsp", pfsp_power=2.0)
        m = ActorCriticNet(input_dim=FEATURE_DIM, hidden_sizes=(8,))
        pool.add(m.state_dict(), tag="hard")
        pool.add(m.state_dict(), tag="easy")
        pool.record_chunk("hard", wins=2, games=10)
        pool.record_chunk("easy", wins=8, games=10)
        self.assertLess(pool.get_win_rate("hard"), pool.get_win_rate("easy"))

        rng = random.Random(42)
        counts = {"hard": 0, "easy": 0}
        for _ in range(500):
            tag, _ = pool.sample(rng)
            counts[tag] += 1
        self.assertGreater(counts["hard"], counts["easy"] * 2)

        args = self.train_ppo.parse_args(
            [
                "--pool-mode",
                "pfsp",
                "--pfsp-power",
                "2.5",
                "--pbrs-start",
                "1.0",
                "--pbrs-end",
                "0.0",
                "--privileged-critic",
                "--device",
                "cpu",
            ]
        )
        self.assertEqual(args.pool_mode, "pfsp")
        self.assertAlmostEqual(args.pfsp_power, 2.5)
        self.assertAlmostEqual(args.pbrs_start, 1.0)
        self.assertAlmostEqual(args.pbrs_end, 0.0)
        self.assertTrue(args.privileged_critic)
        self.assertEqual(args.device, "cpu")

        for bad in (
            ["--pbrs-start", "-0.1"],
            ["--pbrs-end", "-0.1"],
            ["--pfsp-power", "-0.5"],
        ):
            with self.assertRaises(SystemExit):
                self.train_ppo.parse_args(bad)

    def test_pinned_multi_arch_pool_never_evicted_and_pfsp_prioritized(self) -> None:
        pool = SnapshotPool(max_size=3, latest_prob=0.0, mode="pfsp", pfsp_power=2.0)
        legacy_156 = SlotActorCriticNet(
            hidden_dim=16,
            context_dim=CONTEXT_DIM_V2,
            move_dim=MOVE_FEAT_DIM_V2,
            bench_dim=BENCH_FEAT_DIM_V2,
            opp_bench_slots=0,
            opp_bench_dim=0,
        )
        trans_233 = EntityTransformerNet(d_model=16, n_heads=2, n_layers=1)

        pool.add(tag="seed:legacy_156", pinned=True, external_model=legacy_156)
        pool.add(tag="seed:trans_233", pinned=True, external_model=trans_233)
        pool.add(trans_233.state_dict(), tag="ep0_init", pinned=True)

        # Exceed max_size with dynamic snapshots: pinned entries must never be evicted.
        for ep in (100, 200, 300):
            pool.add(trans_233.state_dict(), tag=f"ep{ep}", pinned=False)

        tags = [tag for tag, _ in pool.entries]
        self.assertEqual(tags, ["seed:legacy_156", "seed:trans_233", "ep0_init"])
        self.assertEqual(len(pool), 3)

        # With max_size > len(pinned), dynamic capacity holds only newest dynamic entries.
        pool2 = SnapshotPool(max_size=5, latest_prob=0.0, mode="pfsp", pfsp_power=2.0)
        pool2.add(tag="seed:legacy_156", pinned=True, external_model=legacy_156)
        pool2.add(tag="seed:trans_233", pinned=True, external_model=trans_233)
        pool2.add(trans_233.state_dict(), tag="ep0_init", pinned=True)
        for ep in (100, 200, 300, 400):
            pool2.add(trans_233.state_dict(), tag=f"ep{ep}", pinned=False)

        self.assertEqual(
            [tag for tag, _ in pool2.entries],
            ["seed:legacy_156", "seed:trans_233", "ep0_init", "ep300", "ep400"],
        )
        self.assertEqual(legacy_156.feature_dim, FEATURE_DIM_V2)
        self.assertEqual(trans_233.feature_dim, FEATURE_DIM)

        pool2.record_chunk("seed:legacy_156", wins=1, games=10)
        pool2.record_chunk("ep400", wins=9, games=10)
        rng = random.Random(123)
        counts: dict[str, int] = {}
        for _ in range(400):
            tag, _ = pool2.sample(rng)
            counts[tag] = counts.get(tag, 0) + 1
        self.assertGreater(counts.get("seed:legacy_156", 0), counts.get("ep400", 0) * 2)

    def test_selfplay_pool_player_alternates_external_156_and_snapshot_233(self) -> None:
        legacy_156 = SlotActorCriticNet(
            hidden_dim=16,
            context_dim=CONTEXT_DIM_V2,
            move_dim=MOVE_FEAT_DIM_V2,
            bench_dim=BENCH_FEAT_DIM_V2,
            opp_bench_slots=0,
            opp_bench_dim=0,
        )
        trans_233 = EntityTransformerNet(d_model=16, n_heads=2, n_layers=1)

        with patch("poke_env.player.Player.__init__", return_value=None):
            player = SelfPlayPoolPlayer(
                trans_233,
                deterministic=True,
                device="cpu",
                account_configuration=AccountConfiguration("SpTest1", None),
                server_configuration=LocalhostServerConfiguration,
            )

        battle = _make_battle()
        player.set_external_model(legacy_156)
        self.assertIs(player.model, legacy_156)
        order_156 = player.choose_move(battle)
        self.assertIsInstance(order_156, BattleOrder)

        v3_sd = clone_state_dict_cpu(trans_233.state_dict())
        player.load_snapshot(v3_sd)
        self.assertIs(player.model, player.internal_model)
        order_233 = player.choose_move(battle)
        self.assertIsInstance(order_233, BattleOrder)
