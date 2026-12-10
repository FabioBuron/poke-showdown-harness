from __future__ import annotations

import importlib.util
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from poke_env import LocalhostServerConfiguration
from poke_env.battle import Move, Pokemon
from poke_env.player.battle_order import BattleOrder

from poke_harness.agents.nn_agent import NNHarnessPlayer
from poke_harness.agents.nn_model import ActorCriticNet, save_checkpoint
from poke_harness.core.actions import get_legal_action_ids
from poke_harness.core.storage import MetricsStore


def _load_benchmark_module() -> Any:
    script_path = Path(__file__).resolve().parent.parent / "scripts" / "benchmark.py"
    spec = importlib.util.spec_from_file_location("benchmark_script", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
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


def _make_battle(
    *,
    battle_tag: str = "battle-gen1randombattle-nn-1",
    turn: int = 1,
    force_switch: bool = False,
    won: bool | None = None,
) -> Any:
    pikachu = _make_pokemon(
        "pikachu",
        move_ids=["thunderbolt", "thunderwave"],
        hp="80/100" if not force_switch else "0/100",
        active=True,
    )
    snorlax = _make_pokemon("snorlax", move_ids=["bodyslam"], hp="100/100")
    tauros = _make_pokemon("tauros", move_ids=["hyperbeam"], hp="90/100")
    opp_active = _make_pokemon("gyarados", hp="50/100", active=True)

    moves = [] if force_switch else [Move("thunderbolt", gen=1), Move("thunderwave", gen=1)]
    switches = [snorlax, tauros]

    return SimpleNamespace(
        battle_tag=battle_tag,
        turn=turn,
        active_pokemon=pikachu,
        opponent_active_pokemon=opp_active,
        available_moves=moves,
        available_switches=switches,
        team={
            "p1: Pikachu": pikachu,
            "p1: Snorlax": snorlax,
            "p1: Tauros": tauros,
        },
        opponent_team={
            "p2: Gyarados": opp_active,
        },
        force_switch=force_switch,
        won=won,
        opponent_username="opponent-bot",
        max_team_size=6,
    )


class TestNNHarnessPlayer(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.ckpt_path = Path(self.tmpdir.name) / "smoke_ppo.pt"
        save_checkpoint(self.ckpt_path, ActorCriticNet())
        self.store = MetricsStore(":memory:")

    def tearDown(self) -> None:
        self.store.close()
        self.tmpdir.cleanup()

    def _fetch_turns(self) -> list[tuple[Any, ...]]:
        return self.store._require_conn().execute(
            """
            SELECT chosen_action, retries, used_fallback, input_tokens, output_tokens, latency_ms
            FROM turns
            ORDER BY turn_number ASC
            """
        ).fetchall()

    def test_normal_and_force_switch_turns_log_valid_actions(self) -> None:
        player = NNHarnessPlayer(
            agent_name="nn-test",
            metrics_store=self.store,
            checkpoint_path=self.ckpt_path,
            deterministic=True,
            start_listening=False,
        )

        normal_battle = _make_battle(turn=1, force_switch=False)
        normal_legal = get_legal_action_ids(normal_battle)
        normal_order = player.choose_move(normal_battle)
        self.assertIsInstance(normal_order, BattleOrder)

        switch_battle = _make_battle(turn=2, force_switch=True)
        switch_legal = get_legal_action_ids(switch_battle)
        switch_order = player.choose_move(switch_battle)
        self.assertIsInstance(switch_order, BattleOrder)

        rows = self._fetch_turns()
        self.assertEqual(len(rows), 2)

        for idx, legal_ids in enumerate((normal_legal, switch_legal)):
            chosen_action, retries, used_fallback, in_tok, out_tok, latency_ms = rows[idx]
            self.assertIn(chosen_action, legal_ids)
            self.assertEqual(retries, 0)
            self.assertFalse(used_fallback)
            self.assertEqual(in_tok, 0)
            self.assertEqual(out_tok, 0)
            self.assertGreaterEqual(latency_ms, 0.0)

    def test_stochastic_mode_never_picks_illegal_action(self) -> None:
        player = NNHarnessPlayer(
            agent_name="nn-stochastic",
            metrics_store=self.store,
            checkpoint_path=self.ckpt_path,
            deterministic=False,
            start_listening=False,
        )

        for turn in range(1, 11):
            battle = _make_battle(turn=turn, force_switch=(turn % 3 == 0))
            legal_ids = get_legal_action_ids(battle)
            order = player.choose_move(battle)
            self.assertIsInstance(order, BattleOrder)

            row = self.store._require_conn().execute(
                """
                SELECT chosen_action, used_fallback
                FROM turns
                WHERE turn_number = ?
                """,
                [turn],
            ).fetchone()
            assert row is not None
            self.assertIn(row[0], legal_ids)
            self.assertFalse(row[1])

    def test_metrics_store_none_succeeds_without_db_writes(self) -> None:
        player = NNHarnessPlayer(
            agent_name="nn-opponent",
            metrics_store=None,
            checkpoint_path=self.ckpt_path,
            deterministic=True,
            start_listening=False,
        )

        battle = _make_battle(turn=1, force_switch=False, won=True)
        order = player.choose_move(battle)
        self.assertIsInstance(order, BattleOrder)
        player._battle_finished_callback(battle)

        turns_count = self.store._require_conn().execute("SELECT COUNT(*) FROM turns").fetchone()[0]
        battles_count = self.store._require_conn().execute("SELECT COUNT(*) FROM battles").fetchone()[0]
        self.assertEqual(turns_count, 0)
        self.assertEqual(battles_count, 0)


class TestBenchmarkNNHelpers(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.ckpt_path = Path(self.tmpdir.name) / "smoke_ppo.pt"
        save_checkpoint(self.ckpt_path, ActorCriticNet())
        self.store = MetricsStore(":memory:")
        self.benchmark = _load_benchmark_module()

    def tearDown(self) -> None:
        self.store.close()
        self.tmpdir.cleanup()

    def test_canonical_opponent_name(self) -> None:
        self.assertEqual(
            self.benchmark.canonical_opponent_name("nn:models/smoke_ppo.pt"),
            "nn:smoke_ppo.pt",
        )
        self.assertEqual(
            self.benchmark.canonical_opponent_name("heuristic"),
            "heuristic",
        )

    def test_build_opponent_nn(self) -> None:
        opp = self.benchmark.build_opponent(
            f"nn:{self.ckpt_path}",
            battle_format="gen1randombattle",
            server_configuration=LocalhostServerConfiguration,
            start_listening=False,
        )
        self.assertIsInstance(opp, NNHarnessPlayer)
        self.assertIsNone(opp.metrics_store)
        self.assertTrue(opp.deterministic)
        self.assertEqual(opp.agent_name, "nn:smoke_ppo.pt")

    def test_build_agent_nn(self) -> None:
        agent = self.benchmark.build_agent(
            f"nn:{self.ckpt_path}",
            agent_name="nn:smoke_ppo.pt",
            metrics_store=self.store,
            opponent_name="heuristic",
            battle_format="gen1randombattle",
            server_configuration=LocalhostServerConfiguration,
            start_listening=False,
        )
        self.assertIsInstance(agent, NNHarnessPlayer)
        self.assertIs(agent.metrics_store, self.store)
        self.assertTrue(agent.deterministic)
        self.assertEqual(agent.opponent_name, "heuristic")

    def test_ensemble_player_mixed_feature_dims_parity(self) -> None:
        import torch
        from poke_harness.agents.nn_model import (
            EnsemblePolicyNet,
            EntityTransformerNet,
            load_checkpoint,
            save_ensemble_checkpoint,
        )
        from poke_harness.core.actions import get_action_mask
        from poke_harness.core.features import (
            BENCH_FEAT_DIM_V3,
            MOVE_FEAT_DIM_V3,
        )
        from poke_harness.core.state import extract_battle_state

        torch.manual_seed(101)
        m_v4 = EntityTransformerNet(
            d_model=32,
            n_heads=4,
            n_layers=1,
            move_dim=MOVE_FEAT_DIM_V3,
            bench_dim=BENCH_FEAT_DIM_V3,
        )
        m_v5 = EntityTransformerNet(
            d_model=32,
            n_heads=4,
            n_layers=1,
            use_attn_pool=True,
            use_swiglu=True,
            use_aux_heads=True,
        )
        p_v4 = Path(self.tmpdir.name) / "m_v4.pt"
        p_v5 = Path(self.tmpdir.name) / "m_v5.pt"
        ens_path = Path(self.tmpdir.name) / "ens.pt"
        save_checkpoint(p_v4, m_v4)
        save_checkpoint(p_v5, m_v5)
        save_ensemble_checkpoint(ens_path, [p_v4, p_v5], weights=[0.4, 0.6])

        loaded_ens = load_checkpoint(ens_path, device="cpu")
        self.assertIsInstance(loaded_ens, EnsemblePolicyNet)
        assert isinstance(loaded_ens, EnsemblePolicyNet)

        player = NNHarnessPlayer(
            agent_name="nn-ensemble",
            metrics_store=self.store,
            checkpoint_path=ens_path,
            deterministic=True,
            start_listening=False,
        )

        for turn, force_switch in ((1, False), (2, True)):
            battle = _make_battle(turn=turn, force_switch=force_switch)
            legal_ids = get_legal_action_ids(battle)
            mask = get_action_mask(battle)
            state = extract_battle_state(battle)
            with torch.inference_mode():
                probs = loaded_ens.select_probs_from_state(state, mask)
                expected_slot = int(
                    probs.masked_fill(
                        ~torch.as_tensor(mask, dtype=torch.bool), -1.0
                    )
                    .argmax(dim=-1)
                    .item()
                )
            slot_to_id = dict(zip((i for i, ok in enumerate(mask) if ok), legal_ids))
            expected_id = slot_to_id[expected_slot]

            order = player.choose_move(battle)
            self.assertIsInstance(order, BattleOrder)
            row = self.store._require_conn().execute(
                "SELECT chosen_action, used_fallback FROM turns WHERE turn_number = ?",
                [turn],
            ).fetchone()
            assert row is not None
            self.assertEqual(row[0], expected_id)
            self.assertFalse(row[1])
