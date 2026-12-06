from __future__ import annotations

import unittest
from types import SimpleNamespace
from typing import Any

from poke_env.battle import Move, Pokemon
from poke_env.player.battle_order import BattleOrder

from poke_harness.core.actions import (
    ACTION_SPACE_SIZE,
    action_id_to_order,
    action_index_to_order,
    get_action_mask,
    get_legal_action_ids,
)


def _make_battle(
    *,
    moves: list[Move] | None = None,
    switches: list[Pokemon] | None = None,
    force_switch: Any = False,
) -> Any:
    return SimpleNamespace(
        available_moves=moves or [],
        available_switches=switches or [],
        force_switch=force_switch,
    )


class TestActions(unittest.TestCase):
    def setUp(self) -> None:
        self.thunderbolt = Move("thunderbolt", gen=1)
        self.thunderwave = Move("thunderwave", gen=1)
        self.bodyslam = Move("bodyslam", gen=1)
        self.psychic = Move("psychic", gen=1)

        self.snorlax = Pokemon(gen=1, species="snorlax")
        self.starmie = Pokemon(gen=1, species="starmie")
        self.chansey = Pokemon(gen=1, species="chansey")

    def test_normal_turn_mask_ids_and_orders(self) -> None:
        battle = _make_battle(
            moves=[self.thunderbolt, self.thunderwave],
            switches=[self.snorlax, self.starmie],
            force_switch=False,
        )

        mask = get_action_mask(battle)
        self.assertEqual(len(mask), ACTION_SPACE_SIZE)
        self.assertEqual(
            mask,
            [True, True, False, False, True, True, False, False, False],
        )

        legal_ids = get_legal_action_ids(battle)
        self.assertEqual(
            legal_ids,
            [
                "move:thunderbolt",
                "move:thunderwave",
                "switch:snorlax",
                "switch:starmie",
            ],
        )

        order_m0 = action_index_to_order(battle, 0)
        order_m1 = action_id_to_order(battle, "move:thunderwave")
        order_s0 = action_index_to_order(battle, 4)
        order_s1 = action_id_to_order(battle, "switch:starmie")

        self.assertIsInstance(order_m0, BattleOrder)
        self.assertIs(order_m0.order, self.thunderbolt)

        self.assertIsInstance(order_m1, BattleOrder)
        self.assertIs(order_m1.order, self.thunderwave)

        self.assertIsInstance(order_s0, BattleOrder)
        self.assertIs(order_s0.order, self.snorlax)

        self.assertIsInstance(order_s1, BattleOrder)
        self.assertIs(order_s1.order, self.starmie)

    def test_force_switch_false_list_allows_moves(self) -> None:
        battle = _make_battle(
            moves=[self.thunderbolt],
            switches=[self.snorlax],
            force_switch=[False],
        )

        self.assertEqual(
            get_action_mask(battle),
            [True, False, False, False, True, False, False, False, False],
        )
        self.assertEqual(
            get_legal_action_ids(battle),
            ["move:thunderbolt", "switch:snorlax"],
        )
        self.assertIs(action_index_to_order(battle, 0).order, self.thunderbolt)

    def test_force_switch_blocks_moves_even_when_available_moves_non_empty(self) -> None:
        for fs_value in (True, [True]):
            with self.subTest(force_switch=fs_value):
                battle = _make_battle(
                    moves=[self.thunderbolt, self.thunderwave],
                    switches=[self.snorlax, self.chansey],
                    force_switch=fs_value,
                )

                mask = get_action_mask(battle)
                self.assertEqual(len(mask), ACTION_SPACE_SIZE)
                self.assertEqual(
                    mask,
                    [False, False, False, False, True, True, False, False, False],
                )

                legal_ids = get_legal_action_ids(battle)
                self.assertEqual(legal_ids, ["switch:snorlax", "switch:chansey"])
                self.assertFalse(any(aid.startswith("move:") for aid in legal_ids))

                with self.assertRaises(ValueError):
                    action_index_to_order(battle, 0)
                with self.assertRaises(ValueError):
                    action_id_to_order(battle, "move:thunderbolt")

                switch_by_idx = action_index_to_order(battle, 5)
                switch_by_id = action_id_to_order(battle, "switch:chansey")
                self.assertIs(switch_by_idx.order, self.chansey)
                self.assertIs(switch_by_id.order, self.chansey)

    def test_trapped_state_blocks_switches(self) -> None:
        battle = _make_battle(
            moves=[self.bodyslam, self.psychic],
            switches=[],
            force_switch=False,
        )

        mask = get_action_mask(battle)
        self.assertEqual(
            mask,
            [True, True, False, False, False, False, False, False, False],
        )
        self.assertEqual(
            get_legal_action_ids(battle),
            ["move:bodyslam", "move:psychic"],
        )

        for switch_idx in range(4, ACTION_SPACE_SIZE):
            with self.assertRaises(ValueError):
                action_index_to_order(battle, switch_idx)

        with self.assertRaises(ValueError):
            action_id_to_order(battle, "switch:snorlax")

    def test_illegal_and_out_of_range_actions_raise_value_error(self) -> None:
        battle = _make_battle(
            moves=[self.thunderbolt],
            switches=[self.snorlax],
            force_switch=False,
        )

        bad_indices: list[Any] = [-1, 9, True, False, "0", 1.5, 1, 2, 3, 5, 6, 7, 8]
        for idx in bad_indices:
            with self.subTest(action_idx=idx):
                with self.assertRaises(ValueError):
                    action_index_to_order(battle, idx)

        bad_ids: list[Any] = [
            "move:hyperbeam",
            "switch:starmie",
            "",
            "move:",
            "switch:",
            "invalid",
            "item:potion",
            123,
        ]
        for action_id in bad_ids:
            with self.subTest(action_id=action_id):
                with self.assertRaises(ValueError):
                    action_id_to_order(battle, action_id)


if __name__ == "__main__":
    unittest.main()
