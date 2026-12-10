from __future__ import annotations

import asyncio
import importlib.util
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

from poke_env import ShowdownServerConfiguration
from poke_env.battle import Move, Pokemon

_REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_play_live_module() -> Any:
    script_path = _REPO_ROOT / "scripts" / "play_live.py"
    spec = importlib.util.spec_from_file_location("play_live_script", script_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load {script_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _make_pokemon(species: str, *, hp: str = "100/100", fainted: bool = False) -> Pokemon:
    mon = Pokemon(gen=1, species=species)
    mon.set_hp("0 fnt" if fainted else hp)
    return mon


class TestPlayLiveClient(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.play_live = _load_play_live_module()

    def test_parse_args_defaults_and_overrides(self) -> None:
        args_challenge = self.play_live.parse_args(["--agent", "heuristic"])
        self.assertEqual(args_challenge.agent, "heuristic")
        self.assertEqual(args_challenge.mode, "challenge")
        self.assertEqual(args_challenge.battle_format, "gen1randombattle")
        self.assertIsNone(args_challenge.allow_users)
        self.assertEqual(args_challenge.games, 0)
        self.assertEqual(args_challenge.cooldown, 8.0)
        self.assertTrue(args_challenge.timer)
        self.assertEqual(args_challenge.log_out, "data/live_battles.jsonl")

        args_ladder = self.play_live.parse_args(["--agent", "nn:models/nn_v5_tiny.pt", "--mode", "ladder"])
        self.assertEqual(args_ladder.mode, "ladder")
        self.assertEqual(args_ladder.games, 5)
        self.assertEqual(args_ladder.cooldown, 8.0)
        self.assertTrue(args_ladder.timer)

        args_explicit = self.play_live.parse_args(
            [
                "--agent",
                "heuristic",
                "--mode",
                "challenge",
                "--battle-format",
                "gen1ou",
                "--allow-users",
                "Alice, Bob_123",
                "--games",
                "3",
                "--cooldown",
                "12.5",
                "--no-timer",
                "--log-out",
                "/tmp/live.jsonl",
            ]
        )
        self.assertEqual(args_explicit.battle_format, "gen1ou")
        self.assertEqual(args_explicit.allow_users, "Alice, Bob_123")
        self.assertEqual(args_explicit.games, 3)
        self.assertEqual(args_explicit.cooldown, 12.5)
        self.assertFalse(args_explicit.timer)
        self.assertEqual(args_explicit.log_out, "/tmp/live.jsonl")

        with self.assertRaises(SystemExit):
            self.play_live.parse_args(["--agent", "heuristic", "--games", "-1"])
        with self.assertRaises(SystemExit):
            self.play_live.parse_args(["--agent", "heuristic", "--cooldown", "-0.5"])

    def test_load_credentials_from_env_dotenv_and_validation(self) -> None:
        with patch.dict(
            os.environ,
            {"SHOWDOWN_USERNAME": "TestBot01", "SHOWDOWN_PASSWORD": "secret-password"},
            clear=True,
        ):
            cfg = self.play_live.load_credentials(load_env_file=False)
        self.assertEqual(cfg.username, "TestBot01")
        self.assertEqual(cfg.password, "secret-password")

        with tempfile.TemporaryDirectory() as tmpdir:
            env_file = Path(tmpdir) / ".env"
            env_file.write_text(
                "SHOWDOWN_USERNAME=DotenvBot\nSHOWDOWN_PASSWORD=dotenv-pass\n",
                encoding="utf-8",
            )
            with patch.dict(os.environ, {}, clear=True):
                cfg = self.play_live.load_credentials(env_path=env_file, load_env_file=True)
            self.assertEqual(cfg.username, "DotenvBot")
            self.assertEqual(cfg.password, "dotenv-pass")

            with patch.dict(os.environ, {"SHOWDOWN_USERNAME": "OnlyUser"}, clear=True):
                with self.assertRaises(ValueError):
                    self.play_live.load_credentials(load_env_file=False)

            with patch.dict(os.environ, {}, clear=True):
                with self.assertRaises(ValueError):
                    self.play_live.load_credentials(load_env_file=False)

    def test_verify_env_gitignored(self) -> None:
        self.assertTrue(self.play_live.verify_env_gitignored(_REPO_ROOT))
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            self.assertFalse(self.play_live.verify_env_gitignored(root))
            (root / ".gitignore").write_text("*.pyc\n", encoding="utf-8")
            self.assertFalse(self.play_live.verify_env_gitignored(root))
            (root / ".gitignore").write_text(".env\n", encoding="utf-8")
            self.assertTrue(self.play_live.verify_env_gitignored(root))

    def test_allow_users_filtering_and_challenge_queue(self) -> None:
        parsed = self.play_live.parse_allow_users("Fabio_Dev,  Friend-01, fabiodev , ")
        self.assertEqual(parsed, ["fabiodev", "friend01"])
        self.assertIsNone(self.play_live.parse_allow_users("  ,  "))
        self.assertTrue(self.play_live.is_user_allowed("AnyOne", None))
        self.assertTrue(self.play_live.is_user_allowed("Fabio Dev!", parsed))
        self.assertFalse(self.play_live.is_user_allowed("Stranger99", parsed))

        player = self.play_live.build_live_player(
            agent_spec="heuristic",
            account_configuration=self.play_live.AccountConfiguration("BotAcc", "pass"),
            allow_users=parsed,
            start_listening=False,
            timer=True,
        )
        self.assertEqual(player.ps_client.server_configuration, ShowdownServerConfiguration)
        self.assertTrue(player._start_timer_on_battle_start)

        async def _exercise() -> int:
            await player._handle_challenge_request(
                ["", "pm", " Stranger99", "~BotAcc", "/challenge gen1randombattle", "gen1randombattle"]
            )
            await player._handle_challenge_request(
                ["", "pm", " Fabio Dev", "~BotAcc", "/challenge gen1randombattle", "gen1randombattle"]
            )
            return player._challenge_queue.qsize()

        qsize = asyncio.run(_exercise())
        self.assertEqual(qsize, 1)
        self.assertEqual(player._challenge_queue.get_nowait(), "Fabio Dev")

    def test_battle_log_record_and_jsonl_serialization(self) -> None:
        self.assertEqual(
            self.play_live.build_replay_url("battle-gen1randombattle-224466"),
            "https://replay.pokemonshowdown.com/gen1randombattle-224466",
        )

        team = {
            "p1: Pikachu": _make_pokemon("pikachu", hp="60/100"),
            "p1: Snorlax": _make_pokemon("snorlax", fainted=True),
            "p1: Starmie": _make_pokemon("starmie", hp="100/100"),
        }
        win_battle = SimpleNamespace(
            battle_tag="battle-gen1randombattle-987654",
            opponent_username="HumanPlayer",
            won=True,
            turn=19,
            team=team,
            rating=1542,
        )
        win_rec = self.play_live.build_battle_log_record(
            battle=win_battle,
            mode="ladder",
            agent="nn:models/nn_v5_tiny.pt",
            latencies_ms=[4.2, 6.2],
            timestamp="2026-12-10T15:00:00+00:00",
        )
        self.assertEqual(
            win_rec,
            {
                "timestamp": "2026-12-10T15:00:00+00:00",
                "mode": "ladder",
                "agent": "nn:models/nn_v5_tiny.pt",
                "battle_tag": "battle-gen1randombattle-987654",
                "replay_url": "https://replay.pokemonshowdown.com/gen1randombattle-987654",
                "opponent": "HumanPlayer",
                "result": "win",
                "turns": 19,
                "remaining_pokemon": 2,
                "avg_latency_ms": 5.2,
                "ladder_rating": 1542,
            },
        )

        loss_rec = self.play_live.build_battle_log_record(
            battle=SimpleNamespace(
                battle_tag="battle-gen1randombattle-111",
                opponent_username="Rival",
                won=False,
                turn=11,
                team={"p1: Tauros": _make_pokemon("tauros", fainted=True)},
                rating=None,
            ),
            mode="challenge",
            agent="heuristic",
            latencies_ms=[],
        )
        self.assertEqual(loss_rec["result"], "loss")
        self.assertIsNone(loss_rec["ladder_rating"])
        self.assertEqual(loss_rec["remaining_pokemon"], 0)
        self.assertEqual(loss_rec["avg_latency_ms"], 0.0)

        tie_rec = self.play_live.build_battle_log_record(
            battle=SimpleNamespace(
                battle_tag="gen1randombattle-222",
                opponent_username=None,
                won=None,
                turn=30,
                team={},
                rating=None,
            ),
            mode="challenge",
            agent="heuristic",
            latencies_ms=[3.0],
        )
        self.assertEqual(tie_rec["result"], "tie")
        self.assertEqual(tie_rec["opponent"], "unknown")
        self.assertEqual(
            tie_rec["replay_url"],
            "https://replay.pokemonshowdown.com/gen1randombattle-222",
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            log_path = Path(tmpdir) / "logs" / "live_battles.jsonl"
            self.play_live.append_battle_log(log_path, win_rec)
            self.play_live.append_battle_log(log_path, loss_rec)
            lines = log_path.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 2)
            self.assertEqual(json.loads(lines[0]), win_rec)
            self.assertEqual(json.loads(lines[1]), loss_rec)

    def test_tracking_mixin_deduplicates_jsonl_logs_and_validates_agents(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            log_path = Path(tmpdir) / "live.jsonl"
            player = self.play_live.build_live_player(
                agent_spec="heuristic",
                account_configuration=self.play_live.AccountConfiguration("BotAcc", "pass"),
                log_out=log_path,
                start_listening=False,
                defer_log_flush=False,
            )

            pikachu = _make_pokemon("pikachu", hp="80/100")
            pikachu._active = True
            gyarados = _make_pokemon("gyarados", hp="50/100")
            gyarados._active = True
            fake_battle = SimpleNamespace(
                battle_tag="battle-gen1randombattle-777",
                opponent_username="Challenger",
                won=True,
                turn=8,
                active_pokemon=pikachu,
                opponent_active_pokemon=gyarados,
                available_moves=[Move("thunderbolt", gen=1)],
                available_switches=[],
                side_conditions={},
                opponent_side_conditions={},
                team={"p1: Pikachu": pikachu},
                opponent_team={"p2: Gyarados": gyarados},
                force_switch=False,
                trapped=False,
                can_dynamax=False,
                can_tera=False,
                can_mega_evolve=False,
                can_z_move=False,
                rating=None,
                finished=False,
                _save_replays=False,
            )
            with patch(
                "poke_env.player.Player._battle_finished_callback",
                return_value=None,
            ):
                player.choose_move(fake_battle)
                player._battle_finished_callback(fake_battle)
                # Repeated callback on same battle tag must not emit duplicate JSONL rows.
                player._battle_finished_callback(fake_battle)

            lines = log_path.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 1)
            row = json.loads(lines[0])
            self.assertEqual(row["battle_tag"], "battle-gen1randombattle-777")
            self.assertEqual(row["result"], "win")
            self.assertGreater(row["avg_latency_ms"], 0.0)

        with self.assertRaises(FileNotFoundError):
            self.play_live.build_live_player(
                agent_spec="nn:models/does_not_exist_12345.pt",
                account_configuration=self.play_live.AccountConfiguration("BotAcc", "pass"),
                start_listening=False,
            )
        with self.assertRaises(ValueError):
            self.play_live.build_live_player(
                agent_spec="unknown_agent",
                account_configuration=self.play_live.AccountConfiguration("BotAcc", "pass"),
                start_listening=False,
            )

    def test_run_live_session_ladder_cooldown_and_clean_shutdown(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            log_path = Path(tmpdir) / "ladder_live.jsonl"
            sleeps: list[float] = []
            stopped: list[bool] = []
            game_idx = 0

            async def _fake_sleep(sec: float) -> None:
                sleeps.append(float(sec))

            class _FakePlayer:
                def __init__(self) -> None:
                    self._pending: list[dict[str, Any]] = []
                    self.ps_client = SimpleNamespace(
                        websocket=object(),
                        stop_listening=self._stop,
                    )

                async def _stop(self) -> None:
                    stopped.append(True)

                async def ladder(self, n: int) -> None:
                    nonlocal game_idx
                    game_idx += 1
                    self._pending.append(
                        {
                            "timestamp": "2026-12-10T15:05:00+00:00",
                            "mode": "ladder",
                            "agent": "heuristic",
                            "battle_tag": f"battle-gen1randombattle-{game_idx}",
                            "replay_url": f"https://replay.pokemonshowdown.com/gen1randombattle-{game_idx}",
                            "opponent": f"LadderOpp{game_idx}",
                            "result": "win",
                            "turns": 15,
                            "remaining_pokemon": 3,
                            "avg_latency_ms": 1.2,
                            "ladder_rating": 1400 + game_idx * 25,
                        }
                    )

                def flush_finished_battles(self) -> list[dict[str, Any]]:
                    items = list(self._pending)
                    self._pending.clear()
                    for rec in items:
                        with Path(log_path).open("a", encoding="utf-8") as fh:
                            fh.write(json.dumps(rec) + "\n")
                    return items

            fake_player = _FakePlayer()
            args = self.play_live.parse_args(
                [
                    "--agent",
                    "heuristic",
                    "--mode",
                    "ladder",
                    "--games",
                    "2",
                    "--cooldown",
                    "6.5",
                    "--log-out",
                    str(log_path),
                ]
            )
            with (
                patch.dict(
                    os.environ,
                    {"SHOWDOWN_USERNAME": "LadderBot", "SHOWDOWN_PASSWORD": "pw"},
                    clear=True,
                ),
                patch.object(self.play_live, "build_live_player", return_value=fake_player),
                patch.object(self.play_live.asyncio, "sleep", side_effect=_fake_sleep),
            ):
                records = asyncio.run(self.play_live.run_live_session(args))

            self.assertEqual(len(records), 2)
            self.assertEqual(stopped, [True])
            self.assertEqual(sleeps, [0.2, 6.5, 0.2])
            lines = log_path.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 2)


if __name__ == "__main__":
    unittest.main()
