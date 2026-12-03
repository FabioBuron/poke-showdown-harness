import asyncio
import os

from poke_env import (
    LocalhostServerConfiguration,
    Player,
    RandomPlayer,
    ServerConfiguration,
)
from poke_env.battle import AbstractBattle
from poke_env.player import BattleOrder


class MaxBasePowerPlayer(Player):
    """Player that selects the available move with the highest base power."""

    def choose_move(self, battle: AbstractBattle) -> BattleOrder:
        if battle.available_moves:
            best_move = max(battle.available_moves, key=lambda move: move.base_power)
            return self.create_order(best_move)
        return self.choose_random_move(battle)


async def main() -> None:
    port = os.environ.get("SHOWDOWN_PORT", "8001")
    server_config = ServerConfiguration(
        websocket_url=f"ws://127.0.0.1:{port}/showdown/websocket",
        authentication_url=LocalhostServerConfiguration.authentication_url,
    )

    max_base_power_player = MaxBasePowerPlayer(
        battle_format="gen1randombattle",
        server_configuration=server_config,
    )
    random_player = RandomPlayer(
        battle_format="gen1randombattle",
        server_configuration=server_config,
    )

    await max_base_power_player.battle_against(random_player, n_battles=10)

    print(
        f"Finished battles: {max_base_power_player.n_finished_battles}\n"
        f"MaxBasePowerPlayer wins: {max_base_power_player.n_won_battles}\n"
        f"RandomPlayer wins: {random_player.n_won_battles}"
    )


if __name__ == "__main__":
    asyncio.run(main())
