"""Live smoke-test script running LLMHarnessPlayer against RandomPlayer."""

from __future__ import annotations

import asyncio
import os

from dotenv import load_dotenv
from poke_env import (
    LocalhostServerConfiguration,
    RandomPlayer,
    ServerConfiguration,
)

from poke_harness.agents.llm_agent import LLMHarnessPlayer
from poke_harness.core.storage import MetricsStore


async def run_smoke(model_name: str, port: str) -> dict[str, object]:
    """Run 3 Gen 1 random battles and return the DuckDB agent summary."""
    server_config = ServerConfiguration(
        websocket_url=f"ws://127.0.0.1:{port}/showdown/websocket",
        authentication_url=LocalhostServerConfiguration.authentication_url,
    )
    agent_name = f"llm-{model_name}"

    with MetricsStore("data/llm_smoke.duckdb") as store:
        llm_player = LLMHarnessPlayer(
            agent_name=agent_name,
            metrics_store=store,
            model_name=model_name,
            battle_format="gen1randombattle",
            server_configuration=server_config,
        )
        random_player = RandomPlayer(
            battle_format="gen1randombattle",
            server_configuration=server_config,
        )

        try:
            await llm_player.battle_against(random_player, n_battles=3)
        finally:
            llm_player.close()
        return store.get_agent_summary(agent_name)


def main() -> None:
    load_dotenv()
    model_name = os.environ.get("LLM_MODEL", "google-gla:gemini-2.5-flash")
    port = os.environ.get("SHOWDOWN_PORT", "8001")
    summary = asyncio.run(run_smoke(model_name=model_name, port=port))
    print(summary)


if __name__ == "__main__":
    main()
