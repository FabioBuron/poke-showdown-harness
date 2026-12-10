"""PydanticAI-backed LLMHarnessPlayer for competitive Gen 1 Pokémon battles."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import random
import re
import time
from collections.abc import Awaitable, Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from functools import lru_cache
from typing import Any

from pydantic import BaseModel, Field
from pydantic_ai import Agent, ModelRetry, PromptedOutput, RunContext, UnexpectedModelBehavior
from pydantic_ai.exceptions import ModelRateLimitError
from pydantic_ai.models import Model
from pydantic_ai.settings import ModelSettings

from poke_harness.core.gen1_randbats import get_randbats_move_tooltip
from poke_harness.core.harness import AgentDecision, HarnessPlayer
from poke_harness.core.state import BattleState
from poke_harness.core.storage import MetricsStore

logger = logging.getLogger(__name__)


def _sanitize_error(exc: BaseException) -> str:
    """Mask provider API keys if present in an exception message."""
    msg = str(exc)
    for env_var in (
        "GOOGLE_API_KEY",
        "GEMINI_API_KEY",
        "OPENAI_API_KEY",
        "OPENROUTER_API_KEY",
        "NVIDIA_API_KEY",
        "ZAI_API_KEY",
        "CEREBRAS_API_KEY",
        "GROQ_API_KEY",
        "ANTHROPIC_API_KEY",
        "DEEPSEEK_API_KEY",
    ):
        secret = os.environ.get(env_var, "")
        if secret:
            msg = msg.replace(secret, "***")
    return msg


class AsyncRateLimiter:
    """Coroutine-safe RPM rate limiter enforcing minimum spacing between LLM calls."""

    def __init__(
        self,
        max_rpm: float,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleep_fn: Callable[[float], Awaitable[Any]] | None = None,
    ) -> None:
        if max_rpm <= 0:
            raise ValueError(f"max_rpm must be > 0, got {max_rpm}")
        self.max_rpm = float(max_rpm)
        self.min_interval = 60.0 / self.max_rpm
        self._clock = clock
        self._sleep_fn = sleep_fn
        self._lock: asyncio.Lock | None = None
        self._lock_loop: asyncio.AbstractEventLoop | None = None
        self._last_request_at: float | None = None

    def _get_lock(self) -> asyncio.Lock:
        loop = asyncio.get_running_loop()
        if self._lock is None or self._lock_loop is not loop:
            self._lock = asyncio.Lock()
            self._lock_loop = loop
        return self._lock

    async def acquire(self) -> float:
        """Wait until the minimum inter-request interval has elapsed and record this request."""
        async with self._get_lock():
            now = float(self._clock())
            slept = 0.0
            if self._last_request_at is not None:
                remaining = self.min_interval - (now - self._last_request_at)
                if remaining > 0.0:
                    sleeper = self._sleep_fn or asyncio.sleep
                    await sleeper(remaining)
                    slept = remaining
            self._last_request_at = max(float(self._clock()), now + slept)
            return slept


def _iter_exception_chain(exc: BaseException) -> Iterator[BaseException]:
    """Yield ``exc`` and any chained causes/contexts without cycling."""
    seen: set[int] = set()
    cur: BaseException | None = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        yield cur
        cur = cur.__cause__ if cur.__cause__ is not None else cur.__context__


def _is_rate_limit_error(exc: BaseException) -> bool:
    """Return True if an exception or its cause represents an HTTP 429 / rate limit."""
    for cur in _iter_exception_chain(exc):
        if isinstance(cur, ModelRateLimitError):
            return True
        if getattr(cur, "status_code", None) == 429 or getattr(cur, "code", None) == 429:
            return True
        response = getattr(cur, "response", None)
        if response is not None and getattr(response, "status_code", None) == 429:
            return True
        type_name = type(cur).__name__.lower()
        if "ratelimit" in type_name:
            return True
        msg = str(cur).lower()
        if (
            re.search(r"\b429\b", msg)
            or "too many requests" in msg
            or "resource_exhausted" in msg
            or "rate_limit" in msg
            or "rate limit" in msg
        ):
            return True
    return False


def _parse_retry_after_header(value: Any) -> float | None:
    """Parse a numeric or HTTP-date ``Retry-After`` value into seconds."""
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return max(0.0, float(value))
    raw = str(value).strip()
    if not raw:
        return None
    try:
        return max(0.0, float(raw))
    except ValueError:
        pass
    try:
        dt = parsedate_to_datetime(raw)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        delta = (dt - datetime.now(timezone.utc)).total_seconds()
        return max(0.0, delta)
    except Exception:
        return None


def _extract_retry_after_seconds(exc: BaseException) -> float | None:
    """Extract a provider-requested retry delay (``Retry-After`` / ``retryDelay``) if present."""
    for cur in _iter_exception_chain(exc):
        retry_after_attr = getattr(cur, "retry_after", None)
        parsed = _parse_retry_after_header(retry_after_attr)
        if parsed is not None:
            return parsed

        for container in (cur, getattr(cur, "response", None)):
            headers = getattr(container, "headers", None)
            if headers is not None:
                try:
                    items = headers.items()
                except Exception:
                    items = ()
                for k, v in items:
                    if str(k).lower() == "retry-after":
                        parsed = _parse_retry_after_header(v)
                        if parsed is not None:
                            return parsed

        msg = str(cur)
        for pattern in (
            r"retry\s+in\s+(\d+(?:\.\d+)?)s",
            r'"retryDelay"\s*:\s*"(\d+(?:\.\d+)?)s"',
        ):
            match = re.search(pattern, msg, re.IGNORECASE)
            if match:
                return max(0.0, float(match.group(1)))
    return None


def _compute_rate_limit_backoff(
    attempt: int,
    retry_after: float | None = None,
    *,
    base_seconds: float = 5.0,
    max_seconds: float = 60.0,
    jitter_fn: Callable[[float, float], float] = random.uniform,
) -> float:
    """Compute exponential backoff with jitter (5s, 10s, 20s, 40s, 60s), honoring Retry-After."""
    exp_delay = min(max_seconds, base_seconds * (2 ** max(0, int(attempt))))
    if retry_after is not None and retry_after > 0.0:
        jitter = max(0.0, float(jitter_fn(0.0, min(1.0, float(retry_after) * 0.1))))
        return float(retry_after) + jitter
    jitter = max(0.0, float(jitter_fn(0.0, min(2.0, exp_delay * 0.2))))
    return exp_delay + jitter

LLM_EXCLUDED_MOVE_FIELDS: frozenset[str] = frozenset(
    {
        "inflicts_sleep",
        "inflicts_paralyze",
        "inflicts_other_status",
        "is_heal",
        "is_self_boost",
        "has_priority",
        "is_self_ko",
        "status_move_blocked",
        "heal_net_gain",
        "is_partial_trap",
    }
)

_LLM_BENCH_EXCLUDED_FIELDS: set[str] = {
    "opp_expected_damage_vs_bench",
    "bench_max_expected_damage_vs_opp",
    "bench_is_safe_pivot",
}


_LLM_BELIEF_FIELDS: set[str] = {
    "prob_sleep",
    "prob_para",
    "prob_explosion",
    "prob_recovery",
    "prob_setup",
    "prob_freeze_ice",
    "expected_unrevealed_max_dmg",
}
_LLM_BENCH_BELIEF_FIELDS: set[str] = {
    "prob_sleep",
    "prob_para",
    "prob_explosion",
    "prob_recovery",
    "prob_setup",
    "prob_freeze_ice",
}


@lru_cache(maxsize=1)
def _get_token_encoding() -> Any | None:
    """Return cached cl100k_base tiktoken encoding if installed."""
    try:
        import tiktoken

        return tiktoken.get_encoding("cl100k_base")
    except Exception:
        return None


def estimate_token_count(text: str) -> int:
    """Estimate prompt token count using tiktoken cl100k_base with a word/char fallback."""
    if not text:
        return 0
    enc = _get_token_encoding()
    if enc is not None:
        return len(enc.encode(text))
    return max(len(text) // 4, int(len(text.split()) * 1.3))


def serialize_state_for_llm(state: BattleState) -> str:
    """Serialize ``BattleState`` for the LLM prompt with official `/randbats` opponent pools."""
    payload = state.model_dump(
        exclude={
            "history": True,
            "my_sleep_turns_norm": True,
            "opp_sleep_turns_norm": True,
            "my_toxic_counter_norm": True,
            "opp_toxic_counter_norm": True,
            "opp_must_recharge": True,
            "my_consecutive_switches_norm": True,
            "my_moves": {"__all__": set(LLM_EXCLUDED_MOVE_FIELDS)},
            "my_bench": {"__all__": _LLM_BENCH_EXCLUDED_FIELDS},
            "my_active": {"revealed_moves", *_LLM_BELIEF_FIELDS},
            "opponent_active": {
                "offensive_multiplier",
                "defensive_multiplier",
                *_LLM_BELIEF_FIELDS,
            },
            "opponent_bench": {"__all__": _LLM_BENCH_BELIEF_FIELDS},
        }
    )

    opp_active_tooltip = get_randbats_move_tooltip(
        state.opponent_active.species,
        getattr(state.opponent_active, "revealed_moves", ()),
    )
    if isinstance(payload.get("opponent_active"), dict):
        payload["opponent_active"].update(opp_active_tooltip)

    opp_bench_payload = payload.get("opponent_bench")
    if isinstance(opp_bench_payload, list):
        for idx, opp_bench_mon in enumerate(state.opponent_bench):
            if idx < len(opp_bench_payload) and isinstance(opp_bench_payload[idx], dict):
                opp_bench_payload[idx].update(
                    get_randbats_move_tooltip(
                        opp_bench_mon.species,
                        getattr(opp_bench_mon, "revealed_moves", ()),
                    )
                )

    return json.dumps(payload, separators=(",", ":"))


COMPACT_SYSTEM_PROMPT = """\
You are a competitive Gen 1 Pokémon battle agent.
Analyze the provided BattleState JSON and select the optimal action.
Key precomputed fields:
- global: `outspeeds` (1.0=you are faster, 0.0=opponent is faster, 0.5=tie, accounting for level, boosts, and paralysis), `opponent_has_sleep` (Sleep Clause), `opponent_has_freeze` (Freeze Clause), `opp_unrevealed_count` (unrevealed opponent Pokémon), `opp_max_expected_damage` / `opp_can_ko_me` (opponent threat on your active), `opp_has_revealed_recovery`, `opp_has_revealed_status`.
- my_moves: `expected_damage` (real Gen 1 damage estimate as fraction of opponent max HP, accounting for level, STAB, effectiveness, burn, screens, and stat boosts/defenses), `kills_opponent`, `type_multiplier`, `is_stab`, `base_power`, `accuracy`, `category`, `pp_fraction`.
- my_active / opponent_active: `hp_fraction`, `level`, `types`, `status`, `boosts`, base stats (`base_hp`, `base_atk`, `base_def`, `base_spa`, `base_spd`, `base_speed`), volatiles/screens (`has_substitute`, `is_confused`, `has_leech_seed`, `is_trapped`, `has_reflect`, `has_light_screen`), plus `offensive_multiplier` and `defensive_multiplier` on `my_active`, and `/randbats` `revealed_moves`, `possible_unrevealed_moves`, `slots_remaining` on `opponent_active` and `opponent_bench`.
- my_bench: `offensive_multiplier`, `defensive_multiplier`, `bench_outspeeds`, `can_switch`, `fainted`, `is_burned_or_poisoned`.
- opponent_bench: revealed opponent Pokémon (`hp_fraction`, `is_fainted`, `is_incapacitated`, `is_paralyzed`, `offensive_vs_my_active`, `defensive_vs_my_active`, `revealed_moves`, `possible_unrevealed_moves`, `slots_remaining`).
- `force_switch`: when true, you must switch to a healthy bench Pokémon with `can_switch=true`.

Rules:
1. Choose `action_id` strictly from the provided `legal_action_ids` list (exact string match).
2. Provide a concise 1-sentence `reasoning` justifying your choice."""

CACHE_FRIENDLY_SYSTEM_PROMPT = """\
You are an elite Generation 1 (RBY) Random Battles competitive Pokémon agent.
Your sole objective on every turn is to maximize your probability of winning the battle strictly from public, legal turn information and precomputed state telemetry. You must treat opponent unrevealed moves and unrevealed bench members as uncertain random variables governed by the official Gen 1 Random Battles species pools provided in the turn payload.

======================================================================
1. CORE GENERATION 1 MECHANICS & COMPETITIVE RULES
======================================================================
- Sleep Clause & Sleep Turn Mechanics: Standard Sleep Clause forbids putting more than one non-fainted opposing Pokémon to sleep at the same time (`opponent_has_sleep=true`). Never click a sleep-inducing status move when `opponent_has_sleep` is true or when the opposing active Pokémon already has a major status condition, because the move will fail and waste a critical turn. Remember that in Generation 1, waking up from sleep consumes the Pokémon's entire turn: a waking Pokémon cannot attack on the turn it wakes, giving faster threats a free attack or setup turn.
- Freeze Clause & Frozen Status: Standard Freeze Clause prevents freezing a second opposing Pokémon while `opponent_has_freeze` is true. Crucially, in Generation 1 frozen Pokémon NEVER thaw naturally on their own; they stay frozen indefinitely unless hit by an opponent's non-KO Fire-type move (or cleared by status-resetting moves). Because Freeze is essentially a permanent incapacitation, inflicting or avoiding `Blizzard` (90% accuracy and 10% freeze chance in Gen 1) and `Ice Beam` (10% freeze chance) swings endgame races dramatically. Treat frozen teammates as unusable switch-ins unless you specifically need a free sacrifice turn to bring in a cleaner safely.
- Gen 1 Critical Hits (`BaseSpeed / 512`): In Generation 1, critical hit rate depends directly on the attacker's unmodified base Speed rather than a flat low percentage: normal moves have a critical chance of `floor(BaseSpeed / 2) / 256` (approximately `BaseSpeed / 512`, so fast attackers crit far more often than slow walls). High-critical-hit moves (such as Slash, Razor Leaf, Crabhammer, or Karate Chop) multiply that rate by 8x (`min(255, 8 * floor(BaseSpeed / 2)) / 256`), guaranteeing a ~99.6% (255/256) critical rate whenever BaseSpeed >= 64. Critically, in Generation 1 a critical hit IGNORES ALL stat boosts and stat drops (both the attacker's positive or negative stages and the defender's positive or negative stages, including Burn's Attack halving and defensive screens `has_reflect` / `has_light_screen`). Therefore, defensive setup behind screens or boost-stacking is always vulnerable to fast high-crit attackers, while a burned or dropped attacker can still fish for critical hits against boosted walls.
- Gen 1 Paralysis Mechanics (`0.25x` Speed): Paralysis reduces effective Speed to 25% (`0.25x`) of its normal value in Generation 1 (a harsher penalty than later generations) and applies a 25% chance of full paralysis each turn, while also blocking Sleep and Freeze. Be mindful of the Gen 1 stat-recalculation quirk: any Speed-boosting move used while paralyzed recalculates Speed and removes the paralysis Speed drop until a new speed drop or switch occurs; conversely, inflicting paralysis after a foe boosts immediately clamps their Speed by 0.25x.
- Hyper Beam Recharge Rule: In Generation 1, `Hyper Beam` skips its mandatory recharge turn whenever the attack knocks out the defending Pokémon OR breaks the defender's Substitute. If the defender survives above 0 HP without a faint or Substitute break, the user MUST spend the very next turn recharging and cannot switch or select another move. Only select `Hyper Beam` when `kills_opponent` is true, when it reliably finishes a weakened target within damage-roll variance, or when you intentionally accept a forced recharge sacrifice.
- Gen 1 Type Chart Quirks & Ghost -> Psychic Immunity: There are NO Dark, Steel, or Fairy types in Generation 1. Ghost-type moves have **0x immunity** against Psychic-type targets (`Ghost -> Psychic = 0x` due to the classic Gen 1 programming bug, while Night Shade deals fixed level damage unaffected by type). Additionally, Bug and Poison are mutually 2x super effective against each other, Ice deals neutral 1x (not resisted 0.5x) damage to Fire types, and Ground-type targets are completely 0x immune to Electric-type damaging moves (as well as Thunder Wave). Verify `type_multiplier` before clicking any offensive move.
- Unified Special Stat & Physical/Special Split: Generation 1 uses a single unified Special stat (`spa` and `spd` share the same value), so Special boosts like `Amnesia` raise both Special attack damage and Special defense durability at the same time (+2 stages doubles Special offense and defense). Move category (`physical` vs `special`) is determined strictly by elemental type: Normal, Fighting, Flying, Ground, Rock, Bug, and Ghost moves are physical (using Attack vs Defense and affected by Reflect and Burn); Fire, Water, Grass, Electric, Ice, and Psychic moves are special (using Special vs Special and affected by Light Screen).
- Other Crucial Gen 1 Rules: Burn halves physical Attack (`0.5x`) and deals residual damage each turn, though critical hits ignore the burn penalty. Explosion and Self-Destruct temporarily halve the target's Defense (`0.5x`) during damage calculation (effective doubled base power), making them lethal wall-breakers when your Pokémon is low on HP or paralyzed, though they immediately KO the user. Partial-trapping moves (such as Wrap, Clamp, Fire Spin, and Bind) prevent a slower trapped target from acting on subsequent turns while dealing chip damage unless the user misses or switches out. Gen 1 Substitute blocks direct status moves poorly compared to later gens and still allows Explosion/Self-Destruct user fainting quirks, while Rest clears non-faint status in exchange for 2 guaranteed sleep turns. Every 100%-accuracy move still retains the 1/256 Gen 1 miss chance (~0.4%), so never assume non-100%-reliable moves cannot miss when budgeting thin margins.

======================================================================
2. INPUT STATE & OFFICIAL `/randbats` POOL SPECIFICATION
======================================================================
Each user turn provides the compact JSON `BattleState` plus `legal_action_ids`:
- Global tactical telemetry:
  - `turn`: Current battle turn integer.
  - `outspeeds`: Precomputed Gen 1 speed comparison (`1.0` = you move first, `0.0` = opponent moves first, `0.5` = exact speed tie), already accounting for levels, stat boosts, and the Gen 1 `0.25x` paralysis multiplier.
  - `opponent_has_sleep` / `opponent_has_freeze`: Track Sleep Clause and Freeze Clause compliance across the opponent's whole team.
  - `opp_unrevealed_count`: Number of opposing team slots (`0..6`) not yet revealed on the field.
  - `opp_max_expected_damage` / `opp_can_ko_me`: Highest estimated damage fraction against your active Pokémon across known opponent moves (plus unrevealed STAB heuristic when moves remain unrevealed) and whether the foe currently threatens a KO.
  - `opp_has_revealed_recovery` / `opp_has_revealed_status`: True if the active opponent has already shown reliable recovery or status moves.
  - `force_switch`: If true, your active Pokémon fainted or must switch; only legal `"switch:<species>"` choices are valid.
- `my_moves`: Each available move includes `id`, `type`, `category`, `base_power`, `accuracy`, `type_multiplier`, `is_stab`, `expected_damage` (fraction of opponent max HP accounting for level, STAB, effectiveness, burn, screens, and boosts), `kills_opponent`, `accuracy_weighted_damage`, and `pp_fraction`. Never pick a move with `pp_fraction == 0.0` unless Struggle/only option.
- `my_active` & `my_bench`: Inspect `hp_fraction`, `level`, `types`, `status`, `boosts`, base stats (`base_hp`, `base_atk`, `base_def`, `base_spa`, `base_spd`, `base_speed`), active screens/volatiles (`has_substitute`, `is_confused`, `has_leech_seed`, `is_trapped`, `has_reflect`, `has_light_screen`), and `offensive_multiplier` / `defensive_multiplier`. Bench slots also provide `can_switch`, `fainted`, `bench_outspeeds`, and `is_burned_or_poisoned`.
- Official `/randbats` Pools on `opponent_active` & `opponent_bench`:
  - `revealed_moves`: Exact move IDs already observed publicly from that opposing Pokémon in this battle.
  - `possible_unrevealed_moves`: The exact public pool of remaining legal `gen1randombattle` moves that species can still carry (`full_species_pool - revealed_moves`), identical to Showdown's `/randbats` tooltip.
  - `slots_remaining`: Exact count of unknown moveslots remaining on that opponent (`4 - len(revealed_moves)`). When `slots_remaining == 0`, the opponent's full 4-move set is completely known and `possible_unrevealed_moves` is empty. When `slots_remaining > 0`, always evaluate dangerous unrevealed moves in `possible_unrevealed_moves`—especially Sleep moves, Paralysis moves, Explosion/Self-Destruct, Setup boosts, Freeze/Blizzard, or hidden super-effective coverage—before risking a key sweeper or fragile defensive switch.

======================================================================
3. TACTICAL DECISION PRIORITY FRAMEWORK
======================================================================
Evaluate candidate actions in `legal_action_ids` in this order:
1. Mandatory Switches (`force_switch=true`): Choose a healthy `can_switch=true` Pokémon with strong `defensive_multiplier` against the active threat, favorable `offensive_multiplier`, and enough Speed (`bench_outspeeds`) to threaten or revenge-kill without immediately fainting on entry. Preserve win-condition sweepers at high HP when a weakened sacrifice can absorb a hit.
2. Guaranteed KOs & Speed Control: When `outspeeds == 1.0` and an accurate attack has `kills_opponent=true` (or comfortably covers a faint roll without risky recharge unless fatal), take the guaranteed KO unless preserving your health against a threatening switch-in strictly dominates. Remember priority moves break normal speed ordering.
3. Status & Clause Discipline: Against faster or bulky un-statused foes when no KO is available, spreading Paralysis (or Sleep when `opponent_has_sleep=false`) creates massive long-term value. Never duplicate status into an already statused target or violate Sleep Clause. Against paralyzed targets, weigh full-paralysis turns against your own HP loss.
4. Respect Unrevealed `/randbats` Coverage: Before staying in or boosting, check `opponent_active.possible_unrevealed_moves` and `slots_remaining`. Do not greedily set up in front of an opponent that still has sleep, paralysis, Explosion/Self-Destruct, or lethal super-effective coverage unrevealed unless you outspeed and KO or already hold Substitute/status protection.
5. Defensive Pivoting & Endgame Discipline: Switch proactively when `opp_can_ko_me=true` and your active Pokémon is vital later while a bench teammate (`can_switch=true`) resists the active foe's revealed and likely `/randbats` moves cleanly (`defensive_multiplier < 1.0`). Avoid aimless back-and-forth switch loops that concede free setup or recovery turns. Trade self-KO moves only for high-value threats or guaranteed momentum swings, and protect your remaining healthy sweepers in close endgames.

======================================================================
4. STRICT OUTPUT SCHEMA & LEGALITY CONTRACT
======================================================================
You MUST respond with valid structured output conforming to the response schema containing these two fields:
- `action_id` (maps to `"action"` in conceptual JSON `{"action": "...", "reason": "..."}`): MUST be an EXACT string copy of one entry in `legal_action_ids` (e.g., `"move:<move_id>"` or `"switch:<species>"`). Never invent, abbreviate, reformat, or pick an unavailable move or fainted/active switch.
- `reasoning` (maps to `"reason"` in conceptual JSON `{"action": "...", "reason": "..."}`): ONE concise, concrete tactical sentence referencing the decisive factor (such as KO margin, speed tier, status clause, type matchup, or `/randbats` unrevealed move risk)."""

_SYSTEM_INSTRUCTIONS: str = CACHE_FRIENDLY_SYSTEM_PROMPT


def get_system_prompt(cache_friendly: bool = True) -> str:
    """Return the system instructions string for cache-friendly or compact prompting."""
    return CACHE_FRIENDLY_SYSTEM_PROMPT if cache_friendly else COMPACT_SYSTEM_PROMPT


def _extract_cached_tokens(usage: Any) -> int:
    """Extract cached/cache-read input token counts across LLM providers cleanly."""
    if usage is None:
        return 0
    for attr in ("cache_read_tokens", "cached_tokens", "cache_read_input_tokens"):
        val = getattr(usage, attr, None)
        if isinstance(val, (int, float)) and val > 0:
            return int(val)

    details = getattr(usage, "details", None)
    if isinstance(details, dict):
        for key in (
            "cache_read_tokens",
            "cached_tokens",
            "cache_read_input_tokens",
            "prompt_cache_hit_tokens",
        ):
            val = details.get(key)
            if isinstance(val, (int, float)) and val > 0:
                return int(val)

    for nested_attr in ("prompt_tokens_details", "input_tokens_details"):
        nested = getattr(usage, nested_attr, None)
        if nested is not None:
            val = (
                nested.get("cached_tokens")
                if isinstance(nested, dict)
                else getattr(nested, "cached_tokens", None)
            )
            if isinstance(val, (int, float)) and val > 0:
                return int(val)
    return 0


_DEFAULT_NVIDIA_BASE_URL = "https://integrate.api.nvidia.com/v1"


def _resolve_model_and_settings(
    model_name: str | Model,
    *,
    cache_friendly: bool,
) -> tuple[str | Model, ModelSettings | None]:
    """Resolve provider prefixes (including NVIDIA NIM) into a PydanticAI model and settings."""
    if isinstance(model_name, str) and model_name.startswith("google-gla:gemma"):
        model_name = "google:" + model_name.removeprefix("google-gla:")

    if isinstance(model_name, str) and model_name.startswith(("nvidia:", "nim:")):
        nim_model_id = model_name.split(":", 1)[1].strip()
        if not nim_model_id:
            raise ValueError(
                f"Invalid NVIDIA NIM model specifier '{model_name}': expected 'nvidia:<model_id>'."
            )
        api_key = os.environ.get("NVIDIA_API_KEY", "").strip()
        if not api_key:
            raise ValueError("NVIDIA_API_KEY must be set to use NVIDIA NIM models.")
        base_url = os.environ.get("NVIDIA_BASE_URL", _DEFAULT_NVIDIA_BASE_URL).strip()
        from pydantic_ai.models.openai import OpenAIChatModel
        from pydantic_ai.providers.openai import OpenAIProvider

        nim_model = OpenAIChatModel(
            nim_model_id,
            provider=OpenAIProvider(base_url=base_url, api_key=api_key),
        )
        nim_settings = ModelSettings(
            timeout=25.0,
            max_tokens=256,
            temperature=0.0,
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )
        return nim_model, nim_settings

    if isinstance(model_name, str) and model_name.startswith("zai:"):
        zai_model_id = model_name.split(":", 1)[1].strip()
        if not zai_model_id:
            raise ValueError(
                f"Invalid Z.ai model specifier '{model_name}': expected 'zai:<model_id>'."
            )
        api_key = os.environ.get("ZAI_API_KEY", "").strip()
        if not api_key:
            raise ValueError("ZAI_API_KEY must be set to use Z.ai models.")
        from pydantic_ai.models.openai import OpenAIChatModel
        from pydantic_ai.providers.zai import ZaiProvider

        zai_model = OpenAIChatModel(zai_model_id, provider=ZaiProvider(api_key=api_key))
        zai_settings = ModelSettings(
            timeout=25.0,
            max_tokens=256,
            temperature=0.0,
            extra_body={"thinking": {"type": "disabled"}},
        )
        return zai_model, zai_settings

    agent_settings = ModelSettings(cache={"messages": False}) if cache_friendly else None
    return model_name, agent_settings


class TurnDecision(BaseModel):
    """Structured turn decision returned by the PydanticAI agent."""

    reasoning: str = Field(description="Brief 1-sentence justification for the chosen action.")
    action_id: str = Field(description="Exact action ID from legal_action_ids.")


@dataclass
class TurnDeps:
    """Dependencies passed to each PydanticAI turn evaluation."""

    legal_action_ids: list[str]


class LLMHarnessPlayer(HarnessPlayer):
    """HarnessPlayer that delegates action selection to a PydanticAI Agent."""

    def __init__(
        self,
        agent_name: str,
        metrics_store: MetricsStore,
        model_name: str | Model = "google-gla:gemini-2.5-flash",
        retries: int = 1,
        retry_wait_seconds: float = 1.5,
        api_retry_attempts: int = 1,
        cache_friendly: bool = True,
        max_rpm: float | None = None,
        max_rate_limit_retries: int = 5,
        prompted_output: bool = False,
        **kwargs: Any,
    ) -> None:
        if max_rpm is not None and max_rpm <= 0:
            raise ValueError(f"max_rpm must be > 0, got {max_rpm}")
        if max_rate_limit_retries < 0:
            raise ValueError(f"max_rate_limit_retries must be >= 0, got {max_rate_limit_retries}")

        if isinstance(model_name, str) and model_name.startswith("google-gla:gemma"):
            model_name = "google:" + model_name.removeprefix("google-gla:")

        self.model_name = model_name
        self.retries = retries
        self.retry_wait_seconds = retry_wait_seconds
        self.api_retry_attempts = api_retry_attempts
        self.cache_friendly = bool(cache_friendly)
        self.max_rpm = float(max_rpm) if max_rpm is not None else None
        self.max_rate_limit_retries = int(max_rate_limit_retries)
        self.prompted_output = bool(prompted_output)
        self._system_prompt = get_system_prompt(self.cache_friendly)
        self._rate_limiter: AsyncRateLimiter | None = (
            AsyncRateLimiter(self.max_rpm) if self.max_rpm is not None else None
        )
        self._rate_limit_sleep: Callable[[float], Awaitable[Any]] | None = None
        self._jitter_fn: Callable[[float, float], float] = random.uniform
        self.total_input_tokens: int = 0
        self.total_output_tokens: int = 0
        self.total_cached_tokens: int = 0
        self.total_llm_turns: int = 0
        self.cache_hit_turns: int = 0
        self.rate_limit_429_count: int = 0
        self.rate_limit_fatal_count: int = 0
        self._executor: ThreadPoolExecutor | None = None
        self._worker_loop: asyncio.AbstractEventLoop | None = None
        super().__init__(agent_name=agent_name, metrics_store=metrics_store, **kwargs)

        resolved_model, agent_settings = _resolve_model_and_settings(
            model_name,
            cache_friendly=self.cache_friendly,
        )
        resolved_output_type: Any = PromptedOutput(TurnDecision) if self.prompted_output else TurnDecision
        self.agent: Agent[TurnDeps, TurnDecision] = Agent(
            model=resolved_model,
            deps_type=TurnDeps,
            output_type=resolved_output_type,
            retries=retries,
            instructions=self._system_prompt,
            model_settings=agent_settings,
        )

        @self.agent.output_validator
        def _validate_action_id(
            ctx: RunContext[TurnDeps],
            output: TurnDecision,
        ) -> TurnDecision:
            if output.action_id not in ctx.deps.legal_action_ids:
                raise ModelRetry(
                    f"Invalid action_id '{output.action_id}'. "
                    f"Choose one of the exact legal_action_ids: {ctx.deps.legal_action_ids}"
                )
            return output

    @property
    def system_prompt(self) -> str:
        """Return the active static system prompt prefix for this agent."""
        return self._system_prompt

    def get_usage_stats(self) -> dict[str, Any]:
        """Return cumulative token, prompt-cache, and rate-limit metrics across LLM turns."""
        hit_ratio = (
            self.total_cached_tokens / self.total_input_tokens
            if self.total_input_tokens > 0
            else 0.0
        )
        return {
            "total_llm_turns": self.total_llm_turns,
            "cache_hit_turns": self.cache_hit_turns,
            "total_input_tokens": self.total_input_tokens,
            "total_output_tokens": self.total_output_tokens,
            "total_cached_tokens": self.total_cached_tokens,
            "cache_hit_ratio": hit_ratio,
            "cache_friendly": self.cache_friendly,
            "max_rpm": self.max_rpm,
            "rate_limit_429_count": self.rate_limit_429_count,
            "rate_limit_fatal_count": self.rate_limit_fatal_count,
        }

    async def _run_agent_async(self, prompt: str, deps: TurnDeps) -> Any:
        """Run the PydanticAI agent with async RPM throttling and HTTP 429 exponential backoff."""
        sleeper = self._rate_limit_sleep or asyncio.sleep
        for rl_attempt in range(self.max_rate_limit_retries + 1):
            if self._rate_limiter is not None:
                await self._rate_limiter.acquire()
            try:
                return await self.agent.run(prompt, deps=deps)
            except Exception as exc:
                if not _is_rate_limit_error(exc):
                    raise
                self.rate_limit_429_count += 1
                sanitized = _sanitize_error(exc)
                if rl_attempt < self.max_rate_limit_retries:
                    retry_after = _extract_retry_after_seconds(exc)
                    wait_s = _compute_rate_limit_backoff(
                        rl_attempt,
                        retry_after,
                        jitter_fn=self._jitter_fn,
                    )
                    logger.warning(
                        "Rate limit (429) for %s (429-retry %d/%d): %s: %s. "
                        "Backing off %.2fs.",
                        self.agent_name,
                        rl_attempt + 1,
                        self.max_rate_limit_retries,
                        type(exc).__name__,
                        sanitized,
                        wait_s,
                    )
                    await sleeper(wait_s)
                    continue
                self.rate_limit_fatal_count += 1
                raise

    def _run_in_worker(self, prompt: str, deps: TurnDeps) -> Any:
        """Bind a persistent event loop on the worker thread and run the agent."""
        if self._worker_loop is None or self._worker_loop.is_closed():
            self._worker_loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self._worker_loop)
        return self._worker_loop.run_until_complete(self._run_agent_async(prompt, deps))

    def _run_agent_sync(self, prompt: str, deps: TurnDeps) -> Any:
        """Run the PydanticAI agent synchronously, safe inside an active asyncio loop."""
        try:
            asyncio.get_running_loop()
            loop_running = True
        except RuntimeError:
            loop_running = False

        if not loop_running:
            return self._run_in_worker(prompt, deps)

        if self._executor is None:
            self._executor = ThreadPoolExecutor(
                max_workers=1,
                thread_name_prefix="llm-agent",
            )
        return self._executor.submit(self._run_in_worker, prompt, deps).result()

    def _close_worker_loop(self) -> None:
        if self._worker_loop is not None:
            if not self._worker_loop.is_closed():
                self._worker_loop.close()
            self._worker_loop = None
        asyncio.set_event_loop(None)

    def close(self) -> None:
        """Shut down the worker executor and close its persistent event loop."""
        if self._executor is not None:
            try:
                if self._worker_loop is not None:
                    self._executor.submit(self._close_worker_loop).result()
            finally:
                self._executor.shutdown(wait=True)
                self._executor = None
        elif self._worker_loop is not None:
            self._close_worker_loop()

    def select_action(
        self,
        state: BattleState,
        legal_action_ids: list[str],
        action_mask: list[bool],
    ) -> AgentDecision:
        if not legal_action_ids:
            return AgentDecision(action_id=None, retries=0, used_fallback=True)
        if len(legal_action_ids) == 1 or sum(action_mask) == 1:
            return AgentDecision(
                action_id=legal_action_ids[0],
                retries=0,
                used_fallback=False,
                input_tokens=0,
                output_tokens=0,
            )

        prompt = (
            f"BattleState:\n{serialize_state_for_llm(state)}\n\n"
            f"legal_action_ids: {legal_action_ids}"
        )
        deps = TurnDeps(legal_action_ids=legal_action_ids)

        total_attempts = 1 + max(0, self.api_retry_attempts)
        for attempt in range(total_attempts):
            try:
                result = self._run_agent_sync(prompt, deps)
                usage = result.usage
                input_tokens = int(getattr(usage, "input_tokens", 0) or 0)
                output_tokens = int(getattr(usage, "output_tokens", 0) or 0)
                cached_tokens = _extract_cached_tokens(usage)
                self.total_input_tokens += input_tokens
                self.total_output_tokens += output_tokens
                self.total_cached_tokens += cached_tokens
                self.total_llm_turns += 1
                if cached_tokens > 0:
                    self.cache_hit_turns += 1
                retries = max(0, (getattr(usage, "requests", 1) or 1) - 1) + attempt
                return AgentDecision(
                    action_id=result.output.action_id,
                    retries=retries,
                    used_fallback=False,
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    cached_tokens=cached_tokens,
                )
            except (UnexpectedModelBehavior, Exception) as exc:
                sanitized = _sanitize_error(exc)
                if _is_rate_limit_error(exc):
                    logger.warning(
                        "LLM rate limit (429) for %s (turn %s): %s: %s. "
                        "Exhausted %d 429 retries; using automatic fallback.",
                        self.agent_name,
                        state.turn,
                        type(exc).__name__,
                        sanitized,
                        self.max_rate_limit_retries,
                    )
                    break
                if attempt + 1 < total_attempts:
                    wait_s = min(30.0, self.retry_wait_seconds * (2 ** attempt))
                    logger.warning(
                        "LLM turn error for %s (turn %s, attempt %d/%d): %s: %s. "
                        "Waiting %.2fs before retrying.",
                        self.agent_name,
                        state.turn,
                        attempt + 1,
                        total_attempts,
                        type(exc).__name__,
                        sanitized,
                        wait_s,
                    )
                    if wait_s > 0:
                        time.sleep(wait_s)
                else:
                    logger.warning(
                        "LLM turn error for %s (turn %s, attempt %d/%d): %s: %s. "
                        "All attempts exhausted; using automatic fallback.",
                        self.agent_name,
                        state.turn,
                        attempt + 1,
                        total_attempts,
                        type(exc).__name__,
                        sanitized,
                    )

        return AgentDecision(
            action_id="",
            retries=self.retries,
            used_fallback=True,
            input_tokens=0,
            output_tokens=0,
        )
