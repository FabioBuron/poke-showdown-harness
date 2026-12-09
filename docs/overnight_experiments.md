# Overnight Goal Experiment Journal (`exp/overnight-goal`)

## Objective & Success Criteria
Candidate must outperform current champion `models/nn_trans_medium_v2.pt` (1740.4 Elo; 81% vs `heuristic`) on `gen1randombattle` across **all 5** strict conditions:
1. Direct head-to-head vs `models/nn_trans_medium_v2.pt`: **>= 57.0%** over **300 games**
2. Direct head-to-head vs `models/nn_trans_tiny.pt`: **>= 57.0%** over **300 games**
3. Ceiling vs `heuristic`: **>= 84.0%** over **200 games**
4. Official Elo tournament (`scripts/elo_tournament.py`, >= 150 games/pair, anchor `heuristic=1500`): **>= +45 Elo** above `nn_trans_medium_v2.pt`
5. Local CPU inference latency: **<= 15 ms/turn** (`0` fallbacks)

## Reference Baseline & Compute Budget
- **Reference Champion**: `models/nn_trans_medium_v2.pt` (v3, `233`-dim, 479,747 params, 1740.4 Elo, 81.0% vs `heuristic`)
- **Baseline Single-Shard Throughput**: `7.4 min / 1,000 eps`
- **Colab Runtime**: Colab Pro GPU L4 + High-RAM (`poke-l4-goal`)
- **Budget**:
  - Initial Balance: `162.28 CU`
  - Hard Cap: `50.0 CU` max spend (Target: `40.0 CU`, Balance Floor: `>= 110.0 CU`)
  - Max Wall-Clock: `8h` (Start: `2026-12-10 00:16 CET`)

## Environment & Throughput Notes
- *(Pending Phase 1 probe)*

## Experiment Log

| ID | Hypothesis | Concrete Change | Est. CU | Throughput (min/1k eps) | vs `medium_v2` | vs `heuristic` | Decision |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
