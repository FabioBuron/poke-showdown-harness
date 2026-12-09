#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"
export PATH="$HOME/.local/bin:$PATH"

STAGE="all"
CLI_BACKUP_DIR=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --stage)
      if [[ $# -lt 2 ]]; then
        echo "ERROR: --stage requires an argument (all|medium|large|elo)." >&2
        exit 2
      fi
      STAGE="$2"
      shift 2
      ;;
    --backup-dir)
      if [[ $# -lt 2 ]]; then
        echo "ERROR: --backup-dir requires a directory path." >&2
        exit 2
      fi
      CLI_BACKUP_DIR="$2"
      shift 2
      ;;
    *)
      echo "ERROR: Unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

case "$STAGE" in
  all|medium|large|elo) ;;
  *)
    echo "ERROR: Invalid --stage '$STAGE' (expected all|medium|large|elo)." >&2
    exit 2
    ;;
esac

if [[ -n "$CLI_BACKUP_DIR" ]]; then
  BACKUP_DIR="$CLI_BACKUP_DIR"
elif [[ -n "${BACKUP_DIR:-}" ]]; then
  BACKUP_DIR="$BACKUP_DIR"
elif [[ -d "/content/drive/MyDrive" ]]; then
  BACKUP_DIR="/content/drive/MyDrive/poke_harness_artifacts"
else
  BACKUP_DIR="./colab_artifacts"
fi
mkdir -p "$BACKUP_DIR"

NPROC="$(nproc)"
if [[ "$NPROC" -ge 8 ]]; then
  MAX_CONC=16
elif [[ "$NPROC" -ge 4 ]]; then
  MAX_CONC=12
else
  MAX_CONC=8
fi

export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export SHOWDOWN_PORT=8001

echo "=== [run_colab_pipeline] Stage=$STAGE | MAX_CONC=$MAX_CONC (nproc=$NPROC) | BACKUP_DIR=$BACKUP_DIR ==="

echo "=== [run_colab_pipeline] Verifying CUDA GPU ==="
uv run python -c "import torch; assert torch.cuda.is_available(), 'CUDA GPU not available'; print(f'CUDA OK: {torch.cuda.get_device_name(0)}')"

echo "=== [run_colab_pipeline] Verifying local Showdown on 127.0.0.1:8001 ==="
uv run python -c "
import socket
s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
s.settimeout(2.0)
try:
    s.connect(('127.0.0.1', 8001))
finally:
    s.close()
print('Showdown 127.0.0.1:8001 reachable.')
"

backup_file() {
  local src="$1"
  if [[ ! -f "$src" ]]; then
    echo "WARNING: backup_file skipped missing file: $src" >&2
    return 0
  fi
  mkdir -p "$BACKUP_DIR"
  local base
  base="$(basename "$src")"
  local tmp="${BACKUP_DIR}/.${base}.$$.tmp"
  cp -p "$src" "$tmp"
  mv -f "$tmp" "${BACKUP_DIR}/${base}"
  echo "Backed up $src -> ${BACKUP_DIR}/${base}"
}

run_stage_medium() {
  echo "=== [Stage: medium] Ensemble KL Distillation + 50k PFSP Self-Play ==="
  if [[ ! -f "models/nn_trans_medium_v2_distill.pt" ]]; then
    uv run python scripts/pretrain_bc.py \
      --arch transformer \
      --teacher nn:models/nn_trans_tiny.pt,nn:models/nn_trans_medium.pt \
      --heuristic-mix 0.20 \
      --privileged-critic \
      --episodes 2500 \
      --max-concurrent "$MAX_CONC" \
      --hidden-dim 128 \
      --n-heads 4 \
      --n-layers 2 \
      --epochs 18 \
      --batch-size 512 \
      --lr 1e-3 \
      --distill-temp 1.10 \
      --device cuda \
      --save-path models/nn_trans_medium_v2_distill.pt \
      --backup-dir "$BACKUP_DIR"
  else
    echo "Skipping medium distillation (models/nn_trans_medium_v2_distill.pt already exists)."
  fi

  local init_med="models/nn_trans_medium_v2_distill.pt"
  if [[ -f "models/nn_trans_medium_v2.pt" ]]; then
    init_med="models/nn_trans_medium_v2.pt"
  fi
  echo "Initializing medium PPO from: $init_med"

  uv run python scripts/train_ppo.py \
    --init-from "$init_med" \
    --opponent selfplay \
    --selfplay-deterministic \
    --seed-pool models/nn_trans_tiny.pt models/nn_trans_medium.pt models/nn_medium_sp2.pt \
    --pool-mode pfsp \
    --pfsp-power 2.0 \
    --pbrs-start 0.4 \
    --pbrs-end 0.0 \
    --episodes 50000 \
    --max-concurrent "$MAX_CONC" \
    --selfplay-chunk 100 \
    --anchor-prob 0.12 \
    --snapshot-every 2000 \
    --pool-size 18 \
    --latest-prob 0.45 \
    --rollout-steps 4096 \
    --batch-size 512 \
    --epochs 4 \
    --entropy-coef 0.0025 \
    --lr 5e-5 \
    --min-lr 4e-6 \
    --device cuda \
    --save-every 2500 \
    --save-path models/nn_trans_medium_v2.pt \
    --backup-dir "$BACKUP_DIR"

  uv run python scripts/benchmark.py \
    --model nn:models/nn_trans_medium_v2.pt \
    --agent-name nn_trans_medium_v2 \
    --opponent heuristic \
    --games 200 \
    --db data/benchmark.duckdb

  uv run python scripts/benchmark.py \
    --model nn:models/nn_trans_medium_v2.pt \
    --agent-name nn_trans_medium_v2 \
    --opponent nn:models/nn_trans_tiny.pt \
    --games 200 \
    --db data/benchmark.duckdb

  backup_file "data/benchmark.duckdb"
}

run_stage_large() {
  echo "=== [Stage: large] Ensemble KL Distillation + 50k PFSP Self-Play ==="
  if [[ ! -f "models/nn_trans_large_distill.pt" ]]; then
    uv run python scripts/pretrain_bc.py \
      --arch transformer \
      --teacher nn:models/nn_trans_medium_v2.pt,nn:models/nn_trans_tiny.pt \
      --heuristic-mix 0.20 \
      --privileged-critic \
      --episodes 3000 \
      --max-concurrent "$MAX_CONC" \
      --hidden-dim 256 \
      --n-heads 8 \
      --n-layers 3 \
      --epochs 20 \
      --batch-size 512 \
      --lr 8e-4 \
      --distill-temp 1.10 \
      --device cuda \
      --save-path models/nn_trans_large_distill.pt \
      --backup-dir "$BACKUP_DIR"
  else
    echo "Skipping large distillation (models/nn_trans_large_distill.pt already exists)."
  fi

  local init_large="models/nn_trans_large_distill.pt"
  if [[ -f "models/nn_trans_large.pt" ]]; then
    init_large="models/nn_trans_large.pt"
  fi
  echo "Initializing large PPO from: $init_large"

  uv run python scripts/train_ppo.py \
    --init-from "$init_large" \
    --opponent selfplay \
    --selfplay-deterministic \
    --seed-pool models/nn_trans_medium_v2.pt models/nn_trans_tiny.pt models/nn_trans_medium.pt models/nn_medium_sp2.pt \
    --pool-mode pfsp \
    --pfsp-power 2.0 \
    --pbrs-start 0.4 \
    --pbrs-end 0.0 \
    --episodes 50000 \
    --max-concurrent "$MAX_CONC" \
    --selfplay-chunk 100 \
    --anchor-prob 0.12 \
    --snapshot-every 2000 \
    --pool-size 18 \
    --latest-prob 0.45 \
    --rollout-steps 4096 \
    --batch-size 512 \
    --epochs 4 \
    --entropy-coef 0.002 \
    --lr 3.5e-5 \
    --min-lr 4e-6 \
    --device cuda \
    --save-every 2500 \
    --save-path models/nn_trans_large.pt \
    --backup-dir "$BACKUP_DIR"

  uv run python scripts/benchmark.py \
    --model nn:models/nn_trans_large.pt \
    --agent-name nn_trans_large \
    --opponent heuristic \
    --games 200 \
    --db data/benchmark.duckdb

  uv run python scripts/benchmark.py \
    --model nn:models/nn_trans_large.pt \
    --agent-name nn_trans_large \
    --opponent nn:models/nn_trans_medium_v2.pt \
    --games 200 \
    --db data/benchmark.duckdb

  backup_file "data/benchmark.duckdb"
}

run_stage_elo() {
  echo "=== [Stage: elo] 7-Agent Elo Tournament (150 games/pair) ==="
  uv run python scripts/elo_tournament.py \
    --agents random heuristic nn:models/nn_medium_sp2.pt nn:models/nn_trans_tiny.pt nn:models/nn_trans_medium.pt nn:models/nn_trans_medium_v2.pt nn:models/nn_trans_large.pt \
    --games-per-pair 150 \
    --max-concurrent "$MAX_CONC" \
    --anchor heuristic \
    --anchor-elo 1500 \
    --out data/elo_tournament_v3_full.json

  backup_file "data/elo_tournament_v3_full.json"
}

case "$STAGE" in
  all)
    run_stage_medium
    run_stage_large
    run_stage_elo
    ;;
  medium)
    run_stage_medium
    ;;
  large)
    run_stage_large
    ;;
  elo)
    run_stage_elo
    ;;
esac

echo "=== [run_colab_pipeline] Stage '$STAGE' complete. ==="
