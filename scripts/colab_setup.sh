#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

SHOWDOWN_SHARDS="${SHOWDOWN_SHARDS:-4}"
SHOWDOWN_BASE_PORT="${SHOWDOWN_BASE_PORT:-8001}"

if ! [[ "$SHOWDOWN_SHARDS" =~ ^[1-9][0-9]*$ ]]; then
  echo "ERROR: SHOWDOWN_SHARDS must be a positive integer, got '$SHOWDOWN_SHARDS'." >&2
  exit 1
fi
if ! [[ "$SHOWDOWN_BASE_PORT" =~ ^[1-9][0-9]*$ ]] || [[ "$SHOWDOWN_BASE_PORT" -gt 65535 ]]; then
  echo "ERROR: SHOWDOWN_BASE_PORT must be a valid TCP port (1..65535), got '$SHOWDOWN_BASE_PORT'." >&2
  exit 1
fi
if [[ $((SHOWDOWN_BASE_PORT + SHOWDOWN_SHARDS - 1)) -gt 65535 ]]; then
  echo "ERROR: Shard port range exceeds 65535." >&2
  exit 1
fi

echo "=== [colab_setup] Checking CUDA GPU via nvidia-smi ==="
if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "ERROR: nvidia-smi not found. A CUDA GPU runtime is required." >&2
  exit 1
fi
nvidia-smi

echo "=== [colab_setup] Ensuring uv is installed ==="
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi
export PATH="$HOME/.local/bin:$PATH"
uv --version

echo "=== [colab_setup] Syncing Python dependencies with uv ==="
uv sync

echo "=== [colab_setup] Verifying PyTorch CUDA availability ==="
uv run python -c "import torch; assert torch.cuda.is_available(), 'CUDA GPU not available'; print(f'CUDA OK: {torch.cuda.get_device_name(0)} ({torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB VRAM)')"

echo "=== [colab_setup] Ensuring Node.js >= 22 ==="
NEED_NODE=1
if command -v node >/dev/null 2>&1; then
  NODE_MAJOR="$(node -v | sed -E 's/^v([0-9]+).*/\1/')"
  if [[ "$NODE_MAJOR" -ge 22 ]]; then
    NEED_NODE=0
  fi
fi
if [[ "$NEED_NODE" -eq 1 ]]; then
  echo "Installing Node.js 22..."
  NODE_VER="v22.14.0"
  ARCH="$(uname -m)"
  case "$ARCH" in
    x86_64) NODE_ARCH="x64" ;;
    aarch64|arm64) NODE_ARCH="arm64" ;;
    *) echo "ERROR: Unsupported architecture for Node.js binary: $ARCH" >&2; exit 1 ;;
  esac
  NODE_TAR="node-${NODE_VER}-linux-${NODE_ARCH}.tar.xz"
  curl -fsSL "https://nodejs.org/dist/${NODE_VER}/${NODE_TAR}" -o "/tmp/${NODE_TAR}"
  tar -xJf "/tmp/${NODE_TAR}" -C /usr/local --strip-components=1
  rm -f "/tmp/${NODE_TAR}"
fi
node -v

SHOWDOWN_DIR="${SHOWDOWN_DIR:-/tmp/pokemon-showdown}"
echo "=== [colab_setup] Setting up Pokemon Showdown in ${SHOWDOWN_DIR} ==="
if [[ -d "${SHOWDOWN_DIR}/.git" ]]; then
  git -C "$SHOWDOWN_DIR" pull --ff-only
else
  git clone --depth 1 https://github.com/smogon/pokemon-showdown.git "$SHOWDOWN_DIR"
fi

pushd "$SHOWDOWN_DIR" >/dev/null
npm install --no-audit --no-fund
if [[ ! -f config/config.js ]]; then
  cp config/config-example.js config/config.js
fi
SHOWDOWN_BASE_PORT="$SHOWDOWN_BASE_PORT" node -e '
const fs = require("fs");
const basePort = Number(process.env.SHOWDOWN_BASE_PORT || "8001");
let cfg = fs.readFileSync("config/config.js", "utf8");
if (/^\s*exports\.nothrottle\s*=/m.test(cfg)) {
  cfg = cfg.replace(/^\s*exports\.nothrottle\s*=.*$/m, "exports.nothrottle = true;");
} else {
  cfg += "\nexports.nothrottle = true;\n";
}
if (/^\s*exports\.port\s*=/m.test(cfg)) {
  cfg = cfg.replace(/^\s*exports\.port\s*=.*$/m, `exports.port = ${basePort};`);
} else {
  cfg += `\nexports.port = ${basePort};\n`;
}
if (/^\s*exports\.repl\s*=/m.test(cfg)) {
  cfg = cfg.replace(/^\s*exports\.repl\s*=.*$/m, "exports.repl = false;");
} else {
  cfg += "\nexports.repl = false;\n";
}
fs.writeFileSync("config/config.js", cfg, "utf8");
'

echo "=== [colab_setup] Building Pokemon Showdown once before launching shards ==="
node build

is_port_listening() {
  local port="$1"
  python3 - "$port" <<'PY'
import socket, sys
port = int(sys.argv[1])
s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
s.settimeout(1.0)
try:
    s.connect(("127.0.0.1", port))
    sys.exit(0)
except OSError:
    sys.exit(1)
finally:
    s.close()
PY
}

PORTS=()
LAUNCHED_PORTS=()
LAUNCHED_PIDS=()

for ((i = 0; i < SHOWDOWN_SHARDS; i++)); do
  PORT=$((SHOWDOWN_BASE_PORT + i))
  PORTS+=("$PORT")
  LOG_FILE="/tmp/showdown_${PORT}.log"
  PID_FILE="/tmp/showdown_${PORT}.pid"

  if is_port_listening "$PORT"; then
    echo "Pokemon Showdown shard already listening on 127.0.0.1:${PORT}."
  else
    echo "Launching Pokemon Showdown shard on port ${PORT} (log: ${LOG_FILE})..."
    nohup node pokemon-showdown start --skip-build "$PORT" --no-security > "$LOG_FILE" 2>&1 &
    SHARD_PID=$!
    echo "$SHARD_PID" > "$PID_FILE"
    LAUNCHED_PORTS+=("$PORT")
    LAUNCHED_PIDS+=("$SHARD_PID")
  fi
done

if [[ "${#LAUNCHED_PORTS[@]}" -gt 0 ]]; then
  MAX_WAIT=60
  DEADLINE=$((SECONDS + MAX_WAIT))
  while true; do
    ALL_READY=1
    for idx in "${!LAUNCHED_PORTS[@]}"; do
      PORT="${LAUNCHED_PORTS[$idx]}"
      PID="${LAUNCHED_PIDS[$idx]}"
      LOG_FILE="/tmp/showdown_${PORT}.log"
      if ! is_port_listening "$PORT"; then
        ALL_READY=0
        if ! kill -0 "$PID" 2>/dev/null; then
          echo "ERROR: Pokemon Showdown shard on port ${PORT} (PID ${PID}) exited prematurely." >&2
          tail -n 40 "$LOG_FILE" >&2 || true
          exit 1
        fi
      fi
    done
    if [[ "$ALL_READY" -eq 1 ]]; then
      break
    fi
    if [[ "$SECONDS" -ge "$DEADLINE" ]]; then
      echo "ERROR: Timed out after ${MAX_WAIT}s waiting for Showdown shards." >&2
      for idx in "${!LAUNCHED_PORTS[@]}"; do
        PORT="${LAUNCHED_PORTS[$idx]}"
        LOG_FILE="/tmp/showdown_${PORT}.log"
        if ! is_port_listening "$PORT"; then
          echo "--- Shard port ${PORT} not listening; log tail (${LOG_FILE}) ---" >&2
          tail -n 40 "$LOG_FILE" >&2 || true
        fi
      done
      exit 1
    fi
    sleep 1
  done
fi

for PORT in "${PORTS[@]}"; do
  if ! is_port_listening "$PORT"; then
    echo "ERROR: Expected Showdown shard on 127.0.0.1:${PORT} is not listening." >&2
    exit 1
  fi
done
popd >/dev/null

SHOWDOWN_PORTS="$(IFS=,; echo "${PORTS[*]}")"

echo "=== [colab_setup] System Summary ==="
echo "CPU cores (nproc): $(nproc)"
free -h
echo "Showdown shards (${SHOWDOWN_SHARDS}) ready on: ${SHOWDOWN_PORTS}"
echo "--showdown-ports ${SHOWDOWN_PORTS}"
