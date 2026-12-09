#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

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
node -e '
const fs = require("fs");
let cfg = fs.readFileSync("config/config.js", "utf8");
if (/^\s*exports\.nothrottle\s*=/m.test(cfg)) {
  cfg = cfg.replace(/^\s*exports\.nothrottle\s*=.*$/m, "exports.nothrottle = true;");
} else {
  cfg += "\nexports.nothrottle = true;\n";
}
if (/^\s*exports\.port\s*=/m.test(cfg)) {
  cfg = cfg.replace(/^\s*exports\.port\s*=.*$/m, "exports.port = 8001;");
} else {
  cfg += "\nexports.port = 8001;\n";
}
fs.writeFileSync("config/config.js", cfg, "utf8");
'

is_port_listening() {
  python3 -c '
import socket, sys
s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
s.settimeout(1.0)
try:
    s.connect(("127.0.0.1", 8001))
    sys.exit(0)
except OSError:
    sys.exit(1)
finally:
    s.close()
'
}

if ! is_port_listening; then
  echo "Launching Pokemon Showdown server on port 8001..."
  nohup node pokemon-showdown start 8001 --no-security > /tmp/showdown.log 2>&1 &
  READY=0
  for _ in $(seq 1 60); do
    if is_port_listening; then
      READY=1
      break
    fi
    sleep 1
  done
  if [[ "$READY" -ne 1 ]]; then
    echo "ERROR: Pokemon Showdown did not start listening on 127.0.0.1:8001 within 60s." >&2
    cat /tmp/showdown.log >&2 || true
    exit 1
  fi
else
  echo "Pokemon Showdown already listening on 127.0.0.1:8001."
fi
popd >/dev/null

echo "=== [colab_setup] System Summary ==="
echo "CPU cores (nproc): $(nproc)"
free -h
echo "Showdown ready on 127.0.0.1:8001."
