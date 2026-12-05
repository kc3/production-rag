#!/usr/bin/env bash
# Run Ollama for this project, natively on macOS or in Docker, with the same settings.
#
#   scripts/ollama-serve.sh            # native, foreground (default); Ctrl+C stops it
#   scripts/ollama-serve.sh native     # same as above
#   scripts/ollama-serve.sh docker     # Docker container in the background (Linux/CI)
#   scripts/ollama-serve.sh pull       # pull the project's models into whichever is running
#   scripts/ollama-serve.sh status     # which Ollama is up, and its models
#   scripts/ollama-serve.sh stop       # stop the Docker container (Ctrl+C stops native)
#
# Override any setting on the command line, e.g. on untrusted Wi-Fi:
#   OLLAMA_HOST=127.0.0.1:11434 scripts/ollama-serve.sh
# See docs/ollama.md.
set -euo pipefail

export OLLAMA_FLASH_ATTENTION="${OLLAMA_FLASH_ATTENTION:-1}"  # faster attention, less memory
export OLLAMA_KV_CACHE_TYPE="${OLLAMA_KV_CACHE_TYPE:-q8_0}"   # 8-bit KV cache: ~half the memory of f16
export OLLAMA_HOST="${OLLAMA_HOST:-0.0.0.0:11434}"
OLLAMA_BIN="${OLLAMA_BIN:-/opt/homebrew/opt/ollama/bin/ollama}"
MODELS=(bge-m3 qwen2.5:7b)
PORT=11434

cd "$(dirname "$0")/.."  # repo root, so docker compose finds docker-compose.yml

port_busy() { lsof -nP -iTCP:"$PORT" -sTCP:LISTEN >/dev/null 2>&1; }
docker_running() {
  [[ -n "$(docker compose --profile ollama ps --status running -q ollama 2>/dev/null)" ]]
}
wait_ready() {
  for _ in $(seq 1 30); do
    curl -fsS "http://localhost:$PORT/api/tags" >/dev/null 2>&1 && return 0
    sleep 1
  done
  echo "Ollama did not answer on port $PORT within 30 s" >&2
  return 1
}

native() {
  if [[ ! -x "$OLLAMA_BIN" ]]; then
    echo "Ollama not found at $OLLAMA_BIN. Install it with: brew install ollama" >&2
    exit 1
  fi
  if port_busy; then
    echo "Port $PORT is already in use (brew services, the Ollama app, or Docker)." >&2
    echo "Stop it first: brew services stop ollama, or scripts/ollama-serve.sh stop" >&2
    exit 1
  fi
  echo "Starting native Ollama on $OLLAMA_HOST (flash attention=$OLLAMA_FLASH_ATTENTION, KV cache=$OLLAMA_KV_CACHE_TYPE)"
  exec "$OLLAMA_BIN" serve
}

docker_up() {
  if port_busy && ! docker_running; then
    echo "Port $PORT is held by a native Ollama. Stop it first (Ctrl+C, or brew services stop ollama)." >&2
    exit 1
  fi
  if [[ "$(uname -s)" == "Darwin" ]]; then
    echo "Note: Docker on macOS can't use the Apple GPU; this Ollama runs on the CPU only."
  fi
  # The container takes its settings from docker-compose.yml (same values as above).
  docker compose --profile ollama up -d ollama
  wait_ready
  echo "Ollama is running in Docker on localhost:$PORT. Pull models with: scripts/ollama-serve.sh pull"
}

pull() {
  local run
  if docker_running; then
    run=(docker compose --profile ollama exec -T ollama ollama)
    echo "Pulling into the Docker container..."
  elif port_busy; then
    run=("$OLLAMA_BIN")
    echo "Pulling into the native server..."
  else
    echo "No Ollama is running. Start one first: scripts/ollama-serve.sh [native|docker]" >&2
    exit 1
  fi
  for m in "${MODELS[@]}"; do "${run[@]}" pull "$m"; done
  "${run[@]}" list
}

status() {
  if docker_running; then
    echo "Docker Ollama: running"
  elif port_busy; then
    echo "Native Ollama: running on port $PORT"
  else
    echo "Ollama: not running"
    return 0
  fi
  curl -fsS "http://localhost:$PORT/api/tags" | python3 -c \
    'import json,sys; print("Models:", ", ".join(m["name"] for m in json.load(sys.stdin)["models"]) or "none")'
}

stop() {
  if docker_running; then
    docker compose --profile ollama stop ollama
  else
    echo "No Docker Ollama is running. A native server stops with Ctrl+C in its terminal,"
    echo "or 'brew services stop ollama' if it was started as a service."
  fi
}

case "${1:-native}" in
  native) native ;;
  docker) docker_up ;;
  pull) pull ;;
  status) status ;;
  stop) stop ;;
  -h | --help | help) sed -n '2,13p' "$0" | sed 's/^# \{0,1\}//' ;;
  *)
    echo "Unknown command: $1 (use native, docker, pull, status or stop)" >&2
    exit 2
    ;;
esac
