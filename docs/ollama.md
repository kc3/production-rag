# Running Ollama

Ollama serves the local models: `bge-m3` for embeddings and `qwen2.5:7b` for chat
(Project 2). On a Mac, run it natively: Docker on macOS can't use the Apple GPU,
so containerised Ollama is CPU-only and several times slower. Use Docker on
Linux or in CI.

Both ways use the same settings:

| Setting | Value | Why |
| --- | --- | --- |
| `OLLAMA_FLASH_ATTENTION` | `1` | Faster attention with less memory |
| `OLLAMA_KV_CACHE_TYPE` | `q8_0` | 8-bit KV cache, about half the memory of the f16 default; needs flash attention |
| `OLLAMA_HOST` | `0.0.0.0:11434` | Listen on all interfaces |

Only one Ollama can hold port 11434 at a time: stop `brew services`, the Ollama
menu-bar app or the Docker container before starting another.

## One script for both

```bash
scripts/ollama-serve.sh            # native on macOS, foreground; Ctrl+C stops it
scripts/ollama-serve.sh docker     # Docker container in the background (Linux/CI)
scripts/ollama-serve.sh pull       # pull bge-m3 and qwen2.5:7b into whichever is running
scripts/ollama-serve.sh status     # which Ollama is up, and its models
scripts/ollama-serve.sh stop       # stop the Docker container
```

The script refuses to start if port 11434 is already taken, and tells you what to stop.

## Terminal (macOS, native)

```bash
brew install ollama                     # once
scripts/ollama-serve.sh                 # then, in another terminal: scripts/ollama-serve.sh pull
```

Native mode runs exactly:

```bash
OLLAMA_FLASH_ATTENTION=1 OLLAMA_KV_CACHE_TYPE=q8_0 OLLAMA_HOST=0.0.0.0:11434 \
  /opt/homebrew/opt/ollama/bin/ollama serve
```

**Network exposure:** `0.0.0.0` lets any device on your network use the server, and
Ollama has no authentication. Containers reach Ollama on your Mac through
`host.docker.internal` either way, so on untrusted Wi-Fi use
`OLLAMA_HOST=127.0.0.1:11434 scripts/ollama-serve.sh`.

## Docker (Linux or CI)

```bash
scripts/ollama-serve.sh docker          # docker compose --profile ollama up -d ollama, then waits until ready
scripts/ollama-serve.sh pull            # runs `ollama pull` inside the container
scripts/ollama-serve.sh stop
```

The container gets the same three settings from `docker-compose.yml`; its port is
published to localhost only. Models are kept in the `ollama` volume, so they survive
restarts. On a Mac this works but runs on the CPU only.

## Models

`scripts/ollama-serve.sh pull` fetches both, or by hand:

```bash
ollama pull bge-m3          # embeddings: 1,024-d, 8K context
ollama pull qwen2.5:7b      # chat model for the local profile
```

## Check it

```bash
curl -s http://localhost:11434/v1/embeddings -H "Content-Type: application/json" \
  -d '{"model":"bge-m3","input":"Microsoft 10-K risk factors"}' \
  | python3 -c "import sys,json;print(len(json.load(sys.stdin)['data'][0]['embedding']))"
# 1024
```

## Pointing the app at it

| App runs | Ollama runs | `RAG_OLLAMA_URL` |
| --- | --- | --- |
| On your Mac (`uv run ...`) | Natively or in Docker | `http://localhost:11434/v1` (default) |
| In Docker (`--profile api`) | Natively on your Mac | `http://host.docker.internal:11434/v1` (compose default) |
| In Docker | In Docker | `http://ollama:11434/v1` |
