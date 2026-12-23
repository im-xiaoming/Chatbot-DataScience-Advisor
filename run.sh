#!/usr/bin/env bash
# One command to set up and start the app: ./run.sh [--index]  (Git Bash on Windows, Linux, macOS)
# Safe to re-run: every step skips what is already done. Needs uv, Node.js and a running Docker engine.
set -euo pipefail
cd "$(dirname "$0")"

QDRANT=http://127.0.0.1:6333
COLLECTION=QQ

echo "==> Python packages"
uv sync --locked

echo "==> PostgreSQL (docker compose)"
docker compose up -d --wait

start_container() {  # name, then `docker run` arguments used only if the container does not exist
    local name=$1; shift
    if docker container inspect "$name" >/dev/null 2>&1; then
        docker start "$name" >/dev/null
    else
        docker run -d --name "$name" "$@" >/dev/null
    fi
}
echo "==> Qdrant and Ollama"
start_container ds-advisor-qdrant -p 127.0.0.1:6333:6333 -v ds-advisor-qdrant:/qdrant/storage qdrant/qdrant:latest
if curl -sf http://127.0.0.1:11434/api/tags >/dev/null; then
    ollama() { command ollama "$@"; }  # a local Ollama install is already serving the port
else
    start_container ds-advisor-ollama -p 127.0.0.1:11434:11434 -v ds-advisor-ollama:/root/.ollama ollama/ollama
    ollama() { docker exec ds-advisor-ollama ollama "$@"; }
fi
until curl -sf "$QDRANT/readyz" >/dev/null; do sleep 1; done

echo "==> Ollama models"
for model in qwen3-embedding:4b qwen3.5:4b; do
    ollama list | grep -q "^$model " || ollama pull "$model"
done

echo "==> Google search MCP tool (agent/mcp_gateway.py, configured in mcp.json)"
if [ ! -f tools/google-search/dist/src/mcp-server.js ]; then
    git clone --depth 1 https://github.com/web-agent-master/google-search.git tools/google-search
    (cd tools/google-search && npm install && npm run build)  # npm install also downloads Chromium
fi

echo "==> Database tables"
uv run --locked alembic upgrade head

count=$(curl -s -X POST "$QDRANT/collections/$COLLECTION/points/count" -H 'Content-Type: application/json' \
    -d '{"exact":true}' | grep -o '"count":[0-9]*' | cut -d: -f2 || true)
if [ "${1:-}" = "--index" ]; then
    echo "==> Indexing documents into Qdrant collection $COLLECTION (takes a while)"
    uv run --locked python pipline.py --collection_name "$COLLECTION"
elif [ "${count:-0}" -eq 0 ]; then
    echo "==> WARNING: Qdrant collection $COLLECTION is empty; run ./run.sh --index to index documents"
else
    echo "==> Qdrant collection $COLLECTION has $count points (re-index with ./run.sh --index)"
fi

echo "==> Starting the app at http://127.0.0.1:8000 (admin: /admin, needs ADMIN_USERS)"
export HOST=$QDRANT OLLAMA_HOST=http://127.0.0.1:11434
exec uv run --locked uvicorn api.main:app --host 127.0.0.1 --port 8000
