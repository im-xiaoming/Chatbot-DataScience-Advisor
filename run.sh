#!/usr/bin/env bash
# One command to set up and start the app: ./run.sh [--index]  (Git Bash on Windows, Linux, macOS)
# A fresh install indexes the bundled data automatically. Needs uv, Node.js, Docker and Ollama or Docker access.
set -euo pipefail
cd "$(dirname "$0")"

QDRANT=http://127.0.0.1:6333
COLLECTION=QQ

for command in uv docker node npm; do
    command -v "$command" >/dev/null || { echo "Missing required command: $command" >&2; exit 1; }
done
docker info >/dev/null 2>&1 || { echo "Docker Engine is unavailable. Start Docker Desktop and check that this user can access Docker." >&2; exit 1; }

if [ ! -f .env ]; then
    cp .env.example .env
    echo "==> Created .env with local development database defaults"
fi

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
start_container ds-advisor-qdrant --restart unless-stopped -p 127.0.0.1:6333:6333 -v ds-advisor-qdrant:/qdrant/storage qdrant/qdrant:v1.21.0
if curl -sf http://127.0.0.1:11434/api/tags >/dev/null; then
    ollama() { command ollama "$@"; }  # a local Ollama install is already serving the port
else
    start_container ds-advisor-ollama --restart unless-stopped -p 127.0.0.1:11434:11434 -v ds-advisor-ollama:/root/.ollama ollama/ollama:latest
    ollama() { docker exec ds-advisor-ollama ollama "$@"; }
fi
until curl -sf "$QDRANT/readyz" >/dev/null; do sleep 1; done
until curl -sf http://127.0.0.1:11434/api/tags >/dev/null; do sleep 1; done
export HOST=$QDRANT OLLAMA_HOST=http://127.0.0.1:11434

echo "==> Ollama models"
for model in embeddinggemma-2:latest qwen3.5:4b; do
    ollama list | grep -q "^$model " || ollama pull "$model"
done

echo "==> Google search MCP tool (agent/mcp_gateway.py, configured in mcp.json)"
mkdir -p tools
if [ ! -d tools/google-search/.git ]; then
    git clone --depth 1 https://github.com/web-agent-master/google-search.git tools/google-search
fi
(cd tools/google-search && npm install --no-package-lock && npm run build)  # install also downloads Playwright Chromium

echo "==> Database tables"
uv run --locked alembic upgrade head

count=$(curl -s -X POST "$QDRANT/collections/$COLLECTION/points/count" -H 'Content-Type: application/json' \
    -d '{"exact":true}' | grep -o '"count":[0-9]*' | cut -d: -f2 || true)
if [ "${1:-}" = "--index" ] || [ "${count:-0}" -eq 0 ]; then
    echo "==> Indexing bundled documents into Qdrant collection $COLLECTION (first run takes a while)"
    uv run --locked python pipline.py --collection_name "$COLLECTION"
else
    echo "==> Qdrant collection $COLLECTION has $count points (re-index with ./run.sh --index)"
fi

echo "==> Starting the app at http://127.0.0.1:8000 (admin: /admin, needs ADMIN_USERS)"
exec uv run --locked uvicorn api.main:app --host 127.0.0.1 --port 8000
