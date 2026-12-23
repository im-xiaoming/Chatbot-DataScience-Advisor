#!/usr/bin/env bash
# Stop the containers started by run.sh; data and models are kept. Stop the app itself with Ctrl+C.
set -uo pipefail
cd "$(dirname "$0")"

docker compose stop
docker stop ds-advisor-qdrant ds-advisor-ollama 2>/dev/null || true
