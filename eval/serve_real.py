"""Run the local web app with Ollama and the existing Qdrant collection QQ.

Run from the repository root with: python -m eval.serve_real
"""
from __future__ import annotations

import os

import uvicorn


def main() -> None:
    os.environ.update({
        "LLM": "ollama",
        "RETRIEVER": "qdrant",
        "RERANK": "0",
        "DIRECT_CHAT": "1",
        "AUTH_REQUIRED": "0",
    })
    uvicorn.run("api.main:app", host="127.0.0.1", port=8000, log_level="info")


if __name__ == "__main__":
    main()
