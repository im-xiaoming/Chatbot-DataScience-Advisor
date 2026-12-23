from __future__ import annotations

import torch
from qdrant_client import models
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from rag.types import QueryPoint


def load_cross_encoder_model(model_name: str, device: torch.device):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name).to(device)
    model.eval()
    return tokenizer, model


class CrossEncoder:

    def __init__(self, config, device: str = 'cuda') -> None:
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.tokenizer, self.model = load_cross_encoder_model(config.model_name, self.device)

    def __call__(self, pairs: list[tuple[str, str]]) -> torch.Tensor:
        if not pairs:
            return torch.empty(0)
        inputs = self.tokenizer(pairs, padding=True, truncation=True, return_tensors='pt',
                                max_length=512).to(self.device)
        with torch.no_grad():
            scores = self.model(**inputs, return_dict=True).logits.view(-1).float().sigmoid()
        return scores.cpu()


def format_query(points: list[models.ScoredPoint]) -> list[QueryPoint]:
    return [QueryPoint(point_id=str(p.id), version=p.version, score=p.score, **(p.payload or {})) for p in points]
