"""Search metadata filter: a pydantic model translated to a Qdrant Filter."""
from __future__ import annotations

from datetime import datetime
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, model_validator
from qdrant_client import models

# One exact value, or a non-empty list matching any of them.
Keywords = str | Annotated[list[str], Field(min_length=1)] | None

_KEYWORD_FIELDS = ("category", "doc_id", "publisher", "authority", "language", "region")


def _match(key: str, value: str | list[str]) -> models.FieldCondition:
    match = models.MatchValue(value=value) if isinstance(value, str) else models.MatchAny(any=value)
    return models.FieldCondition(key=key, match=match)


class MetadataFilter(BaseModel):
    """Filter chunks by metadata. None skips a field; conditions are ANDed."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    category: Keywords = None
    exclude_category: Keywords = None
    doc_id: Keywords = None
    publisher: Keywords = None
    authority: Keywords = None  # "official" | "third_party"
    language: Keywords = None
    region: Keywords = None
    section: str | None = None  # exact match on one section_path item
    published_from: datetime | None = None  # chunks without published_date are excluded
    published_to: datetime | None = None
    valid_at: datetime | None = None  # valid_until is empty or >= valid_at

    @model_validator(mode="after")
    def _check_range(self) -> MetadataFilter:
        if self.published_from and self.published_to and self.published_from > self.published_to:
            raise ValueError("published_from must be on or before published_to")
        return self

    def to_qdrant(self) -> models.Filter | None:
        """Return the Qdrant filter, or None if there are no conditions."""
        must: list[models.Condition] = [_match(k, v) for k in _KEYWORD_FIELDS if (v := getattr(self, k)) is not None]
        must_not: list[models.Condition] = []
        if self.exclude_category is not None:
            must_not.append(_match("category", self.exclude_category))
        if self.section:
            must.append(_match("section_path", self.section))
        if self.published_from or self.published_to:
            must.append(models.FieldCondition(
                key="published_date", range=models.DatetimeRange(gte=self.published_from, lte=self.published_to)))
        if self.valid_at:
            valid_until = models.PayloadField(key="valid_until")
            must.append(models.Filter(should=[
                models.IsNullCondition(is_null=valid_until),
                models.IsEmptyCondition(is_empty=valid_until),
                models.FieldCondition(key="valid_until", range=models.DatetimeRange(gte=self.valid_at)),
            ]))
        if not must and not must_not:
            return None
        return models.Filter(must=must or None, must_not=must_not or None)
