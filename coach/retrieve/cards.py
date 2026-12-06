"""Guideline cards: the corpus the coach cites instead of hallucinating a rule.

Everything here is authored for this project — paraphrased coaching heuristics, no excerpts.
A card is the unit of both indexing and citation, so `never` matters as much as `body`:
it is what lets the coach say why a session was refused.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable, Optional

import yaml
from pydantic import BaseModel, ConfigDict, Field

from ..paths import CORPUS

MODALITIES = ("training", "nutrition", "recovery", "safety", "data")


class Card(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    modality: str
    title: str
    body: str
    when: list[str] = Field(default_factory=list)
    never: list[str] = Field(default_factory=list)
    tags: dict[str, str] = Field(default_factory=dict)
    source_url: str | None = None
    document_id: str = "internal-coaching-heuristics"
    publisher: str = "Coach prototype"
    published_at: str | None = None
    version: str = "1"
    population: str = "Adults; not clinically validated"
    applicability: str = "General wellness only"
    review_status: str = "unreviewed"
    effective_date: str | None = None
    evidence_strength: str = "internal_heuristic"

    def index_text(self) -> str:
        return " ".join([self.title, self.body, " ".join(self.when), " ".join(self.never),
                         self.modality, " ".join(f"{k} {v}" for k, v in self.tags.items())])

    def render(self) -> str:
        """Prompt block. Compact because three of these go into every agent call."""
        lines = [f"[{self.id}] {self.title} ({self.modality})", self.body.strip()]
        if self.when:
            lines.append("Apply when: " + "; ".join(self.when) + ".")
        if self.never:
            lines.append("Do not apply when: " + "; ".join(self.never) + ".")
        return "\n".join(lines)


def load_cards(path: Optional[Path] = None) -> list[Card]:
    data = yaml.safe_load((path or CORPUS).read_text(encoding="utf-8"))
    raw = data["cards"]
    # YAML turns `threshold: 1.5` into a float; tags are a string namespace by contract.
    for item in raw:
        item["tags"] = {str(k): str(v) for k, v in (item.get("tags") or {}).items()}
    cards = [Card.model_validate(c) for c in raw]
    dupes = {c.id for c in cards if sum(1 for x in cards if x.id == c.id) > 1}
    if dupes:
        raise ValueError(f"duplicate card ids in corpus: {sorted(dupes)}")
    return cards


def cards_by_id(cards: Iterable[Card]) -> dict[str, Card]:
    return {c.id: c for c in cards}
