"""Structured event tuples: the interface for targeted sentiment (who does what to whom).

    EventTuple(actor -> action -> target, polarity, magnitude, novelty, certainty, knowledge_ts, source)

Today the only producer is a deterministic CAMEO adapter (`from_cameo`) for GDELT event rows that carry actor names
(STOCK SCANNER gdelt_events, 2026-10 onward). An LLM headline extractor can be added later as another TupleExtractor;
it is a new tool version with its own forward-only track record (ARCHITECTURE 3.7: a modern LLM scorer cannot be
backtested honestly), logged with model id and prompt version in `source`.

directed_features() turns tuples into role-split, point-in-time features for one entity: the entity as ACTOR of
cooperation / conflict and as TARGET of cooperation / conflict, each weighted by magnitude x certainty x novelty.
Tuples with knowledge_ts > as_of raise: returning data after as_of is a bug (CLAUDE.md principle 3).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Protocol


@dataclass(frozen=True)
class EventTuple:
    knowledge_ts: datetime  # when the item became knowable (UTC)
    source: str  # "gdelt_events:cameo" or "llm:<model id>@<prompt version>"
    actor: str  # normalised entity id: ticker, ISO2 country, or an organisation key
    action: str  # CAMEO root code ("01".."20") or a controlled verb from the extractor's vocabulary
    target: str
    polarity: float  # -1 (conflict / negative for the target) .. +1 (cooperation / positive)
    magnitude: float  # 0..1 (|Goldstein| / 10 for CAMEO)
    novelty: float = 1.0  # 0..1 (1 = first report of the story; repeats decay)
    certainty: float = 1.0  # 0..1 (reported fact = 1; rumour, forecast or opinion < 1)
    doc_id: str = ""
    # Optional richer fields (LLM extractor, sent.llm; empty for the CAMEO adapter)
    event_class: str = ""  # regulatory, enforcement_legal, hack_exploit, ... (sent.llm.EVENT_CLASSES)
    actor_type: str = ""
    target_type: str = ""
    assets: tuple[str, ...] = ()  # Bybit perp symbols the event maps to
    scope: str = ""  # issuer | sector | crypto_wide | macro | none
    evidence: str = ""  # verbatim span of the headline


class TupleExtractor(Protocol):
    version: str

    def extract(self, text: str, knowledge_ts: datetime, doc_id: str = "") -> list[EventTuple]: ...


def from_cameo(knowledge_ts: datetime, actor: str | None, target: str | None, root_code: str, goldstein: float | None,
               n_articles: int = 1, doc_id: str = "") -> EventTuple | None:
    """Deterministic adapter for one CAMEO-coded GDELT event (Actor1 -> EventRootCode -> Actor2)."""
    if not actor and not target:
        return None
    g = 0.0 if goldstein is None else float(goldstein)
    return EventTuple(knowledge_ts=knowledge_ts, source="gdelt_events:cameo", actor=(actor or "").upper(), action=str(root_code).zfill(2),
                      target=(target or "").upper(), polarity=max(-1.0, min(1.0, g / 10.0)), magnitude=min(abs(g) / 10.0, 1.0),
                      novelty=1.0, certainty=1.0 if n_articles >= 3 else 0.5, doc_id=doc_id)


def directed_features(tuples: list[EventTuple], entity: str, as_of: datetime) -> dict[str, float]:
    """Role-split intensities for `entity` from tuples known at or before as_of."""
    e = entity.upper()
    out = {"actor_coop": 0.0, "actor_conflict": 0.0, "target_coop": 0.0, "target_conflict": 0.0, "n": 0.0}
    for t in tuples:
        if t.knowledge_ts > as_of:
            raise ValueError(f"tuple known at {t.knowledge_ts} is after as_of {as_of}")
        w = t.magnitude * t.certainty * t.novelty
        side = "coop" if t.polarity >= 0 else "conflict"
        if t.actor == e:
            out[f"actor_{side}"] += w
            out["n"] += 1
        if t.target == e:
            out[f"target_{side}"] += w
            out["n"] += 1
    out["target_net"] = out["target_coop"] - out["target_conflict"]
    return out
