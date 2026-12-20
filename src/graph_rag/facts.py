from __future__ import annotations

import math
from collections.abc import Collection
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Protocol, runtime_checkable


@dataclass(frozen=True)
class Holder:
    """Whose statement a memory is: a kind (for example a person or the system itself) and, optionally, who."""
    kind: str
    ref: str | None = None


@dataclass(frozen=True)
class Situation:
    """Where a memory applies: the channels it applies in, and optionally the input types, the entity ids and the
    topics it is limited to. Values are the caller's strings; graph-rag checks none of them."""
    channels: tuple[str, ...]
    types: tuple[str, ...] = ()
    entities: tuple[str, ...] = ()
    topics: tuple[str, ...] = ()


_SITUATION_LISTS = ("types", "entities", "topics")


def situation_state(situation: Situation | None) -> dict[str, list[str]] | None:
    """A situation as stored: list values, `channels` always written, an empty list left out."""
    if situation is None:
        return None
    lists = {key: list(getattr(situation, key)) for key in _SITUATION_LISTS if getattr(situation, key)}
    return {"channels": list(situation.channels), **lists}


def situation_from_state(value: dict[str, Any] | None) -> Situation | None:
    """A stored situation: a missing key reads as empty; any other key is ignored."""
    if value is None:
        return None
    return Situation(tuple(value.get("channels") or ()),
                     **{key: tuple(value.get(key) or ()) for key in _SITUATION_LISTS})


def situation_applies(situation: Situation, channel: str, types: Collection[str], entity_ids: Collection[str]) -> bool:
    """The matching rule: the channel is one of the situation's; its types, when it has any, share a value with the
    input's types; its entities, when it has any, share one with the input's entity ids; it has no topics (no input
    brings topics)."""
    return (channel in situation.channels
            and (not situation.types or not set(situation.types).isdisjoint(types))
            and (not situation.entities or not set(situation.entities).isdisjoint(entity_ids))
            and not situation.topics)


@dataclass(frozen=True)
class FactRecord:
    fact_id: str
    body: str
    created_at: datetime
    updated_at: datetime
    source: str | None = None
    subject: str | None = None
    fact_type: str | None = None
    confidence: float | None = None
    valid_until: datetime | None = None
    deleted: bool = False
    deleted_at: datetime | None = None
    vector_embeddings: tuple[float, ...] | None = None
    extras: dict[str, Any] = field(default_factory=dict, hash=False)
    # Recorded-memory fields (0.3.0). All optional: documents written before them read as kind None, seq 0.
    kind: str | None = None
    holder: Holder | None = None
    lifespan: str | None = None
    valid_from: datetime | None = None
    validity_basis: str | None = None
    forgotten_at: datetime | None = None
    purged_at: datetime | None = None
    learned_at: datetime | None = None
    last_changed_at: datetime | None = None
    last_confirmed_at: datetime | None = None
    about: tuple[str, ...] = ()      # entity ids the memory is about
    mentions: tuple[str, ...] = ()   # other entity ids it names
    topics: tuple[str, ...] = ()
    seq: int = 0
    # 0.4.0: where an instruction or a constraint applies, and the constraint mark (stored only when true).
    situation: Situation | None = None
    constraint: bool = False


@dataclass(frozen=True)
class FactSearchRequest:
    query_vector: tuple[float, ...]
    limit: int
    exclude_ids: tuple[str, ...] = ()
    # (id, seq) pairs: a memory is left out only at that seq, a memory with no seq counting as 0 (claude-assistant-xz59.13.4)
    exclude_versions: tuple[tuple[str, int], ...] = ()
    include_expired: bool = False
    include_future: bool = False
    exclude_kinds: tuple[str, ...] = ()   # kinds left out of the search; a memory with no kind is never left out (S3c, 0.7.0)

    def __post_init__(self) -> None:
        if self.limit <= 0:
            raise ValueError("limit must be positive")
        check_values("exclude_kinds", self.exclude_kinds)
        if len(set(self.exclude_kinds)) > BY_KIND_MAX_KINDS:
            raise ValueError(f"exclude_kinds must have at most {BY_KIND_MAX_KINDS} distinct values")


@dataclass(frozen=True)
class FactSearchHit:
    fact_id: str
    body: str
    score: float  # Cosine distance from vector search; lower is better.
    created_at: datetime | None = None
    updated_at: datetime | None = None
    source: str | None = None
    subject: str | None = None
    fact_type: str | None = None
    confidence: float | None = None
    valid_until: datetime | None = None
    extras: dict[str, Any] = field(default_factory=dict, hash=False)
    kind: str | None = None
    holder: Holder | None = None
    lifespan: str | None = None
    valid_from: datetime | None = None
    validity_basis: str | None = None
    learned_at: datetime | None = None
    last_changed_at: datetime | None = None
    last_confirmed_at: datetime | None = None
    about: tuple[str, ...] = ()      # entity ids the memory is about
    mentions: tuple[str, ...] = ()   # other entity ids it names
    topics: tuple[str, ...] = ()
    seq: int = 0
    # 0.4.0: where an instruction or a constraint applies, and the constraint mark (stored only when true).
    situation: Situation | None = None
    constraint: bool = False


@runtime_checkable
class FactBackend(Protocol):
    async def upsert_fact(self, record: FactRecord) -> None: ...
    async def read_fact(self, fact_id: str) -> FactRecord | None: ...
    async def list_facts(self, *, include_expired: bool = False, include_future: bool = False) -> list[FactRecord]: ...
    async def search_facts(self, request: FactSearchRequest) -> list[FactSearchHit]: ...


def cosine_distance(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    """Returns cosine distance in [0, 2]. Lower = more similar."""
    if len(a) != len(b):
        raise ValueError("vectors must have the same dimensions")
    dot = sum(x * y for x, y in zip(a, b))
    mag_a = math.sqrt(sum(x * x for x in a))
    mag_b = math.sqrt(sum(x * x for x in b))
    if mag_a == 0.0 or mag_b == 0.0:
        return 1.0
    return 1.0 - dot / (mag_a * mag_b)


SYSTEM_KEYS = frozenset({"_rid", "_self", "_etag", "_attachments", "_ts"})
PARTITION_KEYS = frozenset({"family_id", "user_id", "category", "is_shared"})
_CORE_KEYS = frozenset({
    "id", "fact", "created_at", "last_updated_at", "source", "subject", "fact_type", "confidence", "valid_until",
    "deleted", "deleted_at", "vector_embeddings",
})
RECORDED_KEYS = frozenset({
    "kind", "holder", "lifespan", "valid_from", "validity_basis", "forgotten_at", "purged_at", "learned_at",
    "last_changed_at", "last_confirmed_at", "about", "mentions", "topics", "seq",
    "situation", "constraint",
})
# Keys a stored memory document holds that are not extras.
NON_EXTRA_KEYS = SYSTEM_KEYS | PARTITION_KEYS | _CORE_KEYS | RECORDED_KEYS


def _iso(value: datetime | None) -> str | None:
    return None if value is None else value.isoformat()


def _dt(value: str | None) -> datetime | None:
    return None if value is None else datetime.fromisoformat(value)


def _holder_state(holder: Holder | None) -> dict[str, str] | None:
    if holder is None:
        return None
    return {"kind": holder.kind} if holder.ref is None else {"kind": holder.kind, "ref": holder.ref}


def _holder(value: dict[str, Any] | None) -> Holder | None:
    return None if not value else Holder(value["kind"], value.get("ref"))


def fact_state(record: FactRecord) -> dict[str, Any]:
    """A memory's stored fields, without partition fields or vectors: the memory document's body and a change record's
    `after`. Unset fields are left out, so a record that uses no recorded field (including `situation` and `constraint`) gives exactly the pre-0.3.0 document. A
    typed field that is set wins over an extras key of the same name; an unset one leaves the extras value in place."""
    core = {
        "id": record.fact_id,
        "fact": record.body,
        "created_at": record.created_at.isoformat(),
        "last_updated_at": record.updated_at.isoformat(),
        "source": record.source,
        "subject": record.subject,
        "fact_type": record.fact_type,
        "confidence": record.confidence,
        "valid_until": _iso(record.valid_until),
        "deleted": record.deleted,
        "deleted_at": _iso(record.deleted_at),
    }
    recorded = {
        "kind": record.kind,
        "holder": _holder_state(record.holder),
        "lifespan": record.lifespan,
        "valid_from": _iso(record.valid_from),
        "validity_basis": record.validity_basis,
        "forgotten_at": _iso(record.forgotten_at),
        "purged_at": _iso(record.purged_at),
        "learned_at": _iso(record.learned_at),
        "last_changed_at": _iso(record.last_changed_at),
        "last_confirmed_at": _iso(record.last_confirmed_at),
        "about": list(record.about) or None,
        "mentions": list(record.mentions) or None,
        "topics": list(record.topics) or None,
        "seq": record.seq or None,
        "situation": situation_state(record.situation),
        "constraint": True if record.constraint else None,
    }
    state = {**core, **record.extras, **{key: value for key, value in recorded.items() if value is not None}}
    return {key: value for key, value in state.items() if value is not None}


def record_from_state(doc: dict[str, Any], *, now: datetime) -> FactRecord:
    """The record a stored memory document holds; `now` stands in for missing creation times."""
    return FactRecord(
        fact_id=doc["id"],
        body=doc["fact"],
        created_at=_dt(doc.get("created_at")) or now,
        updated_at=_dt(doc.get("last_updated_at")) or _dt(doc.get("created_at")) or now,
        source=doc.get("source"),
        subject=doc.get("subject"),
        fact_type=doc.get("fact_type"),
        confidence=doc.get("confidence"),
        valid_until=_dt(doc.get("valid_until")),
        deleted=bool(doc.get("deleted", False)),
        deleted_at=_dt(doc.get("deleted_at")),
        vector_embeddings=tuple(doc["vector_embeddings"]) if doc.get("vector_embeddings") else None,
        extras={key: value for key, value in doc.items() if key not in NON_EXTRA_KEYS},
        kind=doc.get("kind"),
        holder=_holder(doc.get("holder")),
        lifespan=doc.get("lifespan"),
        valid_from=_dt(doc.get("valid_from")),
        validity_basis=doc.get("validity_basis"),
        forgotten_at=_dt(doc.get("forgotten_at")),
        purged_at=_dt(doc.get("purged_at")),
        learned_at=_dt(doc.get("learned_at")),
        last_changed_at=_dt(doc.get("last_changed_at")),
        last_confirmed_at=_dt(doc.get("last_confirmed_at")),
        about=tuple(doc.get("about") or ()),
        mentions=tuple(doc.get("mentions") or ()),
        topics=tuple(doc.get("topics") or ()),
        seq=int(doc.get("seq", 0)),
        situation=situation_from_state(doc.get("situation")),
        constraint=doc.get("constraint") is True,
    )


def hit_from_state(doc: dict[str, Any], score: float) -> FactSearchHit:
    """A search hit from a stored document's selected fields."""
    return FactSearchHit(
        fact_id=doc["id"],
        body=doc["fact"],
        score=score,
        created_at=_dt(doc.get("created_at")),
        updated_at=_dt(doc.get("last_updated_at")),
        source=doc.get("source"),
        subject=doc.get("subject"),
        fact_type=doc.get("fact_type"),
        confidence=doc.get("confidence"),
        valid_until=_dt(doc.get("valid_until")),
        extras={key: value for key, value in doc.items() if key not in NON_EXTRA_KEYS and key != "score"},
        kind=doc.get("kind"),
        holder=_holder(doc.get("holder")),
        lifespan=doc.get("lifespan"),
        valid_from=_dt(doc.get("valid_from")),
        validity_basis=doc.get("validity_basis"),
        learned_at=_dt(doc.get("learned_at")),
        last_changed_at=_dt(doc.get("last_changed_at")),
        last_confirmed_at=_dt(doc.get("last_confirmed_at")),
        about=tuple(doc.get("about") or ()),
        mentions=tuple(doc.get("mentions") or ()),
        topics=tuple(doc.get("topics") or ()),
        seq=int(doc.get("seq", 0)),
        situation=situation_from_state(doc.get("situation")),
        constraint=doc.get("constraint") is True,
    )


def hit_from_record(record: FactRecord, score: float) -> FactSearchHit:
    """A search hit for a record held in memory."""
    return FactSearchHit(
        fact_id=record.fact_id, body=record.body, score=score, created_at=record.created_at,
        updated_at=record.updated_at, source=record.source, subject=record.subject, fact_type=record.fact_type,
        confidence=record.confidence, valid_until=record.valid_until, extras=record.extras, kind=record.kind,
        holder=record.holder, lifespan=record.lifespan, valid_from=record.valid_from,
        validity_basis=record.validity_basis, learned_at=record.learned_at, last_changed_at=record.last_changed_at,
        last_confirmed_at=record.last_confirmed_at, about=record.about, mentions=record.mentions,
        topics=record.topics, seq=record.seq, situation=record.situation, constraint=record.constraint,
    )


def is_listed(record: FactRecord, now: datetime, *, include_expired: bool = False, include_future: bool = False) -> bool:
    """Whether a memory is returned by list and search: never deleted, forgotten or purged; past its valid-until only
    with include_expired; before its valid-from only with include_future."""
    if record.deleted or record.forgotten_at is not None or record.purged_at is not None:
        return False
    if not include_expired and record.valid_until is not None and record.valid_until <= now:
        return False
    if not include_future and record.valid_from is not None and record.valid_from > now:
        return False
    return True


@dataclass(frozen=True)
class TopicCounts:
    """Current memories by topic (0.8.0): `by_topic` maps each topic to the memories listing it (a memory with two
    topics counts under both), `no_topic` counts memories with no topics, `total` counts each memory once."""
    by_topic: dict[str, int]
    no_topic: int
    total: int


SITUATIONAL_MAX_LIMIT = 100
SITUATIONAL_MAX_VALUES = 200


def check_values(name: str, values: object) -> None:
    """A collection of strings, never one string (which would read as its characters): TypeError."""
    if isinstance(values, str):
        raise TypeError(f"{name} must be a collection of strings, not a string")


def check_situational(channel: str, types: Collection[str], entity_ids: Collection[str], limit: int,
                      unsituated_kinds: Collection[str] = ()) -> tuple[list[str], list[str], list[str]]:
    """The distinct types, entity ids and unsituated kinds, each sorted; TypeError for a string where a collection is
    expected; ValueError for an empty channel, a limit outside 1-100 or more than 200 distinct types or entity ids."""
    for name, values in (("types", types), ("entity_ids", entity_ids), ("unsituated_kinds", unsituated_kinds)):
        check_values(name, values)
    if not channel:
        raise ValueError("channel must not be empty")
    if not 1 <= limit <= SITUATIONAL_MAX_LIMIT:
        raise ValueError(f"limit must be between 1 and {SITUATIONAL_MAX_LIMIT}")
    distinct_types, distinct_ids = sorted(set(types)), sorted(set(entity_ids))
    if len(distinct_types) > SITUATIONAL_MAX_VALUES or len(distinct_ids) > SITUATIONAL_MAX_VALUES:
        raise ValueError(f"types and entity ids must each have at most {SITUATIONAL_MAX_VALUES} distinct values")
    return distinct_types, distinct_ids, sorted(set(unsituated_kinds))


BY_KIND_MAX_KINDS = 20


def check_by_kind(kinds: Collection[str], constraints: bool, limit: int) -> list[str]:
    """The distinct kinds, sorted; TypeError for a string where a collection is expected; ValueError for a limit
    outside 1-100, more than 20 distinct kinds, or no kinds and no constraints (a read that could return nothing)."""
    check_values("kinds", kinds)
    if not 1 <= limit <= SITUATIONAL_MAX_LIMIT:
        raise ValueError(f"limit must be between 1 and {SITUATIONAL_MAX_LIMIT}")
    distinct = sorted(set(kinds))
    if len(distinct) > BY_KIND_MAX_KINDS:
        raise ValueError(f"kinds must have at most {BY_KIND_MAX_KINDS} distinct values")
    if not distinct and not constraints:
        raise ValueError("by_kind needs kinds or constraints")
    return distinct


def check_about(entity_ids: Collection[str], topics: Collection[str], fact_types: Collection[str],
                attribute: str | None, limit: int) -> tuple[list[str], list[str], list[str]]:
    """The distinct entity ids, topics and fact types of an `about_entities` read, each sorted; TypeError for a string
    where a collection is expected; ValueError for no entity ids, more than 200 distinct entity ids, more than 20
    distinct topics or fact types, an empty attribute name or a limit outside 1-100."""
    for name, values in (("entity_ids", entity_ids), ("topics", topics), ("fact_types", fact_types)):
        check_values(name, values)
    if not 1 <= limit <= SITUATIONAL_MAX_LIMIT:
        raise ValueError(f"limit must be between 1 and {SITUATIONAL_MAX_LIMIT}")
    ids, topic_list, type_list = sorted(set(entity_ids)), sorted(set(topics)), sorted(set(fact_types))
    if not ids:
        raise ValueError("about_entities needs entity ids")
    if len(ids) > SITUATIONAL_MAX_VALUES:
        raise ValueError(f"entity ids must have at most {SITUATIONAL_MAX_VALUES} distinct values")
    if len(topic_list) > BY_KIND_MAX_KINDS or len(type_list) > BY_KIND_MAX_KINDS:
        raise ValueError(f"topics and fact types must each have at most {BY_KIND_MAX_KINDS} distinct values")
    if attribute is not None and not attribute:
        raise ValueError("attribute must name an attribute")
    return ids, topic_list, type_list


def about_matches(record: FactRecord, entity_ids: Collection[str], topics: Collection[str],
                  fact_types: Collection[str], attribute: str | None) -> bool:
    """The `about_entities` filter on a record: `about` shares an id with `entity_ids` (`mentions` does not count); and,
    when given, a topic in `topics`, a fact_type in `fact_types`, and an `attribute` extra that is a dict whose `name`
    is `attribute` (any other stored attribute matches no attribute filter)."""
    stored = record.extras.get("attribute")
    return (not set(record.about).isdisjoint(entity_ids)
            and (not topics or not set(record.topics).isdisjoint(topics))
            and (not fact_types or record.fact_type in fact_types)
            and (attribute is None or (isinstance(stored, dict) and stored.get("name") == attribute)))


def changed_key(last_changed_at: str | None, fact_id: str) -> tuple[bool, str, str]:
    """The order of an `about_entities` read, sorted with reverse=True: last_changed_at as stored (fact_state's
    isoformat string) descending, a missing one last; then the fact id descending."""
    return (last_changed_at is not None, last_changed_at or "", fact_id)


def about_key(record: FactRecord) -> tuple[bool, str, str]:
    """`changed_key` of a record held in memory, its last_changed_at as fact_state stores it."""
    return changed_key(_iso(record.last_changed_at), record.fact_id)


def situational_key(record: FactRecord) -> tuple[bool, bool, str, str]:
    """The order of a situational read: a true constraint first; then learned_at as stored (fact_state's isoformat
    string), a missing one first; then the fact id."""
    learned = _iso(record.learned_at)
    return (not record.constraint, learned is not None, learned or "", record.fact_id)
