from __future__ import annotations

import asyncio
import threading
from collections.abc import Callable, Collection, Iterable, Sequence
from dataclasses import replace
from datetime import datetime
from typing import Any

from graph_rag.clock import Clock, read_clock, utc_now
from graph_rag.entities import (
    ALIASES_MAX_READ, EntityRecord, alias_key, alias_lookup_keys, check_alias_limit, check_entity_ids,
    entity_from_state, entity_to_state, identifier_key, rank_alias_matches,
)
from graph_rag.events import NO_EVENTS, EventSink
from graph_rag.facts import (
    SYSTEM_KEYS, FactRecord, FactSearchHit, TopicCounts, FactSearchRequest, changed_key, check_about, check_by_kind,
    check_situational, fact_state, hit_from_state, record_from_state,
)
from graph_rag.record import (
    HISTORY_DEFAULT_LIMIT, AlreadyAppliedError, ChangeSource, EntityChange, FactChange, OpMarker, StaleWriteError,
    change_from_state, change_to_state, check_entity_replacements, check_history_limit, check_write,
    entity_change_from_state, entity_change_to_state, entity_writes, op_marker_id,
)


# Every fact field a search hit can use, including the extras seen in production facts (claude-assistant-yh9p) and the
# recorded-memory fields with Kerwen's own extras (claude-assistant-xz59.9 §3).
_SEARCH_FIELDS = (
    "id", "fact", "created_at", "last_updated_at", "source", "subject", "fact_type", "confidence", "valid_until",
    "family_id", "user_id", "category", "is_shared", "deleted", "deleted_at",
    "extracted_at", "history", "metadata", "updated_at", "user",
    "kind", "holder", "lifespan", "valid_from", "validity_basis", "forgotten_at", "purged_at", "learned_at",
    "last_changed_at", "last_confirmed_at", "about", "mentions", "topics", "seq",
    "constraint", "situation", "attribute", "calc",
)
_SEARCH_SELECT = ", ".join(f"c.{field}" for field in _SEARCH_FIELDS)

# WHERE clauses for memory reads. tests/cosmos_fake.py interprets each by its exact text: change both together.
CLAUSE_MEMORY = "NOT IS_DEFINED(c.doc_type)"
CLAUSE_NOT_DELETED = "(NOT IS_DEFINED(c.deleted) OR c.deleted != true)"
CLAUSE_NOT_FORGOTTEN = "(NOT IS_DEFINED(c.forgotten_at) OR IS_NULL(c.forgotten_at))"
CLAUSE_NOT_PURGED = "(NOT IS_DEFINED(c.purged_at) OR IS_NULL(c.purged_at))"
CLAUSE_NOT_EXPIRED = "(NOT IS_DEFINED(c.valid_until) OR IS_NULL(c.valid_until) OR c.valid_until > @now)"
CLAUSE_STARTED = "(NOT IS_DEFINED(c.valid_from) OR IS_NULL(c.valid_from) OR c.valid_from <= @now)"
CLAUSE_NOT_EXCLUDED = "ARRAY_CONTAINS(@exclude_ids, c.id) = false"
# A memory left out only at the version named: `<id>:<seq>` keys, a memory with no seq read as 0.
CLAUSE_NOT_EXCLUDED_VERSION = 'ARRAY_CONTAINS(@exclude_keys, CONCAT(c.id, ":", ToString(IIF(IS_DEFINED(c.seq), c.seq, 0)))) = false'
CLAUSE_CHANGES = "c.doc_type = 'fact_change'"
CLAUSE_CHANGE_OF_FACT = "c.fact_id = @fact_id"
CLAUSE_AFTER_SEQ = "c.seq > @after"
CLAUSE_ENTITIES = "c.doc_type = 'entity'"
CLAUSE_ENTITY_CHANGES = "c.doc_type = 'entity_change'"
CLAUSE_CHANGE_OF_ENTITY = "c.entity_id = @entity_id"
CLAUSE_ENTITY_TYPE = "c.type = @type"
CLAUSE_ALIAS = "ARRAY_CONTAINS(c.alias_keys, @alias)"
CLAUSE_IDENTIFIER = "ARRAY_CONTAINS(c.identifier_keys, @identifier)"
CLAUSE_ALIAS_ANY = "EXISTS(SELECT VALUE k FROM k IN c.alias_keys WHERE ARRAY_CONTAINS(@keys, k))"
CLAUSE_ENTITY_IDS = "ARRAY_CONTAINS(@ids, c.id)"
CLAUSE_SITUATED_CHANNEL = "ARRAY_CONTAINS(c.situation.channels, @channel)"
CLAUSE_SITUATED_TYPES = ("(NOT IS_DEFINED(c.situation.types) OR ARRAY_LENGTH(c.situation.types) = 0 OR "
                         "EXISTS(SELECT VALUE t FROM t IN c.situation.types WHERE ARRAY_CONTAINS(@types, t)))")
CLAUSE_SITUATED_ENTITIES = ("(NOT IS_DEFINED(c.situation.entities) OR ARRAY_LENGTH(c.situation.entities) = 0 OR "
                            "EXISTS(SELECT VALUE e FROM e IN c.situation.entities WHERE ARRAY_CONTAINS(@entity_ids, e)))")
CLAUSE_SITUATED_TOPICS = "(NOT IS_DEFINED(c.situation.topics) OR ARRAY_LENGTH(c.situation.topics) = 0)"
CLAUSE_UNSITUATED = "(NOT IS_DEFINED(c.situation) OR IS_NULL(c.situation))"
CLAUSE_KIND_IN = "ARRAY_CONTAINS(@kinds, c.kind)"
CLAUSE_KIND_IN_OR_CONSTRAINT = "(ARRAY_CONTAINS(@kinds, c.kind) OR c.constraint = true)"
CLAUSE_KIND_NOT_EXCLUDED = "(NOT IS_DEFINED(c.kind) OR NOT ARRAY_CONTAINS(@exclude_kinds, c.kind))"
CLAUSE_NO_TOPICS = "(NOT IS_DEFINED(c.topics) OR IS_NULL(c.topics) OR ARRAY_LENGTH(c.topics) = 0)"
CLAUSE_ABOUT_ANY = "EXISTS(SELECT VALUE a FROM a IN c.about WHERE ARRAY_CONTAINS(@entity_ids, a))"
CLAUSE_TOPIC_ANY = "EXISTS(SELECT VALUE t FROM t IN c.topics WHERE ARRAY_CONTAINS(@topics, t))"
CLAUSE_FACT_TYPE_IN = "ARRAY_CONTAINS(@fact_types, c.fact_type)"
# A stored attribute that is not an object has no name: it matches no attribute filter.
CLAUSE_ATTRIBUTE_NAME = "c.attribute.name = @attribute"
# Needs the composite index (constraint DESC, learned_at ASC, id ASC): Cosmos refuses it otherwise.
ORDER_SITUATIONAL = "ORDER BY c.constraint DESC, c.learned_at ASC, c.id ASC"
# One field, served by the `/*` range index; a missing last_changed_at sorts last. Cosmos gives equal values no order:
# the adapter breaks ties by id over the rows read (changed_key).
ORDER_CHANGED = "ORDER BY c.last_changed_at DESC"

# A transactional batch holds at most 100 operations (Azure Cosmos DB limit).


class CosmosFactBackend:
    """Cosmos DB-backed FactBackend.

    Constructor injection: pass a pre-built ``ContainerProxy`` or supply
    ``cosmos_url``, ``credential``, and ``database_name`` to build one lazily.
    The container name is always ``"memory"`` (the shared assistant container).
    One bucket per backend: ``[family_id, scope, "FACTS"]``, ``scope`` ``"shared"`` unless the caller names another.
    ``events`` receives the backend's counters (``situational.limit_reached``); ``NO_EVENTS`` unless the caller names one.
    """

    def __init__(
        self,
        container=None,
        *,
        cosmos_url: str | None = None,
        credential=None,
        database_name: str | None = None,
        family_id: str,
        scope: str = "shared",
        clock: Clock = utc_now,
        events: EventSink = NO_EVENTS,
    ) -> None:
        if container is None and (cosmos_url is None or credential is None or database_name is None):
            raise ValueError(
                "Provide either a ContainerProxy or all of: cosmos_url, credential, database_name"
            )
        if not scope:
            raise ValueError("scope must name a bucket, for example 'shared'")
        # A URL-built client is made on first use, inside the worker thread the operation runs in: the CosmosClient
        # constructor fetches the database account over the network (claude-assistant-5si8).
        self._container_client = container
        self._cosmos_url = cosmos_url
        self._credential = credential
        self._database_name = database_name
        self._build_lock = threading.Lock()
        self._family_id = family_id
        self._scope = scope
        self._pk = [family_id, scope, "FACTS"]
        self._clock = clock
        self._events = events

    @property
    def _container(self):
        """The container, built once on first use. Blocking: read it only inside a worker thread."""
        if self._container_client is None:
            with self._build_lock:
                if self._container_client is None:
                    from azure.cosmos import CosmosClient  # noqa: PLC0415

                    client = CosmosClient(url=self._cosmos_url, credential=self._credential)
                    self._container_client = client.get_database_client(self._database_name).get_container_client(
                        "memory"
                    )
        return self._container_client

    # --- FactBackend protocol ---

    async def upsert_fact(self, record: FactRecord) -> None:
        doc = self._to_document(record)
        await asyncio.to_thread(lambda: self._container.upsert_item(doc))

    async def read_fact(self, fact_id: str) -> FactRecord | None:
        doc = await self._read_raw(fact_id)
        return None if doc is None or "doc_type" in doc else self._from_document(doc)

    async def list_facts(self, *, include_expired: bool = False, include_future: bool = False) -> list[FactRecord]:
        filters, params = self._memory_filters(include_expired=include_expired, include_future=include_future)
        query = "SELECT * FROM c WHERE " + " AND ".join(filters)
        results = await asyncio.to_thread(
            lambda: list(
                self._container.query_items(
                    query=query,
                    parameters=params or None,
                    partition_key=self._pk,
                )
            )
        )
        return [self._from_document(doc) for doc in results]

    async def search_facts(self, request: FactSearchRequest) -> list[FactSearchHit]:
        if request.limit > 100:
            raise ValueError("limit must not exceed 100")
        filters, params = self._memory_filters(include_expired=request.include_expired,
                                               include_future=request.include_future)
        params.insert(0, {"name": "@qv", "value": list(request.query_vector)})
        if request.exclude_ids:
            filters.append(CLAUSE_NOT_EXCLUDED)
            params.append({"name": "@exclude_ids", "value": list(request.exclude_ids)})
        if request.exclude_versions:
            filters.append(CLAUSE_NOT_EXCLUDED_VERSION)
            params.append({"name": "@exclude_keys",
                           "value": [f"{fact_id}:{seq}" for fact_id, seq in request.exclude_versions]})
        if request.exclude_kinds:
            filters.append(CLAUSE_KIND_NOT_EXCLUDED)
            params.append({"name": "@exclude_kinds", "value": sorted(set(request.exclude_kinds))})
        where_clause = " AND ".join(filters)
        # Named fields, never `c`: each vector_embeddings is ~22 KB of JSON that the hit never uses. A field that is not
        # listed in _SEARCH_FIELDS does not reach FactSearchHit.extras; add it there when a new fact field is introduced.
        query = (
            f"SELECT TOP {request.limit} {_SEARCH_SELECT}, VectorDistance(c.vector_embeddings, @qv, false) AS score "
            f"FROM c WHERE {where_clause} "
            f"ORDER BY VectorDistance(c.vector_embeddings, @qv, false)"
        )
        raw_results = await asyncio.to_thread(
            lambda: list(
                self._container.query_items(
                    query=query,
                    parameters=params,
                    partition_key=self._pk,
                )
            )
        )
        # With the cosine distance function VectorDistance returns a similarity (1 = identical) and ORDER BY puts the most
        # similar first: 1 - similarity is the FactSearchHit cosine distance, already in ascending order.
        return [hit_from_state(doc, 1.0 - doc["score"] if "score" in doc else float("inf")) for doc in raw_results]

    async def situational(self, channel: str, types: Collection[str], entity_ids: Collection[str], *,
                          unsituated_kinds: Collection[str] = (), limit: int = 100) -> list[FactRecord]:
        """Current memories whose situation applies, then (only when kinds are passed) current memories of those kinds
        with no situation; two reads, each in the situational order (the composite index) and cut to `limit`. A result
        is for reading only: it carries no vectors and only the search's named fields, so a caller that writes a memory
        found here reads it with `read_fact` first, or its vectors and unlisted extras are lost."""
        type_list, id_list, kind_list = check_situational(channel, types, entity_ids, limit, unsituated_kinds)
        filters, params = self._memory_filters(include_expired=False, include_future=False)
        situated = await self._situational_read(
            [*filters, CLAUSE_SITUATED_CHANNEL, CLAUSE_SITUATED_TYPES, CLAUSE_SITUATED_ENTITIES, CLAUSE_SITUATED_TOPICS],
            [*params, {"name": "@channel", "value": channel}, {"name": "@types", "value": type_list},
             {"name": "@entity_ids", "value": id_list}],
            "situated", limit)
        if not kind_list:
            return situated
        unsituated = await self._situational_read(
            [*filters, CLAUSE_UNSITUATED, CLAUSE_KIND_IN],
            [*params, {"name": "@kinds", "value": kind_list}],
            "unsituated", limit)
        return [*situated, *unsituated]

    async def by_kind(self, kinds: Collection[str], *, constraints: bool = False,
                      limit: int = 100) -> list[FactRecord]:
        """Current memories whose kind is one of `kinds`, or, with `constraints`, that carry a true constraint; one read
        of named fields in the situational order (the composite index), cut to `limit` (event query `by_kind`). A
        result is for reading only, as situational's is."""
        kind_list = check_by_kind(kinds, constraints, limit)
        filters, params = self._memory_filters(include_expired=False, include_future=False)
        clause = CLAUSE_KIND_IN_OR_CONSTRAINT if constraints else CLAUSE_KIND_IN
        return await self._situational_read([*filters, clause], [*params, {"name": "@kinds", "value": kind_list}],
                                            "by_kind", limit)

    async def about_entities(self, entity_ids: Collection[str], *, topics: Collection[str] = (),
                             fact_types: Collection[str] = (), attribute: str | None = None,
                             limit: int = 100) -> list[FactRecord]:
        """Current memories whose `about` holds any of `entity_ids`, narrowed by each filter given (all together); one
        read of named fields ordered by last_changed_at descending (the `/*` range index), limit + 1 rows, which are
        sorted by `changed_key` before the cut, so ties are broken by id within the rows read (event query
        `about_entities`): when tied rows straddle row limit + 1, which of them Cosmos returns is not fixed. The order
        compares the stored strings, which is time order because fact_state stores UTC isoformat; a writer storing
        another offset would sort by text, not time. A result is for reading only, as situational's is."""
        ids, topic_list, type_list = check_about(entity_ids, topics, fact_types, attribute, limit)
        filters, params = self._memory_filters(include_expired=False, include_future=False)
        given = ((CLAUSE_ABOUT_ANY, "@entity_ids", ids), (CLAUSE_TOPIC_ANY, "@topics", topic_list),
                 (CLAUSE_FACT_TYPE_IN, "@fact_types", type_list), (CLAUSE_ATTRIBUTE_NAME, "@attribute", attribute))
        for clause, name, value in given:
            if value:   # an empty filter is no filter (check_about refuses an empty attribute name and no ids)
                filters.append(clause)
                params.append({"name": name, "value": value})
        return await self._situational_read(
            filters, params, "about_entities", limit, order=ORDER_CHANGED,
            sort_key=lambda doc: changed_key(doc.get("last_changed_at"), doc["id"]))

    async def topic_counts(self) -> TopicCounts:
        """Current memories (the situational read's clauses) counted by topic, with none, and in all: three aggregate
        queries in this bucket that read topic names and counts only, never a document. Each result is summed over its
        rows, so a result split over pages still counts right."""
        filters, params = self._memory_filters(include_expired=False, include_future=False)
        where = " AND ".join(filters)

        def query(sql: str) -> list[Any]:
            return list(self._container.query_items(query=sql, parameters=params, partition_key=self._pk))

        rows = await asyncio.to_thread(
            query, f"SELECT t AS topic, COUNT(1) AS n FROM c JOIN t IN c.topics WHERE {where} GROUP BY t")
        no_topic = await asyncio.to_thread(query, f"SELECT VALUE COUNT(1) FROM c WHERE {where} AND {CLAUSE_NO_TOPICS}")
        total = await asyncio.to_thread(query, f"SELECT VALUE COUNT(1) FROM c WHERE {where}")
        by_topic: dict[str, int] = {}
        for row in rows:
            by_topic[row["topic"]] = by_topic.get(row["topic"], 0) + row["n"]
        return TopicCounts(by_topic=by_topic, no_topic=sum(no_topic), total=sum(total))

    # --- RecordedFactBackend ---

    async def write_change(self, record: FactRecord, changes: Sequence[FactChange],
                           entities: Sequence[EntityRecord] = (),
                           entity_updates: Sequence[EntityRecord] = ()) -> None:
        """Write the memory, its change records, the op marker, any new entities (at seq 1), any entity updates (at
        their seq plus one) and each entity's change record in one transactional batch (spec xz59.9 §2, xz59.11 §7,
        S2 §6); the records take the last change's source and time. An entity update replaces the entity only if its
        etag is still the `version` the update carries. A request whose marker exists raises AlreadyAppliedError
        before anything is sent; a create conflict on the marker inside the batch (two copies of one request at once)
        raises it too; any other create conflict (a change record's seq, a new entity's id, or an entity change
        record's id), a failed etag condition on an entity update and an entity update whose entity no longer exists
        (404 on that replace) raise StaleWriteError. Any other batch failure is raised unchanged. The memory document
        is replaced whole: pass the vectors to keep."""
        from azure.cosmos.exceptions import CosmosBatchOperationError  # noqa: PLC0415

        check_write(record, changes, entities, entity_updates)
        created, updated, records = entity_writes(entities, entity_updates, source=changes[-1].source,
                                                  at=changes[-1].at)
        op_id = changes[-1].op_id
        marker = op_marker_id(op_id)
        if await self._read_raw(marker) is not None:
            raise AlreadyAppliedError(op_id)
        stored = [*changes[:-1], replace(changes[-1], after=fact_state(record))]
        # The SDK's batch forms (azure/cosmos/_base.py _format_batch_operations): (kind, (body,)) for create and
        # upsert; ("replace", (id, body), {"if_match_etag": etag}) for a conditional replace.
        operations: list[tuple[Any, ...]] = [
            ("create", (self._stamp({"id": marker, "doc_type": "fact_op", "op_id": op_id, "fact_id": record.fact_id,
                                    "seq": record.seq}),)),
            *[("create", (self._stamp(change_to_state(change)),)) for change in stored],
            *[("create", (self._stamp(entity_to_state(entity)),)) for entity in created],
            *[("replace", (update.entity_id, self._stamp(entity_to_state(update))), {"if_match_etag": update.version})
              for update in updated],
            *[("create", (self._stamp(entity_change_to_state(entity_record)),)) for entity_record in records],
            ("upsert", (self._to_document(record),)),
        ]
        try:
            await asyncio.to_thread(
                lambda: self._container.execute_item_batch(batch_operations=operations, partition_key=self._pk)
            )
        except CosmosBatchOperationError as exc:
            if exc.status_code == 409 and exc.error_index == 0:
                raise AlreadyAppliedError(op_id) from exc
            first_update = 1 + len(stored) + len(entities)
            is_update = first_update <= exc.error_index < first_update + len(entity_updates)
            if exc.status_code in (409, 412) or (exc.status_code == 404 and is_update):
                raise StaleWriteError(record.fact_id) from exc   # an updated entity gone since read is stale too
            raise

    async def op_applied(self, op_id: str) -> bool:
        """Whether a change with this op id was written: its marker exists in this bucket (one point read)."""
        doc = await self._read_raw(op_marker_id(op_id))
        return doc is not None and doc.get("doc_type") == "fact_op"

    async def op_marker(self, op_id: str) -> OpMarker | None:
        """The marker of a change with this op id, or None when it was never written (one point read)."""
        doc = await self._read_raw(op_marker_id(op_id))
        if doc is None or doc.get("doc_type") != "fact_op":
            return None
        seq = doc.get("seq")
        return OpMarker(seq if isinstance(seq, int) and not isinstance(seq, bool) else None)

    async def history(self, fact_id: str, *, after_seq: int = -1,
                      limit: int = HISTORY_DEFAULT_LIMIT) -> list[FactChange]:
        check_history_limit(limit)
        query = (f"SELECT TOP @n * FROM c WHERE {CLAUSE_CHANGES} AND {CLAUSE_CHANGE_OF_FACT} AND {CLAUSE_AFTER_SEQ} "
                 "ORDER BY c.seq ASC")
        params = [{"name": "@n", "value": limit}, {"name": "@fact_id", "value": fact_id},
                  {"name": "@after", "value": after_seq}]
        rows = await asyncio.to_thread(
            lambda: list(self._container.query_items(query=query, parameters=params, partition_key=self._pk))
        )
        return [change_from_state(row) for row in rows]

    async def set_vectors(self, fact_id: str, vectors: tuple[float, ...], *, expected_seq: int) -> bool:
        """Fill a memory's vectors only if it still has `expected_seq` and is unchanged since read (etag). Not a change:
        no change record. A lost race is skipped, never retried."""
        from azure.core import MatchConditions  # noqa: PLC0415
        from azure.cosmos.exceptions import CosmosAccessConditionFailedError  # noqa: PLC0415

        doc = await self._read_raw(fact_id)
        if doc is None or "doc_type" in doc or doc.get("seq", 0) != expected_seq:
            return False
        body = {key: value for key, value in doc.items() if key not in SYSTEM_KEYS}
        body["vector_embeddings"] = list(vectors)
        try:
            await asyncio.to_thread(lambda: self._container.replace_item(
                item=fact_id, body=body, etag=doc["_etag"], match_condition=MatchConditions.IfNotModified))
        except CosmosAccessConditionFailedError:
            return False
        return True

    async def upsert_entity(self, entity: EntityRecord) -> None:
        doc = self._stamp(entity_to_state(entity))
        await asyncio.to_thread(lambda: self._container.upsert_item(doc))

    async def replace_entities(self, updates: Sequence[EntityRecord], *, source: ChangeSource,
                               at: datetime) -> None:
        """Replace these entities, each at its seq plus one, and create each one's change record, in one transactional
        batch; all or none. The batch is the n conditional replaces (each only if its etag is still the `version` it
        carries), then the n record creates in the same order. A 404 or 412 at index i < n raises StaleWriteError
        naming the entity replaced at i; a 409 at index n <= i < 2n (that record id is taken) raises it naming the
        entity of record i - n. Any other failure is raised unchanged."""
        from azure.cosmos.exceptions import CosmosBatchOperationError  # noqa: PLC0415

        check_entity_replacements(updates)
        if not updates:
            return
        _, written, records = entity_writes((), updates, source=source, at=at)
        operations: list[tuple[Any, ...]] = [
            *[("replace", (u.entity_id, self._stamp(entity_to_state(u))), {"if_match_etag": u.version})
              for u in written],
            *[("create", (self._stamp(entity_change_to_state(r)),)) for r in records],
        ]
        try:
            await asyncio.to_thread(
                lambda: self._container.execute_item_batch(batch_operations=operations, partition_key=self._pk))
        except CosmosBatchOperationError as exc:
            n, index = len(written), exc.error_index
            if exc.status_code in (404, 412) and 0 <= index < n:
                raise StaleWriteError(written[index].entity_id) from exc
            if exc.status_code == 409 and n <= index < 2 * n:
                raise StaleWriteError(written[index - n].entity_id) from exc
            raise

    async def entity_history(self, entity_id: str, *, after_seq: int = -1,
                             limit: int = HISTORY_DEFAULT_LIMIT) -> list[EntityChange]:
        """This entity's change records with a seq above `after_seq`, in seq order, at most `limit` (one query)."""
        check_history_limit(limit)
        query = (f"SELECT TOP @n * FROM c WHERE {CLAUSE_ENTITY_CHANGES} AND {CLAUSE_CHANGE_OF_ENTITY} "
                 f"AND {CLAUSE_AFTER_SEQ} ORDER BY c.seq ASC")
        params = [{"name": "@n", "value": limit}, {"name": "@entity_id", "value": entity_id},
                  {"name": "@after", "value": after_seq}]
        rows = await asyncio.to_thread(
            lambda: list(self._container.query_items(query=query, parameters=params, partition_key=self._pk))
        )
        return [entity_change_from_state(row) for row in rows]

    async def read_entity(self, entity_id: str) -> EntityRecord | None:
        doc = await self._read_raw(entity_id)
        return entity_from_state(doc) if doc is not None and doc.get("doc_type") == "entity" else None

    async def read_entities(self, ids: Sequence[str]) -> list[EntityRecord]:
        """The entities with these ids, in one query, sorted by id; ids with no entity are skipped. At most
        READ_ENTITIES_MAX_IDS distinct ids."""
        distinct = check_entity_ids(ids)
        if not distinct:
            return []
        return await self._entities([CLAUSE_ENTITY_IDS], [{"name": "@ids", "value": distinct}])

    async def list_entities(self, *, type: str | None = None) -> list[EntityRecord]:
        if type is None:
            return await self._entities([], [])
        return await self._entities([CLAUSE_ENTITY_TYPE], [{"name": "@type", "value": type}])

    async def find_by_alias(self, type: str, alias: str) -> list[EntityRecord]:
        return await self._entities([CLAUSE_ENTITY_TYPE, CLAUSE_ALIAS],
                                    [{"name": "@type", "value": type}, {"name": "@alias", "value": alias_key(alias)}])

    async def find_by_aliases(self, keys: Iterable[str], *, limit: int = 50) -> list[EntityRecord]:
        """Entities of any type whose name or alias is one of `keys` (folded), in one query of at most 300 keys;
        ranked longest matching key first, then id, cut to `limit` (1-50). Each cap raises an event."""
        check_alias_limit(limit)
        used, given = alias_lookup_keys(keys)
        if given > len(used):
            self._events.count("aliases.keys_capped", given=given, used=len(used))
        if not used:
            return []
        query = f"SELECT TOP {ALIASES_MAX_READ + 1} * FROM c WHERE {CLAUSE_ENTITIES} AND {CLAUSE_ALIAS_ANY}"
        rows = await asyncio.to_thread(lambda: list(self._container.query_items(
            query=query, parameters=[{"name": "@keys", "value": used}], partition_key=self._pk)))
        if len(rows) > ALIASES_MAX_READ:
            self._events.count("aliases.read_capped")
            rows = rows[:ALIASES_MAX_READ]
        ranked = rank_alias_matches((entity_from_state(row) for row in rows), used)
        if len(ranked) > limit:
            self._events.count("aliases.limit_reached", limit=limit)
            ranked = ranked[:limit]
        return ranked

    async def find_by_identifier(self, kind: str, value: str) -> list[EntityRecord]:
        return await self._entities([CLAUSE_IDENTIFIER],
                                    [{"name": "@identifier", "value": identifier_key(kind, value)}])

    # --- helpers ---

    async def _entities(self, filters: list[str], params: list[dict[str, Any]]) -> list[EntityRecord]:
        query = "SELECT * FROM c WHERE " + " AND ".join([CLAUSE_ENTITIES, *filters])
        rows = await asyncio.to_thread(
            lambda: list(self._container.query_items(query=query, parameters=params or None, partition_key=self._pk))
        )
        return sorted((entity_from_state(row) for row in rows), key=lambda e: e.entity_id)

    async def _situational_read(self, filters: list[str], params: list[dict[str, Any]], query: str, limit: int, *,
                                order: str = ORDER_SITUATIONAL,
                                sort_key: Callable[[dict[str, Any]], Any] | None = None) -> list[FactRecord]:
        """Up to limit + 1 rows of named fields in `order`, sorted by `sort_key` (descending) when given, then cut to
        `limit`, counting `situational.limit_reached` with `query` when rows were dropped."""
        # Named fields, never `c`: vectors are ~22 KB each and up to limit + 1 rows are read.
        sql = f"SELECT TOP @n {_SEARCH_SELECT} FROM c WHERE {' AND '.join(filters)} {order}"
        params = [*params, {"name": "@n", "value": limit + 1}]
        rows = await asyncio.to_thread(
            lambda: list(self._container.query_items(query=sql, parameters=params, partition_key=self._pk)))
        if sort_key is not None:
            rows.sort(key=sort_key, reverse=True)
        if len(rows) > limit:
            self._events.count("situational.limit_reached", query=query, limit=limit)
            rows = rows[:limit]
        return [self._from_document(row) for row in rows]

    def _stamp(self, doc: dict[str, Any]) -> dict[str, Any]:
        return {**doc, "family_id": self._family_id, "user_id": self._scope, "category": "FACTS"}

    async def _read_raw(self, item_id: str) -> dict[str, Any] | None:
        from azure.cosmos.exceptions import CosmosResourceNotFoundError  # noqa: PLC0415

        try:
            return await asyncio.to_thread(lambda: self._container.read_item(item=item_id, partition_key=self._pk))
        except CosmosResourceNotFoundError:
            return None

    def _memory_filters(self, *, include_expired: bool, include_future: bool) -> tuple[list[str], list[dict[str, Any]]]:
        filters = [CLAUSE_MEMORY, CLAUSE_NOT_DELETED, CLAUSE_NOT_FORGOTTEN, CLAUSE_NOT_PURGED]
        if not include_expired:
            filters.append(CLAUSE_NOT_EXPIRED)
        if not include_future:
            filters.append(CLAUSE_STARTED)
        params = [] if include_expired and include_future else [
            {"name": "@now", "value": read_clock(self._clock).isoformat()}]
        return filters, params

    def _to_document(self, record: FactRecord) -> dict[str, Any]:
        doc: dict[str, Any] = {
            "family_id": self._family_id,
            "user_id": self._scope,
            "category": "FACTS",
            "is_shared": self._scope == "shared",
            **fact_state(record),
        }
        if record.vector_embeddings:
            doc["vector_embeddings"] = list(record.vector_embeddings)
        return doc

    def _from_document(self, doc: dict[str, Any]) -> FactRecord:
        return record_from_state(doc, now=read_clock(self._clock))
