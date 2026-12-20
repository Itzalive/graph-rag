"""about_entities (0.9.0, forrest-assistant #107 S2), run against both recorded backends from one case table."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta, timezone

import pytest

from graph_rag.adapters.cosmos import CosmosFactBackend
from graph_rag.adapters.in_memory_facts import InMemoryFactBackend
from graph_rag.facts import FactRecord
from cosmos_fake import FakeContainer          # tests/ is on sys.path
from recording_events import RecordingEvents

NOW = datetime(2031, 5, 2, 12, 0, tzinfo=UTC)   # far from the real date: a read of the wall clock is caught
PLUS_ONE = timezone(timedelta(hours=1))
ANN, BOB, CAT = "person-ann", "person-bob", "person-cat"
BORN = {"name": "born", "value": "2019-04-02"}


class _Spy(FakeContainer):
    def __init__(self) -> None:
        super().__init__()
        self.queries: list[tuple[str, dict, list]] = []

    def query_items(self, query, parameters=None, partition_key=None):
        self.queries.append((query, {p["name"]: p["value"] for p in parameters or []}, partition_key))
        return super().query_items(query, parameters=parameters, partition_key=partition_key)


@dataclass
class Bucket:
    backend: object
    events: RecordingEvents
    container: _Spy | None


@pytest.fixture(params=["memory", "cosmos"])
def bucket(request) -> Bucket:
    events = RecordingEvents()
    if request.param == "memory":
        return Bucket(InMemoryFactBackend(clock=lambda: NOW, events=events), events, None)
    container = _Spy()
    return Bucket(CosmosFactBackend(container=container, family_id="fam1", clock=lambda: NOW, events=events),
                  events, container)


def _mem(fact_id: str, *, about: tuple[str, ...] = (ANN,), attribute: object = None, **fields) -> FactRecord:
    extras = {} if attribute is None else {"attribute": attribute}
    return FactRecord(fact_id=fact_id, body=f"memory {fact_id}", created_at=NOW, updated_at=NOW, kind="fact",
                      about=about, extras=extras, vector_embeddings=(1.0, 0.0), **fields)


def _at(minute: int, tz=UTC) -> datetime:
    return datetime(2031, 5, 1, 9, 0, tzinfo=tz) + timedelta(minutes=minute)


async def _seed(bucket: Bucket, *records: FactRecord) -> None:
    for record in records:
        await bucket.backend.upsert_fact(record)


async def _ids(bucket: Bucket, *args, **kwargs) -> list[str]:
    return [r.fact_id for r in await bucket.backend.about_entities(*args, **kwargs)]


# (case id, memories, call args, call kwargs, expected ids in order). Memories with no last_changed_at come back by
# id descending, so an expected list reads z to a.
CASES = [
    ("about-any-id", [_mem("m1"), _mem("m2", about=(BOB,)), _mem("m3", about=(CAT, ANN)), _mem("m4", about=(CAT,))],
     ([ANN, BOB],), {}, ["m3", "m2", "m1"]),
    ("mentions-alone-never", [_mem("m1"), _mem("m2", about=(CAT,), mentions=(ANN,)), _mem("m3", about=(), mentions=(ANN,))],
     ([ANN],), {}, ["m1"]),
    ("no-about-left-out", [_mem("m1"), _mem("m2", about=())], ([ANN],), {}, ["m1"]),
    ("topic", [_mem("m1", topics=("school", "health")), _mem("m2", topics=("sport",)), _mem("m3")],
     ([ANN],), {"topics": ("health", "travel")}, ["m1"]),
    ("fact-type", [_mem("m1", fact_type="identity"), _mem("m2", fact_type="preference"), _mem("m3")],
     ([ANN],), {"fact_types": ["identity", "contact"]}, ["m1"]),
    ("attribute", [_mem("m1", attribute=BORN), _mem("m2", attribute={"name": "school", "value": "Oak"}),
                   _mem("m3", attribute="born"), _mem("m4", attribute=["born"]), _mem("m5")],
     ([ANN],), {"attribute": "born"}, ["m1"]),
    ("all-together", [
        _mem("m1", topics=("health",), fact_type="identity", attribute=BORN),
        _mem("m2", topics=("health",), fact_type="identity"),
        _mem("m3", topics=("health",), attribute=BORN),
        _mem("m4", fact_type="identity", attribute=BORN),
        _mem("m5", about=(BOB,), topics=("health",), fact_type="identity", attribute=BORN)],
     ([ANN],), {"topics": ["health"], "fact_types": ["identity"], "attribute": "born"}, ["m1"]),
    ("current-only", [
        _mem("live"),
        _mem("deleted", deleted=True),
        _mem("forgotten", forgotten_at=NOW),
        _mem("purged", purged_at=NOW),
        _mem("ended", valid_until=NOW - timedelta(days=1), validity_basis="ended"),
        _mem("ends-later", lifespan="dated", valid_until=NOW + timedelta(days=1), validity_basis="stated"),
        _mem("future", valid_from=NOW + timedelta(days=1), validity_basis="stated"),
        _mem("started", valid_from=NOW - timedelta(days=1), validity_basis="stated")],
     ([ANN],), {}, ["started", "live", "ends-later"]),
    ("newest-first-tie-by-larger-id-none-last", [
        _mem("a", last_changed_at=_at(10)), _mem("b", last_changed_at=_at(30)), _mem("c", last_changed_at=_at(10)),
        _mem("d"), _mem("e"), _mem("f", last_changed_at=_at(20))],
     ([ANN],), {}, ["b", "f", "c", "a", "e", "d"]),
    ("plus-one-stamp-orders-by-its-string", [   # R9: 10:30+01:00 is 09:30 UTC, yet "10:30" sorts above "10:00"
        _mem("a", last_changed_at=datetime(2031, 5, 1, 10, 0, tzinfo=UTC)),
        _mem("b", last_changed_at=datetime(2031, 5, 1, 10, 30, tzinfo=PLUS_ONE))],
     ([ANN],), {}, ["b", "a"]),
    ("limit-keeps-most-recent", [_mem(f"m{i}", last_changed_at=_at(i)) for i in range(3)],
     ([ANN],), {"limit": 2}, ["m2", "m1"]),
]


@pytest.mark.parametrize("memories, args, kwargs, expected", [case[1:] for case in CASES],
                         ids=[case[0] for case in CASES])
async def test_about_entities_returns_the_current_matching_memories_in_order(bucket, memories, args, kwargs,
                                                                             expected):   # AC9
    await _seed(bucket, *memories)
    assert await _ids(bucket, *args, **kwargs) == expected


async def test_more_than_a_hundred_matches_give_the_hundred_most_recent_and_count_once(bucket):   # AC9b
    await _seed(bucket, *[_mem(f"m{i:03}", last_changed_at=_at(i)) for i in range(101)])
    ids = await _ids(bucket, [ANN])
    assert ids == [f"m{i:03}" for i in range(100, 0, -1)]
    assert bucket.events.events == [("situational.limit_reached", {"query": "about_entities", "limit": 100})]


async def test_a_hundred_matches_are_all_returned_with_no_event(bucket):   # AC9b: the threshold
    await _seed(bucket, *[_mem(f"m{i:03}", last_changed_at=_at(i)) for i in range(100)])
    assert len(await _ids(bucket, [ANN])) == 100
    assert bucket.events.events == []


async def test_records_carry_no_vectors_and_keep_their_fields(bucket):   # AC9: named fields only
    await _seed(bucket, _mem("m1", about=(ANN, BOB), mentions=(CAT,), topics=("health",), fact_type="identity",
                             attribute=BORN, last_changed_at=_at(5)))
    [record] = await bucket.backend.about_entities([BOB])
    assert record.vector_embeddings is None
    assert (record.about, record.mentions, record.topics, record.fact_type, record.extras["attribute"],
            record.last_changed_at) == ((ANN, BOB), (CAT,), ("health",), "identity", BORN, _at(5))


@pytest.mark.parametrize("args, kwargs, error", [
    (([ANN],), {"limit": 0}, ValueError),
    (([ANN],), {"limit": 101}, ValueError),
    (([f"person-{i}" for i in range(201)],), {}, ValueError),
    (([ANN],), {"topics": [f"t{i}" for i in range(21)]}, ValueError),
    (([ANN],), {"fact_types": [f"f{i}" for i in range(21)]}, ValueError),
    (([ANN],), {"attribute": ""}, ValueError),
    (([],), {}, ValueError),
    ((ANN,), {}, TypeError),                       # a string reads as its characters
    (([ANN],), {"topics": "health"}, TypeError),
    (([ANN],), {"fact_types": "identity"}, TypeError),
], ids=["limit-0", "limit-101", "ids-201", "topics-21", "fact-types-21", "empty-attribute", "no-ids", "string-ids",
        "string-topics", "string-fact-types"])
async def test_about_entities_bounds_are_checked_before_any_read(bucket, args, kwargs, error):
    if bucket.container is not None:
        bucket.container.query_items = _no_read
    with pytest.raises(error):
        await bucket.backend.about_entities(*args, **kwargs)


async def test_the_thresholds_pass_and_repeats_count_once(bucket):
    await _seed(bucket, _mem("m1", topics=("t0",), fact_type="f0"))
    ids = [ANN, *[f"person-{i}" for i in range(199)], ANN]
    topics = [f"t{i}" for i in range(20)] + ["t0"]
    fact_types = [f"f{i}" for i in range(20)] + ["f0"]
    assert await _ids(bucket, ids, topics=topics, fact_types=fact_types, limit=1) == ["m1"]
    assert await _ids(bucket, [ANN], limit=100) == ["m1"]


def _no_read(*args, **kwargs):
    raise AssertionError("a refused call must not read")


async def test_cosmos_reads_named_fields_in_the_range_indexed_order():
    container = _Spy()
    backend = CosmosFactBackend(container=container, family_id="fam1", clock=lambda: NOW)
    await backend.about_entities([BOB, ANN, BOB], topics=["sport", "health"], fact_types=["identity"],
                                 attribute="born", limit=7)
    [(query, params, pk)] = container.queries
    select = query.split(" FROM c ", 1)[0]
    assert select.startswith("SELECT TOP @n c.id, c.fact, ") and "vector_embeddings" not in select
    assert "c.about" in select and "c.attribute" in select and "c.last_changed_at" in select
    assert query.endswith(" ORDER BY c.last_changed_at DESC")   # one field: the /* range index serves it
    assert (params["@n"], params["@entity_ids"], params["@topics"], params["@fact_types"], params["@attribute"]) == (
        8, [ANN, BOB], ["health", "sport"], ["identity"], "born")
    assert "@now" in params and pk == ["fam1", "shared", "FACTS"]


async def test_cosmos_sends_the_filter_clauses_as_written():   # the fake reads clauses by name: pin their text
    container = _Spy()
    backend = CosmosFactBackend(container=container, family_id="fam1", clock=lambda: NOW)
    await backend.about_entities([ANN], topics=["health"], fact_types=["identity"], attribute="born")
    [(query, _, _)] = container.queries
    for clause in ("EXISTS(SELECT VALUE a FROM a IN c.about WHERE ARRAY_CONTAINS(@entity_ids, a))",
                   "EXISTS(SELECT VALUE t FROM t IN c.topics WHERE ARRAY_CONTAINS(@topics, t))",
                   "ARRAY_CONTAINS(@fact_types, c.fact_type)",
                   "c.attribute.name = @attribute",
                   "(NOT IS_DEFINED(c.deleted) OR c.deleted != true)",
                   "(NOT IS_DEFINED(c.valid_until) OR IS_NULL(c.valid_until) OR c.valid_until > @now)",
                   "(NOT IS_DEFINED(c.valid_from) OR IS_NULL(c.valid_from) OR c.valid_from <= @now)"):
        assert f" {clause} " in query, clause


async def test_cosmos_leaves_out_the_clauses_of_filters_not_given():
    container = _Spy()
    backend = CosmosFactBackend(container=container, family_id="fam1", clock=lambda: NOW)
    await backend.about_entities([ANN])
    [(query, params, _)] = container.queries
    assert "@topics" not in query and "@fact_types" not in query and "@attribute" not in query
    assert set(params) == {"@now", "@entity_ids", "@n"}


async def test_cosmos_sends_values_as_parameters_never_in_the_query():   # trust boundary
    container = _Spy()
    backend = CosmosFactBackend(container=container, family_id="fam1", clock=lambda: NOW)
    await backend.about_entities(["per'son"], topics=['hea"lth'], fact_types=["iden'tity"], attribute="bo'rn")
    [(query, params, _)] = container.queries
    for value in ("per'son", 'hea"lth', "iden'tity", "bo'rn"):
        assert value not in query
    assert (params["@entity_ids"], params["@topics"], params["@fact_types"], params["@attribute"]) == (
        ["per'son"], ['hea"lth'], ["iden'tity"], "bo'rn")


async def test_cosmos_breaks_ties_by_id_within_the_rows_read():   # K4: limit + 1 rows, then the tie-break, then the cut
    container = _Spy()
    backend = CosmosFactBackend(container=container, family_id="fam1", clock=lambda: NOW)
    for fact_id in ("a", "b", "c"):
        await backend.upsert_fact(_mem(fact_id, last_changed_at=_at(0)))
    # Cosmos gives equal values no order; the fake answers them in ascending id, so the two rows read are a and b.
    assert [r.fact_id for r in await backend.about_entities([ANN], limit=1)] == ["b"]
    assert [r.fact_id for r in await backend.about_entities([ANN], limit=2)] == ["c", "b"]


async def test_cosmos_puts_a_null_time_after_every_time_and_a_missing_one_last():   # Cosmos type order
    container = _Spy()
    backend = CosmosFactBackend(container=container, family_id="fam1", clock=lambda: NOW)
    for fact_id in ("a", "b", "c", "d"):
        await backend.upsert_fact(_mem(fact_id, last_changed_at=_at(0) if fact_id == "a" else None))
    (doc,) = [d for d in container.docs.values() if d["id"] == "b"]
    doc["last_changed_at"] = None   # graph-rag never writes a null; another writer could
    # limit 2 reads a, b (null), c (missing); the adapter ranks null and missing alike, by id: a, c, b; cut to two.
    assert [r.fact_id for r in await backend.about_entities([ANN], limit=2)] == ["a", "c"]
    assert [r.fact_id for r in await backend.about_entities([ANN], limit=4)] == ["a", "d", "c", "b"]
