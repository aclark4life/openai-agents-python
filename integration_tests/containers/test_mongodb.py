"""Real-server integration tests for MongoDBSession.

In CI (``make integration-tests-containers``) the server runs in a pinned
Docker image through Testcontainers. Locally, set
``OPENAI_AGENTS_INTEGRATION_MONGODB_URI`` to point these tests at an existing
deployment, for example one started with ``mongodb-runner``; that path needs
no Docker. When neither is available the module skips, which the strict
containers profile treats as a failure.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import time
import uuid
from collections.abc import AsyncIterator, Iterator, Sequence
from typing import Any, NamedTuple

import pytest

# Skip tests if the mongodb extra is not installed. This must run before any
# pymongo import, or collection fails instead of skipping.
pytest.importorskip("pymongo")

from openai.types.responses import (
    ResponseOutputItem,
    ResponseOutputMessage,
    ResponseOutputText,
)
from pymongo import MongoClient
from pymongo.asynchronous.mongo_client import AsyncMongoClient
from pymongo.errors import DocumentTooLarge, DuplicateKeyError

_ENV_URI = os.environ.get("OPENAI_AGENTS_INTEGRATION_MONGODB_URI")
if not _ENV_URI:
    # The container path additionally needs Docker and Testcontainers.
    pytest.importorskip("docker")
    pytest.importorskip("testcontainers")
if sys.platform == "win32":
    pytest.skip(
        "MongoDB Docker integration tests are not supported on Windows",
        allow_module_level=True,
    )

from agents import Agent, Runner  # noqa: E402
from agents.extensions.memory import MongoDBSession  # noqa: E402
from agents.memory.session_settings import SessionSettings  # noqa: E402
from agents.testing import ScriptedModel  # noqa: E402

if not _ENV_URI:
    from testcontainers.core.container import DockerContainer  # type: ignore[import-untyped]

# Multi-arch (linux/amd64 and linux/arm64) digest pinned 2026-12-08.
MONGO_IMAGE = (
    "mongodb/mongodb-community-server:8.0-ubi9"
    "@sha256:973c6a8fd1f9430e83fdf679ecc065130be20c9394f7dc546c11a3c516094ab9"
)

# The first test owns the module-scoped image pull and the readiness wait.
pytestmark = [pytest.mark.asyncio, pytest.mark.containers, pytest.mark.timeout(300)]

_WORKER_SCRIPT = """
import asyncio, json, sys

from pymongo.asynchronous.mongo_client import AsyncMongoClient
from pymongo.errors import DuplicateKeyError

from agents.extensions.memory import MongoDBSession


async def run_worker() -> None:
    mode, uri, database, session_id, tag, count = sys.argv[1:7]
    count = int(count)
    client = AsyncMongoClient(uri)
    session = MongoDBSession(session_id, client=client, database=database)
    try:
        if mode == "add":
            batch = [{"role": "user", "content": f"{tag}-{i}"} for i in range(count)]
            # Two processes upserting the same missing session_id can both miss
            # and collide on the unique index. MongoDB documents a single retry
            # as the remedy; the adapter itself has no retry.
            try:
                await session.add_items(batch)
            except DuplicateKeyError:
                await session.add_items(batch)
        elif mode == "pop":
            for _ in range(count):
                item = await session.pop_item()
                if item is None:
                    break
                print(json.dumps(item), flush=True)
        elif mode == "add_turns":
            # One add_items call per turn of two items, like a real agent run.
            # The first turn can race the concurrent creation of the session
            # metadata document; a single retry is the documented remedy.
            for turn in range(count):
                batch = [
                    {"role": "user", "content": f"{tag}-turn-{turn}-user"},
                    {"role": "user", "content": f"{tag}-turn-{turn}-reply"},
                ]
                try:
                    await session.add_items(batch)
                except DuplicateKeyError:
                    await session.add_items(batch)
        else:
            raise SystemExit(f"unknown worker mode: {mode}")
    finally:
        await client.close()


asyncio.run(run_worker())
"""


class Store(NamedTuple):
    """Per-test MongoDB resources: a shared client plus a scratch database."""

    client: AsyncMongoClient[Any]
    database: str


def get_text_message(content: str) -> ResponseOutputItem:
    return ResponseOutputMessage(
        id="1",
        type="message",
        role="assistant",
        content=[
            ResponseOutputText(
                text=content,
                type="output_text",
                annotations=[],
                logprobs=[],
            )
        ],
        status="completed",
    )


def user_item(content: str) -> dict[str, str]:
    return {"role": "user", "content": content}


def make_session(
    store: Store,
    session_id: str,
    **kwargs: Any,
) -> MongoDBSession:
    return MongoDBSession(session_id, client=store.client, database=store.database, **kwargs)


def contents(items: Sequence[Any]) -> list[str]:
    return [item["content"] for item in items]


async def run_workers_concurrently(
    mode: str,
    mongodb_uri: str,
    store: Store,
    session_id: str,
    tags: Sequence[str],
    count: int,
) -> list[list[dict[str, Any]]]:
    """Run cross-process workers at the same time and return their outputs."""
    procs = [
        await asyncio.create_subprocess_exec(
            sys.executable,
            "-c",
            _WORKER_SCRIPT,
            mode,
            mongodb_uri,
            store.database,
            session_id,
            tag,
            str(count),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        for tag in tags
    ]
    outputs: list[list[dict[str, Any]]] = []
    for proc in procs:
        stdout, stderr = await proc.communicate()
        if proc.returncode != 0:
            raise AssertionError(f"worker {mode} failed:\n{stderr.decode(errors='replace')}")
        outputs.append([json.loads(line) for line in stdout.decode().splitlines() if line])
    return outputs


@pytest.fixture(scope="module")
def mongodb_uri() -> Iterator[str]:
    """Resolve the mongod under test: the environment URI, or a pinned container."""
    if _ENV_URI:
        yield _ENV_URI
        return

    import docker  # type: ignore[import-untyped]
    from docker.errors import DockerException  # type: ignore[import-untyped]

    client = None
    try:
        client = docker.from_env()
        client.ping()
    except DockerException:
        pytest.skip("Docker daemon is not available; skipping MongoDB integration tests")
    finally:
        if client is not None:
            client.close()

    container = DockerContainer(MONGO_IMAGE).with_exposed_ports(27017)
    try:
        container.start()
        host = container.get_container_host_ip()
        port = container.get_exposed_port(27017)
        uri = f"mongodb://{host}:{port}"

        # Readiness is the observable state: the server answers a ping.
        deadline = time.monotonic() + 60
        last_error: Exception | None = None
        while time.monotonic() < deadline:
            probe = MongoClient(uri, serverSelectionTimeoutMS=2000)
            try:
                probe.admin.command("ping")
                break
            # Any error here means the server is not ready yet; keep polling.
            except Exception as error:
                last_error = error
                time.sleep(0.5)
            finally:
                probe.close()
        else:
            pytest.fail(f"mongod container did not answer a ping within 60s: {last_error}")

        yield uri
    finally:
        container.stop()


@pytest.fixture
async def store(mongodb_uri: str) -> AsyncIterator[Store]:
    """Give each test an independent client and a scratch database it drops afterwards."""
    client = AsyncMongoClient(mongodb_uri)
    database = f"agents_it_{uuid.uuid4().hex[:12]}"
    try:
        yield Store(client=client, database=database)
    finally:
        await client.drop_database(database)
        await client.close()


async def test_index_creation_and_metadata_uniqueness(store: Store) -> None:
    """The first write creates the documented indexes, and session_id stays unique."""
    session = make_session(store, "indexes")
    await session.add_items([user_item("first")])

    session_indexes = await store.client[store.database]["agent_sessions"].index_information()
    assert "session_id_1" in session_indexes
    assert session_indexes["session_id_1"].get("unique") is True

    message_indexes = await store.client[store.database]["agent_messages"].index_information()
    assert "session_id_1_generation_1_seq_1" in message_indexes

    # A second metadata document for the same session must be rejected by the unique index.
    with pytest.raises(DuplicateKeyError):
        await store.client[store.database]["agent_sessions"].insert_one(
            {"session_id": "indexes", "_seq": 99}
        )


async def test_ordering_limits_and_configured_names(store: Store) -> None:
    """Custom collection names apply everywhere, and limits return the latest items in order."""
    session = make_session(
        store,
        "ordering",
        sessions_collection="meta",
        messages_collection="history",
    )
    await session.add_items([user_item("one"), user_item("two")])
    await session.add_items([user_item("three")])
    await session.add_items([user_item("four"), user_item("five")])

    assert contents(await session.get_items()) == ["one", "two", "three", "four", "five"]
    assert contents(await session.get_items(limit=2)) == ["four", "five"]
    assert contents(await session.get_items(limit=0)) == []

    # Metadata and messages live only under the configured names.
    databases = await store.client.list_database_names()
    assert store.database in databases
    collection_names = await store.client[store.database].list_collection_names()
    assert {"meta", "history"} <= set(collection_names)

    # A settings-level limit applies when no explicit limit is passed, and an
    # explicit limit still overrides it.
    limited = make_session(store, "limited", session_settings=SessionSettings(limit=3))
    await limited.add_items([user_item(f"item-{i}") for i in range(6)])
    assert contents(await limited.get_items()) == ["item-3", "item-4", "item-5"]
    assert contents(await limited.get_items(limit=1)) == ["item-5"]


async def test_oversized_batch_fails_atomically(store: Store) -> None:
    """A batch above the 16 MB document limit stores nothing and keeps earlier history."""
    session = make_session(store, "oversized")
    await session.add_items([user_item("kept")])

    # One serialized item comfortably above the 16 MB BSON document limit.
    oversized = user_item("x" * (17 * 1024 * 1024))
    with pytest.raises(DocumentTooLarge):
        await session.add_items([oversized, user_item("never stored")])

    documents = await store.client[store.database]["agent_messages"].count_documents(
        {"session_id": "oversized"}
    )
    assert documents == 1
    assert contents(await session.get_items()) == ["kept"]


async def test_concurrent_first_writers_cross_process(store: Store, mongodb_uri: str) -> None:
    """Two processes creating the same new session keep every item, batch-atomic and ordered."""
    session_id = "first-write-race"
    await run_workers_concurrently("add", mongodb_uri, store, session_id, tags=("a", "b"), count=10)

    session = make_session(store, session_id)
    items = contents(await session.get_items())

    # Each worker wrote one logical batch, so history is one block then the other,
    # each block internally ordered. No item is lost or duplicated.
    block_a = [f"a-{i}" for i in range(10)]
    block_b = [f"b-{i}" for i in range(10)]
    assert items in (block_a + block_b, block_b + block_a)

    # The two batch documents hold distinct, strictly ordered sequence numbers.
    seqs = [
        doc["seq"]
        async for doc in store.client[store.database]["agent_messages"]
        .find({"session_id": session_id}, {"seq": 1})
        .sort("seq", 1)
    ]
    assert len(seqs) == 2
    assert seqs[0] < seqs[1]


async def test_concurrent_tail_pops_cross_process(store: Store, mongodb_uri: str) -> None:
    """Two processes popping the same tail never return the same item."""
    session_id = "pop-race"
    session = make_session(store, session_id)
    await session.add_items([user_item(f"pop-{i}") for i in range(8)])

    first, second = await run_workers_concurrently(
        "pop", mongodb_uri, store, session_id, tags=("a", "b"), count=8
    )

    popped = contents(first) + contents(second)
    assert len(popped) == len(set(popped)), "an item was returned to both poppers"
    assert sorted(popped) == sorted(f"pop-{i}" for i in range(8))
    assert contents(await session.get_items()) == []


async def test_corrupt_record_isolation(store: Store) -> None:
    """A malformed record is skipped by reads; pop consumes it without deleting valid history."""
    session_id = "corrupt"
    session = make_session(store, session_id)
    await session.add_items([user_item("valid-1"), user_item("valid-2"), user_item("valid-3")])

    # A scalar message_data cannot deserialize; both read paths must skip it.
    await store.client[store.database]["agent_messages"].insert_one(
        {"session_id": session_id, "generation": 0, "seq": 99, "message_data": 12345}
    )

    assert contents(await session.get_items()) == ["valid-1", "valid-2", "valid-3"]

    # pop_item claims the corrupt newest record first, cannot deserialize it,
    # drops it, and returns the newest valid item instead.
    assert contents([await session.pop_item()]) == ["valid-3"]
    assert contents(await session.get_items()) == ["valid-1", "valid-2"]

    # The valid batch document survives intact with its remaining two items.
    survivors = (
        await store.client[store.database]["agent_messages"]
        .find({"session_id": session_id})
        .to_list(1)
    )
    assert len(survivors) == 1
    # The adapter serializes items with compact JSON separators.
    assert survivors[0]["message_data"] == [
        json.dumps(user_item("valid-1"), separators=(",", ":")),
        json.dumps(user_item("valid-2"), separators=(",", ":")),
    ]


async def test_clear_session_generation_semantics(store: Store) -> None:
    """clear_session hides current and legacy history; new writes use the new generation."""
    session_id = "generations"
    session = make_session(store, session_id)
    await session.add_items([user_item("old-1"), user_item("old-2")])

    # A legacy document without a generation field stays readable before the clear.
    await store.client[store.database]["agent_messages"].insert_one(
        {"session_id": session_id, "seq": 50, "message_data": json.dumps(user_item("legacy"))}
    )
    assert contents(await session.get_items()) == ["old-1", "old-2", "legacy"]

    await session.clear_session()
    assert contents(await session.get_items()) == []

    await session.add_items([user_item("new-1")])
    # The clear physically deleted the legacy generation-less record, and reads
    # return only the new generation.
    assert contents(await session.get_items()) == ["new-1"]


async def test_cancellation_leaves_no_partial_batch(store: Store) -> None:
    """A cancelled add_items settles all-or-nothing and leaves the session usable."""
    session = make_session(store, "cancellation")
    batch_size = 3

    for attempt in range(6):
        batch = [user_item(f"attempt-{attempt}-{i}") for i in range(batch_size)]
        task = asyncio.create_task(session.add_items(batch))
        if attempt % 2 == 0:
            # Give the task a turn so the mutation starts before cancellation.
            await asyncio.sleep(0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        # Every attempt is either fully stored or fully absent. An attempt
        # cancelled before its mutation starts stores nothing, so the stored
        # attempts are an ordered subset: complete blocks, each internally in
        # order, appearing in attempt order with no repeats.
        stored = contents(await session.get_items())
        assert len(stored) % batch_size == 0, f"partial batch after attempt {attempt}: {stored}"
        blocks = [stored[i : i + batch_size] for i in range(0, len(stored), batch_size)]
        attempt_numbers = [int(block[0].split("-")[1]) for block in blocks]
        for block in blocks:
            prefix = block[0].rsplit("-", 1)[0]
            assert block == [f"{prefix}-{j}" for j in range(batch_size)]
        assert attempt_numbers == sorted(set(attempt_numbers))

    # The session remains usable and a normal write lands intact.
    await session.add_items([user_item("final")])
    assert contents(await session.get_items())[-1] == "final"


async def test_close_ownership(store: Store, mongodb_uri: str) -> None:
    """close() only terminates a client the session owns; injected clients stay caller-owned."""
    injected = make_session(store, "injected")
    await injected.add_items([user_item("shared")])
    await injected.close()

    # The caller-owned client keeps serving new sessions after a no-op close.
    reused = make_session(store, "reused")
    await reused.add_items([user_item("after close")])
    assert contents(await reused.get_items()) == ["after close"]

    owned = MongoDBSession.from_uri(
        session_id="owned",
        uri=mongodb_uri,
        database=store.database,
    )
    await owned.add_items([user_item("owned")])
    await owned.close()
    with pytest.raises(RuntimeError):
        await owned.add_items([user_item("rejected")])


async def test_runner_roundtrip_persists_turns(store: Store) -> None:
    """Runner persists each turn, resumes across a fresh session object, and feeds history back."""
    agent = Agent(name="mongodb-it", model=ScriptedModel())
    session_id = "runner-roundtrip"
    session = make_session(store, session_id)
    await session.clear_session()

    agent.model.enqueue([get_text_message("San Francisco")])
    result1 = await Runner.run(agent, "What city is the Golden Gate Bridge in?", session=session)
    assert result1.final_output == "San Francisco"

    # The first turn is already persisted before the second run starts.
    first_turn = await session.get_items()
    assert any("Golden Gate Bridge" in str(item.get("content", "")) for item in first_turn)

    agent.model.enqueue([get_text_message("California")])
    result2 = await Runner.run(agent, "What state is it in?", session=session)
    assert result2.final_output == "California"

    last_input = agent.model.calls[-1].input
    assert len(last_input) > 1
    assert any("Golden Gate Bridge" in str(item.get("content", "")) for item in last_input)

    # A fresh session object on the same client reads the full two-turn history.
    fresh = make_session(store, session_id)
    history = await fresh.get_items()
    assert any("Golden Gate Bridge" in str(item.get("content", "")) for item in history)
    assert any("What state is it in?" in str(item.get("content", "")) for item in history)


async def test_performance_cost_shape(store: Store, mongodb_uri: str) -> None:
    """Report the adapter's measured cost shape against a real server.

    Timings are printed, not asserted: local numbers characterize the cost
    shape (round trips per turn, latency growth with history size, concurrent
    writer throughput), not Atlas cluster-tier scaling. The assertions cover
    the correctness outcomes the measurements depend on.
    """
    session = make_session(store, "benchmark")

    # One write warms the index-creation path out of the measurements.
    await session.add_items([user_item("warm-up")])

    # Sequential turns: each add_items is one logical turn of two items and
    # costs two round trips (seq reservation plus one document insert).
    turns = 200
    start = time.perf_counter()
    for turn in range(turns):
        await session.add_items([user_item(f"turn-{turn}-user"), user_item(f"turn-{turn}-reply")])
    sequential_seconds = time.perf_counter() - start

    history = contents(await session.get_items())
    assert len(history) == turns * 2 + 1
    assert history[0] == "warm-up"
    assert history[-1] == f"turn-{turns - 1}-reply"

    # Unbounded reads scan the full history; limited reads use the indexed
    # descending-window path.
    async def mean_read_seconds(limit: int | None) -> float:
        durations = []
        for _ in range(10):
            read_start = time.perf_counter()
            await session.get_items(limit=limit)
            durations.append(time.perf_counter() - read_start)
        return sum(durations) / len(durations)

    assert len(await session.get_items(limit=50)) == 50
    full_read_seconds = await mean_read_seconds(None)
    limited_read_seconds = await mean_read_seconds(50)

    # Four processes write turns to one session at the same time. The wall
    # time includes worker startup, so it bounds real deployment throughput
    # from below.
    workers = ("w0", "w1", "w2", "w3")
    turns_per_worker = 50
    concurrent_session = "benchmark-concurrent"
    start = time.perf_counter()
    await run_workers_concurrently(
        "add_turns",
        mongodb_uri,
        store,
        concurrent_session,
        tags=workers,
        count=turns_per_worker,
    )
    concurrent_seconds = time.perf_counter() - start

    concurrent = make_session(store, concurrent_session)
    merged = contents(await concurrent.get_items())
    assert len(merged) == len(workers) * turns_per_worker * 2
    for tag in workers:
        stream = [item for item in merged if item.startswith(f"{tag}-")]
        assert stream == [
            f"{tag}-turn-{turn}-{part}"
            for turn in range(turns_per_worker)
            for part in ("user", "reply")
        ]

    print(
        "\nMONGODB_SESSION_BENCHMARK"
        f" items={turns * 2 + 1}"
        f" sequential_turns_per_second={turns / sequential_seconds:.1f}"
        f" mean_turn_seconds={sequential_seconds / turns:.4f}"
        f" mean_full_read_seconds={full_read_seconds:.4f}"
        f" mean_limited_read_seconds={limited_read_seconds:.4f}"
        f" concurrent_turns_per_second={len(workers) * turns_per_worker / concurrent_seconds:.1f}"
        f" workers={len(workers)}"
    )
