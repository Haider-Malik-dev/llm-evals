import sqlite3
from contextlib import closing
from dataclasses import replace

import pytest

from llmevals.cache import CachedProvider, ResponseCache
from llmevals.provider import FakeProvider, Request

REQUEST = Request(model="claude-haiku-5-5", prompt="2+2?", max_tokens=100, effort="low")


@pytest.fixture
def cache(tmp_path):
    cache = ResponseCache(tmp_path / "cache.sqlite3")
    yield cache
    cache.close()


async def test_second_identical_request_is_served_from_cache(cache):
    inner = FakeProvider(lambda r: "4", delay_ms=5)
    provider = CachedProvider(inner, cache)

    first = await provider.complete(REQUEST)
    second = await provider.complete(REQUEST)

    assert len(inner.calls) == 1
    assert not first.cached and second.cached
    assert second.text == "4"
    # Keep the original latency so cached re-runs still report realistic percentiles.
    assert second.latency_ms == first.latency_ms > 0


@pytest.mark.parametrize(
    "changed",
    [
        replace(REQUEST, model="claude-opus-5-5"),
        replace(REQUEST, prompt="3+3?"),
        replace(REQUEST, system="Be terse."),
        replace(REQUEST, effort="high"),
        replace(REQUEST, max_tokens=200),
        replace(REQUEST, output_schema={"type": "object"}),
    ],
)
async def test_any_parameter_change_is_a_miss(cache, changed):
    inner = FakeProvider(lambda r: "x")
    provider = CachedProvider(inner, cache)
    await provider.complete(REQUEST)
    result = await provider.complete(changed)
    assert not result.cached and len(inner.calls) == 2


async def test_cache_persists_across_instances(tmp_path):
    path = tmp_path / "cache.sqlite3"
    first = ResponseCache(path)
    await CachedProvider(FakeProvider(lambda r: "kept"), first).complete(REQUEST)
    first.close()

    reopened = ResponseCache(path)
    inner = FakeProvider(lambda r: "fresh")
    result = await CachedProvider(inner, reopened).complete(REQUEST)
    reopened.close()
    assert result.text == "kept" and result.cached and inner.calls == []


async def test_an_answer_survives_a_cache_that_another_program_holds(cache):
    cache._db.execute("PRAGMA busy_timeout = 10")  # the default waits for five seconds
    provider = CachedProvider(FakeProvider(lambda r: "4"), cache)
    with closing(sqlite3.connect(cache.path, isolation_level=None)) as other:
        other.execute("BEGIN EXCLUSIVE")
        assert (await provider.complete(REQUEST)).text == "4"
        other.execute("ROLLBACK")
    assert provider.not_kept == 1 and "locked" in str(provider.problem)

    await provider.complete(REQUEST)  # nothing is left open, so the next answer is kept
    assert (await provider.complete(REQUEST)).cached
    assert provider.not_kept == 1


async def test_an_entry_it_cannot_read_is_asked_for_again(cache):
    provider = CachedProvider(FakeProvider(lambda r: "4"), cache)
    await provider.complete(REQUEST)
    cache._db.execute("""UPDATE responses SET completion = '{"answer": "4"}'""")
    assert not (await provider.complete(REQUEST)).cached
    assert (await provider.complete(REQUEST)).cached


async def test_entries_are_namespaced_by_provider(cache):
    await CachedProvider(FakeProvider(lambda r: "fake"), cache).complete(REQUEST)
    other = FakeProvider(lambda r: "real")
    other.name = "claude"
    result = await CachedProvider(other, cache).complete(REQUEST)
    assert result.text == "real" and not result.cached
