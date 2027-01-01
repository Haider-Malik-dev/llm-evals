import json
import sqlite3
import time
from dataclasses import asdict, replace
from pathlib import Path

from llmevals.provider import Completion, Provider, Request

DEFAULT_CACHE_PATH = Path(".llmevals-cache.sqlite3")


class ResponseCache:
    """Completions stored in SQLite, keyed by a hash of everything that affects the output."""

    def __init__(self, path: str | Path = DEFAULT_CACHE_PATH) -> None:
        self.path = Path(path)
        self._db = sqlite3.connect(self.path)
        self._db.execute(
            "CREATE TABLE IF NOT EXISTS responses ("
            " key TEXT PRIMARY KEY, completion TEXT NOT NULL, created_at REAL NOT NULL)"
        )

    def get(self, key: str) -> Completion | None:
        row = self._db.execute("SELECT completion FROM responses WHERE key = ?", (key,)).fetchone()
        if row is None:
            return None
        try:
            return replace(Completion(**json.loads(row[0])), cached=True)
        except (TypeError, ValueError):
            return None  # from a version that kept something else

    def put(self, key: str, completion: Completion) -> None:
        payload = json.dumps(asdict(replace(completion, cached=False)))
        with self._db:  # commits, or rolls back when the write fails
            self._db.execute(
                "INSERT OR REPLACE INTO responses (key, completion, created_at) VALUES (?, ?, ?)",
                (key, payload, time.time()),
            )

    def close(self) -> None:
        self._db.close()


class CachedProvider:
    """Wraps any provider, so the judge's calls are cached the same way as generations."""

    def __init__(self, inner: Provider, cache: ResponseCache) -> None:
        self.inner = inner
        self.cache = cache
        self.name = inner.name
        self.not_kept = 0  # answers that could not be written to the cache, and why
        self.problem: sqlite3.Error | None = None

    async def complete(self, request: Request) -> Completion:
        # The provider name is part of the key so fake outputs never leak into real runs.
        key = f"{self.inner.name}:{request.cache_key()}"
        # Another run can hold the file and the disk can be full. Neither is a reason to fail the
        # case, least of all once its answer is paid for.
        try:
            hit = self.cache.get(key)
        except sqlite3.Error:
            hit = None
        if hit is not None:
            return hit
        completion = await self.inner.complete(request)
        try:
            self.cache.put(key, completion)
        except sqlite3.Error as exc:
            self.not_kept += 1
            self.problem = exc
        return completion
