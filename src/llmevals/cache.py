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
        return replace(Completion(**json.loads(row[0])), cached=True)

    def put(self, key: str, completion: Completion) -> None:
        payload = json.dumps(asdict(replace(completion, cached=False)))
        self._db.execute(
            "INSERT OR REPLACE INTO responses (key, completion, created_at) VALUES (?, ?, ?)",
            (key, payload, time.time()),
        )
        self._db.commit()

    def close(self) -> None:
        self._db.close()


class CachedProvider:
    """Wraps any provider, so the judge's calls are cached the same way as generations."""

    def __init__(self, inner: Provider, cache: ResponseCache) -> None:
        self.inner = inner
        self.cache = cache
        self.name = inner.name

    async def complete(self, request: Request) -> Completion:
        # The provider name is part of the key so fake outputs never leak into real runs.
        key = f"{self.inner.name}:{request.cache_key()}"
        hit = self.cache.get(key)
        if hit is not None:
            return hit
        completion = await self.inner.complete(request)
        self.cache.put(key, completion)
        return completion
