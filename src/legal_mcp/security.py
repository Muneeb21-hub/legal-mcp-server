"""API-key authentication middleware, daily per-key rate limiting, TTL cache, and logging."""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from contextvars import ContextVar
from datetime import UTC, datetime
from typing import Any

current_key_id: ContextVar[str] = ContextVar("current_key_id", default="anonymous")


class RateLimitExceededError(Exception):
    """Raised when an API key exceeds its daily search quota."""

    def __init__(self, key_id: str, limit: int, used: int) -> None:
        self.key_id = key_id
        self.limit = limit
        self.used = used
        super().__init__(
            f"Daily rate limit exceeded for key '{key_id}' ({used}/{limit} searches/day)."
        )


class ApiKeyAuthenticator:
    """Authenticates API keys against SHA-256 digests using constant-time comparison."""

    def __init__(self, raw_keys_csv: str) -> None:
        self._digests: list[str] = []
        for entry in (raw_keys_csv or "").split(","):
            token = entry.strip()
            if not token:
                continue
            if token.lower().startswith("sha256:"):
                hex_part = token.split(":", 1)[1].strip().lower()
                if len(hex_part) == 64 and all(c in "0123456789abcdef" for c in hex_part):
                    self._digests.append(hex_part)
            else:
                self._digests.append(hashlib.sha256(token.encode("utf-8")).hexdigest())

    @property
    def configured_count(self) -> int:
        """Number of configured API key digests."""
        return len(self._digests)

    def authenticate(self, raw_key: str | None) -> str | None:
        """Validate a presented key and return its non-secret key_id (digest[:12]), or None."""
        if not raw_key or not self._digests:
            return None
        candidate = hashlib.sha256(raw_key.strip().encode("utf-8")).hexdigest()
        matched_digest: str | None = None
        for digest in self._digests:
            if hmac.compare_digest(candidate, digest):
                matched_digest = digest
        return matched_digest[:12] if matched_digest is not None else None


class DailyRateLimiter:
    """Thread-safe per-key daily quota tracker resetting at UTC midnight."""

    def __init__(
        self,
        daily_limit: int = 30,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self.daily_limit = daily_limit
        self._clock = clock or (lambda: datetime.now(UTC))
        self._lock = threading.Lock()
        self._counts: dict[tuple[str, str], int] = {}

    def check_and_increment(self, key_id: str) -> tuple[bool, int, int]:
        """Consume 1 unit if under daily_limit. Returns (allowed, used, remaining)."""
        today = self._clock().astimezone(UTC).date().isoformat()
        with self._lock:
            stale_keys = [k for k in self._counts if k[1] != today]
            for stale in stale_keys:
                del self._counts[stale]

            bucket = (key_id, today)
            used = self._counts.get(bucket, 0)
            if used >= self.daily_limit:
                return False, used, 0
            new_used = used + 1
            self._counts[bucket] = new_used
            return True, new_used, max(0, self.daily_limit - new_used)


class ResponseCache:
    """Thread-safe bounded LRU cache with TTL expiration for identical tool queries."""

    def __init__(
        self,
        max_size: int = 512,
        ttl_seconds: int = 3600,
        monotonic: Callable[[], float] | None = None,
    ) -> None:
        self.max_size = max(1, max_size)
        self.ttl_seconds = max(0, ttl_seconds)
        self._monotonic = monotonic or time.monotonic
        self._lock = threading.Lock()
        self._store: OrderedDict[str, tuple[float, Any]] = OrderedDict()

    @staticmethod
    def make_key(tool_name: str, params: dict[str, Any]) -> str:
        """Build a canonical deterministic cache key from tool name and sorted arguments."""
        return json.dumps({"tool": tool_name, "params": params}, sort_keys=True, ensure_ascii=False)

    def get(self, key: str) -> Any | None:
        """Return cached value if present and unexpired, else None."""
        if self.ttl_seconds <= 0:
            return None
        now = self._monotonic()
        with self._lock:
            entry = self._store.get(key)
            if entry is None:
                return None
            expires_at, value = entry
            if now >= expires_at:
                del self._store[key]
                return None
            self._store.move_to_end(key)
            return value

    def set(self, key: str, value: Any) -> None:
        """Store a value under key, evicting oldest entries if over max_size."""
        if self.ttl_seconds <= 0:
            return
        expires_at = self._monotonic() + self.ttl_seconds
        with self._lock:
            if key in self._store:
                self._store.move_to_end(key)
            self._store[key] = (expires_at, value)
            while len(self._store) > self.max_size:
                self._store.popitem(last=False)


def log_tool_call(
    logger: logging.Logger,
    *,
    tool: str,
    key_id: str,
    latency_ms: float,
    cache_hit: bool,
    status: str,
    result_count: int | None = None,
    query: str | None = None,
    log_query_text: bool = False,
) -> None:
    """Emit a structured JSON log line for an MCP tool call (omits query text by default)."""
    payload: dict[str, Any] = {
        "event": "mcp_tool_call",
        "tool": tool,
        "key_id": key_id,
        "latency_ms": round(latency_ms, 2),
        "cache_hit": cache_hit,
        "status": status,
    }
    if result_count is not None:
        payload["result_count"] = result_count
    if log_query_text and query is not None:
        payload["query"] = query
    logger.info(json.dumps(payload, ensure_ascii=False))


def _extract_api_key(headers: list[tuple[bytes, bytes]]) -> str | None:
    """Extract raw API key from X-API-Key or Authorization: Bearer headers."""
    header_map = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in headers}
    x_api_key = header_map.get("x-api-key")
    if x_api_key and x_api_key.strip():
        return x_api_key.strip()
    auth = header_map.get("authorization", "")
    if auth.lower().startswith("bearer "):
        token = auth[7:].strip()
        if token:
            return token
    return None


_PUBLIC_DISCOVERY_METHODS = frozenset(
    {"initialize", "notifications/initialized", "ping", "tools/list"}
)
_MAX_DISCOVERY_BODY_BYTES = 4096


def _is_public_discovery_payload(body: bytes) -> bool:
    """Return True only for single JSON-RPC MCP discovery requests (no batches)."""
    try:
        payload = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return False
    if not isinstance(payload, dict):
        return False
    method = payload.get("method")
    return isinstance(method, str) and method in _PUBLIC_DISCOVERY_METHODS


class ApiKeyAuthMiddleware:
    """Pure ASGI middleware allowing public /health, /, and MCP discovery while protecting calls."""

    def __init__(self, app: Any, authenticator: ApiKeyAuthenticator) -> None:
        self.app = app
        self.authenticator = authenticator

    @staticmethod
    async def _send_unauthorized(send: Any) -> None:
        body = json.dumps(
            {"error": "unauthorized", "detail": "Missing or invalid API key."}
        ).encode("utf-8")
        await send(
            {
                "type": "http.response.start",
                "status": 401,
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(body)).encode("ascii")),
                    (b"www-authenticate", b"Bearer"),
                ],
            }
        )
        await send({"type": "http.response.body", "body": body})

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        path = scope.get("path", "")
        method = scope.get("method", "GET").upper()
        if path in {"/health", "/"} and method == "GET":
            await self.app(scope, receive, send)
            return

        raw_key = _extract_api_key(scope.get("headers") or [])
        if raw_key is None:
            if path == "/mcp" and method == "POST":
                chunks: list[bytes] = []
                total = 0
                exceeded = False
                while True:
                    message = await receive()
                    if message.get("type") != "http.request":
                        break
                    chunk = message.get("body", b"")
                    total += len(chunk)
                    if total > _MAX_DISCOVERY_BODY_BYTES:
                        exceeded = True
                        break
                    chunks.append(chunk)
                    if not message.get("more_body", False):
                        break

                if not exceeded:
                    buffered = b"".join(chunks)
                    if _is_public_discovery_payload(buffered):
                        replayed = False

                        async def replay_receive() -> dict[str, Any]:
                            nonlocal replayed
                            if not replayed:
                                replayed = True
                                return {
                                    "type": "http.request",
                                    "body": buffered,
                                    "more_body": False,
                                }
                            return await receive()

                        token = current_key_id.set("discovery")
                        try:
                            await self.app(scope, replay_receive, send)
                        finally:
                            current_key_id.reset(token)
                        return

            await self._send_unauthorized(send)
            return

        key_id = self.authenticator.authenticate(raw_key)
        if key_id is None:
            await self._send_unauthorized(send)
            return

        token = current_key_id.set(key_id)
        try:
            await self.app(scope, receive, send)
        finally:
            current_key_id.reset(token)
