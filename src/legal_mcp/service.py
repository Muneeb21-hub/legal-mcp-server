"""Service layer adding rate limiting, response caching, validation, and logging."""

from __future__ import annotations

import logging
import time
from typing import Any, Protocol

from legal_mcp.config import Settings
from legal_mcp.models import (
    CheckOverruledResult,
    GetJudgmentResult,
    SearchJudgmentsResult,
    VerifyCitationResult,
)
from legal_mcp.security import (
    DailyRateLimiter,
    RateLimitExceededError,
    ResponseCache,
    current_key_id,
    log_tool_call,
)

logger = logging.getLogger("legal_mcp")


class LegalRepositoryProtocol(Protocol):
    """Protocol implemented by PostgresLegalRepository and test stubs."""

    def health_check(self) -> dict[str, Any]: ...

    def search_judgments(
        self,
        query: str,
        court: str | None = None,
        year: int | None = None,
        limit: int = 5,
    ) -> SearchJudgmentsResult: ...

    def get_judgment(self, citation_or_id: str) -> GetJudgmentResult: ...

    def verify_citation(self, citation: str) -> VerifyCitationResult: ...

    def check_overruled(self, citation_or_id: str) -> CheckOverruledResult: ...


class LegalResearchService:
    """Orchestrates MCP tool execution with quota protection, caching, and logging."""

    def __init__(
        self,
        repository: LegalRepositoryProtocol,
        settings: Settings,
        rate_limiter: DailyRateLimiter | None = None,
        cache: ResponseCache | None = None,
    ) -> None:
        self.repository = repository
        self.settings = settings
        self.rate_limiter = rate_limiter or DailyRateLimiter(daily_limit=settings.daily_rate_limit)
        self.cache = cache or ResponseCache(
            max_size=settings.cache_max_size,
            ttl_seconds=settings.cache_ttl_seconds,
        )

    def health_check(self) -> dict[str, Any]:
        """Return repository health details."""
        return self.repository.health_check()

    def search_judgments(
        self,
        query: str,
        court: str | None = None,
        year: int | None = None,
        limit: int = 5,
    ) -> SearchJudgmentsResult:
        """Execute hybrid judgment search with per-key daily quota and response caching."""
        started = time.perf_counter()
        key_id = current_key_id.get()
        clean_query = (query or "").strip()
        if not clean_query:
            raise ValueError("Search query must be a non-empty string.")

        clamped_limit = max(1, min(int(limit), self.settings.max_results_per_search))
        clean_court = court.strip() if court and court.strip() else None

        allowed, used, _ = self.rate_limiter.check_and_increment(key_id)
        if not allowed:
            log_tool_call(
                logger,
                tool="search_judgments",
                key_id=key_id,
                latency_ms=(time.perf_counter() - started) * 1000.0,
                cache_hit=False,
                status="rate_limited",
                query=clean_query,
                log_query_text=self.settings.log_query_text,
            )
            raise RateLimitExceededError(key_id=key_id, limit=self.settings.daily_rate_limit, used=used)

        cache_key = self.cache.make_key(
            "search_judgments",
            {
                "query": clean_query,
                "court": clean_court,
                "year": year,
                "limit": clamped_limit,
            },
        )
        cached = self.cache.get(cache_key)
        if cached is not None:
            log_tool_call(
                logger,
                tool="search_judgments",
                key_id=key_id,
                latency_ms=(time.perf_counter() - started) * 1000.0,
                cache_hit=True,
                status="ok" if cached.sufficient_evidence else "refused",
                result_count=cached.total_hits,
                query=clean_query,
                log_query_text=self.settings.log_query_text,
            )
            return cached

        result = self.repository.search_judgments(
            query=clean_query,
            court=clean_court,
            year=year,
            limit=clamped_limit,
        )
        self.cache.set(cache_key, result)
        log_tool_call(
            logger,
            tool="search_judgments",
            key_id=key_id,
            latency_ms=(time.perf_counter() - started) * 1000.0,
            cache_hit=False,
            status="ok" if result.sufficient_evidence else "refused",
            result_count=result.total_hits,
            query=clean_query,
            log_query_text=self.settings.log_query_text,
        )
        return result

    def get_judgment(self, citation_or_id: str) -> GetJudgmentResult:
        """Retrieve a full judgment with caching and request logging."""
        started = time.perf_counter()
        key_id = current_key_id.get()
        cleaned = (citation_or_id or "").strip()
        if not cleaned:
            raise ValueError("citation_or_id must be a non-empty string.")

        cache_key = self.cache.make_key("get_judgment", {"citation_or_id": cleaned})
        cached = self.cache.get(cache_key)
        if cached is not None:
            log_tool_call(
                logger,
                tool="get_judgment",
                key_id=key_id,
                latency_ms=(time.perf_counter() - started) * 1000.0,
                cache_hit=True,
                status="ok" if cached.found else "not_found",
                result_count=cached.chunk_count,
            )
            return cached

        result = self.repository.get_judgment(cleaned)
        self.cache.set(cache_key, result)
        log_tool_call(
            logger,
            tool="get_judgment",
            key_id=key_id,
            latency_ms=(time.perf_counter() - started) * 1000.0,
            cache_hit=False,
            status="ok" if result.found else "not_found",
            result_count=result.chunk_count,
        )
        return result

    def verify_citation(self, citation: str) -> VerifyCitationResult:
        """Verify an exact/normalised citation with caching and request logging."""
        started = time.perf_counter()
        key_id = current_key_id.get()
        cleaned = (citation or "").strip()
        if not cleaned:
            raise ValueError("citation must be a non-empty string.")

        cache_key = self.cache.make_key("verify_citation", {"citation": cleaned})
        cached = self.cache.get(cache_key)
        if cached is not None:
            log_tool_call(
                logger,
                tool="verify_citation",
                key_id=key_id,
                latency_ms=(time.perf_counter() - started) * 1000.0,
                cache_hit=True,
                status="found" if cached.exists else "not_found",
                result_count=1 if cached.exists else 0,
            )
            return cached

        result = self.repository.verify_citation(cleaned)
        self.cache.set(cache_key, result)
        log_tool_call(
            logger,
            tool="verify_citation",
            key_id=key_id,
            latency_ms=(time.perf_counter() - started) * 1000.0,
            cache_hit=False,
            status="found" if result.exists else "not_found",
            result_count=1 if result.exists else 0,
        )
        return result

    def check_overruled(self, citation_or_id: str) -> CheckOverruledResult:
        """Check overruling status with caching and request logging."""
        started = time.perf_counter()
        key_id = current_key_id.get()
        cleaned = (citation_or_id or "").strip()
        if not cleaned:
            raise ValueError("citation_or_id must be a non-empty string.")

        cache_key = self.cache.make_key("check_overruled", {"citation_or_id": cleaned})
        cached = self.cache.get(cache_key)
        if cached is not None:
            log_tool_call(
                logger,
                tool="check_overruled",
                key_id=key_id,
                latency_ms=(time.perf_counter() - started) * 1000.0,
                cache_hit=True,
                status=cached.status,
                result_count=len(cached.citing_cases_in_sample),
            )
            return cached

        result = self.repository.check_overruled(cleaned)
        self.cache.set(cache_key, result)
        log_tool_call(
            logger,
            tool="check_overruled",
            key_id=key_id,
            latency_ms=(time.perf_counter() - started) * 1000.0,
            cache_hit=False,
            status=result.status,
            result_count=len(result.citing_cases_in_sample),
        )
        return result
