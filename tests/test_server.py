"""Offline unit and HTTP integration tests for the Step 3 MCP server."""

from __future__ import annotations

import hashlib
import json
import logging
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import psycopg
import pytest
from starlette.testclient import TestClient

from legal_mcp.config import Settings
from legal_mcp.models import (
    CheckOverruledResult,
    GetJudgmentResult,
    JudgmentChunkOut,
    SearchHit,
    SearchJudgmentsResult,
    VerifyCitationResult,
)
from legal_mcp.normalize import normalize_citation
from legal_mcp.retrieval import (
    REFUSAL_MESSAGE,
    classify_overruled_status,
    compute_evidence_score,
    compute_rrf_score,
    make_snippet,
)
from legal_mcp.security import DailyRateLimiter, RateLimitExceededError, ResponseCache
from legal_mcp.server import create_app
from legal_mcp.service import LegalResearchService


class FakeLegalRepository:
    """In-memory repository stub for testing tool contracts, auth, caching, and rate limits."""

    def __init__(self) -> None:
        self.search_calls = 0
        self.get_calls = 0
        self.verify_calls = 0
        self.overruled_calls = 0
        self.last_limit: int | None = None

    def health_check(self) -> dict[str, Any]:
        return {"database": "ok", "judgments": 1200, "chunks": 18846}

    def search_judgments(
        self,
        query: str,
        court: str | None = None,
        year: int | None = None,
        limit: int = 5,
    ) -> SearchJudgmentsResult:
        self.search_calls += 1
        self.last_limit = limit
        if "sourdough" in query.lower() or "weak" in query.lower():
            return SearchJudgmentsResult(
                query=query,
                sufficient_evidence=False,
                evidence_threshold=0.28,
                top_evidence_score=0.14,
                refusal_message=REFUSAL_MESSAGE,
                total_hits=0,
                hits=[],
            )
        hits = [
            SearchHit(
                citation="PLD 2011 SC 181",
                court=court or "Supreme Court",
                year=year or 2010,
                case_no="C.A.16/2010",
                snippet="The Illegal Dispossession Act, 2005 requires criminal intent...",
                evidence_score=0.72,
                sufficient_evidence=True,
            ),
            SearchHit(
                citation="2024 CLC 1648",
                court="Lahore High Court",
                year=2024,
                case_no="W.P. 167/2024",
                snippet="Pre-trial reconciliation and khula decree under Section 10...",
                evidence_score=0.51,
                sufficient_evidence=True,
            ),
        ][:limit]
        return SearchJudgmentsResult(
            query=query,
            sufficient_evidence=True,
            evidence_threshold=0.28,
            top_evidence_score=0.72,
            refusal_message=None,
            total_hits=len(hits),
            hits=hits,
        )

    def get_judgment(self, citation_or_id: str) -> GetJudgmentResult:
        self.get_calls += 1
        if normalize_citation(citation_or_id) == "pld 2011 sc 181":
            chunks = [
                JudgmentChunkOut(chunk_index=0, chunk_text="First chunk."),
                JudgmentChunkOut(chunk_index=1, chunk_text="Second chunk."),
            ]
            return GetJudgmentResult(
                found=True,
                citation="PLD 2011 SC 181",
                parent_citation="PLD 2011 SC 181",
                case_no="C.A.16/2010",
                court="Supreme Court",
                year=2010,
                judges=["Justice A"],
                bench_size=3,
                outcome="Allowed",
                headnotes="Illegal Dispossession Act mens rea.",
                statutes_cited=["Illegal Dispossession Act, 2005"],
                cited_cases=["2009 SCMR 1"],
                status="",
                is_reported=True,
                chunk_count=len(chunks),
                full_text="First chunk.\n\nSecond chunk.",
                chunks=chunks,
            )
        return GetJudgmentResult(
            found=False,
            error=f"Judgment not found in sample corpus: {citation_or_id}",
        )

    def verify_citation(self, citation: str) -> VerifyCitationResult:
        self.verify_calls += 1
        if normalize_citation(citation) == "pld 2011 sc 181":
            return VerifyCitationResult(
                exists=True,
                matched_citation="PLD 2011 SC 181",
                court="Supreme Court",
                year=2010,
                case_no="C.A.16/2010",
                note="Exact/normalised citation match found in sample corpus.",
            )
        return VerifyCitationResult(
            exists=False,
            note="Citation not in sample corpus (1,200 of 10,243 judgments).",
        )

    def check_overruled(self, citation_or_id: str) -> CheckOverruledResult:
        self.overruled_calls += 1
        norm = normalize_citation(citation_or_id)
        if norm == "pld 2011 sc 181":
            return CheckOverruledResult(
                citation_or_id=citation_or_id,
                found=True,
                matched_citation="PLD 2011 SC 181",
                status="unknown",
                note="No overruling status metadata is recorded for this judgment.",
                citing_cases_in_sample=[],
            )
        if norm == "2020 scmr 1":
            return CheckOverruledResult(
                citation_or_id=citation_or_id,
                found=True,
                matched_citation="2020 SCMR 1",
                status="good_law",
                note="Marked 'active' in stored judgment metadata.",
            )
        if norm == "2010 pld 99":
            return CheckOverruledResult(
                citation_or_id=citation_or_id,
                found=True,
                matched_citation="2010 PLD 99",
                status="overruled",
                note="Marked 'overruled' in stored judgment metadata.",
            )
        return CheckOverruledResult(
            citation_or_id=citation_or_id,
            found=False,
            status="unknown",
            note="Judgment not in sample corpus; overruling status is unknown.",
        )


def _mcp_headers(api_key: str | None = None, *, bearer: bool = False) -> dict[str, str]:
    headers = {
        "Accept": "application/json, text/event-stream",
        "Content-Type": "application/json",
    }
    if api_key is not None:
        if bearer:
            headers["Authorization"] = f"Bearer {api_key}"
        else:
            headers["X-API-Key"] = api_key
    return headers


def _build_test_client(
    *,
    keys_csv: str = "dev-key-1",
    daily_limit: int = 30,
    log_query_text: bool = False,
) -> tuple[TestClient, FakeLegalRepository, LegalResearchService]:
    settings = Settings(
        _env_file=None,
        mcp_api_keys=keys_csv,
        daily_rate_limit=daily_limit,
        log_query_text=log_query_text,
    )
    repo = FakeLegalRepository()
    service = LegalResearchService(repository=repo, settings=settings)
    app = create_app(settings=settings, service=service)
    return TestClient(app), repo, service


def test_health_and_api_key_auth_enforcement() -> None:
    hashed_secret = "hashed-secret-key"
    hashed_entry = "sha256:" + hashlib.sha256(hashed_secret.encode("utf-8")).hexdigest()
    client, _, _ = _build_test_client(keys_csv=f"plain-key-1,{hashed_entry}")

    with client:
        home_resp = client.get("/")
        assert home_resp.status_code == 200
        assert "github.com/Muneeb21-hub/legal-mcp-server" in home_resp.text

        health_resp = client.get("/health")
        assert health_resp.status_code == 200
        assert health_resp.json()["status"] == "ok"
        assert health_resp.json()["judgments"] == 1200

        list_payload = {"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}}
        init_payload = {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "initialize",
            "params": {
                "protocolVersion": "2025-03-26",
                "capabilities": {},
                "clientInfo": {"name": "test-client", "version": "1.0.0"},
            },
        }
        call_payload = {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {"name": "verify_citation", "arguments": {"citation": "PLD 2011 SC 181"}},
        }

        # Public MCP discovery succeeds without API key
        no_key_list = client.post("/mcp", json=list_payload, headers=_mcp_headers())
        assert no_key_list.status_code == 200
        tool_names = {t["name"] for t in no_key_list.json()["result"]["tools"]}
        assert tool_names == {
            "search_judgments",
            "get_judgment",
            "verify_citation",
            "check_overruled",
        }
        no_key_init = client.post("/mcp", json=init_payload, headers=_mcp_headers())
        assert no_key_init.status_code == 200

        # Invalid API key is rejected even on discovery
        bad_key = client.post("/mcp", json=list_payload, headers=_mcp_headers("wrong-key"))
        assert bad_key.status_code == 401

        # Tool calls and JSON-RPC batch arrays require a valid API key
        no_key_call = client.post("/mcp", json=call_payload, headers=_mcp_headers())
        assert no_key_call.status_code == 401

        batch_smuggle = client.post(
            "/mcp",
            json=[list_payload, call_payload],
            headers=_mcp_headers(),
        )
        assert batch_smuggle.status_code == 401

        # Valid plaintext X-API-Key and sha256: Authorization: Bearer succeed on tools/call
        ok_plain = client.post("/mcp", json=call_payload, headers=_mcp_headers("plain-key-1"))
        assert ok_plain.status_code == 200
        assert ok_plain.json()["result"]["structuredContent"]["exists"] is True

        ok_hashed = client.post(
            "/mcp",
            json=call_payload,
            headers=_mcp_headers(hashed_secret, bearer=True),
        )
        assert ok_hashed.status_code == 200
        assert ok_hashed.json()["result"]["structuredContent"]["exists"] is True


def test_mcp_tool_contracts_refusal_and_caching_over_http() -> None:
    client, repo, _ = _build_test_client(keys_csv="key-a")
    headers = _mcp_headers("key-a")

    with client:
        # 1. search_judgments hit + cache hit on repeat
        call_search = {
            "jsonrpc": "2.0",
            "id": 10,
            "method": "tools/call",
            "params": {
                "name": "search_judgments",
                "arguments": {"query": "Illegal Dispossession Act mens rea", "limit": 5},
            },
        }
        r1 = client.post("/mcp", json=call_search, headers=headers)
        assert r1.status_code == 200
        sc1 = r1.json()["result"]["structuredContent"]
        assert sc1["sufficient_evidence"] is True
        assert sc1["hits"][0]["citation"] == "PLD 2011 SC 181"
        assert repo.search_calls == 1

        r2 = client.post("/mcp", json=call_search, headers=headers)
        assert r2.status_code == 200
        assert r2.json()["result"]["structuredContent"] == sc1
        assert repo.search_calls == 1  # served from cache

        # 2. search_judgments refusal below threshold
        call_refuse = {
            "jsonrpc": "2.0",
            "id": 11,
            "method": "tools/call",
            "params": {
                "name": "search_judgments",
                "arguments": {"query": "How to bake sourdough bread"},
            },
        }
        r_refuse = client.post("/mcp", json=call_refuse, headers=headers)
        sc_refuse = r_refuse.json()["result"]["structuredContent"]
        assert sc_refuse["sufficient_evidence"] is False
        assert sc_refuse["hits"] == []
        assert "Insufficient evidence" in sc_refuse["refusal_message"]

        # 3. get_judgment found & not found
        r_get = client.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "id": 12,
                "method": "tools/call",
                "params": {"name": "get_judgment", "arguments": {"citation_or_id": "PLD 2011 SC 181"}},
            },
            headers=headers,
        )
        sc_get = r_get.json()["result"]["structuredContent"]
        assert sc_get["found"] is True
        assert sc_get["full_text"] == "First chunk.\n\nSecond chunk."
        assert [c["chunk_index"] for c in sc_get["chunks"]] == [0, 1]

        r_miss = client.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "id": 13,
                "method": "tools/call",
                "params": {"name": "get_judgment", "arguments": {"citation_or_id": "PLD 2099 SC 999"}},
            },
            headers=headers,
        )
        sc_miss = r_miss.json()["result"]["structuredContent"]
        assert sc_miss["found"] is False
        assert "not found" in sc_miss["error"].lower()

        # 4. verify_citation match and non-match
        r_ver_ok = client.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "id": 14,
                "method": "tools/call",
                "params": {"name": "verify_citation", "arguments": {"citation": "P.L.D. 2011 SC 181"}},
            },
            headers=headers,
        )
        assert r_ver_ok.json()["result"]["structuredContent"]["exists"] is True

        r_ver_no = client.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "id": 15,
                "method": "tools/call",
                "params": {"name": "verify_citation", "arguments": {"citation": "PLD 2099 SC 999"}},
            },
            headers=headers,
        )
        sc_ver_no = r_ver_no.json()["result"]["structuredContent"]
        assert sc_ver_no["exists"] is False
        assert "not in sample corpus" in sc_ver_no["note"].lower()

        # 5. check_overruled statuses
        for cit, expected_status in [
            ("PLD 2011 SC 181", "unknown"),
            ("2020 SCMR 1", "good_law"),
            ("2010 PLD 99", "overruled"),
        ]:
            r_ov = client.post(
                "/mcp",
                json={
                    "jsonrpc": "2.0",
                    "id": 16,
                    "method": "tools/call",
                    "params": {"name": "check_overruled", "arguments": {"citation_or_id": cit}},
                },
                headers=headers,
            )
            assert r_ov.json()["result"]["structuredContent"]["status"] == expected_status


def test_rate_limit_30_per_key_and_utc_reset() -> None:
    now = datetime(2026, 12, 17, 10, 0, tzinfo=UTC)
    limiter = DailyRateLimiter(daily_limit=30, clock=lambda: now)

    for i in range(30):
        allowed, used, remaining = limiter.check_and_increment("key-one")
        assert allowed is True
        assert used == i + 1
        assert remaining == 30 - (i + 1)

    allowed_31, used_31, rem_31 = limiter.check_and_increment("key-one")
    assert allowed_31 is False
    assert used_31 == 30
    assert rem_31 == 0

    # Separate API key has independent quota
    allowed_other, used_other, _ = limiter.check_and_increment("key-two")
    assert allowed_other is True
    assert used_other == 1

    # Advances past UTC midnight -> quota resets
    now = now + timedelta(days=1)
    allowed_next_day, used_next_day, _ = limiter.check_and_increment("key-one")
    assert allowed_next_day is True
    assert used_next_day == 1


def test_http_rate_limit_rejection_and_limit_clamping() -> None:
    client, repo, _ = _build_test_client(keys_csv="quota-key,other-key", daily_limit=30)

    with client:
        for i in range(30):
            resp = client.post(
                "/mcp",
                json={
                    "jsonrpc": "2.0",
                    "id": 100 + i,
                    "method": "tools/call",
                    "params": {
                        "name": "search_judgments",
                        "arguments": {"query": f"bail petition {i}", "limit": 99},
                    },
                },
                headers=_mcp_headers("quota-key"),
            )
            assert resp.status_code == 200
            assert resp.json()["result"]["isError"] is False
            assert repo.last_limit == 10  # clamped to max 10

        # 31st search for quota-key is rejected by rate limiter
        resp_31 = client.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "id": 131,
                "method": "tools/call",
                "params": {
                    "name": "search_judgments",
                    "arguments": {"query": "bail petition 31"},
                },
            },
            headers=_mcp_headers("quota-key"),
        )
        assert resp_31.status_code == 200
        assert resp_31.json()["result"]["isError"] is True

        # other-key still succeeds
        resp_other = client.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "id": 132,
                "method": "tools/call",
                "params": {
                    "name": "search_judgments",
                    "arguments": {"query": "bail petition other"},
                },
            },
            headers=_mcp_headers("other-key"),
        )
        assert resp_other.status_code == 200
        assert resp_other.json()["result"]["isError"] is False


def test_request_logging_omits_query_by_default(caplog: pytest.LogCaptureFixture) -> None:
    settings = Settings(_env_file=None, log_query_text=False, daily_rate_limit=30)
    service = LegalResearchService(repository=FakeLegalRepository(), settings=settings)

    with caplog.at_level(logging.INFO, logger="legal_mcp"):
        service.search_judgments("secret client legal query")
        service.search_judgments("secret client legal query")

    records = [json.loads(r.message) for r in caplog.records if r.name == "legal_mcp"]
    assert len(records) == 2
    assert records[0]["tool"] == "search_judgments"
    assert records[0]["cache_hit"] is False
    assert records[1]["cache_hit"] is True
    assert "latency_ms" in records[0]
    assert "query" not in records[0]
    assert "secret client legal query" not in caplog.text


def test_service_raises_rate_limit_error_and_cache_ttl() -> None:
    settings = Settings(_env_file=None, daily_rate_limit=1)
    service = LegalResearchService(repository=FakeLegalRepository(), settings=settings)
    service.search_judgments("first")
    with pytest.raises(RateLimitExceededError):
        service.search_judgments("second")

    now = 100.0
    cache = ResponseCache(max_size=2, ttl_seconds=60, monotonic=lambda: now)
    cache.set("k1", "v1")
    assert cache.get("k1") == "v1"
    now = 161.0
    assert cache.get("k1") is None


def test_rrf_evidence_score_snippet_and_status_helpers() -> None:
    rrf_both = compute_rrf_score(1, 1, k=60)
    rrf_dense_only = compute_rrf_score(1, None, k=60)
    assert rrf_both == pytest.approx(2.0 / 61.0)
    assert rrf_dense_only == pytest.approx(1.0 / 61.0)

    strong_score = compute_evidence_score(dense_sim=0.78, bm25_score=0.65, rrf_score=rrf_both)
    moderate_legal = compute_evidence_score(dense_sim=0.67, bm25_score=0.32, rrf_score=rrf_both)
    noisy_ood = compute_evidence_score(dense_sim=0.61, bm25_score=0.15, rrf_score=rrf_dense_only)
    weak_score = compute_evidence_score(dense_sim=0.45, bm25_score=0.0, rrf_score=rrf_dense_only)
    assert strong_score > 0.28
    assert moderate_legal > 0.28
    assert noisy_ood < 0.28
    assert weak_score < 0.28

    assert make_snippet("word " * 100, max_chars=40).endswith("...")
    assert classify_overruled_status("") == "unknown"
    assert classify_overruled_status("active") == "good_law"
    assert classify_overruled_status("Overruled") == "overruled"


def test_tool_handlers_sanitize_database_errors() -> None:
    class BrokenRepo(FakeLegalRepository):
        def search_judgments(self, query: str, court: str | None = None, year: int | None = None, limit: int = 5):
            raise psycopg.OperationalError("internal postgres password host")

        def get_judgment(self, citation_or_id: str):
            raise psycopg.OperationalError("internal postgres password host")

        def verify_citation(self, citation: str):
            raise psycopg.OperationalError("internal postgres password host")

        def check_overruled(self, citation_or_id: str):
            raise psycopg.OperationalError("internal postgres password host")

    settings = Settings(_env_file=None, mcp_api_keys="err-key", daily_rate_limit=30)
    service = LegalResearchService(repository=BrokenRepo(), settings=settings)
    client = TestClient(create_app(settings=settings, service=service))
    headers = _mcp_headers("err-key")

    tool_calls = [
        ("search_judgments", {"query": "bail"}),
        ("get_judgment", {"citation_or_id": "PLD 2011 SC 181"}),
        ("verify_citation", {"citation": "PLD 2011 SC 181"}),
        ("check_overruled", {"citation_or_id": "PLD 2011 SC 181"}),
    ]
    with client:
        for idx, (tool_name, arguments) in enumerate(tool_calls, start=1):
            resp = client.post(
                "/mcp",
                json={
                    "jsonrpc": "2.0",
                    "id": 200 + idx,
                    "method": "tools/call",
                    "params": {"name": tool_name, "arguments": arguments},
                },
                headers=headers,
            )
            assert resp.status_code == 200
            result = resp.json()["result"]
            assert result["isError"] is True
            body_text = json.dumps(result)
            assert "temporarily unavailable" in body_text
            assert "internal postgres password host" not in body_text


def test_repository_compliance_files_present() -> None:
    root = Path(__file__).resolve().parent.parent
    for filename in ("LICENSE", "PRIVACY.md", "SECURITY.md", "server.json"):
        assert (root / filename).is_file(), f"Missing {filename}"

    manifest = json.loads((root / "server.json").read_text(encoding="utf-8"))
    assert manifest["name"] == "io.github.Muneeb21-hub/legal-mcp-server"
    assert manifest["repository"]["source"] == "github"
    assert manifest["remotes"][0]["type"] == "streamable-http"
