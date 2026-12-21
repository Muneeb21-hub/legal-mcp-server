"""Streamable HTTP MCP server for retrieval-only Pakistani legal research."""

from __future__ import annotations

import logging
import threading
from typing import Annotated, Any

import psycopg
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import Field
from starlette.requests import Request
from starlette.responses import HTMLResponse, JSONResponse

from legal_mcp import __version__
from legal_mcp.config import Settings
from legal_mcp.embeddings import LocalNomicEmbedder
from legal_mcp.models import (
    CheckOverruledResult,
    GetJudgmentResult,
    SearchJudgmentsResult,
    VerifyCitationResult,
)
from legal_mcp.retrieval import PostgresLegalRepository
from legal_mcp.security import (
    ApiKeyAuthenticator,
    ApiKeyAuthMiddleware,
    RateLimitExceededError,
)
from legal_mcp.service import LegalResearchService

logging.basicConfig(
    level=logging.INFO,
    format="%(message)s",
)
logger = logging.getLogger("legal_mcp")

_READ_ONLY_ANNOTATIONS = ToolAnnotations(
    readOnlyHint=True,
    destructiveHint=False,
    idempotentHint=True,
    openWorldHint=False,
)

SERVER_INSTRUCTIONS = (
    "Retrieval-only Pakistani Legal Research MCP Server backed by a stratified sample of "
    "1,200 Pakistani court judgments in pgvector. Use search_judgments for hybrid semantic + "
    "keyword retrieval; respect sufficient_evidence=false refusals and never invent citations. "
    "Use verify_citation before citing a case, get_judgment to read full judgment chunks in order, "
    "and check_overruled to inspect recorded status metadata (which returns 'unknown' when unannotated)."
)


class LazyLegalRepository:
    """Delays ONNX model load and Postgres connections until the first runtime request."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._lock = threading.Lock()
        self._repo: PostgresLegalRepository | None = None

    def _get_repo(self) -> PostgresLegalRepository:
        if self._repo is None:
            with self._lock:
                if self._repo is None:
                    embedder = LocalNomicEmbedder(
                        model_name=self._settings.embedding_model,
                        expected_dim=self._settings.embedding_dim,
                    )
                    self._repo = PostgresLegalRepository(
                        database_url=self._settings.database_url,
                        embedder=embedder,
                        rrf_k=self._settings.rrf_k,
                        evidence_threshold=self._settings.evidence_threshold,
                        max_results=self._settings.max_results_per_search,
                    )
        return self._repo

    def health_check(self) -> dict[str, Any]:
        return self._get_repo().health_check()

    def search_judgments(
        self,
        query: str,
        court: str | None = None,
        year: int | None = None,
        limit: int = 5,
    ) -> SearchJudgmentsResult:
        return self._get_repo().search_judgments(query=query, court=court, year=year, limit=limit)

    def get_judgment(self, citation_or_id: str) -> GetJudgmentResult:
        return self._get_repo().get_judgment(citation_or_id)

    def verify_citation(self, citation: str) -> VerifyCitationResult:
        return self._get_repo().verify_citation(citation)

    def check_overruled(self, citation_or_id: str) -> CheckOverruledResult:
        return self._get_repo().check_overruled(citation_or_id)


def create_mcp_server(service: LegalResearchService) -> MCPServer:
    """Create and configure the MCPServer instance with tools and /health route."""
    mcp = MCPServer(
        name="pakistani-legal-research",
        title="Pakistani Legal Research MCP Server",
        description=(
            "Retrieval-only hybrid RAG MCP server over a stratified sample of 1,200 Pakistani "
            "court judgments (pgvector + PostgreSQL BM25, RRF k=60, local nomic-embed-text)."
        ),
        instructions=SERVER_INSTRUCTIONS,
        website_url="https://legal-mcp-server.victorioussky-440b4866.southeastasia.azurecontainerapps.io",
        version=__version__,
    )

    @mcp.tool(
        name="search_judgments",
        description=(
            "Search Pakistani court judgments using hybrid dense (nomic-embed-text) + PostgreSQL "
            "BM25 retrieval fused with RRF (k=60). Returns ranked hits with snippets and calibrated "
            "evidence scores, or an explicit refusal (sufficient_evidence=false, empty hits) when "
            "evidence falls below threshold. Never invent citations when refused."
        ),
        annotations=_READ_ONLY_ANNOTATIONS,
        structured_output=True,
    )
    def search_judgments(
        query: Annotated[str, Field(description="Legal research question, issue, statute, or facts.")],
        court: Annotated[
            str | None,
            Field(
                description=(
                    "Optional court filter, e.g. 'Supreme Court', 'Lahore High Court', "
                    "'Sindh High Court', 'Peshawar High Court', 'Balochistan High Court'."
                )
            ),
        ] = None,
        year: Annotated[
            int | None,
            Field(description="Optional judgment year filter (e.g. 2013, 2024)."),
        ] = None,
        limit: Annotated[
            int,
            Field(
                ge=1,
                description="Maximum number of ranked judgments to return (1-10; capped at 10).",
            ),
        ] = 5,
    ) -> SearchJudgmentsResult:
        try:
            cleaned_query = (query or "").strip()
            if not cleaned_query:
                raise ValueError("Search query must be a non-empty string.")
            return service.search_judgments(
                query=cleaned_query,
                court=court,
                year=year,
                limit=limit,
            )
        except (ValueError, RateLimitExceededError) as exc:
            raise ToolError(str(exc)) from exc
        except (psycopg.Error, OSError, RuntimeError) as exc:
            logger.warning("Tool search_judgments backend error: %s", type(exc).__name__)
            raise ToolError(
                "Legal research backend temporarily unavailable. Please retry shortly."
            ) from None

    @mcp.tool(
        name="get_judgment",
        description=(
            "Fetch the full text and metadata of a Pakistani court judgment by exact/normalised "
            "citation (e.g. 'PLD 2013 SC 594'), case number, or internal judgment ID, with all "
            "clean chunks reassembled in chunk_index order."
        ),
        annotations=_READ_ONLY_ANNOTATIONS,
        structured_output=True,
    )
    def get_judgment(
        citation_or_id: Annotated[
            str,
            Field(description="Judgment citation (e.g. 'PLD 2011 SC 181'), case number, or ID."),
        ],
    ) -> GetJudgmentResult:
        try:
            cleaned = (citation_or_id or "").strip()
            if not cleaned:
                raise ValueError("citation_or_id must be a non-empty string.")
            return service.get_judgment(citation_or_id=cleaned)
        except (ValueError, RateLimitExceededError) as exc:
            raise ToolError(str(exc)) from exc
        except (psycopg.Error, OSError, RuntimeError) as exc:
            logger.warning("Tool get_judgment backend error: %s", type(exc).__name__)
            raise ToolError(
                "Legal research backend temporarily unavailable. Please retry shortly."
            ) from None

    @mcp.tool(
        name="verify_citation",
        description=(
            "Verify whether a Pakistani legal citation exists in the sample corpus using exact or "
            "dot/whitespace-normalised matching on citation/parent_citation. Never fuzzy-guesses; "
            "returns exists=false if not present in this 1,200-judgment sample."
        ),
        annotations=_READ_ONLY_ANNOTATIONS,
        structured_output=True,
    )
    def verify_citation(
        citation: Annotated[
            str,
            Field(description="Citation string to verify, e.g. 'PLD 2011 SC 181' or '2024 CLC 1648'."),
        ],
    ) -> VerifyCitationResult:
        try:
            cleaned = (citation or "").strip()
            if not cleaned:
                raise ValueError("citation must be a non-empty string.")
            return service.verify_citation(citation=cleaned)
        except (ValueError, RateLimitExceededError) as exc:
            raise ToolError(str(exc)) from exc
        except (psycopg.Error, OSError, RuntimeError) as exc:
            logger.warning("Tool verify_citation backend error: %s", type(exc).__name__)
            raise ToolError(
                "Legal research backend temporarily unavailable. Please retry shortly."
            ) from None

    @mcp.tool(
        name="check_overruled",
        description=(
            "Check whether a judgment is marked good_law, overruled, or unknown based strictly on "
            "stored status and cited_cases metadata. Returns 'unknown' whenever status metadata "
            "is unannotated rather than guessing."
        ),
        annotations=_READ_ONLY_ANNOTATIONS,
        structured_output=True,
    )
    def check_overruled(
        citation_or_id: Annotated[
            str,
            Field(description="Judgment citation, case number, or internal ID to check."),
        ],
    ) -> CheckOverruledResult:
        try:
            cleaned = (citation_or_id or "").strip()
            if not cleaned:
                raise ValueError("citation_or_id must be a non-empty string.")
            return service.check_overruled(citation_or_id=cleaned)
        except (ValueError, RateLimitExceededError) as exc:
            raise ToolError(str(exc)) from exc
        except (psycopg.Error, OSError, RuntimeError) as exc:
            logger.warning("Tool check_overruled backend error: %s", type(exc).__name__)
            raise ToolError(
                "Legal research backend temporarily unavailable. Please retry shortly."
            ) from None

    @mcp.custom_route("/", methods=["GET"])
    async def homepage(_: Request) -> HTMLResponse:
        repo_url = "https://github.com/Muneeb21-hub/legal-mcp-server"
        html = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Pakistani Legal Research MCP Server</title>
</head>
<body style="font-family:system-ui,sans-serif;max-width:720px;margin:3rem auto;padding:0 1rem;line-height:1.6;">
  <h1>Pakistani Legal Research MCP Server (v{__version__})</h1>
  <p>Retrieval-only Model Context Protocol (MCP) Streamable HTTP server over a stratified sample of 1,200 Pakistani court judgments (<code>pgvector</code> + PostgreSQL BM25, RRF <code>k=60</code>, local <code>nomic-embed-text-v1.5-Q</code>).</p>
  <ul>
    <li><strong>MCP Endpoint:</strong> <code>/mcp</code> (discovery public; tool calls require <code>X-API-Key</code>)</li>
    <li><strong>Health Check:</strong> <a href="/health">/health</a></li>
    <li><strong>Source Repository:</strong> <a href="{repo_url}">{repo_url}</a></li>
    <li><strong>Privacy Policy:</strong> <a href="{repo_url}/blob/main/PRIVACY.md">PRIVACY.md</a></li>
    <li><strong>Security Policy:</strong> <a href="{repo_url}/blob/main/SECURITY.md">SECURITY.md</a></li>
  </ul>
</body>
</html>"""
        return HTMLResponse(html, status_code=200)

    @mcp.custom_route("/health", methods=["GET"])
    async def health(_: Request) -> JSONResponse:
        try:
            db_info = service.health_check()
            return JSONResponse(
                {
                    "status": "ok",
                    "version": __version__,
                    **db_info,
                },
                status_code=200,
            )
        except (psycopg.Error, OSError, RuntimeError) as exc:
            return JSONResponse(
                {
                    "status": "degraded",
                    "version": __version__,
                    "database": "unavailable",
                    "detail": type(exc).__name__,
                },
                status_code=503,
            )

    return mcp


def create_app(
    settings: Settings | None = None,
    service: LegalResearchService | None = None,
) -> Any:
    """Build the authenticated Streamable HTTP ASGI application."""
    cfg = settings or Settings()
    svc = service or LegalResearchService(
        repository=LazyLegalRepository(cfg),
        settings=cfg,
    )
    mcp = create_mcp_server(svc)
    http_app = mcp.streamable_http_app(
        streamable_http_path="/mcp",
        stateless_http=True,
        json_response=True,
        host=cfg.host,
    )
    authenticator = ApiKeyAuthenticator(cfg.mcp_api_keys)
    return ApiKeyAuthMiddleware(http_app, authenticator=authenticator)


app = create_app()
