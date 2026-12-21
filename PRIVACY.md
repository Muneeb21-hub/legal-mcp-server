# Privacy Policy

**Last updated:** December 21, 2026  
**Project:** Pakistani Legal Research MCP Server (`https://github.com/Muneeb21-hub/legal-mcp-server`)  
**Maintainer:** Muneeb Nasir ([@Muneeb21-hub](https://github.com/Muneeb21-hub))

This policy describes how the **Pakistani Legal Research MCP Server** (both the public hosted instance on Azure Container Apps and self-hosted deployments using the default configuration) processes information.

## 1. Scope

This server is a **retrieval-only** Model Context Protocol (MCP) service providing read-only access to a stratified sample of 1,200 publicly reported Pakistani court judgments (`2005–2026`). It performs no LLM generation and requires no end-user personal accounts.

## 2. Information Processed

When an authenticated client calls an MCP tool, the server temporarily processes:
- **Tool arguments:** legal search queries, citation strings, optional `court` / `year` filters, and `limit`.
- **Authentication header:** `X-API-Key` or `Authorization: Bearer <key>`, immediately SHA-256 hashed in memory for constant-time verification against configured digests.

## 3. What Is Not Logged or Stored

- **No query text logging by default:** `LOG_QUERY_TEXT` defaults to `false`. Structured JSON operational logs record only `event`, `tool`, `key_id` (first 12 hex characters of the key's SHA-256 digest), `latency_ms`, `cache_hit`, `status`, and `result_count`.
- **No plaintext API keys:** Issued keys are stored strictly as `sha256:` digests in server secret storage; plaintext keys are never persisted or logged.
- **No persistent user profiles or tracking cookies:** The server does not collect names, emails, payment data, or browsing telemetry.

## 4. Zero Third-Party AI Data Sharing

Embeddings are computed **100% locally** inside the server container using `nomic-ai/nomic-embed-text-v1.5-Q` (ONNX Runtime). Queries and retrieved judgment text are **never** sent to external LLM, embedding, reranking, or analytics APIs.

The hosted instance runs on:
- **Azure Container Apps (`southeastasia`)** for stateless request handling (scale-to-zero).
- **Neon PostgreSQL (`pgvector`, Singapore)** storing only the public court-judgment sample corpus (no user query history).

## 5. Retention

- **In-memory response cache (`ResponseCache`):** Stores identical tool responses for up to `CACHE_TTL_SECONDS` (default `3600s`) or `CACHE_MAX_SIZE` (default `512` entries) and clears automatically on container restart or scale-to-zero.
- **In-memory rate-limit counters (`DailyRateLimiter`):** Keyed only by the 12-character `key_id` digest prefix and UTC date; automatically pruned after UTC midnight and cleared on restart/scale-to-zero.

## 6. Legal Advice Disclaimer

Do not submit confidential, privileged, or personally identifiable client facts to the public demo endpoint. Responses are retrieved solely from public case law for research purposes and do not constitute legal advice.

## 7. Contact & API Key Revocation

To request revocation of an issued API key, ask a privacy question, or report a concern, open an issue at [`github.com/Muneeb21-hub/legal-mcp-server/issues`](https://github.com/Muneeb21-hub/legal-mcp-server/issues) or contact [@Muneeb21-hub](https://github.com/Muneeb21-hub).
