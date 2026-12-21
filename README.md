<div align="center">

# Pakistani Legal Research MCP Server

**A retrieval-only, evidence-gated Model Context Protocol (MCP) server for Pakistani case law.**

[![CI](https://github.com/Muneeb21-hub/legal-mcp-server/actions/workflows/ci.yml/badge.svg)](https://github.com/Muneeb21-hub/legal-mcp-server/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-F59E0B)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![MCP Streamable HTTP](https://img.shields.io/badge/MCP-Streamable%20HTTP-0F172A)](https://modelcontextprotocol.io)
[![pgvector](https://img.shields.io/badge/PostgreSQL-pgvector%20%2B%20BM25-336791?logo=postgresql&logoColor=white)](src/legal_mcp/db.py)
[![Embeddings](https://img.shields.io/badge/Embeddings-nomic--embed--text--v1.5--Q%20(768d)-10B981)](src/legal_mcp/embeddings.py)
[![Container](https://img.shields.io/badge/GHCR-legal--mcp--server%3Av0.1.0-2496ED?logo=docker&logoColor=white)](https://github.com/Muneeb21-hub/legal-mcp-server/pkgs/container/legal-mcp-server)
[![M8ven Score](https://m8ven.ai/badge/mcp/muneeb21-hub-legal-mcp-server-u46j6v?v=f4cf23d7239f6c220a04c18f5789985a)](https://m8ven.ai/mcp/muneeb21-hub-legal-mcp-server-u46j6v?s=readme)

[Overview](#overview) · [Live Server & Request API Key](#live-server--request-an-api-key) · [Quick Connect](#quick-connect) · [Architecture](#architecture) · [Tools Reference](#tools-reference) · [Evaluation](#evaluation--benchmarks) · [Self-Hosting](#self-hosting--local-development)

</div>

---

## Overview

The **Pakistani Legal Research MCP Server** exposes hybrid legal retrieval as a standardized [Model Context Protocol (MCP)](https://modelcontextprotocol.io) Streamable HTTP service so any compatible AI client—**Claude Desktop**, **Cursor**, **MCP Inspector**, or custom agents—can search Pakistani court judgments, verify citations, and inspect full judgment text without server-side LLM generation.

### Core Design Principles

- **Retrieval-Only Architecture:** Zero server-side LLM generation or reranker API calls. The server returns ranked, verbatim judgment chunks and structured metadata; the caller's model performs legal reasoning.
- **Hybrid Dense + Lexical Search (`RRF k=60`):** Fuses local 768-dim `nomic-ai/nomic-embed-text-v1.5-Q` cosine similarity (`pgvector` HNSW) with coverage-weighted PostgreSQL BM25/tsvector full-text search (`GIN`).
- **Evidence-Threshold Refusal (`0.28`):** Queries whose calibrated evidence score falls below `0.28` return `sufficient_evidence: false` with an explicit refusal and zero weak hits—preventing downstream citation hallucination.
- **Exact Citation & Status Discipline:** `verify_citation` uses exact dot/whitespace-normalised matching (never fuzzy-guessing); `check_overruled` reports `unknown` whenever status metadata is unannotated.
- **Honest Corpus Scope:** The public runtime database indexes a **stratified 1,200-judgment sample (18,846 chunks, 2005–2026)** drawn from a **10,243-judgment** Pakistani case-law corpus across the Supreme Court, High Courts, and Federal Constitutional Court, completely isolated from production credentials.

---

## Live Server & Request an API Key

A public, scale-to-zero instance is hosted on **Azure Container Apps (`southeastasia`)** backed by **Neon PostgreSQL (`pgvector`)**:

| Resource | URL | Auth |
| :--- | :--- | :--- |
| **MCP Endpoint (Streamable HTTP)** | `https://legal-mcp-server.victorioussky-440b4866.southeastasia.azurecontainerapps.io/mcp` | `X-API-Key` or `Authorization: Bearer` |
| **Health Check** | `https://legal-mcp-server.victorioussky-440b4866.southeastasia.azurecontainerapps.io/health` | Public (`GET`) |
| **Container Image (GHCR)** | `ghcr.io/muneeb21-hub/legal-mcp-server:v0.1.0` | Public (`docker pull`) |

> **Cold-Start Note:** Because the hosted container scales to zero (`min-replicas: 0`) when idle, the very first request after an idle period may take ~10–20 seconds while the container wakes up (the 130 MB ONNX model weights are pre-baked inside the image).

### Request an API Key

To protect public compute and prevent automated quota abuse, self-serve signup is intentionally disabled. Each issued key is capped at **30 searches/day** (resetting at UTC midnight) and stored on the server strictly as a `sha256:` digest.

**Want to test the live server?**
1. **Open an API Key Request Issue:** [Request a Demo API Key on GitHub](https://github.com/Muneeb21-hub/legal-mcp-server/issues/new?title=API%20Key%20Request&body=Name%20%2F%20Organization%3A%0AIntended%20Client%20(Cursor%20%2F%20Claude%20%2F%20Custom)%3A%0AContact%20(GitHub%20handle%20or%20email)%3A)
2. Or reach out directly via [@Muneeb21-hub](https://github.com/Muneeb21-hub).

*(You can also [self-host locally or in your own cloud](#self-hosting--local-development) with your own `MCP_API_KEYS`.)*

---

## Quick Connect

### Cursor (`~/.cursor/mcp.json`)

```json
{
  "mcpServers": {
    "pakistani-legal-research": {
      "url": "https://legal-mcp-server.victorioussky-440b4866.southeastasia.azurecontainerapps.io/mcp",
      "headers": {
        "X-API-Key": "<your-api-key>"
      }
    }
  }
}
```

### Claude Desktop (via `mcp-remote`)

```json
{
  "mcpServers": {
    "pakistani-legal-research": {
      "command": "npx",
      "args": [
        "-y",
        "mcp-remote",
        "https://legal-mcp-server.victorioussky-440b4866.southeastasia.azurecontainerapps.io/mcp",
        "--header",
        "X-API-Key:<your-api-key>"
      ]
    }
  }
}
```

### MCP Inspector

```powershell
npx @modelcontextprotocol/inspector
```

Select **Streamable HTTP**, set URL to `https://legal-mcp-server.victorioussky-440b4866.southeastasia.azurecontainerapps.io/mcp`, add header `X-API-Key: <your-api-key>`, and click **Connect**.

### PowerShell Smoke Test

```powershell
$BASE = "https://legal-mcp-server.victorioussky-440b4866.southeastasia.azurecontainerapps.io"
$HEADERS = @{
    "Accept"       = "application/json, text/event-stream"
    "Content-Type" = "application/json"
    "X-API-Key"    = "<your-api-key>"
}

# Health check
Invoke-RestMethod -Uri "$BASE/health" -Method Get

# Hybrid judgment search
(Invoke-RestMethod -Uri "$BASE/mcp" -Method Post -Headers $HEADERS `
  -Body '{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"search_judgments","arguments":{"query":"Illegal Dispossession Act 2005 mens rea","limit":3}}}').result.structuredContent
```

---

## Architecture

```mermaid
flowchart LR
    C["MCP Clients<br/>(Claude, Cursor, Agents)"] -->|"POST /mcp + X-API-Key"| A["ApiKeyAuthMiddleware<br/>(SHA-256 + hmac.compare_digest)"]
    A --> Q["DailyRateLimiter (30/day/key)<br/>+ ResponseCache (TTL LRU)"]
    Q --> M["MCPServer (Streamable HTTP)<br/>4 Read-Only Tools"]
    M -->|"search_query: 768-dim ONNX<br/>(pre-baked in container)"| E["LocalNomicEmbedder<br/>(nomic-embed-text-v1.5-Q)"]
    E -->|"Top-40 Cosine HNSW"| DB[("PostgreSQL 16 + pgvector<br/>1,200 judgments / 18,846 chunks")]
    M -->|"Top-120 raw BM25 -> Top-40<br/>coverage-weighted GIN tsvector"| DB
    DB --> R["RRF (k=60) +<br/>Evidence Gate (threshold=0.28)"]
    R -->|">= 0.28: Ranked Hits<br/>< 0.28: Explicit Refusal"| C
```

---

## Tools Reference

All 4 MCP tools are read-only (`readOnlyHint=true`, `idempotentHint=true`), validate inputs with Pydantic v2, and return structured JSON outputs.

### 1. `search_judgments`

Hybrid semantic (`pgvector`) + coverage-weighted lexical (`search_tsv`) search fused with Reciprocal Rank Fusion (`k=60`).

| Parameter | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `query` | `string` | *required* | Legal research question, issue, statute, or facts. |
| `court` | `string \| null` | `null` | Optional court filter (aliases like `Lahore HC`, `Supreme Court of Pakistan` are canonicalized). |
| `year` | `integer \| null` | `null` | Optional judgment year filter (e.g., `2013`, `2024`). |
| `limit` | `integer` | `5` | Number of judgments to return (`1..10`; values `> 10` are clamped to `10`). |

<details>
<summary>Verified Live Responses (Answerable Hit &amp; Out-of-Domain Refusal)</summary>

**Answerable Query** (`"Illegal Dispossession Act 2005 mens rea"`, `limit=3` against live Azure endpoint):

```json
{
  "query": "Illegal Dispossession Act 2005 mens rea",
  "sufficient_evidence": true,
  "evidence_threshold": 0.28,
  "top_evidence_score": 0.7758,
  "refusal_message": null,
  "total_hits": 3,
  "hits": [
    {
      "citation": "2025 PHC 6025",
      "court": "Peshawar High Court",
      "year": 2025,
      "case_no": "Cr.A No. 36-M of 2024",
      "evidence_score": 0.7758,
      "sufficient_evidence": true
    },
    {
      "citation": "PLD 2011 QUETTA 76",
      "court": "Balochistan High Court",
      "year": 2011,
      "case_no": "Shahid Hakeem V. Altaf Hussain Agha and another",
      "evidence_score": 0.7314,
      "sufficient_evidence": true
    },
    {
      "citation": "PCRLJ 2016 1877",
      "court": "Balochistan High Court",
      "year": 2014,
      "case_no": "Muhammad Aalam V. Mehmood Khan and another",
      "evidence_score": 0.5791,
      "sufficient_evidence": true
    }
  ]
}
```

**Out-of-Domain Query** (`"How to bake sourdough bread"` against live Azure endpoint):

```json
{
  "query": "How to bake sourdough bread",
  "sufficient_evidence": false,
  "evidence_threshold": 0.28,
  "top_evidence_score": 0.1019,
  "refusal_message": "Insufficient evidence in the sample corpus (1,200 Pakistani court judgments) to answer this query reliably. No weak matches are returned.",
  "total_hits": 0,
  "hits": []
}
```

</details>

---

### 2. `get_judgment`

Retrieves full metadata and reassembles all clean `chunk_text` blocks in ascending `chunk_index` order.

| Parameter | Type | Description |
| :--- | :--- | :--- |
| `citation_or_id` | `string` | Judgment citation (e.g. `PLD 2011 SC 181`), case number, or internal numeric ID. |

**Verified Output (`"PLD 2011 SC 181"`):** `found: true`, `court: "Supreme Court"`, `chunk_count: 31`, `full_text` length `33,062` chars. Returns `found: false` with a clean error message when absent.

---

### 3. `verify_citation`

Exact and dot/whitespace-normalised citation lookup across `citation` and `parent_citation`. Never fuzzy-guesses.

| Parameter | Type | Description |
| :--- | :--- | :--- |
| `citation` | `string` | Citation string to verify (e.g. `P.L.D. 2011 SC 181` or `2024 CLC 1648`). |

**Verified Outputs:**
- `"P.L.D. 2011 SC 181"` → `exists: true`, `matched_citation: "PLD 2011 SC 181"`, `court: "Supreme Court"`, `year: 2010`, `case_no: "C.A.16/2010"`
- `"PLD 2099 SC 9999"` → `exists: false`, `note: "Citation not in sample corpus (1,200 of 10,243 judgments)."`

---

### 4. `check_overruled`

Reports `good_law | overruled | unknown` strictly from stored `status` metadata and lists sample judgments citing the authority (`citing_cases_in_sample`). Never guesses when `status` is unannotated.

| Parameter | Type | Description |
| :--- | :--- | :--- |
| `citation_or_id` | `string` | Judgment citation, case number, or internal numeric ID. |

**Verified Output (`"PLD 2011 SC 181"`):** `found: true`, `status: "unknown"`, `note: "No overruling status metadata is recorded for this judgment in the sample corpus (status field is empty/unannotated). Verify against official court records."`

---

## Security & Quota-Protection Design

| Control | Implementation | Source |
| :--- | :--- | :--- |
| **API-Key Auth** | Pure ASGI middleware checking `X-API-Key` or `Authorization: Bearer` against SHA-256 digests (`hmac.compare_digest`). `GET /health` remains unauthenticated. | [`security.py`](src/legal_mcp/security.py) |
| **Per-Key Rate Limit** | Thread-safe `DailyRateLimiter` enforcing `30` searches/day/key resetting at UTC midnight. | [`security.py`](src/legal_mcp/security.py) |
| **Result Capping** | `limit` clamped to `1..10` on every `search_judgments` call. | [`service.py`](src/legal_mcp/service.py) |
| **Response Caching** | Bounded TTL LRU `ResponseCache` (`512` entries, `3600s` TTL) serving identical tool calls without re-embedding or querying Postgres. | [`security.py`](src/legal_mcp/security.py) |
| **Privacy Logging** | Structured JSON logs emit `tool`, `key_id` (12-char digest prefix), `latency_ms`, `cache_hit`, and `status`—query text is omitted by default (`LOG_QUERY_TEXT=false`). | [`security.py`](src/legal_mcp/security.py) |
| **Local Embeddings Only** | Uses local ONNX `nomic-ai/nomic-embed-text-v1.5-Q` (`768`-dim) pre-baked in [`Dockerfile`](Dockerfile); zero external embedding or reranker API calls. | [`embeddings.py`](src/legal_mcp/embeddings.py) |
| **Runtime Isolation** | Runtime image installs only [`requirements.txt`](requirements.txt) (no Pinecone or Firestore SDKs/credentials). | [`Dockerfile`](Dockerfile) |

---

## Evaluation & Benchmarks

Evaluated against the live `pgvector` sample (`1,200` judgments, `18,846` chunks) with [`eval/run_eval.py`](eval/run_eval.py) and [`eval/golden_queries.json`](eval/golden_queries.json) (`nomic-ai/nomic-embed-text-v1.5-Q`, `RRF k=60`, `evidence_threshold=0.28`, `40.70s` total runtime):

| Metric | Measured Result | CI / Regression Gate | Status |
| :--- | :--- | :--- | :--- |
| **Answerable Hit@5** | `8/9 (0.889)` | `>= 0.750` | PASS |
| **Answerable MRR@5** | `0.778` | — | — |
| **Answerable Non-Refusal** | `9/9 (1.000)` | — | PASS |
| **Should-Refuse Accuracy** | `4/4 (1.000)` | `>= 1.000` | PASS |
| **Exact-Citation Accuracy** | `3/3 (1.000)` | `>= 1.000` | PASS |
| **Offline Test Suite (`pytest -v`)** | `24/24 passed (4.19s)` | Required | PASS |
| **Linter (`ruff check src tests eval`)** | `All checks passed!` | Required | PASS |

<details>
<summary>Per-query breakdown from <code>eval/last_eval_report.json</code></summary>

| Query ID | Type | Outcome | Top Score | Latency |
| :--- | :--- | :--- | :--- | :--- |
| `q01_qta_landlord_need` | answerable | MISS | `0.7607` | `2875.8ms` |
| `q02_qta_consecutive_sentences` | answerable | HIT rank 1 | `0.8371` | `2925.0ms` |
| `q03_qta_arms_license` | answerable | HIT rank 1 | `0.7197` | `2568.2ms` |
| `q04_lhc_custody_media` | answerable | HIT rank 2 | `0.3989` | `2809.4ms` |
| `q05_lhc_procurement_rule56` | answerable | HIT rank 1 | `0.8517` | `2535.1ms` |
| `q06_lhc_banking_limitation` | answerable | HIT rank 2 | `0.8937` | `3082.4ms` |
| `q07_phc_article_175a` | answerable | HIT rank 1 | `0.9126` | `2683.4ms` |
| `q08_sc_illegal_dispossession` | answerable | HIT rank 1 | `0.7520` | `2788.8ms` |
| `q09_sc_nov3_judges` | answerable | HIT rank 1 | `0.7150` | `3157.0ms` |
| `r01_sourdough_bread` | should_refuse | REFUSED (PASS) | `0.0509` | `2165.7ms` |
| `r02_california_dmv` | should_refuse | REFUSED (PASS) | `0.1577` | `2194.9ms` |
| `r03_quantum_qubits` | should_refuse | REFUSED (PASS) | `0.1760` | `2335.7ms` |
| `r04_nasa_artemis` | should_refuse | REFUSED (PASS) | `0.0470` | `2296.5ms` |
| `c01_verify_normalized_sc` | exact_citation | PASS (`PLD 2011 SC 181`) | — | — |
| `c02_verify_exact_clc` | exact_citation | PASS (`2024 CLC 1648`) | — | — |
| `c03_verify_missing_future` | exact_citation | PASS (`exists=False`) | — | — |

</details>

Reproduce against a running `pgvector` instance:

```powershell
python eval\run_eval.py --output eval\last_eval_report.json
```

---

## Self-Hosting & Local Development

### Option 1: Run the Prebuilt GHCR Container

```powershell
docker pull ghcr.io/muneeb21-hub/legal-mcp-server:v0.1.0
docker run --rm -p 8000:8000 `
  -e DATABASE_URL="postgresql://user:pass@host:5432/legal_mcp?sslmode=require" `
  -e MCP_API_KEYS="local-dev-key-123" `
  ghcr.io/muneeb21-hub/legal-mcp-server:v0.1.0
```

### Option 2: Local Python + Docker `pgvector`

```powershell
# 1. Create & activate virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[dev]"

# 2. Start PostgreSQL 16 + pgvector
docker compose up -d db

# 3. Run unit tests & lint
pytest -v
ruff check src tests eval

# 4. Start the Streamable HTTP MCP server
$env:MCP_API_KEYS = "local-dev-key-123"
uvicorn legal_mcp.server:app --host 127.0.0.1 --port 8000
```

### Runtime Environment Variables

See [`.env.example`](.env.example) for the complete template.

| Variable | Default | Description |
| :--- | :--- | :--- |
| `DATABASE_URL` | `postgresql://legal_mcp:legal_mcp_dev_password@localhost:5432/legal_mcp` | PostgreSQL + `pgvector` connection string. |
| `MCP_API_KEYS` | `""` | Comma-separated API keys or `sha256:<hex>` digests (fails closed when empty). |
| `EMBEDDING_MODEL` | `nomic-ai/nomic-embed-text-v1.5-Q` | Local fastembed ONNX model (`768`-dim). |
| `EMBEDDING_DIM` | `768` | Expected embedding vector dimension. |
| `EVIDENCE_THRESHOLD` | `0.28` | Minimum calibrated score required before returning search hits. |
| `RRF_K` | `60` | Reciprocal Rank Fusion constant. |
| `MAX_RESULTS_PER_SEARCH` | `10` | Hard upper bound on results returned per search call. |
| `DAILY_RATE_LIMIT` | `30` | Maximum searches per API key per UTC day. |
| `CACHE_TTL_SECONDS` | `3600` | TTL for identical-query response cache. |
| `CACHE_MAX_SIZE` | `512` | Maximum entries in response cache. |
| `LOG_QUERY_TEXT` | `false` | Whether to include raw query text in structured JSON logs. |

---

## Limitations & Roadmap

### Known Limitations
- **Sample Coverage:** Indexes **1,200** of **10,243** judgments; citations outside the sample accurately return `exists: false`.
- **Unannotated Status Metadata:** Source records in the public sample omit `status`, so `check_overruled` reports `unknown` until status annotations are added.
- **In-Memory Quota & Cache:** `DailyRateLimiter` and `ResponseCache` live in process memory and reset on container restart or scale-to-zero.

### Roadmap
- Optional Redis backend for persistent cross-replica daily rate limits and caching.
- Automated citation-graph enrichment for overruled/distinguished annotations.
- Expanded corpus coverage toward the full 10,243-judgment archive.

---

## License, Privacy, Security & Contributing

- **License:** Released under the [MIT License](LICENSE).
- **Privacy Policy:** See [PRIVACY.md](PRIVACY.md) for data processing, non-logging defaults, and zero third-party AI data sharing.
- **Security Policy:** See [SECURITY.md](SECURITY.md) for the security model and responsible vulnerability disclosure.
- **Registry Manifest:** Discovery metadata is published in [server.json](server.json).
- **Contributing:** Contributions are welcome! Fork the repo, create a feature branch, ensure `ruff check src tests eval` and `pytest -v` pass, and open a Pull Request.

> **Disclaimer:** This project is an open-source information retrieval tool for legal research and AI engineering demonstration. It does **not** constitute legal advice; always verify citations and case status against official Pakistani law reports and court records.
