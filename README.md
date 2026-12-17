# Pakistani Legal Research MCP Server

A public, **retrieval-only** Model Context Protocol (MCP) server for Pakistani court judgments built with `mcp` (`MCPServer`, Streamable HTTP), PostgreSQL `pgvector`, PostgreSQL BM25/tsvector full-text search, Reciprocal Rank Fusion (`k=60`), and local 768-dim `nomic-embed-text-v1.5-Q` embeddings.

> **Scope & Design Note:** No LLM generation or reranker API calls run on this server—the connected MCP client's own model performs reasoning over retrieved verbatim chunks. The runtime database holds a **stratified 1,200-judgment sample (18,846 chunks, 2005–2026)** from a **10,243-judgment** Pakistani case-law corpus, completely isolated from production Pinecone/Firestore credentials.

---

## Architecture

```mermaid
flowchart LR
    C["MCP Clients (Claude Desktop, Cursor, AI Connect)"] -->|"POST /mcp + X-API-Key"| M["ApiKeyAuthMiddleware (SHA-256)"]
    M --> L["DailyRateLimiter (30/day/key) + ResponseCache (TTL LRU)"]
    L --> S["MCPServer (Streamable HTTP, 4 Tools)"]
    S -->|"search_query: 768-dim ONNX"| E["LocalNomicEmbedder (nomic-ai/nomic-embed-text-v1.5-Q)"]
    E -->|"Top-40 Cosine HNSW"| DB[("PostgreSQL 16 + pgvector")]
    S -->|"Top-120 -> Coverage-Weighted Top-40"| DB
    DB --> F["RRF (k=60) + Evidence Gate (threshold=0.28)"]
    F -->|"Score >= 0.28: Ranked Hits / Score < 0.28: Refusal"| C
```

---

## MCP Tools & Measured Example Outputs

All tools are read-only, return structured Pydantic schemas, and expose `GET /health` unauthenticated.

| Tool | Purpose | Real Smoke-Test Output |
| :--- | :--- | :--- |
| `search_judgments(query, court=None, year=None, limit=5)` | Hybrid dense + coverage-weighted BM25 (`RRF k=60`) with evidence gate (`0.28`). | **Hit:** `"Illegal Dispossession Act 2005 mens rea civil land dispute"` → `sufficient_evidence=true`, `top_evidence_score=0.7696`, hits `['PLD 2011 SC 181', 'PCRLJ 2016 1877', 'PCRLJ 2025 1403']`<br>**Refusal:** `"How to bake sourdough bread in a Dutch oven"` → `sufficient_evidence=false`, `top_evidence_score=0.0611`, `total_hits=0`, `refusal_message="Insufficient evidence in the sample corpus (1,200 Pakistani court judgments) to answer this query reliably. No weak matches are returned."` |
| `get_judgment(citation_or_id)` | Reassembles all clean `chunk_text` blocks in `chunk_index` order with metadata. | `"PLD 2011 SC 181"` → `found=true`, `court="Supreme Court"`, `chunk_count=31`, `full_text` length `33,062` chars |
| `verify_citation(citation)` | Exact / dot-and-space-normalised lookup on `citation` & `parent_citation` (never fuzzy-guesses). | **Match:** `"P.L.D. 2011 SC 181"` → `exists=true`, `matched_citation="PLD 2011 SC 181"`, `case_no="C.A.16/2010"`<br>**Miss:** `"PLD 2099 SC 9999"` → `exists=false`, `note="Citation not in sample corpus (1,200 of 10,243 judgments)."` |
| `check_overruled(citation_or_id)` | Reports `good_law \| overruled \| unknown` strictly from stored metadata + `cited_cases`. | `"PLD 2011 SC 181"` → `found=true`, `status="unknown"` (`status` field unannotated in sample metadata) |

---

## Quota-Protection & Security Design

- **Zero external AI APIs at runtime:** Embeddings use local CPU ONNX (`nomic-ai/nomic-embed-text-v1.5-Q`, 768-dim); no Gemini, OpenAI, or reranker API calls.
- **API-key authentication:** `ApiKeyAuthMiddleware` validates `X-API-Key` or `Authorization: Bearer` against SHA-256 digests (`sha256:<hex>` supported) using constant-time `hmac.compare_digest`.
- **Per-key daily quota & capping:** `DailyRateLimiter` enforces `30` searches/day/key (resetting at UTC midnight), and `limit` is clamped to `1..10`.
- **Response caching:** Bounded TTL LRU `ResponseCache` serves identical queries without re-embedding or querying Postgres.
- **Privacy-preserving logging:** Structured JSON logs record `tool`, `key_id` (12-char digest prefix), `latency_ms`, `cache_hit`, and `status`; query text is omitted by default (`LOG_QUERY_TEXT=false`).
- **Runtime isolation:** `Dockerfile` installs only runtime `requirements.txt` (no `pinecone` SDK); `docker-compose.yml` never mounts `.env`.
- **Honest corpus disclosure:** The sample covers **1,200 of 10,243 judgments** (`2005–2026`); unannotated citations/status fields explicitly report `"not in sample corpus"` or `"unknown"`.

---

## Local Quickstart (Windows PowerShell)

```powershell
# 1. Create & activate virtual environment, install dependencies
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[dev,export]"

# 2. Start pgvector PostgreSQL and verify it is healthy
docker compose up -d db
docker compose ps

# 3. Build or supply data/sample_judgments.jsonl, then ingest into pgvector (idempotent)
python scripts\ingest.py

# 4. Run offline unit tests & lint
pytest -v
ruff check src scripts tests eval

# 5. Start the MCP server locally
$env:MCP_API_KEYS = "local-dev-key-123"
uvicorn legal_mcp.server:app --host 127.0.0.1 --port 8000
```

### Example MCP Client Config (Cursor / HTTP Clients)

```json
{
  "mcpServers": {
    "pakistani-legal-research": {
      "url": "http://127.0.0.1:8000/mcp",
      "headers": {
        "X-API-Key": "local-dev-key-123"
      }
    }
  }
}
```

---

## Evaluation Results

Measured against the live `pgvector` sample (`1,200` judgments, `18,846` chunks) using [`eval/run_eval.py`](eval/run_eval.py) and [`eval/golden_queries.json`](eval/golden_queries.json) (`nomic-ai/nomic-embed-text-v1.5-Q`, `RRF k=60`, `evidence_threshold=0.28`, `40.70s` total runtime):

| Metric | Measured Result | Gate Threshold | Status |
| :--- | :--- | :--- | :--- |
| Answerable Hit@5 | `8/9 (0.889)` | `>= 0.750` | PASS |
| Answerable MRR@5 | `0.778` | — | — |
| Answerable Non-Refusal | `9/9 (1.000)` | — | PASS |
| Should-Refuse Accuracy | `4/4 (1.000)` | `>= 1.000` | PASS |
| Exact-Citation Accuracy | `3/3 (1.000)` | `>= 1.000` | PASS |
| Offline Unit Tests (`pytest -v`) | `24/24 passed (4.88s)` | — | PASS |
| Lint (`ruff check src scripts tests eval`) | `All checks passed!` | — | PASS |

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

Reproduce anytime:

```powershell
python eval\run_eval.py --output eval\last_eval_report.json
```

---

## Limitations & Roadmap

### Limitations
- **Sample coverage:** Indexes **1,200** of **10,243** judgments; citations outside the sample return `exists=false` rather than guessing.
- **Unannotated status metadata:** The exported sample records omit `status` (`""`), so `check_overruled` honestly reports `unknown` unless status annotations are added.
- **In-memory rate limit & cache:** Both reset on container restart or Azure Container Apps scale-to-zero; no external Redis dependency is required.
- **Not legal advice:** Research retrieval tool only; always verify authorities against official law reports.

### Roadmap
- Pre-bake `nomic-ai/nomic-embed-text-v1.5-Q` ONNX weights into `Dockerfile` for sub-second Azure Container Apps cold starts.
- Optional Redis backend for persistent cross-replica daily rate limits.
- Citation-graph enrichment to annotate overruled / distinguished relationships automatically.

---

## Cloud Deployment

See [`docs/azure-container-apps-runbook.md`](docs/azure-container-apps-runbook.md) for the step-by-step Azure Container Apps deployment runbook (`min-replicas 0` scale-to-zero, Azure secret refs, `pgvector` Flexible Server setup, `$10` budget alert, and smoke tests).
