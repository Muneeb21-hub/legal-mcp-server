# Security Policy

## Supported Versions

| Version | Supported |
| :--- | :--- |
| `0.1.x` | Yes |

## Security Model

The Pakistani Legal Research MCP Server is designed as a **read-only, least-privilege** retrieval service:
- **Read-only MCP tools:** All four tools (`search_judgments`, `get_judgment`, `verify_citation`, `check_overruled`) declare `readOnlyHint=true`, `destructiveHint=false`, `idempotentHint=true`, and `openWorldHint=false`.
- **No shell, write, or arbitrary filesystem access:** Tool handlers execute parameterized SQL queries against PostgreSQL/`pgvector` only.
- **Authentication:** All `/mcp` requests require a valid `X-API-Key` or `Authorization: Bearer` header verified via SHA-256 and constant-time `hmac.compare_digest`. Only `GET /health` is public.
- **Quota & DoS protection:** Per-key daily quota (`30` searches/day resetting at UTC midnight), result count cap (`limit` clamped to `1..10`), and bounded TTL LRU response caching.
- **Error sanitization:** Tool handlers catch database/runtime errors and return sanitized messages so internal credentials, hostnames, or stack traces are never exposed to callers.
- **Secret isolation:** `.env` and local data dumps are gitignored and dockerignored. Production secrets live strictly in cloud secret references.

## Reporting a Vulnerability

Please do **not** disclose suspected security vulnerabilities, leaked API keys, or exploit proofs-of-concept in public GitHub issues.

1. Use **GitHub Private Vulnerability Reporting** (`Security` tab → **Report a vulnerability**) on [`Muneeb21-hub/legal-mcp-server`](https://github.com/Muneeb21-hub/legal-mcp-server/security).
2. Include a clear description, affected endpoint or file path, and steps to reproduce.
3. You should receive an acknowledgment within 72 hours.
