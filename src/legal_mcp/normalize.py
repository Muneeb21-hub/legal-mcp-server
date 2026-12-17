"""Normalization, court canonicalization, and hashing helpers for legal records."""

from __future__ import annotations

import hashlib
import re

_COURT_ALIASES: dict[str, str] = {
    "lahore hc": "Lahore High Court",
    "lhc": "Lahore High Court",
    "lahore high court": "Lahore High Court",
    "sindh hc": "Sindh High Court",
    "shc": "Sindh High Court",
    "sindh high court": "Sindh High Court",
    "high court of sindh": "Sindh High Court",
    "peshawar hc": "Peshawar High Court",
    "phc": "Peshawar High Court",
    "peshawar high court": "Peshawar High Court",
    "balochistan hc": "Balochistan High Court",
    "bhc": "Balochistan High Court",
    "balochistan high court": "Balochistan High Court",
    "islamabad hc": "Islamabad High Court",
    "ihc": "Islamabad High Court",
    "islamabad high court": "Islamabad High Court",
    "supreme court": "Supreme Court",
    "supreme court of pakistan": "Supreme Court",
    "scp": "Supreme Court",
    "sc": "Supreme Court",
    "federal shariat court": "Federal Shariat Court",
    "fsc": "Federal Shariat Court",
    "federal constitutional court": "Federal Constitutional Court",
}


def normalize_key_part(value: str | None) -> str:
    """Collapse internal whitespace, trim, and lowercase a string key component."""
    if not value:
        return ""
    return re.sub(r"\s+", " ", str(value)).strip().lower()


def normalize_citation(value: str | None) -> str:
    """Normalize a citation string for exact/normalised lookup without fuzzy guessing."""
    if not value:
        return ""
    without_dots = str(value).replace(".", "")
    return re.sub(r"\s+", " ", without_dots).strip().lower()


def make_judgment_key(
    parent_citation: str | None,
    citation: str | None,
    case_no: str | None,
) -> str:
    """Build deterministic natural key '<norm_citation>|<norm_case_no>' for idempotent upserts."""
    cit = normalize_citation(parent_citation or citation)
    case = normalize_key_part(case_no)
    return f"{cit}|{case}"


def canonical_court(court: str | None) -> str:
    """Map known Pakistani court abbreviations/aliases to canonical display names."""
    cleaned = re.sub(r"\s+", " ", str(court or "")).strip()
    if not cleaned:
        return ""
    return _COURT_ALIASES.get(cleaned.lower(), cleaned)


def build_embedding_text(context_prefix: str | None, chunk_text: str) -> str:
    """Combine context_prefix and chunk_text for embedding without mutating stored chunk_text."""
    ctx = (context_prefix or "").strip()
    body = chunk_text.strip()
    if ctx and body:
        return f"{ctx}\n\n{body}"
    return body or ctx


def compute_chunk_hash(model_name: str, context_prefix: str | None, chunk_text: str) -> str:
    """Compute a deterministic SHA-256 digest over model name, context_prefix, and chunk_text."""
    payload = "\x1f".join([model_name.strip(), (context_prefix or "").strip(), chunk_text.strip()])
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()
