"""
Heuristic metadata extraction — updates ProjectMetadata after each session turn.

Approach chosen: heuristic over LLM extractor.

Rationale:
- agreed_scope comes from EstimationResult.summary — already structured, validated
  Pydantic data. Zero ambiguity, zero extra API calls.
- mentioned_technologies: a curated keyword list over the transcript covers 90%+
  of the tech vocabulary that appears in estimation conversations. Fast and cheap.
- project_name and team size: lightweight regex patterns that catch the most common
  phrasings ("a system called X", "team of 3 developers").

An LLM extractor would be more robust on edge cases, but adds one API round-trip
per session turn (latency + cost) and introduces a second prompt to version and
maintain. For the metadata's purpose here — ambient consistency aid across turns,
not authoritative record — the heuristic is the right trade-off.

Merge policy: technologies accumulate across turns; agreed_scope always takes the
latest LLM summary; project_name and team_size are set-once (first extraction wins).
"""

import re

from app.schemas import EstimationResult, ProjectMetadata

# ── technology keyword list ───────────────────────────────────────────────────

_TECH_KEYWORDS: frozenset[str] = frozenset({
    # frontend
    "react", "vue", "angular", "next.js", "nextjs", "svelte",
    "typescript", "javascript", "tailwind", "shadcn",
    # backend
    "python", "fastapi", "django", "flask",
    "node.js", "nodejs", "express", "go", "golang",
    "java", "spring", "kotlin", "ruby", "rails",
    "php", "laravel", "rust", "c#", ".net", "elixir",
    # databases
    "postgresql", "postgres", "mysql", "sqlite", "mongodb",
    "redis", "elasticsearch", "dynamodb", "cassandra", "firebase", "supabase",
    # cloud / infra
    "aws", "azure", "gcp", "docker", "kubernetes", "k8s",
    "terraform", "cloudflare", "vercel", "railway",
    # mobile
    "ios", "android", "react native", "flutter", "swift",
    # integrations / SaaS
    "stripe", "plaid", "hubspot", "salesforce", "twilio",
    "sendgrid", "auth0", "cognito",
    # AI / ML
    "openai", "anthropic", "langchain", "pytorch",
    "tensorflow", "llm", "rag",
})

# ── project name patterns ─────────────────────────────────────────────────────

_NAME_PATTERNS: list[re.Pattern] = [
    # quoted: "InvoiceFlow" or 'InvoiceFlow'
    re.compile(r'"([A-Z][A-Za-z0-9\s]{2,30})"'),
    re.compile(r"'([A-Z][A-Za-z0-9\s]{2,30})'"),
    # "called/named X" or "project X"
    re.compile(
        r'(?:called|named|branded as|project[:\s]+)\s*"?([A-Z][A-Za-z0-9]{2,25})"?',
        re.IGNORECASE,
    ),
    # "X platform/system/app/portal/tool" where X starts with a capital
    re.compile(
        r'\b([A-Z][A-Za-z0-9]{2,20})\s+(?:platform|system|app|application|portal|tool)\b'
    ),
]

# ── team size patterns ────────────────────────────────────────────────────────

_TEAM_PATTERNS: list[re.Pattern] = [
    re.compile(r'(\d+)\s+(?:developer|engineer|dev|programmer)', re.IGNORECASE),
    re.compile(r'team\s+of\s+(\d+)', re.IGNORECASE),
    re.compile(r'(\d+)[-\s]person\s+team', re.IGNORECASE),
]


def _extract_technologies(text: str) -> list[str]:
    lower = text.lower()
    found: list[str] = []
    for kw in _TECH_KEYWORDS:
        # Multi-word and dotted keywords (e.g. "react native", "next.js") are
        # specific enough for substring matching without false positives.
        # Single short words (e.g. "go", "aws") need word-boundary guards.
        if " " in kw or "." in kw:
            if kw in lower:
                found.append(kw)
        else:
            if re.search(r"\b" + re.escape(kw) + r"\b", lower):
                found.append(kw)
    return sorted(found)


def _extract_project_name(text: str) -> str | None:
    for pattern in _NAME_PATTERNS:
        m = pattern.search(text)
        if m:
            candidate = m.group(1).strip()
            # Reject single common words that are false positives
            if candidate.lower() not in {"the", "a", "an", "this", "our", "new"}:
                return candidate
    return None


def _extract_team_size(text: str) -> int | None:
    for pattern in _TEAM_PATTERNS:
        m = pattern.search(text)
        if m:
            value = int(m.group(1))
            if 1 <= value <= 100:  # sanity-check
                return value
    return None


def update_metadata(
    metadata: ProjectMetadata,
    user_transcript: str,
    llm_result: EstimationResult,
) -> None:
    """Update *metadata* in-place from the latest user transcript and LLM result.

    Called after each session turn. Mutates the ProjectMetadata object stored
    on the session so the next turn's system prompt reflects accumulated context.
    """
    # agreed_scope: always take the latest LLM summary — it IS the agreed scope
    metadata.agreed_scope = llm_result.summary

    # technologies: merge (accumulate across turns, deduplicate)
    new_techs = _extract_technologies(user_transcript)
    if new_techs:
        existing = set(metadata.mentioned_technologies)
        metadata.mentioned_technologies = sorted(existing | set(new_techs))

    # project_name: set-once (first extraction wins — don't overwrite a known name)
    if not metadata.project_name:
        metadata.project_name = _extract_project_name(user_transcript)

    # team size: set-once
    if metadata.assumed_team_size is None:
        metadata.assumed_team_size = _extract_team_size(user_transcript)
