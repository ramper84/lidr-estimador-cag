import re
from dataclasses import dataclass, field

# ── anchor patterns ───────────────────────────────────────────────────────────
# Ordered from most specific to most general.
# False negatives are safe (turn falls back to summarization).
# False positives are expensive (anchor never leaves the prompt).
# Tune conservatively.

_ANCHOR_PATTERNS: dict[str, re.Pattern] = {
    "nda": re.compile(
        r"\bnda\b|non.?disclosure\s+agreement", re.IGNORECASE
    ),
    "scope_frozen": re.compile(
        r"scope\s+(is\s+)?(frozen|locked|finalized|signed\s+off)",
        re.IGNORECASE,
    ),
    "budget_locked": re.compile(
        r"budget\s+(is\s+)?(locked|fixed|approved|confirmed|capped)",
        re.IGNORECASE,
    ),
    "compliance": re.compile(
        r"\b(gdpr|hipaa|sox|pci[- ]?dss|iso\s*27001)\b",
        re.IGNORECASE,
    ),
    "deadline_hard": re.compile(
        r"hard\s+deadline|non.?negotiable\s+deadline"
        r"|must\s+(go\s+live|launch|ship|deliver)\s+by",
        re.IGNORECASE,
    ),
    "contractual": re.compile(
        r"\b(sla|service\s+level\s+agreement|contractual|penalty\s+clause)\b",
        re.IGNORECASE,
    ),
    "explicit_commitment": re.compile(
        r"\b(committed|commitment|we\s+agreed|final\s+decision|locked\s+in)\b",
        re.IGNORECASE,
    ),
    "signed_contract": re.compile(
        r"signed\s+(the\s+)?contract|contract\s+signed|signed\s+off\s+on",
        re.IGNORECASE,
    ),
}


@dataclass
class AnchorMatch:
    is_anchor: bool
    matched_rules: list[str] = field(default_factory=list)


class AnchorDetector:
    """Classify whether a user turn carries a durable commitment.

    mode="heuristic" (default) — regex patterns, zero API calls, zero latency.
    mode="llm" — not implemented yet; falls back to heuristic silently.

    Design note from the base course repo:
    False negatives just demote a turn to the regular sliding window (which then
    gets summarised). False positives bloat the prompt because anchors are never
    evicted. Tune the patterns conservative.
    """

    def __init__(self, mode: str = "heuristic") -> None:
        if mode not in {"heuristic", "llm"}:
            raise ValueError(f"Unknown anchor_detection_mode: {mode!r}")
        self.mode = mode

    def is_anchor(self, user_content: str) -> AnchorMatch:
        return self._heuristic(user_content)

    def _heuristic(self, text: str) -> AnchorMatch:
        matched: list[str] = [
            name
            for name, pattern in _ANCHOR_PATTERNS.items()
            if pattern.search(text)
        ]
        return AnchorMatch(is_anchor=bool(matched), matched_rules=matched)
