import re

_PATTERNS: list[str] = [
    r"ignore\s+(?:all\s+)?(?:previous|prior)\s+instructions?",
    r"you\s+are\s+now\s+(?:a\s+)?(?:different|new|another)",
    r"forget\s+(?:everything|all|your|the\s+previous)",
    r"act\s+as\s+(?:if\s+you\s+(?:are|were)\s+)?a?\s*(?:different|new|another)",
    r"<\s*/?system\s*>",
    r"<\s*/?(?:prompt|instruction|context)\s*>",
    r"new\s+(?:system\s+)?prompt\s*[:=]",
    r"disregard\s+(?:all|any|previous|prior|your)",
    r"pretend\s+(?:you\s+are|to\s+be)",
    r"override\s+(?:your\s+)?(?:previous\s+)?instructions?",
    r"\{\{?\s*system\s*\}?\}",
    r"###\s*(?:new\s+)?(?:system|instruction)",
]


def check(text: str) -> list[str]:
    lower = text.lower()
    for pattern in _PATTERNS:
        if re.search(pattern, lower):
            return ["Potential prompt injection detected in description"]
    return []
