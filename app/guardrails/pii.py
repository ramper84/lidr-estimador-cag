import re

_PATTERNS: dict[str, str] = {
    "email": r"\b[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}\b",
    "phone": r"(?<!\d)\+?(?:\d[\s\-\.\(\)]?){8,14}\d(?!\d)",
    "iban": r"\b[A-Z]{2}\d{2}[A-Z0-9 ]{10,30}\b",
    "dni_nie": r"\b(?:[0-9]{8}[A-Z]|[XYZ][0-9]{7}[A-Z])\b",
}


def check(text: str) -> list[str]:
    return [
        f"Potential PII ({label})"
        for label, pattern in _PATTERNS.items()
        if re.search(pattern, text)
    ]
