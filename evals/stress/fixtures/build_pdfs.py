"""Generate synthetic PDF attachments at calibrated sizes (Session 6 stress exercise).

Sizes target: 5 KB (~2 pages), 20 KB (~8 pages), 50 KB (~20 pages), 100 KB
(near MAX_ATTACHMENT_CHARS-style caps — used to observe truncation/latency
behaviour on large attachments). 0 KB is the baseline and needs no file — the
runner simply omits the ``attachments`` multipart field.

Deterministic and cheap to regenerate — content is Lorem-Ipsum-style repeated
paragraph text, not committed to the repo. Run directly to (re)build the
fixtures used by evals/stress/run.py::

    uv run python -m evals.stress.fixtures.build_pdfs
"""

from __future__ import annotations

from pathlib import Path

from reportlab.lib.pagesizes import LETTER
from reportlab.pdfgen import canvas

_FIXTURES_DIR = Path(__file__).parent

_PARAGRAPH = (
    "Lorem ipsum dolor sit amet, consectetur adipiscing elit. The vendor "
    "portal must support catalogue browsing, request-for-quote workflows, "
    "and basic reporting for procurement teams across multiple business "
    "units. Integration points include the existing ERP, an SSO provider, "
    "and a document management system for compliance records. Performance "
    "targets assume peak concurrency of two hundred users during month-end "
    "close. Sed do eiusmod tempor incididunt ut labore et dolore magna "
    "aliqua. Ut enim ad minim veniam, quis nostrud exercitation ullamco "
    "laboris nisi ut aliquip ex ea commodo consequat."
)

# Target sizes are approximate — reportlab output size depends on font
# metrics, not just character count, so each target maps to a page count
# calibrated empirically rather than to an exact byte budget.
_TARGETS_KB: dict[int, int] = {
    5: 3,
    20: 16,
    50: 44,
    100: 90,
}


def _build_pdf(path: Path, pages: int) -> None:
    c = canvas.Canvas(str(path), pagesize=LETTER)
    width, height = LETTER
    for page_num in range(pages):
        c.setFont("Helvetica-Bold", 14)
        c.drawString(72, height - 72, f"Project Specification — Page {page_num + 1}/{pages}")
        c.setFont("Helvetica", 10)
        text_obj = c.beginText(72, height - 100)
        text_obj.setLeading(14)
        # Wrap the paragraph into fixed-width lines; repeat until the page is full.
        line = ""
        y_lines = 0
        max_lines = 45
        words = (_PARAGRAPH + " ") * 6
        for word in words.split():
            if len(line) + len(word) + 1 > 95:
                text_obj.textLine(line)
                line = word
                y_lines += 1
                if y_lines >= max_lines:
                    break
            else:
                line = f"{line} {word}".strip()
        if line and y_lines < max_lines:
            text_obj.textLine(line)
        c.drawText(text_obj)
        c.showPage()
    c.save()


def build_all() -> list[Path]:
    """Build every fixture and return the written paths."""
    written: list[Path] = []
    for size_kb, pages in _TARGETS_KB.items():
        path = _FIXTURES_DIR / f"attach_{size_kb}kb.pdf"
        _build_pdf(path, pages)
        actual_kb = path.stat().st_size / 1024
        print(f"  wrote {path.name}  ({actual_kb:.1f} KB, {pages} pages)")
        written.append(path)
    return written


if __name__ == "__main__":
    print("Building synthetic PDF fixtures...")
    build_all()
