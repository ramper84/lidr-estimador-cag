"""
Attachment text extraction — Path B (local extraction).

Path B was chosen over Path A (provider Files API) for three reasons:
1. Provider-agnostic: the LiteLLM Router can switch between OpenAI and Anthropic
   at runtime; multimodal Files API calls are provider-specific and would require
   branching logic or locking the session to one provider.
2. Consistent pipeline: extracted text flows through the same Jinja2 templates,
   guardrails, and cache layer as the rest of the prompt — no special-casing.
3. RAG preparation: this extraction layer is the natural seam where chunking,
   embedding, and retrieval will be added in later sessions.

Supported formats: PDF (pypdf), Word (python-docx).
Unsupported types and extraction errors are logged and skipped — they never
block the request, because the transcript alone is sufficient for an estimation.
"""

import io

import structlog
from fastapi import UploadFile

log = structlog.get_logger()

_SEPARATOR = "--- attachment: {name} ---"
_SUPPORTED = {".pdf", ".docx"}


def _ext(filename: str) -> str:
    return ("." + filename.rsplit(".", 1)[-1].lower()) if "." in filename else ""


def _extract_pdf(content: bytes) -> str:
    import pypdf

    reader = pypdf.PdfReader(io.BytesIO(content))
    return "\n".join(page.extract_text() or "" for page in reader.pages).strip()


def _extract_docx(content: bytes) -> str:
    import docx

    doc = docx.Document(io.BytesIO(content))
    return "\n".join(p.text for p in doc.paragraphs if p.text.strip())


async def extract_and_build_blocks(files: list[UploadFile]) -> str:
    """Extract text from each uploaded file and return concatenated attachment blocks.

    Each block is preceded by a human-readable separator so the LLM can
    distinguish where the transcript ends and each document begins:

        --- attachment: spec.pdf ---

        <extracted text>

    Unsupported file types and extraction failures are logged at warning level
    and skipped without raising, so a bad attachment never kills a valid request.
    """
    blocks: list[str] = []

    for file in files:
        name = file.filename or "unnamed"
        ext = _ext(name)

        if ext not in _SUPPORTED:
            log.warning("attachment_type_unsupported", filename=name, ext=ext)
            continue

        try:
            content = await file.read()
            text = _extract_pdf(content) if ext == ".pdf" else _extract_docx(content)

            if not text.strip():
                log.warning("attachment_empty", filename=name)
                continue

            blocks.append(f"\n\n{_SEPARATOR.format(name=name)}\n\n{text}")
            log.info("attachment_extracted", filename=name, chars=len(text))

        except Exception as exc:
            log.warning("attachment_extraction_failed", filename=name, error=str(exc))

    return "".join(blocks)
