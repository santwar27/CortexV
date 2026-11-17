"""Extract page-aligned PDF text for narration outside the chat pipeline."""

import os
import re
import tempfile
from io import BytesIO
from pathlib import Path

from pypdf import PdfReader
from pypdf.errors import PyPdfError

from src.core import pdf_text
from src.tools.local_reader import quiet_pdf_repairs

MAX_PDF_BYTES = 16 * 1024 * 1024
MAX_PAGES = 500
MAX_TEXT_CHARS = 2_000_000
MAX_OCR_PAGES = 10
_THIN_PAGE_CHARS = 40  # Same cutoff as LocalFileReader.
_NO_TEXT = "O PDF não tem texto selecionável. Se for digitalizado, aplique OCR antes de abrir."
_OCR_NOTICE = "Texto reconhecido por OCR no dispositivo. Pode conter erros de reconhecimento."
_TOO_MUCH_TEXT = "O PDF tem texto demais para abrir de uma vez. Abra uma parte."
_WORD_LINE_SEPARATOR = re.compile(r"(?<=\S)[ \t]*\n \n(?=[ \t]*\S)")
_NARRATION_CHARACTERS = str.maketrans({
    "\u200b": None, "\ufeff": None,
    "ﬁ": "fi", "ﬂ": "fl", "ﬀ": "ff", "ﬃ": "ffi", "ﬄ": "ffl",
})


class PdfReaderError(ValueError):
    """A problem with the selected document that can be shown to the reader."""


def _extract_text_layer(contents: bytes | bytearray) -> list[str]:
    if not contents.startswith(b"%PDF-"):
        raise PdfReaderError("O arquivo selecionado não é um PDF válido.")
    pages = []
    total_chars = 0
    try:
        with quiet_pdf_repairs(), BytesIO(contents) as stream:
            reader = PdfReader(stream)
            if reader.is_encrypted:
                raise PdfReaderError("Este PDF está protegido. Abra uma cópia desbloqueada.")
            if len(reader.pages) > MAX_PAGES:
                raise PdfReaderError("O PDF tem mais de 500 páginas. Abra uma parte do documento.")
            for page in reader.pages:
                text = (page.extract_text() or "").strip()
                total_chars += len(text)
                if total_chars > MAX_TEXT_CHARS:
                    raise PdfReaderError(_TOO_MUCH_TEXT)
                pages.append(text)
    except PdfReaderError:
        raise
    except (PyPdfError, ValueError, TypeError, KeyError, IndexError, RecursionError):
        raise PdfReaderError("Não consegui extrair o texto deste PDF.") from None
    return pages


def _join_word_lines(text: str) -> str:
    # Google Docs text layers can put one ASCII space on its own line
    # between words. Keep empty and multi-space lines as paragraph breaks.
    joined, separators = _WORD_LINE_SEPARATOR.subn(" ", text)
    if separators >= 8 and separators * 3 >= text.count("\n") + 1:
        return joined
    return text


def _narration_text(text: str, *, from_pypdf: bool = False) -> str:
    text = text.translate(_NARRATION_CHARACTERS)
    if from_pypdf:
        text = _join_word_lines(text)
    lines = "\n".join(re.sub(r"\s+", " ", line).strip() for line in text.splitlines())
    paragraphs = re.split(r"\n{2,}", lines.strip())
    for index, paragraph in enumerate(paragraphs):
        joined = re.sub(r"(?<=[^\W\d_])-\n(?=([^\W\d_]))",
                        lambda match: "" if match[1].islower() else "-\n", paragraph)
        paragraphs[index] = joined.replace("\n", " ")
    return "\n\n".join(paragraphs)


def _ocr_candidates(pages: list[str]) -> list[int]:
    if os.getenv("CORTEX_OCR", "1").strip().lower() in ("0", "false", "off"):
        return []
    mostly_thin = sum(len(text) < _THIN_PAGE_CHARS for text in pages) * 2 > len(pages)
    return [number for number, text in enumerate(pages, 1)
            if not text or (mostly_thin and len(text) < _THIN_PAGE_CHARS)]


def _recognise_pages(path: str, raw_pages: list[str], candidates: list[int]) -> dict[int, str]:
    if not candidates:
        return {}
    try:
        from src.tools.ocr import ocr_pdf_pages

        recognised = ocr_pdf_pages(path, candidates)
    except Exception:
        return {}
    replacements = {}
    for number in candidates:
        text = recognised.get(number, "").strip()
        if len(text) > 2 * len(raw_pages[number - 1]):
            replacements[number] = text
    return replacements


def extract_pdf_pages(contents: bytes | bytearray) -> dict:
    raw_pages = _extract_text_layer(contents)
    candidates = _ocr_candidates(raw_pages)
    skipped = candidates[MAX_OCR_PAGES:]
    compare = any(raw_pages) and pdf_text.can_compare_layout(len(raw_pages))
    recognised = {}
    pages = raw_pages
    if candidates or compare:
        try:
            # TemporaryDirectory creates an owner-only directory and removes it
            # on exit, including when OCR or the contained runner fails.
            with tempfile.TemporaryDirectory(prefix="cortex-ui-pdf-") as folder:
                path = Path(folder) / "upload.pdf"
                path.write_bytes(contents)
                recognised = _recognise_pages(str(path), raw_pages, candidates[:MAX_OCR_PAGES])
                if compare and any(text and number not in recognised
                                   for number, text in enumerate(raw_pages, 1)):
                    try:
                        layout, _ = pdf_text.compare_layout(str(path), raw_pages)
                    except Exception:
                        layout = None
                    if layout is not None:
                        pages = layout
        except OSError:
            pass  # A scratch failure still leaves the original text layer.

    pages = [_narration_text(recognised.get(number, text),
                             from_pypdf=pages is raw_pages and number not in recognised)
             for number, text in enumerate(pages, 1)]
    if not any(pages):
        detail = _NO_TEXT
        if skipped:
            detail += " Páginas não lidas pelo OCR: " + ", ".join(map(str, skipped)) + "."
        raise PdfReaderError(detail)
    if sum(map(len, pages)) > MAX_TEXT_CHARS:
        raise PdfReaderError(_TOO_MUCH_TEXT)
    return {"pages": pages, "ocr_pages": list(recognised), "ocr_skipped_pages": skipped,
            "ocr_notice": _OCR_NOTICE if recognised else ""}
