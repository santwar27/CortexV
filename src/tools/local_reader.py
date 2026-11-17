import logging
import os
import re
from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
from itertools import chain, groupby, islice

import docx
from pypdf import PdfReader
from src.core import pdf_text
from src.core.pdf_info import MAX_PAGES_READ
from src.core.pdf_text import DOCUMENT_CHAR_LIMIT, TRUNCATED_NOTICE

# Confirmed single-file question answering reads ahead for late question stems.
# PDF extraction still visits at most the number of pages Poppler can compare.
_QUESTION_DOCUMENT_CHAR_LIMIT = 60_000

# Returned when a PDF carries no text layer at all. Callers match on this
# exact constant rather than re-guessing what "empty" meant.
PDF_NO_TEXT = (
    "[SYSTEM ERROR] This PDF has no text layer and on-device OCR read nothing "
    "in it either — a blank scan, a photo with no legible text, or a page the "
    "recogniser could not make out. Tell the user that; do NOT answer from "
    "guesswork."
)


class PdfPageOutOfRange(ValueError):
    """An invalid page selection, before any text is extracted."""

    def __init__(self, page_count: int):
        super().__init__(page_count)
        self.page_count = page_count


# A page with less text than this is an image with a stray text layer, not a
# page of text. Pearson exam scans carry only their barcode ("*P64979A0112*",
# 13 characters) — non-empty, so the empty-only OCR trigger never fired and
# the model was handed twelve barcodes (s85). Measured on the 40 PDFs on
# The user's Mac: the text ones average 75 to 2,900 characters a page.
_THIN_PAGE_CHARS = 40
# Three mixed pages cost about four seconds at the measured 1.4 s/page.
_MAX_IMAGE_OCR_PAGES = 3

OCR_LABEL_PREFIX = "[SYSTEM NOTICE: This PDF is a scan with no text layer."
_IMAGE_OCR_LABEL = re.compile(
    r"^\[SYSTEM NOTICE: PDF image pages read by OCR: (\d{1,10}(?:, \d{1,10})*)\. "
    r"Check recognition details\."
    r"(?: Image pages skipped at the OCR limit: (\d{1,10}(?:, \d{1,10})*)\.)?\]\n\n"
)
_PAGE_NUMBER = re.compile(r"\b(page|página) \d+(?= (?:of|de) \d+\b)")

# Whitelist for user-supplied filenames. Catches null bytes, slashes,
# backslashes, control chars, and other oddities that os.path normalisation
# wouldn't reject on its own.
_FILENAME_RE = re.compile(r"^[a-zA-Z0-9._-]+$")


log = logging.getLogger(__name__)

_quiet_pdf_repairs = ContextVar("quiet_pdf_repairs", default=False)
_PDF_REPAIR_WARNING = re.compile(
    r"^(?:Ignoring wrong pointing object \d+ \d+ \(offset \d+\)"
    r"|Object ID \d+,\d+ ref repaired|Object \d+ \d+ found)$"
)


def _keep_pdf_log(record: logging.LogRecord) -> bool:
    if not _quiet_pdf_repairs.get() or record.levelno != logging.WARNING:
        return True
    return _PDF_REPAIR_WARNING.fullmatch(record.getMessage()) is None


# pypdf logs these successful xref recoveries from its reader module.
logging.getLogger("pypdf._reader").addFilter(_keep_pdf_log)


@contextmanager
def quiet_pdf_repairs():
    """Mute recovered xref warnings in this read, including lazy page loads."""
    token = _quiet_pdf_repairs.set(True)
    try:
        yield
    finally:
        _quiet_pdf_repairs.reset(token)


def read_by_ocr(text: str) -> bool:
    """Whether the reader labelled this document as an OCR reading."""
    return text.startswith(OCR_LABEL_PREFIX) or bool(_IMAGE_OCR_LABEL.match(text))


def image_ocr_pages(text: str) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Page numbers read by OCR and page numbers skipped at its limit."""
    match = _IMAGE_OCR_LABEL.match(text)
    if match is None:
        return (), ()
    read, skipped = match.groups()
    skipped_pages = tuple(map(int, skipped.split(", "))) if skipped else ()
    return tuple(map(int, read.split(", "))), skipped_pages


def _pdf_line_key(line: str) -> str:
    return _PAGE_NUMBER.sub(r"\1 #", " ".join(line.casefold().split()))


class LocalFileReader:
    """
    Tool to safely read local text and PDF files.
    Implements path traversal protection and memory limits.
    """

    def __init__(self, base_dir: str = "data/documents"):
        self.base_dir = base_dir
        os.makedirs(self.base_dir, exist_ok=True)

    def read_document(self, filename: str) -> str:
        if not filename or not _FILENAME_RE.match(filename):
            return "[SYSTEM ERROR] Invalid filename. Use only letters, digits, dot, underscore, hyphen."

        # Find the real filename in the vault to handle case-insensitive matches
        files_in_vault = os.listdir(self.base_dir)
        actual_filename = next((f for f in files_in_vault if f.lower() == filename.lower()), None)

        if not actual_filename:
            return f"[SYSTEM ERROR] Document '{filename}' not found in the vault."

        # realpath (not abspath) resolves symlinks, so a planted symlink
        # inside the vault that points outside is caught by the prefix check.
        base_real = os.path.realpath(self.base_dir)
        safe_path = os.path.realpath(os.path.join(self.base_dir, actual_filename))
        if not safe_path.startswith(base_real + os.sep) and safe_path != base_real:
            return "[SYSTEM ERROR] Security breach attempt blocked. Path traversal denied."

        if not os.path.exists(safe_path):
            return f"[SYSTEM ERROR] Document '{filename}' not found in the vault."

        return self.read_path(safe_path)

    def read_path(self, path: str, *, answer_questions: bool = False,
                  page_ranges: list[tuple[int, int]] | None = None,
                  summary_limit: int | None = None) -> str:
        """Extract text from a file at an ARBITRARY absolute path, dispatching
        on extension (.txt/.md/.pdf/.docx). Unlike `read_document`, this does
        NOT enforce the vault — the caller is responsible for the path being
        one the user is entitled to read.

        This exists for the screen-context "doc aberto" path (inovação #3):
        the document open in the front app (Preview/TextEdit) lives wherever
        the user saved it, not in the vault, so the vault filename guard that
        protects the LLM `read_document` tool would (correctly) reject it.
        The trust model there is the same as reading the active browser page
        or the selection — it's what's literally in front of the user, read
        once and transiently, never an LLM-chosen filename.

        The confirmed single-file question route can opt into a larger cap.
        PDF selections are one-based and raise PdfPageOutOfRange if invalid.
        A selection summary can read up to its combined model windows."""
        max_chars = (_QUESTION_DOCUMENT_CHAR_LIMIT if answer_questions
                     else DOCUMENT_CHAR_LIMIT)
        try:
            low = path.lower()
            if page_ranges and not low.endswith('.pdf'):
                return "[SYSTEM ERROR] Page selection requires a PDF."
            if low.endswith('.pdf'):
                if page_ranges:
                    return self._read_pdf(path, answer_questions=answer_questions,
                                          page_ranges=page_ranges, summary_limit=summary_limit)
                return self._read_pdf(path, answer_questions=answer_questions)
            # .md is read as plain text (M4-A12): the PROJECT_MAP advertises
            # txt/pdf/docx/md, and the whole knowledge vault is markdown — so
            # the most likely format must not bounce off "unsupported".
            elif low.endswith(('.txt', '.md')):
                return self._read_txt(path, max_chars)
            elif low.endswith('.docx'):
                return self._read_docx(path, max_chars)
            else:
                return "[SYSTEM ERROR] Unsupported file format. Use .txt, .md, .pdf, or .docx."

        except PdfPageOutOfRange:
            raise
        except Exception as e:
            # The exception goes to the log, never into the result: the follow-up is
            # told to repeat a tool error verbatim, and the 8B read it out 6 times in
            # 6 ("O erro foi: EOF marker not found" — s88, Codex lote 8).
            log.warning("reading %r failed: %r", os.path.basename(path), e)
            return ("[SYSTEM ERROR] Failed to parse document: the file may be "
                    "damaged or in a format that can't be read.")

    def read_code(self, path: str) -> str:
        """Plain text with the document cap; callers must check the code gate."""
        try:
            return self._read_txt(path)
        except Exception as e:
            log.warning("reading %r failed: %r", os.path.basename(path), e)
            return ("[SYSTEM ERROR] Failed to parse document: the file may be "
                    "damaged or in a format that can't be read.")

    def _read_docx(self, path: str, max_chars: int = DOCUMENT_CHAR_LIMIT) -> str:
        doc = docx.Document(path)
        content = ""
        for para in doc.paragraphs:
            if para.text.strip():
                content += para.text + "\n"

            if len(content) > max_chars:
                return content[:max_chars] + TRUNCATED_NOTICE
        return content

    def _read_txt(self, path: str, max_chars: int = DOCUMENT_CHAR_LIMIT) -> str:
        with open(path, 'r', encoding='utf-8') as f:
            # Read one char past the cap so a file of exactly max_chars
            # isn't falsely flagged as truncated (M4-A14c).
            content = f.read(max_chars + 1)
            if len(content) > max_chars:
                return content[:max_chars] + TRUNCATED_NOTICE
            return content

    @quiet_pdf_repairs()
    def _read_pdf(self, path: str, *, answer_questions: bool = False,
                  page_ranges: list[tuple[int, int]] | None = None,
                  summary_limit: int | None = None) -> str:
        reader = PdfReader(path)
        max_chars = (_QUESTION_DOCUMENT_CHAR_LIMIT if answer_questions
                     else summary_limit or DOCUMENT_CHAR_LIMIT)
        if page_ranges:
            total = len(reader.pages)
            if any(not 1 <= first <= last <= total for first, last in page_ranges):
                raise PdfPageOutOfRange(total)
            page_count = sum(last - first + 1 for first, last in page_ranges)
            numbers = chain.from_iterable(range(first, last + 1) for first, last in page_ranges)
            if answer_questions:
                numbers = islice(numbers, MAX_PAGES_READ)
            pdf_pages = ((number, reader.pages[number - 1]) for number in numbers)
        else:
            page_count = len(reader.pages) if answer_questions else None
            pages_to_read = reader.pages[:MAX_PAGES_READ] if answer_questions else reader.pages
            pdf_pages = enumerate(pages_to_read, 1)
        content = ""
        raw_content = ""
        raw_pages = []
        read_numbers = []
        pages = thin = 0
        for number, page in pdf_pages:
            read_numbers.append(number)
            text = page.extract_text()
            raw_pages.append(text or "")
            # Preserve OCR's raw sample, including where the old cap stopped it.
            if len(raw_content) <= DOCUMENT_CHAR_LIMIT:
                pages += 1
                if len((text or "").strip()) < _THIN_PAGE_CHARS:
                    thin += 1
                if text:
                    raw_content += text + "\n"
                if len(raw_content) > DOCUMENT_CHAR_LIMIT:
                    raw_content = raw_content[:DOCUMENT_CHAR_LIMIT] + TRUNCATED_NOTICE
            if text and len(content) <= max_chars:
                # Answer dots/margins took a real 15-question paper from 6,590
                # to 30,367 chars: keep its words before applying the same cap.
                content += pdf_text.clean_page(text) + "\n"
                if len(content) > max_chars:
                    content = content[:max_chars] + TRUNCATED_NOTICE
                    # Poppler still compares the full page range: its layout
                    # may fit more pages within the same character cap.
                    if not answer_questions:
                        break
        raw_size = len(raw_content.strip())
        if page_ranges:
            return self._selected_pdf_text(path, reader, read_numbers, page_count, raw_pages,
                                           raw_size, pages, thin, content, max_chars)
        if not raw_size:
            content = self._ocr_fallback(path, page_count=page_count)
        # Mostly near-empty pages: a scan whose only text is a barcode (s85).
        # A CV with a blank second page is half thin, not mostly, and keeps
        # its text layer. OCR wins only when it actually read more.
        else:
            mixed = None
            if thin * 2 > pages:
                recognised = self._ocr_fallback(
                    path, page_count=page_count, min_chars=2 * raw_size)
                if recognised != PDF_NO_TEXT:
                    return recognised
            else:
                mixed = self._mixed_pdf_text(path, reader, read_numbers, raw_pages, max_chars)
            content = mixed if mixed is not None else pdf_text.choose_text(
                path, raw_pages, content, max_chars=max_chars)
        if (page_count is not None and page_count > MAX_PAGES_READ
                and not content.endswith(TRUNCATED_NOTICE)):
            content += TRUNCATED_NOTICE
        return content

    def _selected_pdf_text(self, path, reader, selected, page_count, raw_pages,
                           raw_size, pages, thin, content, max_chars):
        truncated = len(selected) < page_count
        if not raw_size or thin * 2 > pages:
            recognised, limited = self._selected_ocr_text(path, selected)
            if len(recognised) > 2 * raw_size:
                return self._ocr_labelled(recognised, max_chars, truncated=truncated or limited)
        if not raw_size:
            return PDF_NO_TEXT
        mixed = (self._mixed_pdf_text(path, reader, selected, raw_pages, max_chars, selection=True)
                 if thin * 2 <= pages else None)
        content = mixed if mixed is not None else self._selected_layout(
            path, selected, raw_pages, content, max_chars)
        if truncated and not content.endswith(TRUNCATED_NOTICE):
            content += TRUNCATED_NOTICE
        return content

    def _mixed_pdf_text(self, path, reader, numbers, raw_pages, max_chars, *, selection=False):
        """Replace sparse image pages after discounting recurring text-layer lines."""
        if os.getenv("CORTEX_OCR", "1").strip().lower() in ("0", "false", "off"):
            return None

        pages = dict(zip(numbers, raw_pages))
        lines = {number: text.strip().splitlines() for number, text in pages.items()}
        # A line repeated within one page only counts once, including in a range.
        counts = Counter(key for page in lines.values() for key in {_pdf_line_key(line) for line in page})
        repeated = {key for key, count in counts.items() if count >= 2 and count * 2 > len(pages)}
        candidates = {}
        for number, page_lines in lines.items():
            own_lines = [line.strip() for line in page_lines
                         if line.strip() and _pdf_line_key(line) not in repeated]
            body = "\n".join(own_lines)
            if len(body) >= _THIN_PAGE_CHARS:
                continue
            try:
                # Counting pypdf's image entries avoids materializing XObject images.
                if len(reader.pages[number - 1].images):
                    candidates[number] = body
            except Exception:
                continue
        if not candidates:
            return None

        try:
            from src.tools import ocr
            limit = min(_MAX_IMAGE_OCR_PAGES, ocr._MAX_PAGES)
            attempted = list(candidates)[:limit]
            if not attempted or not ocr.available():
                return None
            recognised = ocr.ocr_pdf_pages(path, attempted)
        except Exception:
            return None

        replacements = {}
        for number in attempted:
            body = candidates[number]
            ignored = repeated | {_pdf_line_key(line) for line in body.splitlines()}
            extra = "\n".join(line for line in (recognised.get(number) or "").splitlines()
                              if _pdf_line_key(line) not in ignored).strip()
            if len(extra) > max(_THIN_PAGE_CHARS, 2 * len(body)):
                # Keep the layer's heading first, even when OCR misses it.
                replacements[number] = f"{body}\n{extra}" if body else extra
        if not replacements:
            return None

        content = ""
        for number, raw in zip(numbers, raw_pages):
            page = replacements.get(number, raw)
            if page:
                content += pdf_text.clean_page(page) + "\n"
            if len(content) > max_chars:
                content = content[:max_chars] + TRUNCATED_NOTICE
                break

        # Compare the original layers, then keep OCR on its own pages if
        # Poppler supplies better text on the surrounding pages.
        overrides = {index: replacements[number] for index, number in enumerate(numbers)
                     if number in replacements}
        if selection:
            content = self._selected_layout(path, numbers, raw_pages, content, max_chars,
                                            replacements=overrides)
        else:
            content = pdf_text.choose_text(path, raw_pages, content, max_chars=max_chars,
                                           replacements=overrides)

        read = ", ".join(map(str, replacements))
        notice = f"[SYSTEM NOTICE: PDF image pages read by OCR: {read}. Check recognition details."
        skipped = list(candidates)[len(attempted):]
        if skipped:
            notice += f" Image pages skipped at the OCR limit: {', '.join(map(str, skipped))}."
        return notice + "]\n\n" + content

    @staticmethod
    def _selected_ocr_text(path, selected):
        if os.getenv("CORTEX_OCR", "1").strip().lower() in ("0", "false", "off"):
            return "", False
        try:
            from src.tools import ocr
            numbers = selected[:ocr._MAX_PAGES]
            recognised = ocr.ocr_pdf_pages(path, numbers)
            return "\n".join(recognised.get(number, "") for number in numbers).strip(), len(recognised) < len(selected)
        except Exception:
            return "", False

    @staticmethod
    def _selected_layout(path, selected, raw_pages, content, max_chars, *, replacements=None):
        """Use the usual layout comparison with Poppler bounded to these pages."""
        if not pdf_text.can_compare_layout(len(selected)):
            return content
        chunks = []
        try:
            with pdf_text.pdf_runner.PdfJob() as job:
                staged = str(job.stage([path])[0])
                for _, run in groupby(enumerate(selected), key=lambda item: item[1] - item[0]):
                    numbers = [number for _, number in run]
                    result = pdf_text.pdf_runner.run_tool(job, "pdftotext", [
                        "-layout", "-enc", "UTF-8", "-eol", "unix", "-f", str(numbers[0]),
                        "-l", str(numbers[-1]), staged, "-"])
                    if result.status != "exited" or result.exit_code != 0:
                        return content
                    batch = result.stdout.decode("utf-8").split("\f")
                    if len(batch) != len(numbers) + 1 or batch[-1]:
                        return content
                    chunks.extend(batch[:-1])
            total, lost, glued = pdf_text._counts(raw_pages, chunks)
            if total >= 50 and (lost * 100 >= 5 * total or glued * 100 >= 10 * total):
                return pdf_text._layout_content(chunks, max_chars, replacements=replacements)
        except Exception as error:
            log.warning("PDF page layout comparison failed: %r", error)
        return content

    @staticmethod
    def _ocr_text(path: str, *, page_count: int | None = None) -> str:
        """What Apple's Vision OCR reads in the PDF, or "" (switched off,
        unavailable, or nothing legible)."""
        if os.getenv("CORTEX_OCR", "1").strip().lower() in ("0", "false", "off"):
            return ""
        try:
            from src.tools import ocr
            if page_count is None:
                return ocr.ocr_pdf(path)
            # Same Vision recognition and configured page cap. The page API
            # lets this read apply its larger character cap to the output.
            limit = min(page_count, MAX_PAGES_READ, ocr._MAX_PAGES)
            pages = ocr.ocr_pdf_pages(path, range(1, limit + 1))
            if len(pages) != limit:
                return ""
            recognised = "\n".join(text for text in pages.values() if text).strip()
            if recognised and limit < page_count:
                recognised += TRUNCATED_NOTICE
            return recognised
        except Exception:                    # noqa: BLE001 — fail soft
            return ""

    def _ocr_fallback(self, path: str, *, page_count: int | None = None,
                      min_chars: int = 0) -> str:
        """Try Vision OCR for a missing or mostly thin text layer."""
        if page_count is None:
            recognised = self._ocr_text(path)
            if len(recognised.strip()) <= min_chars:
                return PDF_NO_TEXT
            return self._ocr_labelled(recognised)

        recognised = self._ocr_text(path, page_count=page_count)
        text = recognised.removesuffix(TRUNCATED_NOTICE)
        if len(text.strip()) <= min_chars:
            return PDF_NO_TEXT
        return self._ocr_labelled(text, _QUESTION_DOCUMENT_CHAR_LIMIT,
                                  truncated=text != recognised)

    @staticmethod
    def _ocr_labelled(recognised: str, max_chars: int = DOCUMENT_CHAR_LIMIT, *,
                      truncated: bool = False) -> str:
        """The notice rides along with the text because OCR is a reading, not
        a transcript — the model should hedge on an odd character rather than
        state it as written."""
        if truncated or len(recognised) > max_chars:
            recognised = recognised[:max_chars] + TRUNCATED_NOTICE
        return (
            OCR_LABEL_PREFIX + " The text "
            "below was read by on-device OCR and may contain recognition "
            "errors — quote it with care.]\n\n" + recognised
        )
