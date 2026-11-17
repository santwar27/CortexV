"""Unmarked, single-file worksheets through the confirmed read route."""
import re
from unittest.mock import Mock

import pytest
from docx import Document
from pypdf import PdfReader

from src.core import doc_retrieval, pdf_text
from src.core.engine import _est_tokens
from src.core.prompt_safety import CLOSE, MAX_DOC_CHARS, OPEN, own_words
from src.tools.local_reader import LocalFileReader
from src.tools import ocr
from tests.test_dispatch_parity import _build_real_orch
from tests.test_exam_text_layer import _pdf


ARTICLE = "The harbour lantern first shone in 1839. Its first keeper, Mira Holt, served for 22 years."
LEAFLET = "Visit the tower: 116 steps to the gallery. Bring a tikcet, a torhc and a jac ket."
NOTES = ("Teacher notes: allow time to review the lesson plan before class. " * 58).strip()
TRUNCATED = "\n\n[SYSTEM NOTICE: Document truncated due to local memory constraints.]"
LIMIT_NOTE = "The file reader reached its limit before the end of the file."


def _question_page(*lines):
    # Typical dotted answer lines, large in the text layer and cleaned by the reader.
    return "\n".join(line + "\n" + ("." * 100 + "\n") * 12 for line in lines)


@pytest.fixture
def read(tmp_path, monkeypatch):
    home = tmp_path.resolve()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("CORTEX_OCR", "0")
    monkeypatch.setenv("CORTEX_DOC_RETRIEVAL", "1")
    monkeypatch.setattr(doc_retrieval, "_cache", {})
    monkeypatch.setattr(doc_retrieval, "_default_embed", Mock(
        side_effect=lambda _: pytest.fail("Unexpected embedding call")))
    path = home / "worksheet.pdf"
    orch = _build_real_orch(home)
    orch.background = False
    orch.reader = LocalFileReader(str(home))
    orch.engine_analytical.chat.return_value = "Single answer"
    exam_chat = Mock(return_value={"message": {"content": "Stub answer"}})
    monkeypatch.setattr("src.core.staging_mixin.ollama.chat", exam_chat)
    return orch, path, exam_chat


@pytest.fixture
def long_worksheet(read):
    orch, path, _ = read
    _pdf(path, NOTES, NOTES, f"Text 1\nThe Harbour Lantern\n{ARTICLE}",
         f"Text 2\nVisitor leaflet\n{LEAFLET}\n1. Follow the blue signs from the quay.",
         "Section 1 - Text 1\n" + _question_page(
             "1. When did the lantern first shine?", "2) Who was the first keeper?",
             "3 How long did the keeper serve?"),
         _question_page("4. Where was the lantern?", "5. What is the purpose of the article?",
                        "6. Using Text 2, quote the misspelling of 'ticket'."),
         "Section 2 - Text 2\n" + _question_page(
             "7. How many steps lead to the gallery?", "8. What should visitors bring?"),
         _question_page("9. Find three spelling errors.", "10. Who is the leaflet for?"),
         "Section 3 - Both texts\n" + _question_page(
             "11. How do the purposes differ?", "12. Compare the intended audiences."),
         "Section 4 - Writing\n" + _question_page("13. Write an email inviting a friend for lunch."),
         _question_page("14. Write an article about a hobby."))
    pages = PdfReader(path).pages
    assert len(pages) == 11 and sum(len(page.extract_text()) for page in pages) > 20_000
    content = orch.reader.read_path(str(path))
    assert len(content) > MAX_DOC_CHARS and "14. Write an article" in content
    return path


def _approve(orch, path, template="open {path} read and answer the questions", yes="yes"):
    preview, mode = orch._process_core(template.format(path=path))
    assert mode == "AGENT_AWAITING_CONFIRMATION" and path.name in preview
    reply, mode = orch._process_core(yes)
    assert mode == "LOCAL_RAG"
    return reply


def _question_prompt(call, number):
    system, user = (item["content"] for item in call.kwargs["messages"])
    assert f"\nQUESTION {number} " in user
    assert user.endswith(f"Answer question {number}.")
    assert sum(map(_est_tokens, (system, user))) + 512 < 8192
    fences = re.findall(rf"{re.escape(OPEN)}\n(.*?)\n{re.escape(CLOSE)}", user, re.S)
    assert len(fences) == 2
    assert len(fences[0]) + len(fences[1]) <= 9000
    return fences


@pytest.fixture
def dense_worksheet(read, monkeypatch):
    _, path, _ = read
    monkeypatch.setenv("CORTEX_DOC_RETRIEVAL", "0")
    passage = "\n".join(["The gallery looks out across the harbour at low tide."] * 64)
    _pdf(path, f"Text 1\n{ARTICLE}\n{passage}", *([passage] * 4),
         f"Text 2\n{LEAFLET}",
         "Section 1 - Text 1\n" + _question_page(
             "1. When did the lantern first shine?", "2. Who was the first keeper?"),
         _question_page("3. How long did the keeper serve?"),
         _question_page("4. What can you see from the gallery?"),
         _question_page("5. What is the purpose of the article?"),
         "Section 2 - Text 2\n" + _question_page(
             "6. How many steps lead to the gallery?", "7. What should visitors bring?"),
         _question_page("8. Find three spelling errors."),
         _question_page("9. Who is the leaflet for?"),
         "Section 3 - Both texts\n" + _question_page(
             "10. How do the purposes differ?", "11. Compare the intended audiences."),
         _question_page("12. What do both texts mention?"))
    pages = PdfReader(path).pages
    clean = "".join(pdf_text.clean_page(page.extract_text()) + "\n" for page in pages)
    assert len(pages) == 15 and clean.index("Text 2\n") > 15_000
    return path, clean


@pytest.mark.parametrize("reader", ["pypdf", "poppler", "ocr", "thin-ocr"])
def test_questions_after_the_default_read_cap(read, dense_worksheet, monkeypatch, reader):
    orch, _, exam_chat = read
    path, _ = dense_worksheet
    raw_pages = [page.extract_text() for page in PdfReader(path).pages]
    if reader == "poppler":
        monkeypatch.setenv("CORTEX_PDF_POPPLER", "1")
        comparison = Mock(return_value=(raw_pages, {"reader": "poppler"}))
        monkeypatch.setattr(pdf_text, "compare_layout", comparison)
    elif reader in ("ocr", "thin-ocr"):
        _pdf(path, *(["barcode" if reader == "thin-ocr" else ""] * len(raw_pages)))
        monkeypatch.setenv("CORTEX_OCR", "1")
        monkeypatch.setattr(ocr, "_MAX_PAGES", 20)
        recognised = Mock(return_value=dict(enumerate(raw_pages, 1)))
        monkeypatch.setattr(ocr, "ocr_pdf_pages", recognised)
        monkeypatch.setattr(ocr, "ocr_pdf", Mock(
            side_effect=AssertionError("Unexpected legacy OCR call")))
    reply = _approve(orch, path)
    orch.engine_analytical.chat.assert_not_called()
    assert exam_chat.call_count == 12
    assert LIMIT_NOTE not in reply
    if reader == "poppler":
        comparison.assert_called_once_with(str(path), raw_pages)
    elif reader in ("ocr", "thin-ocr"):
        recognised.assert_called_once_with(str(path), range(1, 16))
        assert "scans read by OCR" in reply
    for number, call in enumerate(exam_chat.call_args_list, 1):
        context, _ = _question_prompt(call, number)
        assert (ARTICLE in context) == (number <= 5 or number >= 10)
        assert (LEAFLET in context) == (number >= 6)
        assert f"**{number}.** Stub answer" in reply


def test_plain_question_reads_only_15000_chars_of_the_same_file(
        read, dense_worksheet, monkeypatch):
    orch, _, exam_chat = read
    path, clean = dense_worksheet
    contents = []
    read_path = orch.reader.read_path

    def record_read(*args, **kwargs):
        content = read_path(*args, **kwargs)
        contents.append(content)
        return content

    monkeypatch.setattr(orch.reader, "read_path", record_read)
    reply = _approve(orch, path, "read {path} and tell me when the lantern first shone")
    exam_chat.assert_not_called()
    orch.engine_analytical.chat.assert_called_once()
    assert contents == [clean[:15_000] + TRUNCATED]
    assert "Single answer" in reply


def test_pdf_page_ceiling_answers_the_questions_read_and_reports_the_limit(read):
    orch, path, exam_chat = read
    _pdf(path, f"Text 1\n{ARTICLE}", "Section 1 - Text 1\n"
         + _question_page("1. When did the lantern first shine?"),
         *([""] * 17), _question_page("2. Who was the first keeper?"),
         _question_page("3. How long did the keeper serve?"))
    reply = _approve(orch, path)
    assert exam_chat.call_count == 2
    for number, call in enumerate(exam_chat.call_args_list, 1):
        assert ARTICLE in _question_prompt(call, number)[0]
        assert f"**{number}.** Stub answer" in reply
    assert LIMIT_NOTE in reply


@pytest.mark.parametrize("suffix", [".txt", ".md", ".docx"])
def test_character_ceiling_answers_the_questions_read_and_reports_the_limit(
        read, monkeypatch, suffix):
    orch, path, exam_chat = read
    path = path.with_suffix(suffix)
    monkeypatch.setenv("CORTEX_DOC_RETRIEVAL", "0")
    paragraphs = [f"Text 1\n{ARTICLE}", "A long passage. " * 1100,
                  "Section 1 - Text 1", "1. When did the lantern first shine?",
                  "Section 2", "Notes for the next section. " * 1700,
                  "2. How long did the keeper serve?"]
    source = "\n".join(paragraphs) + "\n"
    assert source.index("1. When") > 15_000 and source.index("2. How") > 60_000
    if suffix == ".docx":
        doc = Document()
        for para in paragraphs:
            doc.add_paragraph(para)
        doc.save(path)
    else:
        path.write_text(source, encoding="utf-8")
    assert orch.reader.read_path(str(path), answer_questions=True) == source[:60_000] + TRUNCATED
    reply = _approve(orch, path)
    exam_chat.assert_called_once()
    assert ARTICLE in _question_prompt(exam_chat.call_args, 1)[0]
    assert "**1.** Stub answer" in reply and LIMIT_NOTE in reply


def test_extended_pearson_read_uses_the_marked_questions(read, monkeypatch):
    orch, path, exam_chat = read
    monkeypatch.setenv("CORTEX_DOC_RETRIEVAL", "0")
    passage = "\n".join(["The gallery looks out across the harbour at low tide."] * 64)
    _pdf(path, "Questions 1 to 2 are based on Text A.",
         f"Text A\n{ARTICLE}", *([passage] * 17),
         "1 When did the lantern first shine?\n(Total for Question 1 = 1 mark)\n"
         "2 Who was the first keeper?\n(Total for Question 2 = 1 mark)",
         "3 How long did the keeper serve?\n(Total for Question 3 = 1 mark)")
    reply = _approve(orch, path)
    assert "Answering 2 questions" in reply and LIMIT_NOTE in reply
    assert exam_chat.call_count == 2
    for number, call in enumerate(exam_chat.call_args_list, 1):
        assert ARTICLE in _question_prompt(call, number)[0]
        assert f"**{number}.** Stub answer" in reply


@pytest.mark.parametrize("template, yes, header, writing", [
    ("open {path} read and answer the questions", "yes", "each with only its own text (1, 2)",
     "Writing task, not answered."),
    ("abre {path} lê e responde as questões", "sim", "cada uma só com o texto dela (1, 2)",
     "Tarefa de escrita, sem resposta."),
])
def test_long_worksheet_sends_only_the_right_passages(read, long_worksheet, template, yes,
                                                       header, writing):
    orch, _, exam_chat = read
    reply = _approve(orch, long_worksheet, template, yes)
    orch.engine_analytical.chat.assert_not_called()
    assert exam_chat.call_count == 12
    assert header in reply and "searched" not in reply and "busquei" not in reply.lower()
    assert f"**13.** ({writing})" in reply and f"**14.** ({writing})" in reply
    for number, call in enumerate(exam_chat.call_args_list, 1):
        context, stem = _question_prompt(call, number)
        assert (ARTICLE in context) == (number <= 5 or number >= 11)
        assert (LEAFLET in context) == (number >= 6)
        assert "Teacher notes" not in context and "Section " not in context
        assert "Write an" not in stem and "Section " not in stem
        assert all(line.strip() != "…" for line in stem.splitlines())
        if number == 6:
            assert "Using Text 2" in stem
        assert f"**{number}.** Stub answer" in reply


def test_plain_question_uses_the_existing_single_answer(read, long_worksheet, monkeypatch):
    orch, _, exam_chat = read
    monkeypatch.setenv("CORTEX_DOC_RETRIEVAL", "0")
    reply = _approve(orch, long_worksheet, "{path} o que o texto 1 diz sobre o farol?", "sim")
    exam_chat.assert_not_called()
    orch.engine_analytical.chat.assert_called_once()
    prompt = orch.engine_analytical.chat.call_args.args[0]
    assert own_words(prompt) == "o que o texto 1 diz sobre o farol?"
    assert "Single answer" in reply and "Li só a primeira parte" in reply


def test_long_unlabelled_worksheet_searches_using_each_stem(read, monkeypatch):
    orch, path, exam_chat = read
    questions = ["1. Which metal was used for the lamp?", "2. How many spiral stairs are there?"]
    _pdf(path, NOTES, NOTES, NOTES[:2500],
         "The lamp was made of copper metal. The tower has 116 spiral stairs.",
         "Questions\n" + _question_page(*questions))

    def embed(text):
        return [1, 10 * ("metal" in text), 10 * ("stairs" in text)]

    embeddings = Mock(side_effect=embed)
    monkeypatch.setattr(doc_retrieval, "_default_embed", embeddings)
    reply = _approve(orch, path)
    orch.engine_analytical.chat.assert_not_called()
    assert exam_chat.call_count == 2
    assert "I found no source text headings" in reply
    assert reply.count("I searched the source material using this question") == 2
    embedded = [call.args[0] for call in embeddings.call_args_list]
    assert all(stem in embedded for stem in questions) and "answer the questions" not in embedded
    for number, call in enumerate(exam_chat.call_args_list, 1):
        context, stem = _question_prompt(call, number)
        assert stem == questions[number - 1]
        assert "copper metal" in context and "116 spiral stairs" in context
        assert "Questions" not in context and all(q not in context for q in questions)


def test_no_recognisable_stems_starts_at_the_texts(read):
    orch, path, exam_chat = read
    prose_question = "Explain how the harbour lantern is presented."
    _pdf(path, NOTES, NOTES, f"Text A - Article\n{ARTICLE}",
         f"Text B - Leaflet\n{LEAFLET}\nQuestions\n{prose_question}")
    reply = _approve(orch, path)
    exam_chat.assert_not_called()
    orch.engine_analytical.chat.assert_called_once()
    prompt = orch.engine_analytical.chat.call_args.args[0]
    assert f"{OPEN}\nText A - Article" in prompt
    assert ARTICLE in prompt and LEAFLET in prompt and prose_question in prompt
    assert "Teacher notes" not in prompt
    assert "from the first text heading" in reply and "searched" not in reply


def test_long_comparison_keeps_both_sources_when_clipping(read, monkeypatch):
    orch, path, exam_chat = read
    monkeypatch.setenv("CORTEX_DOC_RETRIEVAL", "0")
    _pdf(path, f"Text A\n{ARTICLE}\n" + "The lantern shines over the town. " * 165,
         f"Text B\n{LEAFLET}\n" + "Follow the path towards the quay. " * 165,
         "1. Compare Text A and Text B.")
    reply = _approve(orch, path)
    exam_chat.assert_called_once()
    context, _ = _question_prompt(exam_chat.call_args, 1)
    assert ARTICLE in context and LEAFLET in context
    assert "Where a source needed clipping, I used only its beginning" in reply


def test_independent_composition_without_a_writing_section_is_listed(read):
    orch, path, exam_chat = read
    _pdf(path, f"Text 1\n{ARTICLE}\n1. When did the lantern first shine?\n"
         "2. Write an article about a hobby.\n3. Write a word from the passage.")
    reply = _approve(orch, path)
    assert exam_chat.call_count == 2
    assert ARTICLE in _question_prompt(exam_chat.call_args_list[1], 3)[0]
    assert "**2.** (Writing task, not answered.)" in reply
