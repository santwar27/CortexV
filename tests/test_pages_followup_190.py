"""Task 190: scoped PDF reads, typed copies, and no-read chat receipts."""
from contextvars import copy_context
from unittest.mock import Mock

import pytest
from pypdf import PageObject, PdfReader

from src.core import pdf_info, pdf_text, staging_mixin
from src.core.hallucination import FILE_READ_FALLBACK, file_read_guard
from src.core.prompt_safety import CLOSE, MAX_DOC_CHARS, OPEN, document_prompt, own_words
from src.tools.local_reader import LocalFileReader
from src.tools import ocr
from tests.test_dispatch_parity import _build_real_orch
from tests.test_exam_text_layer import _pdf
from tests.test_file_capability_guard import rig, mac_rig  # noqa: F401
from tests.test_pdf_split import fake, setup  # noqa: F401
from tests.test_stream_promise_176 import stub_stream


PAGES = [
    f"SYNTHETIC_PAGE_{number:02d}: The harbour worksheet describes landmark {number}."
    for number in range(1, 12)
]


@pytest.fixture
def worksheet(tmp_path, monkeypatch):
    home = tmp_path.resolve()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("CORTEX_OCR", "0")
    monkeypatch.setenv("CORTEX_DOC_RETRIEVAL", "0")
    path = home / "worksheet.pdf"
    _pdf(path, *PAGES)
    orch = _build_real_orch(home)
    orch.background = False
    orch.set_turn_origin("ui", "worksheet")
    orch.reader = LocalFileReader(str(home))
    orch.engine_analytical.chat.return_value = "Stub summary."
    orch.engine_analytical.history = []
    orch.engine_analytical.text_only_system_prompt = {"role": "system", "content": "Test system"}
    orch.engine_analytical._fit_payload.side_effect = lambda messages, **_: messages
    monkeypatch.setattr(staging_mixin.ollama, "chat", Mock(return_value={"message": {"content": "Stub summary."}}))
    monkeypatch.setattr(orch, "_needs_realtime", Mock(return_value=False))
    return orch, path


def _approved(orch, path):
    assert orch.process(f"open {path} and summarise it")[1] == "AGENT_AWAITING_CONFIRMATION"
    assert orch.process("yes")[1] == "LOCAL_RAG"
    orch.engine_analytical.chat.reset_mock()


def _assert_selected(call, numbers):
    messages = call.kwargs["messages"]
    assert [message["role"] for message in messages] == ["system", "user"]
    prompt = "\n".join(message["content"] for message in messages)
    assert all((page in prompt) == (index in numbers) for index, page in enumerate(PAGES, 1))


@pytest.mark.parametrize("request_text,opening", [
    ("lê as páginas 1 a 4 pra você saber o contexto do texto", "Li as páginas 1–4 de worksheet.pdf."),
    ("ok, just read the pages 1 - 4 so you can know the context from the text",
     "I read pages 1–4 of worksheet.pdf."),
    ("lê esse arquivo, só as páginas 1 a 4", "Li as páginas 1–4 de worksheet.pdf."),
    ("ler só as páginas 1 a 4", "Li as páginas 1–4 de worksheet.pdf."),
])
def test_approved_context_page_read(worksheet, request_text, opening, monkeypatch):
    orch, path = worksheet
    _approved(orch, path)
    original = PageObject.extract_text
    extracted = []

    def extract(page, *args, **kwargs):
        body = original(page, *args, **kwargs)
        extracted.append(body.strip())
        return body

    monkeypatch.setattr(PageObject, "extract_text", extract)
    reply, mode = orch.process(request_text)
    assert mode == "LOCAL_RAG" and reply == opening + "\n\nStub summary."
    assert orch._pending_action is None
    assert extracted == PAGES[:4]
    model = staging_mixin.ollama.chat
    model.assert_called_once()
    _assert_selected(model.call_args, range(1, 5))
    question = own_words(model.call_args.kwargs["messages"][-1]["content"])
    assert "duas a quatro frases" in question or "two to four sentences" in question


SOURCE_ONE = "The lantern first shone in 1894 by the harbour."
SOURCE_TWO = "The gallery has forty steps above the old quay."


@pytest.mark.parametrize("first,request_tail", [
    (3, "e responda as questões"), (3, "e responda"),
    (3, ", leia as questões e responda"), (1, "e responda as questões"),
])
def test_selected_questions_use_their_own_source_texts(worksheet, monkeypatch, first, request_tail):
    orch, path = worksheet
    _pdf(path, f"Text 1\n{SOURCE_ONE}", f"Text 2\n{SOURCE_TWO}",
         "Section 1 - Text 1\n1. When did the lantern first shine?",
         "Section 2 - Text 2\n2. How many steps lead to the gallery?",
         "3. What is the purpose of the leaflet?")
    _approved(orch, path)
    read = Mock(wraps=orch.reader.read_path)
    monkeypatch.setattr(orch.reader, "read_path", read)
    reply, mode = orch.process(f"leia as páginas {first} a 4 {request_tail}")
    assert mode == "LOCAL_RAG"
    assert read.call_args_list[0].kwargs == {"answer_questions": True, "page_ranges": [(first, 4)]}
    if first == 3:
        assert [call.kwargs for call in read.call_args_list[1:]] == [{"answer_questions": True}]
        assert reply.startswith("Li as páginas 3–4 (as questões) de worksheet.pdf.")
        assert "restante do arquivo para ler os textos 1 e 2" in reply
    else:
        assert read.call_count == 1
        assert reply.startswith("Li as páginas 1–4 de worksheet.pdf.")
    calls = staging_mixin.ollama.chat.call_args_list
    assert len(calls) == 2
    for number, call in enumerate(calls, 1):
        prompt = call.kwargs["messages"][-1]["content"]
        assert f"QUESTION {number} " in prompt and f"**{number}.** Stub summary." in reply
        assert (SOURCE_ONE in prompt) == (number == 1)
        assert (SOURCE_TWO in prompt) == (number == 2)
        assert "What is the purpose of the leaflet?" not in prompt
    assert "**3.**" not in reply


@pytest.mark.parametrize("first,number", [(3, 1), (4, 4)])
def test_selected_question_can_need_text_missing_from_a_partial_selection(worksheet, first, number):
    orch, path = worksheet
    _pdf(path, f"Text 1\n{SOURCE_ONE}", "Teacher notes go here for the readers.",
         f"Text 2\n{SOURCE_TWO}\nSection 1 - Text 2\n"
         "1. Compare Text 1 with Text 2.\n2. How many steps lead to the gallery?\n"
         "3. What is the gallery's purpose?",
         "4. Using Text 1, quote the year the lantern first shone.",
         "5. What is the purpose of the teacher notes?")
    _approved(orch, path)
    reply, mode = orch.process(f"read page {first} and answer the questions", language="en")
    assert mode == "LOCAL_RAG" and f"I read page {first} (the questions)" in reply
    assert "the rest of the file for the source text 1." in reply
    calls = staging_mixin.ollama.chat.call_args_list
    assert len(calls) == (3 if first == 3 else 1)
    prompt = calls[0].kwargs["messages"][-1]["content"]
    assert f"QUESTION {number} " in prompt and SOURCE_ONE in prompt
    assert (SOURCE_TWO in prompt) == (first == 3)
    assert "**5.**" not in reply


def test_selected_questions_without_headings_keep_the_honest_reply(worksheet):
    orch, path = worksheet
    _pdf(path, SOURCE_ONE, SOURCE_TWO, "1. When did the lantern first shine?",
         "2. How many steps lead to the gallery?")
    _approved(orch, path)
    reply, mode = orch.process("leia as páginas 3 a 4 e responda as questões")
    assert mode == "LOCAL_RAG" and reply.startswith("Li as páginas 3–4 de worksheet.pdf.")
    assert "Não encontrei títulos para os textos." in reply
    assert reply.count("Não encontrei um trecho de referência") == 2
    staging_mixin.ollama.chat.assert_not_called()


def test_question_pages_can_be_past_the_whole_file_read_limit(worksheet):
    orch, path = worksheet
    _pdf(path, f"Text 1\n{SOURCE_ONE}", *([""] * 19),
         "1. Using Text 1, when did the lantern first shine?")
    _approved(orch, path)
    reply, mode = orch.process("read page 21 and answer the questions", language="en")
    assert mode == "LOCAL_RAG" and "**1.** Stub summary." in reply
    assert "limit before the end of the file" in reply
    model = staging_mixin.ollama.chat
    model.assert_called_once()
    assert SOURCE_ONE in model.call_args.kwargs["messages"][-1]["content"]


@pytest.mark.parametrize("pages,calls", [(3, 3), (6, 5)])
def test_context_summary_uses_ordered_windows_up_to_the_call_limit(worksheet, pages, calls):
    orch, path = worksheet
    paragraphs = [f"SUMMARY_PAGE_{i}\n" + "Harbour landmarks and local history.\n" * 160
                  for i in range(1, pages + 1)]
    _pdf(path, "Outside before selection.", *paragraphs, "Outside after selection.")
    _approved(orch, path)
    body = orch.reader.read_path(str(path), page_ranges=[(2, pages + 1)],
                                 summary_limit=pages * MAX_DOC_CHARS)
    assert (pages - 1) * MAX_DOC_CHARS < len(body) <= pages * MAX_DOC_CHARS
    summaries = [f"Summary part {i}." for i in range(1, calls + 1)]
    model = staging_mixin.ollama.chat
    model.side_effect = [{"message": {"content": summary}} for summary in summaries]
    frames = list(orch.process_stream(f"read pages 2 to {pages + 1} for context"))
    reply = "".join(part for part, *_ in frames)
    assert frames[-1][1:3] == (True, "LOCAL_RAG")
    assert model.call_count == calls
    for index, call in enumerate(model.call_args_list):
        prompt = call.kwargs["messages"][-1]["content"]
        window = body[index * MAX_DOC_CHARS:(index + 1) * MAX_DOC_CHARS]
        assert f"{OPEN}\n{window}\n{CLOSE}" in prompt
        assert "Outside before selection" not in prompt and "Outside after selection" not in prompt
    assert "\n\n".join(summaries) in reply
    assert reply.startswith("I read part of the selection" if pages > calls else "I read pages 2–4")
    assert ("up to the model call limit" in reply) == (pages > calls)
    assert orch.engine_analytical.history[-1]["content"] == reply


def test_real_question_about_long_selection_still_uses_passage_retrieval(worksheet, monkeypatch):
    orch, path = worksheet
    _pdf(path, "Teacher notes", "Harbour landmarks and local history.\n" * 200,
         SOURCE_TWO, "Reading outside the selection.")
    _approved(orch, path)
    retrieve = Mock(return_value=(SOURCE_TWO, "retrieved"))
    monkeypatch.setattr("src.core.doc_retrieval.select_relevant", retrieve)
    reply, mode = orch.process("read pages 2 to 3 and tell me how many steps lead to the gallery")
    assert mode == "LOCAL_RAG" and reply.startswith("I read pages 2–3")
    retrieve.assert_called_once()
    body, question = retrieve.call_args.args
    assert len(body) > MAX_DOC_CHARS and SOURCE_TWO in body and "Teacher notes" not in body
    assert question == "tell me how many steps lead to the gallery"
    assert retrieve.call_args.kwargs == {"budget": MAX_DOC_CHARS}
    staging_mixin.ollama.chat.assert_called_once()


def test_stream_prefix_precedes_summary_and_next_range_uses_same_pdf(worksheet):
    orch, path = worksheet
    _approved(orch, path)
    frames = list(orch.process_stream("now read page 3"))
    assert frames[0] == ("I read page 3 of worksheet.pdf.\n\n", False, None, "en")
    assert "".join(part for part, *_ in frames) == "I read page 3 of worksheet.pdf.\n\nStub summary."
    assert frames[-1][1:3] == (True, "LOCAL_RAG")
    _assert_selected(staging_mixin.ollama.chat.call_args, [3])
    reply, mode = orch.process("now read pages 5 to 8 for context, and tell me the topic")
    assert mode == "LOCAL_RAG" and reply.startswith("I read pages 5–8 of worksheet.pdf.")
    call = staging_mixin.ollama.chat.call_args
    _assert_selected(call, range(5, 9))
    assert own_words(call.kwargs["messages"][-1]["content"]) == "tell me the topic"


def test_actual_model_payload_excludes_whole_file_history_and_keeps_summary(worksheet, rig):
    orch, path = worksheet
    engine, model, _, _ = rig
    orch.engine_analytical = engine
    assert orch.process(f"open {path} and summarise it")[1] == "AGENT_AWAITING_CONFIRMATION"
    model.return_value = {"message": {"content": PAGES[4]}}
    assert orch.process("yes")[1] == "LOCAL_RAG"
    assert PAGES[4] in engine.history[-2]["content"]
    assert PAGES[4] == engine.history[-1]["content"]
    engine.memory.retrieve_relevant_context.return_value = PAGES[4]
    model.return_value = {"message": {"content": "Stub summary of the first four landmarks."}}
    reply, mode = orch.process("read pages 1 to 4 for context")
    assert mode == "LOCAL_RAG" and reply.startswith("I read pages 1–4 of worksheet.pdf.")
    _assert_selected(model.call_args, range(1, 5))
    assert engine.history[-1] == {"role": "assistant", "content": reply}
    orch.process("Tell me more about that", language="en")
    assert {"role": "assistant", "content": reply} in model.call_args.kwargs["messages"]


def test_unapproved_read_preview_and_approval(worksheet):
    orch, path = worksheet
    orch._remember_seen_path(str(path))
    reply, mode = orch.process("leia as páginas 2 a 4 e diga o assunto")
    assert mode == "AGENT_AWAITING_CONFIRMATION"
    assert "as páginas 2–4" in reply and path.name in reply
    staging_mixin.ollama.chat.assert_not_called()
    reply, mode = orch.process("sim")
    assert mode == "LOCAL_RAG" and reply.startswith("Li as páginas 2–4 de worksheet.pdf.")
    _assert_selected(staging_mixin.ollama.chat.call_args, range(2, 5))


def test_out_of_range_reads_no_pages_even_when_some_are_valid(worksheet, monkeypatch):
    orch, path = worksheet
    _approved(orch, path)
    extract = Mock(side_effect=AssertionError("A page was read"))
    monkeypatch.setattr(PageObject, "extract_text", extract)
    for request_text in ("lê a página 30", "lê as páginas 1 a 30"):
        reply, mode = orch.process(request_text)
        assert mode == "FILE_ERROR" and "11 páginas" in reply and "nada foi lido" in reply
    extract.assert_not_called()
    staging_mixin.ollama.chat.assert_not_called()


@pytest.mark.parametrize("suffix", [".txt", ".md", ".docx"])
def test_non_pdf_offers_whole_file(worksheet, suffix):
    orch, path = worksheet
    other = path.with_suffix(suffix)
    other.touch()
    orch._remember_seen_path(str(other))
    reply, mode = orch.process("read page 3")
    assert mode == "FILE_ERROR" and "Only a PDF" in reply and "whole file" in reply
    staging_mixin.ollama.chat.assert_not_called()


@pytest.mark.parametrize("attachment", [False, True])
def test_no_file_or_attachment_only(worksheet, attachment):
    orch, _ = worksheet
    request_text = "leia as páginas 7 a 13, leia as questões e responda, criando uma cópia somente com essas páginas"
    if attachment:
        request_text = document_prompt("The upload provided text without page positions.", request_text)
    reply, mode = orch.process(request_text)
    assert mode == "FILE_ERROR" and reply.startswith("qual arquivo?")
    assert "só fica o texto naquela mensagem" in reply
    staging_mixin.ollama.chat.assert_not_called()


def test_multiple_candidates_need_one_name(worksheet):
    orch, path = worksheet
    other = path.with_name("handout.pdf")
    _pdf(other, "Another document.")
    orch._remember_seen_path(str(path))
    orch._remember_seen_path(str(other))
    reply, mode = orch.process("lê as páginas 1 a 4")
    assert mode == "FILE_ERROR" and "qual deles?" in reply
    assert path.name in reply and other.name in reply
    reply, mode = orch.process("lê o worksheet só as páginas 1 a 4")
    assert mode == "AGENT_AWAITING_CONFIRMATION" and path.name in reply
    assert orch.process("sim")[1] == "LOCAL_RAG"
    _assert_selected(staging_mixin.ollama.chat.call_args, range(1, 5))


@pytest.mark.parametrize("phrase,typed,lang", [
    ("cria uma cópia desse arquivo só com as páginas 7 a 11", "separa as páginas 7 a 11 de", "pt"),
    ("faz uma cópia desse arquivo só com as páginas 7 a 11", "separa as páginas 7 a 11 de", "pt"),
    ("separa as páginas 7 a 11 desse arquivo", "separa as páginas 7 a 11 de", "pt"),
    ("make a copy of that file with only pages 7 to 11", "extract pages 7 to 11 from", "en"),
    ("extract pages 7 to 11 from that file", "extract pages 7 to 11 from", "en"),
    ("remove as páginas 7 a 11 desse arquivo", "remove as páginas 7 a 11 de", "pt"),
])
def test_deictic_split_reuses_the_preview_and_exact_approval(fake, phrase, typed, lang):
    orch, path = fake.o, fake.path
    orch._remember_seen_path(str(path))
    expected = orch.process(f"{typed} {path}", language=lang)
    args = orch._pending_action["args"]
    orch.process("no" if lang == "en" else "não", language=lang)
    assert orch.process(phrase, language=lang) == expected
    assert orch._pending_action["type"] == "pdf_split"
    assert orch._pending_action["args"] == args
    loose = "yes please" if lang == "en" else "sim por favor"
    assert orch.process(loose, language=lang)[1] == "AWAITING_CONFIRMATION"
    fake.run.assert_not_called()
    fake.publish.assert_not_called()
    orch.process("yes" if lang == "en" else "sim", language=lang)
    fake.publish.assert_called_once()
    expected_pages = args["keep"] if args["mode"] == "extract" else range(1, 7)
    if args["mode"] == "remove":
        expected_pages = [*expected_pages, 12]
    assert fake.widths == [100 + n for n in expected_pages]


def test_deictic_tira_and_voice_origin(fake):
    orch = fake.o
    orch._remember_seen_path(str(fake.path))
    assert orch.process("tira as páginas 7 a 11 desse arquivo")[1] == "PDF_SPLIT_QUESTION"
    assert orch.process("1")[1] == "AGENT_AWAITING_CONFIRMATION"
    assert orch._pending_action["args"]["keep"] == list(range(7, 12))
    orch.process("não")
    orch.set_turn_origin("voice", "conversation")
    reply, mode = orch.process("cria uma cópia desse arquivo só com as páginas 7 a 11")
    assert mode == "PDF_SPLIT_REFUSED" and "digitad" in reply
    assert orch._pending_action is None
    fake.run.assert_not_called()


@pytest.mark.parametrize("request_text", [
    "leia as páginas 7 a 13, leia as questões e responda, criando uma cópia do documento somente com essas páginas",
    # The user's own spelling (25/11): a vocative first, no accents (review of 190).
    "cara, leia as paginas 7 a 13, leia as questões e responda, criando uma copia do documento somente com essas paginas",
])
def test_combined_request_answers_first_and_gives_separate_copy_command(worksheet, monkeypatch, request_text):
    orch, path = worksheet
    _pdf(path, *PAGES[:6], "Text A\nThe lighthouse was painted blue.",
         "Section 1 - Text A\n1. What colour was the lighthouse?", *PAGES[8:], "Page twelve.", "Page thirteen.")
    _approved(orch, path)
    model = Mock(return_value={"message": {"content": "Blue."}})
    monkeypatch.setattr("src.core.staging_mixin.ollama.chat", model)
    reply, mode = orch.process(request_text)
    assert mode == "LOCAL_RAG" and reply.startswith("Li as páginas 7–13 de worksheet.pdf.")
    assert "**1.** Blue." in reply and "separa as páginas 7–13 de worksheet.pdf" in reply
    assert orch._pending_action is None
    model.assert_called_once()
    prompt = model.call_args.kwargs["messages"][-1]["content"]
    assert "painted blue" in prompt and PAGES[5] not in prompt
    # The hinted command, typed as shown, stages the copy of the same file.
    monkeypatch.setattr(pdf_info, "inspect", lambda source, **_: pdf_info.PdfInfo(
        "ok", len(PdfReader(source).pages), False, (), (), 0, ""))
    orch.set_turn_origin("ui", "worksheet")
    preview, mode = orch.process("separa as páginas 7–13 de worksheet.pdf")
    assert mode == "AGENT_AWAITING_CONFIRMATION", preview
    assert orch._pending_action["type"] == "pdf_split"


def test_poppler_extracts_only_the_selected_ranges(worksheet, monkeypatch):
    orch, path = worksheet
    monkeypatch.setenv("CORTEX_PDF_POPPLER", "1")
    words = " ".join(f"landmark{chr(a)}{chr(b)}" for a in range(97, 103) for b in range(97, 108))
    runs = []

    def layout(job, tool, args):
        assert tool == "pdftotext"
        first, last = int(args[args.index("-f") + 1]), int(args[args.index("-l") + 1])
        runs.append((first, last))
        body = "".join(f"{PAGES[n - 1]} {words}\f" for n in range(first, last + 1))
        return pdf_text.pdf_runner.ToolRun("exited", 0, 0, body.encode(), "", [])

    monkeypatch.setattr(pdf_text.pdf_runner, "run_tool", layout)
    content = orch.reader.read_path(str(path), page_ranges=[(7, 8), (11, 11)])
    assert runs == [(7, 8), (11, 11)] and words in content
    assert all((page in content) == (n in (7, 8, 11)) for n, page in enumerate(PAGES, 1))


def test_ocr_reads_selected_noninitial_pages_only(worksheet, monkeypatch):
    orch, path = worksheet
    _pdf(path, *([""] * 11))
    monkeypatch.setenv("CORTEX_OCR", "1")
    recognise = Mock(side_effect=lambda path, pages: {n: PAGES[n - 1] for n in pages})
    monkeypatch.setattr(ocr, "ocr_pdf_pages", recognise)
    monkeypatch.setattr(ocr, "ocr_pdf", Mock(side_effect=AssertionError("Whole document OCR")))
    content = orch.reader.read_path(str(path), page_ranges=[(7, 8)])
    recognise.assert_called_once_with(str(path), [7, 8])
    assert PAGES[6] in content and PAGES[7] in content and PAGES[8] not in content


FALSE_READS = [
    ("en", "I've read pages 1 to 4 of the document to get the context. I'm ready."),
    ("en", "I've read through pages 1 to 6. I'm ready for your questions."),
    ("pt", "Beleza, vou ler as páginas 1 a 4 agora pra sacar todo o contexto… Só um segundo."),
    ("pt", "Li as páginas 1 a 4 do documento."),
    ("en", "I've read your PDF."),
    ("en", "First, a note about context. I'll read it now."),
]


@pytest.mark.parametrize("lang,claim", FALSE_READS)
@pytest.mark.parametrize("stream", [False, True])
def test_false_read_never_reaches_chat_or_stream(worksheet, rig, lang, claim, stream):
    orch, path = worksheet
    engine, model, executor, audit = rig
    orch.engine_analytical = engine
    orch._remember_seen_path(str(path))
    request_text = "Go ahead and read it for context" if lang == "en" else "Dá uma lida no texto pra pegar o contexto"
    if stream:
        state = stub_stream(rig, claim)
        frames = orch.process_stream(request_text, language=lang)
        assert copy_context().run(next, frames)[0] == FILE_READ_FALLBACK[lang]
        assert state["ended"]
        assert copy_context().run(next, frames) == ("", True, "OFFLINE", lang)
        assert copy_context().run(next, frames, None) is None
    else:
        model.return_value = {"message": {"content": claim}}
        assert orch.process(request_text, language=lang) == (FILE_READ_FALLBACK[lang], "OFFLINE")
    executor.assert_not_called()
    events = [call for call in audit.call_args_list if "invented_file_read_blocked" in call.args]
    assert len(events) == 1
    engine.memory.store_interaction.assert_called_once_with(request_text, FILE_READ_FALLBACK[lang])


@pytest.mark.parametrize("with_file,reply", [
    (True, "Quer que eu leia as páginas 1 a 4?"),
    (True, "I can read pages from a PDF. Ask for a range."),
    (True, "I read pages by extracting text from a PDF."),
    (True, 'Um exemplo seria "Li as páginas 1 a 4".'),
    (False, "Vou te explicar o texto 1."),
])
def test_honest_chat_passes_and_no_file_keeps_live_stream(worksheet, rig, with_file, reply):
    orch, path = worksheet
    orch.engine_analytical = rig[0]
    if with_file:
        orch._remember_seen_path(str(path))
    state = stub_stream(rig, reply, size=4)
    stream = orch.process_stream("Dá uma lida no texto pra pegar o contexto", language="pt")
    first = next(stream)[0]
    assert state["ended"] == with_file
    assert first + "".join(frame[0] for frame in stream) == reply
    assert not any("invented_file_read_blocked" in call.args for call in rig[3].call_args_list)


@pytest.mark.parametrize("tool", [None, "find_file", "read_file_at"])
def test_tool_chat_requires_an_actual_read_for_a_read_claim(rig, tool):
    engine, model, execute, audit = rig
    claim = "I've read the requested pages."
    answer = {"message": {"content": claim}}
    if tool:
        model.side_effect = [{"message": {"tool_calls": [{"function": {"name": tool}}]}}, answer]
    else:
        model.return_value = answer
    with file_read_guard(lambda: True):
        reply, used = engine.chat_with_tools("Read that file and tell me about it", [], execute, "en")
    assert used == tool
    assert reply == (claim if tool == "read_file_at" else FILE_READ_FALLBACK["en"])
    events = [call for call in audit.call_args_list if "invented_file_read_blocked" in call.args]
    assert len(events) == (0 if tool == "read_file_at" else 1)


@pytest.mark.parametrize("question,reply", [
    ("o que você achou do texto 1?", "Li o texto 1 e achei a parte do farol bonita."),
    ("what did you think of Text 1?", "I read the text again and the keeper was Agnes."),
])
def test_after_a_read_a_question_without_a_read_request_streams_live(worksheet, rig, question, reply):
    """Review of 190: a read claim is checked only when the user asked for a read.
    After a real read, "Li o texto 1 e achei…" is true, and holding every chat
    turn while the file stays on the table would cost streaming for the rest
    of the conversation."""
    orch, path = worksheet
    orch.engine_analytical = rig[0]
    orch._remember_seen_path(str(path))
    state = stub_stream(rig, reply, size=4)
    stream = orch.process_stream(question, language="pt" if question.startswith("o ") else "en")
    first = next(stream)[0]
    assert not state["ended"]
    assert first + "".join(frame[0] for frame in stream) == reply
    assert not any("invented_file_read_blocked" in call.args for call in rig[3].call_args_list)


def test_read_request_words():
    from src.core.hallucination import read_request
    for text in ("lê as páginas 1 a 4", "dá uma lida no texto", "ok, just read it", "take a look at pages 2-3",
                 "go through the file", "abre o pdf"):
        assert read_request(text), text
    for text in ("o que você achou do texto 1?", "what did you think of Text 1?", "me explica a questão 4"):
        assert not read_request(text), text
