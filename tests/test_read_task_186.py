"""Staged document reads with synthetic text layers and a stubbed engine."""
import logging
import re
from unittest.mock import Mock

import pytest
from pypdf import PdfReader

from src.core.prompt_safety import OPEN, CLOSE, guard_line, own_words
from src.tools.local_reader import LocalFileReader, quiet_pdf_repairs
from src.ui import pdf_reader
from tests.test_dispatch_parity import _build_real_orch
from tests.test_pdf_layout_read import _pdf


TEXT = "Plants use sunlight, water and carbon dioxide to make sugar and oxygen."
WORKSHEET = TEXT + "\n\n1. What powers photosynthesis?\n2. What gas is taken in?\n3. What gas is released?"
OPENED = {
    "en": "Cortex opened the source and read the text above. Use it to respond to the user query below.",
    "pt": "O Cortex abriu a fonte e leu o texto acima. Use esse texto para responder ao pedido do usuário abaixo.",
}


@pytest.fixture
def read(tmp_path, monkeypatch):
    home = tmp_path.resolve()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("CORTEX_OCR", "0")
    monkeypatch.setenv("CORTEX_PDF_POPPLER", "0")
    folder = home / "Desktop" / "college" / "24-11"
    folder.mkdir(parents=True)
    path = folder / "questions1.pdf"
    _pdf(path, WORKSHEET)
    orch = _build_real_orch(home)
    orch.background = False
    orch.reader = LocalFileReader(str(home / "vault"))
    orch._synthesise = Mock(return_value=("An answer", "LOCAL_RAG"))
    bare_chat = Mock(side_effect=AssertionError("Unexpected model call"))
    monkeypatch.setattr("src.core.staging_mixin.ollama.chat", bare_chat)
    yield orch, path, bare_chat
    for engine in (orch.engine_analytical, orch.engine_creative):
        engine.chat.assert_not_called()
        engine.chat_with_tools.assert_not_called()
        engine.chat_stream.assert_not_called()


def _break_xref(path, *, invalid_header=False):
    pdf = path.read_bytes()
    xref = pdf.index(b"\nxref\n")
    header, *entries = pdf[xref:].splitlines(keepends=True)[1:]
    assert header == b"xref\n" and entries[0] == b"0 6\n"
    offset = pdf.index(b"stream\n") if invalid_header else 0
    entries[6] = f"{offset:010d} 00000 n \n".encode()
    path.write_bytes(pdf[:xref] + b"\n" + header + b"".join(entries))


def _confirm(orch, path, lang, request, stored_question=None):
    reply, mode = orch._process_core(request)
    assert mode == "AGENT_AWAITING_CONFIRMATION"
    expected = (
        f"May I open and read '{path.name}'?\nIt is in {path.parent}. Read-only — "
        "nothing is changed.\nReply 'yes' to read or 'no' to cancel."
        if lang == "en" else
        f"Posso abrir e ler '{path.name}'?\nEstá em {path.parent}. Só leitura — "
        "nada é alterado.\nResponda 'sim' para ler ou 'não' para cancelar."
    )
    assert reply == expected
    assert orch._pending_action["args"]["question"] == (stored_question or request)
    orch._synthesise.assert_not_called()
    return orch._process_core("yes" if lang == "en" else "sim")


def _assert_prompt(orch, lang, expected):
    orch._synthesise.assert_called_once()
    _, prompt, actual_lang, mode = orch._synthesise.call_args.args
    assert (actual_lang, mode) == (lang, "LOCAL_RAG")
    assert prompt.startswith(guard_line(lang))
    assert f"{OPEN}\n" in prompt and TEXT in prompt
    assert f"{CLOSE}\n\n{OPENED[lang]}\nUSER QUERY: " in prompt
    assert own_words(prompt) == expected


@pytest.mark.parametrize("lang, template, expected, broken", [
    ("en", "open, read and answer the questions of the pdf in this location {folder}",
     "answer the questions", False),
    ("pt", "abre, lê e responde as questões do pdf nessa pasta {folder}",
     "responde as questões", False),
    ("en", "answer the questions of the pdf in this location {folder}",
     "answer the questions", False),
    ("en", "open and read {file} and answer the questions",
     "answer the questions", False),
    ("en", "answer the questions in {file}",
     "answer the questions", False),
    ("en", "open, read and answer the questions of the pdf in this location {folder}",
     "answer the questions", True),
    ("en", "answer the questions of the pdf at {folder}",
     "answer the questions", False),
    ("pt", "abrir e ler o pdf nessa pasta {folder} e resumir a fotossíntese",
     "resumir a fotossíntese", False),
    ("en", "read {file}", "Summarise the key points of this document.", False),
    ("en", "read {file}?", "Summarise the key points of this document.", False),
])
def test_approved_read_sends_the_content_task(read, lang, template, expected, broken,
                                              caplog, capsys):
    orch, path, bare_chat = read
    if broken:
        _break_xref(path)
    request = template.format(folder=path.parent, file=path)
    stored = template.format(folder=path.parent.name, file=path.name)
    assert _confirm(orch, path, lang, request, stored)[1] == "LOCAL_RAG"
    _assert_prompt(orch, lang, expected)
    assert not any(record.name.startswith("pypdf.") for record in caplog.records)
    assert capsys.readouterr().err == ""
    bare_chat.assert_not_called()


def test_direct_read_preserves_a_plain_content_question(read):
    orch, path, bare_chat = read
    question = "o que esse pdf diz sobre fotossíntese?"
    assert _confirm(orch, path, "pt", f"{path} {question}",
                    f"{path.name} {question}")[1] == "LOCAL_RAG"
    _assert_prompt(orch, "pt", question)
    bare_chat.assert_not_called()


@pytest.mark.parametrize("direct", [False, True])
def test_multiple_files_send_the_same_content_task(read, direct):
    orch, path, bare_chat = read
    extra = path.with_name("text1.pdf")
    _pdf(extra, "This is additional text about plants.")
    request = (f"Read {path} && {extra} and answer the questions" if direct else
               f"Read the PDF and answer the questions in this folder {path.parent}")
    preview, mode = orch._process_core(request)
    assert mode == "AGENT_AWAITING_CONFIRMATION"
    assert preview == (
        f"May I open and read these 2 files: {path.name} and {extra.name}?\n"
        f"They are in {path.parent}. Read-only — nothing is changed.\n"
        "Reply 'yes' to read or 'no' to cancel."
    )
    orch._synthesise.assert_not_called()
    assert orch._process_core("yes")[1] == "LOCAL_RAG"
    _assert_prompt(orch, "en", "answer the questions")
    bare_chat.assert_not_called()


@pytest.mark.parametrize("asked, numbers", [
    ("answer the questions", [1, 2]),
    ("answer question 2", [2]),
    ("summarise", []),
])
def test_one_file_exam_uses_existing_per_question_answerer(read, asked, numbers):
    orch, path, bare_chat = read
    _pdf(path, (
        "Questions 1 to 2 are based on Text A.\n"
        "1 What powers photosynthesis?\n(Total for Question 1 = 1 mark)\n"
        f"2 What gas is released?\n(Total for Question 2 = 1 mark)\nText A\n{TEXT}"
    ))
    bare_chat.return_value = {"message": {"content": "Stubbed exam answer"}}
    bare_chat.side_effect = None
    reply, mode = _confirm(orch, path, "en", f"{asked} in {path}", f"{asked} in {path.name}")
    assert mode == "LOCAL_RAG"
    if not numbers:
        _assert_prompt(orch, "en", asked)
    else:
        orch._synthesise.assert_not_called()
    assert bare_chat.call_count == len(numbers)
    for call, number in zip(bare_chat.call_args_list, numbers):
        system, user = call.kwargs["messages"]
        assert "You answer ONE question" in system["content"]
        assert TEXT in user["content"]
        assert user["content"].count(OPEN) == user["content"].count(CLOSE) == 2
        assert re.findall(r"^QUESTION (\d+)", user["content"], flags=re.M) == [str(number)]
        assert user["content"].endswith(f"Answer question {number}.")
        assert f"**{number}.** Stubbed exam answer" in reply


@pytest.mark.parametrize("invalid_header, warning", [
    (False, "Object ID 5,0 ref repaired"),
    (True, "Ignoring wrong pointing object 5 0"),
])
def test_both_pdf_readers_mute_xref_repairs_with_text_preserved(
        read, caplog, capsys, invalid_header, warning):
    orch, path, _ = read
    healthy = path.read_bytes()
    local_text = orch.reader.read_path(str(path))
    ui_text = pdf_reader.extract_pdf_pages(healthy)
    raw_text = PdfReader(str(path)).pages[0].extract_text()
    _break_xref(path, invalid_header=invalid_header)
    logger = logging.getLogger("pypdf._reader")
    handler = logging.StreamHandler()
    logger.addHandler(handler)
    try:
        assert orch.reader.read_path(str(path)) == local_text
        assert pdf_reader.extract_pdf_pages(path.read_bytes()) == ui_text
        assert capsys.readouterr().err == ""
        assert not any(record.name.startswith("pypdf.") for record in caplog.records)
        # A direct read outside Cortex still reports the real repair.
        assert PdfReader(str(path)).pages[0].extract_text() == raw_text
        assert any(message.startswith(warning) for message in caplog.messages)
        assert warning in capsys.readouterr().err
    finally:
        logger.removeHandler(handler)


def test_xref_filter_leaves_other_logging_visible(caplog):
    warning = "Object ID 5,0 ref repaired"
    with quiet_pdf_repairs():
        logging.getLogger("other_library").warning(warning)
        logging.getLogger("pypdf._reader").error(warning)
        logging.getLogger("pypdf._reader").warning("Unrelated library warning")
    assert [(record.name, record.levelname, record.message) for record in caplog.records] == [
        ("other_library", "WARNING", warning),
        ("pypdf._reader", "ERROR", warning),
        ("pypdf._reader", "WARNING", "Unrelated library warning"),
    ]
