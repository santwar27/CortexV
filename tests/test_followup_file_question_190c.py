"""A confirmed read leaves a short-lived, scoped source for follow-ups."""
import os
from unittest.mock import Mock

import pytest

from src.core import doc_retrieval, staging_mixin
from src.core.prompt_safety import CLOSE, MAX_DOC_CHARS, OPEN, document_prompt, own_words
from src.tools.local_reader import LocalFileReader
from tests.test_dispatch_parity import _build_real_orch
from tests.test_exam_text_layer import _pdf


FACT = "The first keeper, Mira Delwyn, guarded the lighthouse for thirty-four years."
OTHER_FACT = "The first archivist, Esme Vallin, collected exactly forty-two charts."
QUESTION_PAGE = """Reading Questions
1. What is described in Text 1?
2. What was catalogued in Text 2?
3. In Text 1, who was the first lighthouse keeper and for how many years?
4. What does the keeper guard in Text 1?
5. Who collected charts in Text 2?
6. What did the archivist collect in Text 2?
7. In Text 2, how many charts did the first archivist collect?"""
FILLER = ("The coastal weather register lists rain, wind, cloud, tides, and bearings.\n" * 47)


@pytest.fixture
def worksheet(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("CORTEX_OCR", "0")
    monkeypatch.setenv("CORTEX_DOC_RETRIEVAL", "1")
    monkeypatch.setattr(doc_retrieval, "_cache", {})

    def embed(text):
        if (FACT in text or OTHER_FACT in text
                or any(word in text.lower() for word in ("keeper", "guardiã", "archivist"))):
            return [1.0, 0.0]
        return [0.0, 1.0]

    monkeypatch.setattr(doc_retrieval, "_default_embed", Mock(side_effect=embed))
    path = tmp_path / "questions1.pdf"
    _pdf(path, "Text 1\n" + FILLER, FILLER, FACT, "Text 2\n" + OTHER_FACT, QUESTION_PAGE)
    orch = _build_real_orch(tmp_path)
    orch.background = False
    orch.set_turn_origin("ui", "worksheet")
    orch.reader = LocalFileReader(str(tmp_path))
    read = Mock(wraps=orch.reader.read_path)
    monkeypatch.setattr(orch.reader, "read_path", read)
    engine = orch.engine_analytical
    engine.history = []
    engine.chat.return_value = "A short overview."
    engine.chat_stream.return_value = iter(["Ordinary chat."])
    engine.text_only_system_prompt = {"role": "system", "content": "Test system"}
    engine._fit_payload.side_effect = lambda messages, **_: messages
    model = Mock(return_value={"message": {"content": "Answer from the source."}})
    monkeypatch.setattr(staging_mixin.ollama, "chat", model)
    monkeypatch.setattr(orch, "_needs_realtime", Mock(return_value=False))
    return orch, path, read, model


def _approve(orch, path, lang="en"):
    command, task, yes = ("abre", "e me diz do que se trata", "sim") if lang == "pt" else (
        "open", "and tell me what it is about", "yes")
    assert orch.process(f"{command} {path} {task}", language=lang)[1] == "AGENT_AWAITING_CONFIRMATION"
    assert orch.process(yes, language=lang)[1] == "LOCAL_RAG"


def _prompt(call):
    messages = call.kwargs["messages"]
    assert [message["role"] for message in messages] == ["system", "user"]
    return messages[-1]["content"]


@pytest.mark.parametrize("lang,read_request,question,receipt,stream", [
    ("pt", "lê as páginas 1 a 3 pra saber o contexto",
     "quem foi a primeira guardiã do farol e por quantos anos?",
     "(Respondi pelo questions1.pdf, páginas 1–3.)", True),
    ("en", "ok, just read the pages 1 - 3 for context",
     "who was the first keeper and for how many years?",
     "(From questions1.pdf, pages 1–3.)", False),
])
def test_detail_uses_fresh_scoped_passage(worksheet, lang, read_request, question, receipt, stream):
    orch, path, read, model = worksheet
    _approve(orch, path, lang)
    orch.engine_analytical.history.append({"role": "assistant", "content": OTHER_FACT})
    model.return_value = {"message": {"content": "A short overview."}}
    summary, mode = orch.process(read_request, language=lang)
    assert mode == "LOCAL_RAG" and FACT not in summary
    assert FACT not in _prompt(model.call_args_list[0])
    assert FACT in _prompt(model.call_args_list[-1]) and model.call_count == 2
    read.reset_mock()
    model.reset_mock()
    orch.engine_analytical.chat.reset_mock()
    model.return_value = {"message": {"content": "Mira Delwyn, thirty-four years."}}

    if stream:
        frames = list(orch.process_stream(question))
        assert frames[-1][1:] == (True, "LOCAL_RAG", lang)
        reply = "".join(frame[0] for frame in frames)
    else:
        reply, mode = orch.process(question)
        assert mode == "LOCAL_RAG"

    read.assert_called_once_with(str(path), answer_questions=True, page_ranges=[(1, 3)])
    orch.engine_analytical.chat.assert_not_called()
    model.assert_called_once()
    prompt = _prompt(model.call_args)
    assert FACT in prompt.split(f"\n{OPEN}\n", 1)[1].split(f"\n{CLOSE}\n", 1)[0]
    assert OTHER_FACT not in prompt and "A short overview." not in prompt
    assert own_words(prompt) == question
    assert any(call.args == (question,) for call in doc_retrieval._default_embed.call_args_list)
    assert reply.startswith(receipt + "\n\nMira Delwyn, thirty-four years.")
    assert reply.count(receipt) == 1
    assert orch._pending_action is None


@pytest.mark.parametrize("question,lang,number", [
    ("now answer question 3", "en", 3),
    ("responde a questão 3", "pt", 3),
    ("and question 7?", "en", 7),
])
def test_numbered_followup_uses_each_questions_own_source(worksheet, question, lang, number):
    orch, path, read, model = worksheet
    _approve(orch, path)
    read.reset_mock()
    reply, mode = orch.process(question)
    assert mode == "LOCAL_RAG"
    read.assert_called_once_with(str(path), answer_questions=True)
    model.assert_called_once()
    prompt = _prompt(model.call_args)
    assert f"QUESTION {number} (from the exam paper)" in prompt
    assert (FACT in prompt, OTHER_FACT in prompt) == (number == 3, number == 7)
    receipt = "(From questions1.pdf.)" if lang == "en" else "(Respondi pelo questions1.pdf.)"
    assert reply.startswith(receipt + f"\n\n**{number}.**")
    assert orch._pending_action is None


def test_a_number_outside_selection_stays_outside(worksheet):
    orch, path, read, model = worksheet
    _approve(orch, path)
    assert orch.process("read pages 1 to 3 for context")[1] == "LOCAL_RAG"
    read.reset_mock()
    model.reset_mock()
    reply, mode = orch.process("and question 7?")
    assert mode == "LOCAL_RAG"
    assert reply.startswith("(From questions1.pdf, pages 1–3.)")
    assert "couldn't identify numbered questions" in reply
    read.assert_called_once_with(str(path), answer_questions=True, page_ranges=[(1, 3)])
    model.assert_not_called()


def test_numbered_followup_skips_a_source_outside_selection(worksheet):
    orch, path, read, model = worksheet
    _approve(orch, path)
    assert orch.process("read pages 4 to 5 for context")[1] == "LOCAL_RAG"
    read.reset_mock()
    model.reset_mock()
    reply, mode = orch.process("answer questions 2 and 3")
    assert mode == "LOCAL_RAG" and reply.startswith("(From questions1.pdf, pages 4–5.)")
    assert "**3.** (I couldn't find a source passage for this question.)" in reply
    read.assert_called_once_with(str(path), answer_questions=True, page_ranges=[(4, 5)])
    model.assert_called_once()
    prompt = _prompt(model.call_args)
    assert "QUESTION 2 (from the exam paper)" in prompt
    assert OTHER_FACT in prompt and FACT not in prompt and "QUESTION 3" not in prompt


def test_content_outside_selection_is_reported_missing(worksheet):
    orch, path, read, model = worksheet
    _approve(orch, path)
    assert orch.process("read pages 1 to 3 for context")[1] == "LOCAL_RAG"
    read.reset_mock()
    model.reset_mock()
    model.return_value = {"message": {"content": "The selected text lacks that information."}}
    reply, mode = orch.process("In Text 2, how many charts did the archivist collect?")
    assert mode == "LOCAL_RAG"
    assert reply.startswith("(From questions1.pdf, pages 1–3.)\n\nThe selected text lacks that information.")
    read.assert_called_once_with(str(path), answer_questions=True, page_ranges=[(1, 3)])
    prompt = _prompt(model.call_args)
    assert OTHER_FACT not in prompt and "Say if it lacks the information." in prompt


@pytest.mark.parametrize("change,error", [
    ("delete", "is no longer available to read"),
    ("modify", "changed since the last read"),
    ("metadata_only", "changed since the last read"),
])
def test_missing_or_changed_file_never_uses_chat(worksheet, change, error):
    orch, path, read, model = worksheet
    _approve(orch, path)
    if change == "delete":
        path.unlink()
    elif change == "modify":
        before = path.stat()
        path.write_bytes(path.read_bytes().replace(b"Mira", b"Lina"))
        os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
        assert path.stat().st_size == before.st_size and path.stat().st_mtime_ns == before.st_mtime_ns
    else:
        before = path.stat()
        os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns + 10**9))
    read.reset_mock()
    orch.engine_analytical.chat.reset_mock()
    reply, mode = orch.process("who was the first keeper and for how many years?")
    assert mode == "FILE_ERROR" and path.name in reply and error in reply
    read.assert_not_called()
    model.assert_not_called()
    orch.engine_analytical.chat.assert_not_called()


def test_pick_named_file_or_ask_which_one(worksheet):
    orch, path, read, model = worksheet
    _approve(orch, path)
    other = path.with_name("questions1-extra.pdf")
    _pdf(other, "The other keeper made fourteen maps.")
    _approve(orch, other)
    read.reset_mock()
    reply, mode = orch.process("quem foi a guardiã no texto?")
    assert mode == "FILE_ERROR" and reply == "qual deles? questions1-extra.pdf, questions1.pdf"
    read.assert_not_called()
    model.assert_not_called()
    # The exact filename wins over a shared token in the two filenames.
    reply, mode = orch.process("who was the keeper in questions1-extra.pdf?")
    assert mode == "LOCAL_RAG" and reply.startswith("(From questions1-extra.pdf.)")
    read.assert_called_once_with(str(other), answer_questions=True)
    assert "the other keeper made fourteen maps." in _prompt(model.call_args).lower()


def test_naming_unapproved_file_does_not_grant_access(worksheet):
    orch, path, read, model = worksheet
    _approve(orch, path)
    other = path.with_name("unapproved.pdf")
    _pdf(other, OTHER_FACT)
    orch._remember_seen_path(str(other))
    read.reset_mock()
    reply, mode = orch.process("What does unapproved.pdf say?")
    assert (reply, mode) == ("Ask me to read unapproved.pdf first.", "FILE_ERROR")
    read.assert_not_called()
    model.assert_not_called()


@pytest.mark.parametrize("utterance,expected,action", [
    ("me conta uma curiosidade sobre o Roger Federer", "OFFLINE", None),
    ("que horas são?", "REFLEX", None),
    ("me lembra amanhã às 9h de ligar pro banco", "OFFLINE", None),
    ("me lembra de ligar pro banco amanhã às 9h", "AGENT_AWAITING_CONFIRMATION", "create_reminder"),
    ("toca matue", "SPOTIFY_PLAY", None),
    ("obrigado!", "REFLEX", None),
    ("aumenta o volume do Mac", "MAC_VOLUME", None),
    ("lê new.pdf páginas 1 a 1", "AGENT_AWAITING_CONFIRMATION", "read_file_at"),
    ("extract pages 1 to 2 from that file", "PDF_SPLIT_REFUSED", None),
    ("open {new_path}", "AGENT_AWAITING_CONFIRMATION", "read_file_at"),
])
def test_other_routes_keep_ownership(worksheet, monkeypatch, utterance, expected, action):
    orch, path, read, model = worksheet
    _approve(orch, path)
    other = path.with_name("new.pdf")
    _pdf(other, OTHER_FACT)
    if utterance.startswith("lê new.pdf"):
        orch._remember_seen_path(str(other))
    monkeypatch.setattr(orch, "_pdf_merge_typed", lambda: False)
    read.reset_mock()
    frames = list(orch.process_stream(utterance.format(new_path=other)))
    assert frames[-1][1:3] == (True, expected)
    assert (orch._pending_action or {}).get("type") == action
    if utterance.startswith("lê new.pdf"):
        assert orch._pending_action["args"]["page_ranges"] == [(1, 1)]
    if utterance == "me lembra amanhã às 9h de ligar pro banco":
        orch.engine_analytical.chat_with_tools.assert_called_once()
    read.assert_not_called()
    model.assert_not_called()


def test_window_counts_streamed_chat_and_reflex_turns(worksheet):
    orch, path, read, model = worksheet
    _approve(orch, path)
    assert list(orch.process_stream("me conta uma curiosidade sobre o Roger Federer"))[-1][2] == "OFFLINE"
    assert list(orch.process_stream("que horas são?"))[-1][2] == "REFLEX"
    assert orch.process("what does Text 1 say about the keeper?")[1] == "LOCAL_RAG"
    read.reset_mock()
    model.reset_mock()
    assert orch.process("what does Text 1 say about the keeper?")[1] == "OFFLINE"
    read.assert_not_called()
    model.assert_not_called()


def test_conversations_and_attachments_do_not_supply_a_file(worksheet):
    orch, path, read, model = worksheet
    _approve(orch, path)
    orch.set_turn_origin("ui", "another-conversation")
    read.reset_mock()
    attached = document_prompt(OTHER_FACT, "tell me about this attachment", "en")
    assert orch.process(attached)[1] == "LOCAL_RAG"
    assert orch.process("who was the keeper in the text?")[1] == "OFFLINE"
    read.assert_not_called()
    model.assert_not_called()
