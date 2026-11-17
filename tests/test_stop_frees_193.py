"""Stop frees the consumer and preserves receipt order across UI turns."""

import threading
from unittest.mock import Mock

import pytest

from src.core import staging_mixin
from src.core.exam_reader import Exam, Question
from src.core.hallucination import CONFIRMATION_HISTORY_STAND_IN
from src.ui import routes
from tests.test_dispatch_parity import _build_real_orch
from tests.test_ui_routes import _parse_sse, client, ui_app


AUTH = {"X-Cortex-Key": "test-key-xyz"}


@pytest.mark.parametrize("kind", ["action", "preview", "timeout", "queued_stop"])
def test_stop_releases_consumer_and_saves_in_question_order(client, ui_app, tmp_path, monkeypatch, kind):
    orch = _build_real_orch(tmp_path)
    orch.engine_analytical.max_history = 10
    ui_app.state.orchestrator = orch
    monkeypatch.setattr(orch, "_is_pure_chat", lambda *_: False)
    if kind in ("timeout", "queued_stop"):
        monkeypatch.setattr(routes, "_STOP_OUTCOME_WAIT_S", 0.05)
    entered, release, exited = (threading.Event() for _ in range(3))
    registered, next_entered = threading.Event(), threading.Event()
    deliveries, next_context = [], []

    def process(text, *args, conversation_history, **kwargs):
        if text == "First question":
            deliveries.append(orch._turn_delivery())
            if kind == "preview":
                orch._pending_action = {"type": "create_reminder", "args": {}}
                orch._persist_pending_action()
                orch._watch_delivery()
            entered.set()
            assert release.wait(5)
            if kind == "preview":
                return "Confirm this action?", "AGENT_AWAITING_CONFIRMATION"
            return "Action finished.", "AGENT_ACTION_DONE"
        next_context.append((conversation_history, orch._read_pending_raw()))
        next_entered.set()
        return "Second answer.", "OFFLINE"

    monkeypatch.setattr(orch, "process", process)
    process_stream = orch.process_stream

    def stream(text, *args, **kwargs):
        try:
            yield from process_stream(text, *args, **kwargs)
        finally:
            if text == "First question":
                exited.set()

    monkeypatch.setattr(orch, "process_stream", stream)
    response_class = routes.StreamingResponse

    def response(content, **kwargs):
        if deliveries and deliveries[0].cancelled.is_set():
            registered.set()
        return response_class(content, **kwargs)

    monkeypatch.setattr(routes, "StreamingResponse", response)
    cid = client.post("/ui/conversations", headers=AUTH, json={}).json()["id"]
    responses = {}

    def post(text):
        responses[text] = client.post("/ui/chat/stream", headers=AUTH, json={
            "text": text, "language": "en", "conversation_id": cid,
        })

    first = threading.Thread(target=post, args=("First question",))
    second = threading.Thread(target=post, args=("Second question",))
    first.start()
    try:
        assert entered.wait(5)
        delivery, = deliveries
        assert client.get("/ui/chat/active", headers=AUTH).json() == {
            "running": True, "conversation_ids": [cid],
        }
        assert client.post("/ui/chat/cancel", headers=AUTH, json={"id": delivery.id}).json() == {
            "cancelled": True,
        }
        assert client.get("/ui/chat/active", headers=AUTH).json() == {
            "running": False, "conversation_ids": [],
        }
        assert exited.wait(1) and not delivery.finished.is_set()
        second.start()
        assert registered.wait(1) and not next_entered.is_set()
        if kind in ("timeout", "queued_stop"):
            first.join(1)
            assert not first.is_alive() and not delivery.finished.is_set()
        assert client.get("/ui/chat/active", headers=AUTH).json() == {
            "running": True, "conversation_ids": [cid],
        }
        if kind == "queued_stop":
            with routes._active_turns_lock:
                second_id, = (turn_id for turn_id in routes._active_turns if turn_id != delivery.id)
            assert client.post("/ui/chat/cancel", headers=AUTH, json={"id": second_id}).json() == {
                "cancelled": True,
            }
            second.join(1)
            assert not second.is_alive() and not next_entered.is_set() and not delivery.finished.is_set()
    finally:
        release.set()
        first.join(5)
        if second.ident is not None:
            second.join(5)
    assert not first.is_alive() and not second.is_alive()
    turns = client.get(f"/ui/conversations/{cid}", headers=AUTH).json()["turns"]
    first_turn, second_turn = turns
    expected = {
        "action": ("Action finished.", "AGENT_ACTION_DONE"),
        "preview": ("Confirm this action?\n\nThe confirmation was withdrawn.", "AGENT_AWAITING_CONFIRMATION"),
        "timeout": ("— stopped —", "AGENT_ACTION_CANCELLED"),
        "queued_stop": ("— stopped —", "AGENT_ACTION_CANCELLED"),
    }[kind]
    assert [turn["user"] for turn in turns] == ["First question", "Second question"]
    assert first_turn["id"] == delivery.id
    assert (first_turn["reply"], first_turn["status_mode"]) == expected
    expected_history = CONFIRMATION_HISTORY_STAND_IN if kind == "preview" else expected[0]
    assert not delivery.taken.is_set()
    if kind == "queued_stop":
        assert not next_context and second_turn["reply"] == "— stopped —"
    else:
        assert next_context[0][0][-1]["content"] == expected_history
        assert next_context[0][1] is None and second_turn["reply"] == "Second answer."
    assert _parse_sse(responses["First question"].text)[-1] == {"type": "final", "turn": first_turn}
    assert _parse_sse(responses["Second question"].text)[-1] == {"type": "final", "turn": second_turn}


def test_exam_stops_after_second_model_call(tmp_path, monkeypatch):
    orch = _build_real_orch(tmp_path)
    delivery = staging_mixin.Delivery()
    orch.set_turn_delivery(delivery)
    orch._reply_lang = "en"
    exam = Exam([Question(n, f"Question {n}", ["A"]) for n in range(1, 4)], {"A": "Source text"})

    def answer(**kwargs):
        number = chat.call_count
        if number == 2:
            delivery.cancelled.set()
        return {"message": {"content": f"Answer {number}"}}

    chat = Mock(side_effect=answer)
    monkeypatch.setattr(staging_mixin.ollama, "chat", chat)
    reply, mode = orch._answer_exam(exam, ["worksheet.pdf"], "answer the questions", "en", paper="worksheet.pdf")
    assert chat.call_count == 2
    assert mode == "AGENT_ACTION_CANCELLED"
    assert "**1.** Answer 1" in reply and "**2.** Answer 2" in reply
    assert reply.endswith("Stopped before question 3.")
    assert orch._fresh_exam() is None


def test_stop_between_folder_files_skips_the_rest(tmp_path, monkeypatch):
    orch = _build_real_orch(tmp_path)
    delivery = staging_mixin.Delivery()
    orch.set_turn_delivery(delivery)
    paths = [str(tmp_path / name) for name in ("first.txt", "second.txt")]
    monkeypatch.setattr(orch, "_path_was_seen", lambda path: True)
    monkeypatch.setattr("src.tools.file_finder.is_readable_path", lambda path: (True, path))

    def read(path):
        delivery.cancelled.set()
        return "Document text"

    reader = Mock(side_effect=read)
    synthesise = Mock()
    monkeypatch.setattr(orch, "_read_gated_path", reader)
    monkeypatch.setattr(orch, "_synthesise", synthesise)
    assert orch._run_read_files({"paths": paths, "lang": "en"}) == (
        "— stopped —", "AGENT_ACTION_CANCELLED",
    )
    reader.assert_called_once_with(paths[0])
    synthesise.assert_not_called()


def test_stop_between_page_summaries_skips_the_rest(tmp_path, monkeypatch):
    orch = _build_real_orch(tmp_path)
    delivery = staging_mixin.Delivery()
    orch.set_turn_delivery(delivery)
    orch._reply_lang = "en"

    def answer(**kwargs):
        delivery.cancelled.set()
        return {"message": {"content": "First summary"}}

    chat = Mock(side_effect=answer)
    monkeypatch.setattr(staging_mixin.ollama, "chat", chat)
    assert orch._answer_pdf_selection(["First page", "Second page"], "Summarise", "en", "Read.", "") == (
        "— stopped —", "AGENT_ACTION_CANCELLED",
    )
    chat.assert_called_once()
