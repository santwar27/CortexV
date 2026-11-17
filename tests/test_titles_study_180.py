"""Reminder staging and study intake with a fixed clock and offline fixtures."""
from datetime import datetime
from zoneinfo import ZoneInfo

import pytest

from src.core.dispatch.registry import simulate
from src.core.hallucination import detect_hallucinated_study_action, study_request
from tests.test_file_capability_guard import mac_rig, rig  # noqa: F401
from tests.test_study_intake import turn
from tests.test_taught_facts import orch  # noqa: F401


NOW = datetime(2026, 11, 20, 14, 5, tzinfo=ZoneInfo("Europe/London"))
SAT_09 = "2026-11-21T09:00:00+00:00"
SAT_10 = "2026-11-21T10:00:00+00:00"
HOUR_LATER = "2026-11-20T15:05:00+00:00"
HABIT = "estudo bastante à noite"


@pytest.fixture(autouse=True)
def frozen_clock(monkeypatch):
    for module in ("dispatch.registry", "orchestrator", "staging_mixin"):
        monkeypatch.setattr(f"src.core.{module}.local_now", lambda: NOW)


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("text,title,due_iso", [
    ("remind me later about the laundry", "the laundry", None),
    ("remind me later to call Ana", "call Ana", None),
    ("remind me about later the laundry", "the laundry", None),
    ("remind me to later call Ana", "call Ana", None),
    ("me lembra mais tarde de ligar pra Ana", "ligar pra Ana", None),
    ("me lembra depois de ligar pra Ana", "ligar pra Ana", None),
    ("me lembre depois de ligar pra Ana", "ligar pra Ana", None),
    ("me lembra de mais tarde ligar pra Ana", "ligar pra Ana", None),
    ("me lembra sobre depois a reunião", "a reunião", None),
    ("me lembra mais tarde sobre a reunião", "a reunião", None),
    ("me lembra mais tarde de ligar pra Ana amanhã às 10", "ligar pra Ana", SAT_10),
    ("remind me to call Ana later", "call Ana later", None),
    ("lembra de me avisar sobre a reunião amanhã às 10", "a reunião", SAT_10),
    ("lembra de me avisar de regar as plantas amanhã", "regar as plantas", SAT_09),
    ("lembra de me lembrar de pagar a conta amanhã", "pagar a conta", SAT_09),
    ("lembra de me falar da reunião amanhã às 10", "reunião", SAT_10),
    ("lembra de me dizer do almoço amanhã", "almoço", SAT_09),
    ("lembra de me dizer que o prazo acaba amanhã", "o prazo acaba", SAT_09),
    ("remind me to remind me about the laundry", "the laundry", None),
    ("remind me to tell me to call Ana", "call Ana", None),
    ("remind me to ping me of the appointment", "the appointment", None),
    ("remind me to remind Ana about lunch", "remind Ana about lunch", None),
    ("me lembra de avisar a Ana sobre o almoço", "avisar a Ana sobre o almoço", None),
    ("remind me tomorrow about the laundry", "the laundry", SAT_09),
    ("remind me in an hour about the oven", "the oven", HOUR_LATER),
    ("me lembra de ligar pro Bruno amanhã às 9", "ligar pro Bruno", SAT_09),
])
def test_reminder_stages_clean_title(orch, stream, text, title, due_iso):
    _, mode = turn(orch, text, stream)
    assert mode == "AGENT_AWAITING_CONFIRMATION"
    assert orch._pending_action["type"] == "create_reminder"
    assert orch._pending_action["args"] == {"title": title, "due_iso": due_iso}
    for engine in (orch.engine_analytical, orch.engine_creative):
        engine.chat.assert_not_called()
        engine.chat_stream.assert_not_called()
        engine.chat_with_tools.assert_not_called()
    orch.macos.execute.assert_not_called()


@pytest.mark.parametrize("text", [
    "me lembra depois do almoço de ligar pra Ana",
    "me lembre de depois da reunião ligar pra Ana",
    "me lembra depois de amanhã de ligar pra Ana",
    "me lembra depois de comer de tomar o remédio",
    "me lembra depois de treinar que preciso alongar",
])
def test_qualified_depois_falls_through(orch, text):
    assert simulate(text).mode == "REMINDER"
    assert turn(orch, text, True) == ("Model answer.", "OFFLINE")
    assert orch._pending_action is None


@pytest.mark.parametrize("text", ["lembra daquele dia?", "me lembra da minha avó"])
def test_reminiscence_stays_chat(orch, text):
    assert turn(orch, text, True) == ("Model answer.", "OFFLINE")
    assert orch._pending_action is None


@pytest.mark.parametrize("text", [
    HABIT,
    "estudo muito de manhã, é melhor pra mim",
    *[f"{verb} {habit}" for verb in ("estudo", "etudo") for habit in (
        "bastante", "muito", "pouco", "mais", "menos", "melhor", "pior", "sempre",
        "todo dia", "toda noite", "de noite", "à noite", "de manhã", "à tarde",
        "cedo", "tarde",
    )],
    *[f"study {habit}" for habit in ("hard", "a lot", "every day", "at night", "better")],
])
def test_habits_stay_chat(orch, tmp_study_queue, text):
    orch.study_queue = tmp_study_queue
    route = simulate(text)
    assert route is None or route.mode != "STUDIER_ADD"
    assert not study_request(text)
    assert turn(orch, text, True) == ("Model answer.", "OFFLINE")
    assert tmp_study_queue.list_pending() == []


@pytest.mark.parametrize("text,topic", [
    ("estudo rust", "rust"),
    ("estudo sobre redes neurais", "redes neurais"),
    ("estudo computação quântica hoje à noite", "computação quântica"),
    ("estude rust hoje à noite", "rust"),
    ("estuda sobre a história do tênis pra mim", "a história do tênis"),
    ("study graph theory", "graph theory"),
    ("quero que você estude computação quântica hoje à noite", "computação quântica"),
    ("bota teoria dos grafos nos seus estudos", "teoria dos grafos"),
    ("estuda bastante sobre Rust", "bastante sobre Rust"),
    ("estudo engenharia na faculdade", "engenharia na faculdade"),
    ("study hardware design", "hardware design"),
])
def test_study_commands_keep_topics(orch, tmp_study_queue, text, topic):
    orch.study_queue = tmp_study_queue
    assert study_request(text)
    assert turn(orch, text, True)[1] == "STUDY_QUEUED"
    assert [entry["topic"] for entry in tmp_study_queue.list_pending()] == [topic]


def test_habit_reply_streams_without_the_study_guard(rig):
    engine, model, _, audit = rig
    reply = "Que bom, estudar à noite rende mais."
    first = "Que bom, "
    pulls = []

    def chunks():
        for part in (first, reply[len(first):]):
            pulls.append(part)
            yield {"message": {"content": part}}

    model.return_value = chunks()
    stream = engine.chat_stream(HABIT)
    assert next(stream) == first
    assert pulls == [first]
    assert first + "".join(stream) == reply
    audit.assert_not_called()

    promise = "Vou estudar Rust à noite."
    assert not detect_hallucinated_study_action(promise, HABIT)
    assert detect_hallucinated_study_action(promise, "estude rust hoje à noite")
