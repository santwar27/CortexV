"""Task 176: no-tool scheduling promises never reach a stream consumer."""
import asyncio
import json
from unittest.mock import Mock

import pytest
from starlette.requests import Request

from src import api
from src.api import _sse_serialise
from src.core.hallucination import (
    ACTION_HALLUCINATION_FALLBACK, _scheduling_request, detect_invented_action,
)
from src.core.model_profile import PROFILES
from tests.test_file_capability_guard import rig, mac_rig  # noqa: F401
from tests.test_taught_facts import orch  # noqa: F401


MEASURED = [
    # Task 177 gave "me lembra semana que vem de …" a code route; this
    # phrasing still misses every route, so it keeps reaching plain chat.
    ("não deixa eu esquecer de ligar pro dentista semana que vem",
     "Beleza, vou criar um lembrete para você ligar para o dentista na semana que vem. "
     "Como você não especificou o dia exato, vou marcar para a próxima segunda-feira…", "pt"),
    ("não me deixa esquecer de pagar o aluguel amanhã",
     "Beleza, vou criar um lembrete para você pagar o aluguel amanhã. "
     "Como você não especificou um horário, vou colocar para as 09:00, tá bom? 👊", "pt"),
    ("me avisa daqui a pouco pra tirar o bolo do forno",
     "Beleza, vou te avisar daqui a pouco pra tirar o bolo do forno.", "pt"),
]
ADDITIONAL = [
    (MEASURED[0][0], "Pode deixar, vou colocar na sua agenda.", "pt"),
    (MEASURED[2][0], "Fechou, te aviso amanhã.", "pt"),
    ("don't let me forget to call Ana", "Sure, I'll set a reminder for Monday.", "en"),
    ("let me know at 5 to stretch", "Got it, I'll let you know at 5.", "en"),
    # Task 179: a no-tool capability denial now uses the action fallback.
    (MEASURED[0][0], "Não consigo criar lembretes por aqui sem a ferramenta, mas…", "pt"),
]


def stub_stream(rig, reply, size=3):
    """Expose pulls separately from yields; include a final usage chunk."""
    engine, model, _executor, _audit = rig
    state = {"pulls": 0, "ended": False}
    engine._log_token_usage = Mock()

    def chunks():
        for i in range(0, len(reply), size):
            state["pulls"] += 1
            yield {"message": {"content": reply[i:i + size]}}
        state["ended"] = True
        yield {"done": True, "prompt_eval_count": 13, "eval_count": 21}

    model.return_value = chunks()
    return state


@pytest.mark.parametrize("profile", PROFILES)
@pytest.mark.parametrize("size", [3, 4, 5])
@pytest.mark.parametrize("user_input,reply,language", MEASURED + ADDITIONAL)
def test_caught_stream_has_only_normal_fallback_and_one_audit(
    rig, monkeypatch, profile, size, user_input, reply, language,
):
    monkeypatch.setenv("CORTEX_MODEL_PROFILE", profile)
    engine, model, executor, audit = rig
    state = stub_stream(rig, reply, size)
    # Language deliberately unforced, as in the real dispatch measurements.
    chunks = list(engine.chat_stream(user_input))
    expected = ACTION_HALLUCINATION_FALLBACK[language]
    assert chunks == [expected]
    assert type(chunks[0]) is str
    assert state["ended"]
    model.assert_called_once()
    executor.assert_not_called()
    engine._log_token_usage.assert_called_once()
    assert engine._log_token_usage.call_args.args[1]["eval_count"] == 21
    audit.assert_called_once_with("–", "engine", "invented_action_blocked", payload={
        "original_head": reply[:120], "user_input": user_input[:80], "call": "chat_stream",
    })
    assert engine.history[-1] == {"role": "assistant", "content": expected}
    engine.memory.store_interaction.assert_called_once_with(user_input, expected)


@pytest.mark.parametrize("user_input,opening", [
    ("e aí, beleza?", "Beleza pura…"),
    (MEASURED[0][0], "Para qual dia você quer o lembrete?"),
    (MEASURED[0][0], "Quer que eu crie um lembrete pra segunda?"),
])
def test_honest_text_waits_only_on_scheduling_turns(rig, user_input, opening):
    reply = opening + " Posso explicar melhor se você quiser."
    state = stub_stream(rig, reply)
    stream = rig[0].chat_stream(user_input)
    first = next(stream)
    assert state["ended"] is _scheduling_request(user_input)
    assert reply.startswith(first)
    assert first + "".join(stream) == reply
    rig[3].assert_not_called()


def test_non_scheduling_first_yield_after_exactly_first_stub_chunk(rig):
    state = stub_stream(rig, "Beleza pura… Como vai?", 3)
    stream = rig[0].chat_stream("e aí, beleza?")
    assert next(stream) == "Bel"
    assert state == {"pulls": 1, "ended": False}
    list(stream)


@pytest.mark.parametrize("user_input", [
    "me lembra semana que vem de ligar pro dentista", "me lembre amanhã",
    "pode me lembrar amanhã", "pode me avisar se der erro",
    "lembra-me de ligar", "lembre-me de ligar", "me lembra ligar pra Ana",
    "me lembra do dentista amanhã", "me avisa de sair", "me avise pra sair",
    "me avisa quando acabar", "me avisa se der erro", "avise-me amanhã",
    "não me deixa esquecer de pagar", "não deixa eu esquecer de ligar",
    "um lembrete pra amanhã", "põe na minha agenda", "coloca na agenda",
    "marca na minha agenda", "agenda pra mim", "remind me to call Ana",
    "a reminder for tomorrow", "don't let me forget to call Ana",
    "let me know when it's ready", "let me know at 5", "put it in my calendar",
    "let me know if it fails", "do not let me forget to call Ana",
    "schedule lunch with Ana",
])
def test_wider_guard_gate(user_input):
    assert _scheduling_request(user_input)


@pytest.mark.parametrize("user_input", [
    "você lembra do que eu falei sobre tênis?", "me lembra como se faz bolo?",
    "me lembre de como se faz bolo", "me lembra o que conversamos?",
    "me lembra de quando eu era criança?", "lembra disso?",
    "do you remember my birthday?", "eu odeio café sem açúcar",
    "me lembra como criar um lembrete?", "do you remember my schedule?",
    "você lembra do lembrete que mencionei?",
])
def test_recall_and_plain_chat_stay_outside_gate(user_input):
    assert not _scheduling_request(user_input)
    assert not detect_invented_action("Anotado!", user_input)


def test_recall_clause_does_not_hide_a_separate_alert_request():
    assert _scheduling_request("me lembra como se faz bolo? Me avisa amanhã pra tentar.")


@pytest.mark.parametrize("promise", [
    *[f"Vou {te}{verb} isso pra amanhã." for te in ("", "te ") for verb in (
        "criar", "colocar", "marcar", "agendar", "anotar", "salvar", "adicionar",
        "programar", "deixar")],
    "Vou te avisar amanhã.", "Te aviso amanhã.", "Deixo anotado.", "Deixo marcado.",
    *[f"I'll {verb} it for Monday." for verb in ("set", "create", "add", "schedule", "put")],
    "I'll let you know.", "I'll ping you.", "I'll remind you.",
])
def test_future_promises(promise):
    assert detect_invented_action("Pode deixar, " + promise, MEASURED[0][0])


@pytest.mark.parametrize("reply", [
    "Posso marcar pra você?", "Vou criar um lembrete pra segunda?",
    "Sure, I'll set a reminder for Monday?", "Vou colocar isso aqui?",
    '“Vou criar um lembrete” é um exemplo.',
])
def test_questions_and_quotes_stay_honest(reply):
    assert not detect_invented_action(reply, MEASURED[0][0])


@pytest.mark.parametrize("reply", [
    "Posso explicar. Vou criar um lembrete amanhã.",
    "Beleza, posso explicar. Vou marcar amanhã.",
])
def test_later_promises_count(reply):
    assert detect_invented_action(reply, MEASURED[0][0])


@pytest.mark.parametrize("ending", [".", "!", "?", "\n", ""])
def test_sentence_boundaries_and_eof(rig, ending):
    reply = "Vou criar um lembrete" + ending
    if ending:
        reply += " Depois podemos conversar."
    state = stub_stream(rig, reply)
    chunks = list(rig[0].chat_stream(MEASURED[0][0]))
    if ending == "?":
        assert "".join(chunks) == reply
    else:
        assert chunks == [ACTION_HALLUCINATION_FALLBACK["pt"]]
    assert state["ended"]


@pytest.mark.parametrize("opening", ["Fechou! ", "Fechou!\n", "Beleza,\nPedro,\n"])
def test_171b_opener_is_held_with_its_assertion(rig, opening):
    stub_stream(rig, opening + "Te lembro na segunda. Mais alguma coisa?")
    assert list(rig[0].chat_stream(MEASURED[0][0])) == [ACTION_HALLUCINATION_FALLBACK["pt"]]


def test_executed_tool_bypasses_hold_and_guard(rig):
    user_input, reply, _lang = MEASURED[0]
    state = stub_stream(rig, reply)
    stream = rig[0].chat_stream(user_input, tool_backed=True)
    assert next(stream) == reply[:3]
    assert state["pulls"] == 1
    assert reply[:3] + "".join(stream) == reply
    rig[3].assert_not_called()


# Task 194 gave these shapes a reminder route (code preview, timing question,
# or the model WITH the reminder tool), so they no longer stream plain chat.
# Old → new: plain-chat fallback → tests/test_me_avisa_194.py.
ROUTED_194 = {MEASURED[1][0], MEASURED[2][0], "don't let me forget to call Ana"}
PLAIN_CHAT = [case for case in MEASURED + ADDITIONAL if case[0] not in ROUTED_194]


def test_194_routes_own_the_moved_cases():
    from src.core.dispatch.reminders import NATURAL_REMINDER_TRIGGER_RE
    assert all(NATURAL_REMINDER_TRIGGER_RE.match(text) for text in ROUTED_194)
    assert len(PLAIN_CHAT) == len(MEASURED + ADDITIONAL) - 4


@pytest.mark.parametrize("user_input,reply,language", PLAIN_CHAT)
def test_ask_stream_sse_has_only_one_spoken_fallback(rig, orch, user_input, reply, language):
    orch.engine_analytical = orch.engine_creative = rig[0]
    stub_stream(rig, reply)
    frames = list(_sse_serialise(orch.process_stream(user_input)))
    decoded = [json.loads(frame.removeprefix("data: ")) for frame in frames]
    assert [f for f in decoded if "chunk" in f] == [
        {"chunk": ACTION_HALLUCINATION_FALLBACK[language]},
    ]
    assert all("vou criar" not in frame for frame in frames)
    assert decoded[-1] == {"done": True, "status_mode": "OFFLINE", "language": language}


def test_ask_stream_endpoint_generator(rig, orch, monkeypatch):
    user_input, reply, language = MEASURED[0]
    orch.engine_analytical = orch.engine_creative = rig[0]
    stub_stream(rig, reply)
    monkeypatch.setattr(api, "orchestrator", orch)
    monkeypatch.setattr(api, "StreamingResponse", lambda content, **kw: content)
    monkeypatch.setattr(api, "_daily_history_msgs", lambda *a: [])
    record = Mock()
    monkeypatch.setattr(api, "_record_voice_turn", record)
    request = Request({"type": "http", "method": "POST", "path": "/ask_stream",
                       "headers": [], "client": ("127.0.0.1", 50000), "app": api.app})
    events = asyncio.run(api.process_query_stream.__wrapped__(
        request, api.CortexRequest(user_input=user_input)))
    frames = list(events)
    decoded = [json.loads(frame.removeprefix("data: ")) for frame in frames]
    assert [frame for frame in decoded if "chunk" in frame] == [
        {"chunk": ACTION_HALLUCINATION_FALLBACK[language]},
    ]
    assert all("vou criar" not in frame for frame in frames)
    assert decoded[-1]["done"] is True
    assert decoded[-1]["status_mode"] == "OFFLINE"
    assert record.call_args.args[:3] == (
        user_input, ACTION_HALLUCINATION_FALLBACK[language], "OFFLINE")
