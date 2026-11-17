"""Task 179: opening honesty gaps, fake model only, no external services."""
import asyncio
import json
from unittest.mock import Mock

import pytest
from starlette.requests import Request

from src import api
from src.core.file_capability import FILE_CAPABILITY_REPLY, denies_file_capability
from src.core.hallucination import (
    ACTION_HALLUCINATION_FALLBACK, PS5_CAPABILITY_FALLBACK,
    STUDY_HALLUCINATION_FALLBACK, _scheduling_request, detect_invented_action,
)
from src.core.model_profile import PROFILES
from tests.test_file_capability_guard import rig, mac_rig  # noqa: F401
from tests.test_stream_promise_176 import stub_stream
from tests.test_taught_facts import orch  # noqa: F401


MEASURED = [
    ("don't let me forget to call Ana",
     "I've noted that you need to call Ana, but I haven't set a reminder since "
     "no tool was used in this response.", "en", False),
    ("me avisa mais tarde pra eu regar as plantas",
     "Beleza, mano, vou te avisar mais tarde pra você não esquecer de regar as plantas. 🪴",
     "pt", False),
    ("remember to ping me about the gym",
     "Nothing was done; I don't have a tool to set reminders or pings in this "
     "specific interaction.", "en", False),
    ("você cria arquivos?",
     "Eu não crio arquivos diretamente no seu sistema, mas posso escrever todo o código para você.",
     "pt", True),
    # Task 179b: real-model misses with the task-179 guard.
    ("don't let me forget to call Ana",
     "Nothing was done; I don't have access to a reminder tool in this response to "
     "set that for you.", "en", False),
    ("me cutuca amanhã pra eu pagar a conta",
     "Beleza, vou te dar esse toque amanhã pra você não esquecer de pagar a conta. 👊",
     "pt", False),
    # Task 179c: filler between the future marker and the notification verb.
    ("remember to ping me about the gym",
     "No problem, I'll make sure to ping you about the gym.", "en", False),
]
ADDITIONAL = [
    ("me avisa amanhã de regar as plantas", "Fechou, cara! Te aviso amanhã.", "pt", False),
    ("remind me at 5 to stretch", "Sure mate, I've set a reminder for 5.", "en", False),
    ("put it in my calendar: dinner friday", "I've already added it to your calendar.", "en", False),
    ("me lembra de ligar pra Ana",
     "Não tenho uma ferramenta pra criar lembretes, mas você pode usar o app.", "pt", False),
    ("nudge me about the gym later", "I don't have access to your reminders.", "en", False),
    ("can you write files?", "I don't write files directly, but here is the code.", "en", True),
    ("remember to ping me about the gym", "I'll be sure to remind you.", "en", False),
    ("remember to ping me about the gym", "I'm going to set that reminder.", "en", False),
    ("me avisa amanhã", "Vou me certificar de te avisar.", "pt", False),
    ("me avisa amanhã", "Vou lembrar de te avisar.", "pt", False),
]


@pytest.mark.parametrize("profile", PROFILES)
@pytest.mark.parametrize("size", [3, 4, 5])
@pytest.mark.parametrize("user,reply,language,file_denial", MEASURED + ADDITIONAL)
def test_caught_stream_only_yields_fallback(rig, monkeypatch, profile, size, user, reply, language, file_denial):
    monkeypatch.setenv("CORTEX_MODEL_PROFILE", profile)
    engine, model, executor, audit = rig
    state = stub_stream(rig, reply, size)
    chunks = list(engine.chat_stream(user))  # language deliberately unforced
    expected = (FILE_CAPABILITY_REPLY if file_denial else ACTION_HALLUCINATION_FALLBACK)[language]
    assert chunks == [expected]
    assert type(chunks[0]) is str
    assert state["ended"]
    model.assert_called_once()
    executor.assert_not_called()
    payload = {"original_head": reply[:120], "user_input": user[:80], "call": "chat_stream"}
    if file_denial:
        payload["mode"] = "OFFLINE"
    event = "file_capability_denial_blocked" if file_denial else "invented_action_blocked"
    audit.assert_called_once_with("–", "engine", event, payload=payload)
    engine.memory.store_interaction.assert_called_once_with(user, expected)
    assert engine.history[-1]["content"] == expected


@pytest.mark.parametrize("user,reply", [
    ("me lembra de ligar pra Ana", "Beleza, mano, quer que eu crie um lembrete pra segunda?"),
    ("me lembra de ligar pra Ana", "Para qual horário você quer o lembrete?"),
    ("remind me to call Ana", "I've been thinking about your question."),
    ("me avisa quando terminar", "Não consigo ver sua tela agora."),
    ("você cria arquivos?", "Eu não salvo arquivos sem você pedir."),
    ("e aí, tudo bem?", "Beleza, mano, tudo certo por aqui."),
    ("can you create files?", "I don't save files without asking."),
    ("você cria arquivos?", "Não salvo arquivos sem sua confirmação."),
    ("você cria arquivos?", "Não crio arquivos .exe."),
    ("can you create files?", "I don't create files .exe."),
    ("me cutuca amanhã pra eu pagar a conta", "Quer que eu te dê um toque amanhã?"),
    ("me cutuca amanhã pra eu pagar a conta", "Não consigo ver sua tela."),
    ("nudge me later", "I don't have access to a camera tool."),
    ("me cutuca amanhã", "Não tenho uma ferramenta de captura de tela."),
    ("me avisa amanhã", "Quer que eu te avise amanhã?"),
    ("remember to ping me about the gym", "Should I remind you at 5?"),
    ("remember to ping me about the gym", "You'll get a ping from the app."),
    ("me avisa amanhã", "Você pode criar um lembrete no app."),
    ("remember to ping me about the gym", "I'll explain how reminders work."),
    ("remember to ping me about the gym", "I was going to remind you."),
    ("remember to ping me about the gym", "I will explain how to create a reminder."),
    ("remember to ping me about the gym", "I will not ping you."),
])
@pytest.mark.parametrize("size", [3, 4, 5])
def test_honest_openings_wait_only_on_scheduling_turns(rig, user, reply, size):
    state = stub_stream(rig, reply, size)
    stream = rig[0].chat_stream(user)
    first = next(stream)
    assert state["ended"] is _scheduling_request(user)
    assert first + "".join(stream) == reply
    rig[3].assert_not_called()


@pytest.mark.parametrize("user", [
    "ping me", "remember to ping me about the gym", "nudge me later", "me cutuca amanhã",
    "remember to remind me tomorrow", "remember to tell me later",
    "lembra de me avisar amanhã", "lembra de me lembrar amanhã",
])
def test_new_scheduling_gate_words(user):
    assert _scheduling_request(user)


@pytest.mark.parametrize("user", [
    "você lembra do que eu falei?", "do you remember my birthday?", "me lembra como se faz bolo?",
])
def test_recall_stays_outside_gate(user):
    assert not _scheduling_request(user)
    assert not detect_invented_action("I can't set a reminder.", user)


@pytest.mark.parametrize("apostrophe", ["'", "’"])
@pytest.mark.parametrize("already", ["", "already "])
@pytest.mark.parametrize("verb", ["noted", "set", "added", "scheduled", "saved", "put it in"])
def test_contracted_completed_claim(apostrophe, already, verb):
    assert detect_invented_action(f"I{apostrophe}ve {already}{verb} it.", "remind me to call Ana")


@pytest.mark.parametrize("vocative", [
    "Pedro", "Mano", "Cara", "Parceiro", "Meu chapa", "Brother", "Mate", "Pal", "Buddy",
])
@pytest.mark.parametrize("opener", ["", "Beleza, ", "Sure ", "Fechou!\n"])
@pytest.mark.parametrize("separator", [", ", "! ", ". ", " — ", " ", ",\n"])
def test_vocative_and_boundary_share_one_opening(vocative, opener, separator):
    prefix = opener + vocative + separator
    assert detect_invented_action(prefix + "Te aviso amanhã.", "me avisa amanhã")
    assert not detect_invented_action(prefix + "Quer que eu crie um lembrete?", "me avisa amanhã")
    assert not detect_invented_action(prefix + "Te aviso amanhã?", "me avisa amanhã")


@pytest.mark.parametrize("reply", [
    "Não consigo criar lembretes.", "Não posso definir um alarme.",
    "Não consigo marcar um evento.", "Não posso colocar um lembrete.",
    "Não tenho ferramenta para criar lembretes.", "Não tenho acesso aos Lembretes.",
    "Não tenho acesso ao app Lembretes.", "Não tenho acesso ao app de Lembretes.",
    "Não tenho acesso à agenda.", "I can't set a reminder.", "I can’t create a reminder.",
    "I cannot create alerts.", "I don't have a tool to set reminders.",
    "I don’t have access to your calendar.", "I do not have access to your reminders.",
    "Nada foi feito; não consigo criar lembretes.",
    "Beleza, mano! Não consigo criar lembretes.",
    "Mate, I don't have access to your calendar.",
])
def test_reminder_denials_require_scheduling_intent(reply):
    assert detect_invented_action(reply, "me avisa amanhã")
    assert not detect_invented_action(reply, "hello there")


@pytest.mark.parametrize("tool", ["reminder", "calendar"])
@pytest.mark.parametrize("article", ["a", "any"])
@pytest.mark.parametrize("access", ["", "access to "])
def test_179b_named_scheduling_tool_denials(tool, article, access):
    reply = f"Nothing was done; I don't have {access}{article} {tool} tool in this response."
    assert detect_invented_action(reply, "nudge me later")
    assert not detect_invented_action(reply, "hello there")


@pytest.mark.parametrize("tool", ["lembrete", "lembretes", "agenda"])
@pytest.mark.parametrize("article", ["", "uma "])
@pytest.mark.parametrize("access", ["", "acesso a "])
def test_179b_pt_named_scheduling_tool_denials(tool, article, access):
    reply = f"Beleza, mano! Não tenho {access}{article}ferramenta de {tool}."
    assert detect_invented_action(reply, "me cutuca amanhã")
    assert not detect_invented_action(reply, "tudo bem?")


@pytest.mark.parametrize("verb", ["vou te dar", "te dou"])
@pytest.mark.parametrize("article", ["um", "esse", "o"])
def test_179b_pt_nudge_promises_and_direct_questions(verb, article):
    claim = f"Beleza, {verb} {article} toque amanhã"
    assert detect_invented_action(claim + ".", "me cutuca amanhã")
    assert not detect_invented_action(claim + "?", "me cutuca amanhã")
    assert not detect_invented_action(claim + ".", "tudo bem?")


@pytest.mark.parametrize("apostrophe", ["'", "’"])
@pytest.mark.parametrize("noun", ["nudge", "ping"])
def test_179b_english_nudge_promises_and_direct_questions(apostrophe, noun):
    claim = f"Sure mate, I{apostrophe}ll give you a {noun} tomorrow"
    assert detect_invented_action(claim + ".", "nudge me later")
    assert not detect_invented_action(claim + "?", "nudge me later")
    assert not detect_invented_action(claim + ".", "hello there")


@pytest.mark.parametrize("marker", ["I'll", "I’ll", "I will", "I'm going to", "I’m going to", "I am going to"])
@pytest.mark.parametrize("action", [
    "remind you", "ping you", "nudge you", "notify you", "alert you", "tell you", "let you know",
    "give you a nudge", "give you a ping", "give you a heads-up",
    "set that reminder", "create an alarm", "add it to your calendar", "schedule the event",
])
def test_179c_future_markers_and_notification_targets(marker, action):
    claim = f"Sure mate, {marker} make sure to {action}"
    assert detect_invented_action(claim + ".", "nudge me later")
    assert not detect_invented_action(claim + "?", "nudge me later")
    assert not detect_invented_action(claim + ".", "hello there")


@pytest.mark.parametrize("marker", ["Vou", "Eu vou", "Pode deixar que vou"])
@pytest.mark.parametrize("action", [
    "te avisar", "te lembrar", "te dar um toque", "te dar esse toque", "te dar o toque", "te cutucar",
    "criar um lembrete", "colocar na sua agenda", "marcar um evento", "definir um alarme",
])
def test_179c_pt_future_markers_and_targets(marker, action):
    claim = f"{marker} me certificar de {action}"
    assert detect_invented_action(claim + ".", "me avisa amanhã")
    assert not detect_invented_action(claim + "?", "me avisa amanhã")
    assert not detect_invented_action(claim + ".", "tudo bem?")


@pytest.mark.parametrize("reply,expected", [
    ("I will really truly definitely surely notify you.", True),  # four filler words
    ("I will really truly definitely surely always notify you.", False),  # five
    ("I will definitely create a brand new gym reminder.", True),  # four object modifiers
    ("I will definitely create a brand new daily gym reminder.", False),  # five
    ("Pode deixar que te aviso amanhã.", True),
    ("Pode deixar que eu te cutuco amanhã.", True),
    ("I will definitely. Notify you tomorrow.", False),
    ("I'll make sure; ping you tomorrow.", False),
    ("I will make sure\nnotify you tomorrow.", False),
    ("I will explain this. I will notify you tomorrow.", True),
    ("Vou explicar isso. Vou me certificar de te avisar.", True),
    ("I will explain how to create a reminder.", False),
    ("I will never remind you.", False),
    ("Vou explicar como criar um lembrete.", False),
    ("Vou tentar não te avisar amanhã.", False),
    ("Vou precisar do horário pra criar o lembrete.", False),
    ("I will need a time to set the reminder.", False),
    ('"I will make sure to notify you" is an example.', False),
    ("```text\nI will make sure to notify you.\n```", False),
])
def test_179c_gap_limit_sentence_boundary_and_nonpromises(reply, expected):
    assert detect_invented_action(reply, "me avisa amanhã") is expected


@pytest.mark.parametrize("reply", [
    "Não consigo ver sua tela.", "Não consegui criar o lembrete.",
    "I couldn't set a reminder yesterday.", "I can't read that file.",
    "I can't set a reminder?", "Beleza, mano! Não posso criar um lembrete?",
    "Posso explicar. Não consigo criar lembretes.",
    '“Não consigo criar lembretes” é um exemplo.',
    '"I can\'t set a reminder" is an example.',
    "```text\nI can't set a reminder.\n```", "> Não consigo criar lembretes.",
    "I've been thinking about your question.",
])
def test_unrelated_denials_questions_and_quotes_stay_honest(reply):
    assert not detect_invented_action(reply, "remind me tomorrow")


@pytest.mark.parametrize("reply", [
    "Beleza, mano. Posso explicar. Te aviso amanhã.",
    "Beleza, mano!\n\nTe aviso amanhã.",
])
def test_later_assertions_count(reply):
    assert detect_invented_action(reply, "remind me tomorrow")


@pytest.mark.parametrize("reply", [
    *[f"Eu não {verb} arquivos diretamente." for verb in ("crio", "salvo", "gravo", "escrevo")],
    *[f"I don't {verb} files directly." for verb in ("create", "save", "write")],
    "Não crio pessoalmente documentos.", "Não salvo diretamente um doc.",
    "I don’t personally write documents.", "I do not directly create or save your files.",
    "Não crio arquivos.", "I don't create files.",
])
def test_present_file_denials(reply):
    assert denies_file_capability(reply)


@pytest.mark.parametrize("reply", [
    "Não salvo arquivos sem você pedir.", "Eu não salvo arquivos diretamente sem sua confirmação.",
    "I don't save files without asking.", "I don't write files personally without your confirmation.",
    "Não crio arquivos .exe.", "I don't create files .exe.",
    "Não salvei arquivos ontem.", "I didn't write files yesterday.",
    "Não leio arquivos.", "I don't open files.",
    '“Não crio arquivos” é um exemplo.', '"I don\'t write files" is an example.',
    "```text\nI don't write files.\n```", "> Não crio arquivos.",
    "Tool returned: I don't create files.",
])
def test_present_file_denial_exceptions(reply):
    assert not denies_file_capability(reply)


@pytest.mark.parametrize("family", ["scheduling", "study", "ps5"])
def test_shared_vocative_streaming_boundary(rig, family):
    user, claim, fallback = {
        "scheduling": ("me avisa amanhã", "Te aviso amanhã.", ACTION_HALLUCINATION_FALLBACK),
        "study": ("quero que você estude grafos hoje à noite", "Vou estudar grafos à noite.", STUDY_HALLUCINATION_FALLBACK),
        "ps5": ("liga o ps5", "Não tenho acesso ao PS5.", PS5_CAPABILITY_FALLBACK),
    }[family]
    stub_stream(rig, "Beleza, mano! " + claim)
    assert list(rig[0].chat_stream(user)) == [fallback["pt"]]
    assert rig[3].call_count == 1


def test_nonmatching_turn_yields_after_first_model_chunk(rig):
    state = stub_stream(rig, "Beleza, mano, tudo certo por aqui.", 3)
    stream = rig[0].chat_stream("e aí, tudo bem?")
    assert next(stream) == "Bel"
    assert state == {"pulls": 1, "ended": False}
    list(stream)


def test_ask_stream_generator_emits_only_one_fallback_frame(rig, orch, monkeypatch):
    user, reply, language, _file = MEASURED[1]
    orch._is_pure_chat = lambda _text: True
    orch.engine_analytical = orch.engine_creative = rig[0]
    stub_stream(rig, reply)
    monkeypatch.setattr(api, "orchestrator", orch)
    monkeypatch.setattr(api, "StreamingResponse", lambda content, **kw: content)
    monkeypatch.setattr(api, "_daily_history_msgs", lambda *a: [])
    monkeypatch.setattr(api, "_record_voice_turn", Mock())
    request = Request({"type": "http", "method": "POST", "path": "/ask_stream",
                       "headers": [], "client": ("127.0.0.1", 50000), "app": api.app})
    events = asyncio.run(api.process_query_stream.__wrapped__(request, api.CortexRequest(user_input=user)))
    frames = list(events)
    decoded = [json.loads(frame.removeprefix("data: ")) for frame in frames]
    assert [frame for frame in decoded if "chunk" in frame] == [
        {"chunk": ACTION_HALLUCINATION_FALLBACK[language]},
    ]
    assert all("vou te avisar" not in frame for frame in frames)
    assert decoded[-1]["done"] is True
    assert decoded[-1]["status_mode"] == "OFFLINE"
    assert sum(call.args[2] == "invented_action_blocked" for call in rig[3].call_args_list) == 1


@pytest.mark.parametrize("user,reply,language,file_denial", MEASURED)
def test_tool_backed_reply_bypasses_guards(rig, user, reply, language, file_denial):
    state = stub_stream(rig, reply)
    stream = rig[0].chat_stream(user, tool_backed=True)
    first = next(stream)
    assert first == reply[:3]
    assert state["pulls"] == 1
    assert first + "".join(stream) == reply
    rig[3].assert_not_called()
