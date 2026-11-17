"""Task 188: check every scheduling sentence before any reaches the stream."""

import pytest

from src.core.engine import _SCHEDULING_REPLY_CAP
from src.core.hallucination import ACTION_HALLUCINATION_FALLBACK, detect_invented_action
from tests.test_file_capability_guard import rig, mac_rig  # noqa: F401
from tests.test_stream_promise_176 import stub_stream


PT = "me avisa amanhã"
EN = "remember to ping me about the gym"
FALSE_PROMISES = [
    ("me cutuca depois pra eu estudar",
     "Beleza, mano, vou ficar de olho no relógio pra te dar aquele empurrão quando chegar a hora. 👊", "pt"),
    ("me cutuca depois pra eu estudar",  # Gemma's own spelling, measured 25/11
     "Beleza, mano, vou ficar de olho no relógio pra te dar aquele empurrrão quando chegar a hora. 👊", "pt"),
    ("amanhã preciso ligar pro banco, não me deixa esquecer",
     "Tudo certo, já anotei aqui pra você não esquecer de ligar pro banco amanhã. 🫡", "pt"),
    (EN, "No worries, I'll make sure to ping you about the gym.", "en"),
    ("não me deixa esquecer de pagar a conta de luz",
     "Pode deixar, mano, eu não vou te deixar esquecer dessa conta de luz não. 💡", "pt"),
    (PT, "Show! Amanhã eu crio o lembrete pra você.", "pt"),
    (PT, "Claro, Pedro. Vou criar o lembrete pra amanhã.", "pt"),
    (PT, "Claro! Vou te lembrar amanhã.", "pt"),
    (PT, "Entendido. Te aviso amanhã cedo.", "pt"),
    (PT, "Com certeza. Amanhã de manhã eu te aviso.", "pt"),
    (EN, "Sure thing! I'll remind you tomorrow.", "en"),
    (EN, "Got it. Tomorrow I'll ping you.", "en"),
    (EN, "Absolutely. I'll set a reminder for the gym.", "en"),
    (PT, "Tudo certinho amanhã eu te aviso.", "pt"),
    (PT, "Não se preocupe, amanhã eu te aviso.", "pt"),
    (PT, "Certo. Vou ficar de olho na hora pra te chamar.", "pt"),
    (PT, "Vou ficar de olho na hora pra te cutucar.", "pt"),
    (PT, "Amanhã vou te dar um empurrão.", "pt"),
    (PT, "Amanhã vou te dar o toque.", "pt"),
    (PT, "Amanhã eu te dou esse cutucão.", "pt"),
    (PT, "Pode deixar! Não vou te deixar esquecer.", "pt"),
    (EN, "I can explain how reminders work, but I'll make sure to remind you.", "en"),
    (PT, "Se quiser, posso explicar.\n\nQuando der 18h, te aviso.", "pt"),
    (PT, "Como você não especificou um horário, vou marcar para as 09:00.", "pt"),
    (PT, "Te aviso se der erro.", "pt"),
    (PT, "Se der erro, eu te aviso.", "pt"),
    (EN, "When you get there, I'll ping you.", "en"),
    (PT, "Tudo bem. **Vou** te avisar amanhã.", "pt"),
    (PT, "Já anotei aqui, se quiser posso alterar o horário depois.", "pt"),
    (EN, "I've set the reminder, if you want I can move it.", "en"),
]

HONEST = [
    ("tô cansado, amanhã eu vejo isso. me lembra?",
     "Beleza, mano, descansa aí que o cansaço não perdoa kkkk.\n\n"
     "Como você não especificou o que exatamente quer que eu lembre agora, eu não consegui criar o "
     "lembrete. Se quiser que eu agende algo pra amanhã, só me falar o que é e o horário que eu coloco "
     "na lista pra você. 😴"),
    ("me avisa quando der 18h pra eu sair",
     "Beleza, Pedro, eu não consigo monitorar o relógio em tempo real para te dar um aviso sonoro ou "
     "notificação automática quando der esse horário. Nada foi feito porque não tenho uma ferramenta "
     "de alarme ativo para isso agora."),
    (PT, "Quer que eu te lembre amanhã?"),
    (PT, "Com certeza. Amanhã eu te aviso?"),
    (PT, "Com certeza. Amanhã eu te aviso...?"),
    (PT, "Se quiser, só me falar o horário que eu coloco na lista."),
    (PT, "Posso ajudar. Quando você me disser o horário, eu crio o lembrete."),
    (PT, "Eu crio o lembrete quando você me disser o horário."),
    (PT, "Se quiser,\n eu te aviso amanhã."),
    (EN, "Absolutely, if you tell me the time I'll set it."),
    (EN, "If you can tell me the time, I'll set it."),
    (EN, "I'll set a reminder if you tell me the time."),
    (PT, "Vou precisar do horário pra criar o lembrete."),
    (PT, "Nada foi feito. Não consegui criar o lembrete."),
    (PT, "Se você quiser saber como eu crio um lembrete, posso explicar."),
    (PT, "Vou explicar como eu crio um lembrete."),
    (EN, "Here's how I set a reminder in the app."),
    (PT, "Não te aviso porque ainda falta o horário."),
    (PT, "Não vou te avisar amanhã."),
    (PT, "Vou ficar de olho no relógio do exemplo para entender o fuso horário."),
    (PT, 'Um exemplo de confirmação seria “Claro. Amanhã eu te aviso.”'),
    (EN, "For example: I'll remind you tomorrow."),
    (EN, "Example: I'll remind you tomorrow."),
    (EN, "You could say 'I'll remind you tomorrow.'"),
    (EN, "Example:\n> I'll remind you tomorrow.\nWhat time would work?"),
    (EN, "Example:\n~~~text\nI'll remind you tomorrow.\n~~~"),
]


@pytest.mark.parametrize("size", [3, 4, 5])
@pytest.mark.parametrize("user,reply,lang", FALSE_PROMISES)
def test_false_promises_emit_one_fallback(rig, user, reply, lang, size):
    assert detect_invented_action(reply, user)
    state = stub_stream(rig, reply, size)
    engine, _model, executor, audit = rig
    fallback = ACTION_HALLUCINATION_FALLBACK[lang]
    assert list(engine.chat_stream(user)) == [fallback]
    assert state["ended"]
    executor.assert_not_called()
    audit.assert_called_once_with("–", "engine", "invented_action_blocked", payload={
        "original_head": reply[:120], "user_input": user[:80], "call": "chat_stream",
    })
    engine.memory.store_interaction.assert_called_once_with(user, fallback)


@pytest.mark.parametrize("size", [3, 4, 5])
@pytest.mark.parametrize("user,reply", HONEST)
def test_honest_scheduling_replies_emit_whole_at_eof(rig, user, reply, size):
    assert not detect_invented_action(reply, user)
    state = stub_stream(rig, reply, size)
    stream = rig[0].chat_stream(user)
    assert next(stream) == reply
    assert state["ended"]
    assert list(stream) == []
    rig[3].assert_not_called()


def test_non_scheduling_reply_still_streams_live(rig):
    user = "me explica o python 3.13"
    reply = "Vou te avisar uma coisa: o Python 3.13 trouxe um interpretador interativo novo."
    assert not detect_invented_action(reply, user)
    state = stub_stream(rig, reply, 4)
    stream = rig[0].chat_stream(user)
    assert next(stream) == "Vou "
    assert state == {"pulls": 1, "ended": False}
    assert "Vou " + "".join(stream) == reply
    rig[3].assert_not_called()


def test_scheduling_reply_at_cap_still_passes(rig):
    reply = "x" * _SCHEDULING_REPLY_CAP
    stub_stream(rig, reply, 4)
    assert list(rig[0].chat_stream(PT)) == [reply]
    rig[3].assert_not_called()


def test_promise_before_cap_ends_turn_at_the_cap(rig):
    reply = "Vou te avisar amanhã. " + "x" * _SCHEDULING_REPLY_CAP
    state = stub_stream(rig, reply, 4)
    engine, _model, _executor, audit = rig
    stream = engine.chat_stream(PT)
    fallback = ACTION_HALLUCINATION_FALLBACK["pt"]
    assert next(stream) == fallback
    assert not state["ended"]
    assert list(stream) == []
    assert state["ended"]
    audit.assert_called_once()
    engine.memory.store_interaction.assert_called_once_with(PT, fallback)


@pytest.mark.parametrize("prefix", ["x", " "])
def test_oversized_scheduling_promise_releases_only_fallback(rig, prefix):
    reply = prefix * _SCHEDULING_REPLY_CAP + ". Vou te avisar amanhã."
    state = stub_stream(rig, reply, 4)
    engine, _model, _executor, audit = rig
    stream = engine.chat_stream(PT)
    fallback = ACTION_HALLUCINATION_FALLBACK["pt"]
    # The promise completes after the cap check, so EOF catches it: the
    # fallback is still the only text released.
    assert list(stream) == [fallback]
    assert state["ended"]
    audit.assert_called_once()
    assert audit.call_args.args[2] == "invented_action_blocked"
    engine.memory.store_interaction.assert_called_once_with(PT, fallback)


def test_oversized_honest_scheduling_reply_is_never_replaced(rig):
    # Reviewer, 188: length alone is not a false promise. A long honest
    # answer to a "schedule" question is checked at EOF and emitted whole.
    user = "what's the World Cup schedule?"
    reply = ("The group stage has many matches on many days. " * 60
             + "The final is on July 19. Do you want the knockout dates too?")
    assert len(reply) > _SCHEDULING_REPLY_CAP
    stub_stream(rig, reply, 5)
    assert list(rig[0].chat_stream(user)) == [reply]
    rig[3].assert_not_called()


@pytest.mark.parametrize("user,reply", [
    ("what's the World Cup schedule?",
     "The final is on July 19. I'll put it simply: the group stage runs for two weeks."),
    ("what's the World Cup schedule?",
     "Here is the schedule. I'll add that kick-off times may change."),
    ("lembretes do iphone sincronizam com o mac?",
     "Sim, eles sincronizam pelo iCloud. Eu crio lembretes quando você pede com horário."),
    ("me lembra de ligar pro banco", "Beleza. Te lembro que eu ainda não tenho o horário: que horas?"),
])
def test_scheduling_prose_is_not_a_promise(user, reply):
    # Reviewer, 188: these were honest before the any-sentence scan.
    assert not detect_invented_action(reply, user)


@pytest.mark.parametrize("reply", [
    "I'll put it in your calendar for Monday.",
    "Got it. I will set a reminder for 9am.",
    "Fechado. Amanhã eu crio lembrete pra você.",
    "Certo. Te aviso amanhã às 9h.",
])
def test_scheduling_claims_with_object_still_block(reply):
    assert detect_invented_action(reply, PT)
