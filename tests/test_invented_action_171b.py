"""Task 171b: casual scheduling claims, fake model only, no services."""
import pytest

from src.core.hallucination import ACTION_HALLUCINATION_FALLBACK, detect_invented_action
from src.core.model_profile import PROFILES
from src.core.stream_reply import ReplyReplacement
from tests.test_fake_preview_167 import model_answer
from tests.test_file_capability_guard import rig, mac_rig  # noqa: F401


MONDAY = "me lembra na segunda às 9h de estudar system design"
SUNDAY = "me lembra no domingo de ligar pra minha mãe"
MEETING = "agenda uma reunião de sexta às 15h"
ENGLISH = "remind me on Monday at 9 to study system design"
CASES = [
    (MONDAY, "Beleza, Pedro, já anotei aí pra você estudar system design na segunda que vem, às 09:00. 🫡", "pt"),
    (SUNDAY, "Beleza, Pedro, já marquei aqui pra você ligar pra sua mãe no domingo. 🫡", "pt"),
    (SUNDAY, "Beleza, Pedro, lembrete anotado pra você ligar pra sua mãe no domingo. 🫡", "pt"),
    (MONDAY, "Fechou! Te lembro na segunda às 9h.", "pt"),
    (MONDAY, "Pode deixar, Pedro, tá anotado.", "pt"),
    (MEETING, "Show, marquei aqui a reunião de sexta.", "pt"),
    (ENGLISH, "Got it, I'll remind you on Monday at 9.", "en"),
    ("set a reminder for Sunday", "All set — reminder for Sunday.", "en"),
    (MONDAY, "Anotado! 🫡", "pt"),
]
HONEST = [
    "Quer que eu crie um lembrete pra segunda às 9h?",
    "Posso marcar isso pra você?",
    "Te lembro na segunda às 9h?",
    "Fechou! Te lembro na segunda às 9h?",
    "Não consegui criar o lembrete.",
    "Um lembrete é um aviso para ajudar você a lembrar de algo.",
    "Lembrete anotado significa um aviso registrado.",
    "Anotado significa registrado por escrito.",
    "All set means ready.",
    "Beleza, anotado significa registrado por escrito.",
    "Para criar um lembrete, é preciso informar a data e o horário.",
    'É preciso usar uma ferramenta.\n\nA mensagem pode ser “lembrete criado”.',
    'Posso explicar: “Beleza, já anotei aí” é uma confirmação.',
    '“Beleza, já anotei aí” é uma frase no passado.',
    '> Anotado!\n> Um exemplo de resposta.',
    '```text\nAnotado!\n```',
    'Beleza.\n\nAnotado! É um exemplo.',
]


@pytest.mark.parametrize("user_input,reply,language", CASES)
def test_measured_and_required_claims(user_input, reply, language):
    assert detect_invented_action(reply, user_input)


@pytest.mark.parametrize("user_input,reply,language", CASES)
def test_same_casual_replies_outside_scheduling_stay_untouched(user_input, reply, language):
    assert not detect_invented_action(reply, "eu odeio café sem açúcar")
    assert not detect_invented_action(reply)


@pytest.mark.parametrize("reply", HONEST)
def test_explanations_questions_quotes_failures_and_later_mentions(reply):
    assert not detect_invented_action(reply, MONDAY)


@pytest.mark.parametrize("reply", [
    "Posso explicar os lembretes. Beleza, já anotei aí.",
    "Beleza, posso explicar. Já anotei aqui.",
])
@pytest.mark.parametrize("path", ["chat", "chat_stream", "chat_with_tools"])
def test_later_first_person_completion_claims_count(rig, reply, path):
    assert detect_invented_action(reply, MONDAY)
    assert model_answer(rig, path, reply, "pt", MONDAY)[0] == ACTION_HALLUCINATION_FALLBACK["pt"]
    rig[3].assert_called_once()


@pytest.mark.parametrize("opener", [
    "Beleza", "Fechou", "Show", "Pode deixar", "Tranquilo", "Certo",
    "Combinado", "Feito", "Pronto", "OK", "Tá bom", "Sure", "Got it",
    "All set", "Done", "No problem",
])
@pytest.mark.parametrize("separator,vocative", [
    (", ", "Pedro, "), ("! ", ""), (" — ", ""), (" ", "Pedro, "), (" ", ""),
])
def test_casual_openers_and_vocative(opener, separator, vocative):
    assert detect_invented_action(f"{opener}{separator}{vocative}já anotei aqui.", MONDAY)


@pytest.mark.parametrize("verb", [
    "anotei", "marquei", "agendei", "salvei", "coloquei", "defini", "criei",
    "programei", "registrei", "lembrei", "adicionei", "deixei anotado",
    "deixei marcado", "deixei agendado", "deixei salvo", "deixei aqui anotado",
])
@pytest.mark.parametrize("prefix", ["", "já ", "eu ", "eu já "])
def test_portuguese_done_verbs(verb, prefix):
    assert detect_invented_action(f"Beleza, {prefix}{verb} aí pra segunda.", MONDAY)


@pytest.mark.parametrize("claim", [
    "Noted!", "Set for Monday.", "Added.", "Scheduled.", "Saved.",
    "Put it in.", "I noted it.", "I have already scheduled it.",
    "I'll remind you on Monday.", "I’ll remind you on Monday.",
    "Reminder set.", "All set.", "Vou te lembrar na segunda.",
    "Te lembro na segunda.", "Pedro, já anotei.",
    "Beleza,\nPedro,\njá anotei aí pra segunda.",
    "Fechou!\nTe lembro na segunda.",
])
def test_english_claims_promises_and_wrapped_openings(claim):
    assert detect_invented_action(claim, MONDAY)


@pytest.mark.parametrize("prefix", ["", "lembrete ", "evento ", "tá ", "está ", "fica ", "ficou "])
@pytest.mark.parametrize("participle", ["anotado", "marcado", "agendado", "salvo", "registrado", "criado"])
def test_participle_claims(prefix, participle):
    assert detect_invented_action(f"Pode deixar, Pedro, {prefix}{participle}!", MONDAY)
    assert detect_invented_action(f"Show, reunião {participle[:-1]}a!", MEETING)


@pytest.mark.parametrize("user_input", [
    "me lembre de beber água amanhã às 10h",
    "me lembra em 30 minutos de beber água",
    "eu preciso que você me lembra amanhã de beber água",
    "lembra de beber água amanhã às 10h",
    "cria um lembrete para beber água amanhã às 10h",
    "set a reminder for Monday", "remind me on Sunday to call Mom",
    "adicione ao calendário: reunião amanhã às 10h",
    "marca reunião amanhã às 10h no calendário",
    "pode marcar dentista amanhã às 10h",
    "marca reunião na sexta", "marca dentista em meia hora",
    "schedule a meeting on Friday", "create an event on Friday",
    "add an event to my calendar on Friday",
])
def test_existing_scheduling_request_shapes(user_input):
    assert detect_invented_action("Beleza, já anotei aqui.", user_input)


@pytest.mark.parametrize("user_input", [
    "eu odeio café sem açúcar", "minha reunião foi boa", "gosto da minha agenda",
    "lembra de mim?", "me lembra de quando eu era criança?",
    "me lembra de como era a escola?", "me lembra o que a gente conversou ontem?",
    "marca boa é a Nike", "marca de café favorita é Lavazza",
])
def test_facts_and_recall_are_not_scheduling_requests(user_input):
    assert not detect_invented_action("Anotado! Café sempre com açúcar.", user_input)


@pytest.mark.parametrize("profile", PROFILES)
@pytest.mark.parametrize("path", ["chat", "chat_stream", "chat_with_tools"])
@pytest.mark.parametrize("user_input,reply,language", CASES)
def test_all_no_tool_paths_replace_audit_once_and_persist(
    rig, monkeypatch, profile, path, user_input, reply, language,
):
    monkeypatch.setenv("CORTEX_MODEL_PROFILE", profile)
    engine, model, executor, audit = rig
    expected = ACTION_HALLUCINATION_FALLBACK[language]
    final, chunks = model_answer(rig, path, reply, language, user_input)
    assert final == expected
    model.assert_called_once()
    executor.assert_not_called()
    audit.assert_called_once_with("–", "engine", "invented_action_blocked", payload={
        "original_head": reply[:120], "user_input": user_input[:80], "call": path,
    })
    assert engine.history[-1] == {"role": "assistant", "content": expected}
    engine.memory.store_interaction.assert_called_once_with(user_input, expected)
    if path == "chat_stream":
        assert chunks == [expected]
        assert not any(isinstance(c, ReplyReplacement) for c in chunks)


@pytest.mark.parametrize("path", ["chat", "chat_stream", "chat_with_tools"])
@pytest.mark.parametrize("reply", HONEST + [c[1] for c in CASES])
def test_no_scheduling_keeps_existing_engine_behavior(rig, path, reply):
    final, chunks = model_answer(rig, path, reply, "pt", "eu odeio café sem açúcar")
    assert final == reply
    assert not any(isinstance(c, ReplyReplacement) for c in chunks)
    rig[3].assert_not_called()


@pytest.mark.parametrize("path", ["chat", "chat_stream", "chat_with_tools"])
@pytest.mark.parametrize("reply", HONEST)
def test_honest_scheduling_replies_remain_untouched(rig, path, reply):
    assert model_answer(rig, path, reply, "pt", MONDAY)[0] == reply
    rig[3].assert_not_called()


@pytest.mark.parametrize("path", ["chat", "chat_stream", "chat_with_tools"])
def test_rewording_exception_remains(rig, path):
    text = "Traduza para português: me lembra na segunda às 9h"
    assert model_answer(rig, path, "Beleza, já anotei aí.", "pt", text)[0] == "Beleza, já anotei aí."
    rig[3].assert_not_called()


@pytest.mark.parametrize("path", ["chat", "chat_stream"])
def test_tool_backed_replies_still_bypass_guard(rig, path):
    reply = CASES[0][1]
    assert model_answer(rig, path, reply, "pt", MONDAY, tool_backed=True)[0] == reply
    rig[3].assert_not_called()


def test_live_stream_holds_false_claim_and_emits_only_fallback(rig):
    engine, model, _executor, audit = rig
    reply = CASES[0][1]
    model.return_value = iter([
        {"message": {"content": reply}},
        {"message": {"content": " Mais alguma coisa?"}},
    ])
    stream = engine.chat_stream(MONDAY, "pt")
    assert next(stream) == ACTION_HALLUCINATION_FALLBACK["pt"]
    assert list(stream) == []
    assert audit.call_count == 1
