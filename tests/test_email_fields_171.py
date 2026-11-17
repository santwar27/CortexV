"""Task 171: code-owned email fields, real dispatch/gate, no model or sender."""
from types import SimpleNamespace

import pytest

from src.core.engine import SKIP_FOLLOWUP_MARKER
from tests.test_claim_remove_failure import _turn
from tests.test_dispatch_parity import _build_real_orch


@pytest.fixture
def orch(tmp_path, monkeypatch):
    o = _build_real_orch(tmp_path)
    o.background = False
    o._PENDING_ACTION_FILE = str(tmp_path / "pending.json")
    o._reply_lang = "pt"
    o._needs_realtime = lambda *_: False
    o._semantic_route_live = lambda *_: None
    ana = SimpleNamespace(name="Ana Souza", email="ana@empresa.com")
    monkeypatch.setattr("src.integrations.contacts.contact_book.list_all", lambda: [ana])
    monkeypatch.setattr("src.integrations.contacts.contact_book.lookup_fuzzy",
                        lambda name: [ana] if name.lower() == "ana souza" else [])
    o.sent = []

    def send(**args):
        o.sent.append(args)
        return {"id": "fake", "to": args["to"]}

    monkeypatch.setattr("src.integrations.gmail_client.send_email", send)
    return o


def assert_draft(o, subject, body, to="ana@empresa.com"):
    assert o._pending_action["type"] == "send_email"
    assert o._pending_action["args"] == {"to": to, "subject": subject, "body": body}
    assert not o.sent


@pytest.mark.parametrize("stream", [False, True])
def test_pedros_live_case(orch, stream):
    reply, mode = _turn(orch, "mande um email para a Ana Souza.", stream)
    # Reviewer (171): the question names the contact the user said, not the address.
    assert reply == "Qual o assunto e o que eu escrevo pra Ana Souza?"
    assert mode == "EMAIL_FIELDS"
    assert orch._offer == {"kind": "email_fields", "args": {"to": "ana@empresa.com"}}
    reply, mode = _turn(orch, "assunto: Jantar. - Conteúdo: how was your day?", stream)
    assert mode == "AGENT_AWAITING_CONFIRMATION"
    assert "Assunto: Jantar." in reply and "Corpo: how was your day?" in reply
    assert_draft(orch, "Jantar.", "how was your day?")
    assert _turn(orch, "sim", stream)[1] == "AGENT_ACTION_DONE"
    assert len(orch.sent) == 1
    assert {k: orch.sent[0][k] for k in ("to", "subject", "body")} == {
        "to": "ana@empresa.com", "subject": "Jantar.", "body": "how was your day?"}
    _turn(orch, "sim", stream)
    assert len(orch.sent) == 1


def test_case_a_model_invents_content(orch):
    text = "mande um email para a ana@empresa.com."
    orch.remember_emails_in(text)
    invented = {"to": "ana@empresa.com", "subject": "Contato",
                "body": "Olá Ana, estou entrando em contato conforme solicitado."}
    orch.engine_analytical.chat_with_tools.side_effect = (
        lambda text, specs, execute: (execute("send_email", invented), "send_email"))
    reply, _ = orch.engine_analytical.chat_with_tools(text, [], orch._execute_tool)
    assert reply == SKIP_FOLLOWUP_MARKER + "Qual o assunto e o que eu escrevo pra ana@empresa.com?"
    assert orch._pending_action is None
    _turn(orch, "assunto: Oi. - Conteúdo: tudo certo pra amanhã?", False)
    assert_draft(orch, "Oi.", "tudo certo pra amanhã?")
    assert _turn(orch, "sim", False)[1] == "AGENT_ACTION_DONE"
    assert len(orch.sent) == 1 and orch.sent[0]["body"] == "tudo certo pra amanhã?"


@pytest.mark.parametrize("stream", [False, True])
def test_case_b_replaces_pending_preview(orch, stream):
    _turn(orch, "send an email to ana@empresa.com, subject: Old, body: Old body.", stream)
    old_id = orch._pending_action["id"]
    reply, mode = _turn(orch, "assunto Reunião, conteúdo: chego às 10", stream)
    assert mode == "AGENT_AWAITING_CONFIRMATION" and "chego às 10" in reply
    assert orch._pending_action["id"] != old_id
    assert_draft(orch, "Reunião", "chego às 10")
    _turn(orch, "sim", stream)
    assert len(orch.sent) == 1 and orch.sent[0]["body"] == "chego às 10"


def test_content_clause_stages_as_today(orch):
    args = {"to": "joao@exemplo.com", "subject": "Atraso", "body": "Vou me atrasar 10 minutos."}
    orch.engine_analytical.chat_with_tools.side_effect = lambda text, specs, execute, **kw: (
        execute("send_email", args), "send_email")
    reply, mode = _turn(orch, "manda um email pro joao@exemplo.com dizendo que vou me atrasar 10 minutos", False)
    assert mode == "AGENT_AWAITING_CONFIRMATION"
    assert orch._offer is None
    assert_draft(orch, args["subject"], args["body"], args["to"])


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("lang", ["pt", "en"])
def test_body_only_and_subject_update(orch, stream, lang):
    _turn(orch, "send an email to ana@empresa.com", stream, lang)
    reply, mode = _turn(orch, "body: how was ur day, vlw pela ajuda", stream, lang)
    assert mode == "AGENT_AWAITING_CONFIRMATION"
    assert ("(sem assunto)" if lang == "pt" else "(no subject)") in reply
    assert_draft(orch, "", "how was ur day, vlw pela ajuda")
    old_id = orch._pending_action["id"]
    _turn(orch, "subject: X", stream, lang)
    assert_draft(orch, "X", "how was ur day, vlw pela ajuda")
    assert orch._pending_action["id"] != old_id


def test_subject_only_keeps_offer_until_body(orch):
    _turn(orch, "send an email to ana@empresa.com", False)
    reply, mode = _turn(orch, "assunto: Jantar.", False)
    assert reply == "E o que eu escrevo?" and mode == "EMAIL_FIELDS"
    assert orch._pending_action is None
    assert orch._offer["args"] == {"to": "ana@empresa.com", "subject": "Jantar.", "body": ""}
    _turn(orch, "corpo: how was ur day, vlw pela ajuda", False)
    assert_draft(orch, "Jantar.", "how was ur day, vlw pela ajuda")


@pytest.mark.parametrize("subject_label", ["assunto", "subject", "ASSÚNTO"])
@pytest.mark.parametrize("body_label", ["conteúdo", "conteudo", "corpo", "mensagem", "texto",
                                       "body", "message", "content", "CONTEÚDO"])
@pytest.mark.parametrize("colon", [":", ""])
@pytest.mark.parametrize("separator", [" - ", " — ", ", ", "; ", "\n"])
def test_labels_verbatim(orch, subject_label, body_label, colon, separator):
    _turn(orch, "send an email to ana@empresa.com", False)
    text = f"{subject_label}{colon} Oi.{separator}{body_label}{colon} how was ur day, vlw pela ajuda"
    reply, mode = orch._process_core(text, language="pt")
    assert mode == "AGENT_AWAITING_CONFIRMATION"
    assert_draft(orch, "Oi.", "how was ur day, vlw pela ajuda")


@pytest.mark.parametrize("stream", [False, True])
def test_unrelated_reply_consumes_offer(orch, stream):
    _turn(orch, "send an email to ana@empresa.com", stream)
    reply, mode = _turn(orch, "que horas são?", stream)
    assert mode != "AGENT_AWAITING_CONFIRMATION" and orch._offer is None
    _turn(orch, "assunto: X - corpo: Y", stream)
    assert orch._pending_action is None and not orch.sent


@pytest.mark.parametrize("stream", [False, True])
def test_cancel(orch, stream):
    _turn(orch, "send an email to ana@empresa.com", stream)
    _turn(orch, "corpo: oi", stream)
    _turn(orch, "cancela", stream)
    assert orch._pending_action is None and not orch.sent


@pytest.mark.parametrize("placeholder", ["Assunto do e-mail", "Corpo do e-mail", "Assunto do email", "Email body"])
def test_placeholders_never_previewed(orch, placeholder):
    orch.remember_emails_in("manda email pra ana@empresa.com dizendo oi")
    reply = orch._execute_tool("send_email", {"to": "ana@empresa.com", "subject": placeholder, "body": "oi"})
    assert orch._pending_action is None and placeholder not in reply
    # The code route shares the same guard.
    reply, mode = orch._handle_send_email_structured(to="ana@empresa.com", subject="Oi", body=placeholder)
    assert orch._pending_action is None and placeholder not in reply


def test_unknown_name_kept_then_address_question(orch):
    _turn(orch, "manda um email pro João", False)
    assert orch._offer == {"kind": "email_fields", "args": {"to": "João"}}
    _turn(orch, "assunto: X - corpo: how was ur day, vlw pela ajuda", False)
    assert orch._pending_action is None and orch._offer["kind"] == "email_address"
    _turn(orch, "joao@exemplo.com", False)
    assert_draft(orch, "X", "how was ur day, vlw pela ajuda", "joao@exemplo.com")


def test_english_question(orch):
    reply, mode = _turn(orch, "send an email to ana@empresa.com", False, "en")
    assert reply == "What's the subject and what should I write to ana@empresa.com?"
    assert mode == "EMAIL_FIELDS"


def test_body_update_keeps_subject_and_recipient(orch):
    _turn(orch, "send email to ana@empresa.com, subject: Keep., body: Old.", False)
    _turn(orch, "message: New!", False)
    assert_draft(orch, "Keep.", "New!")


def test_other_conversation_cannot_edit_preview(orch):
    orch.set_turn_origin("ui", "A")
    _turn(orch, "send email to ana@empresa.com, subject: Keep., body: Old.", False)
    old_id = orch._pending_action["id"]
    old_args = dict(orch._pending_action["args"])
    orch.set_turn_origin("ui", "B")
    _turn(orch, "subject: Changed - body: Changed", False)
    assert orch._pending_action["id"] == old_id
    assert orch._pending_action["args"] == old_args and not orch.sent


@pytest.mark.parametrize("text", [
    "email para ana@empresa.com, assunto: Oi, corpo: tudo certo?",
    "email para Ana Souza, assunto: Oi, corpo: tudo certo?",
])
def test_existing_verbless_structured_route(orch, text):
    reply, mode = _turn(orch, text, False)
    assert mode == "AGENT_AWAITING_CONFIRMATION"
    assert orch._pending_action["args"]["subject"] == "Oi"
    assert orch._offer is None and not orch.sent


@pytest.mark.parametrize("body_label", ["côrpó", "CONTEU\u0301DO"])
def test_accent_insensitive_labels_keep_original_offsets(orch, body_label):
    _turn(orch, "send email to ana@empresa.com", False)
    _turn(orch, f"ASSU\u0301NTO: Oi. — {body_label}: how was ur day, vlw pela ajuda", False)
    assert_draft(orch, "Oi.", "how was ur day, vlw pela ajuda")


@pytest.mark.parametrize("reply", ["diz que oi", "dizendo que oi", "fala que oi", "escreve oi", "que horas são?"])
def test_no_unlabelled_body_exception(orch, reply):
    _turn(orch, "send email to ana@empresa.com", False)
    _turn(orch, reply, False)
    assert orch._offer is None and orch._pending_action is None and not orch.sent


@pytest.mark.parametrize("label,expected", [("corpo", "(sem assunto)"), ("body", "(no subject)")])
def test_labels_set_followup_language_without_client_override(orch, label, expected):
    orch.process("mande um email para a Ana Souza.")
    reply, mode = orch.process(f"{label}: hello")
    assert mode == "AGENT_AWAITING_CONFIRMATION" and expected in reply


def test_subject_question_in_portuguese_without_client_override(orch):
    orch.process("mande um email para a Ana Souza.")
    reply, mode = orch.process("assunto: X")
    assert reply == "E o que eu escrevo?" and mode == "EMAIL_FIELDS"


@pytest.mark.parametrize("text", [
    "mande um email para a ana@empresa.com, por favor.",
    "please send an email to ana@empresa.com",
    "send an email to ana@empresa.com please",
])
def test_courtesy_is_not_content(orch, text):
    orch.remember_emails_in(text)
    reply = orch._execute_tool("send_email", {
        "to": "ana@empresa.com", "subject": "Contato", "body": "Invented greeting"})
    assert orch._pending_action is None and orch._offer["kind"] == "email_fields"
    assert orch._offer["args"] == {"to": "ana@empresa.com"}
    assert "Invented greeting" not in reply


def test_kept_draft_authority_does_not_leak_to_later_tool_calls(orch):
    _turn(orch, "send email to ana@empresa.com", False)
    _turn(orch, "body: Original", False)
    _turn(orch, "cancela", False)
    orch.remember_emails_in("send email to ana@empresa.com")
    orch._execute_tool("send_email", {"to": "ana@empresa.com", "subject": "", "body": "Original"})
    assert orch._pending_action is None and orch._offer["kind"] == "email_fields"


@pytest.mark.parametrize("route", ["bare", "structured", "model"])
def test_fields_question_does_not_show_another_conversations_preview(orch, route):
    orch.set_turn_origin("ui", "A")
    _turn(orch, "send email to ana@empresa.com, subject: Keep, body: Old", False)
    old = dict(orch._pending_action)
    orch.set_turn_origin("ui", "B")
    if route == "bare":
        reply, mode = _turn(orch, "send email to ana@empresa.com", False)
    elif route == "structured":
        reply, mode = _turn(orch, "send email to ana@empresa.com, subject: Assunto do e-mail, body: Corpo do e-mail", False)
    else:
        orch.engine_analytical.chat_with_tools.side_effect = lambda text, specs, execute, **kw: (
            execute("send_email", {"to": "ana@empresa.com", "subject": "Assunto do e-mail", "body": "Corpo do e-mail"}), "send_email")
        reply, mode = _turn(orch, "I need to send an email", False)
    assert mode == "EMAIL_FIELDS"
    assert reply == "Qual o assunto e o que eu escrevo pra ana@empresa.com?"
    assert orch._pending_action == old and not orch.sent
