"""English scheduling facts and small talk use deterministic code (175)."""
from datetime import datetime
from zoneinfo import ZoneInfo

import pytest

from src.core import clock
from src.core.dispatch.reminders import REMINDER_TRIGGER_RE
from src.core.orchestrator import CortexOrchestrator
from src.core.reflex import reflex_layer

LONDON = ZoneInfo('Europe/London')
NOW = datetime(2026, 11, 18, 14, 5, tzinfo=LONDON)


@pytest.fixture(autouse=True)
def frozen_clock(monkeypatch):
    monkeypatch.setattr(clock, 'local_zone', lambda: LONDON)
    monkeypatch.setattr(clock, 'local_now', lambda: NOW)
    for module in ('dispatch.registry', 'staging_mixin', 'orchestrator'):
        monkeypatch.setattr(f'src.core.{module}.local_now', lambda: NOW)


@pytest.fixture
def orch(tmp_path):
    from tests.test_dispatch_parity import _build_real_orch
    o = _build_real_orch(tmp_path)
    o._PENDING_ACTION_FILE = str(tmp_path / 'pending.json')
    o.background = False
    return o


@pytest.mark.parametrize('stream', [False, True])
@pytest.mark.parametrize('text,title,day,hour,minute,assumed', [
    ('remind me tomorrow at 9 to call mom', 'call mom', 19, 9, 0, None),
    ('remind me to call mom tomorrow at 9am', 'call mom', 19, 9, 0, None),
    ('remind me to take the bins out at 8pm', 'take the bins out', 18, 20, 0, None),
    ('remind me today at 6pm to buy milk', 'buy milk', 18, 18, 0, None),
    ('set a reminder for tomorrow at 10 to pay rent', 'pay rent', 19, 10, 0, None),
    ('remind me tomorrow to water the plants', 'water the plants', 19, 9, 0, '09:00'),
    ('remind me at 3 to call Bruno', 'call Bruno', 18, 15, 0, '15:00'),
    ('remind me to call Bruno at 12pm tomorrow', 'call Bruno', 19, 12, 0, None),
    ('remind me about the dentist tomorrow at 10:30am', 'the dentist', 19, 10, 30, None),
    ('remind me tonight to read', 'read', 18, 20, 0, '20:00'),
    ('remind me to read tonight at 6:30pm', 'read', 18, 18, 30, None),
    ('remind me at 18:00 to read', 'read', 18, 18, 0, None),
    ('remind me to read tomorrow at 10 am', 'read', 19, 10, 0, None),
    ('remind me to read tomorrow at 12am', 'read', 19, 0, 0, None),
    ('remind me to read at 3am', 'read', 18, 3, 0, None),
    ('remind me to read at 9', 'read', 18, 9, 0, None),  # Past stays today.
    ('remind me to read on tomorrow at 9', 'read', 19, 9, 0, None),
    ('remind me in 2 hours to check the oven', 'check the oven', 18, 16, 5, None),
    ('remind me on Friday at 6pm to call Bruno', 'call Bruno', 20, 18, 0, None),
])
def test_reminder_routes(orch, stream, text, title, day, hour, minute, assumed):
    # language=None mirrors the UI; the turn must detect English itself.
    if stream:
        chunks = list(orch.process_stream(text))
        reply = ''.join(c[0] for c in chunks)
        assert chunks[-1][2] == 'AGENT_AWAITING_CONFIRMATION'
    else:
        reply, mode = orch._process_core(text)
        assert mode == 'AGENT_AWAITING_CONFIRMATION'
    assert orch._reply_lang == 'en'
    assert orch._pending_action['type'] == 'create_reminder'
    assert orch._pending_action['args'] == {
        'title': title, 'due_iso': datetime(
            2026, 11, day, hour, minute, tzinfo=LONDON).isoformat(),
    }
    assert ('assumed' in reply) == bool(assumed)
    if assumed:
        assert f'I assumed {assumed}' in reply
    orch.engine_analytical.chat_with_tools.assert_not_called()
    orch.engine_analytical.chat.assert_not_called()


@pytest.mark.parametrize('text,title,day,hour', [
    ('schedule a meeting with the team tomorrow at 10', 'meeting with the team', 19, 10),
    # Content-first requires the calendar keyword at the end.
    ('add lunch with Ana tomorrow at 1pm to my calendar', 'lunch with Ana', 19, 13),
    ('schedule an appointment tomorrow at 9am', 'appointment', 19, 9),
    ('schedule the review today at 6pm', 'review', 18, 18),
    ('schedule a review on Friday at 10am', 'review', 20, 10),
    ('marca uma reunião com o time na sexta às 10h', 'reunião com o time', 20, 10),
    ('agenda dentista quinta às 15h', 'dentista', 19, 15),
    ('adicione no calendário a reunião amanhã às 10h', 'a reunião', 19, 10),
])
def test_event_routes(orch, text, title, day, hour):
    reply, mode = orch._process_core(text)
    assert mode == 'AGENT_AWAITING_CONFIRMATION'
    assert orch._pending_action['type'] == 'create_event'
    assert orch._pending_action['args'] == {
        'summary': title,
        'start_iso': datetime(2026, 11, day, hour, tzinfo=LONDON).isoformat(),
        'end_iso': datetime(2026, 11, day, hour + 1, tzinfo=LONDON).isoformat(),
    }
    orch.engine_analytical.chat_with_tools.assert_not_called()


def test_dst(orch, monkeypatch):
    now = datetime(2026, 10, 24, 14, 5, tzinfo=LONDON)
    monkeypatch.setattr('src.core.dispatch.registry.local_now', lambda: now)
    reply, mode = orch._process_core('remind me tomorrow at 9 to X')
    assert mode == 'AGENT_AWAITING_CONFIRMATION'
    assert orch._pending_action['args'] == {'title': 'X', 'due_iso': '2026-10-25T09:00:00+00:00'}
    assert 'Sun 25/10 09:00 (GMT)' in reply


def test_pt_tomorrow_body_and_existing_trigger_fallback(orch):
    # Task 172 pins this exact trigger to the model fallback. Its body
    # reader still resolves PT tomorrow, without broadening that trigger.
    assert REMINDER_TRIGGER_RE.match('me lembra amanhã às 9h de pagar a conta') is None
    orch._handle_reminder_regex('pagar a conta amanhã às 9h', NOW)
    assert orch._pending_action['args'] == {
        'title': 'pagar a conta', 'due_iso': '2026-11-19T09:00:00+00:00'}
    orch._process_core('me lembra de pagar a conta amanhã às 9h')
    assert orch._pending_action['args'] == {
        'title': 'pagar a conta', 'due_iso': '2026-11-19T09:00:00+00:00'}


@pytest.mark.parametrize('body', [
    'today or tomorrow at 9 to X', 'tomorrow at 9 and at 10 to X',
    'tomorrow at 25:00 to X', 'tomorrow at 13pm to X',
])
def test_ambiguous_or_invalid_falls_through(orch, body):
    assert orch._handle_reminder_regex(body, NOW) is None
    assert orch._pending_action is None
    orch._process_core('remind me ' + body)
    assert orch._pending_action is None
    orch.engine_analytical.chat_with_tools.assert_called_once()


@pytest.mark.parametrize('body', ['tomorrow at 9 to X', 'today at 6pm to X', 'at 8pm to X'])
def test_trigger_keeps_whole_time(body):
    assert REMINDER_TRIGGER_RE.match('remind me ' + body)['body'] == body


@pytest.mark.parametrize('lang,expected', [('en', 'Thu'), ('pt', 'qui')])
def test_weekday_preview(orch, lang, expected):
    orch._reply_lang = lang
    iso = '2026-11-19T09:00:00+00:00'
    assert orch._format_iso_for_display(iso, lang) == f'{expected} 19/11 09:00 (GMT)'
    assert orch._format_iso_for_display(iso) == 'qui 19/11 09:00 (GMT)'
    reply = orch._human_confirmation_prompt({
        'type': 'create_reminder', 'args': {'title': 'X', 'due_iso': iso}})
    assert f'{expected} 19/11 09:00 (GMT)' in reply


@pytest.mark.parametrize('text,reply', [
    ('thanks!', "You're welcome!"), ('thank you', "You're welcome!"),
    ('cheers', "You're welcome!"), ('thx', "You're welcome!"), ('ty', "You're welcome!"),
    ('obrigado', 'De nada!'), ('obrigada', 'De nada!'), ('obg', 'De nada!'),
    ('brigado', 'De nada!'), ('valeu', 'Até mais!'), ('vlw', 'Até mais!'),
    ('hey', 'Hi! How can I help you?'),
])
def test_reflex_language_and_no_generic_offer(orch, text, reply):
    assert reflex_layer.try_respond(text) == reply
    assert 'Posso ajudar com mais alguma coisa' not in reply
    assert 'anything else' not in reply
    assert orch._process_core(text) == (reply, 'REFLEX')
    chunks = list(orch.process_stream(text))
    assert chunks[-1][0:3] == (reply, True, 'REFLEX')


@pytest.mark.parametrize('text', ['oi', 'e aí'])
def test_pt_greeting_unchanged(text):
    assert reflex_layer.try_respond(text) == 'Oi! Em que posso ajudar?'


@pytest.mark.parametrize('lang,event,body,title,day,hour,assumed', [
    ('pt', False, 'comprar 2 pães amanhã', 'comprar 2 pães', 19, 9, '09:00'),
    ('pt', False, 'comprar 2 pães amanhã às 9h', 'comprar 2 pães', 19, 9, None),
    ('pt', False, 'tomar 1 comprimido às 8h', 'tomar 1 comprimido', 18, 8, None),
    ('pt', True, 'reunião com 5 pessoas amanhã às 10h', 'reunião com 5 pessoas', 19, 10, None),
    ('pt', False, 'estudar 10 páginas hoje à noite', 'estudar 10 páginas', 18, 20, '20:00'),
    ('pt', False, 'estudar 10 páginas hoje de noite', 'estudar 10 páginas', 18, 20, '20:00'),
    ('pt', False, 'estudar 10 páginas à noite hoje', 'estudar 10 páginas', 18, 20, '20:00'),
    ('pt', False, 'estudar 10 páginas hoje à noite às 21h', 'estudar 10 páginas', 18, 21, None),
    ('pt', True, 'reunião com 5 pessoas hoje de noite', 'reunião com 5 pessoas', 18, 20, '20:00'),
    ('en', False, 'buy 2 apples tomorrow', 'buy 2 apples', 19, 9, '09:00'),
    ('en', False, 'take 1 pill at 8am', 'take 1 pill', 18, 8, None),
    ('en', True, 'meeting with 5 people tomorrow at 10', 'meeting with 5 people', 19, 10, None),
    ('pt', False, 'comprar 2 pães na sexta', 'comprar 2 pães', 20, 9, '09:00'),
    ('pt', False, 'comprar 2 pães na sexta às 9h', 'comprar 2 pães', 20, 9, None),
    ('en', False, 'buy 2 apples on Friday', 'buy 2 apples', 20, 9, '09:00'),
    ('en', True, 'meeting with 5 people on Friday at 10', 'meeting with 5 people', 20, 10, None),
    ('pt', False, 'pagar as 2 contas amanhã', 'pagar as 2 contas', 19, 9, '09:00'),
    ('pt', False, 'levar as 3 crianças na sexta', 'levar as 3 crianças', 20, 9, '09:00'),
    ('pt', False, 'dar a 2 amigos amanhã às 9h', 'dar a 2 amigos', 19, 9, None),
    ('pt', False, 'pagar as contas as 9 amanhã', 'pagar as contas', 19, 9, None),
])
def test_quantities_stay_in_titles(orch, lang, event, body, title, day, hour, assumed):
    orch._reply_lang = lang
    handler = orch._handle_calendar_regex if event else orch._handle_reminder_regex
    reply, mode = handler(body, NOW)
    assert mode == 'AGENT_AWAITING_CONFIRMATION'
    due = datetime(2026, 11, day, hour, tzinfo=LONDON).isoformat()
    if event:
        assert orch._pending_action['type'] == 'create_event'
        assert orch._pending_action['args'] == {
            'summary': title, 'start_iso': due,
            'end_iso': datetime(2026, 11, day, hour + 1, tzinfo=LONDON).isoformat(),
        }
    else:
        assert orch._pending_action['type'] == 'create_reminder'
        assert orch._pending_action['args'] == {'title': title, 'due_iso': due}
    note = 'assumi' if lang == 'pt' else 'assumed'
    assert (note in reply) == bool(assumed)
    if assumed:
        assert f'{note} {assumed}' in reply


@pytest.mark.parametrize('expr,hour,minute', [
    ('às 9', 9, 0), ('as 9', 9, 0), ('à 9', 9, 0), ('a 9', 9, 0), ('at 9', 9, 0),
    ('9h', 9, 0), ('9h30', 9, 30), ('9:30', 9, 30),
    ('9am', 9, 0), ('9 am', 9, 0), ('9a.m.', 9, 0), ('9 a.m.', 9, 0),
    ('9pm', 21, 0), ('9 pm', 21, 0), ('9p.m.', 21, 0), ('9 p.m.', 21, 0),
    ('9 hora', 9, 0), ('9 horas', 9, 0),
    ('2 da tarde', 14, 0),  # Task 168's explicit PT period is also a marker.
])
def test_marked_clocks_with_title_quantities(orch, expr, hour, minute):
    parsed = orch._scheduling_body(f'comprar 2 pães {expr}', NOW)
    assert parsed[:3] == ('comprar 2 pães', datetime(
        2026, 11, 18, hour, minute, tzinfo=LONDON).isoformat(), None)


@pytest.mark.parametrize('body', [
    'comprar 2 pães', 'comprar 2 pães 10', 'buy 2 apples', 'buy 2 apples 10',
    'estudar 10 páginas à noite',
])
def test_unmarked_quantities_are_not_clocks(orch, body):
    assert orch._scheduling_body(body, NOW)[:3] == (body, None, None)


@pytest.mark.parametrize('event', [False, True])
@pytest.mark.parametrize('clock_expr,hour,minute', [('', 12, 30), (' às 9h', 9, 0)])
def test_weekday_model_times_ignore_title_quantities(orch, event, clock_expr, hour, minute):
    field = 'start_iso' if event else 'due_iso'
    args = {field: '2026-11-18T12:30:00+00:00'}
    result = orch._weekday_tool_times(
        'create_event' if event else 'create_reminder', args,
        'me lembra de comprar 2 pães na sexta' + clock_expr, NOW)
    assert result[field] == datetime(2026, 11, 20, hour, minute, tzinfo=LONDON).isoformat()
    if event:
        assert result['end_iso'] == datetime(
            2026, 11, 20, hour + 1, minute, tzinfo=LONDON).isoformat()
    assert args == {field: '2026-11-18T12:30:00+00:00'}


@pytest.mark.parametrize('body,title,day', [
    ('as 9 de pagar a conta', 'pagar a conta', 18),
    ('pagar as contas as 9.', 'pagar as contas', 18),
    ('pagar as contas as 9, amanhã', 'pagar as contas', 19),
    ('pagar as contas as 9 na sexta', 'pagar as contas', 20),
])
def test_unaccented_clock_with_temporal_or_connector_boundary(orch, body, title, day):
    parsed = orch._scheduling_body(body, NOW)
    assert parsed[:3] == (title, datetime(
        2026, 11, day, 9, tzinfo=LONDON).isoformat(), None)


@pytest.mark.parametrize('prefix', ['a', 'as'])
@pytest.mark.parametrize('expr,hour,minute', [
    ('9h', 9, 0), ('9:30', 9, 30), ('9am', 9, 0), ('9 am', 9, 0),
    ('9a.m.', 9, 0), ('9 horas', 9, 0), ('9 da manhã', 9, 0),
])
def test_unaccented_clock_with_explicit_suffix(orch, prefix, expr, hour, minute):
    parsed = orch._scheduling_body(f'{prefix} {expr} de pagar as 2 contas', NOW)
    assert parsed[:3] == ('pagar as 2 contas', datetime(
        2026, 11, 18, hour, minute, tzinfo=LONDON).isoformat(), None)


def test_clock_before_title_keeps_existing_trigger_gate(orch):
    # The exact 'me lembra as 9' form does not pass the existing intent gate.
    assert REMINDER_TRIGGER_RE.match('me lembra as 9 de pagar a conta') is None
    text = 'me lembre as 9 de pagar a conta'
    assert REMINDER_TRIGGER_RE.match(text)['body'] == 'as 9 de pagar a conta'
    reply, mode = orch._process_core(text)
    assert mode == 'AGENT_AWAITING_CONFIRMATION'
    assert orch._pending_action['args'] == {
        'title': 'pagar a conta', 'due_iso': '2026-11-18T09:00:00+00:00'}
    assert 'assumi' not in reply
    orch.engine_analytical.chat_with_tools.assert_not_called()


def test_multiple_unaccented_clocks_still_refuse(orch):
    assert orch._scheduling_body('pagar as contas as 9 e as 10 amanhã', NOW) is None
