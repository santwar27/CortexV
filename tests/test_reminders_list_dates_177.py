"""Reminder reads and scheduling dates come from code, never chat memory (177)."""
from datetime import date, datetime
from unittest.mock import Mock
from zoneinfo import ZoneInfo

import pytest

from src.core import clock
from src.core.clock import (
    has_date_expression, has_other_time_expression, parse_date_expression,
    parse_relative_times,
)
from src.integrations.reminders_client import RemindersUnavailable

LONDON = ZoneInfo('Europe/London')
NOW = datetime(2026, 11, 18, 14, 5, tzinfo=LONDON)


@pytest.fixture(autouse=True)
def frozen_clock(monkeypatch):
    monkeypatch.setattr(clock, 'local_zone', lambda: LONDON)
    monkeypatch.setattr(clock, 'local_now', lambda: NOW)
    for module in ('dispatch.registry', 'staging_mixin', 'orchestrator'):
        monkeypatch.setattr(f'src.core.{module}.local_now', lambda: NOW)
    # A missed stub must fail before reaching AppleScript.
    monkeypatch.setattr('src.integrations.reminders_client._run',
                        Mock(side_effect=AssertionError('AppleScript is forbidden')))


@pytest.fixture
def orch(tmp_path):
    from tests.test_dispatch_parity import _build_real_orch
    o = _build_real_orch(tmp_path)
    o._PENDING_ACTION_FILE = str(tmp_path / 'pending.json')
    o.background = False
    return o


def no_model(orch):
    for engine in (orch.engine_analytical, orch.engine_creative):
        engine.chat.assert_not_called()
        engine.chat_with_tools.assert_not_called()
        engine.chat_stream.assert_not_called()


LIST_REQUESTS = [
    'quais meus lembretes', 'quais são meus lembretes', 'quais os meus lembretes',
    'quais são os meus lembretes', 'o que eu tenho de lembrete',
    'o que eu tenho de lembretes', 'tenho lembrete', 'tenho algum lembrete',
    'lista meus lembretes', 'lista os meus lembretes', 'mostra meus lembretes',
    'mostra os meus lembretes', 'meus lembretes',
    'what are my reminders', 'what reminders do I have', 'do I have any reminders',
    'list my reminders', 'show my reminders', 'my reminders',
]


@pytest.mark.parametrize('stream', [False, True])
@pytest.mark.parametrize('question', ['', '?'])
@pytest.mark.parametrize('text', LIST_REQUESTS)
def test_list_real_items_without_model(orch, monkeypatch, stream, question, text):
    items = [{'name': 'Ligar para Ana || "dentista"', 'due_iso': '2026-11-28T09:00:00+00:00'},
             {'name': 'Comprar pão\ne leite', 'due_iso': ''}]
    read = Mock(return_value=items)
    monkeypatch.setattr('src.integrations.reminders_client.list_reminders', read)
    if stream:
        chunks = list(orch.process_stream(text + question))
        reply = ''.join(c[0] for c in chunks)
        assert chunks[-1][2] == 'REMINDER_LIST'
    else:
        reply, mode = orch._process_core(text + question)
        assert mode == 'REMINDER_LIST'
    read.assert_called_once_with(limit=11)
    lang = 'pt' if text in LIST_REQUESTS[:13] else 'en'
    assert orch._reply_lang == lang
    header = 'Seus lembretes pendentes:' if lang == 'pt' else 'Your pending reminders:'
    assert reply == (header + '\n- ' + items[0]['name'] + ' — '
                     + orch._format_iso_for_display(items[0]['due_iso'], lang)
                     + '\n- ' + items[1]['name'])
    assert orch._pending_action is None
    no_model(orch)


@pytest.mark.parametrize('text,empty,error', [
    ('meus lembretes', 'Você não tem lembretes pendentes.', 'Não consegui ler o app Lembretes agora.'),
    ('my reminders', 'You have no pending reminders.', "I couldn't read the Reminders app right now."),
])
@pytest.mark.parametrize('failed', [False, True])
def test_list_empty_and_unavailable(orch, monkeypatch, text, empty, error, failed):
    read = Mock(side_effect=RemindersUnavailable('offline')) if failed else Mock(return_value=[])
    monkeypatch.setattr('src.integrations.reminders_client.list_reminders', read)
    assert orch._process_core(text) == (error if failed else empty, 'REMINDER_LIST')
    assert orch._pending_action is None
    no_model(orch)


@pytest.mark.parametrize('text,note', [
    ('meus lembretes', 'Mostrando 10 lembretes; há mais lembretes pendentes.'),
    ('my reminders', 'Showing 10 reminders; there are more pending reminders.'),
])
def test_list_truncation(orch, monkeypatch, text, note):
    # Deliberately return 12 even though the real client caps at 11.
    monkeypatch.setattr('src.integrations.reminders_client.list_reminders',
                        Mock(return_value=[{'name': f'Item {i}'} for i in range(12)]))
    reply, mode = orch._process_core(text)
    header = 'Seus lembretes pendentes:' if text == 'meus lembretes' else 'Your pending reminders:'
    assert reply.splitlines() == [header] + [f'- Item {i}' for i in range(10)] + [note]
    assert mode == 'REMINDER_LIST'
    no_model(orch)


@pytest.mark.parametrize('text,title', [
    ('me lembra de ver meus lembretes amanhã às 9', 'ver meus lembretes'),
    ('remind me to check my reminders', 'check my reminders'),
    ('cria um lembrete de ver meus lembretes', 'ver meus lembretes'),
])
def test_creation_cannot_be_stolen(orch, monkeypatch, text, title):
    read = Mock(side_effect=AssertionError('creation cannot list'))
    monkeypatch.setattr('src.integrations.reminders_client.list_reminders', read)
    assert orch._process_core(text)[1] == 'AGENT_AWAITING_CONFIRMATION'
    assert orch._pending_action['type'] == 'create_reminder'
    assert orch._pending_action['args']['title'] == title
    read.assert_not_called()
    no_model(orch)


@pytest.mark.parametrize('expression,target', [
    ('dia 28', date(2026, 11, 28)), ('dia 18', date(2026, 11, 18)),
    ('dia 3', date(2026, 12, 3)), ('no dia 03', date(2026, 12, 3)),
    ('dia 31', date(2026, 12, 31)), ('28/11', date(2026, 11, 28)),
    ('28/11/2026', date(2026, 11, 28)), ('3/1', date(2027, 1, 3)),
    ('3 de dezembro', date(2026, 12, 3)), ('dia 3 de dezembro', date(2026, 12, 3)),
    ('no dia 3 de dezembro', date(2026, 12, 3)),
    ('December 3', date(2026, 12, 3)), ('3 December', date(2026, 12, 3)),
    ('the 3rd', date(2026, 12, 3)), ('on the 28th', date(2026, 11, 28)),
    ('semana que vem', date(2026, 11, 23)), ('na semana que vem', date(2026, 11, 23)),
    ('próxima semana', date(2026, 11, 23)), ('next week', date(2026, 11, 23)),
    ('sexta da semana que vem', date(2026, 11, 27)),
    ('na sexta da semana que vem', date(2026, 11, 27)),
    ('Friday next week', date(2026, 11, 27)),
    ('na segunda da semana que vem', date(2026, 11, 23)),
    ('no dia 28/11', date(2026, 11, 28)),
    ('sexta que vem', date(2026, 11, 20)),
    ('sábado dia 28', date(2026, 11, 28)),
])
def test_date_reader_and_spans(expression, target):
    result = parse_date_expression(expression, NOW)
    assert result is not None
    assert result.date == target
    rest = expression
    for left, right in sorted(result.spans, reverse=True):
        rest = rest[:left] + ' ' + rest[right:]
    assert not rest.strip()


NEGATIVES = [
    'dia a dia', 'bom dia', 'o dia todo', '3 dias', '2 vezes por dia',
    'no dia seguinte', 'dia das mães', 'the 3rd time', 'every day',
    'a semana toda', 'semana passada', 'todo dia 5', 'every month on the 3rd',
]
REFUSALS = [
    'dia 28 ou dia 3', '28/11 e 29/11', 'December 3 or December 4',
    'dia 28 amanhã', 'dia 28 hoje', 'December 3 tomorrow', 'December 3 today',
    'dia 28 na sexta', 'December 3 on Friday', '31/02', 'dia 40',
    '3/1/2025', 'next week tomorrow', 'semana que vem hoje',
    'Friday next week ou dia 28', 'every Monday next week',
    'todo sábado dia 28', "Saturday's report dia 28",
]


@pytest.mark.parametrize('text', NEGATIVES + REFUSALS)
def test_reader_refuses_and_ignores_non_dates(text):
    assert parse_date_expression(text, NOW) is None


@pytest.mark.parametrize('text', REFUSALS)
def test_code_route_refuses_dates_instead_of_using_today(orch, text):
    assert orch._scheduling_body('X ' + text, NOW) is None


@pytest.mark.parametrize('stream', [False, True])
@pytest.mark.parametrize('text,title,target,event,assumed', [
    ('me lembra semana que vem de ligar pro dentista', 'ligar pro dentista', '2026-11-23T09:00:00+00:00', False, True),
    ('remind me next week to call the dentist', 'call the dentist', '2026-11-23T09:00:00+00:00', False, True),
    ('me lembra dia 28 de pagar o cartão', 'pagar o cartão', '2026-11-28T09:00:00+00:00', False, True),
    ('me lembra no dia 3 de dezembro de X', 'X', '2026-12-03T09:00:00+00:00', False, True),
    ('remind me on the 28th to X', 'X', '2026-11-28T09:00:00+00:00', False, True),
    ('marca pra mim corte de cabelo dia 28 às 11h', 'corte de cabelo', '2026-11-28T11:00:00+00:00', True, False),
    ('marca para mim corte de cabelo dia 28 às 11h', 'corte de cabelo', '2026-11-28T11:00:00+00:00', True, False),
    ('agenda dentista 3 de dezembro às 15h', 'dentista', '2026-12-03T15:00:00+00:00', True, False),
    ('agenda dentista dia 3', 'dentista', '2026-12-03T09:00:00+00:00', True, True),
    ('agenda pra mim dentista dia 3 às 11h', 'dentista', '2026-12-03T11:00:00+00:00', True, False),
    ('agenda para  mim dentista dia 3 às 11h', 'dentista', '2026-12-03T11:00:00+00:00', True, False),
    ('me lembra na sexta da semana que vem às 10h de X', 'X', '2026-11-27T10:00:00+00:00', False, False),
    ('remind me Friday next week at 9 to X', 'X', '2026-11-27T09:00:00+00:00', False, False),
    ('remind me next week to X', 'X', '2026-11-23T09:00:00+00:00', False, True),
    ('me lembra na segunda da semana que vem de X', 'X', '2026-11-23T09:00:00+00:00', False, True),
])
def test_deterministic_scheduling(orch, text, title, target, event, assumed, stream):
    if stream:
        chunks = list(orch.process_stream(text))
        reply = ''.join(c[0] for c in chunks)
        assert chunks[-1][2] == 'AGENT_AWAITING_CONFIRMATION'
    else:
        reply, mode = orch._process_core(text)
        assert mode == 'AGENT_AWAITING_CONFIRMATION'
    pending = orch._pending_action
    assert pending['type'] == ('create_event' if event else 'create_reminder')
    args = pending['args']
    assert args['summary' if event else 'title'] == title
    assert args['start_iso' if event else 'due_iso'] == target
    if event:
        from datetime import timedelta
        assert args['end_iso'] == (datetime.fromisoformat(target) + timedelta(hours=1)).isoformat()
    assert ('assumi' in reply or 'I assumed' in reply) == assumed
    assert orch._format_iso_for_display(target, orch._reply_lang) in reply
    no_model(orch)


def test_date_dst_both_paths(orch, monkeypatch):
    now = datetime(2026, 10, 20, 14, 5, tzinfo=LONDON)
    monkeypatch.setattr('src.core.dispatch.registry.local_now', lambda: now)
    monkeypatch.setattr('src.core.staging_mixin.local_now', lambda: now)
    reply, _ = orch._process_core('me lembra dia 26 às 9h de X')
    assert orch._pending_action['args'] == {'title': 'X', 'due_iso': '2026-10-26T09:00:00+00:00'}
    assert '(GMT)' in reply
    orch.remember_emails_in('me lembra dia 26 às 9h de X')
    orch._execute_tool('create_reminder', {'title': 'X', 'due_iso': '2026-10-20T12:00:00+01:00'})
    assert orch._pending_action['args']['due_iso'] == '2026-10-26T09:00:00+00:00'


@pytest.mark.parametrize('text,target', [
    ('põe na minha agenda o aniversário da Ana dia 3', '2026-12-03T14:19:00+00:00'),
    ('põe na minha agenda o aniversário da Ana dia 3 às 11h', '2026-12-03T11:00:00+00:00'),
    ('põe na minha agenda o aniversário da Ana dia 3 ou dia 4', None),
    ('põe na minha agenda 31/02', None),
])
def test_model_own_date_and_clock_one_audit(orch, monkeypatch, text, target):
    audit = Mock()
    monkeypatch.setattr('src.core.staging_mixin.audit.log', audit)
    orch.remember_emails_in(text)
    args = {'summary': 'aniversário da Ana', 'start_iso': '2026-12-04T14:19:00+00:00',
            'end_iso': '2026-12-04T15:19:00+00:00'}
    old = dict(args)
    orch._execute_tool('create_event', args)
    result = orch._pending_action['args']
    assert args == old
    events = [c for c in audit.call_args_list if len(c.args) > 2 and c.args[2] == 'schedule_times_normalised']
    if target is None:
        assert result == args
        assert not events
    else:
        assert result['start_iso'] == target
        assert len(events) == 1
        assert events[0].kwargs['payload'] == {'tool': 'create_event', 'fields': ['end_iso', 'start_iso']}


@pytest.mark.parametrize('text,target', [
    ('remind me next week to X', '2026-11-23T12:30:00+00:00'),
    ('remind me Friday next week at 9 to X', '2026-11-27T09:00:00+00:00'),
    ('me lembra dia 28 de X', '2026-11-28T12:30:00+00:00'),
])
def test_model_reminders(orch, text, target):
    orch.remember_emails_in(text)
    orch._execute_tool('create_reminder', {'title': 'X', 'due_iso': '2026-11-18T12:30:00+00:00'})
    assert orch._pending_action['args']['due_iso'] == target


def test_plan_dates_scoped_to_step_words(orch, monkeypatch):
    from src.core.planner import Plan, Step
    args = {'title': 'X', 'due_iso': '2026-12-04T14:19:00+00:00'}
    plan = Plan('schedule', [
        Step('p1', 'create_reminder', args, descricao='X dia 3'),
        Step('p2', 'create_reminder', args, descricao='X'),
        Step('p3', 'create_reminder', args, descricao='Y dia 28'),
        Step('p4', 'create_reminder', args, descricao='Z dia 29'),
        Step('p5', 'create_reminder', args, descricao='X dia 3 ou dia 4'),
    ])
    monkeypatch.setattr('src.core.orchestrator._planner.decompose', lambda *a, **kw: plan)
    orch._handle_planner_request('me lembra dia 3 de X às 11h e dia 28 de Y às 9h')
    steps = orch._pending_action['args']['passos']
    assert steps[0]['args']['due_iso'] == '2026-12-03T11:00:00+00:00'
    assert steps[2]['args']['due_iso'] == '2026-11-28T09:00:00+00:00'
    for index in (1, 3, 4):
        assert steps[index]['args'] == args
    assert args['due_iso'] == '2026-12-04T14:19:00+00:00'


def test_plan_next_week_scoped(orch, monkeypatch):
    from src.core.planner import Plan, Step
    args = {'title': 'X', 'due_iso': '2026-12-04T14:19:00+00:00'}
    plan = Plan('schedule', [Step('p1', 'create_reminder', args, descricao='X next week'),
                             Step('p2', 'create_reminder', args, descricao='Y Friday next week')])
    monkeypatch.setattr('src.core.orchestrator._planner.decompose', lambda *a, **kw: plan)
    orch._handle_planner_request('remind me next week to X and Friday next week at 9 to Y')
    steps = orch._pending_action['args']['passos']
    assert steps[0]['args']['due_iso'] == '2026-11-23T14:19:00+00:00'
    assert steps[1]['args']['due_iso'] == '2026-11-27T09:00:00+00:00'


def test_plan_date_with_agreeing_weekday_is_one_candidate(orch, monkeypatch):
    from src.core.planner import Plan, Step
    args = {'title': 'X', 'due_iso': '2026-12-04T14:19:00+00:00'}
    plan = Plan('schedule', [Step('p1', 'create_reminder', args, descricao='X quinta dia 3')])
    monkeypatch.setattr('src.core.orchestrator._planner.decompose', lambda *a, **kw: plan)
    orch._handle_planner_request('me lembra quinta dia 3 às 9h de X')
    step = orch._pending_action['args']['passos'][0]
    assert step['args']['due_iso'] == '2026-12-03T09:00:00+00:00'


@pytest.mark.parametrize('now', [datetime(2026, 11, day, 14, 5, tzinfo=LONDON) for day in (16, 22)])
def test_next_week_uses_calendar_boundary(now):
    assert parse_date_expression('next week', now).date == date(2026, 11, 23)
    assert parse_date_expression('Friday next week', now).date == date(2026, 11, 27)


@pytest.mark.parametrize('connector', ['do', 'da', 'dos', 'das', 'de', 'of'])
def test_partitive_slash_pairs_are_not_date_cues(connector):
    text = f'1/2 {connector} X'
    assert not has_date_expression(text)
    assert parse_date_expression(text, NOW) is None
    assert clock.parse_date_expressions(text, NOW) == ()
    assert not has_other_time_expression(text, parse_relative_times(text))


@pytest.mark.parametrize('body,title,target,assumed', [
    ('pagar 3/4 do aluguel amanhã', 'pagar 3/4 do aluguel',
     '2026-11-19T09:00:00+00:00', '09:00'),
    ('ler 2/3 do livro amanhã às 20h', 'ler 2/3 do livro',
     '2026-11-19T20:00:00+00:00', None),
    ('finish 1/2 of the report tomorrow', 'finish 1/2 of the report',
     '2026-11-19T09:00:00+00:00', '09:00'),
    ('paguei 1/3 do aluguel, falta o resto dia 28',
     'paguei 1/3 do aluguel, falta o resto', '2026-11-28T09:00:00+00:00', '09:00'),
])
def test_fractions_stay_in_titles(orch, body, title, target, assumed):
    assert orch._scheduling_body(body, NOW)[:3] == (title, target, assumed)


@pytest.mark.parametrize('expression,target', [
    ('28/11', date(2026, 11, 28)), ('3/1', date(2027, 1, 3)),
    ('28/11/2026', date(2026, 11, 28)),
    ('28/11/2026 de X', date(2026, 11, 28)),
])
def test_slash_dates_remain_date_cues(expression, target):
    assert has_date_expression(expression)
    assert parse_date_expression(expression, NOW).date == target
