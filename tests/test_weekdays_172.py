"""Weekdays are user facts; code computes their dates (172)."""
from datetime import date, datetime, timedelta
from unittest.mock import Mock
from zoneinfo import ZoneInfo

import pytest

from src.core import clock
from src.core.clock import parse_weekday

LONDON = ZoneInfo('Europe/London')
NOW = datetime(2026, 11, 17, 21, tzinfo=LONDON)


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


@pytest.mark.parametrize('expression,day', [
    ('na segunda', 23), ('no domingo', 22), ('sexta', 20), ('terça', 24),
    ('terça hoje às 22h', 17), ('na segunda-feira', 23), ('SEGUNDA-FEIRA', 23),
    ('nesta terça', 24), ('neste sábado', 21), ('esta quarta', 18),
    ('este domingo', 22), ('próxima sexta', 20), ('na próxima segunda', 23),
    ('sexta que vem', 20), ('na segunda que vem', 23), ('terca-feira', 24),
    ('sabado', 21), ('quinta às 15h', 19), ('on Monday', 23),
    ('this Tuesday', 24), ('next Friday', 20), ('WEDNESDAY', 18),
    ('Thursday', 19), ('Saturday', 21), ('Sunday', 22), ('Tuesday today at 10pm', 17),
])
def test_parser_dates_and_spans(expression, day):
    result = parse_weekday(expression, NOW)
    assert result is not None
    assert result.date == date(2026, 11, day)
    # The clock clause is not part of the matched weekday phrase.
    weekday_phrase = expression.split(' às ')[0].split(' hoje')[0].split(' today')[0]
    assert expression[slice(*result.span)] == weekday_phrase


@pytest.mark.parametrize('text', [
    'sexta-feira 13 foi um filme', 'segunda vez', 'a segunda opção',
    'domingo passado', 'terça ou quarta', 'every Monday', 'toda segunda',
    "Friday's report", 'segunda', 'segunda às 9h', 'na segunda reunião',
    'na segunda feira', 'last Friday', 'toda segunda-feira', 'each Tuesday',
    'sexta e toda segunda', 'na segunda opção', 'Sunday’s report',
])
def test_parser_refusals(text):
    assert parse_weekday(text, NOW) is None


@pytest.mark.parametrize('text', ['segunda vez', 'a segunda opção', 'segunda às 9h',
                                  'na segunda reunião'])
def test_no_ordinal_reminder_gate(text):
    from src.core.dispatch.reminders import REMINDER_TRIGGER_RE
    assert REMINDER_TRIGGER_RE.match('me lembra ' + text) is None
    assert parse_weekday(text, NOW) is None


@pytest.mark.parametrize('stream', [False, True])
@pytest.mark.parametrize('text,tool,title,start,end', [
    ('me lembra na segunda às 9h de estudar system design', 'create_reminder',
     'estudar system design', '2026-11-23T09:00:00+00:00', None),
    ('me lembra no domingo de ligar pra minha mãe', 'create_reminder',
     'ligar pra minha mãe', '2026-11-22T09:00:00+00:00', None),
    ('me lembra sexta às 10h de estudar', 'create_reminder',
     'estudar', '2026-11-20T10:00:00+00:00', None),
    ('marca uma reunião com o time na sexta às 10h', 'create_event',
     'reunião com o time', '2026-11-20T10:00:00+00:00', '2026-11-20T11:00:00+00:00'),
    ('agenda dentista quinta às 15h', 'create_event',
     'dentista', '2026-11-19T15:00:00+00:00', '2026-11-19T16:00:00+00:00'),
    ('schedule coffee on Friday at 3pm', 'create_event',
     'coffee', '2026-11-20T15:00:00+00:00', '2026-11-20T16:00:00+00:00'),
    ('agenda café na segunda por meia hora às 9h', 'create_event',
     'café', '2026-11-23T09:00:00+00:00', '2026-11-23T09:30:00+00:00'),
    ('agenda café na segunda', 'create_event', 'café',
     '2026-11-23T09:00:00+00:00', '2026-11-23T10:00:00+00:00'),
])
def test_real_routes(orch, stream, text, tool, title, start, end):
    if stream:
        chunks = list(orch.process_stream(text))
        assert chunks[-1][2] == 'AGENT_AWAITING_CONFIRMATION'
    else:
        assert orch._process_core(text)[1] == 'AGENT_AWAITING_CONFIRMATION'
    pending = orch._pending_action
    assert pending['type'] == tool
    args = pending['args']
    assert args['summary' if end else 'title'] == title
    assert args['start_iso' if end else 'due_iso'] == start
    if end:
        assert args['end_iso'] == end
    orch.engine_analytical.chat_with_tools.assert_not_called()
    orch.engine_analytical.chat.assert_not_called()


def test_arbiter_only_observes(orch, monkeypatch):
    audit = Mock()
    monkeypatch.setattr('src.core.orchestrator.audit.log', audit)
    orch._arbiter_shadow = True
    orch._process_core('me lembra na segunda às 9h de estudar')
    assert orch._pending_action['type'] == 'create_reminder'
    classifications = [c for c in audit.call_args_list if c.args[1:3] == ('arbiter', 'classify')]
    assert len(classifications) == 1
    assert classifications[0].kwargs['payload']['reason'] == 'recall_verb'


def test_tomorrow_also_matches_shadow_recall():
    from src.core.arbiter import arbiter
    from src.core.dispatch.reminders import REMINDER_TRIGGER_RE
    text = 'me lembra amanhã às 9h de pagar a conta'
    assert arbiter.classify(text).reason == 'recall_verb'
    # In this checkout this exact form uses the model fallback; 'amanhã'
    # is recognised by the body/date parser, not this trigger alternative.
    assert REMINDER_TRIGGER_RE.match(text) is None


def normalisation_events(audit):
    return [c for c in audit.call_args_list if c.args[2] == 'schedule_times_normalised']


@pytest.mark.parametrize('tool', ['create_event', 'create_reminder'])
@pytest.mark.parametrize('text,hour', [('na sexta às 10h', 10), ('on Friday at 3pm', 15), ('na sexta', 12)])
def test_model_overwrite(orch, monkeypatch, tool, text, hour):
    audit = Mock()
    monkeypatch.setattr('src.core.staging_mixin.audit.log', audit)
    orch.remember_emails_in(text)
    old = '2026-11-17T12:30:00+00:00'
    args = ({'summary': 'coffee', 'start_iso': old, 'end_iso': '2026-11-17T13:30:00+00:00'}
            if tool == 'create_event' else {'title': 'coffee', 'due_iso': old})
    original = dict(args)
    orch._execute_tool(tool, args)
    result = orch._pending_action['args']
    minute = 30 if text == 'na sexta' else 0
    start = datetime(2026, 11, 20, hour, minute, tzinfo=LONDON)
    assert result['start_iso' if tool == 'create_event' else 'due_iso'] == start.isoformat()
    if tool == 'create_event':
        assert result['end_iso'] == (start + timedelta(hours=1)).isoformat()
    assert args == original
    events = normalisation_events(audit)
    assert len(events) == 1
    assert events[0].kwargs['payload'] == {
        'tool': tool, 'fields': sorted(k for k in result if result[k] != args[k])}


@pytest.mark.parametrize('text', ['na terça ou quarta às 10h', 'every Monday', 'toda segunda', "Friday's report"])
@pytest.mark.parametrize('tool', ['create_event', 'create_reminder'])
def test_model_refusals_untouched(orch, monkeypatch, text, tool):
    audit = Mock()
    monkeypatch.setattr('src.core.staging_mixin.audit.log', audit)
    orch.remember_emails_in(text)
    args = ({'title': 'coffee', 'due_iso': '2026-11-17T10:00:00+00:00'}
            if tool == 'create_reminder' else {'summary': 'coffee',
                'start_iso': '2026-11-17T10:00:00+00:00', 'end_iso': '2026-11-17T11:00:00+00:00'})
    orch._execute_tool(tool, args)
    assert orch._pending_action['args'] == args
    assert not normalisation_events(audit)


def test_dst_both_paths(orch, monkeypatch):
    now = datetime(2026, 10, 21, 21, tzinfo=LONDON)
    assert parse_weekday('na segunda às 9h', now).date == date(2026, 10, 26)
    orch._handle_calendar_regex('coffee na segunda às 9h', now)
    assert orch._pending_action['args']['start_iso'] == '2026-10-26T09:00:00+00:00'
    assert orch._pending_action['args']['end_iso'] == '2026-10-26T10:00:00+00:00'
    orch._handle_reminder_regex('coffee na segunda às 9h', now)
    assert orch._pending_action['args']['due_iso'] == '2026-10-26T09:00:00+00:00'
    monkeypatch.setattr('src.core.staging_mixin.local_now', lambda: now)
    orch.remember_emails_in('na segunda às 9h')
    orch._execute_tool('create_event', {'summary': 'coffee',
                                     'start_iso': '2026-10-21T09:00:00+01:00'})
    assert orch._pending_action['args']['start_iso'] == '2026-10-26T09:00:00+00:00'
    orch._execute_tool('create_reminder', {'title': 'coffee',
                                        'due_iso': '2026-10-21T09:00:00+01:00'})
    assert orch._pending_action['args']['due_iso'] == '2026-10-26T09:00:00+00:00'


def test_plan_scoped_dates_and_preview(orch, monkeypatch):
    from src.core.planner import Plan, Step
    plan = Plan('study', [
        Step('p1', 'create_reminder', {'title': 'study', 'due_iso': '2026-11-24T09:00:00+00:00'},
             descricao='Estudar na segunda'),
        Step('p2', 'create_reminder', {'title': 'unlabelled', 'due_iso': '2026-11-24T09:00:00+00:00'}),
        Step('p3', 'create_event', {'summary': 'review na sexta', 'start_iso': '2026-11-17T08:00:00+00:00'},
             descricao='review'),
        Step('p4', 'create_reminder', {'title': 'unmatched no domingo', 'due_iso': '2026-11-24T09:00:00+00:00'}),
    ])
    monkeypatch.setattr('src.core.orchestrator._planner.decompose', lambda *a, **kw: plan)
    reply, mode = orch._handle_planner_request('me lembra na segunda às 9h de estudar e cria revisão na sexta às 10h')
    steps = orch._pending_action['args']['passos']
    assert steps[0]['args']['due_iso'] == '2026-11-23T09:00:00+00:00'
    assert steps[1]['args'] == plan.passos[1].args
    assert steps[2]['args']['start_iso'] == '2026-11-20T10:00:00+00:00'
    assert steps[3]['args'] == plan.passos[3].args
    assert '2026-11-23' in reply
    assert mode == 'AGENT_AWAITING_CONFIRMATION'
    assert plan.passos[0].args['due_iso'].startswith('2026-11-24')


def test_plan_recurrence_and_ambiguous_steps_untouched(orch, monkeypatch):
    from src.core.planner import Plan, Step
    args = {'title': 'study', 'due_iso': '2026-11-24T09:00:00+00:00'}
    plan = Plan('study', [Step('p1', 'create_reminder', args, descricao='Estudar toda segunda'),
                          Step('p2', 'create_reminder', args, descricao='terça ou quarta')])
    monkeypatch.setattr('src.core.orchestrator._planner.decompose', lambda *a, **kw: plan)
    orch._handle_planner_request('me lembra de estudar toda segunda às 9h e terça ou quarta às 10h')
    assert all(s['args'] == args for s in orch._pending_action['args']['passos'])


def test_plan_clock_after_task_title(orch, monkeypatch):
    from src.core.planner import Plan, Step
    plan = Plan('study', [Step('p1', 'create_reminder',
        {'title': 'study', 'due_iso': '2026-11-24T14:00:00+00:00'}, descricao='Estudar na segunda')])
    monkeypatch.setattr('src.core.orchestrator._planner.decompose', lambda *a, **kw: plan)
    orch._handle_planner_request('me lembra na segunda de estudar às 9h')
    assert orch._pending_action['args']['passos'][0]['args']['due_iso'] == '2026-11-23T09:00:00+00:00'
