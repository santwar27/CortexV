"""Natural reminder requests through the UI stream and voice/CLI entry points."""
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pytest

from src.core import clock
from src.core.dispatch.heuristics import REAL_TOOL_HINT_RE, TOOL_HINT_RE
from src.core.dispatch.reminders import NATURAL_REMINDER_TRIGGER_RE
from tests.test_dispatch_parity import _build_real_orch


LONDON = ZoneInfo('Europe/London')


@pytest.fixture(params=[(26, 27), (28, 4)], ids=['Thursday', 'Saturday'])
def calendar(request, monkeypatch):
    today, friday = request.param
    now = datetime(2026, 11, today, 10, 15, tzinfo=LONDON)
    monkeypatch.setattr(clock, 'local_zone', lambda: LONDON)
    for module in ('dispatch.registry', 'staging_mixin', 'orchestrator'):
        monkeypatch.setattr(f'src.core.{module}.local_now', lambda: now)
    return {
        'today': now,
        'tomorrow': now + timedelta(days=1),
        'friday': now.replace(month=11 if today == 26 else 12, day=friday),
    }


@pytest.fixture(params=['process', 'stream'])
def turn(request, tmp_path, monkeypatch, calendar):
    orch = _build_real_orch(tmp_path)
    orch.background = False
    monkeypatch.setattr(orch, '_needs_realtime', lambda text: False)
    orch.engine_analytical.chat_stream.side_effect = lambda *a, **kw: iter(['resposta'])

    def ask(text):
        if request.param == 'process':
            return orch.process(text)
        frames = list(orch.process_stream(text))
        assert frames[-1][1] is True
        return ''.join(frame[0] for frame in frames), frames[-1][2]

    return orch, ask


@pytest.mark.parametrize('text,title,day,hour,minute,assumption', [
    ('me avisa às 18h pra tirar a roupa da máquina', 'tirar a roupa da máquina',
     'today', 18, 0, None),
    ('me avisa daqui a 30 minutos pra olhar o forno', 'olhar o forno',
     'today', 10, 45, None),
    ('não me deixa esquecer de pagar a conta de luz amanhã', 'pagar a conta de luz',
     'tomorrow', 9, 0, 'assumi 09:00'),
    ('me cutuca amanhã às 9h pra conferir a encomenda', 'conferir a encomenda',
     'tomorrow', 9, 0, None),
    ('vou na academia amanhã cedo, me avisa', 'ir na academia',
     'tomorrow', 7, 0, 'assumi 07:00'),
    ('vou na academia amanhã cedo me avisa', 'ir na academia',
     'tomorrow', 7, 0, 'assumi 07:00'),
    ('amanhã preciso ligar pro banco, não me deixa esquecer', 'ligar pro banco',
     'tomorrow', 9, 0, 'assumi 09:00'),
    ('amanhã preciso ligar pro banco não me deixa esquecer', 'ligar pro banco',
     'tomorrow', 9, 0, 'assumi 09:00'),
    ('tenho prova na sexta, me avisa', 'prova', 'friday', 9, 0, 'assumi 09:00'),
    ('sexta cedo tenho prova me lembra', 'prova', 'friday', 7, 0, 'assumi 07:00'),
    ('amanhã bem cedinho preciso regar as plantas me avisa', 'regar as plantas',
     'tomorrow', 7, 0, 'assumi 07:00'),
    ('amanhã às 10h preciso ligar pro banco me lembra', 'ligar pro banco',
     'tomorrow', 10, 0, None),
    ('preciso comprar pão amanhã, me lembra', 'comprar pão',
     'tomorrow', 9, 0, 'assumi 09:00'),
    ('buscar a encomenda amanhã, me avisa', 'buscar a encomenda',
     'tomorrow', 9, 0, 'assumi 09:00'),
    ("tomorrow I need to send the report, don't let me forget", 'send the report',
     'tomorrow', 9, 0, 'I assumed 09:00'),
    ('I have to water the plants tomorrow remind me', 'water the plants',
     'tomorrow', 9, 0, 'I assumed 09:00'),
    ('don’t let me forget to water the plants tomorrow', 'water the plants',
     'tomorrow', 9, 0, 'I assumed 09:00'),
    ('sexta tenho reunião às 15h, me avisa uma hora antes', 'reunião',
     'friday', 14, 0, None),
    ('sexta tenho reunião às 15h me avisa 30 minutos antes', 'reunião',
     'friday', 14, 30, None),
    ('sexta tenho reunião às 15h, me avisa 30 minutos antes disso', 'reunião',
     'friday', 14, 30, None),
    ('amanhã tenho reunião às 00h, me avisa 30 minutos antes', 'reunião',
     'today', 23, 30, None),
    ('vou na academia amanhã cedo às 8h, me avisa', 'ir na academia',
     'tomorrow', 8, 0, None),
    ('me avisa quando der 18h pra eu sair', 'sair', 'today', 18, 0, None),
    # Reviewer additions: "do/da" after "esquecer", and tonight's 20:00.
    ('não me deixa esquecer do aniversário da Ana amanhã', 'aniversário da Ana',
     'tomorrow', 9, 0, 'assumi 09:00'),
    ('hoje à noite tenho que tirar o lixo me avisa', 'tirar o lixo',
     'today', 20, 0, 'assumi 20:00'),
])
def test_stages_a_reminder(turn, calendar, text, title, day, hour, minute, assumption):
    orch, ask = turn
    reply, mode = ask(text)
    due = calendar[day].replace(hour=hour, minute=minute)
    assert mode == 'AGENT_AWAITING_CONFIRMATION', reply
    assert orch._pending_action['type'] == 'create_reminder'
    assert orch._pending_action['args'] == {'title': title, 'due_iso': due.isoformat()}
    if assumption:
        assert assumption in reply
    else:
        assert 'assumi' not in reply and 'assumed' not in reply
    orch.engine_analytical.chat_with_tools.assert_not_called()
    orch.engine_analytical.chat_stream.assert_not_called()
    orch.engine_analytical.chat.assert_not_called()


@pytest.mark.parametrize('text', [
    'me avisa pra ligar pro banco',
    'preciso regar as plantas, me lembra',
    'tenho prova na sexta, me avisa uma hora antes',
    'sexta tenho reunião às 15h, me avisa 0 minutos antes',
    'sexta tenho reunião às 15h, me avisa 30 minutos e 5 antes',
    'tenho uma prova de 2 horas na sexta, me avisa 30 minutos antes',
])
def test_asks_for_missing_timing(turn, text):
    orch, ask = turn
    reply, mode = ask(text)
    assert mode == 'REMINDER_CLARIFY'
    assert reply.endswith('?')
    assert orch._pending_action is None
    orch.engine_analytical.chat_with_tools.assert_not_called()


def test_legacy_no_time_still_previews_an_undated_reminder(turn):
    orch, ask = turn
    reply, mode = ask('me lembra de ligar pro banco')
    assert mode == 'AGENT_AWAITING_CONFIRMATION'
    assert 'sem data definida' in reply
    assert orch._pending_action['args'] == {'title': 'ligar pro banco', 'due_iso': None}


@pytest.mark.parametrize('text', [
    'me avisa daqui a pouco pra olhar o forno',
    'me cutuca depois do almoço pra regar as plantas',
    'vou na academia amanhã à tarde, me avisa',
    'me avisa às 25h pra olhar o forno',
    'me avisa em 0 horas pra sair',
    'não me deixa esquecer de regar as plantas na hora do almoço',
    'me cutuca depois pra eu estudar',
    # Reviewer additions: a bare period has no hour the code can trust.
    'me avisa amanhã de manhã pra regar as plantas',
    'preciso estudar cálculo amanhã de tarde me avisa',
    'amanhã à noite preciso ligar pra Ana, me avisa',
])
def test_unresolved_time_gets_a_reminder_tool(turn, text):
    orch, ask = turn
    assert TOOL_HINT_RE.search(text) and REAL_TOOL_HINT_RE.search(text)
    assert ask(text)[1] == 'OFFLINE'
    assert orch._pending_action is None
    orch.engine_analytical.chat_with_tools.assert_called_once()
    specs = orch.engine_analytical.chat_with_tools.call_args.args[1]
    assert any(spec['function']['name'] == 'create_reminder' for spec in specs)


@pytest.mark.parametrize('text', [
    'meu amigo sempre me avisa quando vai chegar atrasado',
    'me avisa se eu estiver falando besteira: a Terra é plana?',
    'me avisa quando você terminar',
    'ela não me deixa esquecer o passado',
    'não me deixa esquecer que eu te amo, Cortex',
    'não me deixa esquecer de que eu te amo',
    'me avisa se eu estiver errado',
    'me avisa se receber mensagem',
    'me cutuca quando estiver pronto',
    'vou ver quando meu amigo me avisa',
    'amanhã vou ver quando meu amigo me avisa',
    'vou na academia amanhã e minha mãe me avisa',
    'meu amigo amanhã sempre me avisa',
    'preciso pagar amanhã não me avisa',
    'preciso ligar amanhã, ela não me deixa esquecer',
    'eu tenho certeza que ela não me deixa esquecer',
    'I hope you don’t let me forget',
    '"me avisa amanhã pra regar as plantas"',
])
def test_chat_controls_get_no_tool_hint(turn, text):
    orch, ask = turn
    assert not NATURAL_REMINDER_TRIGGER_RE.match(text)
    assert not TOOL_HINT_RE.search(text)
    assert not REAL_TOOL_HINT_RE.search(text)
    assert ask(text) == ('resposta', 'OFFLINE')
    assert orch._pending_action is None
    orch.engine_analytical.chat_with_tools.assert_not_called()


# Reviewer: the new shapes only ADD tool hints. A conditional question
# whose other words already earned the tools keeps them, as before 194.
@pytest.mark.parametrize('text', [
    'me avisa se tem reunião amanhã',
    'me avisa se tem algum arquivo sobre física nas minhas notas',
    'me avisa se tem lembrete pra hoje',
    'me avisa quando chegar um email',
])
def test_conditional_questions_keep_their_tool_hints(text):
    assert not NATURAL_REMINDER_TRIGGER_RE.match(text)
    assert TOOL_HINT_RE.search(text)
    assert REAL_TOOL_HINT_RE.search(text)


def test_forget_opening_is_not_a_no_to_the_pending_preview(turn, calendar):
    orch, ask = turn
    assert ask('me avisa às 18h pra tirar a roupa da máquina')[1] == 'AGENT_AWAITING_CONFIRMATION'
    reply, mode = ask('não me deixa esquecer de pagar a conta de luz amanhã')
    assert mode == 'AGENT_AWAITING_CONFIRMATION', reply
    assert orch._pending_action['args']['title'] == 'pagar a conta de luz'


def test_plain_no_still_cancels_the_pending_preview(turn):
    orch, ask = turn
    assert ask('me avisa às 18h pra tirar a roupa da máquina')[1] == 'AGENT_AWAITING_CONFIRMATION'
    assert ask('não')[1] == 'AGENT_ACTION_CANCELLED'
    assert orch._pending_action is None
