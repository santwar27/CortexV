"""Task 170: code confirms time conflicts and excludes numeric counts, offline."""
import logging
from datetime import date
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from src.core.studier import NightlyStudier
from src.core.study_time import StudyTime


TODAY = date(2026, 11, 17)
TIME = StudyTime(TODAY, ())
EXPLANATION = "A data ou a afirmação apresentada contradiz as informações disponíveis."
REVIEWER_COMPLAINTS = [
    ("data", "Jannik Sinner sagrou-se campeão do torneio de Wimbledon 2026 ao derrotar "
     "Alexander Zverev na final do Gentlemen's singles.",
     "O evento está sendo apresentado como um fato passado, mas como hoje é 17 de novembro "
     "de 2026, o torneio de julho já ocorreu e não deve ser tratado como uma previsão."),
    ("data", "Jannik Sinner (Itália) venceu Alexander Zverev (Alemanha) na final do "
     "Wimbledon 2026 em 12 de julho de 2026.",
     "A data de 12 de julho de 2026 já passou, portanto o texto deve tratar o evento como "
     "ocorrido no passado e não como uma informação de data futura ou presente."),
    ("data", "A partida final ocorreu no dia 19 de julho de 2026, no MetLife Stadium, "
     "em Nova Jersey, Estados Unidos.",
     "O texto apresenta um evento futuro como se já tivesse ocorrido, visto que a data "
     "de hoje é 17 de novembro de 2026 e a final seria em julho."),
    ("data", "A Apple lançou oficialmente a linha iPhone 18 Pro e iPhone 18 Pro Max em setembro de 2026",
     "O texto apresenta o lançamento como um fato passado, mas as fontes indicam que o evento "
     "ocorreu em setembro de 2026, o que é coerente com a data atual de 17 de novembro de 2026."),
    ("absoluta", "todos os 435 assentos na Câmara dos Representantes e 33 dos 100 assentos "
     "no Senado foram contestados",
     'A afirmação utiliza o termo absoluto "todos" para descrever a contestação de todos os assentos legislativos.'),
]


def reply(rule, quote, explanation=EXPLANATION):
    return f"PROBLEMA | {rule} | {quote} | {explanation}"


def parse(quote, rule="data", explanation=EXPLANATION, study_time=TIME):
    return NightlyStudier._parse_critic_proof(
        reply(rule, quote, explanation), quote, study_time=study_time,
    )


@pytest.fixture
def studier(monkeypatch):
    monkeypatch.setattr("src.core.study_time.local_today", Mock(return_value=TODAY))
    s = NightlyStudier.__new__(NightlyStudier)
    s.engine = SimpleNamespace(model_name="fake")
    return s


@pytest.mark.parametrize("rule,quote,explanation", REVIEWER_COMPLAINTS)
def test_five_reviewer_complaints_are_discarded(
    studier, monkeypatch, caplog, rule, quote, explanation,
):
    assert parse(quote, rule, explanation) == ([], 1, False)
    monkeypatch.setattr("src.core.studier.ollama.generate", Mock(
        return_value={"response": reply(rule, quote, explanation)}))
    audit = Mock()
    monkeypatch.setattr("src.core.studier.audit.log", audit)
    with caplog.at_level(logging.INFO, logger="src.core.studier"):
        result = studier._apply_critic(
            "topic", f"## Resumo executivo\n{quote}\n\n## Confiança\nmédia — fontes adequadas.\n",
            study_time=TIME, trace="t170",
        )
    assert "## Confiança\nmédia — fontes adequadas." in result
    assert result.endswith("## Crítico\nO crítico não encontrou nenhum problema comprovado. Descartados: 1.\n")
    assert "proven=0, a_conferir=0, discarded=1" in caplog.text
    assert "confidence forced baixa" not in caplog.text
    audit.assert_called_once_with("t170", "studier", "critic_verdict",
                                  payload={"proven": 0, "a_conferir": 0, "discarded": 1,
                                           "code_data": 0})


@pytest.mark.parametrize("quote,rule,kept", [
    ("A final será disputada em 19 de julho de 2026.", "data", True),
    ("O torneio ocorreu em março de 2027.", "data", True),
    ("O modelo mais recente é de 2023.", "data", True),
    ("O lançamento está previsto para 2027.", "data", False),
    ("Hoje, todos os modelos usam isso.", "absoluta", True),
    ("all 50 states voted", "absoluta", False),
    ("During the election all 50 states voted.", "absoluta", False),
])
def test_real_problems_still_lower_confidence(studier, monkeypatch, quote, rule, kept):
    found, discarded, malformed = parse(quote, rule)
    assert bool(found) is kept and discarded == int(not kept) and not malformed
    monkeypatch.setattr("src.core.studier.ollama.generate", Mock(
        return_value={"response": reply(rule, quote)}))
    result = studier._apply_critic(
        "topic", f"{quote}\n\n## Confiança\nalta — fontes independentes.", study_time=TIME,
    )
    assert ("baixa — o crítico achou problemas" in result) is kept


@pytest.mark.parametrize("when,kept", [
    ("12 de julho de 2026", True), ("19/07/2026", True),
    ("setembro de 2026", True), ("July 2026", True), ("2025", True),
    ("julho", True), ("July", True), ("May", True),
    ("2026", False), ("2027", False), ("novembro de 2026", False),
    ("December 2026", False), ("novembro", False), ("dezembro", False),
    ("17/11/2026", False), ("16/11/2026", True), ("18/11/2026", False),
    ("12 July 2026", True), ("July 12, 2026", True), ("2026-07-12", True),
    ("31/02/2026", False), ("31 de fevereiro de 2026", False),
    ("19/07/26", False),
])
def test_date_forms_and_precision(when, kept):
    found, discarded, _ = parse(f"A final será disputada em {when}.")
    assert bool(found) is kept and discarded == int(not kept)


@pytest.mark.parametrize("when,kept", [
    ("2027", True), ("2026", False), ("2025", False),
    ("dezembro", True), ("novembro", False), ("julho", False),
    ("18/11/2026", True), ("17/11/2026", False), ("16/11/2026", False),
])
def test_past_tense_uses_start_of_date_range(when, kept):
    assert bool(parse(f"O torneio ocorreu em {when} com sucesso.")[0]) is kept


@pytest.mark.parametrize("marker", [
    "será", "TERA", "previsto", "prevista", "previstos", "previstas",
    "agendado", "agendada", "agendados", "agendadas", "acontecerá", "ocorrerá",
    "scheduled", "upcoming", "will", "is expected", "planned",
])
def test_future_markers_require_all_dates_before_today(marker):
    assert parse(f"O evento {marker} em julho de 2026 para os participantes.")[0]
    assert not parse(f"O evento {marker} em julho de 2026 ou março de 2027.")[0]
    # A same-year bare date is redundant under the reviewer-approved 170b rule.
    assert parse(f"O evento {marker} em julho de 2026 ou em 2026.")[0]
    assert not parse(f"O evento {marker} em julho de 2026 ou em 2027.")[0]


@pytest.mark.parametrize("marker", [
    "ocorreu", "aconteceu", "venceu", "lançou", "foi realizado", "foi realizada",
    "foi lançado", "sagrou-se", "happened", "won", "launched", "took place", "was held",
])
def test_past_markers_confirm_a_future_date(marker):
    assert parse(f"O evento {marker} em março de 2027 para os participantes.")[0]


@pytest.mark.parametrize("marker", [
    "recente", "atual", "atualmente", "mais novo", "último", "última", "latest",
    "newest", "current", "recently", "recent",
])
def test_recency_boundary(marker):
    assert parse(f"O modelo {marker} foi apresentado em 2024.")[0]
    assert not parse(f"O modelo {marker} foi apresentado em 2025.")[0]


@pytest.mark.parametrize("quantifier", [
    "todos os 435 assentos", "all 50 states", "nenhum dos 3 jogadores",
    "todas as 12 seleções", "todos os quatrocentos assentos", "all fifty states",
    "nenhum dos três jogadores", "todas as doze seleções", "ALL FIFTY states",
])
def test_numeric_counts_are_not_absolute_claims(quantifier):
    assert parse(f"Hoje, {quantifier} participaram nesta eleição.", "absoluta") == ([], 1, False)


@pytest.mark.parametrize("quote", [
    "Todos os modelos usam o mesmo protocolo.",
    "O sistema sempre processa todos os pedidos.",
    "O sistema nunca perde os pedidos recebidos.",
    "All 50 states always use this protocol.",
    "Todos os 435 assentos nunca foram contestados.",
])
def test_uncounted_absolutes_still_count(quote):
    assert parse(quote, "absoluta")[0]


def test_only_quote_can_supply_date_or_marker_and_snapshot_controls_comparison():
    assert not parse("O evento será disputado para todos os jogadores.")[0]
    assert not parse("O evento em julho de 2026 reúne todos os jogadores.")[0]
    quote = "O torneio ocorreu em março de 2027."
    assert not parse(quote, study_time=StudyTime(date(2027, 11, 17), ()))[0]
    assert not parse(quote, study_time=None)[0]  # No implicit wall-clock read.


def test_ordinary_english_month_words_do_not_hide_a_confirmed_conflict():
    assert parse("The final will take place in July 2026 and may be broadcast.")[0]
    assert not parse("They may march together at an august institution in July 2026.")[0]


def test_multiple_discarded_lines_do_not_use_up_proven_cap():
    quote = "A final será disputada em julho de 2026."
    body = "\n".join(q for _, q, _ in REVIEWER_COMPLAINTS) + "\n" + quote
    complaints = "\n".join(reply(*item) for item in REVIEWER_COMPLAINTS)
    found, discarded, malformed = NightlyStudier._parse_critic_proof(
        complaints + "\n" + reply("data", quote), body, study_time=TIME,
    )
    assert found == [("data", [quote], EXPLANATION)]
    assert discarded == 5 and not malformed


# Reviewer additions (170): "marco" is also the PT noun "milestone"; only a
# quantifier can count a number.
def test_reviewer_marco_noun_is_not_march():
    today = date(2026, 11, 17)
    assert NightlyStudier._critic_date_ranges("um marco para a industria", today) == []
    assert NightlyStudier._critic_date_ranges("em marco de 2027", today)


def test_reviewer_never_followed_by_number_stays_absolute():
    assert NightlyStudier._critic_has_absolute_claim("o time nunca perdeu 2 jogos seguidos em casa")
    assert not NightlyStudier._critic_has_absolute_claim("todos os 435 assentos foram contestados")
