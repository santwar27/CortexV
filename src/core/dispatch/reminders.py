"""
Reminder regex dispatch patterns.

Extracted from `src/core/orchestrator.py` so the routing class stays
focused on flow control rather than pattern bodies. The orchestrator
re-binds these constants as class attributes so existing tests that
reach in via `CortexOrchestrator._REMINDER_TRIGGER_RE` keep working.

Pattern philosophy: regex-first dispatch beats the LLM tool-call
fallback for "me lembre da ida ao lago amanhã às 4h" because Llama
3.1 8B Q4 has been seen to hallucinate "you already have a meeting
scheduled" instead of staging the reminder. The regex stages
deterministically; ambiguous bodies fall through to the LLM.
"""
from __future__ import annotations

import re

from src.core.clock import CLOCK_TIME_RE, DATE_PREFIX, RELATIVE_OFFSET_PREFIX, WEEKDAY_PREFIX


# "lembra" is also the verb of remembering (s84, class 2 of the adversarial
# sweep). "lembra daquele dia?", "lembra de mim?" and "lembra quando fomos à
# praia?" are reminiscence, and they used to stage a reminder. Two cues keep
# them in chat:
#   _REMINISCE — what follows "lembra" right away: "daquele", "de quando",
#                "quando", "de como", "de mim". This is the cue that survives
#                voice, where the transcript often has no "?".
#   question with no time — a bare "lembra …?" with no day or hour is asking,
#                not booking. "lembra da reunião amanhã às 10?" still books
#                (S3 asks before creating anything).
_REMINISCE = (r"\s+(?:d?aquel[ea]s?\b|de\s+quando\b|quando\b|de\s+como\b|como\b"
              r"|de\s+mim\b)")
_TIME_CUE = r"(?:amanh[ãa]|hoje|\b[àa]s?\s+\d|\b\d{1,2}\s*(?:h|:\d\d)\b)"
_PT_LATER = r"(?:mais\s+tarde|depois)\b"
# Leave "depois" in the body for the scheduler to distinguish vague and
# qualified timing. The optional connectors also accept attached punctuation.
_PT_REMINDER_LINK = r"(?:de(?!pois\b)|da|do|que)"

# Matches the most common pt-BR + EN phrasings for "remind me to X".
# Group `body` captures everything after the trigger verb.
#
# "Me lembra" requires "de", "que", or a leading time cue. "Me lembra
# da minha avó" and the reminiscence cues still go to chat.
REMINDER_TRIGGER_RE = re.compile(
    r"^(?:"
    rf"me\s+lembre(?:\s*[–-]\s*me)?\s+(?:{_PT_REMINDER_LINK}|:)?\s*"
    r"|me\s+lembra(?!" + _REMINISCE + r")\s+"
    r"(?:(?:de|que)\s+|(?=" + RELATIVE_OFFSET_PREFIX + r"|" + WEEKDAY_PREFIX + r"|" + DATE_PREFIX
    + r"|(?:sobre\s+)?" + _PT_LATER + r"))"
    rf"|lembre(?:\s*[–-]\s*me)?\s+{_PT_REMINDER_LINK}?\s*"
    r"|lembra(?!" + _REMINISCE + r")(?!(?=.*\?\s*$)(?!.*" + _TIME_CUE + r"))"
    rf"(?:\s*[–-]\s*me)?\s+{_PT_REMINDER_LINK}?\s*"
    r"|cria(?:r)?\s+(?:um\s+)?lembrete\s+(?:de(?!pois\b)|da|do|para?|pra)?\s*"
    r"|set\s+(?:a\s+)?reminder\s+(?:(?:for|to)\b)?\s*"
    r"|remind\s+me\s+(?:(?:to|about)\b)?\s*"
    r")(?P<body>.+)$",
    re.IGNORECASE | re.DOTALL,
)

_NOTIFY = r"me\s+(?:avis[ae]|cutuca)"
_PT_FORGET = r"n[ãa]o\s+me\s+deix[ae]\s+esquecer"
_EN_FORGET = r"(?:don['’]?t|do\s+not)\s+let\s+me\s+forget"

_DAY_WORD = r"(?:hoje|amanh[ãa]|today|tomorrow|tonight)\b"
_DATED = rf"(?:{_DAY_WORD}|{WEEKDAY_PREFIX}|{DATE_PREFIX})"
EARLY_TIME = r"(?:bem\s+)?ced(?:o|inho)\b"
NOTIFY_OFFSET_START = rf"(?:{RELATIVE_OFFSET_PREFIX}|(?:daqui\s+a|dentro\s+de)\b)"
_WHEN_CLOCK = rf"quando\s+(?:der|for)\s+(?={CLOCK_TIME_RE.pattern})"
_TIMING_START = (
    rf"(?:{_DATED}|{CLOCK_TIME_RE.pattern}|{NOTIFY_OFFSET_START}|{_WHEN_CLOCK}|"
    rf"{EARLY_TIME}|(?:depois|mais\s+tarde|[àa]\s+tarde)\b)"
)
_PT_INTENT = (
    r"(?:eu\s+)?(?:vou|preciso(?:\s+de)?|tenho(?:\s+(?:que|de))?|quero|devo)"
    r"\s+(?!certeza\b|medo\b|d[úu]vida\b|dizer\b|te\s+contar\b)"
)
_EN_INTENT = (
    r"i(?:\s+(?:need\s+to|have(?:\s+to)?|will|am\s+going\s+to)"
    r"|['’](?:ll|m\s+going\s+to))\s+"
)
_TASK_INTENT = rf"(?:{_PT_INTENT}|{_EN_INTENT})"
_DAY_PERIOD = r"(?:[àa]|de)\s+(?:noite|tarde)\b|(?:de|pela)\s+manh[ãa]\b"
_TIME_HEAD = (
    rf"(?:(?:{_DATED}(?:\s+(?:{EARLY_TIME}|{_DAY_PERIOD}))?|{CLOCK_TIME_RE.pattern})"
    r"(?:\s*,\s*|\s+)){0,2}"
)
_TASK = r"[^\s!?;](?:[^!?;\n]*?[^\s!?;])?"
_BOUNDARY = r"[,;–—]"
_PURPOSE = r"(?:pra|para|de|sobre)\s+"
_CLOSING = rf"(?:{_NOTIFY}|{_PT_FORGET}|{_EN_FORGET}|me\s+lembr[ae]|remind\s+me)\b"
_CLOSING_GAP = (
    rf"(?:\s*{_BOUNDARY}\s*|(?<!\b(?:n[ãa]o|el[ae]))(?<!\bel[ae]s)"
    r"(?<!\bnunca)(?<!\bsempre)\s+)"
)
_DEPENDENT_CLAUSE = (
    r"\b(?:se|quando|if|when|whether)\b|"
    r"\b(?:e|and)\s+(?:meu|minha|ele|ela|he|she|they|my|your)\b"
)

# Voice transcripts can omit the separator. Require a first-person plan in
# that case, or an infinitive and an explicit separator for a bare PT task.
# A separate pattern keeps recall and the legacy scheduling guard intact.
NATURAL_REMINDER_TRIGGER_RE = re.compile(
    rf"^\s*(?:{_NOTIFY}\s+{_PURPOSE}(?P<notify_task>{_TASK})"
    rf"|{_NOTIFY}\s+(?P<notify_time>(?={_TIMING_START}){_TASK})"
    rf"|(?:{_PT_FORGET}\s+d(?:e|[oa]s?)|{_EN_FORGET}\s+to)\s+(?!que\b)(?P<forget_task>{_TASK})"
    rf"|(?={_TIME_HEAD}(?:{_TASK_INTENT}|[^\W\d_]+(?:ar|er|ir)\b[^!?;\n]*{_BOUNDARY}))"
    rf"(?:(?=[^!?;\n]*{_BOUNDARY}\s*{_CLOSING})|(?![^!?;\n]*(?:{_DEPENDENT_CLAUSE})))"
    rf"(?P<closing_task>{_TASK}){_CLOSING_GAP}{_CLOSING}"
    r"(?:\s+(?P<advance>[\w \t]*?)\bantes\b(?:\s+disso)?)?"
    r")[.!?…]*\s*$",
    re.IGNORECASE,
)

_NOTIFY_FRAME_RE = re.compile(
    rf"^(?:quando\s+(?:der|for)(?:\s+|$))?(?:{_PURPOSE})?(?:eu\s+)?", re.I,
)
_GOING_RE = re.compile(r"^(?:eu\s+)?vou\s+(?=(?:n[ao]s?|a(?:os?)?|às?|pr[oa]s?)\s)", re.I)


def clean_natural_reminder_title(title: str, *, closing: bool) -> str:
    """Drop first-person framing after the scheduler removes the time spans."""
    if closing:
        title = _GOING_RE.sub("ir ", title)
        return re.sub(rf"^{_TASK_INTENT}", "", title, flags=re.I)
    return _NOTIFY_FRAME_RE.sub("", title)


_REMINDER_LINK = r"(?:about|to|de|sobre|que)\b"
_LATER_HEAD = rf"^(?:{_REMINDER_LINK}\s+)?"
_QUALIFIED_DEPOIS_RE = re.compile(
    _LATER_HEAD + r"depois\s+(?:d[ao]s?\b|de\s+(?:amanh[ãa]\b|hoje\b|\d)"
    # "depois de comer de tomar o remédio": a second connector means the
    # "depois de" clause is the time, not the start of the title.
    r"|de\s+.+?\s(?:de|que)\s)", re.I,
)
_VAGUE_LATER_RE = re.compile(
    _LATER_HEAD + rf"(?:later\b|{_PT_LATER})(?:(?:\s*,\s*|\s+)(?:{_REMINDER_LINK}\s+)?|$)",
    re.I,
)
_REPEATED_REMIND_RE = re.compile(
    r"^(?:me\s+(?:avisar|lembrar|falar|dizer)\s+(?:sobre|de|da|do|que)"
    r"|(?:remind|tell|ping)\s+me\s+(?:about|to|of))\s+", re.I,
)


def clean_reminder_body(body: str) -> str | None:
    """Remove reminder framing before looking for the due date and title."""
    if _QUALIFIED_DEPOIS_RE.match(body):
        # "Depois do almoço" describes a time the scheduler cannot resolve.
        return None
    body = _VAGUE_LATER_RE.sub("", body, count=1)
    return _REPEATED_REMIND_RE.sub("", body, count=1)


# Splits '<title> <time_expr>' from a reminder body. time_expr is the
# temporal clause at the END (amanhã às 4h, hoje às 18h, amanhã, …).
# Works via lazy title capture + anchored time_expr at $. Falls back
# gracefully: if the body has no recognisable temporal clause the whole
# string becomes the title and due_iso is left as None.
#
# Legacy public pattern retained for callers/tests. Scheduling now uses
# clock.parse_day_clock for PT/EN temporal spans in either position.
REMINDER_BODY_RE = re.compile(
    r"^(?P<title>.+?)\s+"
    r"(?P<time_expr>"
    # day + optional time  ("amanhã às 4h", "hoje às 18h30", "amanhã")
    r"(?:(?:amanhã|amanha|hoje)\s+)?(?:[àa]s?\s+)?\d{1,2}(?:[h:]\d{0,2})?"
    r"\s*(?:da\s+(?:manh[ãa]|manha|tarde|noite|madrugada))?"
    r"(?:\s+horas?)?"
    # or just a day word alone
    r"|(?:amanhã|amanha|hoje)"
    r")\s*$",
    re.IGNORECASE,
)


# Entire read requests only: creation bodies mentioning reminders cannot match.
REMINDER_LIST_RE = re.compile(
    r"^(?:quais\s+(?:s[ãa]o\s+)?(?:os\s+)?meus\s+lembretes"
    r"|o\s+que\s+eu\s+tenho\s+de\s+lembretes?"
    r"|tenho\s+(?:algum\s+)?lembrete"
    r"|(?:lista|mostra)\s+(?:os\s+)?meus\s+lembretes"
    r"|meus\s+lembretes"
    r"|what\s+are\s+my\s+reminders|what\s+reminders\s+do\s+I\s+have"
    r"|do\s+I\s+have\s+any\s+reminders|(?:list|show)\s+my\s+reminders"
    r"|my\s+reminders)\s*\??$", re.I,
)
