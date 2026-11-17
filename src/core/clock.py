"""The local clock — "now" in Pedro's timezone, by NAME (s85).

The reminder and calendar routes resolved "amanhã às 10" against
datetime.now(timezone.utc), so the time was built as 10:00 UTC. Calendar
events survived it (the Google client strips the offset and sends the
wall-clock time with the local zone name); reminders did not — the
Reminders client honours the offset, so in British Summer Time "às 10"
became an 11:00 reminder while the confirmation said 10:00.

A fixed offset (datetime.now().astimezone()) would still be wrong across a
daylight-saving change: on 24/10/2026 "amanhã às 10" is 25/10, which is GMT.
A ZoneInfo zone resolves the offset per date, so this module returns now in
the host's IANA zone (Europe/London), read from /etc/localtime.

local_zone() is that zone as a tzinfo (s88, Codex lote 1). The Reminders
client and the confirmation both drop the ISO offset and keep the wall-clock
time; they used TODAY's fixed offset to put it back, so said on 24/10 the
reminder for 25/10 10:00 rang at 09:00 GMT under a "(BST)" confirmation.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone, tzinfo
from typing import Optional
from zoneinfo import ZoneInfo


def _iana_name() -> Optional[str]:
    try:
        target = os.readlink("/etc/localtime")
    except OSError:
        return None
    return target.split("zoneinfo/")[-1] if "zoneinfo/" in target else None


def local_iana_timezone() -> str:
    """The host's IANA zone name ('Europe/London'), or 'UTC' when it cannot
    be read. Google Calendar wants this form — not 'BST'."""
    return _iana_name() or "UTC"


def local_zone() -> tzinfo:
    """The host's zone, resolving the offset per DATE. Today's fixed offset
    only when the name cannot be read — local, at least, never UTC."""
    name = _iana_name()
    if name:
        try:
            return ZoneInfo(name)
        except Exception:  # noqa: BLE001 — an unknown name falls back below
            pass
    return datetime.now().astimezone().tzinfo


def local_now() -> datetime:
    """Now, aware, in the host's zone — with per-date daylight saving."""
    return datetime.now(local_zone())


@dataclass(frozen=True)
class RelativeTime:
    delta: timedelta
    span: tuple[int, int]


@dataclass(frozen=True)
class RelativeTimes:
    offsets: tuple[RelativeTime, ...] = ()
    durations: tuple[RelativeTime, ...] = ()


_NUMBERS = {
    "um": 1, "uma": 1, "dois": 2, "duas": 2, "três": 3, "tres": 3,
    "quatro": 4, "cinco": 5, "seis": 6, "sete": 7, "oito": 8,
    "nove": 9, "dez": 10, "a": 1, "an": 1, "one": 1, "two": 2,
    "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
    "eight": 8, "nine": 9, "ten": 10,
}
_NUMBER = r"(?:\d+|" + "|".join(_NUMBERS) + r")"
_HOURS = r"(?:horas?|hours?|h)"
_MINUTES = r"(?:minutos?|minutes?|mins?)"
_OFFSET_CUE = r"daqui\s+a|dentro\s+de|em|in"
# Lexical intent gate for reminder dispatch; quantities are still parsed and
# bounded only by parse_relative_times. An ordinary "em casa" is not a time.
RELATIVE_OFFSET_PREFIX = (
    r"(?:" + _OFFSET_CUE + r")\s+(?=\d|(?:" + "|".join(_NUMBERS) + r"|meia|half)\b)"
)
_RELATIVE_TIME_RE = re.compile(
    r"\b(?:(?P<offset>" + _OFFSET_CUE + r")"
    r"|(?P<duration>por|durante|de|for))\s+"
    r"(?:"
    r"(?P<half>meia\s+hora|half\s+an?\s+hour)"
    r"|(?P<compact_h>\d+)h(?P<compact_m>\d{1,2})"
    r"|(?P<hours>" + _NUMBER + r")\s*" + _HOURS +
    r"(?:\s+(?:e|and)\s+(?:"
    r"(?P<plus_half>meia|a\s+half)"
    r"|(?P<plus_minutes>" + _NUMBER + r")\s*" + _MINUTES + r"))?"
    r"|(?P<minutes>" + _NUMBER + r")\s*" + _MINUTES +
    r")(?!\w)", re.IGNORECASE,
)


def parse_relative_times(text: str) -> RelativeTimes:
    """PT/EN elapsed offsets and durations, with exact cue-inclusive spans.

    A quantity without a cue is never an offset. Durations have their own
    cues and collection; neither kind accepts zero or more than seven days.
    Keeping every match lets callers refuse to resolve multiple offsets.
    """
    offsets, durations = [], []

    def number(value):
        return int(value) if value.isdigit() else _NUMBERS[value.lower()]

    for match in _RELATIVE_TIME_RE.finditer(text):
        if match["half"]:
            minutes = 30
        elif match["compact_h"]:
            if int(match["compact_m"]) >= 60:
                continue
            minutes = int(match["compact_h"]) * 60 + int(match["compact_m"])
        elif match["hours"]:
            minutes = number(match["hours"]) * 60
            if match["plus_half"]:
                minutes += 30
            elif match["plus_minutes"]:
                minutes += number(match["plus_minutes"])
        else:
            minutes = number(match["minutes"])
        if 0 < minutes <= 7 * 24 * 60:
            target = offsets if match["offset"] else durations
            target.append(RelativeTime(timedelta(minutes=minutes), match.span()))
    return RelativeTimes(tuple(offsets), tuple(durations))


@dataclass(frozen=True)
class WeekdayDate:
    date: date
    weekday: int
    span: tuple[int, int]


_OTHER_WEEKDAY_NAMES = (
    r"ter[çc]a(?:-feira)?|quarta(?:-feira)?|"
    r"quinta(?:-feira)?|sexta(?:-feira)?|s[áa]bado|domingo|"
    r"monday|tuesday|wednesday|thursday|friday|saturday|sunday"
)
_WEEKDAY_NAMES = r"segunda(?:-feira)?|" + _OTHER_WEEKDAY_NAMES
_MONDAY_FOLLOW = (
    r"(?=$|\s*[,;.!?]|\s+(?:[àa]s?\s+|\d|hoje\b|today\b|de\b|"
    r"para\b|pra\b|por\b|durante\b|at\b|que\s+vem\b|"
    r"da\s+semana\s+que\s+vem\b))"
)
# A lexical gate only; parse_weekday still refuses ordinals/history/recurrence.
WEEKDAY_PREFIX = (
    r"(?!segunda\b(?!-feira))"
    r"(?:(?:(?:na|no|nesta|neste|esta|este|a|à|on|this|next)\s+)?"
    r"(?:pr[óo]xim[ao]\s+)?(?:segunda(?:-feira|" + _MONDAY_FOLLOW + r")|"
    + _OTHER_WEEKDAY_NAMES + r")\b(?:\s+que\s+vem)?)"
)
_WEEKDAY_RE = re.compile(
    r"\b(?P<prefix>(?:(?:na|no|nesta|neste|esta|este|a|à|on|this|next)\s+)?"
    r"(?:pr[óo]xim[ao]\s+)?)"
    r"(?P<day>" + _WEEKDAY_NAMES + r")\b(?P<suffix>\s+que\s+vem)?",
    re.IGNORECASE,
)
_WEEKDAY_NUMBERS = {
    "segunda": 0, "terça": 1, "terca": 1, "quarta": 2, "quinta": 3,
    "sexta": 4, "sábado": 5, "sabado": 5, "domingo": 6,
    "monday": 0, "tuesday": 1, "wednesday": 2, "thursday": 3,
    "friday": 4, "saturday": 5, "sunday": 6,
}
# Shared by weekday and day-word scheduling, including the PT hour policy.
# Require a clock marker: bare numbers anywhere in a title are quantities.
# Explicit PT periods remain markers too (168: "academia 2 da tarde").
_BARE_CLOCK_FOLLOW = (
    r"(?=\s*(?:$|[^\w\s])|\s+(?:"
    r"amanh[ãa]|hoje|today|tomorrow|tonight|" + _WEEKDAY_NAMES +
    r"|na|no|de|da|do|e|and|pra|para|horas?)\b)"
)
# Unaccented a/as can introduce a quantity ("as 2 contas", "a 2 amigos").
# A clock suffix is decisive; otherwise require a temporal/connector boundary.
CLOCK_TIME_RE = re.compile(
    r"\b(?:"
    r"(?:(?:às?|at)\s+|as?\s+(?=\d{1,2}(?:[h:]|"
    r"\s*(?:[ap]\.?m\.?|horas?)(?!\w)|" + _BARE_CLOCK_FOLLOW + r")))"
    r"\d{1,2}(?:[h:]\d{0,2}|\s*[ap]\.?m\.?)?"
    r"|\d{1,2}(?:[h:]\d{0,2}|\s*[ap]\.?m\.?|\s*horas?"
    r"|\s+da\s+(?:manh[ãa]|tarde|noite|madrugada))"
    r")"
    r"(?:\s*(?:da\s+(?:manh[ãa]|tarde|noite|madrugada)|[ap]\.?m\.?))?"
    r"(?:\s+horas?)?(?!\w)", re.IGNORECASE,
)


_DAY_WORD_RE = re.compile(r"\b(?:amanh[ãa]|hoje|today|tomorrow|tonight)\b", re.I)
_TODAY_NIGHT_RE = re.compile(r"\b(?:[àa]|de)\s+noite\b", re.I)


@dataclass(frozen=True)
class DayClock:
    iso: Optional[str] = None
    assumed: Optional[str] = None
    spans: tuple[tuple[int, int], ...] = ()


def parse_day_clock(text: str, now: datetime) -> Optional[DayClock]:
    """Read PT/EN day words and one clock anywhere, retaining removal spans.

    None refuses competing days/clocks or an invalid hour. No time words
    returns an empty result. Wall-clock dates use now's named zone, including
    across DST; a past clock stays on today's date, as on the PT path.
    """
    days = list(_DAY_WORD_RE.finditer(text))
    clocks = list(CLOCK_TIME_RE.finditer(text))
    if len({m.group().lower() for m in days}) > 1 or len(clocks) > 1:
        return None
    if not days and not clocks:
        return DayClock()
    day = days[0].group().lower() if days else ''
    # These PT evening clauses require 'hoje'; alone they remain title text.
    nights = list(_TODAY_NIGHT_RE.finditer(text)) if day == 'hoje' else []
    base = now.date() + timedelta(days=day in {'amanhã', 'amanha', 'tomorrow'})
    assumed = None
    if not clocks:
        h, minute = (20 if day == 'tonight' or nights else 9), 0
        assumed = f'{h:02d}:00'
    else:
        expr = clocks[0].group().lower()
        hour = re.search(r'(?P<h>\d{1,2})(?:[h:](?P<m>\d{1,2}))?', expr)
        h, minute = int(hour['h']), int(hour['m'] or 0)
        am_pm = re.search(r'([ap])\.?m\.?', expr)
        period = re.search(r'da\s+(manh[ãa]|tarde|noite|madrugada)', expr)
        if am_pm:
            if not 1 <= h <= 12:
                return None
            h = h % 12 + (12 if am_pm[1] == 'p' else 0)
        elif period:
            if period[1] in {'tarde', 'noite'} and h < 12:
                h += 12
        elif 1 <= h <= 6:
            h += 12
            assumed = f'{h:02d}:{minute:02d}'
    try:
        due = datetime(base.year, base.month, base.day, h, minute,
                       tzinfo=now.tzinfo or timezone.utc)
    except ValueError:
        return None
    return DayClock(due.isoformat(), assumed,
                    tuple(m.span() for m in days + clocks + nights))


def parse_weekdays(text: str, now: datetime) -> tuple[WeekdayDate, ...]:
    """Individual temporal mentions for matching a plan step to user words.

    Bare 'segunda' is an ordinal: require an article/preposition/modifier,
    and a temporal boundary afterwards, never an ordinary following noun.
    '-feira' makes the weekday explicit; spaced 'segunda feira' does not.
    Past, possessive, numbered historical references and recurrence refuse.
    """
    found = []
    for match in _WEEKDAY_RE.finditer(text):
        day = match['day'].lower().removesuffix('-feira')
        before, after = text[:match.start()], text[match.end():]
        if (re.search(r"\b(?:toda[so]?|every|each|last|[úu]ltim[ao])\s*$", before, re.I)
                or re.match(r"(?:['’]s\b|\s+(?:passad[ao]|anterior|feira)\b)", after, re.I)
                or re.match(r"\s+\d+\b(?!\s*(?:h|:|[ap]m)\b)", after, re.I)):
            continue
        if day == 'segunda' and '-' not in match['day']:
            if not match['prefix'] or not re.match(_MONDAY_FOLLOW, after, re.I):
                continue
        weekday = _WEEKDAY_NUMBERS[day]
        days = (weekday - now.weekday()) % 7
        if days == 0 and not re.search(r"\b(?:hoje|today)\b", text, re.I):
            days = 7
        found.append(WeekdayDate(now.date() + timedelta(days=days), weekday, match.span()))
    return tuple(found)


def parse_weekday(text: str, now: datetime) -> Optional[WeekdayDate]:
    """One weekday → next occurrence strictly after today (unless today said).

    'Next/próxima/que vem' have the same meaning as an unmodified weekday.
    Count even refused mentions before resolving, so mixed weekdays never
    silently select the one that happened to pass the temporal checks.
    """
    names = {_WEEKDAY_NUMBERS[m['day'].lower().removesuffix('-feira')]
             for m in _WEEKDAY_RE.finditer(text)}
    matches = parse_weekdays(text, now)
    return matches[0] if len(names) == 1 and matches else None


@dataclass(frozen=True)
class DateExpression:
    """A scheduling date and exact, cue-inclusive title-removal spans."""
    date: date
    spans: tuple[tuple[int, int], ...]

    @property
    def span(self) -> tuple[int, int]:
        return min(s[0] for s in self.spans), max(s[1] for s in self.spans)


_MONTHS = {
    name: month for month, names in enumerate((
        'janeiro january', 'fevereiro february', 'março marco march',
        'abril april', 'maio may', 'junho june', 'julho july',
        'agosto august', 'setembro september', 'outubro october',
        'novembro november', 'dezembro december',
    ), 1) for name in names.split()
}
_MONTH_NAME = r'(?:' + '|'.join(_MONTHS) + r')'
_NEXT_WEEK = r'(?:(?:na|da)\s+)?(?:semana\s+que\s+vem|pr[óo]xima\s+semana)|next\s+week'
_NEXT_WEEK_RE = re.compile(r'\b(?:' + _NEXT_WEEK + r')\b', re.I)
# A yearless slash pair followed by a partitive connector is a fraction.
# Share the guard across intent, date reading and competing-time detection.
_SLASH_DATE_GUARD = r'(?!\d{1,2}/\d{1,2}\s+(?:d[oa]s?|de|of)\b)'
# Only an intent gate; numeric validity and recurrence belong to the reader.
DATE_PREFIX = (r'(?:(?:no\s+)?dia\s+\d+\b|' + _SLASH_DATE_GUARD + r'\d{1,2}/\d{1,2}\b|'
               r'(?:' + _NEXT_WEEK + r')\b)')
_DATE_RE = re.compile(
    r'(?<![\w/])(?:(?:no|on)\s+)?(?:'
    r'(?:dia\s+)?' + _SLASH_DATE_GUARD + r'(?P<slash_day>\d{1,2})/(?P<slash_month>\d{1,2})(?:/(?P<year>\d{4}))?'
    r'|(?:dia\s+)?(?P<pt_day>\d{1,2})\s+de\s+(?P<pt_month>' + _MONTH_NAME + r')'
    r'|(?P<en_month>' + _MONTH_NAME + r')\s+(?P<en_day>\d{1,2})(?:st|nd|rd|th)?'
    r'|(?P<en_day_first>\d{1,2})(?:st|nd|rd|th)?\s+(?P<en_month_last>' + _MONTH_NAME + r')'
    r'|dia\s+(?P<day>\d+)'
    r'|the\s+(?P<ordinal>\d{1,2})(?:st|nd|rd|th)'
    r')(?![\w/])', re.I,
)


def has_date_expression(text: str) -> bool:
    """Explicit date/week cues, including invalid dates that must not use today."""
    return bool(_DATE_RE.search(text) or _NEXT_WEEK_RE.search(text))


def parse_date_expressions(text: str, now: datetime) -> tuple[DateExpression, ...]:
    """Read explicit dates, next calendar week, and the existing weekdays.

    Plural results let plans match each step's own date. Invalid/past full
    dates and recurrence refuse the whole read. The singular reader below
    additionally refuses competing dates and inconsistent day words.
    """
    if re.search(r'\b(?:todo[so]?|toda[so]?|every|each)\s+(?:dia|m[eê]s|day|month|'
                 + _WEEKDAY_NAMES + r')\b', text, re.I):
        return ()
    # Plans can name next week in separate tasks. Bind a week modifier
    # only inside its own clause, retaining positions in the original text.
    separators = list(re.finditer(r'\b(?:e|and)\b|[;\n]', text, re.I))
    if separators:
        found = []
        for left, right in zip([0] + [m.end() for m in separators],
                               [m.start() for m in separators] + [len(text)]):
            clause = text[left:right]
            mentions = parse_date_expressions(clause, now)
            if has_date_expression(clause) and not mentions:
                return ()
            found.extend(DateExpression(d.date, tuple((a + left, b + left)
                                                     for a, b in d.spans)) for d in mentions)
        return tuple(found)
    found = []
    for match in _DATE_RE.finditer(text):
        before, after = text[:match.start()], text[match.end():]
        if (re.search(r'\b(?:todo[so]?|toda[so]?|every|each)\s*$', before, re.I)
                or (match['ordinal'] and re.match(r'\s+\w+', after)
                    and not re.match(r'\s+(?:at|to|on|de|for|às?|as?)\b', after, re.I))):
            return ()
        day = int(next(match[g] for g in (
            'slash_day', 'pt_day', 'en_day', 'en_day_first', 'day', 'ordinal') if match[g]))
        month_word = match['pt_month'] or match['en_month'] or match['en_month_last']
        month = int(match['slash_month']) if match['slash_month'] else (
            _MONTHS[month_word.lower()] if month_word else None)
        try:
            if month is not None:
                year = int(match['year']) if match['year'] else now.year
                target = date(year, month, day)
                if target < now.date():
                    if match['year']:
                        return ()
                    target = date(year + 1, month, day)
            else:
                if not 1 <= day <= 31:
                    return ()
                year, month = now.year, now.month
                while True:
                    try:
                        target = date(year, month, day)
                    except ValueError:
                        target = None
                    if target is not None and target >= now.date():
                        break
                    year, month = (year + 1, 1) if month == 12 else (year, month + 1)
        except ValueError:
            return ()
        found.append(DateExpression(target, (match.span(),)))

    weeks = list(_NEXT_WEEK_RE.finditer(text))
    weekdays = parse_weekdays(text, now)
    if (has_date_expression(text)
            and {m.span() for m in _WEEKDAY_RE.finditer(text)} != {d.span for d in weekdays}):
        # A historical, ordinal or recurring weekday cannot qualify a new date.
        return ()
    if weeks:
        if len(weeks) != 1 or re.search(r'\b(?:toda|every|each)\s*$', text[:weeks[0].start()], re.I):
            return ()
        monday = now.date() + timedelta(days=7 - now.weekday())
        if weekdays:
            found.extend(DateExpression(monday + timedelta(days=d.weekday),
                                        (d.span, weeks[0].span())) for d in weekdays)
        else:
            found.append(DateExpression(monday, (weeks[0].span(),)))
    elif found:
        # Beside an explicit date, a weekday checks that date's weekday;
        # it does not add another next-occurrence date (or plan candidate).
        spans = tuple(d.span for d in weekdays)
        found = [DateExpression(d.date, d.spans + spans) for d in found]
    else:
        found.extend(DateExpression(d.date, (d.span,)) for d in weekdays)
    return tuple(found)


def parse_date_expression(text: str, now: datetime) -> Optional[DateExpression]:
    """Exactly one date; keep 172's weekday rule through its original reader."""
    if not has_date_expression(text):
        day = parse_weekday(text, now)
        if day is None:
            return None
        return DateExpression(day.date, tuple(d.span for d in parse_weekdays(text, now)))
    mentions = parse_date_expressions(text, now)
    if not mentions or len({d.date for d in mentions}) != 1 or _DAY_WORD_RE.search(text):
        return None
    # Count raw weekday names too, so a rejected weekday cannot hide a conflict.
    if any(_WEEKDAY_NUMBERS[m['day'].lower().removesuffix('-feira')]
           != mentions[0].date.weekday() for m in _WEEKDAY_RE.finditer(text)):
        return None
    spans = tuple(sorted({span for d in mentions for span in d.spans}
                         | {d.span for d in parse_weekdays(text, now)}))
    return DateExpression(mentions[0].date, spans)


_OTHER_TIME_RE = re.compile(
    r"\b(?:"
    r"(?:[àa]s?|at)\s+\d{1,2}\b"
    r"|\d{1,2}(?:h(?:\d{1,2})?|:\d{2}|\s*[ap]\.?m\.?)\b"
    r"|hoje|amanh[ãa]|depois\s+de\s+amanh[ãa]|today|tomorrow|tonight"
    r"|(?:segunda|ter[çc]a|quarta|quinta|sexta)(?:[ -]feira)?|s[áa]bado|domingo"
    r"|monday|tuesday|wednesday|thursday|friday|saturday|sunday"
    r"|" + _SLASH_DATE_GUARD + r"\d{1,2}/\d{1,2}(?:/\d{2,4})?|\d{4}-\d{2}-\d{2}|dia\s+\d{1,2}"
    r")\b", re.IGNORECASE,
)


def has_other_time_expression(text: str, times: RelativeTimes) -> bool:
    """Detect competing times outside the parsed offset/duration spans.

    Mask spans with spaces so quantities such as 'em 2h30' cannot be
    mistaken for clock times and words on either side cannot join up.
    """
    for item in sorted(times.offsets + times.durations,
                       key=lambda item: item.span, reverse=True):
        start, end = item.span
        text = text[:start] + " " * (end - start) + text[end:]
    return bool(_OTHER_TIME_RE.search(text) or has_date_expression(text))


def add_elapsed(now: datetime, delta: timedelta) -> datetime:
    """Add elapsed time through UTC, preserving the named zone across DST."""
    if now.tzinfo is None:
        return now + delta
    return (now.astimezone(timezone.utc) + delta).astimezone(now.tzinfo)


def ensure_event_end(args: dict) -> dict:
    """Copy event args, repairing an invalid end before staging/preview/run.

    Read aware ISOs by the same local wall-clock rule as the calendar and
    previews. Leave an invalid/missing start to the caller's validation.
    """
    args = dict(args)
    start_iso = args.get("start_iso")
    end_iso = args.get("end_iso")
    invalid_hour = r"[Tt ](?:2[4-9]|[3-9]\d|\d{3,}:)"
    if isinstance(start_iso, str) and re.search(invalid_hour, start_iso):
        raise ValueError("create_event: invalid start hour")
    start = local_wall_time(start_iso) if isinstance(start_iso, str) else None
    if start is None:
        if isinstance(end_iso, str) and re.search(invalid_hour, end_iso):
            raise ValueError("create_event: invalid start time")
        return args
    end = local_wall_time(end_iso) if isinstance(end_iso, str) else None
    if end is None or end.timestamp() <= start.timestamp():
        args["end_iso"] = add_elapsed(start, timedelta(hours=1)).isoformat()
    return args


_OFFSET_RE = re.compile(r"(?:Z|[+-]\d{2}:?\d{2})$")


def local_wall_time(iso: Optional[str]) -> Optional[datetime]:
    """An ISO time read as Pedro's wall clock, aware in the local zone; None
    when it can't be parsed. Shared by the Reminders client and the
    confirmation, so what is shown is what rings.

    The wall-clock numbers win over a stray offset — the 8B writes -03:00
    for "amanhã às 11", or copies today's +01:00 onto a GMT date. But an
    offset that is one of the zone's own for that wall time is kept: it is
    what tells the two 01:15 of 25/10 apart. The focus computes its end in
    UTC and sent 01:15+00:00; read as plain 01:15 it rang 35 min before
    the focus began (s88, Codex lote 4)."""
    s = (iso or "").strip()
    if not s:
        return None
    try:
        dt = datetime.fromisoformat(s)
    except ValueError:
        try:
            dt = datetime.fromisoformat(_OFFSET_RE.sub("", s))
        except ValueError:
            return None
    wall, zone = dt.replace(tzinfo=None), local_zone()
    if dt.utcoffset() is not None:
        for fold in (0, 1):
            candidate = wall.replace(tzinfo=zone, fold=fold)
            if candidate.utcoffset() == dt.utcoffset():
                return candidate
    return wall.replace(tzinfo=zone)
