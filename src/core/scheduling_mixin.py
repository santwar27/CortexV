"""
Reminder + Calendar regex-staging handlers for `CortexOrchestrator`.

Extracted from `src/core/orchestrator.py` (s59) as part of the per-family
handler-mixin refactor. The dispatch registry routes "me lembre de …" and
"adicione ao calendário: …" here. Both parse a `<title> <time_expr>` body
without an LLM call and STAGE an S3 `_pending_action` (the user's next sim/não
resolves it via the generic pending-action flow). Mixed in so `self._handle_*
_regex(...)` resolves through the MRO; the handlers reach the
`_VAGUE_CALENDAR_RE` class attr and the `_parse_reminder_due` /
`_calendar_end_iso` static helpers (which stay on the orchestrator) + the
staging surface (`_pending_action`, `_persist_pending_action`,
`_human_confirmation_prompt`) via the MRO.
"""
from __future__ import annotations

import re
from datetime import datetime, timedelta
from typing import Optional, Tuple

from src.core.clock import (
    CLOCK_TIME_RE, add_elapsed, ensure_event_end, has_other_time_expression,
    local_wall_time, parse_day_clock, parse_relative_times,
    has_date_expression, parse_date_expression,
)
from src.core.dispatch.reminders import (
    EARLY_TIME, NOTIFY_OFFSET_START, clean_natural_reminder_title, clean_reminder_body,
)


_PT_DAY_RE = re.compile(r'\b(?:hoje|amanh[ãa])\b', re.I)
_EARLY_RE = re.compile(rf'\s+{EARLY_TIME}', re.I)
_NOTIFY_OFFSET_RE = re.compile(rf'^{NOTIFY_OFFSET_START}', re.I)
_UNRESOLVED_REMINDER_TIME_RE = re.compile(
    r'\b(?:daqui\s+a\s+pouco|dentro\s+de\s+pouco|mais\s+tarde|'
    r'depois\s+d(?:e|[ao]s?)|[àa]\s+tarde|na\s+hora\s+d[ao]|'
    # A bare period has no hour the code can trust: the model gets the tool.
    r'(?:de|pela)\s+manh[ãa]|de\s+(?:tarde|madrugada)|'
    r'(?:this|in\s+the)\s+(?:morning|afternoon|evening))\b', re.I,
)
# "hoje à noite" is 20:00 in clock.py; any other night is a bare period.
_NIGHT_RE = re.compile(r'\b(?:[àa]|de)\s+noite\b', re.I)
_TODAY_RE = re.compile(r'\bhoje\b', re.I)


class SchedulingMixin:
    """Reminder + calendar regex-first staging handlers."""

    def _scheduling_body(self, body: str, now: datetime, *, event: bool = False,
                         require_clock: bool = False):
        # The suffix courtesy normaliser only handles the command's tail.
        # Here this is the body immediately after a scheduling verb.
        body = re.sub(r'^p(?:a)?ra\s+mim\s+', '', body, flags=re.I)
        if not event:
            body = clean_reminder_body(body)
            if not body:
                return None
        times = parse_relative_times(body)
        # Let the model interpret competing times instead of choosing which
        # action an offset belongs to.
        if (len(times.offsets) > 1
                or (times.offsets and has_other_time_expression(body, times))):
            return None
        duration = (times.durations[0].delta
                    if len(times.durations) == 1 else timedelta(hours=1))
        # A reminder has no duration field: these words belong to its title.
        removed = [item.span for item in times.offsets + (times.durations if event else ())]
        day = parse_date_expression(body, now)
        if day is None and has_date_expression(body):
            return None
        if times.offsets:
            iso, assumed = add_elapsed(now, times.offsets[0].delta).isoformat(), None
        elif day:
            removed.extend(day.spans)
            clock_body = body
            for start, end in sorted(removed + [item.span for item in times.durations], reverse=True):
                clock_body = clock_body[:start] + ' ' * (end - start) + clock_body[end:]
            clocks = list(CLOCK_TIME_RE.finditer(clock_body))
            if len(clocks) > 1:
                return None
            expr = clocks[0].group() if clocks else ''
            if clocks:
                removed.append(clocks[0].span())
            # A day without an hour follows the existing 'amanhã' default.
            target_now = now.replace(year=day.date.year, month=day.date.month,
                                     day=day.date.day)
            iso, assumed = self._parse_reminder_due(expr or 'hoje', target_now)
            if iso is None:
                return None
            removed.extend(m.span() for m in re.finditer(r'\b(?:hoje|today)\b', body, re.I))
        else:
            # Mask durations even for reminders so their quantities cannot
            # become clock hours. Keep original positions to preserve titles.
            clock_body = body
            for item in reversed(times.durations):
                start, end = item.span
                clock_body = clock_body[:start] + " " * (end - start) + clock_body[end:]
            day_clock = parse_day_clock(clock_body, now)
            if day_clock is None:
                return None
            iso, assumed = day_clock.iso, day_clock.assumed
            removed.extend(day_clock.spans)

        if require_clock and (times.offsets or not CLOCK_TIME_RE.search(clock_body)):
            return None
        if not event and iso and not times.offsets:
            date_spans = day.spans if day else [m.span() for m in _PT_DAY_RE.finditer(body)]
            early = next((m for _, end in date_spans if (m := _EARLY_RE.match(body, end))), None)
            if early:
                removed.append(early.span())
                if not CLOCK_TIME_RE.search(clock_body):
                    due = datetime.fromisoformat(iso)
                    iso = due.replace(hour=7, minute=0, tzinfo=now.tzinfo or due.tzinfo).isoformat()
                    assumed = '07:00'

        title = body
        for start, end in sorted(set(removed), reverse=True):
            title = title[:start] + " " + title[end:]
        title = re.sub(r"\s+", " ", title).strip(" ,;.")
        if times.offsets or day:
            title = re.sub(r"^(?:de|que|to|about)\s+", "", title,
                           flags=re.IGNORECASE)
        elif removed:
            title = re.sub(r"^(?:de|que|to|about|at|on|for)\s+", "", title,
                           flags=re.IGNORECASE)
            title = re.sub(r"\s+(?:to|at|on|for)$", "", title,
                           flags=re.IGNORECASE)
        # Preserve the established relative-offset titles (168).
        # Articles belong to PT titles, but not EN day/clock events.
        if event and iso and not times.offsets and self._reply_lang == 'en':
            title = re.sub(r'^(?:a|an|the)\s+', '', title, flags=re.I)
        return title, iso, assumed, duration

    def _weekday_tool_times(self, name: str, args: dict, text: str, now: datetime) -> dict:
        """Use user weekday/date and clock; without a clock retain model time."""
        day = parse_date_expression(text, now)
        if day is None or parse_relative_times(text).offsets:
            return args
        clock_text = text
        for left, right in sorted(day.spans + tuple(
                item.span for item in parse_relative_times(text).durations), reverse=True):
            clock_text = clock_text[:left] + ' ' * (right - left) + clock_text[right:]
        clocks = list(CLOCK_TIME_RE.finditer(clock_text))
        if len(clocks) > 1:
            return args
        field = 'start_iso' if name == 'create_event' else 'due_iso'
        old = local_wall_time(args.get(field)) if isinstance(args.get(field), str) else None
        if clocks:
            iso, _ = self._parse_reminder_due(clocks[0].group(), now)
            start = local_wall_time(iso)
        else:
            start = old
        if start is None:
            return args
        start = start.replace(year=day.date.year, month=day.date.month,
                              day=day.date.day, tzinfo=now.tzinfo, fold=0)
        result = dict(args, **{field: start.isoformat()})
        if name == 'create_event':
            durations = parse_relative_times(text).durations
            duration = durations[0].delta if len(durations) == 1 else timedelta(hours=1)
            result['end_iso'] = add_elapsed(start, duration).isoformat()
        return result

    def _assumed_time_note(self, assumed) -> str:
        """One-line addendum to the confirmation preview when the time
        parser GUESSED the hour (M1-A12c): "às 4h" → 16:00 by the PM
        assumption, bare "amanhã" → 09:00. The preview already shows the
        resolved time; this makes the guess explicit so a 4-da-manhã
        reminder doesn't sail through on a reflexive 'sim'."""
        if not assumed:
            return ""
        return "\n" + self._t(
            f"(sem período explícito — assumi {assumed}; se era outro "
            f"horário, responde 'não' e repete com 'da manhã'/'da noite')",
            f"(no explicit period — I assumed {assumed}; if you meant "
            f"another time, reply 'no' and repeat with am/pm)",
        )

    def _handle_reminder_list(self) -> Tuple[str, str]:
        """S1 read of the real default list; no model or pending action."""
        from src.integrations.reminders_client import list_reminders, RemindersUnavailable

        try:
            # One lookahead proves truncation without reading an unbounded list.
            items = list_reminders(limit=11)
        except RemindersUnavailable:
            return self._t("Não consegui ler o app Lembretes agora.",
                           "I couldn't read the Reminders app right now."), "REMINDER_LIST"
        if not items:
            return self._t("Você não tem lembretes pendentes.",
                           "You have no pending reminders."), "REMINDER_LIST"
        lines = [self._t("Seus lembretes pendentes:", "Your pending reminders:")]
        for item in items[:10]:
            title = item['name']
            due = item.get('due_iso')
            suffix = f" — {self._format_iso_for_display(due, self._reply_lang)}" if due else ''
            lines.append(f"- {title}{suffix}")
        if len(items) > 10:
            lines.append(self._t("Mostrando 10 lembretes; há mais lembretes pendentes.",
                                 "Showing 10 reminders; there are more pending reminders."))
        return '\n'.join(lines), "REMINDER_LIST"

    def _handle_reminder_regex(
        self, body: str, now: datetime
    ) -> Optional[Tuple[str, str]]:
        """Stage a reminder from a regex-parsed body.

        Extracts the title and optional due_iso without an LLM call, stages
        the action in self._pending_action, and returns the human-readable
        confirmation prompt + mode tuple. Returns None if the body is
        unparseable (caller should fall through to the LLM path).
        """
        # Keep a trailing question mark out of the title and clock boundary.
        body = body.strip().rstrip("?").strip()
        if not body:
            return None

        parsed = self._scheduling_body(body, now)
        if parsed is None:
            return None
        title, due_iso, assumed, _duration = parsed

        if not title:
            return None

        return self._stage_reminder_preview(title, due_iso, assumed)

    def _handle_natural_reminder(self, match: re.Match, now: datetime) -> Optional[Tuple[str, str]]:
        closing = match['closing_task']
        body = (closing or match['notify_task'] or match['notify_time'] or match['forget_task']).strip()
        advance = match['advance']
        unresolved = _UNRESOLVED_REMINDER_TIME_RE.search(body) or (
            _NIGHT_RE.search(body) and not _TODAY_RE.search(body)
        ) or (
            match['notify_time'] and _NOTIFY_OFFSET_RE.match(body)
            and not parse_relative_times(body).offsets
        )
        parsed = None if unresolved else self._scheduling_body(
            body, now, require_clock=advance is not None,
        )
        if advance is not None:
            quantity = f"em {advance.strip()}"
            offsets = parse_relative_times(quantity).offsets
            if (parsed is None or len(offsets) != 1 or offsets[0].span != (0, len(quantity))):
                return self._t(
                    "Qual é o horário e com quanta antecedência você quer o lembrete?",
                    "What's the time, and how far in advance should I remind you?",
                ), "REMINDER_CLARIFY"
        if parsed is None:
            return None

        title, due_iso, assumed, _duration = parsed
        title = clean_natural_reminder_title(title, closing=bool(closing))
        if not title:
            return None
        if due_iso is None:
            # A recognisable timing cue with an unresolved value needs the
            # tool fallback. A task with no timing gets a direct question.
            if (match['notify_time'] or has_other_time_expression(body, parse_relative_times(body))
                    or re.search(rf'\b{EARLY_TIME}', body, re.I)):
                return None
            return self._t(
                "Quando você quer receber esse lembrete?",
                "When would you like to be reminded?",
            ), "REMINDER_CLARIFY"
        if advance is not None:
            start = datetime.fromisoformat(due_iso).replace(tzinfo=now.tzinfo)
            due = add_elapsed(start, -offsets[0].delta)
            due_iso = due.isoformat()
            if assumed is not None:
                assumed = due.strftime('%H:%M')
        return self._stage_reminder_preview(title, due_iso, assumed)

    def _stage_reminder_preview(self, title: str, due_iso: Optional[str],
                                assumed: Optional[str]) -> Tuple[str, str]:
        self._pending_action = {
            "type": "create_reminder",
            "args": {"title": title, "due_iso": due_iso},
        }
        self._persist_pending_action()
        return (
            self._human_confirmation_prompt(self._pending_action)
            + self._assumed_time_note(assumed),
            "AGENT_AWAITING_CONFIRMATION",
        )

    def _handle_calendar_regex(
        self, body: str, now: datetime
    ) -> Optional[Tuple[str, str]]:
        """Stage a calendar event from a regex-parsed body.

        Reuses the reminder's shared day/clock and relative-time readers.
        Unlike reminders, calendar events MUST have a start time, so an
        unparseable body returns None and the caller falls through to the
        LLM path where the model can ask the user for a date.
        """
        # Keep a trailing question mark out of the title and clock boundary.
        body = body.strip().rstrip("?").strip()
        if not body:
            return None

        parsed = self._scheduling_body(body, now, event=True)
        if parsed is None:
            return None
        title, start_iso, assumed, duration = parsed

        if not title or not start_iso:
            # No concrete single event. If the body just points at things
            # discussed earlier ("esses jogos", "essas reuniões") with no
            # inline date, the 8B fallback guesses — it was seen lumping three
            # games into one event with a stale time (2026-06-02). Ask for
            # specifics instead of guessing. A non-vague unparseable body
            # (a single event the parser missed) still falls through to the
            # LLM, which can ask for the date itself.
            if self._VAGUE_CALENDAR_RE.search(body):
                return (
                    self._t(
                        "Pra colocar no calendário eu preciso de cada evento com "
                        "data e hora. Me passa um por um — ex.: "
                        "\"Brasil x Marrocos, 13/06 às 23h\".",
                        "To add to the calendar I need each event with a date and "
                        "time. Give me one at a time — e.g.: "
                        "\"Brazil vs Morocco, 06/13 at 11pm\".",
                    ),
                    "CALENDAR_CLARIFY",
                )
            return None

        start = datetime.fromisoformat(start_iso)
        # fromisoformat has a fixed offset; resolve the target date in now's
        # named zone for a duration spanning a clock change.
        if now.tzinfo is not None:
            start = start.astimezone(now.tzinfo)
        end_iso = add_elapsed(start, duration).isoformat()

        self._pending_action = {
            "type": "create_event",
            "args": ensure_event_end({
                "summary": title,
                "start_iso": start_iso,
                "end_iso": end_iso,
            }),
        }
        self._persist_pending_action()
        return (
            self._human_confirmation_prompt(self._pending_action)
            + self._assumed_time_note(assumed),
            "AGENT_AWAITING_CONFIRMATION",
        )
