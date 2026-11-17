"""
Conversation flow-control regexes — patterns matched against user
replies to an existing prompt, not against new commands.

  - APPROVAL_RE / DENIAL_RE — whole-message replies used by offers,
    routing and the voice listener.
  - read_confirmation_reply — replies to staged actions and internet grants.
  - SILENCE_RE — "cala a boca" / "stop" mid-utterance interrupt.
    Drops a flag file the voice listener checks between SSE chunks
    and kills any active `say` subprocess.
  - ALL_REF_RE — "todos" / "all" reply used in batch operations
    (approve-all / reject-all studies).

Patterns kept verbatim from the previous `commands.py` grab-bag.
Edit here, not in the orchestrator.
"""
from __future__ import annotations

import re
import unicodedata
from enum import Enum


# Approval/denial regexes tolerate any common wrapping punctuation
# users might type: quotes, parentheses, backticks. The CLI/iOS
# shortcut sometimes carry these over from tutorial examples and
# bare "'sim'" or "(sim)" used to silently break the match.
# Expanded 2026-05-19: typo tolerance + Brazilian/mineiro variants
# (beleza, bão, fechado, ta bom, isso aí, manda ver, pode crer).
# Expanded 2026-06-11 (M1-A4): the punctuated-ack family — "valeu!",
# "show!", "perfeito.", "blz", "got it" — replies real users give to a
# confirmation prompt. They used to die as "[SYSTEM ERROR] Empty input."
# (strip_vocatives ate them); after that fix they'd fall to the
# anything-else branch, which DROPS the staged action — worse. With an
# action staged the prompt just asked sim/não, so these read as YES.
# Trailing comma allowed too ("ok," / "okay,").
APPROVAL_RE = re.compile(
    r"^[\"'`(\[]?(?:"
    r"sim|ssim|"
    r"yes|yse|yess|ys|"
    r"ok|okay|kk|"
    r"claro|"
    r"autorizo|autoriza|"
    r"permito|permite|"
    r"pode|pode mandar|pode crer|"
    r"vai|"
    r"libera|liberado|"
    r"tudo bem|tudo ok|"
    r"beleza|belez[ao]|blz|"
    r"b[aã]o|bao|"
    r"fechad[oa]|fechou|"
    r"ta bom|t[áa] bom|tabom|"
    r"isso a[ií]|"
    r"manda ver|"
    r"manda|"
    r"valeu|vlws?|"
    r"show|"
    r"perfeito|"
    r"got it|"
    r"confirmo|confirma"
    r")[\"'`)\]]?[.!,]?$",
    re.IGNORECASE,
)

# Expanded 2026-05-19: typo tolerance + colloquial variants
# (esquece, deixa, nada disso, melhor não).
_DENIAL_WORDS = (
    r"n[aã]o|naum|naao|"
    r"no|nope|nada|"
    r"cancela|cancel|cancelar|"
    r"negativo|"
    r"nem|"
    r"deixa(?:\s+pra\s+l[aá])?|deixa quieto|"
    r"esquece|esquec[ea]|"
    r"nada disso|"
    r"melhor n[aã]o|n[aã]o quero|"
    r"abort|aborta"
)
DENIAL_RE = re.compile(rf"^[\"'`(\[]?(?:{_DENIAL_WORDS})[\"'`)\]]?[.!]?$",
                       re.IGNORECASE)


class ConfirmationReply(Enum):
    YES = "yes"
    NO = "no"
    UNCLEAR = "unclear"
    NOT_AN_ANSWER = "not-an-answer"


_YES_WORDS = (
    r"por favor|go ahead|manda ver|sim|ssim|yes|yse|yess|ys|claro|pode|"
    r"autorizo|autoriza|confirmo|confirma|isso|ok|yeah|yep|sure|please"
)
_YES_START = re.compile(rf"(?:{_YES_WORDS})\b")
# "não me deixa esquecer de X" is a new reminder (194), not a "não".
_NO_START = re.compile(rf"(?:{_DENIAL_WORDS})\b(?! me deix[ae] esquecer\b)")
_YES_TAIL_WORDS = rf"(?:{_YES_WORDS}|obrigado|obrigada|valeu|thanks|po|ai|entao ta|entao)"


def _regular_ar(stem: str, e_stem: str | None = None) -> str:
    """Match regular Portuguese -ar forms after accent folding."""
    return (
        rf"(?:{stem}(?:o|a|as|amos|ais|am|ava|avas|avamos|aveis|avam|"
        rf"ei|aste|ou|astes|aram|ara|aras|aramos|areis|"
        rf"ar|ares|ardes|arem|arei|arao|aremos|aria|arias|ariamos|arieis|ariam|"
        rf"asse|asses|assemos|asseis|assem|ando|ad[oa]s?)|"
        rf"{e_stem or stem}(?:e|es|emos|eis|em))"
    )


_PS5 = r"(?:o ps5|the ps5|ps5|ele|it)"
_INTERNET = r"(?:(?:a |the )?internet|(?:o )?acesso|it)"
_RESTATEMENTS = {
    "ps5_standby": (
        rf"(?:{_regular_ar('deslig', 'desligu')}|{_regular_ar('apag', 'apagu')})(?: {_PS5})?"
        rf"|{_regular_ar('coloc', 'coloqu')}(?: {_PS5} em repouso| em repouso(?: {_PS5})?)"
        rf"|(?:turn(?:s|ed|ing)?(?: {_PS5})? off|turn(?:s|ed|ing)? off {_PS5})"
        rf"|(?:shut(?:s|ting)?(?: {_PS5})? down|shut(?:s|ting)? down {_PS5})"
        rf"|put(?:s|ting)?(?: {_PS5})? in rest mode"
    ),
    "send_email": (
        rf"(?:{_regular_ar('mand')}|{_regular_ar('envi')})(?: (?:o )?e-?mail| a mensagem| ele)?"
        r"|(?:send|sends|sent|sending)(?: it| the e-?mail| the message)?"
    ),
    "internet_lease": (
        rf"(?:{_regular_ar('lig', 'ligu')}|{_regular_ar('liber')})(?: {_INTERNET})?"
        rf"|enable[sd]?(?: {_INTERNET})?|enabling(?: {_INTERNET})?"
        rf"|(?:turn(?:s|ed|ing)?(?: {_INTERNET})? on|turn(?:s|ed|ing)? on {_INTERNET})"
    ),
    # These refer back to the preview without naming a different action.
    None: (
        r"(?:faz|faco|fazes|fazemos|fazeis|fazem|fazer|fazendo|feito|"
        r"faca|facas|facamos|facais|facam|fiz|fez|fizestes?|fizemos|fizeram|"
        r"fazia(?:s|mos|m)?|fara(?:s|o|mos)?|farei|fareis|faria(?:s|mos|m)?|"
        r"fizer(?:a|as|es|mos|des|am|em)?|fizesse(?:s|mos|is|m)?)(?: isso)?"
        r"|(?:do|does|did|doing|done) it"
    ),
}

_YES_TAIL = {
    action: re.compile(
        rf"(?:{_YES_TAIL_WORDS} )*(?:{pattern}|{_RESTATEMENTS[None]})"
        rf"(?: {_YES_TAIL_WORDS})*|{_YES_TAIL_WORDS}(?: {_YES_TAIL_WORDS})*"
    )
    for action, pattern in _RESTATEMENTS.items()
}

_DOUBTFUL_END = re.compile(r"(?:\?|…|\.\.)[\s\"'`)\]!.?…]*$")


def read_confirmation_reply(
    text: str, action_type: str | None = None, *, legacy_text: str = "",
) -> ConfirmationReply:
    """Read a pending reply, allowing at most one action-specific restatement."""
    folded = "".join(
        char for char in unicodedata.normalize("NFD", text.casefold())
        if not unicodedata.combining(char)
    )
    folded = folded.strip().lstrip("\"'`([").rstrip(" .!?,…\"'`)]")
    folded = " ".join(folded.replace(",", " ").split())
    if _NO_START.match(folded):
        return ConfirmationReply.NO
    yes = _YES_START.match(folded)
    if yes:
        # A yes that ends in doubt ("sim?", "ok…") is never authority
        # (task 142): ask again instead.
        if _DOUBTFUL_END.search(text):
            return ConfirmationReply.UNCLEAR
        tail = folded[yes.end():].strip()
        if not tail or _YES_TAIL.get(action_type, _YES_TAIL[None]).fullmatch(tail):
            return ConfirmationReply.YES
        return ConfirmationReply.UNCLEAR
    # Preserve existing stand-alone acknowledgements and bare replies after
    # a dispatch vocative. A longer acknowledgement requires an explicit yes.
    if APPROVAL_RE.fullmatch(text.strip()) or APPROVAL_RE.fullmatch(legacy_text):
        return ConfirmationReply.YES
    if DENIAL_RE.fullmatch(legacy_text.rstrip(" .!?,…")):
        return ConfirmationReply.NO
    return ConfirmationReply.NOT_AN_ANSWER

# Interrupt the voice listener's current speech mid-utterance.
# Drops a flag file the listener checks between SSE chunks AND kills
# any active `say` subprocess. Use `cx cala` or any of the variants.
SILENCE_RE = re.compile(
    r"^(?:cala(?:r)?|cale(?:\s+a\s+boca)?|"
    r"sil[êe]ncio|silencio|"
    r"fica\s+quieto|quieto|chega|"
    r"para\s+de\s+falar|"
    r"stop(?:\s+(?:talking|speaking))?|shut\s+up)$",
    re.IGNORECASE,
)

# Batch reference — user replied "todos" / "all" to a list prompt
# (approve-all studies, reject-all studies, etc).
ALL_REF_RE = re.compile(
    r"^(?:todos|tudo|all|everything)$",
    re.IGNORECASE,
)
