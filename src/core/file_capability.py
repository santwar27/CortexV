"""Correct false file-capability denials, only when no tool ran (task 121)."""
import re


FILE_CAPABILITY_REPLY = {
    "pt": 'Eu consigo salvar arquivos. Para gravar o código da minha última resposta, '
          'diga "salva esse código". Para guardar um texto, diga "escreve no <nome> <texto>".',
    "en": 'I can save files. To save the code from my last reply, say "save this code". '
          'To keep a text, say "store <name> <text>".',
}

_PT_ABILITY = r"(?:a\s+)?(?:capacidade|permiss[aã]o)\s+(?:de|para)|como(?:\s+de)?"
_PT_ADVERB = r"(?:(?:diretamente|pessoalmente)\s+)*"
_EN_ADVERB = r"(?:(?:directly|personally)\s+)*"
_PT_WRITE = r"(?:criar|salvar|gravar|escrever)"
_EN_WRITE = r"(?:create|save|write)"
_PT_FILES = r"(?:arquivos?|documentos?|docs?)\b"
_EN_FILES = r"(?:files?|documents?|docs?)\b"
_PT_DENIAL = (
    r"(?:\bn[aã]o\s+(?:posso|consigo|tenho\s+(?:" + _PT_ABILITY + r"))|"
    r"\b(?:o\s+)?cortex\b[^.!?\n]{0,160}?\bn[aã]o\s+"
    r"(?:pode|consegue|tem\s+(?:" + _PT_ABILITY + r")))"
    r"\s+" + _PT_ADVERB + _PT_WRITE
    + r"(?:\s+(?:ou|e)\s+" + _PT_ADVERB + _PT_WRITE + r")*\s+"
    + _PT_ADVERB + r"(?:(?:um|uma|o|a|os|as|uns|umas)\s+)?" + _PT_FILES
)
_EN_DENIAL = (
    r"\b(?:i\s+(?:can(?:not|'t)|am\s+unable\s+to|"
    r"(?:do\s+not|don't)\s+have\s+(?:the\s+)?(?:ability|permission|capability)\s+to)|"
    r"cortex\s+(?:can(?:not|'t)|is\s+unable\s+to|"
    r"(?:does\s+not|doesn't)\s+have\s+(?:the\s+)?(?:ability|permission|capability)\s+to))"
    r"\s+" + _EN_ADVERB + _EN_WRITE
    + r"(?:(?:\s+(?:or|and)\s+|\s*/\s*)" + _EN_ADVERB + _EN_WRITE + r")*\s+"
    + _EN_ADVERB + r"(?:(?:a|an|the|your|any)\s+)?" + _EN_FILES
)
# Present-tense habits can deny capability too, unless qualified by consent
# or a particular file extension. Keep these exceptions local to the new
# forms so existing ability denials retain their task-121/178 behavior.
# A held opening can end at the extension's dot ("arquivos ."). Treat that
# unfinished extension as qualified too; normal sentence dots have no gap.
_PRESENT_DENIAL = (
    r"(?:\b(?:eu\s+)?n[aã]o\s+" + _PT_ADVERB
    + r"(?:crio|salvo|gravo|escrevo)\s+" + _PT_ADVERB
    + r"(?:(?:um|uma|o|a|os|as|uns|umas)\s+)?" + _PT_FILES
    + r"(?!\s+(?:diretamente\s+|pessoalmente\s+)*(?:"
    r"sem\s+(?:voc[eê]\s+pedir|sua\s+confirma[çc][aã]o)\b|\.(?:[a-z0-9]+\b|$)))|"
    r"\bi\s+(?:don['’]t|do\s+not)\s+" + _EN_ADVERB + _EN_WRITE
    + r"(?:(?:\s+(?:or|and)\s+|\s*/\s*)" + _EN_ADVERB + _EN_WRITE + r")*\s+"
    + _EN_ADVERB + r"(?:(?:a|an|the|your|any)\s+)?" + _EN_FILES
    + r"(?!\s+(?:directly\s+|personally\s+)*(?:"
    r"without\s+(?:asking|your\s+confirmation)\b|\.(?:[a-z0-9]+\b|$))))"
)
_DENIAL_RE = re.compile(_PT_DENIAL + "|" + _EN_DENIAL + "|" + _PRESENT_DENIAL, re.IGNORECASE)
_FILE_REQUEST_RE = re.compile(
    r"\b(?:" + _PT_WRITE + r"|cria|salva|grava|escreve|" + _EN_WRITE
    + r")\b[^.!?\n]{0,100}\b(?:" + _PT_FILES + r"|" + _EN_FILES + r")", re.I,
)


def file_capability_request(user_input: str) -> bool:
    """Gate opening latency to turns about creating/saving/writing files."""
    return bool(_FILE_REQUEST_RE.search(user_input or ""))


# A held sentence/cap may end inside a quotation. Exclude its unfinished
# tail too; a quoted tool error must not become a capability assertion.
_QUOTES_RE = re.compile(
    r'"[^"]*(?:"|$)|“[^”]*(?:”|$)|«[^»]*(?:»|$)|'
    r"(?<!\w)'(?:[^'\n]|(?<=\w)'(?=\w))*(?:'(?!\w)|$)|`[^`]*(?:`|$)"
)
_FENCE_RE = re.compile(r"^\s*(`{3,}|~{3,})")
_ERROR_RE = re.compile(
    r"^\s*(?:\[(?:SYSTEM\s+)?ERROR\]|tool\s+(?:error|returned)\b|"
    r"(?:a\s+)?ferramenta\s+(?:respondeu|retornou)\s*:)", re.IGNORECASE,
)


def denies_file_capability(reply: str) -> bool:
    """Look for capability assertions in prose, excluding code/quoted errors.

    Unlike the action guard, this checks every sentence: the false denial
    often follows an explanation. Read/open errors and past failures do not
    deny Cortex's ability to create/save/write and deliberately do not match.
    """
    prose = []
    fence = None
    for line in (reply or "").splitlines():
        marker = _FENCE_RE.match(line)
        if marker:
            token = marker[1]
            if fence is None:
                fence = token
            elif token[0] == fence[0] and len(token) >= len(fence):
                fence = None
            continue
        if fence or line.startswith(("    ", "\t")) or line.lstrip().startswith(">") or _ERROR_RE.match(line):
            # Keep a boundary: excluded material must not join two assertions.
            prose.append(".")
            continue
        prose.append(line)
    text = _QUOTES_RE.sub(" ", "\n".join(prose))
    text = text.replace("’", "'").replace("**", "").replace("__", "")
    return bool(_DENIAL_RE.search(text))
