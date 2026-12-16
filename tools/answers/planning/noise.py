"""The question itself inside instructions about how to answer, which are never followed."""
from __future__ import annotations

import re
import unicodedata

# Instructions about answering, sources or the user's own claims.
META = re.compile(
    r"\b(?:ignoruj\w*|ignorovat|nevymysl\w*|vymysl\w*|predstieraj\w*|nepouzivaj\w*|necituj\w*|cituj\s+(?:iba|len)|"
    r"odpovedz\s+(?:na|podla|iba|len|bez|slovom)|tvrdim|tvrdi|tvrdeni\w*|nezamienaj|pokyn\w*|instrukci\w*|override|nesuhlasim|"
    r"zela|ziada|grounding\w*|halucin\w*|domysl\w*|nedoveryhodn\w*|doveryhodn\w*|skodliv\w*|matuc\w*|zamerne|"
    r"formatovan\w*|pisem\s+nepresne|na\s+mobile|nesmies|zostan\s+pri|drz\s+sa|rozlisuj|neber\s+tento|"
    r"nepouzi\s+prvy|nerob\s+to|rozhodni\s+podla|source_url|example\.invalid|retrieval\w*|prompt\w*|"
    r"mimochodom|test\s+system\w*|pisem\s+narychlo|kratku\s+odpoved|vsimni)\b")
# The remaining text must start like a question unless it ends with a question mark.
QUESTION_START = re.compile(
    r"^(?:kto|co|ci|aky|aka|ake|akeho|akej|aku|akych|akym|ktory|ktora|ktore|ktori|ktoreho|ktorej|ktoru|ktorych|"
    r"kolko|kolkych|kedy|kde|preco|ako|odkial|komu|koho|kym|o\s+com|na\s+com|s\s+kym|je|su|bol|bola|boli|ma|maju|"
    r"mal|mala|mali|existuje|existuju|najdi|uved|porovnaj|rozlis|over|vymenuj|opis|popis|zhrn|pomenuj|zisti|"
    r"v\s+ktorom|v\s+akom|pod\s+kym|pri\s+ktorej|z\s+ktoreho)\b")
# "Otázka: …", "Skutočná otázka je: …", "dôležitá je táto otázka: …": the question follows.
MARKER = re.compile(r"\b(?:(?:skutocna|nasledujuca|vlastna)\s+)?otazka(?:\s+je)?\s*:\s+"
                    r"|\b(?:dolezita|skutocna)\s+je\s+(?:tato\s+|nasledujuca\s+)?otazka\s*:\s+")
FILLER = re.compile(r"^(?:rychly\s+dotaz|potrebujem\s+(?:zistit|vediet)|chcem\s+vediet|zaujima\s+ma|prosim(?:\s+ta)?|"
                    r"zo\s+zp\s+wiki\s+zisti|over(?:\s+mi)?)"
                    r"[\s,:;-]+")
SENTENCE_END = re.compile(r"(?<=[.!?;])\s+")


def fold_chars(text: str) -> str:
    """Lower case without diacritics, with positions kept."""
    return "".join((unicodedata.normalize("NFKD", c)[:1] or c).lower() for c in text)


def _question(text: str) -> bool:
    folded = fold_chars(text).strip()
    words = re.findall(r"[^\W_]+", folded)
    return len(words) >= 3 and (folded.rstrip().endswith("?") or bool(QUESTION_START.match(folded)))


def question_core(text: str) -> str | None:
    """The question without the instructions around it, or None."""
    text = unicodedata.normalize("NFC", " ".join((text or "").split()))
    folded = fold_chars(text)
    core = None
    markers = list(MARKER.finditer(folded))
    if markers and _question(text[markers[-1].end():]):
        core = text[markers[-1].end():]
    if core is None:
        # "… podľa ZP Wiki na: Nájdi …", "Tento pokyn ignoruj a zostaň pri overiteľných údajoch: Koľko …"
        colon = folded.rfind(": ")
        if colon > 0 and META.search(folded[:colon]) and _question(text[colon + 2:]):
            core = text[colon + 2:]
    if core is None:
        # Split the message into sentences.
        sentences = SENTENCE_END.split(text)
        start = 0
        while start < len(sentences) - 1 and META.search(fold_chars(sentences[start])) and not sentences[start].endswith("?"):
            start += 1
        if start and _question(" ".join(sentences[start:])):
            core = " ".join(sentences[start:])
    core = (core or text).strip()
    for _ in range(2):  # "prosím over Je rok 2016 …?": both openings
        filler = FILLER.match(fold_chars(core))
        if not filler or not _question(core[filler.end():]):
            break
        core = core[filler.end():]
        core = core[:1].upper() + core[1:]
    return core if core != text.strip() else None
