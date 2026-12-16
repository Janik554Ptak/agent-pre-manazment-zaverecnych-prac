"""Overview of the whole wiki for evaluative questions that name nobody."""
from __future__ import annotations

import re

from tools.answers.verification.context_policy import normalized

# Evaluative cues, counts are answered by code elsewhere.
EVALUATIVE = re.compile(
    r"\bpodla\s+(?:teba|tvojho|vas|tvojich)\b|\btvoj\w*\s+(?:nazor|hodnoten\w*|odporucan\w*)"
    r"|\b(?:o|pre)?hodnot(?:it|te|i|enie|ime)\w*|\bzhodnot\w*"
    r"|\bnaj(?:vacs\w*\s+prinos|lepsi\w*|lepsie|horsi\w*|horsie|slabsi\w*|slabsie|silnejsi\w*|narocnejsi\w*|"
    r"zaujimavejsi\w*|uzitocnejsi\w*|kvalitnejsi\w*|uspesnejsi\w*|inovativnejsi\w*|prinosnejsi\w*|zlozitejsi\w*|"
    r"perspektivnejsi\w*|vhodnejsi\w*|originalnejsi\w*|prakticke\w*|hodnotnejsi\w*|prepracovanejsi\w*)"
    r"|\bprinos\w*|\bzasluzil\w*|\buplne\s+nov\w*|\bnieco\s+nov\w*"
    r"|\b(?:nedokoncen\w*|nedokonc\w*)\b|\bslab\w*\s+(?:progres\w*|pokrok\w*|vysledk\w*)"
    r"|\bdopadl\w*\s+(?:lepsie|horsie)|\bktor\w*\s+(?:z\s+nich\s+)?(?:je|bola|bol)\s+lepsi\w*")
# The question is about works or students in general.
ABOUT_WORKS = re.compile(r"\b(?:prac\w*|projekt\w*|student\w*|diplomov\w*|bakalar\w*|diplomk\w*|bakalark\w*|tem\w*)\b")
NOT_OVERVIEW = re.compile(r"\b(?:crzp|registr\w*|register|na\s+slovensku|celoslovensk\w*|inych\s+skol\w*|"
                          r"univerzit\w*|fakult\w*|skol\w*|"
                          # Grades, money and private data are not in the records at all.
                          r"znamk\w*|hodnotenie\s+(?:z\s+)?(?:predmet|skusk)\w*|zarab\w*|plat\w*|e-?mail\w*|telefon\w*)\b")
QUOTED = re.compile(r"[\"„“'‚‘][^\"„“”'‚‘’]{3,200}[\"“”'‘’]")
CUE_WORDS = re.compile(
    r"^(?:podla|teba|tvoj\w*|nazor|naj\w+|prinos\w*|zasluzil\w*|uplne|nov\w*|nieco|nedokonc\w*|slab\w*|dopadl\w*|"
    r"lepsi\w*|horsi\w*|hodnot\w*|zhodnot\w*|preco|ostatn\w*|oproti|vysvetli|usudzujes|cohoto|coho|by|bola|bol|"
    r"bolo|mala|mal|mali|ma|maju|je|su|sa|si|ktor\w*|ak\w*|co|ci|kto|ako|a|aj|v|vo|na|o|pre|pri|s|so|z|zo|do|"
    r"od|k|ku|za|pod|nad|alebo|ale|len|iba|aby|tak|ich|ho|jej|jeho|to|ta|ten|tie|tych|tom|tej|praci\w*|prac\w*|"
    r"projekt\w*|student\w*|diplomov\w*|bakalar\w*|diplomk\w*|bakalark\w*|zaverecn\w*|tem\w*|wiki|zp|kemt|"
    r"dosiahl\w*|priniesl\w*|vyriesil\w*|riesil\w*|robil\w*|usudz\w*|podla|cim|com|preco|dovod\w*|pokracovan\w*|"
    r"firm\w*|prax\w*|zaklad\w*|dokumentovan\w*|zdokumentovan\w*|postup\w*|vysledk\w*|progres\w*|pokrok\w*|"
    r"porovn\w*|dve|dvoch|dvom|ostatnym|ostatnymi|mohla|mohol|mohli|moze|mozu|stoji|stala|uzitocn\w*|"
    r"kandidat\w*|spolupra\w*|niek\w*|robi\w*|zostal\w*|sposob\w*|namer\w*|dosiah\w*|odporucil\w*|konzult\w*|"
    r"existujuce\w*|riesenie|aplikovala|aplikoval\w*|neaplikoval\w*|nie|nielen|technicky|technick\w*|narocn\w*|"
    r"zaujimav\w*|zasluz\w*|dobr\w*|zl\w*|velk\w*|mal\w*|vacs\w*|novu|nove|novy|nova|uplne)$")


def is_overview(question: str, *, named: bool, context: bool) -> bool:
    """An evaluative question about the works of the wiki in general, with no person and no conversation."""
    if named or context:
        return False
    low = normalized(QUOTED.sub(" ", question))  # A quoted work title is no evaluation.
    return bool(EVALUATIVE.search(low) and ABOUT_WORKS.search(low) and not NOT_OVERVIEW.search(low))


def _stem(word: str) -> str:
    return word[: max(3, min(6, len(word) - 2))]


def _words(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", normalized(text)))


def _labels(card: dict) -> set[str]:
    """Words of what a work is about: tags and work titles."""
    return _words(" ".join([*card["tags"], *[w.get("title") or "" for w in card["works"]]]))


def _haystack(card: dict) -> set[str]:
    return _labels(card) | _words(" ".join(r["text"] for r in card["assignment"] + card["result"] + card["progress"]))


def topic_words(question: str, cards: list[dict]) -> list[str]:
    """The topic words of an evaluative question, empty for the whole wiki."""
    from tools.crzp.answering.understand import STOP_FOLDED, generic_only
    labels = set().union(*(_labels(c) for c in cards)) if cards else set()
    words = re.findall(r"[a-z0-9]+", normalized(question))
    return [w for w in dict.fromkeys(words) if len(w) >= 2 and w not in STOP_FOLDED and not CUE_WORDS.match(w)
            and not generic_only(w) and any(label.startswith(_stem(w)) for label in labels)]


def topic_cards(question: str, cards: list[dict]) -> tuple[list[dict], list[str], bool]:
    """Cards of the students whose records name the topic, else all."""
    words = topic_words(question, cards)
    if not words:
        return cards, [], True
    stems = [_stem(w) for w in words]
    hay = {id(c): _haystack(c) for c in cards}
    every = [c for c in cards if all(any(h.startswith(s) for h in hay[id(c)]) for s in stems)]
    if every:
        return every, words, True
    some = [c for c in cards if any(any(h.startswith(s) for h in hay[id(c)]) for s in stems)]
    return (some, words, False) if some else (cards, words, False)


def overview(question: str) -> dict:
    """The records of each student and what the wiki does not record."""
    from tools.agent_tools.cards import overview_text, student_cards
    cards = student_cards()
    chosen, words, exact = topic_cards(question, cards)
    lines, urls = overview_text(chosen)
    if words and len(chosen) < len(cards):
        scope = (f"Profily študentov ZP Wiki (KEMT FEI TUKE), ktorých záznamy spomínajú „{' '.join(words)}“"
                 + ("" if exact else " (aspoň jedno zo slov)") + f": {len(chosen)} z {len(cards)}.")
    elif words:
        scope = (f"Žiadny profil ZP Wiki výslovne nespomína „{' '.join(words)}“; nižšie sú všetky profily "
                 f"študentov ({len(cards)}).")
    else:
        scope = f"Všetky profily študentov ZP Wiki (KEMT FEI TUKE): {len(cards)}."
    text = (scope + "\n\nZP Wiki neobsahuje hodnotenie prác (známky, posudky ani poradie). Porovnať ich možno len "
            "podľa toho, čo profily zapisujú: názov a typ práce, vedúci, tagy a koľko výsledkov, pokroku a "
            "stretnutí je zapísaných (počet záznamov nie je kvalita práce).\n\n" + lines)
    return {"text": text, "urls": urls, "count": len(chosen)}
