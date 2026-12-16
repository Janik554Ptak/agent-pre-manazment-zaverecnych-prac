"""Base forms of inflected Slovak names, used only without the model."""
from __future__ import annotations

from tools.crzp.source.parse import fold
import threading

# Ending to nominative replacements in order of preference.
_RULES = [
    ("ovej", ["ová"]), ("ovou", ["ová"]), ("ovú", ["ová"]),                 # Novákovej -> Nováková
    ("skej", ["ská"]), ("ckej", ["cká"]), ("skou", ["ská"]),                # Hronskej -> Hronská
    ("ského", ["ský"]), ("ckého", ["cký"]), ("ého", ["ý"]), ("ému", ["ý"]), ("ým", ["ý"]),  # Malého -> Malý
    ("ovi", ["", "a"]), ("om", ["", "a"]), ("ou", ["a"]),                   # Ptákovi -> Pták, Plevom -> Pleva
    ("a", [""]), ("u", ["a", ""]), ("y", ["a"]), ("e", ["a", ""]),          # Ptáka -> Pták, Galajdu -> Galajda
]
MAX_CANDIDATES = 3


def word_forms(word: str) -> list[str]:
    """Candidate nominatives of one name word, most likely first, the word itself last."""
    low, forms = word.lower(), []
    for ending, replacements in _RULES:
        if low.endswith(ending) and len(low) - len(ending) >= 2:
            for replacement in replacements:
                base = low[: len(low) - len(ending)] + replacement
                if replacement == "" and len(base) >= 3 and base[-1] in "kcrl" and base[-2] not in "aeiouyáéíóúýô":
                    forms += [base[:-1] + "e" + base[-1], base[:-1] + "o" + base[-1]]  # Hládka -> Hládek, Pavla -> Pavol
                forms.append(base)
            break
    forms.append(low)
    seen, result = set(), []
    for form in forms:
        if len(form) >= 2 and fold(form) not in seen:
            seen.add(fold(form))
            result.append(form[:1].upper() + form[1:] if word[:1].isupper() else form)
    return result


def surname_variants(name: str) -> list[str]:
    """Search candidates for the surname of an inflected name: "Daniela Hládka" -> ["Hládek", ...]."""
    words = name.split()
    return word_forms(words[-1])[:MAX_CANDIDATES] if words else []


# Common Slovak nicknames mapped to the first names CRZP writes.
NICKNAMES = {
    "samo": ["Samuel"], "jano": ["Ján"], "janko": ["Ján"], "jozo": ["Jozef"], "jozko": ["Jozef"],
    "peto": ["Peter"], "mato": ["Matej", "Martin"], "miro": ["Miroslav"], "miso": ["Michal"], "tomi": ["Tomáš"],
    "majo": ["Marián", "Mário"], "palo": ["Pavol"], "fero": ["František"], "duro": ["Juraj"], "juro": ["Juraj"],
    "dano": ["Daniel"], "danko": ["Daniel"], "rado": ["Radoslav", "Radovan"], "stano": ["Stanislav"],
    "vlado": ["Vladimír"], "laco": ["Ladislav"], "riso": ["Richard"], "robo": ["Róbert"], "kubo": ["Jakub"],
    "filo": ["Filip"], "ondro": ["Ondrej"], "adko": ["Adam"], "lubo": ["Ľubomír", "Ľuboš"], "maros": ["Maroš"],
    "samko": ["Samuel"], "petko": ["Peter"], "matko": ["Matej", "Martin"], "misko": ["Michal"], "jurko": ["Juraj"],
    "ferko": ["František"], "palko": ["Pavol"], "tomasko": ["Tomáš"], "lukasko": ["Lukáš"],
    "zuzka": ["Zuzana"], "katka": ["Katarína"], "janka": ["Jana"], "evka": ["Eva"], "majka": ["Mária"],
    "danka": ["Daniela"], "lucka": ["Lucia"], "miska": ["Michaela"], "baska": ["Barbora"], "tana": ["Tatiana"],
    "sasa": ["Alexandra", "Alexander"], "nika": ["Nikola", "Veronika"], "peta": ["Petra"],
}
# Case endings a nickname takes after its stem.
_NICK_ENDINGS = {"", "o", "a", "u", "y", "e", "i", "ou", "om", "ovi"}
MAX_FULL_NAMES = 4      # full-name searches of one asked person
MAX_SURNAME_ONLY = 2  # Surname-only searches as the last resort.


def nickname_names(word: str) -> list[str]:
    """First names of a nickname."""
    folded = fold(word)
    names = []
    for nick, full in NICKNAMES.items():
        stem = nick[:-1]
        if folded == nick or folded.startswith(stem) and folded[len(stem):] in _NICK_ENDINGS:
            names += full
    return list(dict.fromkeys(names))


def _capital(name: str) -> str:
    """Capitalize a name typed in lower case."""
    return " ".join(w[:1].upper() + w[1:] for w in name.split())


def name_candidates(model_name: str | None, typed: str) -> tuple[list[str], list[str]]:
    """Search candidates of an asked person, most likely first."""
    words = typed.split()
    full = [_capital(model_name)] if model_name else []
    if len(words) < 2:  # one word: the model's form, then the surname candidates
        return _unique(full)[:1], _unique([_capital(s) for s in word_forms(typed)])[:MAX_SURNAME_ONLY]
    model_words = model_name.split() if model_name and len(model_name.split()) >= 2 else []
    # A name the model kept as typed is already the nominative.
    inflected = not model_words or fold(typed) != fold(model_name)
    rule_surname = _capital(surname_variants(typed)[0])
    rule_first = _capital(word_forms(words[0])[0])
    middle = _capital(" ".join(words[1:-1]))
    join = lambda first, last: " ".join(p for p in (first, middle, last) if p)
    surname = _capital(model_words[-1]) if model_words else rule_surname
    # A nickname is read both in the model's form and as typed.
    nicknames = nickname_names(model_words[0]) if model_words else []
    if not model_words or fold(model_words[0]) != fold(words[0]):
        nicknames = list(dict.fromkeys([*nicknames, *nickname_names(words[0])]))
    if surname.lower().endswith("á") or fold(surname).endswith("ova"):  # a woman: "Jana Nováková" is no "Jano"
        nicknames = [n for n in nicknames if fold(n).endswith("a")]
    surnames = [surname, *([rule_surname] if inflected else [])]
    candidates = [*full, *([join(rule_first, rule_surname)] if inflected else []),
                  *[join(n, s) for n in nicknames for s in _unique(surnames)]]
    return (_unique(candidates)[:MAX_FULL_NAMES],
            [s for s in _unique(surnames) if len(fold(s)) >= 3][:MAX_SURNAME_ONLY])


def _unique(names: list[str]) -> list[str]:
    seen, result = set(), []
    for name in names:
        if name and fold(name) not in seen:
            seen.add(fold(name))
            result.append(name)
    return result


def name_variants(name: str) -> list[str]:
    """Search texts for an inflected name, most likely first."""
    words = name.split()
    surnames = surname_variants(name)
    if len(words) < 2:
        return surnames
    first = word_forms(words[0])[0]
    return list(dict.fromkeys([f"{first} {s}" for s in surnames] + surnames))


# ---- Known names from the local register cache that a misspelled or inflected name may mean
_known = {"stamp": 0.0, "by_first": {}, "first_of": {}, "by_last": {}}
_known_lock = threading.Lock()
KNOWN_REFRESH = 1800
MAX_KNOWN = 3


def _known_index() -> tuple[dict, dict]:
    """Indexes of known names by first name and by its case forms."""
    import time
    from tools.retrieval.person_names import name_token_variants, normalize
    if time.time() - _known["stamp"] > KNOWN_REFRESH:
        with _known_lock:
            if time.time() - _known["stamp"] > KNOWN_REFRESH:
                by_first, first_of, by_last, seen = {}, {}, {}, set()
                try:
                    from tools.crzp.fetch import store
                    from tools.crzp.source.parse import display_name
                    for row in store().cached_rows():
                        for field in ("authors", "supervisors", "opponents"):
                            for raw in row.get(field) or []:
                                shown = display_name(raw)
                                words = normalize(shown).split()
                                key = " ".join(words)
                                if len(words) < 2 or key in seen:
                                    continue
                                seen.add(key)
                                by_first.setdefault(words[0], []).append((words, shown))
                                by_last.setdefault(words[-1], []).append((words, shown))
                    for first in by_first:
                        for form in name_token_variants(first):
                            first_of.setdefault(form, set()).add(first)
                except Exception:
                    by_first, first_of, by_last = {}, {}, {}
                _known.update(stamp=time.time(), by_first=by_first, first_of=first_of, by_last=by_last)
    return _known["by_first"], _known["first_of"]


def _known_surnames() -> dict:
    """Known names indexed by surname."""
    _known_index()
    return _known["by_last"]


def _known_score(words: list[str], known: list[str]) -> int | None:
    """Distance of a known name, where only the surname may be misspelled."""
    from tools.retrieval.person_names import _distance, name_token_variants
    score = 0
    for position, (typed, name) in enumerate(zip(words, known)):
        if typed == name:
            continue
        forms = name_token_variants(name)
        if typed in forms:
            score += 1
        elif position == len(words) - 1 and len(typed) >= 4 and min(
                (_distance(typed, form) for form in forms if abs(len(typed) - len(form)) <= 1), default=2) == 1:
            score += 10
        else:
            return None
    return score


def known_names(typed: str) -> dict:
    """Names of the local register cache the typed name may mean."""
    from tools.retrieval.person_names import normalize
    words = normalize(typed).split()
    empty = {"exact": False, "forms": [], "typos": []}
    if len(words) < 2 or not all(w.isalpha() for w in words):
        return empty
    by_first, first_of = _known_index()
    scored = {}
    last = words[-1]
    for first in first_of.get(words[0], ()):
        for known, shown in by_first.get(first, ()):
            if len(known) != len(words):
                continue
            surname = known[-1]
            if surname[:1] != last[:1] or abs(len(surname) - len(last)) > 4:
                continue  # A misspelled surname keeps its first letter.
            score = _known_score(words, known)
            if score is not None:
                key = " ".join(known)
                if key not in scored or score < scored[key][0]:
                    scored[key] = (score, shown)
    if not scored:
        # The surname is known and the first name is one letter away.
        from tools.retrieval.person_names import _distance, name_token_variants, normalize as fold_name
        surnames = {last, *(" ".join(fold_name(f).split()) for f in word_forms(last))}
        for surname in surnames:
            for known, shown in _known_surnames().get(surname, ()):
                if len(known) != len(words) or known[1:-1] != words[1:-1] or len(words[0]) < 4:
                    continue
                if min((_distance(words[0], f) for f in name_token_variants(known[0])
                        if abs(len(f) - len(words[0])) <= 1), default=2) == 1:
                    scored.setdefault(" ".join(known), (10, shown))
    if not scored:
        return empty
    best = min(score for score, _ in scored.values())
    if best == 0:
        return {**empty, "exact": True}
    names = sorted((shown for score, shown in scored.values() if score == best), key=fold)[:MAX_KNOWN]
    return {**empty, "forms": names} if best < 10 else {**empty, "typos": names}
