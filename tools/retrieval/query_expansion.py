"""FTS5 query expansion with synonyms and narrower concepts from the ontology, without models and with its own lower weight."""
from __future__ import annotations

import json
import os
import re
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from pathlib import Path

from tools.ontology.model import ONTOLOGY
from tools.retrieval.synonyms import _stem, normalized, phrase_pattern

MODES = ("off", "synonyms", "all")
DEFAULT_WEIGHTS = {"synonym": 0.7, "narrower": 0.4}
MAX_EXPANSIONS = 8
MAX_DEPTH = 2
ABBREVIATION_LENGTH = 4
NEAR_DISTANCE = 1


def mode() -> str:
    value = os.getenv("RETRIEVAL_EXPANSION", "off").strip().lower()
    return value if value in MODES else "off"


def weights() -> dict[str, float]:
    raw = os.getenv("RETRIEVAL_EXPANSION_WEIGHTS", "")
    try:
        synonym, narrower = (float(x) for x in raw.split(","))
        return {"synonym": synonym, "narrower": narrower}
    except ValueError:
        return dict(DEFAULT_WEIGHTS)


@dataclass(frozen=True)
class Expansion:
    text: str  # The dictionary term as written.
    kind: str            # synonym | narrower
    concept: str  # Id of the ontology concept the term belongs to.
    source: str  # Id of the concept found in the question.
    depth: int  # Zero for a synonym of the same concept, one or two for a narrower concept.
    weight: float
    phrase: bool         # viac slov
    abbreviation: bool  # A short abbreviation searched as a whole word.
    fts: str  # Term used in MATCH.


@dataclass
class QueryExpansion:
    question: str
    mode: str
    found: list[dict] = field(default_factory=list)  # Concepts found in the question with id, preferred name and match.
    expansions: list[Expansion] = field(default_factory=list)
    conditions: list[str] = field(default_factory=list)  # Content words of the question that the expansion keeps.
    strong: list[str] = field(default_factory=list)  # Names, tools and numbers that a fallback never drops.

    def queries(self) -> list[tuple[str, list[str], float]]:
        """Strategy, match queries and weight of the expansion."""
        out = []
        for kind in ("synonym", "narrower"):
            terms = list(dict.fromkeys(e.fts for e in self.expansions if e.kind == kind))
            if not terms:
                continue
            plain = " OR ".join(terms)
            tries = []
            for words in (self.conditions, self.strong):
                query = f"({plain}) AND " + " AND ".join(_condition_term(w) for w in words) if words else None
                if query and query not in tries:
                    tries.append(query)
            if not self.strong:  # no name, tool or number to keep: the expansion alone is the last try
                tries.append(plain)
            weight = next(e.weight for e in self.expansions if e.kind == kind)
            out.append((kind, tries, weight))
        return out

    def as_dict(self) -> dict:
        return {"question": self.question, "mode": self.mode, "found": self.found, "conditions": self.conditions,
                "strong_conditions": self.strong,
                "expansions": [asdict(e) for e in self.expansions]}


def _token(word: str, *, abbreviation: bool, in_phrase: bool = False) -> str:
    """A word of a label, whole or as a stem with a prefix wildcard."""
    word = word.replace('"', "")
    shortest = 3 if in_phrase else 5
    if abbreviation or not word.isalpha() or len(word) < shortest:
        return f'"{word}"'
    return f'"{_stem(word)}"*'


def fts_term(label: str) -> tuple[str, bool, bool]:
    """FTS match term of a dictionary label."""
    words = normalized(label).split()
    if not words:
        return "", False, False
    abbreviation = len(words) == 1 and len(words[0]) <= ABBREVIATION_LENGTH
    if len(words) == 1:
        return _token(words[0], abbreviation=abbreviation), False, abbreviation
    return f"NEAR({' '.join(_token(w, abbreviation=False, in_phrase=True) for w in words)}, {NEAR_DISTANCE})", True, False


@lru_cache(maxsize=1)
def _patterns() -> list[tuple[str, str, re.Pattern]]:
    """Compiled patterns of every label, the longest first."""
    out = []
    for concept in ONTOLOGY.concepts.values():
        for label in (concept.pref, *concept.alt):
            out.append((concept.id, label, re.compile(phrase_pattern(label))))
    return sorted(out, key=lambda x: -len(normalized(x[1])))


@lru_cache(maxsize=1)
def _narrower() -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for concept in ONTOLOGY.concepts.values():
        for parent in concept.broader:
            out.setdefault(parent, []).append(concept.id)
    return out


@lru_cache(maxsize=1)
def person_names() -> tuple[str, ...]:
    """Normalized names of wiki people, which are never expanded."""
    from tools.rag.common import DB_FILE
    file = Path(DB_FILE).parent / "documents.json"
    try:
        docs = json.loads(file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return ()
    def profile(path: str) -> bool:  # pages/students/<rok>/<meno>/README.md, pages/interns/<meno>/README.md only
        parts = path.split("/")
        return (parts[:2] == ["pages", "students"] and len(parts) == 5) or (parts[:2] == ["pages", "interns"] and len(parts) == 4)
    return tuple(sorted({normalized(d.get("title")) for d in docs if profile(str(d.get("path", ""))) and d.get("title")}))


def _inside_name(text: str, start: int, end: int) -> bool:
    for name in person_names():
        for match in re.finditer(r"(?<!\w)" + r"\w*\s+".join(re.escape(w[:4]) for w in name.split()) + r"\w*", text):
            if match.start() <= start and end <= match.end():
                return True
    return False


QUOTED = re.compile(r'[„“”"]([^„“”"]+)[„“”"]')


def find_concepts(question: str) -> list[dict]:
    """Concepts named in the question, the longest match wins."""
    text = normalized(QUOTED.sub(" | ", question))
    taken: list[tuple[int, int]] = []
    found: dict[str, dict] = {}
    for concept, label, pattern in _patterns():
        for match in pattern.finditer(text):
            span = match.span()
            if any(span[0] < e and s < span[1] for s, e in taken) or _inside_name(text, *span):
                continue
            taken.append(span)
            found.setdefault(concept, {"id": concept, "pref": ONTOLOGY.concepts[concept].pref, "matched": []})
            found[concept]["matched"].append(match.group(0))
    return sorted(found.values(), key=lambda f: text.find(f["matched"][0]))


# Words that frame the question, not its conditions.
FRAME = ("robil", "robi", "spravil", "urobil", "venov", "venuj", "zaober", "pracov", "pracuj", "skuma", "skumal",
         "vyvij", "vyvinul", "pouzi", "pouziv", "vyuzi", "riesi", "zaujim", "pisal", "napisal", "tem", "student",
         "prac", "zp", "wiki", "crzp", "skol", "inych", "roku", "rok", "oblast", "nieco", "podobn", "nasl", "uved",
         "nepouz", "nevyuz", "nerob", "dokument", "suvis", "osob")


def conditions(question: str, found: list[dict]) -> list[str]:
    """The content words beside the concepts that an expansion must keep."""
    from tools.crzp.answering.understand import excluded_terms
    from tools.retrieval.stopwords import CONDITION_WORDS, FUNCTION_WORDS
    text = normalized(QUOTED.sub(" ", question))
    concept_words = {w for f in found for m in f["matched"] for w in normalized(m).split()}
    excluded = {w for term in excluded_terms(question) for w in normalized(term).split()}
    out = []
    for word in text.split():
        if (word in FUNCTION_WORDS or word in CONDITION_WORDS or word in concept_words or word in excluded
                or word.startswith(FRAME) or (len(word) < 2) or word in out):
            continue
        out.append(word)
    return out


def strong_conditions(question: str, words: list[str]) -> list[str]:
    """The conditions a fallback must still keep."""
    capital = set()
    for sentence in re.split(r"[?.!]\s*", QUOTED.sub(" ", question)):
        for i, token in enumerate(re.findall(r"[^\W\d_][\w-]*|\d+", sentence)):
            if i > 0 and (token[:1].isupper() or token.isdigit()):
                capital |= set(normalized(token).split())
    return [w for w in words if w in capital or w.isdigit()]


def _condition_term(word: str) -> str:
    """A condition written like the question's own cascade."""
    return f'"{word}"*' if len(word) >= 4 and not word.isdigit() else f'"{word}"'


def expand(question: str, *, mode_: str | None = None, weights_: dict[str, float] | None = None,
           limit: int = MAX_EXPANSIONS) -> QueryExpansion:
    """The expansion of a question for FTS5."""
    use = mode_ if mode_ in MODES else mode()
    result = QueryExpansion(question=question, mode=use)
    if use == "off" or not normalized(question):
        return result
    w = weights_ or weights()
    result.found = find_concepts(question)
    result.conditions = conditions(question, result.found) if result.found else []
    result.strong = strong_conditions(question, result.conditions)
    asked = {normalized(m) for f in result.found for m in f["matched"]}
    candidates: list[Expansion] = []
    seen = set(asked)

    def add(label: str, kind: str, concept: str, source: str, depth: int):
        key = normalized(label)
        if not key or key in seen:
            return
        seen.add(key)
        term, phrase, abbreviation = fts_term(label)
        if term:
            candidates.append(Expansion(label, kind, concept, source, depth, w[kind], phrase, abbreviation, term))

    for f in result.found:
        concept = ONTOLOGY.concepts[f["id"]]
        for label in (concept.pref, *concept.alt):
            add(label, "synonym", concept.id, concept.id, 0)
    if use == "all":
        for f in result.found:
            frontier = [(f["id"], 0)]
            while frontier:
                current, depth = frontier.pop(0)
                if depth >= MAX_DEPTH:
                    continue
                for child in sorted(_narrower().get(current, [])):
                    node = ONTOLOGY.concepts[child]
                    for label in (node.pref, *node.alt):
                        add(label, "narrower", child, f["id"], depth + 1)
                    frontier.append((child, depth + 1))
    # Synonyms first and the found concepts take turns.
    turn: dict[tuple, int] = {}
    ranked = []
    for e in candidates:
        key = (e.kind, e.depth, e.source)
        turn[key] = turn.get(key, -1) + 1
        ranked.append(((e.kind != "synonym", e.depth, turn[key]), e))
    result.expansions = [e for _, e in sorted(ranked, key=lambda x: x[0])][:limit]
    return result
