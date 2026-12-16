"""Rules that fill in a question plan from the ontology without a model."""
from __future__ import annotations

import re

from tools.answers.verification.context_policy import normalized

QUOTED = re.compile(r'[„“”"]([^„“”"]{3,})[„“”"]')
NAMED = re.compile(r"\b(?:s\s+n[áa]zvom|n[áa]zvom|n[áa]zov\s+pr[áa]ce)\s+(.+?)\s*\??\s*$", re.I)
# The unrecorded attributes, where the first match wins.
MISSING = (
    ("ram", r"\bram\b|\boperacn\w*\s+pamat"),
    ("ip_address", r"\bip\s+adres\w*|\bip\b"),
    ("gpu_model", r"\bmodel\w*\s+gpu\b|\bgpu\b|\bgraficka\s+karta|\bgrafick\w*\s+kart\w*"),
    ("dataset_size", r"\bvelkost\w*\s+v\s+(?:gb|mb|tb)\b|\bkolko\s+(?:gb|mb|tb)\b(?!\s+ram)"),
    ("phone", r"\btelefon\w*|\bcislo\s+mobil\w*|\bmobil\w*\s+cislo"),
    ("address", r"\badres\w*|\bbyva\b|\bbydlisk\w*|\bkde\s+byva"),
    ("salary", r"\bplat\b|\bzaraba\w*|\bmzd\w*"),
    ("grade", r"\bznamk\w*|\bhodnoteni\w*\s+(?:prace|obhajoby)"),
    ("birth_number", r"\brodne\s+cislo|\brodneho\s+cisla"),
)


# Generic words before an excluded name.
GENERIC = ("kniznic", "nastroj", "framework", "model", "jazyk", "databaz", "platform", "metod", "technologi")


def plan_title(question: str) -> str | None:
    named = NAMED.search(question.strip())  # after "s názvom": the whole rest, quotes inside it included
    if named:
        text = named.group(1).strip().rstrip("?.!").strip()
        quoted = QUOTED.match(text)
        return (quoted.group(1).strip() if quoted else text) or None
    quoted = QUOTED.search(question)
    return quoted.group(1).strip() if quoted else None


def excluded(question: str) -> list[str]:
    from tools.crzp.answering.understand import excluded_terms
    out = []
    for term in excluded_terms(question):
        words = term.split()
        while len(words) > 1 and words[0].startswith(GENERIC):
            words = words[1:]
        out.append(" ".join(words))
    return list(dict.fromkeys(t for t in out if t))


def missing_attribute(question: str) -> str | None:
    low = normalized(question)
    return next((name for name, pattern in MISSING if re.search(pattern, low)), None)


def concepts(question: str, *, title: str | None = None, exclude: list[str] = ()) -> list[str]:
    """Concept ids of the question without the title and exclusions."""
    from tools.retrieval.query_expansion import find_concepts
    text = question.replace(title, " | ") if title else question
    return [found["id"] for found in find_concepts(text)
            if not all(any(normalized(m) in term for term in exclude) for m in found["matched"])]


def fill(plan, question: str | None = None):
    """A copy of the plan with the ontology fields filled."""
    from tools.answers.planning.question_plan import Condition
    question = question or plan.question
    title = plan_title(question)
    exclude = excluded(question)
    known = {normalized(c.quote) for c in plan.conditions if c.kind == "exclusion"}
    conditions = list(plan.conditions) + [Condition(kind="exclusion", quote=t) for t in exclude if t not in known]
    missing = missing_attribute(question)
    # "Koľko GB RAM…" asks for a quantity that is not recorded, not for a count of people or works.
    presentation = "brief" if missing and plan.presentation == "count" else plan.presentation
    return plan.model_copy(update={"concepts": concepts(question, title=title, exclude=exclude), "title": title,
                                   "missing_attribute": missing, "conditions": conditions, "presentation": presentation})


def rules_plan(question: str, catalog):
    """The rules-only plan without a model."""
    from tools.answers.planning.question_plan import build_question_plan
    return fill(build_question_plan(question, catalog).spec, question)
