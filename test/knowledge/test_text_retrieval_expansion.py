"""The ontology expansion in the profile-unit retrieval."""
from types import SimpleNamespace

import pytest

from tools.knowledge import text_retrieval as T
from tools.retrieval import query_expansion as Q

UNITS = [
    {"id": "u1", "person": "Ana Nová", "text": "Natrénovala model na strojový preklad viet.", "concepts": [],
     "source_path": "pages/students/2020/ana_nova/README.md", "line": 3},
    {"id": "u2", "person": "Boris Malý", "text": "Vyskúšal machine translation s knižnicou Fairseq.", "concepts": [],
     "source_path": "pages/students/2020/boris_maly/README.md", "line": 5},
    {"id": "u3", "person": "Cyril Starý", "text": "Pripravil webovú aplikáciu pre študentov.", "concepts": [],
     "source_path": "pages/students/2020/cyril_stary/README.md", "line": 7},
]


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setenv("RETRIEVAL_LEMMATIZER", "off")
    monkeypatch.setenv("RETRIEVAL_RERANKER", "off")
    monkeypatch.setattr(Q, "person_names", lambda: ())


def spec(intent="discovery"):
    return SimpleNamespace(intent=intent, people=[], period=None, topic=None, matches_evidence=lambda row: True)


def ids(question, intent="discovery", version="t1"):
    rows, _, trace = T.retrieve_units(question, {"version": version, "units": UNITS}, spec(intent), limit=10)
    return [r["id"] for r in rows], trace["strategy"]


def test_off_is_the_retrieval_of_today(monkeypatch):
    monkeypatch.delenv("RETRIEVAL_EXPANSION", raising=False)
    found, strategy = ids("Kto robil strojový preklad?")
    assert found == ["u1"] and not strategy.endswith("_expansion")


def test_on_a_synonym_finds_the_unit_that_writes_the_other_word(monkeypatch):
    monkeypatch.setenv("RETRIEVAL_EXPANSION", "synonyms")
    found, strategy = ids("Kto robil strojový preklad?", version="t2")
    assert found[0] == "u1" and "u2" in found and "u3" not in found and strategy.endswith("_expansion")


def test_a_similar_question_is_never_expanded(monkeypatch):
    monkeypatch.setenv("RETRIEVAL_EXPANSION", "synonyms")
    _, strategy = ids("Kto robil strojový preklad?", intent="similar", version="t3")
    assert not strategy.endswith("_expansion")
