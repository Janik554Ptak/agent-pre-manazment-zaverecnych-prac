"""Query expansion by the ontology and its weighted fusion in the FTS search."""
import re
import sqlite3

import pytest

from tools.rag import search_core as C
from tools.retrieval import query_expansion as Q


@pytest.fixture(autouse=True)
def no_people(monkeypatch):
    monkeypatch.setattr(Q, "person_names", lambda: ())


def kinds(expansion):
    return [(e.kind, e.text) for e in expansion.expansions]


def test_a_concept_in_any_case_without_diacritics_is_found():
    for question in ("Kto sa zaoberal strojovým prekladom?", "kto sa zaoberal strojovym prekladom"):
        found = Q.expand(question, mode_="synonyms")
        assert [f["id"] for f in found.found] == ["strojovy_preklad"]
        assert ("synonym", "machine translation") in kinds(found)


def test_a_phrase_of_several_words_is_a_near_group_of_stems():
    term, phrase, abbreviation = Q.fts_term("strojový preklad")
    assert term == 'NEAR("strojov"* "preklad"*, 1)' and phrase and not abbreviation
    assert Q.fts_term("neurónové siete")[0] == 'NEAR("neuronov"* "siet"*, 1)'  # a short word of a phrase gets * too


def test_a_short_abbreviation_is_a_whole_word_without_prefix():
    assert Q.fts_term("AI") == ('"ai"', False, True)
    assert Q.fts_term("LLM")[0] == '"llm"'
    synonyms = Q.expand("Ktorí študenti robili s AI?", mode_="synonyms")
    assert all(not e.fts.endswith("*") for e in synonyms.expansions if e.abbreviation)


def test_a_person_name_is_not_expanded(monkeypatch):
    monkeypatch.setattr(Q, "person_names", lambda: ("strojovy preklad",))  # A name that is also a concept.
    assert Q.expand("Kto je Strojový Preklad?", mode_="all").expansions == []


def test_only_synonyms_and_narrower_concepts_never_broader():
    nets = Q.expand("Kto robil s neurónovými sieťami?", mode_="all")
    texts = [e.text for e in nets.expansions]
    assert "CNN" in texts and "strojové učenie" not in texts and "umelá inteligencia" not in texts
    assert all(e.kind == "synonym" for e in Q.expand("Kto robil s neurónovými sieťami?", mode_="synonyms").expansions)


def test_the_number_of_expansions_is_limited_and_shared_by_the_concepts():
    many = Q.expand("Kto sa venuje rozpoznávaniu reči a NER?", mode_="all")
    assert len(many.expansions) <= Q.MAX_EXPANSIONS
    assert {e.source for e in many.expansions} == {"rozpoznavanie_reci", "rozpoznavanie_pomenovanych_entit"}


def test_empty_question_unknown_topic_and_off_expand_nothing():
    assert Q.expand("", mode_="all").expansions == []
    assert Q.expand("Kto je vedúci práce Jána Ptáka?", mode_="all").expansions == []
    assert Q.expand("Kto sa zaoberal strojovým prekladom?", mode_="off").expansions == []
    assert Q.mode() == "off"  # the default


def test_a_quoted_title_is_an_exact_anchor_and_is_not_expanded():
    titled = Q.expand("Kto sa venuje práci s názvom „Neurónový strojový preklad pomocou knižnice Fairseq“?", mode_="all")
    assert titled.expansions == []


def test_fts_syntax_in_the_question_cannot_change_the_query():
    hostile = Q.expand('Kto robil strojový preklad" OR NEAR( * ^ : (x) NOT y', mode_="synonyms")
    tries = [query for _, queries, _ in hostile.queries() for query in queries]
    assert tries
    con = sqlite3.connect(":memory:")
    con.execute("CREATE VIRTUAL TABLE t USING fts5(text, tokenize='unicode61 remove_diacritics 2', prefix='3 4 5')")
    con.execute("INSERT INTO t VALUES ('strojového prekladu a machine translation')")
    for query in tries:
        assert "NOT" not in query and "^" not in query and ":" not in query and "(x)" not in query
        con.execute("SELECT count(*) FROM t WHERE t MATCH ?", (query,)).fetchone()  # valid syntax: no error
        # words of the question only inside quotes: outside them nothing but the expander's own operators
        assert set(re.findall(r"[^\W\d_]+", re.sub(r'"[^"]*"', " ", query))) <= {"OR", "AND", "NEAR"}


def test_weighted_fusion_keeps_a_single_ranking_and_lets_the_question_lead():
    primary = [{"chunk_id": f"a{i}", "document_path": f"d{i}", "chunk_index": 0} for i in range(3)]
    assert C.fuse_fts_rankings(primary, []) is primary
    assert C.fuse_fts_rankings(primary, [(0.7, [])]) is primary
    extra = [{"chunk_id": "x", "document_path": "dx", "chunk_index": 0}]
    fused = C.fuse_fts_rankings(primary, [(0.7, extra)])
    assert [i["chunk_id"] for i in fused][0] == "a0" and "x" in [i["chunk_id"] for i in fused]


def test_the_ontology_weights_can_be_set_and_fall_back_to_defaults(monkeypatch):
    monkeypatch.setenv("RETRIEVAL_EXPANSION_WEIGHTS", "0.5,0.2")
    assert Q.weights() == {"synonym": 0.5, "narrower": 0.2}
    monkeypatch.setenv("RETRIEVAL_EXPANSION_WEIGHTS", "nonsense")
    assert Q.weights() == Q.DEFAULT_WEIGHTS


def test_an_expansion_keeps_the_questions_conditions_and_only_replaces_the_concept():
    rasa = Q.expand("Kto robil chatbota v RASA v roku 2021?", mode_="synonyms")
    assert rasa.conditions == ["rasa", "2021"] and rasa.strong == ["rasa", "2021"]
    first, *rest = rasa.queries()[0][1]
    assert first.endswith('AND "rasa"* AND "2021"') and "chatbot" in first
    assert not any(q == " OR ".join(e.fts for e in rasa.expansions) for q in rest)  # a name/tool/number: no bare fallback


def test_an_excluded_term_is_not_required_and_never_negated():
    for question in ("Kto robil chatbota bez RASA?", "Kto robil chatbota, ale nepoužil RASA?"):
        out = Q.expand(question, mode_="synonyms")
        assert out.conditions == [] and all("rasa" not in q and " NOT " not in q for q in out.queries()[0][1])


def test_a_plain_topic_question_has_no_conditions_and_a_person_stays_one():
    assert Q.expand("Kto sa v ZP Wiki venuje téme RAG a koľko prác o nej je v CRZP?", mode_="synonyms").conditions == []
    person = Q.expand("Aké dve klasické metriky používal Youssef Ressaissi pri sumarizácii?", mode_="synonyms")
    assert person.strong == ["youssef", "ressaissi"] and all("ressaissi" in q for q in person.queries()[0][1])
