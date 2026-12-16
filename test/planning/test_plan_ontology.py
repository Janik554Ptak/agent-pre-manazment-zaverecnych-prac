"""Ontology rules of the plan, plan validation and its translation into queries without Neo4j, models or API."""
import re

from tools.answers.planning import compile as C
from tools.answers.planning.plan_check import check_plan
from tools.answers.planning.plan_ontology import concepts, excluded, fill, missing_attribute, plan_title
from tools.answers.planning.question_plan import Condition, QuestionPlan, build_question_plan


def rules(question):
    return fill(build_question_plan(question, None).spec, question)


def test_title_quoted_named_and_with_quotes_inside():
    assert plan_title("Kto písal prácu „Automatická kategorizácia slovenského textu“?") == "Automatická kategorizácia slovenského textu"
    assert plan_title("Čia je práca s názvom Paralelné trénovanie neurónových sietí?") == "Paralelné trénovanie neurónových sietí"
    assert plan_title("Kto sa venuje práci s názvom „Systém získavania informácií“?") == "Systém získavania informácií"
    # quotes inside the named title belong to the title
    assert plan_title('Čia je práca s názvom Rešerš na tému "Sequence to Sequence"?') == 'Rešerš na tému "Sequence to Sequence"'
    assert plan_title("Kto robil chatbota?") is None


def test_unrecorded_attributes():
    assert missing_attribute("Koľko GB RAM mal počítač, ktorý používal Ján?") == "ram"
    assert missing_attribute("Aké je telefónne číslo osoby Eva Nová?") == "phone"
    assert missing_attribute("Aký model GPU používal Ján?") == "gpu_model"
    assert missing_attribute("Kde býva Eva Nová?") == "address"
    assert missing_attribute("Kto robil chatbota?") is None
    assert missing_attribute("Aký názov má bakalárska práca Evy Novej?") is None


def test_concepts_skip_the_title_and_the_excluded_term():
    assert concepts("Kto robil chatbot?") == ["chatbot"]
    title = "Grafové neurónové siete pre vyhľadávanie na internete"
    assert concepts(f"Čia je práca s názvom {title}?", title=title) == []
    assert concepts("Kto robil chatbot bez LLM?", exclude=excluded("Kto robil chatbot bez LLM?")) == ["chatbot"]


def test_exclusions_from_bez_and_nepouzil():
    assert excluded("Kto robil chatbot bez RASA?") == ["rasa"]
    assert excluded("Kto pracoval na téme rozpoznávanie reči, ale nepoužil Whisper?") == ["whisper"]
    assert excluded("Kto robil NER bez knižnice spaCy?") == ["spacy"]  # the generic word is not the exclusion
    plan = rules("Kto pracoval na téme rozpoznávanie reči, ale nepoužil Whisper?")
    assert [c.quote for c in plan.conditions if c.kind == "exclusion"] == ["whisper"]
    assert plan.concepts == ["rozpoznavanie_reci"]


def test_quantity_of_an_unrecorded_attribute_is_no_count():
    plan = rules("Koľko GB RAM mal počítač, ktorý používal Ján?")
    assert plan.missing_attribute == "ram" and plan.presentation != "count"
    assert rules("Koľko študentov robilo s RAG?").presentation == "count"


def test_new_fields_are_hidden_from_the_model():
    schema = QuestionPlan.model_json_schema()
    assert not {"concepts", "title", "missing_attribute"} & set(schema["properties"])
    plan = rules("Kto robil chatbot?")
    assert plan.concepts == ["chatbot"] and "concepts" not in plan.model_dump()


def test_check_accepts_rule_plans():
    for question in ("Kto robil chatbot bez RASA?", "Koľko študentov robilo s RAG?", "Kde býva Eva Nová?",
                     "Čia je práca s názvom Paralelné trénovanie?", "Kto robil diplomový projekt v roku 2021?"):
        assert check_plan(rules(question)) == [], question


def test_check_rejects_broken_plans():
    base = build_question_plan("Kto robil chatbot?", None).spec
    assert check_plan(base.model_copy(update={"concepts": ["neexistuje"]})) == ["pojem neexistuje nie je v ontológii"]
    inside = base.model_copy(update={"concepts": ["neuronova_siet"], "title": "Grafové neurónové siete"})
    assert any("vnútri citovaného názvu" in p for p in check_plan(inside))
    assert any("vlastnosť ontológie" in p for p in check_plan(base.model_copy(update={"missing_attribute": "authored"})))
    assert any("nezapísaných" in p for p in check_plan(base.model_copy(update={"missing_attribute": "favorite_color"})))
    both = base.model_copy(update={"concepts": ["chatbot"], "conditions": [Condition(kind="exclusion", quote="chatbot")]})
    assert any("zároveň hľadaným pojmom" in p for p in check_plan(both))
    empty = build_question_plan("Koľko?", None).spec.model_copy(update={"presentation": "count", "intent": "discovery"})
    assert any("bez toho, čo sa má počítať" in p for p in check_plan(empty))


def test_compile_routes():
    assert C.compile_plan(rules("Kde býva Eva Nová?")) == {
        "route": "missing_attribute", "attribute": "address", "fts": [], "cypher": [],
        "notes": ["údaj nie je v ontológii: odpoveď „nie je zapísané“ bez hľadania"]}
    titled = C.compile_plan(rules("Kto písal prácu „Paralelné trénovanie neurónových sietí“?"))
    assert titled["route"] == "work_by_title" and titled["fts"] == ['"paralelne trenovanie neuronovych sieti"']
    assert [q["template"] for q in titled["cypher"]] == ["work_by_title", "work_by_title_words"]
    assert titled["cypher"][0]["params"]["title_lower"] == "paralelné trénovanie neurónových sietí"
    topic = C.compile_plan(rules("Kto robil chatbot bez RASA?"))
    assert topic["route"] == "topic" and topic["fts"]
    assert "chatbot" in topic["cypher"][0]["params"]["keyword_ids"] and topic["cypher"][0]["params"]["excluded_ids"] == ["rasa"]
    assert C.compile_plan(rules("Koľko študentov robilo s RAG?"))["cypher"][0]["template"] == "count_by_keyword"
    assert C.compile_plan(rules("Kto robil diplomový projekt v roku 2021?"))["route"] == "existing"


def test_fts_title_cannot_leave_the_phrase():
    assert C.fts_title('a" OR b NEAR(c) *') == '"a or b near c"'


def test_templates_are_read_only_and_get_every_parameter():
    for plan in (rules("Kto písal prácu „Paralelné trénovanie“?"), rules("Kto robil chatbot bez RASA?"),
                 rules("Koľko študentov robilo s RAG?")):
        for query in C.compile_plan(plan)["cypher"]:
            text = C.TEMPLATES[query["template"]]
            assert set(re.findall(r"\$(\w+)", text)) == set(query["params"]), query["template"]
    for name, text in C.TEMPLATES.items():
        assert not re.search(r"\b(?:CREATE|MERGE|DELETE|DETACH|SET|REMOVE|CALL|LOAD)\b", text, re.I), name
