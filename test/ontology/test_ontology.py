"""The ontology matches the code and its check catches a broken ontology."""
import dataclasses

from tools.ontology import check as K
from tools.ontology.export import mermaid, turtle
from tools.ontology.model import ONTOLOGY, build


def test_the_code_matches_the_ontology():
    problems = K.check_all()
    assert problems == {"graf": [], "extrakcia": [], "práce a roly": [], "pojmy": []}


def test_work_types_of_the_wiki_and_the_register_meet_in_one_class():
    o = ONTOLOGY
    assert o.work_class("diploma_thesis") == o.work_class("diploma_thesis", crzp=True) == "DiplomaThesis"
    assert o.work_class("dissertation", crzp=True) == o.work_class("doctoral_thesis") == "DoctoralThesis"
    assert o.work_class("doctoral_thesis", crzp=True) == "RigorousThesis"  # CRZP calls a rigorous thesis so
    assert o.is_a("DiplomaThesis", "Thesis") and not o.is_a("DiplomaProject", "Thesis")  # a project is no thesis
    assert o.is_a("DiplomaProject", "Work") and o.is_a("Meeting", "Evidence")


def test_every_synonym_group_is_one_concept_with_a_checked_hierarchy():
    o = ONTOLOGY
    rag = o.concepts["rag"]
    assert rag.pref == "RAG" and "retrieval augmented generation" in rag.alt
    assert o.concepts["graphrag"].broader == ("rag",)
    assert o.concepts["konvolucna_neuronova_siet"].broader == ("neuronova_siet",)


def test_the_check_reports_what_the_code_uses_and_the_ontology_misses():
    o = build()
    o.properties.pop("hasKeyword")
    assert "graf: vzťah HAS_KEYWORD nemá vlastnosť v ontológii" in K.check_graph(o)
    o = build()
    o.classes.pop("DiplomaProject")
    assert "typy prác: diploma_project (wiki) nemá triedu" in K.check_works_and_roles(o)
    o = build()
    o.enums["phase"].pop("planned")
    assert any("phase" in p for p in K.check_extraction(o))


def test_the_check_reports_a_synonym_in_two_concepts_and_a_cycle():
    o = build()
    o.concepts["rag"] = dataclasses.replace(o.concepts["rag"], alt=o.concepts["rag"].alt + ("LLM",))
    assert any("„LLM“ je v dvoch pojmoch" in p for p in K.check_concepts(o))
    o = build()
    ml = o.concepts["strojove_ucenie"]
    o.concepts["strojove_ucenie"] = dataclasses.replace(ml, broader=ml.broader + ("neuronova_siet",))
    assert any("cyklus" in p for p in K.check_concepts(o))


def test_exports_name_every_class_property_and_concept():
    ttl, mmd = turtle(), mermaid()
    assert all(f"zp:{c} a owl:Class" in ttl for c in ONTOLOGY.classes)
    assert all(f"zp:{p} a owl:" in ttl for p in ONTOLOGY.properties)
    assert ttl.count("a skos:Concept") == len(ONTOLOGY.concepts)
    assert mmd.startswith("classDiagram") and "Work <|-- Thesis" in mmd and "Work --> Academic : supervisedBy" in mmd
