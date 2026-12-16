"""Validation of a question plan against the ontology, returning a list of problems."""
from __future__ import annotations

from tools.answers.verification.context_policy import normalized
from tools.ontology.model import ONTOLOGY

# Facts the ontology has no property for, so the right answer is that they are not recorded.
UNRECORDED = {"ram", "ip_address", "gpu_model", "dataset_size", "phone", "address", "salary", "grade", "birth_number"}
LIST_INTENTS = {"discovery", "metadata", "advisors", "supervisor", "similar", "period"}


def check_plan(plan, ontology=ONTOLOGY) -> list[str]:
    problems = []
    for concept in plan.concepts:
        if concept not in ontology.concepts:
            problems.append(f"pojem {concept} nie je v ontológii")
    work_types = {c.wiki for c in ontology.classes.values() if c.wiki and ontology.is_a(c.id, "Work")}
    for work in plan.works:
        if work.work_type and work.work_type not in work_types:
            problems.append(f"typ práce {work.work_type} nie je trieda ontológie")
    if plan.title:
        title = normalized(plan.title)
        for concept in plan.concepts:
            labels = (ontology.concepts[concept].pref, *ontology.concepts[concept].alt) if concept in ontology.concepts else ()
            if any(normalized(label) and normalized(label) in title for label in labels):
                problems.append(f"pojem {concept} je vnútri citovaného názvu (názov sa nerozširuje)")
    if plan.missing_attribute:
        if plan.missing_attribute in ontology.properties:
            problems.append(f"údaj {plan.missing_attribute} je vlastnosť ontológie, nie nezapísaný údaj")
        elif plan.missing_attribute not in UNRECORDED:
            problems.append(f"údaj {plan.missing_attribute} nie je v zozname nezapísaných údajov")
    concept_labels = {normalized(label) for c in plan.concepts if c in ontology.concepts
                      for label in (ontology.concepts[c].pref, *ontology.concepts[c].alt)}
    for condition in plan.conditions:
        if condition.kind == "exclusion" and normalized(condition.quote) in concept_labels:
            problems.append(f"vylúčený výraz „{condition.quote}“ je zároveň hľadaným pojmom")
    if plan.presentation == "count" and not plan.missing_attribute and plan.intent not in LIST_INTENTS:
        problems.append(f"počet (COUNT) pri zámere {plan.intent}, ktorý nie je zoznam")
    if plan.presentation == "count" and not plan.missing_attribute and not (plan.concepts or plan.people or plan.conditions
                                                                           or any(w.work_type or w.years for w in plan.works)):
        problems.append("počet (COUNT) bez toho, čo sa má počítať")
    return problems
