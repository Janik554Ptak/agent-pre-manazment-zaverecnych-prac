"""Check that the code and data match the ontology, an empty list of problems means they do."""
from __future__ import annotations

import json
import re
import typing
from pathlib import Path

from tools.ontology.model import ONTOLOGY, Ontology, concept_id

ROOT = Path(__file__).resolve().parents[2]
GRAPH_FILES = ("tools/graphrag/build_graphrag.py", "tools/knowledge/store.py", "tools/knowledge/activities.py")
NODE = re.compile(r"\(\w*:([A-Z][A-Za-z]+)")
EDGE = re.compile(r"\[\w*:([A-Z][A-Z_]+)")
DYNAMIC_EDGES = re.compile(r'\(\s*"\w+"\s*,\s*"([A-Z][A-Z_]+)"\s*\)')  # A role and edge pair written as a tuple.
OPERATIONAL = {"IndexState", "KnowledgeState"}                          # verzia indexu, nie poznatok


def graph_vocabulary() -> tuple[set[str], set[str]]:
    """Node labels and relationship types the code uses."""
    labels, edges = set(), set()
    for name in GRAPH_FILES:
        text = (ROOT / name).read_text(encoding="utf-8")
        labels |= set(NODE.findall(text))
        edges |= set(EDGE.findall(text)) | set(DYNAMIC_EDGES.findall(text))
    edges -= {"MAX_PAIRS"}  # A constant in a list slice, not a relationship.
    return labels, edges


def metadata_edges() -> list[tuple[str, str, str]]:
    """Relationships of the metadata graph."""
    text = (ROOT / "tools/graphrag/build_graphrag.py").read_text(encoding="utf-8")
    block = text[text.index("RELATIONSHIP_QUERIES"):]
    out = []
    for query in re.findall(r'"""(.*?)"""', block, re.S):
        nodes, rel = NODE.findall(query), EDGE.findall(query)
        if len(nodes) == 2 and rel:
            out.append((nodes[0], rel[0], nodes[1]))
    return out


def check_graph(o: Ontology = ONTOLOGY) -> list[str]:
    labels, edges = graph_vocabulary()
    known_labels = {g for c in o.classes.values() for g in c.graph} | {"IndexState"}
    known_edges = {g for p in o.properties.values() for g in p.graph}
    problems = [f"graf: uzol {l} nemá triedu v ontológii" for l in sorted(labels - known_labels)]
    problems += [f"graf: vzťah {e} nemá vlastnosť v ontológii" for e in sorted(edges - known_edges)]
    problems += [f"ontológia: uzol {l} kód nepoužíva" for l in sorted(known_labels - labels - {"IndexState"})]
    problems += [f"ontológia: vzťah {e} kód nepoužíva" for e in sorted(known_edges - edges)]
    by_label = {g: c.id for c in o.classes.values() for g in c.graph}
    by_edge = {g: p for p in o.properties.values() for g in p.graph}
    for left, rel, right in metadata_edges():  # metadata graph: the ends must fit the domain and range
        prop = by_edge.get(rel)
        if not prop:
            continue
        if left in by_label and not o.is_a(by_label[left], prop.domain) and not _shared(o, by_label[left], prop.domain):
            problems.append(f"graf: {left} -[{rel}]-> nesedí s definičným oborom {prop.id} ({prop.domain})")
        if right in by_label and not o.is_a(by_label[right], prop.range):
            problems.append(f"graf: -[{rel}]-> {right} nesedí s oborom hodnôt {prop.id} ({prop.range})")
    return problems


def _shared(o: Ontology, cls: str, domain: str) -> bool:
    """A Thesis node may also stand for the general Work."""
    return o.is_a(domain, cls)


def check_extraction(o: Ontology = ONTOLOGY) -> list[str]:
    text = (ROOT / "tools/knowledge/extraction.py").read_text(encoding="utf-8")
    found = re.search(r'"predicate"\s*:\s*"([a-z|]+)"', text)
    predicates = set(found.group(1).split("|")) if found else set()
    known = {p.extraction for p in o.properties.values() if p.extraction}
    problems = [f"extrakcia: predikát {p} ontológia nepozná" for p in sorted(predicates - known)]
    problems += [f"ontológia: predikát {p} extrakcia nepoužíva" for p in sorted(known - predicates)]
    decision = re.search(r'"decision"\s*:\s*"([a-z|]+)"', text)
    if decision and set(decision.group(1).split("|")) != set(o.enums["extraction_decision"]):
        problems.append(f"extrakcia: rozhodnutia {decision.group(1)} sa líšia od ontológie")
    from tools.knowledge.evidence import EvidenceAssertion
    for field_name, enum in (("phase", "phase"), ("section_scope", "section_scope"), ("actor_status", "actor_status")):
        values = set(typing.get_args(EvidenceAssertion.model_fields[field_name].annotation))
        if values != set(o.enums[enum]):
            problems.append(f"extrakcia: {field_name} {sorted(values ^ set(o.enums[enum]))} nesedí s číselníkom {enum}")
    return problems


def check_works_and_roles(o: Ontology = ONTOLOGY) -> list[str]:
    from tools.answers.presentation import unified as U
    from tools.crzp.answering.answer import ROLE_FIELD
    from tools.crzp.source.parse import WORK_TYPE_LABELS
    wiki = {c.wiki for c in o.classes.values() if c.wiki and o.is_a(c.id, "Work")}
    crzp = {c.crzp for c in o.classes.values() if c.crzp}
    theses = {c.wiki for c in o.classes.values() if c.wiki and o.is_a(c.id, "Thesis")}
    problems = [f"typy prác: {t} (wiki) nemá triedu" for t in sorted(set(U.TYPES) - wiki)]
    problems += [f"ontológia: typ práce {t} wiki nepoužíva" for t in sorted(wiki - set(U.TYPES))]
    problems += [f"typy prác: {t} (CRZP) nemá triedu" for t in sorted(set(WORK_TYPE_LABELS) - crzp)]
    if set(U.THESES) != theses:
        problems.append(f"záverečné práce: kód {sorted(U.THESES)} ≠ ontológia {sorted(theses)}")
    for name, wiki_type in U.CRZP_TYPES.items():  # the register's names mapped to the wiki's
        if o.work_class(name, crzp=True) != o.work_class(wiki_type):
            problems.append(f"typy prác: CRZP {name} -> wiki {wiki_type} nesedí s ontológiou")
    roles = set(ROLE_FIELD) | set(U.ROLES)
    problems += [f"roly: {r} nie je v číselníku role" for r in sorted(roles - set(o.enums["role"]))]
    return problems


def check_concepts(o: Ontology = ONTOLOGY) -> list[str]:
    from tools.retrieval.synonyms import GROUPS, normalized
    problems, seen = [], {}
    if len(o.concepts) != len(GROUPS):
        problems.append(f"pojmy: {len(o.concepts)} pojmov, synonyms.py má {len(GROUPS)} skupín")
    for concept in o.concepts.values():
        for label in (concept.pref, *concept.alt):
            key = normalized(label)
            if key in seen and seen[key] != concept.id:
                problems.append(f"pojmy: „{label}“ je v dvoch pojmoch ({seen[key]}, {concept.id})")
            seen[key] = concept.id
        problems += [f"pojmy: širší pojem {b} pri {concept.id} neexistuje" for b in concept.broader if b not in o.concepts]
    from tools.ontology.model import BROADER
    problems += [f"pojmy: BROADER uvádza {k}, ktorý nie je skupinou synoným" for k in BROADER if concept_id(k) not in o.concepts]
    for concept in o.concepts.values():  # no cycle in the hierarchy
        path, todo = set(), list(concept.broader)
        while todo:
            nxt = todo.pop()
            if nxt == concept.id:
                problems.append(f"pojmy: cyklus v hierarchii cez {concept.id}")
                break
            if nxt not in path:
                path.add(nxt)
                todo += list(o.concepts[nxt].broader) if nxt in o.concepts else []
    return problems


def check_data(data_dir: Path, o: Ontology = ONTOLOGY) -> list[str]:
    """The values of the published content index belong to the ontology's enums."""
    file = data_dir / "knowledge/index.json"
    if not file.exists():
        return []
    units = json.loads(file.read_text(encoding="utf-8")).get("units") or []
    problems = []
    for field_name, enum in (("phase", "phase"), ("section_scope", "section_scope"), ("kind", "unit_kind"),
                             ("actor_status", "actor_status")):
        values = {u.get(field_name) for u in units} - {None}
        problems += [f"dáta: {field_name}={v} nie je v číselníku {enum}" for v in sorted(values - set(o.enums[enum]))]
    wiki_types = {c.wiki for c in o.classes.values() if c.wiki}
    values = {u.get("work_type") for u in units} - {None}
    problems += [f"dáta: work_type={v} nemá triedu" for v in sorted(values - wiki_types)]
    return problems


def check_all(data_dir: Path | None = None) -> dict[str, list[str]]:
    out = {"graf": check_graph(), "extrakcia": check_extraction(), "práce a roly": check_works_and_roles(),
           "pojmy": check_concepts()}
    if data_dir is not None:
        out["dáta"] = check_data(data_dir)
    return out
