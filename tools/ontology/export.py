"""Export of the ontology to Turtle and to a Mermaid class diagram."""
from __future__ import annotations

from tools.ontology.model import ONTOLOGY, Ontology

BASE = "https://zp.kemt.fei.tuke.sk/ontology#"


def _lit(text: str) -> str:
    return '"' + text.replace("\\", "\\\\").replace('"', '\\"') + '"@sk'


def turtle(o: Ontology = ONTOLOGY) -> str:
    lines = [f"@prefix zp: <{BASE}> .", "@prefix owl: <http://www.w3.org/2002/07/owl#> .",
             "@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .",
             "@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .",
             "@prefix skos: <http://www.w3.org/2004/02/skos/core#> .", "",
             "zp: a owl:Ontology ; rdfs:label " + _lit("Ontológia ZP Agenta") + " .", ""]
    for c in o.classes.values():
        parts = [f"zp:{c.id} a owl:Class", f"rdfs:label {_lit(c.label)}"]
        if c.parent:
            parts.append(f"rdfs:subClassOf zp:{c.parent}")
        if c.note:
            parts.append(f"rdfs:comment {_lit(c.note)}")
        lines.append(" ;\n    ".join(parts) + " .")
    lines.append("")
    for p in o.properties.values():
        data = p.range.startswith(("xsd:", "enum:"))
        rng = "xsd:string" if p.range.startswith("enum:") else p.range if data else f"zp:{p.range}"
        parts = [f"zp:{p.id} a {'owl:DatatypeProperty' if data else 'owl:ObjectProperty'}",
                 f"rdfs:label {_lit(p.label)}", f"rdfs:domain zp:{p.domain}", f"rdfs:range {rng}"]
        if p.note:
            parts.append(f"rdfs:comment {_lit(p.note)}")
        lines.append(" ;\n    ".join(parts) + " .")
    lines.append("")
    for c in o.concepts.values():
        parts = [f"zp:concept_{c.id} a skos:Concept", f"skos:prefLabel {_lit(c.pref)}"]
        parts += [f"skos:altLabel {_lit(a)}" for a in c.alt]
        parts += [f"skos:broader zp:concept_{b}" for b in c.broader]
        lines.append(" ;\n    ".join(parts) + " .")
    return "\n".join(lines) + "\n"


def mermaid(o: Ontology = ONTOLOGY, *, data_properties: bool = False) -> str:
    """Mermaid class diagram with parents and object properties."""
    lines = ["classDiagram"]
    for c in o.classes.values():
        lines.append(f"    class {c.id}[\"{c.label}\"]")
        if c.parent:
            lines.append(f"    {c.parent} <|-- {c.id}")
    for p in o.properties.values():
        if p.range in o.classes:
            lines.append(f"    {p.domain} --> {p.range} : {p.id}")
        elif data_properties:
            lines.append(f"    {p.domain} : {p.id} {p.range}")
    return "\n".join(lines) + "\n"
