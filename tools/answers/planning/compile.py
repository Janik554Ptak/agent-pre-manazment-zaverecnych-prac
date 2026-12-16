"""Translation of a question plan into FTS5 strings and fixed Cypher templates, the model never writes or runs Cypher."""
from __future__ import annotations

import re

from tools.answers.verification.context_policy import normalized
from tools.ontology.model import ONTOLOGY

TEMPLATES = {
    "work_by_title": """MATCH (p:Person)-[:AUTHORED|HAS_WORK]->(w)
WHERE (w:Thesis OR w:Work) AND toLower(w.title) = $title_lower
RETURN p.name AS person, coalesce(w.thesis_type, w.work_type) AS work_type, w.year AS year, w.title AS title
ORDER BY year DESC, person LIMIT $limit""",
    "work_by_title_words": """MATCH (p:Person)-[:AUTHORED|HAS_WORK]->(w)
WHERE (w:Thesis OR w:Work) AND w.title IS NOT NULL AND all(x IN $words WHERE toLower(w.title) CONTAINS x)
RETURN p.name AS person, coalesce(w.thesis_type, w.work_type) AS work_type, w.year AS year, w.title AS title
ORDER BY year DESC, person LIMIT $limit""",
    "people_by_keyword": """MATCH (p:Person)-[:HAS_DOCUMENT]->(:Document)-[:HAS_KEYWORD]->(k:Keyword)
WHERE k.id IN $keyword_ids
  AND NOT EXISTS { MATCH (p)-[:HAS_DOCUMENT]->(:Document)-[:HAS_KEYWORD]->(x:Keyword) WHERE x.id IN $excluded_ids }
RETURN p.name AS person, collect(DISTINCT k.name) AS keywords
ORDER BY person LIMIT $limit""",
    "count_by_keyword": """MATCH (p:Person)-[:HAS_DOCUMENT]->(:Document)-[:HAS_KEYWORD]->(k:Keyword)
WHERE k.id IN $keyword_ids
  AND NOT EXISTS { MATCH (p)-[:HAS_DOCUMENT]->(:Document)-[:HAS_KEYWORD]->(x:Keyword) WHERE x.id IN $excluded_ids }
RETURN count(DISTINCT p) AS people""",
    "people_by_activity_topic": """MATCH (p:KnowledgePerson)-[:PERFORMED]->(a:KnowledgeAction)-[:ON_TOPIC|WITH_TOOL]->(t:KnowledgeTopic)
WHERE toLower(t.label) IN $labels
  AND NOT EXISTS { MATCH (p)-[:PERFORMED]->(:KnowledgeAction)-[:ON_TOPIC|WITH_TOOL]->(x:KnowledgeTopic) WHERE toLower(x.label) IN $excluded_labels }
RETURN p.name AS person, count(DISTINCT a) AS actions
ORDER BY actions DESC, person LIMIT $limit""",
    "count_by_activity_topic": """MATCH (p:KnowledgePerson)-[:PERFORMED]->(a:KnowledgeAction)-[:ON_TOPIC|WITH_TOOL]->(t:KnowledgeTopic)
WHERE toLower(t.label) IN $labels
  AND NOT EXISTS { MATCH (p)-[:PERFORMED]->(:KnowledgeAction)-[:ON_TOPIC|WITH_TOOL]->(x:KnowledgeTopic) WHERE toLower(x.label) IN $excluded_labels }
RETURN count(DISTINCT p) AS people""",
}
LIMIT = 50


def _key(value: str) -> str:
    """The keyword id as the metadata graph writes it."""
    return re.sub(r"[^a-z0-9]+", "-", normalized(value)).strip("-")


def concept_labels(concept_ids: list[str], ontology=ONTOLOGY) -> list[str]:
    labels = []
    for concept_id in concept_ids:
        concept = ontology.concepts.get(concept_id)
        if concept:
            labels += [concept.pref, *concept.alt]
    return list(dict.fromkeys(labels))


def keyword_ids(labels: list[str]) -> list[str]:
    """Keyword ids a label may have, since tags are written both ways."""
    out = []
    for label in labels:
        key = _key(label)
        out += [key, key.replace("-", "")] if key else []
    return list(dict.fromkeys(k for k in out if k))


def exclusions(plan) -> list[str]:
    return [c.quote for c in plan.conditions if c.kind == "exclusion"]


def fts_title(title: str) -> str:
    """The exact title as one FTS5 phrase."""
    return '"' + " ".join(normalized(title).split()) + '"'


def compile_plan(plan) -> dict:
    """Route, FTS strings and Cypher templates of a plan, nothing is executed."""
    from tools.rag.search_core import build_match_queries
    from tools.retrieval import query_expansion
    if plan.missing_attribute:
        return {"route": "missing_attribute", "attribute": plan.missing_attribute, "fts": [], "cypher": [],
                "notes": ["údaj nie je v ontológii: odpoveď „nie je zapísané“ bez hľadania"]}
    if plan.title:
        words = [w for w in normalized(plan.title).split() if len(w) >= 3]
        return {"route": "work_by_title", "fts": [fts_title(plan.title)],
                "cypher": [{"template": "work_by_title", "params": {"title_lower": plan.title.lower().strip(), "limit": LIMIT}},
                           {"template": "work_by_title_words", "params": {"words": words, "limit": LIMIT}}],
                "notes": []}
    if plan.concepts:
        labels = concept_labels(plan.concepts)
        excluded = exclusions(plan)
        counting = plan.presentation == "count"
        expansion = query_expansion.expand(plan.question, mode_="synonyms")
        fts = [q for _, q in build_match_queries(plan.question)] + [q for _, qs, _ in expansion.queries() for q in qs]
        return {"route": "topic_count" if counting else "topic", "fts": fts,
                "cypher": [{"template": "count_by_keyword" if counting else "people_by_keyword",
                            "params": {"keyword_ids": keyword_ids(labels), "excluded_ids": keyword_ids(excluded),
                                       **({} if counting else {"limit": LIMIT})}},
                           {"template": "count_by_activity_topic" if counting else "people_by_activity_topic",
                            "params": {"labels": [l.lower() for l in labels], "excluded_labels": [e.lower() for e in excluded],
                                       **({} if counting else {"limit": LIMIT})}}],
                "notes": [] if keyword_ids(labels) else ["pojem nemá tagy"]}
    return {"route": "existing", "fts": [q for _, q in build_match_queries(plan.question)], "cypher": [],
            "notes": ["typ mimo pilotu: existujúca cesta"]}
