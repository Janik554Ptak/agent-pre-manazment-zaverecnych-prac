# Thesis Management Agent

An agent that answers questions about students of KEMT FEI TUKE and their final theses, for example who worked
on what, what their goals and results are, or who worked on a similar topic. It draws on the git repository of the
department wiki, which holds student profiles, thesis assignments and meeting notes, and on the national register
of final theses.

The agent is available through an MCP server for Claude (tools `/rag` and `/graphrag`) and for OpenWebUI, and it is
currently tested in Claude. Every answer links to its sources, and an answer that cannot be verified is not given.

## How it works

```text
Claude / OpenWebUI --MCP, OAuth--> MCP server --> API (FastAPI)
                                                    ├─ thesis wiki: SQLite FTS5 + vectors + reranker
                                                    ├─ graph of people, works and topics: Neo4j
                                                    └─ national thesis register
```

The agent first turns the question into a plan, finding out which people, works, years and topic it is about. Rules
plan the common questions and a language model maps the rest to a fixed catalogue of types, and the model never
writes a database query. Following the plan, it searches the wiki with full text (BM25), vectors and a reranker,
the graph with fixed Cypher templates and the register in parallel. From the evidence found it builds the answer,
where code assembles lists and counts and the model writes descriptions. Before sending, it checks the people,
works, numbers and citations.

## Structure

| Folder | Contents |
|---|---|
| `app/` | HTTP API: endpoints, security |
| `tools/answers/`, `tools/agent_tools/` | question plan, evidence, building and verifying answers, the agent's data tools |
| `tools/rag/`, `tools/retrieval/` | text index and search |
| `tools/graphrag/`, `tools/knowledge/`, `tools/ontology/` | graph and profile content, ontology |
| `tools/crzp/` | search in the national thesis register |
| `tools/sync/`, `tools/git_runner/`, `tools/runtime/` | wiki sync, indexes, service start |
| `packages/claude/` | MCP server and the `/rag`, `/graphrag` skills |
| `deployment/`, `scripts/` | Docker Compose (API, Neo4j, MCP server, Tailscale Funnel) and start scripts |
| `test/` | tests (pytest) |

Technologies: Python, FastAPI, Pydantic · SQLite FTS5, `multilingual-e5-small`, cross-encoder, Stanza · Neo4j,
Cypher · language model through the OpenWebUI API · MCP (FastMCP), Claude Skills, OAuth · Docker Compose,
Tailscale Funnel.

## Data and running

The repository contains no source data and no built indexes. They are created locally during sync in the `data/`
folder, which is outside git, and credentials live in the `.env` file. Tests that need the local index are skipped
without it. The command `bash scripts/start.sh` builds the API, starts Neo4j, prepares the indexes and starts
the API, and tests run with `python -m pytest`.

The agent answers in Slovak, because the wiki and the register are Slovak.

## Status

This is a work in progress. The project is still being developed.
