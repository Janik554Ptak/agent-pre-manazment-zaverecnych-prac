"""Shared test defaults keep heavy optional models off unless a test enables them."""
import os

os.environ.setdefault("RETRIEVAL_LEMMATIZER", "off")
os.environ.setdefault("RETRIEVAL_RERANKER", "off")
# No background CRZP traffic from tests that start the API.
os.environ.setdefault("CRZP_CHECK_INTERVAL_SECONDS", "0")
os.environ.setdefault("CRZP_PREPARE", "0")
os.environ.setdefault("ANSWER_WITH_CRZP", "0")  # tests answer from the wiki fixture only
os.environ.setdefault("CRZP_GRAPH_LINKS", "0")
os.environ.setdefault("NAME_FORMS_MODEL", "0")  # Names are declined by rules unless a test enables the model.
# Conversation steps and paged lists of tests go to a temporary file, not to data/.
import tempfile
os.environ.setdefault("ANSWER_CONTEXT_FILE", os.path.join(tempfile.mkdtemp(prefix="zp-context-"), "conversation_pages.sqlite"))
# CRZP searches, records and topic verdicts of tests: a temporary cache, never data/crzp.
os.environ.setdefault("CRZP_DB_FILE", os.path.join(tempfile.mkdtemp(prefix="zp-crzp-"), "crzp.sqlite"))

# Tests that import the local evaluation code are skipped without it.
import importlib.util
import pathlib
import re

_EVAL_IMPORT = re.compile(r"^(?:from|import) tools\.(?:evaluation|graphrag\.evaluation|rag\.evaluation)\b", re.M)
_ROOT = pathlib.Path(__file__).parent
_EVAL_MISSING = importlib.util.find_spec("tools.evaluation") is None or importlib.util.find_spec("tools.graphrag.evaluation") is None
_QUESTIONS_MISSING = not (_ROOT / "tools/knowledge/questions.json").exists()
collect_ignore = []
for _path in _ROOT.glob("test/**/test_*.py"):
    _text = _path.read_text(encoding="utf-8")
    if (_EVAL_MISSING and _EVAL_IMPORT.search(_text)) or (_QUESTIONS_MISSING and "tools/knowledge/questions.json" in _text):
        collect_ignore.append(str(_path.relative_to(_ROOT)))
