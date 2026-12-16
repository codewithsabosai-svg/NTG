import shutil
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
pytest.importorskip("qdrant_client")
pytest.importorskip("openai")
from repository_discovery import find_fd  # noqa: E402
from semantic_retrieval import RetrievalError, SemanticIndex, _openai_credentials, chunk_source  # noqa: E402

needs_key = pytest.mark.skipif(not _openai_credentials()[0], reason="no OpenAI API key (OPENAI_API_KEY or .env)")

try:
    find_fd()
except Exception:
    pytest.skip("fd not installed", allow_module_level=True)

FILES = {
    "auth/tokens.py": '''import hmac, time


def verify_token(token, secret, now=None):
    """Reject tampered or expired session tokens."""
    body, _, sig = token.rpartition(".")
    if not hmac.compare_digest(sig, hmac.new(secret, body.encode(), "sha256").hexdigest()):
        return False
    return int(body.split(":")[1]) > (now or time.time())
''',
    "net/retry.ts": '''export async function withRetry<T>(fn: () => Promise<T>, attempts = 5): Promise<T> {
  let delay = 100;
  for (let i = 0; ; i++) {
    try { return await fn(); } catch (err) {
      if (i + 1 >= attempts) throw err;
      await new Promise(r => setTimeout(r, delay));
      delay *= 2; // exponential backoff
    }
  }
}
''',
    "net/backoff.py": '''import time


def call_again_on_failure(fn, tries=4):
    wait = 0.1
    for attempt in range(tries):
        try:
            return fn()
        except OSError:
            if attempt == tries - 1:
                raise
            time.sleep(wait)
            wait *= 2
''',
    "report/csv_export.py": '''import csv


def write_rows(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=sorted(rows[0]))
        w.writeheader()
        w.writerows(rows)
''',
    "docs/notes.md": "# Notes\n\nRetry policy: back off exponentially.\n",
}


def test_chunk_source():
    cls = "class Cart:\n" + "".join(f"    def m{i}(self):\n        return {i}\n\n" for i in range(150))
    chunks = chunk_source("import os\n\n" + cls, "python", max_chars=400)
    assert all(len(c.text) <= 400 for c in chunks)
    assert chunks[0].start_line == 1 and "class Cart:" in chunks[0].text  # header joins the first methods
    assert any(c.symbol.startswith("Cart.m") for c in chunks)
    covered = {i for c in chunks for i in range(c.start_line, c.end_line + 1)}
    assert covered >= {i for i, l in enumerate(("import os\n\n" + cls).splitlines(), 1) if l.strip()}
    assert chunk_source("", "python") == []
    assert chunk_source("plain text\nmore", None)[0].text == "plain text\nmore"  # no grammar: line windows


@pytest.fixture
def repo(tmp_path):
    for p, text in FILES.items():
        (tmp_path / "repo" / p).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / "repo" / p).write_text(text, encoding="utf-8")
    return tmp_path / "repo"


@needs_key
def test_index_search_and_incremental_updates(repo, tmp_path):
    store = tmp_path / "store"
    with SemanticIndex(repo, store=store) as idx:
        first = idx.index()
        assert first["files_embedded"] == 4 and first["files_unchanged"] == 0  # notes.md: docs off by default
        # conceptual: neither file says "retry" in a name the query uses
        top = {h.path for h in idx.search("retry an operation with exponential backoff when it fails", limit=2)}
        assert top == {"net/retry.ts", "net/backoff.py"}
        assert idx.search("check that a login token is valid and not expired", limit=1)[0].path == "auth/tokens.py"
        assert [h.path for h in idx.search("retry with backoff", language="python", limit=1)] == ["net/backoff.py"]
        assert {h.path for h in idx.search("retry with backoff", under="net", limit=10)} == {"net/retry.ts", "net/backoff.py"}
        # similar: the other implementation of the same idea, in another language
        assert idx.similar("net/backoff.py", 6, limit=1)[0].path == "net/retry.ts"
        with pytest.raises(RetrievalError):
            idx.similar("net/missing.py", 1)
        with pytest.raises(RetrievalError):
            idx.search("  ")

        assert idx.index() == {"files_embedded": 0, "files_unchanged": 4, "files_removed": 0,
                               "chunks_embedded": 0, "chunks_total": idx.count()}
        (repo / "report" / "csv_export.py").unlink()
        (repo / "auth" / "tokens.py").write_text("def parse_yaml_config(path):\n    return {}\n", encoding="utf-8")
        again = idx.index()
        assert (again["files_embedded"], again["files_removed"], again["files_unchanged"]) == (1, 1, 2)
        assert not {h.path for h in idx.search("export rows to a csv file", limit=10)} & {"report/csv_export.py"}
        hit = idx.search("load configuration from a yaml file", limit=1)[0]
        assert (hit.path, hit.symbol) == ("auth/tokens.py", "parse_yaml_config")  # old chunk replaced
        total = idx.count()
    with SemanticIndex(repo, store=store) as idx:  # a new session reuses the persisted index
        assert idx.count() == total and idx.index()["files_embedded"] == 0
        idx.drop()
        assert idx.count() == 0
    shutil.rmtree(store, ignore_errors=True)
