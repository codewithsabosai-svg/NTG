"""Semantic code retrieval: find conceptually related code by meaning, not by text, with Qdrant.

Code is split into chunks along syntax (functions, classes, statement groups) with tree-sitter, embedded with
OpenAI's text-embedding-3-small through the API and stored in Qdrant. A query such as "retry a request after a
failure" finds code that does that whatever its names, which ripgrep and ast-grep cannot.

Embedding sends the code chunks and queries to OpenAI. Credentials: OPENAI_API_KEY / OPENAI_BASE_URL from the
environment, else API_KEY / BASE_URL from the nearest .env (searched upward from this file and the cwd).

Storage: Qdrant embedded (local mode, a folder in the user cache) by default, or a Qdrant server via url=.
Nothing is written into the repository. Indexing is incremental: unchanged files (same content hash) are
skipped, changed ones re-embedded, deleted ones removed, so only the first index of a repository is slow.
Local mode allows one process at a time per store folder; use a server for concurrent agents.

Usage: python semantic_retrieval.py ROOT "query" [--limit N] [--lang python] [--under src/api]
       python semantic_retrieval.py ROOT --similar path/to/file.py:42
"""
from __future__ import annotations

import argparse
import hashlib
import os
import re
import sys
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path, PurePosixPath
from typing import Callable, Iterable

from code_parsing import detect_language, parse_source
from repository_discovery import VENDORED_DIRS, discover

DEFAULT_MODEL = "text-embedding-3-small"
_DIMS = {"text-embedding-3-small": 1536, "text-embedding-3-large": 3072, "text-embedding-ada-002": 1536}
REQUEST_INPUTS = 128  # chunks per API request: <= 128 x ~2k tokens stays under the 300k-token request limit
PARALLEL_REQUESTS = 4
CACHE = Path(os.environ.get("SCOUT_CACHE", Path.home() / ".cache" / "agent-scout-explorer"))
MAX_CHUNK_CHARS = 1500     # ~ 400-500 tokens of code: one function or a few small ones
MAX_FILE_BYTES = 300_000   # larger files are generated, minified or data
# Not code: indexed only with include_docs=True (prose and data dilute "find the code that does X").
DOC_LANGUAGES = frozenset({"markdown", "rst", "vimdoc", "json", "jsonc", "json5", "yaml", "toml", "xml", "csv",
                           "tsv", "ini", "properties", "requirements", "gitignore", "gitattributes", "diff"})


class RetrievalError(RuntimeError):
    pass


@dataclass(frozen=True)
class Chunk:
    start_line: int  # 1-based, inclusive
    end_line: int
    symbol: str      # names defined in the chunk ("Cart.total, Cart.add"), "" if none
    text: str


@dataclass(frozen=True)
class Hit:
    path: str
    start_line: int
    end_line: int
    language: str
    symbol: str
    score: float     # cosine similarity: compare within one query, not across queries
    text: str


# ---------- chunking ----------
def _name(node) -> str:
    """Name a definition node declares, looking through wrappers (decorators, export, const x = ...)."""
    for _ in range(4):
        if node is None or "import" in node.type:
            return ""
        name = node.child_by_field_name("name")
        if name is not None:
            return name.text.decode("utf-8", "replace") if len(name.text) < 100 else ""
        node = (node.child_by_field_name("definition") or node.child_by_field_name("declaration")
                or node.child_by_field_name("declarator")
                or next((c for c in node.named_children if c.type == "variable_declarator"), None))
    return ""


def chunk_source(text: str, language: str | None, *, max_chars: int = MAX_CHUNK_CHARS) -> list[Chunk]:
    """Split source into chunks of at most ~max_chars along syntax: consecutive top-level nodes are grouped;
    a node too big for one chunk (a large class) is split into its children, named "Class.method"."""
    lines = text.splitlines()
    if not lines:
        return []
    try:
        root = parse_source(text, language).root if language else None
    except Exception:  # no grammar for this language: fall back to line windows
        root = None
    chunks: list[Chunk] = []

    def emit(first: int, last: int, names: list[str]) -> None:
        body = "\n".join(lines[first:last + 1])[:4 * max_chars]  # one-line minified code: keep payload small
        if body.strip():
            chunks.append(Chunk(first + 1, last + 1, ", ".join(dict.fromkeys(n for n in names if n))[:200], body))

    def windows(first: int, last: int, names: list[str]) -> None:
        start, size = first, 0
        for i in range(first, last + 1):
            if size and size + len(lines[i]) > max_chars:
                emit(start, i - 1, names)
                start, size = i, 0
            size += len(lines[i]) + 1
        emit(start, last, names)

    cur: list = []  # consecutive nodes waiting to be emitted together, with their qualified names

    def flush():
        if cur:
            emit(cur[0][0].start_point[0], cur[-1][0].end_point[0], [q for _, q in cur])
            cur.clear()

    def group(nodes, prefix: str) -> None:
        for n in nodes:
            name = _name(n)
            if n.end_byte - n.start_byte > max_chars:  # too big: split into children; a header (decorator,
                inner = prefix + (name + "." if name and not prefix.endswith(name + ".") else "")  # "class X:")
                if n.child_count:                     # stays in cur and joins the first child
                    group(n.children, inner)
                else:  # a huge single token (long string, minified line)
                    flush()
                    windows(n.start_point[0], n.end_point[0], [prefix + name])
                continue
            if cur and n.end_byte - cur[0][0].start_byte > max_chars:
                flush()
            cur.append((n, prefix + name if name else prefix.rstrip(".")))  # pieces of a split function keep its name

    if root is None or not root.children:
        windows(0, len(lines) - 1, [])
    else:
        group(root.children, "")
        flush()
    # nodes can share a line (one-line statements): keep chunks ordered and non-empty
    return sorted({(c.start_line, c.end_line): c for c in chunks}.values(), key=lambda c: c.start_line)


# ---------- index ----------
def _slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "-", s).strip("-")[:60]


class SemanticIndex:
    """Embeddings of one repository's code in a Qdrant collection.

    idx = SemanticIndex("path/to/repo")      # opens (or creates) the persistent collection
    idx.index()                               # incremental: re-embeds only changed files
    idx.search("validate a JWT and reject expired tokens", limit=5)
    idx.similar("src/auth/session.py", 40)    # code elsewhere that does something like this
    """

    def __init__(self, root: str | os.PathLike, *, model: str = DEFAULT_MODEL, openai_api_key: str | None = None,
                 openai_base_url: str | None = None, url: str | None = None, qdrant_api_key: str | None = None,
                 store: str | os.PathLike | None = None, collection: str | None = None):
        from openai import OpenAI
        from qdrant_client import QdrantClient

        self.root = Path(root).resolve()
        if not self.root.is_dir():
            raise RetrievalError(f"not a directory: {self.root}")
        self.model_name = model
        key, base = _openai_credentials()
        key, base = openai_api_key or key, openai_base_url or base
        if not key:
            raise RetrievalError("no OpenAI API key: set OPENAI_API_KEY, or API_KEY in a .env file")
        self.openai = OpenAI(api_key=key, base_url=base, max_retries=6)  # retries 429/5xx with backoff
        self.dim = _DIMS.get(model) or len(self._embed(["dimension probe"])[0])
        if url:
            self.client = QdrantClient(url=url, api_key=qdrant_api_key)
        else:
            path = Path(store) if store else CACHE / "qdrant"
            path.mkdir(parents=True, exist_ok=True)
            try:
                self.client = QdrantClient(path=str(path))
            except RuntimeError as e:  # portalocker: another process holds the local store
                raise RetrievalError(f"{e} (local mode allows one process per store; pass url= for a server)") from e
        digest = hashlib.sha1(str(self.root).lower().encode()).hexdigest()[:8]
        self.collection = collection or f"{_slug(self.root.name)}-{digest}-{_slug(model.split('/')[-1])}"
        self._server = bool(url)
        self._ensure_collection()

    def _ensure_collection(self) -> None:
        from qdrant_client import models as m
        if self.client.collection_exists(self.collection):
            size = self.client.get_collection(self.collection).config.params.vectors.size
            if size != self.dim:
                raise RetrievalError(f"collection {self.collection} holds {size}-d vectors, model gives {self.dim}")
            return
        self.client.create_collection(self.collection, vectors_config=m.VectorParams(size=self.dim,
                                                                                     distance=m.Distance.COSINE))
        if self._server:  # local mode filters without indexes (and warns if asked to make them)
            for key in ("path", "dirs", "language"):
                self.client.create_payload_index(self.collection, key, m.PayloadSchemaType.KEYWORD)

    # -- lifecycle
    def close(self) -> None:
        self.client.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def drop(self) -> None:
        """Empty this repository's index; the next index() rebuilds it from scratch."""
        from qdrant_client import models as m
        # not delete_collection: in local mode on Windows it cannot remove the still-open SQLite file, fails
        # silently, and recreating the collection brings the old points back
        self.client.delete(self.collection, m.FilterSelector(filter=m.Filter()))

    # -- indexing
    def _stored_hashes(self) -> dict[str, str]:
        out, offset = {}, None
        while True:
            points, offset = self.client.scroll(self.collection, limit=1000, offset=offset,
                                                with_payload=["path", "file_hash"], with_vectors=False)
            for p in points:
                out[p.payload["path"]] = p.payload["file_hash"]
            if offset is None:
                return out

    def _files(self, languages, include_docs, max_file_bytes) -> dict[str, str]:
        """{relative path: language} of files to index."""
        wanted = {l.lower() for l in languages} if languages else None
        out = {}
        for rel in discover(self.root, kind="file", exclude=VENDORED_DIRS):
            lang = detect_language(rel)
            if lang is None or (wanted and lang not in wanted) or (not include_docs and lang in DOC_LANGUAGES):
                continue
            try:
                if (self.root / rel).stat().st_size <= max_file_bytes:
                    out[rel] = lang
            except OSError:
                continue
        return out

    def index(self, *, languages: Iterable[str] | None = None, include_docs: bool = False,
              max_file_bytes: int = MAX_FILE_BYTES, batch_chunks: int = REQUEST_INPUTS * PARALLEL_REQUESTS,
              progress: Callable[[int, int], None] | None = None) -> dict:
        """Bring the index up to date with the repository. Returns counts of files embedded, unchanged and
        removed, and chunks embedded. progress(done_files, total_files_to_embed) is called after each batch."""
        from qdrant_client import models as m
        files = self._files(languages, include_docs, max_file_bytes)
        stored = self._stored_hashes()
        removed = sorted(set(stored) - set(files))
        for path in removed:
            self.client.delete(self.collection, m.FilterSelector(filter=_path_filter(path)))

        todo, unchanged = [], 0
        for rel, lang in sorted(files.items()):
            try:
                data = (self.root / rel).read_bytes()
            except OSError:
                continue
            h = hashlib.sha1(data).hexdigest()
            if stored.get(rel) == h:
                unchanged += 1
                continue
            if b"\0" in data[:8000]:  # binary despite its extension
                continue
            todo.append((rel, lang, h, data.decode("utf-8", "replace")))

        done = chunks_total = 0
        pending: list[tuple] = []  # whole files only, so a crash never leaves a half-indexed file marked current

        def flush():
            nonlocal chunks_total
            if not pending:
                return
            items = [(rel, lang, h, c) for rel, lang, h, cs in pending for c in cs]
            texts = [f"{rel}\n{c.symbol}\n{c.text}" if c.symbol else f"{rel}\n{c.text}" for rel, _, _, c in items]
            vectors = self._embed(texts)
            for rel, *_ in pending:  # changed files: drop their old chunks first
                if rel in stored:
                    self.client.delete(self.collection, m.FilterSelector(filter=_path_filter(rel)))
            self.client.upsert(self.collection, points=[
                m.PointStruct(id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"{rel}#{c.start_line}-{c.end_line}")),
                              vector=v,
                              payload={"path": rel, "dirs": _dirs(rel), "language": lang, "file_hash": h,
                                       "start_line": c.start_line, "end_line": c.end_line, "symbol": c.symbol,
                                       "text": c.text})
                for (rel, lang, h, c), v in zip(items, vectors)])
            chunks_total += len(items)
            pending.clear()

        for rel, lang, h, text in todo:
            cs = chunk_source(text, lang)
            if cs:
                pending.append((rel, lang, h, cs))
            elif rel in stored:  # file became empty
                self.client.delete(self.collection, m.FilterSelector(filter=_path_filter(rel)))
            done += 1
            if sum(len(p[3]) for p in pending) >= batch_chunks:
                flush()
                if progress:
                    progress(done, len(todo))
        flush()
        if progress and todo:
            progress(done, len(todo))
        return {"files_embedded": len(todo), "files_unchanged": unchanged, "files_removed": len(removed),
                "chunks_embedded": chunks_total, "chunks_total": self.count()}

    def _embed(self, texts: list[str]) -> list[list[float]]:
        """Embed texts with the API, PARALLEL_REQUESTS requests of REQUEST_INPUTS texts at a time, order kept."""
        import openai
        batches = [texts[i:i + REQUEST_INPUTS] for i in range(0, len(texts), REQUEST_INPUTS)]

        def one(batch):
            r = self.openai.embeddings.create(model=self.model_name, input=batch)
            return [d.embedding for d in sorted(r.data, key=lambda d: d.index)]
        try:
            with ThreadPoolExecutor(PARALLEL_REQUESTS) as pool:
                return [v for vs in pool.map(one, batches) for v in vs]
        except openai.OpenAIError as e:  # auth, quota, or rate limit still failing after retries
            raise RetrievalError(f"embedding request failed: {e}") from e

    def count(self) -> int:
        return self.client.count(self.collection, exact=True).count

    # -- retrieval
    def search(self, query: str, *, limit: int = 10, language: str | None = None, under: str | None = None,
               exclude_paths: Iterable[str] = ()) -> list[Hit]:
        """Chunks closest in meaning to a natural-language (or code) query, best first.
        language: only that language; under: only files below that directory ("src/api");
        exclude_paths: exact repo-relative files to leave out."""
        if not query.strip():
            raise RetrievalError("empty query")
        vector = self._embed([query])[0]
        return self._query(vector, limit, language, under, exclude_paths, exclude_ids=())

    def similar(self, path: str, line: int, *, limit: int = 10, same_file: bool = False,
                language: str | None = None, under: str | None = None) -> list[Hit]:
        """Code conceptually similar to the chunk containing path:line (duplicates, other implementations of
        the same idea). Other chunks of the same file are left out unless same_file."""
        from qdrant_client import models as m
        path = path.replace("\\", "/")
        points, _ = self.client.scroll(self.collection, limit=1000, with_vectors=True, scroll_filter=m.Filter(must=[
            m.FieldCondition(key="path", match=m.MatchValue(value=path)),
            m.FieldCondition(key="start_line", range=m.Range(lte=line)),
            m.FieldCondition(key="end_line", range=m.Range(gte=line))]))
        if not points:
            raise RetrievalError(f"{path}:{line} is not indexed (run index(), or check the path is repo-relative)")
        p = min(points, key=lambda p: p.payload["end_line"] - p.payload["start_line"])  # innermost chunk
        return self._query(p.vector, limit, language, under, () if same_file else (path,), exclude_ids=(p.id,))

    def _query(self, vector, limit, language, under, exclude_paths, exclude_ids) -> list[Hit]:
        from qdrant_client import models as m
        must = []
        if language:
            must.append(m.FieldCondition(key="language", match=m.MatchValue(value=language.lower())))
        if under:
            must.append(m.FieldCondition(key="dirs", match=m.MatchValue(value=under.replace("\\", "/").strip("/"))))
        must_not = [m.FieldCondition(key="path", match=m.MatchValue(value=p)) for p in exclude_paths]
        if exclude_ids:
            must_not.append(m.HasIdCondition(has_id=list(exclude_ids)))
        res = self.client.query_points(self.collection, query=vector, limit=limit, with_payload=True,
                                       query_filter=m.Filter(must=must, must_not=must_not))
        return [Hit(path=r.payload["path"], start_line=r.payload["start_line"], end_line=r.payload["end_line"],
                    language=r.payload["language"], symbol=r.payload["symbol"], score=round(r.score, 4),
                    text=r.payload["text"]) for r in res.points]


def _openai_credentials() -> tuple[str | None, str | None]:
    """(api key, base url): environment, else the nearest .env (see llm.env_settings)."""
    from llm import env_settings
    s = env_settings()
    return s["api_key"], s["base_url"]


def _dirs(rel: str) -> list[str]:
    """Every ancestor directory of a path ("a/b/c.py" -> ["a", "a/b"]), for "under" filters."""
    parts = PurePosixPath(rel).parts[:-1]
    return ["/".join(parts[:i]) for i in range(1, len(parts) + 1)]


def _path_filter(path: str):
    from qdrant_client import models as m
    return m.Filter(must=[m.FieldCondition(key="path", match=m.MatchValue(value=path))])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Find conceptually related code (indexes incrementally first).")
    ap.add_argument("root")
    ap.add_argument("query", nargs="?")
    ap.add_argument("--similar", metavar="PATH:LINE")
    ap.add_argument("--limit", type=int, default=10)
    ap.add_argument("--lang")
    ap.add_argument("--under")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--url", help="Qdrant server (default: embedded store in the user cache)")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    if not a.query and not a.similar:
        ap.error("give a query or --similar PATH:LINE")
    with SemanticIndex(a.root, model=a.model, url=a.url) as idx:
        stats = idx.index(progress=lambda d, t: print(f"\rembedding {d}/{t} files", end="", file=sys.stderr))
        print(f"\r{stats}", file=sys.stderr)
        if a.similar:
            path, _, line = a.similar.rpartition(":")
            hits = idx.similar(path, int(line), limit=a.limit, language=a.lang, under=a.under)
        else:
            hits = idx.search(a.query, limit=a.limit, language=a.lang, under=a.under)
    if a.json:
        import json
        print(json.dumps([asdict(h) for h in hits], indent=2))
        return 0
    for h in hits:
        first = next((l.strip() for l in h.text.splitlines() if l.strip()), "")
        print(f"{h.score:.3f}  {h.path}:{h.start_line}-{h.end_line}  {h.symbol or ''}\n       {first[:110]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
