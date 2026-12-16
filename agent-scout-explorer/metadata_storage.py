"""Persistent metadata about a repository in SQLite: files, symbols, relationships and indexing state.

One database per repository (default: in the user cache, never inside the repository), shared by every
indexer in this folder. It answers "what changed since tool X last ran?" without re-reading the repository:

    store = MetadataStore("path/to/repo")
    changes = store.scan()                            # files added / modified / removed since the last scan
    for path in store.pending("graphify"):            # files this indexer has not processed at their current hash
        ...
        store.replace_file(path, symbols, relationships, source="graphify")
        store.mark_indexed("graphify", path)
    store.resolve()                                   # link relationships to the symbols they name
    store.symbols("discover"); store.relations("discover", direction="in", kind="calls")

Model:
  files          path (repo-relative, "/"), language, size, mtime_ns, hash (sha1 of the content)
  symbols        name, qualified_name ("Class.method"), kind, lines, parent, owned by a file and a source
  relationships  src symbol (NULL = the file itself) -kind-> dst_name, linked to dst_id once resolved;
                 re-indexing the target's file unlinks (dst_id NULL) and resolve() re-links, so no edge breaks
  index_state    per (indexer, file): the file hash it processed and ok/failed
Deleting a file row (scan finds it gone) deletes its symbols, relationships and state (foreign keys cascade).

Usage: python metadata_storage.py ROOT [--ingest-graph] [--symbol NAME] [--delete]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sqlite3
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

from repository_discovery import VENDORED_DIRS, discover

CACHE = Path(os.environ.get("SCOUT_CACHE", Path.home() / ".cache" / "agent-scout-explorer"))
SCHEMA_VERSION = 1
SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS files (
    id INTEGER PRIMARY KEY, path TEXT NOT NULL UNIQUE, language TEXT,
    size INTEGER, mtime_ns INTEGER, hash TEXT, scanned_at REAL);
CREATE TABLE IF NOT EXISTS symbols (
    id INTEGER PRIMARY KEY, file_id INTEGER NOT NULL REFERENCES files(id) ON DELETE CASCADE,
    source TEXT NOT NULL, name TEXT NOT NULL, qualified_name TEXT NOT NULL, kind TEXT,
    start_line INTEGER, end_line INTEGER, parent_id INTEGER REFERENCES symbols(id) ON DELETE SET NULL,
    extra TEXT);
CREATE INDEX IF NOT EXISTS symbols_name ON symbols(name);
CREATE INDEX IF NOT EXISTS symbols_qualified ON symbols(qualified_name);
CREATE INDEX IF NOT EXISTS symbols_file ON symbols(file_id, source);
CREATE TABLE IF NOT EXISTS relationships (
    id INTEGER PRIMARY KEY, file_id INTEGER NOT NULL REFERENCES files(id) ON DELETE CASCADE,
    source TEXT NOT NULL, src_id INTEGER REFERENCES symbols(id) ON DELETE CASCADE, kind TEXT NOT NULL,
    dst_name TEXT NOT NULL, dst_path TEXT, dst_id INTEGER REFERENCES symbols(id) ON DELETE SET NULL,
    line INTEGER, confidence TEXT);
CREATE INDEX IF NOT EXISTS rel_src ON relationships(src_id);
CREATE INDEX IF NOT EXISTS rel_dst ON relationships(dst_id);
CREATE INDEX IF NOT EXISTS rel_dst_name ON relationships(dst_name);
CREATE INDEX IF NOT EXISTS rel_file ON relationships(file_id, source);
CREATE TABLE IF NOT EXISTS removed_files (
    id INTEGER PRIMARY KEY, path TEXT NOT NULL, hash TEXT, removed_at REAL);
CREATE TABLE IF NOT EXISTS index_state (
    indexer TEXT NOT NULL, file_id INTEGER NOT NULL REFERENCES files(id) ON DELETE CASCADE,
    hash TEXT, status TEXT NOT NULL CHECK (status IN ('ok', 'failed')), error TEXT, updated_at REAL,
    PRIMARY KEY (indexer, file_id));
"""


class MetadataError(RuntimeError):
    pass


# A file modified within this window of a scan may change again without its size or mtime changing
# (coarse filesystem clocks): such "racy" files are re-hashed on the next scan, as git does.
RACY_WINDOW_S = 2.0


@dataclass
class ChangeSet:
    added: list[str] = field(default_factory=list)
    modified: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)
    renamed: list[tuple[str, str]] = field(default_factory=list)  # (old, new), same content; not in added/removed
    unchanged: int = 0

    def __bool__(self) -> bool:
        return bool(self.added or self.modified or self.removed or self.renamed)


def default_db_path(root: str | os.PathLike) -> Path:
    root = Path(root).resolve()
    digest = hashlib.sha1(str(root).lower().encode()).hexdigest()[:8]
    return CACHE / "metadata" / f"{re.sub(r'[^A-Za-z0-9_-]+', '-', root.name)[:50]}-{digest}.sqlite"


class MetadataStore:
    def __init__(self, root: str | os.PathLike, db: str | os.PathLike | None = None):
        self.root = Path(root).resolve()
        if not self.root.is_dir():
            raise MetadataError(f"not a directory: {self.root}")
        path = Path(db) if db and str(db) != ":memory:" else (None if db else default_db_path(self.root))
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path  # None for an in-memory store
        self.db = sqlite3.connect(str(path) if path else ":memory:", timeout=30)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA foreign_keys = ON")
        self.db.execute("PRAGMA journal_mode = WAL")  # readers do not block the indexer writing
        self.db.executescript(SCHEMA)
        with self.db:
            meta = dict(self.db.execute("SELECT key, value FROM meta").fetchall())
            if meta.get("root") and Path(meta["root"]) != self.root:
                raise MetadataError(f"{path} belongs to {meta['root']}, not {self.root}")
            if int(meta.get("schema_version", SCHEMA_VERSION)) != SCHEMA_VERSION:
                raise MetadataError(f"{path} has schema {meta['schema_version']}, this code needs {SCHEMA_VERSION}")
            self.db.executemany("INSERT OR IGNORE INTO meta VALUES (?, ?)",
                                [("root", str(self.root)), ("schema_version", str(SCHEMA_VERSION))])

    def close(self) -> None:
        self.db.close()

    def delete(self) -> list[str]:
        """Close the store and delete its database file (with SQLite's -wal and -shm side files): all files,
        symbols, relationships and indexing state of this repository. The repository itself is untouched.
        Returns the deleted paths. The store cannot be used afterwards; a new MetadataStore starts empty."""
        self.db.close()
        if self.path is None:
            return []
        deleted = []
        for f in (self.path, Path(f"{self.path}-wal"), Path(f"{self.path}-shm")):
            try:
                f.unlink()
                deleted.append(str(f))
            except FileNotFoundError:
                pass
            except OSError as e:  # Windows: another process still has the database open
                raise MetadataError(f"cannot delete {f}: {e} (close other users of the database first)") from e
        return deleted

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    # ---------- files ----------
    def scan(self, *, exclude: Iterable[str] = VENDORED_DIRS, hidden: bool = False) -> ChangeSet:
        """Sync the files table with the repository. A file whose size and mtime are unchanged is not re-read
        (unless it was modified just before the last scan); otherwise it is hashed and counts as modified only
        if its content changed. A removed and an added file with the same content are reported as renamed.
        Removed paths are also logged for removed_since(), so indexers learn of them even after a crash."""
        from code_parsing import detect_language
        known = {r["path"]: r for r in self.db.execute("SELECT path, size, mtime_ns, hash, scanned_at FROM files")}
        cs, now, rows = ChangeSet(), time.time(), []
        current = discover(self.root, kind="file", exclude=exclude, hidden=hidden)
        for rel in current:
            try:
                st = (self.root / rel).stat()
            except OSError:
                continue
            old = known.get(rel)
            if (old and old["size"] == st.st_size and old["mtime_ns"] == st.st_mtime_ns
                    and st.st_mtime_ns / 1e9 < (old["scanned_at"] or 0) - RACY_WINDOW_S):
                cs.unchanged += 1
                continue
            try:
                digest = _hash(self.root / rel)
            except OSError:
                continue
            if old is None:
                cs.added.append(rel)
            elif old["hash"] != digest:
                cs.modified.append(rel)
            else:
                cs.unchanged += 1  # touched, same content
            rows.append((rel, detect_language(rel), st.st_size, st.st_mtime_ns, digest, now))
        removed = sorted(set(known) - set(current))
        added_by_hash: dict = {}
        for rel, *_, digest, _ in rows:
            if rel in cs.added:
                added_by_hash.setdefault(digest, []).append(rel)
        removed_by_hash: dict = {}
        for rel in removed:
            removed_by_hash.setdefault(known[rel]["hash"], []).append(rel)
        for digest, olds in removed_by_hash.items():  # only unambiguous one-to-one moves count as renames
            news = added_by_hash.get(digest, [])
            if len(olds) == 1 and len(news) == 1:
                cs.renamed.append((olds[0], news[0]))
        moved_old, moved_new = {o for o, _ in cs.renamed}, {n for _, n in cs.renamed}
        cs.added = [a for a in cs.added if a not in moved_new]
        cs.removed = [r for r in removed if r not in moved_old]
        with self.db:
            self.db.executemany("INSERT INTO removed_files (path, hash, removed_at) VALUES (?, ?, ?)",
                                [(r, known[r]["hash"], now) for r in removed])
            self.db.executemany(
                "INSERT INTO files (path, language, size, mtime_ns, hash, scanned_at) VALUES (?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(path) DO UPDATE SET language=excluded.language, size=excluded.size, "
                "mtime_ns=excluded.mtime_ns, hash=excluded.hash, scanned_at=excluded.scanned_at", rows)
            self.db.executemany("DELETE FROM files WHERE path = ?", [(p,) for p in removed])
            self.db.execute("INSERT OR REPLACE INTO meta VALUES ('last_scan', ?)", (str(now),))
        return cs

    def file(self, path: str) -> dict | None:
        r = self.db.execute("SELECT * FROM files WHERE path = ?", (_norm(path),)).fetchone()
        return dict(r) if r else None

    def files(self, *, language: str | None = None, under: str | None = None) -> list[dict]:
        sql, args = "SELECT * FROM files WHERE 1", []
        if language:
            sql += " AND language = ?"
            args.append(language)
        if under:
            sql += " AND path LIKE ? ESCAPE '\\'"
            args.append(_like_prefix(_norm(under).rstrip("/") + "/"))
        return [dict(r) for r in self.db.execute(sql + " ORDER BY path", args)]

    # ---------- symbols and relationships ----------
    def replace_file(self, path: str, symbols: Iterable[dict], relationships: Iterable[dict] = (), *,
                     source: str) -> None:
        """Replace everything `source` (an indexer name) recorded for one file, atomically.

        symbols: {"key": local id, "name", "kind"?, "qualified_name"? (default: parent's + "." + name),
                  "start_line"?, "end_line"?, "parent"? (key of another symbol in this call), "extra"? (dict)}
        relationships: {"src": symbol key or None (the file), "kind", "dst": name or qualified name,
                        "dst_path"? (file the target is in, to pick among same-named symbols),
                        "line"?, "confidence"?}
        Parents must come before their children."""
        file_id = self._file_id(path)
        with self.db:
            self.db.execute("DELETE FROM relationships WHERE file_id = ? AND source = ?", (file_id, source))
            self.db.execute("DELETE FROM symbols WHERE file_id = ? AND source = ?", (file_id, source))
            ids: dict = {}
            qualified: dict = {}
            for s in symbols:
                parent = s.get("parent")
                if parent is not None and parent not in ids:
                    raise MetadataError(f"{path}: parent {parent!r} of {s['name']!r} not given before it")
                q = s.get("qualified_name") or (f"{qualified[parent]}.{s['name']}" if parent is not None else s["name"])
                cur = self.db.execute(
                    "INSERT INTO symbols (file_id, source, name, qualified_name, kind, start_line, end_line, "
                    "parent_id, extra) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (file_id, source, s["name"], q, s.get("kind"), s.get("start_line"), s.get("end_line"),
                     ids.get(parent), json.dumps(s["extra"]) if s.get("extra") else None))
                if s.get("key") is not None:
                    ids[s["key"]], qualified[s["key"]] = cur.lastrowid, q
            rows = []
            for r in relationships:
                if r.get("src") is not None and r["src"] not in ids:
                    raise MetadataError(f"{path}: relationship source {r['src']!r} is not a symbol of this file")
                rows.append((file_id, source, ids.get(r.get("src")), r["kind"], r["dst"],
                             _norm(r["dst_path"]) if r.get("dst_path") else None, r.get("line"), r.get("confidence")))
            self.db.executemany(
                "INSERT INTO relationships (file_id, source, src_id, kind, dst_name, dst_path, line, confidence) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)", rows)

    def resolve(self) -> int:
        """Link unresolved relationships to symbols: by qualified name (in dst_path when given), else by plain
        name; only when exactly one symbol matches. Returns how many were linked. Run after indexing."""
        before = self.db.execute("SELECT count(*) FROM relationships WHERE dst_id IS NULL").fetchone()[0]
        with self.db:
            for col in ("qualified_name", "name"):
                self.db.execute(f"""
                    UPDATE relationships SET dst_id = (
                        SELECT s.id FROM symbols s JOIN files f ON f.id = s.file_id
                        WHERE s.{col} = relationships.dst_name
                          AND (relationships.dst_path IS NULL OR f.path = relationships.dst_path))
                    WHERE dst_id IS NULL AND (
                        SELECT count(*) FROM symbols s JOIN files f ON f.id = s.file_id
                        WHERE s.{col} = relationships.dst_name
                          AND (relationships.dst_path IS NULL OR f.path = relationships.dst_path)) = 1""")
        after = self.db.execute("SELECT count(*) FROM relationships WHERE dst_id IS NULL").fetchone()[0]
        return before - after

    def symbols(self, name: str | None = None, *, qualified_name: str | None = None, kind: str | None = None,
                path: str | None = None, source: str | None = None, limit: int = 200) -> list[dict]:
        """Symbols by exact name or qualified name (* and ? wildcards allowed), kind, file or source."""
        sql = ("SELECT s.id, s.name, s.qualified_name, s.kind, f.path, s.start_line, s.end_line, s.source, "
               "p.qualified_name AS parent FROM symbols s JOIN files f ON f.id = s.file_id "
               "LEFT JOIN symbols p ON p.id = s.parent_id WHERE 1")
        args: list = []
        for col, value in (("s.name", name), ("s.qualified_name", qualified_name)):
            if value:
                sql += f" AND {col} {'GLOB' if any(c in value for c in '*?[') else '='} ?"
                args.append(value)
        for col, value in (("s.kind", kind), ("f.path", _norm(path) if path else None), ("s.source", source)):
            if value:
                sql += f" AND {col} = ?"
                args.append(value)
        return [dict(r) for r in self.db.execute(sql + " ORDER BY f.path, s.start_line LIMIT ?", args + [limit])]

    def relations(self, symbol: int | str, *, direction: str = "out", kind: str | None = None,
                  limit: int = 500) -> list[dict]:
        """Relationships of a symbol (id, qualified name or name; a name may match several symbols).
        out: what it calls/imports/inherits; in: what calls/imports/inherits it (resolved links, plus
        unresolved ones whose target name matches)."""
        if direction not in ("in", "out"):
            raise MetadataError("direction must be 'in' or 'out'")
        if isinstance(symbol, int):
            ids = [symbol]
        else:
            ids = [r[0] for r in self.db.execute(
                "SELECT id FROM symbols WHERE qualified_name = ? UNION SELECT id FROM symbols WHERE name = ?",
                (symbol, symbol))]
        if not ids:
            return []
        marks = ",".join("?" * len(ids))
        if direction == "out":
            where, args = f"r.src_id IN ({marks})", ids
        else:
            names = [r[0] for r in self.db.execute(
                f"SELECT qualified_name FROM symbols WHERE id IN ({marks}) "
                f"UNION SELECT name FROM symbols WHERE id IN ({marks})", ids + ids)]
            where = f"(r.dst_id IN ({marks}) OR (r.dst_id IS NULL AND r.dst_name IN ({','.join('?' * len(names))})))"
            args = ids + names
        if kind:
            where += " AND r.kind = ?"
            args = args + [kind]
        sql = f"""SELECT r.kind, f.path, r.line, r.confidence, r.source,
                         COALESCE(src.qualified_name, f.path) AS src, r.dst_name AS dst,
                         df.path AS dst_file, d.start_line AS dst_line, r.dst_id IS NOT NULL AS resolved
                  FROM relationships r JOIN files f ON f.id = r.file_id
                  LEFT JOIN symbols src ON src.id = r.src_id
                  LEFT JOIN symbols d ON d.id = r.dst_id LEFT JOIN files df ON df.id = d.file_id
                  WHERE {where} ORDER BY f.path, r.line LIMIT ?"""
        return [dict(r) for r in self.db.execute(sql, args + [limit])]

    def file_dependencies(self, kinds: Iterable[str] = ("imports", "imports_from", "calls", "inherits",
                                                         "references", "uses", "implements", "extends")) -> dict[str, list[str]]:
        """File -> files it depends on, from relationships whose target is a symbol (resolved) or a file path,
        across files only. The file-level view graph_algorithms works on, without rebuilding any graph."""
        kinds = list(kinds)
        marks = ",".join("?" * len(kinds))
        rows = self.db.execute(f"""
            SELECT f.path, df.path FROM relationships r JOIN files f ON f.id = r.file_id
              JOIN symbols d ON d.id = r.dst_id JOIN files df ON df.id = d.file_id
             WHERE r.kind IN ({marks}) AND f.path != df.path
            UNION
            SELECT f.path, df.path FROM relationships r JOIN files f ON f.id = r.file_id
              JOIN files df ON df.path = r.dst_name
             WHERE r.dst_id IS NULL AND r.kind IN ({marks}) AND f.path != df.path""", kinds + kinds).fetchall()
        out: dict[str, list[str]] = {}
        for a, b in rows:
            out.setdefault(a, []).append(b)
        return {k: sorted(v) for k, v in sorted(out.items())}

    # ---------- indexing state ----------
    def mark_indexed(self, indexer: str, path: str, *, ok: bool = True, error: str | None = None) -> None:
        """Record that indexer processed path at its current content hash (or failed on it)."""
        file_id = self._file_id(path)
        with self.db:
            self.db.execute(
                "INSERT OR REPLACE INTO index_state (indexer, file_id, hash, status, error, updated_at) "
                "SELECT ?, id, hash, ?, ?, ? FROM files WHERE id = ?",
                (indexer, "ok" if ok else "failed", error, time.time(), file_id))

    def removed_since(self, indexer: str) -> tuple[list[str], int]:
        """Paths removed (or renamed away) since the indexer last acknowledged removals, and the log position
        to pass to ack_removed() once it has dropped them. A new indexer starts at the end of the log."""
        cursor = self.db.execute("SELECT value FROM meta WHERE key = ?", (f"removed_cursor:{indexer}",)).fetchone()
        last = self.db.execute("SELECT coalesce(max(id), 0) FROM removed_files").fetchone()[0]
        if cursor is None:
            self.ack_removed(indexer, last)
            return [], last
        rows = self.db.execute("SELECT DISTINCT path FROM removed_files WHERE id > ? AND id <= ? ORDER BY path",
                               (int(cursor[0]), last)).fetchall()
        # a path removed and then re-added is current again: the indexer re-processes it as pending instead
        return [r[0] for r in rows if not self.file(r[0])], last

    def ack_removed(self, indexer: str, position: int) -> None:
        with self.db:
            self.db.execute("INSERT OR REPLACE INTO meta VALUES (?, ?)", (f"removed_cursor:{indexer}", str(position)))

    def pending(self, indexer: str, *, language: str | Iterable[str] | None = None,
                retry_failed: bool = True) -> list[str]:
        """Files the indexer still has to process: never indexed, changed since, or failed last time."""
        sql = ("SELECT f.path FROM files f LEFT JOIN index_state s ON s.file_id = f.id AND s.indexer = ? "
               "WHERE (s.file_id IS NULL OR s.hash IS NOT f.hash" + (" OR s.status = 'failed')" if retry_failed else ")"))
        args = [indexer]
        if language:
            langs = [language] if isinstance(language, str) else list(language)
            sql += f" AND f.language IN ({','.join('?' * len(langs))})"
            args += langs
        return [r[0] for r in self.db.execute(sql + " ORDER BY f.path", args)]

    def state(self, indexer: str | None = None) -> dict:
        """Per indexer: files ok and current, ok but stale (file changed since), failed, never indexed."""
        indexers = [indexer] if indexer else [r[0] for r in self.db.execute("SELECT DISTINCT indexer FROM index_state")]
        total = self.db.execute("SELECT count(*) FROM files").fetchone()[0]
        out = {}
        for ix in indexers:
            r = self.db.execute("""
                SELECT sum(s.status = 'ok' AND s.hash = f.hash), sum(s.status = 'ok' AND s.hash IS NOT f.hash),
                       sum(s.status = 'failed'), count(s.file_id), max(s.updated_at)
                FROM files f LEFT JOIN index_state s ON s.file_id = f.id AND s.indexer = ?""", (ix,)).fetchone()
            out[ix] = {"current": r[0] or 0, "stale": r[1] or 0, "failed": r[2] or 0, "never": total - r[3],
                       "last_indexed": r[4]}
        return out

    def stats(self) -> dict:
        q = lambda sql: self.db.execute(sql).fetchone()[0]  # noqa: E731
        return {"files": q("SELECT count(*) FROM files"), "symbols": q("SELECT count(*) FROM symbols"),
                "relationships": q("SELECT count(*) FROM relationships"),
                "unresolved": q("SELECT count(*) FROM relationships WHERE dst_id IS NULL"),
                "languages": dict(self.db.execute("SELECT language, count(*) FROM files WHERE language IS NOT NULL "
                                                  "GROUP BY language ORDER BY 2 DESC").fetchall()),
                "indexers": self.state()}

    def _file_id(self, path: str) -> int:
        r = self.db.execute("SELECT id FROM files WHERE path = ?", (_norm(path),)).fetchone()
        if not r:
            raise MetadataError(f"{path} is not in the files table (run scan() first)")
        return r[0]


def _norm(path: str) -> str:
    p = str(path).replace("\\", "/")
    return p[2:] if p.startswith("./") else p


def _like_prefix(prefix: str) -> str:
    return re.sub(r"([%_\\])", r"\\\1", prefix) + "%"


def _hash(path: Path) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


# ---------- loader: knowledge_graph (graphify) ----------
_SKIP_TYPES = {"rationale", "document", "concept"}   # docstrings, docs, external packages
_STRUCTURE = {"contains", "method", "rationale_for"}  # nesting, not relationships


def ingest_knowledge_graph(store: MetadataStore, kg, *, indexer: str = "graphify") -> dict:
    """Store a KnowledgeGraph's symbols and relationships, file by file, and mark those files indexed.
    graphify gives start lines but no end lines or kinds; kind is inferred from its labels
    ("f()" function, ".m()" method, a node with methods or bases: class, else "symbol")."""
    g = kg.graph
    known = {f["path"] for f in store.files()}

    def is_file_node(n, d):
        return d.get("label") == Path(d.get("source_file") or "").name

    def is_symbol(n):
        d = g.nodes[n]
        return d.get("source_file") in known and d.get("file_type") not in _SKIP_TYPES and not is_file_node(n, d)

    def line(loc):
        m = re.match(r"L(\d+)", loc or "")
        return int(m.group(1)) if m else None

    parent = {v: u for u, v, d in g.edges(data=True) if d.get("relation") == "method"}
    by_file: dict[str, list] = {}
    for n, d in g.nodes(data=True):
        if is_symbol(n):
            by_file.setdefault(d["source_file"], []).append(n)

    def kind(n):
        label = g.nodes[n].get("label") or ""
        if label.startswith(".") and label.endswith("()") or n in parent:
            return "method"
        if label.endswith("()"):
            return "function"
        if any(d.get("relation") in ("method", "inherits") for _, _, d in g.out_edges(n, data=True)):
            return "class"
        return "symbol"

    def name(n):
        return (g.nodes[n].get("label") or n).lstrip(".").removesuffix("()")

    def qualified(n):
        return f"{name(parent[n])}.{name(n)}" if n in parent else name(n)

    files_with_nodes = {d.get("source_file") for _, d in g.nodes(data=True) if d.get("source_file") in known}
    edges_by_file: dict[str, list] = {}
    for u, v, d in g.edges(data=True):
        if d.get("relation") not in _STRUCTURE and d.get("source_file") in files_with_nodes:
            edges_by_file.setdefault(d["source_file"], []).append((u, v, d))
    counts = {"files": 0, "symbols": 0, "relationships": 0}
    for path in sorted(files_with_nodes):
        nodes = sorted(by_file.get(path, []), key=lambda n: (n in parent, line(g.nodes[n].get("source_location")) or 0))
        symbols = [{"key": n, "name": name(n), "kind": kind(n), "start_line": line(g.nodes[n].get("source_location")),
                    "parent": parent[n] if n in parent and parent[n] in by_file.get(path, ()) else None,
                    "extra": {"graph_id": n}} for n in nodes]
        mine = set(nodes)
        rels = []
        for u, v, d in edges_by_file.get(path, ()):
            src = u if u in mine else None
            if src is None and not is_file_node(u, g.nodes[u]):
                continue  # edge from a node we do not store (docstring, external)
            t = g.nodes[v]
            if is_symbol(v):
                dst, dst_path = qualified(v), t["source_file"]
            elif is_file_node(v, t) and t.get("source_file") in known:
                dst, dst_path = t["source_file"], None
            else:
                dst, dst_path = name(v), None  # external: library or builtin
            rels.append({"src": src, "kind": d["relation"], "dst": dst, "dst_path": dst_path,
                         "line": line(d.get("source_location")), "confidence": d.get("confidence")})
        store.replace_file(path, symbols, rels, source=indexer)
        store.mark_indexed(indexer, path)
        counts["files"] += 1
        counts["symbols"] += len(symbols)
        counts["relationships"] += len(rels)
    counts["linked"] = store.resolve()
    return counts


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Repository metadata in SQLite (files, symbols, relationships, state).")
    ap.add_argument("root")
    ap.add_argument("--db", help="database file (default: user cache)")
    ap.add_argument("--ingest-graph", action="store_true", help="build the knowledge graph and store its symbols")
    ap.add_argument("--symbol", help="show a symbol and its relationships")
    ap.add_argument("--delete", action="store_true", help="delete this repository's metadata database")
    a = ap.parse_args(argv)
    if a.delete:
        print(json.dumps({"deleted": MetadataStore(a.root, a.db).delete()}, indent=2))
        return 0
    with MetadataStore(a.root, a.db) as store:
        cs = store.scan()
        print(f"scan: +{len(cs.added)} ~{len(cs.modified)} -{len(cs.removed)} ={cs.unchanged}", file=sys.stderr)
        if a.ingest_graph:
            from knowledge_graph import build_graph
            print("ingest:", ingest_knowledge_graph(store, build_graph(a.root)), file=sys.stderr)
        if a.symbol:
            out = {"symbols": store.symbols(a.symbol), "calls": store.relations(a.symbol, direction="out"),
                   "called_by": store.relations(a.symbol, direction="in")}
        else:
            out = store.stats()
        print(json.dumps(out, indent=2, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
