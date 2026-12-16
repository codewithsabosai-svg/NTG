"""Incremental indexing: detect file modifications and re-run indexers only on what changed.

Detection is metadata_storage.scan(): size + mtime first, content hash when they differ (and for files
modified right before the previous scan, whose clock tick may hide a second edit), renames by content.
On top of it, an IncrementalIndexer runs registered indexers:

    inc = IncrementalIndexer(MetadataStore("path/to/repo"))
    inc.register("symbols", index=lambda paths: ..., remove=lambda paths: ..., languages={"python"})
    report = inc.update()          # scan, drop removed files, index new/changed/failed ones
    inc.watch(interval=5)          # keep doing it as files change (polling; Ctrl+C or stop event ends it)

An indexer is index(paths) -> None or {path: error} for files it failed on; raising fails the batch, which
is then retried file by file so one bad file does not block the others. remove(paths) drops removed files.
Progress is recorded per file in the store as it goes, so an interrupted run resumes where it stopped and a
crash between scan and indexing loses nothing (removals are logged and delivered on the next update).

Usage: python incremental_indexing.py ROOT [--watch] [--interval 5]   (prints what changed; no indexers)
"""
from __future__ import annotations

import argparse
import sys
import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Iterable

from metadata_storage import ChangeSet, MetadataStore

IndexFn = Callable[[list[str]], "dict[str, str] | None"]
RemoveFn = Callable[[list[str]], None]


@dataclass
class Indexer:
    name: str
    index: IndexFn
    remove: RemoveFn | None = None
    languages: frozenset[str] | None = None  # None: every file
    batch_size: int = 200


@dataclass
class IndexerRun:
    indexed: int = 0
    failed: dict[str, str] = field(default_factory=dict)
    removed: int = 0
    seconds: float = 0.0


@dataclass
class Report:
    changes: ChangeSet
    indexers: dict[str, IndexerRun]

    def summary(self) -> str:
        c = self.changes
        parts = [f"+{len(c.added)} ~{len(c.modified)} -{len(c.removed)} >{len(c.renamed)}"]
        for name, r in self.indexers.items():
            parts.append(f"{name}: {r.indexed} indexed, {len(r.failed)} failed, {r.removed} removed, {r.seconds:.1f}s")
        return " | ".join(parts)


class IncrementalIndexer:
    def __init__(self, store: MetadataStore, *, exclude: Iterable[str] | None = None, hidden: bool = False):
        self.store = store
        self._scan_args = {"hidden": hidden} | ({"exclude": exclude} if exclude is not None else {})
        self.indexers: dict[str, Indexer] = {}

    def register(self, name: str, index: IndexFn, *, remove: RemoveFn | None = None,
                 languages: Iterable[str] | None = None, batch_size: int = 200) -> None:
        if name in self.indexers:
            raise ValueError(f"indexer {name!r} already registered")
        self.indexers[name] = Indexer(name, index, remove, frozenset(languages) if languages else None, batch_size)
        self.store.removed_since(name)  # a new indexer starts at the end of the removal log

    def detect(self) -> ChangeSet:
        """Scan once: what was added, modified, removed or renamed since the previous scan."""
        return self.store.scan(**self._scan_args)

    def update(self, changes: ChangeSet | None = None) -> Report:
        """Scan (unless changes are given), then bring every indexer up to date."""
        changes = self.detect() if changes is None else changes
        return Report(changes, {name: self._run(ix) for name, ix in self.indexers.items()})

    def _run(self, ix: Indexer) -> IndexerRun:
        run, t0 = IndexerRun(), time.perf_counter()
        gone, position = self.store.removed_since(ix.name)
        if gone and ix.remove:
            ix.remove(gone)  # raises: position not acknowledged, retried next update
        self.store.ack_removed(ix.name, position)
        run.removed = len(gone)
        todo = self.store.pending(ix.name, language=ix.languages)
        for i in range(0, len(todo), ix.batch_size):
            batch = todo[i:i + ix.batch_size]
            for path, error in self._index_batch(ix, batch).items():
                if self.store.file(path) is None:  # deleted while indexing: next scan logs the removal
                    continue
                self.store.mark_indexed(ix.name, path, ok=error is None, error=error)
                if error is None:
                    run.indexed += 1
                else:
                    run.failed[path] = error
        run.seconds = time.perf_counter() - t0
        return run

    @staticmethod
    def _index_batch(ix: Indexer, batch: list[str]) -> dict[str, str | None]:
        try:
            failures = ix.index(batch) or {}
            return {p: failures.get(p) for p in batch}
        except Exception as e:  # noqa: BLE001 - an indexer failure must not stop the others
            if len(batch) == 1:
                return {batch[0]: f"{type(e).__name__}: {e}"}
        out: dict[str, str | None] = {}
        for p in batch:  # isolate the file(s) that make the batch fail
            out |= IncrementalIndexer._index_batch(ix, [p])
        return out

    def watch(self, *, interval: float = 5.0, settle: float = 1.0, stop: threading.Event | None = None,
              on_update: Callable[[Report], None] | None = None, max_updates: int | None = None) -> None:
        """Poll for changes every `interval` seconds and update when files change. After a change, waits until
        a scan `settle` seconds later finds nothing new (editors and git write in bursts), then indexes once.
        Runs until stop is set, max_updates updates ran, or KeyboardInterrupt."""
        # shortcut: polling re-stats every file each interval (0.4 s for 8k files); use OS file events
        # (watchdog) if repositories get much larger or intervals much shorter.
        stop = stop or threading.Event()
        updates = 0
        try:
            while not stop.is_set():
                changes = self.detect()
                if changes:
                    while not stop.wait(settle):
                        more = self.detect()
                        if not more:
                            break
                        changes = _merge(changes, more)
                    report = self.update(changes)
                    updates += 1
                    if on_update:
                        on_update(report)
                    if max_updates is not None and updates >= max_updates:
                        return
                stop.wait(interval)
        except KeyboardInterrupt:
            return


def _merge(a: ChangeSet, b: ChangeSet) -> ChangeSet:
    """Changes of two consecutive scans as one: a file added then modified is added, added then removed
    disappears, and so on."""
    added = [p for p in a.added if p not in b.removed] + [p for p in b.added if p not in a.removed]
    readded = [p for p in b.added if p in a.removed]  # removed then back: a modification
    modified = sorted(set(p for p in a.modified + b.modified + readded if p not in b.removed and p not in added))
    removed = sorted(set(p for p in a.removed if p not in b.added) | {p for p in b.removed if p not in a.added})
    return ChangeSet(added=sorted(set(added)), modified=modified, removed=removed,
                     renamed=a.renamed + b.renamed, unchanged=b.unchanged)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Detect file modifications since the last scan.")
    ap.add_argument("root")
    ap.add_argument("--db", help="metadata database (default: user cache)")
    ap.add_argument("--watch", action="store_true", help="keep watching and report each change")
    ap.add_argument("--interval", type=float, default=5.0)
    a = ap.parse_args(argv)

    def show(c: ChangeSet) -> None:
        for label, paths in (("added", c.added), ("modified", c.modified), ("removed", c.removed)):
            for p in paths:
                print(f"{label:9} {p}")
        for old, new in c.renamed:
            print(f"renamed   {old} -> {new}")
        print(f"({len(c.added)} added, {len(c.modified)} modified, {len(c.removed)} removed, "
              f"{len(c.renamed)} renamed, {c.unchanged} unchanged)", file=sys.stderr, flush=True)

    with MetadataStore(a.root, a.db) as store:
        inc = IncrementalIndexer(store)
        if not a.watch:
            show(inc.detect())
            return 0
        inc.detect()
        print(f"watching {store.root} every {a.interval}s (Ctrl+C to stop)", file=sys.stderr, flush=True)
        inc.watch(interval=a.interval, on_update=lambda r: show(r.changes))
    return 0


if __name__ == "__main__":
    sys.exit(main())
