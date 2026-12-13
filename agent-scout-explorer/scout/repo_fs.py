"""Read-only repository access adapter. Every content read in every phase goes through here."""
from __future__ import annotations

import os
import stat
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Iterator

from .schemas import FileVersion


class BoundaryError(PermissionError):
    pass


@dataclass(frozen=True)
class Revalidation:
    ok: bool
    reason: str | None                # missing | symlink | junction | link_in_path | outside_boundary | not_regular_file | too_large | permission_denied | invalid_path | error
    version: FileVersion | None       # current version (None when not ok)
    changed: bool = False             # differs from the expected (inventory/search-time) version


def _bad_rel(rel: str) -> bool:
    parts = rel.split("/")
    return (not rel or rel.startswith("/") or "\\" in rel or ":" in rel or "\0" in rel
            or any(p in ("", ".", "..") for p in parts))


class RepoFS:
    def __init__(self, root: str | os.PathLike):
        self.root = Path(root).resolve(strict=True)

    def abs(self, rel: str) -> Path:
        """Resolve a repo-relative path; refuse anything (incl. via symlink/junction) outside root."""
        p = (self.root / rel).resolve()
        if p != self.root and self.root not in p.parents:
            raise BoundaryError(f"path escapes repository boundary: {rel}")
        return p

    def read_bytes(self, rel: str, limit: int) -> bytes:
        """Bounded read. Content is untrusted data: callers parse it, never execute it."""
        with open(self.abs(rel), "rb") as f:
            return f.read(limit)

    def read_text(self, rel: str, limit: int) -> tuple[str, bool]:
        """Returns (text, truncated)."""
        data = self.read_bytes(rel, limit + 1)
        return data[:limit].decode("utf-8", errors="replace"), len(data) > limit

    def revalidate(self, rel: str, expected: FileVersion | None = None, max_size: int | None = None) -> Revalidation:
        """Fresh check on every call (no caching): the file itself and every parent component.

        lstat rejects a link at the leaf; comparing realpath with the literal path rejects any
        symlink/junction in a parent directory and any boundary escape.
        """
        if _bad_rel(rel):
            return Revalidation(False, "invalid_path", None)
        p = self.root / rel
        try:
            st = os.lstat(p)
            if stat.S_ISLNK(st.st_mode):
                return Revalidation(False, "symlink", None)
            if hasattr(os.path, "isjunction") and os.path.isjunction(p):
                return Revalidation(False, "junction", None)
            if not stat.S_ISREG(st.st_mode):
                return Revalidation(False, "not_regular_file", None)
            real = Path(os.path.realpath(p))
        except FileNotFoundError:
            return Revalidation(False, "missing", None)
        except PermissionError:
            return Revalidation(False, "permission_denied", None)
        except OSError:
            return Revalidation(False, "error", None)
        if os.path.normcase(str(real)) != os.path.normcase(str(p)):
            inside = real == self.root or self.root in real.parents
            return Revalidation(False, "link_in_path" if inside else "outside_boundary", None)
        version = FileVersion.from_stat(st)
        if max_size is not None and st.st_size > max_size:
            return Revalidation(False, "too_large", version)
        return Revalidation(True, None, version, changed=expected is not None and not version.same_as(expected))

    @contextmanager
    def open_validated(self, rel: str, expected: FileVersion | None = None) -> Iterator[tuple[BinaryIO, Revalidation]]:
        """Revalidate, open read-only, then confirm the opened handle is the file that was validated.

        Narrows (does not eliminate) the check-then-open race: a swap between lstat and open is
        detected when size/mtime/file-id of the handle differ from the validated lstat.
        """
        rv = self.revalidate(rel, expected)
        if not rv.ok:
            raise BoundaryError(rv.reason or "invalid")
        with open(self.root / rel, "rb") as fh:
            if not FileVersion.from_stat(os.fstat(fh.fileno())).same_as(rv.version):
                raise BoundaryError("swapped_after_validation")
            yield fh, rv
