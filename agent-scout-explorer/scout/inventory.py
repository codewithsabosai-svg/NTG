"""Repository inventory: one bounded, read-only walk producing file metadata (never contents)."""
from __future__ import annotations

import hashlib
import os
import time
from pathlib import Path

import pathspec

from .schemas import FileEntry, FileVersion, Inventory, Limits, SkippedEntry

# Dependency caches, VCS internals and generated artifacts.
EXCLUDED_DIRS = frozenset({
    ".git", ".hg", ".svn", "node_modules", "bower_components", "__pycache__", ".venv", "venv",
    ".tox", ".nox", ".mypy_cache", ".pytest_cache", ".ruff_cache", ".gradle", ".next", ".nuxt",
    ".svelte-kit", ".turbo", ".parcel-cache", ".cache", "dist", "build", "target", "out", "coverage",
    ".terraform", ".idea", ".vs", "Pods", "DerivedData", ".dart_tool", "_build", "deps", ".eggs",
})

# Never inventoried: only the path and reason are recorded.
SENSITIVE = pathspec.GitIgnoreSpec.from_lines([
    ".env", ".env.*", "!.env.example", "!.env.sample", "!.env.template", "*.pem", "*.key", "*.p12",
    "*.pfx", "*.jks", "*.keystore", "id_rsa*", "id_dsa*", "id_ecdsa*", "id_ed25519*", ".npmrc",
    ".pypirc", ".netrc", "credentials.json", "secrets.*", "*.kdbx",
])

BINARY_EXTS = frozenset({
    ".png", ".jpg", ".jpeg", ".gif", ".bmp", ".ico", ".webp", ".tif", ".tiff", ".psd", ".zip", ".gz",
    ".tgz", ".bz2", ".xz", ".7z", ".rar", ".tar", ".jar", ".war", ".exe", ".dll", ".so", ".dylib",
    ".a", ".lib", ".o", ".obj", ".pyc", ".pyo", ".class", ".wasm", ".bin", ".dat", ".db", ".sqlite",
    ".sqlite3", ".pdf", ".doc", ".docx", ".xls", ".xlsx", ".ppt", ".pptx", ".mp3", ".mp4", ".wav",
    ".avi", ".mov", ".mkv", ".flac", ".ogg", ".woff", ".woff2", ".ttf", ".otf", ".eot", ".pdb",
    ".iso", ".dmg", ".apk", ".ipa", ".whl", ".egg", ".node", ".pack", ".idx",
})


def _is_junction(entry: os.DirEntry) -> bool:
    return hasattr(os.path, "isjunction") and os.path.isjunction(entry.path)


def _load_ignore(path: Path) -> pathspec.GitIgnoreSpec | None:
    try:
        return pathspec.GitIgnoreSpec.from_lines(path.read_text("utf-8", errors="replace").splitlines())
    except OSError:
        return None


def _ignored(specs: list[tuple[str, pathspec.GitIgnoreSpec]], rel: str, is_dir: bool) -> bool:
    """Gitignore semantics across files: the deepest file with a matching rule decides."""
    decision = None
    for base, spec in specs:
        sub = rel[len(base) + 1:] if base else rel
        r = spec.check_file(sub + "/" if is_dir else sub)
        if r.include is not None:
            decision = r.include
    return bool(decision)


def find_git_dir(root: Path) -> Path | None:
    for d in (root, *root.parents):
        g = d / ".git"
        if g.is_dir():
            return g
        if g.is_file():  # worktree / submodule: "gitdir: <path>"
            line = g.read_text("utf-8", errors="replace").strip()
            if line.startswith("gitdir:"):
                p = Path(line[7:].strip())
                return p if p.is_absolute() else (d / p).resolve()
    return None


def read_git_info(root: Path) -> dict:
    """Read HEAD from disk files; never runs git, so works without a git binary."""
    git_dir = find_git_dir(root)
    if git_dir is None:
        return {}
    info = {"git_dir_is_root": git_dir.parent == root, "branch": None, "head": None}
    try:
        common = git_dir
        if (git_dir / "commondir").is_file():
            common = (git_dir / (git_dir / "commondir").read_text().strip()).resolve()
        head = (git_dir / "HEAD").read_text("utf-8").strip()
        if head.startswith("ref:"):
            ref = head[4:].strip()
            info["branch"] = ref.removeprefix("refs/heads/")
            ref_file = common / ref
            if ref_file.is_file():
                info["head"] = ref_file.read_text().strip()
            elif (common / "packed-refs").is_file():
                for line in (common / "packed-refs").read_text("utf-8").splitlines():
                    if line.endswith(" " + ref):
                        info["head"] = line.split(" ", 1)[0]
                        break
        else:
            info["head"] = head  # detached
    except OSError as e:
        info["error"] = str(e)
    return info


def build_inventory(root: str, limits: Limits) -> Inventory:
    start = time.monotonic()
    deadline = start + limits.timeout_seconds
    rootp = Path(root)
    git = read_git_info(rootp)
    is_git = bool(git)

    base_specs: list[tuple[str, pathspec.GitIgnoreSpec]] = []
    if limits.extra_excludes:
        base_specs.append(("", pathspec.GitIgnoreSpec.from_lines(limits.extra_excludes)))
    if git.get("git_dir_is_root"):
        spec = _load_ignore(rootp / ".git" / "info" / "exclude")
        if spec:
            base_specs.append(("", spec))
    # shortcut: .gitignore files above the root and the global excludesfile are not read; add if scanning subdirs of repos matters.

    files: list[FileEntry] = []
    dirs: list[str] = []
    skipped: list[SkippedEntry] = []
    nested_repos: list[str] = []
    truncated, reason = False, None

    stack: list[tuple[str, int, list]] = [("", 0, base_specs)]
    while stack:
        rel_dir, depth, specs = stack.pop()
        abs_dir = rootp / rel_dir if rel_dir else rootp
        spec = _load_ignore(abs_dir / ".gitignore")
        if spec:
            specs = specs + [(rel_dir, spec)]
        try:
            with os.scandir(abs_dir) as it:
                entries = sorted(it, key=lambda e: e.name)
        except PermissionError:
            skipped.append(SkippedEntry(rel_dir or ".", "permission_denied"))
            continue
        except OSError as e:
            skipped.append(SkippedEntry(rel_dir or ".", f"error: {e.strerror or e}"))
            continue

        subdirs = []
        for e in entries:
            if time.monotonic() > deadline:
                truncated, reason = True, "timeout"
                break
            rel = f"{rel_dir}/{e.name}" if rel_dir else e.name
            try:
                if e.is_symlink() or _is_junction(e):
                    # Never followed: recording only. Targets may escape the boundary.
                    kind = "junction" if _is_junction(e) else "symlink"
                    try:
                        target = Path(os.path.realpath(e.path))
                        inside = target == rootp or rootp in target.parents
                    except OSError:
                        inside = False
                    skipped.append(SkippedEntry(rel, kind if inside else f"{kind}_outside_boundary"))
                    continue
                is_dir = e.is_dir(follow_symlinks=False)
            except OSError:
                skipped.append(SkippedEntry(rel, "error"))
                continue

            if is_dir:
                if e.name == ".git":
                    if rel_dir:
                        nested_repos.append(rel_dir)
                    continue
                if e.name in EXCLUDED_DIRS:
                    skipped.append(SkippedEntry(rel, "excluded_dir"))
                elif _ignored(specs, rel, True):
                    skipped.append(SkippedEntry(rel, "ignored"))
                elif depth + 1 > limits.max_depth:
                    skipped.append(SkippedEntry(rel, "depth_limit"))
                    truncated, reason = True, reason or "max_depth"
                else:
                    subdirs.append(rel)
                continue

            if e.name == ".git":  # worktree/submodule pointer file
                if rel_dir:
                    nested_repos.append(rel_dir)
                continue
            if SENSITIVE.match_file(e.name):
                skipped.append(SkippedEntry(rel, "sensitive"))
                continue
            if _ignored(specs, rel, False):
                skipped.append(SkippedEntry(rel, "ignored"))
                continue
            ext = os.path.splitext(e.name)[1].lower()
            if ext in BINARY_EXTS:
                skipped.append(SkippedEntry(rel, "binary"))
                continue
            if len(files) >= limits.max_files:
                truncated, reason = True, "max_files"
                break
            try:
                st = e.stat(follow_symlinks=False)
            except OSError:
                skipped.append(SkippedEntry(rel, "error"))
                continue
            files.append(FileEntry(rel, st.st_size, ext, FileVersion.from_stat(st)))

        if truncated and reason in ("timeout", "max_files"):
            break
        dirs.extend(subdirs)
        for d in reversed(subdirs):
            stack.append((d, depth + 1, specs))

    files.sort(key=lambda f: f.path)
    dirs.sort()
    skipped.sort(key=lambda s: (s.path, s.reason))
    h = hashlib.sha256()
    for f in files:
        h.update(f"{f.path}\0{f.size}\n".encode())
    if is_git:
        git["nested_repos"] = sorted(nested_repos)
    return Inventory(
        root=str(rootp), fingerprint=h.hexdigest()[:16], is_git=is_git, git=git, files=files,
        dirs=dirs, skipped=skipped, truncated=truncated, truncation_reason=reason,
        elapsed_seconds=round(time.monotonic() - start, 3),
    )
