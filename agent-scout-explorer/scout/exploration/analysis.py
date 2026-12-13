"""Sprint 5 specialized analyses, as registry tools over the existing services. Read-only, bounded, scoped.

Day 7: audit_dependencies, git_history, security_scan.  Day 8: performance_hotspots, analyze_config,
architecture_map. Every result is a heuristic signal with evidence; nothing here executes repository code,
contacts the network, or writes anything.
"""
from __future__ import annotations

import configparser
import json
import os
import re
import shutil
import subprocess
import tomllib
from collections import Counter
from typing import Literal

from pydantic import Field

from ..retrieval import SearchRequest
from .schemas import ToolOutcome
from .tools import Session, Tool, ToolError, _Args, _cap, _ev, redact


# ====================== Day 7: dependency audit ======================
class AuditArgs(_Args):
    project_root: str | None = Field(default=None, description="limit to one project root ('.' = repository root)")


def _pin(spec: str) -> str:
    s = spec.strip().strip("\"'")
    if s in ("", "*", "latest", "x", "any"):
        return "unpinned"
    if re.fullmatch(r"(==|=)?\s*v?\d+(\.\d+)*([.-][\w.]+)?", s) or s.startswith("==="):
        return "pinned"
    return "range"


def _norm(name: str) -> str:
    return re.sub(r"[-_.]+", "_", name).lower()


def _audit_dependencies(s: Session, a: AuditArgs, prov) -> ToolOutcome:
    rep = s.state.get("manifests")
    def governs(m) -> bool:   # inside the scope, or the project root of files inside it (root requirements.txt for src/)
        return s.in_scope(m.path) or m.project_root == "." or any(
            f.startswith(m.project_root + "/") for f in (s.scope_files or ()))
    want = (a.project_root or "").strip().strip("/") or "."
    mans = [m for m in (rep.manifests if rep else []) if governs(m) and (a.project_root is None or m.project_root == want)]
    if not mans:
        return ToolOutcome("empty", {"note": "no manifests in scope"})
    lockroots = {(m.project_root, m.ecosystem) for m in mans if m.kind == "lockfile"}
    lim, ev, rows = [], [], []
    used: dict[str, set[str]] = {}       # project root -> normalized imported top-level names
    undeclared: Counter = Counter()
    try:
        idx = s.index()
        for e in idx.edges:
            if e.kind == "external" and s.in_scope(e.source):
                root = max((m.project_root for m in mans if m.project_root == "." or e.source.startswith(m.project_root + "/")),
                           key=len, default=".")
                used.setdefault(root, set()).update({_norm(e.package or ""), _norm(e.module)})
                if not e.declared:
                    undeclared[e.package] += 1
    except ToolError as e:
        lim.append(f"import usage unavailable ({e}); declared-but-unused and undeclared imports not checked")
        idx = None
    for m in mans:
        if m.kind != "dependency" or not m.metadata.get("dependencies"):
            continue
        specs = m.metadata.get("dependency_specs", {})
        unpinned = [d for d in m.metadata["dependencies"] if d in specs and _pin(specs[d]) == "unpinned"]
        ranged = [d for d in m.metadata["dependencies"] if d in specs and _pin(specs[d]) == "range"]
        imported = used.get(m.project_root, set())
        unused = [d for d in m.metadata["dependencies"]
                  if idx is not None and not any(_norm(d) == u or _norm(d).endswith("_" + u) or u.startswith(_norm(d))
                                                 for u in imported if u)]
        row = {"manifest": m.path, "ecosystem": m.ecosystem, "declared": len(m.metadata["dependencies"]),
               "lockfile": (m.project_root, m.ecosystem) in lockroots,
               "unpinned": unpinned[:20], "ranged": len(ranged), "possibly_unused": unused[:20]}
        if m.parse_error:
            row["parse_error"] = m.parse_error
        rows.append(row)
        ev.append(_ev("dependency_audit", m.path, None, None,
                      f"{m.path}: {row['declared']} declared, lockfile={row['lockfile']}, unpinned={unpinned[:10]}, "
                      f"ranged={len(ranged)}, possibly_unused={unused[:10]}", "parsed", "heuristic",
                      {**prov, "key": m.path}))
    und = [f"{p} ({n} imports)" for p, n in undeclared.most_common(20)]
    if und:
        ev.append(_ev("dependency_audit", ".", None, None, "imported but not declared in any manifest: " + ", ".join(und),
                      "parsed", "heuristic", {**prov, "key": "undeclared"}))
    lim.append("no vulnerability database is consulted (offline); undeclared imports include standard libraries")
    return ToolOutcome("ok" if rows or und else "empty",
                       {"manifests": [f"[{e.evidence_id}] {e.content}" for e in ev], "rows": rows[:20],
                        "imported_but_undeclared (includes standard-library modules, which need no declaration)": und,
                        "note": "possibly_unused compares import names to package names; they can differ (PyYAML -> yaml)"},
                       ev, limitations=lim)


# ====================== Day 7: git history ======================
class GitHistoryArgs(_Args):
    path: str | None = Field(default=None, description="file or directory; default: the mission scope")
    limit: int = Field(default=20, ge=1, le=100, description="commits to read")
    grep: str | None = Field(default=None, max_length=100, description="only commits whose message contains this")


def git_available(s: Session) -> tuple[bool, str]:
    if not s.inventory.is_git:
        return False, "not a git repository"
    if shutil.which("git") is None:
        return False, "git executable not found (install git; Scout never installs it)"
    return True, ""


def _git(s: Session, args: list[str]) -> str:
    # repository config is untrusted: disable everything in it that can run a program or a pager
    cmd = ["git", "--no-pager", "-c", "core.fsmonitor=false", "-c", "log.showSignature=false",
           "-c", "core.pager=cat", "-c", "diff.external=", "-C", s.inventory.root, *args]
    env = {**os.environ, "GIT_CONFIG_NOSYSTEM": "1", "GIT_TERMINAL_PROMPT": "0", "GIT_OPTIONAL_LOCKS": "0",
           "GIT_PAGER": "cat", "LC_ALL": "C"}
    try:
        r = subprocess.run(cmd, capture_output=True, timeout=max(1.0, min(20.0, s.remaining())), env=env,
                           stdin=subprocess.DEVNULL)
    except subprocess.TimeoutExpired:
        raise ToolError("git timed out") from None
    if r.returncode != 0:
        raise ToolError(f"git failed: {r.stderr.decode('utf-8', 'replace').strip()[:300]}")
    return r.stdout.decode("utf-8", "replace")[:2_000_000]


def _git_history(s: Session, a: GitHistoryArgs, prov) -> ToolOutcome:
    if a.path and a.path.strip().strip("/") not in ("", "."):
        p = a.path.strip().strip("/")
        if not (s.in_scope(p) or any(f.startswith(p + "/") for f in (s.scope_files or {f.path for f in s.inventory.files}))):
            raise ToolError(f"{p} is outside the mission scope or not inventoried")
        specs = [p]
    else:
        specs = list(s.scope.directories) or ["."]
    if any(x.startswith(("-", ":")) or ".." in x.split("/") for x in specs):
        raise ToolError("invalid path")
    fmt = "%x1e%h%x1f%ad%x1f%s"
    args = ["log", f"-n{a.limit}", "--no-merges", "--date=short", f"--format={fmt}", "--name-only",
            "--relative", "--no-textconv", "--no-ext-diff", "--no-color"]
    if a.grep:
        args += ["-F", "-i", f"--grep={a.grep}"]
    out = _git(s, args + ["--", *specs])
    commits, churn = [], Counter()
    for block in out.split("\x1e")[1:]:
        head, _, files = block.partition("\n")
        h, date, subject = (head.split("\x1f") + ["", ""])[:3]
        changed = [f for f in files.splitlines() if f.strip() and s.in_scope(f.strip())]
        churn.update(changed)
        commits.append((h, date, redact(subject)[0][:160], changed))
    ev = [_ev("commit", c[3][0] if c[3] else ".", None, None,
              f"{c[0]} {c[1]} <<<untrusted commit message: {c[2]}>>> files: {', '.join(c[3][:8])}"
              f"{' +' + str(len(c[3]) - 8) if len(c[3]) > 8 else ''}", "git", "verified", {**prov, "key": c[0]})
          for c in commits[:s.budget.max_tool_result_items]]
    hot = [f"{f}: {n} of {len(commits)} commits" for f, n in churn.most_common(10)]
    if hot:
        ev.append(_ev("churn", ".", None, None, "most changed files: " + "; ".join(hot), "git", "verified",
                      {**prov, "key": "churn:" + ",".join(specs)}))
    return ToolOutcome("ok" if commits else "empty",
                       {"commits": [f"[{e.evidence_id}] {e.content}" for e in ev if e.kind == "commit"],
                        "churn": hot, "read": len(commits), "branch": s.inventory.git.get("branch"),
                        "note": "author identities are not reported"}, ev,
                       limitations=[f"only the last {a.limit} commits were read"] if len(commits) == a.limit else [])


# ====================== Day 7: security scan ======================
# shortcut: a fixed set of well-known risky patterns (like the redaction list); add rules here, not per language.
SECURITY_RULES: dict[str, tuple[str, list[str]]] = {
    "hardcoded_secret": ("high", [r"-----BEGIN [A-Z ]*PRIVATE KEY-----", r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b",
                                  r"\bgh[pousr]_[A-Za-z0-9]{30,}", r"\bxox[abpors]-[A-Za-z0-9-]{10,}",
                                  r"\bsk-[A-Za-z0-9_\-]{20,}",
                                  r"(?i)(api[_-]?key|secret|token|passw(or)?d)\w*\s*[:=]\s*['\"][^'\"\s]{8,}['\"]"]),
    "code_injection": ("high", [r"\b(eval|exec)\s*\(", r"new Function\s*\("]),
    "command_injection": ("high", [r"shell\s*=\s*True", r"\bos\.(system|popen)\s*\(", r"child_process",
                                   r"Runtime\.getRuntime\(\)\.exec", r"exec\.Command\(\s*\"(sh|bash|cmd)\""]),
    "unsafe_deserialization": ("high", [r"\b(pickle|cPickle|marshal|shelve|dill)\.loads?\s*\(", r"\byaml\.load\s*\(",
                                        r"ObjectInputStream", r"\bunserialize\s*\(", r"BinaryFormatter"]),
    "sql_injection": ("medium", [r"(?i)\b(execute|query|raw)\s*\(\s*f[\"']",
                                 r"(?i)\b(execute|query)\s*\([^)]*[\"']\s*(%|\+)",
                                 r"(?i)[\"'](SELECT|INSERT|UPDATE|DELETE)\b[^\"']*[\"']\s*(\+|%)"]),
    "tls_verification_disabled": ("medium", [r"verify\s*=\s*False", r"rejectUnauthorized\s*:\s*false",
                                             r"InsecureSkipVerify\s*:\s*true", r"CERT_NONE"]),
    "weak_crypto": ("low", [r"\bhashlib\.(md5|sha1)\b", r"(?i)\b(md5|sha1)\s*\(", r"MODE_ECB", r"/ECB/"]),
    "xss": ("medium", [r"\.innerHTML\s*=", r"dangerouslySetInnerHTML", r"document\.write\s*\(", r"\bmark_safe\s*\(",
                       r"\|\s*safe\b"]),
    "debug_enabled": ("low", [r"(?i)\bdebug\s*[:=]\s*true\b", r"\.run\([^)]*debug\s*=\s*True"]),
}


class SecurityArgs(_Args):
    categories: list[Literal[tuple(SECURITY_RULES)]] = Field(default_factory=list, description="default: all")
    directories: list[str] = Field(default_factory=list, max_length=10)
    max_per_category: int = Field(default=10, ge=1, le=30)


def _security_scan(s: Session, a: SecurityArgs, prov) -> ToolOutcome:
    flt = s.scoped_filter(a.directories)
    budget = s.retrieval_budget()
    ev, lines, lim, counts = [], [], [], {}
    for cat in a.categories or list(SECURITY_RULES):
        sev, pats = SECURITY_RULES[cat]
        res = s.retrieval.search(SearchRequest(pats, mode="regex", case="sensitive", filters=flt,
                                               max_returned_matches=a.max_per_category), budget)
        if res.status == "failed":
            lim.append(f"{cat}: search failed")
            continue
        if res.status == "incomplete":
            lim.append(f"{cat}: search incomplete ({', '.join(res.coverage.truncation_reasons)})")
        counts[cat] = len(res.matches)
        for m in res.matches:
            s.seen_matches[m.match_id] = m
            e = _ev("security", m.path, m.line, m.line, f"{cat} ({sev}): {m.preview.strip()}", "matched", "heuristic",
                    {**prov, "match_id": m.match_id, "rule": cat})
            ev.append(e)
            lines.append(f"[{e.evidence_id}] match_id={m.match_id} {m.path}:{m.line} {e.content[:180]}")
    sensitive = [x.path for x in s.inventory.skipped if x.reason == "sensitive" and s.in_scope_dir(x.path)]
    for path in sensitive[:20]:   # one item per file, so findings can cite the exact path (never its content)
        ev.append(_ev("security", path, None, None, f"sensitive file present (not read): {path}", "inventory",
                      "verified", {**prov, "key": "sensitive:" + path}))
    lim.append("pattern matches only (no data-flow analysis): confirm each with read_excerpt; secrets are redacted")
    shown, more = _cap(lines, s.budget.max_tool_result_items)
    return ToolOutcome("ok" if ev else "empty",
                       {"findings": shown, "omitted": more, "per_category": counts,
                        "sensitive_files_not_read": sensitive[:20]}, ev, limitations=lim)


# ====================== Day 8: performance ======================
class PerformanceArgs(_Args):
    path: str | None = Field(default=None, description="file or directory prefix; default: the mission scope")
    limit: int = Field(default=15, ge=1, le=50)


def _performance_hotspots(s: Session, a: PerformanceArgs, prov) -> ToolOutcome:
    from ..structure import load
    from ..structure.metrics import function_metrics
    idx = s.index()
    prefix = a.path.strip().strip("/").removeprefix(".") if a.path else ""   # "." = the whole scope
    files = [p for p in sorted(idx.files) if s.in_scope(p) and (not prefix or p == prefix or p.startswith(prefix + "/"))]
    if not files:
        raise ToolError("no structurally indexed files under that path in the mission scope")
    rows, lim, read = [], [], 0
    for p in files:
        if s.remaining() < 5 or read >= 400:
            lim.append(f"stopped after {read} of {len(files)} files (time/size bound)")
            break
        st = idx.files[p]
        loaded = load(st.language)
        if loaded is None or not st.symbols:
            continue
        try:
            data = s.retrieval.fs.read_bytes(p, idx.limits.max_file_bytes)
        except OSError:
            continue
        read += 1
        rows += function_metrics(data, loaded, st.symbols, idx.limits)

    def score(r):
        return (len(r["io_loop_calls"]) * 4 + r["max_loop_depth"] * 3 + r["branches"] // 5 + r["lines"] // 60)

    rows = sorted((r for r in rows if score(r) > 0), key=lambda r: (-score(r), r["symbol"].path))
    ev = []
    for r in rows[:a.limit]:
        f = r["symbol"]
        why = []
        if r["io_loop_calls"]:
            why.append(f"I/O-like calls inside loops: {', '.join(r['io_loop_calls'][:5])}")
        if r["max_loop_depth"] >= 2:
            why.append(f"loops nested {r['max_loop_depth']} deep")
        if r["branches"] >= 10:
            why.append(f"{r['branches']} branches")
        if r["lines"] >= 80:
            why.append(f"{r['lines']} lines")
        ev.append(_ev("hotspot", f.path, f.location.start_line, f.location.end_line,
                      f"{f.kind} {f.qualified_name}: {'; '.join(why) or 'loop calls: ' + ', '.join(r['loop_calls'])}",
                      "parsed", "heuristic", {**prov, "symbol_id": f.symbol_id}))
    lim.append("static signals only (nesting, calls in loops, size); nothing is executed or profiled")
    return ToolOutcome("ok" if ev else "empty",
                       {"hotspots": [f"[{e.evidence_id}] symbol_id={e.provenance['symbol_id']} {e.path}:{e.start_line} "
                                     f"{e.content}" for e in ev], "functions_measured": len(rows), "files_read": read},
                       ev, limitations=lim)


# ====================== Day 8: configuration ======================
class ConfigArgs(_Args):
    directories: list[str] = Field(default_factory=list, max_length=10)
    limit: int = Field(default=20, ge=1, le=50, description="config files to summarize")


ENV_READ = re.compile(r"""(?:os\.environ(?:\.get)?\s*[\[(]\s*|getenv\s*\(\s*|process\.env\.|process\.env\[\s*|
                          ENV\[\s*|ENV\.fetch\(\s*|env::var\(\s*|Environment\.GetEnvironmentVariable\(\s*)
                          ['"]?([A-Z][A-Z0-9_]{1,63})""", re.X)
_ENV_SEARCH = [r"os\.environ", r"getenv\s*\(", r"process\.env", r"ENV\[", r"ENV\.fetch", r"env::var\(",
               r"GetEnvironmentVariable"]


def _keys(text: str, ext: str, name: str) -> tuple[list[str], str]:
    """Key names only (values are never reported): dotted to depth 2 for structured formats."""
    def walk(d, pre="", depth=0):
        out = []
        if isinstance(d, dict):
            for k, v in d.items():
                out.append(pre + str(k))
                if depth < 1:
                    out += walk(v, pre + str(k) + ".", depth + 1)
        return out
    try:
        if ext == ".json":
            return walk(json.loads(text)), "json"
        if ext == ".toml":
            return walk(tomllib.loads(text)), "toml"
        if ext in (".ini", ".cfg", ".conf"):
            cp = configparser.ConfigParser(interpolation=None)
            cp.read_string(text)
            return [f"{sec}.{k}" for sec in cp.sections() for k in cp[sec]], "ini"
    except Exception as e:
        return [], f"unparsed ({type(e).__name__})"
    keys = re.findall(r"^(?:export\s+)?([A-Za-z_][\w.\-]*)\s*[:=]", text, re.M)   # yaml top keys, .env, properties
    return list(dict.fromkeys(keys)), "lines"


def _analyze_config(s: Session, a: ConfigArgs, prov) -> ToolOutcome:
    langs = s.state.get("languages")
    by_file = langs.by_file if langs else {}
    flt = s.scoped_filter(a.directories)
    files = [f for f in s.retrieval.filter_files(flt).files if s.in_scope(f.path)]
    name = lambda p: p.rsplit("/", 1)[-1].lower()
    ext = lambda p: "." + name(p).rsplit(".", 1)[1] if "." in name(p).lstrip(".") else ""
    cfg = [f for f in files if by_file.get(f.path, ("", ""))[1] == "config" or name(f.path).startswith(".env")
           or ext(f.path) in (".ini", ".cfg", ".conf", ".properties", ".toml")]
    ev, lines, documented = [], [], set()
    for f in cfg[:a.limit]:
        try:
            text, _ = s.retrieval.fs.read_text(f.path, 200_000)
        except OSError:
            continue
        keys, how = _keys(text, ext(f.path), name(f.path))
        documented.update(k.split(".")[-1].upper() for k in keys)
        e = _ev("config", f.path, None, None, f"{f.path} ({how}): {len(keys)} keys: {', '.join(keys[:25])}",
                "parsed", "verified", {**prov, "key": f.path})
        ev.append(e)
        lines.append(f"[{e.evidence_id}] {e.content[:300]}")
    reads: dict[str, list[str]] = {}
    lim = ["key names only; values are never read into results"]
    if s.search_available()[0]:
        res = s.retrieval.search(SearchRequest(_ENV_SEARCH, mode="regex", filters=flt, max_returned_matches=100),
                                 s.retrieval_budget())
        for m in res.matches:
            for var in ENV_READ.findall(m.preview):
                reads.setdefault(var, []).append(f"{m.path}:{m.line}")
        if res.status == "incomplete":
            lim.append("environment-variable search incomplete")
    else:
        lim.append("search unavailable: environment-variable reads not checked")
    undocumented = sorted(v for v in reads if v not in documented)
    if reads:
        ev.append(_ev("config", ".", None, None,
                      "environment variables read in code: " + "; ".join(f"{v} ({', '.join(w[:2])})" for v, w in sorted(reads.items())[:30])
                      + (f". Not found in any config/example file: {', '.join(undocumented[:20])}" if undocumented else ""),
                      "matched", "heuristic", {**prov, "key": "env_reads"}))
    return ToolOutcome("ok" if ev else "empty",
                       {"config_files": lines, "omitted_files": max(0, len(cfg) - a.limit),
                        "env_vars_read": {v: w[:3] for v, w in sorted(reads.items())[:30]},
                        "env_vars_undocumented": undocumented[:30],
                        **({"evidence_id": ev[-1].evidence_id} if reads else {})}, ev, limitations=lim)


# ====================== Day 8: architecture ======================
class ArchitectureArgs(_Args):
    depth: int = Field(default=2, ge=1, le=4, description="path segments that form a module (src/app = 2)")
    limit: int = Field(default=20, ge=1, le=50)


def _sccs(graph: dict[str, set[str]]) -> list[list[str]]:
    """Strongly connected components with more than one node (import cycles). Iterative Tarjan."""
    index, low, on, stack, out, counter = {}, {}, set(), [], [], [0]
    for root in sorted(graph):
        if root in index:
            continue
        work = [(root, iter(sorted(graph.get(root, ()))))]
        index[root] = low[root] = counter[0]; counter[0] += 1; stack.append(root); on.add(root)
        while work:
            v, it = work[-1]
            for w in it:
                if w not in index:
                    index[w] = low[w] = counter[0]; counter[0] += 1; stack.append(w); on.add(w)
                    work.append((w, iter(sorted(graph.get(w, ())))))
                    break
                if w in on:
                    low[v] = min(low[v], index[w])
            else:
                work.pop()
                if work:
                    low[work[-1][0]] = min(low[work[-1][0]], low[v])
                if low[v] == index[v]:
                    comp = []
                    while True:
                        w = stack.pop(); on.discard(w); comp.append(w)
                        if w == v:
                            break
                    if len(comp) > 1:
                        out.append(sorted(comp))
    return sorted(out, key=lambda c: (-len(c), c))


def _architecture_map(s: Session, a: ArchitectureArgs, prov) -> ToolOutcome:
    idx = s.index()
    mod = lambda p: "/".join(p.split("/")[:a.depth]) if p.count("/") >= a.depth else (p.rsplit("/", 1)[0] if "/" in p else ".")
    files = [p for p in idx.files if s.in_scope(p)]
    sizes = Counter(mod(p) for p in files)
    fgraph: dict[str, set[str]] = {}
    medges: Counter = Counter()
    ext: dict[str, Counter] = {}
    for e in idx.edges:
        if not s.in_scope(e.source):
            continue
        if e.kind == "internal" and e.target:
            targets = [e.target] if e.target in idx.files else [p for p in idx.files_in_dir.get(e.target, [])
                                                                 if idx._reaches(e, p)]
            for t in targets:
                if t != e.source and s.in_scope(t):
                    fgraph.setdefault(e.source, set()).add(t)
                    if mod(e.source) != mod(t):
                        medges[(mod(e.source), mod(t))] += 1
        elif e.kind == "external" and e.package:
            ext.setdefault(mod(e.source), Counter())[e.package] += 1
    mgraph: dict[str, set[str]] = {}
    for (x, y) in medges:
        mgraph.setdefault(x, set()).add(y)
    fan_in, fan_out = Counter(y for _, y in medges), Counter(x for x, _ in medges)
    mcycles, fcycles = _sccs(mgraph), _sccs(fgraph)
    hubs = Counter({p: 0 for p in files})
    for src, ts_ in fgraph.items():
        for t in ts_:
            hubs[t] += 1
    ev = [_ev("architecture", m, None, None,
              f"module {m}: {sizes[m]} files, depends on {sorted(mgraph.get(m, ()))[:8]}, used by {fan_in[m]} modules, "
              f"top external: {[p for p, _ in ext.get(m, Counter()).most_common(5)]}", "parsed", "syntactic",
              {**prov, "key": f"module:{m}:{a.depth}"}) for m, _ in sizes.most_common(a.limit)]
    if mcycles or fcycles:
        ev.append(_ev("architecture", fcycles[0][0] if fcycles else mcycles[0][0], None, None,
                      f"import cycles: modules {mcycles[:5]}; files {[c[:6] for c in fcycles[:5]]}", "parsed", "syntactic",
                      {**prov, "key": f"cycles:{a.depth}"}))
    top_hubs = [f"{p} (imported by {n} files)" for p, n in hubs.most_common(8) if n]
    return ToolOutcome("ok" if files else "empty",
                       {"modules": [f"[{e.evidence_id}] {e.content}" for e in ev if e.provenance["key"].startswith("module:")],
                        "module_edges": [f"{x} -> {y} ({n} imports)" for (x, y), n in medges.most_common(a.limit)],
                        "module_cycles": mcycles[:5], "file_cycles": [c[:8] for c in fcycles[:5]],
                        "most_depended_on_files": top_hubs,
                        "fan_out": [f"{m} -> {n} modules" for m, n in fan_out.most_common(5)]},
                       ev, limitations=["static import graph; dynamic imports and runtime wiring are not seen"]
                       + list(s.index_limitations))


def analysis_tools() -> list[Tool]:
    return [
        Tool("audit_dependencies", "Dependency audit from manifests and imports: lockfiles, unpinned/ranged versions, "
             "possibly unused and imported-but-undeclared packages (offline; no vulnerability database).",
             AuditArgs, _audit_dependencies),
        Tool("git_history", "Recent commits (hash, date, message, files) for a path or the scope, plus change churn.",
             GitHistoryArgs, _git_history, "git"),
        Tool("security_scan", "Pattern scan for hardcoded secrets, injection, unsafe deserialization, disabled TLS "
             "checks, weak crypto, XSS sinks and debug flags. Heuristic: confirm with read_excerpt.",
             SecurityArgs, _security_scan, "search"),
        Tool("performance_hotspots", "Functions with I/O-like calls inside loops, deep loop nesting, many branches "
             "or great length (static, Tree-sitter).", PerformanceArgs, _performance_hotspots, "structure"),
        Tool("analyze_config", "Configuration files with their key names (never values) and environment variables "
             "read in code, flagging ones no config/example file mentions.", ConfigArgs, _analyze_config),
        Tool("architecture_map", "Module-level import graph: modules, cross-module edges, import cycles, "
             "most depended-on files.", ArchitectureArgs, _architecture_map, "structure"),
    ]
