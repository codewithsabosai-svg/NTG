"""Node 4 - Structural Engine: definitions, imports, symbol references and call chains.

- code_parsing: definitions (classes, functions, methods, interfaces, types...) and imports of the relevant
  files; files that mention a target symbol are parsed too until its definition is found.
- symbol_intelligence: LSP references of each target definition (type-aware, cross-file).
- structural_search: syntax-aware call sites `name(...)` / `x.name(...)` in every language the target occurs
  in, including languages without a language server.
- graph_algorithms: each use is attributed to its enclosing definition, giving caller -> callee edges;
  chains are the paths in that graph that end at a target.
A revisit (Need for "structural") resolves only the requested targets and merges into the previous result.
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import graph_algorithms as ga
from code_parsing import detect_language, parse_file
from code_search import search as text_search
from nodes.common import NodeRun, enclosing, extract_structure, lsp_language, read_lines
from state import Relationship, ScoutState, StructuralResult, SymbolDef
from structural_search import search as ast_search
from symbol_intelligence import SERVERS, LspClient

MAX_REFS_PER_SYMBOL = 80
MAX_DEFS_PER_SYMBOL = 4


def _qual(d: SymbolDef) -> str:
    return f"{d.container}.{d.name}" if d.container else d.name


def _matches(d: SymbolDef, target: str) -> bool:
    if "." in target:
        container, _, name = target.rpartition(".")
        return d.name == name and (d.container or "").endswith(container.split(".")[-1])
    return d.name == target


class _Parser:
    """Parses files on demand (bounded), keeping definitions and imports."""

    def __init__(self, run: NodeRun, root: str, budget: int, result: StructuralResult):
        self.run, self.root, self.budget, self.r = run, root, budget, result
        self.done = set(result.files_parsed) | set(result.parse_failures)

    def parse(self, rel: str) -> bool:
        if rel in self.done:
            return rel in self.r.files_parsed
        if self.budget <= 0 or detect_language(rel) is None:
            return False
        self.done.add(rel)
        self.budget -= 1
        parsed = self.run.call("code_parsing", parse_file, Path(self.root) / rel)
        if parsed is None:
            self.r.parse_failures.append(rel)
            return False
        defs, imports = extract_structure(parsed, rel)
        self.r.definitions += defs
        self.r.imports += imports
        self.r.files_parsed.append(rel)
        return True


def _find_definitions(run, root, parser: _Parser, r: StructuralResult, targets) -> None:
    for t in targets:
        if any(_matches(d, t) for d in r.definitions):
            continue
        name = t.rpartition(".")[2]
        res = run.call("code_search", text_search, root, name, literal=True, word=True, case="sensitive",
                       max_results=300, max_per_file=3)
        # files where the name is followed by a definition-looking context first
        for path in dict.fromkeys(m.path for m in (res.matches if res else [])):
            if parser.parse(path) and any(_matches(d, t) for d in r.definitions):
                break


def _call_or_ref(root: str, path: str, line: int, name: str) -> str:
    text = read_lines(root, path)[line - 1] if 0 < line <= len(read_lines(root, path)) else ""
    i = text.find(name)
    rest = text[i + len(name):].lstrip() if i >= 0 else ""
    return "calls" if rest.startswith(("(", "<")) else "references"


def _add_use(r: StructuralResult, parser: _Parser, root, target: str, path: str, line: int, source: str,
             seen: set) -> None:
    if (path, line, target) in seen:
        return
    seen.add((path, line, target))
    parser.parse(path)
    enc = enclosing(r.definitions, path, line)
    if enc and _matches(enc, target) and enc.start_line == line:
        return  # the definition itself
    r.references.append(Relationship(src=_qual(enc) if enc else path, dst=target,
                                     kind=_call_or_ref(root, path, line, target.rpartition(".")[2]),
                                     path=path, line=line, source=source))


def structural_engine(state: ScoutState) -> dict:
    run = NodeRun("structural_engine")
    root, task, plan, cfg = state["root"], state["task"], state["plan"], state["config"]
    disc = state.get("discovery")
    revisit = bool(state.get("revisiting") and state.get("structural"))
    r = state["structural"] if revisit else StructuralResult()
    extra = [t for n in state.get("pending", []) if n.engine == "structural" for t in n.targets]
    targets = list(dict.fromkeys((extra if revisit else task.symbols[:cfg.max_target_symbols])))
    parser = _Parser(run, root, cfg.max_files_to_parse, r)

    if not revisit:
        for f in list(task.file_hints) + [f.path for f in (disc.relevant_files if disc else [])]:
            parser.parse(f)
    _find_definitions(run, root, parser, r, targets)
    for t in targets:
        r.resolved[t] = any(_matches(d, t) for d in r.definitions)

    seen = {(x.path, x.line, x.dst) for x in r.references}
    target_defs = {t: [d for d in r.definitions if _matches(d, t)][:MAX_DEFS_PER_SYMBOL] for t in targets}

    if plan.uses("structural", "symbol_intelligence"):
        by_lang: dict[str, list] = defaultdict(list)
        for t, defs in target_defs.items():
            for d in defs:
                lang = lsp_language(detect_language(d.path))
                if lang in SERVERS and lang in plan.profile.language_servers:
                    by_lang[lang].append((t, d))
        for lang, items in by_lang.items():
            client = run.call("symbol_intelligence", LspClient.for_language, lang, root, timeout=cfg.lsp_timeout)
            if client is None:
                continue
            try:
                for t, d in items:
                    lines = read_lines(root, d.path)
                    row = next((i for i in range(d.start_line, min(d.end_line, d.start_line + 5) + 1)
                                if d.name in lines[i - 1]), d.start_line)
                    col = lines[row - 1].find(d.name) + 1
                    refs = run.call("symbol_intelligence", client.references, d.path, row, col,
                                    include_declaration=False) or []
                    for loc in refs[:MAX_REFS_PER_SYMBOL]:
                        if not Path(loc.path).is_absolute():  # outside the repository (libraries)
                            _add_use(r, parser, root, t, loc.path, loc.line, "symbol_intelligence", seen)
            finally:
                client.close()

    if plan.uses("structural", "structural_search"):
        for t in targets:
            name = t.rpartition(".")[2]
            langs = {detect_language(x.path) for x in r.references if x.dst == t} | \
                    {detect_language(d.path) for d in target_defs.get(t, [])}
            if disc:  # languages of files that mention the name
                langs |= {detect_language(h.path) for h in disc.text_hits if h.term == name}
            for lang in sorted(l for l in langs if l):
                for pattern in (f"{name}($$$ARGS)", f"$OBJ.{name}($$$ARGS)"):
                    res = run.call("structural_search", ast_search, root, pattern, language=lang,
                                   max_results=MAX_REFS_PER_SYMBOL)
                    for m in (res.matches if res else []):
                        _add_use(r, parser, root, t, m.path, m.line, "structural_search", seen)

    if plan.uses("structural", "graph_algorithms") and r.references:
        g = ga.from_mapping({}, relation="calls")
        for ref in r.references:
            if ref.kind == "calls" and ref.src != ref.dst:
                g.add_edge(ref.src, ref.dst, relation="calls")
        chains = []
        for t in targets:
            if t not in g:
                continue
            callers = run.call("graph_algorithms", ga.dependents, g, t, depth=6) or {}
            tops = [c for c in callers if g.in_degree(c) == 0] or list(callers)
            for c in sorted(tops, key=lambda c: -callers[c])[:5]:
                path = ga.dependency_path(g, c, t)
                if len(path) > 1:
                    chains.append(path)
        r.call_chains = (r.call_chains + chains)[:20]

    note = (f"{len(r.files_parsed)} files parsed, {len(r.definitions)} definitions, {len(r.references)} uses; "
            f"resolved {sum(r.resolved.values())}/{len(r.resolved)} targets")
    return run.update(note, structural=r)
