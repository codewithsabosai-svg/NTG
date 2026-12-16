"""Symbol intelligence: resolve definitions, references and symbols with SCIP indexes or LSP servers.

Two backends, one query interface (definition, references, document_symbols, workspace_symbols):
  ScipIndex  reads a SCIP index (https://github.com/sourcegraph/scip), built by an indexer such as
             scip-typescript or scip-python. Precomputed and fast; reflects the code as of indexing.
  LspClient  talks JSON-RPC over stdio to any Language Server Protocol server (pyright, typescript-language-server,
             rust-analyzer, gopls). Live answers; slower to start.

Positions are 1-based lines and columns in and out. Columns are UTF-16 code units, the default of both LSP
and scip-typescript: identical to characters except for astral characters (emoji) earlier on the line.
Paths inside root are repo-relative and forward-slashed; definitions outside root (stdlib, node_modules)
keep their absolute path.
"""
from __future__ import annotations

import json
import os
import queue
import re
import shutil
import subprocess
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import unquote, urlparse
from urllib.request import url2pathname

_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


class SymbolError(RuntimeError):
    """Indexer or language server missing, failed or timed out."""


@dataclass(frozen=True, order=True)
class Location:
    path: str
    line: int
    column: int
    end_line: int
    end_column: int


@dataclass(frozen=True)
class Symbol:
    name: str
    kind: str
    location: Location | None
    symbol: str | None = None          # SCIP symbol id (globally unique); None from LSP
    container: str | None = None       # enclosing symbol's name, when the backend reports it
    documentation: str | None = None


def _rel(root: Path, path: str | Path) -> str:
    p = Path(path)
    p = p if p.is_absolute() else root / p
    try:
        return p.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return p.as_posix()


# =====================================================================================================
# SCIP
# =====================================================================================================
# Indexer commands; {out} is the index path. scip-typescript and scip-python are exercised on Windows.
INDEXERS = {
    "typescript": ["scip-typescript", "index", "--output", "{out}"],
    "javascript": ["scip-typescript", "index", "--infer-tsconfig", "--output", "{out}"],
    # --project-version always: scip-python reads it from the git HEAD otherwise, and with no commit it
    # crashes in makeModuleInit (undefined version) while still exiting 0.
    "python": ["scip-python", "index", "--project-name", "{name}", "--project-version", "0", "--output", "{out}", "."],
    "rust": ["rust-analyzer", "scip", ".", "--output", "{out}"],
    "go": ["scip-go", "--output", "{out}"],
}

# scip-python 0.6 on Windows runs `new RegExp(path.sep, "g")`: a lone backslash is an invalid pattern and
# crashes it at startup. Preloaded via NODE_OPTIONS, this escapes exactly that pattern. A pattern of a lone
# backslash is invalid on every platform, so no valid regex changes. Installed packages are not modified.
_REGEXP_SEP_SHIM = """const R = RegExp;
const fix = (p) => (p === "\\\\" ? "\\\\\\\\" : p);
globalThis.RegExp = new Proxy(R, {
  construct: (t, [p, f]) => new R(fix(p), f),
  apply: (t, self, [p, f]) => R(fix(p), f),
});
"""

# SymbolInformation.Kind values 0-82, copied from scip-typescript 0.5.2's generated scip.js (scip.proto).
# Values not listed come back as "Kind<n>".
_SCIP_KINDS = dict(enumerate(
    "Unspecified Array Assertion AssociatedType Attribute Axiom Boolean Class Constant Constructor DataFamily "
    "Enum EnumMember Event Fact Field File Function Getter Grammar Instance Interface Key Lang Lemma Macro "
    "Method MethodReceiver Message Module Namespace Null Number Object Operator Package PackageObject Parameter "
    "ParameterLabel Pattern Predicate Property Protocol Quasiquoter SelfParameter Setter Signature Subscript "
    "String Struct Tactic Theorem ThisParameter Trait Type TypeAlias TypeClass TypeFamily TypeParameter Union "
    "Value Variable Contract Error Library Modifier AbstractMethod MethodSpecification ProtocolMethod "
    "PureVirtualMethod TraitMethod TypeClassMethod Accessor Delegate MethodAlias SingletonClass SingletonMethod "
    "StaticDataMember StaticEvent StaticField StaticMethod StaticProperty StaticVariable".split()))
_DEFINITION = 1  # SymbolRole bit


def _varint(b: bytes, i: int) -> tuple[int, int]:
    r = s = 0
    while True:
        x = b[i]
        i += 1
        r |= (x & 0x7F) << s
        s += 7
        if x < 0x80:
            return r, i


def _fields(b: bytes):
    """Protobuf wire format: yields (field number, int | bytes). Enough for SCIP; no protobuf dependency."""
    i, n = 0, len(b)
    while i < n:
        key, i = _varint(b, i)
        wt = key & 7
        if wt == 0:
            v, i = _varint(b, i)
        elif wt == 2:
            size, i = _varint(b, i)
            v, i = b[i:i + size], i + size
        elif wt == 1:
            v, i = b[i:i + 8], i + 8
        elif wt == 5:
            v, i = b[i:i + 4], i + 4
        else:
            raise SymbolError(f"corrupt SCIP index: wire type {wt}")
        yield key >> 3, v


def _packed(b: bytes) -> list[int]:
    out, i = [], 0
    while i < len(b):
        v, i = _varint(b, i)
        out.append(v)
    return out


def _short_name(symbol: str) -> str:
    """Last descriptor of a SCIP symbol: '... src/`app.ts`/Greeter#greet().' -> 'greet'."""
    names = re.findall(r"`([^`]+)`|([\w$]+)", symbol.rsplit(" ", 1)[-1])
    return next((a or b for a, b in reversed(names)), symbol)


@dataclass(frozen=True)
class _Occ:
    path: str
    range: tuple[int, int, int, int]   # 0-based sl, sc, el, ec
    symbol: str
    roles: int

    def location(self) -> Location:
        sl, sc, el, ec = self.range
        return Location(self.path, sl + 1, sc + 1, el + 1, ec + 1)

    def contains(self, line0: int, col0: int) -> bool:
        sl, sc, el, ec = self.range
        return (sl, sc) <= (line0, col0) and (line0, col0) < (el, ec) or (sl, sc) == (line0, col0)


class ScipIndex:
    def __init__(self, occurrences: list[_Occ], info: dict[str, dict]):
        self._by_path: dict[str, list[_Occ]] = {}
        self._by_symbol: dict[str, list[_Occ]] = {}
        for o in occurrences:
            self._by_path.setdefault(o.path, []).append(o)
            self._by_symbol.setdefault(o.symbol, []).append(o)
        self._info = info

    @classmethod
    def load(cls, path: str | os.PathLike) -> "ScipIndex":
        occurrences, info = [], {}
        for f, v in _fields(Path(path).read_bytes()):
            if f == 2:  # Document
                doc = list(_fields(v))
                rel = next((bytes(x).decode().replace("\\", "/") for k, x in doc if k == 1), "")
                for k, x in doc:
                    if k == 2:  # Occurrence
                        o = dict(_fields(x))
                        r = _packed(o.get(1, b""))
                        if len(r) == 3:
                            r = [r[0], r[1], r[0], r[2]]
                        if len(r) == 4 and o.get(2):
                            occurrences.append(_Occ(rel, tuple(r), bytes(o[2]).decode(), o.get(3, 0)))
                    elif k == 3:  # SymbolInformation
                        _add_info(info, x)
            elif f == 3:  # external SymbolInformation
                _add_info(info, v)
        return cls(occurrences, info)

    @classmethod
    def build(cls, root: str | os.PathLike, language: str, *, output: str | os.PathLike | None = None,
              timeout: float = 1800.0) -> "ScipIndex":
        """Run the language's SCIP indexer on root and load the result. Writes to a temp file unless output given."""
        root = Path(root)
        if language not in INDEXERS:
            raise SymbolError(f"no SCIP indexer configured for {language!r}; known: {sorted(INDEXERS)}")
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(output) if output else Path(tmp) / "index.scip"
            cmd = [a.format(out=out, name=root.resolve().name) for a in INDEXERS[language]]
            exe = shutil.which(cmd[0])
            if not exe:
                raise SymbolError(f"{cmd[0]} not found: install the SCIP indexer for {language}")
            env = dict(os.environ)
            if language == "python" and os.name == "nt":
                shim = Path(tmp) / "regexp_sep_shim.js"
                shim.write_text(_REGEXP_SEP_SHIM, encoding="utf-8")
                # as_posix: NODE_OPTIONS treats backslashes inside quotes as escapes
                env["NODE_OPTIONS"] = f'{env.get("NODE_OPTIONS", "")} --require "{shim.as_posix()}"'.strip()
            try:
                proc = subprocess.run([exe, *cmd[1:]], cwd=root, capture_output=True, timeout=timeout, env=env,
                                      stdin=subprocess.DEVNULL, creationflags=_NO_WINDOW)
            except subprocess.TimeoutExpired as e:
                raise SymbolError(f"{cmd[0]} timed out after {timeout}s") from e
            output_text = (proc.stderr + proc.stdout).decode("utf-8", "replace")
            # scip-python reports fatal errors yet exits 0, leaving a partial index behind.
            if proc.returncode != 0 or not out.is_file() or "Fatal Error" in output_text:
                raise SymbolError(f"{cmd[0]} failed (exit {proc.returncode}): {output_text.strip()[-2000:]}")
            return cls.load(out)

    # ---------- queries ----------
    def symbol_at(self, path: str, line: int, column: int) -> str | None:
        """SCIP symbol id of the occurrence covering (line, column), innermost first."""
        hits = [o for o in self._by_path.get(path, []) if o.contains(line - 1, column - 1)]
        hits.sort(key=lambda o: (o.range[2] - o.range[0], o.range[3] - o.range[1]))
        return hits[0].symbol if hits else None

    def definition(self, path: str, line: int, column: int) -> list[Location]:
        sym = self.symbol_at(path, line, column)
        return self.definitions_of(sym) if sym else []

    def definitions_of(self, symbol: str) -> list[Location]:
        return sorted(o.location() for o in self._by_symbol.get(symbol, []) if o.roles & _DEFINITION)

    def references(self, path: str, line: int, column: int, *, include_declaration: bool = True) -> list[Location]:
        sym = self.symbol_at(path, line, column)
        return self.references_of(sym, include_declaration=include_declaration) if sym else []

    def references_of(self, symbol: str, *, include_declaration: bool = True) -> list[Location]:
        return sorted(o.location() for o in self._by_symbol.get(symbol, [])
                      if include_declaration or not o.roles & _DEFINITION)

    def document_symbols(self, path: str) -> list[Symbol]:
        """Symbols defined in a file (locals and the file's own module symbol excluded)."""
        out = [self._symbol(o) for o in self._by_path.get(path, [])
               if o.roles & _DEFINITION and not o.symbol.startswith("local ") and not o.symbol.endswith("/")]
        return sorted(out, key=lambda s: (s.location.line, s.location.column))

    def workspace_symbols(self, query: str = "", *, limit: int = 200) -> list[Symbol]:
        """Defined symbols whose name contains query (case-insensitive)."""
        q = query.lower()
        out = []
        for sym, occs in self._by_symbol.items():
            if sym.startswith("local ") or sym.endswith("/") or q not in _short_name(sym).lower():
                continue
            out += [self._symbol(o) for o in occs if o.roles & _DEFINITION]
        out.sort(key=lambda s: (s.name.lower(), s.location.path, s.location.line))
        return out[:limit]

    def _symbol(self, o: _Occ) -> Symbol:
        i = self._info.get(o.symbol, {})
        enclosing = i.get("enclosing") or _enclosing(o.symbol)
        kind = i.get("kind", "Unspecified")
        if kind == "Unspecified":
            kind = _kind_from_descriptor(o.symbol)
        return Symbol(i.get("name") or _short_name(o.symbol), kind, o.location(), o.symbol,
                      _short_name(enclosing) if enclosing else None, i.get("doc"))


def _enclosing(symbol: str) -> str | None:
    """Parent symbol by trimming the last descriptor: 'x/Greeter#greet().' -> 'x/Greeter#'."""
    name = r"(?:`[^`]+`|[\w$]+)"
    m = re.match(rf"(.*?)(?:{name}(?:\([^)]*\)\.|[#./:!])|\({name}\)|\[{name}\])$", symbol)
    parent = m.group(1) if m else None
    return parent if parent and not parent.endswith("/") else None


def _kind_from_descriptor(symbol: str) -> str:
    """Kind from SCIP descriptor syntax, for indexers that leave Kind unset (scip-python)."""
    if symbol.endswith(")") and not symbol.endswith(")."):
        return "Parameter"                                  # name().(param)
    if symbol.endswith("]"):
        return "TypeParameter"
    if symbol.endswith("#"):
        return "Type"                                       # class/interface/struct
    if symbol.endswith(")."):
        return "Method" if "#" in symbol.rsplit("/", 1)[-1] else "Function"
    if symbol.endswith(":"):
        return "Meta"                                       # e.g. a package's __init__:
    if symbol.endswith("."):
        return "Term"                                       # variable, constant or attribute
    return "Unspecified"


def _add_info(info: dict, raw: bytes) -> None:
    d: dict[int, list] = {}
    for k, v in _fields(raw):
        d.setdefault(k, []).append(v)
    if 1 not in d:
        return
    docs = [bytes(x).decode("utf-8", "replace") for x in d.get(3, [])]
    info[bytes(d[1][0]).decode()] = {
        "kind": _SCIP_KINDS.get(d[5][0], f"Kind{d[5][0]}") if 5 in d else "Unspecified",
        "name": bytes(d[6][0]).decode() if 6 in d else None,
        "enclosing": bytes(d[8][0]).decode() if 8 in d else None,
        "doc": "\n\n".join(docs) or None,
    }


# =====================================================================================================
# LSP
# =====================================================================================================
SERVERS = {
    "python": ["pyright-langserver", "--stdio"],
    "typescript": ["typescript-language-server", "--stdio"],
    "javascript": ["typescript-language-server", "--stdio"],
    "rust": ["rust-analyzer"],
    "go": ["gopls"],
}
_LANGUAGE_IDS = {".py": "python", ".pyi": "python", ".ts": "typescript", ".mts": "typescript", ".cts": "typescript",
                 ".tsx": "typescriptreact", ".js": "javascript", ".mjs": "javascript", ".cjs": "javascript",
                 ".jsx": "javascriptreact", ".rs": "rust", ".go": "go"}
_LSP_KINDS = dict(enumerate(
    "Unspecified File Module Namespace Package Class Method Property Field Constructor Enum Interface Function "
    "Variable Constant String Number Boolean Array Object Key Null EnumMember Struct Event Operator "
    "TypeParameter".split()))


class LspClient:
    """Minimal LSP client. Use as a context manager: `with LspClient.for_language("python", root) as lsp: ...`."""

    def __init__(self, command: list[str], root: str | os.PathLike, *, timeout: float = 60.0):
        self.root = Path(root).resolve()
        self.timeout = timeout
        exe = shutil.which(command[0])
        if not exe:
            raise SymbolError(f"{command[0]} not found: install the language server")
        self._proc = subprocess.Popen([exe, *command[1:]], cwd=self.root, stdin=subprocess.PIPE,
                                      stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, creationflags=_NO_WINDOW)
        self._lock = threading.Lock()   # guards _next_id/_pending
        self._outbox: queue.Queue = queue.Queue()
        self._next_id = 0
        self._pending: dict[int, list] = {}  # id -> [Event, response]
        self._opened: set[str] = set()
        self._activity = threading.Condition()  # progress/diagnostics state, for _wait_ready
        self._active_progress: set = set()
        self._progress_began = self._diagnostics_seen = False
        # Separate writer thread: the reader must never block on a write, or a server that is itself
        # blocked writing to us (while we send a large file) would deadlock both sides.
        threading.Thread(target=self._read_loop, daemon=True).start()
        threading.Thread(target=self._write_loop, daemon=True).start()
        root_uri = self.root.as_uri()
        self.capabilities = self._request("initialize", {
            "processId": os.getpid(), "rootUri": root_uri,
            "workspaceFolders": [{"uri": root_uri, "name": self.root.name}],
            "capabilities": {"textDocument": {
                "definition": {"linkSupport": True}, "references": {},
                "documentSymbol": {"hierarchicalDocumentSymbolSupport": True}},
                "workspace": {"symbol": {}, "configuration": True, "workspaceFolders": True},
                "window": {"workDoneProgress": True}},
        }).get("capabilities", {})
        self._notify("initialized", {})

    @classmethod
    def for_language(cls, language: str, root: str | os.PathLike, **kw) -> "LspClient":
        if language not in SERVERS:
            raise SymbolError(f"no language server configured for {language!r}; known: {sorted(SERVERS)}")
        return cls(SERVERS[language], root, **kw)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self) -> None:
        if self._proc.poll() is None:
            try:
                self._request("shutdown", None, timeout=5)
                self._notify("exit", None)
                self._proc.wait(timeout=5)
            except (SymbolError, OSError, subprocess.TimeoutExpired):
                pass
            if self._proc.poll() is None:
                self._proc.kill()

    # ---------- queries ----------
    def definition(self, path: str, line: int, column: int) -> list[Location]:
        return self._locations(self._request("textDocument/definition", self._position(path, line, column)))

    def references(self, path: str, line: int, column: int, *, include_declaration: bool = True) -> list[Location]:
        params = self._position(path, line, column) | {"context": {"includeDeclaration": include_declaration}}
        return self._locations(self._request("textDocument/references", params))

    def document_symbols(self, path: str) -> list[Symbol]:
        self._open(path)
        res = self._request("textDocument/documentSymbol", {"textDocument": {"uri": self._uri(path)}}) or []
        out: list[Symbol] = []
        stack = [(s, None) for s in reversed(res)]
        while stack:
            s, container = stack.pop()
            if "location" in s:  # SymbolInformation (flat)
                out.append(Symbol(s["name"], _LSP_KINDS.get(s["kind"], str(s["kind"])), self._location(s["location"]),
                                  container=s.get("containerName")))
                continue
            sel = s.get("selectionRange") or s["range"]  # DocumentSymbol (tree)
            out.append(Symbol(s["name"], _LSP_KINDS.get(s["kind"], str(s["kind"])),
                              self._location({"uri": self._uri(path), "range": sel}), container=container))
            stack += [(c, s["name"]) for c in reversed(s.get("children") or [])]
        return out

    def workspace_symbols(self, query: str = "", *, limit: int = 200) -> list[Symbol]:
        res = self._request("workspace/symbol", {"query": query}) or []
        out = [Symbol(s["name"], _LSP_KINDS.get(s["kind"], str(s["kind"])),
                      self._location(s["location"]) if "range" in s.get("location", {}) else None,
                      container=s.get("containerName")) for s in res]
        return out[:limit]

    def hover(self, path: str, line: int, column: int) -> str | None:
        res = self._request("textDocument/hover", self._position(path, line, column))
        if not res:
            return None
        c = res.get("contents")
        items = c if isinstance(c, list) else [c]
        return "\n\n".join(x if isinstance(x, str) else x.get("value", "") for x in items).strip() or None

    # ---------- helpers ----------
    def _uri(self, path: str) -> str:
        return (self.root / path).resolve().as_uri()

    def _open(self, path: str) -> None:
        if path in self._opened:
            return
        p = self.root / path
        try:
            text = p.read_text(encoding="utf-8", errors="replace")
        except OSError as e:
            raise SymbolError(f"cannot read {p}: {e}") from e
        self._notify("textDocument/didOpen", {"textDocument": {
            "uri": self._uri(path), "languageId": _LANGUAGE_IDS.get(p.suffix, "plaintext"), "version": 1, "text": text}})
        first = not self._opened
        self._opened.add(path)
        if first:
            self._wait_ready()

    def _wait_ready(self) -> None:
        """Servers load projects in the background and answer early requests from a partial program
        (typescript-language-server returned an import alias instead of the definition). Wait until the
        server reports progress finished, or has published diagnostics with no work in progress; a server
        that does neither gets a short grace period."""
        with self._activity:
            self._activity.wait_for(lambda: self._progress_began or self._diagnostics_seen, timeout=3.0)
            if not self._activity.wait_for(lambda: not self._active_progress, timeout=self.timeout):
                raise SymbolError(f"language server still busy after {self.timeout}s")

    def _position(self, path: str, line: int, column: int) -> dict:
        self._open(path)
        return {"textDocument": {"uri": self._uri(path)}, "position": {"line": line - 1, "character": column - 1}}

    def _location(self, loc: dict) -> Location:
        uri = loc.get("targetUri") or loc["uri"]
        r = loc.get("targetSelectionRange") or loc.get("targetRange") or loc["range"]
        path = url2pathname(unquote(urlparse(uri).path)) if uri.startswith("file:") else uri
        return Location(_rel(self.root, path), r["start"]["line"] + 1, r["start"]["character"] + 1,
                        r["end"]["line"] + 1, r["end"]["character"] + 1)

    def _locations(self, res) -> list[Location]:
        if not res:
            return []
        return sorted({self._location(x) for x in (res if isinstance(res, list) else [res])},
                      key=lambda l: (l.path, l.line, l.column))

    # ---------- JSON-RPC ----------
    def _send(self, msg: dict) -> None:
        if self._proc.poll() is not None:
            raise SymbolError(f"language server exited (code {self._proc.returncode})")
        body = json.dumps(msg).encode("utf-8")
        self._outbox.put(b"Content-Length: %d\r\n\r\n" % len(body) + body)

    def _write_loop(self) -> None:
        while True:
            data = self._outbox.get()
            try:
                self._proc.stdin.write(data)
                self._proc.stdin.flush()
            except OSError:
                return  # server gone: the reader sees EOF and wakes all waiters

    def _notify(self, method: str, params) -> None:
        self._send({"jsonrpc": "2.0", "method": method, "params": params})

    def _request(self, method: str, params, timeout: float | None = None):
        with self._lock:
            self._next_id += 1
            rid = self._next_id
            slot = self._pending[rid] = [threading.Event(), None]
        self._send({"jsonrpc": "2.0", "id": rid, "method": method, "params": params})
        if not slot[0].wait(timeout or self.timeout):
            self._pending.pop(rid, None)
            raise SymbolError(f"{method} timed out after {timeout or self.timeout}s")
        resp = slot[1]
        if resp is None:
            raise SymbolError(f"language server exited during {method}")
        if "error" in resp:
            raise SymbolError(f"{method}: {resp['error'].get('message')}")
        return resp.get("result")

    def _read_loop(self) -> None:
        f = self._proc.stdout
        try:
            while True:
                length = None
                while True:
                    line = f.readline()
                    if not line:
                        return
                    if not line.strip():
                        break
                    k, _, v = line.decode("ascii", "replace").partition(":")
                    if k.strip().lower() == "content-length":
                        length = int(v)
                if length is None:
                    continue
                msg = json.loads(f.read(length))
                if "method" in msg and "id" in msg:  # server -> client request: answer so the server never stalls
                    result = [None] * len(msg["params"]["items"]) if msg["method"] == "workspace/configuration" else None
                    self._send({"jsonrpc": "2.0", "id": msg["id"], "result": result})
                elif msg.get("method") in ("$/progress", "textDocument/publishDiagnostics"):
                    with self._activity:
                        if msg["method"] == "textDocument/publishDiagnostics":
                            self._diagnostics_seen = True
                        elif (kind := (msg["params"].get("value") or {}).get("kind")) == "begin":
                            self._progress_began = True
                            self._active_progress.add(msg["params"]["token"])
                        elif kind == "end":
                            self._active_progress.discard(msg["params"]["token"])
                        self._activity.notify_all()
                elif "id" in msg and (slot := self._pending.pop(msg["id"], None)):
                    slot[1] = msg
                    slot[0].set()
        except (OSError, ValueError, SymbolError):
            pass  # malformed stream or exited server: treated like EOF
        finally:  # wake every waiter: their response is never coming
            for slot in list(self._pending.values()):
                slot[0].set()
