"""ripgrep adapter: the only subprocess in Scout. Argument arrays only, explicit file lists, bounded I/O."""
from __future__ import annotations

import base64
import json
import os
import re
import shutil
import subprocess
import tempfile
import threading
from pathlib import Path
from typing import Any, Callable

from .schemas import (BatchReport, Budget, EligibleFile, EngineOutcome, RawMatch, RetrievalLimits,
                      SearchRequest)

INVALID_PATTERN = re.compile(r"regex parse error|error parsing|unclosed|unrecognized escape|PCRE2: error", re.I)
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def _text(obj: dict | None) -> bytes:
    """rg JSON encodes data as {"text": utf8} or {"bytes": base64} (non-UTF-8 content)."""
    if not obj:
        return b""
    if "text" in obj:
        return obj["text"].encode("utf-8", errors="surrogateescape")
    return base64.b64decode(obj.get("bytes", ""))


def _norm_path(obj: dict | None) -> str:
    raw = _text(obj)
    p = os.fsdecode(raw).replace("\\", "/")
    while p.startswith("./"):
        p = p[2:]
    return p


class RipgrepEngine:
    name = "ripgrep"

    def __init__(self, root: str | os.PathLike, limits: RetrievalLimits, executable: str | None = None):
        self.root = Path(root)
        self.limits = limits
        self._requested = executable
        self._caps: dict[str, Any] | None = None

    # ---------- capability detection ----------
    def capabilities(self) -> dict[str, Any]:
        if self._caps is not None:
            return self._caps
        exe = self._requested or shutil.which("rg")
        if not exe or not Path(exe).is_file():
            self._caps = {"available": False, "reason": "rg_unavailable", "executable": exe}
            return self._caps
        try:
            out = subprocess.run([exe, "--version"], capture_output=True, timeout=10, stdin=subprocess.DEVNULL,
                                 env=self._env(), creationflags=_NO_WINDOW).stdout[:4096].decode("utf-8", "replace")
        except (OSError, subprocess.SubprocessError) as e:
            self._caps = {"available": False, "reason": "rg_not_executable", "executable": exe, "detail": str(e)}
            return self._caps
        m = re.match(r"ripgrep (\d+)\.(\d+)\.(\d+)", out)
        if not m:
            self._caps = {"available": False, "reason": "rg_unrecognized", "executable": exe}
            return self._caps
        version = tuple(int(x) for x in m.groups())
        self._caps = {"available": True, "executable": exe, "version": ".".join(map(str, version)),
                      "json": version >= (0, 10, 0), "pcre2": "+pcre2" in out}
        if not self._caps["json"]:
            self._caps.update(available=False, reason="rg_too_old")
        return self._caps

    @staticmethod
    def _env() -> dict[str, str]:
        env = dict(os.environ)
        env.pop("RIPGREP_CONFIG_PATH", None)
        return env

    # ---------- argument construction ----------
    def base_args(self, req: SearchRequest, pattern: str) -> list[str]:
        caps = self.capabilities()
        args = [caps["executable"], "--json", "--no-config", "--no-ignore", "--no-follow",
                "--max-count", str(self.limits.max_matches_per_file),
                "--max-filesize", str(self.limits.max_search_file_bytes)]
        if req.mode == "literal":
            args.append("--fixed-strings")
        args.append({"sensitive": "--case-sensitive", "insensitive": "--ignore-case",
                     "smart": "--smart-case"}[req.case])
        if req.engine_options.get("pcre2"):
            args.append("--pcre2")
        # Pattern as the value of --regexp: a pattern like "--pre=x" can never become a flag.
        args += ["--regexp", pattern, "--"]
        return args

    def plan_batches(self, base: list[str], files: list[str]) -> list[list[str]]:
        """Split paths so each command line stays under max_cmdline_chars (Windows: 32,767)."""
        budget = self.limits.max_cmdline_chars - len(subprocess.list2cmdline(base))
        batches, cur, used = [], [], 0
        for p in files:
            cost = len(subprocess.list2cmdline([p])) + 1
            if cur and used + cost > budget:
                batches.append(cur)
                cur, used = [], 0
            cur.append(p)
            used += cost
        if cur:
            batches.append(cur)
        return batches

    # ---------- process execution ----------
    def _spawn(self, args: list[str], stderr_file) -> subprocess.Popen:
        return subprocess.Popen(args, cwd=self.root, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                stderr=stderr_file, env=self._env(), shell=False, creationflags=_NO_WINDOW)

    def _execute(self, args: list[str], budget: Budget, on_event: Callable[[dict], str | None]) -> dict:
        """Stream JSON events under per-event and cumulative byte caps. Always reaps the process."""
        lim = self.limits
        stop: str | None = None
        oversized = malformed = 0
        timed_out = threading.Event()
        with tempfile.TemporaryFile() as errf:  # stderr spooled to disk: no pipe deadlock, bounded read
            proc = self._spawn(args, errf)

            def kill():
                timed_out.set()
                _kill(proc)

            timer = threading.Timer(max(budget.remaining_seconds(), 0.0), kill)
            timer.daemon = True
            timer.start()
            try:
                while True:
                    line = proc.stdout.readline(lim.max_event_bytes + 1)
                    if not line:
                        break
                    budget.output_bytes += len(line)
                    if len(line) > lim.max_event_bytes and not line.endswith(b"\n"):
                        oversized += 1
                        while budget.output_bytes < lim.max_output_bytes:  # drain this one event
                            chunk = proc.stdout.readline(65_536)
                            budget.output_bytes += len(chunk)
                            if not chunk or chunk.endswith(b"\n"):
                                break
                    if budget.output_bytes >= lim.max_output_bytes:
                        stop = "max_output_bytes"
                        break
                    if len(line) > lim.max_event_bytes:
                        continue
                    try:
                        obj = json.loads(line)
                    except ValueError:
                        malformed += 1
                        continue
                    stop = on_event(obj)
                    if stop:
                        break
            finally:
                timer.cancel()
                if proc.poll() is None:
                    _kill(proc)
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    pass
                proc.stdout.close()
                errf.seek(0)
                stderr = errf.read(lim.max_stderr_bytes).decode("utf-8", "replace")
        if timed_out.is_set() and not stop:
            stop = "timeout"
        return {"returncode": proc.returncode, "stop": stop, "stderr": stderr,
                "oversized_events": oversized, "malformed_events": malformed}

    # ---------- engine entry point ----------
    def run(self, req: SearchRequest, files: list[EligibleFile], budget: Budget, revalidate,
            returned_cap: int | None = None) -> EngineOutcome:
        out = EngineOutcome([], [], {}, {}, {}, set(), set(), [], [])
        caps = self.capabilities()
        if not caps["available"]:
            out.errors.append({"code": caps["reason"], "message": f"ripgrep unavailable: {caps}"})
            return out
        if req.engine_options.get("pcre2") and not caps["pcre2"]:
            out.errors.append({"code": "unsupported_option", "message": "this ripgrep build lacks PCRE2"})
            return out
        unknown = set(req.engine_options) - {"pcre2"}
        if unknown:
            out.errors.append({"code": "unsupported_option", "message": f"unknown engine options: {sorted(unknown)}"})
            return out

        lim = self.limits
        by_path = {f.path: f for f in files}
        seen: set[tuple[str, int]] = set()     # unique (path, line) across patterns: what the budget counts
        per_file: dict[str, int] = {}
        cap = lim.max_returned_matches if returned_cap is None else min(returned_cap, lim.max_returned_matches)
        local_returned = 0
        halted: str | None = None

        for pattern in req.patterns:
            searched = out.searched.setdefault(pattern, set())
            base = self.base_args(req, pattern)
            batches = self.plan_batches(base, [f.path for f in files])
            invalid = False
            for i, batch in enumerate(batches):
                if halted or invalid:
                    out.batches.append(BatchReport(pattern, i, len(batch), "not_run", halted or "invalid_pattern"))
                    continue
                reason = budget.stop_reason() or (None if local_returned < cap else "max_returned_matches")
                if reason:
                    halted = reason
                    budget.note(reason)
                    out.batches.append(BatchReport(pattern, i, len(batch), "not_run", reason))
                    continue

                valid = []
                for p in batch:  # revalidated immediately before this invocation, never cached
                    rv = revalidate(p, by_path[p].version)
                    if not rv.ok:
                        out.skipped[p] = rv.reason
                        continue
                    out.versions[p] = rv.version
                    if rv.changed:
                        out.changed.add(p)
                    valid.append(p)
                if not valid:
                    out.batches.append(BatchReport(pattern, i, 0, "completed", "no_valid_files"))
                    continue

                batch_set = set(valid)
                pending: dict[str, list[RawMatch]] = {}
                done: dict[str, list[RawMatch]] = {}   # files whose "end" event arrived (binary status known)

                def on_event(ev: dict) -> str | None:
                    t, d = ev.get("type"), ev.get("data", {})
                    if t == "begin":
                        pending[_norm_path(d.get("path"))] = []
                    elif t == "match":
                        budget.processed_matches += 1   # counted before dedup: dedup cannot bypass the cap
                        p = _norm_path(d.get("path"))
                        if p not in batch_set:
                            out.warnings.append(f"ripgrep reported a path outside the batch: {p!r}")
                            return None
                        spans = [(s["start"], s["end"]) for s in d.get("submatches", [])]
                        pending.setdefault(p, []).append(RawMatch(p, d.get("line_number") or 0,
                                                                  d.get("absolute_offset") or 0,
                                                                  _text(d.get("lines")), spans, pattern))
                        if budget.processed_matches >= lim.max_processed_matches:
                            return "max_processed_matches"
                    elif t == "end":
                        p = _norm_path(d.get("path"))
                        buf = pending.pop(p, [])
                        if d.get("binary_offset") is not None:
                            out.binary_files.add(p)  # file turned out binary: drop its matches
                        else:
                            done[p] = buf
                    stop = budget.stop_reason()
                    return stop if stop != "max_returned_matches" else None

                try:
                    res = self._execute(self.base_args(req, pattern) + valid, budget, on_event)
                except OSError as e:
                    out.batches.append(BatchReport(pattern, i, len(valid), "failed", "spawn_error", str(e)))
                    out.errors.append({"code": "spawn_error", "message": str(e)})
                    continue

                # rg runs multi-threaded (unsorted, ~4x faster than --sort path); determinism comes from
                # committing completed files in path order, so the returned-match cap is deterministic.
                cut = None
                for p in sorted(done):
                    for m in sorted(done[p], key=lambda m: m.line):
                        key = (m.path, m.line)
                        if key not in seen:
                            if per_file.get(m.path, 0) >= lim.max_matches_per_file:
                                continue
                            if local_returned >= cap or budget.returned_matches >= lim.max_returned_matches:
                                cut = "max_returned_matches"
                                break
                            seen.add(key)
                            per_file[m.path] = per_file.get(m.path, 0) + 1
                            local_returned += 1
                            budget.returned_matches += 1
                        out.matches.append(m)  # repeats kept so the service can merge pattern provenance
                    if cut:
                        break
                if cut:
                    halted = cut
                    budget.note(cut)
                if res["oversized_events"]:
                    out.warnings.append(f"{res['oversized_events']} match events over max_event_bytes dropped "
                                        f"(very long lines) for pattern {pattern!r}")
                if res["stop"]:
                    halted = res["stop"]
                    budget.note(halted)
                    out.batches.append(BatchReport(pattern, i, len(valid), "killed", halted, res["stderr"]))
                    continue  # files in a killed batch are not counted as searched
                if res["returncode"] in (0, 1):
                    searched.update(batch_set)
                    out.batches.append(BatchReport(pattern, i, len(valid), "completed", None, res["stderr"]))
                elif INVALID_PATTERN.search(res["stderr"]):
                    invalid = True
                    out.batches.append(BatchReport(pattern, i, len(valid), "failed", "invalid_pattern", res["stderr"]))
                    out.errors.append({"code": "invalid_pattern", "message": f"{pattern!r}: {res['stderr'].strip()[:500]}"})
                else:
                    failed = {p for p in batch_set if f"{p}:" in res["stderr"].replace("\\", "/")}
                    searched.update(batch_set - failed)
                    for p in failed:
                        out.skipped.setdefault(p, "search_error")
                    out.batches.append(BatchReport(pattern, i, len(valid), "partial_error",
                                                   f"exit {res['returncode']}", res["stderr"]))
        return out


def _kill(proc: subprocess.Popen) -> None:
    try:
        proc.kill()
    except OSError:
        pass
