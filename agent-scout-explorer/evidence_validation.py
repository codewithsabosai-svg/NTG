"""Evidence validation: check that cited snippets and source locations are real before trusting a claim.

An agent cites evidence as a path, a line range and usually a snippet. validate() checks, in order:
the path is a file inside the repository, the lines exist, and the snippet is at those lines. Snippets are
matched the way models quote code: indentation, blank lines and runs of spaces are ignored, "..." lines
elide code in between, and a line ending in "..." matches by its beginning. A snippet found elsewhere is
reported with its real location; one that is only similar gets its similarity and best location.

    v = EvidenceValidator("path/to/repo")
    v.validate({"path": "src/auth.py", "start_line": 40, "end_line": 52, "snippet": "def login(...", "symbol": "login"})
    v.validate_text(answer_markdown)    # every `path:12-20` citation in an answer, with the code block after it

Statuses, best first: verified (snippet at the cited lines), relocated (identical snippet, other lines),
approximate (similar code, similarity >= threshold), not_found, bad_range, missing_file, invalid.
`confidence` summarizes how far the evidence can be trusted (1.0 verified ... 0.0); the agent decides.

Usage: python evidence_validation.py ROOT evidence.json      (a list of evidence objects)
       python evidence_validation.py ROOT --text answer.md
"""
from __future__ import annotations

import argparse
import difflib
import json
import re
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path, PurePosixPath

MAX_FILE_BYTES = 5_000_000
ELLIPSIS = re.compile(r"^\s*(?:(?:#|//|/\*|<!--|--)\s*)?(?:\.\.\.|…)(?:.*\b(?:code|omitted|unchanged|rest|more)\b.*)?\s*(?:\*/|-->)?\s*$", re.I)
LINE_NUMBER = re.compile(r"^\s*(\d+)(?:[:|\t]| {2,})")  # "12: code", "12\tcode" (cat -n), "12 | code"


@dataclass
class Verdict:
    status: str
    confidence: float
    path: str
    cited: tuple[int, int] | None          # (start, end) as cited
    actual: tuple[int, int] | None = None  # where the snippet really is
    similarity: float | None = None        # 0..1 for approximate / not_found
    symbol_found: bool | None = None       # when a symbol was given
    reason: str = ""
    suggestions: list[str] = field(default_factory=list)  # candidate paths for a missing file
    excerpt: str | None = None             # the file's text at `actual` (or the cited lines), for comparison

    def to_dict(self) -> dict:
        return asdict(self)


_CONFIDENCE = {"verified": 1.0, "relocated": 0.85, "bad_range": 0.0, "missing_file": 0.0, "invalid": 0.0}


class EvidenceValidator:
    def __init__(self, root: str | Path, *, threshold: float = 0.8, line_slack: int = 0, rev: str | None = None):
        """threshold: similarity needed for "approximate". line_slack: a snippet within this many lines of the
        cited range still counts as verified. rev: validate against that git revision instead of the files on
        disk (each evidence may also carry its own "rev")."""
        self.root = Path(root).resolve()
        if not self.root.is_dir():
            raise ValueError(f"not a directory: {self.root}")
        self.threshold, self.line_slack, self.rev = threshold, line_slack, rev
        self._files: dict[tuple[str, str | None], list[str] | None] = {}
        self._listing: list[str] | None = None

    # ---------- public ----------
    def validate(self, evidence: dict) -> Verdict:
        """evidence: {"path", "start_line"?, "end_line"?, "snippet"?, "symbol"?, "rev"?}"""
        raw_path = str(evidence.get("path") or "").strip()
        start, end = evidence.get("start_line"), evidence.get("end_line")
        snippet, symbol = evidence.get("snippet") or "", evidence.get("symbol")
        rev = evidence.get("rev") or self.rev
        path = self._safe_path(raw_path)
        if path is None:
            return Verdict("invalid", 0.0, raw_path, None, reason="path is empty, absolute outside the repository, or escapes it")
        try:
            start = int(start) if start is not None else None
            end = int(end) if end is not None else start
        except (TypeError, ValueError):
            return Verdict("invalid", 0.0, path, None, reason=f"line numbers are not integers: {start!r}, {end!r}")
        cited = (start, end) if start is not None else None
        if cited and (start < 1 or end < start):
            return Verdict("invalid", 0.0, path, cited, reason="line range must be 1 <= start <= end")

        lines = self._read(path, rev)
        if lines == "binary":
            return Verdict("invalid", 0.0, path, cited, reason="binary file: nothing to quote")
        if lines is None:
            where = f" at {rev}" if rev else ""
            return Verdict("missing_file", 0.0, path, cited, reason=f"no such file{where}",
                           suggestions=self._suggest(path))
        if cited and end > len(lines):
            v = Verdict("bad_range", 0.0, path, cited, reason=f"file has {len(lines)} lines")
            if snippet.strip():  # the code may still be in the file
                found = self._match(lines, snippet, cited)
                found.path = path
                if found.actual:
                    found.reason = f"cited lines {start}-{end} do not exist (file has {len(lines)}); {found.reason}"
                    return self._finish(found, lines, symbol)
            return v

        if not snippet.strip():  # location only
            if not cited:
                return self._finish(Verdict("verified", 1.0, path, None, reason="file exists"), lines, symbol)
            v = Verdict("verified", 1.0, path, cited, actual=cited, reason="lines exist (no snippet to compare)")
            return self._finish(v, lines, symbol)
        v = self._match(lines, snippet, cited)
        v.path = path
        return self._finish(v, lines, symbol)

    def validate_all(self, evidence: list[dict]) -> dict:
        verdicts = [self.validate(e) for e in evidence]
        counts: dict[str, int] = {}
        for v in verdicts:
            counts[v.status] = counts.get(v.status, 0) + 1
        return {"verdicts": [v.to_dict() for v in verdicts], "counts": counts,
                "trustworthy": sum(v.status in ("verified", "relocated") for v in verdicts), "total": len(verdicts)}

    def validate_text(self, text: str) -> dict:
        """Validate every citation in an answer (see extract_citations)."""
        return self.validate_all(extract_citations(text))

    # ---------- matching ----------
    def _match(self, lines: list[str], snippet: str, cited: tuple[int, int] | None) -> Verdict:
        segments = _segments(snippet)
        if not segments:
            return Verdict("invalid", 0.0, "", cited, reason="snippet has no code (only blank or elided lines)")
        body = [(i + 1, _norm(l)) for i, l in enumerate(lines) if _norm(l)]  # non-blank lines, 1-based numbers
        hits = _find(body, segments)
        if hits:
            # the occurrence closest to the citation (or the first, when nothing was cited)
            best = min(hits, key=lambda h: _distance(h, cited)) if cited else hits[0]
            if cited and best[0] >= cited[0] - self.line_slack and best[1] <= cited[1] + self.line_slack:
                exact = best == cited
                return Verdict("verified", 1.0, "", cited, actual=best,
                               reason="snippet at the cited lines" if exact else "snippet within the cited lines")
            if not cited:
                return Verdict("verified", 1.0, "", None, actual=best, reason="snippet found in the file"
                               + (f" ({len(hits)} occurrences; first shown)" if len(hits) > 1 else ""))
            return Verdict("relocated", _CONFIDENCE["relocated"], "", cited, actual=best,
                           reason=f"identical snippet at lines {best[0]}-{best[1]}, not {cited[0]}-{cited[1]}"
                           + (f" ({len(hits)} occurrences; nearest shown)" if len(hits) > 1 else ""))
        sim, loc = _fuzzy(body, segments, cited)
        if loc and sim >= self.threshold:
            return Verdict("approximate", round(sim * 0.7, 3), "", cited, actual=loc, similarity=round(sim, 3),
                           reason=f"no exact match; most similar code at lines {loc[0]}-{loc[1]}")
        return Verdict("not_found", 0.0, "", cited, actual=None, similarity=round(sim, 3),
                       reason="snippet does not appear in the file"
                       + (f" (best similarity {sim:.2f} at lines {loc[0]}-{loc[1]})" if loc else ""))

    def _finish(self, v: Verdict, lines: list[str], symbol: str | None) -> Verdict:
        span = v.actual or v.cited
        if span:
            v.excerpt = "\n".join(lines[span[0] - 1:span[1]])[:4000]
        if symbol:
            text = v.excerpt if span else "\n".join(lines)
            v.symbol_found = bool(re.search(rf"(?<![\w$]){re.escape(symbol)}(?![\w$])", text or ""))
            if not v.symbol_found and v.status in ("verified", "relocated", "approximate"):
                v.confidence = round(v.confidence * 0.5, 3)
                v.reason += f"; symbol {symbol!r} not in those lines"
        return v

    # ---------- files ----------
    def _safe_path(self, raw: str) -> str | None:
        if not raw:
            return None
        p = raw.replace("\\", "/")
        if re.match(r"^[A-Za-z]:/|^/", p):  # absolute: accept only inside the repository
            try:
                p = Path(raw).resolve().relative_to(self.root).as_posix()
            except ValueError:
                return None
        p = str(PurePosixPath(p.removeprefix("./")))
        if p in ("", ".") or ".." in PurePosixPath(p).parts:
            return None
        return p

    def _read(self, path: str, rev: str | None):  # lines, None (no such file) or "binary"
        key = (path, rev)
        if key not in self._files:
            self._files[key] = self._load(path, rev)
        return self._files[key]

    def _load(self, path: str, rev: str | None):
        if rev:
            try:
                import git
                repo = git.Repo(self.root, search_parent_directories=True)
                prefix = self.root.relative_to(Path(repo.working_tree_dir).resolve()).as_posix()
                full = path if prefix == "." else f"{prefix}/{path}"
                data = repo.git.show(f"{rev}:{full}", stdout_as_string=False)
            except Exception:  # not a repository, unknown revision, or no such file there
                return None
        else:
            f = self.root / path
            try:
                if not f.is_file() or f.stat().st_size > MAX_FILE_BYTES:
                    return None
                data = f.read_bytes()
            except OSError:
                return None
        head = data[:8000]
        if head.count(b"\0") > len(head) // 100:  # a stray NUL in a string literal is still text
            return "binary"
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError:
            if b"\0" in head:
                return "binary"
            text = data.decode("latin-1")  # legacy-encoded source: still quotable
        return text.splitlines()

    def _suggest(self, path: str) -> list[str]:
        """Files with the same name elsewhere: models often get the directory wrong."""
        if self._listing is None:
            try:
                from repository_discovery import discover
                self._listing = discover(self.root, kind="file", hidden=True)
            except Exception:
                self._listing = []
        name = PurePosixPath(path).name
        same = [p for p in self._listing if PurePosixPath(p).name == name]
        if not same:
            same = difflib.get_close_matches(path, self._listing, n=3, cutoff=0.75)
        parts = set(PurePosixPath(path).parts)
        return sorted(same, key=lambda p: (-len(parts & set(PurePosixPath(p).parts)), p))[:5]


# ---------- helpers ----------
def _norm(line: str) -> str:
    """Compare lines without indentation, trailing space or runs of whitespace."""
    return " ".join(line.split())


def _segments(snippet: str) -> list[list[str]]:
    """Snippet -> runs of normalized non-blank lines, split at "..." lines. Leading line numbers (as in
    `cat -n` output) are dropped when every non-blank line has one."""
    raw = snippet.replace("\r\n", "\n").split("\n")
    if raw and raw[0].lstrip().startswith("```"):  # a fenced block passed as is
        raw = raw[1:-1] if raw[-1].strip().startswith("```") else raw[1:]
    numbered = [l for l in raw if l.strip()]
    if numbered and all(LINE_NUMBER.match(l) for l in numbered):
        raw = [LINE_NUMBER.sub("", l, count=1) for l in raw]
    segs, cur = [], []
    for l in raw:
        if ELLIPSIS.match(l):
            if cur:
                segs.append(cur)
            cur = []
        elif _norm(l):
            cur.append(_norm(l))
    if cur:
        segs.append(cur)
    return segs


def _line_eq(want: str, have: str) -> bool:
    if want.endswith(("...", "…")):  # a long line the model shortened
        stem = want.rstrip(".…").rstrip()
        return bool(stem) and have.startswith(stem)
    return want == have


def _find(body: list[tuple[int, str]], segments: list[list[str]]) -> list[tuple[int, int]]:
    """Every (start, end) where the segments occur in order (gaps allowed between segments only)."""
    first = segments[0]
    hits = []
    for i in range(len(body) - len(first) + 1):
        if not all(_line_eq(w, body[i + k][1]) for k, w in enumerate(first)):
            continue
        pos, ok = i + len(first), True
        for seg in segments[1:]:  # each later segment: its first occurrence after the previous one
            j = next((j for j in range(pos, len(body) - len(seg) + 1)
                      if all(_line_eq(w, body[j + k][1]) for k, w in enumerate(seg))), None)
            if j is None:
                ok = False
                break
            pos = j + len(seg)
        if ok:
            hits.append((body[i][0], body[pos - 1][0]))
    return hits


_IDENT = re.compile(r"[A-Za-z_$][\w$]{2,}")
FUZZY_CANDIDATES = 25


def _fuzzy(body: list[tuple[int, str]], segments: list[list[str]], cited) -> tuple[float, tuple[int, int] | None]:
    """Most similar window of the file to the snippet (elisions joined). Windows are first ranked by how
    many of the snippet's identifiers they contain (cheap, one pass); only the best FUZZY_CANDIDATES and the
    window at the citation get the exact similarity, so a 6k-line file costs milliseconds, not seconds."""
    want = [l for seg in segments for l in seg]
    target = "\n".join(want)
    n = len(want)
    tokens = set(_IDENT.findall(target))
    hits = [len(tokens.intersection(_IDENT.findall(l))) for _, l in body]
    starts = set()
    for size in {n, n + 1}:
        score = sum(hits[:size])
        ranked = []
        for i in range(0, max(1, len(body) - size + 1)):
            if i:
                score += (hits[i + size - 1] if i + size - 1 < len(hits) else 0) - hits[i - 1]
            ranked.append((score, i))
        ranked.sort(reverse=True)
        starts.update(i for _, i in ranked[:FUZZY_CANDIDATES])
    if cited:
        starts.update(i for i, (no, _) in enumerate(body) if abs(no - cited[0]) <= 2)
    best, loc = 0.0, None
    sm = difflib.SequenceMatcher(autojunk=False)
    sm.set_seq2(target)
    for i in sorted(starts):
        for size in (max(1, n - 1), n, n + 1, n + 2):
            window = body[i:i + size]
            if not window:
                continue
            sm.set_seq1("\n".join(l for _, l in window))
            if sm.real_quick_ratio() <= best or sm.quick_ratio() <= best:
                continue
            r = sm.ratio()
            span = (window[0][0], window[-1][0])
            if r > best or (r == best and cited and _distance(span, cited) < _distance(loc, cited)):
                best, loc = r, span
    return best, loc


def _distance(span, cited) -> int:
    return abs(span[0] - cited[0]) if span and cited else 0


_CITATION = re.compile(
    r"(?P<path>(?:[\w.$@~+-]+/)*[\w.$@~+-]+\.[A-Za-z0-9]{1,10})"
    r"(?:(?::|#L)(?P<start>\d+)(?:\s*[-–]\s*L?(?P<end>\d+))?"
    r"|\s*\(?\s*lines?\s+(?P<start2>\d+)(?:\s*[-–]\s*(?P<end2>\d+))?\)?)")
_FENCE = re.compile(r"```[^\n]*\n(.*?)```", re.S)


def extract_citations(text: str) -> list[dict]:
    """Citations like `src/app.py:12-20`, src/app.py#L12-L20 or `src/app.py` (lines 12-20) in an answer.
    A fenced code block right after a citation (before the next citation) is taken as its snippet."""
    cits = []
    for m in _CITATION.finditer(text):
        start = m.group("start") or m.group("start2")
        if not start or "://" in text[max(0, m.start() - 8):m.start()]:  # skip bare names and URLs
            continue
        end = m.group("end") or m.group("end2") or start
        cits.append({"path": m.group("path"), "start_line": int(start), "end_line": int(end), "_at": m.end()})
    for i, c in enumerate(cits):
        nxt = cits[i + 1]["_at"] if i + 1 < len(cits) else len(text)
        f = _FENCE.search(text, c["_at"], nxt)
        if f and f.start() - c["_at"] <= 300:  # the block belongs to this citation, not to later prose
            c["snippet"] = f.group(1)
    for c in cits:
        del c["_at"]
    return cits


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Verify cited snippets and source locations against a repository.")
    ap.add_argument("root")
    ap.add_argument("evidence", nargs="?", help="JSON file: a list of {path, start_line, end_line, snippet, symbol}")
    ap.add_argument("--text", help="a Markdown answer whose citations to check")
    ap.add_argument("--rev", help="validate against this git revision")
    ap.add_argument("--threshold", type=float, default=0.8)
    a = ap.parse_args(argv)
    v = EvidenceValidator(a.root, threshold=a.threshold, rev=a.rev)
    if a.text:
        report = v.validate_text(Path(a.text).read_text(encoding="utf-8"))
    elif a.evidence:
        report = v.validate_all(json.loads(Path(a.evidence).read_text(encoding="utf-8")))
    else:
        ap.error("give an evidence JSON file or --text")
    for r in report["verdicts"]:
        loc = f"{r['cited'][0]}-{r['cited'][1]}" if r["cited"] else "-"
        act = f" -> {r['actual'][0]}-{r['actual'][1]}" if r["actual"] and r["actual"] != r["cited"] else ""
        print(f"{r['status']:12} {r['confidence']:.2f}  {r['path']}:{loc}{act}  {r['reason']}")
    print(f"{report['trustworthy']}/{report['total']} trustworthy  {report['counts']}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
