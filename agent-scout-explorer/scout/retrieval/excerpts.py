"""Bounded excerpt retrieval with offset-based seeking, range merging and match verification."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

from ..repo_fs import BoundaryError, RepoFS
from ..schemas import FileVersion
from .filters import normalize_rel
from .schemas import (Budget, Excerpt, ExcerptRequest, ExcerptResult, RetrievalEvidence, RetrievalLimits,
                      SearchMatch, estimate_tokens)

_RANK = {"verified": 0, "verified_file_changed": 1, "stale": 2}


@dataclass
class _Span:
    path: str
    start: int
    end: int
    anchors: list[SearchMatch] = field(default_factory=list)
    truncated: list[str] = field(default_factory=list)
    method: str = "excerpt_line_range"


def _plan(requests: list[ExcerptRequest], matches: dict[str, SearchMatch], allowed: set[str],
          lim: RetrievalLimits) -> tuple[list[_Span], list[dict]]:
    spans, failures = [], []
    for r in requests:
        try:
            path = normalize_rel(r.path) if r.path else ""
        except ValueError as e:
            failures.append({"request": r, "code": "invalid_path", "message": str(e)})
            continue
        if r.match_id is not None:
            m = matches.get(r.match_id)
            if m is None:
                failures.append({"request": r, "code": "unknown_match", "message": r.match_id})
                continue
            ctx = lim.context_lines if r.context_lines is None else max(0, r.context_lines)
            sp = _Span(m.path, max(1, m.line - ctx), m.line + ctx, [m], method="excerpt_match_offset")
        else:
            if r.start_line is None or r.end_line is None or r.start_line < 1 or r.end_line < r.start_line:
                failures.append({"request": r, "code": "invalid_range", "message": f"{r.start_line}-{r.end_line}"})
                continue
            sp = _Span(path, r.start_line, r.end_line)
        if sp.path not in allowed:
            failures.append({"request": r, "code": "not_eligible",
                             "message": f"{sp.path} is not an inventoried, non-binary file"})
            continue
        if sp.end - sp.start + 1 > lim.max_lines_per_excerpt:
            if sp.anchors:  # keep the match centred
                half = lim.max_lines_per_excerpt // 2
                sp.start = max(1, sp.anchors[0].line - half)
            sp.end = sp.start + lim.max_lines_per_excerpt - 1
            sp.truncated.append("max_lines")
        spans.append(sp)

    # Merge overlapping/adjacent spans per file without exceeding max_lines_per_excerpt;
    # when merging would exceed it, trim the overlap instead so no line is returned twice.
    spans.sort(key=lambda s: (s.path, s.start, s.end))
    merged: list[_Span] = []
    for sp in spans:
        prev = merged[-1] if merged and merged[-1].path == sp.path else None
        if prev and sp.start <= prev.end + 1:
            if max(prev.end, sp.end) - prev.start + 1 <= lim.max_lines_per_excerpt:
                prev.end = max(prev.end, sp.end)
                prev.anchors += [a for a in sp.anchors if a.match_id not in {x.match_id for x in prev.anchors}]
                prev.truncated += [t for t in sp.truncated if t not in prev.truncated]
                if sp.anchors:
                    prev.method = "excerpt_match_offset"
                continue
            if sp.end <= prev.end:
                prev.anchors += [a for a in sp.anchors if prev.start <= a.line <= prev.end]
                continue
            sp.start = prev.end + 1
        merged.append(sp)
    for sp in merged:
        sp.anchors = [a for a in sp.anchors if sp.start <= a.line <= sp.end]
        sp.anchors.sort(key=lambda a: a.line)
    return merged, failures


def _seek_start(fh, anchor: SearchMatch, want: int, lim: RetrievalLimits) -> tuple[int, int]:
    """Find the byte position of line `want` by reading backwards from a known (line, offset) anchor."""
    back = min(lim.back_window_bytes, anchor.byte_offset)
    fh.seek(anchor.byte_offset - back)
    buf = fh.read(back)
    pos, line = anchor.byte_offset, anchor.line
    i = len(buf) - 1  # buf[-1] is the newline ending the previous line
    while line > want:
        j = buf.rfind(b"\n", 0, i)
        if j < 0:
            if back == anchor.byte_offset:  # reached file start
                return 0, line - 1
            return pos, line            # window too small (very long lines)
        pos, line, i = anchor.byte_offset - back + j + 1, line - 1, j
    return pos, line


def _read_line(fh, max_bytes: int, scan: list[int], scan_cap: int) -> tuple[bytes, bool] | None:
    """Read one line keeping at most max_bytes; drain the rest under the scan cap. None at EOF."""
    data = fh.readline(max_bytes + 1)
    if not data:
        return None
    scan[0] += len(data)
    long = len(data) > max_bytes and not data.endswith(b"\n")
    if long:
        data = data[:max_bytes]
        while scan[0] < scan_cap:
            chunk = fh.readline(65_536)
            scan[0] += len(chunk)
            if not chunk or chunk.endswith(b"\n"):
                break
    return data, long


def _verify(fh, a: SearchMatch, current: FileVersion, line_at: dict[int, str], seeked: bool) -> tuple[str, dict]:
    checks: dict = {"file_version_unchanged": current.same_as(a.file_version)}
    fh.seek(a.byte_offset)
    at_offset = fh.readline(1 << 20)
    checks["line_at_offset_matches"] = hashlib.sha1(at_offset).hexdigest() == a.line_sha1
    if a.byte_offset == 0:
        checks["offset_is_line_start"] = True
    else:
        fh.seek(a.byte_offset - 1)
        checks["offset_is_line_start"] = fh.read(1) == b"\n"
    body = at_offset.rstrip(b"\r\n")
    checks["submatch_spans_in_line"] = all(s.end <= len(body) for s in a.submatches)
    # The excerpt line carrying this number must be the line ripgrep reported. With seeking, numbers
    # are derived from the first anchor; with streaming, they are counted from the file start.
    if a.line in line_at:
        line_ok = line_at[a.line] == a.line_sha1
        checks["line_number"] = ("matches" if line_ok else "mismatch") + ("_derived_from_offset" if seeked else "")
    else:  # line was truncated (too long) or outside the excerpt: only the offset check is available
        line_ok = seeked
        checks["line_number"] = "unchecked"
    content_ok = (checks["line_at_offset_matches"] and checks["offset_is_line_start"]
                  and checks["submatch_spans_in_line"] and line_ok)
    if not content_ok:
        return "stale", checks
    return ("verified" if checks["file_version_unchanged"] else "verified_file_changed"), checks


def read_excerpts(fs: RepoFS, requests: list[ExcerptRequest], matches: dict[str, SearchMatch],
                  allowed: dict[str, FileVersion | None], lim: RetrievalLimits, budget: Budget) -> ExcerptResult:
    spans, failures = _plan(requests, matches, set(allowed), lim)
    excerpts: list[Excerpt] = []
    for sp in spans:
        rem_bytes = lim.max_total_excerpt_bytes - budget.excerpt_bytes
        rem_chars = min(lim.max_total_excerpt_chars - budget.excerpt_chars,
                        (lim.max_total_excerpt_tokens - budget.excerpt_tokens) * 4)
        if rem_bytes <= 0 or rem_chars <= 0 or budget.remaining_seconds() <= 0:
            reason = "timeout" if budget.remaining_seconds() <= 0 else "excerpt_budget"
            budget.note(reason)
            failures.append({"request": {"path": sp.path, "start_line": sp.start, "end_line": sp.end},
                             "code": "budget_exhausted", "message": reason})
            continue
        max_bytes, max_chars = min(lim.max_bytes_per_excerpt, rem_bytes), min(lim.max_chars_per_excerpt, rem_chars)
        try:
            with fs.open_validated(sp.path, allowed[sp.path]) as (fh, rv):
                ex = _read_span(fh, sp, rv.version, lim, max_bytes, max_chars)
                if isinstance(ex, dict):
                    failures.append({"request": {"path": sp.path, "start_line": sp.start, "end_line": sp.end}, **ex})
                    continue
                ex.file_changed_since_inventory = rv.changed
        except BoundaryError as e:
            failures.append({"request": {"path": sp.path}, "code": "revalidation_failed", "message": str(e)})
            continue
        except OSError as e:
            failures.append({"request": {"path": sp.path}, "code": "io_error", "message": str(e)})
            continue
        budget.excerpt_bytes += len(ex.text.encode())
        budget.excerpt_chars += len(ex.text)
        budget.excerpt_tokens += ex.est_tokens
        if any(t in ("max_bytes", "max_chars") for t in ex.truncated) and (max_bytes < lim.max_bytes_per_excerpt
                                                                           or max_chars < lim.max_chars_per_excerpt):
            budget.note("excerpt_budget")
        excerpts.append(ex)
    return ExcerptResult(excerpts, failures, budget.snapshot(), list(budget.reasons))


def _read_span(fh, sp: _Span, current: FileVersion, lim: RetrievalLimits, max_bytes: int, max_chars: int):
    truncated = list(sp.truncated)
    first = sp.anchors[0] if sp.anchors else None
    # Seek via the engine's byte offset only when the file is unchanged since the search;
    # otherwise stream from the start so line numbers are true for the current content.
    seeked = bool(first and current.same_as(first.file_version))
    scan = [0]
    if seeked:
        pos, line = _seek_start(fh, first, sp.start, lim)
        if line > sp.start:
            truncated.append("back_window")
        fh.seek(pos)
    else:
        fh.seek(0)
        line = 1
        while line < sp.start:
            r = _read_line(fh, 1 << 16, scan, lim.max_scan_bytes)
            if r is None:
                return {"code": "invalid_range", "message": f"file has {line - 1} lines; requested {sp.start}-{sp.end}"}
            if scan[0] >= lim.max_scan_bytes:
                return {"code": "io_limit", "message": f"line {sp.start} lies beyond max_scan_bytes"}
            line += 1

    start_line = line
    max_line_bytes = lim.max_line_chars * 4
    raw_parts, text_lines, line_at = [], [], {}
    used_bytes = used_chars = 0
    enc_err = False
    while line <= sp.end:
        r = _read_line(fh, max_line_bytes, scan, lim.max_scan_bytes + max_line_bytes)
        if r is None:
            if line <= sp.end and "eof" not in truncated:
                truncated.append("eof")
            break
        data, long = r
        if b"\0" in data:
            return {"code": "binary_content", "message": f"NUL byte at line {line}"}
        if not long:
            line_at[line] = hashlib.sha1(data).hexdigest()
        body = data.rstrip(b"\r\n")
        try:
            text = body.decode("utf-8")
        except UnicodeDecodeError:
            text, enc_err = body.decode("utf-8", "replace"), True
        if long or len(text) > lim.max_line_chars:
            text = text[:lim.max_line_chars]
            if "long_line" not in truncated:
                truncated.append("long_line")
        if used_bytes + len(body) > max_bytes:
            truncated.append("max_bytes")
            break
        if used_chars + len(text) + 1 > max_chars:
            truncated.append("max_chars")
            break
        raw_parts.append(body)
        text_lines.append(text)
        used_bytes += len(body) + 1
        used_chars += len(text) + 1
        line += 1
    if not text_lines:
        if "eof" in truncated:
            return {"code": "invalid_range", "message": f"start line {sp.start} is past end of file"}
        return {"code": "budget_exhausted", "message": "first line alone exceeds the excerpt byte/char limit"}

    end_line = start_line + len(text_lines) - 1
    details, worst = [], None
    for a in sp.anchors:
        status, checks = _verify(fh, a, current, line_at, seeked)
        checks["line_in_excerpt"] = start_line <= a.line <= end_line
        details.append({"match_id": a.match_id, "status": status, "checks": checks})
        worst = status if worst is None or _RANK[status] > _RANK[worst] else worst
    verification = worst or "unverified"
    text = "\n".join(text_lines)
    xid = "x" + hashlib.sha1(f"{sp.path}\0{start_line}\0{end_line}".encode()).hexdigest()[:12]
    req_id = sp.anchors[0].request_id if sp.anchors else ""
    patterns = tuple(sorted({p for a in sp.anchors for p in a.patterns}))
    return Excerpt(
        excerpt_id=xid, path=sp.path, start_line=start_line, end_line=end_line, text=text,
        sha256=hashlib.sha256(b"\n".join(raw_parts)).hexdigest(), method=sp.method,
        match_ids=[a.match_id for a in sp.anchors], verification=verification, verification_detail=details,
        file_version=current, file_changed_since_inventory=False, truncated=truncated, encoding_errors=enc_err,
        est_tokens=estimate_tokens(len(text)),
        evidence=RetrievalEvidence(req_id, sp.path, sp.method, patterns, first.line if first else None,
                                   first.byte_offset if first else None,
                                   (first.submatches[0].start, first.submatches[0].end) if first and first.submatches else None,
                                   (start_line, end_line), current, verification),
    )
