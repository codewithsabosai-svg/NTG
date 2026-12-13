"""Normalize engine output into typed, deduplicated, deterministically ordered matches."""
from __future__ import annotations

import hashlib

from ..schemas import FileVersion
from .schemas import EligibleFile, RawMatch, RetrievalEvidence, SearchMatch, SubMatch


def match_id(request_id: str, path: str, line: int) -> str:
    return "m" + hashlib.sha1(f"{request_id}\0{path}\0{line}".encode()).hexdigest()[:12]


def _merge_spans(spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    out: list[list[int]] = []
    for s, e in sorted(set(spans)):
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return [(s, e) for s, e in out]


def _strip_eol(b: bytes) -> bytes:
    return b[:-2] if b.endswith(b"\r\n") else b[:-1] if b.endswith(b"\n") else b


def _preview(text: str, cs: int, ce: int, limit: int) -> tuple[str, bool]:
    if len(text) <= limit:
        return text, False
    start = max(0, min(cs - (limit - min(ce - cs, limit)) // 2, len(text) - limit))
    return text[start:start + limit], True


def normalize(request_id: str, raw: list[RawMatch], files: dict[str, EligibleFile],
              versions: dict[str, FileVersion], changed: set[str], preview_chars: int) -> list[SearchMatch]:
    grouped: dict[tuple[str, int], list[RawMatch]] = {}
    for m in raw:
        grouped.setdefault((m.path, m.line), []).append(m)

    out = []
    for (path, line), ms in sorted(grouped.items()):
        line_bytes = ms[0].line_bytes
        body = _strip_eol(line_bytes)
        spans = _merge_spans([sp for m in ms for sp in m.spans if 0 <= sp[0] <= sp[1] <= len(body)])
        subs = []
        for s, e in spans:
            cs = len(body[:s].decode("utf-8", "replace"))
            seg = body[s:e].decode("utf-8", "replace")
            subs.append(SubMatch(s, e, cs, cs + len(seg), seg))
        text = body.decode("utf-8", "replace")
        preview, cut = _preview(text, subs[0].char_start if subs else 0, subs[0].char_end if subs else 0,
                                preview_chars)
        patterns = sorted({m.pattern for m in ms})
        mid = match_id(request_id, path, line)
        f = files[path]
        ver = versions.get(path)
        out.append(SearchMatch(
            match_id=mid, request_id=request_id, path=path, line=line, byte_offset=ms[0].byte_offset,
            line_sha1=hashlib.sha1(line_bytes).hexdigest(), submatches=subs, patterns=patterns,
            preview=preview, preview_truncated=cut, language=f.language, category=f.category,
            file_version=ver, file_changed_since_inventory=path in changed,
            signals={"ranking": "heuristic", "patterns_matched": len(patterns), "submatches": len(subs)},
            evidence=RetrievalEvidence(request_id, path, "ripgrep_json", tuple(patterns), line, ms[0].byte_offset,
                                       spans[0] if spans else None, None, ver, "matched"),
        ))
    return out
