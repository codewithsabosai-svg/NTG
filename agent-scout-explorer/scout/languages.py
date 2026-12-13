"""Language detection over the inventory, using the layered, data-driven detector in detect.py."""
from __future__ import annotations

from collections import Counter, defaultdict

from .detect import LanguageDetector, aliases_of
from .manifests import match_rule
from .repo_fs import RepoFS
from .schemas import Evidence, Inventory, LanguageReport, LanguageStat, Limits

P = "programming"


def detect_languages(inv: Inventory, fs: RepoFS, limits: Limits, detector: LanguageDetector | None = None) -> LanguageReport:
    det = detector or LanguageDetector(content_classifier=limits.content_classifier)
    by_file: dict[str, tuple[str, str]] = {}
    evidence_method: dict[str, str] = {}
    pending = []

    # Pass 1: pattern layer only (no I/O). Unambiguous results also form the repo-context prior.
    for f in inv.files:
        name = f.path.rsplit("/", 1)[-1]
        cands, method = det.by_patterns(name)
        rule = match_rule(name)
        if rule and method != "filename_match" and (len(cands) != 1 or cands[0].kind == "programming"):
            # Manifest knowledge outranks an extension guess that would count it as source (go.mod != Modula-2).
            by_file[f.path] = (f"{rule.ecosystem} {rule.kind}", "config")
            evidence_method[f.path] = "manifest_rule"
        elif len(cands) == 1:
            by_file[f.path] = (cands[0].name, cands[0].kind)
            evidence_method[f.path] = method
        else:
            pending.append(f)
    prior = Counter(lang for lang, _ in by_file.values())

    # Pass 2: ambiguous or unmatched files get bounded content layers.
    sniffed = 0
    unknown: Counter[str] = Counter()
    amb: dict[str, dict] = {}
    for f in pending:
        name = f.path.rsplit("/", 1)[-1]
        head = None
        if sniffed < limits.max_sniff_files:
            sniffed += 1
            head = _safe_read(fs, f.path, limits.sniff_bytes)
        d = det.detect(name, head, prior)
        if d.candidates:
            a = amb.setdefault(f.ext or name, {"ext": f.ext or name, "candidates": list(d.candidates),
                                               "files": 0, "resolved_as": Counter(), "methods": Counter()})
            a["files"] += 1
            a["resolved_as"][d.language or "unknown"] += 1
            a["methods"][d.method] += 1
        if d.language is None:
            unknown[f.ext or name.lower()] += 1
            continue
        if d.kind == "binary":
            unknown["binary-content"] += 1
        by_file[f.path] = (d.language, d.kind)
        evidence_method[f.path] = d.method + (f":{d.confidence:.2f}" if d.confidence is not None else "")

    agg: dict[tuple[str, str], list] = defaultdict(lambda: [0, 0, []])
    sizes = {f.path: f for f in inv.files}
    for path, (lang, kind) in by_file.items():
        if kind == "binary":
            continue
        a = agg[(lang, kind)]
        a[0] += 1
        a[1] += sizes[path].size
        if len(a[2]) < 3:
            a[2].append(Evidence(path, evidence_method[path], sizes[path].ext or path.rsplit("/", 1)[-1]))

    kind_bytes: dict[str, int] = defaultdict(int)
    for (_, kind), (_, b, _) in agg.items():
        kind_bytes[kind] += b
    stats = sorted(
        (LanguageStat(lang, kind, n, b, round(b / kind_bytes[kind], 4) if kind_bytes[kind] else 0.0, ev)
         for (lang, kind), (n, b, ev) in agg.items()),
        key=lambda s: (s.kind, -s.bytes, -s.files, s.language),
    )
    prog = [s for s in stats if s.kind == P]
    primary = prog[0].language if prog else None
    secondary = [s.language for s in prog[1:] if s.share >= 0.05 or s.files >= 5]
    ambiguous = [{**a, "resolved_as": dict(sorted(a["resolved_as"].items())), "methods": dict(sorted(a["methods"].items()))}
                 for _, a in sorted(amb.items())]
    aliases = {lang: list(aliases_of(lang)) for lang in sorted({l for l, k in by_file.values() if k != "binary"})}
    return LanguageReport(primary, secondary, stats, dict(sorted(unknown.items())), ambiguous, sniffed, by_file,
                          aliases, det.info())


def _safe_read(fs: RepoFS, rel: str, n: int) -> bytes:
    try:
        return fs.read_bytes(rel, n)
    except OSError:
        return b""
