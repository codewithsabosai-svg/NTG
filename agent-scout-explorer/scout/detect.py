"""Layered, data-driven language detection. No hand-maintained language tables.

Layers, cheapest first; each result records the method that decided it:
  1. filename_match / extension_map   Pygments' lexer metadata (~600 languages, filename and glob patterns)
  2. content_score                    ambiguous patterns (.h, .m, ...): Pygments analyse_text over the
                                      candidates plus same-family languages (C/C++ share a family)
  3. content_classifier               Magika (deep-learning file-type model), when installed: unknown,
                                      extensionless or still-ambiguous files
  4. shebang                          interpreter name looked up in Pygments aliases
  5. repo_context                     ties go to the candidate most common among unambiguous files
  otherwise ambiguous_unresolved      reported as unknown with its candidates, never guessed
Kind (programming/markup/config/data/documentation) comes from the Pygments lexer category, or Magika's group.
"""
from __future__ import annotations

import fnmatch
import importlib.metadata
import re
from dataclasses import dataclass, replace
from functools import lru_cache

from pygments.lexers import find_lexer_class
from pygments.lexers._mapping import LEXERS

# Pygments lexer module -> kind. Categories, not languages: anything unlisted is "programming".
KIND_BY_CATEGORY = {
    "data": "data", "configs": "config", "make": "config", "installers": "config", "dns": "config",
    "markup": "documentation", "special": "documentation", "textfmts": "documentation", "email": "documentation",
    "html": "markup", "css": "markup", "templates": "markup", "diff": "data", "console": "data", "rdf": "data",
    "graphviz": "data",
}
# Only for Magika labels Pygments doesn't know. Its "code" group also holds csv, gitattributes, csproj, ...,
# so an unknown label never counts as programming.
KIND_BY_MAGIKA_GROUP = {"text": "documentation", "document": "documentation"}
SHEBANG = re.compile(rb"^#!\s*(?:/usr/bin/env\s+(?:-S\s+)?)?(?:\S*/)?([A-Za-z][\w.+-]*)")


@dataclass(frozen=True)
class Lang:
    name: str              # display name, e.g. "Python"
    aliases: tuple[str, ...]  # e.g. ("python", "py", "sage", "python3", "py3")
    category: str          # Pygments module, e.g. "python", "c_cpp", "data"
    lexer: str             # Pygments class name

    @property
    def kind(self) -> str:
        return KIND_BY_CATEGORY.get(self.category, "programming")


@dataclass(frozen=True)
class Detection:
    language: str | None
    kind: str              # programming | markup | config | data | documentation | binary | unknown
    method: str
    candidates: tuple[str, ...] = ()
    confidence: float | None = None


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9+#]", "", s.lower())


@lru_cache(maxsize=1)
def _index():
    exact: dict[str, list[Lang]] = {}
    ext: dict[str, list[Lang]] = {}
    globs: list[tuple[str, Lang]] = []
    by_alias: dict[str, Lang] = {}
    by_name: dict[str, Lang] = {}
    families: dict[str, list[Lang]] = {}
    for cls, (module, name, aliases, patterns, _mimes) in sorted(LEXERS.items()):
        lang = Lang(name, tuple(aliases), module.rsplit(".", 1)[-1], cls)
        by_name.setdefault(name, lang)
        families.setdefault(lang.category, []).append(lang)
        for a in (*aliases, name):
            by_alias.setdefault(_norm(a), lang)
        for p in patterns:
            if not any(ch in p for ch in "*?["):
                exact.setdefault(p.lower(), []).append(lang)
            elif p.startswith("*.") and not any(ch in p[2:] for ch in "*?[") and "." not in p[2:]:
                ext.setdefault(p[1:].lower(), []).append(lang)
            else:
                globs.append((p.lower(), lang))
    return exact, ext, globs, by_alias, by_name, families


def lookup(name_or_alias: str) -> Lang | None:
    _, _, _, by_alias, by_name, _ = _index()
    return by_name.get(name_or_alias) or by_alias.get(_norm(name_or_alias))


def aliases_of(language: str) -> tuple[str, ...]:
    lang = lookup(language)
    return tuple(dict.fromkeys((_norm(language), *(_norm(a) for a in lang.aliases)))) if lang else (_norm(language),)


def candidates(filename: str) -> tuple[list[Lang], str]:
    """Pattern candidates for a file name: exact filename beats extension beats other globs."""
    exact, ext, globs, *_ = _index()
    low = filename.lower()
    if low in exact:
        return _dedupe(exact[low]), "filename_match"
    dot = low.rfind(".")
    if dot > 0 and low[dot:] in ext:
        hits = ext[low[dot:]] + [l for p, l in globs if fnmatch.fnmatchcase(low, p)]
        return _dedupe(hits), "extension_map"
    hits = [l for p, l in globs if fnmatch.fnmatchcase(low, p)]
    return _dedupe(hits), "extension_map" if hits else "none"


def _dedupe(langs: list[Lang]) -> list[Lang]:
    seen, out = set(), []
    for l in langs:
        if l.name not in seen:
            seen.add(l.name)
            out.append(l)
    return out


@lru_cache(maxsize=None)
def _lexer_class(cls_name: str):
    _, _, _, _, by_name, _ = _index()
    lang = next(l for l in by_name.values() if l.lexer == cls_name)
    return find_lexer_class(lang.name)


def content_scores(langs: list[Lang], text: str) -> list[tuple[float, Lang]]:
    out = []
    for l in langs:
        try:
            cls = _lexer_class(l.lexer)
            out.append((float(cls.analyse_text(text) or 0.0) if cls else 0.0, l))
        except Exception:  # a lexer's heuristic must never break detection
            out.append((0.0, l))
    return sorted(out, key=lambda x: -x[0])


class ContentClassifier:
    """Magika wrapper. Lazy: the model loads only when a file actually needs content classification."""

    def __init__(self, enabled: bool = True):
        self.enabled = enabled
        self._m = None
        self.version: str | None = None
        self.error: str | None = None
        if enabled:
            try:
                self.version = importlib.metadata.version("magika")
            except importlib.metadata.PackageNotFoundError:
                self.enabled, self.error = False, "magika not installed"

    def classify(self, head: bytes):
        if not self.enabled:
            return None
        if self._m is None:
            try:
                from magika import Magika
                self._m = Magika()
            except Exception as e:  # model files missing, onnxruntime problems, ...
                self.enabled, self.error = False, f"{type(e).__name__}: {e}"[:200]
                return None
        try:
            r = self._m.identify_bytes(head)
            return r.output, float(r.score)
        except Exception:
            return None


class LanguageDetector:
    def __init__(self, content_classifier: bool = True, min_classifier_score: float = 0.75):
        self.classifier = ContentClassifier(content_classifier)
        self.min_score = min_classifier_score

    def info(self) -> dict:
        import pygments
        return {"pygments": pygments.__version__, "magika": self.classifier.version if self.classifier.enabled else None,
                "magika_status": self.classifier.error or ("lazy" if self.classifier._m is None else "loaded")}

    def by_patterns(self, filename: str) -> tuple[list[Lang], str]:
        return candidates(filename)

    def detect(self, filename: str, head: bytes | None, prior: dict[str, int] | None = None) -> Detection:
        """`head` is a bounded prefix of the file (None = no content budget left)."""
        cands, method = candidates(filename)
        if len(cands) == 1:
            return Detection(cands[0].name, cands[0].kind, method)
        names = tuple(c.name for c in cands)
        if head is not None and b"\0" in head[:8192]:
            return Detection("binary-content", "binary", "content_sniff", names)
        text = head.decode("utf-8", "replace") if head is not None else None

        if len(cands) > 1:
            if text is not None:
                _, _, _, _, _, families = _index()
                pool = _dedupe(cands + [l for c in cands for l in families.get(c.category, [])])
                scored = content_scores(pool, text)
                top = [l for sc, l in scored if scored and sc == scored[0][0] and sc > 0]
                if len(top) > 1:  # tie inside a family: prefer the pattern candidate
                    top = [l for l in top if l.name in names] or top
                if len(top) == 1:
                    return Detection(top[0].name, top[0].kind, "content_score", names, scored[0][0])
                hit = self._classifier(head)
                if hit and hit[0].kind != "binary" and (hit[0].language in names or self._family_of(hit[0].language, cands)):
                    return replace(hit[0], candidates=names, confidence=hit[1])
            if prior:
                best = max(cands, key=lambda c: (prior.get(c.name, 0), -names.index(c.name)))
                if prior.get(best.name, 0) > 0:
                    return Detection(best.name, best.kind, "repo_context", names)
            return Detection(None, "unknown", "ambiguous_unresolved", names)  # no signal: unknown beats a guess

        if head is None:
            return Detection(None, "unknown", "no_content_budget")
        m = SHEBANG.match(head)
        if m:
            interp = re.sub(r"[\d.]+$", "", m.group(1).decode("ascii", "replace"))
            lang = lookup(interp)   # interpreters Pygments has no alias for (node, deno) fall through to Magika
            if lang:
                return Detection(lang.name, lang.kind, "shebang")
        hit = self._classifier(head)
        if hit:
            return replace(hit[0], confidence=hit[1])
        return Detection(None, "unknown", "undetected")

    def _family_of(self, language: str | None, cands: list[Lang]) -> bool:
        lang = lookup(language) if language else None
        return bool(lang and any(lang.category == c.category for c in cands))

    def _classifier(self, head: bytes) -> tuple[Detection, float] | None:
        res = self.classifier.classify(head)
        if not res:
            return None
        out, score = res
        if not getattr(out, "is_text", True):
            return Detection("binary-content", "binary", "content_classifier", (), score), score
        if score < self.min_score or out.label in ("unknown", "empty", "undefined"):
            return None
        lang = lookup("text" if out.label == "txt" else out.label)
        if lang:
            return Detection(lang.name, lang.kind, "content_classifier"), score
        return Detection(out.label, KIND_BY_MAGIKA_GROUP.get(out.group, "data"), "content_classifier"), score
