"""Framework detection by multi-signal analysis.

Every framework with any evidence is reported, with a confidence score in [0, 1] and the evidence behind
it; nothing is filtered out, so the calling agent decides which frameworks matter. Evidence kinds:
  package    declared in a dependency manifest (package.json, pyproject.toml, go.mod, Cargo.toml, ...)
  config     a framework-specific config/entry file exists (next.config.js, manage.py, angular.json, ...)
  code       a source pattern matches (rg), e.g. `@SpringBootApplication`, `FastAPI(`
  directory  a conventional directory layout exists (app/Http/Controllers, config/routes)
Confidence grows with the number and strength of independent kinds (package strongest, directory weakest).

Rules are plain data: pass extra ones (or a JSON file via the CLI) to detect frameworks not listed here.
Usage: python framework_detection.py ROOT [--json] [--rules extra.json]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import tomllib
from dataclasses import asdict, dataclass, field
from fnmatch import fnmatch
from pathlib import Path, PurePosixPath

from code_search import RgUnavailable, search
from repository_discovery import VENDORED_DIRS, discover

WEIGHTS = {"package": 0.6, "config": 0.4, "code": 0.3, "directory": 0.15}
VENDORED = list(VENDORED_DIRS)
MAX_EVIDENCE_PER_KIND = 3


def rule(name, category, language, packages=None, files=(), dirs=(), code=(), code_globs=()):
    return {"name": name, "category": category, "language": language, "packages": packages or {},
            "files": list(files), "dirs": list(dirs), "code": list(code), "code_globs": list(code_globs)}


JS = ["*.js", "*.jsx", "*.ts", "*.tsx", "*.mjs", "*.cjs"]
RULES = [
    # JavaScript / TypeScript
    rule("React", "frontend", "JavaScript", {"npm": ["react"]}, code=[r"""^\s*import\b.*from ['"]react['"]""", r"""require\(['"]react['"]\)"""], code_globs=JS),
    rule("Next.js", "fullstack", "JavaScript", {"npm": ["next"]}, files=["next.config.*"], code=[r"""^\s*import\b.*from ['"]next/"""], code_globs=JS),
    rule("Vue", "frontend", "JavaScript", {"npm": ["vue"]}, files=["vue.config.*"], code=[r"^<template"], code_globs=["*.vue"]),
    rule("Nuxt", "fullstack", "JavaScript", {"npm": ["nuxt", "nuxt3"]}, files=["nuxt.config.*"]),
    rule("Angular", "frontend", "TypeScript", {"npm": ["@angular/core"]}, files=["angular.json"], code=[r"@(Component|NgModule)\(\{"], code_globs=["*.ts"]),
    rule("Svelte", "frontend", "JavaScript", {"npm": ["svelte"]}, files=["svelte.config.*"], code=[r"<script"], code_globs=["*.svelte"]),
    rule("SvelteKit", "fullstack", "JavaScript", {"npm": ["@sveltejs/kit"]}, dirs=["src/routes"]),
    rule("Astro", "frontend", "JavaScript", {"npm": ["astro"]}, files=["astro.config.*"]),
    rule("Remix", "fullstack", "JavaScript", {"npm": ["@remix-run/*"]}, files=["remix.config.*"]),
    rule("Gatsby", "frontend", "JavaScript", {"npm": ["gatsby"]}, files=["gatsby-config.*"]),
    rule("Express", "backend", "JavaScript", {"npm": ["express"]}, code=[r"""^\s*import\b.*from ['"]express['"]""", r"""require\(['"]express['"]\)"""], code_globs=JS),
    rule("NestJS", "backend", "TypeScript", {"npm": ["@nestjs/core"]}, files=["nest-cli.json"], code=[r"""^\s*import\b.*from ['"]@nestjs/"""], code_globs=["*.ts"]),
    rule("Fastify", "backend", "JavaScript", {"npm": ["fastify"]}, code=[r"""^\s*import\b.*from ['"]fastify['"]""", r"""require\(['"]fastify['"]\)"""], code_globs=JS),
    rule("Electron", "desktop", "JavaScript", {"npm": ["electron"]}, files=["electron-builder.*"]),
    rule("React Native", "mobile", "JavaScript", {"npm": ["react-native"]}, files=["metro.config.*"]),
    rule("Vite", "build", "JavaScript", {"npm": ["vite"]}, files=["vite.config.*"]),
    rule("Webpack", "build", "JavaScript", {"npm": ["webpack"]}, files=["webpack.config.*"]),
    rule("Tailwind CSS", "styling", "CSS", {"npm": ["tailwindcss"]}, files=["tailwind.config.*"]),
    rule("Jest", "testing", "JavaScript", {"npm": ["jest"]}, files=["jest.config.*"]),
    rule("Vitest", "testing", "JavaScript", {"npm": ["vitest"]}, files=["vitest.config.*"]),
    rule("Playwright", "testing", "JavaScript", {"npm": ["@playwright/test"], "pypi": ["playwright"]}, files=["playwright.config.*"]),
    rule("Cypress", "testing", "JavaScript", {"npm": ["cypress"]}, files=["cypress.config.*"]),
    # Python
    rule("Django", "backend", "Python", {"pypi": ["django"]}, files=["manage.py"], code=[r"^\s*(from|import) django\b"], code_globs=["*.py"]),
    rule("Flask", "backend", "Python", {"pypi": ["flask"]}, code=[r"Flask\(__name__"], code_globs=["*.py"]),
    rule("FastAPI", "backend", "Python", {"pypi": ["fastapi"]}, code=[r"\bFastAPI\("], code_globs=["*.py"]),
    rule("Streamlit", "frontend", "Python", {"pypi": ["streamlit"]}, dirs=[".streamlit"]),
    rule("pytest", "testing", "Python", {"pypi": ["pytest"]}, files=["pytest.ini", "conftest.py"]),
    rule("LangChain", "ai", "Python", {"pypi": ["langchain", "langchain-*"], "npm": ["langchain", "@langchain/*"]}),
    rule("LangGraph", "ai", "Python", {"pypi": ["langgraph"], "npm": ["@langchain/langgraph"]}, files=["langgraph.json"]),
    rule("PyTorch", "ml", "Python", {"pypi": ["torch"]}, code=[r"^\s*import torch\b"], code_globs=["*.py"]),
    rule("TensorFlow", "ml", "Python", {"pypi": ["tensorflow", "tensorflow-*"]}, code=[r"^\s*import tensorflow\b"], code_globs=["*.py"]),
    # Go
    rule("Gin", "backend", "Go", {"go": ["github.com/gin-gonic/gin"]}),
    rule("Echo", "backend", "Go", {"go": ["github.com/labstack/echo*"]}),
    rule("Fiber", "backend", "Go", {"go": ["github.com/gofiber/fiber*"]}),
    rule("Cobra", "cli", "Go", {"go": ["github.com/spf13/cobra"]}),
    # Rust
    rule("Actix Web", "backend", "Rust", {"cargo": ["actix-web"]}),
    rule("Axum", "backend", "Rust", {"cargo": ["axum"]}),
    rule("Rocket", "backend", "Rust", {"cargo": ["rocket"]}),
    rule("Tokio", "runtime", "Rust", {"cargo": ["tokio"]}),
    rule("Tauri", "desktop", "Rust", {"cargo": ["tauri"], "npm": ["@tauri-apps/api"]}, files=["tauri.conf.json"]),
    # JVM
    rule("Spring Boot", "backend", "Java", {"maven": ["spring-boot*", "org.springframework.boot"]},
         files=["application.properties", "application.yml", "application.yaml"],
         code=[r"@SpringBootApplication"], code_globs=["*.java", "*.kt"]),
    rule("Quarkus", "backend", "Java", {"maven": ["quarkus-*", "io.quarkus"]}),
    # Ruby / PHP / .NET / Dart
    rule("Ruby on Rails", "backend", "Ruby", {"gems": ["rails"]}, files=["config/routes.rb", "bin/rails"], dirs=["app/controllers"]),
    rule("Laravel", "backend", "PHP", {"composer": ["laravel/framework"]}, files=["artisan"], dirs=["app/Http/Controllers"]),
    rule("Symfony", "backend", "PHP", {"composer": ["symfony/framework-bundle"]}, files=["symfony.lock"]),
    rule("ASP.NET Core", "backend", "C#", {"nuget": ["microsoft.aspnetcore*", "microsoft.net.sdk.web"]},
         code=[r"WebApplication\.CreateBuilder"], code_globs=["*.cs"]),
    rule("Flutter", "mobile", "Dart", {"pub": ["flutter"]}, code=[r"""import ['"]package:flutter/"""], code_globs=["*.dart"]),
]


@dataclass(frozen=True)
class Evidence:
    kind: str     # package | config | code | directory
    detail: str
    path: str


@dataclass
class Detection:
    name: str
    category: str
    language: str
    confidence: float
    evidence: list[Evidence] = field(default_factory=list)


@dataclass
class Report:
    frameworks: list[Detection]
    warnings: list[str]


# ---------- dependency manifests ----------
def _norm(ecosystem: str, name: str) -> str:
    name = name.strip().lower()
    return re.sub(r"[-_.]+", "-", name) if ecosystem == "pypi" else name


def _pep508(specs) -> list[str]:
    return [m.group(0) for s in specs if isinstance(s, str) and (m := re.match(r"[A-Za-z0-9][A-Za-z0-9._-]*", s.strip()))]


def parse_manifest(path: Path) -> tuple[str, list[str]] | None:
    """(ecosystem, package names) for a known manifest, else None. Raises on malformed content."""
    name, text = path.name, path.read_text(encoding="utf-8", errors="replace")
    if name == "package.json":
        d = json.loads(text)
        return "npm", [k for sec in ("dependencies", "devDependencies", "peerDependencies") for k in (d.get(sec) or {})]
    if name == "composer.json":
        d = json.loads(text)
        return "composer", [k for sec in ("require", "require-dev") for k in (d.get(sec) or {})]
    if name == "pyproject.toml":
        d = tomllib.loads(text)
        proj, poetry = d.get("project", {}), d.get("tool", {}).get("poetry", {})
        deps = _pep508(proj.get("dependencies", []))
        deps += _pep508(s for group in proj.get("optional-dependencies", {}).values() for s in group)
        deps += _pep508(s for group in d.get("dependency-groups", {}).values() for s in group)
        deps += list(poetry.get("dependencies", {})) + [k for g in poetry.get("group", {}).values() for k in g.get("dependencies", {})]
        return "pypi", deps
    if name == "Pipfile":
        d = tomllib.loads(text)
        return "pypi", list(d.get("packages", {})) + list(d.get("dev-packages", {}))
    if fnmatch(name, "requirements*.txt"):
        return "pypi", _pep508(line for line in text.splitlines() if not line.lstrip().startswith(("#", "-")))
    if name == "Cargo.toml":
        d = tomllib.loads(text)
        secs = [d.get(s, {}) for s in ("dependencies", "dev-dependencies", "build-dependencies")]
        secs.append(d.get("workspace", {}).get("dependencies", {}))
        return "cargo", [k for s in secs for k in s]
    if name == "go.mod":
        return "go", re.findall(r"^\s*(?:require\s+)?([\w.\-]+\.\w+/[\w.\-/]+)\s+v", text, re.M)
    if name == "pom.xml":
        return "maven", re.findall(r"<(?:artifactId|groupId)>\s*([\w.\-]+)\s*</", text)
    if name in ("build.gradle", "build.gradle.kts"):
        coords = re.findall(r"""['"]([\w.\-]+):([\w.\-]+)(?::[^'"]*)?['"]""", text)
        plugins = re.findall(r"""\bid\s*\(?\s*['"]([\w.\-]+)['"]""", text)
        return "maven", [a for _, a in coords] + plugins
    if name == "Gemfile":
        return "gems", re.findall(r"""^\s*gem\s+['"]([^'"]+)['"]""", text, re.M)
    if name.endswith(".csproj"):
        refs = re.findall(r"""<PackageReference\s+Include=['"]([^'"]+)['"]""", text)
        return "nuget", refs + re.findall(r"""<Project\s+Sdk=['"]([^'"]+)['"]""", text)
    if name == "pubspec.yaml":
        # shortcut: indented YAML keys approximate dependency names (no YAML parser); use PyYAML if this misfires.
        return "pub", re.findall(r"^ {2}([a-z0-9_]+):", text, re.M)
    return None


MANIFESTS = ["package.json", "composer.json", "pyproject.toml", "Pipfile", "requirements*.txt", "Cargo.toml",
             "go.mod", "pom.xml", "build.gradle", "build.gradle.kts", "Gemfile", "*.csproj", "pubspec.yaml"]


def _matches_path(path: str, pattern: str) -> bool:
    """Patterns without '/' match a base name anywhere; with '/' they match the path's tail."""
    if "/" not in pattern:
        return fnmatch(PurePosixPath(path).name, pattern)
    return path == pattern or fnmatch(path, pattern) or fnmatch(path, "*/" + pattern)


# ---------- detection ----------
def detect_frameworks(root, *, rules: list[dict] | None = None) -> Report:
    root = Path(root)
    rules = RULES + (rules or [])
    warnings: list[str] = []
    files = discover(root, kind="file", hidden=True, exclude=VENDORED)
    dirs = discover(root, kind="directory", hidden=True, exclude=VENDORED)

    # ecosystem -> package name -> manifests declaring it
    packages: dict[str, dict[str, list[str]]] = {}
    for p in files:
        if not any(fnmatch(PurePosixPath(p).name, m) for m in MANIFESTS):
            continue
        try:
            parsed = parse_manifest(root / p)
        except (ValueError, OSError, tomllib.TOMLDecodeError) as e:  # JSONDecodeError is a ValueError
            warnings.append(f"skipped malformed manifest {p}: {e}")
            continue
        if parsed:
            eco, names = parsed
            for n in sorted({_norm(eco, n) for n in names}):  # a package in two sections counts once per manifest
                packages.setdefault(eco, {}).setdefault(n, []).append(p)

    rg_ok = True
    detections = []
    for r in rules:
        ev: list[Evidence] = []
        for eco, wanted in r["packages"].items():
            for want in wanted:
                for pkg, where in sorted(packages.get(eco, {}).items()):
                    if fnmatch(pkg, _norm(eco, want)):
                        ev += [Evidence("package", f"{eco}: {pkg}", w) for w in where]
        ev += [Evidence("config", pat, p) for pat in r["files"] for p in files if _matches_path(p, pat)]
        ev += [Evidence("directory", pat, d) for pat in r["dirs"] for d in dirs if _matches_path(d, pat)]

        # Code search only where it can change the verdict and the rule's file types exist at all.
        partial = sum(WEIGHTS[k] for k in {e.kind for e in ev})
        if r["code"] and rg_ok and partial < 1 and any(_matches_path(p, g) for p in files for g in r["code_globs"]):
            try:
                res = search(root, "|".join(f"(?:{c})" for c in r["code"]), case="sensitive", max_results=MAX_EVIDENCE_PER_KIND,
                             globs=r["code_globs"] + [f"!**/{v}/**" for v in VENDORED], hidden=True)
                ev += [Evidence("code", m.text.strip()[:120], f"{m.path}:{m.line}") for m in res.matches]
            except RgUnavailable as e:
                rg_ok = False
                warnings.append(f"code signals skipped: {e}")

        kinds = {e.kind for e in ev}
        confidence = round(min(1.0, sum(WEIGHTS[k] for k in kinds)), 2)
        if ev:
            capped = [e for k in WEIGHTS for e in [x for x in ev if x.kind == k][:MAX_EVIDENCE_PER_KIND]]
            detections.append(Detection(r["name"], r["category"], r["language"], confidence, capped))
    detections.sort(key=lambda d: (-d.confidence, d.name))
    return Report(detections, warnings)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Detect frameworks in a codebase from manifests, config files, layout and code.")
    ap.add_argument("root")
    ap.add_argument("--json", action="store_true", help="print JSON")
    ap.add_argument("--rules", help="JSON file with extra rules (list of objects shaped like RULES entries)")
    a = ap.parse_args(argv)
    extra = [rule(**r) for r in json.loads(Path(a.rules).read_text(encoding="utf-8"))] if a.rules else None
    report = detect_frameworks(a.root, rules=extra)
    if a.json:
        print(json.dumps(asdict(report), indent=2))
        return 0
    for d in report.frameworks:
        print(f"{d.name:16} {d.confidence:4.2f}  {d.category:10} {d.language}")
        for e in d.evidence:
            print(f"    {e.kind:9} {e.detail}  ({e.path})")
    for w in report.warnings:
        print(f"warning: {w}", file=sys.stderr)
    if not report.frameworks:
        print("no frameworks detected")
    return 0


if __name__ == "__main__":
    sys.exit(main())
