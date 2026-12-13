"""Manifest discovery via an extensible rule registry. Manifests are parsed as data, never executed."""
from __future__ import annotations

import fnmatch
import json
import re
import tomllib
from dataclasses import dataclass
from typing import Callable

from .repo_fs import RepoFS
from .schemas import Evidence, Inventory, Limits, Manifest, ManifestReport

Parser = Callable[[str], dict]


@dataclass(frozen=True)
class ManifestRule:
    pattern: str        # lowercase filename or fnmatch glob on the filename
    ecosystem: str
    kind: str           # dependency | lockfile | build | workspace | config
    parser: Parser | None = None


def _deps(*groups) -> list[str]:
    names = set()
    for g in groups:
        if isinstance(g, dict):
            names.update(g.keys())
        elif isinstance(g, list):
            names.update(re.split(r"[\s<>=!~;\[(@]", str(x), maxsplit=1)[0] for x in g if x)
    return sorted(n for n in names if n)


def _specs(*groups) -> dict[str, str]:
    """name -> version spec as written ("" when none), for pinning checks."""
    out: dict[str, str] = {}
    for g in groups:
        if isinstance(g, dict):
            for k, v in g.items():
                out[k] = v if isinstance(v, str) else str(v.get("version", "")) if isinstance(v, dict) else ""
        elif isinstance(g, list):
            for x in g:
                m = re.match(r"\s*([A-Za-z0-9_.\-@/]+)(?:\[[^\]]*\])?\s*(.*)", str(x))
                if m and m.group(1):
                    out[m.group(1)] = m.group(2).split(";", 1)[0].strip()
    return dict(sorted(out.items()))


def parse_requirements(text: str) -> dict:
    lines = [ln.split(" #", 1)[0].strip() for ln in text.splitlines()]
    reqs = [ln for ln in lines if ln and not ln.startswith(("#", "-", "git+", "http"))]
    return {"dependencies": _deps(reqs), "dependency_specs": _specs(reqs)}


def parse_package_json(text: str) -> dict:
    d = json.loads(text)
    ws = d.get("workspaces")
    if isinstance(ws, dict):
        ws = ws.get("packages")
    return {"name": d.get("name"), "version": d.get("version"), "private": d.get("private"),
            "workspaces": ws, "scripts": sorted((d.get("scripts") or {}).keys()),
            "dependencies": _deps(d.get("dependencies"), d.get("devDependencies"), d.get("peerDependencies")),
            "dependency_specs": _specs(d.get("dependencies"), d.get("devDependencies"), d.get("peerDependencies"))}


def parse_pyproject(text: str) -> dict:
    d = tomllib.loads(text)
    proj, tool = d.get("project", {}), d.get("tool", {})
    poetry = tool.get("poetry", {})
    opt = proj.get("optional-dependencies", {})
    return {"name": proj.get("name") or poetry.get("name"), "version": proj.get("version") or poetry.get("version"),
            "requires_python": proj.get("requires-python"), "build_backend": d.get("build-system", {}).get("build-backend"),
            "workspaces": tool.get("uv", {}).get("workspace", {}).get("members"),
            "dependencies": _deps(proj.get("dependencies", []), *opt.values(), poetry.get("dependencies")),
            "dependency_specs": _specs(proj.get("dependencies", []), *opt.values(), poetry.get("dependencies"))}


def parse_cargo(text: str) -> dict:
    d = tomllib.loads(text)
    pkg = d.get("package", {})
    return {"name": pkg.get("name"), "version": pkg.get("version"),
            "workspaces": d.get("workspace", {}).get("members"),
            "dependencies": _deps(d.get("dependencies"), d.get("dev-dependencies")),
            "dependency_specs": _specs(d.get("dependencies"), d.get("dev-dependencies"))}


def parse_go_mod(text: str) -> dict:
    mod = re.search(r"^module\s+(\S+)", text, re.M)
    go = re.search(r"^go\s+(\S+)", text, re.M)
    reqs = re.findall(r"^\s*(?:require\s+)?([\w.\-]+\.[\w.\-/]+)\s+v[\w.\-+]+", text, re.M)
    if not mod:
        raise ValueError("no module directive")
    return {"name": mod.group(1), "go_version": go and go.group(1), "dependencies": sorted(set(reqs))}


def parse_go_work(text: str) -> dict:
    block = re.search(r"^use\s*\((.*?)\)", text, re.M | re.S)
    members = block.group(1).split() if block else re.findall(r"^use\s+(\S+)", text, re.M)
    return {"workspaces": members}


def parse_composer(text: str) -> dict:
    d = json.loads(text)
    return {"name": d.get("name"), "dependencies": _deps(d.get("require"), d.get("require-dev")),
            "dependency_specs": _specs(d.get("require"), d.get("require-dev"))}


def parse_json_only(text: str) -> dict:
    json.loads(text)  # validity check only
    return {}


RULES: list[ManifestRule] = [
    # JavaScript / TypeScript
    ManifestRule("package.json", "node", "dependency", parse_package_json),
    ManifestRule("package-lock.json", "node", "lockfile"), ManifestRule("yarn.lock", "node", "lockfile"),
    ManifestRule("pnpm-lock.yaml", "node", "lockfile"), ManifestRule("bun.lockb", "node", "lockfile"),
    ManifestRule("bun.lock", "node", "lockfile"),
    ManifestRule("pnpm-workspace.yaml", "node", "workspace"), ManifestRule("lerna.json", "node", "workspace"),
    ManifestRule("nx.json", "node", "workspace"), ManifestRule("turbo.json", "node", "workspace"),
    ManifestRule("tsconfig.json", "node", "config"), ManifestRule("deno.json", "deno", "dependency", parse_json_only),
    ManifestRule("deno.jsonc", "deno", "dependency"),
    # Python
    ManifestRule("pyproject.toml", "python", "dependency", parse_pyproject),
    ManifestRule("setup.py", "python", "build"), ManifestRule("setup.cfg", "python", "build"),
    ManifestRule("requirements*.txt", "python", "dependency", parse_requirements), ManifestRule("pipfile", "python", "dependency"),
    ManifestRule("pipfile.lock", "python", "lockfile"), ManifestRule("poetry.lock", "python", "lockfile"),
    ManifestRule("uv.lock", "python", "lockfile"), ManifestRule("pdm.lock", "python", "lockfile"),
    ManifestRule("environment.yml", "python", "dependency"), ManifestRule("tox.ini", "python", "config"),
    # Rust / Go
    ManifestRule("cargo.toml", "rust", "dependency", parse_cargo), ManifestRule("cargo.lock", "rust", "lockfile"),
    ManifestRule("go.mod", "go", "dependency", parse_go_mod), ManifestRule("go.sum", "go", "lockfile"),
    ManifestRule("go.work", "go", "workspace", parse_go_work),
    # JVM
    ManifestRule("pom.xml", "maven", "dependency"), ManifestRule("build.gradle", "gradle", "build"),
    ManifestRule("build.gradle.kts", "gradle", "build"), ManifestRule("settings.gradle", "gradle", "workspace"),
    ManifestRule("settings.gradle.kts", "gradle", "workspace"), ManifestRule("build.sbt", "sbt", "build"),
    # .NET
    ManifestRule("*.csproj", "dotnet", "dependency"), ManifestRule("*.fsproj", "dotnet", "dependency"),
    ManifestRule("*.vbproj", "dotnet", "dependency"), ManifestRule("*.sln", "dotnet", "workspace"),
    ManifestRule("directory.build.props", "dotnet", "config"), ManifestRule("global.json", "dotnet", "config"),
    ManifestRule("packages.config", "dotnet", "dependency"), ManifestRule("packages.lock.json", "dotnet", "lockfile"),
    # Others
    ManifestRule("gemfile", "ruby", "dependency"), ManifestRule("gemfile.lock", "ruby", "lockfile"),
    ManifestRule("*.gemspec", "ruby", "dependency"),
    ManifestRule("composer.json", "php", "dependency", parse_composer), ManifestRule("composer.lock", "php", "lockfile"),
    ManifestRule("mix.exs", "elixir", "dependency"), ManifestRule("mix.lock", "elixir", "lockfile"),
    ManifestRule("pubspec.yaml", "dart", "dependency"), ManifestRule("pubspec.lock", "dart", "lockfile"),
    ManifestRule("package.swift", "swift", "dependency"), ManifestRule("podfile", "cocoapods", "dependency"),
    ManifestRule("cmakelists.txt", "cmake", "build"), ManifestRule("meson.build", "meson", "build"),
    ManifestRule("makefile", "make", "build"), ManifestRule("conanfile.txt", "conan", "dependency"),
    ManifestRule("conanfile.py", "conan", "dependency"), ManifestRule("vcpkg.json", "vcpkg", "dependency", parse_json_only),
    ManifestRule("*.cabal", "haskell", "dependency"), ManifestRule("stack.yaml", "haskell", "build"),
    ManifestRule("workspace", "bazel", "workspace"), ManifestRule("workspace.bazel", "bazel", "workspace"),
    ManifestRule("module.bazel", "bazel", "workspace"),
    ManifestRule("dockerfile", "docker", "config"), ManifestRule("docker-compose.yml", "docker", "config"),
    ManifestRule("docker-compose.yaml", "docker", "config"), ManifestRule("compose.yaml", "docker", "config"),
]

# Inferred, never confirmed: a dependency name suggests a framework.
FRAMEWORKS: dict[str, dict[str, str]] = {
    "node": {"react": "React", "next": "Next.js", "vue": "Vue", "nuxt": "Nuxt", "@angular/core": "Angular",
             "svelte": "Svelte", "@sveltejs/kit": "SvelteKit", "express": "Express", "fastify": "Fastify",
             "@nestjs/core": "NestJS", "electron": "Electron", "react-native": "React Native", "vite": "Vite",
             "jest": "Jest", "vitest": "Vitest", "astro": "Astro", "remix": "Remix", "koa": "Koa"},
    "python": {"django": "Django", "flask": "Flask", "fastapi": "FastAPI", "langgraph": "LangGraph",
               "langchain": "LangChain", "pytest": "pytest", "torch": "PyTorch", "tensorflow": "TensorFlow",
               "streamlit": "Streamlit", "celery": "Celery", "sqlalchemy": "SQLAlchemy", "pydantic": "Pydantic"},
    "rust": {"actix-web": "Actix Web", "axum": "Axum", "rocket": "Rocket", "tokio": "Tokio", "tauri": "Tauri",
             "bevy": "Bevy"},
    "go": {"github.com/gin-gonic/gin": "Gin", "github.com/labstack/echo/v4": "Echo",
           "github.com/gofiber/fiber/v2": "Fiber", "github.com/spf13/cobra": "Cobra"},
    "php": {"laravel/framework": "Laravel", "symfony/symfony": "Symfony"},
}

PROJECT_KINDS = {"dependency", "build"}


def match_rule(filename: str) -> ManifestRule | None:
    """Public: the manifest rule for a file name, if any (case-insensitive)."""
    return _match(filename.lower())


def _match(name: str) -> ManifestRule | None:
    for r in RULES:
        if name == r.pattern or ("*" in r.pattern and fnmatch.fnmatchcase(name, r.pattern)):
            return r
    return None


def discover_manifests(inv: Inventory, fs: RepoFS, limits: Limits) -> tuple[ManifestReport, list[str]]:
    manifests: list[Manifest] = []
    warnings: list[str] = []
    for f in inv.files:
        name = f.path.rsplit("/", 1)[-1]
        rule = _match(name.lower())
        if not rule:
            continue
        root = f.path.rsplit("/", 1)[0] if "/" in f.path else "."
        ev = [Evidence(f.path, "filename_match", f"{rule.ecosystem} {rule.kind} manifest")]
        meta, err = {}, None
        if rule.parser:
            if f.size > limits.max_manifest_bytes:
                err = f"skipped parse: {f.size} bytes exceeds max_manifest_bytes"
            else:
                try:
                    text, _ = fs.read_text(f.path, limits.max_manifest_bytes)
                    meta = {k: v for k, v in rule.parser(text).items() if v not in (None, [], {})}
                    ev.append(Evidence(f.path, "manifest_parse", rule.parser.__name__))
                except Exception as e:  # malformed manifests are findings, not failures
                    err = f"{type(e).__name__}: {e}"[:300]
            if err:
                warnings.append(f"manifest {f.path}: {err}")
        manifests.append(Manifest(f.path, rule.ecosystem, rule.kind, root, meta, err, ev))

    ecosystems = sorted({m.ecosystem for m in manifests})

    frameworks: dict[tuple[str, str], dict] = {}
    for m in manifests:
        known = FRAMEWORKS.get(m.ecosystem, {})
        for dep in m.metadata.get("dependencies", []):
            fw = known.get(dep.lower()) or known.get(dep)
            if fw:
                entry = frameworks.setdefault((fw, m.ecosystem), {"name": fw, "ecosystem": m.ecosystem,
                                                                  "confidence": "inferred", "evidence": []})
                entry["evidence"].append(Evidence(m.path, "dependency_name", dep))

    roots: dict[str, dict] = {}
    for m in manifests:
        if m.kind in PROJECT_KINDS or m.metadata.get("workspaces"):
            r = roots.setdefault(m.project_root, {"path": m.project_root, "ecosystems": set(),
                                                  "names": set(), "evidence": []})
            r["ecosystems"].add(m.ecosystem)
            if m.metadata.get("name"):
                r["names"].add(m.metadata["name"])
            r["evidence"].append(Evidence(m.path, "manifest_location", f"{m.ecosystem} {m.kind}"))
    project_roots = [{**r, "ecosystems": sorted(r["ecosystems"]), "names": sorted(r["names"])}
                     for _, r in sorted(roots.items())]

    workspaces = [{"path": m.project_root, "ecosystem": m.ecosystem, "manifest": m.path,
                   "members": m.metadata.get("workspaces"),
                   "evidence": [Evidence(m.path, "workspace_definition", m.kind)]}
                  for m in manifests if m.kind == "workspace" or m.metadata.get("workspaces")]

    return ManifestReport(manifests, ecosystems, sorted(frameworks.values(), key=lambda x: (x["ecosystem"], x["name"])),
                          project_roots, workspaces), warnings
