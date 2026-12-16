import json
import shutil
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from framework_detection import detect_frameworks, main, parse_manifest, rule  # noqa: E402

pytestmark = pytest.mark.skipif(not ((shutil.which("fd") or shutil.which("fdfind")) and shutil.which("rg")),
                                reason="fd and rg required")


@pytest.fixture
def repo(tmp_path):
    files = {
        "web/package.json": json.dumps({"dependencies": {"next": "14", "react": "18"}, "devDependencies": {"jest": "29"}}),
        "web/next.config.js": "module.exports = {}\n",
        "web/pages/index.tsx": "import React from 'react'\nexport default () => null\n",
        "api/pyproject.toml": '[project]\nname = "api"\ndependencies = ["Django>=5.0", "psycopg[binary]"]\n',
        "api/manage.py": "from django.core.management import execute_from_command_line\n",
        "svc/pom.xml": "<project><parent><artifactId>spring-boot-starter-parent</artifactId></parent></project>",
        "svc/src/App.java": "@SpringBootApplication\npublic class App {}\n",
        "gosvc/go.mod": "module x\n\ngo 1.22\n\nrequire (\n\tgithub.com/gin-gonic/gin v1.9.1\n)\n",
        "tools/app.py": "from flask import Flask\napp = Flask(__name__)\n",       # code only: weak, still reported
        "rails/app/controllers/x.rb": "class X; end\n",                       # directory only: weakest, still reported
        "broken/package.json": "{not json",
        "node_modules/express/package.json": json.dumps({"dependencies": {"express": "4"}}),  # vendored
    }
    for p, text in files.items():
        (tmp_path / p).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / p).write_text(text, encoding="utf-8")
    return tmp_path


def test_multi_signal_detection(repo):
    report = detect_frameworks(repo)
    found = {d.name: d for d in report.frameworks}
    assert set(found) == {"Next.js", "React", "Jest", "Django", "Spring Boot", "Gin", "Flask", "Ruby on Rails"}
    assert "Express" not in found  # only evidence is a vendored manifest
    confidences = [d.confidence for d in report.frameworks]
    assert confidences == sorted(confidences, reverse=True) and all(0 < c <= 1 for c in confidences)
    assert found["Django"].confidence == 1.0  # package + config: code search skipped, cannot change the verdict
    assert {e.kind for e in found["Django"].evidence} == {"package", "config"}
    assert found["Spring Boot"].confidence == 0.9  # package (pom parent) + code (@SpringBootApplication)
    assert [e.path for e in found["Spring Boot"].evidence if e.kind == "code"] == ["svc/src/App.java:1"]
    assert found["React"].confidence == 0.9  # package + code; the vendored express manifest is not counted
    assert found["Gin"].confidence == 0.6 and found["Gin"].evidence[0].path == "gosvc/go.mod"
    assert any("broken/package.json" in w for w in report.warnings)


def test_weak_evidence_scores_low_and_custom_rules(repo):
    found = {d.name: d for d in detect_frameworks(repo).frameworks}
    assert found["Ruby on Rails"].confidence < found["Flask"].confidence < found["Gin"].confidence
    extra = [rule("Psycopg", "db", "Python", {"pypi": ["psycopg"]})]
    assert "Psycopg" in {d.name for d in detect_frameworks(repo, rules=extra).frameworks}


def test_manifest_parsers(tmp_path):
    cases = {
        "requirements.txt": ("# c\n-r base.txt\nFastAPI[all]==0.1\nuvicorn>=0.2\n", ("pypi", ["FastAPI", "uvicorn"])),
        "Cargo.toml": ('[dependencies]\naxum = "0.7"\n[dev-dependencies]\ntokio = { version = "1" }\n', ("cargo", ["axum", "tokio"])),
        "Gemfile": "source 'x'\ngem 'rails', '~> 7'\n",
        "build.gradle.kts": 'plugins { id("org.springframework.boot") }\ndependencies { implementation("org.springframework.boot:spring-boot-starter-web") }\n',
    }
    expected = {"Gemfile": ("gems", ["rails"]),
                "build.gradle.kts": ("maven", ["spring-boot-starter-web", "org.springframework.boot"])}
    for name, val in cases.items():
        text, want = val if isinstance(val, tuple) else (val, expected[name])
        (tmp_path / name).write_text(text, encoding="utf-8")
        assert parse_manifest(tmp_path / name) == want, name


def test_cli_json(repo, capsys):
    assert main([str(repo), "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert "Django" in {d["name"] for d in out["frameworks"]}
