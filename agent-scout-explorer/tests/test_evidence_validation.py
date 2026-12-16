import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evidence_validation import EvidenceValidator, extract_citations  # noqa: E402

AUTH = '''import hashlib


class Session:
    """A logged-in user."""

    def __init__(self, user, token):
        self.user = user
        self.token = token

    def is_valid(self, now):
        if self.token is None:
            return False
        return self.token.expires_at > now


def hash_password(password, salt):
    digest = hashlib.sha256((salt + password).encode()).hexdigest()
    return digest
'''


@pytest.fixture
def repo(tmp_path):
    (tmp_path / "src" / "auth").mkdir(parents=True)
    (tmp_path / "src" / "auth" / "session.py").write_text(AUTH, encoding="utf-8", newline="\n")
    (tmp_path / "logo.png").write_bytes(b"\x89PNG\0\0binary")
    return tmp_path


@pytest.fixture
def v(repo):
    return EvidenceValidator(repo)


def ev(snippet="", start=None, end=None, path="src/auth/session.py", **kw):
    return {"path": path, "start_line": start, "end_line": end, "snippet": snippet} | kw


def test_verified_with_the_ways_models_quote_code(v):
    exact = "    def is_valid(self, now):\n        if self.token is None:\n            return False"
    r = v.validate(ev(exact, 11, 13))
    assert (r.status, r.confidence, r.actual) == ("verified", 1.0, (11, 13))
    # dedented, blank line dropped, extra spaces
    assert v.validate(ev("def is_valid(self,  now):\nif self.token is None:\n\n  return False", 11, 13)).status == "verified"
    # elided middle, shortened long line, numbered lines (cat -n)
    r = v.validate(ev("def hash_password(password, salt):\n    # ...\n    return digest", 17, 19))
    assert (r.status, r.actual) == ("verified", (17, 19))
    assert v.validate(ev("digest = hashlib.sha256((salt + ...", 18, 18)).status == "verified"
    assert v.validate(ev("    18\t    digest = hashlib.sha256((salt + password).encode()).hexdigest()\n"
                         "    19\t    return digest", 18, 19)).actual == (18, 19)
    # fenced block passed as is; wider cited range still verified
    r = v.validate(ev("```python\nreturn self.token.expires_at > now\n```", 10, 15))
    assert (r.status, r.actual) == ("verified", (14, 14))
    # location only
    assert v.validate(ev(start=1, end=3)).status == "verified"


def test_relocated_approximate_not_found(v, repo):
    r = v.validate(ev("def hash_password(password, salt):", 3, 3))
    assert (r.status, r.actual, r.confidence) == ("relocated", (17, 17), 0.85)
    assert "17-17" in r.reason and r.excerpt == "def hash_password(password, salt):"
    assert EvidenceValidator(repo, line_slack=2).validate(ev("return digest", 17, 17)).status == "verified"
    # a paraphrase of real code: similar, not identical
    r = v.validate(ev("def is_valid(self, now):\n    if self.token is None:\n        return None", 11, 13))
    assert r.status == "approximate" and r.actual == (11, 13) and 0.8 <= r.similarity < 1 and r.confidence < 0.7
    r = v.validate(ev("def delete_user(db, user_id):\n    db.execute('DELETE FROM users')", 1, 2))
    assert r.status == "not_found" and r.confidence == 0.0 and r.similarity < 0.8
    # elided segments must appear in order
    assert v.validate(ev("return digest\n...\ndef hash_password(password, salt):", 17, 19)).status != "verified"


def test_locations(v, repo):
    r = v.validate(ev(path="auth/session.py", start=1, end=1))
    assert r.status == "missing_file" and r.suggestions == ["src/auth/session.py"]  # wrong directory
    assert v.validate(ev(start=30, end=40)).status == "bad_range"
    r = v.validate(ev("return digest", 50, 50))  # range past the end, but the code exists
    assert (r.status, r.actual) == ("relocated", (19, 19)) and "do not exist" in r.reason
    for bad in ("../outside.py", "", "C:/Windows/win.ini", "/etc/passwd"):
        assert v.validate(ev(path=bad, start=1, end=1)).status == "invalid"
    assert v.validate(ev(path=str(repo / "src/auth/session.py"), start=1, end=1)).status == "verified"  # absolute inside
    assert v.validate(ev(start=5, end=2)).status == "invalid"
    assert v.validate(ev(start="x")).status == "invalid"
    assert v.validate(ev(path="logo.png", start=1, end=1)).status == "invalid"  # binary
    (repo / "nul.ts").write_bytes(b"const SEP = '\0';\nexport const x = 1;\n" + b"// pad\n" * 50)
    assert v.validate(ev("export const x = 1;", 2, 2, path="nul.ts")).status == "verified"  # one NUL: still text


def test_symbol_check(v):
    ok = v.validate(ev("def is_valid(self, now):", 11, 11, symbol="is_valid"))
    assert ok.symbol_found and ok.confidence == 1.0
    wrong = v.validate(ev("def is_valid(self, now):", 11, 11, symbol="is_expired"))
    assert wrong.symbol_found is False and wrong.confidence == 0.5 and "is_expired" in wrong.reason
    assert v.validate(ev("return digest", 19, 19, symbol="dig")).symbol_found is False  # whole identifiers only


def test_git_revision(repo):
    run = lambda *a: subprocess.run(["git", "-c", "user.name=T", "-c", "user.email=t@example.com", *a],  # noqa: E731
                                    cwd=repo, check=True, capture_output=True)
    run("init", "-q")
    run("add", ".")
    run("commit", "-qm", "v1")
    (repo / "src/auth/session.py").write_text(AUTH.replace("return digest", "return digest.upper()"), encoding="utf-8")
    now = EvidenceValidator(repo)
    then = EvidenceValidator(repo, rev="HEAD")
    changed = now.validate(ev("return digest", 19, 19))  # the line changed on disk since the citation
    assert changed.status == "not_found" and changed.similarity == pytest.approx(0.765, abs=0.01)
    assert then.validate(ev("return digest", 19, 19)).status == "verified"
    assert now.validate(ev("return digest", 19, 19, rev="HEAD")).status == "verified"  # per-evidence revision
    assert then.validate(ev(path="src/nope.py", start=1, end=1)).status == "missing_file"


def test_extract_and_validate_text(v):
    answer = """Sessions expire in `src/auth/session.py:11-14`:

```python
def is_valid(self, now):
    ...
    return self.token.expires_at > now
```

Passwords are hashed in src/auth/session.py#L17-L19 using SHA-256, and see `README.md` for setup.
The salt is used at src/auth/session.py (lines 3-3):

```python
digest = hashlib.sha256((salt + password).encode()).hexdigest()
```
Docs: https://example.com/guide.html:8
"""
    cits = extract_citations(answer)
    assert [(c["path"], c["start_line"], c["end_line"], "snippet" in c) for c in cits] == [
        ("src/auth/session.py", 11, 14, True), ("src/auth/session.py", 17, 19, False),
        ("src/auth/session.py", 3, 3, True)]
    report = v.validate_text(answer)
    assert [r["status"] for r in report["verdicts"]] == ["verified", "verified", "relocated"]
    assert report["verdicts"][2]["actual"] == (18, 18) and report["trustworthy"] == 3
