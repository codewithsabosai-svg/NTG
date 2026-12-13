import os
from pathlib import Path

import pytest


def write_tree(root: Path, files: dict[str, str | bytes]) -> Path:
    for rel, content in files.items():
        p = root / rel
        if rel.endswith("/"):
            p.mkdir(parents=True, exist_ok=True)
            continue
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(content if isinstance(content, bytes) else content.encode())
    return root


def snapshot(root: Path) -> dict:
    out = {}
    for dp, dn, fn in os.walk(root):
        for f in fn:
            p = Path(dp, f)
            st = p.lstat()
            out[str(p.relative_to(root))] = (st.st_size, st.st_mtime_ns)
    return out


@pytest.fixture
def tree(tmp_path):
    return lambda files: write_tree(tmp_path, files)


@pytest.fixture
def clean_llm_env(monkeypatch):
    for k in ("BASE_URL", "API_KEY", "MODEL"):
        monkeypatch.delenv(k, raising=False)
