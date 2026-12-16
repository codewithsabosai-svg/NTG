import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import graph  # noqa: E402
from nodes.common import NodeRun, extract_structure  # noqa: E402
from nodes.exploration_strategy import plan_for  # noqa: E402
from nodes.task_understanding import _verify, heuristic  # noqa: E402
from state import Gap, Need, RepoProfile, ScoutConfig, ValidatedEvidence  # noqa: E402
from tools.gap_investigation_tools import GapTools  # noqa: E402
import nodes.gap_investigator as gi  # noqa: E402

FILES = {
    "shop/cart.py": '''class Cart:
    def __init__(self):
        self.items = []

    def add(self, price, qty=1):
        self.items.append((price, qty))

    def total(self):
        return sum(p * q for p, q in self.items)
''',
    "shop/checkout.py": '''from shop.cart import Cart
from shop.pricing import apply_discount


def checkout(cart: Cart) -> str:
    amount = apply_discount(cart.total())
    return f"charged {amount}"
''',
    "shop/pricing.py": '''def apply_discount(amount, rate=0.1):
    return round(amount * (1 - rate), 2)
''',
    "shop/report.py": '''def daily_report(carts):
    return [c.total() for c in carts]
''',
    "README.md": "# shop\n",
}


@pytest.fixture
def repo(tmp_path):
    for rel, text in FILES.items():
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text(text, encoding="utf-8")
    return tmp_path


def test_reading_the_request_without_a_model(repo):
    t = _verify(heuristic("Where is `Cart.total` defined, and what in checkout.py uses it?"), str(repo), NodeRun("t"))
    assert t.symbols == ["Cart.total"]               # checkout.py is a file, not a symbol
    assert t.file_hints == ["shop/checkout.py"]      # a bare file name is resolved in the repository
    assert {"locate_code", "identify_symbols", "understand_dependencies"} <= set(t.task_types)


def test_plan_follows_the_task(repo):
    prof = RepoProfile(root=str(repo), file_count=4, is_git=False, embeddings_available=True, language_servers=[])
    cfg = ScoutConfig(use_llm=False)
    named = plan_for(heuristic("Where is `Cart.total` defined?"), prof, cfg)
    assert named.uses("structural", "code_parsing") and not named.uses("discovery", "git_intelligence")
    assert "knowledge" not in named.engines              # no relationship question
    assert "semantic_retrieval" in named.skipped         # the symbol is named: text and syntax suffice
    concept = plan_for(heuristic("where are prices summed up"), prof, cfg)
    assert concept.uses("retrieval", "semantic_retrieval")
    history = plan_for(heuristic("what changed recently in checkout"), prof, cfg)
    assert history.skipped["git_intelligence"] == "not a git repository"


def test_definitions_come_from_the_syntax_tree():
    from code_parsing import parse_file
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "cart.py"
        p.write_text(FILES["shop/cart.py"], encoding="utf-8")
        defs, _ = extract_structure(parse_file(p), "cart.py")
    got = {(x.kind, x.name, x.container, x.start_line, x.end_line) for x in defs}
    assert ("class", "Cart", None, 1, 9) in got and ("method", "total", "Cart", 8, 9) in got


def test_scout_end_to_end_without_a_model(repo):
    r = graph.run_scout(repo, "Where is `Cart.total` defined and where is it used?", ScoutConfig(use_llm=False))
    defs = [e for e in r.evidence if e.kind == "definition" and e.symbol == "Cart.total"]
    assert defs and (defs[0].path, defs[0].start_line, defs[0].end_line) == ("shop/cart.py", 8, 9)
    used_in = {e.path for e in r.evidence if e.kind == "reference"}
    assert {"shop/checkout.py", "shop/report.py"} <= used_in
    ids = {e.id for e in r.evidence}
    assert r.findings and all(f.evidence_ids and set(f.evidence_ids) <= ids for f in r.findings)
    assert all(e.status in ("verified", "relocated", "approximate") for e in r.evidence)
    assert r.exploration["coverage"]["definition of Cart.total"]
    assert not any(c.startswith("knowledge_engine") for c in r.exploration["capabilities_used"])


def test_feedback_is_bounded_and_never_repeats_a_need(repo):
    state = {"config": ScoutConfig(), "plan": None, "retries": {}, "tried": [], "cycles": 0,
             "validated": ValidatedEvidence(missing=[Need(engine="structural", reason="x", targets=["Nope"])])}
    first = graph.validation_feedback(state)
    assert first["revisiting"] and first["pending"][0].engine == "structural"
    state |= {k: (state[k] + v if k == "tried" else v) for k, v in first.items() if k != "history"}
    assert graph.validation_feedback(state)["revisiting"] is False   # same targets: not asked twice


def test_a_failing_engine_does_not_lose_the_report(repo, monkeypatch):
    def boom(state):
        raise RuntimeError("engine exploded")
    monkeypatch.setattr(graph, "structural_engine", boom)
    r = graph.run_scout(repo, "Where is `Cart.total` defined?", ScoutConfig(use_llm=False))
    assert any("structural_engine: RuntimeError: engine exploded" in x for x in r.limitations)
    assert r.evidence  # discovery and retrieval still produced validated evidence


def test_validator_names_specific_gaps_and_no_model_runs_without_llm(repo):
    r = graph.run_scout(repo, "How does `checkout` compute the charged amount?", ScoutConfig(use_llm=False))
    assert any("apply_discount" in m for m in r.missing_context)          # called in checkout, body not in evidence
    assert any(m.startswith("not established:") for m in r.missing_context)
    assert r.exploration["investigation"] is None                         # no LLM: the investigator never ran
    assert not any("gap_investigator" in h for h in r.exploration["history"])


def test_gap_tools_observe_real_locations_and_refuse_repeats(repo):
    t = GapTools(root=str(repo))
    tools = {x.name: x for x in t.as_tools()}
    out = tools["find_definition"].invoke({"names": ["apply_discount", "Cart.total"]})
    assert "[O1] function apply_discount at shop/pricing.py:1-2" in out and "method Cart.total at shop/cart.py:8-9" in out
    callers = tools["find_callers"].invoke({"name": "apply_discount"})
    assert "checkout calls apply_discount at shop/checkout.py:6" in callers
    assert tools["find_definition"].invoke({"names": ["apply_discount", "Cart.total"]}).startswith("Already called")
    assert "outside the repository" in tools["read_source"].invoke({"path": "../x.py", "start_line": 1, "end_line": 2})
    assert t.executed == 3 and {o.kind for o in t.observations.values()} == {"definition", "reference"}


def _investigate(repo, monkeypatch, cite):
    """Run the gap investigator with a scripted agent in place of the model: it calls the real tools, then
    answers with cite(). Everything else (tools, evidence building, bookkeeping) is the real code."""
    class Agent:
        def __init__(self, model, tools, **kw):
            self.tools = {x.name: x for x in tools}

        def invoke(self, *_a, **_k):
            self.tools["find_definition"].invoke({"names": ["apply_discount"]})
            return {"structured_response": gi.InvestigationOutcome(outcomes=cite())}
    import langchain.agents
    monkeypatch.setattr(langchain.agents, "create_agent", Agent)
    monkeypatch.setattr(gi, "chat_model", lambda **k: None)
    gaps = [Gap(id="dependency:apply_discount", kind="dependency", symbol="apply_discount", reason="r"),
            Gap(id="callee:never_reached", kind="callee", symbol="never_reached", reason="r")]
    state = {"root": str(repo), "config": ScoutConfig(), "task": heuristic("how is the amount charged"),
             "validated": ValidatedEvidence(gaps=gaps)}
    return gi.gap_investigator(state)["investigation"]


def test_investigator_evidence_comes_only_from_observed_locations(repo, monkeypatch):
    inv = _investigate(repo, monkeypatch, lambda: [
        gi.GapOutcome(gap_id="dependency:apply_discount", status="established", observation_ids=["O1"], explanation="x"),
        gi.GapOutcome(gap_id="callee:never_reached", status="established", observation_ids=["O99"], explanation="x")])
    item = inv.items[0]
    assert len(inv.items) == 1 and (item.path, item.start_line, item.end_line) == ("shop/pricing.py", 1, 2)
    assert item.snippet.startswith("def apply_discount") and item.kind == "definition"
    assert inv.resolved == {"dependency:apply_discount": [item.id]}
    assert "no observed location" in inv.unresolved["callee:never_reached"]   # cited an id it never observed
    assert inv.tool_calls == 1 and inv.calls == ['find_definition({"names": ["apply_discount"], "path_hint": null})']


def test_unreached_gaps_stay_open_for_the_next_round(repo, monkeypatch):
    inv = _investigate(repo, monkeypatch, lambda: [
        gi.GapOutcome(gap_id="callee:never_reached", status="unresolved", observation_ids=[], explanation="budget")])
    assert "callee:never_reached" not in inv.unresolved                      # not looked into: retry allowed
    assert "dependency:apply_discount" in inv.unresolved                    # looked into, no conclusion


def test_feedback_routes_gaps_to_the_investigator_only_with_a_model(repo):
    gaps = [Gap(id="callee:x", kind="callee", symbol="x", reason="r")]
    base = {"plan": None, "retries": {}, "tried": [], "cycles": 0, "investigations": 0,
            "validated": ValidatedEvidence(gaps=gaps, sufficient=False)}
    assert graph.validation_feedback({**base, "config": ScoutConfig(use_llm=True)})["investigate"] is True
    assert graph.validation_feedback({**base, "config": ScoutConfig(use_llm=False)}).get("investigate") is False
    spent = {**base, "config": ScoutConfig(use_llm=True), "investigations": 2}
    assert graph.validation_feedback(spent).get("investigate") is False     # rounds are bounded
