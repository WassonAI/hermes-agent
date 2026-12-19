"""Offline checks for the ScaleDown vs Jev tool-routing eval (no keys, no network)."""
import json

from evals.tool_routing import runner
from evals.tool_routing.cases import CASES, TOOLS


def test_every_expected_tool_is_under_test():
    for case in CASES:
        assert case["expect"] and set(case["expect"]) <= set(TOOLS), case["id"]
    assert len({c["id"] for c in CASES}) == len(CASES)


def test_schemas_load_and_fit_scaledown_limit():
    schemas = runner.load_tool_schemas()
    assert [s["function"]["name"] for s in schemas] == list(TOOLS)
    assert len(schemas) <= 64  # scaledown/toolcall accepts at most 64 tools


def test_fake_run_scores_both_arms():
    summary = runner.summarize(runner.run(["scaledown", "jev"], fake=True))
    assert summary["scaledown"]["right_tool"] == len(CASES)
    assert summary["scaledown"]["args_ok"] == len(CASES)
    assert summary["jev"]["right_tool"] == len(CASES)
    assert summary["jev"]["args_ok"] is None


def test_wrong_tool_and_bad_arguments_are_scored_as_misses():
    schemas = runner.load_tool_schemas()
    case = next(c for c in CASES if c["id"] == "open-config")
    send = lambda body: {"choices": [{"message": {"tool_calls": [{"function": {
        "name": "terminal", "arguments": "not json"}}]}}]}
    out = runner.run_toolcall_arm("scaledown", runner.SCALEDOWN_MODEL, case, schemas, send)
    assert out.tool == "terminal" and not out.correct and out.args_ok is False


def test_jev_picks_the_highest_probability_tool():
    schemas = runner.load_tool_schemas()
    case = next(c for c in CASES if c["id"] == "news")
    def send(body):
        return {"answers": {q: {"noul": 0.7 if q == "tool_web_search" else 0.2} for q in body["questions"]},
                "usage": {"input_tokens": 500, "cost": 0.00002}}
    out = runner.run_jev_arm(case, schemas, send)
    assert out.tool == "web_search" and out.correct and out.confidence == 0.7


def test_missing_keys_fail_clearly(monkeypatch):
    monkeypatch.delenv("AI_GATEWAY_API_KEY", raising=False)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    import pytest
    with pytest.raises(RuntimeError, match="AI_GATEWAY_API_KEY"):
        runner.gateway_transport()
    with pytest.raises(RuntimeError, match="OPENROUTER_API_KEY"):
        runner.decisions_transport()
