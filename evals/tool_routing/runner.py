"""Compare ScaleDown's tool-call model with a Jev routing approach on Hermes tool choice.

The two are not the same kind of model, so the eval asks each one what it can do:

* ScaleDown (`scaledown/toolcall` on Vercel AI Gateway) gets the real Hermes tool
  schemas and returns an OpenAI-style tool call: a tool name and its arguments.
* Jev (`~typesafe/jev-latest` on OpenRouter's Decisions API) cannot write
  arguments. It gets the request and a one-line summary of each tool, answers one
  yes/no (`noul`) question per tool, and the tool with the highest probability
  wins. That is the "Jev as router" approach: Jev picks, another model writes
  the arguments.

Both are scored on whether the first tool is one of the case's acceptable tools.
ScaleDown is also scored on whether its arguments parse and carry the schema's
required fields. An optional third arm runs any other gateway model the same way
as ScaleDown, as a reference point.

Keys come from the environment of whoever runs it: AI_GATEWAY_API_KEY for the
gateway arms, OPENROUTER_API_KEY for Jev. Every request is a made-up example from
cases.py, so no company data leaves the machine.

    python -m evals.tool_routing.runner                       # both arms, needs both keys
    python -m evals.tool_routing.runner --arms scaledown       # one arm
    python -m evals.tool_routing.runner --reference-model openai/gpt-5-mini
    python -m evals.tool_routing.runner --fake                 # offline plumbing check
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

from evals.tool_routing.cases import CASES, TOOLS

GATEWAY_URL = "https://ai-gateway.vercel.sh/v1/chat/completions"
SCALEDOWN_MODEL = "scaledown/toolcall"
DECISIONS_URL = "https://openrouter.ai/api/alpha/decisions"
JEV_MODEL = "~typesafe/jev-latest"
SYSTEM_PROMPT = ("You are Hermes, a coding and office assistant. Choose the single best tool for the "
                 "user's request and call it. If the request is too vague to act on safely, call clarify.")


@dataclass
class Outcome:
    case_id: str
    arm: str
    tool: Optional[str]
    correct: bool
    args_ok: Optional[bool]  # None for arms that do not write arguments
    latency_s: float
    cost_usd: float = 0.0
    input_tokens: int = 0
    confidence: Optional[float] = None
    error: Optional[str] = None
    detail: dict[str, Any] = field(default_factory=dict)


def load_tool_schemas(names=TOOLS) -> list[dict[str, Any]]:
    """The real Hermes schemas for the tools under test, in TOOLS order."""
    from tools.schemas import get_tool_definitions

    defs = get_tool_definitions(quiet_mode=True, skip_tool_search_assembly=True)
    by_name = {d["function"]["name"]: d for d in defs}
    missing = [n for n in names if n not in by_name]
    if missing:
        raise RuntimeError(f"Hermes did not expose these tools: {missing}")
    return [by_name[n] for n in names]


def tool_summary(schema: dict[str, Any], limit: int = 220) -> str:
    desc = " ".join((schema["function"].get("description") or "").split())
    first = desc.split(". ")[0]
    return first if len(first) <= limit else first[: limit - 1] + "…"


def args_valid(schema: dict[str, Any], raw: Any) -> bool:
    try:
        args = json.loads(raw) if isinstance(raw, str) else raw
    except Exception:
        return False
    if not isinstance(args, dict):
        return False
    required = (schema["function"].get("parameters") or {}).get("required") or []
    return all(k in args for k in required)


def _post(url: str, key: str, body: dict[str, Any], timeout: float) -> dict[str, Any]:
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={
        "Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode())
    except urllib.error.HTTPError as e:  # pragma: no cover - network
        raise RuntimeError(f"HTTP {e.code}: {e.read().decode()[:300]}") from e


# --- transports: (body) -> response dict. Swapped for fakes in tests and --fake. ---

def gateway_transport(timeout: float = 60.0) -> Callable[[dict], dict]:
    key = os.environ.get("AI_GATEWAY_API_KEY") or ""
    if not key:
        raise RuntimeError("AI_GATEWAY_API_KEY is not set")
    return lambda body: _post(GATEWAY_URL, key, body, timeout)


def decisions_transport(timeout: float = 60.0) -> Callable[[dict], dict]:
    key = os.environ.get("OPENROUTER_API_KEY") or ""
    if not key:
        raise RuntimeError("OPENROUTER_API_KEY is not set")
    return lambda body: _post(DECISIONS_URL, key, body, timeout)


# --- arms ---

def run_toolcall_arm(arm: str, model: str, case: dict, schemas: list[dict], send: Callable,
                     price_per_mtok: float = 0.0) -> Outcome:
    body = {"model": model, "stream": False, "tool_choice": "auto", "tools": schemas,
            "messages": [{"role": "system", "content": SYSTEM_PROMPT},
                         {"role": "user", "content": case["request"]}]}
    start = time.monotonic()
    try:
        resp = send(body)
    except Exception as e:  # pragma: no cover - network
        return Outcome(case["id"], arm, None, False, False, time.monotonic() - start, error=str(e))
    elapsed = time.monotonic() - start
    msg = ((resp.get("choices") or [{}])[0].get("message") or {})
    calls = msg.get("tool_calls") or []
    usage = resp.get("usage") or {}
    in_tok = int(usage.get("prompt_tokens") or 0)
    if not calls:
        return Outcome(case["id"], arm, None, False, False, elapsed, in_tok * price_per_mtok / 1e6, in_tok,
                       error="no tool call", detail={"content": (msg.get("content") or "")[:200]})
    fn = calls[0].get("function") or {}
    name = fn.get("name")
    schema = next((s for s in schemas if s["function"]["name"] == name), None)
    return Outcome(case["id"], arm, name, name in case["expect"],
                   bool(schema) and args_valid(schema, fn.get("arguments")), elapsed,
                   in_tok * price_per_mtok / 1e6, in_tok,
                   detail={"arguments": str(fn.get("arguments"))[:300], "n_calls": len(calls)})


def run_jev_arm(case: dict, schemas: list[dict], send: Callable, model: str = JEV_MODEL) -> Outcome:
    state = {
        "context": ("An assistant must pick the single best first tool for the user's request. "
                    "`tools` lists every tool it can call with a one-line summary."),
        "request": case["request"],
        "tools": [{"name": s["function"]["name"], "summary": tool_summary(s)} for s in schemas],
    }
    questions = {f"tool_{s['function']['name']}": {
        "type": "noul",
        "instructions": (f"The best first step for this request is to call the "
                         f"`{s['function']['name']}` tool"),
    } for s in schemas}
    start = time.monotonic()
    try:
        resp = send({"model": model, "state": state, "questions": questions})
    except Exception as e:  # pragma: no cover - network
        return Outcome(case["id"], "jev", None, False, None, time.monotonic() - start, error=str(e))
    elapsed = time.monotonic() - start
    answers = resp.get("answers") or {}
    scores = {}
    for name in questions:
        a = answers.get(name)
        if isinstance(a, dict) and isinstance(a.get("noul"), (int, float)):
            scores[name.removeprefix("tool_")] = float(a["noul"])
    usage = resp.get("usage") or {}
    if not scores:
        return Outcome(case["id"], "jev", None, False, None, elapsed, float(usage.get("cost") or 0.0),
                       int(usage.get("input_tokens") or 0), error="no usable answers")
    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    best, p = ranked[0]
    return Outcome(case["id"], "jev", best, best in case["expect"], None, elapsed,
                   float(usage.get("cost") or 0.0), int(usage.get("input_tokens") or 0), confidence=p,
                   detail={"top3": [[n, round(v, 3)] for n, v in ranked[:3]]})


# --- offline fakes: answer from the case so the plumbing and report can be checked ---

def fake_gateway(cases_by_request: dict[str, dict]) -> Callable[[dict], dict]:
    def send(body):
        case = cases_by_request[body["messages"][-1]["content"]]
        name = case["expect"][0]
        tool = next(t for t in body["tools"] if t["function"]["name"] == name)
        req = (tool["function"].get("parameters") or {}).get("required") or []
        return {"choices": [{"message": {"tool_calls": [{"function": {
                    "name": name, "arguments": json.dumps({k: "x" for k in req})}}]}}],
                "usage": {"prompt_tokens": 1000}}
    return send


def fake_decisions(cases_by_request: dict[str, dict]) -> Callable[[dict], dict]:
    def send(body):
        case = cases_by_request[body["state"]["request"]]
        return {"answers": {q: {"type": "noul", "noul": 0.9 if q.removeprefix("tool_") == case["expect"][0] else 0.1}
                            for q in body["questions"]},
                "usage": {"input_tokens": 800, "cost": 0.0}}
    return send


# --- report ---

def summarize(outcomes: list[Outcome]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for arm in dict.fromkeys(o.arm for o in outcomes):
        rows = [o for o in outcomes if o.arm == arm]
        arg_rows = [o for o in rows if o.args_ok is not None]
        out[arm] = {
            "cases": len(rows),
            "right_tool": sum(o.correct for o in rows),
            "args_ok": sum(bool(o.args_ok) for o in arg_rows) if arg_rows else None,
            "errors": sum(o.error is not None for o in rows),
            "median_latency_s": round(statistics.median(o.latency_s for o in rows), 3),
            "cost_usd": round(sum(o.cost_usd for o in rows), 6),
            "avg_input_tokens": round(sum(o.input_tokens for o in rows) / len(rows)),
            "misses": [{"case": o.case_id, "picked": o.tool, "error": o.error} for o in rows if not o.correct],
        }
    return out


def render_markdown(summary: dict[str, dict[str, Any]]) -> str:
    lines = ["| Arm | Right tool | Arguments usable | Median latency | Cost | Avg input tokens |",
             "|---|---|---|---|---|---|"]
    for arm, s in summary.items():
        args = "n/a (picks only)" if s["args_ok"] is None else f"{s['args_ok']}/{s['cases']}"
        lines.append(f"| {arm} | {s['right_tool']}/{s['cases']} | {args} | {s['median_latency_s']}s | "
                     f"${s['cost_usd']:.4f} | {s['avg_input_tokens']} |")
    for arm, s in summary.items():
        if s["misses"]:
            lines.append(f"\n{arm} misses: " + ", ".join(
                f"{m['case']}→{m['picked'] or m['error']}" for m in s["misses"]))
    return "\n".join(lines)


def run(arms: list[str], fake: bool = False, reference_model: Optional[str] = None,
        cases: list[dict] = CASES) -> list[Outcome]:
    schemas = load_tool_schemas()
    by_request = {c["request"]: c for c in cases}
    gateway = (fake_gateway(by_request) if fake else gateway_transport()) \
        if ("scaledown" in arms or reference_model) else None
    decisions = (fake_decisions(by_request) if fake else decisions_transport()) if "jev" in arms else None
    outcomes: list[Outcome] = []
    for case in cases:
        if "scaledown" in arms:
            outcomes.append(run_toolcall_arm("scaledown", SCALEDOWN_MODEL, case, schemas, gateway))
        if "jev" in arms:
            outcomes.append(run_jev_arm(case, schemas, decisions))
        if reference_model:
            outcomes.append(run_toolcall_arm(f"reference:{reference_model}", reference_model, case,
                                             schemas, gateway))
    return outcomes


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--arms", default="scaledown,jev", help="comma list: scaledown, jev")
    ap.add_argument("--reference-model", help="optional gateway model id to run like ScaleDown")
    ap.add_argument("--fake", action="store_true", help="offline fakes, no keys or network")
    ap.add_argument("--out", type=Path, help="write raw outcomes and summary as JSON here")
    a = ap.parse_args(argv)
    outcomes = run([x.strip() for x in a.arms.split(",") if x.strip()], fake=a.fake,
                   reference_model=a.reference_model)
    summary = summarize(outcomes)
    print(render_markdown(summary))
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps({"summary": summary, "outcomes": [asdict(o) for o in outcomes]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
