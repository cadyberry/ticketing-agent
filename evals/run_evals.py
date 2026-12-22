"""Evaluation suite for the meeting-prep agent.

Two layers:
1. Tool tests (deterministic, no LLM): every tool returns valid JSON with the
   fields the agent relies on, and the calculator refuses non-arithmetic.
2. Agent tests (LLM): for each sample account, run the full graph and score
   - grounding: verifier passed (every $, %, W-L figure traced to a tool result)
   - tool hygiene: no tool errors, account looked up, prices pulled
   - relevance: brief names facts the rep needs (renewal date, a real game,
     the client's own constraint from CRM notes)
   - structure: all five required sections present

    python evals/run_evals.py           # both layers
    python evals/run_evals.py --tools   # deterministic only
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "agent"))

from tools import CRM, DATA, TOOLS  # noqa: E402

T = {t.name: t for t in TOOLS}
SECTIONS = ["Account snapshot", "Market context", "Recommendation", "Talking points", "Risks"]

# What a good brief must mention for each account (checked case-insensitively)
EXPECT = {
    "ACC-1001": {"must": ["2027-03-15|Mar 15|March 15", "weekend|Saturday|Sat"],
                 "why": "renewal at risk; client asked to swap weekday games for a weekend"},
    "ACC-1002": {"must": ["Saturday|Sat", "1,800|1800"],
                 "why": "group wants a Saturday and has an $1,800 cap"},
    "ACC-1003": {"must": ["2027-01-31|Jan 31|January 31", "third seat|3rd seat|additional seat|third|add a seat|extra seat"],
                 "why": "renewal Jan 31; wants to add a seat"},
}


def tool_tests():
    cases = []

    def check(name, fn):
        try:
            ok, detail = fn()
        except Exception as e:  # a crash is a failure, not an abort
            ok, detail = False, repr(e)
        cases.append({"test": name, "passed": bool(ok), "detail": detail})

    def nets_games():
        r = json.loads(T["list_home_games"].invoke({"team": "nets"}))
        g = r["games"]
        return (len(g) >= 5 and all(x["get_in_price"] > 0 for x in g),
                f'{len(g)} home games, all priced')

    def liberty_games():
        r = json.loads(T["list_home_games"].invoke({"team": "liberty"}))
        return len(r["games"]) >= 3, f'{len(r["games"])} Liberty 2027 home games'

    def bad_team():
        r = json.loads(T["list_home_games"].invoke({"team": "knicks"}))
        return "error" in r, "unknown team returns an error, not a crash"

    def weekend_filter():
        r = json.loads(T["list_home_games"].invoke({"team": "nets", "weekend_only": True}))
        days = {g["weekday"] for g in r["games"]}
        return days <= {"Fri", "Sat", "Sun"}, f"weekdays returned: {sorted(days)}"

    def model_fit():
        m = json.loads(T["get_demand_model"].invoke({}))
        return 0 <= m.get("r_squared", -1) <= 1 and m["n"] >= 5, f'R2={m.get("r_squared")}, n={m.get("n")}'

    def accounts():
        ok = all("error" not in json.loads(T["get_account"].invoke({"account_id": a})) for a in CRM)
        miss = json.loads(T["get_account"].invoke({"account_id": "ACC-9999"}))
        return ok and "error" in miss, "all sample accounts resolve; unknown id errors cleanly"

    def calc():
        good = json.loads(T["calculate"].invoke({"expression": "(62*4)-48"}))
        bad = json.loads(T["calculate"].invoke({"expression": "__import__('os')"}))
        return good.get("result") == 200 and "error" in bad, "arithmetic works; code injection refused"

    def attendance():
        a = json.loads(T["get_attendance_trend"].invoke({}))
        return 0 < a["avg_pct_capacity"] <= 110, f'{a["avg_pct_capacity"]}% of capacity'

    def verifier_catches_fabrication():
        from langchain_core.messages import AIMessage, ToolMessage
        from graph import verify_node
        tool_out = T["list_home_games"].invoke({"team": "nets"})
        msgs = [ToolMessage(tool_out, tool_call_id="t1"),
                AIMessage("## Market context\nGet-in is $9,999 and the Nets are 50-2.")]
        v = verify_node({"messages": msgs, "revisions": 0})["verification"]
        real = json.loads(tool_out)["games"][0]
        msgs[1] = AIMessage(f"## Market context\nGet-in is ${real['get_in_price']} vs {real['opponent_record']}.")
        v2 = verify_node({"messages": msgs, "revisions": 0})["verification"]
        return (not v["passed"] and set(v["ungrounded"]) == {"$9,999", "50-2"} and v2["passed"],
                f'fabricated figures flagged: {v["ungrounded"]}; real figures pass: {v2["passed"]}')

    for name, fn in [("verifier flags fabricated numbers", verifier_catches_fabrication),
                     ("nets home games priced", nets_games), ("liberty 2027 games", liberty_games),
                     ("unknown team handled", bad_team), ("weekend filter", weekend_filter),
                     ("demand model fit", model_fit), ("CRM lookup", accounts),
                     ("calculator safety", calc), ("attendance sane", attendance)]:
        check(name, fn)
    return cases


def agent_tests(briefs):
    import re
    out = []
    for r in briefs:
        acc, b = r["account_id"], r["brief"]
        tools_used = {c["name"] for e in r["trace"] for c in e.get("tool_calls", [])}
        exp = EXPECT.get(acc, {"must": [], "why": ""})
        rel = [p for p in exp["must"] if not re.search(p, b, re.I)]
        checks = {
            "grounded (verifier pass)": r["verification"].get("passed", False),
            "no tool errors": r["tool_errors"] == 0,
            "looked up account": "get_account" in tools_used,
            "pulled live prices": "list_home_games" in tools_used,
            "all 5 sections": all(s.lower() in b.lower() for s in SECTIONS),
            "client-specific facts": not rel,
            "no em dashes": "—" not in b,
            "cheat sheet grounded": r.get("cheatsheet", {}).get("_check", {}).get("passed", False),
        }
        out.append({"account_id": acc, "why": exp["why"], "checks": checks,
                    "score": round(sum(checks.values()) / len(checks), 2),
                    "missing": rel, "revisions": r["verification"].get("revision"),
                    "seconds": r["seconds"], "tool_calls": r["tool_calls"],
                    "tokens": r["tokens_in"] + r["tokens_out"]})
    return out


if __name__ == "__main__":
    report = {"tool_tests": tool_tests()}
    briefs_path = ROOT / "docs" / "data" / "briefs.json"
    if "--tools" not in sys.argv and briefs_path.exists():
        report["agent_tests"] = agent_tests(json.loads(briefs_path.read_text()))
    (ROOT / "docs" / "data" / "evals.json").parent.mkdir(parents=True, exist_ok=True)
    (ROOT / "docs" / "data" / "evals.json").write_text(json.dumps(report, indent=2))
    for c in report["tool_tests"]:
        print(("PASS " if c["passed"] else "FAIL ") + c["test"] + " | " + c["detail"])
    for a in report.get("agent_tests", []):
        print(f'{a["account_id"]} score {a["score"]}', {k: v for k, v in a["checks"].items() if not v})
