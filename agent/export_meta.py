"""Export the agent's real configuration for the dashboard (docs/data/agent.json).

Everything the Architecture panel shows is read from the code here, so the
page can't drift from what actually runs.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "agent"))

import graph  # noqa: E402
from tools import TOOLS  # noqa: E402


def export(out: Path = ROOT / "docs" / "data" / "agent.json") -> dict:
    g = graph.build_graph().get_graph()
    meta = {
        "model": graph.os.getenv("MODEL", "claude-sonnet-5-5"),
        "provider_switch": "MODEL_PROVIDER=bedrock -> ChatBedrockConverse(BEDROCK_MODEL_ID)",
        "judge_model": graph.JUDGE_MODEL,
        "max_revisions": graph.MAX_REVISIONS,
        "tool_budget": graph.TOOL_BUDGET,
        "recursion_limit": graph.RECURSION_LIMIT,
        "retry": {"max_attempts": graph.RETRY.max_attempts, "initial_interval": graph.RETRY.initial_interval,
                  "backoff_factor": graph.RETRY.backoff_factor, "nodes": ["agent", "judge", "cheatsheet"]},
        "nodes": [n for n in g.nodes if n not in ("__start__", "__end__")],
        "edges": [{"from": e.source, "to": e.target, "conditional": e.conditional} for e in g.edges],
        "system_prompt": graph.SYSTEM,
        "cheatsheet_prompt": graph.CHEAT_PROMPT,
        "cheatsheet_schema": graph.CheatSheet.model_json_schema(),
        "judge_prompt": graph.JUDGE_PROMPT,
        "judge_schema": graph.Judgement.model_json_schema(),
        "verifier_pattern": graph._FIG.pattern,
        "tools": [{"name": t.name, "description": t.description,
                   "args": list(t.args.keys())} for t in TOOLS],
    }
    out.write_text(json.dumps(meta, indent=2))
    return meta


if __name__ == "__main__":
    m = export()
    print(len(m["nodes"]), "nodes,", len(m["edges"]), "edges,", len(m["tools"]), "tools")
