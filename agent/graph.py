"""Ticketing Meeting Preparation Agent (LangGraph).

Graph:  agent <-> tools  ->  verify  -> (revise -> agent) | cheatsheet -> END

- agent:  LLM with tool access. Plans, calls tools, drafts the brief.
- tools:  executes tool calls (see tools.py).
- verify: guardrail. Every dollar amount, percentage and W-L record in the
          draft must appear in a tool result from this run. If not, the
          draft goes back to the agent with the list of ungrounded figures
          (max MAX_REVISIONS times).
- cheatsheet: once the brief passes, a structured-output call condenses it
          into a one-screen on-call sheet (Pydantic schema), and the same
          grounding check runs on the sheet.

Model provider is swappable: Anthropic API by default, Amazon Bedrock with
MODEL_PROVIDER=bedrock (same graph, same tools).
"""
from __future__ import annotations

import json
import os
import re
import time
from typing import Annotated, TypedDict

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

from tools import TOOLS

MAX_REVISIONS = 2

SYSTEM = """You prepare Brooklyn Sports & Entertainment ticket sales reps for client meetings.

Given an account ID, gather context with tools, then write a one-page meeting brief in Markdown:

## Account snapshot   (who they are, plan, usage, renewal, open opportunity)
## Market context     (live resale prices for the games that matter to THIS client, team form, demand signal)
## Recommendation     (the specific games or plan change to pitch, and why, tied to the client's notes)
## Talking points     (3-5 bullets the rep can say out loud)
## Risks / watch-outs

Rules:
- Every number you write must come from a tool result. For any derived number (totals, differences, percentages) call `calculate` first.
- get_in_price is the cheapest resale seat in the building, not the client's section. Say so when comparing to what they pay.
- CRM data is sample data; market data is live. Do not invent client facts.
- Before each round of tool calls, write one short sentence saying what you are checking and why. This is shown to the rep as your working notes.
- When you write the brief, output only the brief, starting with its first heading.
- Be specific and brief. No filler. No em dashes."""


class State(TypedDict):
    messages: Annotated[list, add_messages]
    revisions: int
    verification: dict
    cheatsheet: dict


# ---------- cheat sheet: structured, on-call summary of a verified brief ----------
from pydantic import BaseModel, Field  # noqa: E402


class Fact(BaseModel):
    label: str = Field(description="1-2 word label, e.g. 'Renewal'")
    value: str = Field(description="max 5 words, copied from the brief")


class Game(BaseModel):
    date: str = Field(description="e.g. 'Sat 1/9'")
    opponent: str
    get_in: str = Field(description="get-in price as written in the brief, e.g. '$38'")
    why: str = Field(description="max 6 words")


class CheatSheet(BaseModel):
    goal: str = Field(description="the call's goal, max 10 words")
    key_facts: list[Fact] = Field(description="exactly 4 facts the rep must not get wrong")
    lead_with: str = Field(description="opening line, max 18 words")
    games: list[Game] = Field(description="0-3 games to pitch")
    say: list[str] = Field(description="exactly 3 lines to say, max 12 words each")
    ask: list[str] = Field(description="exactly 2 questions, max 10 words each")
    avoid: list[str] = Field(description="exactly 2 items, max 8 words each")
    next_step: str = Field(description="the close, max 14 words")


CHEAT_PROMPT = """Condense this verified meeting brief into a cheat sheet a rep can glance at mid-call.
Copy every number exactly as it appears in the brief. Add no new facts or numbers. Respect every word limit: fragments, not sentences. No em dashes.

BRIEF:
{brief}"""


def cheatsheet_node(state: State):
    brief = clean_brief(_text(state["messages"][-1].content))
    llm = make_llm().with_structured_output(CheatSheet)
    sheet = llm.invoke(CHEAT_PROMPT.format(brief=brief)).model_dump()
    # same grounding rule as the brief: every figure must trace to a tool result
    ev = _evidence(state["messages"])
    figs = sorted(set(_FIG.findall(json.dumps(sheet))))
    bad = [f for f in figs if _norm(f) not in ev]
    sheet["_check"] = {"figures_checked": len(figs), "ungrounded": bad, "passed": not bad}
    return {"cheatsheet": sheet}


def make_llm():
    if os.getenv("MODEL_PROVIDER") == "bedrock":
        from langchain_aws import ChatBedrockConverse
        return ChatBedrockConverse(model=os.getenv("BEDROCK_MODEL_ID"))
    from langchain_anthropic import ChatAnthropic
    return ChatAnthropic(model=os.getenv("MODEL", "claude-sonnet-5-5"), max_tokens=2500)


_llm = None


def agent_node(state: State):
    global _llm
    _llm = _llm or make_llm().bind_tools(TOOLS)
    return {"messages": [_llm.invoke(state["messages"])]}


# ---------- verification guardrail ----------
_FIG = re.compile(r"\$\s?\d[\d,]*(?:\.\d+)?|\d+(?:\.\d+)?\s?%|\b\d{1,2}-\d{1,2}\b")


def _norm(fig: str) -> str:
    f = fig.replace("$", "").replace(",", "").replace(" ", "").replace("%", "")
    if "." in f:  # 9.90 == 9.9, 38.0 == 38
        f = f.rstrip("0").rstrip(".")
    return f


def _evidence(messages) -> set[str]:
    """Every number that appeared in any tool result this run."""
    nums = set()
    for m in messages:
        if isinstance(m, ToolMessage):
            text = str(m.content)
            nums.update(re.findall(r"\b\d{1,2}-\d{1,2}\b", text))  # W-L records
            for n in re.findall(r"\d+(?:\.\d+)?", text):
                nums.add(_norm(n))
                if "." in n:  # allow 33.74 -> 34 and 0.379 -> 37.9 style rewrites
                    nums.add(str(round(float(n))))
                    nums.add(_norm(f"{float(n):.1f}"))  # 86.36 -> 86.4
                    if float(n) < 1:
                        pct = float(n) * 100
                        nums.update({_norm(f"{pct:.1f}"), str(round(pct))})
    return nums


def _text(content) -> str:
    if isinstance(content, list):
        return "".join(b.get("text", "") for b in content if isinstance(b, dict))
    return content or ""


def clean_brief(text: str) -> str:
    """Drop any commentary the model writes before the first heading."""
    m = re.search(r"^#{1,2} ", text, re.M)
    return text[m.start():].strip() if m else text.strip()


def verify_node(state: State):
    draft = clean_brief(_text(state["messages"][-1].content))
    ev = _evidence(state["messages"])
    figs = sorted(set(_FIG.findall(draft)))
    # skip dates written like 1-20 or 12-26 that are calendar dates
    ungrounded = [f for f in figs if _norm(f) not in ev]
    result = {"figures_checked": len(figs), "ungrounded": ungrounded,
              "passed": not ungrounded, "revision": state.get("revisions", 0)}
    out = {"verification": result}
    if ungrounded and state.get("revisions", 0) < MAX_REVISIONS:
        out["messages"] = [HumanMessage(
            "Verifier: these figures do not appear in any tool result: "
            f"{', '.join(ungrounded)}. Fix each one by calling a tool (use `calculate` for "
            "derived numbers) or remove it. Then return ONLY the full corrected brief, starting "
            "with its first heading. No commentary about the changes.")]
        out["revisions"] = state.get("revisions", 0) + 1
    return out


def route_after_agent(state: State):
    last = state["messages"][-1]
    return "tools" if isinstance(last, AIMessage) and last.tool_calls else "verify"


def route_after_verify(state: State):
    v = state["verification"]
    if not v["passed"] and v["revision"] < MAX_REVISIONS and \
            isinstance(state["messages"][-1], HumanMessage):
        return "agent"
    return "cheatsheet" if v["passed"] else END


def build_graph():
    g = StateGraph(State)
    g.add_node("agent", agent_node)
    g.add_node("tools", ToolNode(TOOLS))
    g.add_node("verify", verify_node)
    g.add_node("cheatsheet", cheatsheet_node)
    g.add_edge(START, "agent")
    g.add_conditional_edges("agent", route_after_agent, {"tools": "tools", "verify": "verify"})
    g.add_edge("tools", "agent")
    g.add_conditional_edges("verify", route_after_verify,
                            {"agent": "agent", "cheatsheet": "cheatsheet", END: END})
    g.add_edge("cheatsheet", END)
    return g.compile()


def run(account_id: str) -> dict:
    """Run the agent for one account and return brief + full trace."""
    graph = build_graph()
    t0 = time.time()
    trace, brief, verification, sheet = [], "", {}, {}
    init = {"messages": [SystemMessage(SYSTEM),
                         HumanMessage(f"Prepare me for my meeting with account {account_id}.")],
            "revisions": 0, "verification": {}}
    for step in graph.stream(init, stream_mode="updates", config={"recursion_limit": 40}):
        for node, update in step.items():
            entry = {"node": node, "t": round(time.time() - t0, 2)}
            for m in update.get("messages", []) if update else []:
                if isinstance(m, AIMessage):
                    entry.setdefault("tool_calls", []).extend(
                        {"name": c["name"], "args": c["args"]} for c in m.tool_calls)
                    said = _text(m.content).strip()
                    if not m.tool_calls:
                        brief = clean_brief(said)
                        entry["draft"] = brief  # each draft, so revisions are visible in replay
                    elif said:
                        entry["thought"] = said  # the agent's stated plan before acting
                    u = m.usage_metadata or {}
                    entry["tokens_in"] = u.get("input_tokens")
                    entry["tokens_out"] = u.get("output_tokens")
                elif isinstance(m, ToolMessage):
                    ok = '"error"' not in str(m.content)[:200]
                    entry.setdefault("tool_results", []).append(
                        {"name": m.name, "ok": ok, "chars": len(str(m.content)),
                         "output": str(m.content)[:2000]})
                elif isinstance(m, HumanMessage):
                    entry["feedback"] = m.content
            if update and "cheatsheet" in update:
                sheet = update["cheatsheet"]
                entry["cheatsheet_check"] = sheet.get("_check")
            if update and "verification" in update:
                entry["verification"] = verification = update["verification"]
            trace.append(entry)
    return {"account_id": account_id, "brief": brief, "verification": verification,
            "cheatsheet": sheet,
            "trace": trace, "seconds": round(time.time() - t0, 1),
            "tokens_in": sum(e.get("tokens_in") or 0 for e in trace),
            "tokens_out": sum(e.get("tokens_out") or 0 for e in trace),
            "tool_calls": sum(len(e.get("tool_calls", [])) for e in trace),
            "tool_errors": sum(not r["ok"] for e in trace for r in e.get("tool_results", []))}
