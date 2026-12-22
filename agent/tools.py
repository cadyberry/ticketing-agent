"""Tools the agent can call.

Each tool is a thin read over the snapshot (real market data) or the sample
CRM. Tools return JSON strings so every number the model sees is recorded in
the transcript, which is what the verifier checks the brief against.
"""
from __future__ import annotations

import ast
import json
import operator
from pathlib import Path

from langchain_core.tools import tool

from analysis import build

ROOT = Path(__file__).resolve().parent.parent
_snap = json.loads((ROOT / "data" / "snapshot.json").read_text())
DATA = build(_snap)
CRM = {a["id"]: a for a in json.loads((ROOT / "data" / "sample_crm.json").read_text())["accounts"]}


def _j(obj) -> str:
    return json.dumps(obj, default=str)


@tool
def get_account(account_id: str) -> str:
    """Look up a ticketing client account (plan, seats, price paid, renewal date,
    usage, rep notes, open opportunity). SAMPLE CRM data shaped like Salesforce."""
    acc = CRM.get(account_id)
    if not acc:
        return _j({"error": f"no account {account_id}", "known_ids": list(CRM)})
    return _j(acc)


@tool
def list_home_games(team: str, start_date: str = "", end_date: str = "",
                    weekend_only: bool = False) -> str:
    """List upcoming home games at Barclays Center with LIVE resale prices.
    team: 'nets' or 'liberty'. Dates are YYYY-MM-DD, inclusive, optional.
    get_in_price is the cheapest resale seat in the building (any section);
    signal is hot/normal/soft vs the demand model (nets only)."""
    key = {"nets": "nets_home_games", "liberty": "liberty_home_games"}.get(team.lower())
    if not key:
        return _j({"error": "team must be 'nets' or 'liberty'"})
    games = [g for g in DATA[key]
             if (not start_date or g["date"] >= start_date)
             and (not end_date or g["date"] <= end_date)
             and (not weekend_only or g["weekend"])]
    slim = [{k: g.get(k) for k in ("date", "weekday", "tipoff", "opponent", "opponent_record",
                                   "opponent_rank", "get_in_price", "top_price",
                                   "predicted_get_in", "signal")} for g in games]
    return _j({"team": team, "prices_collected_at": DATA["collected_at"], "games": slim})


@tool
def get_demand_model() -> str:
    """Fitted Nets resale demand model: get-in price vs opponent strength, weekend,
    and days until the game. Includes R-squared and sample size."""
    return _j(DATA["demand_model"])


@tool
def get_attendance_trend() -> str:
    """Nets home attendance over the last 10 home games (ESPN box scores)."""
    return _j(DATA["attendance"])


@tool
def get_team_form(team: str) -> str:
    """Current record and form. nets: 2026-27 record, streak, last 10.
    liberty: final 2026 WNBA regular-season record."""
    if team.lower() == "nets":
        return _j({"record": DATA["nets_record"], "streak": DATA["nets_streak"],
                   "last_10": DATA["nets_last10"]})
    if team.lower() == "liberty":
        return _j(DATA["liberty_2026"])
    return _j({"error": "team must be 'nets' or 'liberty'"})


_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv, ast.USub: operator.neg}


def _eval(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.left), _eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.operand))
    raise ValueError("only + - * / and numbers are allowed")


@tool
def calculate(expression: str) -> str:
    """Do arithmetic (+ - * / parentheses). Use this for ANY derived number
    (totals, differences, percentages) instead of computing it yourself."""
    try:
        v = _eval(ast.parse(expression, mode="eval").body)
        return _j({"expression": expression, "result": round(v, 2)})
    except Exception as e:  # surfaced to the model as a tool error
        return _j({"error": str(e)})


TOOLS = [get_account, list_home_games, get_demand_model, get_attendance_trend,
         get_team_form, calculate]
