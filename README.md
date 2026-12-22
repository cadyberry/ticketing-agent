# Pregame

**Ticketing Meeting Prep Agent**


A LangGraph agent that prepares a ticket sales rep for a client meeting. It reads the client's account, pulls live resale prices and team form for the games that matter to that client, and writes a one-page brief. A verifier checks every figure in the brief against the tool results before the brief is accepted.

**Live dashboard:** https://cadyberry.github.io/ticketing-agent/

Built by Acadia Berry as a working sample for the Brooklyn Sports & Entertainment AI Engineer role. The posting lists a "Ticketing Meeting Preparation Agent" among its example workflows, so this is a small, transparent version of one.

## How it works

```
START -> agent (LLM) <-> tools -> verify -> cheatsheet -> END
                                    |
                                    +-> ungrounded figures? back to agent (max 2 revisions)
```

| Piece | File | What it does |
|---|---|---|
| Collector | `agent/collect.py` | Snapshots TickPick resale listings (Nets + Liberty) and ESPN standings, results and attendance into `data/snapshot.json` |
| Analysis | `agent/analysis.py` | Deterministic: home-game table, demand model (OLS: get-in price ~ opponent win % + weekend + days out), attendance trend |
| Tools | `agent/tools.py` | `get_account`, `list_home_games`, `get_demand_model`, `get_attendance_trend`, `get_team_form`, `calculate` |
| Graph | `agent/graph.py` | LangGraph state machine: agent, tool node, grounding verifier, revision loop, then a structured-output cheat sheet node (Pydantic schema) that is grounding-checked too |
| Evals | `evals/run_evals.py` | 9 deterministic tests (including a negative test that the verifier flags fabricated numbers) + 7 checks per agent run (grounding, tool hygiene, client relevance, structure) |
| Dashboard | `docs/index.html` | Static GitHub Pages site: per-client cheat sheets (printable), a step-by-step replay of each recorded agent run, market data, evals, data transparency |

### Design choices

- **The LLM never does math.** Prices and stats come from tools, and derived numbers go through `calculate`, which parses an AST and only allows arithmetic.
- **Grounding guardrail.** The verifier pulls every `$` amount, `%` and W-L record out of the draft and requires each to appear in a tool result from the same run. Failures go back to the agent with a specific list of what to fix.
- **Provider-agnostic.** `MODEL_PROVIDER=bedrock` with `BEDROCK_MODEL_ID` runs the same graph on Amazon Bedrock through `langchain-aws`.
- **Observable.** Each run records node order, tool calls, tool success, tokens and latency. The dashboard renders this as the agent trace.

## Run it

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
echo "ANTHROPIC_API_KEY=sk-ant-..." > .env
python agent/run_all.py          # collect fresh prices, run all 3 accounts
python evals/run_evals.py        # score the runs
python -m http.server -d docs    # view at localhost:8000
```

## Data

- **Resale prices:** TickPick public event pages (schema.org `AggregateOffer`: `lowPrice` is the cheapest seat in the building, `highPrice` is the top listing).
- **Standings, results, attendance:** ESPN public site API.
- **Client accounts:** `data/sample_crm.json` is **sample data**: three fictional accounts shaped like Salesforce records. No real client data.

## Limitations

- Get-in price is building-wide, not section-level, so comparisons to a client's seat price are directional.
- The data is one snapshot of about 11 Nets home games. A daily collector (cron or Lambda writing to S3) would build a price-movement history and make the model meaningful.
- Expansion opponents with no prior record are left out of the model fit.
- The verifier can misread a date written "12-22" as a W-L record. It costs a revision but never lets a bad number through. Fix: treat month-day pairs from tool results as grounded.
- The verifier checks figures, not qualitative claims. One brief said a group's "first outing went well," which the CRM notes don't support. Next guardrail: an LLM-as-judge pass that compares client claims against the CRM record.

## What I'd build next

1. Swap `sample_crm.json` for a Salesforce tool (SOQL over Account, Opportunity and Ticketing objects).
2. A daily collector plus a price-history tool, so the brief can say "down $12 this week."
3. Move the evals into CI with a fixed snapshot, and track tool-call success and grounding rate per prompt version.
