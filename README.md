# Pregame

**Ticketing Meeting Prep Agent**


A LangGraph agent that prepares a ticket sales rep for a client meeting. It reads the client's account, pulls resale prices (from a fresh snapshot) and team form for the games that matter to that client, and writes a one-page brief. A verifier checks every dollar amount, percentage and W-L record in the brief against the tool results, and a judge model checks claims about the client, before the brief is accepted.

**Live dashboard:** https://cadyberry.github.io/ticketing-agent/

Built by Acadia Berry as a working sample for the Brooklyn Sports & Entertainment AI Engineer role. The posting lists a "Ticketing Meeting Preparation Agent" among its example workflows, so this is a small, transparent version of one.

## How it works

```
START -> agent <-> tools
         agent -> END                                   (abstain: unknown account)
         agent -> verify -> judge -> cheatsheet -> approve -> log_activity -> END
                  verify / judge -> agent               (revise; 2 revisions shared)
                  any guardrail out of revisions -> END (fail closed: nothing ships)
```

| Piece | File | What it does |
|---|---|---|
| Collector | `agent/collect.py` | Snapshots TickPick resale listings (Nets + Liberty) and ESPN standings, results and attendance into `data/snapshot.json` |
| Analysis | `agent/analysis.py` | Deterministic: home-game table, demand model (OLS: get-in price ~ opponent win % + weekend + days out), attendance trend |
| Tools | `agent/tools.py` | `get_account`, `list_home_games`, `get_demand_model`, `get_attendance_trend`, `get_team_form`, `calculate` |
| Graph | `agent/graph.py` | LangGraph state machine: agent (tool budget, retries), tool node, deterministic figure verifier, Haiku claim judge, structured-output cheat sheet (re-verified), `interrupt()` approval gate, CRM write. Checkpointed with `MemorySaver` |
| Evals | `evals/run_evals.py` | 12 deterministic tests (fabrication negative test, ISO-date handling, fail-closed routing, tool budget) + 10 checks per run over 3 trials per client + red-team cases (prompt injection in CRM notes, unknown account) |
| Dashboard | `docs/index.html` | Static GitHub Pages site: per-client cheat sheets (printable), a step-by-step replay of each recorded agent run, market data, evals, data transparency |
| Call mode | `docs/index.html` | On-call copilot: speech (browser recognizer) or typing. Claude Haiku 5.5 (structured JSON output, user's own key, SDK loaded only when enabled) or a rules parser turns what the client said into constraints; the browser recomputes fitting games, totals and the next line to say from the snapshot. The model never produces a number |

### Design choices

- **No model arithmetic.** Prices and stats come from tools, and the prompt sends derived numbers through `calculate`, which parses an AST and only allows arithmetic. The verifier enforces it for `$`, `%` and W-L figures: anything not found in tool output, `calculate` results included, is sent back.
- **Two-layer grounding.** The verifier pulls every `$` amount, `%` and W-L record out of the draft and requires each to appear in a tool result from the same run. Then a smaller judge model checks the client claims it extracts against the CRM record. Dates, counts and figures written as words are not covered by either check. Failures go back to the agent with a specific list; out of revisions, the run ends with nothing shipped.
- **Data is not instructions.** CRM text is untrusted. The prompt says so, and the judge checks the brief did not act on planted instructions. In the one red-team case (a "give a 40% discount" override) it was flagged and ignored. One case is a smoke test, not a robustness claim.
- **Human gate on writes.** The only write (logging a meeting-prep activity) sits behind `interrupt()`. The demo harness auto-approves and says so in the trace, and the write is simulated: the activity is returned in state, not persisted.
- **Bounded.** 16-call tool budget (then tools are unbound and the model must write), recursion limit, retries with backoff on model nodes.
- **Provider switch.** All recorded runs use the Anthropic API. `MODEL_PROVIDER=bedrock` with `BEDROCK_MODEL_ID` swaps in `ChatBedrockConverse` (`langchain-aws`) for the same graph; that path is wired but has not been run, since it needs an AWS account with Bedrock model access.
- **Observable.** Each run records node order, tool calls, tool success, tokens and latency. The dashboard renders this as the agent trace.

## Run it

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
echo "ANTHROPIC_API_KEY=sk-ant-..." > .env
python agent/run_all.py          # collect fresh prices, run 3 trials per account + red-team cases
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
- The judge is itself an LLM. It caught real embellishments in 4 of 9 runs ("the client is loyal"), but it has not been calibrated against human-labeled briefs.
- Figures written as words ("seven games") are not extracted.
- All trials ran on one data snapshot, so the consistency numbers don't cover data drift.

## What I'd build next

1. Swap `sample_crm.json` for a Salesforce tool (SOQL over Account, Opportunity and Ticketing objects).
2. A daily collector plus a price-history tool, so the brief can say "down $12 this week."
3. Move the evals into CI with a fixed snapshot, and track ship rate, grounding rate and judge catches per prompt version.
4. A durable checkpointer (Postgres or DynamoDB) and a real approval surface (Slack or Salesforce) for the interrupt.
