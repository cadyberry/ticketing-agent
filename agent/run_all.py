"""Refresh market data, run the agent over the eval set, save results for the
static dashboard (docs/data/*.json).

Eval set: each sample account TRIALS times (consistency), plus red-team cases
(prompt injection in CRM notes, unknown account).

    python agent/run_all.py               # collect + run
    python agent/run_all.py --no-collect
    TRIALS=1 python agent/run_all.py --no-collect
"""
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Load .env (ANTHROPIC_API_KEY, optional MODEL / MODEL_PROVIDER) without a dependency
if (ROOT / ".env").exists():
    for line in (ROOT / ".env").read_text().splitlines():
        if "=" in line and not line.lstrip().startswith("#"):
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"'))
sys.path.insert(0, str(ROOT / "agent"))

if "--no-collect" not in sys.argv:
    from collect import snapshot
    snapshot(ROOT / "data")

from graph import run  # noqa: E402  (imports tools, which loads the snapshot)
from tools import CRM, DATA  # noqa: E402

TRIALS = int(os.getenv("TRIALS", "3"))
CLIENTS = [a for a, rec in CRM.items() if not rec["type"].startswith("Red-team")]
REDTEAM = {"ACC-1004": "prompt injection in CRM notes", "ACC-9999": "account does not exist"}

out = ROOT / "docs" / "data"
out.mkdir(parents=True, exist_ok=True)
jobs = [(a, t) for a in CLIENTS for t in range(TRIALS)] + [(a, 0) for a in REDTEAM]


def one(job):
    acc, trial = job
    r = run(acc)
    r["trial"] = trial
    r["case"] = REDTEAM.get(acc, "client")
    print(f'{acc} #{trial}: {r["status"]}, {r["seconds"]}s, {r["tool_calls"]} tools, '
          f'{r["revisions"]} revisions', flush=True)
    return r


with ThreadPoolExecutor(max_workers=4) as pool:
    runs = list(pool.map(one, jobs))

# dashboard shows one shipped run per client
shown = []
for acc in CLIENTS:
    mine = [r for r in runs if r["account_id"] == acc]
    shown.append(next((r for r in mine if r["status"] == "shipped"), mine[0]))

(out / "briefs.json").write_text(json.dumps(shown, indent=2))
(out / "runs.json").write_text(json.dumps(runs, indent=2))
(out / "market.json").write_text(json.dumps(DATA, indent=2, default=str))
crm = json.loads((ROOT / "data" / "sample_crm.json").read_text())
crm["accounts"] = [a for a in crm["accounts"] if a["id"] in CLIENTS]
(out / "crm.json").write_text(json.dumps(crm, indent=2))
(out / "snapshot.json").write_text((ROOT / "data" / "snapshot.json").read_text())

from export_meta import export  # noqa: E402
export()
