"""Refresh market data, run the agent for every sample account, save results
for the static dashboard (docs/data/*.json).

    python agent/run_all.py            # collect + run
    python agent/run_all.py --no-collect
"""
import json
import os
import sys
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

out = ROOT / "docs" / "data"
out.mkdir(parents=True, exist_ok=True)
ids = [a for a in sys.argv[1:] if a.startswith("ACC-")] or list(CRM)
results = []
for acc in ids:
    r = run(acc)
    v = r["verification"]
    print(f'{acc}: {r["seconds"]}s, {r["tool_calls"]} tool calls, '
          f'verifier {"PASS" if v.get("passed") else "FAIL"} '
          f'({v.get("figures_checked")} figures, revisions {v.get("revision")})')
    results.append(r)

(out / "briefs.json").write_text(json.dumps(results, indent=2))
(out / "market.json").write_text(json.dumps(DATA, indent=2, default=str))
(out / "crm.json").write_text((ROOT / "data" / "sample_crm.json").read_text())
(out / "snapshot.json").write_text((ROOT / "data" / "snapshot.json").read_text())

from export_meta import export  # noqa: E402
export()
