"""Data collection: real, public sources only.

- TickPick team pages: schema.org SportsEvent JSON-LD with the live resale
  get-in price (lowPrice) and top listing (highPrice) for every listed game.
- ESPN public site API: NBA and WNBA standings, Nets schedule with results
  and attendance.

Collection rules (see "Data provenance" on the dashboard):
- Identifies itself honestly in the User-Agent, with a link to this repo.
- Checks robots.txt before every TickPick request and skips disallowed paths.
- Reads only two public team pages and their schema.org structured data,
  the same data TickPick publishes for search engines. No logins, no
  per-listing or seller data, no personal data of any kind.
- One request per source per run, with a pause between requests.

Every function returns plain dicts so the agent's tools and the static
dashboard read the same snapshot.
"""
from __future__ import annotations

import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

UA = "ticketing-agent/0.1 (portfolio demo; +https://github.com/cadyberry/ticketing-agent)"
PAUSE_S = 2  # politeness delay between requests
ESPN = "https://site.api.espn.com/apis"
TICKPICK = {
    "nets": "https://www.tickpick.com/nba/brooklyn-nets-tickets/",
    "liberty": "https://www.tickpick.com/wnba/new-york-liberty-tickets/",
}
HOME_VENUE = "Barclays Center"


_robots: dict[str, list[tuple[str, str]]] = {}
LOG: list[dict] = []  # every request made this run, saved into the snapshot
ROBOTS_STATUS: dict[str, str] = {}


def _robots_rules(host: str) -> list[tuple[str, str]]:
    """(directive, pattern) pairs that apply to User-agent: * on this host.
    Fetched with our own User-Agent (Python's robotparser uses its default
    one, which some sites 403, and it does not support * and $ wildcards)."""
    if host not in _robots:
        rules, applies = [], False
        try:
            rr = requests.get(host + "/robots.txt", headers={"User-Agent": UA}, timeout=15)
            txt = rr.text if rr.ok else ""
            ROBOTS_STATUS[host] = (f"{len(txt.splitlines())}-line robots.txt, path allowed" if rr.ok
                                   else f"no robots.txt served (HTTP {rr.status_code})")
        except requests.RequestException:
            txt = ""
            ROBOTS_STATUS[host] = "robots.txt unreachable"
        for line in txt.splitlines():
            line = line.split("#", 1)[0].strip()
            if ":" not in line:
                continue
            k, v = (x.strip() for x in line.split(":", 1))
            if k.lower() == "user-agent":
                applies = v == "*"
            elif applies and k.lower() in ("allow", "disallow") and v:
                rules.append((k.lower(), v))
        _robots[host] = rules
    return _robots[host]


def allowed(url: str) -> bool:
    """Google-style robots matching: longest matching rule wins, Allow wins ties."""
    host = "/".join(url.split("/")[:3])
    path = "/" + url.split("/", 3)[3] if url.count("/") >= 3 else "/"
    best = ("allow", "")
    for kind, pat in _robots_rules(host):
        rx = "^" + re.escape(pat).replace(r"\*", ".*").replace(r"\$", "$")
        if re.match(rx, path) and (len(pat) > len(best[1]) or
                                   (len(pat) == len(best[1]) and kind == "allow")):
            best = (kind, pat)
    return best[0] == "allow"


def _get(url: str, check_robots: bool = True, **kw) -> requests.Response:
    if check_robots and not allowed(url):
        raise PermissionError(f"robots.txt disallows {url}")
    time.sleep(PAUSE_S)
    r = requests.get(url, headers={"User-Agent": UA}, timeout=30, **kw)
    LOG.append({"url": r.url, "status": r.status_code,
                "at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "robots_checked": check_robots,
                "robots": ROBOTS_STATUS.get("/".join(url.split("/")[:3]), "not checked")})
    r.raise_for_status()
    return r


def tickpick_events(team: str) -> list[dict]:
    """Parse every SportsEvent block on a TickPick team page."""
    html = _get(TICKPICK[team]).text
    out = []
    for block in re.findall(r'<script type="application/ld\+json">(.*?)</script>', html, re.S):
        try:
            d = json.loads(block)
        except json.JSONDecodeError:
            continue
        if d.get("@type") != "SportsEvent":
            continue
        offers = d.get("offers") or {}
        teams = [p.get("name") for p in d.get("performer", []) if p.get("@type") == "SportsTeam"]
        venue = (d.get("location") or {}).get("name", "")
        out.append({
            "team": team,
            "name": d["name"],
            "start": d["startDate"],
            "venue": venue,
            "home": venue == HOME_VENUE,
            "teams": teams,
            "get_in_price": offers.get("lowPrice"),
            "top_price": offers.get("highPrice"),
            "url": d.get("url"),
        })
    return out


def standings(league: str, season: int | None = None) -> dict[str, dict]:
    """Team name -> record, win pct, league rank (1 = best)."""
    url = f"{ESPN}/v2/sports/basketball/{league}/standings"
    params = {"season": season} if season else None
    data = _get(url, params=params).json()
    rows = []
    for conf in data["children"]:
        for e in conf["standings"]["entries"]:
            s = {x["name"]: x for x in e["stats"]}
            wins, losses = int(s["wins"]["value"]), int(s["losses"]["value"])
            rows.append({
                "team": e["team"]["displayName"],
                "conference": conf["name"],
                "record": f"{wins}-{losses}",
                "win_pct": round(wins / max(wins + losses, 1), 3),
                "streak": s.get("streak", {}).get("displayValue"),
            })
    rows.sort(key=lambda r: -r["win_pct"])
    for i, r in enumerate(rows, 1):
        r["league_rank"] = i
    return {r["team"]: r for r in rows}


def nets_results() -> list[dict]:
    """Completed Nets games this season with score and home attendance."""
    data = _get(f"{ESPN}/site/v2/sports/basketball/nba/teams/bkn/schedule").json()
    out = []
    for ev in data["events"]:
        comp = ev["competitions"][0]
        if comp["status"]["type"]["name"] != "STATUS_FINAL":
            continue
        sides = {c["homeAway"]: c for c in comp["competitors"]}
        home = sides["home"]["team"]["abbreviation"] == "BKN"
        nets = sides["home" if home else "away"]
        opp = sides["away" if home else "home"]
        out.append({
            "date": ev["date"][:10],
            "home": home,
            "opponent": opp["team"]["displayName"],
            "result": "W" if nets.get("winner") else "L",
            "score": f'{int(float(nets["score"]["value"]))}-{int(float(opp["score"]["value"]))}',
            "attendance": comp.get("attendance"),
        })
    return out


def snapshot(out_dir: Path) -> dict:
    """Collect everything once and write data/snapshot.json."""
    snap = {
        "collected_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "nba_standings": standings("nba"),
        "wnba_standings_2026": standings("wnba", 2026),
        "nets_results": nets_results(),
        "listings": tickpick_events("nets") + tickpick_events("liberty"),
    }
    snap["provenance"] = {
        "user_agent": UA,
        "requests": LOG,
        "sources": {
            "listings": "TickPick public team pages, schema.org SportsEvent/AggregateOffer JSON-LD "
                        "(fields used: name, startDate, location.name, offers.lowPrice, offers.highPrice, url)",
            "nba_standings": "ESPN public site API /apis/v2/sports/basketball/nba/standings",
            "wnba_standings_2026": "ESPN public site API /apis/v2/sports/basketball/wnba/standings?season=2026",
            "nets_results": "ESPN public site API /apis/site/v2/sports/basketball/nba/teams/bkn/schedule",
        },
        "personal_data_collected": False,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "snapshot.json").write_text(json.dumps(snap, indent=2))
    return snap


if __name__ == "__main__":
    s = snapshot(Path(__file__).resolve().parent.parent / "data")
    home = [l for l in s["listings"] if l["home"]]
    print(f'{len(s["listings"])} listed games, {len(home)} at Barclays, '
          f'{len(s["nets_results"])} Nets results')
