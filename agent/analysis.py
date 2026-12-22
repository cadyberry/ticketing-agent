"""Deterministic analysis over a snapshot.

The LLM never computes numbers. Everything it can quote comes from here,
which is what makes the brief checkable by the verifier.
"""
from __future__ import annotations

from datetime import date, datetime
from statistics import mean, median

US_HOLIDAY_WINDOWS = {  # dates where demand historically shifts
    "12-25", "12-26", "12-31", "01-01", "01-18", "02-15",
}


# TickPick and ESPN spell a few teams differently
NAME_ALIASES = {"Los Angeles Clippers": "LA Clippers"}


def _opponent(listing: dict, own: str) -> str:
    others = [t for t in listing["teams"] if t != own]
    if others:
        return others[0]
    # Fallback: parse "A vs. B" from the event name
    parts = [p.strip() for p in listing["name"].replace("Vs.", "vs.").split("vs.")]
    return parts[-1] if parts[-1] != own else parts[0]


def ols(xs: list[list[float]], ys: list[float]) -> tuple[list[float], float]:
    """Least squares with intercept via normal equations (no numpy needed).

    Returns (coefficients incl. intercept first, r_squared)."""
    X = [[1.0] + row for row in xs]
    k = len(X[0])
    xtx = [[sum(r[i] * r[j] for r in X) for j in range(k)] for i in range(k)]
    xty = [sum(r[i] * y for r, y in zip(X, ys)) for i in range(k)]
    # Gauss-Jordan solve
    m = [row[:] + [v] for row, v in zip(xtx, xty)]
    for c in range(k):
        p = max(range(c, k), key=lambda r: abs(m[r][c]))
        m[c], m[p] = m[p], m[c]
        if abs(m[c][c]) < 1e-12:
            return [0.0] * k, 0.0
        piv = m[c][c]
        m[c] = [v / piv for v in m[c]]
        for r in range(k):
            if r != c:
                f = m[r][c]
                m[r] = [a - f * b for a, b in zip(m[r], m[c])]
    beta = [m[i][k] for i in range(k)]
    preds = [sum(b * v for b, v in zip(beta, row)) for row in X]
    ybar = mean(ys)
    ss_tot = sum((y - ybar) ** 2 for y in ys) or 1e-9
    ss_res = sum((y - p) ** 2 for y, p in zip(ys, preds))
    return beta, round(1 - ss_res / ss_tot, 3)


def home_games(snap: dict, team: str = "nets") -> list[dict]:
    own = "Brooklyn Nets" if team == "nets" else "New York Liberty"
    table = snap["nba_standings"] if team == "nets" else snap["wnba_standings_2026"]
    today = datetime.fromisoformat(snap["collected_at"]).date()
    games = []
    for l in snap["listings"]:
        if l["team"] != team or not l["home"] or l["get_in_price"] is None:
            continue
        opp = _opponent(l, own)
        rec = table.get(NAME_ALIASES.get(opp, opp))
        d = date.fromisoformat(l["start"][:10])
        games.append({
            "id": f'{team}-{l["start"][:10]}-{opp.split()[-1].lower()}',
            "team": team,
            "date": l["start"][:10],
            "tipoff": l["start"][11:16],
            "weekday": d.strftime("%a"),
            "weekend": d.weekday() >= 4,  # Fri/Sat/Sun
            "holiday_window": d.strftime("%m-%d") in US_HOLIDAY_WINDOWS,
            "days_out": (d - today).days,
            "opponent": opp,
            "opponent_record": rec["record"] if rec else "no prior record (expansion)",
            "opponent_win_pct": rec["win_pct"] if rec else None,
            "opponent_rank": rec["league_rank"] if rec else None,
            "get_in_price": l["get_in_price"],
            "top_price": l["top_price"],
            "source_url": l["url"],
        })
    games.sort(key=lambda g: g["date"])
    return games


def demand_model(games: list[dict]) -> dict:
    """Get-in price ~ opponent win pct + weekend + days out.

    Residuals become the demand signal: a game priced well above what its
    opponent and slot predict is running hot; well below is soft."""
    fit = [g for g in games if g["opponent_win_pct"] is not None]
    if len(fit) < 5:
        return {"n": len(fit), "note": "too few games to fit"}
    xs = [[g["opponent_win_pct"], float(g["weekend"]), float(g["days_out"])] for g in fit]
    ys = [float(g["get_in_price"]) for g in fit]
    beta, r2 = ols(xs, ys)
    for g, x, y in zip(fit, xs, ys):
        pred = beta[0] + sum(b * v for b, v in zip(beta[1:], x))
        g["predicted_get_in"] = round(pred, 2)
        g["residual"] = round(y - pred, 2)
        g["signal"] = "hot" if y > pred * 1.25 else "soft" if y < pred * 0.8 else "normal"
    return {
        "n": len(fit),
        "r_squared": r2,
        "intercept": round(beta[0], 2),
        "per_10pct_opp_win": round(beta[1] / 10, 2),
        "weekend_premium": round(beta[2], 2),
        "per_day_out": round(beta[3], 2),
        "formula": "get_in_price ~ opponent_win_pct + weekend + days_out",
    }


def attendance_trend(snap: dict, last_n: int = 10) -> dict:
    home = [r for r in snap["nets_results"] if r["home"] and r.get("attendance")]
    recent = home[-last_n:]
    if not recent:
        return {}
    capacity = 17732  # Barclays Center basketball capacity
    return {
        "games": len(recent),
        "avg_attendance": round(mean(r["attendance"] for r in recent)),
        "median_attendance": round(median(r["attendance"] for r in recent)),
        "avg_pct_capacity": round(100 * mean(r["attendance"] for r in recent) / capacity, 1),
        "lowest": min(recent, key=lambda r: r["attendance"]),
        "highest": max(recent, key=lambda r: r["attendance"]),
        "season_home_games": len(home),
        "capacity": capacity,
    }


def build(snap: dict) -> dict:
    nets = home_games(snap, "nets")
    model = demand_model(nets)
    liberty = home_games(snap, "liberty")
    nets_rec = snap["nba_standings"].get("Brooklyn Nets", {})
    recent = snap["nets_results"][-10:]
    return {
        "collected_at": snap["collected_at"],
        "nets_record": nets_rec.get("record"),
        "nets_streak": nets_rec.get("streak"),
        "nets_last10": f'{sum(r["result"] == "W" for r in recent)}-{sum(r["result"] == "L" for r in recent)}',
        "nets_home_games": nets,
        "demand_model": model,
        "attendance": attendance_trend(snap),
        "liberty_home_games": liberty,
        "liberty_2026": snap["wnba_standings_2026"].get("New York Liberty"),
        "nets_results": snap["nets_results"],
    }
