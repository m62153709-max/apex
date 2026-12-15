"""Tennis plugin for `python -m apex.daily` (contract in research/PROTOCOL_PHASE2.md).

A forecast is made only for a singles match that ESPN's public scoreboard lists as not started, with a confirmed
start time (`timeValid`) and both players named, at a main-tour tournament found in the match history (by name or
host city, last 3 years; WTA 125 / Challenger events are outside the backtest and are skipped), between players with
at least MIN_PRIOR rated matches, a match in the last 180 days and a recorded rank and points. Otherwise nothing is
returned. p_home is the probability that the alphabetically first
player wins.

Model: logit_strong (the baseline of TEN-E11/E12; challenger logit_ss audited Rejected) for the winner; games from the validation-selected point-level model (TEN-E13/E14).
Settings are frozen in data/processed/tennis/phase2_config.json.

January 2027 needs: (1) TennisMyLife /data/2027.csv and 2027_wta.csv (picked up automatically when published);
(2) surfaces for new events (SURFACE below for events not in the history); (3) outcomes() below resolves finished matches
(apex.daily asks the plugin for sports apex.reconcile does not cover).
Only the site's public /data/ links are used; /api/ is robots-disallowed and never requested.
"""
import json
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

from apex import RAW, ROOT
from apex.data import fetch
from labs.tennis import common as C
from labs.tennis.download import TML_LIC, TMLW
from labs.tennis.phase2 import experiments as E
from labs.tennis.phase2 import model as P

ESPN = "https://site.api.espn.com/apis/site/v2/sports/tennis/{}/scoreboard?dates={}"
ESPN_LIC = "ESPN terms of use; facts only; not redistributed"
VERSION = "tennis-v2.1"
AUDITS = ROOT / "research" / "audits"
# Published components. The winner forecast is the strong baseline (logit_strong), NOT the audited-Rejected challenger
# logit_ss (TEN-E11/E12). The deciding-set component (TEN-E15/E16, Rejected) is not published.
WINNER_IDS = {"atp": "TEN-E11", "wta": "TEN-E12"}
TOTALS_IDS = {"atp": "TEN-E13", "wta": "TEN-E14"}
DECIDING_IDS = {"atp": "TEN-E15", "wta": "TEN-E16"}
HORIZON = timedelta(days=7)
MIN_PRIOR = 10
# New main-tour events absent from the history: {normalised ESPN name: surface}. Fill in when 2027 adds events.
SURFACE = {}
NOTES = []


def audit_status(eid):
    """Status from research/audits/<ID>.json read now; never hard-coded."""
    try:
        return str(json.loads((AUDITS / f"{eid}.json").read_text())["status"])
    except (OSError, ValueError, KeyError):
        return "no audit record"


def component_limitations(tour):
    w, g, d = WINNER_IDS[tour], TOTALS_IDS[tour], DECIDING_IDS[tour]
    return [f"Winner (p_home): the strong baseline logit_strong (tuned logistic on rank, points, age and margin Elo), "
            f"not the state-space challenger logit_ss. Challenger experiment {w} audit status: {audit_status(w)} "
            f"(did not beat this baseline by the pre-registered minimum); the baseline has no separate audit record.",
            f"Total games (total_games_*): experiment {g} audit status: {audit_status(g)}.",
            f"Deciding-set probability is not published (experiment {d} audit status: {audit_status(d)}).",
            "Total-games forecast assumes no retirement.", "Not betting advice."]


def stamp():
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H")


def latest(tour):
    """All seasons, using a freshly dated copy of the newest season files where the site serves them."""
    frames = []
    suffix = "" if tour == "atp" else "_wta"
    now = datetime.now(timezone.utc)
    for y in range(2000, now.year + 2):
        base = RAW / "tennis" / "tmlweb" / f"{tour}_{y}.csv"
        if y >= now.year:
            try:
                base = fetch(f"{TMLW}/{y}{suffix}.csv", f"refresh/{tour}_{y}_{stamp()}.csv", "tennis",
                             "stats.tennismylife.org (refresh)", TML_LIC)
            except Exception as e:
                held = sorted((RAW / "tennis" / "refresh").glob(f"{tour}_{y}_*.csv"))
                base = held[-1] if held else base
                if y <= now.year:
                    NOTES.append(f"refresh of {tour} {y} failed ({type(e).__name__}); used an older copy")
        if base.exists():
            frames.append(pd.read_csv(base, low_memory=False))
    return pd.concat(frames, ignore_index=True)


def clean(d):
    """Same filters as labs.tennis.common.load (kept identical; load() reads fixed file names)."""
    d = d[d["winner_name"].notna() & d["loser_name"].notna() & d["score"].notna()]
    d = d[~d["score"].astype(str).str.contains(r"W/O|Walk", case=False, regex=True)].copy()
    d["w"], d["l"] = d["winner_name"].map(C.norm), d["loser_name"].map(C.norm)
    d["date"] = pd.to_datetime(d["tourney_date"].astype(int).astype(str), format="%Y%m%d")
    d["rorder"] = d["round"].map(C.ROUND_ORDER).fillna(0).astype(int)
    d["surface"] = d["surface"].where(d["surface"].isin(C.SURFACES), "Hard")
    d["best_of"] = np.where(d["best_of"] == 5, 5, 3)
    d = d.drop_duplicates(["tourney_id", "date", "round", "w", "l", "score"])
    d = d.sort_values(["date", "rorder", "tourney_id", "match_num"], kind="stable")
    d["season"] = (d["date"] + pd.Timedelta(days=7)).dt.year
    return d[d.w != d.l].reset_index(drop=True)


def schedule(tour, now):
    span = f"{now:%Y%m%d}-{now + HORIZON:%Y%m%d}"
    path = fetch(ESPN.format(tour, span), f"schedule/{tour}_{span}_{stamp()}.json", "tennis",
                 "ESPN public scoreboard", ESPN_LIC)
    slug = "mens-singles" if tour == "atp" else "womens-singles"
    out = {}
    for ev in json.loads(path.read_text()).get("events", []):
        for grp in ev.get("groupings", []):
            if grp["grouping"].get("slug") != slug:
                continue
            for c in grp.get("competitions", []):
                names = [x.get("athlete", {}).get("displayName", "TBD") for x in c.get("competitors", [])]
                if c["status"]["type"]["state"] != "pre" or not c.get("timeValid") or len(names) != 2 \
                        or "TBD" in names:
                    continue
                start = datetime.fromisoformat(c["date"].replace("Z", "+00:00"))
                if not now + timedelta(minutes=10) < start <= now + HORIZON:
                    continue
                out[c["id"]] = {"id": c["id"], "start": start, "tournament": ev["name"], "names": names,
                                "round": c.get("round", {}).get("displayName", ""),
                                "city": c.get("venue", {}).get("fullName", "").split(",")[0], "major": bool(ev.get("major")),
                                "periods": c.get("format", {}).get("regulation", {}).get("periods", 3),
                                "url": ESPN.format(tour, span)}
    return sorted(out.values(), key=lambda m: m["start"])


def event_of(name, city, d):
    """(history tournament name, surface, source) for a main-tour event, else None."""
    recent = d[d.date >= d.date.max() - pd.Timedelta(days=3 * 365)]
    names = recent.tourney_name.map(C.norm)
    for key in (C.norm(name), C.norm(city)):
        hit = recent[names == key]
        if len(hit):
            return hit.tourney_name.iloc[-1], hit.surface.iloc[-1], "history"
    if C.norm(name) in SURFACE:
        return name, SURFACE[C.norm(name)], "assumption"
    return None


def player_info(d, p):
    w, l = d[d.w == p], d[d.l == p]
    n = len(w) + len(l)
    if not n:
        return None
    side = "winner" if (len(w) and (not len(l) or w.index[-1] > l.index[-1])) else "loser"
    r = (w if side == "winner" else l).iloc[-1]
    return {"n": n, "name": r[f"{side}_name"], "rank": r[f"{side}_rank"], "points": r[f"{side}_rank_points"],
            "age": r[f"{side}_age"], "date": r["date"]}


def pseudo_rows(d, sched):
    """One not-yet-played row per match, appended after all results (each player at most once)."""
    rows, kept, used = [], [], set()
    for m in sched:
        a, b = sorted(C.norm(x) for x in m["names"])
        event = event_of(m["tournament"], m["city"], d)
        ia, ib = player_info(d, a), player_info(d, b)
        if event is None or ia is None or ib is None or {a, b} & used or a == b:
            continue
        date = pd.Timestamp(m["start"].date())
        if any(i["n"] < MIN_PRIOR or (date - i["date"]).days > 180 or pd.isna(i["rank"]) or pd.isna(i["points"])
               for i in (ia, ib)):
            continue
        history_name, surf, how = event
        used |= {a, b}
        row = {"tourney_id": f"PRE-{m['id']}", "tourney_name": history_name, "match_num": len(rows),
               "date": date, "season": (date + pd.Timedelta(days=7)).year, "surface": surf,
               "best_of": 5 if m["periods"] == 5 else 3, "round": "R32", "rorder": 3, "score": "",
               "w": a, "l": b, "winner_name": ia["name"], "loser_name": ib["name"],
               "tourney_level": "G" if m["major"] else "A"}
        for side, i in (("winner", ia), ("loser", ib)):
            row[f"{side}_rank"], row[f"{side}_rank_points"] = i["rank"], i["points"]
            row[f"{side}_age"] = i["age"] + (date - i["date"]).days / 365.25
        rows.append(row)
        kept.append({**m, "a": ia, "b": ib, "surface": surf, "surface_source": how})
    return pd.DataFrame(rows), kept


def forecasts():
    now = datetime.now(timezone.utc)
    cfgs = json.loads(E.CFG.read_text())
    out = []
    for tour in ("atp", "wta"):
        sched = schedule(tour, now)
        if not sched:
            continue
        d = clean(latest(tour))
        rows, kept = pseudo_rows(d, sched)
        if not kept:
            continue
        n = len(rows)
        full = pd.concat([d, rows], ignore_index=True)
        params = json.loads((E.DIR / f"{tour}_params.json").read_text())
        table = C.build(full, params["elo"], params["serve_return"])[0]
        t, ctx = E.prepare(tour, cfgs[tour], data=(table, full))
        cfg = ctx["cfg"]
        # fit on completed seasons only, as in the tested procedure; pseudo rows are excluded from fitting
        fit_end = min(now.year, 2027)
        hist = np.arange(len(t)) < len(t) - n
        t.loc[~hist, "season"] = 9999
        pred = {"logit_ss": E.fit_predict(t, E.SS_COLS, fit_end, cfg["c_ss"])}
        for name, cols, c in (("strong_elo", E.ELO_COLS, 10.0), ("logit_strong", E.STRONG_COLS, cfg["c_strong"])):
            pred[name] = E.fit_predict(t, cols, fit_end, c)
        pred["ss_point"] = t.ss_p.to_numpy()
        # totals for the pseudo rows: fit set = completed standard matches before fit_end
        idx = np.arange(len(t) - n, len(t))
        T, key, sp = ctx["T"], ctx["key"], ctx["pred"]
        fit = (t.completed & t.standard).to_numpy() & ((t.season >= 2005) & (t.season < fit_end)).to_numpy()
        ec = E.elo_cond(t, pred["strong_elo"], fit, ~hist, cfg["nbins"], cfg["shrink"])
        shift = P.anchor_shift(T, key[idx], sp[idx], pred["logit_ss"][idx], cfg["c_gap"], cfg["c_level"])
        dist = {"elo_cond": ec,
                "ss_nounc": P.distributions(T, key[idx], sp[idx], 0, 0, 1)[1:],
                "ss_unc": P.distributions(T, key[idx], sp[idx], cfg["c_gap"], cfg["c_level"])[1:],
                "ss_anchored": P.distributions(T, key[idx], sp[idx], cfg["c_gap"], cfg["c_level"], 7, shift)[1:]}
        dist["ss_blend"] = tuple(cfg["w_blend"] * a + (1 - cfg["w_blend"]) * b
                                 for a, b in zip(dist["ss_anchored"], ec))
        _, pmf = dist[cfg["totals_primary"]]
        cutoff = datetime.now(timezone.utc).isoformat()
        k = np.arange(P.K)
        last = d.date.max()
        for j, m in enumerate(kept):
            i = idx[j]
            g = pmf[j] / pmf[j].sum()
            mean = float(g @ k)
            cdf = np.cumsum(g)
            a, b = m["a"]["name"], m["b"]["name"]
            out.append({
                "kind": "game", "lab": "tennis", "sport": "tennis", "event_id": f"tennis-{m['id']}",
                "event_start": m["start"].isoformat(),
                "description": f"{tour.upper()} {m['tournament']} {m['round']}: {a} vs {b} (p_home = {a} wins)",
                "model_version": VERSION, "experiment_id": WINNER_IDS[tour], "information_cutoff": cutoff,
                "distribution": {
                    "p_home": round(float(pred["logit_strong"][i]), 4),
                    "total_games_mean": round(mean, 2),
                    "total_games_sd": round(float(np.sqrt(g @ (k - mean) ** 2)), 2),
                    "total_games_q05": int(np.searchsorted(cdf, 0.05)),
                    "total_games_q95": int(np.searchsorted(cdf, 0.95)),
                    },
                "assumptions": [f"{m['surface']} surface ({m['surface_source']})",
                                f"best of {5 if m['periods'] == 5 else 3}; match is completed",
                                "rank and points as at each player's last recorded match"],
                "missing_information": ["injuries and fitness", "off-season changes", "qualifying, ITF and "
                                        "WTA 125 / Challenger results", "weather and court speed"],
                "limitations": component_limitations(tour),
                "factors": {"player_a": a, "player_b": b, "schedule_source": m["url"],
                            "prior_matches": [m["a"]["n"], m["b"]["n"]],
                            "last_match": [f"{m['a']['date']:%Y-%m-%d}", f"{m['b']['date']:%Y-%m-%d}"],
                            "totals_model": cfg["totals_primary"],
                            "published_winner_model": "logit_strong",
                            "alternative_p_home": {x: round(float(v[i]), 4) for x, v in pred.items()
                                                   if x != "logit_strong"}},
                "data_completeness": f"Main-tour results with tournament start date through {last:%Y-%m-%d}; "
                                     "no injury information. " + " ".join(NOTES),
            })
    return out


def _best_of(f):
    for a in f.get("assumptions", []):
        if a.startswith("best of "):
            return int(a.split()[2].rstrip(";,"))
    return None


def _result(c, f):
    """Outcome dict for a finished ESPN competition, or None (unfinished, retired, walkover, ambiguous)."""
    st = c["status"]["type"]
    if not st.get("completed") or st.get("name") != "STATUS_FINAL":
        return None
    sides = {C.norm(x["athlete"]["displayName"]): x for x in c.get("competitors", []) if "athlete" in x}
    a, b = (C.norm(f["factors"][k]) for k in ("player_a", "player_b"))
    if a not in sides or b not in sides or a == b:
        return None
    sa = [s["value"] for s in sides[a].get("linescores", [])]
    sb = [s["value"] for s in sides[b].get("linescores", [])]
    if not sa or len(sa) != len(sb):
        return None
    wa, wb = int(sum(x > y for x, y in zip(sa, sb))), int(sum(y > x for x, y in zip(sa, sb)))
    bo = _best_of(f)
    need = None if bo is None else bo // 2 + 1
    if wa == wb or (need is not None and max(wa, wb) != need):
        return None  # incomplete (retirement) or inconsistent
    flag = {k: v.get("winner") for k, v in sides.items() if k in (a, b)}
    if flag[a] is not None and flag[b] is not None and bool(flag[a]) != (wa > wb):
        return None
    out = {"home_score": wa, "away_score": wb, "games": int(sum(sa) + sum(sb)), "home_won": wa > wb,
           "winner": f["factors"]["player_a" if wa > wb else "player_b"]}
    if bo is not None:
        out["deciding_set"] = wa + wb == bo
    return out


def outcomes(pending, now=None):
    """[(event_id, {"home_score": sets won by player A (alphabetically first), "away_score": sets won by B,
    "games": total games, "home_won", "winner", "deciding_set"}, source)] for tennis matches that have started
    and finished normally. Unfinished, retired, walkover and unknown matches yield nothing.
    One scoreboard request per tour per 7-day window (apex.data.fetch caches per hour and pauses between requests)."""
    now = now or datetime.now(timezone.utc)
    out, by_tour = [], {}
    for f in pending:
        if not f["event_id"].startswith("tennis-") or datetime.fromisoformat(f["event_start"]) >= now:
            continue
        by_tour.setdefault(f["description"].split()[0].lower(), []).append(f)
    for tour, recs in by_tour.items():
        days = sorted({datetime.fromisoformat(f["event_start"]).date() for f in recs})
        comps, lo = {}, days[0] - timedelta(days=1)
        while lo <= days[-1] + timedelta(days=1):
            hi = min(lo + timedelta(days=6), days[-1] + timedelta(days=1))
            if any(lo <= d + timedelta(days=1) and d - timedelta(days=1) <= hi for d in days):
                url = ESPN.format(tour, f"{lo:%Y%m%d}-{hi:%Y%m%d}")
                path = fetch(url, f"reconcile/{tour}_{lo:%Y%m%d}-{hi:%Y%m%d}_{stamp()}.json", "tennis",
                             "ESPN public scoreboard", ESPN_LIC)
                for ev in json.loads(path.read_text()).get("events", []):
                    for g in ev.get("groupings", []):
                        for c in g.get("competitions", []):
                            comps[c["id"]] = (c, url)
            lo = hi + timedelta(days=1)
        for f in recs:
            hit = comps.get(f["event_id"].split("-", 1)[1])
            res = _result(hit[0], f) if hit else None
            if res is not None:
                out.append((f["event_id"], res, hit[1]))
    return out
