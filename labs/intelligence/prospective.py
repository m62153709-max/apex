"""Pre-game information archive. forecasts() snapshots public sources and returns [] (this lab makes no forecasts).

uv run python -m labs.intelligence.prospective

Every retrieval is an immutable dated raw file (apex.data.fetch). Structured rows are APPENDED to
data/processed/pregame/<kind>.jsonl; every row carries retrieved_at, which is the only time we can vouch for.
published_at is the source's own stamp (null if it gives none). Snapshots happen only when this is run.

Access notes: nothing needs a login. nfl.com is deliberately NOT collected (its terms prohibit systematic
retrieval); NFL official designations come from the nflverse redistribution and ESPN. NBA statistics terms and
the Open-Meteo free tier are non-commercial only; NBA terms also bar gambling use. ESPN's JSON endpoints are
undocumented (www.espn.com pages are not fetched: its robots.txt blocks AI agents).
"""
import json
import re
import zlib
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import pandas as pd

from apex import EXPORT, PROCESSED, RAW
from apex.data import fetch

OUT = PROCESSED / "pregame"
ET = ZoneInfo("America/New_York")
ESPN = "https://site.api.espn.com/apis/site/v2/sports"
NBA_PDF = "https://ak-static.cms.nba.com/referee/injury/Injury-Report_{}.pdf"
LINEUPS = "https://stats.nba.com/js/data/leaders/00_daily_lineups_{}.json"
NV = "https://github.com/nflverse/nflverse-data/releases/download"
LIC = {"nba.com": "NBA.com terms (non-commercial, no gambling use)", "espn": "ESPN public JSON; Disney terms of use",
       "nflverse": "nflverse (CC-BY 4.0)", "open-meteo": "CC-BY 4.0; free tier non-commercial"}
NBA_ABBR = {"GS": "GSW", "NO": "NOP", "NY": "NYK", "SA": "SAS", "UTAH": "UTA", "WSH": "WAS"}
NFL_ABBR = {"WSH": "WAS", "LAR": "LA"}
# outdoor stadium coordinates by home team (approximate, stadium-level)
COORDS = {"BAL": (39.278, -76.623), "BUF": (42.774, -78.787), "CAR": (35.226, -80.853), "CHI": (41.862, -87.617),
          "CIN": (39.096, -84.516), "CLE": (41.506, -81.699), "DEN": (39.744, -105.020), "GB": (44.501, -88.062),
          "JAX": (30.324, -81.638), "KC": (39.049, -94.484), "MIA": (25.958, -80.239), "NE": (42.091, -71.264),
          "NYG": (40.814, -74.074), "NYJ": (40.814, -74.074), "PHI": (39.901, -75.168), "PIT": (40.447, -80.016),
          "SEA": (47.595, -122.332), "SF": (37.403, -121.970), "TB": (27.976, -82.503), "TEN": (36.166, -86.771),
          "WAS": (38.908, -76.865)}


def utcnow():
    return datetime.now(timezone.utc)


def iso(t):
    return t.astimezone(timezone.utc).isoformat(timespec="seconds") if t else None


def parse_ts(s, tz=timezone.utc):
    if not s:
        return None
    t = datetime.fromisoformat(str(s).replace("Z", "+00:00"))
    return t if t.tzinfo else t.replace(tzinfo=tz)


class Snapshot:
    def __init__(self):
        self.now = utcnow()
        self.stamp = self.now.strftime("%Y%m%dT%H%M%SZ")
        self.day = self.now.strftime("%Y%m%d")
        self.rows, self.errors, self.counts = {}, {}, {}

    def get(self, sport, name, url, source, ext="json", pause=0.5):
        """Returns (path, retrieved_at). Always a new dated file."""
        p = fetch(url, f"pregame/{self.day}/{name}_{self.stamp}.{ext}", sport, source, LIC[source], pause=pause)
        return p, iso(utcnow())

    def js(self, sport, name, url, source, pause=0.5):
        p, at = self.get(sport, name, url, source, pause=pause)
        return json.loads(p.read_text()), at, p

    def add(self, file, source, kind, sport, retrieved_at, raw, published_at=None, event=None, event_start=None,
            team=None, player=None, player_id=None, status=None, detail=None, url=None):
        self.rows.setdefault(file, []).append(dict(
            snapshot=self.stamp, source=source, kind=kind, sport=sport, published_at=published_at,
            retrieved_at=retrieved_at, event=event, event_start=event_start, team=team, player=player,
            player_id=player_id, status=status, detail=detail, url=url,
            raw=str(raw.relative_to(RAW.parent.parent))))

    def run(self, name, fn):
        try:
            fn()
        except Exception as e:  # one broken source must not lose the others
            self.errors[name] = f"{type(e).__name__}: {e}"[:300]


# ---------------- schedules ----------------
def nba_events(s):
    """{team abbr: (event_id, start)} for the next game of each team within 7 days."""
    out = {}
    for d in range(-1, 7):
        day = (s.now.astimezone(ET) + timedelta(days=d)).strftime("%Y%m%d")
        j, _, _ = s.js("nba", f"scoreboard_{day}", f"{ESPN}/basketball/nba/scoreboard?dates={day}", "espn", 0.2)
        for e in j.get("events", []):
            start = parse_ts(e["date"])
            if start <= s.now:
                continue
            for c in e["competitions"][0]["competitors"]:
                a = c["team"].get("abbreviation")
                a = NBA_ABBR.get(a, a)
                if a not in out or start < out[a][1]:
                    out[a] = (f"nba-{e['id']}", start)
    return out


def nfl_schedule(s):
    p, at = s.get("nfl", "games", "https://raw.githubusercontent.com/nflverse/nfldata/master/data/games.csv",
                  "nflverse", "csv")
    g = pd.read_csv(p)
    g = g[(g.season >= s.now.year - 1) & g.home_score.isna() & g.gameday.notna()].copy()
    g["start"] = [datetime.fromisoformat(f"{d}T{t if isinstance(t, str) else '13:00'}").replace(tzinfo=ET)
                  .astimezone(timezone.utc) for d, t in zip(g.gameday, g.gametime)]
    g = g[(g.start > s.now) & (g.start < s.now + timedelta(days=9))].sort_values("start")
    nxt = {}
    for x in g.itertuples():
        for side in ("home", "away"):
            t = getattr(x, f"{side}_team")
            nxt.setdefault(t, (x.game_id, x.start))
    for x in g.itertuples():  # schedule-listed quarterbacks, if nflverse has filled them in
        for side in ("home", "away"):
            qb = getattr(x, f"{side}_qb_name")
            if isinstance(qb, str):
                s.add("starters", "nflverse games.csv", "listed_qb", "NFL", at, p, event=x.game_id,
                      event_start=iso(x.start), team=getattr(x, f"{side}_team"), player=qb,
                      player_id=str(getattr(x, f"{side}_qb_id")), status="listed")
    return g, nxt, p, at


def ev(events, team):
    e = events.get(team)
    return (e[0], iso(e[1])) if e else (None, None)


# ---------------- injuries ----------------
def espn_injuries(s, sport, league, events, teams):
    url = f"{ESPN}/{league}/injuries"
    j, at, p = s.js(sport.lower(), "espn_injuries", url, "espn")
    for t in j["injuries"]:
        team = teams.get(str(t["id"]))
        e, start = ev(events, team)
        for i in t.get("injuries", []):
            a = i.get("athlete", {})
            pid = next((m.group(1) for l in a.get("links", []) if (m := re.search(r"/id/(\d+)", l.get("href", "")))), None)
            det = i.get("details") or {}
            s.add("injuries", "ESPN injuries", "aggregator", sport, at, p, published_at=iso(parse_ts(i.get("date"))),
                  event=e, event_start=start, team=team, player=a.get("displayName"), player_id=pid,
                  status=i.get("status"),
                  detail={"type": det.get("type"), "return_date": det.get("returnDate"),
                          "note": i.get("shortComment")}, url=url)


def pdf_tokens(data):
    """Per page: [(x, y, text)] for the simple WinAnsi Tj/Td layout of the official NBA report."""
    pages = []
    for m in re.finditer(rb"stream\r?\n(.*?)endstream", data, re.S):
        try:
            raw = zlib.decompressobj().decompress(m.group(1))
        except zlib.error:
            continue
        toks = []
        for bt in re.findall(rb"BT\n(.*?)\nET\b", raw, re.S):
            x = y = 0.0
            for t in re.finditer(rb"(-?[\d.]+) (-?[\d.]+) Td \(((?:\\.|[^\\)])*)\) Tj", bt):
                x, y = x + float(t.group(1)), y + float(t.group(2))
                toks.append((x, y, re.sub(r"\\(.)", r"\1", t.group(3).decode("cp1252"))))
        if toks:
            pages.append(toks)
    return pages


def parse_nba_report(data):
    """Rows: {game_date, game_time, matchup, team, player, status, reason}. status 'NOT YET SUBMITTED' if so."""
    rows, cur = [], {"game_date": None, "game_time": None, "matchup": None, "team": None}
    for toks in pdf_tokens(data):
        cells = {}
        for x, y, t in toks:
            if y < 80 or y > 535 or t in ("Page",) or (abs(y - 115) < 3 and any(w[2] == "Matchup" for w in toks)):
                continue
            col = ("game_date" if x < 100 else "game_time" if x < 190 else "matchup" if x < 255 else
                   "team" if x < 420 else "player" if x < 580 else "status" if x < 660 else "reason")
            cells.setdefault((round(y), col), []).append(t)
        line = {k: " ".join(v) for k, v in cells.items()}
        nys = {y for (y, c), v in line.items() if c == "reason" and "NOT YET SUBMITTED" in v}
        anchors = sorted({y for (y, c) in line if c in ("player", "status")} | nys)
        reasons = {y: [] for y in anchors}
        for (y, c), v in sorted(line.items()):
            if c == "reason" and anchors:
                reasons[min(anchors, key=lambda a: abs(a - y))].append(v)
        for y in sorted({y for y, _ in line}):
            for c in cur:
                if (y, c) in line:
                    cur[c] = line[(y, c)]
            if y in reasons:
                name = line.get((y, "player"))
                rows.append(dict(cur, player=name, status="NOT YET SUBMITTED" if y in nys else line.get((y, "status")),
                                 reason=" ".join(reasons[y])))
    return rows


def nba_official(s, events):
    """Latest official report: probe quarter-hour slots backwards (missing slots answer 403)."""
    t = s.now.astimezone(ET)
    t = t.replace(minute=t.minute // 15 * 15, second=0, microsecond=0)
    path = None
    for k in range(20):
        slot = t - timedelta(minutes=15 * k)
        url = NBA_PDF.format(slot.strftime("%Y-%m-%d_%I_%M%p"))
        try:
            path, at = s.get("nba", "official_injury_" + slot.strftime("%Y%m%d%H%M"), url, "nba.com", "pdf", 1.0)
            break
        except Exception as e:
            if "403" not in str(e) and "404" not in str(e):
                raise
    if path is None:
        raise RuntimeError("no official report found in the last 5 hours")
    parsed = parse_nba_report(path.read_bytes())
    bad = [r for r in parsed if r["status"] not in
           ("Out", "Doubtful", "Questionable", "Probable", "Available", "NOT YET SUBMITTED")]
    if not parsed or len(bad) > 0.02 * len(parsed):
        raise RuntimeError(f"report layout not parsed: {len(parsed)} rows, {len(bad)} bad")
    for r in parsed:
        if r in bad:
            continue
        away, _, home = (r["matchup"] or "@").partition("@")
        e, start = None, None
        for team in (home, away):  # only attach the event if the report's game date matches
            x = events.get(team)
            if x and r["game_date"] and x[1].astimezone(ET).strftime("%m/%d/%Y") == r["game_date"]:
                e, start = x[0], iso(x[1])
        name = r["player"]
        if name and ", " in name:
            last, first = name.split(", ", 1)
            name = f"{first} {last}"
        s.add("injuries", "NBA official injury report", "official", "NBA", at, path, published_at=iso(slot),
              event=e, event_start=start, team=r["team"], player=name, status=r["status"],
              detail={"reason": r["reason"], "matchup": r["matchup"], "game_date": r["game_date"]}, url=url)


def nfl_official(s, nxt):
    url = f"{NV}/injuries/injuries_{s.now.year if s.now.month > 3 else s.now.year - 1}.parquet"
    p, at = s.get("nfl", "nflverse_injuries", url, "nflverse", "parquet")
    d = pd.read_parquet(p)
    wk = {}
    for team, (gid, start) in nxt.items():
        wk[team] = (int(gid.split("_")[1]), gid, iso(start))
    for x in d[d.team.isin(wk)].itertuples():
        week, gid, start = wk[x.team]
        if x.week != week:
            continue
        status = x.report_status if isinstance(x.report_status, str) else None
        s.add("injuries", "nflverse injuries (official NFL report)", "official", "NFL", at, p, event=gid,
              event_start=start, team=x.team, player=x.full_name, player_id=x.gsis_id, status=status,
              detail={"injury": x.report_primary_injury if isinstance(x.report_primary_injury, str)
                      else x.practice_primary_injury,
                      "practice_status": x.practice_status if isinstance(x.practice_status, str) else None}, url=url)


# ---------------- starters, lineups, depth, transactions ----------------
def nba_lineups(s, events):
    for d in (0, 1):
        day = s.now.astimezone(ET) + timedelta(days=d)
        url = LINEUPS.format(day.strftime("%Y%m%d"))
        try:
            j, at, p = s.js("nba", f"lineups_{day:%Y%m%d}", url, "nba.com", 1.0)
        except Exception as e:
            if d and ("403" in str(e) or "404" in str(e)):
                continue  # tomorrow's file is not published yet
            raise
        for g in j["games"]:
            for side in ("homeTeam", "awayTeam"):
                team = g[side].get("teamAbbreviation")
                x = events.get(team)
                if not x or x[1].astimezone(ET).date() != day.date():
                    continue  # started or unmatched games are not pre-game information
                for q in g[side].get("players", []):
                    if not q.get("position") and q.get("rosterStatus") == "Active":
                        continue  # bench players without a listed lineup position
                    s.add("starters", "NBA.com daily lineups", "lineup", "NBA", at, p,
                          published_at=iso(parse_ts(q.get("timestamp"), ET)), event=x[0], event_start=iso(x[1]),
                          team=team, player=q.get("playerName"), player_id=str(q.get("personId")),
                          status=q.get("lineupStatus"),
                          detail={"position": q.get("position"), "roster_status": q.get("rosterStatus")}, url=url)


def nfl_depth(s, nxt, teams):
    if list((RAW / "nfl" / "pregame" / s.day).glob("depth_*")):
        return  # once per UTC day
    for tid, team in teams.items():
        if team not in nxt:
            continue
        url = f"{ESPN}/football/nfl/teams/{tid}/depthcharts"
        j, at, p = s.js("nfl", f"depth_{team}", url, "espn")
        seen = set()
        for chart in j.get("depthchart", []):
            for pos, v in chart.get("positions", {}).items():
                if pos not in ("qb", "rb", "wr", "te", "pk"):
                    continue
                for rank, a in enumerate(v.get("athletes", []), 1):
                    if (pos, a.get("id")) in seen:
                        continue
                    seen.add((pos, a.get("id")))
                    s.add("depth", "ESPN depth chart", "depth_chart", "NFL", at, p, event=nxt[team][0],
                          event_start=iso(nxt[team][1]), team=team, player=a.get("displayName"),
                          player_id=a.get("id"), status=f"{pos}{rank}", url=url)


def transactions(s, sport, league, events, abbr):
    url = f"{ESPN}/{league}/transactions?limit=100"
    j, at, p = s.js(sport.lower(), "transactions", url, "espn")
    path = OUT / "transactions.jsonl"
    seen = set()
    if path.exists():
        for line in path.read_text().splitlines():
            r = json.loads(line)
            seen.add((r["sport"], r["published_at"], r["team"], r["detail"]))
    for t in j.get("transactions", []):
        a = (t.get("team") or {}).get("abbreviation")
        team, pub, det = abbr.get(a, a), iso(parse_ts(t.get("date"))), t.get("description")
        if (sport, pub, team, det) in seen:
            continue
        e, start = ev(events, team)
        s.add("transactions", "ESPN transactions", "transaction", sport, at, p, published_at=pub, event=e,
              event_start=start, team=team, detail=det, url=url)


def weather(s, games):
    for x in games.itertuples():
        if x.roof != "outdoors" or x.location == "Neutral" or x.home_team not in COORDS:
            continue
        lat, lon = COORDS[x.home_team]
        url = (f"https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}&hourly=temperature_2m,"
               "precipitation_probability,precipitation,wind_speed_10m,wind_gusts_10m,snowfall"
               "&temperature_unit=fahrenheit&wind_speed_unit=mph&precipitation_unit=inch&timezone=UTC&forecast_days=10")
        j, at, p = s.js("nfl", f"wx_{x.game_id}", url, "open-meteo")
        h = pd.DataFrame(j["hourly"])
        h["t"] = pd.to_datetime(h.time, utc=True)
        kick = pd.Timestamp(x.start)
        w = h[(h.t >= kick.floor("h")) & (h.t < kick.floor("h") + pd.Timedelta(hours=4))].dropna()
        if len(w) < 4:
            continue
        s.add("weather", "Open-Meteo forecast", "forecast", "NFL", at, p, event=x.game_id, event_start=iso(x.start),
              team=x.home_team, status="forecast", url=url,
              detail={"stadium": x.stadium, "temp_f": round(float(w.temperature_2m.mean()), 1),
                      "wind_mph": round(float(w.wind_speed_10m.mean()), 1),
                      "gust_mph": round(float(w.wind_gusts_10m.max()), 1),
                      "precip_prob": int(w.precipitation_probability.max()),
                      "precip_in": round(float(w.precipitation.sum()), 2),
                      "snowfall": round(float(w.snowfall.sum()), 2),
                      "lead_hours": round((x.start - s.now).total_seconds() / 3600, 1)})


# ---------------- snapshot ----------------
def snapshot():
    s = Snapshot()
    OUT.mkdir(parents=True, exist_ok=True)
    st = {"nba": {}, "nfl": {}, "nbat": {}, "nflt": {}, "g": None}

    def schedules_nba():
        st["nba"] = nba_events(s)

    def schedules_nfl():
        st["g"], st["nfl"], _, _ = nfl_schedule(s)

    def teams(sport, league, key, abbr):
        def f():
            j, _, _ = s.js(sport, "teams", f"{ESPN}/{league}/teams?limit=40", "espn")
            for t in j["sports"][0]["leagues"][0]["teams"]:
                a = t["team"]["abbreviation"]
                st[key][str(t["team"]["id"])] = abbr.get(a, a)
        return f

    s.run("nba_schedule", schedules_nba)
    s.run("nfl_schedule", schedules_nfl)
    s.run("nba_teams", teams("nba", "basketball/nba", "nbat", NBA_ABBR))
    s.run("nfl_teams", teams("nfl", "football/nfl", "nflt", NFL_ABBR))
    s.run("nba_official_injuries", lambda: nba_official(s, st["nba"]))
    s.run("nba_lineups", lambda: nba_lineups(s, st["nba"]))
    s.run("nba_espn_injuries", lambda: espn_injuries(s, "NBA", "basketball/nba", st["nba"], st["nbat"]))
    s.run("nfl_espn_injuries", lambda: espn_injuries(s, "NFL", "football/nfl", st["nfl"], st["nflt"]))
    s.run("nfl_official_injuries", lambda: nfl_official(s, st["nfl"]))
    s.run("nfl_depth", lambda: nfl_depth(s, st["nfl"], st["nflt"]))
    s.run("nba_transactions", lambda: transactions(s, "NBA", "basketball/nba", st["nba"], NBA_ABBR))
    s.run("nfl_transactions", lambda: transactions(s, "NFL", "football/nfl", st["nfl"], NFL_ABBR))
    s.run("nfl_weather", lambda: weather(s, st["g"]))

    for name, rows in s.rows.items():
        with open(OUT / f"{name}.jsonl", "a") as f:
            f.write("".join(json.dumps(r, default=str) + "\n" for r in rows))
        s.counts[name] = len(rows)
    with open(OUT / "collector_log.jsonl", "a") as f:
        f.write(json.dumps({"snapshot": s.stamp, "finished": iso(utcnow()), "rows": s.counts,
                            "errors": s.errors}) + "\n")
    return s


def forecasts():
    s = snapshot()
    from .feed import export
    export()
    if s.errors and not s.rows:
        raise RuntimeError(f"all sources failed: {s.errors}")
    return []


if __name__ == "__main__":
    forecasts()
    print((OUT / "collector_log.jsonl").read_text().splitlines()[-1])
