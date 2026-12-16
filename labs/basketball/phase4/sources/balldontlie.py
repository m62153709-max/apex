"""balldontlie.io client (NBA). READY-TO-ACTIVATE, INACTIVE: it makes no request unless env BALLDONTLIE_API_KEY is set.

Terms (research/reports/nba_data_access.md s.1): personal or commercial use incl. model training allowed; no scraping outside the
API; keys are not shareable. NO account has been created and no key exists: the response schemas below follow the public API docs
and are UNVERIFIED against a live response; check them on the first keyed call (tests use mocks only).

Tiers: free (games, players, teams; 5 requests/minute), ALL-STAR $9.99/mo (stats = player game stats, injuries; 60/min).
Stats endpoints are behind a second switch (enable_stats=True or env BALLDONTLIE_STATS=1) so a free key never calls a paid endpoint.
The key is read only from the environment, sent only in the Authorization header, and never logged, stored or put in a raw file name
or error message. Raw responses are stored through the same dated, immutable convention as apex.data.fetch (without the key).
"""
import hashlib
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

from apex import RAW, MANIFESTS
from apex.data import check_policy

BASE = "https://api.balldontlie.io/v1"
ENV_KEY = "BALLDONTLIE_API_KEY"
ENV_STATS = "BALLDONTLIE_STATS"
MIN_INTERVAL_S = 12.5          # 5 requests/minute = one per 12 s, with margin
MAX_RETRIES = 2
RAW_DIR = RAW / "nba" / "p4" / "balldontlie"
LICENSE = "balldontlie ToS s.6: personal/commercial use incl. model training; no redistribution as a competing data API"


class NoApiKey(RuntimeError):
    pass


class StatsDisabled(RuntimeError):
    pass


class Client:
    def __init__(self, session=None, enable_stats: bool | None = None, sleep=time.sleep, clock=time.monotonic,
                 store: bool = True, env=None):
        self._env = os.environ if env is None else env
        self._session, self._sleep, self._clock, self._store = session, sleep, clock, store
        self.enable_stats = (self._env.get(ENV_STATS) == "1") if enable_stats is None else enable_stats
        self._last = None
        self.calls = 0

    # --- key handling: read lazily, never printed
    def _key(self) -> str:
        k = self._env.get(ENV_KEY)
        if not k:
            raise NoApiKey(f"{ENV_KEY} is not set; no request made")
        return k

    def __repr__(self):
        return f"balldontlie.Client(key_present={bool(self._env.get(ENV_KEY))}, enable_stats={self.enable_stats})"

    def _http(self):
        if self._session is None:
            import requests
            self._session = requests.Session()
        return self._session

    def _throttle(self):
        if self._last is not None:
            wait = MIN_INTERVAL_S - (self._clock() - self._last)
            if wait > 0:
                self._sleep(wait)
        self._last = self._clock()

    def get(self, path: str, params: dict | None = None) -> dict:
        key = self._key()                      # raises before anything else happens when there is no key
        url = f"{BASE}/{path.lstrip('/')}"
        check_policy(url)
        for attempt in range(MAX_RETRIES + 1):
            self._throttle()
            self.calls += 1
            r = self._http().get(url, params=params, headers={"Authorization": key, "User-Agent": "apex-research/0.1"}, timeout=60)
            if r.status_code == 429 and attempt < MAX_RETRIES:
                self._sleep(float(r.headers.get("Retry-After", 60)))
                continue
            if r.status_code >= 400:
                # message deliberately excludes request headers and the key
                raise RuntimeError(f"balldontlie HTTP {r.status_code} for /{path.lstrip('/')}")
            body = r.json()
            if self._store:
                self._save(path, params, r.content)
            return body
        raise RuntimeError("unreachable")

    def _save(self, path, params, content: bytes):
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        tag = hashlib.sha1(json.dumps([path, params], sort_keys=True, default=str).encode()).hexdigest()[:10]
        dest = RAW_DIR / f"{path.strip('/').replace('/', '_')}_{tag}__{stamp}.json"
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(content)
        MANIFESTS.mkdir(parents=True, exist_ok=True)
        with open(MANIFESTS / "nba.jsonl", "a") as f:   # same provenance convention as apex.data
            f.write(json.dumps({"url": f"{BASE}/{path.strip('/')}", "params": params, "path": str(dest), "source": "balldontlie",
                                "license": LICENSE, "bytes": len(content), "sha256": hashlib.sha256(content).hexdigest(),
                                "fetched_at": datetime.now(timezone.utc).isoformat()}) + "\n")

    def paged(self, path: str, params: dict | None = None, max_pages: int = 20):
        """Cursor pagination: meta.next_cursor. Yields data rows. Each page is one request (5/min)."""
        p = dict(params or {}, per_page=100)
        for _ in range(max_pages):
            body = self.get(path, p)
            yield from body.get("data", [])
            nxt = (body.get("meta") or {}).get("next_cursor")
            if not nxt:
                return
            p["cursor"] = nxt

    # --- free tier
    def games(self, dates: list[str] | None = None, seasons: list[int] | None = None, **kw):
        p = {"dates[]": dates} if dates else {}
        if seasons:
            p["seasons[]"] = seasons
        return list(self.paged("games", {**p, **kw}))

    def players(self, search: str | None = None, **kw):
        return list(self.paged("players", {**({"search": search} if search else {}), **kw}))

    def teams(self):
        return list(self.paged("teams"))

    # --- paid tier (ALL-STAR): behind the flag
    def stats(self, dates: list[str] | None = None, game_ids: list[int] | None = None, **kw):
        if not self.enable_stats:
            raise StatsDisabled(f"stats endpoint needs a paid tier; enable_stats=False and {ENV_STATS}!=1")
        p = {}
        if dates:
            p["dates[]"] = dates
        if game_ids:
            p["game_ids[]"] = game_ids
        return list(self.paged("stats", {**p, **kw}))


# ------------------------------------------------------------------ pure parsers (no network)
def final_scores(games: list) -> list:
    """[(date, home_abbr, away_abbr, home_score, away_score)] for finished games ('Final' status)."""
    out = []
    for g in games:
        if str(g.get("status", "")).lower() != "final":
            continue
        out.append((str(g["date"])[:10], g["home_team"]["abbreviation"], g["visitor_team"]["abbreviation"],
                    int(g["home_team_score"]), int(g["visitor_team_score"])))
    return out


def minutes(v) -> float:
    """'32:15' -> 32.25; '' / None -> 0.0 (did not play)."""
    if v in (None, "", "0", 0):
        return 0.0
    s = str(v)
    if ":" in s:
        m, _, sec = s.partition(":")
        return int(m) + int(sec or 0) / 60
    return float(s)


def player_rows(stats: list) -> list:
    """Rows shaped like phase2.data.parse_summary (names, minutes, pts, reb, ast, fg3a, fg3m)."""
    out = []
    for s in stats:
        pl = s.get("player", {})
        out.append({"bdl_player_id": pl.get("id"), "name": f"{pl.get('first_name', '')} {pl.get('last_name', '')}".strip(),
                    "team_abbr": (s.get("team") or {}).get("abbreviation"), "bdl_game_id": (s.get("game") or {}).get("id"),
                    "game_date": str((s.get("game") or {}).get("date", ""))[:10], "minutes": minutes(s.get("min")),
                    "pts": s.get("pts"), "reb": s.get("reb"), "ast": s.get("ast"), "fg3a": s.get("fg3a"), "fg3m": s.get("fg3m")})
    return out
