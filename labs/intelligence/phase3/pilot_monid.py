"""Pilot 1 of research/reports/monid_reporter_proposal.md (INT-E10 feasibility), PREPARED ONLY.

SAFETY DESIGN
  * Dry run by default: prints endpoints, inputs, per-call price, worst-case cost, analysis plan. No network, no spend.
  * Executes ONLY if all three are present:
      env APEX_MONID_PILOT_AUTHORIZED=yes-spend-up-to-0.25-usd   (founder financial authorisation)
      env APEX_MONID_X_TERMS_ACCEPTED=yes-founder-accepts-x-terms-risk  (the endpoints scrape X; see runbook)
      CLI flag --execute
  * Every call carries max_cost_usd; before each call spent_so_far + max_cost_usd must be <= CAP (0.25), where
    spent_so_far is a persisted local ledger (data/processed/intelligence_p3/pilot_spend.json). The ledger is charged
    the max_cost_usd of a call BEFORE it is sent (conservative), then trued-down to the reported cost if one is given.
  * Stops at the first error (no retries). Never prints credentials (the client reads none itself; the monid CLI
    holds its own login). Raw responses are archived under data/raw/nba/intel_p3/ with retrieved_at in the manifest.
  * Not run by this file's authors. No call has ever been made by this module.
Usage:  uv run python -m labs.intelligence.phase3.pilot_monid [--windows FILE] [--execute]
"""
import argparse
import json
import os
import subprocess
import sys
from datetime import datetime, timezone

from apex import PROCESSED, RAW
from apex.data import _record, protect

CAP_USD = 0.25
AUTH_VAR, AUTH_VAL = "APEX_MONID_PILOT_AUTHORIZED", "yes-spend-up-to-0.25-usd"
X_VAR, X_VAL = "APEX_MONID_X_TERMS_ACCEPTED", "yes-founder-accepts-x-terms-risk"
SPEND_FILE = PROCESSED / "intelligence_p3" / "pilot_spend.json"
RAW_DIR = RAW / "nba" / "intel_p3"
WINDOWS_FILE = "labs/intelligence/phase3/pilot_windows_v1.json"
MARGIN = 2.0  # max_cost_usd = MARGIN x inspected price; the 3x margin of the proposal is held by the global cap
# Prices from monid_inspect on 2026-12-15 (see proposal section 4). RE-INSPECT (free) before executing: prices change.
ENDPOINTS = {
    "A": {"provider": "anyapi", "endpoint": "/twitter.search", "price": 0.0004, "inspected": "2026-12-15",
          "what": "team-game window search, route lynx, clock-time since_time/until_time, 2 pages"},
    "B": {"provider": "crawl4ai", "endpoint": "/x/search", "price": 0.00031, "inspected": "2026-12-15",
          "what": "account history depth probe, from:acct since:D until:D, day granularity"},
}
PLAN = """Pre-registered analysis plan (feasibility only; no forecast skill is estimated here)
 Sample: 100 randomly chosen 2025-26 NBA Q/D team-games, sampled by date with a fixed seed BEFORE looking at outcomes
   or posts (windows file frozen and its sha256 recorded). Accounts: frozen list accounts_v1.json (team, league, <=2 beat).
 Metrics: (i) share of team-games with >=1 relevant pre-tip post from the frozen list (relevant = injury/availability
   keyword regex frozen in the file); (ii) share of posts with usable timestamp (createdUtc parses, < tip); (iii) among
   official-status-change events, share where a post precedes the change and median lead time; (iv) SD of the rule-based
   extracted-signal shift. Timestamps: post time = createdUtc; retrieved_at = archive clock; posts after tip dropped.
 GO: (i) >= 60% AND (iii) >= 25% of change events. Otherwise STOP: data-access result, not evidence against H-INT-E10.
 Stop rules: first API error; spend ledger at cap; any call price above inspected price; empty-page rate >50% in the
   first 20 calls of A (route degraded). n_variants_tried is not incremented by a pilot; no loss metric is computed."""


def utcnow():
    return datetime.now(timezone.utc)


def load_windows(path, n=100):
    """Windows: list of {event, team, handle_query, since_time, until_time}. Missing file -> placeholders (dry run only)."""
    if path and os.path.exists(path):
        return json.load(open(path)), True
    return [{"event": f"PLACEHOLDER-{i}", "query": "(injury OR questionable OR out) since_time:T0 until_time:T1"}
            for i in range(n)], False


def build_calls(windows, accounts=20, probes=3):
    calls = []
    a = ENDPOINTS["A"]
    for w in windows:
        for page in (1, 2):
            calls.append({"pilot": "A", **{k: a[k] for k in ("provider", "endpoint", "price")},
                          "input": {"query": w["query"], "product": "Latest", "page": page}, "tag": f"A_{w['event']}_p{page}"})
    b = ENDPOINTS["B"]
    for i in range(accounts):
        for d in range(probes):
            calls.append({"pilot": "B", **{k: b[k] for k in ("provider", "endpoint", "price")},
                          "input": {"query": f"from:ACCOUNT_{i:02d} since:PROBE_DATE_{d} until:PROBE_DATE_{d}"},
                          "tag": f"B_acct{i:02d}_probe{d}"})
    for c in calls:
        c["max_cost_usd"] = round(c["price"] * MARGIN, 6)
    return calls


def worst_case(calls):
    return round(sum(c["max_cost_usd"] for c in calls), 6)


def authorized(env, execute_flag):
    """True only with the financial env var, the X-terms env var AND --execute."""
    return bool(execute_flag) and env.get(AUTH_VAR) == AUTH_VAL and env.get(X_VAR) == X_VAL


class Ledger:
    def __init__(self, path=SPEND_FILE, cap=CAP_USD):
        self.path, self.cap = path, cap
        self.d = json.loads(path.read_text()) if path.exists() else {"spent_usd": 0.0, "calls": 0, "log": []}

    def spent(self):
        return float(self.d["spent_usd"])

    def reserve(self, tag, max_cost):
        if round(self.spent() + max_cost, 6) > self.cap + 1e-12:
            raise RuntimeError(f"spend cap {self.cap} would be exceeded by {tag}: spent {self.spent()} + max {max_cost}")
        self.d["spent_usd"] = round(self.spent() + max_cost, 6)
        self.d["calls"] += 1
        self.d["log"].append({"tag": tag, "reserved": max_cost, "at": utcnow().isoformat()})
        self._save()

    def settle(self, max_cost, actual):
        if actual is not None and 0 <= actual <= max_cost:
            self.d["spent_usd"] = round(self.spent() - max_cost + actual, 6)
            self.d["log"][-1]["actual"] = actual
            self._save()

    def _save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.d, indent=1))


class CliClient:
    """Wraps the `monid` CLI (login held by the CLI itself; nothing secret is read or printed here).
    VERIFY BEFORE USE with free `monid inspect` that the endpoint honours `max_cost_usd` in its input; if it does not,
    the local ledger (reserve-before-call at max_cost) remains the binding guard."""

    def run(self, provider, endpoint, inp, max_cost_usd, save_path):
        body = dict(inp, max_cost_usd=max_cost_usd)
        r = subprocess.run(["monid", "run", "-p", provider, "-e", endpoint, "-i", json.dumps(body), "-w", "60",
                            "--save", str(save_path), "--json"], capture_output=True, text=True, timeout=120)
        if r.returncode != 0:
            raise RuntimeError(f"monid exit {r.returncode}: {r.stderr[-300:]}")
        return json.loads(save_path.read_text())


def execute(calls, client, ledger, raw_dir=RAW_DIR, record=True):
    done = 0
    raw_dir.mkdir(parents=True, exist_ok=True)
    for c in calls:
        ledger.reserve(c["tag"], c["max_cost_usd"])  # raises before any call if the cap would be exceeded
        dest = raw_dir / f"monid_pilot1_{utcnow():%Y%m%dT%H%M%S%f}_{c['tag']}.json"
        resp = client.run(c["provider"], c["endpoint"], c["input"], c["max_cost_usd"], dest)  # first error propagates: stop
        retrieved_at = utcnow().isoformat()
        if not dest.exists():
            dest.write_text(json.dumps(resp))
        cost = resp.get("cost") if isinstance(resp, dict) else None
        ledger.settle(c["max_cost_usd"], cost if isinstance(cost, (int, float)) else None)
        if record:
            _record("nba", f"monid://{c['provider']}{c['endpoint']}", dest, "monid pilot 1", "Monid terms; X ToS risk accepted by founder",
                    dest.read_bytes(), retrieved_at=retrieved_at, tag=c["tag"], max_cost_usd=c["max_cost_usd"])
            protect(dest)
        done += 1
    return done


def main(argv=None, env=None, client=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--windows", default=WINDOWS_FILE)
    ap.add_argument("--execute", action="store_true")
    a = ap.parse_args(argv)
    env = os.environ if env is None else env
    windows, real = load_windows(a.windows)
    calls = build_calls(windows)
    led = Ledger()
    print(f"MODE: {'EXECUTE' if authorized(env, a.execute) else 'DRY RUN (no network, no spend)'}")
    for k, e in ENDPOINTS.items():
        n = sum(c['pilot'] == k for c in calls)
        print(f" pilot {k}: {e['provider']} {e['endpoint']} price ${e['price']}/call (inspected {e['inspected']}) x {n} calls; {e['what']}")
    print(f" sample input A: {json.dumps(calls[0]['input'])}\n sample input B: {json.dumps(calls[-1]['input'])}")
    print(f" calls {len(calls)}; per-call max_cost_usd = {MARGIN}x price; worst case ${worst_case(calls)}; cap ${CAP_USD}; "
          f"already spent (ledger) ${led.spent()}")
    print(f" windows file: {a.windows if real else 'MISSING -> placeholders (execution refused)'}")
    print(PLAN)
    if not authorized(env, a.execute):
        print("Not executing. Requires --execute plus " + AUTH_VAR + " and " + X_VAR + " (values in runbook).")
        return 0
    if not real:
        print("Refusing: frozen windows file missing."); return 2
    if worst_case(calls) + led.spent() > CAP_USD:
        print("Refusing: worst case would exceed cap."); return 2
    try:
        n = execute(calls, client or CliClient(), led)
    except Exception as e:  # stop at first error
        print(f"STOPPED at first error: {type(e).__name__}: {e}"); return 1
    print(f"Done {n} calls; ledger spent ${led.spent()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
