"""Append-only, hash-chained prospective forecast ledger. Forecasts are never edited; outcomes live in a separate file."""
import fcntl, hashlib, json
from datetime import datetime, timezone
from . import LEDGER

FORECASTS = LEDGER / "forecasts.jsonl"
OUTCOMES = LEDGER / "outcomes.jsonl"
REQUIRED = ["event_id", "sport", "event_start", "description", "model_version", "experiment_id",
            "information_cutoff", "distribution", "assumptions", "missing_information", "limitations",
            "factors", "data_completeness"]

class LedgerError(AssertionError):
    """Raised explicitly (never via `assert`, which `python -O` strips)."""

def _require(cond, msg):
    if not cond:
        raise LedgerError(msg)

def _hash(rec): return hashlib.sha256(json.dumps(rec, sort_keys=True).encode()).hexdigest()
def _read(path): return [json.loads(l) for l in path.read_text().splitlines() if l] if path.exists() else []
def _ts(s):
    t = datetime.fromisoformat(s.replace("Z", "+00:00"))
    _require(t.tzinfo, f"timestamp needs a timezone: {s}")
    return t

def _protect(path):
    if path.parent == LEDGER:
        from .data import protect
        protect(path, append_only=True)

def _key(r): return (r["event_id"], r.get("model_version"), r.get("horizon"))

def _append_many(path, payloads, key):
    """Append under one lock; the first record for a key stands. Returns (records, n_new)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a+") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.seek(0)
        recs = [json.loads(l) for l in f.read().splitlines() if l]
        seen = {key(r): r for r in recs}
        prev, seq, out, new = recs[-1]["hash"] if recs else "0" * 64, len(recs), [], []
        for payload in payloads:
            k = key(payload)
            if k in seen:
                out.append(seen[k])
                continue
            rec = {**payload, "seq": seq, "prev_hash": prev}
            rec.pop("hash", None)
            rec["hash"] = _hash(rec)
            new.append(json.dumps(rec, sort_keys=True) + "\n")
            seen[k], prev, seq = rec, rec["hash"], seq + 1
            out.append(rec)
        f.write("".join(new))
    _protect(path)
    return out, len(new)

def _check(forecast, now):
    missing = [k for k in REQUIRED if k not in forecast]
    _require(not missing, f"forecast missing {missing}")
    _require(_ts(forecast["event_start"]) > now, "refusing: event has already started")
    _require(_ts(forecast["information_cutoff"]) <= now, "information cutoff is in the future")

def record_many(items: list) -> tuple:
    """Validate and record forecasts. `horizon` (e.g. 'T-24h', 'T-2h') allows one vintage per horizon.
    Items whose event has already started are refused. Returns (records, n_new, n_refused)."""
    now = datetime.now(timezone.utc)
    good, refused = [], 0
    for f in items:
        try:
            _check(f, now)
        except Exception:  # one malformed item must not drop the batch
            refused += 1
            continue
        good.append({**f, "generated_at": now.isoformat()})  # caller cannot backdate
    recs, n = _append_many(FORECASTS, good, _key)
    return recs, n, refused

def record(forecast: dict) -> dict:
    now = datetime.now(timezone.utc)
    _check(forecast, now)
    return _append_many(FORECASTS, [{**forecast, "generated_at": now.isoformat()}], _key)[0][0]

def record_outcomes(items: list) -> int:
    """items: (event_id, outcome, source). The first recorded outcome stands."""
    now = datetime.now(timezone.utc)
    unstarted = {r["event_id"] for r in _read(FORECASTS) if _ts(r["event_start"]) > now}  # no result can exist yet
    return _append_many(OUTCOMES, [{"event_id": e, "outcome": o, "source": s, "recorded_at": now.isoformat()}
                                   for e, o, s in items if e not in unstarted],
                        lambda r: r["event_id"])[1]

def record_outcome(event_id: str, outcome: dict, source: str) -> int:
    return record_outcomes([(event_id, outcome, source)])

def anchor() -> dict:
    """Pin the current head hash so truncation or rewriting is detectable (commit anchors to git)."""
    recs = _read(FORECASTS)
    a = {"at": datetime.now(timezone.utc).isoformat(), "count": len(recs), "head": recs[-1]["hash"] if recs else None}
    path = FORECASTS.parent / "anchors.jsonl"
    with open(path, "a") as f:
        f.write(json.dumps(a) + "\n")
    _protect(path)
    return a

def verify(path=None) -> int:
    path = path or FORECASTS
    prev = "0" * 64
    recs = _read(path)
    for i, r in enumerate(recs):
        body = {k: v for k, v in r.items() if k != "hash"}
        _require(r["seq"] == i and r["prev_hash"] == prev and r["hash"] == _hash(body), f"ledger broken at {i}")
        if "event_start" in r:
            _require(_ts(r["generated_at"]) < _ts(r["event_start"]), f"forecast {i} generated after event start")
        prev = r["hash"]
    if path == FORECASTS:  # anchors pin the forecast chain only
        for a in _read(path.parent / "anchors.jsonl"):
            _require(a["count"] <= len(recs) and (a["count"] == 0 or recs[a["count"] - 1]["hash"] == a["head"]),
                     "ledger truncated or rewritten since an anchor")
    return len(recs)

def forecasts(): return _read(FORECASTS)
def outcomes(): return _read(OUTCOMES)
