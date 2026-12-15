"""Forecast-ledger demo: hash chain, no backdating, first-record-wins, tamper detection, anchors.

    uv run python examples/ledger_demo.py

Uses a TEMPORARY directory only. The module-level paths of `apex.ledger` are redirected for this process, so
`artifacts/ledger/` (the real ledger, if your checkout has one) is never opened for writing. The script also asserts
whether the real ledger files changed while it ran (they never do because of this script). Takes about 4 seconds (it waits for a toy game to start).
"""
import hashlib, json, sys, tempfile, time
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # run from anywhere without installing
from apex import ledger  # noqa: E402

REAL = ledger.LEDGER  # remembered only to prove it was not touched


def fingerprint():
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(REAL.glob("*.jsonl"))} if REAL.exists() else {}


def forecast(event_id, start, p_home, model_version="demo-v1", horizon=None):
    now = datetime.now(timezone.utc)
    f = {"event_id": event_id, "sport": "demo", "event_start": start.isoformat(), "description": "toy game",
         "model_version": model_version, "experiment_id": "NONE", "information_cutoff": (now - timedelta(minutes=1)).isoformat(),
         "distribution": {"p_home": p_home}, "assumptions": ["synthetic"], "missing_information": ["everything"],
         "limitations": ["demo only"], "factors": {}, "data_completeness": "none: toy example"}
    if horizon:
        f["horizon"] = horizon
    return f


def expect_error(label, fn):
    try:
        fn()
    except ledger.LedgerError as e:
        print(f"  refused as designed ({label}): {e}")
    else:
        raise SystemExit(f"UNEXPECTED: {label} was accepted")


def main():
    before = fingerprint()
    with tempfile.TemporaryDirectory(prefix="apex-ledger-demo-") as tmp:
        tmp = Path(tmp)
        assert REAL.resolve() not in tmp.resolve().parents and tmp.resolve() != REAL.resolve()
        ledger.FORECASTS, ledger.OUTCOMES = tmp / "forecasts.jsonl", tmp / "outcomes.jsonl"  # the only redirection needed
        print(f"temporary ledger: {ledger.FORECASTS}")

        soon = datetime.now(timezone.utc) + timedelta(seconds=3)
        later = datetime.now(timezone.utc) + timedelta(days=2)
        print("\n1. record forecasts for events that have not started")
        a = ledger.record(forecast("demo-1", soon, 0.62))
        b = ledger.record(forecast("demo-2", later, 0.40))
        print(f"  seq {a['seq']} hash {a['hash'][:12]}...  prev {a['prev_hash'][:12]}...")
        print(f"  seq {b['seq']} hash {b['hash'][:12]}...  prev {b['prev_hash'][:12]}... (= previous hash: the chain)")
        print(f"  generated_at is set by the ledger, not the caller: {a['generated_at']}")

        print("\n2. the first record for (event, model_version, horizon) stands")
        again = ledger.record(forecast("demo-1", soon, 0.99))
        print(f"  re-recording demo-1 with p_home 0.99 returned the ORIGINAL record (p_home {again['distribution']['p_home']}); "
              f"ledger length {len(ledger.forecasts())}")
        ledger.record(forecast("demo-1", soon, 0.55, horizon="T-6h"))
        print(f"  a different horizon is a separate vintage; ledger length {len(ledger.forecasts())}")

        print("\n3. no backdating: events that already started are refused")
        expect_error("started event", lambda: ledger.record(forecast("demo-3", datetime.now(timezone.utc) - timedelta(hours=1), 0.5)))

        print("\n4. verify the chain and pin an anchor")
        print(f"  verify() -> {ledger.verify()} records OK")
        print(f"  anchor() -> {ledger.anchor()}")

        print("\n5. outcomes live in a separate file; none can exist before the event starts")
        print(f"  outcome offered for the future event demo-2: recorded {ledger.record_outcome('demo-2', {'home_score': 1, 'away_score': 0}, 'demo')}")
        time.sleep(max(0.0, (soon - datetime.now(timezone.utc)).total_seconds()) + 0.5)
        n = ledger.record_outcome("demo-1", {"home_score": 101, "away_score": 99}, "demo")
        print(f"  after the toy game started: recorded {n}; a second outcome for it is ignored "
              f"(recorded {ledger.record_outcome('demo-1', {'home_score': 0, 'away_score': 0}, 'demo')})")
        p = ledger.forecasts()[0]["distribution"]["p_home"]
        o = ledger.outcomes()[0]["outcome"]
        print(f"  Brier score of the stored forecast {p} vs outcome {int(o['home_score'] > o['away_score'])}: "
              f"{(p - int(o['home_score'] > o['away_score'])) ** 2:.4f}")

        print("\n6. tampering is detected")
        orig = ledger.FORECASTS.read_text().splitlines()
        rec = json.loads(orig[0])
        rec["distribution"]["p_home"] = 0.99  # rewrite history
        ledger.FORECASTS.write_text("\n".join([json.dumps(rec, sort_keys=True)] + orig[1:]) + "\n")
        expect_error("edited record", ledger.verify)

        ledger.FORECASTS.write_text("\n".join(orig[:1] + orig[2:]) + "\n")  # drop the middle record
        expect_error("deleted record", ledger.verify)
        ledger.FORECASTS.write_text("\n".join(orig[:2]) + "\n")  # truncate the tail: the chain is intact, the anchor is not
        expect_error("truncated tail, caught by the anchor", ledger.verify)
    note = ("no real ledger in this checkout" if not before else
            "real ledger untouched by this script" + ("" if fingerprint() == before else
                                                       " (it changed meanwhile: another process, e.g. the scheduler, appended)"))
    print(f"\nThe temporary ledger is deleted; {note}.")


if __name__ == "__main__":
    main()
