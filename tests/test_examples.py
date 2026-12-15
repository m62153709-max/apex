"""The public examples must run from a clean checkout with no private data, and must not touch the real ledger."""
import subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def run(name):
    r = subprocess.run([sys.executable, str(ROOT / "examples" / name)], cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stdout + r.stderr
    return r.stdout


def test_quickstart_runs_and_reports_proper_scores():
    out = run("quickstart.py")
    assert "log loss" in out and "Kalman - Elo" in out and "synthetic" in out
    # deterministic seed: the filter must beat the constant baseline in the synthetic world it was built for
    line = next(l for l in out.splitlines() if l.strip().startswith("Kalman - home-rate baseline"))
    assert "interval excludes 0" in line


def test_ledger_demo_uses_a_temporary_ledger():
    real = ROOT / "artifacts" / "ledger"
    sizes = {p: p.stat().st_size for p in real.glob("*.jsonl")} if real.exists() else {}
    out = run("ledger_demo.py")
    assert "temporary ledger:" in out and "ledger broken at" in out and "truncated or rewritten since an anchor" in out
    assert str(real) not in out
    # the scheduler may legitimately append between the two reads, but never shrink or rewrite
    assert all(p.stat().st_size >= n for p, n in sizes.items())
