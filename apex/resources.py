"""Resource-aware execution for heavy numerical jobs.

    uv run python -m apex.resources status
    uv run python -m apex.resources run [--slots N] [--name NAME] -- <command ...>

`run` waits for a free "heavy job" slot (default max 2 at once, by file locks in artifacts/.slots/), lowers the
process priority (nice 10) so the scheduled forecasting cycle keeps priority, and caps BLAS/OpenMP threads.
Slots are released automatically when the job exits or the holder dies (kernel-held file locks).
Lightweight work (documentation, audits that only rescore saved predictions) does not need a slot.
"""
import argparse, fcntl, json, os, shutil, subprocess, sys, time
from contextlib import contextmanager
from pathlib import Path
from . import ROOT

SLOT_DIR = ROOT / "artifacts" / ".slots"
MAX_HEAVY = 2


def cores() -> int:
    return os.cpu_count() or 1


def load_average() -> float:
    return os.getloadavg()[0]


def disk_free_gb(path: Path = ROOT) -> float:
    return shutil.disk_usage(path).free / 1e9


@contextmanager
def heavy_slot(name: str = "job", limit: int = MAX_HEAVY, poll: float = 5.0, timeout: float | None = None):
    """Block until one of `limit` slots is free; yield the slot index."""
    SLOT_DIR.mkdir(parents=True, exist_ok=True)
    start = time.time()
    while True:
        for i in range(limit):
            f = open(SLOT_DIR / f"slot{i}.lock", "a+")
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                f.close()
                continue
            f.seek(0); f.truncate(); f.write(json.dumps({"name": name, "pid": os.getpid(), "since": time.time()})); f.flush()
            try:
                yield i
            finally:
                fcntl.flock(f, fcntl.LOCK_UN); f.close()
            return
        if timeout is not None and time.time() - start > timeout:
            raise TimeoutError(f"no heavy-job slot free after {timeout}s")
        time.sleep(poll)


def slot_status(limit: int = MAX_HEAVY) -> list[dict]:
    out = []
    for i in range(limit):
        p = SLOT_DIR / f"slot{i}.lock"
        if not p.exists():
            out.append({"slot": i, "busy": False}); continue
        f = open(p, "a+")
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(f, fcntl.LOCK_UN)
            out.append({"slot": i, "busy": False})
        except OSError:
            f.seek(0)
            try:
                info = json.loads(f.read() or "{}")
            except ValueError:
                info = {}
            out.append({"slot": i, "busy": True, **info})
        finally:
            f.close()
    return out


def status() -> dict:
    return {"cores": cores(), "load_1m": round(load_average(), 2), "disk_free_gb": round(disk_free_gb(), 1),
            "max_heavy_jobs": MAX_HEAVY, "slots": slot_status(), "thread_caps": {k: os.environ.get(k) for k in (
                "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}}


def main(argv=None):
    ap = argparse.ArgumentParser(prog="apex.resources")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status")
    r = sub.add_parser("run")
    r.add_argument("--slots", type=int, default=MAX_HEAVY)
    r.add_argument("--name", default="job")
    r.add_argument("--nice", type=int, default=10)
    r.add_argument("command", nargs=argparse.REMAINDER)
    a = ap.parse_args(argv)
    if a.cmd == "status":
        print(json.dumps(status(), indent=1)); return 0
    cmd = [c for c in a.command if c != "--"] if a.command and a.command[0] == "--" else a.command
    if not cmd:
        ap.error("no command")
    with heavy_slot(a.name, a.slots):
        env = dict(os.environ)
        for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
            env.setdefault(v, "2")
        return subprocess.call(["nice", "-n", str(a.nice), *cmd], env=env, cwd=ROOT)


if __name__ == "__main__":
    sys.exit(main())
