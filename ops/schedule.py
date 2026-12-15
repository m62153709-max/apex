"""Install or remove the macOS LaunchAgent that runs `python -m apex.daily`.

    uv run python ops/schedule.py install | uninstall | status

Runs at 07:00, 11:00, 15:00, 17:30, 19:00 and 22:00 local time, only while you are logged in.
Asleep: launchd runs one catch-up cycle on wake. Powered off or logged out: the slot is lost.
Offline: plugins fail for that cycle (see artifacts/export/ops.json). A game that has started is never forecast.
"""
import plistlib, subprocess, sys, os
from pathlib import Path

LABEL = "local.apex.daily"
ROOT = Path(__file__).resolve().parent.parent
PLIST = Path.home() / "Library" / "LaunchAgents" / f"{LABEL}.plist"
TIMES = [(7, 0), (11, 0), (15, 0), (17, 30), (19, 0), (22, 0)]

def config():
    log = str(ROOT / "artifacts" / "daily.log")
    return {"Label": LABEL, "ProgramArguments": [str(ROOT / ".venv" / "bin" / "python"), "-m", "apex.daily"],
            "WorkingDirectory": str(ROOT), "StandardOutPath": log, "StandardErrorPath": log,
            "ProcessType": "Standard",
            "EnvironmentVariables": {v: "2" for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")},
            "StartCalendarInterval": [{"Hour": h, "Minute": m} for h, m in TIMES]}

def ctl(*args):
    try:
        return subprocess.run(["launchctl", *args], capture_output=True, text=True)
    except FileNotFoundError:   # not macOS: no launchd; callers treat a non-zero return as "not loaded"
        return subprocess.CompletedProcess(["launchctl", *args], 127, "", "launchctl not found (not macOS)")

def main(cmd):
    domain = f"gui/{os.getuid()}"
    if cmd == "install":
        PLIST.parent.mkdir(parents=True, exist_ok=True)
        ctl("bootout", f"{domain}/{LABEL}")
        PLIST.write_bytes(plistlib.dumps(config()))
        r = ctl("bootstrap", domain, str(PLIST))
        print(f"installed {PLIST}" if r.returncode == 0 else f"failed: {r.stderr}")
    elif cmd == "uninstall":
        ctl("bootout", f"{domain}/{LABEL}")
        PLIST.unlink(missing_ok=True)
        print("removed")
    else:
        r = ctl("print", f"{domain}/{LABEL}")
        print("\n".join(l for l in r.stdout.splitlines() if "state" in l or "runs" in l or "last exit" in l) or "not installed")

if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "status")
