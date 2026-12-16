"""Scheduled archive of Open-Meteo weather FORECASTS for upcoming NFL games at fixed lead times (every 3 hours).

    uv run python ops/weather_archive.py            one run (refreshes the nflverse schedule under a dated name first)
    uv run python ops/weather_archive.py install|uninstall|status    LaunchAgent local.apex.weather

Only stadiums with a game inside a lead-time tolerance window are requested (one polite request each), so off-season/idle runs make
no weather requests. Output: data/processed/intelligence_p4/wx_forecast_archive.jsonl (forecast issue = our retrieval time).
"""
import plistlib, subprocess, sys, os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
LABEL = "local.apex.weather"
PLIST = Path.home() / "Library" / "LaunchAgents" / f"{LABEL}.plist"


def once():
    from labs.football.phase4.sources import nflverse as N
    from labs.intelligence.phase4.sources import open_meteo_forecast as W
    p = N.collect("games")
    rows = W.run(N.games(p), only_due=True)
    print(f"weather archive: {len(rows)} forecast rows")


def ctl(*a):
    try:
        return subprocess.run(["launchctl", *a], capture_output=True, text=True)
    except FileNotFoundError:
        return subprocess.CompletedProcess(a, 127, "", "launchctl not found")


def main(cmd):
    dom = f"gui/{os.getuid()}"
    if cmd == "install":
        cfg = {"Label": LABEL, "ProgramArguments": [str(ROOT / ".venv/bin/python"), str(ROOT / "ops/weather_archive.py")],
               "WorkingDirectory": str(ROOT), "StandardOutPath": str(ROOT / "artifacts/weather.log"),
               "StandardErrorPath": str(ROOT / "artifacts/weather.log"), "ProcessType": "Background", "StartInterval": 10800,
               "EnvironmentVariables": {v: "1" for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}}
        PLIST.parent.mkdir(parents=True, exist_ok=True); ctl("bootout", f"{dom}/{LABEL}")
        PLIST.write_bytes(plistlib.dumps(cfg)); r = ctl("bootstrap", dom, str(PLIST))
        print("installed" if r.returncode == 0 else f"failed: {r.stderr}")
    elif cmd == "uninstall":
        ctl("bootout", f"{dom}/{LABEL}"); PLIST.unlink(missing_ok=True); print("removed")
    elif cmd == "status":
        r = ctl("print", f"{dom}/{LABEL}")
        print("\n".join(l for l in r.stdout.splitlines() if "state" in l or "runs" in l or "last exit" in l) or "not installed")
    else:
        once()


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "run")
