"""Audit batch two: effect of the disclosed suspended-game defect (36 of 27,619 MLB games keyed to their original date).

Two measurements, both with the auditor's own scoring code:
 A. EXCLUSION on the saved lab predictions: drop every scored row whose game involves a team of a suspended game
    while its original-to-resumption window is open (the only rows whose as-of features can contain resumed-part
    information through team, pitcher or batter history). Reports the primary-minus-baseline delta on the remaining rows.
 B. RERUN in a scratch copy of the repo in which suspended games are removed from every history and from scoring
    (labs/baseball/phase2/data.py patched in the copy only; pamodel, players and team rerun). The delta is compared on the
    rows common to the original and the rerun.
  uv run python -m labs.audit.phase2.mlb_susp_compare <scratch repo> <original predictions dir>
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from apex import ROOT
from labs.audit.phase2.b2_rescore import boot, loss_each
from labs.baseball.common import gameinfo

HERE = ROOT / "labs" / "audit" / "phase2"
IDS = [f"MLB-E{i:02d}" for i in range(8, 20)]


def gid_of(eid, ev):
    if eid == "MLB-E15":
        return ev.str.extract(r"^(.+)-p\d+$")[0]
    if eid in ("MLB-E16",):
        return ev
    if eid in ("MLB-E17", "MLB-E18"):
        return ev.str.extract(r"^(.+)-[ha]$")[0]
    return ev.str.split(":").str[0]


def windows():
    g = gameinfo()
    s = g[g.suspend.notna()].copy()
    s["resume"] = pd.to_datetime(s.suspend.astype(int).astype(str), format="%Y%m%d")
    return s[["gid", "date", "resume", "hometeam", "visteam"]], g.set_index("gid")[["date", "hometeam", "visteam"]]


def delta(eid, df, meta, mask=None):
    d = df[df.split == "test"]
    if mask is not None:
        d = d[mask[d.index]]
    d = d.reset_index(drop=True)
    e15 = eid == "MLB-E15"
    a = loss_each(meta["task"], d, meta["primary"], meta, e15)
    b = loss_each(meta["task"], d, meta["baseline"], meta, e15)
    day = pd.to_datetime(d.event_time).dt.strftime("%Y-%m-%d").to_numpy()
    r = boot(a - b, day)
    return {"mean": r["mean"], "lo": r["lo"], "hi": r["hi"], "n": r["n"]}


def main(scratch, orig):
    scratch, orig = Path(scratch), Path(orig)
    sus, ginfo = windows()
    out = {"suspended_games": len(sus), "in_test_period": int((sus.date >= "2024-01-01").sum())}
    for eid in IDS:
        meta = json.loads((ROOT / "research" / "experiments" / f"{eid}.json").read_text())
        a = pd.read_parquet(orig / f"{eid}.parquet").reset_index(drop=True)
        res = {"original_all_rows": delta(eid, a, meta)}
        # A. exclusion
        gid = gid_of(eid, a.event_id)
        d0 = pd.to_datetime(a.event_time).dt.tz_localize(None).dt.normalize() if pd.to_datetime(a.event_time).dt.tz is None \
            else pd.to_datetime(a.event_time).dt.tz_convert(None).dt.normalize()
        bad = np.zeros(len(a), bool)
        home = gid.map(ginfo.hometeam.to_dict())
        away = gid.map(ginfo.visteam.to_dict())
        for r in sus.itertuples():
            inwin = (d0 >= r.date) & (d0 <= r.resume)
            teams = home.isin([r.hometeam, r.visteam]) | away.isin([r.hometeam, r.visteam])
            bad |= (inwin & teams).to_numpy()
        res["rows_excluded_by_window"] = int(bad[(a.split == "test").to_numpy()].sum())
        res["after_exclusion"] = delta(eid, a, meta, ~pd.Series(bad))
        # B. rerun on common rows
        f = scratch / "repo" / "artifacts" / "predictions" / f"{eid}.parquet"
        if f.exists():
            b = pd.read_parquet(f).reset_index(drop=True)
            common = set(a.event_id) & set(b.event_id)
            ma = a.event_id.isin(common)
            mb = b.event_id.isin(common)
            res["common_rows"] = int(ma[(a.split == "test")].sum())
            res["original_on_common"] = delta(eid, a, meta, ma)
            res["rerun_on_common"] = delta(eid, b, meta, mb)
            # max change in the primary and baseline probabilities on common rows
            ka = a[ma].set_index("event_id")
            kb = b[mb].set_index("event_id").reindex(ka.index)
            for name in (meta["primary"], meta["baseline"]):
                col = {"binary": "p__", "count": "pmf__", "quantile": "q__"}[meta["task"]] + name
                if meta["task"] == "binary":
                    res[f"max_abs_change_{name}"] = float(np.abs(ka[col] - kb[col]).max())
                else:
                    x, y = np.stack(ka[col].to_numpy()), np.stack(kb[col].to_numpy())
                    res[f"max_abs_change_{name}"] = float(np.abs(x - y).max())
        out[eid] = res
        print(eid, json.dumps({k: (round(v["mean"], 5) if isinstance(v, dict) else v) for k, v in res.items()}),
              flush=True)
    (HERE / "mlb_susp_compare.json").write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main(*sys.argv[1:3])
