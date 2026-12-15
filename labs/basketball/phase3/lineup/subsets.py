"""Secondary analysis (BB-E45 numbers, not a separate saved prediction file): ablation pairs and roster-change subsets on test."""
import json
import numpy as np
import pandas as pd
from labs.basketball.phase3.lineup import exp_team3 as X, gamefeat as GF
from labs.basketball.phase3.lineup.stints import OUT


def main():
    f = GF.player_rows()
    f["rank"] = f.groupby(["game_id", "team_id"]).w_rc.rank(ascending=False, method="first")
    top_out = f[(f["rank"] <= 8) & (f.p_play < 0.3)].game_id.unique()
    newp = f[(f.new_team == 1) & (f["rank"] <= 8)].game_id.unique() if "new_team" in f else np.array([])
    res = {}
    for kind in ("win", "margin"):
        df = pd.read_parquet(OUT / f"walk_pre_{kind}.parquet")
        bin_ = kind == "win"
        t = df[df.split == "test"]
        gid = t.event_id.astype(int).to_numpy()
        masks = {"all": np.ones(len(t), bool), "top8_out": np.isin(gid, top_out), "top8_present": ~np.isin(gid, top_out), "new_team_top8": np.isin(gid, newp)}
        vals = json.loads((OUT / f"val_pre_{kind}.json").read_text())
        base = X.best_wowy(vals) if hasattr(X, "best_wowy") else None
        from labs.basketball.phase3.lineup.finalize import best_wowy
        base = best_wowy(vals)
        pairs = [("bpm_net_inj", base), ("bpm_net_inj", "ridge_net_inj"), ("kalman_net_inj", "ridge_net_inj"), ("ridge_static_net_inj", "ridge_net_inj"),
                 ("ridge_net_inj", base), ("bpm_net_inj", "full_plus_injury"), ("kalman_bpmnew_net_inj", "kalman_net_inj"), ("bpm_od_inj", "bpm_net_inj")]
        r = {"n": {k: int(m.sum()) for k, m in masks.items()}, "abs_test": {n: float(X.each(df, n, bin_).mean()) for n in vals}}
        for a, b in pairs:
            for k, m in masks.items():
                if m.sum() > 50:
                    c = X.contrast(df, a, b, bin_, m)
                    r[f"{a}-{b}|{k}"] = [round(c["mean"], 5), [round(x, 5) for x in c["ci95"]]]
        res[kind] = r
    (OUT / "subset_results.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "abs_test"} for k, v in res.items()}, indent=1))
    print({k: {n: round(x, 5) for n, x in v["abs_test"].items() if n in ("full", "full_plus_injury", "wowy_injury_E17", "bpm_net_inj", "ridge_net_inj", "kalman_net_inj")} for k, v in res.items()})


main()
