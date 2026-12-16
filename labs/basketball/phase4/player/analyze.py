"""Aggregation for BB-E59/E60/E65/E66 (stage val|test): paired date-cluster bootstrap, Holm."""
import json, sys
import numpy as np, pandas as pd
from labs.basketball.phase4.player import common as C
from labs.basketball.phase3.minutes import data as D


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for r, i in enumerate(o):
        run = max(run, (m - r) * p[i]); adj[i] = min(1, run)
    return adj


def part_tables(stage):
    f = C.load(); y = f.played.to_numpy()
    ch = json.load(open(C.OUT / "frozen_part.json"))
    seasons = C.VAL if stage == "val" else C.TEST
    sel = f.season.isin(seasons).to_numpy()
    def p_of(name):
        return np.concatenate([np.load(C.OUT / f"part_{stage}_{name}_{ch[name]}_{s}.npy") for s in seasons])
    ys = y[sel]; dates = f.date.to_numpy()[sel]
    loss = {n: C.ll_each(ys, p_of(n)) for n in C.SETS}
    return f[sel], loss, dates


def main(stage):
    f, loss, dates = part_tables(stage)
    rows = []
    for n, l in loss.items():
        rows.append({"set": n, "logloss": l.mean(), **{k: v for k, v in C.boot(l - loss["full"], dates).items() if k in ("mean", "lo", "hi", "p")}})
    df = pd.DataFrame(rows).rename(columns={"mean": "minus_full", "lo": "ci_lo", "hi": "ci_hi"})
    d = df[df.set.str.startswith("drop_")].copy(); d["p_holm"] = holm(d.p.to_numpy()); df = df.merge(d[["set", "p_holm"]], on="set", how="left")
    # add-one-in versus base
    for i, r in df.iterrows():
        if r.set.startswith("add_"):
            b = C.boot(loss["base"] - loss[r.set], dates); df.loc[i, ["gain_vs_base", "gain_lo", "gain_hi"]] = [b["mean"], b["lo"], b["hi"]]
    print(df.round(5).to_string())
    df.to_csv(C.OUT / f"part_table_{stage}.csv", index=False)


if __name__ == "__main__" and len(sys.argv) == 2:
    main(sys.argv[1])


def main_min(stage):
    from labs.basketball.phase4.player import min_ablate as MA
    f = C.load(); ch = json.load(open(C.OUT / "frozen_min.json"))
    seasons = C.VAL if stage == "val" else C.TEST
    def get(name, kind):
        a = [np.load(C.OUT / f"min_{stage}_{name}_{kind}_{ch[f'{name}|{kind}']}_{s}.npz") for s in seasons]
        return np.concatenate([x["idx"] for x in a]), np.concatenate([x["cond"] for x in a]), np.concatenate([x["unc"] for x in a]), np.mean([x["mae"] for x in a])
    ref = get("full", "gbm"); dates = f.date.to_numpy()[ref[0]]
    rows = []
    for kind in ("gbm", "ridge"):
        for name in MA.SETS:
            idx, cond, unc, mae = get(name, kind)
            assert (idx == ref[0]).all()
            ok = ~np.isnan(ref[1])
            bc = C.boot((cond - ref[1])[ok], dates[ok]); bu = C.boot(unc - ref[2], dates)
            rows.append({"kind": kind, "set": name, "cond": np.nanmean(cond), "unc": unc.mean(), "mae": mae,
                         "d_cond": bc["mean"], "c_lo": bc["lo"], "c_hi": bc["hi"], "p_cond": bc["p"], "d_unc": bu["mean"], "u_lo": bu["lo"], "u_hi": bu["hi"], "p_unc": bu["p"]})
    df = pd.DataFrame(rows)
    g = df[(df.kind == "gbm") & df.set.str.startswith("drop_")]
    df["p_holm_cond"] = np.nan; df.loc[g.index, "p_holm_cond"] = holm(g.p_cond.to_numpy())
    print(df.round(4).to_string()); df.to_csv(C.OUT / f"min_table_{stage}.csv", index=False)


if __name__ == "__main__" and len(sys.argv) > 2 and sys.argv[2] == "min":
    main_min(sys.argv[1])
