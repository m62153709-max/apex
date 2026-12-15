"""Minutes: validation-only selection and ablations (seasons 2023-24; walk-forward, train from 2020)."""
import json
import numpy as np
import pandas as pd
from labs.basketball.phase2.exp_player import one_row_per_player
from labs.basketball.phase3.minutes import data as D, features as FE, mrun as MR

def load():
    f = FE.build(1).reset_index(drop=True)
    oof = pd.read_parquet(D.P3 / "play_oof.parquet")
    f["p"] = oof.p.to_numpy()
    return f

def main():
    f = load()
    y = f["min"].to_numpy(float); p = f.p.to_numpy()
    res, tried = {}, 0
    mix = {"full": {}, "no_slack": {"flags": ("script", "work")}, "no_script": {"flags": ("slack", "work")},
           "no_work": {"flags": ("slack", "script")}, "no_mixture": {"freeze_mix": True},
           "homosked": {"hetero": False}, "vacfeat_not_slack": {"flags": ("script", "work"), "vacfeat": True},
           "lam1e-2": {"lam": 1e-2}, "lam1e-4": {"lam": 1e-4}, "alpha100": {"role_alpha": 100.0},
           "slack_only": {"flags": ("slack",)}}
    base = {"B2_s2020_b12_a10": dict(start=2020, bins=12, alpha=10.0), "B2_s2015_b12_a10": dict(start=2015, bins=12, alpha=10.0),
            "B2_s2020_b20_a10": dict(start=2020, bins=20, alpha=10.0), "B2_s2020_b6_a10": dict(start=2020, bins=6, alpha=10.0),
            "B2_s2020_b12_a100": dict(start=2020, bins=12, alpha=100.0), "B2_s2020_b12_a1": dict(start=2020, bins=12, alpha=1.0),
            "B2_noabs": dict(start=2020, bins=12, alpha=10.0, absence=False)}
    for s in D.SEASONS_VAL:
        te = (f.season == s).to_numpy(); tr = ((f.season >= 2020) & (f.season < s)).to_numpy()
        keep = one_row_per_player(f[f.season == s])
        idx = np.where(te)[0][keep]
        te2 = np.zeros(len(f), bool); te2[idx] = True
        ok = te2[te]
        pl = f.played.to_numpy()[te2] == 1
        for name, kw in mix.items():
            F, mdl = MR.run_mixture(f, p, tr, te, **kw); tried += 1
            F = F[ok]
            c, cov, _ = MR.scores(y[te2], p[te2], F)
            cc, ccov = MR.cond_scores(y[te2][pl], F[pl])
            res.setdefault(name, {}).setdefault("unc", []).append(float(c.mean()))
            res[name].setdefault("cond", []).append(float(cc.mean())); res[name].setdefault("cov80", []).append(float(cov.mean()))
        for name, kw in base.items():
            tr_b = ((f.season >= kw["start"]) & (f.season < s)).to_numpy() if False else (f.season < s).to_numpy()
            F, _ = MR.run_baseline(f, tr_b, te, **kw); tried += 1
            F = F[ok]
            c, cov, _ = MR.scores(y[te2], p[te2], F)
            cc, ccov = MR.cond_scores(y[te2][pl], F[pl])
            res.setdefault(name, {}).setdefault("unc", []).append(float(c.mean()))
            res[name].setdefault("cond", []).append(float(cc.mean())); res[name].setdefault("cov80", []).append(float(cov.mean()))
        print(s, {k: (round(v["unc"][-1], 4), round(v["cond"][-1], 4)) for k, v in res.items()}, flush=True)
        json.dump({"val": res, "n_variants": tried}, open(D.P3 / "min_val.json", "w"), indent=1)

if __name__ == "__main__":
    main()
