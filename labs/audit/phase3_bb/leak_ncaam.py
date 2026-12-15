"""Leakage perturbation for the NCAAM filter, tuned Elo and heads. Permute final margins/scores of all games on/after T0 (also
dropping nothing else); signals of games dated <= T0 must be unchanged. Heads: permute margins of seasons >= 2021; all 2020
head predictions must be unchanged. `OMP_NUM_THREADS=1 uv run python -m labs.audit.phase3_bb.leak_ncaam`"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from labs.basketball.phase3.ncaam import data as D, kf, elo2, signals as S, stage

T0 = "2019-12-15"


def perturb(g, mask, rng):
    g = g.copy()
    idx = np.flatnonzero(mask)
    for pair in (["home_score", "away_score"],):
        perm = rng.permutation(idx)
        g.iloc[idx, [g.columns.get_loc(c) for c in pair]] = g.iloc[perm, [g.columns.get_loc(c) for c in pair]].to_numpy()
    g["margin"] = g.home_score - g.away_score
    g["total"] = g.home_score + g.away_score
    g["y"] = (g.margin > 0).astype(float)
    return g


def main():
    g = D.games()
    g = g[g.season <= 2021].reset_index(drop=True)
    rng = np.random.default_rng(4)
    res = {}
    late = (pd.to_datetime(g.date_et) >= pd.Timestamp(T0)).to_numpy() & g.completed.to_numpy()
    g2 = perturb(g, late, rng)
    early = (pd.to_datetime(g.date_et) <= pd.Timestamp(T0)).to_numpy()
    pk, pe = S.best("kf"), S.best("elo")
    for name, mod, P, col in (("kf", kf, pk, ["mu", "v", "gp_h", "gp_a"]), ("elo", elo2, pe, ["elo", "gp_h", "gp_a"])):
        a, b = mod.run(g, P), mod.run(g2, P)
        res[name + "_max_abs_rows_dated_le_T0"] = {c: float(np.nanmax(np.abs(a.loc[early, c].to_numpy(float) - b.loc[early, c].to_numpy(float)))) for c in col}
        res[name + "_max_abs_rows_after"] = float(np.nanmax(np.abs(a.loc[~early, col[0]].to_numpy(float) - b.loc[~early, col[0]].to_numpy(float))))
        print(name, res, flush=True)
    # head leakage: perturb seasons >= 2021 margins, check 2020 predictions
    late2 = (g.season >= 2021).to_numpy() & g.completed.to_numpy()
    g3 = perturb(g, late2, rng)
    out = {}
    for tag, gg in (("orig", g), ("pert", g3)):
        r = kf.run(gg, pk)
        sig = gg.join(r)
        d, o = stage.eval_heads(sig, ["G0", "T1v"], [2020])
        out[tag] = o
    for h in ("G0", "T1v"):
        res[f"head_{h}_2020_max_abs_p_diff"] = float(np.abs(out["orig"][h].p.to_numpy() - out["pert"][h].p.to_numpy()).max())
        res[f"head_{h}_2020_n"] = int(len(out["orig"][h]))
    print(res)
    Path("labs/audit/phase3_bb/leak_ncaam.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
