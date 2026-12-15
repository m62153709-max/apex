"""Leakage perturbation for bb_perf filters: permute outcomes (stat, minutes, played) of every row tipping at or after T;
filter states (S1,S2), usage ratio and design columns for rows up to the first tip at T must be unchanged, for the Gamma-Poisson
filter (pts, with decomposition Beta-Binomial pieces) at fixed hyper-parameters. `uv run python -m labs.audit.phase3_bb.leak_perf`"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from labs.basketball.phase3.perf import core as C

T = pd.Timestamp("2025-12-15T00:00Z")


def main():
    f = C.load()
    tip = pd.to_datetime(f.tip, utc=True)
    first = tip[tip >= T].min()
    m_ok = (tip <= first).to_numpy()
    rng = np.random.default_rng(3)
    res = {"rows_up_to_first": int(m_ok.sum()), "rows_perturbed": int((tip >= T).sum())}
    st = C.Struct(f)
    mu_g = np.full(len(f), 0.5)
    th = (0.97, 0.4, 20.0, 150.0)

    def run(ff, stt, ycol):
        y, m = ff[ycol].to_numpy(float), ff["min"].to_numpy(float)
        return C.run_filter(stt, y, m, mu_g, *th)
    a1, a2 = run(f, st, "pts")
    # perturb
    g = f.copy()
    late = (tip >= T).to_numpy()
    for c in ["pts", "min", "played", "fg3m", "fg3a", "reb", "ast", "fta", "ftm", "a2", "m2"]:
        g.loc[late, c] = rng.permutation(g.loc[late, c].to_numpy())
    st2 = C.Struct(g)
    b1, b2 = run(g, st2, "pts")
    res["filter_max_abs_S1_S2_early_rows"] = [float(np.max(np.abs(a1[m_ok] - b1[m_ok]))), float(np.max(np.abs(a2[m_ok] - b2[m_ok])))]
    res["filter_max_abs_S1_late_rows"] = float(np.max(np.abs(a1[late] - b1[late])))
    # decomposition filter
    k, a = "fg3m", "fg3a"
    r1 = C.run_filter(st, f[k].to_numpy(float), f[a].to_numpy(float), mu_g, 0.995, 0.9, 300.0, 60.0)
    r2 = C.run_filter(st2, g[k].to_numpy(float), g[a].to_numpy(float), mu_g, 0.995, 0.9, 300.0, 60.0)
    res["bb_filter_max_abs_early_rows"] = float(max(np.max(np.abs(r1[0][m_ok] - r2[0][m_ok])), np.max(np.abs(r1[1][m_ok] - r2[1][m_ok]))))
    # design columns / usage ratio use only pre-game quantities: they must not depend on outcomes
    g["usage_r"] = C.usage_ratio(g)
    res["usage_ratio_max_abs_diff_all_rows"] = float(np.max(np.abs(g.usage_r.to_numpy() - f.usage_r.to_numpy())))
    cols_out = ["pts", "reb", "ast", "fg3a", "fg3m", "min", "played", "fta", "ftm", "a2", "m2"]
    res["design_columns_reference_outcomes"] = [c for c in ["home", "rest", "playoff", "allow_pts", "opp_pace", "exp_pts", "exp_margin", "usage_r", "em1", "em2", "q_prior", "w_use"] if c in cols_out]
    print(res)
    Path("labs/audit/phase3_bb/leak_perf.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
