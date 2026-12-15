"""BB Phase II leakage and reproducibility tests. `uv run python -m labs.audit.phase2.bb_leak`

1. Rebuild the H=1 player frame and compare it with the cached research frame.
2. Randomise every box score / result of games tipping at or after T (and drop rows, move players), rebuild, and
   require identical features (and candidate set) for all rows of games up to and including the first tip at T.
3. Same perturbation on the roster-impact (WOWY) values: months starting at or before T must not change."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from labs.basketball.phase2 import pipeline as P, research as R, roster as RO

T = pd.Timestamp("2025-12-15T00:00Z")
OUTCOME = ["min", "pts", "reb", "ast", "fg3a", "fg3m", "played"]


def perturb(g, p, seed=11):
    rng = np.random.default_rng(seed)
    g, p = g.copy(), p.copy()
    late = g.tip >= T
    done = late & g.completed
    for c in ["home_score", "away_score", "poss", "h_fg3a", "h_fg3m", "a_fg3a", "a_fg3m", "h_fga", "a_fga"]:
        if c in g:
            g.loc[done, c] = rng.permutation(g.loc[done, c].to_numpy())
    idx = p.index[p.game_id.isin(set(g.game_id[late]))]
    for c in ["minutes", "pts", "reb", "ast", "fg3a", "fg3m", "field_goals_attempted", "free_throws_attempted",
              "turnovers", "starter", "athlete_id", "athlete_display_name"]:
        if c in ("athlete_id", "athlete_display_name"):
            continue
        p.loc[idx, c] = rng.permutation(p.loc[idx, c].to_numpy())
    p = p.drop(rng.choice(idx.to_numpy(), size=int(0.3 * len(idx)), replace=False))
    return g, p.reset_index(drop=True)


def main():
    out = {}
    g, p, inj = R.base_data()
    st = P.status_for(inj, g, 1)
    f = P.frame(g, p, st, first_season=2015)
    cached = R.frame_at(1)
    key = ["game_id", "team_id", "athlete_id"]
    m = cached.merge(f, on=key, how="outer", suffixes=("_a", "_b"), indicator=True)
    both = m[m._merge == "both"]
    cols = [c for c in cached.columns if c not in key + ["tip", "name"]]
    diffs = {c: float(np.nanmax(np.abs(both[c + "_a"].to_numpy(float) - both[c + "_b"].to_numpy(float)))) for c in cols}
    out["rebuild"] = {"cached_rows": int(len(cached)), "rebuilt_rows": int(len(f)), "unmatched": int((m._merge != "both").sum()),
                      "max_abs_diff": max(diffs.values()), "columns_differing": {k: v for k, v in diffs.items() if v > 1e-3}}
    print(out["rebuild"], flush=True)

    g2, p2 = perturb(g, p)
    f2 = P.frame(g2, p2, st, first_season=2015)
    first = g.tip[(g.tip >= T)].min()
    a = f[f.tip <= first].sort_values(key).reset_index(drop=True)
    b = f2[f2.tip <= first].sort_values(key).reset_index(drop=True)
    same_rows = len(a) == len(b) and (a[key].to_numpy() == b[key].to_numpy()).all()
    feats = [c for c in a.columns if c not in key + ["tip", "name"] + OUTCOME]
    bad = {}
    if same_rows:
        for c in feats:
            d = np.nanmax(np.abs(a[c].to_numpy(float) - b[c].to_numpy(float)))
            if d > 1e-4:
                bad[c] = float(d)
    changed_target = int((a.min_x if "min_x" in a else a["min"]).to_numpy().__ne__(b["min"].to_numpy()).sum()) if same_rows else None
    out["perturbation"] = {"cutoff_first_tip": str(first), "rows_compared": int(len(a)), "rows_at_first_tip": int((a.tip == first).sum()),
                           "same_candidate_set": bool(same_rows), "features_changed": bad,
                           "targets_changed_at_cutoff_games": changed_target}
    print(out["perturbation"], flush=True)

    v, v2 = RO.wowy_values(p, g), RO.wowy_values(p2, g2)
    months = [m_ for m_ in v if m_ <= T.strftime("%Y-%m")]
    worst = 0.0
    for m_ in months:
        assert set(v[m_]) == set(v2[m_]), m_
        worst = max(worst, max(abs(v[m_][k][0] - v2[m_][k][0]) + abs(v[m_][k][1] - v2[m_][k][1]) for k in v[m_]))
    out["wowy_perturbation"] = {"months_checked": len(months), "max_abs_diff": float(worst)}
    print(out["wowy_perturbation"])

    # injury archive plausibility and operating-point coverage
    d = f[(f.season >= 2019)]
    out["status_played_rate"] = {str(k): round(float(v_), 4) for k, v_ in d.groupby("status").played.mean().items()}
    out["submitted_rate_by_season_h1"] = {str(k): round(float(v_), 4) for k, v_ in d.groupby("season").submitted.mean().items()}
    h24 = R.frame_at(24)
    out["submitted_rate_by_season_h24"] = {str(k): round(float(v_), 4) for k, v_ in h24[h24.season >= 2019].groupby("season").submitted.mean().items()}
    print(out["status_played_rate"], out["submitted_rate_by_season_h1"], out["submitted_rate_by_season_h24"])
    Path("labs/audit/phase2/bb_leak.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
