"""Perturb y_* of all rows in seasons >= 2023 (and the whole table's future) and refit the additive QR for season 2022;
predictions for 2022 must be identical to the saved aqr. Also checks that 2022 predictions replicate the saved file."""
import json, sys
import numpy as np, pandas as pd
from apex import ROOT
from labs.football.phase2 import players as P
from labs.mathematics.phase3 import exp_qr_nfl as X
stat = sys.argv[1] if len(sys.argv) > 1 else "rec_yds"
t = X.table()
cfg = json.loads((P.HERE / "players_config.json").read_text())["stats"][stat]["baseline"]
spec = P.SPEC[stat]
priors = P.rate_prior(t, stat)
cond = P.population(t, spec[6]) & (t.played == 1)
cols = P.features(stat)
sel = json.loads((X.C.RES / f"{X.EID[stat]}_selection.json").read_text())["best"]
lam, smo, tr_ = sel
s = 2022
a, b = t[cond & (t.season < s)], t[cond & (t.season == s)]
q0 = X.fit_predict(a, b, stat, cfg, priors, cols, lam, smo, tr_)
t2 = t.copy()
rng = np.random.default_rng(1)
for c in [c for c in t2.columns if c.startswith("y_")]:
    m = t2.season >= 2023
    t2.loc[m, c] = rng.permutation(t2.loc[m, c].to_numpy())
priors2 = P.rate_prior(t2, stat)
a2, b2 = t2[cond & (t2.season < s)], t2[cond & (t2.season == s)]
q1 = X.fit_predict(a2, b2, stat, cfg, priors2, cols, lam, smo, tr_)
saved = pd.read_parquet(ROOT / f"artifacts/predictions/{X.EID[stat]}.parquet")
saved = saved[saved.season == s].set_index("event_id").loc[b.event_id.to_numpy()]
qs = np.stack(saved.q__aqr.to_numpy())
print(stat, "perturbed-vs-orig max abs diff", float(np.abs(q0 - q1).max()), "| orig-vs-saved max abs diff (saved rounded 2dp)", float(np.abs(np.round(q0, 2) - qs).max()), "n", len(b))
