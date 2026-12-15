"""Future-perturbation test of the tennis rating filters (dyn, elo3): flip winners/losers, scramble scores and ranks of
every match after a cut; predictions for matches before the cut must not change.  uv run python -m labs.audit.phase3.ten_leak"""
import json
import numpy as np
from apex import ROOT, PROCESSED
from labs.tennis.phase2 import model as P
from labs.tennis.phase3 import elo3, dyn, prep
out = {}
for tour in ("atp", "wta"):
    rat = json.loads((PROCESSED / "tennis_p3" / f"ratings_{tour}.json").read_text())
    A = prep.arrays(P.matches(tour))
    cut = np.where(A["season"] >= 2024)[0][0]
    rng = np.random.default_rng(2)
    B = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in A.items()}
    late = np.arange(A["n"]) >= cut
    flip = late & (rng.random(A["n"]) < 0.5)
    for a, b in (("w", "l"), ("rank_w", "rank_l"), ("age_w", "age_l")):
        B[a][flip], B[b][flip] = A[b][flip], A[a][flip]
    B["share"][late] = rng.permutation(A["share"][late]); B["ret"][late] = rng.permutation(A["ret"][late])
    r = {}
    for nm, fn, hp in (("elo", elo3.run, rat["elo"]["hp"]), ("dyn", lambda A_, h: dyn.run(A_, h), rat["dyn"]["hp"])):
        o0, o1 = fn(A, hp), fn(B, hp)
        # the A-orientation sign uses a_is_w (a property of the pair); compare winner-oriented mu for pre-cut rows
        pre = ~late
        r[nm] = {"max_change_pre_mu": float(np.abs(o0["mu"][pre] - o1["mu"][pre]).max()), "max_change_pre_var": float(np.abs(o0.get("var", o0["mu"])[pre] - o1.get("var", o1["mu"])[pre]).max()),
                 "max_change_post_mu_(power)": float(np.abs(o0["mu"][late] - o1["mu"][late]).max()), "n_pre": int(pre.sum()), "n_post": int(late.sum())}
    out[tour] = r; print(tour, r, flush=True)
json.dump(out, open(ROOT / "labs/audit/phase3/ten_leak.json", "w"), indent=1)
