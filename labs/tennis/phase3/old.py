"""TEN-E25/E26: untouched older-era holdout (ATP/WTA 1996-1999; 1991-1995 only warms the filters).
Frozen specification: rating hyper-parameters and scale tau from the 2014-2023 tuning, stack coefficients fit on 2005-2023.
Transfer test, backward in time and across eras: fitted coefficients come from the future of these seasons.
  uv run python -m labs.tennis.phase3.old
"""
import json

import numpy as np
import pandas as pd

from apex import PROCESSED, experiment, metrics as M
from labs.tennis import common as C
from labs.tennis.phase2 import experiments as P2
from labs.tennis.phase3 import dyn, elo3, experiments as E, prep

NOSERVE = [c for c in C.FEATURES if c not in ("sr", "sr_surface")]
FIRST_EVAL = 1996


def main():
    cfgs = json.loads((E.DIR3 / "phase3_config.json").read_text())
    for tour in ("atp", "wta"):
        rat, cfg3 = E.load_rat(tour), cfgs[tour]
        t, ctx = E.base(tour)
        E.add_ratings(t, ctx["d"], rat)
        d = prep.old_matches(tour)
        A = prep.arrays(d)
        e, dy = elo3.run(A, rat["elo"]["hp"]), dyn.run(A, rat["dyn"]["hp"])
        par = json.loads((PROCESSED / "tennis" / f"{tour}_params.json").read_text())
        o, _ = C.build(d, par["elo"], par["serve_return"])
        assert len(o) == len(d) and (o.y.to_numpy() == A["a_is_w"]).all()
        bo5 = (o.best_of == 5).to_numpy(float)
        o["e3_o"], o["e3_z"], o["e3_bo5"] = e["mu_o_A"], e["z_A"], e["z_A"] * bo5
        o["d_z"], o["d_o"], o["d_zsd"] = dy["z_A"], dy["mu_o_A"], dy["z_A"] * np.sqrt(dy["var"])
        o["p_e3"], o["p_dyn"] = E.sig(rat["elo"]["tau"] * e["z_A"]), E.sig(rat["dyn"]["tau"] * dy["z_A"])
        o["n_min"] = np.minimum(dy["n_w"], dy["n_l"])
        m = (o.season >= FIRST_EVAL).to_numpy()
        tr = ((t.season >= 2005) & (t.season <= 2023)).to_numpy()
        cols = {"stack_e3": (NOSERVE + E.E3C, cfg3["c_b1"]), "stack_dyn": (NOSERVE + E.E3C + E.DYC, cfg3["c_c1"])}
        f = o.loc[m, ["event_id", "event_time", "season"]].copy()
        f["split"], f["y"] = "test", o.y.to_numpy(float)[m]
        f["group__best_of"] = o.best_of.to_numpy()[m]
        f["p__e3_cal"], f["p__dyn_cal"] = o.p_e3.to_numpy()[m], o.p_dyn.to_numpy()[m]
        for n, (cs, c) in cols.items():
            f[f"p__{n}"] = P2.lfit(t[cs].to_numpy(float)[tr], t.y.to_numpy()[tr], c)(o[cs].to_numpy(float))[m]
        ll = lambda dd, n: M.log_loss_each(dd.y.to_numpy(float), dd[f"p__{n}"].to_numpy(float))
        cl = pd.to_datetime(f.event_time).dt.strftime("%Y-%m-%d").to_numpy()
        sec = []
        for a, b in (("stack_dyn", "stack_e3"),):
            r = M.paired_bootstrap(ll(f, a) - ll(f, b), cl)
            sec.append(f"{a}-{b} {r['mean']:+.4f} [{r['ci95'][0]:+.4f}, {r['ci95'][1]:+.4f}]")
        b = M.paired_bootstrap(ll(f, "dyn_cal") - ll(f, "e3_cal"), cl)
        status = ("Preliminary" if b["ci95"][1] < 0 and -b["mean"] >= 0.002 else
                  "Rejected" if b["ci95"][0] > 0 or -b["ci95"][0] < 0.002 else "Inconclusive")
        txt = (f"Older-era holdout {tour.upper()} 1996-1999 (n={len(f)}): dyn_cal minus e3_cal {b['mean']:+.4f} "
               f"(95% CI {b['ci95'][0]:+.4f} to {b['ci95'][1]:+.4f}); minimum 0.002. Secondary: {'; '.join(sec)}. "
               "Log loss: " + ", ".join(f"{n} {M.log_loss(f.y.to_numpy(float), f['p__' + n].to_numpy(float)):.4f}"
                                        for n in ("e3_cal", "dyn_cal", "stack_e3", "stack_dyn")))
        experiment.save({
            "id": E.IDS[tour]["old"], "agent": "tennis", "sport": "tennis", "phase": 3,
            "title": f"{tour.upper()} older-era holdout 1996-1999: dynamic filter vs tuned Elo (frozen)",
            "hypothesis_ids": ["TEN-H20", "TEN-H21"], "task": "binary", "baseline": "e3_cal", "primary": "dyn_cal",
            "models": {n: {"description": n, "params": {}, "complexity": 1} for n in ("e3_cal", "dyn_cal", "stack_e3", "stack_dyn")},
            "dataset": {"sources": ["Aneeshers/tennis-sackmann-archive mirror, pre-2000 files (CC BY-NC-SA 4.0, non-commercial)"],
                        "n_train": int(tr.sum()), "n_val": 0, "n_test": int(len(f)), "train_period": "stack fit 2005-2023 (frozen)",
                        "val_period": "none", "test_period": "1996-1999 (1991-1995 warm-up)"},
            "status": status, "interpretation": txt,
            "weaknesses": ["Different era (rules, equipment, ranking system, coverage); WTA has no serve statistics so the stack drops serve features.",
                           "Hyper-parameters were tuned on 2014-2023 and not re-fitted: a transfer test, not a re-tuned comparison.",
                           "Stack coefficients come from later seasons (backward in time).",
                           "Mirror data are unofficial compilations; not independently verified."],
            "n_variants_tried": 0, "selection_data": "none (frozen from modern tuning)",
            "next_action": "Independent audit.", "run_command": "uv run python -m labs.tennis.phase3.old"}, f)
        print(E.IDS[tour]["old"], status, txt)


if __name__ == "__main__":
    main()
