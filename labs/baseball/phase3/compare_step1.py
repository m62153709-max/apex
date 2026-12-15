"""Phase II vs corrected: primary-minus-baseline per experiment (same scorer, date-clustered paired bootstrap)."""
import json

import numpy as np
from apex import experiment, metrics as M

PAIRS = [("MLB-E08", "MLB-E20"), ("MLB-E15", "MLB-E21"), ("MLB-E16", "MLB-E22"), ("MLB-E19", "MLB-E23"),
         ("MLB-E17", "MLB-E24")]


def loss(meta, p, name, log=False):
    te = p[p.split == "test"]
    y = te.y.to_numpy()
    if meta["task"] == "binary":
        return te, M.log_loss_each(y, te[f"p__{name}"].to_numpy())
    pm = np.stack(te[f"pmf__{name}"].to_numpy()).astype(float)
    if log:
        yy = y.astype(int)
        return te, -np.log(np.clip(pm[np.arange(len(yy)), yy], 1e-9, 1))
    return te, M.pmf_scores(y, pm)[0]


def main():
    out = {}
    for old, new in PAIRS:
        r = {}
        for tag, i in (("phase2", old), ("corrected", new)):
            meta, p = experiment.load(i)
            te, a = loss(meta, p, meta["primary"], log=(old == "MLB-E15"))
            _, b = loss(meta, p, meta["baseline"], log=(old == "MLB-E15"))
            bs = M.paired_bootstrap(a - b, te.event_time.astype(str).to_numpy(), n_boot=1000)
            r[tag] = {"n_test": len(te), "primary_loss": float(a.mean()), "baseline_loss": float(b.mean()),
                      "delta": bs["mean"], "ci95": bs["ci95"]}
        out[f"{old}->{new}"] = r
        print(old, new, {k: (round(v["delta"], 5), [round(x, 5) for x in v["ci95"]], v["n_test"]) for k, v in r.items()})
    json.dump(out, open("data/processed/mlb_p3/step1_compare.json", "w"), indent=1)


if __name__ == "__main__":
    main()
