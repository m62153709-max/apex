"""BB-E59 participation information ablation. usage: part_ablate.py val|test   (resumable; checkpoints in OUT).
val: every set x config {A,B} on 2023-24 (train 2019..s-1) -> chooses config per set (equal tuning) -> frozen_part.json.
test: chosen config per set on 2025-27, run ONCE."""
import json, sys, time
import numpy as np
from labs.basketball.phase4.player import common as C
from apex.metrics import log_loss


def main(stage):
    f = C.load(); y = f.played.to_numpy(); st = f.status.to_numpy()
    seasons = C.VAL if stage == "val" else C.TEST
    chosen = json.load(open(C.OUT / "frozen_part.json")) if stage == "test" else None
    for name, groups in C.SETS.items():
        cols = C.cols_of(groups)
        X = f[cols].to_numpy(np.float32)
        for cfg in (list(C.CFG_CLF) if stage == "val" else [chosen[name]]):
            for s in seasons:
                path = C.OUT / f"part_{stage}_{name}_{cfg}_{s}.npy"
                if path.exists():
                    continue
                t = time.time()
                tr = ((f.season >= 2019) & (f.season < s)).to_numpy(); te = (f.season == s).to_numpy()
                p = C.clf(cfg).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
                if "st1" in cols:
                    p = np.where(st[te] == 1, np.minimum(p, 0.01), p)
                np.save(path, p.astype(np.float32))
                print(stage, name, cfg, s, round(log_loss(y[te], np.clip(p, 1e-4, 1 - 1e-4)), 5), round(time.time() - t), flush=True)
    if stage == "val":
        res, ch = {}, {}
        for name in C.SETS:
            sc = {}
            for cfg in C.CFG_CLF:
                v = []
                for s in C.VAL:
                    te = (f.season == s).to_numpy()
                    v.append(C.ll_each(y[te], np.load(C.OUT / f"part_val_{name}_{cfg}_{s}.npy")).mean())
                sc[cfg] = float(np.mean(v))
            res[name] = sc; ch[name] = min(sc, key=sc.get)
        json.dump(ch, open(C.OUT / "frozen_part.json", "w")); json.dump(res, open(C.OUT / "val_part.json", "w"), indent=1)
        for k, v in res.items():
            print(k, {a: round(b, 5) for a, b in v.items()})


if __name__ == "__main__":
    main(sys.argv[1])
