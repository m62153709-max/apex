"""Cached filter runs: predictions per game for (variant, theta_end, qb-info kind)."""
import json
import pickle

import numpy as np
import pandas as pd

from . import data as D, fit as FT, qbcand as QC, ssm as S

_G = {}


def base():
    if "g" not in _G:
        _G["g"], _G["picks"] = D.games(), D.draft_pick()
    return _G["g"], _G["picks"]


def theta(variant, end):
    j = json.loads((D.OUT / f"theta_{variant}_{end}.json").read_text())
    p = dict(FT.start(variant))
    p.update(j["params"])
    return p


def epa():
    g, _ = base()
    t = D.team_game_pbp()
    return S.epa_dict(t[t.game_id.str[:4].astype(int) <= 2017].epa_sum.mean())[0]   # fixed centre (<=2017 mean)


def cands(kind, end):
    """Candidate-QB lists for 'cf' (carry-forward) or 'rep' (plus final injury report)."""
    g, _ = base()
    f = D.OUT / f"qbcand_{kind}_{end}.pkl"
    if f.exists():
        return pickle.loads(f.read_bytes())
    seq = QC.sequences(g)
    inj = None
    if kind == "rep":
        from labs.football.phase2 import common as C
        inj = C.injuries(g)
    pLh, pLa, b, coef = QC.fit_predict(seq, inj, end, kind == "rep")
    out = (QC.candidates(seq, pLh, pLa, b), coef, pLh, pLa, seq)
    f.write_bytes(pickle.dumps(out))
    return out


def run(variant, end, kind="oracle", collect=True):
    """Return dict(pred DataFrame, comps) for all games, with theta fitted on seasons <= end."""
    f = D.OUT / f"run_{variant}_{end}_{kind}.pkl"
    if f.exists():
        return pickle.loads(f.read_bytes())
    g, picks = base()
    cfg = FT.VARIANTS[variant]
    p = theta(variant, end)
    cand = None
    if kind != "oracle":
        cl = cands(kind, end)[0]
        cand = lambda i, x: cl[i]
    o = S.run(g, p, picks, epa=epa() if cfg["epa"] else None, split=cfg["split"], cand=cand,
              collect=True, use_qb=cfg["use_qb"], score_from=2006, score_to=end)
    pred = pd.DataFrame({"game_id": g.game_id, "season": g.season, "week": g.week, "mm": o["mm"], "vm": o["vm"],
                         "mt": o["mt"], "vt": o["vt"]})
    res = {"pred": pred, "comps": o["comps"], "params": p, "ll": o["ll"]}
    f.write_bytes(pickle.dumps(res))
    return res
