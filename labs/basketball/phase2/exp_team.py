"""BB-E17 (win) and BB-E18 (margin): simple injury adjustment vs roster-aware strength, at 1h/6h/24h cutoffs."""
import json

import numpy as np
import pandas as pd

from apex import experiment
from apex.metrics import crps_gaussian_each, log_loss
from labs.basketball import common as C
from labs.basketball.phase2 import game_models as GM, models as M, pipeline as P, research as R, roster as RO
from labs.basketball.phase2.data import OUT
from labs.basketball.phase2.exp_player import SOURCES, verdict

RUN = ("uv run python -m labs.basketball.phase2.research && uv run python -m "
                      "labs.basketball.phase2.exp_player && uv run python -m labs.basketball.phase2.exp_team")
SEASONS = {"val": [2022, 2023, 2024], "test": [2025, 2026, 2027]}


def build(h, data, rows, values, par):
    g, p, inj = data
    gf = GM.nba_frame(GM.nba_base(g, p, P.status_for(inj, g, h)))
    fr = R.frame_at(h)
    tf = RO.team_features(fr, rows[rows.h == h], values, par)
    return RO.attach(gf, tf, sorted(set(RO.ROSTER_BOX + RO.ROSTER_WOWY)))


def walk(g, specs, target, binary):
    base = g[g.completed & (g.season >= 2019)]
    out = []
    for split, seasons in SEASONS.items():
        for s in seasons:
            tr, te = base[base.season < s], base[base.season == s]
            d = pd.DataFrame({"event_id": te.game_id.astype(str).to_numpy(), "event_time": te.tip.to_numpy(),
                              "season": s, "split": split, "y": te[target].astype(float).to_numpy()})
            for name, feats in specs.items():
                m = (C.logit() if binary else C.ridge()).fit(tr[feats].to_numpy(float),
                                                              tr[target].to_numpy(int if binary else float))
                x = te[feats].to_numpy(float)
                if binary:
                    d["p__" + name] = m.predict_proba(x)[:, 1]
                else:
                    d["mu__" + name] = m.predict(x)
                    res = tr[target].to_numpy(float) - m.predict(tr[feats].to_numpy(float))
                    d["sigma__" + name] = float(np.sqrt(np.mean(res ** 2)))
            out.append(d)
    return pd.concat(out, ignore_index=True)


def val_score(df, name, binary):
    v = df[df.split == "val"]
    y = v.y.to_numpy(float)
    if binary:
        return log_loss(y, v["p__" + name].to_numpy(float))
    return float(np.mean(crps_gaussian_each(y, v["mu__" + name].to_numpy(float), v["sigma__" + name].to_numpy(float))))


def main():
    data = R.base_data()
    par = json.loads(M.PARAMS.read_text())
    rows = pd.read_parquet(OUT / "research_rows.parquet")
    values = RO.wowy_values(data[1], data[0])
    specs = {"full": C.FULL, "full_plus_injury": C.FULL + ["inj_diff"], "full_plus_roster_box": C.FULL + RO.ROSTER_BOX,
             "full_plus_roster_wowy": C.FULL + RO.ROSTER_WOWY,
             "full_plus_roster_wowy_injury": C.FULL + RO.ROSTER_WOWY + ["inj_diff"],
             "full_plus_roster_box_injury": C.FULL + RO.ROSTER_BOX + ["inj_diff"]}
    frames = {h: build(h, data, rows, values, par) for h in (1, 6, 24)}
    chosen = {}
    for exp_id, target, binary, title, mde in (("BB-E17", "home_win", True, "win probability", 0.003),
                                               ("BB-E18", "margin", False, "margin distribution", 0.03)):
        results = {h: walk(frames[h], specs, target, binary) for h in (1, 6, 24)}
        val = {n: val_score(results[1], n, binary) for n in specs}
        roster_names = [n for n in specs if "roster" in n]
        prim = min(roster_names, key=val.get)
        chosen[exp_id] = {"primary": prim, "val": val}
        print(exp_id, "validation", {k: round(v, 5) for k, v in val.items()}, "-> roster primary", prim)
        df = results[1]
        kind = "p__" if binary else "mu__"
        for h in (6, 24):
            for n in ("full_plus_injury", prim):
                df[f"{kind}{n}_H{h}"] = results[h][kind + n].to_numpy()
                if not binary:
                    df[f"sigma__{n}_H{h}"] = results[h]["sigma__" + n].to_numpy()
        status, c = verdict(df, "binary" if binary else "gauss", "full", prim, mde) if binary else (None, None)
        if not binary:
            from apex.metrics import paired_bootstrap
            t = df[df.split == "test"]
            y = t.y.to_numpy(float)
            loss = lambda n: crps_gaussian_each(y, t["mu__" + n].to_numpy(float), t["sigma__" + n].to_numpy(float))
            c = paired_bootstrap(loss(prim) - loss("full"), pd.to_datetime(t.event_time, utc=True).dt.strftime("%Y-%m-%d").to_numpy())
            lo, hi = c["ci95"]
            status = "Rejected" if c["mean"] > 0 and lo > 0 else "Preliminary" if hi < 0 and -c["mean"] >= mde else "Inconclusive"
        names = [col[len(kind):] for col in df.columns if col.startswith(kind)]
        experiment.save({
            "id": exp_id, "agent": "basketball", "sport": "nba", "phase": 2,
            "title": f"NBA team {title}: injury adjustment vs roster-aware strength", "hypothesis_ids": ["BB-H20"],
            "task": "binary" if binary else "continuous",
            "dataset": {"sources": SOURCES, "n_train": None, "n_val": int((df.split == "val").sum()),
                        "n_test": int((df.split == "test").sum()), "train_period": "2019 onward, walk-forward",
                        "val_period": "2022-2024", "test_period": "2025-2027", "population": "all NBA games"},
            "models": {n: {"description": {"full": "tuned team baseline (BB-E01 features: MoV Elo, efficiency, rest, travel, form)",
                                           "full_plus_injury": "baseline + injury-report value adjustment (BB-E08 form)"}
                               .get(n, "baseline + expected-minutes x impact (_box: learned box-rate weights; _wowy: "
                                       "ridge with-or-without impact; _H6/_H24: earlier cutoff)"),
                           "params": {}, "complexity": 6} for n in names},
            "baseline": "full", "primary": prim, "status": status,
            "interpretation": f"Test loss difference primary-baseline {c['mean']:+.5f} [{c['ci95'][0]:+.5f}, "
                              f"{c['ci95'][1]:+.5f}] (pre-registered minimum {mde}).",
            "weaknesses": "Test seasons already seen in Phase I. Primary roster variant chosen on validation. Impact "
                          "values are not causal and box-score based. Injury archive timestamps taken at face value.",
            "next_action": "Independent audit; lineup-level adjusted plus-minus if lineup data become available.",
            "run_command": RUN,
            "ablations": [{"added": "injury adjustment", "model": "full_plus_injury", "note": "vs full"},
                          {"added": "roster-aware strength", "model": prim, "note": "vs full"}]}, df)
        print(exp_id, status, c)
    (OUT / "team_choice.json").write_text(json.dumps(chosen, indent=1))


if __name__ == "__main__":
    main()
