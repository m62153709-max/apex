"""Analysis + experiment records for E42..E50 (information quality, ablations, opponent adjustment).
uv run python -m labs.football.phase4.player.report_info"""
import json
import warnings

import numpy as np
import pandas as pd

from apex import experiment, metrics as Mx
from labs.football.phase3.workload import run as RN
from labs.football.phase4.player import common4 as C
from labs.football.phase4.player import ctxbase as X
from labs.football.phase4.player import variants as V
from labs.football.phase4.player.run_info import ABL, PRIMARY

warnings.filterwarnings("ignore")
RUN = "uv run python -m labs.football.phase4.player.report_info"
IDS = {"targets": "NFL-E42", "rec": "NFL-E43", "rec_yds": "NFL-E44", "carries": "NFL-E45", "rush_yds": "NFL-E46", "pass_att": "NFL-E47", "pass_yds": "NFL-E48"}
HYP = {st: "NFL-H40" for st in IDS}
OUTJ = C.OUT / "info_results.json"


def boot(diff, d):
    a = Mx.paired_bootstrap(diff, d.date.astype(str).to_numpy())
    b = Mx.paired_bootstrap(diff, d.game_id.to_numpy())
    return {"mean": float(a["mean"]), "ci95": [float(min(a["ci95"][0], b["ci95"][0])), float(max(a["ci95"][1], b["ci95"][1]))],
            "p": float(max(a["p"], b["p"])), "n": int(a["n"])}


def status(mean, hi, minimum):
    return "Rejected" if mean >= 0 else "Preliminary" if hi < 0 and mean <= -abs(minimum) else "Inconclusive"


def holm(ps):
    order = sorted(ps, key=ps.get)
    out, run = {}, 0.0
    for i, k in enumerate(order):
        run = max(run, min(1.0, (len(order) - i) * ps[k]))
        out[k] = run
    return out


def load_cache(cx, v, st, split):
    z = np.load(V.PRED / f"{v}__{st}__{split}.npz")
    eid = cx.R.event_id.to_numpy()[z["idx"]]
    return pd.Series(z["crps"], index=eid), (pd.Series(list(z["q"]), index=eid) if "q" in z.files else None)


def main():
    cx = X.Ctx()
    tabs = RN.table(cx.R, "final", C.TEST)
    res, qtabs = {}, {}
    fams = {"P1": {}, "P2": {}, "P3": {}}
    for st in C.STATS:
        d = tabs[st].dropna(subset=["q_p2base", "q_p2prim"]).reset_index(drop=True)
        cr = {}
        for v in PRIMARY + ABL:
            s, q = load_cache(cx, v, st, "test")
            cr[v] = d.event_id.map(s).to_numpy(float)
            if q is not None:
                d["q_" + v] = d.event_id.map(q)
        assert not np.isnan(cr["ctx"]).any()
        cr["sim"] = RN.crps_of(d, "q_sim"); cr["p2prim"] = RN.crps_of(d, "q_p2prim"); cr["p2base"] = RN.crps_of(d, "q_p2base")
        chk = float(np.abs(RN.crps_of(d, "q_base") - cr["phase3_tuned"]).max())
        assert chk < 1e-6, f"tuned mismatch {chk}"
        mean = {k: float(v.mean()) for k, v in cr.items()}
        mn = 0.01 * mean["ctx"]
        r = {"n": len(d), "mean": mean, "min1": mn, "cfg": {k: X.spec(st)[0].get(k) for k in ("hl", "vol", "form", "beta", "k")}, "alpha": X.spec(st)[1], "fs": X.spec(st)[2]}
        r["P1_sim_minus_ctx"] = boot(cr["sim"] - cr["ctx"], d)
        r["P2_ctx_minus_tuned"] = boot(cr["ctx"] - cr["phase3_tuned"], d)
        r["P3_oppshrunk_minus_ctx"] = boot(cr["opp_shrunk"] - cr["ctx"], d)
        r["sim_minus_tuned"] = boot(cr["sim"] - cr["phase3_tuned"], d)
        r["ctx_minus_p2prim"] = boot(cr["ctx"] - cr["p2prim"], d)
        r["sim_minus_p2prim"] = boot(cr["sim"] - cr["p2prim"], d)
        r["ctx_minus_p2base"] = boot(cr["ctx"] - cr["p2base"], d)
        r["oppraw_minus_ctx"] = boot(cr["opp_raw"] - cr["ctx"], d)
        r["oppshrunk_minus_oppraw"] = boot(cr["opp_shrunk"] - cr["opp_raw"], d)
        r["opppos_minus_oppshrunk"] = boot(cr["opp_shrunk_pos"] - cr["opp_shrunk"], d)
        r["abl_test"] = {a: boot(cr[a] - cr["ctx"], d) for a in ABL}          # positive = the information helps
        # validation ablations
        sv_ctx, _ = load_cache(cx, "ctx", st, "val")
        dv = cx.R.loc[cx.R.event_id.isin(sv_ctx.index), ["event_id", "date", "game_id"]].reset_index(drop=True)
        r["abl_val"] = {}
        for a in ABL:
            sa, _ = load_cache(cx, a, st, "val")
            dd = dv.assign(x=dv.event_id.map(sa).to_numpy() - dv.event_id.map(sv_ctx).to_numpy())
            r["abl_val"][a] = boot(dd.x.to_numpy(), dd)
        r["val_tuned_vs_ctx"] = None
        sv_t, _ = load_cache(cx, "phase3_tuned", st, "val")
        dd = dv.assign(x=dv.event_id.map(sv_ctx).to_numpy() - dv.event_id.map(sv_t).to_numpy())
        r["val_ctx_minus_tuned"] = boot(dd.x.to_numpy(), dd)
        for k, tag in (("P1", "P1_sim_minus_ctx"), ("P2", "P2_ctx_minus_tuned"), ("P3", "P3_oppshrunk_minus_ctx")):
            fams[k][st] = r[tag]["p"]
        res[st] = r
        qtabs[st] = (d, cr)
        print(st, {k: round(r[k]["mean"], 4) for k in ("P1_sim_minus_ctx", "P2_ctx_minus_tuned", "P3_oppshrunk_minus_ctx", "sim_minus_tuned")}, flush=True)
    H = {k: holm(v) for k, v in fams.items()}
    for st in res:
        res[st]["holm"] = {k: H[k][st] for k in H}
    # pooled standardised summaries (stack of 7 stats, scaled by the stat's std)
    sc = {st: float(cx.y[st][cx.ok[st] & (cx.season >= 2013) & (cx.season <= 2017)].std()) for st in C.STATS}
    pool = {}
    for tag, (a, b) in {"P1": ("sim", "ctx"), "P2": ("ctx", "phase3_tuned"), "P3": ("opp_shrunk", "ctx"), "sim_vs_tuned": ("sim", "phase3_tuned")}.items():
        dd = pd.concat([qtabs[st][0][["date", "game_id"]].assign(x=(qtabs[st][1][a] - qtabs[st][1][b]) / sc[st]) for st in C.STATS], ignore_index=True)
        pool[tag] = boot(dd.x.to_numpy(), dd)
        pool[tag]["rel_pct_mean_of_stats"] = float(np.mean([res[st]["mean"][a] / res[st]["mean"][b] - 1 for st in C.STATS]) * 100)
    pa = {}
    for a in ABL:
        dd = pd.concat([qtabs[st][0][["date", "game_id"]].assign(x=(qtabs[st][1][a] - qtabs[st][1]["ctx"]) / sc[st]) for st in C.STATS], ignore_index=True)
        pa[a] = boot(dd.x.to_numpy(), dd)
        pa[a]["rel_pct_mean_of_stats"] = float(np.mean([res[st]["mean"][a] / res[st]["mean"]["ctx"] - 1 for st in C.STATS]) * 100)
    pool["abl"] = pa
    res["pooled"] = pool
    OUTJ.write_text(json.dumps(res, indent=1, default=float))
    save_experiments(cx, res, qtabs, sc)
    return res


def qframe(d, cols, scale=None, prefix=""):
    f = pd.DataFrame({"event_id": prefix + d.event_id, "event_time": d.date, "season": d.season, "split": "test",
                      "y": d.y.astype(float) / (scale or 1.0), "group__pos": d.pos})
    for k, c in cols.items():
        f["q__" + k] = [np.round(np.asarray(x, float) / (scale or 1.0), 4) for x in d[c]]
    return f


def models():
    return {"tuned": {"description": "Phase III tuned baseline (EW team volume, absence renormalisation)", "params": {}, "complexity": "medium"},
            "ctx": {"description": "context-aware tuned baseline: same game-context inputs as the structural model", "params": {}, "complexity": "medium"},
            "structural": {"description": "Phase III frozen structural simulator (sf=0)", "params": {}, "complexity": "high"},
            "p2prim": {"description": "Phase II primary", "params": {}, "complexity": "high"}}


def save_experiments(cx, res, qtabs, sc):
    cfgs = json.loads((C.OUT / "ctx_config.json").read_text())
    opp = json.loads((C.OUT / "opp_config.json").read_text())
    nvar = sum(v["evaluated"] for v in cfgs.values()) + sum(v["evaluated"] for v in opp.values()) + 2 * len(C.STATS) * (len(ABL) + 2) + 3 * len(C.STATS)
    res["n_variants_tried"] = nvar
    WEAK = ("Test seasons 2022-2026 are previously examined (L0): no Validated status possible. Selection on 2018-2021 only; n_variants_tried counts all validation tuning evaluations and all variants scored "
            "(ablations and oracle variants on validation and test). Context volume and corrector are fitted walk-forward; bins fit on in-sample corrected means (about 40 coefficients, negligible optimism). "
            "Weather is observed (not forecast); forecast-like noise is simulated, not archived forecasts. The realised-inactive and realised-script oracles use information unavailable before kickoff and are upper bounds. "
            "Status information is the final pre-game report; snapshots at other times are not stored. 2026 week 14 excluded (as Phase III).")
    for st, eid in IDS.items():
        d, cr = qtabs[st]
        r = res[st]
        cols = {"tuned": "q_base", "ctx": "q_ctx", "structural": "q_sim", "p2prim": "q_p2prim"}
        f = qframe(d, cols)
        p1 = r["P1_sim_minus_ctx"]
        stt = status(p1["mean"], p1["ci95"][1], r["min1"])
        txt = (f"Test CRPS (conditional on playing, n={r['n']}): Phase II primary {r['mean']['p2prim']:.4f}, Phase III tuned {r['mean']['phase3_tuned']:.4f}, context-aware tuned {r['mean']['ctx']:.4f}, structural {r['mean']['sim']:.4f}. "
               f"P1 structural minus ctx {p1['mean']:+.4f} [{p1['ci95'][0]:+.4f},{p1['ci95'][1]:+.4f}] (minimum {-r['min1']:+.4f}, Holm p {r['holm']['P1']:.3f}). "
               f"P2 ctx minus tuned {r['P2_ctx_minus_tuned']['mean']:+.4f} [{r['P2_ctx_minus_tuned']['ci95'][0]:+.4f},{r['P2_ctx_minus_tuned']['ci95'][1]:+.4f}] (Holm {r['holm']['P2']:.3f}). "
               f"structural minus tuned {r['sim_minus_tuned']['mean']:+.4f}; ctx minus Phase II primary {r['ctx_minus_p2prim']['mean']:+.4f} [{r['ctx_minus_p2prim']['ci95'][0]:+.4f},{r['ctx_minus_p2prim']['ci95'][1]:+.4f}]; "
               f"structural minus Phase II primary {r['sim_minus_p2prim']['mean']:+.4f}. Marginal value on test (ctx without group minus ctx; positive = information helps): "
               + "; ".join(f"{a} {v['mean']:+.4f}" for a, v in r["abl_test"].items()) + ".")
        meta = {"id": eid, "agent": "football", "sport": "nfl", "phase": 4, "title": f"Information-matched baseline vs structural simulator: {st}",
                "hypothesis_ids": [HYP[st]], "task": "quantile", "quantile_levels": [float(x) for x in C.Q],
                "dataset": {"sources": ["nflverse stats_player", "snap_counts", "injuries", "pbp", "schedules"], "n_train": 0, "n_val": 0, "n_test": len(f),
                            "train_period": "2013-(s-1) walk-forward", "val_period": "2018-2021 (selection only)", "test_period": "2022-2026 (previously examined seasons, L0)",
                            "selection_data": "validation 2018-2021"},
                "models": models(), "baseline": "ctx", "primary": "structural", "status": stt, "interpretation": txt, "weaknesses": WEAK,
                "next_action": "Independent audit of the information-parity comparison; no prospective proposal.", "run_command": RUN, "n_variants_tried": nvar,
                "selection_data": "validation 2018-2021", "minimum_effect": "1% of ctx CRPS"}
        experiment.save(meta, f)
        print(eid, stt, flush=True)
    # E49 pooled information value (standardised), E50 pooled opponent adjustment
    for eid, title, base, prim, key, mn, mods in (
            ("NFL-E49", "Value of game-context information in a tuned baseline (pooled, standardised): ctx vs Phase III tuned", "tuned", "ctx", "P2", 0.01, ["tuned", "ctx", "structural"]),
            ("NFL-E50", "Opponent-defence-vs-position adjustment on top of the context-aware baseline (pooled, standardised)", "ctx", "opp_shrunk", "P3", 0.005, ["ctx", "opp_raw", "opp_shrunk"])):
        parts = []
        for st in C.STATS:
            d, cr = qtabs[st]
            dd = d.copy()
            dd["event_id"] = st + "|" + dd.event_id
            colmap = {"tuned": "q_base", "ctx": "q_ctx", "structural": "q_sim", "opp_raw": "q_opp_raw", "opp_shrunk": "q_opp_shrunk"}
            q = {m: [np.asarray(x, float) / sc[st] for x in dd[colmap[m]]] for m in mods}
            for m in mods:
                dd["z_" + m] = q[m]
            dd["y"] = dd.y / sc[st]
            dd["pos"] = st
            parts.append(dd)
        d = pd.concat(parts, ignore_index=True)
        f = pd.DataFrame({"event_id": d.event_id, "event_time": d.date, "season": d.season, "split": "test", "y": d.y.astype(float), "group__pos": d.pos})
        for m in mods:
            f["q__" + m] = [np.round(x, 4) for x in d["z_" + m]]
        pr = res["pooled"][key]
        L = {m: Mx.quantile_crps_each(d.y.to_numpy(float), np.stack(d["z_" + m].to_numpy()), C.Q) for m in mods}
        minimum = mn * float(L[base].mean())
        stt = status(pr["mean"], pr["ci95"][1], minimum)
        txt = (f"Pooled standardised CRPS, n={len(d)}: " + ", ".join(f"{m} {L[m].mean():.4f}" for m in mods) + f". {prim} minus {base}: {pr['mean']:+.4f} [{pr['ci95'][0]:+.4f},{pr['ci95'][1]:+.4f}] "
               f"(minimum {-minimum:+.4f}); mean relative change across the 7 stats {pr['rel_pct_mean_of_stats']:+.2f}%. Per stat (raw CRPS difference, Holm over 7): "
               + "; ".join(f"{st} {res[st][{'P2':'P2_ctx_minus_tuned','P3':'P3_oppshrunk_minus_ctx'}[key]]['mean']:+.4f} (Holm {res[st]['holm'][key]:.3f})" for st in C.STATS) + ".")
        if key == "P3":
            txt += (" Shrinkage value (opp_shrunk minus opp_raw) per stat: " + "; ".join(f"{st} {res[st]['oppshrunk_minus_oppraw']['mean']:+.4f}" for st in C.STATS)
                    + ". Position-interaction variant minus shrunk: " + "; ".join(f"{st} {res[st]['opppos_minus_oppshrunk']['mean']:+.4f}" for st in C.STATS) + ".")
        else:
            txt += (" Pooled marginal value of information groups on test (ctx without group minus ctx, standardised): "
                    + "; ".join(f"{a} {v['mean']:+.4f} [{v['ci95'][0]:+.4f},{v['ci95'][1]:+.4f}] ({v['rel_pct_mean_of_stats']:+.2f}%)" for a, v in res["pooled"]["abl"].items()) + ".")
        mm = {m: {"description": m, "params": {}, "complexity": "medium"} for m in mods}
        meta = {"id": eid, "agent": "football", "sport": "nfl", "phase": 4, "title": title, "hypothesis_ids": ["NFL-H40" if key == "P2" else "NFL-H41"], "task": "quantile", "quantile_levels": [float(x) for x in C.Q],
                "dataset": {"sources": ["nflverse stats_player", "snap_counts", "injuries", "pbp", "schedules"], "n_train": 0, "n_val": 0, "n_test": len(f),
                            "train_period": "2013-(s-1) walk-forward", "val_period": "2018-2021 (selection only)", "test_period": "2022-2026 (previously examined seasons, L0)",
                            "selection_data": "validation 2018-2021"},
                "models": mm, "baseline": base, "primary": prim, "status": stt, "interpretation": txt, "weaknesses": WEAK + " Stacked across stats after standardisation; group__pos holds the stat name.",
                "next_action": "Independent audit.", "run_command": RUN, "n_variants_tried": nvar, "selection_data": "validation 2018-2021", "minimum_effect": f"{mn*100:.1f}% of baseline CRPS"}
        experiment.save(meta, f)
        print(eid, stt, flush=True)
    (C.OUT / "info_results.json").write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
