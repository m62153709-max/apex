"""Independent-event accounting and cluster-aware uncertainty for prospective results.

A record is not an independent observation: one NBA game yields several player rows and several stats per player.
Per model_version and target this reports n_records, n_games (distinct games), n_dates (distinct slate dates),
the metric with cluster-bootstrap CIs (clustered by game and by date), calibration (reliability bins for
probabilities, PIT histogram and coverage for Gaussian/quantile forecasts), all by horizon too.
Used by `python -m apex.prospective`; outputs artifacts/export/prospective_models.json and research/PROSPECTIVE_MODELS.md.
Game id of a player record "<game>:p<id>" is "<game>". Slate date = UTC date of (event_start - 8h), roughly the US date.
"""
import collections
from datetime import datetime, timedelta
import numpy as np
from scipy.stats import norm
from . import SEED, ledger, metrics as M

LEVELS = np.array([.05, .1, .25, .5, .75, .9, .95])
QK = ["q05", "q10", "q25", "q50", "q75", "q90", "q95"]
PIT_BINS = 10
NBOOT = 2000

def game_id(event_id: str) -> str:
    return event_id.split(":p")[0] if ":p" in event_id else event_id

def slate_date(event_start: str) -> str:
    t = datetime.fromisoformat(event_start.replace("Z", "+00:00"))
    return (t - timedelta(hours=8)).date().isoformat()

def cluster_boot(values, clusters, n_boot=NBOOT, seed=SEED):
    """95% percentile CI for mean(values), resampling whole clusters. Returns [lo, hi] (or None if < 2 clusters)."""
    v = np.asarray(values, float)
    _, inv = np.unique(np.asarray(clusters).astype(str), return_inverse=True)
    k = inv.max() + 1 if len(v) else 0
    if k < 2:
        return None
    sums, counts = np.bincount(inv, weights=v), np.bincount(inv).astype(float)
    j = np.random.default_rng(seed).integers(0, k, (n_boot, k))
    boots = sums[j].sum(1) / counts[j].sum(1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return [float(lo), float(hi)]

def pit_quantiles(y, q):
    """PIT of y under the piecewise-linear CDF through the 7 quantiles; tails beyond q05/q95 map to the tail midpoint."""
    y, q = np.asarray(y, float), np.asarray(q, float)
    out = np.empty(len(y))
    for i in range(len(y)):
        if y[i] < q[i, 0]:
            out[i] = LEVELS[0] / 2
        elif y[i] > q[i, -1]:
            out[i] = 1 - LEVELS[0] / 2
        else:
            out[i] = np.interp(y[i], q[i], LEVELS) if np.all(np.diff(q[i]) > 0) else \
                (LEVELS[np.searchsorted(q[i], y[i], side="right") - 1] if y[i] < q[i, -1] else LEVELS[-1])
    return out

def pit_hist(pit):
    h = np.histogram(np.clip(pit, 0, 1 - 1e-12), bins=PIT_BINS, range=(0, 1))[0]
    return [int(x) for x in h]

def _ci(vals, games, dates):
    return {"ci95_game": cluster_boot(vals, games), "ci95_date": cluster_boot(vals, dates)}

def _summarise(target, rows):
    """rows: list of (game, date, payload). Returns the stats dict for one (model, target[, horizon])."""
    games, dates = [r[0] for r in rows], [r[1] for r in rows]
    cols = list(zip(*[r[2] for r in rows]))
    n = len(rows)
    out = {"n_records": n, "n_games": len(set(games)), "n_dates": len(set(dates)),
           "design_effect_records_per_game": n / max(len(set(games)), 1)}
    if target in ("win", "p_play"):
        y, p = np.array(cols[0], float), np.array(cols[1], float)
        ll = M.log_loss_each(y, p)
        out["metric"] = {"name": "log_loss", "value": float(ll.mean()), **_ci(ll, games, dates)}
        out["brier"] = M.brier(y, p)
        out["accuracy"] = M.accuracy(y, p)
        out["calibration"] = {"ece": M.ece(y, p), "mean_p": float(p.mean()), "base_rate": float(y.mean()),
                              "bins": M.calibration_bins(y, p)}
        return out
    if target in ("margin", "total"):
        y, mu, sd = (np.array(c, float) for c in cols)
        cr = M.crps_gaussian_each(y, mu, sd)
        z = (y - mu) / sd
        out["metric"] = {"name": "crps", "value": float(cr.mean()), **_ci(cr, games, dates)}
        out["mae"] = float(np.abs(y - mu).mean())
        cov = {f"coverage{k}": (np.abs(z) <= zz).astype(float) for k, zz in ((50, .67449), (80, 1.28155), (90, 1.64485))}
        out["calibration"] = {"z_mean": float(z.mean()), "z_sd": float(z.std()), "pit_hist": pit_hist(norm.cdf(z)),
                              **{k: float(v.mean()) for k, v in cov.items()},
                              "coverage80_ci95_game": cluster_boot(cov["coverage80"], games)}
        return out
    y, mean, q = np.array(cols[0], float), np.array(cols[1], float), np.array(cols[2], float)
    cr = M.quantile_crps_each(y, q, LEVELS)
    out["metric"] = {"name": "crps", "value": float(cr.mean()), **_ci(cr, games, dates)}
    out["mae"] = float(np.abs(y - mean).mean())
    cov = {f"coverage{k}": ((y >= q[:, i]) & (y <= q[:, 6 - i])).astype(float) for k, i in ((50, 2), (80, 1), (90, 0))}
    out["calibration"] = {"pit_hist": pit_hist(pit_quantiles(y, q)), **{k: float(v.mean()) for k, v in cov.items()},
                          **{f"{k}_ci95_game": cluster_boot(v, games) for k, v in cov.items()}}
    return out

def build_models(forecasts=None, outcomes=None) -> dict:
    forecasts = ledger.forecasts() if forecasts is None else forecasts
    out = {o["event_id"]: o["outcome"] for o in (ledger.outcomes() if outcomes is None else outcomes)}
    data = collections.defaultdict(lambda: collections.defaultdict(list))  # (sport, mv) -> (target, horizon) -> rows
    total = collections.Counter()
    for f in forecasts:
        key = (f["sport"], f["model_version"])
        total[key] += 1
        o = out.get(f["event_id"])
        if o is None:
            continue
        d, kind, hz = f["distribution"], f.get("kind", "game"), f.get("horizon", "unspecified")
        g, dt = game_id(f["event_id"]), slate_date(f["event_start"])
        add = lambda target, payload: data[key][(target, hz)].append((g, dt, payload))
        if kind == "game":
            if "home_score" not in o:
                continue
            margin, tot = o["home_score"] - o["away_score"], o["home_score"] + o["away_score"]
            if "p_home" in d and margin != 0:
                add("win", (int(margin > 0), d["p_home"]))
            if "margin_mean" in d and d.get("margin_sd"):
                add("margin", (margin, d["margin_mean"], d["margin_sd"]))
            if d.get("total_mean") is not None and d.get("total_sd"):
                add("total", (tot, d["total_mean"], d["total_sd"]))
            elif d.get("total_games_mean") is not None and d.get("total_games_sd") and o.get("games") is not None:
                add("total", (o["games"], d["total_games_mean"], d["total_games_sd"]))
        else:
            if "p_play" in d:
                add("p_play", (int(bool(o.get("played"))), d["p_play"]))
            if o.get("played"):
                for stat, q in d.items():
                    if isinstance(q, dict) and all(k in q for k in QK) and o.get(stat) is not None:
                        add("stat:" + stat, (o[stat], q.get("mean", q["q50"]), [q[k] for k in QK]))
    models = {}
    for (sport, mv), tg in sorted(data.items()):
        m = models.setdefault(mv, {"sport": sport, "n_forecast_records": total[(sport, mv)], "targets": {}})
        by_t = collections.defaultdict(dict)
        for (target, hz), rows in tg.items():
            by_t[target][hz] = rows
        for target, hzs in sorted(by_t.items()):
            allrows = [r for rows in hzs.values() for r in rows]
            s = _summarise(target, allrows)
            s["by_horizon"] = {hz: _summarise(target, rows) for hz, rows in sorted(hzs.items())}
            m["targets"][target] = s
    for (sport, mv), n in total.items():  # models with forecasts but no scored outcome yet
        models.setdefault(mv, {"sport": sport, "n_forecast_records": n, "targets": {}})
    return models

def _f(x, nd=4):
    return "n/a" if x is None else f"{x:.{nd}f}"

def _ci_s(ci):
    return "n/a" if not ci else f"[{ci[0]:.4f}, {ci[1]:.4f}]"

def render_md(models: dict, as_of: str) -> str:
    md = ["# Prospective results by model version", "",
          f"Generated by `python -m apex.prospective` ({as_of}). Forecasts recorded before the event; not backtests.",
          "**n_records counts forecast rows; n_games (distinct games) and n_dates (distinct slate dates) are the independent units.** "
          "CIs are 95% percentile cluster bootstraps (resampling whole games; second CI whole dates). "
          "Calibration: reliability bins (probabilities), PIT histogram (10 bins, flat = calibrated) and coverage of nominal 50/80/90% intervals.", ""]
    for mv, m in sorted(models.items()):
        md += [f"## {mv}", f"Sport: {m['sport']}. Forecast records in ledger: {m['n_forecast_records']}.", ""]
        if not m["targets"]:
            md += ["No scored outcomes yet.", ""]
            continue
        md += ["| Target | records | games | dates | metric | value | 95% CI (game) | 95% CI (date) |", "|---|--:|--:|--:|---|--:|---|---|"]
        for t, s in m["targets"].items():
            mt = s["metric"]
            md.append(f"| {t} | {s['n_records']} | {s['n_games']} | {s['n_dates']} | {mt['name']} | {_f(mt['value'])} | "
                      f"{_ci_s(mt['ci95_game'])} | {_ci_s(mt['ci95_date'])} |")
        md += ["", "Calibration:"]
        for t, s in m["targets"].items():
            c = s["calibration"]
            if "bins" in c:
                md.append(f"- {t}: ECE {_f(c['ece'])}, mean forecast {_f(c['mean_p'], 3)} vs base rate {_f(c['base_rate'], 3)}. "
                          "Reliability (bin: n, mean p, freq): " + "; ".join(
                              f"{b['lo']:.1f}-{b['hi']:.1f}: {b['n']}, {b['mean_p']:.2f}, {b['freq']:.2f}" for b in c["bins"]))
            else:
                extra = f"z mean {_f(c['z_mean'], 2)}, z sd {_f(c['z_sd'], 2)}; " if "z_mean" in c else ""
                md.append(f"- {t}: {extra}coverage 50/80/90 = {c['coverage50']:.2f}/{c['coverage80']:.2f}/{c['coverage90']:.2f} "
                          f"(80% game-CI {_ci_s(c.get('coverage80_ci95_game'))}); PIT histogram {c['pit_hist']}")
        md += ["", "By horizon (records/games): " + "; ".join(
            f"{t} {hz}: {h['n_records']}/{h['n_games']}, {h['metric']['name']} {_f(h['metric']['value'])}"
            for t, s in m["targets"].items() for hz, h in s["by_horizon"].items()), ""]
    return "\n".join(md) + "\n"
