"""Pre-registered hypothesis tests BB-H01..H16. Writes research/hypotheses/basketball.json.

Status rule (preregistered): judged on test seasons 2023-2027. With the estimate and CI oriented so that the
predicted direction is positive: Preliminary if CI lower bound > 0 and estimate >= min effect;
Rejected if CI upper bound < min effect; otherwise Inconclusive."""
import json
import numpy as np
import pandas as pd
import statsmodels.api as sm
from apex import ROOT, experiment, metrics as M
from labs.basketball import common as C

OUTFILE = ROOT / "research" / "hypotheses" / "basketball.json"


def status(est, lo, hi, min_effect):
    if lo > 0 and est >= min_effect:
        return "Preliminary"
    if hi < min_effect:
        return "Rejected"
    return "Inconclusive"


def ols(d, y, cols, key, sign):
    """Coefficient of `key` (times sign), date-clustered 95% CI."""
    X = sm.add_constant(d[cols].astype(float))
    fit = sm.OLS(d[y].astype(float), X).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(d.date_et)[0]})
    b, se = fit.params[key] * sign, fit.bse[key]
    return {"est": float(b), "lo": float(b - 1.96 * se), "hi": float(b + 1.96 * se), "n": int(len(d))}


def paired(exp_id, model, ref, split):
    """Loss(ref) - loss(model): positive means `model` is better."""
    meta, df = experiment.load(exp_id)
    d = df[df.split == split]
    y = d.y.to_numpy(float)
    if meta["task"] == "binary":
        loss = lambda n: M.log_loss_each(y, d["p__" + n].to_numpy(float))
    else:
        loss = lambda n: M.crps_gaussian_each(y, d["mu__" + n].to_numpy(float), d["sigma__" + n].to_numpy(float))
    r = M.paired_bootstrap(loss(ref) - loss(model), pd.to_datetime(d.event_time, utc=True).dt.strftime("%Y-%m-%d"))
    return {"est": r["mean"], "lo": r["ci95"][0], "hi": r["ci95"][1], "n": r["n"]}


def fmt(r, unit):
    return f"{r['est']:+.4f} {unit} [95% CI {r['lo']:+.4f}, {r['hi']:+.4f}], n={r['n']}"


def slope(x, y):
    fit = sm.OLS(y, sm.add_constant(x)).fit()
    ci = fit.conf_int()[1]
    return {"est": float(-fit.params[1]), "lo": float(-ci[1]), "hi": float(-ci[0]), "n": int(len(x))}


def main():
    g = C.nba_model_frame()
    d = g[g.completed].copy()
    d["b2b_diff"], d["own3_100"], d["opp3_100"] = d.b2b_h - d.b2b_a, d.own3_diff * 100, d.opp3_diff * 100
    dis, con = d[d.season.between(2006, 2022)], d[d.season >= 2023]
    base = ["elo_diff", "eff_margin", "home_court"]
    H = []

    def add(hid, title, sport, mechanism, method, null, confounders, metric, min_effect, unit, test_res,
            disc_res=None, experiments=(), literature="Established in public sports analytics; no specific source verified here.",
            data="sportsdataverse ESPN box scores and schedules", stat=None, note=""):
        finding = "Test 2023-2027: " + fmt(test_res, unit)
        if disc_res:
            finding = "Discovery/validation: " + fmt(disc_res, unit) + ". " + finding
        H.append({"id": hid, "title": title, "sport": sport, "mechanism": mechanism, "literature": literature,
                  "data": data, "method": method, "null": null, "confounders": confounders, "metrics": metric,
                  "min_effect": min_effect, "replication": "Single pre-registered test block; awaiting independent audit.",
                  "status": stat or status(test_res["est"], test_res["lo"], test_res["hi"], min_effect),
                  "experiments": list(experiments), "finding": finding + (" " + note if note else "")})

    def reg(hid, title, key, sign, extra, min_effect, unit, mechanism, confounders, experiments=()):
        cols = base + extra
        add(hid, title, "nba", mechanism, "OLS of home margin on pre-game ratings plus the factor; date-clustered SE",
            "coefficient is zero", confounders, "margin points per unit", min_effect, unit,
            ols(con, "margin", cols, key, sign), ols(dis, "margin", cols, key, sign), experiments)

    add("BB-H01", "Margin-of-victory Elo forecasts better than win/loss Elo", "nba",
        "Score margin carries information about strength beyond the binary result",
        "paired log loss, walk-forward", "no difference", "tuning of each variant", "log loss", 0.002, "log-loss gain",
        paired("BB-E01", "elo_mov", "elo_wl", "test"), paired("BB-E01", "elo_mov", "elo_wl", "val"), ["BB-E01", "BB-E06"],
        note=f"NCAAM test: {fmt(paired('BB-E06', 'elo_mov', 'elo_wl', 'test'), 'log-loss gain')}.")
    add("BB-H02", "Opponent-adjusted efficiency/pace ratings improve on MOV-Elo", "nba+ncaam",
        "Per-possession adjustment removes pace and separates offence from defence", "paired log loss, walk-forward",
        "no difference", "different tuning, calibration map", "log loss", 0.002, "log-loss gain (NBA)",
        paired("BB-E01", "eff_ratings", "elo_mov", "test"), paired("BB-E01", "eff_ratings", "elo_mov", "val"),
        ["BB-E01", "BB-E06"], note=f"NCAAM test: {fmt(paired('BB-E06', 'eff_ratings', 'elo_mov', 'test'), 'log-loss gain')}.")
    reg("BB-H03", "Back-to-back games cost points", "b2b_diff", -1, ["b2b_diff"], 1.0, "points",
        "Fatigue and load management", "travel on the same days, resting stars", ["BB-E02"])
    reg("BB-H04", "Longer travel hurts beyond rest", "miles_diff", -1, ["miles_diff", "b2b_diff"], 0.25,
        "points per 1000 miles", "Travel fatigue", "road-trip length, schedule strength", ["BB-E02"])
    reg("BB-H05", "Eastward time-zone shift hurts the visitor", "tz_a", 1, ["tz_a", "tz_h", "b2b_diff", "miles_diff"],
        0.3, "points per hour (visitor, eastward)", "Circadian phase advance is harder than delay",
        "distance, West-coast team quality", ["BB-E02"])
    reg("BB-H07", "Altitude venues (Denver, Utah) give extra home advantage", "altitude", 1, ["altitude"], 1.0, "points",
        "Unacclimatised visitors tire faster", "team quality over long periods (partly controlled by ratings)", ["BB-E02"])
    reg("BB-H09", "Last-10 form adds information beyond ratings", "last10_diff", 1, ["last10_diff"], 0.05,
        "points per point of last-10 margin", "Momentum / recent changes", "injuries returning", ["BB-E01", "BB-E02"])
    reg("BB-H10", "Lagged availability proxy predicts margin beyond ratings", "lag_diff", 1, ["lag_diff"], 0.02,
        "points per availability unit", "Players absent last game are often absent tonight", "rest decisions", ["BB-E01", "BB-E08"])
    reg("BB-H12", "Recent hot 3-point shooting regresses (beyond ratings)", "own3_100", -1, ["own3_100", "opp3_100"], 0.1,
        "points per percentage point", "3P% over 15 games is noisy; ratings over-credit it", "shooter availability", ["BB-E02"])

    reg_games = d[(d.season_type == 2) & ~d.neutral.astype(bool)]
    by = reg_games.groupby("season").margin.mean()
    by_ex = by.drop(index=[2027], errors="ignore")
    late, early = reg_games[reg_games.season >= 2023], reg_games[reg_games.season <= 2013]
    diff = early.margin.mean() - late.margin.mean()
    se = np.sqrt(early.margin.var() / len(early) + late.margin.var() / len(late))
    add("BB-H06", "NBA home advantage has declined", "nba", "Better travel, three-point volume, officiating changes",
        "difference in mean home margin 2004-2013 vs 2023-2027 (regular season, non-neutral); season slope descriptive",
        "no change", "COVID seasons, schedule format", "points", 0.5, "points of decline",
        {"est": float(diff), "lo": float(diff - 1.96 * se), "hi": float(diff + 1.96 * se), "n": int(len(early) + len(late))},
        experiments=["BB-E01"], note=f"Season slope (decline per season, 2004-2026): "
        f"{fmt(slope(by_ex.index.to_numpy(float), by_ex.to_numpy()), 'points/season')}.")

    # H08: regression to the mean of early-season point differential
    long = pd.concat([d[["season", "season_type", "tip", "home_id", "margin"]].rename(columns={"home_id": "team"}),
                      d[["season", "season_type", "tip", "away_id", "margin"]].rename(columns={"away_id": "team"})
                      .assign(margin=lambda x: -x.margin)])
    long = long[(long.season_type == 2) & (long.season < 2027)].sort_values("tip")
    long["n"] = long.groupby(["season", "team"]).cumcount()
    t = pd.DataFrame({"first": long[long.n < 20].groupby(["season", "team"]).margin.mean(),
                      "rest": long[long.n >= 20].groupby(["season", "team"]).margin.mean()}).dropna().reset_index()

    def shrink(x):
        fit = sm.OLS(x.rest, sm.add_constant(x["first"])).fit(cov_type="cluster", cov_kwds={"groups": x.season})
        b, se_ = 1 - fit.params["first"], fit.bse["first"]
        return {"est": float(b), "lo": float(b - 1.96 * se_), "hi": float(b + 1.96 * se_), "n": int(len(x))}

    add("BB-H08", "Early-season point differential regresses toward the mean", "nba",
        "Small samples overstate true strength differences", "rest-of-season differential on first-20-game differential",
        "slope = 1 (no regression)", "injuries, trades, schedule imbalance", "1 - slope", 0.15, "shrinkage (1-slope)",
        shrink(t[t.season >= 2023]), shrink(t[t.season < 2023]))

    ratings_only = ["elo_diff", "eff_margin", "home_court", "playoff"]
    add("BB-H15", "Playoff home advantage differs from regular season", "nba", "Crowds, preparation, series context",
        "playoff indicator in OLS with ratings", "no difference", "seeding: better team hosts more games (controlled by ratings)",
        "points", 1.0, "points", ols(con, "margin", ratings_only, "playoff", 1), ols(dis, "margin", ratings_only, "playoff", 1))

    o = paired("BB-E01", "ORACLE_upper_bound_not_a_forecast", "logit_full", "test")
    add("BB-H11", "Knowing who plays is worth at least 0.01 log loss (upper bound)", "nba",
        "Star absences move win probability", "ORACLE (who actually played) vs logit_full; not a forecast",
        "no gain", "garbage-time and blowout effects do not enter a played/not-played flag", "log loss", 0.01,
        "log-loss gain", o, paired("BB-E01", "ORACLE_upper_bound_not_a_forecast", "logit_full", "val"), ["BB-E01"])
    add("BB-H16", "Official pre-game injury report improves win forecasts", "nba", "Direct availability information",
        "BB-E08 logit with vs without injury feature", "no gain", "report timing, late scratches", "log loss", 0.003,
        "log-loss gain", paired("BB-E08", "logit_full_plus_injury", "logit_full", "test"),
        paired("BB-E08", "logit_full_plus_injury", "logit_full", "val"), ["BB-E08"],
        data="official NBA injury reports via sportsdataverse")
    add("BB-H13", "A multivariate player model beats the season-average points forecast", "nba",
        "Minutes trend, role changes and matchup carry signal", "paired CRPS", "no gain",
        "conditional on playing", "CRPS", 0.05, "CRPS points",
        paired("BB-E04", "gbm_full", "season_avg", "test"), paired("BB-E04", "gbm_full", "season_avg", "val"),
        ["BB-E04", "BB-E05"], note=f"vs last-10 average: {fmt(paired('BB-E04', 'gbm_full', 'roll10', 'test'), 'CRPS points')}.")

    m = C.signals("ncaam")
    conf = m[m.completed & m.eligible & ~m.neutral.astype(bool) & (m.season_type == 2)
             & m.conference_competition.fillna(False).astype(bool)]
    nba_t = reg_games[reg_games.season >= 2023].margin
    nc_t = conf[conf.season >= 2023].margin
    gap = nc_t.mean() - nba_t.mean()
    se = np.sqrt(nc_t.var() / len(nc_t) + nba_t.var() / len(nba_t))
    by_c = conf[conf.season < 2027].groupby("season").margin.mean()
    by_c = by_c.drop(index=[2021], errors="ignore")
    add("BB-H14", "NCAAM home advantage exceeds NBA home advantage", "ncaam",
        "Student crowds, travel conditions, officiating", "mean home margin: NCAAM conference games minus NBA regular season",
        "no difference", "unbalanced conference schedules", "points", 1.0, "points (NCAAM minus NBA)",
        {"est": float(gap), "lo": float(gap - 1.96 * se), "hi": float(gap + 1.96 * se), "n": int(len(nc_t) + len(nba_t))},
        experiments=["BB-E06", "BB-E07"],
        note=f"NCAAM conference home margin decline per season (excl. 2021, 2027): "
             f"{fmt(slope(by_c.index.to_numpy(float), by_c.to_numpy()), 'points/season')}.")
    # interpretive caveats added after seeing test results (statuses still follow the preregistered rule)
    caveats = {"BB-H09": "CAVEAT: not significant in discovery and the BB-E01/E02 form ablations show no forecasting gain.",
               "BB-H12": "CAVEAT: not significant in discovery; needs replication.",
               "BB-H11": "CAVEAT: the played/not-played value sum is a coarse oracle, not a strict upper bound."}
    for h in H:
        if h["id"] in caveats:
            h["finding"] += " " + caveats[h["id"]]
    H.sort(key=lambda h: h["id"])
    OUTFILE.write_text(json.dumps(H, indent=1))
    pd.DataFrame({"nba": by, "ncaam_conf": conf.groupby("season").margin.mean()}).to_csv(C.OUT / "home_margin_by_season.csv")
    for h in H:
        print(h["id"], h["status"], "|", h["title"], "|", h["finding"])


if __name__ == "__main__":
    main()
