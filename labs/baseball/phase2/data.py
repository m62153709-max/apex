"""Phase II loaders and as-of-date aggregation. Every aggregate uses strictly earlier days only."""
import numpy as np
import pandas as pd

from apex import PROCESSED, RAW
from labs.baseball.common import FRANCHISE, YEARS, gameinfo, retro

OUT2 = PROCESSED / "mlb" / "phase2"
DAY0 = pd.Timestamp("2015-01-01")
CLASSES = ["out", "k", "bb", "1b", "2b", "3b", "hr"]  # bb includes intentional walks; HBP, errors etc. are "out"
C = len(CLASSES)


def split_of(season):
    season = np.asarray(season)
    return np.select([season == 2015, season <= 2021, season <= 2023], ["warmup", "train", "val"], "test")


def to_day(yyyymmdd):
    d = pd.to_datetime(pd.Series(yyyymmdd).astype(str), format="%Y%m%d")
    return ((d - DAY0).dt.days).to_numpy()


def asof(ev_key, ev_day, V, q_key, q_day, half):
    """Exponentially decayed sums of V (n x m) per key over days strictly before q_day, decayed to q_day."""
    ev_key = np.asarray(ev_key, dtype=object)
    codes, uniq = pd.factorize(ev_key)
    V = np.asarray(V, float)
    V = V[:, None] if V.ndim == 1 else V
    m = V.shape[1]
    w = 2.0 ** (np.asarray(ev_day, float) / half)
    f = pd.DataFrame(V * w[:, None])
    f["code"], f["day"] = codes, np.asarray(ev_day, np.int64)
    g = f.groupby(["code", "day"], sort=True).sum()
    cum = g.groupby(level=0).cumsum().reset_index().sort_values("day", kind="stable")
    q = pd.DataFrame({"code": pd.Index(uniq).get_indexer(np.asarray(q_key, dtype=object)),
                      "day": np.asarray(q_day, np.int64), "i": np.arange(len(q_key))}).sort_values("day", kind="stable")
    r = pd.merge_asof(q, cum, on="day", by="code", allow_exact_matches=False)
    out = np.zeros((len(q_key), m))
    out[r.i.to_numpy()] = np.nan_to_num(r[list(range(m))].to_numpy(float))
    return out * 2.0 ** (-np.asarray(q_day, float) / half)[:, None]


def players():
    """Handedness and names per (retro id), latest season wins."""
    a = pd.concat([retro(y, "allplayers", ["id", "last", "first", "bat", "throw"]) for y in YEARS])
    return a.drop_duplicates("id", keep="last").set_index("id")


def plate_appearances():
    cols = ["gid", "batter", "pitcher", "batteam", "pitteam", "bathand", "pithand", "pa", "single", "double",
            "triple", "hr", "walk", "k", "bat_f", "site", "vis_home", "date", "gametype", "pn", "lp", "nump",
            "outs_pre", "outs_post", "br1_pre", "br2_pre", "br3_pre", "br1_post", "br2_post", "br3_post", "runs"]
    frames = []
    for y in YEARS:
        d = retro(y, "plays", cols)
        frames.append(d[(d.gametype == "regular") & (d.pa == 1)].assign(season=y))
    d = pd.concat(frames, ignore_index=True).sort_values(["date", "gid", "pn"]).reset_index(drop=True)
    for c in ("batteam", "pitteam"):
        d[c] = d[c].replace(FRANCHISE)
    d["day"] = to_day(d.date)
    d["cls"] = np.select([d.k == 1, d.walk == 1, d.single == 1, d.double == 1, d.triple == 1, d.hr == 1],
                         [1, 2, 3, 4, 5, 6], 0)
    first = d.groupby(["gid", "vis_home"]).pitcher.transform("first")
    d["is_sp"] = (d.pitcher == first).astype(int)
    d["tto"] = np.minimum(d.groupby(["gid", "pitcher"]).cumcount() // 9 + 1, 4)
    d["pit_bat"] = (d.bat_f == 1).astype(int)
    d["home"] = d.vis_home.astype(int)
    d["event_id"] = d.gid + "-p" + d.groupby("gid").cumcount().astype(str)
    assert not d.event_id.duplicated().any()
    return d


def batting():
    cols = ["gid", "id", "team", "b_lp", "b_seq", "stattype", "b_pa", "b_h", "b_d", "b_t", "b_hr", "b_w",
            "date", "number", "site", "vishome", "opp", "gametype"]
    b = pd.concat([retro(y, "batting", cols).assign(season=y) for y in YEARS], ignore_index=True)
    b = b[(b.gametype == "regular") & (b.stattype == "value")].copy()
    for c in ("team", "opp"):
        b[c] = b[c].replace(FRANCHISE)
    num = ["b_lp", "b_seq", "b_pa", "b_h", "b_d", "b_t", "b_hr", "b_w"]
    b[num] = b[num].apply(pd.to_numeric, errors="coerce").fillna(0).astype(int)
    b["tb"] = b.b_h + b.b_d + 2 * b.b_t + 3 * b.b_hr
    b["day"] = to_day(b.date)
    return b


def games():
    g = gameinfo()
    g = g[g.vruns != g.hruns].copy()
    g["day"] = (g.date - DAY0).dt.days
    return g


def idmap():
    """MLBAM id -> Retrosheet id from the Chadwick register."""
    frames = [pd.read_csv(RAW / "mlb" / "register" / f"people-{c}.csv", usecols=["key_mlbam", "key_retro"],
                          low_memory=False) for c in "0123456789abcdef"]
    r = pd.concat(frames).dropna()
    return dict(zip(r.key_mlbam.astype(int), r.key_retro.astype(str)))


SC_STATS = ["pitches", "swings", "whiffs", "ooz", "chase", "bip", "ev", "hard", "barrel", "sweet", "xba", "xwoba",
            "fb", "velo"]
SWING = ["swinging_strike", "swinging_strike_blocked", "foul", "foul_tip", "hit_into_play", "foul_bunt",
         "missed_bunt", "bunt_foul_tip"]
WHIFF = ["swinging_strike", "swinging_strike_blocked", "missed_bunt"]


def statcast_daily():
    """Per (role, retro id, day) pitch-level aggregates: plate discipline and batted-ball quality."""
    cache = OUT2 / "statcast_daily.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    ids = idmap()
    cols = ["game_date", "game_type", "batter", "pitcher", "type", "description", "zone", "launch_speed",
            "launch_angle", "launch_speed_angle", "estimated_ba_using_speedangle",
            "estimated_woba_using_speedangle", "release_speed", "pitch_type"]
    out, seen, hit = [], 0, 0
    for y in YEARS:
        d = pd.read_parquet(RAW / "mlb" / "statcast" / f"{y}.parquet", columns=cols,
                            filters=[("game_type", "==", "R")])
        desc = d.description
        x = (d["type"] == "X") & d.launch_speed.notna()
        s = pd.DataFrame({"pitches": 1.0, "swings": desc.isin(SWING), "whiffs": desc.isin(WHIFF),
                          "ooz": d.zone >= 11, "chase": (d.zone >= 11) & desc.isin(SWING), "bip": x,
                          "ev": d.launch_speed.where(x), "hard": x & (d.launch_speed >= 95),
                          "barrel": x & (d.launch_speed_angle == 6), "sweet": x & d.launch_angle.between(8, 32),
                          "xba": d.estimated_ba_using_speedangle.where(x),
                          "xwoba": d.estimated_woba_using_speedangle.where(x),
                          "fb": d.pitch_type.isin(["FF", "SI", "FT"]) & d.release_speed.notna(),
                          "velo": d.release_speed.where(d.pitch_type.isin(["FF", "SI", "FT"]))})
        s = s.astype(float).fillna(0.0)
        s["day"] = (pd.to_datetime(d.game_date) - DAY0).dt.days.to_numpy()
        for role in ("batter", "pitcher"):
            key = d[role].astype("Int64").map(ids)
            seen += len(key)
            hit += int(key.notna().sum())
            a = s.assign(id=key.to_numpy()).dropna(subset=["id"]).groupby(["id", "day"], as_index=False)[SC_STATS].sum()
            out.append(a.assign(role=role))
        print("statcast", y, len(d), flush=True)
    res = pd.concat(out, ignore_index=True)
    OUT2.mkdir(parents=True, exist_ok=True)
    res.to_parquet(cache, index=False)
    print("id map coverage of statcast pitches", hit / seen)
    return res
