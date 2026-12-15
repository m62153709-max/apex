"""POST-HOC (not preregistered): NBA primary model with earlier report cutoffs. Prints only."""
import numpy as np
import pandas as pd
from apex import metrics as M
from . import nba
from .common import predict

def main():
    for hours in (0.5, 6, 18):
        nba.CUTOFF = pd.Timedelta(hours=hours)
        g, _, audit = nba.build()
        specs = {k: nba.SPECS[k] for k in ("elo", "inj_fresh_plus_points")}
        for task, pref in (("binary", "p__"), ("continuous", "mu__")):
            d = predict(g, specs, task, ["val", "test"])
            d = d[d.split == "test"]
            lo = lambda n: (M.log_loss_each(d.y, d[pref + n]) if task == "binary"
                            else M.crps_gaussian_each(d.y, d[pref + n], d["sigma__" + n]))
            b = M.paired_bootstrap(lo("inj_fresh_plus_points") - lo("elo"),
                                   pd.to_datetime(d.event_time, utc=True).dt.strftime("%Y-%m-%d"))
            print(f"cutoff={hours}h {task} n={b['n']} delta={b['mean']:+.4f} ci=[{b['ci95'][0]:+.4f},{b['ci95'][1]:+.4f}]")
    nba.CUTOFF = pd.Timedelta(minutes=30)
    nba.build()  # restore the processed file to the preregistered cutoff

if __name__ == "__main__":
    main()
