import sys, numpy as np, pandas as pd
from labs.basketball.phase3.perf import core as C
seasons=[int(a) for a in sys.argv[1:]]
S=[pd.read_pickle(C.P3/f"scored_{s}.pkl") for s in seasons]
keys=sorted({k for o in S for k in o["scores"]})
rows=[]
for k in keys:
    c=np.concatenate([o["scores"][k][1] for o in S if k in o["scores"]]); l=np.concatenate([o["scores"][k][2] for o in S if k in o["scores"]])
    rows.append((*k,len(c),c.mean(),l.mean()))
d=pd.DataFrame(rows,columns=["mode","stat","model","n","crps","logs"])
pd.set_option("display.width",200)
for (m,st),g in d.groupby(["mode","stat"]):
    print(m,st,"  ".join(f"{r.model}:{r.crps:.4f}/{r.logs:.4f}" for r in g.itertuples()))
