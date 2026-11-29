from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from sticky_hdp_hmm import StickyHDPHMM

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results'/'hdp_hmm'
DATA=ROOT/'data'/'processed'/'monthly_returns_processed.csv'


def main() -> None:
    d=pd.read_csv(DATA)
    y=d[d.split=='train'].excess_log_return.to_numpy()
    test=d[d.split=='test'].excess_log_return.to_numpy()
    rows=[]
    for alpha,gamma in ((2.0,.5),(5.0,1.0),(10.0,3.0)):
        m=StickyHDPHMM(k_max=10,alpha=alpha,gamma=gamma,kappa=10,
                       iterations=900,burn=400,thin=10,seed=31).fit(y)
        active=np.array([np.sum(draw.occupancy>0) for draw in m.draws])
        rows.append({'alpha':alpha,'gamma':gamma,'kappa':10,'k_max':10,
                     'active_mean':float(active.mean()),
                     'active_median':float(np.median(active)),
                     'test_log_predictive_density':float(m.predictive_log_scores(y,test).sum()),
                     'retained_draws':len(m.draws)})
        print(rows[-1],flush=True)
    pd.DataFrame(rows).to_csv(OUT/'prior_sensitivity.csv',index=False)


if __name__=='__main__':main()
