from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from sticky_hdp_hmm import StickyHDPHMM

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results'/'validation'
DATA=ROOT/'data'/'processed'/'monthly_returns_processed.csv'


def main() -> None:
    d=pd.read_csv(DATA)
    train=d[d.split=='train'].excess_log_return.to_numpy()
    test=d[d.split=='test'].excess_log_return.to_numpy()
    configurations=[('alpha',2,1),('alpha',5,1),('alpha',10,1),
                    ('gamma',5,.5),('gamma',5,3)]
    rows=[]
    for factor,alpha,gamma in configurations:
        model=StickyHDPHMM(k_max=10,alpha=alpha,gamma=gamma,kappa=10,
                           iterations=1100,burn=500,thin=10,seed=51).fit(train)
        active=np.array([np.sum(draw.occupancy>0) for draw in model.draws])
        rows.append({'varied_factor':factor,'alpha':alpha,'gamma':gamma,
                     'active_state_mean':float(active.mean()),
                     'active_state_median':float(np.median(active)),
                     'test_log_predictive_density':float(model.predictive_log_scores(train,test).sum()),
                     'retained_draws':len(model.draws)})
        print(rows[-1],flush=True)
    OUT.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT/'one_factor_prior_sensitivity.csv',index=False)


if __name__=='__main__':main()
