from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from extended_validation import rank_rhat

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results'/'validation'
SOURCE=ROOT/'results'/'hdp_hmm'


def approximate_ess(chains: np.ndarray) -> float:
    """Initial-positive-pair estimate for one scalar; useful as a coarse check."""
    x=np.asarray(chains,dtype=float)
    m,n=x.shape
    centered=x-x.mean(axis=1,keepdims=True)
    variance=np.mean(np.sum(centered*centered,axis=1)/n)
    if variance==0: return float(m*n)
    correlations=[]
    for lag in range(1,n):
        covariance=np.mean(np.sum(centered[:,:n-lag]*centered[:,lag:],axis=1)/(n-lag))
        correlations.append(covariance/variance)
    tau=1.0
    for lag in range(0,len(correlations)-1,2):
        pair=correlations[lag]+correlations[lag+1]
        if pair<=0: break
        tau+=2*pair
    return float(min(m*n,m*n/tau))


def main() -> None:
    out={}
    for name,file in [('active_state_count','long_chain_active_trace.csv'),
                      ('state_switch_count','long_chain_switch_trace.csv')]:
        chain=pd.read_csv(SOURCE/file).drop(columns='draw').to_numpy().T
        out[name]={'rank_normalized_split_rhat':rank_rhat(chain),
                   'approximate_ess':approximate_ess(chain),
                   'total_retained_draws':int(chain.size)}
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/'mcmc_diagnostic_summary.json').write_text(json.dumps(out,indent=2),encoding='utf-8')
    print(json.dumps(out,indent=2))


if __name__=='__main__':main()
