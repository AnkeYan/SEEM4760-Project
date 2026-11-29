from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from sticky_hdp_hmm import StickyHDPHMM
from extended_validation import rank_rhat

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results'/'hdp_hmm'
DATA=ROOT/'data'/'processed'/'monthly_returns_processed.csv'


def split_rhat(chains: np.ndarray) -> float:
    # Split each chain into equal halves, then calculate rank-free classical R-hat.
    count,n=chains.shape
    half=n//2
    parts=np.vstack([chains[:,:half],chains[:,n-half:]])
    within=float(np.mean(np.var(parts,axis=1,ddof=1)))
    between=float(half*np.var(np.mean(parts,axis=1),ddof=1))
    if within==0:
        return 1.0 if between==0 else float('inf')
    return float(np.sqrt(((half-1)*within/half+between/half)/within))


def main() -> None:
    d=pd.read_csv(DATA)
    y=d[d.split=='train'].excess_log_return.to_numpy()
    test=d[d.split=='test'].excess_log_return.to_numpy()
    chains=[]; switch_chains=[]; scores=[]; active=[]; switches=[]
    for seed in (21,22,23,24):
        model=StickyHDPHMM(k_max=10,kappa=10,iterations=1600,burn=600,thin=10,seed=seed).fit(y)
        states=np.array([np.sum(draw.occupancy>0) for draw in model.draws],dtype=float)
        switch=np.array([np.sum(draw.path[1:]!=draw.path[:-1]) for draw in model.draws],dtype=float)
        chains.append(states)
        switch_chains.append(switch)
        active.append(float(states.mean()))
        switches.append(float(switch.mean()))
        score=float(model.predictive_log_scores(y,test).sum())
        scores.append(score)
        print(f'seed {seed}: active={states.mean():.2f}, switches={switch.mean():.1f}, test={score:.3f}',flush=True)
    array=np.vstack(chains)
    switch_array=np.vstack(switch_chains)
    result={'seeds':[21,22,23,24],'iterations_per_chain':1600,'burn':600,'thin':10,
            'retained_draws_per_chain':int(array.shape[1]),
            'active_state_means':active,'switch_means':switches,'heldout_scores':scores,
            'split_rhat_active_state_count':split_rhat(array),
            'rank_normalized_split_rhat_active_state_count':rank_rhat(array),
            'rank_normalized_split_rhat_switch_count':rank_rhat(switch_array),
            'overall_active_state_mean':float(array.mean()),
            'overall_active_state_q05':float(np.quantile(array,.05)),
            'overall_active_state_q95':float(np.quantile(array,.95)),
            'active_state_distribution':{str(k):float(np.mean(array==k)) for k in range(1,11)}}
    (OUT/'long_chain_diagnostics.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    pd.DataFrame({'draw':np.arange(array.shape[1]),**{f'seed_{s}':chain for s,chain in zip(result['seeds'],chains)}}).to_csv(OUT/'long_chain_active_trace.csv',index=False)
    pd.DataFrame({'draw':np.arange(switch_array.shape[1]),**{f'seed_{s}':chain for s,chain in zip(result['seeds'],switch_chains)}}).to_csv(OUT/'long_chain_switch_trace.csv',index=False)
    print(json.dumps({k:v for k,v in result.items() if k!='active_state_distribution'},indent=2))


if __name__=='__main__': main()
