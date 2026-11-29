from __future__ import annotations

import json
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd

from gaussian_hmm import GaussianHMM1D
from sticky_hdp_hmm import StickyHDPHMM

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results'/'validation'
DATA=ROOT/'data'/'processed'/'monthly_returns_processed.csv'


def fit_finite(y: np.ndarray, k: int, seeds: range) -> GaussianHMM1D:
    fits=[GaussianHMM1D(k,max_iter=500,random_state=s).fit(y) for s in seeds]
    return max(fits,key=lambda m:m.score(y))


def gaussian_scores(train: np.ndarray, test: np.ndarray) -> np.ndarray:
    mean=float(train.mean()); variance=float(train.var())
    return -.5*(np.log(2*np.pi*variance)+(test-mean)**2/variance)


def paired_block_interval(diff: np.ndarray, block: int=3, repeats: int=10000) -> tuple[float,float]:
    rng=np.random.default_rng(4760)
    n=len(diff)
    result=np.empty(repeats)
    for i in range(repeats):
        starts=rng.integers(0,n,size=int(np.ceil(n/block)))
        indices=np.concatenate([(start+np.arange(block))%n for start in starts])[:n]
        result[i]=diff[indices].mean()
    return tuple(float(x) for x in np.quantile(result,[.025,.975]))


def rank_rhat(chains: np.ndarray) -> float:
    x=np.asarray(chains,float)
    n=x.size
    flat=x.ravel()
    order=np.argsort(flat,kind='stable')
    ranks=np.empty(n,float)
    ranks[order]=np.arange(1,n+1)
    _,inverse,counts=np.unique(flat,return_inverse=True,return_counts=True)
    rank_sum=np.bincount(inverse,weights=ranks)
    ranks=(rank_sum/counts)[inverse]
    normal=NormalDist()
    transformed=np.array([normal.inv_cdf((r-.375)/(n+.25)) for r in ranks]).reshape(x.shape)
    half=x.shape[1]//2
    parts=np.vstack([transformed[:,:half],transformed[:,-half:]])
    within=float(np.mean(np.var(parts,axis=1,ddof=1)))
    between=float(half*np.var(parts.mean(axis=1),ddof=1))
    return float(np.sqrt(((half-1)*within/half+between/half)/within))


def main() -> None:
    d=pd.read_csv(DATA)
    y=d.excess_log_return.to_numpy()
    selection_train=y[:120]  # 2000-01 through 2009-12
    validation=y[120:144]    # 2010-01 through 2011-12
    final_train=y[:144]
    final_test=y[144:]        # 2012-01 through 2013-12, untouched in selection
    OUT.mkdir(parents=True,exist_ok=True)
    selection=[]
    selection.append({'family':'single_gaussian','setting':'K=1',
                      'validation_log_score':float(gaussian_scores(selection_train,validation).sum())})
    for k in (2,3,4):
        model=fit_finite(selection_train,k,range(8))
        selection.append({'family':'finite_hmm','setting':f'K={k}',
                          'validation_log_score':float(model.one_step_log_scores(selection_train,validation).sum())})
    for sticky in (0.0,10.0,30.0):
        model=StickyHDPHMM(k_max=10,alpha=5,gamma=1,kappa=sticky,
                           iterations=1000,burn=400,thin=10,seed=71).fit(selection_train)
        selection.append({'family':'hdp_hmm','setting':f'kappa={sticky:g}',
                          'validation_log_score':float(model.predictive_log_scores(selection_train,validation).sum())})
    selection_df=pd.DataFrame(selection)
    selection_df.to_csv(OUT/'model_selection_2010_2011.csv',index=False)
    chosen_finite=selection_df.query("family=='finite_hmm'").sort_values('validation_log_score').iloc[-1]
    chosen_hdp=selection_df.query("family=='hdp_hmm'").sort_values('validation_log_score').iloc[-1]
    k=int(chosen_finite.setting.split('=')[1])
    sticky=float(chosen_hdp.setting.split('=')[1])
    finite=fit_finite(final_train,k,range(10))
    finite_scores=finite.one_step_log_scores(final_train,final_test)
    hdp=StickyHDPHMM(k_max=10,alpha=5,gamma=1,kappa=sticky,
                     iterations=1600,burn=600,thin=10,seed=82).fit(final_train)
    hdp_scores=hdp.predictive_log_scores(final_train,final_test)
    simple_scores=gaussian_scores(final_train,final_test)
    difference=hdp_scores-finite_scores
    lower,upper=paired_block_interval(difference)
    pd.DataFrame({'month':d.month.iloc[144:].to_numpy(),
                  'observed_excess_return':final_test,
                  'single_gaussian_log_score':simple_scores,
                  'selected_finite_hmm_log_score':finite_scores,
                  'selected_hdp_hmm_log_score':hdp_scores,
                  'hdp_minus_finite':difference}).to_csv(OUT/'untouched_test_monthly_scores.csv',index=False)
    trace=pd.read_csv(ROOT/'results'/'hdp_hmm'/'long_chain_active_trace.csv')
    chains=trace.drop(columns='draw').to_numpy().T
    result={'selection_period':'2010-01 to 2011-12',
            'final_test_period':'2012-01 to 2013-12',
            'selected_finite_k':k,'selected_hdp_kappa':sticky,
            'final_test_single_gaussian_log_score':float(simple_scores.sum()),
            'final_test_finite_hmm_log_score':float(finite_scores.sum()),
            'final_test_hdp_hmm_log_score':float(hdp_scores.sum()),
            'hdp_minus_finite_mean_per_month':float(difference.mean()),
            'hdp_minus_finite_total':float(difference.sum()),
            'paired_block_bootstrap_95pct_interval_mean_difference':[lower,upper],
            'paired_months_hdp_higher':int(np.sum(difference>0)),
            'paired_months':len(difference),
            'rank_normalized_split_rhat_active_count':rank_rhat(chains),
            'note':'Final 24 months were not used to select K or kappa. Exploratory model families and priors still came from earlier work.'}
    (OUT/'extended_validation_summary.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(selection_df.to_string(index=False),flush=True)
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':main()
