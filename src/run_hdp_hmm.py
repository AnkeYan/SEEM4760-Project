from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from sticky_hdp_hmm import StickyHDPHMM


ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'data'/'processed'/'monthly_returns_processed.csv'
OUT=ROOT/'results'/'hdp_hmm'


def run_case(train: np.ndarray, test: np.ndarray, *, k_max: int, kappa: float,
             seed: int, iterations: int=600, burn: int=300) -> tuple[dict,StickyHDPHMM]:
    model=StickyHDPHMM(k_max=k_max,kappa=kappa,seed=seed,
                       iterations=iterations,burn=burn,thin=10).fit(train)
    scores=model.predictive_log_scores(train,test)
    active=np.array([np.sum(d.occupancy>0) for d in model.draws])
    material=np.array([np.sum(d.occupancy>=3) for d in model.draws])
    switches=np.array([np.sum(d.path[1:]!=d.path[:-1]) for d in model.draws])
    result={'k_max':k_max,'kappa':kappa,'seed':seed,
            'draws':len(model.draws),'active_mean':float(active.mean()),
            'active_median':float(np.median(active)),
            'active_q10':float(np.quantile(active,.1)),
            'active_q90':float(np.quantile(active,.9)),
            'material_states_mean':float(material.mean()),
            'switches_mean':float(switches.mean()),
            'test_log_predictive_density':float(scores.sum()),
            'test_mean_log_predictive_density':float(scores.mean()),
            'hit_truncation_fraction':float(np.mean(active==k_max)),
            'active_counts':active.tolist(),
            'test_month_log_scores':scores.tolist()}
    return result,model


def main() -> None:
    d=pd.read_csv(DATA)
    train=d[d.split=='train'].excess_log_return.to_numpy()
    test=d[d.split=='test'].excess_log_return.to_numpy()
    OUT.mkdir(parents=True,exist_ok=True)
    cases=[(10,10.0,0),(10,10.0,1),(10,10.0,2),
           (6,10.0,0),(15,10.0,0),(10,0.0,0),(10,30.0,0)]
    results=[]
    main_model=None
    for k_max,kappa,seed in cases:
        result,model=run_case(train,test,k_max=k_max,kappa=kappa,seed=seed)
        results.append(result)
        if (k_max,kappa,seed)==(10,10.0,0): main_model=model
        print(f'Kmax={k_max}, kappa={kappa:g}, seed={seed}: '
              f'active={result["active_mean"]:.2f}, '
              f'test score={result["test_log_predictive_density"]:.3f}',flush=True)

    flat=[{k:v for k,v in row.items() if k not in ('active_counts','test_month_log_scores')}
          for row in results]
    pd.DataFrame(flat).to_csv(OUT/'sensitivity_summary.csv',index=False)
    (OUT/'posterior_diagnostics.json').write_text(json.dumps(results,indent=2),encoding='utf-8')

    # Label states in each draw by increasing emission mean before averaging.
    aligned=[]
    for draw in main_model.draws:
        order=np.argsort(draw.means)
        aligned.append((draw.means[order],np.sqrt(draw.variances[order]),
                        draw.occupancy[order],draw.transition[np.ix_(order,order)],
                        np.argsort(order)[draw.path]))
    state_rows=[]
    for j in range(main_model.k_max):
        occ=np.array([a[2][j] for a in aligned])
        state_rows.append({'state_by_mean':j+1,
                           'mean_return_posterior_mean':float(np.mean([a[0][j] for a in aligned])),
                           'volatility_posterior_mean':float(np.mean([a[1][j] for a in aligned])),
                           'occupancy_months_posterior_mean':float(occ.mean()),
                           'occupancy_probability':float(np.mean(occ>0)),
                           'self_transition_posterior_mean':float(np.mean([a[3][j,j] for a in aligned]))})
    pd.DataFrame(state_rows).to_csv(OUT/'posterior_state_parameters_by_mean.csv',index=False)
    month_rows=[]
    for t,row in d[d.split=='train'].reset_index(drop=True).iterrows():
        months={'month':row.month,'obs':int(row.obs)}
        for j in range(main_model.k_max):
            months[f'state_{j+1}_path_frequency']=float(np.mean([a[4][t]==j for a in aligned]))
        month_rows.append(months)
    pd.DataFrame(month_rows).to_csv(OUT/'posterior_state_path_frequencies.csv',index=False)
    main=results[0]
    baseline=pd.read_csv(ROOT/'results'/'baseline'/'baseline_summary.csv')
    best=baseline.loc[baseline.test_log_predictive_density.idxmax()]
    lines=['# Sticky Gaussian HDP-HMM: initial results','',
           'Weak-limit finite approximation with global beta ~ Dirichlet(gamma/K), sticky transition rows, Gaussian normal-inverse-gamma emissions, blocked FFBS Gibbs sampling.',
           'Main setting: alpha=5, gamma=1, kappa=10, Kmax=10. 600 iterations, first 300 discarded, every 10th retained (30 draws).',
           'The training sample has 134 months; the final 34 months are scored sequentially without refitting parameters.',
           '',f'Main run posterior active states: mean {main["active_mean"]:.2f}; median {main["active_median"]:.0f}; 10-90% range {main["active_q10"]:.0f}-{main["active_q90"]:.0f}.',
           f'Main run test log predictive density: {main["test_log_predictive_density"]:.3f}.',
           f'Best finite HMM baseline: K={int(best.states)}, score {best.test_log_predictive_density:.3f}.',
           '', '## Sensitivity', '', '| Kmax | kappa | seed | active mean | switches mean | test score |',
           '| ---: | ---: | ---: | ---: | ---: | ---: |']
    for row in results:
        lines.append(f'| {row["k_max"]} | {row["kappa"]:g} | {row["seed"]} | {row["active_mean"]:.2f} | {row["switches_mean"]:.1f} | {row["test_log_predictive_density"]:.3f} |')
    lines+=['','State parameter rows are sorted by emission mean within each draw. When the occupied state count changes, individual sorted state columns can mix distinct regimes; interpret occupancy and predictive scores first.',
            'These are initial MCMC results. Confirm LIBOR units and run additional convergence checks before drawing final economic conclusions.']
    (OUT/'initial_results.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


if __name__=='__main__': main()
