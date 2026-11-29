from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from gaussian_hmm import GaussianHMM1D


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "baseline"
DATA = ROOT / "data" / "processed" / "monthly_returns_processed.csv"


def svg_line(path: Path, title: str, series: list[tuple[str, np.ndarray, str]],
             labels: list[str], bounds: tuple[float, float] | None = None) -> None:
    n = len(series[0][1])
    width, height, left, top, right, bottom = 940, 360, 65, 45, 25, 45
    all_values = np.concatenate([np.asarray(s[1]) for s in series])
    low, high = bounds or (float(all_values.min()), float(all_values.max()))
    pad = (high - low) * 0.08 or 1.0
    low -= pad; high += pad
    x = lambda i: left + i * (width-left-right) / max(n-1,1)
    y = lambda v: top + (high-v) * (height-top-bottom) / (high-low)
    items = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
             '<rect width="100%" height="100%" fill="white"/>',
             f'<text x="{left}" y="25" font-size="18" font-family="Arial" fill="#193e54">{title}</text>']
    for tick in np.linspace(low, high, 5):
        yy = y(tick)
        items.append(f'<line x1="{left}" y1="{yy:.1f}" x2="{width-right}" y2="{yy:.1f}" stroke="#e4e9ec"/>')
        items.append(f'<text x="{left-8}" y="{yy+4:.1f}" text-anchor="end" font-size="11" font-family="Arial" fill="#596d78">{tick:.3f}</text>')
    for i in range(0,n,24):
        xx=x(i)
        items.append(f'<text x="{xx:.1f}" y="{height-16}" font-size="11" font-family="Arial" fill="#596d78">{labels[i]}</text>')
    for name, values, color in series:
        pts=' '.join(f'{x(i):.1f},{y(v):.1f}' for i,v in enumerate(values))
        items.append(f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="2"/>')
    for i,(name,values,color) in enumerate(series):
        xx=width-right-200+i*100
        items.append(f'<line x1="{xx}" y1="23" x2="{xx+20}" y2="23" stroke="{color}" stroke-width="3"/>')
        items.append(f'<text x="{xx+25}" y="27" font-size="11" font-family="Arial" fill="#243f4e">{name}</text>')
    items.append('</svg>')
    path.write_text(''.join(items), encoding='utf-8')


def main() -> None:
    if not DATA.exists():
        raise FileNotFoundError(f"Run prepare_data.py first: {DATA}")
    d=pd.read_csv(DATA)
    train=d[d.split=='train']
    test=d[d.split=='test']
    y=train.excess_log_return.to_numpy()
    y_test=test.excess_log_return.to_numpy()
    OUT.mkdir(parents=True,exist_ok=True)

    run_rows=[]; summary_rows=[]; param_rows=[]; probability_rows=[]
    selected={}
    for k in (2,3,4):
        fitted=[]
        for seed in range(10):
            model=GaussianHMM1D(k,random_state=seed,max_iter=500,tol=1e-7).fit(y)
            scores=model.one_step_log_scores(y,y_test)
            fitted.append((model,scores,seed))
            run_rows.append({'states':k,'seed':seed,'converged':model.fit_result_.converged,
                             'iterations':model.fit_result_.iterations,
                             'train_log_likelihood':model.score(y),
                             'test_log_predictive_density':scores.sum(),
                             'test_mean_log_predictive_density':scores.mean()})
        model,scores,seed=max(fitted,key=lambda v:v[0].score(y))
        model.sort_by_mean()
        selected[k]=model
        gamma=model.smoothed_probabilities(y)
        path=model.viterbi(y)
        for state in range(k):
            self_p=float(model.trans_mat_[state,state])
            param_rows.append({'states':k,'selected_seed':seed,'state_by_mean':state+1,
                               'mean_monthly_excess_return':model.means_[state],
                               'monthly_volatility':np.sqrt(model.variances_[state]),
                               'posterior_occupancy_share':gamma[:,state].mean(),
                               'self_transition_probability':self_p,
                               'implied_mean_duration_months':1/max(1-self_p,1e-12),
                               'viterbi_occupancy_months':int(np.sum(path==state)),
                               'start_probability':model.start_probs_[state]})
        for i,row in train.reset_index(drop=True).iterrows():
            probability_rows.append({'states':k,'month':row.month,'obs':int(row.obs),
                                     'viterbi_state_by_mean':int(path[i]+1),
                                     **{f'state_{j+1}_posterior':gamma[i,j] for j in range(k)}})
        summary_rows.append({'states':k,'selected_seed':seed,'train_log_likelihood':model.score(y),
                             'test_log_predictive_density':scores.sum(),
                             'test_mean_log_predictive_density':scores.mean(),
                             'converged':model.fit_result_.converged,
                             'train_months':len(y),'test_months':len(y_test)})
        np.savez(OUT/f'hmm_k{k}_parameters.npz',start_probs=model.start_probs_,
                 transition=model.trans_mat_,means=model.means_,variances=model.variances_)

    pd.DataFrame(run_rows).to_csv(OUT/'baseline_run_diagnostics.csv',index=False)
    pd.DataFrame(summary_rows).to_csv(OUT/'baseline_summary.csv',index=False)
    pd.DataFrame(param_rows).to_csv(OUT/'baseline_state_parameters.csv',index=False)
    pd.DataFrame(probability_rows).to_csv(OUT/'baseline_state_probabilities.csv',index=False)

    labels=d.month.tolist()
    svg_line(OUT/'returns_and_libor.svg','Monthly S&P 500 returns and LIBOR',
             [('S&P 500',d.sp500_log_return.to_numpy(),'#1d5878'),
              ('LIBOR',d.libor_monthly_rate.to_numpy(),'#ba7833')],labels)
    svg_line(OUT/'excess_returns.svg','Monthly excess log returns',
             [('Excess return',d.excess_log_return.to_numpy(),'#1d5878')],labels)
    svg_line(OUT/'squared_returns.svg','Squared monthly S&P 500 returns',
             [('Squared return',d.sp500_log_return.to_numpy()**2,'#ad5a45')],labels)
    for k,model in selected.items():
        gamma=model.smoothed_probabilities(y)
        svg_line(OUT/f'hmm_k{k}_state_probabilities.svg',f'{k}-state HMM: training posterior state probabilities',
                 [(f'State {j+1}',gamma[:,j],c) for j,c in enumerate(['#215b7b','#b66a37','#568778','#8665a0'][:k])],
                 train.month.tolist(),(0,1))

    summary=pd.DataFrame(summary_rows)
    best=int(summary.loc[summary.test_log_predictive_density.idxmax(),'states'])
    diagnostics=pd.DataFrame(run_rows)
    lines=[
        '# Fixed-state Gaussian HMM baseline',
        '',
        'Input: monthly S&P 500 excess log return. First 134 months (2000-01 to 2011-02) train; final 34 months (2011-03 to 2013-12) test.',
        'LIBOR is provisionally interpreted as a monthly decimal rate. Confirm this against Assignment 2 before final submission.',
        '',
        'The test metric is sequential one-step predictive log density with parameters fitted only on training data. Test observations update the state filter but do not refit parameters.',
        '',
        '| States | Train log likelihood | Test log predictive density | Test mean log density | Selected seed |',
        '| ---: | ---: | ---: | ---: | ---: |',
    ]
    for row in summary.itertuples():
        lines.append(f'| {row.states} | {row.train_log_likelihood:.3f} | {row.test_log_predictive_density:.3f} | {row.test_mean_log_predictive_density:.3f} | {row.selected_seed} |')
    lines += ['',f'Best held-out score among fixed-state models: K={best}.',
              '', 'Ten random starts were fitted for each K. The selected run has the highest training likelihood within its K; every run is retained in the diagnostics table.',
              '', 'Important: these are unconstrained maximum-likelihood finite Gaussian HMM baselines. They are not the sticky HDP-HMM result.',
              '', '## Initialization sensitivity']
    for k in (2,3,4):
        sub=diagnostics[diagnostics.states==k]
        lines.append(f'- K={k}: test log score range {sub.test_log_predictive_density.min():.3f} to {sub.test_log_predictive_density.max():.3f}; {int(sub.converged.sum())}/10 runs reached the numerical tolerance.')
    (OUT/'baseline_report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(summary.to_string(index=False))
    print(f'Best held-out finite HMM: K={best}')


if __name__=='__main__':
    main()
