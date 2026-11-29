from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from run_baselines import svg_line
from run_hdp_hmm import run_case
from sticky_hdp_hmm import StickyHDPHMM
from gaussian_hmm import logsumexp

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'data'/'processed'/'monthly_returns_processed.csv'
OUT=ROOT/'results'/'hdp_hmm'


def stats(y: np.ndarray) -> dict[str,float]:
    sq=y*y
    return {'mean':float(y.mean()),'sample_std':float(y.std(ddof=1)),
            'negative_share':float(np.mean(y<0)),
            'minimum':float(y.min()),'q05':float(np.quantile(y,.05)),
            'q95':float(np.quantile(y,.95)),
            'squared_acf1':float(np.corrcoef(sq[:-1],sq[1:])[0,1])}


def main() -> None:
    d=pd.read_csv(DATA)
    y=d[d.split=='train'].excess_log_return.to_numpy()
    test=d[d.split=='test'].excess_log_return.to_numpy()
    result,model=run_case(y,test,k_max=10,kappa=10,seed=0)
    active_counts=np.array([np.sum(draw.occupancy>0) for draw in model.draws])
    mode_count=int(np.bincount(active_counts).argmax())
    candidates=[draw for draw in model.draws if np.sum(draw.occupancy>0)==mode_count]
    representative=min(candidates,key=lambda draw: np.sum(draw.occupancy>0)-np.sum(draw.occupancy>=3))
    occupied=np.flatnonzero(representative.occupancy>0)
    ordered=occupied[np.argsort(representative.means[occupied])]
    representative_rows=[]
    for number,j in enumerate(ordered,1):
        self_p=float(representative.transition[j,j])
        representative_rows.append({'representative_state_by_mean':number,
                                    'mean_monthly_excess_return':float(representative.means[j]),
                                    'monthly_volatility':float(np.sqrt(representative.variances[j])),
                                    'months_in_training_path':int(representative.occupancy[j]),
                                    'self_transition_probability':self_p,
                                    'implied_mean_duration_months':float(1/max(1-self_p,1e-12))})
    pd.DataFrame(representative_rows).to_csv(OUT/'representative_occupied_states.csv',index=False)
    trans=representative.transition[np.ix_(ordered,ordered)]
    trans_full=pd.DataFrame(trans,index=[f'from_{i}' for i in range(1,len(ordered)+1)],
                            columns=[f'to_{i}' for i in range(1,len(ordered)+1)])
    trans_full['to_unoccupied_candidates']=1-trans_full.sum(axis=1)
    trans_full.to_csv(OUT/'representative_transition_matrix.csv')
    changes=np.mean(np.vstack([(draw.path[1:]!=draw.path[:-1]).astype(float) for draw in model.draws]),axis=0)
    pd.DataFrame({'month':d[d.split=='train'].month.iloc[1:].to_numpy(),
                  'posterior_change_probability':changes}).to_csv(OUT/'posterior_change_probabilities.csv',index=False)
    rng=np.random.default_rng(423)
    simulated=[]
    for i in range(250):
        draw=model.draws[i%len(model.draws)]
        z=np.empty(len(y),dtype=int)
        yy=np.empty(len(y))
        z[0]=rng.choice(model.k_max,p=draw.beta)
        yy[0]=rng.normal(draw.means[z[0]],np.sqrt(draw.variances[z[0]]))
        for t in range(1,len(y)):
            z[t]=rng.choice(model.k_max,p=draw.transition[z[t-1]])
            yy[t]=rng.normal(draw.means[z[t]],np.sqrt(draw.variances[z[t]]))
        simulated.append(stats(yy))
    observed=stats(y)
    rows=[]
    for metric,val in observed.items():
        draws=np.array([s[metric] for s in simulated])
        rows.append({'metric':metric,'observed_train':val,'predictive_median':np.median(draws),
                     'predictive_q05':np.quantile(draws,.05),'predictive_q95':np.quantile(draws,.95),
                     'inside_90pct_predictive_interval':bool(np.quantile(draws,.05)<=val<=np.quantile(draws,.95))})
    pd.DataFrame(rows).to_csv(OUT/'posterior_predictive_checks.csv',index=False)

    # Time-ordered predictive intervals from the posterior mixture.
    rng_intervals=np.random.default_rng(500)
    states=[]
    for draw in model.draws:
        state=draw.beta.copy()
        for t,value in enumerate(y):
            if t: state=state@draw.transition
            density=np.exp(StickyHDPHMM._emission_logpdf(np.array([value]),draw.means,draw.variances)[0])
            state=state*density; state/=state.sum()
        states.append(state)
    log_weights=np.zeros(len(model.draws))
    forecast=[]
    for month,value in zip(d[d.split=='test'].month,test):
        predicted=np.array([state@draw.transition for state,draw in zip(states,model.draws)])
        weights=np.exp(log_weights-logsumexp(log_weights))
        expected=float(sum(weights[i]*np.dot(predicted[i],draw.means)
                           for i,draw in enumerate(model.draws)))
        chosen_draw=rng_intervals.choice(len(model.draws),size=6000,p=weights)
        simulated=np.empty(len(chosen_draw))
        for i,draw in enumerate(model.draws):
            mask=chosen_draw==i
            count=int(mask.sum())
            if count:
                z=rng_intervals.choice(model.k_max,size=count,p=predicted[i])
                simulated[mask]=rng_intervals.normal(draw.means[z],np.sqrt(draw.variances[z]))
        q025,q05,q95,q975=np.quantile(simulated,[.025,.05,.95,.975])
        logp=np.empty(len(model.draws))
        for i,draw in enumerate(model.draws):
            log_joint=np.log(np.maximum(predicted[i],1e-300))+StickyHDPHMM._emission_logpdf(np.array([value]),draw.means,draw.variances)[0]
            logp[i]=float(logsumexp(log_joint))
            states[i]=np.exp(log_joint-logp[i])
        log_weights+=logp
        forecast.append({'month':month,'observed_excess_return':value,
                         'predictive_mean':expected,
                         'predictive_q025':q025,'predictive_q05':q05,
                         'predictive_q95':q95,'predictive_q975':q975,
                         'inside_90pct_interval':q05<=value<=q95,
                         'inside_95pct_interval':q025<=value<=q975,
                         'width_90pct_interval':q95-q05,
                         'width_95pct_interval':q975-q025})
    pd.DataFrame(forecast).to_csv(OUT/'test_predictive_intervals.csv',index=False)
    interval_coverage=float(np.mean([r['inside_90pct_interval'] for r in forecast]))
    interval_coverage95=float(np.mean([r['inside_95pct_interval'] for r in forecast]))
    width90=float(np.mean([r['width_90pct_interval'] for r in forecast]))
    width95=float(np.mean([r['width_95pct_interval'] for r in forecast]))
    predictive_rmse=float(np.sqrt(np.mean([(r['observed_excess_return']-r['predictive_mean'])**2 for r in forecast])))

    # Raw return is a data-definition sensitivity run, keeping the same split.
    raw_train=d[d.split=='train'].sp500_log_return.to_numpy()
    raw_test=d[d.split=='test'].sp500_log_return.to_numpy()
    raw_result,_=run_case(raw_train,raw_test,k_max=10,kappa=10,seed=0)
    (OUT/'raw_return_sensitivity.json').write_text(json.dumps(
        {k:v for k,v in raw_result.items() if k not in ('active_counts','test_month_log_scores')},indent=2),encoding='utf-8')

    # Path frequencies after within-draw ordering are descriptive only.
    probability=pd.read_csv(OUT/'posterior_state_path_frequencies.csv')
    cols=[c for c in probability if c.endswith('_path_frequency')]
    svg_line(OUT/'posterior_state_path_frequencies.svg',
             'Sticky HDP-HMM: state path frequencies (training period)',
             [(f'State {j+1}',probability[c].to_numpy(),color)
              for j,(c,color) in enumerate(zip(cols[:5],['#215b7b','#b66a37','#568778','#8665a0','#b75d77']))],
             probability.month.tolist(),(0,1))
    svg_line(OUT/'posterior_change_probabilities.svg',
             'Sticky HDP-HMM: posterior probability of a state change',
             [('Change probability',changes,'#a84b37')],
             d[d.split=='train'].month.iloc[1:].tolist(),(0,1))

    # A concise handoff for the report and slides team.
    baseline=pd.read_csv(ROOT/'results'/'baseline'/'baseline_summary.csv')
    sensitivity=pd.read_csv(OUT/'sensitivity_summary.csv')
    ppc=pd.DataFrame(rows)
    lines=['# Results handoff for report and slides','','## What was run',
           '168 monthly observations indexed 2000-01 to 2013-12; 134 train and 34 sequential test.',
           'Finite Gaussian HMMs with K=2, 3, 4 and ten random starts per K; sticky Gaussian weak-limit HDP-HMM with multiple seeds, Kmax and kappa settings.',
           '', '## Held-out comparison',
           '| Model | Test log predictive density |','| --- | ---: |']
    for row in baseline.itertuples():
        lines.append(f'| Gaussian HMM K={row.states} | {row.test_log_predictive_density:.3f} |')
    lines.append(f'| Sticky HDP-HMM main (Kmax=10, kappa=10, seed=0) | {result["test_log_predictive_density"]:.3f} |')
    eda=json.loads((ROOT/'results'/'eda'/'eda_summary.json').read_text(encoding='utf-8'))
    lines += ['', '## Data summary',
              f'Full-sample mean monthly S&P 500 return {eda["mean"]:.4f}; standard deviation {eda["sample_std"]:.4f}; skewness {eda["skewness"]:.2f}; excess kurtosis {eda["excess_kurtosis"]:.2f}.',
              f'Lag-one return ACF {eda["return_acf1"]:.3f}; squared-return ACF {eda["squared_return_acf1"]:.3f}. Detailed plots and extremes are in results/eda/.',
              '',f'In the main run, occupied states average {result["active_mean"]:.2f} across posterior draws; states with at least three assigned months average {result["material_states_mean"]:.2f}.',
              f'Across three main-setting seeds, test scores range {sensitivity.query("k_max == 10 and kappa == 10").test_log_predictive_density.min():.3f} to {sensitivity.query("k_max == 10 and kappa == 10").test_log_predictive_density.max():.3f}.',
              f'Raw S&P 500 return sensitivity: {raw_result["test_log_predictive_density"]:.3f} (different target; do not compare its score directly with excess-return models).',
              f'Test 90% predictive interval coverage: {interval_coverage:.1%}, mean width {width90:.4f}; 95% coverage: {interval_coverage95:.1%}, mean width {width95:.4f}. Predictive mean RMSE: {predictive_rmse:.4f}. Intervals use Monte Carlo sampling and are approximate.',
              '', '## Posterior predictive checks',
              f'{int(ppc.inside_90pct_predictive_interval.sum())}/{len(ppc)} selected training-summary metrics fall within model-generated 90% intervals. See posterior_predictive_checks.csv for each metric.',
              'Test coverage above 90% suggests broad predictive intervals for this short holdout; it does not establish sharp forecasts.',
              '', '## Interpretation rules',
              '- Use predictive scores, active-state distributions, and monthly state frequencies. State numbers are arbitrary.',
              '- Do not claim the model has precisely three true economic regimes or that the modest score difference proves superiority.',
              '- LIBOR monthly-rate interpretation is provisional. Verify against Assignment 2 before submission.',
              '- The displayed state path frequencies use within-draw mean ordering. This can mix components when the number of occupied states changes.',
              '- Initial sensitivity runs used 30 retained draws each. Longer independent chains are summarized below; a scalar convergence check does not validate every parameter.',
              '', '## Files for figures and tables',
              '- `results/baseline/baseline_summary.csv` and `baseline_state_parameters.csv`',
              '- `results/eda/eda_summary.json`, `autocorrelations.csv`, and SVG plots',
              '- `results/hdp_hmm/sensitivity_summary.csv` and `posterior_predictive_checks.csv`',
              '- SVG figures in both results directories.']
    lines += ['', '## Representative occupied states',
              f'One representative draw has {mode_count} occupied states. Its parameters and transition matrix are in representative_occupied_states.csv and representative_transition_matrix.csv. This is a single posterior draw, not a posterior average or a proof of unique economic regimes.',
              'The posterior_change_probabilities.csv series is invariant to state label permutations and is more reliable for marking candidate regime boundaries.']
    long=json.loads((OUT/'long_chain_diagnostics.json').read_text(encoding='utf-8'))
    prior=pd.read_csv(OUT/'prior_sensitivity.csv')
    lines += ['', '## Longer-chain diagnostic',
              f'Four independent chains (1,600 iterations, 600 burn-in, 100 retained draws each) yield mean occupied-state counts {min(long["active_state_means"]):.2f}-{max(long["active_state_means"]):.2f} and held-out scores {min(long["heldout_scores"]):.3f}-{max(long["heldout_scores"]):.3f}.',
              f'Classical split R-hat for occupied-state count: {long["split_rhat_active_state_count"]:.3f}. This checks one label-invariant scalar; it does not certify convergence of all model parameters.',
              f'Pooled occupied-state mean {long["overall_active_state_mean"]:.2f}; empirical 5-95% range {long["overall_active_state_q05"]:.0f}-{long["overall_active_state_q95"]:.0f}.',
              '', '## Prior sensitivity',
              '| alpha | gamma | Mean occupied states | Held-out score |',
              '| ---: | ---: | ---: | ---: |']
    for r in prior.itertuples():
        lines.append(f'| {r.alpha:g} | {r.gamma:g} | {r.active_mean:.2f} | {r.test_log_predictive_density:.3f} |')
    lines += ['', 'Occupied-state count changes substantially with alpha and gamma while held-out scores remain close. Report state count as prior-sensitive, and avoid claiming that the data uniquely determine precisely three regimes.']
    (ROOT/'results'/'RESULTS_HANDOFF.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('PPC inside 90% interval:',int(ppc.inside_90pct_predictive_interval.sum()),'/',len(ppc))
    print('Raw-return active mean:',raw_result['active_mean'])
    print('Raw-return test score:',raw_result['test_log_predictive_density'])
    print('Test 90% interval coverage:',interval_coverage,'RMSE:',predictive_rmse)
    print('Test 95% interval coverage:',interval_coverage95,'mean widths:',width90,width95)


if __name__=='__main__': main()
