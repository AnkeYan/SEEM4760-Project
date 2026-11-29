from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from gaussian_hmm import GaussianHMM1D  # noqa: E402
from sticky_hdp_hmm import StickyHDPHMM  # noqa: E402


def main() -> None:
    y=np.array([-.05,.02,-.01,.06,.03])
    start=np.array([.6,.4])
    transition=np.array([[.85,.15],[.2,.8]])
    means=np.array([-.03,.04])
    variances=np.array([.0016,.0009])
    finite=GaussianHMM1D(2)
    finite.start_probs_=start.copy()
    finite.trans_mat_=transition.copy()
    finite.means_=means.copy()
    finite.variances_=variances.copy()
    paths=list(itertools.product(range(2),repeat=len(y)))
    mass=[]
    for path in paths:
        density=start[path[0]]
        for t,state in enumerate(path):
            if t: density*=transition[path[t-1],state]
            density*=np.exp(-.5*(np.log(2*np.pi*variances[state])+(y[t]-means[state])**2/variances[state]))
        mass.append(density)
    exact=np.array(mass)/sum(mass)
    exact_log_likelihood=float(np.log(sum(mass)))
    forward_log_likelihood=finite.score(y)
    assert abs(exact_log_likelihood-forward_log_likelihood)<1e-10

    rng=np.random.default_rng(4760)
    draws=10000
    sampled=np.vstack([StickyHDPHMM._sample_path(y,start,transition,means,variances,rng)
                       for _ in range(draws)])
    exact_marginal=np.array([sum(exact[i] for i,path in enumerate(paths) if path[t]==1)
                             for t in range(len(y))])
    empirical_marginal=np.mean(sampled==1,axis=0)
    maximum_error=float(np.max(abs(exact_marginal-empirical_marginal)))
    assert maximum_error<.025,maximum_error
    result={'exact_log_likelihood':exact_log_likelihood,
            'forward_log_likelihood':forward_log_likelihood,
            'ffbs_draws':draws,'max_state_marginal_error':maximum_error,
            'passed':True}
    output=ROOT/'results'/'validation'/'exact_inference_crosscheck.json'
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
