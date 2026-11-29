from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from sticky_hdp_hmm import StickyHDPHMM  # noqa: E402


def main() -> None:
    rng=np.random.default_rng(104)
    n=350
    trans=np.array([[.94,.05,.01],[.04,.92,.04],[.02,.05,.93]])
    means=np.array([-.065,.002,.065])
    sigmas=np.array([.035,.018,.03])
    z=np.zeros(n,dtype=int)
    y=np.zeros(n)
    z[0]=rng.choice(3)
    for t in range(n):
        if t: z[t]=rng.choice(3,p=trans[z[t-1]])
        y[t]=rng.normal(means[z[t]],sigmas[z[t]])
    model=StickyHDPHMM(k_max=8,kappa=10,iterations=700,burn=350,thin=10,seed=5).fit(y)
    active=np.array([np.sum(d.occupancy>0) for d in model.draws])
    material=np.array([np.sum(d.occupancy>=5) for d in model.draws])
    result={'true_states':3,'n':n,'mean_occupied_states':float(active.mean()),
            'mean_states_with_at_least_5_months':float(material.mean()),
            'draws':len(model.draws),'material_state_counts':material.tolist()}
    out=ROOT/'results'/'hdp_hmm'/'synthetic_validation.json'
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k!='material_state_counts'},indent=2))
    if not 2<=material.mean()<=5:
        raise AssertionError('Synthetic material state count is implausible')


if __name__=='__main__': main()
