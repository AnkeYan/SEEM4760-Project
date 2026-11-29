from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from gaussian_hmm import LOG_2PI, logsumexp


@dataclass
class PosteriorDraw:
    beta: np.ndarray
    transition: np.ndarray
    means: np.ndarray
    variances: np.ndarray
    occupancy: np.ndarray
    path: np.ndarray


class StickyHDPHMM:
    """Weak-limit sticky HDP-HMM with Gaussian emissions and blocked Gibbs sampling.

    beta ~ Dirichlet(gamma/K, ..., gamma/K)
    transition[j] | beta ~ Dirichlet(alpha*beta + kappa*one_hot(j))
    Gaussian state parameters have a normal-inverse-gamma prior.
    """

    def __init__(self, k_max: int = 10, alpha: float = 5.0,
                 gamma: float = 1.0, kappa: float = 10.0,
                 iterations: int = 700, burn: int = 300, thin: int = 10,
                 seed: int = 0) -> None:
        self.k_max, self.alpha, self.gamma, self.kappa = k_max, alpha, gamma, kappa
        self.iterations, self.burn, self.thin, self.seed = iterations, burn, thin, seed
        self.draws: list[PosteriorDraw] = []
        self.active_trace: list[int] = []
        if k_max < 2 or alpha <= 0 or gamma <= 0 or kappa < 0 or iterations <= burn or thin < 1:
            raise ValueError('Invalid model configuration')

    @staticmethod
    def _emission_logpdf(y: np.ndarray, means: np.ndarray,
                         variances: np.ndarray) -> np.ndarray:
        return -0.5 * (LOG_2PI + np.log(variances)[None, :]
                       + ((y[:, None]-means[None, :])**2)/variances[None, :])

    @staticmethod
    def _sample_path(y: np.ndarray, beta: np.ndarray, trans: np.ndarray,
                     means: np.ndarray, variances: np.ndarray,
                     rng: np.random.Generator) -> np.ndarray:
        log_b = StickyHDPHMM._emission_logpdf(y,means,variances)
        log_t = np.log(np.maximum(trans, 1e-300))
        t_len,k = log_b.shape
        filt=np.empty((t_len,k))
        filt[0]=np.log(np.maximum(beta,1e-300))+log_b[0]
        filt[0]-=logsumexp(filt[0])
        for t in range(1,t_len):
            filt[t]=log_b[t]+logsumexp(filt[t-1][:,None]+log_t,axis=0)
            filt[t]-=logsumexp(filt[t])
        path=np.empty(t_len,dtype=int)
        path[-1]=rng.choice(k,p=np.exp(filt[-1]))
        for t in range(t_len-2,-1,-1):
            probs=np.exp(filt[t]+log_t[:,path[t+1]]
                         -logsumexp(filt[t]+log_t[:,path[t+1]]))
            path[t]=rng.choice(k,p=probs)
        return path

    def fit(self, observations: np.ndarray) -> 'StickyHDPHMM':
        y=np.asarray(observations,dtype=float).reshape(-1)
        if len(y)<20 or not np.isfinite(y).all():
            raise ValueError('Need at least 20 finite observations')
        rng=np.random.default_rng(self.seed)
        k=self.k_max
        global_var=max(float(np.var(y,ddof=1)),1e-6)
        prior_mean=float(np.mean(y))
        prior_strength=0.1
        shape0=3.0
        scale0=global_var*(shape0-1.0)
        beta=rng.dirichlet(np.full(k,self.gamma/k))
        trans=np.vstack([rng.dirichlet(self.alpha*beta+self.kappa*(np.arange(k)==j)+1e-9)
                         for j in range(k)])
        means=np.quantile(y,np.linspace(.05,.95,k)).astype(float)
        variances=np.full(k,global_var)
        path=rng.integers(0,k,size=len(y))
        self.draws=[]; self.active_trace=[]

        for iteration in range(self.iterations):
            path=self._sample_path(y,beta,trans,means,variances,rng)
            occupancy=np.bincount(path,minlength=k)
            self.active_trace.append(int(np.sum(occupancy>0)))
            counts=np.zeros((k,k),dtype=int)
            np.add.at(counts,(path[:-1],path[1:]),1)

            # Auxiliary restaurant-table counts give the global stick's
            # conditional posterior. Self tables are split between HDP and sticky mass.
            tables=np.zeros((k,k),dtype=int)
            for j in range(k):
                for dest in range(k):
                    mass=self.alpha*beta[dest]+(self.kappa if j==dest else 0.0)
                    n=counts[j,dest]
                    if n:
                        tables[j,dest]=int(np.sum(rng.random(n)<mass/(mass+np.arange(n))))
            global_tables=tables.copy()
            for j in range(k):
                if self.kappa>0 and tables[j,j]:
                    p=self.alpha*beta[j]/(self.alpha*beta[j]+self.kappa)
                    global_tables[j,j]=rng.binomial(tables[j,j],p)
            beta_counts=global_tables.sum(axis=0).astype(float)
            beta_counts[path[0]]+=1.0
            beta=rng.dirichlet(self.gamma/k+beta_counts)

            for j in range(k):
                params=self.alpha*beta+counts[j]+self.kappa*(np.arange(k)==j)
                trans[j]=rng.dirichlet(np.maximum(params,1e-12))

                selected=y[path==j]
                n=len(selected)
                if n:
                    sample_mean=float(selected.mean())
                    strength=prior_strength+n
                    updated_mean=(prior_strength*prior_mean+n*sample_mean)/strength
                    shape=shape0+n/2
                    scale=(scale0+0.5*float(np.sum((selected-sample_mean)**2))
                           +0.5*prior_strength*n/strength*(sample_mean-prior_mean)**2)
                else:
                    strength=prior_strength; updated_mean=prior_mean
                    shape=shape0; scale=scale0
                variance=scale/rng.gamma(shape,1.0)
                variances[j]=max(variance,1e-8)
                means[j]=rng.normal(updated_mean,np.sqrt(variances[j]/strength))

            if iteration>=self.burn and (iteration-self.burn)%self.thin==0:
                self.draws.append(PosteriorDraw(beta.copy(),trans.copy(),means.copy(),
                                                variances.copy(),occupancy.copy(),path.copy()))
        return self

    def predictive_log_scores(self, training: np.ndarray, test: np.ndarray) -> np.ndarray:
        """Bayesian one-step scores, integrating over saved parameter draws.

        Each draw filters the test months in sequence. Draw likelihood weights
        update after each observed test month; parameters remain trained only
        on the training period.
        """
        train=np.asarray(training,dtype=float).reshape(-1)
        test=np.asarray(test,dtype=float).reshape(-1)
        cumulative=np.zeros(len(self.draws))
        filtered=[]
        for draw in self.draws:
            state=draw.beta.copy()
            for t,value in enumerate(train):
                if t: state=state@draw.transition
                density=np.exp(self._emission_logpdf(np.array([value]),draw.means,draw.variances)[0])
                state=state*density; state=state/state.sum()
            filtered.append(state)
        scores=[]
        old=float(logsumexp(cumulative)-np.log(len(cumulative)))
        for value in test:
            log_density=np.array([self._emission_logpdf(np.array([value]),d.means,d.variances)[0]
                                  for d in self.draws])
            for i,draw in enumerate(self.draws):
                predicted=filtered[i]@draw.transition
                log_joint=np.log(np.maximum(predicted,1e-300))+log_density[i]
                log_p=float(logsumexp(log_joint))
                cumulative[i]+=log_p
                filtered[i]=np.exp(log_joint-log_p)
            new=float(logsumexp(cumulative)-np.log(len(cumulative)))
            scores.append(new-old); old=new
        return np.asarray(scores)

