from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from run_baselines import svg_line

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'data'/'processed'/'monthly_returns_processed.csv'
OUT=ROOT/'results'/'eda'


def histogram_svg(values: np.ndarray, output: Path) -> None:
    counts,edges=np.histogram(values,bins=18)
    w,h,l,t,r,b=850,340,65,40,25,45
    items=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}">',
           '<rect width="100%" height="100%" fill="white"/>',
           '<text x="65" y="25" font-family="Arial" font-size="18" fill="#193e54">S&P 500 monthly return distribution</text>']
    bar=(w-l-r)/len(counts)
    for i,count in enumerate(counts):
        hh=count/max(counts)*(h-t-b)
        items.append(f'<rect x="{l+i*bar+1:.1f}" y="{h-b-hh:.1f}" width="{bar-2:.1f}" height="{hh:.1f}" fill="#2e6680"/>')
    for v in np.linspace(edges[0],edges[-1],6):
        xx=l+(v-edges[0])/(edges[-1]-edges[0])*(w-l-r)
        items.append(f'<text x="{xx:.1f}" y="{h-15}" text-anchor="middle" font-size="11" font-family="Arial">{v:.2f}</text>')
    items.append('</svg>')
    output.write_text(''.join(items),encoding='utf-8')


def main() -> None:
    d=pd.read_csv(DATA)
    OUT.mkdir(parents=True,exist_ok=True)
    x=d.sp500_log_return.to_numpy()
    ex=d.excess_log_return.to_numpy()
    lags=np.arange(1,13)
    acf=lambda series: np.array([np.corrcoef(series[:-lag],series[lag:])[0,1] for lag in lags])
    acfs=pd.DataFrame({'lag_months':lags,'return_acf':acf(x),'squared_return_acf':acf(x*x)})
    acfs.to_csv(OUT/'autocorrelations.csv',index=False)
    svg_line(OUT/'autocorrelations.svg','Monthly return and squared-return autocorrelation',
             [('Return',acfs.return_acf.to_numpy(),'#1d5878'),
              ('Squared',acfs.squared_return_acf.to_numpy(),'#b16b39')],
             [str(i) for i in lags],(-.15,.35))
    histogram_svg(x,OUT/'return_histogram.svg')
    d.nsmallest(10,'sp500_log_return')[['month','sp500_log_return','libor_monthly_rate']].to_csv(OUT/'lowest_return_months.csv',index=False)
    d.nlargest(10,'sp500_log_return')[['month','sp500_log_return','libor_monthly_rate']].to_csv(OUT/'highest_return_months.csv',index=False)
    summary={
        'count':len(x),'mean':float(np.mean(x)),'sample_std':float(np.std(x,ddof=1)),
        'skewness':float(d.sp500_log_return.skew()),
        'excess_kurtosis':float(d.sp500_log_return.kurt()),
        'negative_share':float(np.mean(x<0)),
        'quantiles':{str(p):float(np.quantile(x,p)) for p in (.01,.05,.25,.5,.75,.95,.99)},
        'excess_log_return_mean':float(np.mean(ex)),
        'excess_log_return_sample_std':float(np.std(ex,ddof=1)),
        'return_acf1':float(acfs.return_acf.iloc[0]),
        'squared_return_acf1':float(acfs.squared_return_acf.iloc[0]),
    }
    (OUT/'eda_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
