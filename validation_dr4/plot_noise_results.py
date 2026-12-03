#!/usr/bin/env python3
"""Plot noise-only validation separately from orbital recovery."""
import os
os.environ['MPLBACKEND']='Agg'
os.environ.setdefault('MPLCONFIGDIR','/tmp/gaiamock4-mpl')
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import chi2
out=Path(__file__).parent/'noise_results'
report=json.loads((out/'results.json').read_text())
rows=[r for r in report['results'] if 'chi2' in r and np.isfinite(r['chi2'])]
x=np.array([r['chi2'] for r in rows]); dof=report['chi2_distribution_test']['dof']
fig,axes=plt.subplots(2,2,figsize=(11,8),constrained_layout=True)
a=axes[0,0];a.hist(x,bins='auto',density=True,alpha=.5,label='Noise-only fits')
grid=np.linspace(chi2.ppf(.001,dof),chi2.ppf(.999,dof),300)
a.plot(grid,chi2.pdf(grid,dof),'--',label=f'Chi-square ({dof} dof)');a.set(xlabel='Chi-square',ylabel='Density',title='Five-parameter noise-only fit');a.legend(fontsize=8)
a=axes[0,1];a.step(np.sort(x),np.arange(1,len(x)+1)/len(x),where='post',label='Simulated');a.plot(grid,chi2.cdf(grid,dof),'--',label='Expected');a.set(xlabel='Chi-square',ylabel='Cumulative fraction',title='Noise-only distribution');a.legend(fontsize=8)
for name in dict.fromkeys(r['case'] for r in rows):
 rr=[r for r in rows if r['case']==name]; idx=np.arange(len(rr))
 axes[1,0].plot(idx,[r['P_fit']/r['P_true']-1 for r in rr],'o',label=name)
 axes[1,1].plot(idx,[r['chi2_nu'] for r in rr],'o',label=name)
axes[1,0].axhline(0,color='k',ls='--',lw=1);axes[1,0].set(xlabel='Realization',ylabel='Fitted / true period − 1',title='Orbital recovery (all cases)');axes[1,0].legend(fontsize=8)
axes[1,1].axhline(1,color='k',ls='--',lw=1);axes[1,1].set(xlabel='Realization',ylabel='Reduced chi-square',title='Noise-only residuals')
for a in axes.flat:a.grid(alpha=.2)
fig.suptitle('DR4 calibrated noise: synthetic schedules')
for ext in ['pdf','png']:fig.savefig(out/f'noise_validation_results.{ext}',dpi=140)
