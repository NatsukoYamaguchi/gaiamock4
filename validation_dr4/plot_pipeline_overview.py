#!/usr/bin/env python3
"""Readable orbit geometry and measurement agreement; no invented 2D data."""
import os
os.environ['MPLBACKEND']='Agg'
os.environ.setdefault('MPLCONFIGDIR','/tmp/gaiamock4-mpl')
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
D=Path(__file__).parent/'pipeline_cases'
rows=json.loads((D/'results.json').read_text())
def xy(t,P,e,phase,coeff):
 M=(2*np.pi*t*365.25/P-phase+np.pi)%(2*np.pi)-np.pi
 lo=np.full_like(M,-np.pi);hi=np.full_like(M,np.pi)
 for _ in range(60):
  E=(lo+hi)/2
  below=E-e*np.sin(E)<M
  lo=np.where(below,E,lo);hi=np.where(below,hi,E)
 E=(lo+hi)/2
 assert np.max(np.abs(E-e*np.sin(E)-M))<1e-12
 X,Y=np.cos(E)-e,np.sqrt(1-e*e)*np.sin(E)
 A,B,F,G=coeff
 return B*X+G*Y,A*X+F*Y
with PdfPages(D/'orbit_overview.pdf') as pdf:
 for row in rows:
  name=row['case'];r=row['result'];o=r['orbit'];truth=row['source_metadata']['orbit']
  z=np.load(D/f'{name}_epochs.npz');t=z['t_ast_yr'];y=z['y_obs'];base=z['baseline'];pred=z['prediction'];err=z['scaled_error_mas']
  fig,axes=plt.subplots(1,3,figsize=(15,5),constrained_layout=True)
  ax=axes[0]
  a,i,O,w=truth['a0_mas'],truth['inc'],truth['Omega'],truth['omega']
  coeff=[a*(np.cos(w)*np.cos(O)-np.sin(w)*np.sin(O)*np.cos(i)),a*(np.cos(w)*np.sin(O)+np.sin(w)*np.cos(O)*np.cos(i)),-a*(np.sin(w)*np.cos(O)+np.cos(w)*np.sin(O)*np.cos(i)),-a*(np.sin(w)*np.sin(O)-np.cos(w)*np.cos(O)*np.cos(i))]
  tt=np.linspace(t.min(),t.max(),800)
  anomaly=np.linspace(-np.pi,np.pi,1200)
  full=(anomaly-truth['ecc']*np.sin(anomaly)+truth['phi_peri'])*truth['period_days']/(2*np.pi*365.25)
  xx,yy=xy(full,truth['period_days'],truth['ecc'],truth['phi_peri'],coeff)
  ax.plot(xx,yy,'--',color='C2',alpha=.45,label='Injected: full orbit')
  xx,yy=xy(full if np.ptp(t)*365.25>=truth['period_days'] else tt,truth['period_days'],truth['ecc'],truth['phi_peri'],coeff)
  ax.plot(xx,yy,color='C2',lw=2,label='Injected: observed time span')
  if o:
   th=np.array(o['parameters']);full=(anomaly-th[6]*np.sin(anomaly)+th[7])*th[5]/(2*np.pi*365.25)
   xx,yy=xy(full,th[5],th[6],th[7],th[8:]);ax.plot(xx,yy,'--',color='C1',alpha=.45,label='Fitted: full orbit')
   xx,yy=xy(full if np.ptp(t)*365.25>=th[5] else tt,th[5],th[6],th[7],th[8:]);ax.plot(xx,yy,color='C1',lw=2,label='Fitted: observed time span')
  ax.scatter([0],[0],marker='+',color='k',s=60)
  ax.set(xlabel='RA orbital offset (mas)',ylabel='Dec orbital offset (mas)',title='Orbit geometry (model curves only)');ax.set_aspect('equal',adjustable='datalim');ax.legend(fontsize=7)
  ax=axes[1]
  if o:
   x=pred-base;v=y-base
   ax.errorbar(x,v,yerr=err,fmt='o',ms=3,alpha=.6,color='C0')
   lo=min(x.min(),v.min());hi=max(x.max(),v.max());ax.plot([lo,hi],[lo,hi],'--',color='k',lw=1)
   ax.set(xlabel='Fitted along-scan orbital displacement (mas)',ylabel='Measured displacement minus fitted baseline (mas)',title='Do the measurements follow the orbit?')
  else:
   residual=(y-base)/err
   ax.hist(residual,bins=12,density=True,color='C0',alpha=.6)
   x=np.linspace(-4,4,200);ax.plot(x,np.exp(-x*x/2)/np.sqrt(2*np.pi),'--',color='C1')
   ax.set(xlabel='Five-parameter residual / σ',ylabel='Density',title='No orbit fit: triage rejected')
  ax=axes[2];res=(y-pred)/err
  ax.axhspan(-2,2,color='C0',alpha=.08);ax.axhline(0,color='k',ls='--',lw=1)
  ax.scatter(t,res,s=12,alpha=.65,color='C0');ax.set(xlabel='Years relative to J2017.5',ylabel='Residual / σ',title='What the fitted model leaves unexplained')
  for ax in axes:ax.grid(alpha=.2)
  text=f"{name.replace('_',' ').title()} | {r['status']} | {len(t)} epochs | χ²ν,5 = {r['chi2nu5']:.2f}"
  if o:text+=f"\nPeriod: injected {truth['period_days']:g} d → fitted {o['period_days']:.1f} d"
  if o:text+=f"; e injected {truth['ecc']:.2f} → fitted {o['parameters'][6]:.2f}"
  if o and (o['period_days']>=9999 or o['parameters'][6]>=.9899):text+=' (search boundary; unreliable orbit)'
  if o:
   reasons=[]
   checks=r['first_pass_checks']
   if not checks['a0_significance']:reasons.append(f"a₀/σ = {o['a0_mas']/o['sigma_a0_mas']:.3g} ≤ 5")
   if not checks['parallax_significance']:reasons.append(f"parallax/σ = {o['parallax_fitted_mas']/o['sigma_parallax_mas']:.3g} ≤ 5")
   if not checks['reduced_chi2']:reasons.append(f"χ²ν,orbit = {o['reduced_chi2_orbit']:.3f} ≥ 1.5")
   if not checks['uncertainty_valid']:reasons.append('invalid uncertainties')
   if not checks['away_from_search_boundary']:reasons.append('search boundary')
   text+='\nFirst-pass cuts: '+('PASS' if r['first_pass'] else 'FAIL — '+'; '.join(reasons))
   if r['first_pass']:text+=f" (χ²ν,orbit = {o['reduced_chi2_orbit']:.3f})"
  else:text+='\nFirst-pass cuts: not evaluated (no orbital fit)'
  scan=r.get('scan_angle',{})
  if scan.get('scan_angle_tested'):
   text+=f"\nScan-angle test: {'PASS' if scan['scan_angle_pass'] else 'FLAG'}; ΔBIC (scan − orbit) = {scan['scan_angle_delta_bic']:.2f}"
  if r.get('selection_status')=='evaluated':
   text+=f"\nRunner-up P = {r['runner_up_period']:.1f} d; Δχ² = {r['gap']:.2f}; rule A: {'PASS' if r['rule_A'] else 'FAIL'}; rule B: {'PASS' if r['rule_B'] else 'FAIL'}"
  fig.suptitle(text,fontsize=12)
  pdf.savefig(fig);fig.savefig(D/f'{name}_overview.png',dpi=140);plt.close(fig)
print(D/'orbit_overview.pdf')
