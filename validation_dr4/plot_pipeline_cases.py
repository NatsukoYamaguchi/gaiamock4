#!/usr/bin/env python3
"""Representative end-to-end DR4 mocks and along-scan fit diagnostics."""
import os
os.environ['MPLBACKEND']='Agg'
os.environ.setdefault('MPLCONFIGDIR','/tmp/gaiamock4-mpl')
for key in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS']:os.environ[key]='1'
from pathlib import Path
import sys,json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
os.environ.setdefault('GAIAMOCK_DATA_DIR',str(ROOT.parent/'gaiamock-main'))
from gaiamock.dr4_mock_sources import DR4MockSourceGenerator
from gaiamock.dr4_pipeline import fit_dr4_mock
from gaiamock import get_astrometric_residuals_12par
BUNDLE=ROOT.parent/'dr4_orbit_selection_function_20261202'
OUT=ROOT/'validation_dr4/pipeline_cases';OUT.mkdir(exist_ok=True)
gen=DR4MockSourceGenerator(BUNDLE/'tables/acceptance_coverage_vs_G.csv',BUNDLE)
# Fixed illustrative cases, not a population or completeness experiment.
cases=[('strong',220.,2.,.3,15.55,'3e3-1e4'),
       ('single_star',220.,0.,.3,15.55,'3e3-1e4'),
       ('weak',430.,.04,.3,17.55,'3e3-1e4'),
       ('annual',365.25,.5,.2,16.55,'3e3-1e4'),
       ('eccentric',130.,1.,.85,15.55,'3e3-1e4'),
       ('long_period',4000.,2.,.4,15.55,'3e3-1e4'),
       ('faint_crowded',220.,2.,.3,20.55,'>3e5')]
reports=[]
def clean(x):
 if isinstance(x,dict):return {k:clean(v) for k,v in x.items()}
 if isinstance(x,(list,tuple,np.ndarray)):return [clean(v) for v in x]
 if isinstance(x,np.generic):x=x.item()
 if isinstance(x,float) and not np.isfinite(x):return None
 return x
with PdfPages(OUT/'all_cases.pdf') as pdf:
 for i,(name,P,amp,ecc,G,density) in enumerate(cases):
  seed=20261210+i
  source=gen.generate(150.,30.,G,1.,2.,2.,-1.,P,ecc,amp,.9,.7,1.3,1.1,density,np.random.default_rng(seed))
  result=fit_dr4_mock(source,source_id=name,c_funcs=gen.c_funcs)
  assert result['status']!='fit_failed',result
  t,psi,pf,y,formal=source.to_fitter_arrays();err=source.scaled_error_mas
  X=np.column_stack([np.sin(psi),t*np.sin(psi),np.cos(psi),t*np.cos(psi),pf])
  orbit=result['orbit'];fitted=None
  if orbit is not None:
   theta=orbit['parameters']
   fitted=get_astrometric_residuals_12par(t,psi,pf,np.zeros(len(t)),np.ones(len(t)),theta,gen.c_funcs)
   baseline=X@theta[[0,3,1,4,2]]
   np.testing.assert_allclose(np.sum(((y-fitted)/err)**2),orbit['chi2_orbit'],rtol=1e-7)
   baseline_label='fitted position, proper motion and parallax'
  else:
   coeff=np.linalg.lstsq(X/err[:,None],y/err,rcond=None)[0]
   baseline=X@coeff;baseline_label='five-parameter fit'
  # Exact noiseless injection at the retained epochs, from independent explicit projection.
  from gaiamock.dr4_mock_sources import thiele_innes
  A,B,F,H=thiele_innes(amp,.9,.7,1.3)
  mean=2*np.pi*t*365.25/P-1.1;E=mean.copy()
  for _ in range(60):E-=(E-ecc*np.sin(E)-mean)/(1-ecc*np.cos(E))
  xx,yy=np.cos(E)-ecc,np.sqrt(1-ecc**2)*np.sin(E)
  truth=(2*t+B*xx+H*yy)*np.sin(psi)+(-t+A*xx+F*yy)*np.cos(psi)+2*pf
  fig,axes=plt.subplots(3,1,figsize=(11,10),constrained_layout=True,sharex=True)
  axes[0].errorbar(t,y,yerr=err,fmt='o',ms=3,alpha=.65,label='Mock measurements (1σ = k × formal)')
  axes[0].plot(t,truth,'x',ms=4,color='C2',label='Injected noiseless signal')
  if fitted is not None:axes[0].plot(t,fitted,'x',ms=5,color='C1',label='Fitted orbit + astrometry')
  else:axes[0].plot(t,baseline,'x',ms=5,color='C1',label='Five-parameter fit')
  axes[0].set(ylabel='Along-scan position (mas)',title='Measurements and predictions at each actual scan angle');axes[0].legend(fontsize=8)
  axes[1].errorbar(t,y-baseline,yerr=err,fmt='o',ms=3,alpha=.65,label='Measurements minus baseline')
  axes[1].plot(t,truth-baseline,'x',ms=4,color='C2',label='Injection minus same baseline')
  if fitted is not None:axes[1].plot(t,fitted-baseline,'x',ms=5,color='C1',label='Fitted orbital contribution')
  axes[1].set(ylabel='Along-scan residual (mas)',title='After subtracting '+baseline_label);axes[1].legend(fontsize=8)
  prediction=fitted if fitted is not None else baseline
  axes[2].plot(t,(y-prediction)/err,'o',ms=4)
  axes[2].axhline(0,color='k',ls='--',lw=1);axes[2].axhspan(-1,1,color='C0',alpha=.1)
  axes[2].set(xlabel='Years relative to J2017.5',ylabel='Residual / σ',title='Residuals to '+('orbital fit' if fitted is not None else 'five-parameter fit'))
  for ax in axes:ax.grid(alpha=.2)
  c5=result['chi2nu5'];status=result['status']
  subtitle=f"{result['n_epochs']} epochs, {result['visibility_periods']} visibility periods; status: {status}"
  if c5 is not None:subtitle+=f'; χ²ν,5 = {c5:.2f}'
  if orbit is not None:subtitle+=f"\nP injected = {P:g} d; fitted = {orbit['period_days']:.2f} d; χ²ν,orbit = {orbit['reduced_chi2_orbit']:.2f}"
  if orbit is not None:
   failed=[key for key,value in result['first_pass_checks'].items() if not value]
   subtitle+='\nFirst-pass: '+('PASS' if result['first_pass'] else 'FAIL — '+', '.join(failed))
  fig.suptitle(f'{name.replace("_"," ").title()} — G = {G:g}, a₀ = {amp:g} mas\n'+subtitle,fontsize=12)
  pdf.savefig(fig);fig.savefig(OUT/f'{name}.pdf');fig.savefig(OUT/f'{name}.png',dpi=140);plt.close(fig)
  np.savez_compressed(OUT/f'{name}_epochs.npz',t_ast_yr=t,psi=psi,plx_factor=pf,y_obs=y,formal_error_mas=formal,scaled_error_mas=err,truth=truth,baseline=baseline,prediction=prediction)
  reports.append(dict(case=name,seed=seed,source_metadata=source.metadata,result=result))
  print(name,status,orbit['period_days'] if orbit else '',flush=True)
(OUT/'results.json').write_text(json.dumps(clean(reports),indent=2,allow_nan=False)+'\n')

lines=['case,status,first_pass,failed_cuts,a0_significance,parallax_significance,reduced_chi2_orbit,period_days,eccentricity']
for report in reports:
 r=report['result'];o=r['orbit']
 failed=';'.join(k for k,v in (r['first_pass_checks'] or {}).items() if not v)
 values=[report['case'],r['status'],str(r['first_pass']),failed]
 if o is not None:
  values += [str(o['a0_mas']/o['sigma_a0_mas']),str(o['parallax_fitted_mas']/o['sigma_parallax_mas']),str(o['reduced_chi2_orbit']),str(o['period_days']),str(o['res'][14])]
 else: values += ['']*5
 lines.append(','.join(values))
(OUT/'first_pass_summary.csv').write_text('\n'.join(lines)+'\n')
