#!/usr/bin/env python3
"""Check local gates and orbit outputs against unchanged reference functions."""
from validate_fitter import ROOT, load, epochs, sha
import ast
import json
import numpy as np
from gaiamock.dr4_pipeline import run_dr4_pipeline
ref=ROOT.parent/'dr4_orbit_selection_function_20261202/code/reference'
load('parallax_correction',ref/'epoch_orbit_fits_20261114/vendor/parallax_correction.py')
load('scan_angle_screen',ref/'epoch_refit_20261117/scan_angle_screen.py')
om=load('orbit_model',ref/'epoch_refit_20261117/orbit_model.py')
p=ref/'random_1e4_20261130/run_pipeline.py'
tree=ast.parse(p.read_text());node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='triage')
ns={'np':np};exec(compile(ast.Module(body=[node],type_ignores=[]),str(p),'exec'),ns)
rows=[]
for n,amp in [(0,0),(12,0),(80,0),(80,2)]:
 for seed in range(3):
  arr,k=epochs(seed,220,amp,.3,n=n)
  got=run_dr4_pipeline(arr,k)
  nr,vr,cr=ns['triage'](arr,k)
  assert (got['n_epochs'],got['visibility_periods'])==(nr,vr)
  if np.isfinite(cr):np.testing.assert_allclose(got['chi2nu5'],cr,rtol=1e-12)
  assert got['triage_pass']==bool(np.isfinite(cr) and cr>1.30)
  if got['triage_pass']:
   expected=om.fit_one((seed,arr,dict(epoch_error_scale=k,parallax_bias_mas=0.)))
   assert got['status']==expected['status']
   r=expected
   fp=bool(r['status']=='orbital' and r['a0_mas']/r['sigma_a0_mas']>5 and r['parallax_fitted_mas']/r['sigma_parallax_mas']>5 and r['reduced_chi2_orbit']<1.5 and r['uncertainty_valid'] and not r['search_boundary'])
   assert got['first_pass']==fp
   assert got['orbit']['search_boundary']==r['search_boundary']
   if fp:
    for key,value in got['scan_angle'].items():
     if key.endswith('_seconds'):continue
     if isinstance(value,float):np.testing.assert_allclose(value,r[key],rtol=1e-7,atol=1e-8,equal_nan=True)
     else:assert value==r[key],key
   else:assert not got['scan_angle']['scan_angle_tested']
   np.testing.assert_allclose(got['orbit']['res'],expected['res'],rtol=1e-7,atol=1e-8,equal_nan=True)
   np.testing.assert_allclose(got['orbit']['chi2_orbit'],expected['chi2_orbit'],rtol=1e-7)
  rows.append(dict(n=n,amplitude=amp,seed=seed,status=got['status'],first_pass=got['first_pass'],chi2nu5=got['chi2nu5']))
out=ROOT/'validation_dr4/pipeline_results.json'
out.write_text(json.dumps(dict(passed=True,cases=rows,reference_triage_sha256=sha(p)),indent=2)+'\n')
print('Passed',len(rows),'reference comparisons')
