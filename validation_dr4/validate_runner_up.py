"""Compare runner-up outputs to independently built reference, and preserve best fit."""
from validate_fitter import ROOT, build, epochs, load, sha
import ast, ctypes, json, tempfile
import numpy as np
from gaiamock import read_in_C_functions
from gaiamock.dr4_runner_up import runner_up, gap_of
from gaiamock import dr4_rules
ref=ROOT.parent/'dr4_orbit_selection_function_20261202/code/reference'
c=ref/'gaiamock_optimizer_improvement_20261115/gaiamock_pr/src/gaiamock/kepler_solve_astrometry.c'
rules=load('reference_rules',ref/'gaiamock_optimizer_improvement_20261115/solution_filtering/rules.py')
tree=ast.parse((ref/'random_1e4_20261130/fitlib.py').read_text())
node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='gap_of')
ns={'np':np};exec(compile(ast.Module(body=[node],type_ignores=[]),'reference_gap','exec'),ns)
local=read_in_C_functions();rows=[]
with tempfile.TemporaryDirectory() as tmp:
 lib,_=build(c,__import__('pathlib').Path(tmp)/'reference.so')
 for i,(P,a,e) in enumerate([(220,2,.3),(365.25,.5,.2),(130,1,.85),(4000,2,.4),(430,.04,.3),(220,0,.3)]):
  arr,k=epochs(i,P,a,e);arr=list(arr);arr[-1]=arr[-1]*k
  got=runner_up(*arr,c_funcs=local);expected=runner_up(*arr,c_funcs=lib)
  np.testing.assert_allclose(got,expected,rtol=1e-7,atol=1e-8)
  best=np.zeros(4);lo=np.array([10.,0.,0.]);hi=np.array([1e4,2*np.pi,.99])
  ptr=lambda x:ctypes.c_void_p(x.ctypes.data)
  local.run_astfit_periodogram_multistart_v2(*map(ptr,arr),ptr(lo),ptr(hi),ptr(best),ctypes.c_int(len(arr[0])),ctypes.c_int(0))
  np.testing.assert_array_equal(got[:4],best)
  for adopted in (got[0],got[0]*2):
   args=(adopted,got[3]+1,got[0],got[3],got[4],got[7])
   np.testing.assert_allclose(gap_of(*args),ns['gap_of'](*args),equal_nan=True)
  rows.append(dict(period=P,output=got.tolist()))
# Cover both branches, threshold equality, and distinct-period gate.
rng=np.random.default_rng(5)
P=np.array([1000.,1000.01,220.,4000.]*100)
gap=rng.uniform(-10,100,len(P));alt=P*rng.uniform(.1,2,len(P));sig=P*.02
d=rng.uniform(-10,110,len(P));h=rng.uniform(-10,110,len(P))
for label in ('A','B'):
 np.testing.assert_array_equal(dr4_rules.passes(label,P,d,h,gap,alt,sig),rules.passes(label,P,d,h,gap,alt,sig))
np.testing.assert_array_equal(dr4_rules.period_class(P,gap,alt,sig),rules.period_class(P,gap,alt,sig))
(ROOT/'validation_dr4/runner_up_results.json').write_text(json.dumps(dict(passed=True,reference_sha256=sha(c),cases=rows,rule_comparisons=800),indent=2)+'\n')
print('Passed six compiled-reference searches, best-fit preservation, gap comparisons, and 800 rule comparisons')
