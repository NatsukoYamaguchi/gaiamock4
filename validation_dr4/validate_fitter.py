#!/usr/bin/env python3
"""Compare the local fitter with unchanged production wrapper + bundled C.
No installed package is replaced; no GOST data or selection cuts are used.
"""
import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'
os.environ['MPLBACKEND'] = 'Agg'
os.environ['MPLCONFIGDIR'] = '/tmp/gaiamock4-mpl'
import argparse
import ctypes
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import numpy as np
import scipy
import gaiamock as gm
assert Path(gm.__file__).resolve().parent == ROOT / 'src/gaiamock', gm.__file__

OPTIONS = dict(binned=True, nss_statistics='ccd', ruwe_min=0.,
               skip_acceleration=True, reject_outlier=False,
               optimizer='periodogram_multistart_v2', verbose=False,
               show_residuals=False)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def build(source, target):
    cmd = ['gcc', '-O3', '-march=x86-64-v3', '-shared', '-fPIC', str(source),
           '-o', str(target), '-lgsl', '-lgslcblas', '-lm']
    subprocess.run(cmd, check=True, capture_output=True)
    lib = ctypes.CDLL(str(target))
    lib.get_chi2_astrometry_fast.restype = ctypes.c_double
    return lib, cmd


def epochs(seed, period, amplitude, ecc, n=80):
    rng = np.random.default_rng(seed)
    t = np.sort(rng.uniform(-2.7, 2.7, n))
    psi = rng.uniform(0, 2*np.pi, n)
    pf = np.sin(2*np.pi*t)*np.sin(psi) + .6*np.cos(2*np.pi*t)*np.cos(psi)
    formal = rng.uniform(.08, .12, n)
    k = 1.17
    # Independent Newton solution of Kepler's equation and explicit sky projection.
    phase = 1.1
    mean = 2*np.pi*t*365.25/period - phase
    E = mean.copy()
    for _ in range(40):
        E -= (E-ecc*np.sin(E)-mean)/(1-ecc*np.cos(E))
    X, Y = np.cos(E)-ecc, np.sqrt(1-ecc**2)*np.sin(E)
    inc, node, peri = .9, .7, 1.3
    A = amplitude*(np.cos(peri)*np.cos(node)-np.sin(peri)*np.sin(node)*np.cos(inc))
    B = amplitude*(np.cos(peri)*np.sin(node)+np.sin(peri)*np.cos(node)*np.cos(inc))
    F = -amplitude*(np.sin(peri)*np.cos(node)+np.cos(peri)*np.sin(node)*np.cos(inc))
    G = -amplitude*(np.sin(peri)*np.sin(node)-np.cos(peri)*np.cos(node)*np.cos(inc))
    y0 = (.2+2*t+B*X+G*Y)*np.sin(psi)+(-.3-t+A*X+F*Y)*np.cos(psi)+2*pf
    y = y0 + rng.normal(size=n)*formal*k
    return [np.ascontiguousarray(a) for a in (t, psi, pf, y, formal)], k


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--reference', type=Path, default=ROOT.parent/'dr4_orbit_selection_function_20261202/code/reference')
    ap.add_argument('--output', type=Path, default=ROOT/'validation_dr4/results.json')
    args = ap.parse_args()
    ref = args.reference.resolve()
    load('parallax_correction', ref/'epoch_orbit_fits_20261114/vendor/parallax_correction.py')
    load('scan_angle_screen', ref/'epoch_refit_20261117/scan_angle_screen.py')
    om = load('orbit_model', ref/'epoch_refit_20261117/orbit_model.py')
    sources = [ROOT/'src/gaiamock/kepler_solve_astrometry.c',
               ref/'gaiamock_optimizer_improvement_20261115/gaiamock_pr/src/gaiamock/kepler_solve_astrometry.c']
    rows = []
    with tempfile.TemporaryDirectory(prefix='gaiamock4-validation-') as tmp:
        local, cmd1 = build(sources[0], Path(tmp)/'local.so')
        reference, cmd2 = build(sources[1], Path(tmp)/'reference.so')
        om.C_FUNCS = reference
        cases = [('strong', 220., 2., .3, 80), ('annual',365.25,2.,.2,80),
                 ('long',2800.,2.,.4,80), ('weak',430.,.04,.3,80),
                 ('eccentric',130.,2.,.85,80), ('coverage',220.,2.,.3,12)]
        for j, (name, period, amp, ecc, n) in enumerate(cases):
            for realization in range(3):
                seed = 20261202 + j*10 + realization
                arr, k = epochs(seed, period, amp, ecc, n)
                t, psi, pf, y, err = arr
                kw = dict(t_ast_yr=t, psi=psi, plx_factor=pf, ast_obs=y, ast_err=err*k)
                got = np.asarray(gm.fit_full_astrometric_cascade(**kw, c_funcs=local, **OPTIONS))
                expected = om.fit_one((seed, arr, dict(epoch_error_scale=k, parallax_bias_mas=0.)))
                assert expected['status'] != 'failed', expected
                np.testing.assert_allclose(got, expected['res'], rtol=1e-7, atol=1e-8, equal_nan=True)
                row = dict(case=name, seed=seed, status=expected['status'],
                           true_period=period, fit_period=float(got[10]),
                           max_abs_output_difference=float(np.nanmax(np.abs(got-expected['res']))))
                if n < 13:
                    assert expected['status'] == 'insufficient_coverage' and np.all(got == 0)
                else:
                    chi, mu = gm.get_astrometric_chi2(**kw, c_funcs=local, P=got[10], phi_p=got[12], ecc=got[14], reject_outlier=False)
                    theta = np.array([mu[0],mu[2],mu[4],mu[1],mu[3],got[10],got[14],got[12],mu[7],mu[5],mu[8],mu[6]])
                    residual = gm.get_astrometric_residuals_12par(**kw, c_funcs=local, theta_array=theta, reject_outlier=False)
                    np.testing.assert_allclose(theta, expected['parameters'], rtol=1e-7, atol=1e-8)
                    np.testing.assert_allclose(chi, expected['chi2_orbit'], rtol=1e-7, atol=1e-8)
                    np.testing.assert_allclose(residual@residual, chi, rtol=1e-7, atol=1e-8)
                    valid = bool(np.all(np.isfinite(got[[1,3,5,7,9,11,13,15,18]])) and np.all(got[[1,3,5,7,9,11,13,15,18]] > 0))
                    assert expected['status'] == ('orbital' if valid else 'orbital_uncertainty_invalid')
                    row.update(chi2=float(chi), period_fractional_error=float(got[10]/period-1),
                               chi2_difference=float(chi-expected['chi2_orbit']))
                rows.append(row)
                print(name, seed, expected['status'], row['max_abs_output_difference'], flush=True)
        report = dict(passed=True, cases=rows, options=OPTIONS, numpy=np.__version__, scipy=scipy.__version__,
                      python=sys.version, module=gm.__file__,
                      commit=subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip(),
                      compiler=subprocess.check_output(['gcc','--version'],text=True).splitlines()[0],
                      gsl=subprocess.check_output(['gsl-config','--version'],text=True).strip(),
                      build_commands=[cmd1,cmd2], source_sha256={str(p):sha(p) for p in sources},
                      wrapper_sha256=sha(ref/'epoch_refit_20261117/orbit_model.py'),
                      library_sha256={str(p):sha(p) for p in (Path(tmp)/'local.so',Path(tmp)/'reference.so')},
                      tolerances=dict(rtol=1e-7,atol=1e-8),
                      limitation='Shared Python fitter; separately compiled bundled production C and unchanged reference wrapper. Synthetic sampling, not Gaia completeness.')
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
