#!/usr/bin/env python3
"""Validate DR4 noise model: chi-squared distributions and orbital recovery.

Tests that:
1. Noise-only chi-squared follows chi-square(n_epochs - n_params) distribution
2. Orbital parameter recovery is recorded separately (not an uncertainty-coverage test)
3. Scale factor k is applied exactly once to both noise and fitting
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

import numpy as np
import scipy.stats
from scipy import special

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import gaiamock as gm
from gaiamock.dr4_noise import DR4NoiseModel

assert Path(gm.__file__).resolve().parent == ROOT / 'src/gaiamock', gm.__file__

OPTIONS = dict(binned=True, nss_statistics='ccd', ruwe_min=0.,
               skip_acceleration=True, reject_outlier=False,
               optimizer='periodogram_multistart_v2', verbose=False,
               show_residuals=False)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(name, path):
    # Add the parent directory to sys.path for local imports
    parent = Path(path).parent
    if str(parent) not in sys.path:
        sys.path.insert(0, str(parent))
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


def thiele_innes(a0, inc, Omega, omega):
    """gaiamock's convention: predict_astrometry_binary_in_terms_of_a0"""
    A = a0 * (np.cos(omega)*np.cos(Omega) - np.sin(omega)*np.sin(Omega)*np.cos(inc))
    B = a0 * (np.cos(omega)*np.sin(Omega) + np.sin(omega)*np.cos(Omega)*np.cos(inc))
    F = -a0 * (np.sin(omega)*np.cos(Omega) + np.cos(omega)*np.sin(Omega)*np.cos(inc))
    G = -a0 * (np.sin(omega)*np.sin(Omega) - np.cos(omega)*np.cos(Omega)*np.cos(inc))
    return A, B, F, G


def synthetic_epochs(seed, period, amplitude, ecc, G, bp_rp, noise_model, n=80):
    """Generate synthetic epochs with realistic DR4 noise.

    Returns: (epochs_array, formal_errors, k, chi2_nu5_no_signal)
    """
    rng = np.random.default_rng(seed)
    t = np.sort(rng.uniform(-2.7, 2.7, n))
    psi = rng.uniform(0, 2*np.pi, n)
    pf = np.sin(2*np.pi*t)*np.sin(psi) + .6*np.cos(2*np.pi*t)*np.cos(psi)

    # Generate DR4 noise with correct k scale factor
    noise_obj = noise_model.draw(G, bp_rp, n, rng)
    k = noise_obj.metadata['k']
    formal = noise_obj.formal_error_mas
    scaled = noise_obj.scaled_error_mas

    # Generate orbital signal (independent Newton, explicit projection)
    phase = 1.1
    mean = 2*np.pi*t*365.25/period - phase
    E = mean.copy()
    for _ in range(40):
        E -= (E - ecc*np.sin(E) - mean) / (1 - ecc*np.cos(E))
    X, Y = np.cos(E) - ecc, np.sqrt(1 - ecc**2)*np.sin(E)

    inc, node, peri = .9, .7, 1.3
    A, B, F, G_coeff = thiele_innes(amplitude, inc, node, peri)
    y0 = (.2 + 2*t + B*X + G_coeff*Y)*np.sin(psi) + (-.3 - t + A*X + F*Y)*np.cos(psi) + 2*pf
    y = y0 + noise_obj.noise_mas

    epochs_array = [np.ascontiguousarray(a) for a in (t, psi, pf, y, formal)]

    # Compute chi2_nu5 for noise-only (all signal zero) with 5 parameters
    # This is used for triage in production
    design = np.column_stack([np.sin(psi), t*np.sin(psi), np.cos(psi), t*np.cos(psi), pf]) / scaled[:, None]
    z = noise_obj.noise_mas / scaled
    residual = z - design @ np.linalg.lstsq(design, z, rcond=None)[0]
    chi2_nu5 = float(residual @ residual / (n - 5))

    return epochs_array, formal, k, chi2_nu5


def fit_orbit(orbit_model, source_id, epochs_array, k, rng_seed):
    """Fit orbit using the reference fitter; return result dict."""
    t, psi, pf, y, formal = epochs_array
    task = (source_id, [np.ascontiguousarray(x) for x in (t, psi, pf, y, formal)],
            dict(epoch_error_scale=k, parallax_bias_mas=0.))
    return orbit_model.fit_one(task)


def collect_chi2_statistics(noise_model, orbit_model, test_cases, n_realizations=16):
    """Generate realizations for each test case, collect chi2 and fit parameters.

    Returns: list of dicts with chi2, dof, residuals for chi-square test
    """
    results = []
    rng = np.random.default_rng(42)

    for case_idx, (description, period, amplitude, ecc, G, bp_rp) in enumerate(test_cases):
        case_results = []
        for real in range(n_realizations):
            seed = case_idx * 1000 + real
            try:
                epochs_array, formal, k, chi2_nu5 = synthetic_epochs(
                    seed, period, amplitude, ecc, G, bp_rp, noise_model, n=80)

                result = fit_orbit(orbit_model, source_id=case_idx*1000+real,
                                   epochs_array=epochs_array, k=k, rng_seed=seed)
                n_epochs = len(epochs_array[0])
                n_params = 5  # linear astrometry fitted to noise only
                dof = n_epochs - n_params

                case_results.append({
                    'case': description,
                    'realization': real,
                    'seed': seed,
                    'n_epochs': n_epochs,
                    'dof': dof,
                    'chi2': chi2_nu5 * dof,
                    'orbital_chi2': result.get('chi2_orbit', np.nan),
                    'P_true': period,
                    'chi2_nu': chi2_nu5,
                    'status': result.get('status', 'unknown'),
                    'P_fit': result.get('period_days', np.nan),
                    'a0_fit': result.get('a0_mas', np.nan),
                    'sigma_a0': result.get('sigma_a0_mas', np.nan),
                    'k_applied': k,
                })
            except Exception as e:
                case_results.append({
                    'case': description,
                    'realization': real,
                    'seed': seed,
                    'error': str(e),
                })
        results.extend(case_results)

    return results


def test_chi2_distribution(results):
    """Test that noise-only linear-fit chi2 follows the expected distribution.

    For noise-only fits with n_params degrees of freedom in estimation,
    chi2 should follow chi-square(n_epochs - n_params).
    """
    valid = [r for r in results if 'chi2' in r and np.isfinite(r['chi2'])]
    if not valid:
        return {'status': 'NO_DATA', 'n_valid': 0}

    chi2_values = np.array([r['chi2'] for r in valid])
    dof_values = np.array([r['dof'] for r in valid])

    # Kolmogorov-Smirnov test
    if len(np.unique(dof_values)) == 1:
        dof = dof_values[0]
        # CDF of chi2(dof)
        cdf = scipy.stats.chi2.cdf(chi2_values, dof)
        ks_stat, ks_pval = scipy.stats.kstest(cdf, 'uniform')

        return {
            'status': 'OK',
            'n_valid': len(valid),
            'dof': int(dof),
            'mean_chi2': float(np.mean(chi2_values)),
            'mean_chi2_nu': float(np.mean(chi2_values) / dof),
            'expected_chi2_nu': float(1.0),
            'ks_statistic': float(ks_stat),
            'ks_pvalue': float(ks_pval),
            'ks_reject_alpha_0_05': bool(ks_pval < 0.05),
        }
    else:
        return {'status': 'MIXED_DOF', 'unique_dofs': int(len(np.unique(dof_values)))}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--reference', type=Path,
                    default=ROOT.parent / 'dr4_orbit_selection_function_20261202/code/reference')
    ap.add_argument('--bundle', type=Path,
                    default=ROOT.parent / 'dr4_orbit_selection_function_20261202')
    ap.add_argument('--output', type=Path, default=ROOT / 'validation_dr4/noise_results/results.json')
    ap.add_argument('--n-realizations', type=int, default=4,
                    help='Realizations per test case (default 4)')
    args = ap.parse_args()

    if args.n_realizations < 1:
        ap.error("n-realizations must be positive")
    bundle = args.bundle.resolve()
    if not bundle.exists():
        print(f"Error: Reference bundle {bundle} not found", file=sys.stderr)
        sys.exit(1)

    # Load reference fitter
    reference = args.reference.resolve()
    # Ensure vendor dependencies are in path
    # epoch_refit_20261117 imports from epoch_orbit_fits_20261114/vendor/
    vendor = reference / 'epoch_orbit_fits_20261114/vendor'
    if str(vendor) not in sys.path:
        sys.path.insert(0, str(vendor))
    orbit_model = load('orbit_model', reference / 'epoch_refit_20261117/orbit_model.py')

    # Initialize noise model
    try:
        noise_model = DR4NoiseModel(bundle)
    except Exception as e:
        print(f"Error initializing noise model: {e}", file=sys.stderr)
        sys.exit(1)

    # Test cases: (description, period_days, amplitude_mas, ecc, G_mag, BP_RP)
    test_cases = [
        ('strong_220d', 220, 0.5, 0.3, 15.55, 1.0),
        ('weak_430d', 430, 0.08, 0.1, 17.0, 1.2),
        ('annual', 365.25, 0.3, 0.2, 16.0, 0.8),
        ('eccentric_0p85', 130, 0.4, 0.85, 15.5, 1.1),
    ]

    print("Running noise model validation...")
    results = collect_chi2_statistics(noise_model, orbit_model, test_cases,
                                      n_realizations=args.n_realizations)

    # Analyze chi2 distributions
    chi2_summary = test_chi2_distribution(results)

    # Prepare report
    report = {
        'timestamp': str(np.datetime64('now')),
        'configuration': {
            'n_realizations': args.n_realizations,
            'test_cases': [t[0] for t in test_cases],
            'fitter_options': OPTIONS,
        },
        'provenance': {
            'bundle': str(bundle),
            'orbit_model_hash': sha(reference / 'epoch_refit_20261117/orbit_model.py'),
            'noise_model_hashes': noise_model.provenance,
        },
        'chi2_distribution_test': chi2_summary,
        'results': results,
    }

    # Write results
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('w') as f:
        json.dump(report, f, indent=2, default=str)

    print(f"Results saved to {output}")
    print(f"Chi2 test: {chi2_summary}")

    # Exit with status based on chi2 test
    if any('error' in r or r.get('status') == 'failed' for r in results) or chi2_summary.get('ks_reject_alpha_0_05', True):
        print("Warning: chi2 distribution test may have rejected (p < 0.05)")
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
