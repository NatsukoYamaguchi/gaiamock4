#!/usr/bin/env python3
"""Compare gaiamock4's DR4MockSourceGenerator with the reference example_mock_source.py.

Both pipelines see the same source population. The reference code is copied to a temp dir
(only fitlib's install-path assert is patched, and the runner-up library is built there);
the bundle itself is not modified. The two pipelines consume random numbers differently,
so per-realization values cannot match; we compare (1) deterministic inputs exactly and
(2) output distributions over repeated realizations of each source.
"""
import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'
os.environ['MPLBACKEND'] = 'Agg'
os.environ['MPLCONFIGDIR'] = '/tmp/gaiamock4-mpl'
import argparse, json, re, shutil, subprocess, sys, tempfile, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT.parent / 'dr4_orbit_selection_function_20261202'
os.environ.setdefault('GAIAMOCK_DATA_DIR', str(ROOT.parent / 'gaiamock-main'))
sys.path.insert(0, str(ROOT / 'src'))
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt
import gaiamock
assert Path(gaiamock.__file__).resolve().parent == ROOT / 'src/gaiamock', gaiamock.__file__
from gaiamock.dr4_mock_sources import DR4MockSourceGenerator

REF_COLOR, NEW_COLOR = 'C0', 'C1'


def load_reference(tmp):
    """Copy the reference code, patch the install-path assert, build the runner-up library, import."""
    shutil.copytree(BUNDLE / 'code', tmp / 'code')
    shutil.copytree(BUNDLE / 'tables', tmp / 'tables')
    fitlib = tmp / 'code/reference/random_1e4_20261130/fitlib.py'
    text = fitlib.read_text()
    patched, n = re.subn(r'^assert any\(q in gaiamock\.__file__.*$', 'pass  # patched: gaiamock4 is the be0b9a0 fork',
                         text, flags=re.M)
    assert n == 1, 'fitlib install-path assert not found'
    fitlib.write_text(patched)
    pr = tmp / 'code/reference/gaiamock_optimizer_improvement_20261115/gaiamock_pr/src/gaiamock'
    subprocess.run(['gcc', '-O3', '-march=x86-64-v3', '-shared', '-fPIC', str(pr / 'kepler_solve_astrometry.c'),
                    '-o', str(pr / 'kepler_solve_astrometry.so'), '-lgsl', '-lgslcblas', '-lm'],
                   check=True, capture_output=True)
    sys.path.insert(0, str(tmp / 'code'))
    import example_mock_source as ex
    return ex


def population(n, seed):
    """Same illustrative population as example_mock_source.main()."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        out.append(dict(ra=rng.uniform(0, 360), dec=np.degrees(np.arcsin(rng.uniform(-1, 1))),
                        G=rng.uniform(12, 19), bp_rp=rng.uniform(0.5, 2.0),
                        parallax=10 ** rng.uniform(-0.5, 1), pmra=rng.normal(0, 10), pmdec=rng.normal(0, 10),
                        P=10 ** rng.uniform(1.5, 3.5), ecc=rng.uniform(0, 0.8), a0=10 ** rng.uniform(-1, 0.5),
                        inc=np.arccos(rng.uniform(-1, 1)), Omega=rng.uniform(0, np.pi),
                        omega=rng.uniform(0, 2 * np.pi), phi_p=rng.uniform(0, 2 * np.pi)))
    return out


def new_epochs(gen, src, rng, density):
    mock = gen.generate(ra=src['ra'], dec=src['dec'], G=src['G'], bp_rp=src['bp_rp'], parallax=src['parallax'],
                        pmra=src['pmra'], pmdec=src['pmdec'], period_days=src['P'], ecc=src['ecc'], a0_mas=src['a0'],
                        inc=src['inc'], Omega=src['Omega'], omega=src['omega'], phi_peri=src['phi_p'],
                        density_class=density, rng=rng)
    return [np.ascontiguousarray(a) for a in mock.to_fitter_arrays()], mock.metadata['noise']['k_scale']


def model_signal(ex, arr, src):
    """Reference-model signal at the given epochs (reference thiele_innes + 12-parameter model)."""
    t, psi, pf = arr[0], arr[1], arr[2]
    theta = np.array([0., 0., src['parallax'], src['pmra'], src['pmdec'], src['P'], src['ecc'], src['phi_p'],
                      *ex.thiele_innes(src['a0'], src['inc'], src['Omega'], src['omega'])])
    n = len(t)
    return gaiamock.get_astrometric_residuals_12par(t, psi, pf, np.zeros(n), np.ones(n), theta, ex.C_FUNCS)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--n-sources', type=int, default=30)
    ap.add_argument('--reps', type=int, default=40, help='realizations per source and pipeline (epochs + triage)')
    ap.add_argument('--fit-reps', type=int, default=1, help='realizations per source and pipeline sent to the orbit fit')
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--density-class', default='3e3-1e4')
    ap.add_argument('--out', type=Path, default=ROOT / 'validation_dr4/example_comparison')
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix='dr4_ref_') as tmp:
        ex = load_reference(Path(tmp))
        RP = ex.RP
        ex.ACC = ex.ACC_ALL[ex.ACC_ALL.density_class == args.density_class]
        gen = DR4MockSourceGenerator(BUNDLE / 'tables/acceptance_coverage_vs_G.csv', BUNDLE)
        pop = population(args.n_sources, args.seed)

        # 1. deterministic inputs must agree exactly
        det = []
        for i, s in enumerate(pop):
            formal, k, _ = gen.noise_model.parameters(s['G'], s['bp_rp'])
            tab = gaiamock.get_gost_one_position(s['ra'], s['dec'], data_release='dr4')
            jd = np.asarray(gaiamock.fetch_table_element([ex.COLS[2]], tab)[0], float)
            det.append(dict(source=i, G=s['G'],
                            d_sigma=formal - ex.sigma_formal(s['G']), d_k=k - ex.k_scale(s['G'], s['bp_rp']),
                            d_p=gen.retention.probability(s['G'], args.density_class) - ex.accepted_fraction(s['G']),
                            n_table=len(jd), n_dr4_window=int(((jd > 2456891.5) & (jd < 2458868.5)).sum())))
        det = pd.DataFrame(det)

        # 2. repeated realizations: epochs + triage statistic, plus noise z-scores
        rows, z = [], {'ref': [], 'new': []}
        t0 = time.time()
        for i, s in enumerate(pop):
            for r in range(args.reps):
                for name in ('ref', 'new'):
                    rng = np.random.default_rng([args.seed, i, r, name == 'new'])
                    if name == 'ref':
                        arr, k = ex.mock_epochs(rng=rng, **s)
                    else:
                        arr, k = new_epochs(gen, s, rng, args.density_class)
                    n, vis, c5 = RP.triage(arr, k)
                    rows.append(dict(source=i, rep=r, pipeline=name, n=n, vis=vis, chi2nu5=c5, k=k,
                                     covered=bool(n >= 13 and vis >= 12), triage=bool(c5 > RP.CHI2NU5)))
                    if r == 0 and n:
                        z[name].append((arr[3] - model_signal(ex, arr, s)) / (k * arr[4]))
            print(f'epochs/triage: source {i + 1}/{len(pop)}  ({time.time() - t0:.0f}s)', flush=True)
        df = pd.DataFrame(rows)
        z = {k: np.concatenate(v) for k, v in z.items()}

        # 3. downstream orbit fit on the same covered+triaged realizations
        fits = []
        t0 = time.time()
        for i, s in enumerate(pop):
            for r in range(args.fit_reps):
                for name in ('ref', 'new'):
                    rng = np.random.default_rng([args.seed, 10 ** 6 + i, r, name == 'new'])
                    arr, k = ex.mock_epochs(rng=rng, **s) if name == 'ref' else new_epochs(gen, s, rng, args.density_class)
                    n, vis, c5 = RP.triage(arr, k)
                    rec = dict(source=i, rep=r, pipeline=name, n=n, P_true=s['P'], a0_true=s['a0'],
                               covered=bool(n >= 13 and vis >= 12), triage=bool(c5 > RP.CHI2NU5), status='not_fitted')
                    if rec['covered'] and rec['triage']:
                        o = RP.stage2((i, arr, dict(epoch_error_scale=k, parallax_bias_mas=0.)))
                        rec.update(status=o['status'], P_fit=o['period_days'], first_pass=bool(o['first_pass']),
                                   a0_over_err=o['a0_mas'] / o['sigma_a0_mas'])
                    fits.append(rec)
            print(f'orbit fit: source {i + 1}/{len(pop)}  ({time.time() - t0:.0f}s)', flush=True)
        fits = pd.DataFrame(fits)

    df.to_csv(args.out / 'epochs_triage.csv', index=False)
    fits.to_csv(args.out / 'orbit_fits.csv', index=False)
    det.to_csv(args.out / 'deterministic_inputs.csv', index=False)

    # ---- summary statistics -------------------------------------------------
    g = df.groupby(['source', 'pipeline'])
    per = g.agg(n_mean=('n', 'mean'), n_sem=('n', 'sem'), cov=('covered', 'mean'),
                c5=('chi2nu5', 'median'), trg=('triage', 'mean')).unstack('pipeline')
    summary = dict(
        n_sources=args.n_sources, reps=args.reps, fit_reps=args.fit_reps, density_class=args.density_class,
        max_abs_d_sigma=float(det.d_sigma.abs().max()), max_abs_d_k=float(det.d_k.abs().max()),
        max_abs_d_p=float(det.d_p.abs().max()),
        sources_with_table_outside_dr4_window=int((det.n_table != det.n_dr4_window).sum()),
        mean_n_epochs=df.groupby('pipeline').n.mean().to_dict(),
        coverage_fraction=df.groupby('pipeline').covered.mean().to_dict(),
        triage_fraction_among_covered=df[df.covered].groupby('pipeline').triage.mean().to_dict(),
        noise_z={k: dict(mean=float(v.mean()), std=float(v.std()), n=int(len(v))) for k, v in z.items()},
        noise_z_ks_vs_normal={k: float(stats.kstest(v, 'norm').pvalue) for k, v in z.items()},
        fit_status_counts={k: v.status.value_counts().to_dict() for k, v in fits.groupby('pipeline')})
    # per-source paired z-test on mean epoch count (ours - ref)
    d = (per[('n_mean', 'new')] - per[('n_mean', 'ref')])
    se = np.hypot(per[('n_sem', 'new')], per[('n_sem', 'ref')])
    summary['n_mean_pull_new_minus_ref'] = dict(mean=float((d / se).mean()), std=float((d / se).std()),
                                                  max_abs=float((d / se).abs().max()))
    (args.out / 'summary.json').write_text(json.dumps(summary, indent=2, default=float))

    # ---- figure ----------------------------------------------------------------
    fig, ax = plt.subplots(2, 3, figsize=(15, 8), constrained_layout=True)

    def one_to_one(a, x, y, xlabel, ylabel, title, log=False):
        a.scatter(per[(x, 'ref')], per[(x, 'new')], s=36, color=NEW_COLOR, edgecolor='white', linewidth=.8, zorder=3)
        lo = min(per[(x, 'ref')].min(), per[(x, 'new')].min()); hi = max(per[(x, 'ref')].max(), per[(x, 'new')].max())
        a.plot([lo, hi], [lo, hi], color='#555', lw=1, zorder=1)
        if log: a.set_xscale('log'); a.set_yscale('log')
        a.set_xlabel(xlabel); a.set_ylabel(ylabel); a.set_title(title)

    one_to_one(ax[0, 0], 'n_mean', None, 'reference: mean accepted epochs', 'gaiamock4: mean accepted epochs',
               f'Accepted epochs per source (mean of {args.reps})')
    ax[0, 0].errorbar(per[('n_mean', 'ref')], per[('n_mean', 'new')], xerr=per[('n_sem', 'ref')], yerr=per[('n_sem', 'new')],
                      fmt='none', ecolor=NEW_COLOR, alpha=.5, zorder=2)
    one_to_one(ax[0, 1], 'trg', None, 'reference: triage pass fraction', 'gaiamock4: triage pass fraction',
               'Fraction passing triage (χ²/ν > threshold)')
    one_to_one(ax[0, 2], 'c5', None, 'reference: median χ²/ν (5-parameter)', 'gaiamock4: median χ²/ν (5-parameter)',
               'Triage statistic per source', log=True)
    ax[0, 2].axhline(RP.CHI2NU5, color='#999', ls=':', lw=1); ax[0, 2].axvline(RP.CHI2NU5, color='#999', ls=':', lw=1)

    a = ax[1, 0]
    xs = np.linspace(-4.5, 4.5, 300)
    for name, label, col in (('ref', 'reference', REF_COLOR), ('new', 'gaiamock4', NEW_COLOR)):
        a.hist(z[name], bins=60, range=(-4.5, 4.5), density=True, histtype='step', lw=1.8, color=col,
               label=f"{label}: mean {z[name].mean():+.3f}, std {z[name].std():.3f}")
    a.plot(xs, stats.norm.pdf(xs), color='#555', lw=1, label='N(0, 1)')
    a.set_xlabel('(y − model) / (k σ_formal)'); a.set_ylabel('density')
    a.set_title('Noise after removing the signal'); a.legend(fontsize=8, loc='upper left')
    a.set_ylim(0, 0.62)

    a = ax[1, 1]
    labels = ['pass triage', 'orbital fit', 'first-pass cuts', 'period within 5%']
    rates = {}
    for name in ('ref', 'new'):
        f = fits[fits.pipeline == name]
        orb = f.status.str.startswith('orbital')
        rates[name] = [f.triage.mean(), orb.mean(), (f.get('first_pass', False) == True).mean(),
                       (orb & ((f.P_fit / f.P_true - 1).abs() < .05)).mean()]
    w = .38
    for j, (name, col, lab) in enumerate((('ref', REF_COLOR, 'reference'), ('new', NEW_COLOR, 'gaiamock4'))):
        a.bar(np.arange(4) + (j - .5) * w, rates[name], w, color=col, label=lab)
    a.set_xticks(np.arange(4)); a.set_xticklabels(labels, rotation=15, ha='right', fontsize=9)
    a.set_ylim(0, 1); a.set_ylabel(f'fraction of {len(fits) // 2} realizations')
    a.set_title('Downstream outcome rates'); a.legend(fontsize=8, loc='lower left')
    summary['downstream_rates'] = {k: dict(zip(labels, map(float, v))) for k, v in rates.items()}
    m = len(fits) // 2
    pooled = [(r + n_) / 2 for r, n_ in zip(rates['ref'], rates['new'])]
    summary['downstream_rate_z_new_minus_ref'] = {
        l: float((rates['new'][i] - rates['ref'][i]) / np.sqrt(max(pooled[i] * (1 - pooled[i]) * 2 / m, 1e-12)))
        for i, l in enumerate(labels)}
    (args.out / 'summary.json').write_text(json.dumps(summary, indent=2, default=float))

    a = ax[1, 2]
    for name, label, col, mk in (('ref', 'reference', REF_COLOR, 'o'), ('new', 'gaiamock4', NEW_COLOR, 's')):
        f = fits[(fits.pipeline == name) & fits.status.str.startswith('orbital')]
        a.scatter(f.P_true, f.P_fit, s=30, color=col, marker=mk, edgecolor='white', linewidth=.6, alpha=.85, label=label)
    a.plot([30, 1e4], [30, 1e4], color='#555', lw=1)
    a.set_xscale('log'); a.set_yscale('log'); a.set_xlabel('true period (d)'); a.set_ylabel('fitted period (d)')
    a.set_title('Period recovery (orbital fits only)'); a.legend(fontsize=8)

    for a in ax.flat:
        a.grid(alpha=.2)
    fig.suptitle(f'gaiamock4 DR4MockSourceGenerator vs reference example_mock_source.py  '
                 f'({args.n_sources} sources, density class {args.density_class})', fontsize=13)

    fig.savefig(args.out / 'comparison.png', dpi=150)
    fig.savefig(args.out / 'comparison.pdf')
    print(json.dumps(summary, indent=2, default=float))


if __name__ == '__main__':
    main()
