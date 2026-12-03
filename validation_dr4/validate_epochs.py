#!/usr/bin/env python3
"""Retention/coverage diagnostics on fixed real GOST schedules, no orbit fitting."""
import os
os.environ['MPLBACKEND'] = 'Agg'
os.environ.setdefault('MPLCONFIGDIR','/tmp/gaiamock4-mpl')
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
import argparse
import csv
import json
import numpy as np
import matplotlib.pyplot as plt
from gaiamock import get_gost_one_position
from gaiamock.dr4_epochs import DR4Retention, retain_dr4_transits, DENSITY_CLASSES


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--table',type=Path,default=ROOT.parent/'dr4_orbit_selection_function_20261202/tables/acceptance_coverage_vs_G.csv')
    ap.add_argument('--positions',type=int,default=128)
    ap.add_argument('--realizations',type=int,default=16)
    ap.add_argument('--output',type=Path,default=ROOT/'validation_dr4/epoch_results')
    args = ap.parse_args()
    if args.positions < 1 or args.realizations < 1:
        ap.error('positions and realizations must be positive')
    os.environ.setdefault('GAIAMOCK_DATA_DIR',str(ROOT.parent/'gaiamock-main'))
    model = DR4Retention(args.table)
    rng = np.random.default_rng(20261203)
    ra = rng.uniform(0,360,args.positions)
    dec = np.degrees(np.arcsin(rng.uniform(-1,1,args.positions)))
    scans = [get_gost_one_position(a,d,'dr4',binned=True) for a,d in zip(ra,dec)]
    observed = list(csv.DictReader(args.table.open()))
    rows = []
    unsupported = []
    for label in DENSITY_CLASSES[:-1]:
        for G in [9.55,11.55,15.55,17.55,19.55,20.05,20.55]:
            try:
                p = model.probability(G,label)
            except ValueError as exc:
                unsupported.append(dict(density_class=label,G=G,reason=str(exc)))
                continue
            samples = [retain_dr4_transits(scan,G,label,model,rng).metadata
                       for scan in scans for _ in range(args.realizations)]
            ng = np.array([s['n_predicted'] for s in samples])
            na = np.array([s['n_accepted'] for s in samples])
            vis = np.array([s['vis_accepted'] for s in samples])
            fraction = na/ng
            error = np.sqrt(np.sum(p*(1-p)/ng))/len(ng)
            z = (fraction.mean()-p)/error
            assert abs(z) < 5, (label,G,z)
            obs = next(r for r in observed if r['density_class']==label and abs(float(r['G_lo'])+.05-G)<1e-8)
            row = dict(density_class=label,G=G,p=p,mean_retained=float(fraction.mean()),retention_z=float(z),
                       simulated_n_gost_p50=float(np.median(ng)),simulated_n_accepted_p50=float(np.median(na)),
                       simulated_vis_accepted_p50=float(np.median(vis)),
                       simulated_frac_covered=float(np.mean((na>=13)&(vis>=12))),
                       simulated_frac_ge13_epochs=float(np.mean(na>=13)),simulated_frac_ge12_vis=float(np.mean(vis>=12)))
            for q,v in zip((16,50,84),np.percentile(fraction,[16,50,84])):
                row[f'simulated_ratio_p{q}'] = float(v)
            for key in ('n_sources','n_gost_p50','n_accepted_p50','vis_accepted_p50','frac_covered',
                        'frac_ge13_epochs','frac_ge12_vis','ratio_accepted_over_gost_p16','ratio_accepted_over_gost_p84'):
                row['observed_'+key] = float(obs[key])
            rows.append(row)
        print(label,'finished',flush=True)
    args.output.mkdir(parents=True,exist_ok=True)
    with (args.output/'comparison.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    (args.output/'provenance.json').write_text(json.dumps(dict(seed=20261203,positions=args.positions,
        realizations=args.realizations,ra_deg=ra.tolist(),dec_deg=dec.tolist(),
        table=str(model.path),table_sha256=model.sha256,data_directory=os.environ['GAIAMOCK_DATA_DIR'],
        min_sources=model.min_sources,model='dr4-independent-retention-v1',unsupported=unsupported,
        numpy=np.__version__,max_abs_retention_z=max(abs(r['retention_z']) for r in rows),
        caveat='Uniform sky, same schedules for each density class; not matched to observed source positions. Coverage differences are diagnostic, not acceptance criteria.'),indent=2)+'\n')
    fig,axes=plt.subplots(2,2,figsize=(11,8),constrained_layout=True)
    for label in ('3e3-1e4','>3e5'):
        rr=[r for r in rows if r['density_class']==label];g=[r['G'] for r in rr]
        for ax,sim,obs,title in [(axes[0,0],'mean_retained','p','Accepted / predicted mean'),
            (axes[0,1],'simulated_n_accepted_p50','observed_n_accepted_p50','Median accepted epochs'),
            (axes[1,0],'simulated_vis_accepted_p50','observed_vis_accepted_p50','Median visibility periods'),
            (axes[1,1],'simulated_frac_covered','observed_frac_covered','Coverage fraction')]:
            line,=ax.plot(g,[r[sim] for r in rr],'-o',label=label+' simulated')
            ax.plot(g,[r[obs] for r in rr],'--x',color=line.get_color(),label=label+' table')
            ax.set(xlabel='G',title=title);ax.grid(alpha=.2)
    axes[0,0].legend(fontsize=8)
    fig.suptitle('Independent transit retention: uniform sky (not matched to calibration sample)')
    fig.savefig(args.output/'comparison.pdf');plt.close(fig)
    print('max |retention z|:',max(abs(r['retention_z']) for r in rows))


if __name__ == '__main__':
    main()
