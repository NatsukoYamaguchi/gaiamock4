#!/usr/bin/env python3
"""Match calibration sources using their source-ID level-12 sky pixels, as in selfn_sector.py."""
import os
os.environ['MPLBACKEND']='Agg'
os.environ.setdefault('MPLCONFIGDIR','/tmp/gaiamock4-mpl')
from pathlib import Path
import sys,json,csv
import numpy as np
import healpy as hp
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from gaiamock import get_gost_one_position
from gaiamock.dr4_epochs import DR4Retention,retain_dr4_transits
BASE=ROOT.parent/'dr4_orbit_selection_function_20261202'
DATA=Path('/resnick/groups/elbadry_lab/dr4_epoch_astrometry/selection_function/per_sector')
OUT=ROOT/'validation_dr4/matched_epoch_results'
OUT.mkdir(exist_ok=True)
os.environ.setdefault('GAIAMOCK_DATA_DIR',str(ROOT.parent/'gaiamock-main'))
model=DR4Retention(BASE/'tables/acceptance_coverage_vs_G.csv')
old=list(csv.DictReader((ROOT/'validation_dr4/epoch_results/comparison.csv').open()))
keys=[(r['density_class'],float(r['G'])) for r in old]
labels=['<3e3','3e3-1e4','1e4-3e4','3e4-1e5','1e5-3e5','>3e5']
edges=np.array([0,3e3,1e4,3e4,1e5,3e5,np.inf])
rng=np.random.default_rng(20261204)
limit=2048
samples={k:None for k in keys}; counts={k:0 for k in keys}
sectors=list(csv.DictReader((BASE/'tables/sectors_used.csv').open()))
for s in sectors:
 with np.load(DATA/(s['sector']+'.npz')) as z:
  g=z['G']; density=z['density_deg2']; valid=z['in_gaia_source'] & np.isfinite(g)
  gb=np.floor(g*10+1e-6)/10
  for label,G in keys:
   di=labels.index(label)
   ix=np.flatnonzero(valid & (np.abs(gb-(G-.05))<1e-4) & (density>=edges[di]) & (density<edges[di+1]))
   counts[label,G]+=len(ix)
   if not len(ix): continue
   priority=rng.random(len(ix)); take=np.argsort(priority)[:limit]; ix=ix[take]
   d=np.rec.fromarrays([priority[take],z['source_id'][ix],z['n_gost'][ix],z['n_acc'][ix],z['vis'][ix]],names='priority,source_id,n_gost,n_acc,vis')
   prev=samples[label,G]
   if prev is not None: d=np.concatenate([prev,d])
   samples[label,G]=d[np.argsort(d['priority'])[:limit]]
 print('loaded',s['sector'],flush=True)
cache={}; rows=[]; saved=[]
for previous in old:
 label,G=previous['density_class'],float(previous['G']); d=samples[label,G]
 assert float(format(counts[label,G], '.5g'))==float(previous['observed_n_sources']),(label,G,counts[label,G],previous['observed_n_sources'])
 th,ph=hp.pix2ang(4096,d['source_id']>>35,nest=True)
 pix=hp.ang2pix(64,th,ph,nest=False)
 results=[]
 for i,pixel in enumerate(pix):
  if pixel not in cache: cache[pixel]=get_gost_one_position(np.degrees(ph[i]),90-np.degrees(th[i]),'dr4',binned=True)
  scan=cache[pixel]
  assert len(scan)==d['n_gost'][i],(int(d['source_id'][i]),len(scan),d['n_gost'][i])
  for _ in range(16): results.append(retain_dr4_transits(scan,G,label,model,rng).metadata)
  saved.append((label,G,int(d['source_id'][i]),float(np.degrees(ph[i])),float(90-np.degrees(th[i])),int(pixel),int(d['n_gost'][i]),int(d['n_acc'][i]),int(d['vis'][i])))
 ng=np.array([x['n_predicted'] for x in results]); na=np.array([x['n_accepted'] for x in results]); vis=np.array([x['vis_accepted'] for x in results]); f=na/ng
 row=dict(density_class=label,G=G,n_sample=len(d),n_population=counts[label,G],p=model.probability(G,label),mean_retained=f.mean(),simulated_n_gost_p50=np.median(ng),simulated_n_accepted_p50=np.median(na),simulated_vis_accepted_p50=np.median(vis),simulated_frac_covered=np.mean((na>=13)&(vis>=12)),sample_n_accepted_p50=np.median(d['n_acc']),sample_vis_accepted_p50=np.median(d['vis']),sample_frac_covered=np.mean((d['n_acc']>=13)&(d['vis']>=12)))
 row.update({k:float(v) for k,v in previous.items() if k.startswith('observed_')})
 rows.append(row); print(label,G,'coverage',row['simulated_frac_covered'],row['observed_frac_covered'],flush=True)
with (OUT/'comparison.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
with (OUT/'sample_sources.csv').open('w') as f:
 w=csv.writer(f);w.writerow(['density_class','G_bin_center','source_id','ra_pixel_deg','dec_pixel_deg','gost_pixel','n_gost','n_accepted','visibility_periods']);w.writerows(saved)
fig,axes=plt.subplots(2,2,figsize=(11,8),constrained_layout=True)
for label in ['3e3-1e4','>3e5']:
 rr=[r for r in rows if r['density_class']==label]; orig=[r for r in old if r['density_class']==label];g=[r['G'] for r in rr]
 for ax,sim,obs,title in [(axes[0,0],'mean_retained','p','Mean accepted / predicted'),(axes[0,1],'simulated_n_accepted_p50','observed_n_accepted_p50','Median accepted epochs'),(axes[1,0],'simulated_vis_accepted_p50','observed_vis_accepted_p50','Median visibility periods'),(axes[1,1],'simulated_frac_covered','observed_frac_covered','Coverage fraction')]:
  line,=ax.plot(g,[r[sim] for r in rr],'-o',label=label+' matched')
  ax.plot(g,[r[obs] for r in rr],'--x',color=line.get_color(),label=label+' table')
  ax.plot(g,[float(r[sim]) for r in orig],':',alpha=.5,color=line.get_color(),label=label+' uniform')
  ax.set(xlabel='G',title=title);ax.grid(alpha=.2)
axes[0,0].legend(fontsize=7)
fig.suptitle('Independent retention at calibration source positions');fig.savefig(OUT/'comparison.pdf');fig.savefig(OUT/'comparison.png',dpi=140)
(OUT/'provenance.json').write_text(json.dumps(dict(seed=20261204,max_sources_per_bin=limit,realizations=16,sectors=[s['sector'] for s in sectors],input_directory=str(DATA),table_sha256=model.sha256,position_method='Source-ID level-12 HEALPix centers, identical to calibration; every GOST count verified against source record.',sampling='Uniform random priority sample without replacement within each bin across all 49 sectors; population counts verified against table at its five-significant-digit precision.',caveat='Positions use calibration pixel centers, not subpixel catalog RA/Dec. Retention remains independent and constant within each bin.'),indent=2)+'\n')
