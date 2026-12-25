"""Visual checks (not paper figures): for lifted records, strobed x29 of the reduced census record,
of the lifted full-model run, and of the full-model census record of the same history; plus the
100-period shadowing distance of every lift.  Reads stored result files only."""
import csv, pickle, sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
H = Path(__file__).resolve().parents[1]
PB = Path(__import__('os').environ['STUDY_WORKSPACE'])
rows = list(csv.DictReader(open(H/'spurious_records.csv')))
FULLD = PB/'bundle_svd_check_2026-11-12/shadow_study/results/census/FULL'
sel = [int(x) for x in sys.argv[1].split(',')] if len(sys.argv) > 1 else None
L = sorted(int(p.stem) for p in (H/'results/lift').glob('*.pkl'))
if sel: L = [i for i in L if i in sel]
n = len(L); nc = 4; nr = int(np.ceil(n / nc))
fig, axs = plt.subplots(nr, nc, figsize=(4*nc, 2.6*nr), squeeze=False)
for ax, i in zip(axs.flat, L):
    r = rows[i]; o = pickle.load(open(H/'results/lift'/f'{i:03d}.pkl', 'rb')); rec = o['record']
    red = pickle.load(open(PB/r['file'], 'rb'))['record']
    fu = pickle.load(open(FULLD/f"{r['ic']}_{int(r['j']):02d}.pkl", 'rb'))['record']
    k = np.arange(401)
    ax.plot(k, red['strobe_x'], '.', ms=2, color='#D95319', label=f"reduced {r['red_type']}")
    if 'strobe_x' in rec: ax.plot(k, rec['strobe_x'], 'o', ms=3, mfc='none', color='#0072BD', label=f"lifted full {rec['type']}")
    ax.plot(k, fu['strobe_x'], '+', ms=4, color='k', label=f"full census {fu['type']}")
    ax.set_title(f"#{i} {r['basis']} A={float(r['A']):.1f} {r['ic']}", fontsize=8); ax.tick_params(labelsize=7)
    ax.legend(fontsize=6, loc='upper right')
for ax in axs.flat[n:]: ax.axis('off')
fig.supxlabel('strobe index (period)'); fig.supylabel('x29 at phase zero')
fig.tight_layout(); fig.savefig(H/'check_strobes.png', dpi=110)
Z = np.load(H/'shadowing.npz')
fig2, ax2 = plt.subplots(1, 2, figsize=(10, 3.5))
for d, f in zip(Z['dist'], Z['outfrac']):
    ax2[0].semilogy(np.arange(d.size), np.maximum(d, 1e-17), lw=0.6, color='#0072BD', alpha=1)
    ax2[1].plot(np.arange(f.size), f, lw=0.6, color='#0072BD')
ax2[0].set_xlabel('period after lift'); ax2[0].set_ylabel('||z_full - Q z_red|| / max||Q z_red||')
ax2[1].set_xlabel('period after lift'); ax2[1].set_ylabel('fraction of full state outside span(Q)')
fig2.tight_layout(); fig2.savefig(H/'check_shadowing.png', dpi=110)
