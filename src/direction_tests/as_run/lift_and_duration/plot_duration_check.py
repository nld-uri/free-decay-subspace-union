"""Visual check of doubled-duration runs: strobed x29 of the census reduced record (periods 1501-1900)
and of the doubled run (periods 4401-4800), for the given result indices.  Reads stored files only."""
import csv, pickle, sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
H = Path(__file__).resolve().parents[1]
PB = Path(__import__('os').environ['STUDY_WORKSPACE'])
rows = list(csv.DictReader(open(H/'spurious_records.csv')))
sel = [int(x) for x in sys.argv[1].split(',')]
fig, axs = plt.subplots(1, len(sel), figsize=(4*len(sel), 2.8), squeeze=False)
for ax, i in zip(axs.flat, sel):
    r = rows[i]; red = pickle.load(open(PB/r['file'], 'rb'))['record']
    o = pickle.load(open(H/'results/dur'/f'{i:03d}.pkl', 'rb'))['record']
    k = np.arange(401)
    ax.plot(k + 1500, red['strobe_x'], '.', ms=2, color='#D95319', label=f"census {red['type']} (1500-1900 T)")
    ax.plot(k + 4400, o['strobe_x'], '.', ms=2, color='#0072BD', label=f"doubled {o['type']} (4400-4800 T)")
    ax.set_title(f"#{i} {r['basis']} A={float(r['A']):.1f} {r['ic']}", fontsize=8); ax.tick_params(labelsize=7); ax.legend(fontsize=6)
fig.supxlabel('period'); fig.supylabel('x29 at phase zero'); fig.tight_layout(); fig.savefig(H/'check_duration.png', dpi=110)
