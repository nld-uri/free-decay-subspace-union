"""Look-check of the classifier: Poincare sections (strobe of spring-mass displacement and velocity, x_29 vs v_29) of reduced
records against the full model at the same amplitude, read from records_arrays_<unit>.npz and the stored FULL rest records.
Usage: python p_sweep/plot_sections.py out.pdf unit1:j1 unit2:j2 ..."""
import sys, pickle, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, csv
from pathlib import Path
HERE = Path(__file__).resolve().parent; REPO = HERE.parent
lab = {(r['unit'], int(r['j'])): r for r in csv.DictReader(open(HERE / 'per_record.csv'))}
items = [(a.split(':')[0], int(a.split(':')[1])) for a in sys.argv[2:]]
n = len(items); nc = 4; nr = int(np.ceil(n / nc))
fig, axs = plt.subplots(nr, nc, figsize=(3.2 * nc, 2.8 * nr), squeeze=False)
for ax, (u, j) in zip(axs.flat, items):
    F = pickle.load(open(REPO / 'data/study/results/census/FULL' / f'rest_{j:02d}.pkl', 'rb'))['record']
    ax.plot(F['strobe_x'], F['strobe_v'], '.', color='k', ms=2.5, label='full ' + F['type'])
    r = lab[(u, j)]; Rr = pickle.load(open(HERE / r['record_path'], 'rb'))['record']   # engine-lifted strobe of the spring mass
    x, v = Rr['strobe_x'], Rr['strobe_v']
    ax.plot(x, v, '.', color='#D95319', ms=2.5, label=f"{u} {r['red_type']}")
    ax.set_title(f"{u}, A = {float(r['A']):.0f}; LLE {r['lyap_values'][:28]}", fontsize=7); ax.legend(fontsize=6, loc='best'); ax.tick_params(labelsize=6)
for ax in list(axs.flat)[n:]: ax.axis('off')
fig.tight_layout(); fig.savefig(sys.argv[1]); print('saved', sys.argv[1])
