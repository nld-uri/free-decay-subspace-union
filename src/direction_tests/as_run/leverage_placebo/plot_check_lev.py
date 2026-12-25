"""Track 7 visual check of the classifier output (diagnostic, not a paper figure), adapted from track 2's plot_check_gko.py:
for each named basis, strobe (Poincare) points of x_29 versus v_29 for up to four spurious aperiodic records (reduced aperiodic where
FULL is periodic, A >= 50), the rest-history records at the two full-model chaotic amplitudes (j = 41, A = 301.2; j = 44, A = 541.2),
and two matched P1 records, each overlaid on the FULL record of the same amplitude and history. Usage: python plot_check_lev.py BASIS [...]"""
import sys, pickle, csv, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from pathlib import Path
H = Path(__file__).resolve().parent; FULL = H.parent / 'engine_copy/full_revised_study/results/census/FULL'
rows = [r for p in sorted(H.glob('new_records*.csv')) for r in csv.DictReader(open(p))]
for b in sys.argv[1:]:
    rs = [r for r in rows if r['basis'] == b]
    sp = [r for r in rs if float(r['A']) >= 50 and r['full_type'].startswith('P') and r['full_type'][1:].isdigit() and r['rom_type'] in ('CH', 'QP', 'UND')]
    rc = [r for r in rs if r['ic'] == 'rest' and int(r['j']) in (41, 44)]
    ok = [r for r in rs if r['score'] == '1.0' and r['full_type'] == 'P1' and float(r['A']) >= 50]
    pick = sp[::max(1, len(sp) // 4)][:4] + rc + ok[:2]
    fig, axs = plt.subplots(2, 4, figsize=(14, 6.5)); axs = axs.ravel()
    for ax, r in zip(axs, pick):
        f = f"{r['ic']}_{int(r['j']):02d}.pkl"; R = pickle.load(open(H / 'census' / b / f, 'rb'))['record']; F = pickle.load(open(FULL / f, 'rb'))['record']
        ax.plot(F['strobe_x'], F['strobe_v'], 'o', ms=4, mfc='none', mec='k', label=f"FULL {F['type']}")
        ax.plot(R['strobe_x'], R['strobe_v'], '.', ms=2, color='C3', label=f"{b} {R['type']}")
        ax.set_title(f"j={r['j']} A={float(r['A']):.1f} {r['ic']} score={r['score']}", fontsize=8); ax.legend(fontsize=7); ax.tick_params(labelsize=7)
    for ax in axs[len(pick):]: ax.axis('off')
    fig.suptitle(f"{b}: strobe x29 vs v29; spurious records, full-model chaotic amplitudes (rest), matched P1", fontsize=9); fig.tight_layout()
    fig.savefig(H / f'check_strobe_{b}.png', dpi=110); plt.close(fig); print(b, len(sp), len(pick))
