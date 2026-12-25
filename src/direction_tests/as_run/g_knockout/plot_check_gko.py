"""Visual check of the classifier output (diagnostic, not a paper figure): for each named basis, strobe (Poincare) points of
x_29 versus v_29 for up to six spurious aperiodic records (ROM aperiodic where FULL is periodic, A >= 50) and two LOW-risk
matched P1 records, overlaid on the FULL record of the same amplitude and history. Usage: python plot_check_gko.py BASIS [BASIS ...]"""
import sys, pickle, csv, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from pathlib import Path
H = Path(__file__).resolve().parent; FULL = H.parent / 'engine_copy/full_revised_study/results/census/FULL'
rows = [r for p in sorted(H.glob('new_records*.csv')) for r in csv.DictReader(open(p))]
for b in sys.argv[1:]:
    rs = [r for r in rows if r['basis'] == b]
    sp = [r for r in rs if float(r['A']) >= 50 and r['full_type'].startswith('P') and r['full_type'][1:].isdigit() and r['rom_type'] in ('CH', 'QP', 'UND')]
    ok = [r for r in rs if r['score'] == '1.0' and r['full_type'] == 'P1' and float(r['A']) >= 50]
    pick = sp[::max(1, len(sp) // 6)][:6] + ok[:2]
    if not pick: continue
    fig, axs = plt.subplots(2, 4, figsize=(14, 6.5)); axs = axs.ravel()
    for ax, r in zip(axs, pick):
        f = f"{r['ic']}_{int(r['j']):02d}.pkl"; R = pickle.load(open(H / 'census' / b / f, 'rb'))['record']; F = pickle.load(open(FULL / f, 'rb'))['record']
        ax.plot(F['strobe_x'], F['strobe_v'], 'o', ms=6, mfc='none', mec='k', label=f"FULL {F['type']}")
        ax.plot(R['strobe_x'], R['strobe_v'], '.', ms=2, color='C3', label=f"{b} {R['type']}")
        ax.set_title(f"A={float(r['A']):.1f} {r['ic']} score={r['score']}", fontsize=8); ax.legend(fontsize=7); ax.tick_params(labelsize=7)
    for ax in axs[len(pick):]: ax.axis('off')
    fig.suptitle(f"{b}: strobe x29 vs v29, spurious records (first panels) and matched P1 (last)", fontsize=9); fig.tight_layout()
    fig.savefig(H / f'check_strobe_{b}.png', dpi=110); plt.close(fig); print(b, len(sp), len(pick))
