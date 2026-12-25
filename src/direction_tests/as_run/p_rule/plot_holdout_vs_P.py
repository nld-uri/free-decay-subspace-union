"""Track 6: spurious amplitudes vs P at 1.10 w7 (verdict + extension sizes) and at 1.85 w1 (track 5), per family and case,
with the rule-H prediction at 1.10 w7 (dotted) and the adequacy limit (1 amplitude). Reads ext_table.csv only.
Usage: python plot_holdout_vs_P.py <p_rule dir> <fig path>"""
import sys
from pathlib import Path
import pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
D = Path(sys.argv[1]); t = pd.read_csv(D / 'ext_table.csv', dtype=str)
fams = list(dict.fromkeys(t.family))
fig, axs = plt.subplots(2, len(fams), figsize=(2.0 * len(fams), 5.2), sharey=True)
for i, case in enumerate(('M1', 'M2')):
    for k, fam in enumerate(fams):
        ax = axs[i, k]; r = t[(t.case == case) & (t.family == fam)].iloc[0]
        P1 = list(map(int, r.sizes_110w7.split())); S1 = list(map(int, r.spurious_amplitudes_110w7.split()))
        P0 = list(map(int, r.sizes_185w1.split())); S0 = list(map(int, r.spurious_amplitudes_185w1.split()))
        ax.plot(P0, S0, 'o', color='0.6', ms=4, label='1.85 w1')
        ax.plot(P1, S1, 's', color='#D95319', ms=4, label='1.10 w7')
        if r.H_pred_110w7 not in ('not reached',):
            ax.axvline(float(r.H_pred_110w7), color='#7E2F8E', ls=':', lw=1.5)
        ax.axhline(1, color='k', lw=0.6, ls='-.'); ax.set_xlim(8, 37)
        ax.set_title(f'{case} {fam}', fontsize=9)
        if k == 0: ax.set_ylabel('spurious amplitudes')
        if i == 1: ax.set_xlabel('P')
axs[0, 0].legend(fontsize=7)
fig.tight_layout(); fig.savefig(sys.argv[2], dpi=110)
