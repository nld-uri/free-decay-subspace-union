"""Track 5 figures, read only from stored CSVs (unit_summary.csv, family_ranges.csv, sweep_table.csv).
Run in a kernel where the latex-matlab-plot-style helpers (apply_preferences, latexify, MATLAB) are loaded.
Writes fig_track5_rotation.(pdf|png) and fig_track5_sweep.(pdf|png)."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

OUT = Path('membrane_rotation')
apply_preferences(sizes=(10, 9, 8))  # noqa: F821
U = pd.read_csv(OUT / 'unit_summary.csv')
F = pd.read_csv(OUT / 'family_ranges.csv')
T = pd.read_csv(OUT / 'sweep_table.csv')
C = MATLAB  # noqa: F821

# ---- Figure A: rotation ranges at A >= 100 ----
inv = [('M11F2', r'M11F2 ($P=13$)'), ('M9F2', r'M9F2 ($P=11$)'), ('stored:M9F3', 'M9F3'), ('stored:FP12', 'FP12'),
       ('stored:BR12_so', 'BR12_so'), ('stored:BR12_fo', 'BR12_fo'), ('stored:MD12', 'MD12'), ('stored:CB12', 'CB12'),
       ('M11S2', r'M11S2 ($P=13$)'), ('M9S2', r'M9S2 ($P=11$)'), ('MT13', r'MT13 ($P=13$)'), ('MT11', r'MT11 ($P=11$)')]
dep = [('M10F2', 'M10F2'), ('M10S2', 'M10S2'), ('MT12', 'MT12'), ('U12', 'U12'), ('POD12', 'POD12')]
fig, axs = plt.subplots(1, 2, figsize=(7.0, 4.2), sharey=True)
labels = [l for _, l in dep] + [l for _, l in inv]
y = np.arange(len(labels))[::-1]
for ax, case in zip(axs, ('M1', 'M2')):
    Uc = U[U.case == case].set_index('unit'); Fc = F[F.case == case].set_index('family')
    nhp = int(Uc.loc['stored:M9F3', 'n_hp_amps'])
    for k, (fam, _) in enumerate(dep):
        lo, hi = Fc.loc[fam, 'spur_amps_min'], Fc.loc[fam, 'spur_amps_max']
        ax.plot([lo, hi], [y[k], y[k]], '-', color=C['blue'], lw=3, solid_capstyle='butt')
        ax.plot([lo, hi], [y[k], y[k]], '|', color=C['blue'], ms=9)
        nat = Uc.loc[f'stored:{fam}', 'spur_amps']
        ax.plot(nat, y[k], 'o', mfc='white', mec='black', ms=5, zorder=3)
    for k, (u, _) in enumerate(inv):
        ax.plot(Uc.loc[u, 'spur_amps'], y[len(dep) + k], 's', color=C['orange'], ms=5)
    ax.axhline(y[len(dep) - 1] - 0.5, color='#BFBFBF', lw=0.6)
    ax.set_xlim(-0.5, nhp + 0.5)
    ax.set_xlabel(f'spurious amplitudes (of {nhp} scorable, $A\\geq100$)')
    ax.set_title(f'Case {case}')
    ax.grid(axis='x', color='#E6E6E6', lw=0.5)
axs[0].set_yticks(y); axs[0].set_yticklabels(labels)
axs[1].plot([], [], '-', color=C['blue'], lw=3, label='range over member rotations ($P=12$)')
axs[1].plot([], [], 'o', mfc='white', mec='black', ms=5, label='stage-2 stored (native member)')
axs[1].plot([], [], 's', color=C['orange'], ms=5, label='rotation-invariant basis')
fig.legend(*axs[1].get_legend_handles_labels(), loc='lower center', ncol=3, fontsize=7, frameon=False)
latexify(fig)  # noqa: F821
fig.tight_layout(rect=(0, 0.06, 1, 1))
fig.savefig(OUT / 'fig_track5_rotation.pdf'); fig.savefig(OUT / 'fig_track5_rotation.png', dpi=200)

# ---- Figure B: P sweep heat tables ----
FAMS = ['MT', 'MF3', 'MF2', 'MS2', 'MD', 'FP', 'CB', 'BRso', 'BRfo', 'U', 'POD']
FLAB = ['MT', 'MF3 (M9F3)', 'MF2 (M10F2)', 'MS2 (M10S2)', 'MD', 'FP', 'CB', 'BR_so', 'BR_fo', 'U', 'POD']
PS = [10, 11, 12, 13, 14, 15, 16]
fig, axs = plt.subplots(1, 2, figsize=(7.0, 3.9), sharey=True)
vmax = T.spur_amps.max()
for ax, case in zip(axs, ('M1', 'M2')):
    S = T[T.case == case].pivot(index='family', columns='P', values='spur_amps').reindex(index=FAMS, columns=PS)
    cut = T[T.case == case].pivot(index='family', columns='P', values='cuts_cluster').reindex(index=FAMS, columns=PS)
    im = ax.imshow(S.values, cmap='viridis_r', vmin=0, vmax=vmax, aspect='auto')
    for i in range(len(FAMS)):
        for j in range(len(PS)):
            v = S.values[i, j]
            txt = f'{int(v)}' + ('*' if bool(cut.values[i, j]) else '')
            ax.text(j, i, txt, ha='center', va='center', fontsize=7, color='white' if v > 0.55 * vmax else 'black')
    ax.set_xticks(range(len(PS))); ax.set_xticklabels([str(p) for p in PS]); ax.set_xlabel('basis size $P$')
    ax.set_title(f'Case {case}')
axs[0].set_yticks(range(len(FAMS))); axs[0].set_yticklabels(FLAB)
cb = fig.colorbar(im, ax=axs, shrink=0.8, pad=0.02); cb.set_label('spurious amplitudes ($A\\geq100$); *: cuts a pair or member-dependent')
latexify(fig)  # noqa: F821
fig.savefig(OUT / 'fig_track5_sweep.pdf', bbox_inches='tight'); fig.savefig(OUT / 'fig_track5_sweep.png', dpi=200, bbox_inches='tight')
