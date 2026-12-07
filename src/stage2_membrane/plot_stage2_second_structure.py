"""Plot Stage 2 (Branch B) 2D Q1 FE Square Membrane (N=36, M != I) results
for Case M1 (Rayleigh damping) and Case M2 (localized non-proportional dashpot).
Reads stored results_stage2.json only; recomputes nothing.
"""
import json
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

_SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_SRC))
sys.path.insert(0, str(_SRC / 'manuscript'))
import paths as PT
import plotprefs as pp

DATA = PT.STAGE2
OUT = PT.out('stage2_membrane')
MM = 1.0 / 25.4
REF = pp.MATLAB['gray']
AXIS = '#132433'
COLORS = [pp.MATLAB['blue'], pp.MATLAB['orange'], pp.MATLAB['darkred'], '#00897B']


def main():
    d = json.load(open(DATA / 'results_stage2.json'))
    pp.apply_preferences(sizes=(9, 8, 7))
    plt.rcParams['text.latex.preamble'] = pp.PREAMBLE + '\n\\usepackage{bm}'
    order = ['M10F2', 'M9F3', 'FP12', 'POD12', 'U12', 'BR12_fo', 'BR12_so', 'MD12', 'M10S2', 'CB12', 'MT12']
    labels = [r'\texttt{M10F2}', r'\texttt{M9F3}', r'\texttt{FP12}', r'\texttt{POD12}',
              r'\texttt{U12}', r'\texttt{BR12\_fo}', r'\texttt{BR12\_so}', r'\texttt{MD12}',
              r'\texttt{M10S2}', r'\texttt{CB12}', r'\texttt{MT12}']

    y = np.arange(len(order))[::-1]
    h = 0.34

    tau_m1 = [d['scores']['M1']['units'][u]['tau'] for u in order]
    tau_m2 = [d['scores']['M2']['units'][u]['tau'] for u in order]
    thi_m1 = [d['scores']['M1']['units'][u]['tau_hi'] for u in order]
    thi_m2 = [d['scores']['M2']['units'][u]['tau_hi'] for u in order]
    spur_m1 = [100.0 * d['scores']['M1']['units'][u]['spur'] / d['scores']['M1']['units'][u]['n_hp_hi'] for u in order]
    spur_m2 = [100.0 * d['scores']['M2']['units'][u]['spur'] / d['scores']['M2']['units'][u]['n_hp_hi'] for u in order]
    cnt_m1 = [d['scores']['M1']['units'][u]['spur'] for u in order]
    cnt_m2 = [d['scores']['M2']['units'][u]['spur'] for u in order]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(130.8 * MM, 84.0 * MM), sharey=True)
    fig.subplots_adjust(left=0.145, right=0.985, top=0.78, bottom=0.13, wspace=0.12)

    # Panel (a): Total census score tau (bars) and strong-forcing tau_hi (open markers)
    ax1.barh(y + h / 2, tau_m1, height=h, color=COLORS[0], alpha=0.88, label=r'M1 ($\tau$)')
    ax1.barh(y - h / 2, tau_m2, height=h, color=COLORS[1], alpha=0.88, label=r'M2 ($\tau$)')
    ax1.scatter(thi_m1, y + h / 2, s=16, facecolors='white', edgecolors=AXIS, linewidths=0.8, zorder=4, label=r'$\tau_{\mathrm{hi}}$')
    ax1.scatter(thi_m2, y - h / 2, s=16, facecolors='white', edgecolors=AXIS, linewidths=0.8, zorder=4)
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels)
    ax1.set_xlim(0.0, 1.08)
    ax1.set_xlabel(r'Census fidelity ($\tau$, $\tau_{\mathrm{hi}}$)')
    ax1.set_title(r'(a) Membrane ($N=36$, $\bm{M}\neq\bm{I}$)', loc='left', pad=18)
    ax1.grid(axis='x', linestyle=':', alpha=0.45, color=REF)
    ax1.legend(loc='lower left', bbox_to_anchor=(0.0, 1.005), ncol=3, frameon=False,
               handlelength=1.1, columnspacing=0.65, handletextpad=0.35, fontsize=7.5)

    # Panel (b): Spurious high-amplitude aperiodic rate (%)
    ax2.barh(y + h / 2, spur_m1, height=h, color=COLORS[2], alpha=0.88, label=r'M1 ($n/39$)')
    ax2.barh(y - h / 2, spur_m2, height=h, color=COLORS[3], alpha=0.88, label=r'M2 ($n/45$)')
    for yi, p1, p2, c1, c2 in zip(y, spur_m1, spur_m2, cnt_m1, cnt_m2):
        ax2.text(p1 + 1.0, yi + h / 2, f'{c1}', va='center', ha='left', fontsize=6.5, color=COLORS[2])
        ax2.text(p2 + 1.0, yi - h / 2, f'{c2}', va='center', ha='left', fontsize=6.5, color=COLORS[3])
    ax2.set_xlim(0.0, 66.0)
    ax2.set_xlabel(r'Spurious high-amp.\ rate (\%)')
    ax2.set_title(r'(b) Spurious rate ($A \ge 100$)', loc='left', pad=18)
    ax2.grid(axis='x', linestyle=':', alpha=0.45, color=REF)
    ax2.legend(loc='lower left', bbox_to_anchor=(0.0, 1.005), ncol=2, frameon=False,
               handlelength=1.1, columnspacing=0.8, handletextpad=0.35, fontsize=7.5)

    for ax in (ax1, ax2):
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.tick_params(direction='out', length=3, top=False, right=False)

    pp.latexify(fig)
    pdf_path = OUT / 'fig_stage2_second_structure.pdf'
    png_path = OUT / 'fig_stage2_second_structure.png'
    fig.savefig(pdf_path, dpi=300)
    fig.savefig(png_path, dpi=200)
    plt.close(fig)
    print(f'Saved {pdf_path} and {png_path}')


if __name__ == '__main__':
    main()
