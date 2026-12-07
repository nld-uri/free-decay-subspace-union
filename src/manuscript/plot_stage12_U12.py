"""Generate manuscript figures for Stage 1 (40-DOF chain mechanisms: BR12, noise cliff,
exact DOP853 stability agreement) and Stage 2 (2D Q1 FE square membrane M1 & M2).
Reads stored JSONs only; recomputes nothing. Uses archive plotprefs and paths.
"""
import json
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_HERE.parents[0]))
import paths as PT
import plotprefs as pp

OUT = PT.out('manuscript', 'figures')
ROOT = PT.out('manuscript')
S1 = PT.STAGE1
S2 = PT.STAGE2
MM = 1.0 / 25.4
REF = pp.MATLAB['gray']
AXIS = '#132433'
COLORS = [pp.MATLAB['blue'], pp.MATLAB['orange'], pp.MATLAB['darkred'], '#00897B']


def init_style():
    pp.apply_preferences(sizes=(9, 8, 7))
    plt.rcParams['text.latex.preamble'] = pp.PREAMBLE + '\n\\usepackage{bm}'


def make_stage1_fig():
    d1a = json.load(open(S1 / 'results_1a_br12.json'))
    d1b = json.load(open(S1 / 'results_1b_noise_blind.json'))
    d1c = json.load(open(S1 / 'results_1c_exact_continuation.json'))

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(130.8 * MM, 58.0 * MM))
    fig.subplots_adjust(left=0.095, right=0.985, top=0.79, bottom=0.23, wspace=0.40)

    arc_p = ROOT / 'arc_macros.json'
    if not arc_p.exists():
        arc_p = ROOT / 'code/arc_macros.json'
    am = json.load(open(arc_p)) if arc_p.exists() else {}
    nfp = float(am.get('ArcNfullP', 85))
    names = [r'\texttt{M9F3}', r'\texttt{U12a}', r'\texttt{BR12\_so}', r'\texttt{BR12\_fo}']
    tau_vals = [float(am.get('ArcTauShthree', 0.913)), float(am.get('ArcTauU', 0.812)),
                d1a['scores']['w_main']['BR12_so']['all']['tau'],
                d1a['scores']['w_main']['BR12_fo']['all']['tau']]
    spur_pct = [100.0 * float(am.get('ArcSpShthree', 5)) / nfp, 100.0 * float(am.get('ArcSpU', 9)) / nfp,
                100.0 * d1a['scores']['w_main']['BR12_so']['all']['spur'] / 85,
                100.0 * d1a['scores']['w_main']['BR12_fo']['all']['spur'] / 85]
    x = np.arange(len(names))
    w = 0.36
    ax1.bar(x - w / 2, tau_vals, width=w, color=COLORS[0], label=r'$\tau$')
    ax1.bar(x + w / 2, [s / 100.0 for s in spur_pct], width=w, color=COLORS[2], label=r'Spur.\ frac.')
    for xi, tv, sv in zip(x, tau_vals, spur_pct):
        ax1.text(xi - w / 2 - 0.09, tv + 0.025, f'{tv:.2f}', ha='center', va='bottom', fontsize=5.3, color=COLORS[0])
        ax1.text(xi + w / 2 + 0.14, sv / 100.0 + 0.025, f'{sv:.0f}\\%', ha='center', va='bottom', fontsize=5.3, color=COLORS[2])
    ax1.set_xticks(x)
    ax1.set_xticklabels(names, rotation=24, ha='right', fontsize=7.0)
    ax1.set_ylim(0.0, 1.14)
    ax1.set_ylabel(r'Score / rate')
    ax1.set_title(r'(a) Balanced real.', loc='left', pad=14, fontsize=8.0)
    ax1.legend(loc='lower left', bbox_to_anchor=(0.0, 1.005), ncol=2, frameon=False, fontsize=6.5, handlelength=1.0, columnspacing=0.6)
    ax1.grid(axis='y', linestyle=':', alpha=0.45, color=REF)

    conds = ['Clean', '140', '120', '100', '80', 'Low6', 'Imp21']
    keys = ['clean', 'snr_140', 'snr_120', 'snr_100', 'snr_80', 'blind_low6', 'blind_imp21']
    tau_n = [d1b['rest_census_scores'][k]['tau_rest'] for k in keys]
    thi_n = [d1b['rest_census_scores'][k]['tau_A50'] for k in keys]
    xb = np.arange(len(conds))
    ax2.plot(xb[:5], tau_n[:5], '-o', color=COLORS[0], lw=1.2, ms=3.8, label=r'$\tau_{\mathrm{rest}}$')
    ax2.plot(xb[:5], thi_n[:5], '--s', color=COLORS[1], lw=1.1, ms=3.5, label=r'$\tau_{A\ge 50}$')
    ax2.scatter(xb[5:], tau_n[5:], marker='D', s=20, color=COLORS[0], zorder=5)
    ax2.scatter(xb[5:], thi_n[5:], marker='D', s=20, facecolors='white', edgecolors=COLORS[1], linewidths=1.0, zorder=5)
    ax2.axvline(4.5, color=REF, ls=':', lw=0.8)
    ax2.set_xticks(xb)
    ax2.set_xticklabels(conds, rotation=28, ha='right', fontsize=6.5)
    ax2.set_ylim(-0.04, 1.06)
    ax2.set_xlabel(r'SNR (dB) / release', fontsize=7.5)
    ax2.set_title(r'(b) \texttt{U12a}: noise, release', loc='left', pad=14, fontsize=8.0)
    ax2.legend(loc='lower left', bbox_to_anchor=(0.0, 1.005), ncol=2, frameon=False, fontsize=6.5, handlelength=1.1, columnspacing=0.6)
    ax2.grid(axis='y', linestyle=':', alpha=0.45, color=REF)

    u_order = ['KRY12b', 'LP12', 'U12a', 'KRY12a', 'MDu84', 'POD12', 'CB12', 'MC12', 'MD12', 'MT12', 'MDu40', 'SOD12']
    agrees = [d1c['part_a']['units'][u]['grid19']['stab_agree'] for u in u_order]
    spurs = [d1c['part_a']['units'][u]['spur'] for u in u_order]
    col = [COLORS[0] if s <= 15 else COLORS[2] for s in spurs]
    ax3.scatter(spurs, agrees, c=col, s=22, zorder=4)
    lbl_map = {'KRY12b': ('M9F3', (-4, 5)), 'LP12': ('FP12', (5, 3)), 'U12a': ('U12a', (6, -4)),
               'POD12': ('POD', (-10, -10)), 'CB12': ('CB', (-14, 4)), 'MC12': ('M10S2', (-26, 4)),
               'SOD12': ('SOD', (-20, -6)), 'MT12': ('MT', (-15, 4))}
    for s_val, a_val, u in zip(spurs, agrees, u_order):
        if u in lbl_map:
            txt, off = lbl_map[u]
            ax3.annotate(txt, (s_val, a_val), xytext=off, textcoords='offset points', fontsize=5.8, color=AXIS)
    ax3.set_xlim(-4, 64)
    ax3.set_ylim(0.28, 1.07)
    ax3.set_xlabel(r'Spurious ap.\ ($/85$)', fontsize=7.5)
    ax3.set_ylabel(r'Stable-P1 agreement', fontsize=7.5)
    ax3.set_title(r'(c) Stable P1, $A\geq 50$', loc='left', pad=14, fontsize=8.0)
    ax3.grid(True, linestyle=':', alpha=0.45, color=REF)

    for ax in (ax1, ax2, ax3):
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.tick_params(direction='out', length=2.8, top=False, right=False)

    pp.latexify(fig)
    fig.savefig(OUT / 'arc_stage1_mechanisms.pdf', dpi=300)
    plt.close(fig)


def make_stage2_fig():
    d2 = json.load(open(S2 / 'results_stage2.json'))
    order = ['M10F2', 'M9F3', 'FP12', 'POD12', 'U12', 'BR12_fo', 'BR12_so', 'MD12', 'M10S2', 'CB12', 'MT12']
    labels = [r'\texttt{M10F2}', r'\texttt{M9F3}', r'\texttt{FP12}', r'\texttt{POD12}',
              r'\texttt{U12}', r'\texttt{BR12\_fo}', r'\texttt{BR12\_so}', r'\texttt{MD12}',
              r'\texttt{M10S2}', r'\texttt{CB12}', r'\texttt{MT12}']

    y = np.arange(len(order))[::-1]
    h = 0.34
    tau_m1 = [d2['scores']['M1']['units'][u]['tau'] for u in order]
    tau_m2 = [d2['scores']['M2']['units'][u]['tau'] for u in order]
    thi_m1 = [d2['scores']['M1']['units'][u]['tau_hi'] for u in order]
    thi_m2 = [d2['scores']['M2']['units'][u]['tau_hi'] for u in order]
    spur_m1 = [100.0 * d2['scores']['M1']['units'][u]['spur'] / d2['scores']['M1']['units'][u]['n_hp_hi'] for u in order]
    spur_m2 = [100.0 * d2['scores']['M2']['units'][u]['spur'] / d2['scores']['M2']['units'][u]['n_hp_hi'] for u in order]
    cnt_m1 = [d2['scores']['M1']['units'][u]['spur'] for u in order]
    cnt_m2 = [d2['scores']['M2']['units'][u]['spur'] for u in order]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(130.8 * MM, 84.0 * MM), sharey=True)
    fig.subplots_adjust(left=0.145, right=0.985, top=0.78, bottom=0.13, wspace=0.12)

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
    fig.savefig(OUT / 'arc_stage2_structure.pdf', dpi=300)
    plt.close(fig)


if __name__ == '__main__':
    init_style()
    make_stage1_fig()
    make_stage2_fig()
    print('Saved manuscript Stage 1 and Stage 2 PDF figures cleanly.')
