"""Plot 3-panel NLD-style Stage 1 mechanism summary figure from saved JSONs."""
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

DATA = PT.STAGE1
OUT = PT.out('stage1_mechanisms')
MM = 1.0 / 25.4
COLORS = [pp.MATLAB['blue'], pp.MATLAB['orange'], pp.MATLAB['darkred'], '#00897B']
REF = pp.MATLAB['gray']
AXIS = '#132433'


def main() -> None:
    pp.apply_preferences(sizes=(8, 8, 7))
    plt.rcParams['text.latex.preamble'] = pp.PREAMBLE + '\n\\usepackage{bm}'
    r1a = json.load(open(DATA / 'results_1a_br12.json'))
    r1b = json.load(open(DATA / 'results_1b_noise_blind.json'))
    r1c = json.load(open(DATA / 'results_1c_exact_continuation.json'))

    fig, axes = plt.subplots(1, 3, figsize=(170.0 * MM, 56.0 * MM))
    fig.subplots_adjust(left=0.065, right=0.985, top=0.90, bottom=0.22, wspace=0.30)
    ax0, ax1, ax2 = axes

    # Panel (a): 1A BR12 comparators at w_main (tau vs spurious ap. / 85)
    order_a = ['KRY12b', 'LP12', 'U12a', 'BR12_so', 'MD12', 'BR12_fo', 'CB12', 'MC12']
    labels_a = ['M9F3', 'FP12', 'U12a', r'BR12$_{\mathrm{so}}$', 'MD12', r'BR12$_{\mathrm{fo}}$', 'CB12', 'M10S2']
    taus = [r1a['scores']['w_main'][u]['all']['tau'] for u in order_a]
    spurs = [r1a['scores']['w_main'][u]['all']['spur'] for u in order_a]
    x = np.arange(len(order_a))
    cols_bar = [COLORS[0] if u in ('KRY12b', 'LP12', 'U12a') else ('#67355C' if 'BR12' in u else COLORS[1]) for u in order_a]
    ax0.bar(x, taus, width=0.62, color=cols_bar, alpha=0.88, edgecolor=AXIS, linewidth=0.45, zorder=2)
    ax0.set_xticks(x)
    ax0.set_xticklabels(labels_a, rotation=32, ha='right')
    ax0.set_ylim(0, 1.15)
    ax0.set_ylabel(r'Agreement $\tau$ ($2.05\,\omega_1$)')
    for xi, ti, si in zip(x, taus, spurs):
        ax0.text(xi, ti + 0.025, f'{si}', ha='center', va='bottom', fontsize=6.2, color=AXIS)
    ax0.text(0.97, 0.96, r'Labels: spurious / 85', transform=ax0.transAxes, ha='right', va='top', fontsize=6.3, color=REF)
    ax0.text(0.02, 0.96, '(a)', transform=ax0.transAxes, ha='left', va='top', fontweight='bold')

    # Panel (b): 1B noise cliff + blind releases (rest census)
    snrs = ['clean', 'snr_140', 'snr_120', 'snr_100', 'snr_80']
    snr_lbls = [r'$\infty$', '140', '120', '100', '80']
    tau_b = [r1b['rest_census_scores'][k]['tau_rest'] for k in snrs]
    lev_b = [r1b['noise_geometry'][f"{k.split('_')[1]}dB"]['median_lev29'] if k != 'clean' else 0.994 for k in snrs]
    xb = np.arange(len(snrs))
    ax1.plot(xb, tau_b, marker='o', ms=4.2, color=COLORS[0], lw=1.2, label=r'Rest $\tau$')
    ax1.plot(xb, lev_b, marker='s', ms=3.8, color=COLORS[3], lw=1.0, ls='--', label=r'Mass-29 lev.')
    bl_tags = ['blind_low6', 'blind_imp21']
    bl_lbls = ['Blind\n1--6', 'Imp.\n21']
    x_bl = np.array([4.85, 5.65])
    tau_bl = [r1b['rest_census_scores'][k]['tau_rest'] for k in bl_tags]
    lev_bl = [r1b['blind_geometry'][k]['lev29'] for k in bl_tags]
    ax1.scatter(x_bl, tau_bl, color=COLORS[0], marker='o', s=22, edgecolors=AXIS, linewidths=0.4, zorder=4)
    ax1.scatter(x_bl, lev_bl, color=COLORS[3], marker='s', s=18, edgecolors=AXIS, linewidths=0.4, zorder=4)
    ax1.axvline(4.42, color=REF, ls=':', lw=0.7)
    ax1.set_xticks(list(xb) + list(x_bl))
    ax1.set_xticklabels(snr_lbls + bl_lbls)
    ax1.set_ylim(-0.04, 1.08)
    ax1.set_xlabel(r'Noise SNR (dB) $|$ Blind release')
    ax1.set_ylabel(r'Rest $\tau$ / leverage')
    ax1.legend(loc='lower left', handletextpad=0.3, borderaxespad=0.25)
    ax1.text(0.02, 0.96, '(b)', transform=ax1.transAxes, ha='left', va='top', fontweight='bold')

    # Panel (c): 1C Part A exact |mu|=1 continuation agreement vs spurious count at w_main
    pa = r1c['part_a']['units']
    units_c = [u for u in pa if u != 'FULL' and pa[u]['spur'] is not None]
    ag = np.array([pa[u]['grid19']['stab_agree'] for u in units_c])
    sp = np.array([pa[u]['spur'] for u in units_c])
    low_m = sp <= 13
    ax2.scatter(ag[low_m], sp[low_m], color=COLORS[0], marker='o', s=24, edgecolors=AXIS, lw=0.45, label=r'Low spur.\ ($\le 13$)', zorder=3)
    ax2.scatter(ag[~low_m], sp[~low_m], color=COLORS[1], marker='s', s=22, edgecolors=AXIS, lw=0.45, label=r'High spur.\ ($\ge 23$)', zorder=3)
    ax2.axvline(0.816, color=REF, ls='--', lw=0.8, zorder=1)
    ann_pts = {'KRY12b': ('M9F3', (-25, -2)), 'U12a': ('U12a', (-25, 2)), 'MDu84': ('MDu84', (-16, 6)),
               'POD12': ('POD12', (5, -8)), 'MD12': ('MD12', (5, -2)), 'MC12': ('M10S2', (5, -2))}
    for u, (lbl, off) in ann_pts.items():
        ax2.annotate(lbl, (pa[u]['grid19']['stab_agree'], pa[u]['spur']), xytext=off, textcoords='offset points', fontsize=6.2, color=AXIS)
    ax2.set_xlim(0.32, 1.05)
    ax2.set_ylim(-3, 62)
    ax2.set_xlabel(r'Exact $|\mu|\le 1$ P1 agree ($2.05\,\omega_1$)')
    ax2.set_ylabel(r'Spurious aperiodic / 85')
    ax2.legend(loc='lower left', handletextpad=0.25, borderaxespad=0.25)
    ax2.text(0.02, 0.96, '(c)', transform=ax2.transAxes, ha='left', va='top', fontweight='bold')

    for ax in axes:
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

    pp.latexify(fig)
    fig.savefig(OUT / 'fig_stage1_mechanisms.pdf')
    fig.savefig(OUT / 'fig_stage1_mechanisms.png', dpi=300)
    print('Saved fig_stage1_mechanisms.pdf/.png')


if __name__ == '__main__':
    main()


if __name__ == "__main__":
    main()
