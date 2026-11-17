"""Phase portraits (orbits re-integrated from the stored end states with the study engine, 2048 samples per period) and stroboscopic sections at three large amplitudes (full model, U12a, MD12),
from the stored rest-history census records; the strobe points are the stored ones, and only the plotted orbit lines are re-integrated from the stored end states. Column choice: two amplitudes where
the full model is periodic and the two reduced models disagree, and one where U12a fails."""
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1])); import paths as PT
import os, sys, json, pickle
from pathlib import Path
os.environ.setdefault('MPLCONFIGDIR', os.path.join(__import__('tempfile').gettempdir(), 'union_u12_matplotlib'))
import numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parent)); import plotprefs as pp
ROOT = PT.out('manuscript'); PT.out('manuscript', 'tables'); PT.out('manuscript', 'figures'); SH = PT.PB / 'bundle_svd_check_2026-11-12' / 'shadow_study'
OUT = PT.out('manuscript', 'figures'); pp.apply_preferences(sizes=(9, 8, 7))
matplotlib.rcParams['path.simplify'] = False  # the PDF backend simplifies at 72 dpi, which turns the orbits into visible polygons
G = json.load(open(SH / 'protocol.json'))['grid']
COLS = [43, 46, 44]; ROWS = [('FULL', 'Full model', 'k'), ('U12a', 'Union basis U12a', pp.MATLAB['blue']), ('MD12', 'Modal derivatives MD12', pp.MATLAB['darkgreen'])]
sys.path.insert(0, str(PT.ENGINE_CODE)); import engine as E
_sys = {}
def opaque(col, tint):
    """The color that `col` at opacity `tint` gives on white, as an opaque color."""
    c = np.array(matplotlib.colors.to_rgb(col)); return tuple(tint * c + (1 - tint))
def orbit(u, R, j, nper):
    if u not in _sys: _sys[u] = E.model(u)
    sysm, Q = _sys[u]; T = 2 * np.pi / E.OM; t = np.linspace(0, nper * T, 2048 * nper + 1)
    z0 = np.asarray(R['z_end_red'] if u != 'FULL' else R['z_end'], float)
    Y, info = E.gc.integrate(sysm, z0, 0.0, t, G[j], E.OM, rtol=1e-10, atol=1e-12); assert info['status'] == 0
    Y = np.asarray(Y); n = sysm.n; return Y[:, :n] @ Q[28, :], Y[:, n:] @ Q[28, :]
def rec(u, j, ic='rest'): return pickle.load(open(SH / 'results/census' / u / f'{ic}_{j:02d}.pkl', 'rb'))['record']
types = {}; ext = {0: [], 1: [], 2: []}
fig, axs = plt.subplots(3, 3, figsize=(5.15, 5.0), sharex='col', sharey='col')
for c, j in enumerate(COLS):
    F = rec('FULL', j); Fs = np.asarray(F['strobe_states'], float)
    for r, (u, lab, col) in enumerate(ROWS):
        ax = axs[r, c]; R = rec(u, j); per = int(R['type'][1:]) if R['type'].startswith('P') else 12; ox, ov = orbit(u, R, j, per); S = np.asarray(R['strobe_states'], float)
        types[(u, j)] = R['type']
        if u != 'FULL':
            # full-model section in black, as in the first row, under the reduced model's points; a periodic reduced response is drawn smaller so a coincident full-model point shows around it
            ax.plot(Fs[:, 28], Fs[:, 68], '.', ms=5 if F['type'].startswith('P') else 1.4, color='k', zorder=2.5)
        tint = (.45 if (j == 44 and u == 'U12a') else .65) if u != 'FULL' else .5  # one style for every orbit; lighter in the P3 panel so its strobe points stand out
        ax.plot(ox, ov, '-', lw=.4, color=opaque(col, tint), zorder=2)  # opaque tint, no transparency: PDF viewers disagree on how a self-crossing transparent line is composited
        ax.plot(S[:, 28], S[:, 68], '.', ms=1.6 if R['type'] in ('CH', 'QP', 'UND') else (3.5 if (u != 'FULL' and F['type'].startswith('P')) else 5), color=col, zorder=3)
        ext[c] += [ox.min(), ox.max(), S[:, 28].min(), S[:, 28].max(), Fs[:, 28].min(), Fs[:, 28].max()]
        ax.text(1.0, 1.02, R['type'].replace('CH', 'chaotic'), transform=ax.transAxes, ha='right', va='bottom', fontsize=7)  # outside the axes: a label box would hide orbit lines
        if r == 0: ax.set_title(f'$A={G[j]:.0f}$', fontsize=8, pad=11)  # above the type label
        if c == 0: ax.set_ylabel(lab + '\n' + r'$\dot x_{29}$', fontsize=7)
        if r == 2: ax.set_xlabel(r'$x_{29}$')
for c in ext:  # pad every column so no strobe marker touches an axis
    lo, hi = min(ext[c]), max(ext[c]); pad = .08 * (hi - lo); axs[0, c].set_xlim(lo - pad, hi + pad)
for ax, l in zip(axs.flat, 'abcdefghi'): ax.text(-.02, 1.02, f'({l})', transform=ax.transAxes, ha='right', va='bottom', fontsize=7)
pp.latexify(fig); fig.tight_layout(); fig.savefig(OUT / 'portraits.pdf'); fig.savefig(OUT / 'portraits.png', dpi=200)
json.dump({f'{u}_j{j}': t for (u, j), t in types.items()}, open(OUT / 'portraits_types.json', 'w'), indent=1)
print(types)
