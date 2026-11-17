"""Figures of the force-direction argument, from stored records, bases and score files only (no integration).
Real LaTeX text, MATLAB ColorOrder with the color-vision substitutions; full model in black. No alpha on lines
(opaque pre-blended tints); alpha only on separate strobe markers and grid lines. Figure text is asserted
against the data in the cell that draws it."""
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1])); import paths as PT
import os, sys, json, pickle, glob
from pathlib import Path
os.environ.setdefault('MPLCONFIGDIR', os.path.join(__import__('tempfile').gettempdir(), 'union_u12_matplotlib'))
import numpy as np
import matplotlib
matplotlib.use('Agg')
matplotlib.rcParams['path.simplify'] = False   # the PDF backend simplifies at 72 dpi, which shows as polygons on smooth traces
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
sys.path.insert(0, str(Path(__file__).resolve().parent))
import plotprefs as pp

ROOT = PT.out('manuscript'); PT.out('manuscript', 'tables'); PT.out('manuscript', 'figures'); PB = PT.PB
BUN = PB / 'bundle_svd_check_2026-11-12'; X = PB / 'fix_exploration_2026-11-10'; ST = X / 'full_revised_study'
AP = PB / 'apriori_comparator_2026-11-16'; SODD = PB / 'sod_comparator_2026-11-15'
OUT = ROOT / 'figures'; OUT.mkdir(exist_ok=True)
pp.apply_preferences(sizes=(9, 8, 7))
plt.rcParams['text.latex.preamble'] = pp.PREAMBLE + r'\usepackage{bm}'
M = pp.MATLAB
C = {'U12a': M['blue'], 'MT12': M['orange'], 'MD12': M['darkgreen'], 'POD12': M['plum'], 'SOD12': M['darkred'],
     'M9F3': M['purple'], 'M10F2': M['cyan'], 'M10U2': M['yellow']}
assert not pp.cvd_check(list(C.values()) + ['#000000'])
MK = {'U12a': 'o', 'MT12': 's', 'MD12': '^', 'POD12': 'D', 'SOD12': 'v', 'M9F3': 'P', 'M10F2': 'X', 'M10U2': 'h', 'FP12': 'o', 'CB12': '^', 'M10S2': 'p'}
# FP12, CB12 and M10S2 reuse the colors of U12a, MD12 and M10F2 with open markers (no new hue, color-vision check unchanged)
OPEN = {'FP12': 'U12a', 'CB12': 'MD12', 'M10S2': 'M10F2'}
FILE = {'M9F3': 'KRY12b', 'M10F2': 'KRY12a', 'FP12': 'LP12', 'CB12': 'CB12', 'M10S2': 'MC12', 'M10U2': 'SHB12', 'U12a': 'U12a', 'MD12': 'MD12', 'POD12': 'POD12', 'SOD12': 'SOD12', 'MT12': 'MT12'}
proto = json.load(open(ST / 'protocol.json')); GRID = np.array(proto['grid'])
n, kg = 40, 0.0176; K = (2 + kg) * np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1)
g = np.zeros(n); g[28] = 1

def tint(c, f): return mcolors.to_hex(1 - (1 - np.array(mcolors.to_rgb(c))) * (1 - f))   # opaque blend toward white
def assert_inside(fig):
    """Every plotted data point of every panel lies inside the axes limits (no silently clipped marker)."""
    for ax in fig.axes:
        (x0, x1), (y0, y1) = sorted(ax.get_xlim()), sorted(ax.get_ylim())
        pts = [np.column_stack(l.get_data()).astype(float) for l in ax.get_lines() if l.get_transform() == ax.transData]
        pts += [np.asarray(c.get_offsets(), float) for c in ax.collections if c.get_offset_transform() == ax.transData and len(c.get_offsets())]
        for P in pts:
            P = P[np.all(np.isfinite(P), 1)]
            if len(P): assert P[:, 0].min() >= x0 and P[:, 0].max() <= x1 and P[:, 1].min() >= y0 and P[:, 1].max() <= y1, (ax.get_title(), ax.get_ylabel(), P[:, 0].min(), P[:, 0].max(), x0, x1, P[:, 1].min(), P[:, 1].max(), y0, y1)
def finish(fig, name):
    assert_inside(fig); pp.latexify(fig); fig.tight_layout(); fig.savefig(OUT / (name + '.pdf')); fig.savefig(OUT / (name + '.png'), dpi=200); plt.close(fig)
def recs(d): return [pickle.load(open(p, 'rb'))['record'] for p in sorted(glob.glob(str(d / '*.pkl')))]
def census_dir(u):
    if u in ('M9F3', 'M10F2', 'M10U2'): return AP / 'census' / FILE[u]
    if u == 'SOD12': return SODD / 'census' / 'SOD12'
    return BUN / 'census12' / u
FULL = recs(ST / 'results/census/FULL'); assert len(FULL) == 255

SH = BUN / 'shadow_study/results/continuation'; CPA = AP / 'shadow_apriori/results/continuation'
def branches(u):
    pth = SH / 'FULL' if u == 'FULL' else CPA / FILE[u] if u in ('M9F3', 'M10F2') else SH / u
    return pickle.load(open(pth / 'continuation.pkl', 'rb'))['branches']

DX = 1.03     # strobe points of the reduced model are drawn at A * DX and those of the full model at A / DX
YRES = 1e-3   # strobe samples of one record closer than this in x_29 are drawn as one marker (marker diameter is about 0.1)
def strobe_points(cen, dx, al):
    """Distinct strobe points of a census and the opacity that k coincident markers of opacity al would have had."""
    xs, ys, a = [], [], []
    for r in cen:
        st = np.asarray(r['strobe_x'])[-100:]
        q, inv, cnt = np.unique(np.round(st / YRES).astype(np.int64), return_inverse=True, return_counts=True)
        ys += [st[inv == i].mean() for i in range(len(q))]; xs += [r['A'] * dx] * len(q); a += list(1 - (1 - al) ** cnt)
    return np.array(xs), np.array(ys), np.array(a)

def census_panel(ax, u, title):
    """Vector only: every strobe point is a marker; the continued period-one traces run through them."""
    R = recs(census_dir(u)); assert len(R) == 255
    for cen, col, al, sz, dx in [(R, tint(C[u], .15), .6, 3.0, DX), (FULL, 'black', .85, 1.3, 1 / DX)]:
        x, y, a = strobe_points(cen, dx, al); a = np.round(a, 2)
        for av in np.unique(a):   # one stamped marker per opacity level keeps the PDF small
            ax.plot(x[a == av], y[a == av], ls='none', marker='o', ms=np.sqrt(sz), mfc=col, mec='none', alpha=float(av), zorder=2)
    for name, col, lw, z in [(u, tint(C[u], .15), .5, 3), ('FULL', 'black', .4, 4)]:   # opaque lines, no alpha
        for br in branches(name):
            st = np.asarray(br['stable'], bool)
            for sel, ls in [(st, '-'), (~st, (0, (2.2, 1.6)))]:
                ax.plot(br['A'], np.where(sel, br['amp'], np.nan), color=col, ls=ls, lw=lw, zorder=z)
    ax.axvline(50, color='0.6', lw=.5, ls=':')
    ax.set_xscale('log'); ax.set_xlim(.07, GRID[-1] * 1.25); ax.set_ylabel('$x_{29}$ (strobe)'); ax.grid(alpha=.15)
    ax.set_title(title, loc='left')

S = json.load(open(AP / 'apriori_scores.json'))
# ---------- A1. the failure: full model with MD12 over it ----------
fig, ax = plt.subplots(figsize=(5.15, 2.5))
census_panel(ax, 'MD12', f"MD12 (color) over the full model (black): {S['MD12']['all']['aper']} of {S['MD12']['all']['n_fullP_A50']} records spurious")
assert S['MD12']['all']['aper'] == 38 and S['MD12']['all']['n_fullP_A50'] == 85
ax.set_xlabel('Forcing amplitude $A$'); finish(fig, 'arc_failure')

# ---------- A2. the chain and the three shapes, with what the decay recovered ----------
L = np.load(BUN / 'ladder_bases.npz'); Qu = np.linalg.qr(L['U12a'])[0]
shapes = [(np.linalg.solve(K, g), r'$\bm K^{-1}\bm g$ (static deflection)'),
          (g, r'$\bm g=\bm e_{29}$ (spring mass alone)'),
          (K @ g, r'$\bm K\bm g$ (loads at masses 28--30)')]
INFO = json.load(open(AP / 'apriori_info.json'))['reference']['U12a']
fig, axs = plt.subplots(3, 1, figsize=(5.15, 4.2), sharex=True)
mass = np.arange(1, n + 1)
for ax, (v, lab), key in zip(axs, shapes, ('res_Kinv_g', 'res_g', 'res_Kg')):
    v = v / np.linalg.norm(v); pv = Qu @ (Qu.T @ v); r = np.linalg.norm(v - pv)
    assert abs(r - INFO[key]) < 1e-9
    ax.axhline(0, color='0.6', lw=.5)
    ax.vlines(mass, 0, v, color='black', lw=1.2); ax.plot(mass, v, 'o', color='black', ms=2.6, label='shape')
    ax.plot(mass, pv, '-', color=C['U12a'], lw=.9, label='projection on U12a')
    ax.plot(mass, pv, 'o', mfc='white', mec=C['U12a'], ms=3.2, mew=.8)
    rs = f"{r:.1e}".replace('e-0', r'\times10^{-') + '}' if r < 1e-3 else f"{r:.3f}"
    ax.set_title(lab + f", residual outside U12a ${rs}$", loc='left'); ax.axvline(29, color='0.7', lw=.5, ls=':')
    ax.set_ylabel('Unit-norm shape'); ax.grid(alpha=.15)
axs[0].legend(fontsize=6.5, frameon=False, loc='upper left'); axs[-1].set_xlabel('Mass number'); axs[-1].set_xlim(.5, 40.5)
finish(fig, 'arc_shapes')

# ---------- A3. Test 1: one, two, three shapes ----------
fig, axes = plt.subplots(3, 1, figsize=(5.15, 5.6), sharex=True, sharey=True)
for ax, u, lab in zip(axes, ('MD12', 'M10F2', 'M9F3'), (r'one shape: modes 1--11 and $\bm K^{-1}\bm g$', r'two shapes: modes 1--10, $\bm K^{-1}\bm g$, $\bm g$',
                                                       r'three shapes: modes 1--9, $\bm K^{-1}\bm g$, $\bm g$, $\bm K\bm g$')):
    a = S[FILE[u]]['all']; census_panel(ax, u, f"{u}, {lab}: {a['aper']} spurious")
axes[-1].set_xlabel('Forcing amplitude $A$'); finish(fig, 'arc_test1')
assert [S[FILE[u]]['all']['aper'] for u in ('MD12', 'M10F2', 'M9F3')] == [38, 9, 5]

# ---------- A4. leverage map ----------
LOC = json.load(open(AP / 'locate_nonlinearity.json'))
DR = np.load(PT.FREEDECAY / 'rin_S5.npz'); Xd = DR['disp']; win = np.array_split(np.arange(len(Xd)), 16)
fig, (ar, ax) = plt.subplots(2, 1, figsize=(5.15, 4.0), sharex=True, gridspec_kw={'height_ratios': [1, 1.25]})
for w, lab_, col in ((win[0], 'first window (largest amplitude)', 'black'), (win[-1], 'last window', '0.55')):
    rms = np.sqrt((Xd[w] ** 2).mean(0)); ar.plot(mass, rms / np.median(rms), '-o', ms=2.4, lw=.9, color=col, label=lab_)
r0 = np.sqrt((Xd[win[0]] ** 2).mean(0)); assert int(np.argmin(r0[1:-1])) + 1 == 28
ar.set_yscale('log'); ar.set_ylabel('rms / median rms'); ar.axvline(29, color='0.7', lw=.5, ls=':'); ar.grid(alpha=.15)
ar.legend(fontsize=6.5, frameon=False, loc='lower left'); ar.set_title('(a) Displacement of each mass in the free decay', loc='left')
ax.set_title('(b) Leverage of each mass', loc='left')
ax.axhline(12 / 40, color='0.6', lw=.6, ls='--'); ax.axvline(29, color='0.7', lw=.5, ls=':')
ax.plot(mass, LOC['MT12']['leverage'], '-', color=tint(C['MT12'], .55), lw=.8, label='MT12')
for u in ('POD12', 'SOD12', 'U12a'):
    lv = np.array(LOC[u]['leverage']); ax.plot(mass, lv, '-', marker=MK[u], ms=2.6, lw=.9 if u != 'U12a' else 1.3, color=C[u], label=u)
lu = np.array(LOC['U12a']['leverage']); assert int(np.argmax(lu)) == 28
ax.annotate('spring, mass 29', xy=(29, lu[28]), xytext=(31.5, .93), fontsize=7, arrowprops=dict(arrowstyle='-', color='0.4', lw=.5))
ax.set_xlabel('Mass number'); ax.set_ylabel(r'Leverage $\|\bm Q^{\mathsf{T}}\bm e_j\|_2^2$'); ax.set_xlim(.5, 40.5); ax.set_ylim(0, 1.05)
ax.grid(alpha=.15); ax.legend(fontsize=6.5, frameon=False, ncol=4, loc='upper left')
finish(fig, 'arc_leverage')

# ---------- A5. Test 2: union basis beside the three-shape basis ----------
fig, axes = plt.subplots(2, 1, figsize=(5.15, 3.9), sharex=True, sharey=True)
for ax, u, lab in zip(axes, ('U12a', 'M9F3'), ('U12a, one free decay, no knowledge of the spring', r'M9F3, modes 1--9, $\bm K^{-1}\bm g$, $\bm g$, $\bm K\bm g$')):
    a = S[FILE[u]]['all']; census_panel(ax, u, f"{lab}: $\\tau={a['tau']:.3f}$, {a['aper']} spurious")
axes[-1].set_xlabel('Forcing amplitude $A$'); finish(fig, 'arc_test2')

# ---------- A7. three forcing frequencies ----------
T = json.load(open(AP / 'apriori_transfer_scores.json'))
order = ['M9F3', 'M10F2', 'FP12', 'U12a', 'M10U2', 'MD12', 'M10S2', 'CB12', 'POD12', 'SOD12', 'MT12']
lab = [r'$2.05\,\omega_1$', r'$1.03\,\omega_3$', r'$1.03\,\omega_2$']
tau = {u: [S[FILE[u]]['all']['tau'], T['w3'][FILE[u]]['tau'], T['w2'][FILE[u]]['tau']] for u in order}
spf = {u: [S[FILE[u]]['all']['aper'] / S[FILE[u]]['all']['n_fullP_A50'], T['w3'][FILE[u]]['spur'] / T['w3'][FILE[u]]['n_hp'], T['w2'][FILE[u]]['spur'] / T['w2'][FILE[u]]['n_hp']] for u in order}
fig, axs = plt.subplots(1, 2, figsize=(5.15, 3.2))
x = np.arange(3)
for i, u in enumerate(order):
    dx = (i - (len(order) - 1) / 2) * 0.055; col = C[OPEN.get(u, u)]; kw = dict(mfc='white', mec=col, mew=1.0) if u in OPEN else dict(color=col)
    axs[0].plot(x + dx, tau[u], marker=MK[u], ls='none', ms=4, label=u, **kw)
    axs[1].plot(x + dx, spf[u], marker=MK[u], ls='none', ms=4, **kw)
for ax, yl in zip(axs, (r'Agreement $\tau$', 'Spurious aperiodic fraction')):
    ax.set_xticks(x); ax.set_xticklabels(lab); ax.set_ylabel(yl); ax.grid(alpha=.15); ax.set_xlim(-.5, 2.5)
axs[0].set_ylim(.45, 1.02); axs[1].set_ylim(-.03, .8)
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, fontsize=6.5, frameon=False, ncol=6, loc='lower center', handletextpad=.1, columnspacing=.9)
assert_inside(fig); pp.latexify(fig); fig.tight_layout(rect=(0, .13, 1, 1)); fig.savefig(OUT / 'arc_frequencies.pdf'); fig.savefig(OUT / 'arc_frequencies.png', dpi=200); plt.close(fig)
# ---------- A6. continued P1 traces: largest Floquet multiplier ----------
AE = json.load(open(AP / 'apriori_event_scores.json'))['units']; OE = json.load(open(BUN / 'events12_scores.json'))['units']
ev = {'MD12': OE['MD12']['refined_full'], 'U12a': OE['U12a']['refined_full'], 'M9F3': AE['KRY12b']['refined_full']}
fig, axes = plt.subplots(3, 1, figsize=(5.15, 5.4), sharex=True, sharey=True)
for ax, u in zip(axes, ('MD12', 'U12a', 'M9F3')):
    for name, col, lw in [('FULL', '0.55', .55), (u, C[u], .8)]:
        for k, br in enumerate(branches(name)):
            y = np.max(np.abs(br['mult']), axis=1) - 1
            ax.plot(br['A'], y, color=col, lw=lw, label=(u if name == u else 'full model') if k == 0 else None)
    ax.axhline(0, color='black', lw=.5); ax.set_xscale('log'); ax.set_yscale('symlog', linthresh=.02)
    ax.set_xlim(.07, GRID[-1] * 1.25); ax.set_ylabel(r'$\max_j|\mu_j|-1$'); ax.grid(alpha=.15)
    e = ev[u]; ax.set_title(f"{u}: {e['matched']} of {e['n_events_full']} full-model events matched, {e['unmatched']} unmatched", loc='left')
    ax.legend(fontsize=6.5, frameon=False, loc='upper left', ncol=2)
assert (ev['M9F3']['matched'], ev['M9F3']['unmatched'], ev['U12a']['matched'], ev['MD12']['matched']) == (90, 7, 78, 60)
axes[-1].set_xlabel('Forcing amplitude $A$'); finish(fig, 'arc_bifurcations')
print('arc figures written')
