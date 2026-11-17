"""Figures for the P = 12 manuscript, from stored records and bases only (no integration).
Real LaTeX text, MATLAB ColorOrder with the color-vision substitutions; full model in black/gray."""
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1])); import paths as PT
import os, sys, json, pickle, glob
from pathlib import Path
os.environ.setdefault('MPLCONFIGDIR', os.path.join(__import__('tempfile').gettempdir(), 'union_u12_matplotlib'))
import numpy as np, scipy.linalg as sl
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch
sys.path.insert(0, str(Path(__file__).resolve().parent))
import plotprefs as pp

ROOT = PT.out('manuscript'); PT.out('manuscript', 'tables'); PT.out('manuscript', 'figures'); PB = PT.PB
BUN = PB / 'bundle_svd_check_2026-11-12'; X = PB / 'fix_exploration_2026-11-10'; ST = X / 'full_revised_study'
OUT = ROOT / 'figures'; OUT.mkdir(exist_ok=True)
pp.apply_preferences(sizes=(9, 8, 7))  # figures drawn at the 372 pt (5.15 in) text width, included unscaled
C = {'U': pp.MATLAB['blue'], 'MT': pp.MATLAB['orange'], 'MD': pp.MATLAB['darkgreen'], 'POD': pp.MATLAB['plum'], 'SOD': pp.MATLAB['darkred']}
assert not pp.cvd_check(list(C.values()))
UNITS = {'U': 'U12a', 'MT': 'MT12', 'MD': 'MD12', 'POD': 'POD12', 'SOD': 'SOD12'}
MK = {'U': 'o', 'MT': 's', 'MD': '^', 'POD': 'D', 'SOD': 'v'}
SODD = PB / 'sod_comparator_2026-11-15'   # SOD12 census records, continuation and scores (read only)
NU = json.load(open(SODD / 'new_unit_scores.json'))
def census_dir(u): return SODD / 'census' / u if u == 'SOD12' else BUN / 'census12' / u
proto = json.load(open(ST / 'protocol.json')); GRID = np.array(proto['grid'])

def assert_inside(fig):
    """Every plotted data point of every panel lies inside the axes limits (no silently clipped marker)."""
    for ax in fig.axes:
        (x0, x1), (y0, y1) = sorted(ax.get_xlim()), sorted(ax.get_ylim())
        pts = [np.column_stack(l.get_data()).astype(float) for l in ax.get_lines() if l.get_transform() == ax.transData]
        pts += [np.asarray(c.get_offsets(), float) for c in ax.collections if c.get_offset_transform() == ax.transData and len(c.get_offsets())]
        for P in pts:
            P = P[np.all(np.isfinite(P), 1)]
            if len(P): assert P[:, 0].min() >= x0 and P[:, 0].max() <= x1 and P[:, 1].min() >= y0 and P[:, 1].max() <= y1, (ax.get_title(), ax.get_ylabel(), P[:, 0].min(), P[:, 0].max(), x0, x1, P[:, 1].min(), P[:, 1].max(), y0, y1)
def finish(fig, name, tight=True):
    assert_inside(fig)
    pp.latexify(fig)
    if tight: fig.tight_layout()
    fig.savefig(OUT / (name + '.pdf')); fig.savefig(OUT / (name + '.png'), dpi=200); plt.close(fig)

SH = BUN / 'shadow_study'
def branches(unit):
    base = SODD / 'shadow_swaps' if unit == 'SOD12' else SH
    return pickle.load(open(base / 'results/continuation' / unit / 'continuation.pkl', 'rb'))['branches']

def recs(d):
    return [pickle.load(open(p, 'rb'))['record'] for p in sorted(glob.glob(str(d / '*.pkl')))]

# ---------- 1. model and workflow ----------
fig, (a, b) = plt.subplots(2, 1, figsize=(5.15, 3.6), gridspec_kw={'height_ratios': [1, 1.1]})
for j in range(40):
    col = C['MT'] if j == 28 else (C['U'] if j == 20 else '0.35')
    a.plot(j + 1, 0, 'o', ms=4.0, c=col); a.plot([j + 1, j + 1], [0, -.7], c='0.65', lw=.55)
    if j < 39: a.plot([j + 1, j + 2], [0, 0], c='0.3', lw=.6)
a.plot([0, 1], [0, 0], c='0.3', lw=.6); a.plot([40, 41], [0, 0], c='0.3', lw=.6)
for x in [0, 41]: a.plot([x, x], [-.3, .3], c='0.2', lw=1.2)
plt.rcParams['hatch.linewidth'] = .5
a.add_patch(Rectangle((-.9, -.3), .9, .6, fill=False, hatch='////', edgecolor='0.45', lw=0))
a.add_patch(Rectangle((41, -.3), .9, .6, fill=False, hatch='////', edgecolor='0.45', lw=0))
a.plot([0, 41], [-.7, -.7], c='0.45', lw=.8)
a.add_patch(Rectangle((0, -.92), 41, .22, fill=False, hatch='////', edgecolor='0.45', lw=0))
a.annotate(r'$A\cos\varOmega t$ at mass 21', xy=(21, .05), xytext=(15, .75), arrowprops={'arrowstyle': '->', 'color': C['U']}, ha='center', color=C['U'])
a.annotate(r'$k_2x_{29}^2+k_3x_{29}^3$ at mass 29', xy=(29, -.15), xytext=(32, -1.2), arrowprops={'arrowstyle': '->', 'color': C['MT']}, ha='center', color=C['MT'])
a.set_xlim(-1.2, 42.2); a.set_ylim(-1.45, 1.25); a.axis('off')
boxes = [(.00, .55, .27, .30, 'Full-model census\nselects modes 1, 3, 4, 5\nand release energy'),
         (.365, .55, .27, .30, 'One simulated\nfree decay\n16 windows, CVD'),
         (.73, .55, .27, .30, 'Per-resonance SVD\n$\\boldsymbol{S}_m$, cutoff $10^{-3}$'),
         (.73, .04, .27, .32, 'SVD of $[\\,\\boldsymbol{U}_1\\ \\boldsymbol{U}_3\\ \\boldsymbol{U}_4\\ \\boldsymbol{U}_5]$\nnear-dependence\ntolerance $10^{-6}$: $P=12$'),
         (.365, .04, .27, .32, 'Galerkin model\nexact projected force'),
         (.00, .04, .27, .32, 'Forced census at $P=12$\nagainst MT, MD,\nPOD, SOD')]
for x, y, w, h, t in boxes:
    b.add_patch(Rectangle((x, y), w, h, facecolor='white', edgecolor=C['U'], lw=.9)); _ls = t.split('\n'); _dy = 0.9 * 7 / 72 / (fig.get_size_inches()[1] * b.get_position().height) * .9  # line pitch in axes units (ylim span 0.9)
    for _i, _l in enumerate(_ls): b.text(x + w / 2, y + h / 2 + (len(_ls) / 2 - _i - .5) * _dy, _l, ha='center', va='center', fontsize=7)
for s, e in [((.27, .70), (.365, .70)), ((.635, .70), (.73, .70)), ((.865, .55), (.865, .36)), ((.73, .20), (.635, .20)), ((.365, .20), (.27, .20))]:
    b.add_patch(FancyArrowPatch(s, e, arrowstyle='->', mutation_scale=11, color='0.25'))
b.set_xlim(-.01, 1.01); b.set_ylim(0, .9); b.axis('off')
finish(fig, 'system_and_workflow')

# ---------- 2. family and union spectra ----------
z = np.load(X / 'results/identified_shapes.npz'); sh = z['shape']
det = json.load(open(X / 'results/candidate_diagnostics.json'))['selections']['all']['details']
track = {1: 0, 3: 1, 4: 2, 5: 3}; F = []
FC = [pp.MATLAB['blue'], pp.MATLAB['orange'], pp.MATLAB['darkgreen'], pp.MATLAB['plum']]
fig, axs = plt.subplots(1, 2, figsize=(5.15, 2.55))
for d, c, mk in zip(det, FC, 'os^D'):
    Sm = np.array([sh[w][track[d['mode']], :] for w in d['windows']]).T; Sm /= np.linalg.norm(Sm, axis=0)
    U, s, _ = np.linalg.svd(Sm, full_matrices=False); s = s / s[0]; r = int((s > 1e-3).sum()); F.append(U[:, :r])
    axs[0].semilogy(np.arange(1, len(s) + 1), s, marker=mk, ms=3, lw=.8, color=c, label=f"$m={d['mode']}$, $r_m={r}$")
axs[0].axhline(1e-3, c='0.35', ls='--', lw=.8)
axs[0].set_ylim(1e-31, 3); axs[0].set_yticks([1e0, 1e-6, 1e-12, 1e-18, 1e-24, 1e-30]); axs[0].set_xlim(.5, 16.5); axs[0].set_xlabel('Index $j$'); axs[0].set_xticks([1, 4, 8, 12, 16]); axs[0].set_ylabel(r'$\sigma_{m,j}/\sigma_{m,1}$')
leg0 = axs[0].legend(fontsize=6.5, frameon=False, ncol=1, loc='lower left', handlelength=1.4, handletextpad=.4, borderaxespad=.3, labelspacing=.25); axs[0].set_title('Resonance families', loc='left')
Ua, sa, _ = np.linalg.svd(np.hstack(F), full_matrices=False)
k = np.arange(1, len(sa) + 1); keep = sa > 1e-6
axs[1].semilogy(k[keep], sa[keep], 'o', ms=4, color=C['U'], label='retained ($P=12$)')
axs[1].semilogy(k[~keep], sa[~keep], 'o', ms=4, mfc='white', color=C['U'], label='merged')
axs[1].semilogy(k, sa, '-', lw=.6, color=C['U'])
axs[1].axhline(1e-6, c='0.35', ls='--', lw=.8)
for tol, P in [(1e-3, 10), (1e-4, 11)]: axs[1].axhline(tol, c='0.7', ls=':', lw=.7)
axs[1].text(.8, 1.6e-6, 'cutoff $10^{-6}$: $P=12$', ha='left', va='bottom', fontsize=7, color='0.3')
axs[1].text(.8, 1.3e-3, '$10^{-3}$: $P=10$', ha='left', va='bottom', fontsize=7, color='0.45')
axs[1].text(.8, 1.3e-4, '$10^{-4}$: $P=11$', ha='left', va='bottom', fontsize=7, color='0.45')
axs[1].set_xlim(.5, 15.5); axs[1].set_ylim(1e-12, 5); axs[1].set_xlabel('Index $j$'); axs[1].set_ylabel(r'$\widehat\sigma_j$')
axs[1].legend(fontsize=6.5, frameon=False, loc='lower left'); axs[1].set_xticks([1, 4, 8, 12, 15]); axs[1].set_title('Union of the four families', loc='left')
fig.canvas.draw(); _r = fig.canvas.get_renderer(); _lb, _ab = leg0.get_window_extent(_r), axs[0].get_window_extent(_r)
assert _lb.x0 >= _ab.x0 and _lb.x1 <= _ab.x1 and _lb.y0 >= _ab.y0, ('legend outside axes', _lb, _ab)
finish(fig, 'singular_values')

# ---------- 3. census overlay ----------
full = [r for r in recs(ST / 'results/census/FULL')]
fig, axes = plt.subplots(5, 1, figsize=(5.15, 6.7), sharex=True, sharey=True)
import matplotlib.colors as mcolors
def tint(c, f): return tuple(1 - (1 - np.array(mcolors.to_rgb(c))) * (1 - f))  # blend toward white by fraction f
CL = {kk: (tint(C[kk], .25) if kk in ('MD', 'POD', 'SOD') else C[kk]) for kk in C}  # lighter MD12/POD12/SOD12 so the black full model stays visible
for ax, (kk, u) in zip(axes, UNITS.items()):
    for cen, col, al, sz, dx in [(recs(census_dir(u)), CL[kk], .6, 3.0, 1.03), (full, 'black', .85, 1.3, 1/1.03)]:
        xs, ys, aa = [], [], []   # vector only: coincident strobe samples of a record are one marker with the opacity of the stack
        for r in cen:
            st = np.asarray(r['strobe_x'])[-100:]
            q, inv, cnt = np.unique(np.round(st / 1e-3).astype(np.int64), return_inverse=True, return_counts=True)
            ys += [st[inv == i].mean() for i in range(len(q))]; xs += [r['A'] * dx] * len(q); aa += list(np.round(1 - (1 - al) ** cnt, 2))
        xs, ys, aa = np.array(xs), np.array(ys), np.array(aa)
        for av in np.unique(aa):
            ax.plot(xs[aa == av], ys[aa == av], ls='none', marker='o', ms=np.sqrt(sz), mfc=col, mec='none', alpha=float(av), zorder=2)
    for name, col in [('FULL', 'black'), (u, CL[kk])]:
        for br in branches(name):
            for stab, ls in [(True, '-'), (False, '--')]:
                y = np.where(br['stable'] == stab, br['amp'], np.nan)
                ax.plot(br['A'], y, color=col, ls=ls, lw=.5)
    ax.set_xscale('log'); ax.set_xlim(.07, GRID[-1] * 1.25); ax.set_ylabel('$x_{29}$ (strobe)')
    ax.set_title(f'{u} (color) and full model (black)', loc='left'); ax.grid(alpha=.15)
axes[-1].set_xlabel('Forcing amplitude $A$'); finish(fig, 'census_P12')

# ---------- 4. P1 error ----------
cs = json.load(open(BUN / 'census12_scores.json'))['scores']
fig, ax = plt.subplots(figsize=(5.15, 2.55))
for kk, u in UNITS.items():
    by = {}
    if u == 'SOD12':
        for r in NU[u]['rows']:
            if r['err'] is not None: by.setdefault(r['j'], []).append(r['err'])
    else:
        for key, e in cs[u]['err'].items():
            j = int(key.split('_')[0]); by.setdefault(j, []).append(e)
    med = np.array([np.median(by[j]) if j in by else np.nan for j in range(len(GRID))])
    ax.plot(GRID, med, marker=MK[kk], ms=2.5, lw=.7, color=C[kk], label=u)
ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlabel('Forcing amplitude $A$'); ax.set_ylabel('Median P1 error $e$')
ax.grid(alpha=.15); ax.legend(fontsize=6.5, frameon=False, ncol=5, loc='upper left'); ax.margins(x=.03)
ax.set_ylim(top=ax.get_ylim()[1] * 2.5)
finish(fig, 'period_one_errors')

# ---------- 5. ladder ----------
LS = json.load(open(BUN / 'ladder_scores.json'))['scores']
fig, ax = plt.subplots(figsize=(3.4, 2.4))
Ps = [9, 10, 11, 12]; un = {9: 'U9b', 10: 'U10a', 11: 'U11a', 12: 'U12a'}
for kk in ['U', 'MT', 'MD', 'POD', 'SOD']:
    y = [LS[un[P]]['tau'] if kk == 'U' else (NU[f'SOD{P}']['rest']['tau'] if kk == 'SOD' else LS[f'{kk}{P}']['tau']) for P in Ps]
    ax.plot(Ps, y, marker=MK[kk], ms=4, lw=1.4 if kk == 'U' else .9, color=C[kk], label='union' if kk == 'U' else kk)
ax.set_xticks(Ps); ax.set_xlabel('Dimension $P$'); ax.set_ylabel(r'Agreement $\tau$ (rest start)')
ax.set_ylim(.4, .9); ax.grid(alpha=.15); ax.legend(fontsize=6.5, frameon=False, ncol=2, loc='upper left')
finish(fig, 'ladder_tau')

# ---------- 6. second release ----------
rel = json.load(open(BUN / 'second_release.json'))
lab = {'accepted record s=0.1, 16 windows': ('16 windows, accepted', C['U'], 'o', '-'),
       'accepted record s=0.1, 12 windows': ('12 windows', pp.MATLAB['orange'], 's', '--'),
       'accepted record s=0.1, 24 windows': ('24 windows', pp.MATLAB['darkgreen'], '^', '-.'),
       'new release s=0.03162, 16 windows': (r'new release', pp.MATLAB['plum'], 'D', ':')}
fig, axs = plt.subplots(1, 2, figsize=(5.15, 2.55))
for r in rel:
    t, c, m, ls = lab[r['case']]; s = np.array(r['sigma_hat'])
    axs[0].semilogy(np.arange(1, len(s) + 1), s, marker=m, ms=3, lw=.8, ls=ls, color=c, label=f"{t}: $P={r['P']}$")
    a = np.sort(np.array(r['angles_to_U12a_deg']))
    if r['P'] < 12:
        axs[1].semilogy(np.arange(1, len(a) + 1), np.maximum(a, 1e-6), marker=m, ms=3, lw=.8, ls=ls, color=c, label=t)
    elif r['P'] > 12:
        axs[1].semilogy([12], [np.degrees(np.arcsin(r['U12a_outside']))], marker=m, ms=5, ls='none', color=c, label='24 windows: contains U12a')
axs[0].axhline(1e-6, c='0.35', ls='--', lw=.8); axs[0].set_xticks([1, 4, 8, 12, 15]); axs[0].set_ylim(1e-17, 5); axs[0].set_xlabel('Index $j$'); axs[0].set_ylabel(r'$\widehat\sigma_j$')
axs[0].legend(fontsize=6, frameon=False, loc='lower left'); axs[0].set_title('Union spectra', loc='left')
axs[1].set_xlabel('Principal angle index'); axs[1].set_ylabel('Angle to U12a (deg)'); axs[1].set_ylim(5e-7, 90); axs[1].set_xlim(.5, 12.7)
axs[1].set_xticks(range(1, 13, 2)); axs[1].legend(fontsize=6, frameon=False, loc='upper left'); axs[1].set_title('Nesting in U12a', loc='left')
for ax in axs: ax.grid(alpha=.15)
finish(fig, 'second_release')

# ---------- S1. linear stability along the continued P1 traces (supplement) ----------
fig, axes = plt.subplots(5, 1, figsize=(6.5, 8.6), sharex=True, sharey=True)
for ax, (kk, u) in zip(axes, UNITS.items()):
    for name, col, lw in [(u, C[kk], .9), ('FULL', 'black', .6)]:
        for k, br in enumerate(branches(name)):
            y = np.max(np.abs(br['mult']), axis=1) - 1
            ax.plot(br['A'], y, color=col, lw=lw, label=(u if name == u else 'full model') if k == 0 else None)
    ax.axhline(0, color='0.5', lw=.6); ax.set_xscale('log'); ax.set_yscale('symlog', linthresh=.02)
    ax.set_xlim(.07, GRID[-1] * 1.25); ax.set_ylabel(r'$\max_j|\mu_j|-1$'); ax.grid(alpha=.15)
    ax.legend(fontsize=7, frameon=False, loc='upper left', ncol=2)
axes[-1].set_xlabel('Forcing amplitude $A$'); finish(fig, 'continued_stability')

json.dump({'matplotlib': matplotlib.__version__, 'colors': C, 'note': 'census_P12: last 100 strobes of every record, five histories; FULL gray'},
          open(OUT / 'plot_metadata.json', 'w'), indent=1)
print('figures written')
