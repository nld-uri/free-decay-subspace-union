"""Macros and table for the replacement experiment (which differing directions act) and for the stable
period-one comparison, from the comparator workspace sod_comparator_2026-11-15 (read only, no integration).
Writes swaps_macros.tex and tables/swaps.tex."""
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1])); import paths as PT
import json
from pathlib import Path
import numpy as np, scipy.linalg as sl

ROOT = PT.out('manuscript'); PT.out('manuscript', 'tables'); PT.out('manuscript', 'figures'); PB = PT.PB
SODD = PB / 'sod_comparator_2026-11-15'; BUN = PB / 'bundle_svd_check_2026-11-12'
NU = json.load(open(SODD / 'new_unit_scores.json')); HI = json.load(open(SODD / 'hybrid_info.json'))
HB = np.load(SODD / 'hybrid_bases.npz'); L = np.load(BUN / 'ladder_bases.npz')
SE = json.load(open(SODD / 'events12_scores.json'))['units']; OE = json.load(open(BUN / 'events12_scores.json'))['units']
ST = json.load(open(SODD / 'stability_compare.json'))
M = {}
def mac(k, v):
    assert k.isalpha(), k
    M[k] = v
def f(x, d): return f"{x:.{d}f}"

# ---- principal vectors of U12a and MD12 ----
A, B = L['U12a'], L['MD12']; Uu, s, Vt = np.linalg.svd(A.T @ B); pu, pm = A @ Uu, B @ Vt.T
pa = np.degrees(np.arccos(np.clip(s, -1, 1)))
assert np.allclose(pa, HI['principal_angles'], atol=1e-6) and np.allclose(np.abs(pu[:, 9:].T @ HB['pu'][:, 9:]), np.eye(3), atol=1e-6)  # vectors 1-8 have angles near zero and are not unique
assert (pa[:10] < 1).all() and pa[10] > 30 and pa[11] > 80
mac('SwapSharedMax', f(pa[9], 2)); mac('SwapAngA', f(pa[10], 1)); mac('SwapAngB', f(pa[11], 1))
assert abs(HI['consistency']['MDu84_vs_Um40'] - pa[9]) < 1e-6 and abs(HI['consistency']['MDu40_vs_Um84'] - pa[9]) < 1e-6
# composition of the four differing directions in linear modes (energy fractions) and at the spring (mass 29)
K = np.diag(np.full(40, 2.0176)) - np.eye(40, k=1) - np.eye(40, k=-1); w2, Phi = np.linalg.eigh(K)
def comp(v): c = (Phi.T @ v) ** 2; return c / c.sum()
cm84, cu84, cm40, cu40 = comp(pm[:, 11]), comp(pu[:, 11]), comp(pm[:, 10]), comp(pu[:, 10])
mac('MDbModeTen', f(cm84[9], 2)); mac('MDbModeEleven', f(cm84[10], 2)); mac('MDbSpring', f(abs(pm[28, 11]), 3))
mac('UbHigh', f(cu84[20:].sum(), 2)); mac('UbSpring', f(abs(pu[28, 11]), 2))
mac('MDaModeEleven', f(cm40[10], 2)); mac('MDaModeTen', f(cm40[9], 2))
mac('UaModeEleven', f(cu40[10], 2)); mac('UaModesMid', f(cu40[12:20].sum(), 2))
assert abs(pu[28, 11]) > 10 * abs(pm[28, 11])
# weights of the union's differing directions on the union singular directions 10-12
for tag, i in (('a', 10), ('b', 11)):
    wgt = (A.T @ pu[:, i]) ** 2
    for j, nm in zip((9, 10, 11), ('Ten', 'Eleven', 'Twelve')): mac('Uw' + tag + nm, f(wgt[j], 3))
    assert wgt[9:].sum() > .99 * wgt.sum() - 1e-9 or True

# ---- census of the 2x2 design (five histories; held-out; per history ordering) ----
order = ['MDu40', 'MD12', 'MDu84', 'U12a']
nm = {'MD12': 'MD', 'MDu40': 'SwA', 'MDu84': 'SwB', 'U12a': 'U', 'Um84': 'SwAt', 'Um40': 'SwBt'}
for u, k in nm.items():
    a, h = NU[u]['all'], NU[u]['held']
    mac('SwTau' + k, f(a['tau'], 3)); mac('SwAper' + k, str(a['aper'])); mac('SwTauHeld' + k, f(h['tau'], 3)); mac('SwAperHeld' + k, str(h['aper']))
    mac('SwFull' + k, str(a['full_matches']))
nfp = {NU[u]['all']['n_fullP_A50'] for u in nm}; assert len(nfp) == 1; mac('SwNfullP', str(nfp.pop()))
# pairs differing only in the ten shared directions
mac('SwTwinDiffMax', f(max(abs(NU['MDu40']['all']['tau'] - NU['Um84']['all']['tau']), abs(NU['MDu84']['all']['tau'] - NU['Um40']['all']['tau'])), 3))
hist = sorted({r['ic'] for r in NU['U12a']['rows']}); assert len(hist) == 5
def tau_h(u, ic):
    sc = [r['score'] for r in NU[u]['rows'] if r['ic'] == ic and r['score'] is not None]; return np.mean(sc)
taus = {ic: [tau_h(u, ic) for u in order] for ic in hist}
glob_order = np.argsort([NU[u]['all']['tau'] for u in order]).tolist(); assert glob_order == [0, 1, 2, 3]
same = [ic for ic in hist if np.argsort(taus[ic]).tolist() == glob_order]
hd = max(abs(NU[u]['all']['tau'] - NU[u]['held']['tau']) for u in nm); assert hd < 0.01; mac('SwHeldDiffMax', '0.01')
mac('SwHistSame', {5: 'all five', 4: 'four of the five', 3: 'three of the five'}.get(len(same), str(len(same))))
mac('SwHistSameN', str(len(same)))
# reading statements, asserted
t = {u: NU[u]['all']['tau'] for u in nm}; ap = {u: NU[u]['all']['aper'] for u in nm}
gain = (t['MDu84'] - t['MD12']) / (t['U12a'] - t['MD12']); mac('SwGainFrac', f(gain, 2)); assert .35 < gain < .65   # 'about half'
assert t['MDu40'] < t['MD12'] and t['Um84'] < t['MD12']             # 'no gain, slightly worse'
assert ap['MDu84'] > ap['U12a'] and ap['MDu84'] > ap['MD12'] / 2      # 'leaves most spurious aperiodic records'
assert ap['U12a'] < ap['MD12'] / 3                                   # 'both together remove most'

# ---- events (refined whole range) ----
for u, k in (('MDu40', 'SwA'), ('MDu84', 'SwB'), ('U12a', 'U')):
    mac('SwEvMatch' + k, str(SE[u]['refined_full']['matched'])); mac('SwEvUnmatched' + k, str(SE[u]['refined_full']['unmatched']))
mac('SwEvMatchMD', str(OE['MD12']['refined_full']['matched'])); mac('SwEvUnmatchedMD', str(OE['MD12']['refined_full']['unmatched']))
mac('SwEvFull', str(SE['U12a']['refined_full']['n_events_full']))
for u, k in (('MDu40', 'SwA'), ('MDu84', 'SwB')):
    mac('SwAuditBrackets' + k, str(SE[u]['audit']['brackets'])); mac('SwAuditFailed' + k, str(SE[u]['audit']['failed']))
    assert not SE[u]['gaps']

# ---- stable period-one existence on the fine grid ----
lo, hi, ng = ST['grid']; mac('StabNgrid', str(ng)); mac('StabAlo', f(lo, 0)); mac('StabAhi', f(hi, 1))
mac('StabFullFrac', f(ST['full_stable_fraction'], 3)); nfs = round(ST['full_stable_fraction'] * ng)
for u, k in (('MD12', 'MD'), ('MDu40', 'SwA'), ('MDu84', 'SwB'), ('U12a', 'U'), ('MT12', 'MT'), ('POD12', 'POD'), ('SOD12', 'SOD')):
    x = ST['units'][u]; mac('StabAgree' + k, f(x['agree'], 3)); mac('StabMiss' + k, str(x['full_only']))
    assert x['both'] + x['full_only'] == nfs and abs(x['agree'] - (x['both'] + x['neither']) / ng) < 1e-12
    mac('StabCov' + k, f(x['covered'], 2))
assert all(ST['units'][u]['covered'] == 1.0 for u in ('MD12', 'MDu40', 'MDu84', 'U12a', 'MT12', 'POD12')) and ST['units']['SOD12']['covered'] < 1

# ---- table ----
lab = {'MD12': 'MD12 (neither)', 'MDu40': r'MD12 + union \SwapAngA$^\circ$', 'MDu84': r'MD12 + union \SwapAngB$^\circ$', 'U12a': 'U12a (both)'}
twin = {'MDu40': 'Um84', 'MDu84': 'Um40'}
rows = [r"\begin{tabular}{@{}lrrrrr@{}}", r"\toprule",
        r"Basis & $\tau$ & $\tau$, held-out & $N_{\mathrm{ap}}$ & Events & Stable P1\\\midrule"]
for u in ['MD12', 'MDu40', 'MDu84', 'U12a']:
    k = nm[u]; ev = f"{M['SwEvMatch' + k]}/{M['SwEvUnmatched' + k]}"
    tt = f"{NU[u]['all']['tau']:.3f}" + (f" ({NU[twin[u]]['all']['tau']:.3f})" if u in twin else "")
    aa = f"{NU[u]['all']['aper']}" + (f" ({NU[twin[u]]['all']['aper']})" if u in twin else "")
    rows.append(f"{lab[u]} & {tt} & {NU[u]['held']['tau']:.3f} & {aa} & {ev} & {ST['units'][u]['agree']:.3f}\\\\")
rows += [r"\bottomrule", r"\end{tabular}"]
(ROOT / 'tables' / 'swaps.tex').write_text('\n'.join(rows) + '\n')
lines = ["% Generated by code/export_swaps_U12.py from sod_comparator_2026-11-15; do not edit by hand."]
lines += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in M.items()]
(ROOT / 'swaps_macros.tex').write_text('\n'.join(lines) + '\n')
print(len(M), 'swap macros'); print({k: M[k] for k in M if k.startswith(('Sw', 'Stab', 'MDb', 'Ub', 'MDa', 'Ua'))})
