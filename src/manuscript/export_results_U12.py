"""Generate results_macros.tex and tables/*.tex for the P = 12 manuscript from the stored JSON/NPZ
results. Reads only; no trajectory integration. Every number printed in the manuscript that comes from
the census, ladder, second-release check or basis algebra is emitted here."""
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1])); import paths as PT
import json, pickle, glob
from pathlib import Path
import numpy as np, scipy.linalg as sl

ROOT = PT.out('manuscript'); PT.out('manuscript', 'tables'); PT.out('manuscript', 'figures')
PB = PT.PB
BUN = PB / 'bundle_svd_check_2026-11-12'
X = PB / 'fix_exploration_2026-11-10'
ST = X / 'full_revised_study'
TAB = ROOT / 'tables'; TAB.mkdir(exist_ok=True)

cen = json.load(open(BUN / 'census12_scores.json'))
lad = json.load(open(BUN / 'ladder_scores.json'))
lad_info = json.load(open(BUN / 'ladder_info.json'))
var = json.load(open(BUN / 'variant_scores.json'))
rel = json.load(open(BUN / 'second_release.json'))
proto = json.load(open(ST / 'protocol.json'))
lin = json.load(open(X / 'results/limiting_controls.json'))
form = json.load(open(ST / 'formulation_validation.json'))
L = np.load(BUN / 'ladder_bases.npz')
SODD = PB / 'sod_comparator_2026-11-15'
NU = json.load(open(SODD / 'new_unit_scores.json')); sinfo = json.load(open(SODD / 'sod_info.json'))
SB = np.load(SODD / 'sod_bases.npz')

M = {}
def mac(name, val):
    assert name.isalpha(), name
    M[name] = val
def sci(x, d=2):
    m, e = f"{x:.{d-1}e}".split('e')
    return rf"\ensuremath{{{m}\times10^{{{int(e)}}}}}"
def f(x, d): return f"{x:.{d}f}"

# ---------------- census (five histories) ----------------
units = {'U': 'U12a', 'MT': 'MT12', 'MD': 'MD12', 'POD': 'POD12', 'SOD': 'SOD12'}
RIV = ('MT', 'MD', 'POD', 'SOD')
S = cen['scores']
# SOD12 from the comparator census, in the census12 record format; consistency with the stored census asserted
def from_nu(u):
    a = NU[u]['all']; rows = NU[u]['rows']
    return dict(tau=a['tau'], n=a['n'], full_matches=a['full_matches'], half=a['half'], tau_A50=a['tau_A50'], n_A50=a['n_A50'],
                aper_where_full_P_A50=a['aper'], err={f"{r['j']}_{r['ic']}": r['err'] for r in rows if r.get('err') is not None}, rows=rows)
for u in ('U12a', 'MT12', 'MD12', 'POD12'):
    x = from_nu(u); assert abs(x['tau'] - S[u]['tau']) < 1e-12 and x['aper_where_full_P_A50'] == S[u]['aper_where_full_P_A50'], u
    assert set(x['err']) == set(S[u]['err']) and max(abs(x['err'][k] - S[u]['err'][k]) for k in x['err']) < 1e-9, u
S['SOD12'] = from_nu('SOD12')
for k, u in units.items():
    s = S[u]; e = np.array(list(s['err'].values()))
    mac('Tau' + k, f(s['tau'], 4)); mac('TauHi' + k, f(s['tau_A50'], 3))
    mac('Aper' + k, str(s['aper_where_full_P_A50'])); mac('MedErr' + k, f(np.median(e), 4))
    hp = [r for r in s['rows'] if r['A'] >= 50 and r['full'].startswith('P') and r['full'][1:].isdigit()]
    mac('Ch' + k, str(sum(r['red'] == 'CH' for r in hp)))
    mac('LongP' + k, str(sum(r['red'].startswith('P') and r['red'][1:].isdigit() and int(r['red'][1:]) > 7 for r in hp)))
    assert sum(r['red'] in ('CH', 'QP', 'UND') for r in hp) == s['aper_where_full_P_A50'], k
    mac('NErr' + k, str(len(e))); mac('Full' + k, str(s['full_matches'])); mac('Half' + k, str(s['half']))
chs = [int(M['Ch' + k]) for k in RIV]; mac('ChMin', str(min(chs))); mac('ChMax', str(max(chs)))
n = {S[u]['n'] for u in units.values()}; assert len(n) == 1
mac('Nscored', str(n.pop())); mac('NscoredHi', str(S['U12a']['n_A50']))
nrec = len(S['U12a']['rows']); mac('Nrecords', str(nrec)); mac('Nexcluded', str(nrec - S['U12a']['n']))
mac('NrecordsAll', str(5 * nrec))
def aper_amps(u):
    return sorted({r['A'] for r in S[u]['rows'] if r['A'] >= 50 and r['full'].startswith('P') and r['red'] in ('CH', 'QP', 'UND')})
for k, u in units.items(): mac('AperAmps' + k, str(len(aper_amps(u))))
APER = ('CH', 'QP', 'UND')
rowsU = {(r['j'], r['ic']): r for r in S['U12a']['rows']}
sel = [r for r in S['MD12']['rows'] if r['A'] >= 50 and r['full'].startswith('P') and r['red'] in APER]
oc = {'full': 0, 'aper': 0, 'period': 0, 'other': 0}
for r in sel:
    u = rowsU[(r['j'], r['ic'])]
    if u['score'] == 1: oc['full'] += 1
    elif u['red'] in APER: oc['aper'] += 1
    elif u['red'].startswith('P') and u['red'] != u['full']: oc['period'] += 1
    else: oc['other'] += 1
assert sum(oc.values()) == len(sel) == S['MD12']['aper_where_full_P_A50']
mac('MDfailN', str(len(sel))); mac('MDfailUfull', str(oc['full'])); mac('MDfailUaper', str(oc['aper']))
mac('MDfailUperiod', str(oc['period'])); mac('MDfailUother', str(oc['other']))
assert oc['period'] == max(oc.values())   # text: 'often ... wrong period'
# low-forcing spurious aperiodic responses: mostly quasiperiodic
low = [r for u in ('U12a', 'MT12', 'MD12', 'POD12') for r in S[u]['rows'] if r['A'] < 50 and r['full'].startswith('P') and r['red'] in APER]
nqp = sum(r['red'] == 'QP' for r in low); assert nqp > len(low) / 2
mac('LowAperN', str(len(low))); mac('LowAperQP', str(nqp))
lows = [r for r in S['SOD12']['rows'] if r['A'] < 50 and r['full'].startswith('P') and r['red'] in APER]
mac('LowAperSODN', str(len(lows))); mac('LowAperSODCH', str(sum(r['red'] == 'CH' for r in lows))); mac('LowAperSODQP', str(sum(r['red'] == 'QP' for r in lows)))
mac('LowAperSODAmin', f"{min(r['A'] for r in lows):.1f}")
words = {0: 'none', 1: 'one', 2: 'two', 3: 'three', 4: 'four', 5: 'five', 6: 'six', 7: 'seven', 8: 'eight', 9: 'nine'}
for k, u in units.items():
    lo = {r['A'] for r in S[u]['rows'] if r['A'] < 50 and r['full'].startswith('P') and r['red'] in ('CH', 'QP', 'UND')}
    mac('AperLow' + k, words.get(len(lo), str(len(lo))))
au = aper_amps('U12a'); assert len(au) == 2
mac('AperAmpUa', f"{au[0]:.0f}"); mac('AperAmpUb', f"{au[1]:.0f}")
mac('NfullPHi', str(sum(1 for r in S['U12a']['rows'] if r['A'] >= 50 and r['full'].startswith('P'))))
pw = dict(cen['pairwise'])
def pair(u, v):
    a, b = S[u], S[v]; c = sorted(set(a['err']) & set(b['err']))
    return dict(dtau=a['tau'] - b['tau'], R=float(np.median([a['err'][x] for x in c]) / np.median([b['err'][x] for x in c])), Nc=len(c))
for k in ('MT', 'MD', 'POD'):
    q = pair('U12a', k + '12'); assert abs(q['R'] - pw[k + '12']['R']) < 1e-9 and q['Nc'] == pw[k + '12']['Nc'], k
pw['SOD12'] = pair('U12a', 'SOD12')
for k in RIV:
    p = pw[k + '12']
    mac('dTau' + k, f(p['dtau'], 4)); mac('R' + k, f(p['R'], 3)); mac('Nc' + k, str(p['Nc']))
pct = {k: 100 * S[u]['full_matches'] / S[u]['n'] for k, u in units.items()}
mac('FullPctU', f"{pct['U']:.0f}"); rv = [pct[k] for k in RIV]
mac('FullPctMin', f"{min(rv):.0f}"); mac('FullPctMax', f"{max(rv):.0f}")
mac('AperMin', str(min(S[units[k]]['aper_where_full_P_A50'] for k in RIV)))
mac('AperMax', str(max(S[units[k]]['aper_where_full_P_A50'] for k in RIV)))
# held-out validation: the four histories not used to select the union cutoff
for k, u in units.items():
    h, r_ = NU[u]['held'], NU[u]['rest']
    mac('TauHeld' + k, f(h['tau'], 4)); mac('TauRest' + k, f(r_['tau'], 4)); mac('AperHeld' + k, str(h['aper']))
nh = {NU[u]['held']['n'] for u in units.values()}; assert len(nh) == 1; mac('NHeld', str(nh.pop()))
nfp = {NU[u]['held']['n_fullP_A50'] for u in units.values()}; assert len(nfp) == 1; mac('NfullPHeld', str(nfp.pop()))
dh = [NU['U12a']['held']['tau'] - NU[units[k]]['held']['tau'] for k in RIV]; assert min(dh) > .10   # text: every held-out difference exceeds the win band
mac('dTauHeldMin', f(min(dh), 2)); mac('dTauHeldMax', f(max(dh), 2))
ahl = [NU[units[k]]['held']['aper'] for k in RIV]; mac('AperHeldMin', str(min(ahl))); mac('AperHeldMax', str(max(ahl)))
assert NU['U12a']['held']['aper'] < min(ahl)
mac('RinvPOD', f(1 / pw['POD12']['R'], 1)); mac('RinvSOD', f(1 / pw['SOD12']['R'], 1))
grid = proto['grid']; mac('Amax', f(grid[-1], 1)); mac('Ngrid', str(len(grid)))
mac('OmegaVal', f(proto['Om'], 5))

rows = ["\\begin{tabular}{@{}lrrrrrrr@{}}", "\\toprule",
        "& Held-out & \\multicolumn{6}{c}{All five histories}\\\\\\cmidrule(lr){2-2}\\cmidrule(lr){3-8}",
        "Model & $\\tau$ & $\\tau$ & Full/half & $\\tau$, $A\\geq50$ & $N_{\\mathrm{ap}}$ & Median $e$ & $N_{\\mathrm e}$\\\\\\midrule"]
for k, u in units.items():
    s = S[u]; e = np.array(list(s['err'].values()))
    rows.append(f"{u} & {NU[u]['held']['tau']:.4f} & {s['tau']:.4f} & {s['full_matches']}/{s['half']} & {s['tau_A50']:.3f} & {s['aper_where_full_P_A50']} & {np.median(e):.4f} & {len(e)}\\\\")
rows += ["\\bottomrule", "\\end{tabular}"]
(TAB / 'census.tex').write_text('\n'.join(rows) + '\n')
# the abstract's range (AperMin--AperMax) must equal the N_ap column of the census table over the four alternatives
_nap = {ln.split('&')[0].strip(): int(ln.split('&')[5]) for ln in rows if ln.split('&')[0].strip() in ('U12a', 'MT12', 'MD12', 'POD12', 'SOD12')}
assert len(_nap) == 5 and _nap['U12a'] == int(M['AperU'])
assert (min(_nap[u] for u in ('MT12', 'MD12', 'POD12', 'SOD12')), max(_nap[u] for u in ('MT12', 'MD12', 'POD12', 'SOD12'))) == (int(M['AperMin']), int(M['AperMax']))

def band_tau(d): return 'win' if d >= .10 else 'tie' if abs(d) <= .05 else 'loss' if d <= -.10 else 'between'
def band_R(R): return 'win' if R <= .5 else 'loss' if R >= 2 else 'tie' if .8 <= R <= 1.25 else 'between'
rows = ["\\begin{tabular}{@{}lrlrlr@{}}", "\\toprule",
        "Comparison & $\\Delta\\tau$ & Band & $R$ & Band & $N_{\\mathrm c}$\\\\\\midrule"]
for k in RIV:
    p = pw[k + '12']
    rows.append(f"U12a / {k}12 & {p['dtau']:+.4f} & {band_tau(p['dtau'])} & {p['R']:.3f} & {band_R(p['R'])} & {p['Nc']}\\\\")
rows += ["\\bottomrule", "\\end{tabular}"]
(TAB / 'comparisons.tex').write_text('\n'.join(rows) + '\n')

# response-label counts (supplement)
labs = ['P1', 'P2', 'P3', 'P4', 'P5', 'P6', 'P7', 'P8+', 'QP', 'CH', 'UND']
def lab(t):
    if t.startswith('P') and t[1:].isdigit(): return t if int(t[1:]) <= 7 else 'P8+'
    return t if t in labs else 'UND'
cnt = {'FULL': {}}
for r in S['U12a']['rows']: cnt['FULL'][lab(r['full'])] = cnt['FULL'].get(lab(r['full']), 0) + 1
for u in units.values():
    cnt[u] = {}
    for r in S[u]['rows']: cnt[u][lab(r['red'])] = cnt[u].get(lab(r['red']), 0) + 1
used = [l for l in labs if any(cnt[m].get(l, 0) for m in cnt)]
rows = ["\\begin{tabular}{@{}l" + "r" * len(used) + "@{}}", "\\toprule",
        "Model & " + " & ".join(used) + "\\\\\\midrule"]
for m in cnt: rows.append(m + " & " + " & ".join(str(cnt[m].get(l, 0)) for l in used) + "\\\\")
rows += ["\\bottomrule", "\\end{tabular}"]
(TAB / 'classes.tex').write_text('\n'.join(rows) + '\n')
mac('NundFull', str(cnt['FULL'].get('UND', 0)))

# ---------------- portraits (figure built by code/plot_portraits_U12.py) ----------------
_pt = ROOT / 'figures' / 'portraits_types.json'   # written by plot_portraits_U12.py; stored copy as fallback
pt = json.load(open(_pt if _pt.exists() else PT.DATA / 'portraits_types.json'))
for tag, j in (('a', 43), ('b', 46), ('c', 44)):
    mac('PortA' + tag, f"{grid[j]:.0f}")
    for u, k in (('FULL', 'Full'), ('U12a', 'U'), ('MD12', 'MD')):
        t = pt[f'{u}_j{j}']; mac('PortType' + k + tag, 'chaotic' if t == 'CH' else t)

# ---------------- basis construction ----------------
z = np.load(X / 'results/identified_shapes.npz'); sh = z['shape']
det = json.load(open(X / 'results/candidate_diagnostics.json'))['selections']['all']['details']
track = {1: 0, 3: 1, 4: 2, 5: 3}; fam = {}
for d in det:
    Sm = np.array([sh[w][track[d['mode']], :] for w in d['windows']]).T; Sm /= np.linalg.norm(Sm, axis=0)
    U, s, _ = np.linalg.svd(Sm, full_matrices=False); fam[d['mode']] = (U, s / s[0], len(d['windows']))
def union(tr=1e-3):
    F = [fam[m][0][:, :int((fam[m][1] > tr).sum())] for m in (1, 3, 4, 5)]
    Ua, sa, _ = np.linalg.svd(np.hstack(F), full_matrices=False); return Ua, sa, [q.shape[1] for q in F]
Ua, sa, ranks = union()
assert int((sa > 1e-6).sum()) == 12
assert np.degrees(sl.subspace_angles(Ua[:, :12], L['U12a'])).max() < 1e-6  # 5e-14 deg with OpenBLAS, 5e-8 deg with Apple Accelerate
assert np.allclose(sa, lad_info['two_stage_sigma_hat'], rtol=1e-6)
rows = ["\\begin{tabular}{@{}lrrrr@{}}", "\\toprule",
        "Resonance $m$ & Windows & $r_m$ & $\\sigma_{m,r_m}/\\sigma_{m,1}$ & $\\sigma_{m,r_m+1}/\\sigma_{m,1}$\\\\\\midrule"]
for m, r in zip((1, 3, 4, 5), ranks):
    s = fam[m][1]; rows.append(f"{m} & {fam[m][2]} & {r} & {sci(s[r-1],3)} & {sci(s[r],3)}\\\\")
rows += ["\\bottomrule", "\\end{tabular}"]
(TAB / 'families.tex').write_text('\n'.join(rows) + '\n')
mac('FamilyRanks', '(' + ','.join(map(str, ranks)) + ')'); mac('FamilyRankSum', str(sum(ranks)))
mac('Nwindows', str(fam[1][2])); mac('Ncollapsed', str(sum(ranks) - 12))
names = ['One', 'Two', 'Three', 'Four', 'Five', 'Six', 'Seven', 'Eight', 'Nine', 'Ten', 'Eleven', 'Twelve', 'Thirteen', 'Fourteen', 'Fifteen']
for i in range(len(sa)):
    mac('Sig' + names[i], f(sa[i], 2) if sa[i] > 0.1 else sci(sa[i], 2))
gap = sa[:-1] / sa[1:]
# first separation exceeding two decades below the order-one block (index 7 = sigma_8 -> sigma_9)
gi = 7 + int(np.argmax(gap[7:] > 100)); assert gi == 11, gi
gl = 7 + int(np.argmax(gap[7:]))          # the largest ratio anywhere below the block
mac('GapRatio', f"{gap[gi]:.0f}"); mac('GapRatioLast', f"{gap[gl]:.0f}"); mac('GapLastP', str(gl + 1))
mac('GapList', ', '.join(f"{x:.0f}" if x >= 10 else f"{x:.1f}" for x in gap[7:]))
mac('NorderOne', str(int((sa > 0.5).sum())))
# cutoff as an angle tolerance: sigma ~ theta/sqrt(2)
mac('CutAngleDeg', sci(np.degrees(np.sqrt(2) * 1e-6), 2))
mac('SigNineAngleDeg', f"{np.degrees(np.arccos(1 - sa[8]**2)):.0f}")
mac('SigTenAngleDeg', f(np.degrees(np.arccos(1 - sa[9]**2)), 2))
mac('SigTwelveAngleDeg', sci(np.degrees(np.sqrt(2) * sa[11]), 2))
mac('SigThirteenAngleDeg', sci(np.degrees(np.sqrt(2) * sa[12]), 2))
# collective versus pairwise dependence of the small union values
Fb = [fam[m][0][:, :int((fam[m][1] > 1e-3).sum())] for m in (1, 3, 4, 5)]
_, _, Wt = np.linalg.svd(np.hstack(Fb), full_matrices=False); edges = np.cumsum([0] + ranks)
nfam = [int(sum(np.linalg.norm(Wt[j, edges[i]:edges[i + 1]])**2 > .05 for i in range(4))) for j in range(8, 12)]
mac('NfamMin', ['zero','one','two','three','four'][min(nfam)]); mac('NfamMax', ['zero','one','two','three','four'][max(nfam)])
pair = min(np.linalg.svd(np.hstack([Fb[a], Fb[b]]), compute_uv=False)[-1] for a in range(4) for b in range(a + 1, 4))
mac('PairSigMin', sci(pair, 2))
# subspace-averaging order rule (mean subspace keeps eigenvalues of the average projector above 1/2)
lam = sa**2 / len(ranks); mac('NavgHalf', str(int((lam > .5).sum()))); mac('NavgEdge', str(int(((lam > .5) & (lam < .5 + 1e-3)).sum())))
mac('NfamTotal', str(len(ranks)))
# tolerance table (supplement)
rows = ["\\begin{tabular}{@{}rr@{\\qquad}rlr@{}}", "\\toprule",
        "Union cutoff $\\epsilon_{\\mathrm u}$ & $P$ & Family cutoff $\\epsilon_{\\mathrm r}$ & $(r_1,r_3,r_4,r_5)$ & $P$\\\\\\midrule"]
tus = [1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-10]; trs = [5e-4, 1e-3, 2e-3, 5e-3]
for i in range(max(len(tus), len(trs))):
    a = f"{sci(tus[i],1)} & {int((sa > tus[i]).sum())}" if i < len(tus) else " & "
    if i < len(trs):
        _, sb, rb = union(trs[i]); b = f"{sci(trs[i],1)} & ({','.join(map(str, rb))}) & {int((sb > 1e-6).sum())}"
    else: b = " & & "
    rows.append(a + " & " + b + "\\\\")
rows += ["\\bottomrule", "\\end{tabular}"]
(TAB / 'tolerances.tex').write_text('\n'.join(rows) + '\n')

# principal angles to comparators, modal content, flexibility direction
K = np.diag(np.full(40, 2.0176)) - np.eye(40, k=1) - np.eye(40, k=-1)
w2, Phi = np.linalg.eigh(K)
g = np.zeros(40); g[28] = 1; th = np.linalg.solve(K, g); th /= np.linalg.norm(th)
U12 = L['U12a']; ang = {}
rows = ["\\begin{tabular}{@{}lrrrr@{}}", "\\toprule",
        "Pair & Angles $<1$\\,deg & Three largest angles (deg) & $\\|(\\bm I-\\bm Q\\bm Q^{\\mathsf{T}})\\bm\\theta\\|_2$\\\\\\midrule"]
L = dict(L); L['SOD12'] = SB['SOD12']
for k in ['MT12', 'MD12', 'POD12', 'SOD12']:
    a = np.sort(np.degrees(sl.subspace_angles(U12, L[k]))); ang[k] = a
    fa = lambda x: f"{x:.1f}" if x > 1 else f"{x:.2f}"
    rr = np.linalg.norm(th - L[k] @ (L[k].T @ th)); rs = '$<10^{-15}$' if rr < 1e-14 else sci(rr, 2)
    rows.append(f"U12a / {k} & {int((a < 1).sum())} & {fa(a[-3])}, {fa(a[-2])}, {fa(a[-1])} & {rs}\\\\")
rows.append(f"U12a (itself) & & & {sci(np.linalg.norm(th - U12 @ (U12.T @ th)), 2)}\\\\")
rows += ["\\bottomrule", "\\end{tabular}"]
(TAB / 'angles.tex').write_text('\n'.join(rows) + '\n')
mac('AngMTa', f(ang['MT12'][-3], 1)); mac('AngMTb', f(ang['MT12'][-2], 1)); mac('AngMTc', f(ang['MT12'][-1], 1))
mac('AngMDa', f(ang['MD12'][-2], 1)); mac('AngMDb', f(ang['MD12'][-1], 1)); mac('AngMDsmall', f(ang['MD12'][-3], 2))
mac('NsharedMT', str(int((ang['MT12'] < 1).sum()))); mac('NsharedMD', str(int((ang['MD12'] < 1).sum())))
mac('ThetaOutU', sci(np.linalg.norm(th - U12 @ (U12.T @ th)), 2))
# SOD12 geometry
assert np.allclose(ang['SOD12'], sinfo['angles_SOD12']['U12a'], atol=1e-6)
mac('NsharedSOD', str(int((ang['SOD12'] < 1).sum())))
a4 = ang['SOD12'][-4:]; mac('AngSODa', f(a4[0], 1)); mac('AngSODb', f(a4[1], 1)); mac('AngSODc', f(a4[2], 1)); mac('AngSODd', f(a4[3], 1))
for k, u in (('MT', 'MT12'), ('MD', 'MD12')):
    mac('NsharedSOD' + k, str(int((np.degrees(sl.subspace_angles(SB['SOD12'], L[u])) < 1).sum())))
thS = np.linalg.norm(th - SB['SOD12'] @ (SB['SOD12'].T @ th)); assert abs(thS - sinfo['theta_residual']['SOD12']) < 1e-9
mac('ThetaOutSOD', f(thS, 3))
Pm = SB['smooth_modes']; rk = sinfo['data_rank']; assert Pm.shape[1] == rk; mac('SODrank', str(rk))
def thres(r): Q, _ = np.linalg.qr(Pm[:, :r]); return np.linalg.norm(th - Q @ (Q.T @ th))
first = next(r for r in range(1, rk + 1) if thres(r) < 1e-3); assert first == rk   # text: reached only at the full data rank
mac('ThetaOutSODPrev', f(thres(rk - 1), 3)); mac('ThetaOutSODFull', sci(thres(rk), 2))
cap = np.sum((Phi.T @ U12) ** 2, axis=1)
mac('NmodesHalf', str(int((cap > .5).sum()))); mac('HighestModeTenPct', str(int(np.max(np.where(cap > .1)[0]) + 1)))

# FULL-response projection residual: share of full-model strobe displacement outside each subspace
def full_records():
    out = []
    for p in sorted(glob.glob(str(ST / 'results/census/FULL/*.pkl'))):
        r = pickle.load(open(p, 'rb'))['record']
        if r['type'] != 'UND': out.append((r['A'], np.asarray(r['strobe_states'], float)[:, :40]))
    return out
FR = full_records(); proj = {}
for k, u in units.items():
    Q = L[u]; res = []
    for A, Xs in FR:
        if A >= 50: res.append(np.linalg.norm(Xs - (Xs @ Q) @ Q.T) / np.linalg.norm(Xs))
    proj[k] = np.median(res); mac('ProjRes' + k, f(proj[k], 3))
mac('NprojHi', str(len(res)))
# same records, VELOCITIES over the whole orbit (dense_states: 8 periods x 32 phases), outside each subspace
def full_vel_orbit():
    out = []
    for p in sorted(glob.glob(str(ST / 'results/census/FULL/*.pkl'))):
        r = pickle.load(open(p, 'rb'))['record']
        if r['type'] != 'UND' and r['A'] >= 50: out.append(np.asarray(r['dense_states'], float)[:, 40:80])
    return out
FV = full_vel_orbit(); assert len(FV) == len(res)
vres = {k: np.array([np.linalg.norm(V - (V @ L[u]) @ L[u].T) / np.linalg.norm(V) for V in FV]) for k, u in units.items()}
for k in units: mac('VelOrbRes' + k, f(np.median(vres[k]), 3))
# displacement: U12a within a few percent of MT12 and MD12 (text: 'about as well as')
dres = {k: np.array([np.linalg.norm(X - (X @ L[u]) @ L[u].T) / np.linalg.norm(X) for A_, X in FR if A_ >= 50]) for k, u in units.items()}
dev = max(abs(np.median(dres['U'] / dres[k]) - 1) for k in ('MT', 'MD')); assert dev < .10
mac('ProjDevPct', f"{100 * dev:.0f}")

# ---------------- ladder (rest-start screen) ----------------
LS = lad['scores']; mac('NladderScored', str(LS['U12a']['n_scored']))
mac('OneRecordTau', f(1 / LS['U12a']['n_scored'], 3))
nest = np.degrees(sl.subspace_angles(L['U9b'], L['U10a'])).max(); mac('NestNineTen', f(nest, 2))
assert max(np.degrees(sl.subspace_angles(L[a], L[b])).max() for a, b in (('U10a', 'U11a'), ('U11a', 'U12a'))) < 1e-8
rows = ["\\begin{tabular}{@{}rlrrrrr@{}}", "\\toprule",
        "$P$ & Union cutoff & Union & MT & MD & POD & SOD\\\\\\midrule"]
cut = {9: 'direct SVD', 10: '$10^{-3}$', 11: '$10^{-4}$', 12: '$10^{-6}$'}
uname = {9: 'U9b', 10: 'U10a', 11: 'U11a', 12: 'U12a'}
# printed names carry only dimension and construction (data keys keep the stored labels U9b, U10a, U11a)
shown = {'U9b': 'SVD9', 'U10a': 'U10', 'U11a': 'U11'}
for P in (9, 10, 11, 12):
    rows.append(f"{P} & {cut[P]} & {LS[uname[P]]['tau']:.3f} & {LS[f'MT{P}']['tau']:.3f} & {LS[f'MD{P}']['tau']:.3f} & {LS[f'POD{P}']['tau']:.3f} & {NU[f'SOD{P}']['rest']['tau']:.3f}\\\\")
rows += ["\\bottomrule", "\\end{tabular}"]
(TAB / 'ladder.tex').write_text('\n'.join(rows) + '\n')
for P, w in zip((9, 10, 11, 12), ('Nine', 'Ten', 'Eleven', 'Twelve')):
    mac('LadU' + w, f(LS[uname[P]]['tau'], 3)); mac('LadMD' + w, f(LS[f'MD{P}']['tau'], 3))
    mac('LadPOD' + w, f(LS[f'POD{P}']['tau'], 3)); mac('LadMT' + w, f(LS[f'MT{P}']['tau'], 3)); mac('LadSOD' + w, f(NU[f'SOD{P}']['rest']['tau'], 3))
# SOD12 rest entry of the ladder equals the SOD12 rest summary of the census
assert abs(NU['SOD12']['rest']['tau'] - float(M['TauRestSOD'])) < 1e-4
sodlad = [NU[f'SOD{P}']['rest']['tau'] for P in (9, 10, 11, 12)]; mac('LadSODMin', f(min(sodlad), 3)); mac('LadSODMax', f(max(sodlad), 3))


rows = ["\\begin{tabular}{@{}rlrrrrr@{}}", "\\toprule",
        "$P$ & Basis & $\\tau$ & $\\tau$, $A\\geq50$ & $N_{\\mathrm{ap}}$ & Median $e$ & $N_{\\mathrm e}$\\\\\\midrule"]
for P in (9, 10, 11, 12):
    for u in (uname[P], f'MT{P}', f'MD{P}', f'POD{P}'):
        sc_ = LS[u]; ee = [r['err'] for r in sc_['rows'] if r.get('err') is not None]
        rows.append(f"{P} & {shown.get(u, u)} & {sc_['tau']:.3f} & {sc_['tau_A50']:.3f} & {sc_['aper_where_full_P']} & {np.median(ee):.4f} & {len(ee)}\\\\")
    q = NU[f'SOD{P}']['rest']
    rows.append(f"{P} & SOD{P} & {q['tau']:.3f} & {q['tau_A50']:.3f} & {q['aper']} & {q['med_err']:.4f} & {q['n_err']}\\\\")
    if P < 12: rows.append("\\addlinespace")
rows += ["\\bottomrule", "\\end{tabular}"]
(TAB / 'ladder_full.tex').write_text('\n'.join(rows) + '\n')
mac('NladderHi', str(LS['U12a']['n_A50']))
for P, w in zip((9, 10, 11, 12), ('Nine', 'Ten', 'Eleven', 'Twelve')):
    mac('LadApU' + w, str(LS[uname[P]]['aper_where_full_P'])); mac('LadApPOD' + w, str(LS[f'POD{P}']['aper_where_full_P']))
assert all(LS[uname[P]]['aper_where_full_P'] > LS[f'POD{P}']['aper_where_full_P'] for P in (9, 10, 11))   # text: worse than POD at P <= 11
assert LS['U12a']['aper_where_full_P'] < LS['POD12']['aper_where_full_P']

# ---------------- second release (rest start) ----------------
order = [('12 windows (P=10)', 'accepted record s=0.1, 12 windows', '12', 'accepted'),
         ('accepted 16 windows (P=12)', 'accepted record s=0.1, 16 windows', '16', 'accepted'),
         ('24 windows (P=14)', 'accepted record s=0.1, 24 windows', '24', 'accepted'),
         ('new release s=0.0316 (P=11)', 'new release s=0.03162, 16 windows', '16', '$s=10^{-1.5}$')]
relby = {r['case']: r for r in rel}
rows = ["\\begin{tabular}{@{}llrlrrrrr@{}}", "\\toprule",
        "Release & Windows & $P$ & $(r_1,r_3,r_4,r_5)$ & Angle (deg) & $\\tau$ & $\\Delta\\tau$ MT & $\\Delta\\tau$ MD & $\\Delta\\tau$ POD\\\\\\midrule"]
dmd = []; dpod = []; angs = []; pgap = []
for vk, rk, nw, lab_ in order:
    v = var[vk]; r = relby[rk]; P = r['P']
    if P < 12: a = max(r['angles_to_U12a_deg']); astr = f"{a:.2f} (inside)"
    elif P > 12: a = float(np.degrees(np.arcsin(r['U12a_outside']))); astr = f"{a:.2f} (contains)"
    else: a = max(r['angles_to_U12a_deg']); astr = sci(a, 2)
    if P != 12: angs.append(a)
    tagname = {'12': 'Twelve', '24': 'TwentyFour'}[nw] if lab_ == 'accepted' and P != 12 else ('New' if P != 12 else None)
    if tagname: mac('RelAng' + tagname, f(a, 2))
    riv = {kk: vv for kk, vv in v.items() if isinstance(vv, dict)}
    d = {kk.rstrip('0123456789'): vv['dtau'] for kk, vv in riv.items()}
    dmd.append(d['MD']); dpod.append(d['POD'])
    pgap.append((P, r['largest_gap_below_8']['after_index']))
    rows.append(f"{lab_} & {nw} & {P} & ({','.join(map(str, r['family_ranks']))}) & {astr} & {v['tau']:.3f} & {d['MT']:+.3f} & {d['MD']:+.3f} & {d['POD']:+.3f}\\\\")
rows += ["\\bottomrule", "\\end{tabular}"]
(TAB / 'second_release.tex').write_text('\n'.join(rows) + '\n')
mac('RelAngMin', f(min(angs), 1)); mac('RelAngMax', f(max(angs), 1))
assert max(angs) < 3   # 'nested to within 3 deg'
mac('RelAccAng', sci(max(relby['accepted record s=0.1, 16 windows']['angles_to_U12a_deg']), 2))
mac('RelMDmin', f(min(dmd), 2)); mac('RelMDmax', f(max(dmd), 2))
mac('RelPODmin', f(min(dpod), 2)); mac('RelPODmax', f(max(dpod), 2))
mac('RelNgapAgree', str(sum(P == gpos for P, gpos in pgap)))

# ---------------- controls ----------------
mac('LinearProjectorError', sci(lin['linear_control']['projector_error'], 2))

lines = ["% Generated by code/export_results_U12.py from the stored results; do not edit by hand."]
lines += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in M.items()]
(ROOT / 'results_macros.tex').write_text('\n'.join(lines) + '\n')
json.dump(M, open(ROOT / 'results_macros.json', 'w'), indent=1)
print(len(M), 'macros;', 'projection residual', proj, 'gap agreement', pgap)
