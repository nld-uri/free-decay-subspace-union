"""Macros and tables for the force-direction argument (three shapes K^-1 g, g, K g; leverage map; motion share;
explicit-shape ladder; three-frequency comparison of all bases). Reads the comparator workspaces read only;
no integration. Writes arc_macros.tex, tables/arc_census.tex, tables/arc_freq.tex, tables/arc_ladder.tex.
Paper names: M9F3 = modes 1-9 + K^-1 g, g, K g (file KRY12b); M10F2 = modes 1-10 + K^-1 g, g (KRY12a);
M10U2 = modes 1-10 + e_21, e_29 (SHB12)."""
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1])); import paths as PT
import json
from pathlib import Path
import math
import numpy as np, scipy.linalg as sl

ROOT = PT.out('manuscript'); PT.out('manuscript', 'tables'); PT.out('manuscript', 'figures'); PB = PT.PB
AP = PB / 'apriori_comparator_2026-11-16'; SODD = PB / 'sod_comparator_2026-11-15'; BUN = PB / 'bundle_svd_check_2026-11-12'
S = json.load(open(AP / 'apriori_scores.json')); T = json.load(open(AP / 'apriori_transfer_scores.json'))
LOC = json.load(open(AP / 'locate_nonlinearity.json')); MS = json.load(open(AP / 'motion_share.json'))
LAD = json.load(open(AP / 'apriori_ladder.json')); INFO = json.load(open(AP / 'apriori_info.json'))
NU = json.load(open(SODD / 'new_unit_scores.json')); TS = json.load(open(SODD / 'transfer_scores.json'))
AB = np.load(AP / 'apriori_bases.npz'); L = np.load(BUN / 'ladder_bases.npz'); SB = np.load(SODD / 'sod_bases.npz')
FILE = {'Shthree': 'KRY12b', 'Shtwo': 'KRY12a', 'FP': 'LP12', 'CB': 'CB12', 'Stwo': 'MC12', 'Unit': 'SHB12', 'U': 'U12a', 'MD': 'MD12', 'POD': 'POD12', 'SOD': 'SOD12', 'MT': 'MT12'}
NAME = {'Shthree': 'M9F3', 'Shtwo': 'M10F2', 'FP': 'FP12', 'CB': 'CB12', 'Stwo': 'M10S2', 'Unit': 'M10U2', 'U': 'U12a', 'MD': 'MD12', 'POD': 'POD12', 'SOD': 'SOD12', 'MT': 'MT12'}
ORDER = ['Shthree', 'Shtwo', 'FP', 'U', 'Unit', 'MD', 'Stwo', 'CB', 'POD', 'SOD', 'MT']
FQ = {'orig': 'Orig', 'w3': 'Three', 'w2': 'Two'}
M = {}
def mac(k, v):
    assert k.isalpha() and k not in M, k
    M[k] = v
def f(x, d): return f"{x:.{d}f}"
def sci(x, d=1):
    m, e = f"{x:.{d}e}".split('e'); return f"\\ensuremath{{{m}\\times10^{{{int(e)}}}}}"
WORD = {0: 'none', 1: 'one', 2: 'two', 3: 'three', 4: 'four', 5: 'five'}

# ---- the chain, the three shapes, and the published constructions ----
n, kg = 40, 0.0176; K = (2 + kg) * np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1); w2, V = np.linalg.eigh(K)
g = np.zeros(n); g[28] = 1; e21 = np.zeros(n); e21[20] = 1; Kig = np.linalg.solve(K, g); Kg = K @ g
def res(Q, v): Q = np.linalg.qr(Q)[0]; return float(np.linalg.norm(v - Q @ (Q.T @ v)) / np.linalg.norm(v))
def span_eq(A, B): return np.degrees(sl.subspace_angles(A, B)).max() < 1e-6
assert span_eq(AB['KRY12b'], np.column_stack([V[:, :9], Kig, g, Kg]))
assert span_eq(AB['KRY12a'], np.column_stack([V[:, :10], Kig, g]))
assert span_eq(AB['SHB12'], np.column_stack([V[:, :10], e21, g]))
assert span_eq(L['MD12'], np.column_stack([V[:, :11], Kig]))            # MD12 = modes 1-11 + K^-1 g
assert span_eq(L['MT12'], V[:, :12])
# slow end of the series: K^-1 g, K^-2 g, K^-3 g fall ever further inside modes 1-9; the fast end does not
V9 = V[:, :9]; KK = [Kig, np.linalg.solve(K, Kig), np.linalg.solve(K, np.linalg.solve(K, Kig))]
rs = [res(V9, v) for v in KK]; assert rs[0] > rs[1] > rs[2] and rs[1] < 1e-2
mac('ResKinvOne', f(rs[0], 3)); mac('ResKinvTwo', sci(rs[1])); mac('ResKinvThree', sci(rs[2]))
rg9 = res(V9, g); rKg = res(np.column_stack([V9, Kig, g]), Kg)
mac('ResGnine', f(rg9, 2)); mac('ResKgFive', f(rKg, 2)); assert rg9 > 0.5 and rKg > 0.1
# shape profiles (for the text): K g is nonzero at three masses, g at one
assert np.count_nonzero(np.abs(Kg) > 1e-12) == 3 and np.count_nonzero(g) == 1
# geometry of the bases against the shapes (residual outside each basis)
ref = INFO['reference']
for k, nm in (('U', 'U12a'), ('MD', 'MD12'), ('MT', 'MT12'), ('POD', 'POD12')):
    for sh, key in (('Kinv', 'res_Kinv_g'), ('G', 'res_g'), ('KG', 'res_Kg')):
        x = ref[nm][key]; assert abs(x - res(L[nm], {'Kinv': Kig, 'G': g, 'KG': Kg}[sh])) < 1e-9
mac('UresKinv', sci(ref['U12a']['res_Kinv_g'])); mac('UresG', f(ref['U12a']['res_g'], 3)); mac('UresKG', f(ref['U12a']['res_Kg'], 3))
mac('MDresG', f(ref['MD12']['res_g'], 2)); mac('MDresGfloor', f(math.floor(ref['MD12']['res_g'] * 100) / 100, 2)); mac('MDresKG', f(ref['MD12']['res_Kg'], 2))
mac('MTresKinv', f(ref['MT12']['res_Kinv_g'], 3)); mac('PODresKinv', f(ref['POD12']['res_Kinv_g'], 3)); mac('SODresKinv', f(res(SB['SOD12'], Kig), 3))
mac('SODresG', f(res(SB['SOD12'], g), 2)); mac('PODresG', f(ref['POD12']['res_g'], 2))
# recovery for the true location against every other mass
rows = LOC['recovery_by_mass']; true = [r for r in rows if r[0] == 29][0]; oth = [r for r in rows if r[0] != 29]
best = [min(r[i] for r in oth) for i in (1, 2, 3)]
assert all(true[i] < best[i - 1] for i in (1, 2, 3))                     # true location best in all three shapes
mac('OtherResKinv', f(best[0], 3)); mac('OtherResG', f(best[1], 2)); mac('OtherResKG', f(best[2], 2))

# ---- leverage map ----
lev = {k: np.array(LOC[k]['leverage']) for k in ('U12a', 'U11a', 'U10a', 'U9b', 'MT12', 'MD12', 'POD12', 'SOD12')}
for k, Q in (('U12a', L['U12a']), ('POD12', L['POD12']), ('SOD12', SB['SOD12'])):
    Qo = np.linalg.qr(Q)[0]; assert np.allclose((Qo ** 2).sum(1), lev[k], atol=1e-10)
tag = {'U12a': 'U', 'U11a': 'Uel', 'U10a': 'Uten', 'U9b': 'Unine', 'MT12': 'MT', 'MD12': 'MD', 'POD12': 'POD', 'SOD12': 'SOD'}
for k, t in tag.items(): mac('Lev' + t, f(lev[k][28], 3))
srt = np.sort(lev['U12a'])[::-1]; assert int(np.argmax(lev['U12a'])) == 28; mac('LevUnext', f(srt[1], 3))
mac('LevUmedian', f(float(np.median(lev['U12a'])), 3))
for k, t in (('POD12', 'POD'), ('SOD12', 'SOD'), ('MT12', 'MT')):
    j = int(np.argmax(lev[k])); mac('LevMax' + t, f(lev[k][j], 3)); mac('LevMaxMass' + t, str(j + 1)); assert j != 28
assert lev['U12a'][28] > lev['U11a'][28] > lev['U10a'][28] > lev['U9b'][28]   # the peak sharpens as union directions are added
mac('LevUniform', f(12 / 40, 2))

# ---- share of the motion carried by the three shapes beyond modes 1-9 ----
d = MS['decay']; mac('ShareDecay', sci(d['in_three_vectors_beyond_modes'])); mac('ShareDecayG', sci(d['each'][1])); mac('ShareDecayKG', sci(d['each'][2]))
fs = [v['in_three_vectors_beyond_modes'] for k, v in MS.items() if k.startswith('full_')]
mac('ShareForcedMin', sci(min(fs))); mac('ShareForcedMax', sci(max(fs))); mac('ShareForcedN', str(len(fs)))
assert max(fs) < 2e-3 and d['in_three_vectors_beyond_modes'] < 2e-3          # 'about a thousandth'
mac('ShareForcedAmps', ', '.join(f"{float(k.split('_A')[1]):.0f}" for k in MS if k.startswith('full_')))

# ---- census at the original frequency ----
for k in ORDER:
    s = S[FILE[k]]; a, h = s['all'], s['held']
    if k in ('U', 'MD', 'POD', 'SOD', 'MT'):
        assert abs(a['tau'] - NU[FILE[k]]['all']['tau']) < 1e-12 and a['aper'] == NU[FILE[k]]['all']['aper']
    mac('ArcTau' + k, f(a['tau'], 3)); mac('ArcTauHeld' + k, f(h['tau'], 3)); mac('ArcSp' + k, str(a['aper']))
    mac('ArcTauLo' + k, f(s['brk']['tau_lo'], 3)); mac('ArcTauHi' + k, f(a['tau_A50'], 3))
    mac('ArcRep' + k, str(s['brk']['full_aperiodic_matched'])); mac('ArcFullPct' + k, f"{100 * a['full_matches'] / a['n']:.0f}")
    if k != 'U':
        u = s['U12a_minus_this']; mac('ArcdTau' + k, f(u['dtau'], 3)); mac('ArcR' + k, f(u['R'], 3)); mac('ArcNc' + k, str(u['Nc']))
nfa = {S[FILE[k]]['brk']['full_aperiodic'] for k in ORDER}; assert len(nfa) == 1; mac('ArcNfullAp', str(nfa.pop()))
nfp = {S[FILE[k]]['all']['n_fullP_A50'] for k in ORDER}; assert len(nfp) == 1; mac('ArcNfullP', str(nfp.pop()))
mac('ArcN', str(S['KRY12b']['all']['n'])); mac('ArcNHeld', str(S['KRY12b']['held']['n']))
tau = {k: S[FILE[k]]['all']['tau'] for k in ORDER}; sp = {k: S[FILE[k]]['all']['aper'] for k in ORDER}
assert max(tau, key=tau.get) == 'Shthree'                                       # M9F3 best at the original frequency
held = {k: S[FILE[k]]['held']['tau'] for k in ORDER}; assert max(held, key=held.get) == 'Shthree'
# the four standard bases fail alike
std = ['MT', 'MD', 'POD', 'SOD', 'CB', 'Stwo']; mac('StdSpMin', str(min(sp[k] for k in std))); mac('StdSpMax', str(max(sp[k] for k in std)))
assert min(sp[k] for k in std) >= 20
# one, two, three shapes: spurious falls, agreement rises
assert sp['MD'] > sp['Shtwo'] > sp['Shthree'] and tau['MD'] < tau['Shtwo'] < tau['Shthree']
mac('ArcFullPctStdMin', f"{min(100 * S[FILE[k]]['all']['full_matches'] / S[FILE[k]]['all']['n'] for k in std):.0f}")
mac('ArcFullPctStdMax', f"{max(100 * S[FILE[k]]['all']['full_matches'] / S[FILE[k]]['all']['n'] for k in std):.0f}")

# ---- three frequencies ----
for fq in ('w3', 'w2'):
    for k in ORDER:
        x = T[fq][FILE[k]]; z = FQ[fq]
        mac('ArcTau' + k + z, f(x['tau'], 3)); mac('ArcSp' + k + z, str(x['spur'])); mac('ArcTauLo' + k + z, f(x['tau_lo'], 3)); mac('ArcTauHi' + k + z, f(x['tau_hi'], 3))
        mac('ArcRep' + k + z, str(x['fa_matched'])); mac('ArcRomAp' + k + z, str(x['rom_ap_hi']))
        if k != 'U':
            u = x['U12a_minus_this']; mac('ArcdTau' + k + z, f(u['dtau'], 3)); mac('ArcR' + k + z, f(u['R'], 3))
        if k in ('U', 'MD', 'POD', 'SOD', 'MT'):
            assert abs(x['tau'] - TS[fq][FILE[k]]['tau']) < 1e-12 and x['spur'] == TS[fq][FILE[k]]['aper']
    mac('ArcNfullP' + FQ[fq], str(T[fq]['KRY12b']['n_hp'])); mac('ArcNfullAp' + FQ[fq], str(T[fq]['KRY12b']['n_fa']))
taus = {'orig': tau, 'w3': {k: T['w3'][FILE[k]]['tau'] for k in ORDER}, 'w2': {k: T['w2'][FILE[k]]['tau'] for k in ORDER}}
sps = {'orig': sp, 'w3': {k: T['w3'][FILE[k]]['spur'] for k in ORDER}, 'w2': {k: T['w2'][FILE[k]]['spur'] for k in ORDER}}
assert max(taus['w3'], key=taus['w3'].get) == 'Shthree' and max(taus['w2'], key=taus['w2'].get) == 'Shtwo'   # 'best at two of three'; M10F2 best at w2
srt2 = sorted(taus['w2'], key=taus['w2'].get, reverse=True); assert srt2[1] == 'Shthree'                         # M9F3 second at w2
# record-only bases: U12a best at every frequency
for fq in taus: assert taus[fq]['U'] > max(taus[fq]['POD'], taus[fq]['SOD'])
# U12a below M9F3 and below the best basis at every frequency, by at most 0.10
gapF3 = [taus[fq]['Shthree'] - taus[fq]['U'] for fq in ('orig', 'w3', 'w2')]
gapBest = [max(taus[fq].values()) - taus[fq]['U'] for fq in ('orig', 'w3', 'w2')]
assert all(0 < x <= 0.102 for x in gapBest)
for x, z in zip(gapF3, ('Orig', 'Three', 'Two')): mac('GapFthree' + z, f(x, 3))
for x, z in zip(gapBest, ('Orig', 'Three', 'Two')): mac('GapBest' + z, f(x, 3))
mac('GapBestMin', f(min(gapBest), 2)); mac('GapBestMax', f(max(gapBest), 2))
# U12a more accurate than M9F3 on common P1 records at all three frequencies
RF3 = [S['KRY12b']['U12a_minus_this']['R'], T['w3']['KRY12b']['U12a_minus_this']['R'], T['w2']['KRY12b']['U12a_minus_this']['R']]
assert all(0.8 <= r < 1 for r in RF3); mac('RFthreeMin', f(min(RF3), 2)); mac('RFthreeMax', f(max(RF3), 2))
# M9F3 spurious few at every frequency; MD12 many
assert all(sps[fq]['Shthree'] <= 5 for fq in sps) and all(sps[fq]['MD'] >= 26 for fq in sps)
# union under-produces real chaos
assert S['U12a']['brk']['full_aperiodic_matched'] < S['MD12']['brk']['full_aperiodic_matched']
assert T['w3']['U12a']['fa_matched'] < T['w3']['KRY12b']['fa_matched'] < T['w3']['MD12']['fa_matched']
# M10U2 is spurious-free at two frequencies but not at 1.03 w3
assert sps['orig']['Unit'] == 0 and sps['w2']['Unit'] == 0 and sps['w3']['Unit'] > 20
# standard bases spurious at every frequency, except POD at 1.03 w2
for k in ('MT', 'MD', 'SOD', 'CB', 'Stwo'): assert all(sps[fq][k] > 0 for fq in sps)
assert sps['w2']['POD'] == 0 and sps['orig']['POD'] > 0 and sps['w3']['POD'] > 0

# ---- explicit-shape ladder (rest history, P = 9..12) ----
for nm, key in (('Two', 'two'), ('Three', 'three')):
    for P, w in ((9, 'Nine'), (10, 'Ten'), (11, 'Eleven'), (12, 'Twelve')):
        mac('Lad' + nm + w, f(LAD[key][str(P)]['tau'], 3)); assert LAD[key][str(P)]['n'] == 49 and abs(LAD[key][str(P)]['tau'] * 49 - LAD[key][str(P)]['full']) < 1e-9
assert abs(LAD['two']['12']['tau'] - S['KRY12a']['rest']['tau']) < 1e-12 and abs(LAD['three']['12']['tau'] - S['KRY12b']['rest']['tau']) < 1e-12
assert LAD['three']['12']['tau'] > LAD['two']['12']['tau'] and LAD['three']['11']['tau'] < LAD['two']['11']['tau']
mac('OneRestRecord', f(1 / 49, 3))

# ---- the union's 84.5-deg direction is g ----
A, Bm = L['U12a'], L['MD12']; Uu, s, Vt = np.linalg.svd(A.T @ Bm); pu = A @ Uu
Qm = np.linalg.qr(Bm)[0]; gp = g - Qm @ (Qm.T @ g); gp /= np.linalg.norm(gp)
def outcos(v): vp = v - Qm @ (Qm.T @ v); return abs(float(vp @ gp)) / np.linalg.norm(vp)   # parts outside MD12
c84 = outcos(pu[:, 11]); mac('CosEightyFourG', f(c84, 3)); assert c84 > 0.95
mac('AngEightyFour', f(float(np.degrees(np.arccos(min(1, s[11])))), 1))
c40 = outcos(pu[:, 10]); mac('CosFortyG', f(c40, 2)); assert c40 < 0.2
Q2 = np.linalg.qr(np.column_stack([Bm, g]))[0]; kp = Kg - Q2 @ (Q2.T @ Kg); kp /= np.linalg.norm(kp)
v = pu[:, 10]; vp = v - Q2 @ (Q2.T @ v); c40k = abs(float(vp @ kp)) / np.linalg.norm(vp)
mac('CosFortyKG', f(c40k, 2)); mac('NormFortyOut', f(float(np.linalg.norm(vp)), 2)); assert c40k > 0.7
mac('AngForty', f(float(np.degrees(np.arccos(min(1, s[10])))), 1))
gF = [S['KRY12b']['all']['tau'] - S['U12a']['all']['tau'], T['w3']['KRY12b']['tau'] - T['w3']['U12a']['tau'], T['w2']['KRY12b']['tau'] - T['w2']['U12a']['tau']]
mac('GapFthreeMin', f(min(gF), 2)); mac('GapFthreeMax', f(max(gF), 2))

# ---- continuation and events of the explicit-shape bases ----
import pickle
AE = json.load(open(AP / 'apriori_event_scores.json')); OE = json.load(open(BUN / 'events12_scores.json'))
assert np.allclose(AE['common_main_range'], [0.1, 1131.3926267226948]) and abs(AE['common_main_range'][1] - OE['common_main_range'][1]) < 1e-6
for fk, k in (('KRY12b', 'Fthree'), ('KRY12a', 'Ftwo')):
    e = AE['units'][fk]; assert not e['gaps'] and e['coverage'][0][0] <= 0.1 + 1e-9
    for key, z in (('refined_full', ''), ('refined_common', 'Shared'), ('raw_full', 'Raw')):
        mac('EvMatch' + z + k, str(e[key]['matched'])); mac('EvUnmatched' + z + k, str(e[key]['unmatched']))
        assert e[key]['n_events_full'] == OE['units']['U12a'][key]['n_events_full']
    mac('AuditBrackets' + k, str(e['audit']['brackets'])); mac('AuditFailed' + k, str(e['audit']['failed']))
assert (AE['units']['KRY12b']['raw_full']['matched'], AE['units']['KRY12b']['raw_full']['unmatched']) == (91, 9)
assert (AE['units']['KRY12a']['raw_full']['matched'], AE['units']['KRY12a']['raw_full']['unmatched']) == (89, 18)
assert (OE['units']['MD12']['raw_full']['matched'], OE['units']['MD12']['raw_full']['unmatched']) == (68, 169)
# one, two, three shapes: more matched, fewer unmatched (refined, whole range)
seq = [OE['units']['MD12']['refined_full'], AE['units']['KRY12a']['refined_full'], AE['units']['KRY12b']['refined_full']]
assert seq[0]['matched'] < seq[1]['matched'] < seq[2]['matched'] and seq[0]['unmatched'] > seq[1]['unmatched'] > seq[2]['unmatched']
# M9F3 matches more and leaves fewer unmatched than U12a (refined and raw)
for key in ('refined_full', 'raw_full', 'refined_common'):
    assert AE['units']['KRY12b'][key]['matched'] > OE['units']['U12a'][key]['matched'] and AE['units']['KRY12b'][key]['unmatched'] < OE['units']['U12a'][key]['unmatched']
# stable period-one existence on the grid of the stability comparison
STC = json.load(open(SODD / 'stability_compare.json')); lo, hi, ng = STC['grid']; grid = np.geomspace(lo, hi, int(ng))
def stable_exists(brs):
    st = np.zeros(len(grid), bool); ex = np.zeros(len(grid), bool)
    for b in brs:
        A_ = np.asarray(b['A'], float); s_ = np.asarray(b['stable'], bool)
        l_, h_ = np.minimum(A_[:-1], A_[1:]), np.maximum(A_[:-1], A_[1:])
        for i in range(len(l_)):
            m = (grid >= l_[i]) & (grid <= h_[i]); ex |= m
            if s_[i] and s_[i + 1]: st |= m
    return ex, st
CP = AP / 'shadow_apriori/results/continuation'
_, stF = stable_exists(pickle.load(open(BUN / 'shadow_study/results/continuation/FULL/continuation.pkl', 'rb'))['branches'])
assert abs(stF.mean() - STC['full_stable_fraction']) < 1e-12
_, stF2 = stable_exists(pickle.load(open(CP / 'FULL/continuation.pkl', 'rb'))['branches']); assert np.array_equal(stF, stF2)
for fk, k in (('KRY12b', 'Fthree'), ('KRY12a', 'Ftwo')):
    ex, st = stable_exists(pickle.load(open(CP / fk / 'continuation.pkl', 'rb'))['branches']); assert ex.all()
    agree = float(((st & stF) | (~st & ~stF)).mean()); mac('StabAgree' + k, f(agree, 3)); mac('StabMiss' + k, str(int((stF & ~st).sum())))
assert float(M['StabAgreeFthree']) > STC['units']['U12a']['agree']
# FP12, CB12, M10S2: continuation, events and stable period-one agreement
for fk, k in (('LP12', 'FP'), ('CB12', 'CB'), ('MC12', 'Stwo')):
    e = AE['units'][fk]; assert not e['gaps'] and e['coverage'][0][0] <= 0.1 + 1e-9
    for key, z in (('refined_full', ''), ('refined_common', 'Shared'), ('raw_full', 'Raw')):
        mac('EvMatch' + z + k, str(e[key]['matched'])); mac('EvUnmatched' + z + k, str(e[key]['unmatched']))
        assert e[key]['n_events_full'] == OE['units']['U12a'][key]['n_events_full']
    mac('AuditBrackets' + k, str(e['audit']['brackets'])); mac('AuditFailed' + k, str(e['audit']['failed']))
    ex, st = stable_exists(pickle.load(open(CP / fk / 'continuation.pkl', 'rb'))['branches']); assert ex.all()
    agree = float(((st & stF) | (~st & ~stF)).mean()); mac('StabAgree' + k, f(agree, 3)); mac('StabMiss' + k, str(int((stF & ~st).sum())))
RF = {u: OE['units'][u]['refined_full'] for u in ('U12a', 'MD12', 'POD12', 'MT12')}; RF['SOD12'] = json.load(open(SODD / 'events12_scores.json'))['units']['SOD12']['refined_full']
RF.update({u: AE['units'][fk]['refined_full'] for u, fk in (('M9F3', 'KRY12b'), ('M10F2', 'KRY12a'), ('FP12', 'LP12'), ('CB12', 'CB12'), ('M10S2', 'MC12'))})
# FP12 matches more than U12a, with more unmatched
assert RF['FP12']['matched'] > RF['U12a']['matched'] and RF['FP12']['unmatched'] > RF['U12a']['unmatched']
# the two reductions for local elements have the fewest matches after POD12, SOD12, MT12, and fewer than MD12
srt = sorted(RF, key=lambda u: RF[u]['matched']); assert set(srt[:3]) == {'POD12', 'SOD12', 'MT12'} and set(srt[3:5]) == {'CB12', 'M10S2'}
assert RF['MD12']['matched'] > max(RF['CB12']['matched'], RF['M10S2']['matched'])
assert sorted(RF, key=lambda u: -RF[u]['unmatched'])[:2] == ['MD12', 'CB12']
mac('AuditBracketsAll', str(sum(AE['units'][u]['audit']['brackets'] for u in ('KRY12b', 'KRY12a', 'LP12', 'CB12', 'MC12'))))
mac('AuditFailedAll', str(sum(AE['units'][u]['audit']['failed'] for u in ('KRY12b', 'KRY12a', 'LP12', 'CB12', 'MC12'))))
assert M['AuditFailedFthree'] == '0' and M['AuditFailedFtwo'] == '0'   # supplement: 'with no failed correction in either case'
# ---- the two limiting linear systems: free chain and chain pinned at the spring ----
I3 = json.load(open(AP / 'apriori_info3.json')); B3 = np.load(AP / 'apriori_bases3.npz'); FR = json.load(open(AP / 'force_representation.json'))
keep = [i for i in range(n) if i != 28]; wp2, Vp = np.linalg.eigh(K[np.ix_(keep, keep)]); Pm = np.zeros((n, n - 1)); Pm[keep, :] = Vp
# POD12 and SOD12 hold the pinned limit, not the free one
for k, Q in (('POD', L['POD12']), ('SOD', SB['SOD12'])):
    rp = [res(Q, Pm[:, j]) for j in range(5)]; rf = [res(Q, V[:, j]) for j in range(6)]
    mac('PinFive' + k, f(max(rp), 4)); mac('FreeSixMin' + k, f(min(rf), 3)); mac('FreeSixMax' + k, f(max(rf), 3)); mac('FreeSeven' + k, f(res(Q, V[:, 6]), 3))
    assert max(rp) < 0.002 and min(rf) > 5 * max(rp) and res(Q, V[:, 6]) > max(rf)
for k in range(11):   # a pinned mode is the response to a force of direction g at its own frequency
    r = np.linalg.solve(K - wp2[k] * np.eye(n), g); r /= np.linalg.norm(r)
    assert min(np.linalg.norm(r - Pm[:, k]), np.linalg.norm(r + Pm[:, k])) < 1e-8
    x = np.linalg.solve(K - wp2[k] * np.eye(n), g); assert abs(x[28]) < 1e-8 * np.abs(x).max()   # g'(K - w_p^2 I)^-1 g = 0 (g transposed): antiresonance of the driving-point receptance
assert span_eq(B3['LP12'], np.column_stack([V[:, :6], Pm[:, :6]])) and span_eq(B3['CB12'], np.column_stack([Kig, Pm[:, :11]]))
Qu = np.linalg.qr(L['U12a'])[0]
rl = [res(Qu, V[:, k]) for k in range(14)]; rp = [res(Qu, Pm[:, k]) for k in range(11)]
assert max(rl[:7]) < 1e-3 and max(rp[:7]) < 1e-3 and rl[7] < 1e-2 and rp[7] > 1e-2
assert np.allclose(rl, I3['linear_modes_outside_U12a'], atol=1e-6) and np.allclose(rp, I3['pinned_modes_outside']['U12a'], atol=1e-6)
mac('NmodesHeld', 'seven'); mac('ResModesHeldMax', f(max(max(rl[:7]), max(rp[:7])), 4))
ang = np.sort(np.degrees(sl.subspace_angles(B3['LP12'], L['U12a'])))
assert np.allclose(ang[-4:], I3['LP12']['angles_to_U12a'], atol=1e-3) and ang[-2] <= 0.025 and 5 < ang[-1] < 15
mac('FPangMax', f(ang[-1], 1)); mac('FPangNext', f(ang[-2], 2))
for k, nm in (('FP', 'LP12'), ('CB', 'CB12')):
    x = I3[nm]; mac('Lev' + k, f(x['leverage_29'], 3)); mac(k + 'resG', f(x['resid']['g'], 2)); mac(k + 'resKG', f(x['resid']['K g'], 2))
    assert abs(x['leverage_29'] - (np.linalg.qr(B3[nm])[0][28] ** 2).sum()) < 1e-9
assert I3['CB12']['resid']['K^-1 g'] < 1e-12                                  # CB12 holds the static shape exactly
mac('PinnedFreqOne', f(np.sqrt(wp2[0]), 4)); mac('LinFreqOne', f(np.sqrt(w2[0]), 4))
# rms map of the decay record: the spring mass barely moves at large amplitude
DR = np.load(PT.FREEDECAY / 'rin_S5.npz'); Xd = DR['disp']; nw = 16
assert Xd.shape[1] == n
win = np.array_split(np.arange(len(Xd)), nw); rr = []
for w in win:
    rms = np.sqrt((Xd[w] ** 2).mean(0)); rr.append(rms[28] / np.median(rms))
rr = np.array(rr); mac('RmsFirst', f(rr[0], 3)); mac('RmsLast', f(rr[-1], 3)); assert rr[0] < 0.02 and rr[-1] > 0.15 and rr[-1] > 10 * rr[0]
mac('RmsMonotone', 'yes' if np.all(np.diff(rr) > 0) else 'no')
rmsall = np.sqrt((Xd ** 2).mean(0)); assert int(np.argmin(rmsall[1:-1])) + 1 == 28   # lowest interior rms at mass 29
mac('RmsAllRel', f(rmsall[28] / np.median(rmsall), 3))
# POD12 and SOD12 mark the spring as their lowest interior leverage
for k, t in (('POD12', 'POD'), ('SOD12', 'SOD')):
    lv = lev[k][1:-1]; o = np.argsort(lv); assert o[0] + 1 == 28
    mac('LevNextLow' + t, f(lv[o[1]], 3))
# census, two-limit bases (tie with U12a at every frequency; gap to M9F3)
for fq, z in (('orig', 'Orig'), ('w3', 'Three'), ('w2', 'Two')):
    u = S['LP12']['U12a_minus_this'] if fq == 'orig' else T[fq]['LP12']['U12a_minus_this']
    assert abs(u['dtau']) <= 0.05 and 0.8 <= u['R'] <= 1.25
    mac('FPdTau' + z, f(u['dtau'], 3)); mac('FPR' + z, f(u['R'], 3))
gFP = [taus[fq]['Shthree'] - taus[fq]['FP'] for fq in ('orig', 'w3', 'w2')]
mac('GapFPMin', f(min(gFP), 2)); mac('GapFPMax', f(max(gFP), 2)); assert all(x > 0.05 for x in gFP)
# hybrid counterexample and the leverage-spurious relation over the 14 bases
rows14 = FR['rows']; assert FR['n'] == 15 == len(rows14)
hy = {r['unit']: r for r in rows14 if r['unit'] in ('Um40', 'MDu84')}
hl, hk = min(r['leverage_g'] for r in hy.values()), max(r['res_Kg'] for r in hy.values())
mac('HybLevMin', f(math.floor(hl * 1000) / 1000, 3)); mac('HybResKGmax', f(math.ceil(hk * 100) / 100, 2))
assert float(M['HybLevMin']) <= hl and float(M['HybResKGmax']) >= hk
mac('HybResG', f(max(r['res_g'] for r in hy.values()), 3)) if all('res_g' in r for r in hy.values()) else None
mac('HybSpA', str(hy['Um40']['spurious'])); mac('HybSpB', str(hy['MDu84']['spurious']))
assert all(r['spurious'] > 3 * S['U12a']['all']['aper'] - 1 for r in hy.values()) and all(r['res_Kg'] < ref['U12a']['res_Kg'] for r in hy.values())
lowsp = [r for r in rows14 if r['spurious'] <= 13]; lowlev = [r for r in rows14 if r['leverage_g'] < 0.82]
ll = min(r['leverage_g'] for r in lowsp); mac('LevMinLowSp', f(math.floor(ll * 1000) / 1000, 3)); assert float(M['LevMinLowSp']) <= ll
mac('SpMinLowLev', str(min(r['spurious'] for r in lowlev))); assert min(r['spurious'] for r in lowlev) >= 23
mac('SpearmanLev', f(FR['spearman_leverage_vs_spurious'], 2)); mac('NforceBases', str(FR['n']))
# the two a priori reductions for local elements are the worst at the original frequency
assert sorted(sp, key=sp.get, reverse=True)[:2] == ['Stwo', 'CB'] and all(sps[fq]['CB'] > 40 for fq in sps)
# M10S2 at 1.03 w2: again the most accurate, but four bases have more spurious records; at 1.03 w3 not more accurate than U12a, CB12 more spurious
def p1err_t(rows): return {(r['j'], r['ic']): r['err'] for r in rows if r['full'] == 'P1' and r['score'] == 1 and r.get('err') is not None}
def pair_t(ra, rb):
    a, b = p1err_t(ra), p1err_t(rb); c = sorted(set(a) & set(b)); return np.median([a[k] for k in c]) / np.median([b[k] for k in c])
assert all(pair_t(T['w2'][FILE[k]]['rows'], T['w2']['MC12']['rows']) > 1 for k in ORDER if k != 'Stwo')
assert {k for k in ORDER if sps['w2'][k] > sps['w2']['Stwo']} == {'MT', 'CB', 'SOD', 'MD'}
assert T['w3']['MC12']['U12a_minus_this']['R'] < 1 and sps['w3']['CB'] > sps['w3']['Stwo']
# M030: spurious in 20 or more records at every frequency
assert {k for k in ORDER if all(sps[fq][k] >= 20 for fq in sps)} == {'MD', 'Stwo', 'CB', 'SOD', 'MT'}
assert sum(sps[fq]['POD'] > 0 for fq in sps) == 2
# shares of g and K g taken alone beyond modes 1-9 (the decay record of the identification)
Dd = np.load(PT.FREEDECAY / 'rin_S5.npz')['disp']; V9 = V[:, :9]; tot = (Dd ** 2).sum()
def alone(v): u = v - V9 @ (V9.T @ v); u /= np.linalg.norm(u); return float(((Dd @ u) ** 2).sum() / tot)
mac('ShareAloneG', sci(alone(g))); mac('ShareAloneKG', sci(alone(K @ g)))
assert alone(g) > 10 * MS['decay']['each'][1] and alone(K @ g) > 10 * MS['decay']['each'][2]
# under-production of real chaos: the residual of K g does not order the two-limit and explicit bases
frk = {r['unit']: r['res_Kg'] for r in rows14}; mac('ShtworesKG', f(frk['KRY12a'], 3))
assert abs(frk['LP12'] - float(M['FPresKG'])) < 0.005 and abs(frk['U12a'] - float(M['UresKG'])) < 0.0005
assert frk['LP12'] < frk['U12a'] and S['LP12']['brk']['full_aperiodic_matched'] < S['U12a']['brk']['full_aperiodic_matched']
# ---- distributed-nonlinearity probe (stopped by its rule) ----
PRB = PB / 'distributed_probe_2026-11-17'
for v in ('FPU', 'FND'):
    pj = json.load(open(PRB / f'probe_{v}.json')); u = pj['units']; u = __import__('ast').literal_eval(u) if isinstance(u, str) else u
    m = u['MT12']; assert m['n_full_periodic_hi'] == 0 and m['full_aperiodic_hi'] == m['n_hi']; mac('ProbePer' + v.capitalize(), str(m['n_full_periodic_hi']))
    mac('Probe' + v.capitalize() + 'N', str(m['n_hi']))
    ft = list(pj['full_types'].values()); assert len(ft) == 51; mac('ProbeAllPer' + v.capitalize(), str(sum(t.startswith('P') and t[1:].isdigit() for t in ft)))
assert M['ProbeFpuN'] == M['ProbeFndN']
# CH counts of the five standard bases
for k in ('MT', 'MD', 'POD', 'SOD', 'CB', 'Stwo'): mac('ArcCh' + k, str(S[FILE[k]]['all']['ch']))
assert min(tau[k] for k in std) == tau['MT'] and max(tau[k] for k in std) == tau['MD']
# supplement tables: modes outside each basis; 14-basis force-representation table
bases_r = [('U12a', 'U12a'), ('M9F3', 'M9F3'), ('M10F2', 'M10F2'), ('MD12', 'MD12'), ('MT12', 'MT12'), ('POD12', 'POD12')]
t = [r"\begin{tabular}{@{}l" + "r" * 11 + r"@{}}", r"\toprule", r"Basis & " + " & ".join(str(k) for k in range(1, 12)) + r"\\\midrule"]
for nm, key in bases_r:
    t.append(nm + " & " + " & ".join(f"{x:.3f}" for x in I3['pinned_modes_outside'][key]) + r"\\")
t.append(r"\midrule"); t.append(r"U12a, linear modes & " + " & ".join(f"{x:.3f}" for x in I3['linear_modes_outside_U12a'][:11]) + r"\\")
t += [r"\bottomrule", r"\end{tabular}"]; (ROOT / 'tables' / 'pinned_residuals.tex').write_text('\n'.join(t) + '\n')
PN = {'KRY12a': 'M10F2', 'SHB12': 'M10U2', 'KRY12b': 'M9F3', 'LP12': 'FP12', 'U12a': 'U12a', 'Um40': r'U12a, 40.5$^\circ$ vector of MD12',
      'MDu84': r'MD12, 84.5$^\circ$ vector of U12a', 'Um84': r'U12a, 84.5$^\circ$ vector of MD12', 'MDu40': r'MD12, 40.5$^\circ$ vector of U12a',
      'MD12': 'MD12', 'CB12': 'CB12', 'MC12': 'M10S2', 'MT12': 'MT12', 'SOD12': 'SOD12', 'POD12': 'POD12'}
t = [r"\begin{tabular}{@{}lrrrrr@{}}", r"\toprule", r"Basis & Leverage, mass 29 & Residual $\bK^{-1}\bg$ & Residual $\bK\bg$ & $\tau$ & Spurious ap.\\\midrule"]
def sc(x): return '$<10^{-6}$' if x < 1e-6 else f"{x:.3f}"
for r in rows14:
    t.append(f"{PN[r['unit']]} & {r['leverage_g']:.3f} & {sc(r['res_Kinv_g'])} & {sc(r['res_Kg'])} & {r['tau']:.3f} & {r['spurious']} of {r['n_fullP']}\\\\")
t += [r"\bottomrule", r"\end{tabular}"]; (ROOT / 'tables' / 'force_representation.tex').write_text('\n'.join(t) + '\n')
# ---- M10S2: the static augmentation of both inputs (Milman and Chu) ----
B2 = np.load(AP / 'apriori_bases2.npz'); Qs = np.linalg.qr(B2['MC12'])[0]
assert span_eq(B2['MC12'], np.column_stack([V[:, :10], Kig, np.linalg.solve(K, e21)]))
mac('LevStwo', f(float((Qs[28] ** 2).sum()), 3)); mac('StworesG', f(res(Qs, g), 3))
def p1err(rows): return {(r['j'], r['ic']): r['err'] for r in rows if r['full'] == 'P1' and r['score'] == 1 and r.get('err') is not None}
def pair(ra, rb):
    a, b = p1err(ra), p1err(rb); c = sorted(set(a) & set(b)); ma, mb = np.median([a[k] for k in c]), np.median([b[k] for k in c]); return ma, mb, len(c)
ma, mb, nc = pair(S['U12a']['rows'], S['MC12']['rows']); assert abs(ma / mb - S['MC12']['U12a_minus_this']['R']) < 1e-9 and nc == S['MC12']['U12a_minus_this']['Nc']
mac('StwoRU', f(ma / mb, 2)); mac('StwoErrU', f(ma, 4)); mac('StwoErr', f(mb, 4)); mac('StwoNc', str(nc))
for fq, z in (('w3', 'Three'), ('w2', 'Two')): mac('StwoRU' + z, f(T[fq]['MC12']['U12a_minus_this']['R'], 2))
assert S['MC12']['U12a_minus_this']['R'] >= 2 and T['w2']['MC12']['U12a_minus_this']['R'] >= 2 and T['w3']['MC12']['U12a_minus_this']['R'] < 2   # loss for U12a in accuracy at two frequencies
rr4 = [pair(S[u]['rows'], S['MC12']['rows']) for u in ('MD12', 'KRY12b', 'KRY12a', 'MT12')]; q = [a / b for a, b, _ in rr4] + [ma / mb]
mac('StwoRMin', f(min(q), 1)); mac('StwoRMax', f(max(q), 1)); assert 3.5 < min(q) and max(q) < 5.5
allR = [pair(S[FILE[k]]['rows'], S['MC12']['rows']) for k in ORDER if k != 'Stwo']; assert all(a / b > 1 for a, b, _ in allR)   # most accurate basis at 2.05 w1
assert max(sp, key=sp.get) == 'Stwo'                                                                                    # and the most spurious
dl = {P: LAD['three'][str(P)]['full'] - LAD['two'][str(P)]['full'] for P in (9, 10, 11, 12)}
assert dl[12] > 0 and dl[10] > 0 and dl[9] < 0 and dl[11] < 0 and dl[12] > dl[10]
for P, w in ((9, 'Nine'), (10, 'Ten'), (11, 'Eleven'), (12, 'Twelve')): mac('LadRec' + w, str(abs(dl[P])))
# ---- further statements used in the text ----
rg = {k: res(Q, g) for k, Q in (('MT', L['MT12']), ('MD', L['MD12']), ('POD', L['POD12']), ('SOD', SB['SOD12']), ('CB', B3['CB12']), ('Stwo', np.load(AP / 'apriori_bases2.npz')['MC12']))}
assert min(rg, key=rg.get) == 'MD' and f(rg['MD'], 2) == M['MDresG'] and min(rg.values()) >= float(M['MDresGfloor'])                      # 'none holds g better than MD12 does'
assert S['KRY12b']['brk']['full_aperiodic_matched'] == S['MD12']['brk']['full_aperiodic_matched']   # 'as many as MD12'
assert S['KRY12b']['brk']['full_aperiodic_matched'] > S['KRY12b']['brk']['full_aperiodic'] / 2 and T['w3']['KRY12b']['fa_matched'] > T['w3']['KRY12b']['n_fa'] / 2   # 'most of the real ones'
allm = {u: OE['units'][u]['refined_full']['matched'] for u in ('U12a', 'MT12', 'MD12', 'POD12')}
allm['SOD12'] = json.load(open(SODD / 'events12_scores.json'))['units']['SOD12']['refined_full']['matched']; allm['M10F2'] = AE['units']['KRY12a']['refined_full']['matched']
assert AE['units']['KRY12b']['refined_full']['matched'] > max(allm.values())                # 'more than any other basis'
sh = [AE['units']['KRY12b']['refined_common']['matched'], AE['units']['KRY12a']['refined_common']['matched'], OE['units']['U12a']['refined_common']['matched'], OE['units']['MD12']['refined_common']['matched']]
assert sh == sorted(sh, reverse=True) and len(set(sh)) == 4                                # 'the order is the same' on the shared range
assert T['w3']['KRY12a']['fa_matched'] < T['w3']['KRY12b']['fa_matched'] and T['w3']['U12a']['fa_matched'] < T['w3']['KRY12a']['fa_matched']
# ---- tables ----
def row(k, cells): return f"{NAME[k]} & " + ' & '.join(cells) + r"\\"
# Amplitude counts beside record counts. Spurious rule of the census writers: A >= 50, full model
# periodic (any period), reduced CH, QP or UND; record counts are asserted against the stored 'aper'/'spur',
# amplitude counts against part1_macros.tex (export_part1_counts_U12.py) when that file exists.
PERIODIC = lambda t: t.startswith('P') and t[1:].isdigit()
def spamp(rows, n_rec):
    sp = [r for r in rows if r['A'] >= 50 and PERIODIC(r['full']) and r['red'] in ('CH', 'QP', 'UND')]
    assert len(sp) == n_rec, (len(sp), n_rec)
    return len({r['j'] for r in sp})
def nampP(rows): return len({r['j'] for r in rows if r['A'] >= 50 and PERIODIC(r['full'])})
NA = {'orig': nampP(S['KRY12b']['rows']), 'w3': nampP(T['w3']['KRY12b']['rows']), 'w2': nampP(T['w2']['KRY12b']['rows'])}
for k in ORDER:
    assert nampP(S[FILE[k]]['rows']) == NA['orig'] and all(nampP(T[fq][FILE[k]]['rows']) == NA[fq] for fq in ('w3', 'w2'))
AMP = {k: {'orig': spamp(S[FILE[k]]['rows'], S[FILE[k]]['all']['aper']),
           'w3': spamp(T['w3'][FILE[k]]['rows'], T['w3'][FILE[k]]['spur']),
           'w2': spamp(T['w2'][FILE[k]]['rows'], T['w2'][FILE[k]]['spur'])} for k in ORDER}
_p1 = ROOT / 'part1_macros.tex'
if _p1.exists():
    import re as _re
    P1 = dict(_re.findall(r'\\newcommand\{\\(\w+)\}\{([^}]*)\}', _p1.read_text()))
    _MN = {'Shthree': 'MNineFThree', 'Shtwo': 'MTenFTwo', 'FP': 'FPTwelve', 'U': 'UTwelveA', 'Unit': 'MTenUTwo', 'MD': 'MDTwelve',
           'Stwo': 'MTenSTwo', 'CB': 'CBTwelve', 'POD': 'PODTwelve', 'SOD': 'SODTwelve', 'MT': 'MTTwelve'}
    assert (int(P1['AmpNfullP']), int(P1['AmpNfullPThree']), int(P1['AmpNfullPTwo'])) == (NA['orig'], NA['w3'], NA['w2'])
    for k in ORDER:
        assert int(P1['AmpSp' + _MN[k]]) == AMP[k]['orig'], k
        for fq, z in (('w3', 'Three'), ('w2', 'Two')):
            if 'AmpSp' + _MN[k] + z in P1:
                assert int(P1['AmpSp' + _MN[k] + z]) == AMP[k][fq], (k, fq)
t = [r"\begin{tabular}{@{}lrrrrrrr@{}}", r"\toprule",
     r"Basis & $\tau$ & $\tau$, held-out & $\tau$, $A<50$ & $\tau$, $A\geq50$ & Spurious ap. & Ampl. & Real ap. reproduced\\\midrule"]
for k in ORDER:
    s = S[FILE[k]]
    t.append(row(k, [f"{s['all']['tau']:.3f}", f"{s['held']['tau']:.3f}", f"{s['brk']['tau_lo']:.3f}", f"{s['all']['tau_A50']:.3f}",
                     f"{s['all']['aper']} of {s['all']['n_fullP_A50']}", f"{AMP[k]['orig']} of {NA['orig']}",
                     f"{s['brk']['full_aperiodic_matched']} of {s['brk']['full_aperiodic']}"]))
t += [r"\bottomrule", r"\end{tabular}"]; (ROOT / 'tables' / 'arc_census.tex').write_text('\n'.join(t) + '\n')
t = [r"\begin{tabular}{@{}lrrrrrrrrrrr@{}}", r"\toprule",
     r"& \multicolumn{3}{c}{$\tau$} & \multicolumn{3}{c}{Spurious ap.} & \multicolumn{3}{c}{Amplitudes} & \multicolumn{2}{c}{Real ap.}\\",
     r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}\cmidrule(lr){11-12}",
     f"Basis & $2.05\\,\\omega_1$ & $1.03\\,\\omega_3$ & $1.03\\,\\omega_2$ & of {S['KRY12b']['all']['n_fullP_A50']} & of {T['w3']['KRY12b']['n_hp']} & of {T['w2']['KRY12b']['n_hp']} & of {NA['orig']} & of {NA['w3']} & of {NA['w2']} & of {S['KRY12b']['brk']['full_aperiodic']} & of {T['w3']['KRY12b']['n_fa']}" + r"\\\midrule"]
for k in ORDER:
    s = S[FILE[k]]; a3 = T['w3'][FILE[k]]; a2 = T['w2'][FILE[k]]
    t.append(row(k, [f"{s['all']['tau']:.3f}", f"{a3['tau']:.3f}", f"{a2['tau']:.3f}", str(s['all']['aper']), str(a3['spur']), str(a2['spur']),
                     str(AMP[k]['orig']), str(AMP[k]['w3']), str(AMP[k]['w2']),
                     str(s['brk']['full_aperiodic_matched']), str(a3['fa_matched'])]))
t += [r"\bottomrule", r"\end{tabular}"]; (ROOT / 'tables' / 'arc_freq.tex').write_text('\n'.join(t) + '\n')
t = [r"\begin{tabular}{@{}lrrrr@{}}", r"\toprule", r"Basis & $P=9$ & $P=10$ & $P=11$ & $P=12$\\\midrule",
     r"Modes $1$ to $P-2$, $\bK^{-1}\bg$, $\bg$ & " + ' & '.join(f"{LAD['two'][str(P)]['tau']:.3f}" for P in (9, 10, 11, 12)) + r"\\",
     r"Modes $1$ to $P-3$, $\bK^{-1}\bg$, $\bg$, $\bK\bg$ & " + ' & '.join(f"{LAD['three'][str(P)]['tau']:.3f}" for P in (9, 10, 11, 12)) + r"\\",
     r"\bottomrule", r"\end{tabular}"]
(ROOT / 'tables' / 'arc_ladder.tex').write_text('\n'.join(t) + '\n')

lines = ["% Generated by code/export_arc_U12.py from apriori_comparator_2026-11-16 and earlier comparator files; do not edit by hand."]
lines += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in M.items()]
(ROOT / 'arc_macros.tex').write_text('\n'.join(lines) + '\n')
json.dump(M, open(ROOT / 'arc_macros.json', 'w'), indent=1)
print(len(M), 'arc macros')
