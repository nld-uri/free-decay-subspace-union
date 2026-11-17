"""Macros and tables for the forcing-frequency transfer test of the fixed P = 12 bases, from the comparator
workspace sod_comparator_2026-11-15 (read only, no integration). Writes transfer_macros.tex, tables/transfer.tex
(main text), tables/transfer_probe.tex and tables/transfer_hist.tex (supplement)."""
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1])); import paths as PT
import json, hashlib, pickle, glob
from pathlib import Path
import numpy as np

ROOT = PT.out('manuscript'); PT.out('manuscript', 'tables'); PT.out('manuscript', 'figures'); PB = PT.PB; SODD = PB / 'sod_comparator_2026-11-15'
P = json.load(open(SODD / 'transfer_protocol.json')); T = json.load(open(SODD / 'transfer_scores.json'))
B = json.load(open(SODD / 'response_class_breakdown.json')); NU = json.load(open(SODD / 'new_unit_scores.json'))
proto = json.load(open(PB / 'fix_exploration_2026-11-10/full_revised_study/protocol.json')); GRID = np.array(proto['grid'])
UN = ['U12a', 'MT12', 'MD12', 'POD12', 'SOD12']; ALT = UN[1:]
KEY = {'U12a': 'U', 'MT12': 'MT', 'MD12': 'MD', 'POD12': 'POD', 'SOD12': 'SOD'}
FQ = {'w3': 'Three', 'w2': 'Two', 'original': 'Orig'}
M = {}
def mac(k, v):
    assert k.isalpha(), k
    M[k] = v
def f(x, d): return f"{x:.{d}f}"
WORD = {0: 'none', 1: 'one', 2: 'two', 3: 'three', 4: 'four', 5: 'five'}

# ---- protocol: hash, frequencies ----
h = hashlib.sha256(open(SODD / 'transfer_protocol.json', 'rb').read()).hexdigest()
assert h == (SODD / 'transfer_protocol.sha256').read_text().split()[0]
mac('TrHash', h[:16]); mac('TrHashFull', h)
lin = np.array(P['linear_frequencies']); Om0 = P['original_frequency']
assert abs(Om0 - proto['Om']) < 1e-12
for tag, m in (('w3', 2), ('w2', 1)):
    Om = P['frequencies'][tag]; assert abs(Om / lin[m] - 1.03) < 1e-9
    mac('TrOm' + FQ[tag], f(Om, 5))
assert P['grid'].startswith('the 51 amplitudes') and len(GRID) == 51

# ---- recompute the breakdown from the rows and check the stored file ----
isper = lambda t: t.startswith('P') and t[1:].isdigit()
def brk(rows):
    sc = [r for r in rows if r['score'] is not None]; lo = [r for r in sc if r['A'] < 50]; hi = [r for r in sc if r['A'] >= 50]
    hp = [r for r in hi if isper(r['full'])]; fa = [r for r in sc if r['full'] in ('CH', 'QP')]
    return dict(tau=np.mean([r['score'] for r in sc]), tau_lo=np.mean([r['score'] for r in lo]), tau_hi=np.mean([r['score'] for r in hi]),
                n=len(sc), n_hi=len(hi), n_hi_periodic=len(hp), full_aperiodic=len(fa), full_aperiodic_matched=sum(r['score'] == 1 for r in fa),
                rom_aperiodic_hi=sum(r['red'] in ('CH', 'QP', 'UND') for r in hi), spurious_aperiodic_hi=sum(r['red'] in ('CH', 'QP', 'UND') for r in hp))
R = {'original': {u: brk(NU[u]['rows']) for u in UN}, 'w3': {u: brk(T['w3'][u]['rows']) for u in UN}, 'w2': {u: brk(T['w2'][u]['rows']) for u in UN}}
for fq in R:
    for u in UN:
        for k in ('tau_lo', 'tau_hi', 'n_hi_periodic', 'full_aperiodic', 'full_aperiodic_matched', 'rom_aperiodic_hi', 'spurious_aperiodic_hi'):
            assert abs(R[fq][u][k] - B[fq][u][k]) < 1e-12, (fq, u, k)
        if fq != 'original':
            assert abs(R[fq][u]['tau'] - T[fq][u]['tau']) < 1e-12 and R[fq][u]['spurious_aperiodic_hi'] == T[fq][u]['aper']
        else:
            assert abs(R[fq][u]['tau'] - NU[u]['all']['tau']) < 1e-12 and R[fq][u]['spurious_aperiodic_hi'] == NU[u]['all']['aper']
for fq in R:
    nfp = {R[fq][u]['n_hi_periodic'] for u in UN}; nfa = {R[fq][u]['full_aperiodic'] for u in UN}; nh = {R[fq][u]['n_hi'] for u in UN}
    ns = {R[fq][u]['n'] for u in UN}
    assert len(nfp) == len(nfa) == len(nh) == len(ns) == 1
    mac('TrNfullP' + FQ[fq], str(nfp.pop())); mac('TrNfullAp' + FQ[fq], str(nfa.pop())); mac('TrNhi' + FQ[fq], str(nh.pop())); mac('TrN' + FQ[fq], str(ns.pop()))
    for u in UN:
        x = R[fq][u]; k = KEY[u] + FQ[fq]
        mac('TrTau' + k, f(x['tau'], 4)); mac('TrTauLo' + k, f(x['tau_lo'], 3)); mac('TrTauHi' + k, f(x['tau_hi'], 3))
        mac('TrSp' + k, str(x['spurious_aperiodic_hi'])); mac('TrRep' + k, str(x['full_aperiodic_matched'])); mac('TrRomAp' + k, str(x['rom_aperiodic_hi']))
# full-model types at the transfer frequencies
for tag in ('w3', 'w2'):
    ft = T[tag]['full_types']; assert sum(ft.values()) == 255
    mac('TrFullTypes' + FQ[tag], ', '.join(f"{v} {k}" for k, v in sorted(ft.items(), key=lambda kv: -kv[1])))
assert T['w2']['full_types'].get('CH', 0) == 0 and T['w2']['full_types'].get('QP', 0) == 0 and R['w2']['U12a']['full_aperiodic'] == 0
mac('TrFullChThree', str(T['w3']['full_types']['CH'])); assert R['w3']['U12a']['full_aperiodic'] == T['w3']['full_types']['CH']
mac('TrFullApHiOrig', str(B['original']['U12a']['full_aperiodic_hi']))

# ---- pairwise comparisons ----
for tag in ('w3', 'w2'):
    for u in ALT:
        p = T[tag]['pair_' + u]; k = KEY[u] + FQ[tag]
        assert abs(p['dtau'] - (T[tag]['U12a']['tau'] - T[tag][u]['tau'])) < 1e-12
        mac('TrdTau' + k, f(p['dtau'], 3)); mac('TrR' + k, f(p['R'], 3)); mac('TrNc' + k, str(p['Nc']))
d3 = [T['w3']['pair_' + u]['dtau'] for u in ALT]
assert all(d >= 0.10 for d in d3) and all(T['w3']['pair_' + u]['band'] == 'WIN' for u in ALT)        # 'wins against all four'
mac('TrdTauMinThree', f(min(d3), 3)); mac('TrdTauMaxThree', f(max(d3), 3))
p2 = {u: T['w2']['pair_' + u] for u in ALT}
assert abs(p2['POD12']['dtau']) <= 0.05 and p2['POD12']['band'] == 'TIE'                               # 'POD12 ties'
assert 0.05 < p2['MD12']['dtau'] < 0.10                                                              # 'below the declared band'
assert p2['MT12']['dtau'] >= 0.10 and p2['SOD12']['dtau'] >= 0.10
assert R['w2']['POD12']['tau_hi'] > R['w2']['U12a']['tau_hi']                                         # 'POD12 better at A >= 50'
# error ratios: w3 vs MD12 outside the tie band but not a loss
rmd = T['w3']['pair_MD12']['R']; assert 1.25 < rmd < 2
assert 0.8 <= p2['MD12']['R'] <= 1.25

# ---- reading statements ----
sp = {fq: {u: R[fq][u]['spurious_aperiodic_hi'] for u in UN} for fq in R}
assert all(sp[fq]['U12a'] <= 9 for fq in R) and sp['w2']['U12a'] == 0                                # 'few or no'
assert all(sp[fq][u] > 0 for fq in R for u in ('MT12', 'MD12', 'SOD12'))                              # 'at every frequency'
npod = sum(sp[fq]['POD12'] > 0 for fq in R); assert npod == 2; mac('TrPODspFreqs', 'two')
assert all(sp[fq]['U12a'] < min(sp[fq][u] for u in ('MT12', 'MD12', 'SOD12')) for fq in R)
assert R['w3']['U12a']['tau_hi'] - R['w3']['MD12']['tau_hi'] < 0.05                                 # 'no better than MD12'
lo3 = [R['w3'][u]['tau_lo'] for u in ALT]; mac('TrTauLoAltMinThree', f(min(lo3), 2)); mac('TrTauLoAltMaxThree', f(max(lo3), 2))
assert max(lo3) < R['w3']['U12a']['tau_lo'] - 0.2
# alternatives that reproduce the real chaos are aperiodic at most high amplitudes
for u in ('MD12', 'MT12'):
    assert R['w3'][u]['full_aperiodic_matched'] >= 30 and R['w3'][u]['rom_aperiodic_hi'] > R['w3'][u]['n_hi'] / 2
    mac('TrRomApHi' + KEY[u] + 'Three', str(R['w3'][u]['rom_aperiodic_hi']))
mac('TrRomApHiUThree', str(R['w3']['U12a']['rom_aperiodic_hi']))
# where the union fails at w3, A >= 50, the full model is mostly chaotic and the union periodic
r3 = [r for r in T['w3']['U12a']['rows'] if r['A'] >= 50 and r['score'] < 1]
chp = sum(r['full'] == 'CH' and isper(r['red']) for r in r3); mac('TrUfailThree', str(len(r3))); mac('TrUfailChPerThree', str(chp))
assert chp > len(r3) / 2
# union failures at w2, A >= 50: all periodic responses of the wrong class
r2 = [r for r in T['w2']['U12a']['rows'] if r['A'] >= 50 and r['score'] < 1]
assert all(isper(r['red']) and isper(r['full']) and r['red'] != r['full'] for r in r2)
mac('TrUfailTwo', str(len(r2)))

# ---- per-history agreement (supplement) ----
HI = ['rest', 'up', 'down', 'rand1', 'rand2']; HL = {'rest': 'rest', 'up': 'up', 'down': 'down', 'rand1': 'random 1', 'rand2': 'random 2'}
rows = [r"\begin{tabular}{@{}llrrrrr@{}}", r"\toprule", r"Frequency & Model & " + " & ".join(HL[h] for h in HI) + r"\\\midrule"]
for tag, lab in (('w3', r'$1.03\,\omega_3$'), ('w2', r'$1.03\,\omega_2$')):
    best = {}
    for i, u in enumerate(UN):
        th = [np.mean([r['score'] for r in T[tag][u]['rows'] if r['ic'] == h]) for h in HI]; best[u] = th
        rows.append(f"{lab if i == 0 else ''} & {u} & " + " & ".join(f"{t:.3f}" for t in th) + r"\\")
    AT = json.load(open(PB / 'apriori_comparator_2026-11-16' / 'apriori_transfer_scores.json'))
    for u, fk in (('M9F3', 'KRY12b'), ('M10F2', 'KRY12a'), ('FP12', 'LP12'), ('M10U2', 'SHB12'), ('M10S2', 'MC12'), ('CB12', 'CB12')):
        cnt = [sum(r['ic'] == h for r in AT[tag][fk]['rows']) for h in HI]; assert cnt == [51] * 5, (u, cnt)
        th = [np.mean([r['score'] for r in AT[tag][fk]['rows'] if r['ic'] == h]) for h in HI]
        assert abs(np.mean(th) - AT[tag][fk]['tau']) < 1e-9
        rows.append(f" & {u}$^{{*}}$ & " + " & ".join(f"{t:.3f}" for t in th) + r"\\")
    rows.append(r"\addlinespace" if tag == 'w3' else r"\bottomrule")
    nlead = sum(all(best['U12a'][k] >= best[u][k] for u in ALT) for k in range(5))
    mac('TrHistLead' + FQ[tag], WORD[nlead]); mac('TrHistLeadN' + FQ[tag], str(nlead))
rows.append(r"\end{tabular}")
(ROOT / 'tables' / 'transfer_hist.tex').write_text('\n'.join(rows) + '\n')

# ---- probe table (supplement) ----
JJ = [0, 12, 24, 36, 44, 50]
def fa(a): return f'{a:.3g}' if a < 100 else f'{a:.0f}'
for c in P['probe_full_types']:
    fs = sorted(glob.glob(str(SODD / 'probe' / c / '*.pkl'))); assert [int(Path(x).stem.split('_')[1]) for x in fs] == JJ
names = {'1.03w3': r'$1.03\,\omega_3$', '1.03w2': r'$1.03\,\omega_2$', '2.00w1': r'$2.00\,\omega_1$', '2.10w1': r'$2.10\,\omega_1$', '0.97w4': r'$0.97\,\omega_4$'}
mult = {'1.03w3': (1.03, 2), '1.03w2': (1.03, 1), '2.00w1': (2.00, 0), '2.10w1': (2.10, 0), '0.97w4': (0.97, 3)}
rows = [r"\begin{tabular}{@{}llr" + "c" * 6 + r"l@{}}", r"\toprule",
        r"Candidate & $\varOmega$ & $|\varOmega/\varOmega_0-1|$ & " + " & ".join(fa(GRID[j]) for j in JJ) + r" & Decision\\\midrule"]
for c, t in P['probe_full_types'].items():
    a, m = mult[c]; Om = a * lin[m]; rel = abs(Om / Om0 - 1)
    dec = 'used' if c in ('1.03w3', '1.03w2') else 'too close'
    assert (rel < 0.03) == (dec == 'too close')
    rows.append(f"{names[c]} & {Om:.5f} & {100 * rel:.1f}\\,\\% & " + " & ".join(t.split()) + f" & {dec}\\\\")
rows += [r"\bottomrule", r"\end{tabular}"]
(ROOT / 'tables' / 'transfer_probe.tex').write_text('\n'.join(rows) + '\n')
mac('TrProbeAmps', ', '.join(fa(GRID[j]) for j in JJ))
mid = [0.5 * (lin[i] + lin[i + 1]) for i in range(len(lin) - 1)]
for v, nm, (i, j) in ((0.36805, 'TrMidA', (4, 5)), (0.23378, 'TrMidB', (2, 3))):
    assert abs(0.5 * (lin[i - 1] + lin[j - 1]) - v) < 5e-5 and str(v) in P['design_history'][0]
    mac(nm, f"{v:.5f}"); mac(nm + 'I', str(i)); mac(nm + 'J', str(j))

# ---- main table ----
FL = {'original': r'$2.05\,\omega_1$ (census)', 'w3': r'$1.03\,\omega_3$', 'w2': r'$1.03\,\omega_2$'}
rows = [r"\begin{tabular}{@{}llrrrrr@{}}", r"\toprule",
        r"Frequency & Model & $\tau$ & $\tau$, $A<50$ & $\tau$, $A\geq50$ & Spurious ap. & Full ap. reproduced\\\midrule"]
for fq in ('original', 'w3', 'w2'):
    for i, u in enumerate(UN):
        x = R[fq][u]; npf = R[fq][u]['n_hi_periodic']; nfa = R[fq][u]['full_aperiodic']
        rep = f"{x['full_aperiodic_matched']} of {nfa}" if nfa else '--'
        rows.append(f"{FL[fq] if i == 0 else ''} & {u} & {x['tau']:.3f} & {x['tau_lo']:.3f} & {x['tau_hi']:.3f} & {x['spurious_aperiodic_hi']} of {npf} & {rep}\\\\")
    rows.append(r"\addlinespace" if fq != 'w2' else r"\bottomrule")
rows.append(r"\end{tabular}")
(ROOT / 'tables' / 'transfer.tex').write_text('\n'.join(rows) + '\n')

# ---- amplitude-level view at 1.03 w3: the five histories mostly agree at one amplitude, so records are not independent ----
def amp_view(rows):
    by = {}
    for r in rows:
        if r['score'] is not None and r['A'] >= 50: by.setdefault(round(r['A'], 6), []).append(r)
    return by
_bu = amp_view(T['w3']['U12a']['rows']); _bm = amp_view(T['w3']['MD12']['rows'])
_champs = [a for a, rr in _bu.items() if any(r['full'] == 'CH' for r in rr)]
assert sum(r['full'] == 'CH' for a in _champs for r in _bu[a]) == int(M['TrFullChThree'])
mac('TrNampHiThree', str(len(_bu)))
mac('TrChAmpsFullThree', str(len(_champs)))
mac('TrChAmpsUThree', WORD[sum(any(r['full'] == 'CH' and r['score'] == 1 for r in _bu[a]) for a in _champs)])
mac('TrChAmpsMDThree', str(sum(any(r['full'] == 'CH' and r['score'] == 1 for r in _bm[a]) for a in _champs)))
_same = sum(len({r['full'] for r in rr}) == 1 for rr in _bu.values())
mac('TrAmpsSameFullThree', str(_same))

lines = ["% Generated by code/export_transfer_U12.py from sod_comparator_2026-11-15; do not edit by hand."]
lines += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in M.items()]
(ROOT / 'transfer_macros.tex').write_text('\n'.join(lines) + '\n')
print(len(M), 'transfer macros')
print({k: v for k, v in M.items() if not k.startswith('TrHash')})
