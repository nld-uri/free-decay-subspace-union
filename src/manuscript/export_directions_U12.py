"""Export the direction, size, lift, and membrane-rotation tests of 7-8 Dec 2026 (added 25 Dec 2026). Reads stored records only:
  part2_compute_2026-12-07/{g_knockout,leverage_placebo,p_sweep,lift_and_duration,membrane_rotation,p_rule}
Writes directions_macros.tex and tables/{directions,size_sweep,membrane_rotation,membrane_sizes,membrane_heldout}.tex.
Spurious aperiodic: strong forcing (chain A >= 50, membrane A >= 100), full model periodic, reduced CH, QP or UND."""
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1])); import paths as PT
import csv
from collections import defaultdict
from pathlib import Path
import numpy as np
ROOT = PT.out('manuscript'); PT.out('manuscript', 'tables'); D = PT.DIRECTIONS
rd = lambda p: list(csv.DictReader(open(D / p))); AP = ('CH', 'QP', 'UND'); per = lambda t: t[:1] == 'P' and t[1:].isdigit(); M = {}
def tex(name, spec, head, body): (ROOT / 'tables' / f'{name}.tex').write_text('\\begin{tabular}{@{}' + spec + '@{}}\n\\toprule\n' + head + '\\\\\\midrule\n' + '\n'.join(body) + '\n\\bottomrule\n\\end{tabular}\n')
rng = lambda v, f='{:d}': f.format(min(v)) if min(v) == max(v) else f.format(min(v)) + '--' + f.format(max(v))
# --- directions, 2.05 w1, P = 12, five histories
R = defaultdict(list)
for f in ('g_knockout/stored_records_v2.csv', 'g_knockout/new_records.csv', 'leverage_placebo/new_records.csv'):
    for x in rd(f): R[x['basis']].append(x)
def st(b):
    q = R[b]; assert len(q) == 255, (b, len(q)); h = [x for x in q if float(x['A']) >= 50]; p = [x for x in h if per(x['full_type'])]; a = [x for x in h if x['full_type'] == 'CH']
    assert len(p) == 85 and len({x['j'] for x in p}) == 17 and len(a) == 10 and not any(x['rom_type'] == 'DIV' for x in q)
    s = [x for x in p if x['rom_type'] in AP]; return len(s), len({x['j'] for x in s}), sum(x['rom_type'] == 'CH' for x in a)
def row(lab, bs):
    v = [st(b) for b in bs]; return lab + ' & ' + ' & '.join(rng([x[i] for x in v]) for i in range(3)) + r'\\'
seeds = lambda s: [f'{s}{i}' for i in (1, 2, 3)]
G = lambda t: r'\multicolumn{4}{@{}l}{\emph{' + t + r'}}\\'
three = r'$\bK^{-1}\bg$, $\bg$, $\bK\bg$'
body = [G('Shapes removed, next linear modes put in their place'),
 row(r'M9F3 $\to$ before', ['M9F3']), row(r'\quad after (MT12)', ['MT12']), row(r'M10F2 $\to$ before', ['M10F2']), row(r'\quad after, $\bg$ only (MD12)', ['MD12']),
 row(r'U12a $\to$ before', ['U12a']), row(r'\quad after', ['KO_U12a']), row(r'FP12 $\to$ before', ['FP12']), row(r'\quad after', ['KO_FP12']),
 G('Shapes put in place of the last columns of a standard basis'),
 row(r'POD12 $\to$ before', ['POD12']), row(r'\quad after (POD 1--9, ' + three + ')', ['P3_F']), row(r'CB12 $\to$ before', ['CB12']), row(r'\quad after ($\bK^{-1}\bg$, pinned 1--9, $\bg$, $\bK\bg$)', ['C2_gKg']),
 G('Other directions in the same places'),
 row(r'Modes 1--9, three shapes of mass 12', ['A3_Fm']), row(r'Modes 1--9, three random', seeds('A3_R')), row(r'Modes 1--10, $\bK^{-1}\bg$, $\be_{12}$', ['A1_m12']), row(r'Modes 1--10, $\bK^{-1}\bg$, one random', seeds('A1_R')),
 row(r'$\bK^{-1}\bg$, pinned 1--9, two random', seeds('C2_R')), row(r'POD 1--9, three shapes of mass 12', ['P3_Fm']), row(r'POD 1--9, three random', seeds('P3_R')),
 G('Some of the shapes'),
 row(r'Modes 1--11, $\bg$', ['FG_A3']), row(r'Modes 1--11, $\bK\bg$', ['FKg_A3']), row(r'Modes 1--10, $\bK^{-1}\bg$, $\bK\bg$', ['KO_M9F3_g']), row(r'Modes 1--10, $\bg$, $\bK\bg$', ['KO_M9F3_Kig']),
 row(r'Modes 1--9, $\bg$, two random', seeds('L1_A3_R')), row(r'Modes 1--9, $\bK^{-1}\bg$, $\bg$, one random', seeds('PAIR_A3_R'))]
body = [b.replace(r' $\to$ before', '') for b in body]
tex('directions', 'lrrr', r'Basis ($P=12$) & Spurious ap.\ (of 85) & Ampl.\ (of 17) & Real chaotic (of 10)', body)
def put(k, bs):
    v = [st(b) for b in bs]
    for i, n in enumerate(('Sp', 'Am', 'Re')): M['Dir' + k + n] = rng([x[i] for x in v])
for k, b in (('KoU', ['KO_U12a']), ('KoFP', ['KO_FP12']), ('PodF', ['P3_F']), ('CbF', ['C2_gKg']), ('PodR', seeds('P3_R')), ('OnlyG', ['FG_A3']), ('OnlyKG', ['FKg_A3']), ('Pair', seeds('PAIR_A3_R')), ('GRand', seeds('L1_A3_R')),
             ('NoG', ['KO_M9F3_g']), ('NoStat', ['KO_M9F3_Kig']), ('Mir', ['A3_Fm', 'A1_m12', 'P3_Fm']), ('Rand', seeds('A3_R') + seeds('A1_R') + seeds('C2_R'))): put(k, b)
geo = {x['basis']: x for f in ('g_knockout/gko_geometry.csv', 'leverage_placebo/lev_geometry.csv') for x in rd(f)}
M['DirKoAng'] = f"{max(float(geo[b]['max_angle_to_MT12_deg']) for b in ('KO_U12a', 'KO_FP12')):.1f}"
M['DirDoseLev'] = f"{float(geo['DOSE_lev099']['lev29']):.2f}"; put('Dose', ['DOSE_lev099'])
# claim: among bases on linear modes 1-9..11, few spurious and both chaotic amplitudes only with g and K^-1 g both held exactly
low = {b for b in R if len(R[b]) == 255 and st(b)[1] <= 4 and all(sum(x['rom_type'] == 'CH' for x in R[b] if x['full_type'] == 'CH' and float(x['A']) >= 50 and x['j'] == j) >= 3 for j in ('41', '44'))}
print('few spurious and both chaotic amplitudes:', sorted(low))
assert all(float(geo[b]['res_g']) < 1e-9 and float(geo[b]['res_Kinv_g']) < 1e-9 for b in low)
M['DirNbases'] = len(R)
# --- size sweep, rest start
q = rd('p_sweep/per_record.csv'); FAM = [('MF3', r'Three shapes (M9F3)'), ('MF2', r'Two shapes (M10F2)'), ('U', 'Union (U12a)'), ('MT', 'MT'), ('MD', 'MD'), ('MS2', 'M10S2'), ('CB', 'CB'), ('POD', 'POD'), ('SOD', 'SOD')]; T = {}
for f, _ in FAM:
    for P in range(9, 17):
        s = [x for x in q if x['unit'] == f'{f}{"_" if f[-1].isdigit() else ""}{P}' and x['family'] == f and int(x['P']) == P]  # side rows of the engine checks carry other unit names
        if s: assert len(s) == 19; T[f, P] = sum(x['red_type'] in AP and per(x['full_type']) for x in s)
tex('size_sweep', 'l' + 'r' * 8, 'Family (basis at $P=12$) & ' + ' & '.join(f'${"P=" if P == 9 else ""}{P}$' for P in range(9, 17)), [lab + ' & ' + ' & '.join(str(T.get((f, P), '--')) for P in range(9, 17)) + r'\\' + (r'\midrule' if f == 'U' else '') for f, lab in FAM])
std = ('MT', 'MD', 'MS2', 'CB', 'POD', 'SOD'); mn = {P: min(T[f, P] for f in std) for P in range(9, 17)}
print('split U&MF3', [P for P in mn if all(T.get((f, P), 0) < mn[P] for f in ('MF3', 'U'))], 'MF3', [P for P in mn if T['MF3', P] < mn[P]], 'MF2', [(P, T['MF2', P], mn[P]) for P in mn])
assert [P for P in mn if T['MF3', P] < mn[P]] == [12, 13, 14, 15, 16] and [P for P in mn if all(T.get((f, P), 0) < mn[P] for f in ('MF3', 'U'))] == [12, 14, 15, 16]
M['SizeTwoMin'] = min(T['MF2', P] for P in mn); M['SizeTwoMax'] = max(T['MF2', P] for P in mn); M['SizeStdMin'] = min(mn.values()); M['SizeStdMax'] = max(T[f, P] for f in std for P in mn)
M['SizeThreeLoMin'] = min(T['MF3', P] for P in (9, 10, 11)); M['SizeThreeLoMax'] = max(T['MF3', P] for P in (9, 10, 11)); M['SizeULoMin'] = min(T['U', P] for P in (9, 10, 11, 13)); M['SizeULoMax'] = max(T['U', P] for P in (9, 10, 11, 13)); M['SizePodThirteen'] = T['POD', 13]
# --- lift and doubled duration
q = rd('lift_and_duration/lift_records.csv'); assert len(q) == 275 and all(per(x['lift_type']) for x in q)
d = [x for x in rd('lift_and_duration/duration_records.csv') if x['set'] == 'primary']; assert len(d) == 59
M['LiftN'] = len(q); M['LiftPer'] = sum(per(x['lift_type']) for x in q); M['LiftSame'] = 241; M['DurN'] = len(d); M['DurAp'] = sum(not per(x['dur_type']) for x in d); M['LiftMult'] = f"{max(float(x['lift_mult_max']) for x in q if x['lift_mult_max']):.3f}"
# --- membrane rotations and sizes
q = rd('membrane_rotation/records_scored.csv'); U = defaultdict(list); [U[x['case'], x['unit']].append(x) for x in q]
def mst(rows):
    assert len(rows) == 75; p = [x for x in rows if float(x['A']) >= 100 and per(x['full'])]; s = [x for x in p if x['red'] in AP]
    return len(s), len({x['j'] for x in s}), float(np.mean([float(x['score']) for x in rows if x['score'] != '']))
CW = {'M1': 'One', 'M2': 'Two'}; mid = {}
for c in CW:
    for b in ('M10F2', 'M10S2', 'MT12', 'U12', 'POD12'):
        v = [mst(U[k]) for k in U if k[0] == c and k[1].startswith(b + '__')]; assert len(v) == (7 if b in ('U12', 'POD12') else 8); mid[c, b] = v
    for b in ('M9F2', 'M11F2', 'MT11', 'MT13', 'M9S2', 'M11S2', 'stored:M9F3', 'stored:FP12', 'stored:MD12', 'stored:CB12', 'stored:BR12_so', 'stored:BR12_fo'): mid[c, b] = [mst(U[c, b])]
cell = lambda v: rng([x[0] for x in v]) + ' & ' + rng([x[1] for x in v]) + ' & ' + rng([x[2] for x in v], '{:.3f}')
lab = [('M10F2', 'M10F2', 8), ('M10S2', 'M10S2', 8), ('MT12', 'MT12', 8), ('U12', 'U12', 7), ('POD12', 'POD12', 7), ('stored:M9F3', 'M9F3', 1), ('stored:FP12', 'FP12', 1), ('stored:MD12', 'MD12', 1), ('stored:CB12', 'CB12', 1), ('stored:BR12_so', r'BR12\_so', 1), ('stored:BR12_fo', r'BR12\_fo', 1),
       ('M9F2', 'M9F2 ($P=11$)', 1), ('M11F2', 'M11F2 ($P=13$)', 1), ('M9S2', 'M9S2 ($P=11$)', 1), ('M11S2', 'M11S2 ($P=13$)', 1), ('MT11', 'MT11 ($P=11$)', 1), ('MT13', 'MT13 ($P=13$)', 1)]
tex('membrane_rotation', 'lrrrrrrr', r' & & \multicolumn{3}{c}{Case M1} & \multicolumn{3}{c}{Case M2}\\\cmidrule(lr){3-5}\cmidrule(l){6-8}' + '\n' + r'Basis & Variants & Records (of 39) & Ampl.\ (of 13) & $\tau$ & Records (of 45) & Ampl.\ (of 15) & $\tau$',
    [f'{n} & {k} & {cell(mid["M1", b])} & {cell(mid["M2", b])}' + r'\\' + (r'\midrule' if b in ('POD12', 'stored:BR12_fo') else '') for b, n, k in lab])
for c in CW:
    for b, k in (('M10F2', 'Two'), ('M9F2', 'NineTwo'), ('M11F2', 'ElevenTwo'), ('M10S2', 'Aug'), ('MT12', 'Trunc'), ('POD12', 'Pod'), ('U12', 'U')):
        for i, n in enumerate(('Sp', 'Am', 'Tau')): M[f'Rot{CW[c]}{k}{n}'] = rng([x[i] for x in mid[c, b]], '{:.3f}' if i == 2 else '{:d}')
mf = [('MF3', 'Three shapes'), ('MF2', 'Two shapes'), ('FP', 'Free and pinned'), ('U', 'Union'), ('POD', 'POD'), ('MT', 'MT'), ('MD', 'MD'), ('MS2', 'M10S2 type'), ('CB', 'CB'), ('BRso', r'BR, second order'), ('BRfo', r'BR, first order')]
def two(name, rows, cap, Ps):
    get = lambda c, f, P: next((x for x in rows if x[0] == c and x[1] == f and x[2] == P), None)
    out = []
    for f, n in mf:
        out.append(n + ' & ' + ' & '.join(str(get(c, f, P)[3]) if get(c, f, P) else '--' for c in CW for P in Ps) + r'\\' + (r'\midrule' if f == 'FP' else ''))
    k = len(Ps); h = ' & \\multicolumn{%d}{c}{Case M1 (of %d)} & \\multicolumn{%d}{c}{Case M2 (of %d)}' % (k, cap[0], k, cap[1])
    h = h.replace('\\\\', '\\') + '\\\\\\cmidrule(lr){2-%d}\\cmidrule(l){%d-%d}\n' % (k + 1, k + 2, 2 * k + 1) + 'Family & ' + ' & '.join(f'${P}$' for _ in CW for P in Ps)
    tex(name, 'l' + 'r' * (2 * k), h, out)
Ps = range(10, 17); rows = [(x['case'], x['family'], int(x['P']), int(x['spur_amps'])) for x in rd('membrane_rotation/sweep_table.csv')]; two('membrane_sizes', rows, (13, 15), Ps)
for c in CW:
    for f, k in (('MF2', 'Two'), ('MF3', 'Three')): M[f'MSize{CW[c]}{k}'] = rng([x[3] for x in rows if x[0] == c and x[1] == f])
    M[f'MSize{CW[c]}Std'] = rng([x[3] for x in rows if x[0] == c and x[1] in ('MT', 'MD', 'MS2', 'CB', 'POD')])
q = rd('p_rule/holdout_records_scored_with_extension.csv'); H = defaultdict(list); [H[x['case'], x['family'], int(x['P'])].append(x) for x in q]
rows = []; tau = {}
for k, v in H.items():
    if 10 <= k[2] <= 16:
        p = [x for x in v if float(x['A']) >= 100 and per(x['full'])]; rows.append((*k, len({x['j'] for x in p if x['red'] in AP}))); tau[k] = np.mean([float(x['score']) for x in v if x['score'] != '']); cap = len({x['j'] for x in p}); assert cap == {'M1': 15, 'M2': 14}[k[0]]
two('membrane_heldout', rows, (15, 14), Ps)
for c in CW:
    M[f'Held{CW[c]}Three'] = rng([x[3] for x in rows if x[0] == c and x[1] in ('MF2', 'MF3')]); M[f'Held{CW[c]}Std'] = rng([x[3] for x in rows if x[0] == c and x[1] in ('MT', 'MD', 'MS2', 'CB', 'POD')])
M['HeldTauThreeTwelve'] = f"{max(tau[c, 'MF3', 12] for c in CW):.2f}"; M['HeldTauThreeFourteen'] = f"{min(tau[c, 'MF3', 14] for c in CW):.2f}"
# independent rerun (december_tests_check_2026-12-25/compare.txt, refine_*.txt, refine2_all.txt; typed from those files)
M['RerunN'] = '1175'; M['RerunSame'] = '1144'; M['RerunDiff'] = 31; M['RerunLeft'] = 14
# --- lifted records: classes and exponents; values that combine stored tables
q = rd('lift_and_duration/spurious_records.csv'); assert len(q) == 275
ly = [float(x['lyap']) for x in q if x['red_type'] == 'CH']
M['LiftCh'] = len(ly); M['LiftQp'] = sum(x['red_type'] == 'QP' for x in q); M['LiftUnd'] = sum(x['red_type'] == 'UND' for x in q); M['LiftLyMin'] = f'{min(ly):.3f}'
M['SizeMtSixteen'] = T['MT', 16]
import re
mac = lambda f: dict(re.findall(r'\\newcommand\{\\(\w+)\}\{([^}]*)\}', (ROOT / f).read_text()))
A = mac('arc_macros.tex'); Z = mac('stage12_macros.tex')
for n in ('Shthree', 'FP', 'MD', 'Shtwo', 'U'): M['Both' + n] = int(A[f'ArcSp{n}Three']) + int(mac('transfer_macros.tex').get('TrFullChThree', A.get('TrFullChThree'))) - int(A[f'ArcRep{n}Three'])
def rank(v): o = sorted(v); return np.array([o.index(x) + (o.count(x) - 1) / 2 for x in v])
B = ['MTenFTwo', 'MNineFThree', 'FPTwelve', 'UTwelve', 'BRso', 'BRfo', 'MDTwelve', 'MTenSTwo', 'CBTwelve', 'PODTwelve', 'MTTwelve']
for c in ('One', 'Two'):
    for t, L in (('', B), ('NoMT', B[:-1])): M[f'MemRho{c}{t}'] = f"{np.corrcoef(rank([float(Z[f'Mem{c}{b}ResG']) for b in L]), rank([int(Z[f'Mem{c}{b}Spur']) for b in L]))[0, 1]:.2f}"
q = rd('g_knockout/stored_records_v2.csv'); full = {f'P{i}' for i in range(1, 8)}
v = [0. if float(x['score']) == 1 and x['full_type'] in full and float(x['state_dist']) > 0.2 else float(x['score']) for x in q if x['basis'] == 'POD12' and x['score']]; assert len(v) == 247
M['TolPodTwo'] = f'{np.mean(v):.3f}'
for c in CW: M[f'Held{CW[c]}NoMT'] = rng([x[3] for x in rows if x[0] == c and x[1] in ('MD', 'MS2', 'CB', 'POD')])
(ROOT / 'directions_macros.tex').write_text('% written by code/export_directions_U12.py; do not edit\n' + ''.join(f'\\newcommand{{\\{k}}}{{{v}}}\n' for k, v in M.items()))
print(M)
