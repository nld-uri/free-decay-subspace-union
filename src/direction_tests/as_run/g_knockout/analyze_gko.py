"""Applies the predeclared classes and falsification rules (predeclaration.md, SHA-256 67d66a16...) to the summary file
computed from the per-record CSVs. Reads only gko_summary.csv (written by summarize_gko.py). Writes gko_verdict.csv and gko_verdict.md."""
import csv, sys
from pathlib import Path
H = Path(__file__).resolve().parent
S = {r['basis']: r for r in csv.DictReader(open(H / 'gko_summary.csv'))}
def cls(b):
    if b not in S or int(S[b]['n_records']) != 255: return 'NOT_RUN'
    n, a = int(S[b]['N_ap']), int(S[b]['n_amp_ap'])
    return 'LOW' if (n <= 13 and a <= 3) else 'HIGH' if (n >= 20 and a >= 5) else 'MID'
def nap(b): return f"{S[b]['N_ap']} rec / {S[b]['n_amp_ap']} amp" if b in S and int(S[b]['n_records']) == 255 else 'not run'
KO = [('M9F3', 'MT12'), ('M10F2', 'MD12'), ('U12a', 'KO_U12a'), ('FP12', 'KO_FP12')]
ADD = [('MT12', 'M9F3'), ('MD12', 'M10F2'), ('POD12', 'P3_F'), ('CB12', 'C2_gKg')]
ARMS = {'A1': dict(g='M10F2', nxt='MD12', mirror='A1_m12', rnd=['A1_R1', 'A1_R2', 'A1_R3']),
        'A3': dict(g='M9F3', nxt='MT12', mirror='A3_Fm', rnd=['A3_R1', 'A3_R2', 'A3_R3']),
        'P3': dict(g='P3_F', nxt='POD12', mirror='P3_Fm', rnd=['P3_R1', 'P3_R2', 'P3_R3']),
        'C2': dict(g='C2_gKg', nxt='CB12', mirror=None, rnd=['C2_R1', 'C2_R2', 'C2_R3'])}
rows = []; out = []
ko_c = [cls(c) for _, c in KO]; ko_eval = [c for c in ko_c if c != 'NOT_RUN']
F_KO = sum(c == 'LOW' for c in ko_c) >= 2
add_c = [cls(c) for _, c in ADD]
F_ADD = sum(c == 'HIGH' for c in add_c) >= 2
match = {}; anylow = {}
for a, d in ARMS.items():
    if cls(d['g']) != 'LOW': match[a] = None; continue
    rc = [cls(x) for x in d['rnd']]; mc = cls(d['mirror']) if d['mirror'] else 'NA'
    if 'NOT_RUN' in rc or mc == 'NOT_RUN': match[a] = 'INCOMPLETE'; continue
    match[a] = (mc == 'LOW') or (sum(c == 'LOW' for c in rc) >= 2); anylow[a] = (mc == 'LOW') or any(c == 'LOW' for c in rc)
n_match = sum(v is True for v in match.values()); F_PL = n_match >= 2
complete = all(c != 'NOT_RUN' for c in ko_c + add_c) and all(v not in ('INCOMPLETE',) for v in match.values())
falsified = F_KO or F_ADD or F_PL
support = (not falsified) and complete and sum(c == 'HIGH' for c in ko_c) >= 3 and sum(c == 'LOW' for c in add_c) >= 3 and not any(anylow.values())
verdict = 'FALSIFIED' if falsified else ('SUPPORTED' if support else ('MIXED' if complete else 'INCOMPLETE'))
with open(H / 'gko_verdict.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['test', 'parent_or_arm', 'child_or_variant', 'parent_class', 'child_class', 'parent_N_ap', 'child_N_ap', 'child_tau'])
    for p, c in KO: w.writerow(['knockout', p, c, cls(p), cls(c), nap(p), nap(c), S.get(c, {}).get('tau', '')])
    for p, c in ADD: w.writerow(['addition', p, c, cls(p), cls(c), nap(p), nap(c), S.get(c, {}).get('tau', '')])
    for a, d in ARMS.items():
        for role, b in [('g', d['g']), ('next', d['nxt']), ('mirror', d['mirror'])] + [('random', x) for x in d['rnd']]:
            if b: w.writerow(['placebo_' + role, a, b, '', cls(b), '', nap(b), S.get(b, {}).get('tau', '')])
    for b in ('KO_M9F3_g', 'KO_M9F3_Kig'): w.writerow(['single_member_removal', 'M9F3', b, cls('M9F3'), cls(b), nap('M9F3'), nap(b), S.get(b, {}).get('tau', '')])
    w.writerow(['F_KO', '', '', '', str(F_KO), '', f"LOW children {sum(c == 'LOW' for c in ko_c)} of {len(ko_c)}; HIGH {sum(c == 'HIGH' for c in ko_c)}", ''])
    w.writerow(['F_ADD', '', '', '', str(F_ADD), '', f"HIGH children {sum(c == 'HIGH' for c in add_c)} of {len(add_c)}; LOW {sum(c == 'LOW' for c in add_c)}", ''])
    w.writerow(['F_PLACEBO', '', '', '', str(F_PL), '', ' '.join(f"{a}:{v}" for a, v in match.items()), ''])
    w.writerow(['VERDICT', '', '', '', verdict, '', '', ''])
print(verdict, 'F_KO', F_KO, ko_c, 'F_ADD', F_ADD, add_c, 'F_PL', F_PL, match)
