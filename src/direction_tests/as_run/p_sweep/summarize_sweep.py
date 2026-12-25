"""Summaries computed only from per_record.csv (read back from disk). Writes summary_by_basis.csv, verdict_by_P.csv, check_summary.csv.
Primary rule (predeclaration.md, sha256 dd7dfc67...): at each P the split holds when max over G(P) of spurious-aperiodic amplitudes
< min over the six standard bases; G(P) = {MF3_P, U_P}, G(16) = {MF3_16}. Falsified if it holds at < 4 of 8 P; supported if >= 6."""
import csv, sys
from pathlib import Path
from collections import defaultdict
HERE = Path(__file__).resolve().parent
R = list(csv.DictReader(open(HERE / 'per_record.csv')))
T = lambda x: x == 'True'
by = defaultdict(list)
for r in R: by[r['unit']].append(r)
summ = []
for u, rs in by.items():
    fp = [r for r in rs if T(r['full_periodic'])]; fa = [r for r in rs if r['full_type'] in ('CH', 'QP')]
    sc = [float(r['score']) for r in rs if r['score'] not in ('', 'None')]
    summ.append(dict(unit=u, family=rs[0]['family'], P=int(rs[0]['P']), group=rs[0]['group'], source=rs[0]['source'], n_records=len(rs),
                     n_full_periodic=len(fp), spurious_aperiodic=sum(T(r['spurious_aperiodic']) for r in rs), spurious_CH=sum(T(r['spurious_CH']) for r in rs),
                     spurious_QP_or_UND=sum(T(r['spurious_aperiodic']) and r['red_type'] in ('QP', 'UND') for r in rs),
                     real_aperiodic_reproduced=sum(r['red_type'] == r['full_type'] for r in fa), n_full_aperiodic=len(fa),
                     tau_A50=sum(sc) / len(sc) if sc else '', n_scored=len(sc), wall_s_total=sum(float(r['wall_s']) for r in rs if r['wall_s'] not in ('', 'None'))))
summ.sort(key=lambda s: (s['P'], s['group'], s['family']))
with open(HERE / 'summary_by_basis.csv', 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(summ[0])); w.writeheader(); w.writerows(summ)
S = {s['unit']: s for s in summ}
STD = ('MT', 'MD', 'POD', 'SOD', 'CB', 'MS2')
def name(f, P): return f'{f}_{P}' if f in ('MF3', 'MF2', 'MS2') else f'{f}{P}'
ver = []
complete = True
for P in range(9, 17):
    def sp(f):
        s = S.get(name(f, P)); 
        return None if s is None or s['n_records'] < 19 else s['spurious_aperiodic']
    std = {f: sp(f) for f in STD}; G = {f: sp(f) for f in (('MF3', 'U') if P <= 15 else ('MF3',))}
    G2 = dict(G, MF2=sp('MF2'))
    ok = all(v is not None for v in list(std.values()) + list(G.values()))
    complete &= ok and sp('MF2') is not None
    if not ok: ver.append(dict(P=P, complete=False)); continue
    mn = min(std.values()); arg = '+'.join(f for f, v in std.items() if v == mn)
    row = dict(P=P, complete=True, **{f'std_{f}': v for f, v in std.items()}, **{f'G_{f}': G.get(f, '') for f in ('MF3', 'U')}, G_MF2=G2['MF2'],
               min_standard=mn, min_standard_family=arg, max_G=max(G.values()), margin=mn - max(G.values()),
               holds_primary=max(G.values()) < mn,
               holds_with_MF2=max(v for v in G2.values() if v is not None) < mn,
               holds_MF3_only=G['MF3'] < mn, holds_U_only=(G['U'] < mn) if 'U' in G else '')
    ver.append(row)
keys = []
for v in ver:
    for k in v:
        if k not in keys: keys.append(k)
with open(HERE / 'verdict_by_P.csv', 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(ver)
n_hold = sum(1 for v in ver if v.get('holds_primary') is True); n_c = sum(1 for v in ver if v.get('complete'))
verdict = 'FALSIFIED' if n_hold < 4 else ('SUPPORTED' if n_hold >= 6 else 'SIZE-DEPENDENT')
print(f'P complete {n_c}/8; split holds at {n_hold}; verdict {verdict if n_c == 8 else "(incomplete) " + verdict}')
# engine checks: compare check units with stored records of the same unit
chk = []
for c, base in (('chk_MF3_12', 'MF3_12'), ('chk_MT12', 'MT12'), ('chk_MD12', 'MD12'), ('chk_POD12', 'POD12')):
    a = {r['j']: r for r in by.get(c, [])}; b = {r['j']: r for r in by.get(base, [])}
    for j in sorted(a, key=int):
        chk.append(dict(check=c, stored_unit=base, j=j, A=a[j]['A'], rerun_type=a[j]['red_type'], stored_type=b[j]['red_type'], same_label=a[j]['red_type'] == b[j]['red_type'],
                        rerun_spurious=a[j]['spurious_aperiodic'], stored_spurious=b[j]['spurious_aperiodic']))
if chk:
    with open(HERE / 'check_summary.csv', 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(chk[0])); w.writeheader(); w.writerows(chk)
    for c in ('chk_MF3_12', 'chk_MT12', 'chk_MD12', 'chk_POD12'):
        cc = [x for x in chk if x['check'] == c]
        if cc: print(c, 'records', len(cc), 'label changes', sum(not x['same_label'] for x in cc), 'spurious-status changes', sum(x['rerun_spurious'] != x['stored_spurious'] for x in cc))
