"""Export the spectral-submanifold (SSM) comparison (25 Dec 2026). Reads stored results only, integrates nothing:
  ssm_comparator_2026-12-24/scores/scored_8.csv, scored_last3.csv  one row per census record, scored by the unchanged study scorer
  ssm_comparator_2026-12-24/scores/diagnostics.json                invariance residual, spring displacement, divergence times
  tables/arc_census.tex                                            the MT12 row, copied for reference
Writes ssm_macros.tex and tables/ssm_census.tex. Spurious aperiodic: A >= 50, full model periodic, reduced CH, QP or UND.
Divergent (DIV) records are counted separately; they score zero."""
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1])); import paths as PT
import csv, json
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
ROOT = PT.out('manuscript'); PT.out('manuscript', 'tables'); SC = PT.SSM / 'scores'
rows = [r for f in ('scored_8.csv', 'scored_last3.csv') for r in csv.DictReader(open(SC / f))]; dg = json.load(open(SC / 'diagnostics.json'))
APER = ('CH', 'QP', 'UND'); per = lambda t: t[0] == 'P' and t[1:].isdigit(); M = {}; tab = []
def stats(b):
    q = [r for r in rows if r['basis'] == b]; assert len(q) == 255, (b, len(q))
    hi = [r for r in q if float(r['A']) >= 50 and per(r['full_type'])]; assert len(hi) == 85 and len({r['j'] for r in hi}) == 17
    sp = [r for r in hi if r['rom_type'] in APER]; tau = lambda c: np.mean([float(r['score']) for r in q if r['score'] != '' and c(float(r['A']))])
    ra = [r for r in q if r['full_type'] in ('CH', 'QP') and r['score'] != '']; assert len(ra) == 12
    return dict(tau=tau(lambda a: True), lo=tau(lambda a: a < 50), hi=tau(lambda a: a >= 50), spur=len(sp), amp=len({r['j'] for r in sp}), ch=sum(r['rom_type'] == 'CH' for r in sp),
                div=sum(r['rom_type'] == 'DIV' for r in hi), types=Counter(r['rom_type'] for r in hi), match=sum(float(r['score']) == 1 for r in hi), real=sum(float(r['score']) == 1 for r in ra),
                loap=sum(r['rom_type'] in APER and per(r['full_type']) for r in q if float(r['A']) < 50))
mt = next(l for l in (ROOT / 'tables/arc_census.tex').read_text().splitlines() if l.startswith('MT12')).rstrip('\\').split('&'); mt = [x.strip() for x in mt]
tab.append(f'MT12 & {mt[1]} & {mt[3]} & {mt[4]} & {mt[5]} & {mt[6]} & 0 of 85 & {mt[7]}')
for b, name, k in (('S24_m1to12_o3', 'SSM12', 'Ssm'), ('S24_m1to12_o3_graph', 'SSM12g', 'SsmG')):
    s = stats(b); assert s['match'] == 0
    tab.append(f"{name} & {s['tau']:.3f} & {s['lo']:.3f} & {s['hi']:.3f} & {s['spur']} of 85 & {s['amp']} of 17 & {s['div']} of 85 & {s['real']} of 12")
    M.update({k + 'Tau': f"{s['tau']:.3f}", k + 'TauLo': f"{s['lo']:.3f}", k + 'Spur': s['spur'], k + 'Amp': s['amp'], k + 'Ch': s['ch'], k + 'Und': s['types']['UND'], k + 'Div': s['div'], k + 'Psix': s['types']['P6'], k + 'LoAp': s['loap'],
              k + 'Res': f"{100 * dg['residual'][b]['1.0'][0]:.0f}"})
    assert s['div'] == dg['n_div'][b]
M['SsmDivT'] = f"{np.ceil(100 * dg['div_period_max']['S24_m1to12_o3']) / 100:.2f}"; M['SsmGDivT'] = f"{np.ceil(dg['div_period_max']['S24_m1to12_o3_graph']):.0f}"
M['SsmSpringLo'] = f"{dg['x29_min']:.1f}"; M['SsmSpringHi'] = f"{dg['x29_max']:.1f}"; M['SsmNdir'] = dg['n_directions']
small = sorted({r['basis'] for r in rows} - {'S24_m1to12_o3', 'S24_m1to12_o3_graph'}); T = {b: stats(b) for b in small}; assert len(small) == 9
alld = [b for b in small if T[b]['div'] == 85]; assert len(alld) == 8 and T['S2_m4_o3']['types'] == Counter(P1=85) and all(T[b]['match'] == 0 and T[b]['spur'] == 0 for b in small)
M['ArcTauLoMTforSsm'] = mt[3]; M['SsmNsmall'] = 9; M['SsmNsmallDiv'] = 8; q = [r for r in rows if r['basis'] == 'S2_m4_o3' and float(r['A']) >= 50 and per(r['full_type'])]; wp = sum(r['full_type'] != 'P1' for r in q); ob = sum(r['why'] == 'other branch' for r in q); far = sum('state distance' in r['why'] for r in q); assert wp + ob + far == 85 and {r['full_type'] for r in q} == {'P1', 'P2', 'P3'}
M['SsmSingleWrongP'] = wp; M['SsmSingleOther'] = ob; M['SsmSingleFar'] = far; M['SsmSingleTau'] = f"{T['S2_m4_o3']['tau']:.3f}"
gr = defaultdict(list); [gr[r['basis'], float(r['A'])].append(r) for r in rows]
ok = lambda b: [a for (n, a), v in sorted(gr.items()) if n == b and all(x['score'] not in ('', None) and float(x['score']) == 1 for x in v)]
a12, a12g = 'S24_m1to12_o3', 'S24_m1to12_o3_graph'; low = [a for (n, a) in sorted(gr) if n == a12g and a < 0.9]; assert len(low) == 12 and len(ok(a12)) == 1 and sum(a < 0.9 for a in ok(a12g)) == 11
M['SsmPtwoA'] = f"{min(a for (n, a), v in gr.items() if n == a12 and all(x['full_type'] == 'P1' and x['rom_type'] == 'P2' for x in v)):.2f}"; M['SsmDivA'] = f"{min(a for (n, a), v in gr.items() if n == a12 and any(x['rom_type'] == 'DIV' for x in v)):.2f}"; M['SsmGLastA'] = f"{max(low):.2f}"
(ROOT / 'ssm_macros.tex').write_text('% written by code/export_ssm_U12.py; do not edit\n' + ''.join(f'\\newcommand{{\\{k}}}{{{v}}}\n' for k, v in M.items()))
(ROOT / 'tables/ssm_census.tex').write_text('\\begin{tabular}{@{}lrrrrrrr@{}}\n\\toprule\nModel & $\\tau$ & $\\tau$, $A<50$ & $\\tau$, $A\\geq50$ & Spurious ap. & Ampl. & Divergent & Real ap. reproduced\\\\\\midrule\n' + ''.join(t + '\\\\\n' for t in tab) + '\\bottomrule\n\\end{tabular}\n')
print(M); print('\n'.join(tab))
