"""Track 6: held-out plan (predeclaration Sect. 7 with addendum_holdout.md rules A1-A3). Reads posthoc/selection.csv,
posthoc/predictions.csv, posthoc/pstar.csv, out/metrics_all.csv; writes holdout_plan.csv (one row per case and family:
selected rule, P_pred at 1.10 w7, lower / upper run sizes, persistence interval) and holdout_units.txt.
Usage: python make_holdout_plan.py <p_rule dir>"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

D = Path(sys.argv[1])
sel = pd.read_csv(D / 'posthoc/selection.csv')
rule = sel[sel.selected].rule.values[0]
pred = pd.read_csv(D / 'posthoc/predictions.csv')
pst = pd.read_csv(D / 'posthoc/pstar.csv')
met = pd.read_csv(D / 'out/metrics_all.csv')
PMIN = {'MF3': 3, 'MF2': 2, 'MS2': 2}
rows, units = [], []
for case in ('M1', 'M2'):
    for fam in ['MT', 'MF3', 'MF2', 'MS2', 'MD', 'FP', 'CB', 'BRso', 'BRfo', 'U', 'POD']:
        d = met[(met.system == 'membrane') & (met.case == case) & (met.Om_tag == '110w7') & (met.family == fam)]
        sizes = sorted(d[d.buildable.astype(bool) & d.admissible.astype(bool)].P.astype(int))
        q = pred[(pred.system == 'membrane') & (pred.case == case) & (pred.Om_tag == '110w7') & (pred.family == fam) & (pred.rule == rule)]
        pp = q.P_pred.values[0]
        p185 = pred[(pred.system == 'membrane') & (pred.case == case) & (pred.Om_tag == '185w1') & (pred.family == fam) & (pred.rule == rule)].P_pred.values[0]
        ps = pst[(pst.system == 'membrane') & (pst.case == case) & (pst.family == fam)].iloc[0]
        r = dict(case=case, family=fam, rule=rule, P_pred_185w1=p185, admissible_buildable=' '.join(map(str, sizes)),
                 persist_L=ps.prim_L, persist_U=ps.prim_U, persist_tag=ps.prim_tag)
        if pd.isna(pp):  # A1: not reached -> inadequate at every buildable size; run the largest buildable admissible size and the one 2 below
            pb = sizes[-1]
            low = max([s for s in sizes if s <= pb - 2])
            r.update(P_pred='not reached', lower=low, at=pb, upper='', at_kind='largest buildable (A1)', run_sizes=f'{low} {pb}')
        else:
            pp = int(pp)
            lows = [s for s in sizes if s <= pp - 2 and s >= PMIN.get(fam, 1)]
            low = max(lows) if lows else ''
            ups = [s for s in sizes if pp + 2 <= s <= 36]
            if pp >= 35 or not ups:
                up, up_kind = 'full', 'full model, adequate by definition, not run (A2/Sect. 7)'
            else:
                up, up_kind = ups[0], 'run'
            at_run = pp < 36  # A3: P_pred = 36 is the full space
            run = [s for s in (low, pp if at_run else None, up if up != 'full' else None) if s not in ('', None)]
            r.update(P_pred=pp, lower=low, at=pp if at_run else 'full', upper=up, at_kind='run' if at_run else 'full space (A3), not run',
                     upper_kind=up_kind, run_sizes=' '.join(map(str, run)))
        for s in r['run_sizes'].split():
            units.append((case, f'HO_{fam}_P{s}'))
        rows.append(r)
pd.DataFrame(rows).to_csv(D / 'holdout_plan.csv', index=False)
with open(D / 'holdout_units.txt', 'w') as f:
    f.write('\n'.join(sorted({u for _, u in units})) + '\n')
with open(D / 'holdout_units_by_case.csv', 'w') as f:
    f.write('case,unit\n' + ''.join(f'{c},{u}\n' for c, u in units))
print(rule, len(units))
