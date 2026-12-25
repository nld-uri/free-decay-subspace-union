"""Track 6 extension summary (addendum_02_extension.md; descriptive, no verdict). Reads holdout_units.csv (written by
verdict_holdout.py from holdout_records_scored.csv, verdict + extension units), holdout_plan.csv and posthoc/pstar.csv.
Writes ext_table.csv: per case and family, spurious amplitudes at every run size at 1.10 w7, the 1.85 w1 counts at
10..16, the descriptive primary P* at 1.10 w7 over all run sizes (same definition as Sect. 5), and the rule-H prediction.
Usage: python ext_summary.py <p_rule dir>"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

D = Path(sys.argv[1])
U = pd.read_csv(D / 'holdout_units.csv'); plan = pd.read_csv(D / 'holdout_plan.csv', dtype=str); pst = pd.read_csv(D / 'posthoc/pstar.csv')
rows = []
for r in plan.itertuples():
    d = U[(U.case == r.case) & (U.family == r.family)].sort_values('P')
    sizes = list(d.P); c = list(d.spurious_amplitudes); a = [x <= 1 for x in c]
    pstar = None
    for i in range(len(sizes)):
        if a[i] and (i + 1 == len(sizes) or a[i + 1]):
            pstar = (sizes[i], 'end_point' if i + 1 == len(sizes) else ('left_censored' if i == 0 else 'finite'), sizes[i - 1] + 1 if i > 0 else None)
            break
    p = pst[(pst.system == 'membrane') & (pst.case == r.case) & (pst.family == r.family)].iloc[0]
    rows.append(dict(case=r.case, family=r.family, H_pred_110w7=r.P_pred,
                     sizes_110w7=' '.join(map(str, sizes)), spurious_amplitudes_110w7=' '.join(map(str, c)),
                     spurious_records_110w7=' '.join(map(str, d.spurious_records)), tau_110w7=' '.join(f'{t:.3f}' for t in d.tau),
                     scorable_amplitudes_110w7=int(d.scorable_amplitudes.iloc[0]),
                     pstar_110w7=('> ' + str(sizes[-1])) if pstar is None else pstar[0],
                     pstar_110w7_tag='right_censored' if pstar is None else pstar[1],
                     pstar_110w7_L='' if pstar is None or pstar[2] is None else pstar[2],
                     sizes_185w1=p.tested_admissible, spurious_amplitudes_185w1=p.spurious_amplitudes))
pd.DataFrame(rows).to_csv(D / 'ext_table.csv', index=False)
print(pd.DataFrame(rows)[['case', 'family', 'H_pred_110w7', 'sizes_110w7', 'spurious_amplitudes_110w7', 'pstar_110w7', 'pstar_110w7_tag']].to_string(index=False))
