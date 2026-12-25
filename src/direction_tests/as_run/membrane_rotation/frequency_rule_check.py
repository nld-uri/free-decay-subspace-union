"""Track 5, R2-08: apply the chain's full-model-only frequency rule (predeclared operationalization)
to the three membrane probe candidates, using only the FULL rows of calibration_membrane_probe.json.
Writes frequency_rule_check.csv (one row per candidate) and frequency_rule_full_types.csv (every FULL probe record)."""
import os, sys, json, csv
from pathlib import Path
import numpy as np

OUT = Path(__file__).resolve().parent
S2 = Path(os.environ['STAGE2_DIR'])
d = json.load(open(S2 / 'calibration_membrane_probe.json'))
w = np.array(d['w_hat'])
cands = {'Om_185w1': 1.85 * w[0], 'Om_205w1': 2.05 * w[0], 'Om_110w7': 1.10 * w[6]}
TOL = 0.005
rows, recs = [], []
for tag, Om in cands.items():
    full = d['probe'][tag]['FULL']
    for j, r in enumerate(full):
        recs.append(dict(candidate=tag, Om=Om, j=j, A=r['A'], type=r['type']))
    best = None
    for i in range(13):
        for k in range(i, 13):
            dev = abs(2 * Om - (w[i] + w[k])) / (2 * Om)
            if best is None or dev < best[0]:
                best = (dev, i + 1, k + 1)
    hi = full[6:]
    isP = [r['type'].startswith('P') and r['type'][1:].isdigit() for r in hi]
    types_hi = sorted(set(r['type'] for r in hi))
    rows.append(dict(candidate=tag, Om=Om, nearest_combination=f'w{best[1]}+w{best[2]}', rel_dev=best[0],
                     combination_resonance=best[0] < TOL, n_hi_amps=len(hi), full_periodic_hi=sum(isP),
                     full_aperiodic_hi=sum(r['type'] in ('CH', 'QP', 'UND') for r in hi),
                     n_distinct_types_hi=len(types_hi), types_hi=' '.join(types_hi)))
adm = [r for r in rows if not r['combination_resonance']]
adm.sort(key=lambda r: (-r['full_periodic_hi'], -r['n_distinct_types_hi']))
for r in rows:
    r['admissible_rule_a'] = not r['combination_resonance']
    r['selected_rule_b'] = bool(adm) and r['candidate'] == adm[0]['candidate']
    r['tie_on_periodic_count'] = sum(a['full_periodic_hi'] == r['full_periodic_hi'] for a in adm) > 1 if r['admissible_rule_a'] else None
for name, data in (('frequency_rule_check.csv', rows), ('frequency_rule_full_types.csv', recs)):
    with open(OUT / name, 'w', newline='') as f:
        wr = csv.DictWriter(f, fieldnames=list(data[0])); wr.writeheader(); wr.writerows(data)
for r in rows:
    print(r)
