"""Track 6 held-out verdict (predeclaration Sect. 7, addendum_holdout.md A1-A3), read only from stored files:
holdout_full_types.csv, holdout_records_scored.csv, holdout_plan.csv. Writes holdout_units.csv (per unit: spurious
amplitudes and records, CH-only, scorable, tau, adequacy), holdout_cells.csv (per case and family: pattern, hit,
persistence score) and holdout_verdict.csv.
Usage: python verdict_holdout.py <p_rule dir>"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

D = Path(sys.argv[1])
full = pd.read_csv(D / 'holdout_full_types.csv')
rec = pd.read_csv(D / 'holdout_records_scored.csv', dtype={'score': str})
plan = pd.read_csv(D / 'holdout_plan.csv', dtype=str)
per = lambda t: isinstance(t, str) and t.startswith('P') and t[1:].isdigit()
info = {}
for case, d in full.groupby('case'):
    hi = d[d.hi == 1]
    amps_periodic = hi.groupby('j').type.apply(lambda s: any(per(t) for t in s))
    info[case] = dict(full_hi_records=len(hi), full_hi_types=' '.join(f'{k}:{v}' for k, v in hi.type.value_counts().sort_index().items()),
                      n_amps_with_periodic_full=int(amps_periodic.sum()))
urows = []
for (case, u), d in rec.groupby(['case', 'unit']):
    assert len(d) == 75, (case, u, len(d))
    hi = d[(d.hi == 1) & d.full.apply(per) & d.score.notna() & (d.score != '')]
    sp = hi[hi.red.isin(['CH', 'QP', 'UND'])]
    sc = d[d.score.notna() & (d.score != '')]
    urows.append(dict(case=case, unit=u, family=d.family.iloc[0], P=int(d.P.iloc[0]), scorable_amplitudes=hi.j.nunique(), scorable_records=len(hi),
                      spurious_amplitudes=sp.j.nunique(), spurious_records=len(sp), spurious_CH_records=int((sp.red == 'CH').sum()),
                      tau=float(sc.score.astype(float).mean()), adequate=bool(sp.j.nunique() <= 1)))
U = pd.DataFrame(urows); U.to_csv(D / 'holdout_units.csv', index=False)
adq = {(r.case, r.family, r.P): r.adequate for r in U.itertuples()}
crows = []
for r in plan.itertuples():
    case, fam = r.case, r.family
    sizes = [int(s) for s in str(r.run_sizes).split()] if isinstance(r.run_sizes, str) else []
    missing = [s for s in sizes if (case, fam, s) not in adq]
    row = dict(case=case, family=fam, P_pred=r.P_pred, lower=r.lower, at=r.at, upper=r.upper, run_sizes=r.run_sizes,
               adequacy=' '.join(f'{s}:{"A" if adq.get((case, fam, s)) else ("N" if (case, fam, s) in adq else "?")}' for s in sizes))
    if missing:
        row.update(hit='incomplete', note='missing ' + ' '.join(map(str, missing))); crows.append(row); continue
    if r.P_pred == 'not reached':  # A1
        hit = all(not adq[(case, fam, s)] for s in sizes); note = 'A1: hit if inadequate at both'
    else:
        lo = int(float(r.lower)) if isinstance(r.lower, str) and r.lower not in ('', 'nan') else None
        at = None if r.at == 'full' else int(float(r.at))
        up = None if r.upper in ('full', '', 'nan') or not isinstance(r.upper, str) else int(float(r.upper))
        a_lo = adq[(case, fam, lo)] if lo is not None else False
        a_at = True if at is None else adq[(case, fam, at)]
        a_up = True if up is None else adq[(case, fam, up)]
        hit = (not a_lo) and a_at and a_up
        note = ''
        if (not a_lo) and (not a_at) and a_up:
            note = 'pattern N,N,A: P_pred+1 rule applies'
            p1 = int(float(r.P_pred)) + 1
            if (case, fam, p1) in adq:
                hit = adq[(case, fam, p1)]; note += f' (P_pred+1 = {p1} adequate: {hit})'
            else:
                hit = 'pending P_pred+1' if p1 < 36 else False
        elif a_lo:
            note = 'conservative miss (adequate at lower)' if a_at else 'adequate at lower, inadequate at P_pred'
    # persistence (primary P* interval at 1.85 w1)
    L, Up = float(r.persist_L), float(r.persist_U)
    pers = []
    for s in sizes:
        if s < L: pers.append(adq[(case, fam, s)] is False)
        elif np.isfinite(Up) and s >= Up: pers.append(adq[(case, fam, s)] is True)
    row.update(hit=hit, note=note, persistence_scored_sizes=len(pers), persistence_correct=sum(pers))
    crows.append(row)
C = pd.DataFrame(crows); C.to_csv(D / 'holdout_cells.csv', index=False)
vrows = []
for case in ('M1', 'M2'):
    c = C[C.case == case]
    hits = int((c.hit == True).sum())  # noqa: E712
    informative = info.get(case, {}).get('n_amps_with_periodic_full', 0) >= 8
    complete = not c.hit.isin(['incomplete', 'pending P_pred+1']).any()
    vrows.append(dict(case=case, **info.get(case, {}), informative=informative, cells=len(c), hits=hits, complete=complete,
                      passes_case=bool(informative and complete and hits >= 8)))
V = pd.DataFrame(vrows)
verdict = 'PASS' if V.passes_case.all() else ('INCOMPLETE' if not V.complete.all() else ('UNINFORMATIVE' if not V.informative.any() else 'FAIL'))
V['overall'] = verdict
V.to_csv(D / 'holdout_verdict.csv', index=False)
print(V.to_string(index=False)); print(C[['case', 'family', 'P_pred', 'adequacy', 'hit', 'note']].to_string(index=False))
