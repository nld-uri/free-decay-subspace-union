"""Scores the a priori comparator bases with the study's own rules (record_score, pointwise_error, bands) against the five-history
full-model reference, beside the stored scores of U12a, MT12, MD12, POD12, SOD12 and the replacement basis MDu84."""
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1])); import paths as PT
import sys, pickle, json, numpy as np
from pathlib import Path
H = PT.PB / 'apriori_comparator_2026-11-16'; PB = PT.PB; ST = PB / 'fix_exploration_2026-11-10/full_revised_study'
sys.path.insert(0, str(PT.ENGINE_CODE)); sys.path.insert(0, str(PB / 'sod_comparator_2026-11-15/code'))
import score_new_units as S0
def brk(rows):
    sc = [r for r in rows if r['score'] is not None]; fa = [r for r in sc if r['full'] in ('CH', 'QP')]; hi = [r for r in sc if r['A'] >= 50]; lo = [r for r in sc if r['A'] < 50]
    return dict(tau_lo=float(np.mean([r['score'] for r in lo])), full_aperiodic=len(fa), full_aperiodic_matched=sum(r['score'] == 1 for r in fa), rom_aperiodic_hi=sum(r['red'] in ('CH', 'QP', 'UND') for r in hi), n_hi=len(hi))
out = {}
for d in sorted((H / 'census').iterdir()):
    red = S0.load(d); rows = S0.rows_of(red); n = len(red)
    if n != 255: print(d.name, 'incomplete:', n); continue
    out[d.name] = dict(n_records=n, rows=rows, all=S0.summ(rows), rest=S0.summ([r for r in rows if r['ic'] == 'rest']), held=S0.summ([r for r in rows if r['ic'] != 'rest']), brk=brk(rows))
old = json.load(open(PB / 'sod_comparator_2026-11-15/new_unit_scores.json'))
for u in ('U12a', 'MD12', 'MDu84', 'POD12', 'MT12', 'SOD12'):
    out[u] = dict(n_records=255, rows=old[u]['rows'], all=old[u]['all'], rest=old[u]['rest'], held=old[u]['held'], brk=brk(old[u]['rows']))
# paired comparison with U12a on common matched P1 records, by the declared bands
import score_numeric as sc
def pair(a, b):
    ra = {(r['j'], r['ic']): r for r in out[a]['rows']}; rb = {(r['j'], r['ic']): r for r in out[b]['rows']}
    c = [k for k in ra if k in rb and ra[k]['err'] is not None and rb[k]['err'] is not None]
    R = float(np.median([ra[k]['err'] for k in c]) / np.median([rb[k]['err'] for k in c])) if c else None
    return dict(dtau=out[a]['all']['tau'] - out[b]['all']['tau'], R=R, Nc=len(c))
for u in list(out):
    if u != 'U12a': out[u]['U12a_minus_this'] = pair('U12a', u)
json.dump(out, open(PT.w(H / 'apriori_scores.json'), 'w'), default=float)
print(f"{'unit':7s} {'tau':>6s} {'held':>6s} {'full':>4s} {'A<50':>6s} {'A>=50':>6s} {'spur.ap':>8s} {'realAp':>7s} {'ROMap':>6s} {'medErr':>7s} {'N':>4s} {'dtau(U-x)':>9s} {'R':>6s}")
for u in ('KRY12b', 'LP12', 'CB12', 'MC12', 'U12a', 'KRY12a', 'SHB12', 'MDu84', 'MD12', 'POD12', 'SOD12', 'MT12'):
    if u not in out: continue
    a, b = out[u]['all'], out[u]['brk']; p = out[u].get('U12a_minus_this', {})
    print(f"{u:7s} {a['tau']:6.4f} {out[u]['held']['tau']:6.4f} {a['full_matches']:4d} {b['tau_lo']:6.3f} {a['tau_A50']:6.3f} {a['aper']:3d}/{a['n_fullP_A50']:<3d} {b['full_aperiodic_matched']:3d}/{b['full_aperiodic']:<3d} {b['rom_aperiodic_hi']:3d}/{b['n_hi']:<2d} {a['med_err']:7.4f} {a['n_err']:4d} {p.get('dtau', float('nan')):9.4f} {p.get('R') if p.get('R') is None else round(p['R'], 3)}")
