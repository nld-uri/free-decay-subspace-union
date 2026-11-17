"""Breakdown of census agreement by forcing level and by the response class of the full model, at the original
forcing frequency (new_unit_scores.json) and at the two transfer frequencies (transfer_scores.json):
agreement below and above A = 50, agreement where the full model is periodic, how many of the full model's
aperiodic records each basis reproduces, and how many aperiodic responses each basis produces at A >= 50."""
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1])); import paths as PT
import json, numpy as np
from pathlib import Path
H = PT.PB / 'sod_comparator_2026-11-15'
isper = lambda t: t.startswith('P') and t[1:].isdigit()   # same rule as the census count of spurious aperiodic records
isap = lambda t: t in ('CH', 'QP', 'UND') or (t.startswith('P') and t[1:].isdigit() and int(t[1:]) > 7)
def brk(rows):
    sc = [r for r in rows if r['score'] is not None]; lo = [r for r in sc if r['A'] < 50]; hi = [r for r in sc if r['A'] >= 50]
    hp = [r for r in hi if isper(r['full'])]; fa = [r for r in sc if r['full'] in ('CH', 'QP')]; fah = [r for r in fa if r['A'] >= 50]
    m = lambda x: float(np.mean([r['score'] for r in x])) if x else None
    return dict(tau_lo=m(lo), n_lo=len(lo), tau_hi=m(hi), n_hi=len(hi), tau_hi_periodic=m(hp), n_hi_periodic=len(hp),
                full_aperiodic=len(fa), full_aperiodic_matched=sum(r['score'] == 1 for r in fa), full_aperiodic_hi=len(fah), full_aperiodic_hi_matched=sum(r['score'] == 1 for r in fah),
                rom_aperiodic_hi=sum(r['red'] in ('CH', 'QP', 'UND') for r in hi), rom_periodic_hi=sum(r['red'] not in ('CH', 'QP', 'UND') for r in hi),
                spurious_aperiodic_hi=sum(r['red'] in ('CH', 'QP', 'UND') for r in hp))
S = json.load(open(H / 'new_unit_scores.json')); T = json.load(open(H / 'transfer_scores.json')); out = {'original': {}, 'w3': {}, 'w2': {}}
for u in ('U12a', 'MT12', 'MD12', 'POD12', 'SOD12'):
    out['original'][u] = brk(S[u]['rows'])
    for tag in ('w3', 'w2'): out[tag][u] = brk(T[tag][u]['rows'])
json.dump(out, open(PT.w(H / 'response_class_breakdown.json'), 'w'), indent=1)
for k, o in out.items():
    print(k)
    for u, b in o.items(): print(f"  {u:6s} tau A<50 {b['tau_lo']:.3f} | A>=50 {b['tau_hi']:.3f} | full-periodic A>=50 {b['tau_hi_periodic']:.3f} (n={b['n_hi_periodic']}) | full aperiodic matched {b['full_aperiodic_matched']}/{b['full_aperiodic']} | ROM aperiodic at A>=50: {b['rom_aperiodic_hi']} of {b['n_hi']} | spurious {b['spurious_aperiodic_hi']}")
