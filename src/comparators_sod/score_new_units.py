"""Scores the SOD comparator and the replacement bases with the study's own rules (record_score, pointwise_error),
against the five-history full-model reference. Five-history units: all 247 scored records, plus the split into the
rest history (used to screen the union cutoff) and the four held-out histories. Rest-only units: the 49 rest records."""
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1])); import paths as PT
import sys, pickle, json, numpy as np
from pathlib import Path
H = PT.PB / 'sod_comparator_2026-11-15'; PB = PT.PB; ST = PB / 'fix_exploration_2026-11-10/full_revised_study'
sys.path.insert(0, str(PT.ENGINE_CODE)); import engine as E; import analyze_results as AR; import score_numeric as sc
full, _ = E.model('FULL'); cenF = AR.census('FULL'); ref = AR.reference(cenF, [])
def load(d): return {(r['j'], r['ic']): r for r in (pickle.load(open(p, 'rb'))['record'] for p in sorted(Path(d).glob('*.pkl')))}
def rows_of(red):
    rows = []
    for rf in cenF['records']:
        rr = red.get((rf['j'], rf['ic']))
        if rr is None: continue
        s, why = sc.record_score('S5', ref, rf, rr)
        e = sc.pointwise_error(rf, rr, full) if (s == 1. and sc.cls(rf) == ('P', 1)) else None
        rows.append(dict(j=rf['j'], ic=rf['ic'], A=rf['A'], full=rf['type'], red=rr['type'], score=s, err=e, why=why))
    return rows
def summ(rows):
    S = [r['score'] for r in rows if r['score'] is not None]; hi = [r for r in rows if r['A'] >= 50 and r['score'] is not None]
    hp = [r for r in rows if r['A'] >= 50 and r['full'].startswith('P') and r['full'][1:].isdigit()]
    e = [r['err'] for r in rows if r['err'] is not None]
    return dict(tau=float(np.mean(S)), n=len(S), full_matches=sum(x == 1 for x in S), half=sum(x == .5 for x in S),
                tau_A50=float(np.mean([r['score'] for r in hi])), n_A50=len(hi), n_fullP_A50=len(hp),
                aper=sum(r['red'] in ('CH', 'QP', 'UND') for r in hp), ch=sum(r['red'] == 'CH' for r in hp),
                med_err=float(np.median(e)) if e else None, n_err=len(e))
if __name__ == '__main__':
    out = {}
    for d in sorted((H / 'census').iterdir()):
        red = load(d); rows = rows_of(red); n = len(red)
        o = dict(n_records=n, rows=rows, rest=summ([r for r in rows if r['ic'] == 'rest']))
        if n == 255: o.update(all=summ(rows), held=summ([r for r in rows if r['ic'] != 'rest']))
        out[d.name] = o
    old = json.load(open(PB / 'bundle_svd_check_2026-11-12/census12_scores.json'))['scores']
    for u in ('U12a', 'MT12', 'MD12', 'POD12'):
        rows = old[u]['rows']; out[u] = dict(n_records=255, rows=rows, all=summ(rows), rest=summ([r for r in rows if r['ic'] == 'rest']), held=summ([r for r in rows if r['ic'] != 'rest']))
    json.dump(out, open(PT.w(H / 'new_unit_scores.json'), 'w'), default=float)
    f = lambda s: f"{s['tau']:.4f} {s['full_matches']:3d}/{s['n']:<3d} hi {s['tau_A50']:.3f} aper {s['aper']:2d} (CH {s['ch']:2d}) of {s['n_fullP_A50']}  medErr {s['med_err'] if s['med_err'] is None else round(s['med_err'],4)} N {s['n_err']}"
    for u, o in out.items():
        print(f"{u:6s} n={o['n_records']:3d} | rest  {f(o['rest'])}")
        if 'all' in o: print(f"{'':13s}| all5  {f(o['all'])}\n{'':13s}| held4 {f(o['held'])}")
