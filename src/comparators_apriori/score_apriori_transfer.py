"""Scores the a priori bases at the transfer frequencies against the full-model census at the same frequency (original rules),
beside the stored transfer scores of U12a, MD12, MT12, POD12, SOD12."""
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1])); import paths as PT
import sys, pickle, json, numpy as np
from pathlib import Path
H = PT.PB / 'apriori_comparator_2026-11-16'; PB = PT.PB; ST = PB / 'fix_exploration_2026-11-10/full_revised_study'; SD = PB / 'sod_comparator_2026-11-15'
sys.path.insert(0, str(PT.ENGINE_CODE)); import engine as E; import analyze_results as AR; import score_numeric as sc
PR = json.load(open(SD / 'transfer_protocol.json')); full, _ = E.model('FULL'); OLD = json.load(open(SD / 'transfer_scores.json'))
def recs(d): return [pickle.load(open(p, 'rb'))['record'] for p in sorted(Path(d).glob('*.pkl'))]
def brk(rows):
    s = [r for r in rows if r['score'] is not None]; lo = [r for r in s if r['A'] < 50]; hi = [r for r in s if r['A'] >= 50]
    hp = [r for r in hi if r['full'].startswith('P') and r['full'][1:].isdigit()]; fa = [r for r in s if r['full'] in ('CH', 'QP')]
    m = lambda x: float(np.mean([r['score'] for r in x])) if x else None; e = [r['err'] for r in rows if r.get('err') is not None]
    return dict(tau=m(s), n=len(s), tau_lo=m(lo), tau_hi=m(hi), n_hp=len(hp), spur=sum(r['red'] in ('CH', 'QP', 'UND') for r in hp), n_fa=len(fa), fa_matched=sum(r['score'] == 1 for r in fa),
                rom_ap_hi=sum(r['red'] in ('CH', 'QP', 'UND') for r in hi), n_hi=len(hi), med_err=float(np.median(e)) if e else None, n_err=len(e))
out = {}
for tag, om in PR['frequencies'].items():
    F = recs(SD / 'transfer' / tag / 'FULL'); cen = {'records': F, 'spec': {'grid': E.GRID}}; ref = AR.reference(cen, []); o = {}
    for u in ('KRY12b', 'KRY12a', 'SHB12', 'CB12', 'LP12', 'MC12'):
        red = {(r['j'], r['ic']): r for r in recs(H / 'transfer' / tag / u)}
        if len(red) != 255: print(tag, u, 'incomplete', len(red)); continue
        rows = []
        for rf in F:
            rr = red[(rf['j'], rf['ic'])]; s, why = sc.record_score('S5', ref, rf, rr)
            e = sc.pointwise_error(rf, rr, full) if (s == 1. and sc.cls(rf) == ('P', 1)) else None
            rows.append(dict(j=rf['j'], ic=rf['ic'], A=rf['A'], full=rf['type'], red=rr['type'], score=s, err=e))
        o[u] = dict(rows=rows, **brk(rows))
    for u in ('U12a', 'MD12', 'MT12', 'POD12', 'SOD12'): o[u] = dict(rows=OLD[tag][u]['rows'], **brk(OLD[tag][u]['rows']))
    for u in o:
        if u == 'U12a': continue
        a = {(r['j'], r['ic']): r['err'] for r in o['U12a']['rows'] if r['err'] is not None}; b = {(r['j'], r['ic']): r['err'] for r in o[u]['rows'] if r['err'] is not None}; c = sorted(set(a) & set(b))
        o[u]['U12a_minus_this'] = dict(dtau=o['U12a']['tau'] - o[u]['tau'], band=sc.band_tau(o['U12a']['tau'], o[u]['tau']), R=float(np.median([a[k] for k in c]) / np.median([b[k] for k in c])) if c else None, Nc=len(c))
    out[tag] = o
    print(f"\n{tag}  Om = {om:.5f}   full-model types {OLD[tag]['full_types']}")
    print(f"{'unit':7s} {'tau':>6s} {'A<50':>6s} {'A>=50':>6s} {'spur.ap':>8s} {'realAp':>7s} {'ROMap':>7s} {'medErr':>7s} {'dtau(U-x)':>9s} {'band':>8s} {'R':>6s}")
    for u in ('KRY12b', 'U12a', 'LP12', 'KRY12a', 'SHB12', 'MD12', 'CB12', 'MC12', 'MT12', 'SOD12', 'POD12'):
        if u not in o: continue
        b = o[u]; p = b.get('U12a_minus_this', {})
        print(f"{u:7s} {b['tau']:6.4f} {b['tau_lo']:6.3f} {b['tau_hi']:6.3f} {b['spur']:3d}/{b['n_hp']:<3d} {b['fa_matched']:3d}/{b['n_fa']:<3d} {b['rom_ap_hi']:3d}/{b['n_hi']:<3d} {b['med_err']:7.4f} {p.get('dtau', float('nan')):9.4f} {str(p.get('band', '')):>8s} {p.get('R') if p.get('R') is None else round(p['R'], 3)}")
json.dump(out, open(PT.w(H / 'apriori_transfer_scores.json'), 'w'), default=float)
