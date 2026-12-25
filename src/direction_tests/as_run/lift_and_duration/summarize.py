"""Summaries for Track 3, computed only from stored per-task result files (results/lift, results/dur)
joined with spurious_records.csv and tasks.csv.  Writes lift_records.csv, duration_records.csv,
shadowing.npz, summary_tables.csv and summary.md."""
import csv, pickle, json, sys
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parents[1]
rows = list(csv.DictReader(open(H/'spurious_records.csv')))
tasks = {(t['mode'], int(t['idx'])): t['set'] for t in csv.DictReader(open(H/'tasks.csv'))}
if (H/'tasks_g14.csv').exists():          # addendum 1: post hoc tasks
    for t in csv.DictReader(open(H/'tasks_g14.csv')):
        tasks.setdefault((t['mode'], int(t['idx'])), t['set'])
per = lambda t: t.startswith('P') and t[1:].isdigit()
APER = ('CH', 'QP', 'UND')
BASES = ['M9F3', 'M10F2', 'FP12', 'U12a', 'MD12', 'M10S2', 'CB12', 'POD12', 'SOD12', 'MT12']
def g(d, k, i=None, default=''):
    v = d.get(k, default)
    if i is not None and isinstance(v, (list, tuple)): v = v[i] if len(v) > i else default
    return v
lift, dur, shadow = [], [], {}
for (mode, idx), st in sorted(tasks.items(), key=lambda x: x[0][1]):
    p = H/'results'/mode/f'{idx:03d}.pkl'
    if not p.exists() or p.stat().st_size == 0: continue   # zero-byte = addendum-1 placeholder, not done
    o = pickle.load(open(p, 'rb')); rec = o['record']; r = rows[idx]
    base = dict(idx=idx, set=st, basis=r['basis'], unit=r['unit'], j=r['j'], ic=r['ic'], A=f"{float(r['A']):.4f}",
                full_type=r['full_type'], red_type=r['red_type'], red_lyap=r['lyap'])
    tc = rec.get('transient_check', {})
    common = dict(type=rec['type'], type_orig=rec.get('type_orig', ''), period=rec.get('period', ''),
                  lyap=g(rec, 'lyap', 0), lyap_h1=g(rec, 'lyap', 1), lyap_h2=g(rec, 'lyap', 2),
                  mismatch_min=rec.get('mismatch_min', ''), mult_max=rec.get('mult_max', ''),
                  tc_converged=tc.get('converged', ''), tc_stable=tc.get('stable', ''), tc_mult_max=tc.get('mult_max', ''),
                  periodic=int(per(rec['type'])), aperiodic=int(rec['type'] in APER), div=int(rec['type'] == 'DIV'),
                  wall_s=round(o['wall_task'], 2), start=o['start'], end=o['end'])
    if mode == 'lift':
        d = o.get('dist_to_full_census_orbit', '')
        same = int(per(rec['type']) and rec['type'] == r['full_type'] and d != '' and d < 1e-3)
        sd = o.get('shadow_dist'); sf = o.get('shadow_outfrac')
        ex = dict(dist_to_full_census_orbit=d, same_solution_as_full_census=same)
        if sd is not None:
            first = np.where(sd > 0.1)[0]
            ex.update(shadow_dist_T1=sd[1], shadow_dist_T10=sd[10], shadow_dist_T50=sd[50], shadow_dist_T100=sd[100],
                      shadow_first_T_dist_gt_0p1=(int(first[0]) if first.size else ''),
                      shadow_outfrac_T1=sf[1], shadow_outfrac_T10=sf[10], shadow_outfrac_T100=sf[100])
            shadow[idx] = (sd, sf, o['shadow_x29_full'], o['shadow_x29_red'])
        lift.append({**base, **{'lift_' + k: v for k, v in common.items()}, **ex})
    else:
        dur.append({**base, **{'dur_' + k: v for k, v in common.items()}, 'red_mismatch_min': r['mismatch_min']})
def wcsv(name, L):
    if not L: return
    keys = list(dict.fromkeys(k for x in L for k in x))
    with open(H/name, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(L)
wcsv('lift_records.csv', lift); wcsv('duration_records.csv', dur)
if shadow:
    ks = sorted(shadow)
    np.savez(H/'shadowing.npz', idx=np.array(ks), dist=np.array([shadow[k][0] for k in ks]),
             outfrac=np.array([shadow[k][1] for k in ks]), x29_full=np.array([shadow[k][2] for k in ks]),
             x29_red=np.array([shadow[k][3] for k in ks]))
# ---- summary tables (records and amplitudes) ----
def tally(L, pre, subset=None):
    out = []
    for b in BASES + ['ALL']:
        X = [x for x in L if (b == 'ALL' or x['basis'] == b) and (subset is None or x['set'] == subset)]
        if not X: continue
        amps = lambda Y: len({(y['basis'], y['j']) for y in Y})
        P = [x for x in X if x[pre + 'periodic'] == 1]; A = [x for x in X if x[pre + 'aperiodic'] == 1]
        D = [x for x in X if x[pre + 'div'] == 1]
        row = dict(test=pre.strip('_'), set=subset or 'all', basis=b, records=len(X), instances=amps(X),
                   periodic_records=len(P), periodic_instances=amps(P), aperiodic_records=len(A), aperiodic_instances=amps(A),
                   div_records=len(D), share_periodic_records=(round(len(P)/(len(X)-len(D)), 4) if len(X) > len(D) else ''),
                   aperiodic_CH=sum(x[pre + 'type'] == 'CH' for x in A), aperiodic_QP=sum(x[pre + 'type'] == 'QP' for x in A),
                   aperiodic_UND=sum(x[pre + 'type'] == 'UND' for x in A))
        if pre == 'lift_':
            row['same_solution_records'] = sum(x['same_solution_as_full_census'] for x in X)
            row['instances_all_lifts_periodic'] = len({(x['basis'], x['j']) for x in X}) - amps(A)
        out.append(row)
    return out
T = tally(lift, 'lift_', 'primary') + tally(lift, 'lift_') + tally(dur, 'dur_', 'primary')
wcsv('summary_tables.csv', T)
print(json.dumps(dict(n_lift=len(lift), n_dur=len(dur)), indent=0))
