"""Score every sweep record (new and reused stored) with the frozen rules (score_new_units.rows_of -> score_numeric.record_score),
against the stored five-history full-model reference. Writes per_record.csv (one row per basis x amplitude, rest start, A >= 50)
and records_arrays_<unit>.npz (strobe and dense states of the new records). Run from the workspace repo root: python p_sweep/score_sweep.py <TREE>"""
import os, sys, csv, pickle, hashlib, numpy as np
from pathlib import Path
HERE = Path(__file__).resolve().parent; REPO = HERE.parent; TREE = Path(sys.argv[1])
sys.path.insert(0, str(REPO / 'src')); sys.path.insert(0, str(REPO / 'src' / 'engine' / 'code')); sys.path.insert(0, str(REPO / 'src' / 'comparators_sod'))
import score_new_units as S0   # frozen scorer wrapper (loads FULL census and reference)
import engine as E
PH = (E.RUN / 'protocol.sha256').read_text().strip()
FAM = {'MF3': 'g-holding', 'U': 'g-holding', 'MF2': 'g-holding-secondary', 'MT': 'standard', 'MD': 'standard', 'POD': 'standard', 'SOD': 'standard', 'CB': 'standard', 'MS2': 'standard'}
def fam_P(u):
    for f in ('MF3_', 'MF2_', 'MS2_'):
        if u.startswith(f): return f[:-1], int(u[len(f):])
    for f in ('POD', 'SOD', 'MT', 'MD', 'CB', 'U'):
        if u.startswith(f) and u[len(f):].isdigit(): return f, int(u[len(f):])
    raise KeyError(u)
LR = TREE / 'bundle_svd_check_2026-11-12/ladder_rest'; VR = TREE / 'bundle_svd_check_2026-11-12/variant_rest'
FX = TREE / 'fix_exploration_2026-11-10/full_revised_study/results/census'; SO = TREE / 'sod_comparator_2026-11-15/census'; AP = TREE / 'apriori_comparator_2026-11-16/census'
STORED = {}
for P in (9, 10, 11, 12):
    for k in ('MT', 'MD', 'POD'): STORED[f'{k}{P}'] = LR / f'{k}{P}'
    STORED[f'SOD{P}'] = SO / f'SOD{P}'
for P in (10, 11, 12): STORED[f'U{P}'] = LR / f'U{P}a'
for k in ('MT', 'MD', 'POD'): STORED[f'{k}14'] = VR / f'{k}14'; STORED[f'{k}15'] = FX / f'{k}15'
for P in (9, 10, 11): STORED[f'MF2_{P}'] = AP / f'KRa{P}'; STORED[f'MF3_{P}'] = AP / f'KRb{P}'
STORED.update({'MF2_12': AP / 'KRY12a', 'MF3_12': AP / 'KRY12b', 'CB12': AP / 'CB12', 'MS2_12': AP / 'MC12'})
SIDE = {'U9b_stored': LR / 'U9b'}
CHECK = {'chk_MF3_12': 'MF3_12', 'chk_MT12': 'MT12', 'chk_MD12': 'MD12', 'chk_POD12': 'POD12'}
B = np.load(HERE / 'sweep_bases.npz')
JS = list(range(32, 51))
def load_unit(d):
    recs = {}
    for j in JS:
        p = Path(d) / f'rest_{j:02d}.pkl'
        if not p.exists() or p.stat().st_size == 0: continue   # empty = placeholder of a pending record (runner 2)
        dd = pickle.load(open(p, 'rb')); recs[(j, 'rest')] = dd['record']; recs[(j, 'rest')]['_path'] = str(p); recs[(j, 'rest')]['_ph'] = dd.get('protocol_hash')
    return recs
units = []
for u in B.files: units.append((u, 'stored' if u in STORED else 'new', STORED.get(u, HERE / 'records' / u)))
for u, d in SIDE.items(): units.append((u, 'stored', d))
for u in CHECK: units.append((u, 'check', HERE / 'records' / u))
rows = []; missing = []
(HERE / 'arrays').mkdir(exist_ok=True)
for u, src, d in units:
    red = load_unit(d)
    if len(red) < len(JS): missing.append((u, len(red)))
    if not red: continue
    sc_rows = {(r['j'], r['ic']): r for r in S0.rows_of(red)}
    alt = {}
    for tol in (0.45, 0.55):   # lead's disclosure rule (7 Dec): tau also at state tolerance 0.45 and 0.55; frozen 0.5 is the scored value
        S0.sc.STATE_TOL = tol; alt[tol] = {(r['j'], r['ic']): r['score'] for r in S0.rows_of(red)}
    S0.sc.STATE_TOL = 0.5
    fullrec = {(rf['j'], rf['ic']): rf for rf in S0.cenF['records']}
    f, P = ('U', 9) if u == 'U9b_stored' else fam_P(CHECK.get(u, u))
    arrays = {}
    for (j, ic), rr in sorted(red.items()):
        s = sc_rows[(j, ic)]; per = rr['type'][1:] if rr['type'].startswith('P') and rr['type'][1:].isdigit() else ''
        fullP = s['full'].startswith('P') and s['full'][1:].isdigit()
        lyap = rr.get('lyap'); lyap = np.atleast_1d(np.asarray(lyap, float)) if lyap is not None else np.array([])
        rows.append(dict(unit=u, family=f, P=P, group='check' if src == 'check' else ('side' if u in SIDE else FAM[f]), source=src,
                         record_path=os.path.relpath(rr['_path'], TREE) if str(rr['_path']).startswith(str(TREE)) else os.path.relpath(rr['_path'], HERE),
                         protocol_hash_ok=rr['_ph'] == PH, j=j, A=rr['A'], history=ic, full_type=s['full'], red_type=rr['type'], red_period=per,
                         score=s['score'], score_tol045=alt[0.45][(j, ic)], score_tol055=alt[0.55][(j, ic)],
                         state_distance=(S0.sc.state_distance(fullrec[(j, ic)], rr, S0.ref['x_ref'], S0.sc.cls(fullrec[(j, ic)])[1])
                                         if isinstance(S0.sc.cls(fullrec[(j, ic)]), tuple) and S0.sc.cls(rr) == S0.sc.cls(fullrec[(j, ic)]) else ''),
                         why=s['why'], pointwise_err=s['err'], full_periodic=fullP,
                         spurious_aperiodic=bool(fullP and rr['type'] in ('CH', 'QP', 'UND')), spurious_CH=bool(fullP and rr['type'] == 'CH'),
                         lyap_values=' '.join('%.6g' % x for x in lyap), mult_max=rr.get('mult_max'), mismatch_min=rr.get('mismatch_min'),
                         amp=rr.get('amp'), type_orig=rr.get('type_orig', ''), wall_s=rr.get('wall')))
        if src != 'stored':
            arrays.setdefault('j', []).append(j); arrays.setdefault('strobe_states_red', []).append(np.asarray(rr['strobe_states_red'], np.float32))
            arrays.setdefault('dense_states', []).append(np.asarray(rr['dense_states'], np.float32)); arrays.setdefault('z_end_red', []).append(np.asarray(rr['z_end_red'], float))
    if arrays:
        np.savez_compressed(HERE / 'arrays' / f'records_arrays_{u}.npz', **{k: np.stack(v) for k, v in arrays.items()}, basis_input=B[CHECK.get(u, u)], Phi_rom=np.linalg.qr(B[CHECK.get(u, u)])[0])   # Phi_rom: the basis the engine integrates on (galerkin_rom re-orthonormalizes by QR); lift with Phi_rom
with open(HERE / 'per_record.csv', 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print('rows', len(rows), 'units', len({r['unit'] for r in rows}), 'incomplete', missing, 'protocol hash mismatches', sum(not r['protocol_hash_ok'] for r in rows))
