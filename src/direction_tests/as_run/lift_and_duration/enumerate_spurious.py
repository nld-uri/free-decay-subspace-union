"""Enumerate spurious aperiodic records (2.05 w1 headline census): A >= 50, full model periodic
(same history), reduced CH/QP/UND. Reads stored census pickles (read-only) and cross-checks
against apriori_scores.json rows used by export_part1_counts_U12.py. Writes spurious_records.csv
and lift_inputs.npz (reduced and lifted end states)."""
import json, pickle, csv, hashlib, sys
from pathlib import Path
import numpy as np
PB = Path(__import__('os').environ['STUDY_WORKSPACE'])
AP = PB / 'apriori_comparator_2026-11-16'
CHAIN = {'M9F3': 'KRY12b', 'M10F2': 'KRY12a', 'FP12': 'LP12', 'U12a': 'U12a', 'M10U2': 'SHB12',
         'MD12': 'MD12', 'M10S2': 'MC12', 'CB12': 'CB12', 'POD12': 'POD12', 'SOD12': 'SOD12', 'MT12': 'MT12'}
CDIR = {'KRY12b': AP/'census/KRY12b', 'KRY12a': AP/'census/KRY12a', 'LP12': AP/'census/LP12', 'SHB12': AP/'census/SHB12',
        'MC12': AP/'census/MC12', 'CB12': AP/'census/CB12',
        'U12a': PB/'bundle_svd_check_2026-11-12/census12/U12a', 'MD12': PB/'bundle_svd_check_2026-11-12/census12/MD12',
        'POD12': PB/'bundle_svd_check_2026-11-12/census12/POD12', 'MT12': PB/'bundle_svd_check_2026-11-12/census12/MT12',
        'SOD12': PB/'sod_comparator_2026-11-15/census/SOD12'}
FULLDIRS = [PB/'bundle_svd_check_2026-11-12/shadow_study/results/census/FULL', AP/'shadow_apriori/results/census/FULL']
BASIS_SRC = {'KRY12b': (AP/'apriori_bases.npz', 'KRY12b'), 'KRY12a': (AP/'apriori_bases.npz', 'KRY12a'),
             'SHB12': (AP/'apriori_bases.npz', 'SHB12'), 'MC12': (AP/'apriori_bases2.npz', 'MC12'),
             'CB12': (AP/'apriori_bases3.npz', 'CB12'), 'LP12': (AP/'apriori_bases3.npz', 'LP12'),
             'U12a': (PB/'bundle_svd_check_2026-11-12/ladder_bases.npz', 'U12a'), 'MD12': (PB/'bundle_svd_check_2026-11-12/ladder_bases.npz', 'MD12'),
             'POD12': (PB/'bundle_svd_check_2026-11-12/ladder_bases.npz', 'POD12'), 'MT12': (PB/'bundle_svd_check_2026-11-12/ladder_bases.npz', 'MT12'),
             'SOD12': (PB/'sod_comparator_2026-11-15/sod_bases.npz', 'SOD12')}
PERIODIC = lambda t: t.startswith('P') and t[1:].isdigit()
APER = ('CH', 'QP', 'UND')
ICS = ['rest', 'down', 'up', 'rand1', 'rand2']
out = Path(sys.argv[1] if len(sys.argv) > 1 else '.')
S = json.load(open(AP/'apriori_scores.json'))
# full census: both stored copies, check identical types
full = {}
for fd in FULLDIRS:
    for p in sorted(fd.glob('*.pkl')):
        r = pickle.load(open(p, 'rb'))['record']; k = (r['j'], r['ic'])
        if k in full: assert full[k]['type'] == r['type'], (fd, k)
        else: full[k] = r
print('full records', len(full))
rows = []; Zr = []; Zl = []; Zfull = []
for name, key in CHAIN.items():
    srows = {(r['j'], r['ic']): r for r in S[key]['rows']}
    for p in sorted(CDIR[key].glob('*.pkl')):
        d = pickle.load(open(p, 'rb')); r = d['record']; k = (r['j'], r['ic'])
        assert srows[k]['red'] == r['type'] and srows[k]['full'] == full[k]['type'], (name, k)
        if r['A'] >= 50 and PERIODIC(full[k]['type']) and r['type'] in APER:
            rows.append(dict(basis=name, unit=key, j=r['j'], ic=r['ic'], A=r['A'], full_type=full[k]['type'],
                             red_type=r['type'], red_type_orig=r.get('type_orig', ''), lyap=r.get('lyap', [np.nan])[0],
                             mismatch_min=r.get('mismatch_min', np.nan), red_wall_s=r['wall'], file=str(p.relative_to(PB)),
                             file_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
                             _zr=np.r_[r['z_end_red']], _zl=np.r_[r['z_end']], _zf=np.r_[full[k]['z_end']]))
    n = sum(1 for x in rows if x['basis'] == name)
    assert n == S[key]['all']['aper'], (name, n, S[key]['all']['aper'])
    print(name, n, len({x['j'] for x in rows if x['basis'] == name}))
rows.sort(key=lambda x: (list(CHAIN).index(x['basis']), x['j'], ICS.index(x['ic'])))
for i, x in enumerate(rows): x['idx'] = i
np.savez(out/'lift_inputs.npz', z_end_red=np.array([x.pop('_zr') for x in rows]), z_end_lift=np.array([x.pop('_zl') for x in rows]),
         z_end_full_census=np.array([x.pop('_zf') for x in rows]), idx=np.arange(len(rows)))
with open(out/'spurious_records.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
