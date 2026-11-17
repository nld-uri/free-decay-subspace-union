"""Dimension ladder on the rest history (49 scored records; one record = 0.020 in tau) for the explicit-shape families:
  two shapes : linear modes 1..P-2 + {K^-1 g, g};   three shapes: linear modes 1..P-3 + {K^-1 g, g, K g};   P = 9..12,
beside the stored rest-history ladders of the union, MT, MD, POD and SOD bases."""
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1])); import paths as PT
import sys, json, numpy as np
from pathlib import Path
H = PT.PB / 'apriori_comparator_2026-11-16'; PB = PT.PB; ST = PB / 'fix_exploration_2026-11-10/full_revised_study'
sys.path.insert(0, str(PT.ENGINE_CODE)); sys.path.insert(0, str(PB / 'sod_comparator_2026-11-15/code'))
import score_new_units as S0
out = {}
name = {**{f'KRa{P}': ('two', P) for P in (9, 10, 11)}, **{f'KRb{P}': ('three', P) for P in (9, 10, 11)}, 'KRY12a': ('two', 12), 'KRY12b': ('three', 12)}
for u, (fam, P) in name.items():
    red = {k: v for k, v in S0.load(H / 'census' / u).items() if k[1] == 'rest'}; assert len(red) == 51, (u, len(red)); s = S0.summ(S0.rows_of(red))
    out.setdefault(fam, {})[P] = dict(tau=s['tau'], full=s['full_matches'], n=s['n'], tau_A50=s['tau_A50'], aper=s['aper'], n_fullP_A50=s['n_fullP_A50'])
json.dump(out, open(PT.w(H / 'apriori_ladder.json'), 'w'), indent=1)
print('rest-history ladder (tau; spurious aperiodic of 17 in parentheses)')
for fam in ('two', 'three'): print(f"  {fam:5s} shapes: " + '   '.join(f"P={P}: {out[fam][P]['tau']:.3f} ({out[fam][P]['aper']})" for P in (9, 10, 11, 12)))
print('  stored for comparison: Union 0.592, 0.612, 0.796, 0.816; MD 0.592, 0.571, 0.612, 0.694; POD 0.653, 0.673, 0.673, 0.633; SOD 0.510, 0.531, 0.551, 0.531; MT 0.510, 0.490, 0.469, 0.510')
