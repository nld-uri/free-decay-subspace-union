"""Distributed-nonlinearity variants of the S5 chain (same masses, linear stiffness, damping, forcing mass 21, frequency, grid).
  FND : the S5 spring law 0.4 s^2 + s^3 under EVERY mass (nonlinear foundation); force directions e_1..e_40.
  FPU : the law 0.4 d^2 + d^3 in every COUPLING spring, d = extension (41 springs incl. the two wall springs); directions e_j - e_(j-1).
The point-nonlinearity chain S5 is recovered by one element at mass 29."""
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1])); import paths as PT
import sys, numpy as np
from pathlib import Path
H = PT.PB / 'distributed_probe_2026-11-17'; PB = PT.PB; ST = PB / 'fix_exploration_2026-11-10/full_revised_study'
sys.path.insert(0, str(PT.ENGINE_CODE)); import engine as E; gc = E.gc
N = 40
def directions(variant):
    I = np.eye(N)
    if variant == 'FND': return [I[:, j] for j in range(N)]
    if variant == 'FPU': return [I[:, 0]] + [I[:, j] - I[:, j - 1] for j in range(1, N)] + [-I[:, N - 1]]
    raise ValueError(variant)
def system(variant):
    s5 = E.model('FULL')[0]; el = []
    for g in directions(variant): el += [(g, .4, 2), (g, 1., 3)]
    return gc.ForcedSystem(s5.K.copy(), s5.C.copy(), s5.b.copy(), elements=el, name='S5_' + variant)
