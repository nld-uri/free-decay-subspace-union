"""Track 6 extension bases (addendum_02_extension.md): every family at every admissible size in 10..16 (from out/admissibility.csv;
U, POD, BR at every size), built with the builders of compute_metrics.py; writes bases_holdext_<case>.npz.
Usage: python build_ext_bases.py <eng_paper_dir> <out_dir>"""
import os
for _k in ['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMBA_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ[_k] = '1'
import sys, json
from pathlib import Path
import numpy as np
import pandas as pd
PAPER = Path(sys.argv[1]); OUT = Path(sys.argv[2]); S2 = PAPER / 's2'
sys.path.insert(0, str(S2)); sys.dont_write_bytecode = True
import membrane_common as mc  # noqa: E402
gc = mc.gc
HERE = Path(__file__).resolve().parent
src = open(HERE / 'compute_metrics.py').read()
exec(src[src.index('def free_decay_data'):src.index("PMIN = {'MF3'")])
proto = json.load(open(S2 / 'membrane_protocol.json'))
mem = mc.build_membrane_system(**proto['m_args'])
K, V, g, b = mem['K'], mem['V'], mem['g'], mem['b']
Kig, Kib, Kg = np.linalg.solve(K, g), np.linalg.solve(K, b), K @ g
wp, Vp = mc.pinned_modes(K, g)
adm = pd.read_csv(HERE / 'out/admissibility.csv')
done = pd.read_csv(HERE / 'holdout_units_by_case.csv')
for case in ('M1', 'M2'):
    sysd = mem['sys_' + case]; C = sysd.C
    U36, POD36, _, _, _ = free_decay_data(sysd, mem)
    B = {}
    for fam in ['MT', 'MF3', 'MF2', 'MS2', 'MD', 'FP', 'CB', 'BRso', 'BRfo', 'U', 'POD']:
        for P in range(10, 17):
            if fam not in ('U', 'POD', 'BRso', 'BRfo'):
                a = adm[(adm.case == case) & (adm.family == fam) & (adm.P == P)]
                if not bool(a.admissible.values[0]):
                    continue
            u = f'HO_{fam}_P{P}'
            if ((done.case == case) & (done.unit == u)).any():
                continue
            if fam == 'U': Q = U36[:, :P]
            elif fam == 'POD': Q = POD36[:, :P]
            elif fam in ('BRso', 'BRfo'):
                BRfo, BRso = mc.build_br_bases(K, C, b, g, P=P); Q = BRso if fam == 'BRso' else BRfo
            else: Q = membrane_family(fam, P, V, Vp, Kig, Kib, g, Kg)
            assert Q.shape == (36, P), (u, Q.shape)
            B[u] = Q
    np.savez(OUT / f'bases_holdext_{case}.npz', **B)
    print(case, len(B))
