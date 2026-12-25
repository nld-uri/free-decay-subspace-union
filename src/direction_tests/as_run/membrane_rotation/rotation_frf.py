"""Linear whole-field FRF error e_x (track 4 formulas, as copied in build_sweep_bases.py) at Omega for every
rotation-study unit, with the mean state distance at A = 10 from records_scored.csv. Writes rotation_frf.csv."""
import os, sys, json, csv
from pathlib import Path
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
S2 = Path(os.environ['STAGE2_DIR'])
sys.path.insert(0, str(S2))
import membrane_common as mc  # noqa: E402
src = (OUT / 'build_sweep_bases.py').read_text()
exec(src[src.index('# ---- copied unchanged'):src.index('# -----------------------------------------------------')])

proto = json.load(open(S2 / 'membrane_protocol.json'))
mem = mc.build_membrane_system(**proto['m_args'])
K, g, b, Om = mem['K'], mem['g'], mem['b'], float(proto['Om'])
R = pd.read_csv(OUT / 'records_scored.csv', low_memory=False)
sd0 = R[R.j == 0].groupby(['case', 'unit']).state_distance.mean()
rows = []
for case in ('M1', 'M2'):
    C = mem['sys_' + case].C
    z = np.load(OUT / f'bases_rot_{case}.npz')
    for u in z.files:
        Xf, Xr = frf_set(K, C, z[u], b, g, np.array([Om]))  # noqa: F821
        ex, eg, eb = errs(Xf, Xr, b, g)  # noqa: F821
        rows.append(dict(case=case, unit=u, P=z[u].shape[1], e_x=float(ex[0]), e_g=float(eg[0]), e_b=float(eb[0]),
                         sd_A10=float(sd0.get((case, u), np.nan))))
with open(OUT / 'rotation_frf.csv', 'w', newline='') as f:
    wr = csv.DictWriter(f, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
d = pd.DataFrame(rows)
print(d[(d.e_x > 0.4) | (d.sd_A10 > 0.4)].round(4).to_string())
