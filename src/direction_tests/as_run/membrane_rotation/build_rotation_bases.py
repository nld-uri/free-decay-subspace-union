"""Track 5: build rotation variants and rotation-invariant versions of the membrane bases.
Uses the stage-2 engine unchanged (membrane_common.py). Writes bases_rot_M1.npz, bases_rot_M2.npz,
rotation_angles.csv, basis_geometry.csv (principal angles to native, residuals of g, K^-1 g, K g).
"""
import os
for _k in ['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMBA_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ[_k] = '1'
import sys, json, csv
from pathlib import Path
import numpy as np

OUT = Path(__file__).resolve().parent
S2 = Path(os.environ['STAGE2_DIR'])
sys.path.insert(0, str(S2))
import membrane_common as mc  # noqa: E402

proto = json.load(open(S2 / 'membrane_protocol.json'))
mem = mc.build_membrane_system(**proto['m_args'])
K, V, w, g, b = mem['K'], mem['V'], mem['w'], mem['g'], mem['b']
Kig, Kib, Kg = np.linalg.solve(K, g), np.linalg.solve(K, b), K @ g

clusters, i = [], 0
while i < len(w):
    j = i + 1
    while j < len(w) and abs(w[j] - w[i]) < 1e-6 * w[i]:
        j += 1
    if j - i > 1:
        clusters.append(list(range(i, j)))
    i = j
assert all(len(c) == 2 for c in clusters)


def rotated_V(label):
    Vr = V.copy()
    angles = {}
    rng = np.random.default_rng(20261207 + int(label[1:])) if label.startswith('r') else None
    for c in clusters:
        B = V[:, c]
        if label == 'native':
            th = 0.0
        elif label in ('active', 'nodal'):
            Vr[:, c] = mc._active_degenerate_modes(w[c], B, g)
            if label == 'nodal':
                Vr[:, c] = Vr[:, c][:, ::-1]
            th = float('nan')
        else:
            th = float(rng.uniform(0.0, np.pi))
            R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
            Vr[:, c] = B @ R
        angles[tuple(c)] = th
    return Vr, angles


def angles_deg(A, B):
    Qa, _ = np.linalg.qr(A); Qb, _ = np.linalg.qr(B)
    s = np.linalg.svd(Qa.T @ Qb, compute_uv=False)
    return np.degrees(np.arccos(np.clip(s, -1, 1)))


res = lambda Q, v: float(np.linalg.norm(v - Q @ (Q.T @ v)) / np.linalg.norm(v))
labels = ['native', 'active', 'nodal'] + [f'r{k}' for k in range(1, 6)]
ang_rows, geo_rows = [], []
for lab in labels:
    _, a = rotated_V(lab)
    for c, th in a.items():
        ang_rows.append(dict(rotation=lab, cluster=f'{c[0]}-{c[1]}', w=float(w[c[0]]), theta_rad=th))

for case in ('M1', 'M2'):
    sysd = mem['sys_' + case]
    bases = {}
    for lab in labels:
        Vr, _ = rotated_V(lab)
        bases[f'M10F2__{lab}'] = mc.qr_cols([Vr[:, :10], Kig, g], 12)
        bases[f'M10S2__{lab}'] = mc.qr_cols([Vr[:, :10], Kig, Kib], 12)
        bases[f'MT12__{lab}'] = Vr[:, :12].copy()
        if lab in ('native', 'active') or lab.startswith('r'):
            dl = 'gal' if lab == 'active' else lab
            m2 = dict(mem); m2['V'] = Vr
            U, POD, dec = mc.build_free_decay_bases(sysd, m2, energy_scale=proto['decay_energy'], P=12)
            bases[f'U12__{dl}'] = U
            bases[f'POD12__{dl}'] = POD
            geo_rows.append(dict(case=case, unit=f'U12__{dl}', P=12, note=f"union rank@1e-6={dec['rank_1e6']}"))
    bases['M11F2'] = mc.qr_cols([V[:, :11], Kig, g], 13)
    bases['M9F2'] = mc.qr_cols([V[:, :9], Kig, g], 11)
    bases['M11S2'] = mc.qr_cols([V[:, :11], Kig, Kib], 13)
    bases['M9S2'] = mc.qr_cols([V[:, :9], Kig, Kib], 11)
    bases['MT13'] = V[:, :13].copy()
    bases['MT11'] = V[:, :11].copy()
    np.savez(OUT / f'bases_rot_{case}.npz', **bases)
    stored = np.load(S2 / f'bases_{case}.npz')
    rank_note = {r['unit']: r['note'] for r in geo_rows if r['case'] == case}
    geo_rows = [r for r in geo_rows if r['case'] != case]
    for name, Q in bases.items():
        fam = name.split('__')[0]
        a_st = angles_deg(Q, stored[fam]) if (fam in stored.files and '__' in name) else None
        geo_rows.append(dict(case=case, unit=name, P=Q.shape[1],
                             max_angle_to_stored_deg=None if a_st is None else float(a_st.max()),
                             res_g=res(Q, g), res_Kinv_g=res(Q, Kig), res_Kg=res(Q, Kg), res_Kinv_b=res(Q, Kib),
                             note=rank_note.get(name, '')))
    # invariance check of the invariant versions under every rotation
    for lab in labels[1:]:
        Vr, _ = rotated_V(lab)
        for name, Q2 in (('M11F2', mc.qr_cols([Vr[:, :11], Kig, g], 13)), ('M9F2', mc.qr_cols([Vr[:, :9], Kig, g], 11)),
                         ('M11S2', mc.qr_cols([Vr[:, :11], Kig, Kib], 13)), ('M9S2', mc.qr_cols([Vr[:, :9], Kig, Kib], 11)),
                         ('MT13', Vr[:, :13]), ('MT11', Vr[:, :11])):
            geo_rows.append(dict(case=case, unit=f'{name}@check_{lab}', P=Q2.shape[1],
                                 max_angle_to_stored_deg=float(angles_deg(Q2, bases[name]).max()), note='invariance check vs unrotated'))

with open(OUT / 'rotation_angles.csv', 'w', newline='') as f:
    wr = csv.DictWriter(f, fieldnames=list(ang_rows[0])); wr.writeheader(); wr.writerows(ang_rows)
keys = ['case', 'unit', 'P', 'max_angle_to_stored_deg', 'res_g', 'res_Kinv_g', 'res_Kg', 'res_Kinv_b', 'note']
with open(OUT / 'basis_geometry.csv', 'w', newline='') as f:
    wr = csv.DictWriter(f, fieldnames=keys); wr.writeheader(); wr.writerows(geo_rows)
print('clusters', clusters)
print('units per case', len(bases))
