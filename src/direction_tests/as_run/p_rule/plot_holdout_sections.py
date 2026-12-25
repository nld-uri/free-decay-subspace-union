"""Track 6 look-check: strobe (Poincare) sections, g-coordinate displacement vs velocity, of the held-out spurious records that
decide cells, against the FULL record at the same amplitude and history (lifted strobe states stored by the engine).
Usage: python plot_holdout_sections.py <S2 dir> <fig path>"""
import sys, json, pickle
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
S2 = Path(sys.argv[1]); sys.path.insert(0, str(S2)); sys.dont_write_bytecode = True
from membrane_common import build_membrane_system
proto = json.load(open(S2 / 'membrane_protocol.json')); mem = build_membrane_system(**proto['m_args']); g = mem['g']; n = mem['n']
SEL = [('M1', 'HO_MT_P33', 'down', 23), ('M1', 'HO_MD_P34', 'rest', 22), ('M1', 'HO_CB_P34', 'down', 23), ('M1', 'HO_MS2_P33', 'down', 22),
       ('M1', 'HO_MF3_P31', 'up', 22), ('M1', 'HO_BRso_P21', 'rest', 20), ('M2', 'HO_MT_P33', 'down', 24), ('M2', 'HO_BRfo_P30', 'down', 18),
       ('M2', 'HO_BRso_P24', 'rest', 23), ('M2', 'HO_CB_P34', 'up', 23), ('M2', 'HO_FP_P12', 'up', 24), ('M1', 'HO_FP_P12', 'rest', 10)]
fig, axs = plt.subplots(3, 4, figsize=(15, 10))
for ax, (case, u, ic, j) in zip(axs.flat, SEL):
    for unit, col, ms in (('FULL', 'k', 14), (u, '#D95319', 3)):
        r = pickle.load(open(S2 / f'census_{case}' / unit / f'{ic}_{j:02d}.pkl', 'rb'))['record']
        S = np.asarray(r['strobe_states'], float)
        ax.scatter(S[:, :n] @ g, S[:, n:] @ g, s=ms, c=col, label=f"{unit} {r['type']} lyap={np.round(r.get('lyap'),3) if r.get('lyap') is not None else ''}")
    ax.set_title(f'{case} {u} {ic} j={j} A={proto["grid"][j]:.0f}', fontsize=9); ax.legend(fontsize=6); ax.set_xlabel('g^T x'); ax.set_ylabel('g^T v')
fig.tight_layout(); fig.savefig(sys.argv[2], dpi=100)
