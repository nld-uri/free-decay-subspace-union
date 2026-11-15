"""Cheap reproduction checks (minutes, no census or continuation integration).

1. build_ladder.py rebuilds every ladder basis; projector differences to data/ladder_bases.npz < 1e-12.
2. score_census12.py rescoring of the stored five-history census reproduces the agreement tau of
   U12a, MD12, POD12, MT12 (paper: 0.8117, 0.6984, 0.6275, 0.5040) and data/census12_scores.json.

Outputs go to a temporary OUTPUT_ROOT; stored data are only read.
Usage:  python tools/check_reproduction.py
"""
import json, os, subprocess, sys, tempfile, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import paths as PT

def run(script, out):
    while os.getloadavg()[0] >= 12:      # launch gate used throughout the study
        time.sleep(20)
    env = dict(os.environ, OUTPUT_ROOT=str(out), DATA_ROOT=str(PT.DATA))
    t = time.time(); subprocess.run([sys.executable, str(PT.SRC / script)], env=env, check=True, stdout=subprocess.DEVNULL)
    return time.time() - t

failed = []
with tempfile.TemporaryDirectory() as tmp:
    out = Path(tmp)
    s = run('identification/build_ladder.py', out)
    A = np.load(out / 'ladder_bases.npz'); B = np.load(PT.DATA / 'ladder_bases.npz')
    assert sorted(A.files) == sorted(B.files)
    worst = max(np.abs(A[k] @ A[k].T - B[k] @ B[k].T).max() for k in B.files)
    print(f'[1] build_ladder: {len(B.files)} bases, max projector difference {worst:.2e} ({s:.0f} s)')
    if not worst < 1e-12: failed.append('build_ladder')

    s = run('scoring/score_census12.py', out)
    new = json.load(open(out / 'census12_scores.json')); old = json.load(open(PT.DATA / 'census12_scores.json'))
    paper = {'U12a': 0.8117, 'MD12': 0.6984, 'POD12': 0.6275, 'MT12': 0.5040}
    for u, tau in paper.items():
        t_new = new['scores'][u]['tau']; t_old = old['scores'][u]['tau']
        good = round(t_new, 4) == tau and abs(t_new - t_old) < 1e-12
        print(f'[2] score_census12 {u:5s}: tau {t_new:.4f} (paper {tau:.4f}, stored {t_old:.4f}) {"ok" if good else "MISMATCH"}')
        if not good: failed.append('tau_' + u)
    for k in ('MT12', 'MD12', 'POD12'):
        a, b = new['pairwise'][k], old['pairwise'][k]
        if not (abs(a['dtau'] - b['dtau']) < 1e-12 and abs(a['R'] - b['R']) < 1e-12 and a['Nc'] == b['Nc']):
            failed.append('pairwise_' + k)
    print(f'    pairwise U12a comparisons identical to stored: {not any(f.startswith("pairwise") for f in failed)} ({s:.0f} s)')
print('ALL CHECKS PASSED' if not failed else f'FAILED: {failed}')
sys.exit(1 if failed else 0)
