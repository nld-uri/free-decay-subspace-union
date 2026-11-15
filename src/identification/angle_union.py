"""Two-stage union with an absolute angle cutoff: family SVD at relative 1e-3, then SVD of B=[U_m]
(B B^T = sum of family projectors); keep sigma_hat > tol_u (sigma_hat ~ theta/sqrt2 for near-shared pairs).
Also sequential deflation for comparison. Reads saved exploration results only."""
import numpy as np, json, itertools, scipy.linalg as sl
from pathlib import Path
import sys as _sys; _sys.path.insert(0,str(Path(__file__).resolve().parents[1])); import paths as PT
X=PT.EXPL; OUT=PT.out()
z=np.load(X/'identified_shapes.npz'); sh=z['shape']
D=json.load(open(X/'candidate_diagnostics.json'))['selections']
track={1:0,3:1,4:2,5:3}
def fam(arm):
    F={}
    for det in D[arm]['details']:
        M=np.array([sh[w][track[det['mode']],:] for w in det['windows']]).T; M/=np.linalg.norm(M,axis=0)
        U,s,_=np.linalg.svd(M,full_matrices=False); r=int((s/s[0]>1e-3).sum()); F[det['mode']]=U[:,:r]
    return F
def seq(F,order,tol):
    Q=np.zeros((40,0))
    for m in order:
        R=F[m]-Q@(Q.T@F[m]); u,s,_=np.linalg.svd(R,full_matrices=False); Q=np.column_stack([Q,u[:,s>tol]])
    return Q
info={}; new={}
for arm in ['all','checked','passed']:
    F=fam(arm); B=np.hstack([F[m] for m in (1,3,4,5)]); U,s,_=np.linalg.svd(B,full_matrices=False)
    row={'family_ranks':[F[m].shape[1] for m in (1,3,4,5)],'sigma_hat':[float(f'{x:.3g}') for x in s]}
    for tol in (1e-8,1e-4,1e-3,1e-2):
        r=int((s>tol).sum()); ranks={len(np.unique([seq(F,o,tol).shape[1]])) and seq(F,o,tol).shape[1] for o in itertools.permutations((1,3,4,5))}
        row[f'rank_abs_{tol:g}']=r; row[f'seq_ranks_{tol:g}']=sorted(ranks)
    info[arm]=row
    r=int((s>1e-3).sum()); new[f'U{r}_angle_{arm}']=U[:,:r]
    print(arm,row)
b=np.load(PT.STUDY/'bases.npz')
for k,Q in new.items():
    print(k,'max angle to CLEAN11 over common dims (deg) %.3g'%np.degrees(sl.subspace_angles(Q,b['CLEAN11'])).max() if Q.shape[1]<=11 else '')
json.dump(info,open(OUT/'angle_union_info.json','w'),indent=1); np.savez(OUT/'candidates_angle.npz',**new)
