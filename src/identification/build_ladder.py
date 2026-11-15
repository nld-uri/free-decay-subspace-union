"""All-window ladder: bundle SVD (P=9) and two-stage angle-cutoff unions at 1e-3/1e-4/1e-6 (P=10/11/12),
plus MT/MD/POD of the same dimension (leading columns of the stored nested 15-D bases)."""
import numpy as np, json
from pathlib import Path
import sys as _sys; _sys.path.insert(0,str(Path(__file__).resolve().parents[1])); import paths as PT
X=PT.EXPL; OUT=PT.out()
z=np.load(X/'identified_shapes.npz'); sh=z['shape']
det=json.load(open(X/'candidate_diagnostics.json'))['selections']['all']['details']
b=np.load(PT.STUDY/'bases.npz'); track={1:0,3:1,4:2,5:3}
S=[];F=[]
for d in det:
    M=np.array([sh[w][track[d['mode']],:] for w in d['windows']]).T; M/=np.linalg.norm(M,axis=0); S.append(M)
    U,s,_=np.linalg.svd(M,full_matrices=False); F.append(U[:,:int((s/s[0]>1e-3).sum())])
Ub,sb,_=np.linalg.svd(np.hstack(S),full_matrices=False); sb/=sb[0]; rb=int((sb>1e-3).sum())
Ua,sa,_=np.linalg.svd(np.hstack(F),full_matrices=False)
L={'U9b':Ub[:,:rb]}; assert rb==9
for tol,P in [(1e-3,10),(1e-4,11),(1e-6,12)]:
    assert int((sa>tol).sum())==P; L[f'U{P}a']=Ua[:,:P]
for P in (9,10,11,12):
    for k in ('MT','MD','POD'): L[f'{k}{P}']=b[f'{k}15'][:,:P]
for k,Q in L.items(): assert np.allclose(Q.T@Q,np.eye(Q.shape[1]),atol=1e-12),k
for k in ('MT','MD','POD'): assert np.allclose(L[f'{k}11'],b[f'{k}11'])
np.savez(OUT/'ladder_bases.npz',**L)
json.dump({'family_ranks':[f.shape[1] for f in F],'bundle_sv_rel':sb[:12].tolist(),'two_stage_sigma_hat':sa.tolist(),'units':list(L)},open(OUT/'ladder_info.json','w'),indent=1)
print('units',list(L))
