"""Leading-subspace comparison: for each variant, angles between its leading k union directions (k=10..14)
and the same k leading directions of the accepted 16-window union."""
import os, sys, json, numpy as np, scipy.linalg as sl
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS']: os.environ[k]='1'
from pathlib import Path
import sys as _sys; _sys.path.insert(0,str(Path(__file__).resolve().parents[1])); import paths as PT
H=PT.DATA; OUT=PT.out()

import importlib.util
_sys.path.insert(0,str(Path(__file__).resolve().parent)); import sm_basis as sm
ncvd=PT.import_ncvd()
masters=[0,2,3,4]
def union(rec,V,omega,nw):
    order=sm.reference_order(omega,masters); idn=sm.identify(rec['disp'],rec['vel'],rec['acc'],V[:,order],list(range(4)),n_windows=nw)
    F=[sm.robustness_svd(idn['masters'][m]['S3']) for m in range(4)]; F=[U[:,:r] for U,sv,r in F]
    Ua,s,_=np.linalg.svd(np.hstack(F),full_matrices=False); return Ua,s
D=np.load(PT.FREEDECAY/'rin_S5.npz'); V,om=D['V'],D['omega']; base={k:D[k] for k in D.files}
R=np.load(H/'release_s0.03162.npz'); new={k:R[k] for k in R.files}
cases={'16w (accepted)':(base,16),'12w':(base,12),'24w':(base,24),'new release s=0.0316':(new,16)}
U={k:union(r,V,om,nw) for k,(r,nw) in cases.items()}
ref=U['16w (accepted)'][0]; out={}
for name,(Ua,s) in U.items():
    row={}
    for k in range(8,15):
        if Ua.shape[1]>=k: row[k]=float(np.degrees(sl.subspace_angles(Ua[:,:k],ref[:,:k])).max())
    out[name]=dict(max_angle_deg_leading_k=row,sigma_hat_k=[float(f'{x:.3g}') for x in s[:15]])
    print(name, {k:f'{v:.3g}' for k,v in row.items()})
# is each variant's leading-12 span inside the others? largest principal angle matrix at k=12
names=list(U); M=[[float(np.degrees(sl.subspace_angles(U[a][0][:,:12],U[b][0][:,:12])).max()) for b in names] for a in names]
print('pairwise max angle at k=12 (deg):'); [print(f'  {a:22s}',[f'{x:.3g}' for x in r]) for a,r in zip(names,M)]
json.dump({'per_case':out,'pairwise_k12_deg':dict(names=names,M=M)},open(OUT/'second_release_spans.json','w'),indent=1)
