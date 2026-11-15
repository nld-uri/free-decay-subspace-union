"""Variant bases under the declared rule (all windows, family 1e-3, union absolute 1e-6) for the
second-release check, plus MT14/MD14/POD14."""
import os, sys, json, importlib.util, numpy as np
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS']: os.environ[k]='1'
from pathlib import Path
import sys as _sys; _sys.path.insert(0,str(Path(__file__).resolve().parents[1])); import paths as PT
H=PT.DATA; OUT=PT.out(); ST=PT.STUDY
_sys.path.insert(0,str(Path(__file__).resolve().parent)); import sm_basis as sm
ncvd=PT.import_ncvd()
masters=[0,2,3,4]
def union(rec,V,omega,nw):
    order=sm.reference_order(omega,masters); idn=sm.identify(rec['disp'],rec['vel'],rec['acc'],V[:,order],list(range(4)),n_windows=nw)
    F=[sm.robustness_svd(idn['masters'][m]['S3']) for m in range(4)]; F=[U[:,:r] for U,sv,r in F]
    Ua,s,_=np.linalg.svd(np.hstack(F),full_matrices=False); return Ua[:,:int((s>1e-6).sum())]
D=np.load(PT.FREEDECAY/'rin_S5.npz'); V,om=D['V'],D['omega']; base={k:D[k] for k in D.files}
R=np.load(H/'release_s0.03162.npz'); new={k:R[k] for k in R.files}
B={'U10w12':union(base,V,om,12),'U14w24':union(base,V,om,24),'U11rel':union(new,V,om,16)}
for k,Q in B.items(): assert Q.shape[1]==int(k[1:3]),(k,Q.shape)
b=np.load(ST/'bases.npz')
for k in ('MT','MD','POD'): B[f'{k}14']=b[f'{k}15'][:,:14]
np.savez(OUT/'variant_bases.npz',**B); print({k:v.shape[1] for k,v in B.items()})
