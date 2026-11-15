"""Basis stability under a second release (David, 12 Nov 2026): same accepted record with 12/24 windows,
and a new simulated release at the next ladder rung (s = 10^-1.5) with 16 windows. Basis rule fixed in
declaration_P12.md (all windows, family SVD 1e-3, union SVD absolute 1e-6). Read-only on project code."""
import os, sys, json, importlib.util, numpy as np, scipy.linalg as sl
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS']: os.environ[k]='1'
from pathlib import Path
import sys as _sys; _sys.path.insert(0,str(Path(__file__).resolve().parents[1])); import paths as PT
H=PT.DATA; OUT=PT.out()
_sys.path.insert(0,str(Path(__file__).resolve().parent)); import sm_basis as sm
ncvd=PT.import_ncvd()
masters=[0,2,3,4]; U12=np.load(H/'ladder_bases.npz')['U12a']
def basis(rec,V,omega,nw):
    order=sm.reference_order(omega,masters); idn=sm.identify(rec['disp'],rec['vel'],rec['acc'],V[:,order],list(range(4)),n_windows=nw)
    F=[];fam=[]
    for m in range(4):
        M=idn['masters'][m]; U,sv,r=sm.robustness_svd(M['S3']); F.append(U[:,:r]); fam.append(r)
    Ua,s,_=np.linalg.svd(np.hstack(F),full_matrices=False); P=int((s>1e-6).sum())
    return Ua[:,:P],s,fam,idn['rank']
def compare(name,Q,s,fam,rk):
    ang=np.degrees(sl.subspace_angles(Q,U12)); P=Q.shape[1]
    gaps=s[:-1]/np.maximum(s[1:],1e-300); gi=int(np.argmax(gaps[7:]))+7
    return dict(case=name,P=P,family_ranks=fam,state_rank=int(rk),sigma_hat=[float(f'{x:.3g}') for x in s[:15]],
                largest_gap_below_8=dict(after_index=gi+1,ratio=float(gaps[gi])),
                angles_to_U12a_deg=[float(f'{a:.3g}') for a in np.sort(ang)],
                U12a_outside=float(np.linalg.norm(U12-Q@(Q.T@U12),2)))
out=[]
D=np.load(PT.FREEDECAY/'rin_S5.npz'); rec={k:D[k] for k in D.files}; V,omega=rec['V'],rec['omega']
for nw in (16,12,24):
    Q,s,fam,rk=basis(rec,V,omega,nw); out.append(compare(f'accepted record s=0.1, {nw} windows',Q,s,fam,rk)); print(json.dumps(out[-1]),flush=True)
# new release at the next rung, generated with the study's own record rules
import s5_release as scr   # self-contained equivalent of the Study C helpers (cp_s5, sc_common, sc_records)
full=scr.get_system(); w,Vs,Kt=scr.linear_modes(full); sig,wd=scr.damped_rates(full,Vs,Kt)
assert np.allclose(np.abs(Vs.T@V),np.eye(40),atol=1e-8) and np.allclose(w,omega)
spec0=scr.record_spec(full,w,Vs,sig); nw=16
for s_new in (10**-1.5,):
    spec=dict(spec0); spec['qd_in']=spec0['qd_in']*np.sqrt(s_new); spec['scale']=s_new
    r2=scr.make_record(full,spec,Vs); np.savez_compressed(OUT/f'release_s{s_new:.4g}.npz',**{k:r2[k] for k in ('t','disp','vel','acc','Emode')})
    Q,s,fam,rk=basis(r2,Vs,w,nw); out.append(compare(f'new release s={s_new:.4g}, {nw} windows',Q,s,fam,rk)); print(json.dumps(out[-1]),flush=True)
json.dump(out,open(OUT/'second_release.json','w'),indent=1)
