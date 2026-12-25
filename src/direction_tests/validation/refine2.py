"""Repeat every record whose class differs, with half the step and three times the settling time (rk4_check functions)."""
import csv,glob,sys,numpy as np,rk4_check as r
AP={'CH','NP','QP','UND'}
D=[x for f in sorted(glob.glob('out/*.csv')) for x in csv.DictReader(open(f)) if x['kind'] in('M1','M2','chain','M1h','M2h') and not(x['stored']==x['mine'] or(x['stored'] in AP and x['mine'] in AP))]
done={tuple(l.split()[:3]) for f in glob.glob('refine_*.txt') for l in open(f)}
D=[x for x in D if (x['kind'],x['unit'],x['j']) not in done]
sh,ns=int(sys.argv[1]),int(sys.argv[2])
def lab(K,C,g,b,A,Om,Q,N,n_set,n_l,mm):
    Kr,Cr,gr,br=Q.T@K@Q,Q.T@C@Q,Q.T@g,Q.T@b;P=Q.shape[1]
    S,_,_=r.run(np.zeros(2*P),Kr,Cr,gr,br,A,Om,N,n_set,False,1);sc=np.linalg.norm(S[-100:],axis=1).max()
    # first strobe after which the final period repeats: length of the transient
    for m in range(1,mm+1):
        if np.linalg.norm(S[-1]-S[-1-m])<1e-6*sc:
            d=np.linalg.norm(S[m:]-S[:-m],axis=1);k=np.where(d>1e-4*sc)[0];return f'P{m}',int(k[-1])+1 if len(k) else 0,float('nan')
    _,l,_=r.run(S[-1],Kr,Cr,gr,br,A,Om,N,n_l,True,2);return('CH' if l>.01 else 'NP'),-1,l
import os
for x in D[sh::ns]:
    j,A=int(x['j']),float(x['A'])
    if x['kind']=='chain':
        K,C,g,b,Om=r.chain();f=next(p for p in('sweep_bases','gko_bases','lev_bases') if x['unit'] in np.load(f'in/{p}.npz'));Q=np.linalg.qr(np.load(f'in/{f}.npz')[x['unit']])[0];mm=64
    else:
        z=np.load('in/membrane_mine.npz');K,C,g,b,Om=z['K'],z['C1' if x['kind'][:2]=='M1' else 'C2'],z['g'],z['b'],float(z['Om']);Q=np.eye(36) if x['unit']=='FULL' or x['kind'][-1]=='h' else np.load(f"in/bases_rot_{x['kind']}.npz")[x['unit']];mm=32
    if x['kind'][-1]=='h': K,C,g,b,Om=z['K'],z['C'+x['kind'][1]],z['g'],z['b'],1.10*float(z['w'][6]);Q=np.eye(36) if x['unit']=='FULL' else np.load(f"in/bases_holdext_{x['kind'][:2]}.npz")[x['unit']]
    a=[lab(K,C,g,b,A,Om,Q,int(float(x['N'])*c),4500,1000,mm) for c in(1,2)]
    print(x['kind'],x['unit'],j,round(A,1),'stored',x['stored'],'first',x['mine'],'| same step, longer',a[0],'| half step, longer',a[1],flush=True)
