"""Checks behind the 15 Nov review: pairwise vs collective dependence in the union spectrum,
nesting of the ladder bases, spurious-record types, velocity projection residuals."""
import numpy as np, json, glob, pickle, itertools
from pathlib import Path
import scipy.linalg as sl
import sys as _sys; _sys.path.insert(0,str(Path(__file__).resolve().parents[1])); import paths as PT
H=PT.DATA; X=PT.EXPL; OUT=PT.out()
z=np.load(X/'identified_shapes.npz'); sh=z['shape']
det=json.load(open(X/'candidate_diagnostics.json'))['selections']['all']['details']
track={1:0,3:1,4:2,5:3}; F=[]; names=[]
for d in det:
    M=np.array([sh[w][track[d['mode']],:] for w in d['windows']]).T; M/=np.linalg.norm(M,axis=0)
    U,s,_=np.linalg.svd(M,full_matrices=False); F.append(U[:,:int((s/s[0]>1e-3).sum())]); names.append(d['mode'])
B=np.hstack(F); Ua,sa,Wt=np.linalg.svd(B,full_matrices=False); out={'sigma_hat':sa.tolist(),'ranks':[f.shape[1] for f in F]}
print('ranks',out['ranks'],'sigma_hat',np.array2string(sa,precision=2))
# pairwise: singular values of each two-family stack (exact principal-angle identity)
pw=[]
for a,b in itertools.combinations(range(4),2):
    th=sl.subspace_angles(F[a],F[b]); pw+= [(np.sqrt(1-np.cos(t)),names[a],names[b],np.degrees(t)) for t in th]
pw.sort(); print('smallest pairwise sqrt(1-cos th):',[(f'{v:.2e}',a,b,f'{t:.3g}deg') for v,a,b,t in pw[:8]])
# block weights of right singular vectors for the small union values
edges=np.cumsum([0]+out['ranks']); W=Wt.T
for j in range(8,len(sa)):
    w=[np.linalg.norm(W[edges[i]:edges[i+1],j])**2 for i in range(4)]
    print(f'sigma_{j+1}={sa[j]:.2e} block weights (modes {names})',np.round(w,3))
out['pairwise_smallest']=[(float(v),a,b,float(t)) for v,a,b,t in pw[:8]]
# nesting of ladder bases
L=np.load(H/'ladder_bases.npz')
for a,b in [('U9b','U10a'),('U10a','U11a'),('U11a','U12a'),('U9b','U12a')]:
    ang=np.degrees(sl.subspace_angles(L[a],L[b])).max(); print(f'max angle {a} in {b}: {ang:.3g} deg'); out[f'nest_{a}_{b}']=float(ang)
# spurious types (A>=50, full periodic)
sc=json.load(open(H/'census12_scores.json'))['scores']; out['spurious']={}
for u in ['U12a','MT12','MD12','POD12']:
    rows=[r for r in sc[u]['rows'] if r['A']>=50 and r['full'].startswith('P') and r['full'][1:].isdigit()]
    cnt={}
    for r in rows:
        t=r['red']; k=('CH' if t=='CH' else 'QP' if t=='QP' else 'UND' if t=='UND' else 'P>=8' if (t.startswith('P') and t[1:].isdigit() and int(t[1:])>7) else 'DIV' if t=='DIV' else None)
        if k: cnt[k]=cnt.get(k,0)+1
    out['spurious'][u]=cnt; print(u,'stored aper count',sc[u]['aper_where_full_P_A50'],'types',cnt,'n full-periodic',len(rows))
# velocity vs displacement projection residuals of full-model strobes, A>=50, non-UND
ST=PT.STUDY; recs=[]
for p in sorted(glob.glob(str(ST/'results/census/FULL/*.pkl'))):
    r=pickle.load(open(p,'rb'))['record']
    if r['type']!='UND' and r['A']>=50: recs.append(np.asarray(r['strobe_states'],float))
out['proj']={}
for u in ['U12a','MT12','MD12','POD12']:
    Q=L[u]; rx=[];rv=[]
    for S in recs:
        for blk,lst in ((S[:,:40],rx),(S[:,40:80],rv)): lst.append(np.linalg.norm(blk-(blk@Q)@Q.T)/np.linalg.norm(blk))
    out['proj'][u]=dict(disp=float(np.median(rx)),vel=float(np.median(rv)))
    print(u,'N',len(rx),'median residual disp %.4f vel %.4f'%(np.median(rx),np.median(rv)))
json.dump(out,open(OUT/'review_checks.json','w'),indent=1)
