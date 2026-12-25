"""Independent check of stored labels: fixed-step RK4 with a tangent vector (no December or frozen-engine code).
State vector y = [q (P); qdot (P)] in reduced coordinates, x = Q q.  Equation: q'' + C q' + K q + gr*(0.4 s^2 + s^3) = br*A*cos(Om t), s = gr.q
Jacobian acting on the tangent [dq; dv]: [dv; -K dq - C dv - gr*(0.8 s + 3 s^2)*(gr.dq)]
Label: Pm if the strobe repeats within 1e-6 (relative) after m <= mmax periods; otherwise CH if the largest Lyapunov exponent per unit time > lam_chaos, else NP (not periodic, not chaotic)."""
import os
for k in('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[k]='1'
import numpy as np,numba as nb,sys,csv,time,json
@nb.njit(cache=True,fastmath=False)
def acc(q,v,K,C,g,b,F,out):
    P=len(q);s=0.
    for i in range(P): s+=g[i]*q[i]
    fn=.4*s*s+s*s*s
    for i in range(P):
        a=b[i]*F-g[i]*fn
        for j in range(P): a-=K[i,j]*q[j]+C[i,j]*v[j]
        out[i]=a
    return s
@nb.njit(cache=True)
def tacc(dq,dv,K,C,g,s,out):
    P=len(dq);d=0.
    for i in range(P): d+=g[i]*dq[i]
    d*=.8*s+3*s*s
    for i in range(P):
        a=-g[i]*d
        for j in range(P): a-=K[i,j]*dq[j]+C[i,j]*dv[j]
        out[i]=a
@nb.njit(cache=True)
def run(y0,K,C,g,b,A,Om,N,nper,tan,seed):
    P=len(g);q=y0[:P].copy();v=y0[P:].copy();T=2*np.pi/Om;h=T/N
    S=np.empty((nper,2*P));np.random.seed(seed);dq=np.random.standard_normal(P);dv=np.random.standard_normal(P)
    lam=0.;smax=0.;a=np.empty((4,P));ta=np.empty((4,P));c=(0.,.5,.5,1.);w=(1/6,1/3,1/3,1/6)
    kv=np.empty((4,P));tk=np.empty((4,P));qq=np.empty(P);vv=np.empty(P);dqq=np.empty(P);dvv=np.empty(P)
    for n in range(nper):
        for m in range(N):
            for r in range(4):
                for i in range(P):
                    if r==0: qq[i]=q[i];vv[i]=v[i]
                    else: qq[i]=q[i]+h*c[r]*kv[r-1,i];vv[i]=v[i]+h*c[r]*a[r-1,i]
                    kv[r,i]=vv[i]
                s=acc(qq,vv,K,C,g,b,A*np.cos(2*np.pi*(m+c[r])/N),a[r])
                if abs(s)>smax: smax=abs(s)
                if tan:
                    for i in range(P):
                        if r==0: dqq[i]=dq[i];dvv[i]=dv[i]
                        else: dqq[i]=dq[i]+h*c[r]*tk[r-1,i];dvv[i]=dv[i]+h*c[r]*ta[r-1,i]
                        tk[r,i]=dvv[i]
                    tacc(dqq,dvv,K,C,g,s,ta[r])
            for i in range(P):
                for r in range(4):
                    q[i]+=h*w[r]*kv[r,i];v[i]+=h*w[r]*a[r,i]
                    if tan: dq[i]+=h*w[r]*tk[r,i];dv[i]+=h*w[r]*ta[r,i]
        if tan:
            z=np.sqrt((dq**2).sum()+(dv**2).sum());lam+=np.log(z);dq/=z;dv/=z
        S[n,:P]=q;S[n,P:]=v
        if not np.isfinite(q[0]): return S,np.nan,smax
    return S,lam/(nper*T),smax
def chain():
    n=40;K=np.diag([2.0176]*n)-np.eye(n,k=1)-np.eye(n,k=-1);w=np.sqrt(np.linalg.eigvalsh(K));C=.02*w[0]*w[2]/(w[0]+w[2])*np.eye(n)+.02/(w[0]+w[2])*K
    return K,C,np.eye(n)[28],np.eye(n)[20],2.05*w[0]
def label(K,C,g,b,A,Om,Q,y0,n_set,n_lyap,mmax,lc):
    Kr,Cr,gr,br=Q.T@K@Q,Q.T@C@Q,Q.T@g,Q.T@b;wm=np.sqrt(np.linalg.eigvalsh(Kr)[-1]+0);T=2*np.pi/Om
    _,_,sm=run(y0,Kr,Cr,gr,br,A,Om,int(max(400,8*T*(wm+3*A**(1/3)))),60,False,1)
    N=int(np.ceil(T*np.sqrt(wm**2+3*sm**2*(gr@gr)+.8*sm)/.06));N=max(N,300)
    S,_,sm=run(y0,Kr,Cr,gr,br,A,Om,N,n_set,False,1);sc=np.linalg.norm(S[-100:],axis=1).max()
    for m in range(1,mmax+1):
        if np.linalg.norm(S[-1]-S[-1-m])<1e-6*sc: return f'P{m}',np.nan,N,S[-1]
    S2,l,_=run(S[-1],Kr,Cr,gr,br,A,Om,N,n_lyap,True,2);sc=np.linalg.norm(S2[-100:],axis=1).max()
    for m in range(1,mmax+1):
        if np.linalg.norm(S2[-1]-S2[-1-m])<1e-6*sc: return f'P{m}',l,N,S2[-1]
    return ('CH' if l>lc else 'NP'),l,N,S2[-1]
def task(t):
    kind,unit,j,A,stored,full,arg=t;t0=time.time()
    if kind in('M1h','M2h'):
        z=np.load('in/membrane_mine.npz');c=kind[:2];Q=np.eye(36) if unit=='FULL' else np.load(f'in/bases_holdext_{c}.npz')[unit]
        L,l,N,_=label(z['K'],z['C1' if c=='M1' else 'C2'],z['g'],z['b'],A,1.10*float(z['w'][6]),Q,np.zeros(2*Q.shape[1]),1000,800,32,.01)
    elif kind in('M1','M2'):
        z=np.load('in/membrane_mine.npz');Q=np.eye(36) if unit=='FULL' else np.load(f'in/bases_rot_{kind}.npz')[unit]
        L,l,N,_=label(z['K'],z['C1' if kind=='M1' else 'C2'],z['g'],z['b'],A,float(z['Om']),Q,np.zeros(2*Q.shape[1]),1000,800,32,.01)
    else:
        K,C,g,b,Om=chain()
        if kind=='lift': Q=np.eye(40);y0=np.load('in/lift_inputs.npz')['z_end_lift'][int(arg)]
        else: Q=np.eye(40) if unit=='FULL' else np.linalg.qr(np.load(f'in/{arg}')[unit])[0];y0=np.zeros(2*Q.shape[1])
        L,l,N,_=label(K,C,g,b,A,Om,Q,y0,1500 if kind!='lift' else 1200,1000,64,.01)
    return dict(kind=kind,unit=unit,j=j,A=A,full=full,stored=stored,mine=L,lyap=l,N=N,sec=round(time.time()-t0,1))
def tasks(which):
    rd=lambda p:list(csv.DictReader(open('in/'+p)));T=[]
    if which=='membrane':
        r=[x for x in rd('records_scored.csv') if x['ic']=='rest' and float(x['A'])>=100]
        for c in('M1','M2'):
            T+=[(c,x['unit'],int(x['j']),float(x['A']),x['red'],x['full'],None) for x in r if x['case']==c and (x['unit'].startswith('M10F2__') or x['unit'] in('M9F2','M11F2'))]
            T+=[(c,'FULL',int(x['j']),float(x['A']),x['full'],x['full'],None) for x in r if x['case']==c and x['unit']=='M9F2']
    if which=='rot2':
        r=[x for x in rd('records_scored.csv') if x['ic']=='rest' and float(x['A'])>=100]
        T+=[(x['case'],x['unit'],int(x['j']),float(x['A']),x['red'],x['full'],None) for x in r if x['unit'] in('M10S2__active','MT12__active','U12__gal','POD12__gal')]
    if which=='holdout':
        r=[x for x in rd('holdout_records_scored_with_extension.csv') if x['ic']=='rest' and float(x['A'])>=100]
        T+=[(x['case']+'h',x['unit'],int(x['j']),float(x['A']),x['red'],x['full'],None) for x in r if x['unit'] in('HO_MT_P11','HO_MD_P12','HO_MF2_P13','HO_MF3_P14','HO_MS2_P13')]
        T+=[(x['case']+'h','FULL',int(x['j']),float(x['A']),x['full'],x['full'],None) for x in r if x['unit']=='HO_MD_P12']
    if which=='sweep':
        U=['MF3_9','MF3_10','MF3_11','MF3_13','U9','U10','U11','U13','POD9','POD10','POD11','POD13','MF3_12','POD12']
        T+=[('chain',x['unit'],int(x['j']),float(x['A']),x['red_type'],x['full_type'],'sweep_bases.npz') for x in rd('per_record.csv') if x['unit'] in U]
    if which=='placebo':
        for f,b,U in(('gko_records.csv','gko_bases.npz',['P3_R2','P3_F','KO_M9F3_g','A1_R1','C2_gKg','KO_U12a']),('lev_records.csv','lev_bases.npz',['L1_A3_R1','FG_A3','PAIR_A3_R1','L3_A3_R1','DOSE_lev099'])):
            T+=[('chain',x['basis'],int(x['j']),float(x['A']),x['rom_type'],x['full_type'],b) for x in rd(f) if x['basis'] in U and x['ic']=='rest' and float(x['A'])>=50]
    if which=='lift':
        r=rd('lift_records.csv');idx=np.linspace(0,274,28).astype(int)
        T+=[('lift',r[i]['basis']+'/'+r[i]['ic'],int(r[i]['j']),float(r[i]['A']),r[i]['lift_type'],r[i]['full_type'],r[i]['idx']) for i in idx]
    return T
if __name__=='__main__':
    # usage: rk4_check.py <group> <shard> <nshards> [max tasks]
    which,sh,ns=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]);T=tasks(which)[sh::ns]
    if len(sys.argv)>4: T=T[:int(sys.argv[4])]
    p=f'out/{which}_{sh}.csv';done=set()
    if os.path.exists(p): done={(x['kind'],x['unit'],int(x['j'])) for x in csv.DictReader(open(p))}
    with open(p,'a',newline='') as f:
        w=csv.DictWriter(f,['kind','unit','j','A','full','stored','mine','lyap','N','sec'])
        if not done: w.writeheader()
        for t in T:
            if t[:3] in done: continue
            w.writerow(task(t));f.flush()
