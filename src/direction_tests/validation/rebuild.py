import numpy as np,json,csv,hashlib
from pathlib import Path
import scipy.linalg as sl
ang=lambda A,B:float(np.degrees(sl.subspace_angles(A,B)).max())
orth=lambda *c:np.linalg.qr(np.column_stack(c))[0]
# chain
n=40;K=np.diag([2.0176]*n)-np.eye(n,k=1)-np.eye(n,k=-1);w2,V=np.linalg.eigh(K);g=np.eye(n)[28];f=np.eye(n)[20];Kg=K@g;Ki=np.linalg.solve(K,g);Kf=np.linalg.solve(K,f)
S=np.load('in/sweep_bases.npz');keep=np.arange(n)!=28;_,Vp=np.linalg.eigh(K[keep][:,keep]);Pm=np.zeros((n,n-1));Pm[keep]=Vp
worst={}
for p in range(9,17):
    B={f'MT{p}':V[:,:p],f'MD{p}':orth(V[:,:p-1],Ki),f'CB{p}':orth(Ki,Pm[:,:p-1]),f'MS2_{p}':orth(V[:,:p-2],Ki,Kf),f'MF2_{p}':orth(V[:,:p-2],Ki,g),f'MF3_{p}':orth(V[:,:p-3],Ki,g,Kg)}
    for k,Q in B.items(): worst[k]=ang(Q,S[k])
print('chain sweep: rebuilt',len(worst),'worst angle deg %.1e'%max(worst.values()))
print('orthonormality worst',max(np.abs(S[k].T@S[k]-np.eye(S[k].shape[1])).max() for k in S.files))
G=np.load('in/gko_bases.npz');L=np.load('in/lev_bases.npz')
res=lambda Q,v:np.linalg.norm(v-Q@(Q.T@v))/np.linalg.norm(v)
for nm,Z in(('gko',G),('lev',L)):
    for k in Z.files:
        Q=Z[k]; Q=np.linalg.qr(Q)[0]; print(nm,k.ljust(15),Q.shape[1],'res g %.3f  Kig %.3f  Kg %.3f  lev %.3f'%(res(Q,g),res(Q,Ki),res(Q,Kg),(Q[28]**2).sum()),'MTmodes held',sum(res(Q,V[:,i])<1e-6 for i in range(12)))
# membrane, assembled independently from element integrals by 2x2 Gauss quadrature
ne=7;h=1/ne;q=np.array([-1,1])/np.sqrt(3);xi=np.array([[-1,-1],[1,-1],[1,1],[-1,1]]);Ke=np.zeros((4,4));Me=np.zeros((4,4))
for a in q:
    for b in q:
        N=(1+xi[:,0]*a)*(1+xi[:,1]*b)/4;D=np.stack([xi[:,0]*(1+xi[:,1]*b)/4,xi[:,1]*(1+xi[:,0]*a)/4])*2/h
        Ke+=D.T@D*h*h/4;Me+=np.outer(N,N)*h*h/4
nn=ne+1;KK=np.zeros((nn*nn,)*2);MM=KK.copy()
for i in range(ne):
    for j in range(ne):
        e=[i*nn+j,(i+1)*nn+j,(i+1)*nn+j+1,i*nn+j+1];KK[np.ix_(e,e)]+=Ke;MM[np.ix_(e,e)]+=Me
I=[i*nn+j for i in range(1,ne) for j in range(1,ne)];KK=KK[np.ix_(I,I)];MM=MM[np.ix_(I,I)]
Mh=np.real(sl.fractional_matrix_power(MM,-0.5));A=Mh@KK@Mh;A=(A+A.T)/2;A/=np.linalg.eigvalsh(A)[0];w2,Vm=np.linalg.eigh(A);w=np.sqrt(w2)
pr=json.load(open('in/membrane_protocol.json'));ma=pr['m_args'];id_=lambda ij:(ij[0]-1)*6+ij[1]-1
def unit(ij):v=Mh[:,id_(ij)];return v/np.linalg.norm(v)
gm=unit(ma.get('spring_ij',(4,5)));bm=unit(ma.get('force_ij',(2,3)));dm=unit(ma.get('damper_ij',(2,5)));cd=ma['cd_hat']
C1=.02*w[0]*w[2]/(w[0]+w[2])*np.eye(36)+.02/(w[0]+w[2])*A;C2=C1+cd*np.outer(dm,dm);Ki=np.linalg.solve(A,gm);Kb=np.linalg.solve(A,bm)
print('membrane w',np.round(w[:14],4),'Om/w1',pr['Om'],'cd',cd)
def rot(lab):
    R=Vm.copy();i=0
    while i<36:
        if i+1<36 and abs(w[i+1]-w[i])<1e-6*w[i]:
            B=Vm[:,i:i+2]
            if lab in('active','nodal'):
                a=B@(B.T@gm);a/=np.linalg.norm(a);c=B@np.array([-(B[:,1]@a),B[:,0]@a]);R[:,i:i+2]=np.column_stack([a,c] if lab=='active' else [c,a])
            i+=2
        else:i+=1
    return R
for case in('M1','M2'):
    Z=np.load(f'in/bases_rot_{case}.npz')
    for lab in('active','nodal'):
        R=rot(lab);print(case,lab,'M10F2 %.1e'%ang(orth(R[:,:10],Ki,gm),Z['M10F2__'+lab]),'M10S2 %.1e'%ang(orth(R[:,:10],Ki,Kb),Z['M10S2__'+lab]),'MT12 %.1e'%ang(R[:,:12],Z['MT12__'+lab]))
    print(case,'M9F2 %.1e'%ang(orth(Vm[:,:9],Ki,gm),Z['M9F2']),'M11F2 %.1e'%ang(orth(Vm[:,:11],Ki,gm),Z['M11F2']),'MT13 %.1e'%ang(Vm[:,:13],Z['MT13']))
    for r in['native']+['r%d'%i for i in range(1,6)]:
        Q=Z['M10F2__'+r]; print('  ',r,'holds modes1-9 %.1e'%max(res(Q,Vm[:,i]) for i in range(9)),'inside span(1..11,Kig,g) %.1e'%max(res(orth(Vm[:,:11],Ki,gm),Q[:,i]) for i in range(12)),'g %.1e Kig %.1e'%(res(Q,gm),res(Q,Ki)))
np.savez('in/membrane_mine.npz',K=A,C1=C1,C2=C2,g=gm,b=bm,Om=pr['Om'],grid=pr['grid'],w=w)
