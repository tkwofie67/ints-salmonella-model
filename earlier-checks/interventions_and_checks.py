import sys;sys.path.insert(0,'.')
from model import *
import numpy as np
def FV(p):
    m=p['mu'];S=parts(p)[0]
    F=np.zeros((7,7));F[0,[1,2,5,6]]=S*np.array([p['b1'],p['b2'],p['bc'],p['bf']])
    a=[p['k']+m,p['z']+p['t1']+m+p['d1'],p['t2']+m+p['d2'],p['r1']+p['g1']+m,p['r2']+p['g2']+m+p['d3'],p['s']+m,p['dF']]
    V=np.diag(a);V[1,0]=-p['k'];V[2,1]=-p['z'];V[3,1]=-p['t1'];V[4,2]=-p['t2'];V[5,3]=-p['r1'];V[5,4]=-p['r2'];V[6,1]=-p['al1'];V[6,2]=-p['al2'];V[6,5]=-p['al3'];return F,V
F,V=FV(B);K=F@np.linalg.inv(V);print('R0 eig',max(abs(np.linalg.eigvals(K))),'K row1',K[0].round(2))
P={**B,'nu':0.9};F,V=FV(P);J=F-V;print('nu=.9: R0',R0(P),'direct part',parts(P)[1][:2].sum(),'J3 max re',np.linalg.eigvals(J[:3,:3]).real.max(),'J7 max re',np.linalg.eigvals(J).real.max())
# bifurcation: endemic eq + jac + center manifold w1
def ends(p):
    m=p['mu'];a1=p['k']+m;a2=p['z']+p['t1']+m+p['d1'];a3=p['t2']+m+p['d2'];a4=p['r1']+p['g1']+m;a5=p['r2']+p['g2']+m+p['d3'];a6=p['s']+m;a7=p['w']+m
    i1=p['k']/a2;i2=p['z']*i1/a3;t1=p['t1']*i1/a4;t2=p['t2']*i2/a5;c=(p['r1']*t1+p['r2']*t2)/a6;r=(p['g1']*t1+p['g2']*t2+p['s']*c)/a7;f=(p['al1']*i1+p['al2']*i2+p['al3']*c)/p['dF']
    S0=parts(p)[0];r0=R0(p);E=p['L']*(1-1/r0)/(a1-p['w']*r);S=S0/r0
    return np.array([S,p['nu']*S/(p['e']+m),E,i1*E,i2*E,t1*E,t2*E,c*E,r*E,f*E]),a1,r
x,a1,r=ends(B);print('EE',x.round(3),'resid',np.abs(rhs(0,x,B)).max(),'a1',a1,'omega r',B['w']*r)
S,_=parts(B);print('w1 correct',(B['e']+B['mu'])*(B['w']*r-a1)/B['mu']/(B['nu']+B['e']+B['mu']),'paper',-(B['w']*r+a1)/B['mu'])
def jac(x,p):
    J=np.zeros((10,10))
    for j in range(10):
        h=1e-6*max(1,abs(x[j]));u=x.copy();u[j]+=h;d=x.copy();d[j]-=h;J[:,j]=(np.array(rhs(0,u,p))-np.array(rhs(0,d,p)))/(2*h)
    return J
print('EE eig',np.linalg.eigvals(jac(x,B)).real.max())
rng=np.random.default_rng(0);n=un=0;worst=-9
for _ in range(20000):
    p={k:B[k]*10**rng.uniform(-1.5,1.5) for k in B}
    if R0(p)<=1:continue
    x,_,_=ends(p);n+=1
    J=jac(x,p);e=np.linalg.eigvals(J).real.max()
    if e>1e-6*abs(J).max():
        un+=1;keep=p,R0(p),e
print('random EE stable check',n,'unstable',un, keep if un else '')
# sets used in the figures
S0=dict(L=.75,mu=.005,w=.01,e=.02,k=.2,z=.15,d1=.01,d2=.02,d3=.01,r1=.2,r2=.2,g1=.15,g2=.15,s=.2)
vac={**S0,'b1':.3,'b2':.3,'bc':.1,'bf':.2,'al1':.2,'al2':.2,'al3':.05,'t1':.2,'t2':.2,'dF':.4,'nu':0}
tr={**S0,'b1':.4,'b2':.5,'bc':.2,'bf':.6,'al1':.4,'al2':.4,'al3':.1,'nu':.05,'dF':.4,'t1':0,'t2':0}
sa={**vac,'s':.3,'nu':.05}
def rhsN(t,x,p):
    N=x[:9].sum();q={**p,**{b:p[b]/N for b in('b1','b2','bc','bf')}};return rhs(t,x,q)
def R0N(p):return R0({**p,**{b:p[b]*p['mu']/p['L'] for b in('b1','b2','bc','bf')}})
def run(p,y0,f=rhsN,T=365):
    te=np.linspace(0,T,T*4+1);s=solve_ivp(f,(0,T),y0,args=(p,),method='LSODA',rtol=1e-8,atol=1e-9,t_eval=te).y;return te,s
if __name__=='__main__':
    for nm,p,ks,vs,y0 in(('vac',vac,['nu'],[0,.01,.02,.04,.06,.08,.1],[950,20,10,5,2,0,0,0,0,5]),('treat',tr,['t1','t2'],[0,.1,.2,.4,.6,.8,1],[950,25,10,10,5,0,0,0,0,5]),('sani',sa,['dF'],[1e-9,.05,.2,.4,.6,.8,1],[900,50,20,10,5,0,0,0,0,10])):
        for v in vs:
            q={**p,**{k:v for k in ks}};t,s=run(q,y0);I=s[3]+s[4]
            print(nm,v,'R0N %.2f'%R0N(q),'R0 massaction %.0f'%R0(q),'peak %.0f day %.0f'%(I.max(),t[I.argmax()]),'I365 %.2f N365 %.0f'%(I[-1],s[:9,-1].sum()))
    f=lambda v:R0N({**vac,'nu':v})-1;print('nu* fig3',brentq(f,0,5));
    f=lambda v:R0N({**tr,'t1':v,'t2':v})-1;print('tau* fig4',f(0)+1,f(5)+1,brentq(f,0,5) if f(5)<0 else None)
    f=lambda v:R0N({**sa,'dF':v})-1;print('dF* fig5',f(1e3)+1,brentq(f,1e-3,1e3) if f(1e3)<0 else None)
    # bif figure
    bi=dict(L=10,mu=.02,nu=.05,e=.1,w=.05,k=.5,z=.2,t1=.1,t2=.2,d1=.01,d2=.05,d3=.02,s=.1,g1=.3,g2=.2,r1=.05,r2=.05,al1=.1,al2=.2,al3=.15,dF=.4,b1=1e-4,b2=2e-4,bc=1e-4)
    for b in(5e-5,.002):print('fig7',b,R0({**bi,'bf':b}))
    # Table 1 with intervention
    y0=[800,0,20,10,5,0,0,2,0,.1]
    for ch in({},{'nu':.1},{'nu':1},{'t1':.8,'t2':.7},{'dF':1},{'nu':.1,'t1':.8,'t2':.7,'dF':1},{'t1':0,'t2':0}):
        q={**B,**ch};t,s=run(q,y0,rhs);x=ends(q)[0] if R0(q)>1 else np.zeros(10);print(ch,'R0 %.2f'%R0(q),'EE I1+I2 %.2f N %.1f'%(x[3]+x[4],x[:9].sum()),'I365',(s[3]+s[4])[-1].round(2),'N365',s[:9,-1].sum().round(1), 'pathogen deaths/yr share', )
