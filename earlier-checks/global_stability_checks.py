import sys;sys.path.insert(0,'.')
from interventions_and_checks import *
# GAS claim S<=S*: does a trajectory inside Omega break it?
te=np.linspace(0,400,4001)
S0_=parts(B)[0]
q={**B,**{b:B[b]*.9/R0(B) for b in('b1','b2','bc','bf')}}
x0=[100,0,0,20,20,10,10,10,12,30];assert sum(x0[:9])<=B['L']/B['mu']
s=solve_ivp(rhs,(0,400),x0,args=(q,),method='LSODA',rtol=1e-9,atol=1e-10,t_eval=te).y
inf=s[2:8].sum(0);print('R0',R0(q),'S*',S0_,'S max',s[0].max(),'time above S*',(s[0]>S0_).mean()*400)
Z=s[[2,3,4,5,6,7,9]]
F,V=FV(q);u=F[0];n=u@np.linalg.inv(V);L=n@Z;d=np.diff(L);print('Lyap L(0)',L[0],'max',L.max(),'u',u)
# is S<=S* invariant from S=S*? with R large, dS/dt at S=S*: 
for w in(B['w'],.005):
    print('max dS/dt at S=S*, no infection, R=N-S*:',B['L']+w*(B['L']/B['mu']-S0_)-(B['nu']+B['mu'])*S0_)
bound=lambda p:(max(p['e'],p['w'])+p['mu'])/(max(p['e'],p['w'])+p['nu']+p['mu'])*p['L']/p['mu']
print('S bound general',bound(B),'ratio to S*',bound(B)/S0_)
# random numeric GAS check R0<1 long-run
rng=np.random.default_rng(1);bad=0;N=300
for i in range(N):
    p={k:B[k]*10**rng.uniform(-1,1) for k in B};p['w']=max(p['w'],p['e']*2)
    sc=rng.uniform(.8,.98)/R0(p)
    for b in('b1','b2','bc','bf'):p[b]*=sc
    y0=np.append(rng.dirichlet(np.ones(9))*p['L']/p['mu'],1.)
    T=60/p['mu']
    r=solve_ivp(rhs,(0,T),y0,args=(p,),method='LSODA',rtol=1e-8,atol=1e-10)
    if r.y[[2,3,4,5,6,7],-1].sum()>1e-2*p['L']/p['mu']: bad+=1;print(p['mu'],R0(p),r.y[2:8,-1].sum()/(p['L']/p['mu']))
print('non-extinct of',N,bad)
# combined threshold
P={**B,'nu':.05};print('R0 max treatment', min(R0({**B,'t1':a,'t2':b}) for a in np.linspace(0,50,60) for b in np.linspace(0,50,60)))
print('no-shed (dF inf)',R0({**B,'dF':1e9}))
print('CFR shares: I1',B['d1']/(B['z']+B['t1']+B['mu']+B['d1']),'I2',B['d2']/(B['t2']+B['mu']+B['d2']),'T2',B['d3']/(B['r2']+B['g2']+B['mu']+B['d3']))
print('days: life',1/B['mu'],'vacc prot',1/B['e'],'carriage',1/B['s'],'immunity',1/B['w'])
