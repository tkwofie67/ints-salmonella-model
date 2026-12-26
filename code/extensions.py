"""Additional simulations of the revised iNTS manuscript: limited treatment capacity (backward bifurcation), trajectories,
seasonality, uncertainty of the ten-year programmes and two robustness checks.
Run: python3 extensions.py  (needs ints.py in the same folder, numpy, scipy; writes extensions.json)"""
import json
from ints import *

# ---------- general model: options H (saturation of tau1), zt (treated cases that still progress), et (infectiousness in T1)
def tau(p,x): return p['t1']/(1+p.get('H',0)*x)
def chain(p,x=0.):
    """components per unit E at an equilibrium with I1=x"""
    q0,_,q2,q3,q4,q5,q6=q(p);t=tau(p,x);zt=p.get('zt',0);q1=p['r']+p['z']+t+p['mu']
    i1=p['k']/q1;t1=t*i1/q3;i2=(p['z']*i1+zt*p['g1']*t1)/q2;t2=p['t2']*i2/q4
    c=(p['p0']*p['r']*i1+(1-zt)*p['p1']*p['g1']*t1+p['p2']*p['g2']*t2)/q5
    rr=((1-p['p0'])*p['r']*i1+(1-zt)*(1-p['p1'])*p['g1']*t1+(1-p['p2'])*p['g2']*t2+p['s']*c)/q6
    f=(i1+p['eta2']*i2+p['eta3']*c+p.get('et',0)*t1)/p['dF']
    return q1,i1,i2,t1,t2,c,rr,f
def RR(p,x=0.):
    q1,i1,i2,t1,t2,c,rr,f=chain(p,x)
    return p['b1']*(i1+p['eta2']*i2+p['eta3']*c+p.get('et',0)*t1+p['bf']*f)*(p['e']+p['mu'])/(p['nu']+p['e']+p['mu'])/(p['k']+p['mu'])
def branch(p,x):
    """R0 at which I1=x is an endemic equilibrium when the transmission scale varies; nan if x is not attainable"""
    q1,i1,*_,rr,f=chain(p,x);u=x*((p['k']+p['mu'])-p['w']*rr)/(i1*p['mu'])
    return np.nan if u>=1 else RR(p)/RR(p,x)/(1-u)
def Hc(p):
    q1,i1,i2,t1,t2,c,rr,f=chain(p);YC,Y2,Y1,pi1,pi2=Yout(p);d=1-pi1*YC/Y1
    return q1**2*(p['k']+p['mu']-p['w']*rr)/(p['k']*p['mu']*p['t1']*d) if d>0 else np.inf
def state(p,x):
    q1,i1,i2,t1,t2,c,rr,f=chain(p,x);E=x/i1;S=(p['e']+p['mu'])/(p['nu']+p['e']+p['mu'])/RR(p,x)
    return np.array([S,p['nu']*S/(p['e']+p['mu']),E,x,i2*E,t1*E,t2*E,c*E,rr*E,f*E])
def rhs2(t,y,p):
    S,V,E,I1,I2,T1,T2,C,R,F=y[:10];m=p['mu'];g=1+p.get('A',0)*np.cos(2*np.pi*t/Y);zt=p.get('zt',0);ta=tau(p,I1);et=p.get('et',0)
    l=p['b1']*(I1+p['eta2']*I2+p['eta3']*C+et*T1+p['bf']*g*F);pr=p['z']*I1+zt*p['g1']*T1
    d=[m+p['w']*R+p['e']*V-l*S-(p['nu']+m)*S,p['nu']*S-(p['e']+m)*V,l*S-(p['k']+m)*E,p['k']*E-(p['r']+p['z']+ta+m)*I1,pr-(p['t2']+p['d2']+m)*I2,
       ta*I1-(p['g1']+m)*T1,p['t2']*I2-(p['g2']+p['d3']+m)*T2,p['p0']*p['r']*I1+(1-zt)*p['p1']*p['g1']*T1+p['p2']*p['g2']*T2-(p['s']+m)*C,
       (1-p['p0'])*p['r']*I1+(1-zt)*(1-p['p1'])*p['g1']*T1+(1-p['p2'])*p['g2']*T2+p['s']*C-(p['w']+m)*R,
       I1+p['eta2']*I2+p['eta3']*C+et*T1-p['dF']*F]
    return d+([pr,p['d2']*I2+p['d3']*T2,l*S] if len(y)>10 else [])
def jac2(x,p):
    J=np.zeros((10,10))
    for j in range(10):
        h=1e-6*max(1e-5,abs(x[j]));u=x.copy();d=x.copy();u[j]+=h;d[j]-=h;J[:,j]=(np.array(rhs2(0,u,p))-np.array(rhs2(0,d,p)))/(2*h)
    return J
def sim(p,x0,ts,cum=False):
    return solve_ivp(rhs2,(ts[0],ts[-1]),np.append(x0,[0,0,0]) if cum else x0,args=(p,),method='LSODA',rtol=1e-8,atol=1e-14,t_eval=ts).y
def dfe(p): return np.array([(p['e']+p['mu'])/(p['nu']+p['e']+p['mu']),p['nu']/(p['nu']+p['e']+p['mu'])]+[0.]*8)
def treated(p,x): return x/(1-x)*(p['r']+p['z']+p['mu'])
LAB=['A','B','C','D','A+B','A+B+D','A+B+C+D']
def programme(b,k):
    P=dict(b)
    if 'A' in k: P['nu']=.1/Y
    if 'B' in k: P['dF']=2*b['dF']
    if 'C' in k: P['t1']=treated(b,.6)
    if 'D' in k: P['t2']=2*b['t2']
    return P

if __name__=='__main__':
    out={};B=setup(NAT,inc=INC);rng=np.random.default_rng(1)
    out['check_same_model']=float(np.abs(np.array(rhs2(0,ee(B),B))).max())
    # ---- 1. limited treatment capacity
    P=dict(B,t1=treated(B,.6));h=Hc(P);out['cap']={'R0_60':R0(P),'demand_endemic_per_day':P['t1']*ee(P)[3]*N0,'critical_capacity':P['t1']/h*N0,'diag':{}}
    xs=np.r_[0,np.geomspace(2e-6,.02,1500)]
    for cap in(None,50,7,2):
        p=dict(P,H=0 if cap is None else P['t1']/(cap/N0));r=np.array([branch(p,x) for x in xs]);i=int(np.nanargmin(r));ok=~np.isnan(r)
        st=[]
        for x,R in list(zip(xs[ok],r[ok]))[1::25]:
            pp=dict(p,b1=p['b1']*R/RR(p));st.append([float(R),float(pp['z']*x*Y*N0),float(np.linalg.eigvals(jac2(state(pp,x),pp)).real.max())])
        out['cap']['diag'][str(cap)]={'Rmin':float(r[i]),'x_fold':float(xs[i]*N0),'pts':st}
    # bistability
    p=dict(P,H=P['t1']/(7/N0));p=dict(p,b1=p['b1']*.95/RR(p));tt=np.linspace(0,30*Y,121);bi={}
    for i0 in(20,60,100,300):
        x0=dfe(p);x0[3]=i0/N0;x0[0]-=i0/N0;y=sim(p,x0,tt);bi[i0]=[[round(t/Y,2),float(p['z']*v*Y*N0)] for t,v in zip(tt,y[3])]
    out['bistable']=bi
    # critical capacity against treated share, and demand at the endemic state of the unlimited model
    out['critcap']={e:[[x,(lambda q_:q_['t1']/Hc(q_)*N0)(dict(b,t1=treated(b,x)))] for x in np.arange(.05,.951,.05)] for e in(.1,.25,.5) for b in[setup(dict(NAT,eta3=e),inc=INC)]}
    # check of the threshold h_c: slope of the branch at R0=1, random parameters
    good=n=back=0;stab=[0,0]
    while n<2000:
        nat={k:v*10**rng.uniform(-.7,.7) for k,v in NAT.items()}
        for k in('p0','p1','p2'):nat[k]=rng.uniform(0,1)
        nat['nu']=10**rng.uniform(-6,-2);p=setup(nat,r0=1,phi=rng.uniform(.05,.9),pt=rng.uniform(.05,.95));h=Hc(p)
        p['H']=(h if np.isfinite(h) else 1e4)*10**rng.uniform(-1,1);x=1e-6/max(1,p['H']);sl=branch(p,x)-1
        pred=np.isfinite(h) and p['H']>h
        if np.isfinite(h) and abs(p['H']/h-1)<.02: continue
        n+=1;good+=(sl<0)==pred;back+=pred
    out['hc_check']=[good,n,back]
    # ---- 2. gap region of the global stability theorem
    n=conv=0;worst=0
    while n<1000:
        nat={k:v*10**rng.uniform(-.7,.7) for k,v in NAT.items()}
        for k in('p0','p1','p2'):nat[k]=rng.uniform(0,1)
        nat['nu']=10**rng.uniform(-4.5,-2);p=setup(nat,r0=rng.uniform(.5,.98),phi=rng.uniform(.05,.9),pt=rng.uniform(.05,.95));m=max(p['e'],p['w'])
        if RR(p)*(m+p['mu'])/(m+p['nu']+p['mu'])*(p['nu']+p['e']+p['mu'])/(p['e']+p['mu'])<=1:continue
        w=rng.dirichlet(np.ones(9)*.5);x0=np.append(w,rng.uniform(0,2)/p['dF']);T=np.array([0,100*Y,400*Y])
        y=sim(p,x0,T);I=y[2:8].sum(0);n+=1;conv+=bool(I[2]<1e-6);worst=max(worst,I[2])
    out['gap']=[conv,n,float(worst)]
    # ---- 3. trajectories from different initial states
    tr={};tt=np.linspace(0,15*Y,181)
    for R in(.9,1.5):
        p=dict(B,b1=B['b1']*R/1.5);tr[R]={}
        for nm,(i0,s0) in{'low':(10,1.),'mid':(1000,.8),'high':(5000,.5)}.items():
            x0=np.zeros(10);x0[3]=i0/N0;x0[0]=s0-i0/N0;x0[8]=1-s0;y=sim(p,x0,tt);tr[R][nm]=[[round(t/Y,3),float(v)] for t,v in zip(tt,y[2:8].sum(0)*100)]
    out['traj']=tr;ev=np.linalg.eigvals(jac(ee(B),B));l=ev[ev.imag>1e-7][0];out['osc']={'period_y':2*np.pi/l.imag/Y,'damping_y':-1/l.real/Y}
    # ---- 4. seasonality of the environmental route
    se={};ts=np.arange(100*Y,101*Y+1,5.)
    for A in(0,.25,.5,1.):
        p=dict(B,A=A);y0=sim(p,ee(B),np.array([0,99*Y,100*Y]));y=sim(p,y0[:,2],ts);v=p['z']*y[3]*Y*N0
        se[A]={'curve':[[float(t-100*Y),float(u)] for t,u in zip(ts,v)],'mean':float(v[:-1].mean()),'ratio':float(v.max()/v.min()),'peak_day':float(ts[v.argmax()]-100*Y),'periodic_err':float(abs(y0[3,2]/y0[3,1]-1))}
    # Floquet threshold and programmes with A=.5
    def floq(p,A):
        q_=q(p);W=np.diag([q_[0],q_[1],q_[2],q_[3],q_[4],q_[5],p['dF']]);W[1,0]=-p['k'];W[2,1]=-p['z'];W[3,1]=-p['t1'];W[4,2]=-p['t2'];W[5,1]=-p['p0']*p['r'];W[5,3]=-p['p1']*p['g1'];W[5,4]=-p['p2']*p['g2'];W[6,1]=-1;W[6,2]=-p['eta2'];W[6,5]=-p['eta3'];S=dfe(p)[0]
        def f(t,m):
            M=-W.copy();M[0,[1,2,5]]+=S*p['b1']*np.array([1,p['eta2'],p['eta3']]);M[0,6]+=S*p['b1']*p['bf']*(1+A*np.cos(2*np.pi*t/Y));return(M@m.reshape(7,7)).ravel()
        s=solve_ivp(f,(0,Y),np.eye(7).ravel(),method='LSODA',rtol=1e-9,atol=1e-12);return max(abs(np.linalg.eigvals(s.y[:,-1].reshape(7,7))))
    out['season']=se;out['season_threshold']={A:brentq(lambda R:np.log(floq(dict(B,b1=B['b1']*R/1.5),A)),.8,1.1) for A in(0,.5,1.)}
    pr={};tt=np.array([0,10*Y])
    for A in(0,.5,1.):
        b=dict(B,A=A);x0=sim(b,ee(B),np.array([0,100*Y]))[:,-1];y0=sim(b,x0,tt,True)[:,-1];pr[A]={k:[float(100*(1-y/z)) for y,z in zip(sim(programme(b,k),x0,tt,True)[[12,10,11],-1],y0[[12,10,11]])] for k in LAB}
    out['season_prog']=pr
    # ---- 5. uncertainty of the programmes
    names=['R0','phi','eta3','eta2','p0','rr','p2','r','pt','t2','dF','s','w','e','inc']
    lo=np.array([1.05,.05,.05,.5,.05,1.29,.04,1/7,.05,.1,.034,.01,1/(2*Y),1/(10*Y),152]);hi=np.array([3,.8,1,2,.3,2.98,.4,.5,.5,1,.41,.05,1/60,1/(2*Y),341])
    X=lo+(hi-lo)*qmc.LatinHypercube(15,seed=2).random(1000);res=[];skip=0
    for x in X:
        v=dict(zip(names,x));n=dict(NAT,eta3=v['eta3'],eta2=v['eta2'],p0=v['p0'],p1=min(1,v['p0']*v['rr']),p2=v['p2'],r=v['r'],t2=v['t2'],dF=v['dF'],s=v['s'],w=v['w'],e=v['e'])
        try:b=setup(n,r0=v['R0'],phi=v['phi'],pt=v['pt'],inc=v['inc'])
        except ValueError:skip+=1;continue
        x0=ee(b);y0=sim(b,x0,tt,True)[[12,10,11],-1];row=[]
        for k in LAB:
            P=programme(b,k);y=sim(P,x0,tt,True)[[12,10,11],-1];row.append(list(100*(1-y/y0))+[RR(P)])
        res.append(row)
    Z=np.array(res);out['unc']={'n':len(Z),'skipped':skip,'prog':{k:{'inf':np.quantile(Z[:,i,0],[.025,.5,.975]).tolist(),'inv':np.quantile(Z[:,i,1],[.025,.5,.975]).tolist(),'dea':np.quantile(Z[:,i,2],[.025,.5,.975]).tolist(),'below1':float((Z[:,i,3]<1).mean()),'inf_up':float((Z[:,i,0]<0).mean())} for i,k in enumerate(LAB)}}
    out['unc']['synergy']=float((Z[:,4,1]>np.maximum(Z[:,0,1],Z[:,1,1])+10).mean())
    # ---- 6. robustness: treated cases still progress / still transmit
    rb={}
    for e in(.25,.75):
        nat=dict(NAT,eta3=e)
        def fit(zt,et):
            b=setup(nat,inc=INC)
            def bld(z):
                c=dict(b,z=z,et=et);c['zt']=z/(c['r']+z+c['mu']) if zt else 0;c['t1']=treated(c,.3);c['b1']*=1.5/RR(c);q1,i1,*_,rr,f=chain(c);return c,(1-1/1.5)*i1*c['mu']/(c['k']+c['mu']-c['w']*rr)
            g=lambda z:(lambda c,x:(c['z']*x+c['zt']*c['g1']*chain(c,x)[3]*x/chain(c,x)[1])*Y*N0-INC)(*bld(z))
            return bld(brentq(g,1e-5,.05))
        for nm,(zt,et) in{'base':(0,0),'progress':(1,0),'transmit':(0,1),'both':(1,1)}.items():
            c,x=fit(zt,et);x0=state(c,x);P=dict(c,t1=treated(c,.6));y0=sim(c,x0,tt,True)[[12,10,11],-1];y=sim(P,x0,tt,True)[[12,10,11],-1]
            rb[f'{e}_{nm}']={'R0_60':RR(P),'averted':(100*(1-y/y0)).tolist(),'resid':float(np.abs(rhs2(0,x0,c)).max())}
    def etastar(et):
        q0,q1,q2,q3,q4,q5,q6=q(B);_,_,_,pi1,pi2=Yout(B);a=B['r']+B['z']+B['mu'];return q5*(1+B['z']/q2-a*et/q3)/(pi1*a-B['p0']*B['r']-B['z']*B['t2']*pi2/q2)
    rb['eta_star_treated_infectious']={t:etastar(t) for t in(0,.25,.5,1.)};out['robust']=rb
    json.dump(out,open('extensions.json','w'),default=float)
    print(json.dumps({k:v for k,v in out.items() if k not in('bistable','traj','season','cap')},indent=0,default=float)[:7000])
    print({k:(v if k!='diag' else {c:(d['Rmin'],d['x_fold'],max((z[2],round(z[0],3)) for z in d['pts'])) for c,d in v.items()}) for k,v in out['cap'].items()})
    print({A:{k:v for k,v in d.items() if k!='curve'} for A,d in se.items()});print({k:(v[0],v[-1]) for k,v in bi.items()})
