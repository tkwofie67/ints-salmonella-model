"""All numerical results of the revised iNTS manuscript. Run: python3 ints.py  (writes results.json; needs numpy, scipy)"""
import json, numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from scipy.stats import qmc, rankdata
Y=365.; N0=1e5                       # results are per 100,000 people
INC=227.                             # invasive cases per 100,000 per year, Africa (Ao et al. 2015)
NAT=dict(mu=1/(63.8*Y),k=1.,r=.2,z=.006,g1=1/3,g2=.9/7,d2=.025,t2=.225,d3=.1/7,p0=.16,p1=.31,p2=.31,
         s=np.log(2)/35,w=1/Y,e=1/(5*Y),nu=0.,dF=.1,eta2=1.,eta3=.25)
PT=.3; R0B=1.5; PHI=1/3                   # P(mild case treated), R0, environmental share at baseline
def q(p): m=p['mu']; return (p['k']+m,p['r']+p['z']+p['t1']+m,p['t2']+p['d2']+m,p['g1']+m,p['g2']+p['d3']+m,p['s']+m,p['w']+m)
def Yout(p):
    q0,q1,q2,q3,q4,q5,q6=q(p); env=p['bf']/p['dF']
    B=[p['b1']*x*(1+env) for x in(1,p['eta2'],p['eta3'])]   # shedding proportional to infectiousness, bf in units of b1
    pi1=p['p1']*p['g1']/q3; pi2=p['p2']*p['g2']/q4; YC=B[2]/q5; Y2=(B[1]+p['t2']*pi2*YC)/q2
    Y1=(B[0]+p['z']*Y2+(p['p0']*p['r']+p['t1']*pi1)*YC)/q1
    return YC,Y2,Y1,pi1,pi2
def R0(p): return p['k']/(p['k']+p['mu'])*Yout(p)[2]*(p['e']+p['mu'])/(p['nu']+p['e']+p['mu'])   # b's are per day, S*/N0
def rhs(t,x,p):                          # proportions of N0
    S,V,E,I1,I2,T1,T2,C,R,F=x[:10]; m=p['mu']
    l=p['b1']*(I1+p['eta2']*I2+p['eta3']*C+p['bf']*F)
    dS=m+p['w']*R+p['e']*V-l*S-(p['nu']+m)*S
    return [dS,p['nu']*S-(p['e']+m)*V,l*S-(p['k']+m)*E,p['k']*E-(p['r']+p['z']+p['t1']+m)*I1,p['z']*I1-(p['t2']+p['d2']+m)*I2,
     p['t1']*I1-(p['g1']+m)*T1,p['t2']*I2-(p['g2']+p['d3']+m)*T2,p['p0']*p['r']*I1+p['p1']*p['g1']*T1+p['p2']*p['g2']*T2-(p['s']+m)*C,
     (1-p['p0'])*p['r']*I1+(1-p['p1'])*p['g1']*T1+(1-p['p2'])*p['g2']*T2+p['s']*C-(p['w']+m)*R,
     I1+p['eta2']*I2+p['eta3']*C-p['dF']*F]+([p['z']*I1,p['d2']*I2+p['d3']*T2,l*S] if len(x)>10 else [])
def ee(p):
    q0,q1,q2,q3,q4,q5,q6=q(p); r0=R0(p)
    if r0<=1: return np.array([(p['e']+p['mu'])/(p['nu']+p['e']+p['mu']),p['nu']/(p['nu']+p['e']+p['mu'])]+[0.]*8)
    i1=p['k']/q1;i2=p['z']*i1/q2;t1=p['t1']*i1/q3;t2=p['t2']*i2/q4;c=(p['p0']*p['r']*i1+p['p1']*p['g1']*t1+p['p2']*p['g2']*t2)/q5
    rr=((1-p['p0'])*p['r']*i1+(1-p['p1'])*p['g1']*t1+(1-p['p2'])*p['g2']*t2+p['s']*c)/q6; f=(i1+p['eta2']*i2+p['eta3']*c)/p['dF']
    E=p['mu']*(1-1/r0)/(q0-p['w']*rr); S=(p['e']+p['mu'])/(p['nu']+p['e']+p['mu'])/r0
    return np.array([S,p['nu']*S/(p['e']+p['mu']),E,i1*E,i2*E,t1*E,t2*E,c*E,rr*E,f*E])
def rates(p): x=ee(p); return p['z']*x[3]*Y*1e5,(p['d2']*x[4]+p['d3']*x[6])*Y*1e5,(p['k']+p['mu'])*x[2]*Y*1e5  # invasive, deaths, infections per 1e5/yr
def setup(nat,r0=R0B,phi=PHI,pt=PT,inc=None):
    """transmission scale from R0; environmental share phi; progression z from the invasive incidence."""
    p=dict(nat)
    def build(z):
        p['z']=z; p['t1']=pt/(1-pt)*(p['r']+z+p['mu']); p['bf']=phi/(1-phi)*p['dF']; p['b1']=1.; p['b1']=r0/R0(p); return p
    if inc is not None: p['z']=brentq(lambda z:rates(build(z))[0]-inc,1e-7,5)
    return dict(build(p['z']))
def eta_star(p):                         # Proposition: critical relative infectiousness of carriers
    q0,q1,q2,q3,q4,q5,q6=q(p); _,_,_,pi1,pi2=Yout(p); a=p['r']+p['z']+p['mu']
    den=pi1*a-p['p0']*p['r']-p['z']*p['t2']*pi2/q2
    return q5*(1+p['z']*p['eta2']/q2)/den if den>0 else np.inf
def jac(x,p):
    J=np.zeros((10,10))
    for j in range(10):
        h=1e-7*max(1e-3,abs(x[j]));u=x.copy();d=x.copy();u[j]+=h;d[j]-=h;J[:,j]=(np.array(rhs(0,u,p))-np.array(rhs(0,d,p)))/(2*h)
    return J
def run(p,x0,T=10*Y,n=121):
    s=solve_ivp(rhs,(0,T),np.append(x0,[0,0,0]),args=(p,),method='LSODA',rtol=1e-8,atol=1e-13,t_eval=np.linspace(0,T,n)); return s.t,s.y
if __name__=='__main__':
    out={'incidence':INC}
    B=setup(NAT,inc=INC); out['base']=B; out['R0']=R0(B); out['rates']=rates(B); out['ee']=(ee(B)*N0).tolist()
    # checks: NGM, equilibrium, spectra
    q_=q(B);V=np.diag([q_[0],q_[1],q_[2],q_[3],q_[4],q_[5],B['dF']]);V[1,0]=-B['k'];V[2,1]=-B['z'];V[3,1]=-B['t1'];V[4,2]=-B['t2'];V[5,1]=-B['p0']*B['r'];V[5,3]=-B['p1']*B['g1'];V[5,4]=-B['p2']*B['g2'];V[6,1]=-1;V[6,2]=-B['eta2'];V[6,5]=-B['eta3']
    F=np.zeros((7,7));F[0,[1,2,5,6]]=B['b1']*np.array([1,B['eta2'],B['eta3'],B['bf']])
    out['check']={'R0_eig':float(max(abs(np.linalg.eigvals(F@np.linalg.inv(V))))),'ee_resid':float(np.abs(rhs(0,ee(B),B)).max()),'ee_eig':float(np.linalg.eigvals(jac(ee(B),B)).real.max())}
    YC,Y2,Y1,pi1,pi2=Yout(B);q0,q1,q2,q3,q4,q5,q6=q(B)
    d=[B['b1'],B['z']*B['b1']*B['eta2']/q2]; tot=Y1*q1; car=(B['p0']*B['r']+B['t1']*pi1+B['z']*B['t2']*pi2/q2)*B['b1']*B['eta3']/q5
    out['shares']={'mild':d[0]/tot,'severe':d[1]/tot,'carrier':car/tot,'env':1-(sum(d)+car)/tot}
    out['CFR']=rates(B)[1]/rates(B)[0]; out['prog']=rates(B)[0]/rates(B)[2]
    out['eta_star']=eta_star(B)
    el={}
    for k in('b1','bf','eta2','eta3','k','r','z','t1','t2','g1','g2','d2','d3','p0','p1','p2','s','dF','mu','w','e'):
        P=dict(B);M=dict(B);P[k]*=1.0001;M[k]*=.9999;el[k]=(R0(P)-R0(M))/(2e-4)/R0(B)
    V_=dict(B,nu=.1/Y);
    for k in('nu','e'):
        P=dict(V_);M=dict(V_);P[k]*=1.0001;M[k]*=.9999;el[k+'_at10pc']=(R0(P)-R0(M))/(2e-4)/R0(V_)
    out['elasticity']=el
    # scenarios for R0
    out['scen']={}
    for r in(1.1,1.25,1.5,2.,3.):
        p=setup(NAT,r0=r,inc=INC); th={}
        th['prog']=rates(p)[0]/rates(p)[2]; th['nu_c_per_year']=(p['e']+p['mu'])*(r-1)*Y; th['protected']=1-1/r
        A=(1-PHI)*r; th['sanit_mult']=(PHI*r/(1-A) if A<1 else None)
        for nm,eta in(('025',.25),('01',.1)):
            pp=setup(dict(NAT,eta3=eta),r0=r,inc=INC);PL=dict(pp,t1=1e6);th['treat_floor_'+nm]=R0(PL);
            f=lambda x:R0(dict(pp,t1=x/(1-x)*(pp['r']+pp['z']+pp['mu'])))-1
            th['treat_c_'+nm]=brentq(f,0,.99999) if f(.99999)<0<f(0) else None
        out['scen'][r]=th
    # Fig treatment: R0, invasive incidence and deaths against P(treated), transmission scale fixed at baseline
    tr={}
    for eta in(.1,.25,.5,1.):
        p=setup(dict(NAT,eta3=eta),inc=INC);rows=[]
        for x in np.linspace(0,.9,19):
            P=dict(p,t1=x/(1-x)*(p['r']+p['z']+p['mu']));a=rates(P);rows.append([x,R0(P),a[0],a[1],a[2]])
        tr[eta]={'rows':rows,'eta_star':eta_star(p),'z':p['z']}
    out['treat']=tr
    # critical eta* against excess carriage and carriage duration
    cr={}
    for D in(20,50,100):
        rows=[]
        for x in np.linspace(.165,.6,30):
            p=setup(dict(NAT,p1=x,s=1/D),inc=None);rows.append([x,min(eta_star(p),1e9)])
        cr[D]=rows
    out['crit']=cr
    # bifurcation diagram: invasive incidence and prevalence of infection against R0 (transmission scale varied)
    bd=[]
    for r in (1,1.05,1.1,1.2,1.35,1.5,1.75,2,2.5,3):
        P=dict(B,b1=B['b1']*r/R0B);a=rates(P);J=np.linalg.eigvals(jac(ee(P),P)).real.max();bd.append([r,a[0],a[2],J])
    out['bifurcation']=bd
    # vaccination x sanitation contours: annual effective vaccination that gives R0=1
    out['contour']={r:[[m,max(0.,((r*((1-PHI)+PHI/m))-1)*(NAT['e']+NAT['mu'])*Y)] for m in np.linspace(1,6,11)] for r in(1.1,1.5,2.,3.)}
    # ten-year programmes from the endemic state
    x0=ee(B);a=B['r']+B['z']+B['mu'];tq=lambda x:x/(1-x)*a
    prog={'none':{},'vacc':dict(nu=.1/Y),'sanit':dict(dF=.2),'mild60':dict(t1=tq(.6)),'mild0':dict(t1=0.),'severe':dict(t2=.45),'vacc+sanit':dict(nu=.1/Y,dF=.2),'vacc+sanit+severe':dict(nu=.1/Y,dF=.2,t2=.45),'all':dict(nu=.1/Y,dF=.2,t2=.45,t1=tq(.6))}
    res={};b=None
    for eta in(.25,.75):
        BB=setup(dict(NAT,eta3=eta),inc=INC);x0=ee(BB);a=BB['r']+BB['z']+BB['mu'];res[eta]={}
        for k,c in prog.items():
            c=dict(c)
            if 't1' in c and c['t1']>0:c['t1']=tq(.6)
            P=dict(BB,**c);t,y=run(P,x0)
            if k=='none':b=y
            inv=np.gradient(y[10],t)*Y*1e5
            res[eta][k]={'R0':R0(P),'cases':y[10,-1]*N0,'deaths':y[11,-1]*N0,'infections':y[12,-1]*N0,'c_av':100*(1-y[10,-1]/b[10,-1]),'d_av':100*(1-y[11,-1]/b[11,-1]),'i_av':100*(1-y[12,-1]/b[12,-1]),'curve':[[t[i]/Y,P['z']*y[3,i]*Y*1e5] for i in range(0,121,2)]}
    out['programmes']=res
    # LHS + PRCC
    names=['R0','phi','eta3','eta2','p0','rr','p2','r','z','pt','t2','dF','s','w','e','cov']
    lo=np.array([1.05,.05,.05,.5,.05,1.29,.04,1/7,.002,.05,.1,.034,1/100,1/(2*Y),1/(10*Y),.02]);hi=np.array([3,.8,1,2,.3,2.98,.4,.5,.05,.5,1,.41,1/20,1/60,1/(2*Y),.3])
    U=qmc.LatinHypercube(16,seed=1).random(4000);X=lo+(hi-lo)*U
    G=[];
    for x in X:
        v=dict(zip(names,x));n=dict(NAT,eta3=v['eta3'],eta2=v['eta2'],p0=v['p0'],p1=min(1,v['p0']*v['rr']),p2=v['p2'],r=v['r'],z=v['z'],t2=v['t2'],dF=v['dF'],s=v['s'],w=v['w'],e=v['e'])
        p=setup(n,r0=v['R0'],phi=v['phi'],pt=v['pt']);R=R0(p);a=p['r']+p['z']+p['mu']
        G.append([R0(dict(p,nu=v['cov']/Y))/R-1,R0(dict(p,dF=2*p['dF']))/R-1,R0(dict(p,t1=2*p['t1']))/R-1,eta_star(p),p['eta3']])
    G=np.array(G);out['lhs']={'treat_raises':float((G[:,2]>1e-12).mean()),'agree_prop':float(((G[:,2]>0)==(G[:,4]>G[:,3])).mean()),'eta_star_q':[float(z) for z in np.quantile(G[:,3],[.025,.25,.5,.75,.975])],'rel':{n:[float(z)*100 for z in np.quantile(G[:,i],[.025,.5,.975])] for i,n in enumerate(['vacc','sanit','treat'])}}
    idx=np.array([rankdata(c) for c in X.T]).T;idx=(idx-idx.mean(0))/idx.std(0);pr={}
    for i,nm in enumerate(['vacc','sanit','treat']):
        yy=rankdata(G[:,i]);yy=(yy-yy.mean())/yy.std();C=np.corrcoef(np.c_[idx,yy].T);P=np.linalg.inv(C);pr[nm]={names[j]:float(-P[j,-1]/np.sqrt(P[j,j]*P[-1,-1])) for j in range(16)}
    out['prcc']=pr
    # local stability of the endemic equilibrium at random parameters
    rng=np.random.default_rng(0);bad=n=0
    for _ in range(5000):
        nat={k:v*10**rng.uniform(-1,1) for k,v in NAT.items()}
        for k in('p0','p1','p2'):nat[k]=rng.uniform(0,1)
        nat['nu']=10**rng.uniform(-6,-1);p=setup(nat,r0=1,phi=rng.uniform(.01,.95),pt=rng.uniform(.01,.95));p['b1']*=10**rng.uniform(.01,1.3)
        if R0(p)<=1:continue
        n+=1;J=jac(ee(p),p);bad+=np.linalg.eigvals(J).real.max()>1e-9*abs(J).max()
    out['ee_random']=[n,int(bad)]
    json.dump(out,open('results.json','w'),indent=1,default=float)
