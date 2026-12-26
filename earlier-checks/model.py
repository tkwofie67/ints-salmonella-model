import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
B=dict(b1=.02,b2=.28,bc=.4,bf=.01,z=.3,r1=.1,r2=.14,t1=.4,t2=.35,g1=.2,g2=.25,d1=.143,d2=.1,d3=.25,al1=.4,al2=.5,al3=.0025,dF=.13,s=.3,mu=.0041,L=.75,k=.5,nu=.05,e=.01,w=.0814)
def parts(p,s3=False):
    g=lambda n:p[n]
    a1=p['k']+p['mu'];a2=p['z']+p['t1']+p['mu']+p['d1'];a3=p['t2']+p['mu']+p['d2'];a4=p['r1']+p['g1']+p['mu'];a5=p['r2']+p['g2']+p['mu']+p['d3'];a6=p['s']+p['mu']
    S=p['L']*(p['e']+p['mu'])/p['mu']/(p['nu']+p['e']+p['mu'])
    c=p['r1']*p['t1']/a4/a6+p['r2']*p['z']*p['t2']/a3/a5/a6
    q=S*p['k']/a1/a2
    return S,np.array([q*p['b1'],q*p['b2']*p['z']/a3,q*p['bc']*c,q*p['bf']/p['dF']*(p['al1']+p['al2']*p['z']/a3+p['al3']*c)])
R0=lambda p:parts(p)[1].sum()
def rhs(t,x,p):
    S,V,E,I1,I2,T1,T2,C,R,F=x;l=p['b1']*I1+p['b2']*I2+p['bc']*C+p['bf']*F;m=p['mu']
    return [p['L']+p['w']*R+p['e']*V-l*S-(p['nu']+m)*S,p['nu']*S-(p['e']+m)*V,l*S-(p['k']+m)*E,p['k']*E-(p['z']+p['t1']+m+p['d1'])*I1,p['z']*I1-(p['t2']+m+p['d2'])*I2,p['t1']*I1-(p['r1']+p['g1']+m)*T1,p['t2']*I2-(p['r2']+p['g2']+m+p['d3'])*T2,p['r1']*T1+p['r2']*T2-(p['s']+m)*C,p['g1']*T1+p['g2']*T2+p['s']*C-(p['w']+m)*R,p['al1']*I1+p['al2']*I2+p['al3']*C-p['dF']*F]
if __name__=='__main__':
    S,q=parts(B);print('S*',S,'N0',B['L']/B['mu'],'R0',q.sum(),'parts',q,q/q.sum())
    for n in B:
        h=1e-6;P=dict(B);P[n]*=1+h;M=dict(B);M[n]*=1-h;print(n,round((R0(P)-R0(M))/(2*h)/R0(B),4))
    for n in('nu','dF','t'):
        for v in (0,.01,.02,.04,.05,.1,.2,.4,.6,.8,1,10,1e6):
            P=dict(B)
            if n=='t':P['t1']=P['t2']=v/2
            else:P[n]=v
            if n=='dF'and v==0:continue
            print(n,v,round(R0(P),3),end='; ')
        print()
    P=dict(B)
    f=lambda v:R0({**B,'nu':v})-1
    print('nu crit',brentq(f,0,1e4))
    x0=[800,0,0,10,5,0,0,0,0,0]
    s=solve_ivp(rhs,(0,20000),x0,args=(B,),method='LSODA',rtol=1e-9,atol=1e-10,t_eval=[365,20000]);print(s.y.T.round(3))
