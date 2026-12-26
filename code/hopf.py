"""Two-parameter bifurcation diagram with limited treatment capacity: fold and Hopf curves, and stable cycles.
60% of mild cases treated when capacity is not limiting, eta_c=0.25. Run: python3 hopf.py (writes hopf.json)"""
from extensions import *
import json
B=setup(NAT,inc=INC);P=dict(B,t1=treated(B,.6));out={'curves':[],'cycles':[]}
def eq(p,x):
    R=branch(p,x);pp=dict(p,b1=p['b1']*R/RR(p));return R,pp,np.linalg.eigvals(jac2(state(pp,x),pp))
def osc(e):
    c=e[np.abs(e.imag)>1e-6];return c[c.real.argmax()] if len(c) else None
for cap in(1,2,3,4,5,6,7,8.5,10,12,14,16,18,20,22,25,28,32,36,40,45,50,60):
    p=dict(P,H=P['t1']/(cap/N0));g=np.geomspace(1e-6,.012,500);r=np.array([branch(p,x) for x in g]);i=int(np.nanargmin(r));xs=np.geomspace(max(g[max(i-1,0)],1e-6),.012,700)
    H=[];prev=None
    for x in xs:
        if np.isnan(branch(p,x)):break
        R,pp,e=eq(p,x);u=e.real.max()>1e-9;o=osc(e)
        if prev and prev[0]!=u and o is not None and abs(o.real)<2e-4 and R>r[i]: H.append((float(R),float(p['z']*x*Y*N0),float(2*np.pi/abs(o.imag)/Y),'stable above' if not u else 'unstable above'))
        prev=(u,)
    out['curves'].append([cap,float(np.nanmin(r)),H]);print(cap,round(float(np.nanmin(r)),4),H)
for cap,R in((18,.995),(18,1.01),(18,1.03),(18,1.05),(18,1.07),(22,1.03),(22,1.08),(30,1.03),(30,1.08)):
    p=dict(P,H=P['t1']/(cap/N0));xs=np.geomspace(1e-6,.012,5000);r=np.array([branch(p,x) for x in xs]);i=int(np.nanargmin(r));x=np.interp(R,r[i:][~np.isnan(r[i:])],xs[i:][~np.isnan(r[i:])]);RR_,pp,e=eq(p,x);res=[]
    for amp in(1.02,3.):
        y0=state(pp,x);y0[2:8]*=amp;y0[9]*=amp;y0[8]-=y0[2:8].sum()*(1-1/amp);t=np.linspace(0,400*Y,16001);y=sim(pp,y0,t);w=pp['z']*y[3]*Y*N0;L=w[-2400:];pk=[j for j in range(1,2399) if L[j]>L[j-1] and L[j]>=L[j+1]]
        res.append((round(L.min(),3),round(L.max(),1),round(float(np.mean(np.diff(pk)))*.025,2) if len(pk)>2 else None,round(L.mean(),1)))
    out['cycles'].append([cap,R,float(pp['z']*x*Y*N0),res]);print('cycle',cap,R,'eq',round(pp['z']*x*Y*N0,1),'unstable' if e.real.max()>0 else 'stable',res)
json.dump(out,open('hopf.json','w'),default=float)
