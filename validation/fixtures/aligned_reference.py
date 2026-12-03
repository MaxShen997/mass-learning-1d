"""Independent scalar-root evaluation of the aligned smooth contact equations."""
import numpy as np
import mujoco
from scipy.optimize import brentq

DT=.02
SOLREF=(.02,1.)
SOLIMP=(.9,.95,.001,.5,2.)


def step(x,u,m,delta):
    x=np.asarray(x,float);u=float(u);m=float(m);delta=float(delta)
    if m<=0 or delta<=0 or abs(u)>.8 or np.any(abs(x[:2])>=1.8):
        raise ValueError('Outside interior/positive parameter domain')
    qp,qo,vp,vo=x
    if qo==qp: raise ValueError('Ordering switch; use branch wrapper')
    n=np.sign(qo-qp);d=n*(qo-qp)-.1;J=np.array([-n,n]);M=np.array([.1,m])
    f=np.array([10*(u-vp),-10*vo]);a0=f/M
    tc=max(SOLREF[0],2*DT);dr=SOLREF[1]
    dmin,dmax,width,mid,power=SOLIMP
    z=abs(d)/width
    zpart=z**power/mid**(power-1) if z<mid else 1-(1-z)**power/(1-mid)**(power-1)
    imp=np.clip(dmin+zpart*(dmax-dmin),dmin,dmax) if z<=1 else dmax
    K=1/(dmax*dmax*tc*tc*dr*dr);B=2/(dmax*tc)
    D=1/max((1/.1+1/m)*(1-imp)/imp,mujoco.mjMINVAL)
    aref=-B*(J@x[2:])-K*imp*d
    g=aref-J@a0;W=np.sum(J*J/M)
    h=(1-d/np.sqrt(d*d+delta*delta))/2
    eps=delta/DT**2
    positive=lambda t:(t+np.hypot(t,eps))/2
    scale=D*h
    upper=scale*positive(g)
    force=0. if upper==0 else brentq(lambda lam:lam-scale*positive(g-W*lam),0,upper,xtol=1e-14)
    acc=(f+J*force)/(M+10*DT)
    vn=x[2:]+DT*acc
    y=np.r_[x[:2]+DT*vn,vn]
    if np.any(abs(y[:2])>=1.8):raise ValueError('Next state outside interior domain')
    residual=force-scale*positive(g-W*force)
    return y,dict(force=force,g=g,D=D,impedance=imp,aref=aref,
                  contact_distance=d,normal=n,root_residual=residual,
                  integration_residual=np.max(abs(vn-x[2:]-DT*acc)))
