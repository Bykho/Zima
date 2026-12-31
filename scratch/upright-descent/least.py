"""Exact reach of the arm: every elbow-up/down pose for a hand point at a given lean, joint limits applied. Diagnosis only."""
import numpy as np, mujoco
class Reach:
    def __init__(s,sim,roll):
        m=sim.model; d=mujoco.MjData(m); d.qpos[:]=sim.data.qpos
        J=['shoulder_pan','shoulder_lift','elbow_flex','wrist_flex','wrist_roll']; s.J=J
        s.id=[sim._joint[j] for j in J]; adr=[m.jnt_qposadr[i] for i in s.id]; s.m,s.d,s.adr=m,d,adr
        for a,v in zip(adr,[0,0,0,0,roll]): d.qpos[a]=v
        mujoco.mj_forward(m,d); s.sid=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_SITE,'gripperframe'); s.roll=roll
        anc=d.xanchor[s.id].copy(); ax=d.xaxis[s.id].copy(); s.pan=anc[0]; s.pz=np.sign(ax[0,2])
        n=ax[1]; s.n=n; s.sg=[1,np.sign(ax[2]@n),np.sign(ax[3]@n)]; s.par=min(abs(ax[2]@n),abs(ax[3]@n),1-abs(n[2]),abs(ax[0,2]))
        s.er=np.cross(n,[0,0,1.]); s.er/=np.linalg.norm(s.er)   # in-plane horizontal
        P=lambda v:np.array([v@s.er,v[2]])
        ee=d.site_xpos[s.sid]; X=d.site_xmat[s.sid].reshape(3,3)[:,0]
        s.a0=P(anc[1]-s.pan); s.L1=P(anc[2]-anc[1]); s.L2=P(anc[3]-anc[2]); s.L3=P(ee-anc[3]); s.off=(ee-s.pan)@n; s.X=P(X); s.Xn=X@n
        # rotation about n: er -> ? sign so that rot(t) in (er,z) matches
        k=np.cross(n,s.er); s.rs=np.sign(k[2]); s.lim=[m.jnt_range[i] for i in s.id]
    def R(s,t): t=t*s.rs; c,q=np.cos(t),np.sin(t); return np.array([[c,-q],[q,c]])
    def fk(s,q):
        for a,v in zip(s.adr,[*q,s.roll]): s.d.qpos[a]=v
        mujoco.mj_kinematics(s.m,s.d); X=s.d.site_xmat[s.sid].reshape(3,3)[:,0]
        return s.d.site_xpos[s.sid].copy(),float(np.degrees(np.arccos(np.clip(-X[2],-1,1))))
    def sols(s,p,lean):
        """lean: signed in-plane angle of the hand from straight down (deg). -> list of (pan,lift,elbow,flex)"""
        v=np.asarray(p,float)-s.pan; rho=np.hypot(v[0],v[1])
        if rho<abs(s.off): return []
        out=[]; base=np.arctan2(s.X[1],s.X[0]); th=s.rs*((-np.pi/2+np.radians(lean))-base)
        for r in (np.sqrt(rho**2-s.off**2),):
            # hand point = r*er' + off*n'
            loc=np.arctan2((r*s.er+s.off*s.n)[1],(r*s.er+s.off*s.n)[0]); pan=(np.arctan2(v[1],v[0])-loc+np.pi)%(2*np.pi)-np.pi; pan*=s.pz
            w=np.array([r,v[2]])-s.R(th)@s.L3-s.a0; D=np.linalg.norm(w); l1,l2=np.linalg.norm(s.L1),np.linalg.norm(s.L2)
            c=(D*D-l1*l1-l2*l2)/(2*l1*l2)
            if abs(c)>1: continue
            for g in (np.arccos(c),-np.arccos(c)):
                # angle from L1dir to L2dir in plane
                a1=np.arctan2(w[1],w[0])-np.arctan2(l2*np.sin(g),l1+l2*np.cos(g)); a2=a1+g
                t1=s.rs*(a1-np.arctan2(s.L1[1],s.L1[0])); t2=s.rs*(a2-np.arctan2(s.L2[1],s.L2[0]))
                W=lambda t:(t+np.pi)%(2*np.pi)-np.pi
                q=[pan,W(t1),s.sg[1]*W(t2-t1),s.sg[2]*W(th-t2)]
                if all(lo-1e-6<=x<=hi+1e-6 for x,(lo,hi) in zip(q,s.lim)): out.append(q)
        return out
    def least(s,p,step=.25):
        """(least tilt deg from straight down, [poses at it])"""
        for a in np.arange(0,120,step):
            r=[q for L in ((a,-a) if a else (0.,)) for q in s.sols(p,L)]
            if r: return s.fk(r[0])[1],r
        return None,[]
