import sys,os
root='/tmp/zima-fit'; sys.path.insert(0,root+'/sim'); os.chdir(root)
import numpy as np, robot, mujoco
from stages import approach as A
on=[0]; k=[0]
oa=robot.RealRobot.attach if hasattr(robot,'RealRobot') else None
cls=[c for c in vars(robot).values() if isinstance(c,type) and 'attach' in vars(c)][0]; oa=cls.attach
def attach(self,body):
    w=self._world
    if on[0]:
        b0=np.array(self.object_pose(body)[0]); oa(self,body); b1=np.array(self.object_pose(body)[0])
        print('ATTACH',body,'belief',np.round(b0*1000,1),'->',np.round(b1*1000,1),'true',np.round(np.array(w.object_pose(body)[0])*1000,1),'load',round(self.gripper_load(),2),'ee',np.round(np.array(self.site_pose('gripperframe')[0])*1000,1),'gripper',round(self.qpos()['gripper'],3),file=sys.stderr)
        c=[]
        for i in range(w.data.ncon):
            q=w.data.contact[i]; n=[w.body_name(int(w.model.geom_bodyid[x])) for x in (q.geom1,q.geom2)]
            if any(x in ('gripper','moving_jaw_so101_v1','camera_mount','wrist') or 'cam' in str(x) for x in n):
                f=np.zeros(6); mujoco.mj_contactForce(w.model,w.data,i,f); c.append((n,round(float(f[0]),2),np.round(q.pos*1000,1).tolist()))
        print('   hand contacts',c,file=sys.stderr)
    else: oa(self,body)
cls.attach=attach
o=A._physical_descend_path; 
def f(sim,*a):
    k[0]+=1; on[0]=k[0]==4
    if on[0]:
        n=[0]; w=sim._world; prev=sim.on_step
        def h():
            if prev: prev()
            n[0]+=1
            if n[0]%25==0:
                c=[(w.body_name(int(w.model.geom_bodyid[w.data.contact[i].geom1])),w.body_name(int(w.model.geom_bodyid[w.data.contact[i].geom2]))) for i in range(w.data.ncon)]
                print(n[0],'ee z',round(1000*float(sim.site_pose('gripperframe')[0][2]),1),'load',round(sim.gripper_load(),2),'true knight',np.round(np.array(w.object_pose('knight_b8')[0])*1000,1),[x for x in c if any(y in ('gripper','moving_jaw_so101_v1') for y in x)],file=sys.stderr)
        sim.on_step=h
        try: r=o(sim,*a)
        finally: sim.on_step=prev
        on[0]=0; return r
    return o(sim,*a)
A._physical_descend_path=f
import play; sys.argv=['play.py']+"g1 f3 b8 c6 f3 e5 c6 d4".split()+['--headless']; play.main()
