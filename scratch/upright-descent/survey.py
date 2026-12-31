# needs: m, sim, planner(main), SHARD=(i,n), OUT, MODE
import sys,json,time,importlib; sys.path.insert(0,'/tmp/col'); import least
from mj import ARM_JOINTS
import clearance as C, ik as I
from scenario import body_kind
from stages import grasp_plan as GP
import pickup as PK
cfg=m.cfg; surface=m.surface; P=lambda: np.asarray(sim.site_pose('gripperframe')[0]).copy(); T=lambda: I.gripper_tilt_deg(sim)
w=sim._world; s_all=sim.data.qpos.copy(); known=set(sim.known)
names=sorted(b for b in sim.known if w.object_pose(b)[0][2]>0.0 and -.13<w.object_pose(b)[0][1]<.22 and .1<w.object_pose(b)[0][0]<.5)
for b in names: sim.believe(b,*[np.array(x) for x in w.object_pose(b)])
from squares import square_to_world
def sq(b):
    p=w.object_pose(b)[0]; return min((f+r for f in 'abcdefgh' for r in '12345678'),key=lambda s:np.hypot(*(np.array(square_to_world(s,cfg,z=surface))[:2]-p[:2])))
home=sim.qpos(); q0=dict(home)
oc,op_,ov=C._pose_for_candidate,C._solve_path_point,A.verify_approach
jobs=[(b,sq(b)) for b in names]; rows=[]
S=[(0,0)]+[(a*d,0) for d in (.5,1) for a in (1,-1)]+[(0,a*d) for d in (.5,1) for a in (1,-1)]
def tilts(path):
    out=[];z=[];s=sim.qpos()
    for q in path: sim.set_qpos({**s,**q},hold=True); out.append(round(T(),1)); z.append(round(1000*float(P()[2])))
    sim.set_qpos(s,hold=True); return out,z
def boardgap(q):
    s=sim.qpos(); sim.set_qpos({**s,**q},hold=True); g=C._min_gap(sim,C.JAW_ONLY_BODIES,['board']); sim.set_qpos(s,hold=True); return round(1000*g,1)
def one(b,s,sh):
    g=PK.geom_for(b) if hasattr(PK,'geom_for') else None
    row=dict(piece=b,square=s,shift=sh); p,q=w.object_pose(b); xy=[p[0]+sh[0]/1000,p[1]+sh[1]/1000]
    sim.believe(b,[xy[0],xy[1],p[2]],np.array(q)); geom,open_g,grasp_z,pre_z=PARAM(b)
    clutter=[n for n in C.obstacle_bodies(sim,skip={b}) if n!='board']
    top=PK.piece_top_xyz(cfg,b,s); looks=PK.find_observe_poses(sim,cfg,top)
    if not looks: row['main']=row['planner']='no look'; return row
    qa=next((q for q in (PK._observe_aim_q(sim,l,top) for l in looks) if q),None) or home; sim.set_qpos({**sim.qpos(),**qa},hold=True)
    vert=PK._vertical_wrist(sim,[xy[0],xy[1],surface+grasp_z])
    if vert: sim.set_qpos({**sim.qpos(),**PK._pitch_path(sim,vert['wrist_flex'],8)[-1]},hold=True)
    gxy=PK._grasp_xy_for_roll(sim,xy,surface+grasp_z,geom,None); pre=PK.find_pregrasp_pose(sim,cfg,gxy)
    if pre is None: row['main']=row['planner']='no pregrasp'; return row
    gf=lambda r:[*PK._grasp_xy_for_roll(sim,xy,surface+grasp_z,geom,r),surface+grasp_z]
    row['entry_tilt']=round(T(),1)
    ap=C.plan_approach(sim,pre,[*gxy,surface+grasp_z],open_g,clutter,source=s,cfg=cfg,scenario=m.sc,grasp_for_roll=gf,target=b)
    if not ap['ok']: row['main']=row['planner']='refused '+str(ap.get('reason')); return row
    row.update(roll=round(ap['roll'],2),tried=ap['tried'],degraded=bool(ap.get('degraded')),grip=ap['gripper'])
    pp=ap.get('path_q'); gr=ap['grasp']; row['planner_path']=tilts(pp) if pp else None; row['planner_board_gap']=boardgap(pp[-1]) if pp else None
    R=least.Reach(sim,ap['roll']); row['least_grasp']=R.least(gr)[0]; row['least_pre']=R.least(ap['pre'])[0]
    row['upright_to_mm']=max([z for z in range(int(1000*gr[2]),121,2) if (R.least([gr[0],gr[1],z/1000])[0] or 999)<=(row['least_grasp'] or 0)+2],default=None)
    path=pp
    st=ov(sim,ap['pre'],gr,clutter,float(ap['gripper']),ap['roll'],tuple(ap['lock_joints']),cfg=cfg,target=b,margin=C.HARD_MARGIN if ap.get('degraded') else None)
    row['reverify']=st
    if st=='ok': path=getattr(sim,'_cand_path',None) or path
    else:
        ag=C.plan_approach(sim,ap['pre'],gr,open_g,clutter,source=s,cfg=cfg,scenario=m.sc,grasp_for_roll=gf,target=b); row['replan']=bool(ag['ok'])
        if not ag['ok']: row['main']='refused '+str(ag.get('reason')); return row
        path=ag.get('path_q'); ap=ag; gr=ap['grasp']
    # what _apply_approach leaves: 6 straight points, hand down, each solved from the last
    q=sim.qpos(); q['wrist_roll']=ap['roll']; q['gripper']=ap['gripper']; sim.set_qpos(q,hold=True)
    a=P(); prez=np.array(ap['pre'])
    for i in range(6): I.solve_ik_down(sim,a+(prez-a)*(i+1)/6,lock_joints=('wrist_roll',))
    at=sim.qpos(); row['arrive_tilt']=round(T(),1)
    sv=A._follow_q_path; A._follow_q_path=lambda *x,**k:True
    try: col=A._descend_column(sim,gr,('wrist_roll',))
    finally: A._follow_q_path=sv
    row['column']=col is not None; ex=col or path
    row['main']=tilts(ex); row['main_board_gap']=boardgap(ex[-1]); row['main_jump_rad']=round(max(abs(ex[0][j]-at[j]) for j in ARM_JOINTS),2) if not col else None
    if pp: row['planner_jump_rad']=round(max(abs(pp[0][j]-at[j]) for j in ARM_JOINTS),2)
    return row
t0=time.time()
with sim.probe():
    for i,(b,s) in enumerate(jobs):
        if i%SHARD[1]!=SHARD[0]: continue
        for sh in S:
            sim.set_qpos(home,hold=True)
            try: rows.append(one(b,s,sh))
            except Exception as e:
                import traceback; rows.append(dict(piece=b,square=s,shift=sh,err=traceback.format_exc()[-600:]))
        sim.believe(b,*[np.array(x) for x in w.object_pose(b)])
    sim.set_qpos(home,hold=True)
json.dump(rows,open(OUT,'w'),default=float); print(len(jobs),'pieces',len(rows),'rows',round(time.time()-t0),'s errs',sum('err' in r for r in rows)); print([r['err'] for r in rows if 'err' in r][:1])
