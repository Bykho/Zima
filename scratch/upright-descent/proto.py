# Scratch prototype: least-lean grasp first, then climb from it, keeping the grasp angle as far as the arm allows.
import numpy as np
STEP=.008
def climb(sim,pre,grasp,roll,gripper):
    import ik as I, carry
    q=sim.qpos(); q['gripper']=float(gripper); q['wrist_roll']=C._clip_roll(sim,roll if roll is not None else q['wrist_roll']); sim.set_qpos(q,hold=True)
    P=lambda: np.asarray(sim.site_pose('gripperframe')[0])
    if not I.solve_ik_down(sim,grasp,lock_joints=('wrist_roll',)): return None
    _,R=sim.site_pose('gripperframe'); v=np.asarray(R).reshape(3,3).T@carry.UP
    path=[sim.qpos()]; pre=np.asarray(pre,float); grasp=np.asarray(grasp,float); n=int(np.ceil(np.linalg.norm(pre-grasp)/STEP))
    for i in range(1,n+1):
        p=grasp+(pre-grasp)*i/n
        if not I.solve_ik_down(sim,p,lock_joints=('wrist_roll',),x_axis=carry.UP,local_axis=v,tilt_tol_deg=1.0,ori_weight=.3): return None
        if np.linalg.norm(P()-p)>.0075: return None
        path.append(sim.qpos())
    return path[::-1]
def checks(sim,path,gripper,neighbors,tgt,margin):
    worst=1.0
    for q in path:
        sim.set_qpos(q,hold=True); worst=min(worst,C.neighbor_approach_gap(sim,neighbors))
        if worst<C._HARD_MARGIN: return 'collision',worst
        if tgt and C._min_gap(sim,C.JAW_ONLY_BODIES,tgt)<C._TARGET_MARGIN: return 'target',worst
    worst=min(worst,C._close_sweep_gap(sim,gripper,neighbors,tgt))
    return ('ok' if worst>=margin else 'collision'),worst
from mj import probing
@probing
def cand(sim,pre,grasp,neighbors,gripper,roll,cfg=None,require_extract=True,target=None,margin=None):
    margin=C.approach_margin_m(cfg) if margin is None else float(margin); sim._cand_min_gap=None; sim._cand_path=None; lock=('wrist_roll',)
    here=np.asarray(sim.site_pose('gripperframe')[0]).copy(); pre=np.asarray(pre,float); tgt=[target] if target else []
    path=climb(sim,pre,grasp,roll,gripper)
    if path is None: return 'ik',lock
    sim.set_qpos(path[0],hold=True); worst=1.0
    for u in (.8,.4):
        if not C.solve_ik_down(sim,here+(pre-here)*u,lock_joints=lock): return 'ik',lock
        worst=min(worst,C.neighbor_approach_gap(sim,neighbors))
    st,w=checks(sim,path,gripper,neighbors,tgt,margin); worst=min(worst,w)
    if st=='ok' and worst<margin: st='collision'
    if st=='target': return st,lock
    if require_extract:
        sim.set_qpos(path[-1],hold=True)
        hit=C._extract_clear(sim,grasp,neighbors,lock,cfg,vertical=True)
        if hit: hit=C._extract_clear(sim,grasp,neighbors,('wrist_roll','wrist_flex'),cfg)
        if hit: return hit,lock
    sim._cand_min_gap=float(worst); sim._cand_path=path; return st,lock
@probing
def verify(sim,pre,grasp,neighbors,gripper,roll,lock,cfg=None,target=None,margin=None):
    margin=C.approach_margin_m(cfg) if margin is None else float(margin); near=C.near_bodies(sim,list(neighbors),np.asarray(grasp)[:2]) if neighbors else []
    sim._cand_path=None; path=climb(sim,pre,grasp,roll,gripper)
    if path is None: return 'ik'
    st,_=checks(sim,path,gripper,near,[target] if target else [],margin)
    if st=='ok': sim._cand_path=path
    return st
