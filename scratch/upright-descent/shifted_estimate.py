import sys,os,json
root,dx,dy=sys.argv[1],float(sys.argv[2]),float(sys.argv[3]); sys.path.insert(0,root+'/sim'); os.chdir(root)
import numpy as np, pickup, ik
from stages import approach as A
S="g1 f3 b8 c6 f3 e5 c6 d4".split(); st={'fit':0,'mv':0}
of=pickup.fit_upright_xy
def fit(*a):
    o=of(*a)
    if sys._getframe(1).f_code.co_name=='locate_queen': 
        st['mv']+=1
        if st['mv']==4 and o: o=dict(o,xy=[o['xy'][0]+dx/1000,o['xy'][1]+dy/1000])
    return o
pickup.fit_upright_xy=fit
def tilts(sim,p):
    if not p: return None
    s=sim.qpos(); r=[]
    with sim.probe():
        for q in p: sim.set_qpos({**s,**q},hold=False); r.append(round(ik.gripper_tilt_deg(sim)))
        sim.set_qpos(s,hold=True)
    return r
od=A._descend_column; info={}
def dc(*a):
    r=od(*a); info['column']=r is not None; info['why']=getattr(a[0],'plumb_fail',None); return r
A._descend_column=dc
op=A._physical_descend_path
def pp(sim,t,p,d):
    info['path']=tilts(sim,p); r=op(sim,t,p,d); info['end_tilt']=round(ik.gripper_tilt_deg(sim),1); info['err']=round(r['ee_err_mm'],1); info['push']=round(r['queen_xy_mm'],1); return r
A._physical_descend_path=pp
import play,io,contextlib; sys.argv=['play.py']+S+['--headless']; b=io.StringIO()
with contextlib.redirect_stdout(b):
    try: play.main()
    except SystemExit: pass
L=b.getvalue().splitlines(); w=[l for l in L if l.startswith('world')][-1]; w=eval(w[6:].strip())
print(os.path.basename(root),f"{dx:+} {dy:+}",[l for l in L if l.startswith(('OK','FAIL'))][-1],'off',w['mover_final']['off_dest_mm'],info,flush=True)
