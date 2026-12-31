# usage: repl.py ROOT NAME WHERE  (WHERE: run|column) ; stops at c6 d4 and serves /tmp/col/NAME.cmd
import sys,os,time,io,contextlib,traceback
root,name,where=sys.argv[1:4]; K=int(sys.argv[4]) if len(sys.argv)>4 else 4; sys.path.insert(0,root+'/sim'); os.chdir(root)
import numpy as np, pickup, ik, carry, clearance
from stages import approach as A
n=[0]
def serve(ns):
    open(f'/tmp/col/{name}.ready','w').write('x')
    cmd=f'/tmp/col/{name}.cmd'
    while True:
        if os.path.exists(cmd):
            src=open(cmd).read(); os.remove(cmd); b=io.StringIO()
            with contextlib.redirect_stdout(b):
                try: exec(compile(src,'cmd','exec'),ns)
                except Exception: print(traceback.format_exc())
            open(f'/tmp/col/{name}.tmp','w').write(b.getvalue()); os.rename(f'/tmp/col/{name}.tmp',f'/tmp/col/{name}.out')
        time.sleep(.05)
G=dict(np=np,pickup=pickup,ik=ik,carry=carry,clearance=clearance,A=A)
if where=='column':
    o=A._descend_column
    def f(sim,grasp,lock):
        n[0]+=1
        if n[0]==K: serve({**G,'sim':sim,'grasp':grasp,'lock':lock})
        return o(sim,grasp,lock)
    A._descend_column=f
else:
    o=A.run
    def f(m,planner=A.plan_approach):
        n[0]+=1
        if n[0]==K: serve({**G,'m':m,'sim':m.sim,'planner':planner})
        return o(m,planner)
    A.run=f
import play; sys.argv=['play.py']+"g1 f3 b8 c6 f3 e5 c6 d4".split()+['--headless']; play.main()
