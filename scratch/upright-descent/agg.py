import json,sys,numpy as np
for tag in sys.argv[1:]:
    for k in(1,4):
        R=[r for i in(0,1) for r in json.load(open(f'/tmp/col/{tag}-{k}-{i}.json'))]
        for f in ('main','planner'):
            fld='main' if f=='main' else 'planner_path'
            ok=[r for r in R if not isinstance(r.get('main' if f=='main' else 'planner'),str) and r.get(fld)]
            ref=[(r['square'],r['shift'],r.get('main')) for r in R if r not in ok]
            t=lambda r:r[fld][0]
            ex=[(t(r)[-1]-r['least_grasp'],r) for r in ok]; st=[t(r)[0] for r in ok]; en=[t(r)[-1] for r in ok]
            bg=[r['main_board_gap' if f=='main' else 'planner_board_gap'] for r in ok]
            bad=sorted({(r['square'],round(e,1)) for e,r in ex if e>5},key=lambda x:-x[1]); jump=[r.get('main_jump_rad' if f=='main' else 'planner_jump_rad') or 0 for r in ok]
            over=[t(r)[0]-r['least_pre'] for r in ok if r['least_pre'] is not None]
            print(f"{tag} board{k} {f:8s} n={len(R)} refused={len(ref)} start {min(st):.0f}-{max(st):.0f} med {np.median(st):.0f} | start over least med {np.median(over):.1f} max {max(over):.1f} | end over least med {np.median([e for e,_ in ex]):.1f} max {max(e for e,_ in ex):.1f} n>5deg {sum(e>5 for e,_ in ex)} | jaw into board {sum(b<0 for b in bg)} min {min(bg)} | first jump max {max(jump)} n>.2 {sum(j>.2 for j in jump)} | degraded {sum(bool(r.get('degraded')) for r in ok)} replans {sum('replan' in r for r in ok)} col {sum(bool(r.get('column')) for r in ok)}"); print('   bad',bad[:14]); print('   refused',[(a,b,c) for a,b,c in ref][:12])
