from scenario import PIECES
def PARAM(b):
    p=pickup.pickup_cfg(m.cfg); g=dict(PIECES.get(body_kind(b) or b) or {}); return g,float(p.get('gripper_open',.6)),float(g.get('preferred_grasp_height',p.get('grasp_z',.016))),float(p.get('pregrasp_z',.1))
