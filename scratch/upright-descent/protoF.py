_ov=C.verify_approach
def _vf(sim,pre,grasp,neighbors,gripper,roll,lock,**k):
    st=_ov(sim,pre,grasp,neighbors,gripper,roll,('wrist_roll','wrist_flex'),**k)
    return st if st=='ok' else _ov(sim,pre,grasp,neighbors,gripper,roll,('wrist_roll',),**k)
A.verify_approach=_vf
