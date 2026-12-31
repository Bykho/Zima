"""Drive the arm along a joint path no faster than its servos can follow, and stop if it leaves the path.

A servo that has torque to spare trails its target by a few milliseconds, so the
arm stays on the path that was checked. A servo at its torque limit falls behind
by tens of degrees while the others keep up, and the arm cuts through places
nobody checked. So every drive is timed from the torque it needs, and the
encoders are compared with the path at every step.
"""

from __future__ import annotations

import mujoco
import numpy as np

from mj import ARM_JOINTS

# Part of each servo's torque a planned drive may use. Over 640 random drives the
# arm strayed 1.6 mm at most at 0.8, 1.9 mm at 0.9 and 4.1 mm at 1.0; the checks keep 2 mm.
SERVO_SHARE = 0.8
STALL_S = 0.5  # the target waits this long for an arm that is off the path before the drive is given up
_SAMPLES = 32
_REACH_M = 0.5  # no arm point is farther than this from a joint axis


def _ease(u):
    return u * u * (3 - 2 * u)


def _scratch(sim) -> mujoco.MjData:
    """Model state of our own to pose, so a check never moves the arm it checks."""
    if "_drive_data" not in sim.__dict__:
        sim._drive_data = mujoco.MjData(sim.model)
    return sim._drive_data


def _arm_index(sim) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(qpos, velocity, actuator) indices of the arm joints."""
    m = sim.model
    jids = [sim._joint[j] for j in ARM_JOINTS]
    return m.jnt_qposadr[jids], m.jnt_dofadr[jids], np.array([sim._act[j] for j in ARM_JOINTS])


def _along(knots: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Joint rows at eased time fractions `u` of a path through evenly timed knots."""
    s = _ease(np.clip(u, 0.0, 1.0)) * (len(knots) - 1)
    return np.stack([np.interp(s, np.arange(len(knots)), col) for col in knots.T], axis=1)


def _load(static, speed, inertia, limit, duration: float) -> float:
    return float(np.max(np.abs(static + speed / duration + inertia / duration**2) / limit))


def _torques(sim, knots: np.ndarray):
    """Torque per sample and joint: the part that holds the pose, and the parts that scale with 1/T and 1/T^2."""
    m, d = sim.model, _scratch(sim)
    qadr, dof, act = _arm_index(sim)
    h = 1.0 / _SAMPLES
    q = _along(knots, np.arange(-1, _SAMPLES + 2) * h)
    vel = (q[2:] - q[:-2]) / (2 * h)
    acc = (q[2:] - 2 * q[1:-1] + q[:-2]) / h**2
    static, moving = np.zeros_like(vel), np.zeros_like(vel)
    out = np.zeros(m.nv)
    for k in range(len(vel)):
        d.qpos[qadr] = q[k + 1]
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        for v, a, into in ((0.0, 0.0, static), (vel[k], acc[k], moving)):
            d.qvel[:] = 0.0
            d.qacc[:] = 0.0
            d.qvel[dof], d.qacc[dof] = v, a
            mujoco.mj_comVel(m, d)
            mujoco.mj_rne(m, d, 1, out)
            into[k] = out[dof]
    inertia = moving - static + m.dof_armature[dof] * acc
    static = static + m.dof_frictionloss[dof] * np.sign(vel)
    return static, m.dof_damping[dof] * vel, inertia, m.actuator_forcerange[act, 1]


def drive_time(sim, knots: np.ndarray, duration: float) -> float:
    """`duration`, or longer if a servo would need more than SERVO_SHARE of its torque."""
    parts = _torques(sim, knots)
    allowed = max(SERVO_SHARE, 1.01 * float(np.max(np.abs(parts[0]) / parts[3])))
    while _load(*parts, duration) > allowed:
        duration *= 1.03
    return duration


def _arm_points(sim, q: np.ndarray) -> np.ndarray:
    """World corners of every moving arm part's bounding box at arm joints `q`."""
    m, d = sim.model, _scratch(sim)
    if "_drive_geoms" not in sim.__dict__:
        shoulder = sim.body_id("shoulder")
        geoms = []
        for g in range(m.ngeom):
            b = int(m.geom_bodyid[g])
            while b > 0 and b != shoulder:
                b = int(m.body_parentid[b])
            if b == shoulder and (m.geom_contype[g] or m.geom_conaffinity[g]):
                geoms.append(g)
        sim._drive_geoms = np.array(geoms, dtype=int)
    geoms = sim._drive_geoms
    d.qpos[_arm_index(sim)[0]] = q
    mujoco.mj_kinematics(m, d)
    signs = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], dtype=float)
    box = m.geom_aabb[geoms]
    local = box[:, None, :3] + signs[None] * box[:, None, 3:]
    return np.einsum("gij,gkj->gki", d.geom_xmat[geoms].reshape(-1, 3, 3), local) + d.geom_xpos[geoms][:, None, :]


def off_path_m(sim, near: np.ndarray) -> float:
    """How far the arm, by its encoders, is from the stretch of path `near` (joint rows): the farthest any arm point is."""
    now = sim.qpos()
    q = np.array([now[j] for j in ARM_JOINTS])
    best = near[0]
    for a, b in zip(near[:-1], near[1:]):
        d = b - a
        dd = float(d @ d)
        p = a + d * (np.clip((q - a) @ d / dd, 0.0, 1.0) if dd > 0 else 0.0)
        if np.sum((q - p) ** 2) < np.sum((q - best) ** 2):
            best = p
    bound = _REACH_M * float(np.sum(np.abs(q - best)))
    from clearance import SELF_MARGIN

    if bound <= SELF_MARGIN:
        return bound
    return float(np.linalg.norm(_arm_points(sim, q) - _arm_points(sim, best), axis=-1).max())


def _off_path_error(sim, target: np.ndarray, off_m: float):
    from clearance import ArmOffPathError, arm_nearest

    now = sim.qpos()
    behind = [np.degrees(float(target[k]) - now[j]) for k, j in enumerate(ARM_JOINTS)]
    k = int(np.argmax(np.abs(behind)))
    near = arm_nearest(sim)
    return ArmOffPathError(
        f"the arm left its path: it is {off_m * 1000:.1f} mm off after waiting {STALL_S} s, "
        f"{ARM_JOINTS[k]} is {abs(behind[k]):.1f} deg from its target, "
        f"nearest parts {near['robot']} and {near['body']} at {near['clearance_mm']} mm"
    )


def follow_path(sim, path: list[dict], duration: float, guard=None, gripper: float | None = None) -> bool:
    """Move the servos through joint waypoints with one smooth start and stop. False if `guard` stops it.

    `duration` is the shortest time to take; the drive takes longer if the servos
    need it. While the arm is farther off the path than the arm checks allow, the
    target waits for it. Raises ArmOffPathError if it does not come back.
    With `gripper`, the jaws are held at that target instead of following the path.
    """
    from clearance import SELF_MARGIN

    if not path:
        return True
    start = sim.qpos()
    names = [n for n in start if n in ARM_JOINTS or (gripper is None and any(n in q for q in path))]
    fixed = {} if gripper is None else {"gripper": float(gripper)}
    rows = [start]
    for q in path:
        rows.append({**rows[-1], **q})
    knots = np.array([[float(r[n]) for n in names] for r in rows])
    arm = [names.index(j) for j in ARM_JOINTS]
    n = max(1, int(np.ceil(drive_time(sim, knots[:, arm], duration) / sim.dt - 1e-9)))
    cmds = _along(knots, np.arange(n + 1) / n)
    i, waited = 1, 0
    while i <= n:
        sim.set_ctrl({**dict(zip(names, cmds[i].tolist())), **fixed})
        sim.step()
        hit = guard() if guard is not None else None
        if hit:
            sim._last_abort = hit
            sim.hold(sim.qpos())
            return False
        off = off_path_m(sim, cmds[max(0, i - 2) : i + 2, arm])
        if off <= SELF_MARGIN:
            i, waited = i + 1, 0
            continue
        waited += 1
        if waited * sim.dt >= STALL_S:
            err = _off_path_error(sim, cmds[i, arm], off)
            sim.hold(sim.qpos())
            raise err
    return True
