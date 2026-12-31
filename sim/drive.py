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

# Part of each servo's torque a drive is planned to use. Of 800 random drives with nothing
# in the way, the one that strayed most was 2.1 mm off at 0.7, 3.0 at 0.8 and 4.3 at 0.9.
SERVO_SHARE = 0.7
STALL_S = 0.5  # the target waits this long for an arm that is off the path before the drive is given up
_POSES = 32  # poses along a drive where the inertia is worked out
_EASE_S = 0.1  # a drive slows down and speeds up again over this long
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
    s = _ease(u) * (len(knots) - 1)
    return np.stack([np.interp(s, np.arange(len(knots)), col) for col in knots.T], axis=1)


def _torque_model(sim, rows: np.ndarray, along: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per joint row: the torque that holds the arm (n, 5), its inertia (n, 5, 5), and the torque of moving along `along` at rate 1."""
    m, d = sim.model, _scratch(sim)
    qadr, dof, _ = _arm_index(sim)
    n, k = rows.shape
    hold, swing, inertia = np.zeros((n, k)), np.zeros((n, k)), np.zeros((n, k, k))
    out = np.zeros(m.nv)
    d.qacc[:] = 0.0
    for r in range(n):
        d.qpos[qadr] = rows[r]
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        for rate, into in ((0.0, hold), (1.0, swing)):
            d.qvel[:] = 0.0
            d.qvel[dof] = along[r] * rate
            mujoco.mj_comVel(m, d)
            mujoco.mj_rne(m, d, 0, out)
            into[r] = out[dof]
        for i, v in enumerate(dof):
            d.qacc[v] = 1.0
            mujoco.mj_rne(m, d, 1, out)
            d.qacc[v] = 0.0
            inertia[r, :, i] = out[dof] - swing[r]
        inertia[r] += np.diag(m.dof_armature[dof])
    return hold, inertia, swing - hold


def path_times(sim, knots: np.ndarray, duration: float) -> tuple[np.ndarray, np.ndarray]:
    """(fractions, seconds): when the arm should be at each fraction of the path.

    An even pace over `duration`, slowed only where a servo would need more than
    SERVO_SHARE of its torque: a fast swing, a hard start, a sharp turn between waypoints.
    """
    m = sim.model
    _, dof, act = _arm_index(sim)
    limit, damping, friction = m.actuator_forcerange[act, 1], m.dof_damping[dof], m.dof_frictionloss[dof]
    grid = np.linspace(0.0, 1.0, _POSES + 1)
    rows = _along(knots, grid)
    model = _torque_model(sim, rows, np.gradient(rows, grid, axis=0))
    share = max(SERVO_SHARE, 1.05 * float(np.max((np.abs(model[0]) + friction) / limit)))
    seconds = np.array([duration])
    n = 0
    while seconds[-1] > 2.5 * n * sim.dt:  # fine enough to see what a turn between two waypoints asks for
        n = max(32, int(np.ceil(seconds[-1] / (1.5 * sim.dt))))
        u = np.linspace(0.0, 1.0, n + 1)
        q = _along(knots, u)
        hold, inertia, swing = (_blend(part, u * _POSES) for part in model)
        pace = np.full(n + 1, float(duration))
        still = np.zeros((1, q.shape[1]))
        load = np.array([np.inf])
        while load.max() > 1.0:
            step = (pace[1:] + pace[:-1]) / (2 * n)
            v = np.concatenate([still, np.diff(q, axis=0) / step[:, None], still])
            gap = np.concatenate([step[:1], step[1:] + step[:-1], step[-1:]]) / 2
            acc = np.diff(v, axis=0) / gap[:, None]
            speed = (v[1:] + v[:-1]) / 2
            torque = hold + damping * speed + friction * np.sign(speed) + np.einsum("nij,nj->ni", inertia, acc)
            load = np.max(np.abs(torque + swing / pace[:, None] ** 2) / limit, axis=1) / share
            pace *= 1.0 + _spread(np.where(load > 1.0, np.minimum(1.01 * np.sqrt(load), 1.2), 1.0) - 1.0, _EASE_S / step.mean())
        seconds = np.concatenate([[0.0], np.cumsum(step)])
    return u, seconds


def _spread(peaks: np.ndarray, reach: float) -> np.ndarray:
    """`peaks` with smooth shoulders `reach` samples wide, so a slow spot has no hard edge of its own."""
    out = peaks.copy()
    for k in range(1, min(int(reach), len(peaks) - 1)):
        fade = 0.5 + 0.5 * np.cos(np.pi * k / reach)
        out[k:] = np.maximum(out[k:], fade * peaks[:-k])
        out[:-k] = np.maximum(out[:-k], fade * peaks[k:])
    return out


def _blend(part: np.ndarray, at: np.ndarray) -> np.ndarray:
    """Rows of `part` at fractional indices `at`."""
    k = np.minimum(at.astype(int), len(part) - 2)
    f = (at - k).reshape(-1, *[1] * (part.ndim - 1))
    return part[k] * (1 - f) + part[k + 1] * f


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

    if bound <= SELF_MARGIN / 2:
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
    need it. The target slows down as the arm strays, and waits for it once the arm
    is farther off than the arm checks allow. Raises ArmOffPathError if it does not
    come back.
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
    u, seconds = path_times(sim, knots[:, arm], duration)
    n = max(1, int(np.ceil(seconds[-1] / sim.dt - 1e-9)))
    dt = seconds[-1] / n
    t, rate, waited = 0.0, 1.0, 0
    while t < seconds[-1]:
        t = min(t + rate * dt, seconds[-1])
        near = _along(knots, np.interp([t - 2 * dt, t - dt, t, t + dt], seconds, u))
        sim.set_ctrl({**dict(zip(names, near[2].tolist())), **fixed})
        sim.step()
        hit = guard() if guard is not None else None
        if hit:
            sim._last_abort = hit
            sim.hold(sim.qpos())
            return False
        off = off_path_m(sim, near[:, arm])
        wanted = float(np.clip(2.0 - 2.0 * off / SELF_MARGIN, 0.0, 1.0))
        rate += float(np.clip(wanted - rate, -sim.dt / _EASE_S, sim.dt / _EASE_S))  # an abrupt stop would throw the arm off by itself
        waited = 0 if off <= SELF_MARGIN else waited + 1
        if waited * sim.dt >= STALL_S:
            err = _off_path_error(sim, near[2, arm], off)
            sim.hold(sim.qpos())
            raise err
    return True
