"""Pickup approach clearance from occupancy + gripper envelope.

No square-name special cases, no motion planner. Camera/perception unused.
When occupied neighbors sit along the open-jaw axis, the approach aperture
is the smallest change that keeps those fingers out of neighbor columns.
The hand goes down beside the piece at the angle it really has, never through it.
"""

from __future__ import annotations

from itertools import combinations

import numpy as np

from ik import solve_ik, solve_ik_down
from mj import ARM_JOINTS, probing
from robot import MIN_OPEN_RAD

JAW_BODIES = ("gripper", "moving_jaw_so101_v1")
CAMERA_BODIES = ("camera_mount",)


APPROACH_BODIES = ("gripper", "moving_jaw_so101_v1", "camera_mount", "wrist", "lower_arm")
PALM_BODIES = ("gripper", "camera_mount", "wrist")
_ROLL_GRID_RAD = 0.175
# Kinematic clearance the plan must keep to every bystander along the
# approach. Covers ctrl tracking error (~1-2 mm) plus close-range perception
# error (~1-3 mm). Overridable via sim.pickup.approach_margin_mm.
_APPROACH_MARGIN = 0.003
# The fixed jaw goes down this far from the piece, so that a small error in the
# seen position does not put it on top, and the moving jaw does the closing.
_JAW_CLEAR_M = 0.002
# Sideways shifts of the jaws along the piece, to get past a neighbour. The
# pads are 4 mm to each side, and a round piece slips off at their edge.
_SIDE_SHIFTS_M = (0.0, 0.0015, -0.0015, 0.003, -0.003)
# What a sideways shift, and a gap to a bystander under the wanted margin, cost against turning the piece.
_SHIFT_COST_DEG_PER_M = 3000.0
_CLOSE_COST_DEG_PER_M = 10000.0
# Below this the approach is a physical hit, not a close pass: never chosen.
HARD_MARGIN = 0.0005
_HARD_MARGIN = HARD_MARGIN
# Floor for the extract (lift) margin; the approach margin applies if larger.
_EXTRACT_MARGIN = 0.002
# Aperture ladder tried per roll, widest first. Open jaws span ~63 mm at 0.6
# while squares are 37.5 mm, so the moving jaw reaches into the neighbor
# along the pinch axis unless the roll points it at an empty square or the
# aperture comes down to ~40 mm.
_APERTURE_LADDER = (0.6, 0.42, 0.30, 0.20)
# Bystanders farther than this from the grasp cannot be reached by the
# gripper/wrist envelope during approach; skipping them keeps the dense
# check cheap.
_NEAR_R_M = 0.13


# --- transport: lift above the board envelope, then translate in XY ---

TRANSIT_MARGIN = 0.010
CARRY_BODIES = ("gripper", "moving_jaw_so101_v1", "camera_mount")
GRIPPER_BODIES = ("gripper", "moving_jaw_so101_v1")


def _collision_geoms(sim, body: str) -> list[int]:
    """Collision-enabled, non-plane geoms of a body. Model-static, so cached per Sim."""
    import mujoco

    cache = sim.__dict__.setdefault("_collision_geom_cache", {})
    hit = cache.get(body)
    if hit is not None:
        return hit
    bid = mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_BODY, body)
    out: list[int] = []
    if bid >= 0:
        m = sim.model
        mask = (
            (m.geom_bodyid == bid)
            & ((m.geom_contype != 0) | (m.geom_conaffinity != 0))
            & (m.geom_type != int(mujoco.mjtGeom.mjGEOM_PLANE))
        )
        out = [int(i) for i in np.flatnonzero(mask)]
    cache[body] = out
    return out


def _geom_z_range(sim, gid: int) -> tuple[float, float]:
    import mujoco

    pos = np.asarray(sim.data.geom_xpos[gid], dtype=float)
    mat = np.asarray(sim.data.geom_xmat[gid], dtype=float).reshape(3, 3)
    sz = sim.model.geom_size[gid]
    t = int(sim.model.geom_type[gid])
    G = mujoco.mjtGeom
    if t == G.mjGEOM_SPHERE:
        r = float(sz[0])
        return float(pos[2] - r), float(pos[2] + r)
    if t in (G.mjGEOM_CAPSULE, G.mjGEOM_CYLINDER):
        axis = mat[:, 2]
        r, h = float(sz[0]), float(sz[1])
        az = float(axis[2])
        radial = float(np.sqrt(max(0.0, 1.0 - az * az))) * r
        zc = float(pos[2])
        return zc - abs(az) * h - radial, zc + abs(az) * h + radial
    if t == G.mjGEOM_BOX:
        hx, hy, hz = (float(sz[0]), float(sz[1]), float(sz[2]))
        zmin, zmax = 1e9, -1e9
        for sx in (-hx, hx):
            for sy in (-hy, hy):
                for szz in (-hz, hz):
                    z = float((pos + mat @ np.array([sx, sy, szz]))[2])
                    zmin = min(zmin, z)
                    zmax = max(zmax, z)
        return zmin, zmax
    if t == G.mjGEOM_MESH:
        mid = int(sim.model.geom_dataid[gid])
        adr = int(sim.model.mesh_vertadr[mid]) if mid >= 0 else -1
        n = int(sim.model.mesh_vertnum[mid]) if mid >= 0 else 0
        if n > 0 and adr >= 0:
            verts = np.asarray(sim.model.mesh_vert[adr : adr + n], dtype=float).reshape(-1, 3)
            zs = verts @ mat.T[:, 2] + pos[2]
            return float(zs.min()), float(zs.max())
        r = float(sim.model.geom_rbound[gid])
        return float(pos[2] - r), float(pos[2] + r)
    r = float(sim.model.geom_rbound[gid])
    return float(pos[2] - r), float(pos[2] + r)


def _robot_body_ids(sim) -> set[int]:
    import mujoco

    seed = mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_BODY, "gripper")
    ids: set[int] = set()
    p = int(seed)
    while p >= 0:
        ids.add(p)
        parent = int(sim.model.body_parentid[p])
        if parent == p:
            break
        p = parent
    for i in range(sim.model.nbody):
        p = i
        seen = set()
        while p > 0 and p not in seen:
            if p in ids:
                ids.add(i)
                break
            seen.add(p)
            p = int(sim.model.body_parentid[p])
    return ids


def obstacle_bodies(sim, skip: set[str] | None = None) -> list[str]:
    """Collision bodies on the board that are not the robot or the carried target."""
    import mujoco

    skip = set(skip or ())
    robot = _robot_body_ids(sim)
    out = []
    for i in range(sim.model.nbody):
        if i in robot:
            continue
        name = mujoco.mj_id2name(sim.model, mujoco.mjtObj.mjOBJ_BODY, i)
        if not name or name in skip or name in ("world", "floor"):
            continue
        if float(sim.data.xpos[i][2]) < 0.015:
            continue
        xy = sim.data.xpos[i][:2]
        board_id = mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_BODY, "board")
        if board_id >= 0:
            c = sim.data.xpos[board_id][:2]
            gid = mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_GEOM, "board")
            half = 0.20
            if gid >= 0:
                half = float(max(sim.model.geom_size[gid][0], sim.model.geom_size[gid][1])) + 0.02
            if abs(float(xy[0] - c[0])) > half or abs(float(xy[1] - c[1])) > half:
                continue
        geoms = _collision_geoms(sim, name)
        if not geoms:
            continue
        zmax = max(_geom_z_range(sim, g)[1] for g in geoms)
        if zmax <= 0.0:
            continue
        out.append(name)
    return out


def board_top_z(sim, obstacles: list[str]) -> float:
    """Highest world-Z of obstacle collision geometry (piece/proxy/board envelope)."""
    top = 0.0
    for name in obstacles:
        for gid in _collision_geoms(sim, name):
            top = max(top, _geom_z_range(sim, gid)[1])
    return float(top)


def carry_zmin(sim, target_id: str) -> float:
    """Lowest world-Z of carried object + gripper/palm/camera collision envelope."""
    zmin = 1e9
    for name in CARRY_BODIES + (target_id,):
        for gid in _collision_geoms(sim, name):
            zmin = min(zmin, _geom_z_range(sim, gid)[0])
    return float(zmin)


def safe_transit_ee_z(sim, ee_z: float, target_id: str, obstacles: list[str], margin: float = TRANSIT_MARGIN):
    """EE height that puts the carry envelope above the board envelope + margin."""
    top = board_top_z(sim, obstacles)
    bottom = carry_zmin(sim, target_id)
    hang = float(ee_z) - bottom
    needed = top + hang + float(margin)
    z = max(float(ee_z), needed)
    return z, {
        "board_top_z": top,
        "carry_zmin": bottom,
        "hang_below_ee": hang,
        "margin": float(margin),
        "ee_z": z,
    }


def _local_aabb(sim, gid: int) -> tuple[np.ndarray, np.ndarray]:
    """(centre, half-extents) of a geom's AABB in its own frame. Cached."""
    import mujoco

    cache = sim.__dict__.setdefault("_local_aabb_cache", {})
    hit = cache.get(gid)
    if hit is not None:
        return hit
    m = sim.model
    t = int(m.geom_type[gid])
    sz = np.asarray(m.geom_size[gid], dtype=float)
    G = mujoco.mjtGeom
    if t == G.mjGEOM_MESH:
        mid = int(m.geom_dataid[gid])
        adr, n = int(m.mesh_vertadr[mid]), int(m.mesh_vertnum[mid])
        v = np.asarray(m.mesh_vert[adr : adr + n], dtype=float).reshape(-1, 3)
        lo, hi = v.min(0), v.max(0)
        out = (0.5 * (lo + hi), 0.5 * (hi - lo))
    elif t == G.mjGEOM_BOX:
        out = (np.zeros(3), sz.copy())
    elif t in (G.mjGEOM_CAPSULE, G.mjGEOM_CYLINDER):
        r, h = float(sz[0]), float(sz[1])
        out = (np.zeros(3), np.array([r, r, h + (r if t == G.mjGEOM_CAPSULE else 0.0)]))
    else:
        r = float(m.geom_rbound[gid])
        out = (np.zeros(3), np.array([r, r, r]))
    cache[gid] = out
    return out


def _local_aabb_arrays(sim) -> tuple[np.ndarray, np.ndarray]:
    """Local AABB (centre, half) for every geom, as (ngeom,3) arrays. Cached."""
    hit = sim.__dict__.get("_local_aabb_arrays")
    if hit is not None:
        return hit
    n = int(sim.model.ngeom)
    c = np.zeros((n, 3))
    h = np.zeros((n, 3))
    for g in range(n):
        c[g], h[g] = _local_aabb(sim, g)
    sim._local_aabb_arrays = (c, h)
    return c, h


def _world_aabbs(sim, gids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """World AABB (centre, half-extents) of the given geoms, vectorized."""
    c, h = _local_aabb_arrays(sim)
    R = np.asarray(sim.data.geom_xmat[gids], dtype=float).reshape(-1, 3, 3)
    p = np.asarray(sim.data.geom_xpos[gids], dtype=float) + np.einsum("nij,nj->ni", R, c[gids])
    e = np.einsum("nij,nj->ni", np.abs(R), h[gids])
    return p, e


def _aabb_gap_matrix(sim, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """(len(a), len(b)) matrix of world-AABB gaps: lower bounds on geom distance."""
    pa, ea = _world_aabbs(sim, a)
    pb, eb = _world_aabbs(sim, b)
    sep = np.abs(pa[:, None, :] - pb[None, :, :]) - ea[:, None, :] - eb[None, :, :]
    np.maximum(sep, 0.0, out=sep)
    return np.linalg.norm(sep, axis=2)


def _geom_hull_points(sim, gid: int) -> np.ndarray | None:
    """World-frame vertex cloud whose convex hull is the geom (box, mesh). Cached locally."""
    import mujoco

    m = sim.model
    t = int(m.geom_type[gid])
    cache = sim.__dict__.setdefault("_hull_local_cache", {})
    loc = cache.get(gid)
    if loc is None:
        if t == int(mujoco.mjtGeom.mjGEOM_BOX):
            s = np.asarray(m.geom_size[gid], dtype=float)
            loc = np.array([[sx, sy, sz] for sx in (-s[0], s[0]) for sy in (-s[1], s[1]) for sz in (-s[2], s[2])])
        elif t == int(mujoco.mjtGeom.mjGEOM_MESH):
            mid = int(m.geom_dataid[gid])
            adr, n = int(m.mesh_vertadr[mid]), int(m.mesh_vertnum[mid])
            loc = np.asarray(m.mesh_vert[adr : adr + n], dtype=float).reshape(-1, 3)
        else:
            loc = False
        cache[gid] = loc
    if loc is False:
        return None
    R = np.asarray(sim.data.geom_xmat[gid], dtype=float).reshape(3, 3)
    return loc @ R.T + np.asarray(sim.data.geom_xpos[gid], dtype=float)


def _simplex_closest(W: list[np.ndarray]) -> tuple[np.ndarray, list[np.ndarray]]:
    """Closest point to the origin on the simplex conv(W) (|W| <= 4) and its supporting face."""
    best = None
    n = len(W)
    for mask in range(1, 1 << n):
        idx = [k for k in range(n) if mask >> k & 1]
        P = np.asarray([W[k] for k in idx])
        if len(idx) == 1:
            lam = np.array([1.0])
        else:
            # min ||P^T lam|| s.t. sum lam = 1  ->  KKT system
            G = P @ P.T
            A = np.zeros((len(idx) + 1, len(idx) + 1))
            A[:-1, :-1] = 2.0 * G
            A[:-1, -1] = 1.0
            A[-1, :-1] = 1.0
            rhs = np.zeros(len(idx) + 1)
            rhs[-1] = 1.0
            try:
                lam = np.linalg.solve(A, rhs)[:-1]
            except np.linalg.LinAlgError:
                continue
            if np.any(lam < -1e-9):
                continue
        v = lam @ P
        d = float(v @ v)
        if best is None or d < best[0] - 1e-15:
            best = (d, v, [W[k] for k in idx])
    return best[1], best[2]


def gjk_distance(A: np.ndarray, B: np.ndarray, tol: float = 1e-6, max_iter: int = 64) -> float:
    """Distance between conv(A) and conv(B) (0 when they intersect). Plain GJK."""
    def support(d):
        return A[int(np.argmax(A @ d))] - B[int(np.argmax(B @ (-d)))]

    v = support(np.array([1.0, 0.0, 0.0]))
    W = [v]
    dist = float(np.linalg.norm(v))
    for _ in range(max_iter):
        if dist < tol:
            return 0.0
        w = support(-v)
        if dist * dist - float(v @ w) <= tol * dist:
            return dist
        W.append(w)
        v, W = _simplex_closest(W)
        dist = float(np.linalg.norm(v))
        if len(W) == 4:
            return 0.0
    return dist


def _exact_or_raw(sim, i: int, j: int, d: float) -> float:
    """mj_geomDistance returns exactly 0 for some separated box/mesh pairs.

    Only the box-box special collider and the convex (mesh) path glitch this
    way; primitives pairs are fine. Recompute those with GJK on the hulls.
    """
    if d != 0.0:
        return d
    A = _geom_hull_points(sim, i)
    B = _geom_hull_points(sim, j)
    if A is None or B is None:
        return d
    return float(gjk_distance(A, B))


def _geoms_of(sim, bodies) -> tuple[np.ndarray, list[str]]:
    gids: list[int] = []
    owner: list[str] = []
    for name in bodies:
        for g in _collision_geoms(sim, name):
            gids.append(g)
            owner.append(name)
    return np.asarray(gids, dtype=int), owner


def _nearest(sim, a_bodies, b_bodies, cap: float = 1.0) -> tuple[float, int, int]:
    """(min signed distance, a_geom, b_geom) with an AABB broadphase.

    AABB gap is a lower bound on the exact distance, so pairs whose gap is
    already above the best exact distance found so far cannot improve it and
    are skipped. Pairs are visited in ascending AABB-gap order, so on a
    crowded board only a handful of exact queries run per pose.
    """
    import mujoco

    a, _ = _geoms_of(sim, a_bodies)
    b, _ = _geoms_of(sim, b_bodies)
    if a.size == 0 or b.size == 0:
        return cap, -1, -1
    gaps = _aabb_gap_matrix(sim, a, b)
    order = np.argsort(gaps, axis=None)
    fromto = np.zeros(6)
    best = float(cap)
    bi = bj = -1
    flat = gaps.ravel()
    nb = b.size
    for k in order:
        lb = float(flat[k])
        # Once penetrating, still visit every zero-gap pair for the deepest hit.
        if lb > max(best, 0.0):
            break
        i, j = int(a[k // nb]), int(b[k % nb])
        d = float(mujoco.mj_geomDistance(sim.model, sim.data, i, j, 0.20, fromto))
        d = _exact_or_raw(sim, i, j, d)
        if lb > 1e-4 and d < lb - 1e-4:
            d = lb  # still bogus: the AABB bound is a valid distance floor
        if d < best:
            best, bi, bj = d, i, j
    return best, bi, bj


def _min_gap(sim, a_bodies: tuple[str, ...], b_bodies: list[str]) -> float:
    return float(_nearest(sim, a_bodies, b_bodies)[0])


def closest_pair(sim, a_bodies, b_bodies) -> dict | None:
    """Nearest (a_body, b_body) pair by geom distance. Diagnostics only."""
    d, i, j = _nearest(sim, a_bodies, b_bodies)
    if i < 0:
        return None
    return {
        "robot": sim.body_name(int(sim.model.geom_bodyid[i])),
        "body": sim.body_name(int(sim.model.geom_bodyid[j])),
        "clearance_mm": round(d * 1000.0, 2),
    }


def transit_clearances(sim, target_id: str, obstacles: list[str]) -> dict[str, float]:
    pieces = [n for n in obstacles if n != "board"]
    if not pieces:
        return {"queen_mm": 1e6, "gripper_mm": 1e6, "camera_mm": 1e6}
    return {
        "queen_mm": _min_gap(sim, (target_id,), pieces) * 1000.0,
        "gripper_mm": _min_gap(sim, GRIPPER_BODIES, pieces) * 1000.0,
        "camera_mm": _min_gap(sim, CAMERA_BODIES, pieces) * 1000.0,
    }


_CARRY_CONTACT = set(CARRY_BODIES + GRIPPER_BODIES + CAMERA_BODIES)


def transit_nontarget_hit(sim, target_id: str, obstacles: list[str]) -> dict | None:
    """Robot/carried-object contact with a board piece — ignore world/board seating."""
    skip = {target_id, "board", "floor", "world", None}
    robot = _robot_body_ids(sim)
    import mujoco

    def _is_robot(name: str | None) -> bool:
        if not name:
            return False
        if name in _CARRY_CONTACT or name == target_id:
            return True
        bid = mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_BODY, name)
        return bid >= 0 and int(bid) in robot

    for name in obstacles:
        if name in skip:
            continue
        for h in sim.contacts_with(name):
            other = h.get("other")
            if other in skip or not _is_robot(other):
                continue
            return {
                "body": name,
                "other": other,
                "dist_mm": float(h["dist"] * 1000),
                "camera_involved": other in CAMERA_BODIES
                or "camera" in str(other)
                or str(other).startswith("d405"),
            }
    return None


def neighbor_approach_gap(sim, neighbors: list[str]) -> float:
    """Min gap from gripper/palm/wrist/camera to neighboring pieces (not the target)."""
    if not neighbors:
        return 1.0
    return _min_gap(sim, APPROACH_BODIES, neighbors)


# Arm links that can reach each other. Neighbouring links touch at their joint,
# and every other pair stays apart over the whole joint range. The board,
# bowl and nest are as fixed as the base, and only the jaws have any business near them.
_FIXED = ("board", "capture_bowl", "reorient_nest")
_SELF_PAIRS = (
    (_FIXED, ["upper_arm", "lower_arm", "wrist", "camera_mount"]),
    (("base", "shoulder"), ["lower_arm", "wrist", "gripper", "moving_jaw_so101_v1", "camera_mount"]),
    (("upper_arm",), ["wrist", "gripper", "moving_jaw_so101_v1", "camera_mount"]),
)
SELF_MARGIN = 0.002
DRIVE_MARGIN = 0.004
_TRANSIT_ABOVE_M = 0.04
_DRIVE_STEP_RAD = 0.04
_WRIST_OUT_RAD = (0.3, 0.6, 0.9, 1.2)
# Which joints move first when all together is blocked: every split of the arm joints in two, fewest first.
_JOINTS_FIRST = [c for r in range(1, len(ARM_JOINTS)) for c in combinations(ARM_JOINTS, r)]


class ArmBlockedError(RuntimeError):
    """The arm cannot move without touching itself, the board or a piece. The message names both parts."""


class ArmOffPathError(ArmBlockedError):
    """The arm left the path that was checked and did not come back."""


_PAN_STEP_RAD = 0.02


@probing
def check_base_clear(sim) -> None:
    """Raise ArmBlockedError if the shoulder overlaps the board at any pan angle.

    The shoulder only turns with the pan, so this covers every pose. Without it
    the arm jams on the board edge and the scan reports unseen squares.
    """
    start = sim.qpos()
    lo, hi = sim.joint_limits()["shoulder_pan"]
    worst = None
    for pan in np.arange(float(lo), float(hi), _PAN_STEP_RAD):
        sim.set_qpos({"shoulder_pan": float(pan)}, hold=False)
        hit = closest_pair(sim, ("shoulder",), ["board"])
        if hit is not None and (worst is None or hit["clearance_mm"] < worst[0]["clearance_mm"]):
            worst = (hit, float(pan))
    sim.set_qpos(start, hold=False)
    if worst is not None and worst[0]["clearance_mm"] < 0.0:
        raise ArmBlockedError(
            f"the shoulder bracket overlaps the board by {-worst[0]['clearance_mm']:.2f} mm at pan {np.degrees(worst[1]):.0f} deg: "
            "the arm base is too close to the board"
        )


def self_gap(sim) -> float:
    """Min gap between arm links that can touch each other, and from the links and camera to the board, bowl and nest."""
    return min(_min_gap(sim, a, b) for a, b in _SELF_PAIRS)


def arm_nearest(sim) -> dict:
    """The closest arm part and whatever it is closest to: another arm part, the fixed scene or a piece it is not handling."""
    others = [*obstacle_bodies(sim, skip={getattr(sim, "target_id", None)}), *_FIXED]
    pairs = [_self_pair(sim), closest_pair(sim, APPROACH_BODIES, others)]
    return min((p for p in pairs if p), key=lambda p: p["clearance_mm"])


def _self_pair(sim) -> dict:
    return min((closest_pair(sim, a, b) for a, b in _SELF_PAIRS), key=lambda p: p["clearance_mm"])


@probing
def drive_hit(sim, path: list[dict], pieces: list[str] = (), rule=None) -> dict | None:
    """What a joint-space drive from the current pose through `path` comes too close to, or None.

    Arm links keep SELF_MARGIN from each other and the fixed scene, and DRIVE_MARGIN from `pieces`.
    A drive that starts closer than that may leave, not get closer. `rule` is an
    extra check of each pose that returns a hit or None. Leaves the arm where it was.
    """
    pieces = list(pieces)
    start = a = sim.qpos()
    arm_floor = min(SELF_MARGIN, self_gap(sim)) - 5e-4
    piece_floor = min(DRIVE_MARGIN, neighbor_approach_gap(sim, pieces)) - 5e-4
    for q in path:
        b = {**a, **q}
        n = max(1, int(np.ceil(max(abs(b[j] - a[j]) for j in b) / _DRIVE_STEP_RAD)))
        for k in range(1, n + 1):
            sim.set_qpos({j: a[j] + (b[j] - a[j]) * k / n for j in b}, hold=False)
            hit = None
            if self_gap(sim) < arm_floor:
                hit = _self_pair(sim)
            elif pieces and neighbor_approach_gap(sim, pieces) < piece_floor:
                hit = closest_pair(sim, APPROACH_BODIES, pieces)
            elif rule is not None:
                hit = rule()
            if hit:
                sim.set_qpos(start, hold=False)
                return hit
        a = b
    sim.set_qpos(start, hold=False)
    return None


@probing
def _rise(sim, z: float) -> list[dict]:
    """Joint path straight up to height z with the wrist held; stops where the arm runs out."""
    start = sim.qpos()
    pos, _ = sim.site_pose("gripperframe")
    path: list[dict] = []
    for h in np.arange(float(pos[2]) + _CLIMB_STEP, float(z) + _CLIMB_STEP, _CLIMB_STEP):
        if not solve_ik(sim, [pos[0], pos[1], min(float(h), float(z))], lock_joints=("wrist_flex", "wrist_roll")):
            break
        path.append(sim.qpos())
    sim.set_qpos(start, hold=True)
    return path


@probing
def plan_drive(sim, goal: dict, pieces: list[str], z_safe: float, above: list[dict] = (), rule=None) -> list[dict] | None:
    """Joint waypoints from the current pose to `goal` that touch nothing, or None.

    Straight there, else up to z_safe first, else also down through `above`
    (poses over the goal, highest first), else some joints before the others,
    else with the wrist pointed out while the rest moves.
    None leaves the hit in sim._drive_hit. `rule` as in drive_hit.
    """
    rise = _rise(sim, z_safe)
    routes = [[goal], [*rise, goal]]
    for k in range(len(above) - 1, -1, -1):
        routes += [[*above[k:], goal], [*rise, *above[k:], goal]]
    routes += [[{j: goal[j] for j in first}, goal] for first in _JOINTS_FIRST]
    # A folded hand cannot turn beside the upper arm: point it outwards, turn, fold it again.
    low = sim.joint_limits()["wrist_flex"][0]
    for out in _WRIST_OUT_RAD:
        flex = max(low, min(sim.qpos()["wrist_flex"], goal["wrist_flex"]) - out)
        routes.append([{"wrist_flex": flex}, {**goal, "wrist_flex": flex}, goal])
    blocked = None
    for route in routes:
        hit = drive_hit(sim, route, pieces, rule)
        if hit is None:
            return route
        blocked = blocked or hit
    sim._drive_hit = blocked
    return None


def _clip_roll(sim, value: float) -> float:
    lo, hi = sim.model.jnt_range[sim._joint["wrist_roll"]]
    return float(np.clip(value, lo, hi))


_UP = np.array([0.0, 0.0, 1.0])
_CLIMB_STEP = 0.008
# Placing the hand: how far down past the piece it is checked, and when it is good enough.
_PLACE_RISE_M = 0.06
_PLACE_TOL_M = 0.0005
_GRIP_TOL_M = 0.0003
_PLACE_ITERS = 8
_SQUEEZE_STEP_DEG = 5.0


def _grip_pose(sim, grasp, roll: float, gripper: float) -> np.ndarray | None:
    """Move to the grip at `grasp` with the least lean. World-up in the hand's frame there, or None if out of reach."""
    sim.set_qpos({**sim.qpos(), "gripper": float(gripper), "wrist_roll": _clip_roll(sim, roll)}, hold=True)
    if not solve_ik_down(sim, grasp, lock_joints=("wrist_roll",), pos_tol=_GRIP_TOL_M):
        return None
    _, R = sim.site_pose("gripperframe")
    return np.asarray(R, dtype=float).reshape(3, 3).T @ _UP


def _climb(sim, pre, grasp, v_local, clear) -> tuple[list[dict], str | None]:
    """Joint path from `pre` down to the current grip, and why it is blocked (None if it is not).

    Solved from the grip up at the grip's own hand angle, so the jaws go down
    along the piece instead of swinging through it. It starts as high as the
    arm can hold that angle. `clear()` says what blocks the current pose.
    """
    path = [sim.qpos()]
    pre, grasp = np.asarray(pre, dtype=float), np.asarray(grasp, dtype=float)
    n = max(1, int(np.ceil(np.linalg.norm(pre - grasp) / _CLIMB_STEP)))
    why = clear()
    for i in range(1, n + 1):
        if why or not _hold_angle(sim, grasp + (pre - grasp) * i / n, v_local):
            break
        path.append(sim.qpos())
        why = clear()
    return path[::-1], why


def _hold_angle(sim, xyz, v_local) -> bool:
    if not solve_ik_down(sim, xyz, lock_joints=("wrist_roll",), x_axis=_UP, local_axis=v_local, pos_tol=_GRIP_TOL_M, tilt_tol_deg=1.0, ori_weight=0.3):
        return False
    pos, _ = sim.site_pose("gripperframe")
    return float(np.linalg.norm(np.asarray(pos) - np.asarray(xyz))) <= 0.0075


@probing
def _above(sim, z_safe: float) -> list[dict]:
    """Poses straight above the current one up to z_safe at the same hand angle, highest first."""
    pos, R = sim.site_pose("gripperframe")
    v_local = np.asarray(R, dtype=float).reshape(3, 3).T @ _UP
    out: list[dict] = []
    for z in np.arange(float(pos[2]) + 0.02, z_safe + 0.02, 0.02):
        if not _hold_angle(sim, [pos[0], pos[1], min(float(z), z_safe)], v_local):
            break
        out.append(sim.qpos())
    return out[::-1]


def _half_extents(sim, gids: np.ndarray, d: np.ndarray) -> np.ndarray:
    """Half the size of each geom along the world direction `d`."""
    import mujoco

    G = mujoco.mjtGeom
    out = []
    for g in gids:
        a = np.asarray(sim.data.geom_xmat[g], dtype=float).reshape(3, 3).T @ d
        size, kind = sim.model.geom_size[g], int(sim.model.geom_type[g])
        if kind in (G.mjGEOM_CYLINDER, G.mjGEOM_CAPSULE):
            out.append(size[1] * abs(a[2]) + size[0] * (np.hypot(a[0], a[1]) if kind == G.mjGEOM_CYLINDER else 1.0))
        elif kind == G.mjGEOM_BOX:
            out.append(float(np.abs(a) @ size))
        else:
            out.append(size[0])
    return np.asarray(out, dtype=float)


_PAD_HALF_HEIGHT_M = 0.005


def _span(sim, body: str, z: float, d: np.ndarray) -> tuple[float, float]:
    """Where `body` starts and ends along the horizontal direction `d`, from its origin, at the height of the pads."""
    gids, _ = _geoms_of(sim, [body])
    at = np.abs(sim.data.geom_xpos[gids, 2] - z) <= _half_extents(sim, gids, _UP) + _PAD_HALF_HEIGHT_M
    gids = gids[at] if at.any() else gids
    mid = (sim.data.geom_xpos[gids] - sim.object_pose(body)[0]) @ d
    half = _half_extents(sim, gids, d)
    return float((mid - half).min()), float((mid + half).max())


def _squeeze_turn_deg(sim, target: str | None, z: float) -> float:
    """How far closing the jaws from the current pose would turn the piece.

    It tips by the lean across the jaws, and turns until it is narrowest
    between them, which for a round piece is not at all.
    """
    _, R = sim.site_pose("gripperframe")
    axis = np.asarray(R, dtype=float).reshape(3, 3)[:, 2]
    tip = float(np.degrees(np.arcsin(min(1.0, abs(axis[2])))))
    if target is None:
        return tip
    heading = float(np.arctan2(axis[1], axis[0]))

    def width(deg: float) -> float:
        a = heading + np.radians(deg)
        lo, hi = _span(sim, target, z, np.array([np.cos(a), np.sin(a), 0.0]))
        return hi - lo

    turns = []
    for way in (1, -1):
        turn = 0
        while turn < 90 and width(way * (turn + 1)) < width(way * turn) - 1e-6:
            turn += 1
        turns.append(turn)
    return tip + (min(t for t in turns if t) if any(turns) else 0)


@probing
def _place_hand(sim, grasp, roll: float, gripper: float, target: str, side: float) -> np.ndarray | None:
    """Grip point near `grasp` with the fixed jaw _JAW_CLEAR_M off the piece at `grasp`, all the way down.

    From the piece's shape and the angle the hand really has there. `side` is
    how far the pads sit from the middle of the piece. None if out of reach.
    """
    grasp = np.asarray(grasp, dtype=float)
    gids, _ = _geoms_of(sim, [target])
    off = np.append(grasp[:2] - sim.object_pose(target)[0][:2], 0.0)
    out = grasp.copy()
    for i in range(_PLACE_ITERS):
        if _grip_pose(sim, out, roll, gripper) is None:
            return None
        _, R = sim.site_pose("gripperframe")
        axis = np.asarray(R, dtype=float).reshape(3, 3)[:2, 2]
        axis = np.append(axis / np.linalg.norm(axis), 0.0)
        along = np.array([-axis[1], axis[0], 0.0])
        hand = np.asarray(sim.site_pose("gripperframe")[0], dtype=float) - grasp
        if i == 0:
            near = _span(sim, target, float(grasp[2]), axis)[0] - _JAW_CLEAR_M - float((np.asarray(sim.geom_xpos("fixed_jaw_sph_tip1"), dtype=float) - grasp) @ axis)
        else:
            near, rest = 1.0, sim.data.geom_xpos[gids].copy()
            for drop in np.arange(0.0, _PLACE_RISE_M, _CLIMB_STEP / 2):
                sim.data.geom_xpos[gids] = rest + off - drop * _UP
                near = min(near, _min_gap(sim, ("gripper",), [target]) - _JAW_CLEAR_M)
            sim.data.geom_xpos[gids] = rest
        shift = near * axis + (side - float(hand @ along)) * along
        if i and np.linalg.norm(shift) < _PLACE_TOL_M:
            return out
        out = out + shift
    return out


@probing
def _level_rolls(sim, grasp, roll: float) -> list[float]:
    """The wrist rolls, one per jaw side, that keep the jaws level at the hand's least lean."""
    sim.set_qpos({"wrist_roll": roll}, hold=True)
    if not solve_ik_down(sim, grasp, lock_joints=("wrist_roll",)):
        return []
    _, R = sim.site_pose("gripperframe")
    lo, hi = sim.joint_limits()["wrist_roll"]
    turn = float(np.arctan2(R[2, 2], R[2, 1]))
    out = []
    for r in (roll + s * turn + k * np.pi for s in (1, -1) for k in (-1, 0, 1)):
        if not lo <= r <= hi or any(abs(r - x) < 0.02 for x in out):
            continue
        sim.set_qpos({"wrist_roll": r}, hold=True)
        if abs(sim.site_pose("gripperframe")[1][2, 2]) < 0.01:
            out.append(float(r))
    return out


_WORKSPACE_R_M = 0.19


def _arm_base_xy(cfg: dict | None) -> np.ndarray:
    raw = (cfg or {}).get("sim", {}).get("arm_base_position") or [0.08, 0.045, 0.0]
    return np.asarray(raw[:2], dtype=float)


def _extract_zs(cfg: dict | None) -> tuple[float, ...]:
    lift = 0.08
    if cfg:
        lift = float(cfg.get("sim", {}).get("pickup", {}).get("lift_z", lift))
    # Palm clips neighbors in the first centimetres of +Z, not at full lift height.
    # z=0 is the closed-finger grasp pose the lift actually starts from.
    zs = (0.0, 0.01, 0.02, 0.04, float(lift))
    return tuple(sorted({round(float(z), 4) for z in zs if z >= -1e-9}))


def _extract_xyzs(grasp, cfg: dict | None) -> list[np.ndarray]:
    """Locked-wrist lift samples, including the workspace-floor XY the live lift uses."""
    grasp = np.asarray(grasp, dtype=float)
    zs = _extract_zs(cfg)
    lift = float(zs[-1]) if zs else 0.08
    base = _arm_base_xy(cfg)
    p = grasp[:2]
    v = p - base
    n = float(np.linalg.norm(v))
    extra = max(0.0, _WORKSPACE_R_M - n)
    if extra > 0.001:
        if n < 1e-9:
            v, n = np.array([1.0, 0.0], dtype=float), 1.0
        lift_xy = p + v * (extra / n)
    else:
        lift_xy = p
    out = []
    for z in zs:
        u = 0.0 if lift < 1e-9 else float(z) / lift
        xy = p + u * (lift_xy - p)
        out.append(np.array([float(xy[0]), float(xy[1]), float(grasp[2] + z)], dtype=float))
    return out


def _extract_clear(
    sim, grasp, neighbors: list[str], extract_lock, cfg: dict | None, vertical: bool = False
) -> str | None:
    """None if extract is clear, else 'ik' / 'extract'.

    Jaws are allowed to occupy the source column at grasp. Extract flags
    palm/wrist/camera vs a neighbor — the locked-wrist lift clip.
    """
    # Same margin as the approach: the z=0 sample *is* the grasp pose, so a
    # stricter extract margin would veto approaches the descend check passed.
    margin = max(approach_margin_m(cfg), _EXTRACT_MARGIN)
    for xyz in _extract_xyzs(grasp, cfg):
        ok = (
            solve_ik_down(sim, xyz, lock_joints=extract_lock)
            if vertical
            else solve_ik(sim, xyz, lock_joints=extract_lock)
        )
        if not ok:
            return "ik"
        if _min_gap(sim, PALM_BODIES, neighbors) < margin:
            return "extract"
    return None


def approach_margin_m(cfg: dict | None) -> float:
    mm = (cfg or {}).get("sim", {}).get("pickup", {}).get("approach_margin_mm")
    return _APPROACH_MARGIN if mm is None else float(mm) / 1000.0


def near_bodies(sim, bodies: list[str], xy, radius: float = _NEAR_R_M) -> list[str]:
    """Subset of `bodies` whose origin lies within `radius` (XY) of `xy`."""
    import mujoco

    xy = np.asarray(xy, dtype=float)[:2]
    out = []
    for name in bodies:
        bid = mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_BODY, name)
        if bid < 0:
            continue
        if float(np.linalg.norm(np.asarray(sim.data.xpos[bid][:2]) - xy)) <= radius:
            out.append(name)
    return out


_CLOSE_SWEEP_STEP = 0.06
# Sweep past the estimated stem by this much: the real piece may sit that far
# from the perception estimate, so the jaw may travel that much further.
_CLOSE_SWEEP_OVERSHOOT_M = 0.006


@probing
def _close_sweep_gap(sim, open_g: float, neighbors: list[str], tgt: list[str]) -> float:
    """Min bystander gap while the moving jaw closes from open_g onto the target.

    Arm pose is left as it is (the grasp pose); only the gripper joint moves.
    Restores the aperture afterwards.
    """
    if not neighbors:
        return 1.0
    q = sim.qpos()
    g0 = float(q["gripper"])
    lo = float(sim.joint_limits()["gripper"][0])
    worst = 1.0
    g = float(open_g)
    try:
        while g > lo:
            g = max(lo, g - _CLOSE_SWEEP_STEP)
            q["gripper"] = g
            sim.set_qpos(q, hold=True)
            worst = min(worst, _min_gap(sim, ("moving_jaw_so101_v1",), neighbors))
            if worst < _HARD_MARGIN:
                break
            if tgt and _min_gap(sim, ("moving_jaw_so101_v1",), tgt) < -_CLOSE_SWEEP_OVERSHOOT_M:
                break
    finally:
        q["gripper"] = g0
        sim.set_qpos(q, hold=True)
    return float(worst)


def _jaws_over_board(sim) -> float:
    """Gap between the jaws and the board."""
    return _min_gap(sim, JAW_BODIES, ["board"])


@probing
def _candidate_clear(
    sim,
    rise,
    grasp,
    neighbors: list[str],
    gripper: float,
    roll: float,
    pieces: list[str],
    z_safe: float,
    cfg: dict | None = None,
    require_extract: bool = True,
    target: str | None = None,
    margin: float | None = None,
    place=None,
) -> dict:
    """Plan and check one (roll, aperture): {"status", "gap", "path_q", "drive_q"}.

    status is 'ok', 'ik', 'self', 'collision', 'target', 'extract' or 'drive'.
    path_q goes from `grasp + rise` down to the grasp and drive_q from the
    current pose to its first pose. Both are what the arm then follows. Every
    pose keeps `margin` from every bystander and SELF_MARGIN between arm links,
    and on the way down the hand touches neither the target (the jaws close on
    it afterwards) nor the board: "grasp" is the grip after raising it for that.
    `place(z)` gives the grip point at another height. 'collision' still
    returns its paths when nothing comes within _HARD_MARGIN.
    """
    margin = approach_margin_m(cfg) if margin is None else float(margin)
    start = {**sim.qpos(), "gripper": float(gripper)}
    tgt = [target] if target else []
    grasp = np.asarray(grasp, dtype=float)
    v_local = _grip_pose(sim, grasp, roll, gripper)
    dip = 0.0 if v_local is None else SELF_MARGIN - _jaws_over_board(sim)
    if dip > 0.0:
        # A leaning hand holds one jaw corner lower than the other: grip that much higher.
        grasp = grasp + [0.0, 0.0, dip] if place is None else place(float(grasp[2]) + dip)
        v_local = None if grasp is None else _grip_pose(sim, grasp, roll, gripper)
    if v_local is None:
        return {"status": "ik"}
    if _jaws_over_board(sim) < _HARD_MARGIN:
        return {"status": "collision", "hit": closest_pair(sim, JAW_BODIES, ["board"])}
    worst = 1.0

    def blocked() -> str | None:
        nonlocal worst
        if self_gap(sim) < SELF_MARGIN:
            return "self"
        worst = min(worst, neighbor_approach_gap(sim, neighbors))
        if worst < _HARD_MARGIN:
            return "collision"
        return "target" if tgt and _min_gap(sim, APPROACH_BODIES, tgt) < _HARD_MARGIN else None

    # At the grasp the moving jaw swings through everything between the open
    # aperture and the piece. Walk it until the pad is well into the target.
    worst = _close_sweep_gap(sim, gripper, neighbors, tgt)
    if worst < _HARD_MARGIN:
        return {"status": "collision", "hit": closest_pair(sim, APPROACH_BODIES, neighbors)}
    path, why = _climb(sim, grasp + rise, grasp, v_local, blocked)
    if why:
        hit = {"self": _self_pair, "target": lambda s: closest_pair(s, APPROACH_BODIES, tgt)}
        return {"status": why, "hit": hit.get(why, lambda s: closest_pair(s, APPROACH_BODIES, neighbors))(sim)}
    if require_extract:
        sim.set_qpos(path[-1], hold=True)
        hit = _extract_clear(sim, grasp, neighbors, ("wrist_roll",), cfg, vertical=True)
        if hit:
            hit = _extract_clear(sim, grasp, neighbors, ("wrist_roll", "wrist_flex"), cfg)
        if hit:
            return {"status": hit, "hit": closest_pair(sim, PALM_BODIES, neighbors)}
    sim.set_qpos(path[0], hold=True)
    above = _above(sim, z_safe)
    sim.set_qpos(start, hold=True)
    drive = plan_drive(sim, path[0], pieces, z_safe, above)
    if drive is None:
        return {"status": "drive", "hit": sim._drive_hit}
    return {"status": "ok" if worst >= margin else "collision", "gap": float(worst), "grasp": grasp, "path_q": path, "drive_q": drive}


@probing
def plan_approach(
    sim,
    pre,
    grasp,
    open_g: float,
    neighbors: list[str],
    cfg: dict | None = None,
    require_extract: bool = True,
    force_roll: float | None = None,
    lock_roll: bool = False,
    piece_xy=None,
    target: str | None = None,
    margin: float | None = None,
) -> dict:
    """The approach that holds the piece best and touches nothing, as the joint path the arm then follows.

    Candidates: wrist roll, sideways shift, aperture. The cheapest wins: how
    far the jaws turn the piece when they close, the shift, and any gap to a
    bystander under `margin`. With `piece_xy` the hand is placed on the
    `target` there, at the height of `grasp`; otherwise it goes to `grasp`. A
    candidate must also clear the lift, and the drive from the current pose to
    its first pose.
    """
    start = sim.qpos()
    grasp = np.asarray(grasp, dtype=float)
    rise = np.asarray(pre, dtype=float) - grasp
    # Only bystanders the gripper envelope can actually reach during the
    # approach; the far side of the board is irrelevant and costs time.
    all_neighbors = list(neighbors)
    neighbors = near_bodies(sim, all_neighbors, grasp[:2]) if neighbors else []

    def restore():
        sim.set_qpos(start, hold=True)

    # Aperture is a search dimension, widest first: the wide jaw is the most
    # forgiving grasp, but on a crowded board it reaches into the next square
    # along the pinch axis, so each roll is retried narrower before moving on.
    grippers = [float(open_g)]
    if neighbors:
        for g in _APERTURE_LADDER:
            g = float(min(g, open_g))
            if g >= MIN_OPEN_RAD and all(abs(g - x) > 0.05 for x in grippers):
                grippers.append(g)
    at = grasp if piece_xy is None else np.array([float(piece_xy[0]), float(piece_xy[1]), grasp[2]])
    placed = target is not None and piece_xy is not None
    sides = _SIDE_SHIFTS_M if neighbors and placed else _SIDE_SHIFTS_M[:1]

    # The natural roll is path dependent (it is whatever the observe pose
    # left), so the rolls are an absolute grid over the joint range, plus the
    # rolls that keep the jaws level where the hand cannot point straight down.
    base_roll = float(start["wrist_roll"])
    if solve_ik(sim, pre):
        base_roll = float(sim.qpos()["wrist_roll"])

    def cost(turn: float, side: float, short: float = 0.0) -> int:
        return int((turn + _SHIFT_COST_DEG_PER_M * abs(side) + _CLOSE_COST_DEG_PER_M * max(0.0, short)) // _SQUEEZE_STEP_DEG)

    def ranked(rolls) -> list[tuple]:
        """(turn of the piece, roll, side), those that hold it best first and then nearest to the natural roll."""
        restore()
        _grip_pose(sim, at, base_roll, open_g)
        out = []
        for r in rolls:
            sim.set_qpos({"wrist_roll": float(r)}, hold=True)
            turn = _squeeze_turn_deg(sim, target, float(at[2]))
            out += [(turn, float(r), side) for side in sides]
        return sorted(out, key=lambda c: (cost(c[0], c[2]), abs(c[1] - base_roll)))

    if lock_roll:
        grips = [(0.0, base_roll if force_roll is None else force_roll, 0.0)]
    else:
        restore()
        rolls = [*_level_rolls(sim, at, base_roll), base_roll]
        lo, hi = sim.joint_limits()["wrist_roll"]
        rolls += [r for r in np.arange(lo + 0.05, hi - 0.05 + 1e-9, _ROLL_GRID_RAD) if all(abs(r - x) > 0.05 for x in rolls)]
        grips = ranked(rolls)

    wanted = approach_margin_m(cfg) if margin is None else float(margin)
    tried = reachable = 0
    hits: dict[str, dict] = {}
    best: dict | None = None
    status_count: dict[str, int] = {}
    pieces = [*all_neighbors, *([target] if target else [])]
    z_safe = board_top_z(sim, pieces) + _TRANSIT_ABOVE_M

    def found(c: dict) -> dict:
        restore()
        return {
            "ok": True,
            **({"degraded": True} if c["status"] != "ok" else {}),
            "roll": float(c["roll"]),
            "turn_deg": round(float(c["turn"]), 1),
            "side_mm": round(c["side"] * 1000.0, 1),
            "gripper": float(c["gripper"]),
            "tried": tried,
            "reachable": reachable,
            "pre": [float(v) for v in c["grasp"] + rise],
            "grasp": [float(v) for v in c["grasp"]],
            "statuses": status_count,
            "near": neighbors,
            "min_gap_mm": round(c["gap"] * 1000.0, 2),
            "path_q": c["path_q"],
            "drive_q": c["drive_q"],
        }

    for turn, roll, side in grips:
        if best is not None and cost(turn, side) >= best["cost"]:
            break

        def place(z: float) -> np.ndarray | None:
            restore()
            return _place_hand(sim, [at[0], at[1], z], roll, open_g, target, side)

        xyz = place(float(at[2])) if placed else grasp
        for gripper in grippers[:1] if lock_roll else grippers:
            tried += 1
            restore()
            cand = {"status": "ik"} if xyz is None else _candidate_clear(
                sim, rise, xyz, neighbors, gripper, roll, pieces, z_safe, cfg,
                require_extract=require_extract and bool(neighbors), target=target, margin=margin,
                place=place if placed else None,
            )
            cand.update(roll=roll, gripper=gripper, turn=turn, side=side)
            status = cand["status"]
            status_count[status] = status_count.get(status, 0) + 1
            if status != "ik":
                reachable += 1
            if cand.get("hit"):
                hits.setdefault(status, cand["hit"])
            if status == "ok" or (status == "collision" and "path_q" in cand and not lock_roll):
                cand["cost"] = cost(turn, side, wanted - cand["gap"])
                if best is None or cand["cost"] < best["cost"]:
                    best = cand
                if status == "ok":
                    break
            hit = cand.get("hit")
            if hit and hit["robot"] != "moving_jaw_so101_v1" and hit["clearance_mm"] < _HARD_MARGIN * 1000.0:
                break  # a narrower opening leaves the rest of the hand where it is

    restore()
    if best is not None:
        return found(best)
    return {
        "ok": False,
        "roll": None,
        "gripper": float(open_g),
        "tried": tried,
        "reachable": reachable,
        "reason": "collision" if reachable else "ik",
        "pre": [float(v) for v in pre],
        "block": next((hits[k] for k in ("drive", "extract", "target", "collision", "self") if k in hits), None),
        "statuses": status_count,
        "near": neighbors,
    }
