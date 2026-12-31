"""Board scan: wrist-camera sweep → heightmap + brightness → detected pieces.

Scan poses are chosen by where the camera looks, not where the gripper is:
with the hand as vertical as IK gets it at EE z = 0.20 m, the D405 points only
13-46 deg below horizontal. Candidates come from joint samples; each keeps every robot geom
well above the tallest piece and aims the optical axis at the board. A greedy
cover picks views until every square is seen steeply from two of them, then
drops a view that adds no remaining square. The tour prefers the next look
that lands on a new place. A cover that still misses a square is not returned.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import numpy as np

import scene
from clearance import SELF_MARGIN, drive_hit, plan_drive, self_gap
from ik import move_qpos
from mj import probing
from rgbd import unproject
from sensor import D405_FAR, DEFAULT_CAMERA, _mujoco_cv_extrinsics, capture
from squares import FILES, square_to_world

ROBOT_BODIES = ("upper_arm", "lower_arm", "wrist", "gripper", "moving_jaw_so101_v1", "camera_mount")
SCAN_CLEAR_M = 0.07  # robot geoms over the board stay above this (tallest man 55 mm)
VIEW_MIN_M = 0.115  # lens to the square's aim point, 10 mm up: a 55 mm top is at most 45 mm nearer, so it stays past the 70 mm near clip
VIEW_MAX_M = 0.42
VIEW_MAX_TILT_DEG = 60.0
SCAN_GRIPPER = 0.0  # jaws shut: smallest hand to keep clear. The camera is on the fixed jaw; its view does not depend on this
COVER_TARGET = 2
MAX_VIEWS = 24  # safety cap only; a short cover is an error, not a partial return
PIECE_MIN_CELLS = 12
SCAN_SEARCH_ROUNDS = 8  # extra sample rounds when the first cover is short
REFINE_SEEDS = 12
REFINE_GENS = 40
REFINE_POP = 64
BRIGHT_WHITE = 0.5  # mean top luminance: white men ~0.9, black ~0.2


SCAN_SAMPLES = 30000
SCAN_JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
TRANSIT_CHECKS = 12
VIEW_MARGIN_PX = 8
LOOK_BOARD_MARGIN_M = 0.02  # optical axis must hit the board, not the table beside it
LOOK_STEP_M = 0.02  # consecutive scan looks closer than this are the same place


class ScanCoverError(RuntimeError):
    """The wrist scan cannot see every square COVER_TARGET times."""


def _samples(sim, n: int = SCAN_SAMPLES, seed: int = 0):
    """Uniform joint samples. Near-base squares are only seen from extreme lift/flex/roll combos a grid misses."""
    rng = np.random.default_rng(seed)
    lim = {j: sim.model.jnt_range[sim._joint[j]] for j in SCAN_JOINTS}
    for _ in range(n):
        yield {j: float(rng.uniform(*lim[j])) for j in SCAN_JOINTS}


def _robot_geoms(sim) -> np.ndarray:
    bids = {sim.body_id(n) for n in ROBOT_BODIES}
    bids.discard(-1)
    return np.array([g for g in range(sim.model.ngeom) if int(sim.model.geom_bodyid[g]) in bids], dtype=int)


_CORNERS = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], dtype=float)


def _geom_corners(sim, geoms: np.ndarray) -> np.ndarray:
    """(n, 8, 3) world corners of each geom's bounding box."""
    aabb = sim.model.geom_aabb[geoms]
    local = aabb[:, None, :3] + _CORNERS[None] * aabb[:, None, 3:]
    R = sim.data.geom_xmat[geoms].reshape(-1, 3, 3)
    return np.einsum("gij,gkj->gki", R, local) + sim.data.geom_xpos[geoms][:, None, :]


def _board_box(cfg: dict, margin: float = 0.03) -> tuple[np.ndarray, np.ndarray]:
    hm = scene.empty_heightmap(cfg, margin=margin)
    lo = hm.origin
    hi = hm.origin + np.array(hm.shape) * hm.cell
    return lo, hi


def _camera_fingerprint(sim, cfg: dict, camera: str = DEFAULT_CAMERA) -> list:
    """Wrist-camera identity. A reseat or fovy/resolution change must miss the pose cache."""
    cid = mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_CAMERA, camera)
    if cid < 0:
        raise ScanCoverError(f"scan camera {camera!r} is missing")
    bid = int(sim.model.cam_bodyid[cid])
    cam_cfg = (cfg or sim.cfg or {}).get("sim", {}).get("camera", {})
    return [
        camera,
        float(sim.model.cam_fovy[cid]),
        [float(x) for x in sim.model.cam_pos[cid]],
        [float(x) for x in sim.model.cam_quat[cid]],
        [float(x) for x in sim.model.body_pos[bid]],
        [float(x) for x in sim.model.body_quat[bid]],
        int(cam_cfg.get("width", 320)),
        int(cam_cfg.get("height", 240)),
        VIEW_MIN_M,
        VIEW_MAX_M,
        VIEW_MARGIN_PX,
    ]


def _board_squares(cfg: dict) -> tuple[list[str], np.ndarray]:
    surface = scene._board(cfg)[3]
    squares = [f"{f}{r}" for f in FILES for r in range(1, 9)]
    pts = np.array([square_to_world(sq, cfg, z=surface + 0.01) for sq in squares], dtype=float)
    return squares, pts


def _view_params(sim, cfg: dict, camera: str) -> tuple[float, int, int, float]:
    cid = mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_CAMERA, camera)
    cam_cfg = (cfg or sim.cfg or {}).get("sim", {}).get("camera", {})
    w, h = int(cam_cfg.get("width", 320)), int(cam_cfg.get("height", 240))
    fy = 0.5 * h / math.tan(math.radians(float(sim.model.cam_fovy[cid])) / 2.0)
    return fy, w, h, math.cos(math.radians(VIEW_MAX_TILT_DEG))


def _seen_mask(sim, pts: np.ndarray, fy: float, w: int, h: int, cos_tilt: float, camera: str) -> np.ndarray:
    """Squares whose planner point is inside this wrist view."""
    R, t = _mujoco_cv_extrinsics(sim, camera)
    pc = (pts - t) @ R
    z = pc[:, 2]
    u = fy * pc[:, 0] / np.maximum(z, 1e-6) + (w - 1) / 2
    v = fy * pc[:, 1] / np.maximum(z, 1e-6) + (h - 1) / 2
    ray = (pts - t) / np.linalg.norm(pts - t, axis=1, keepdims=True)
    return (
        (z > VIEW_MIN_M) & (z < min(VIEW_MAX_M, D405_FAR))
        & (u > VIEW_MARGIN_PX) & (u < w - VIEW_MARGIN_PX)
        & (v > VIEW_MARGIN_PX) & (v < h - VIEW_MARGIN_PX)
        & (-ray[:, 2] > cos_tilt)
    )


def _look_xy(sim, cfg: dict, camera: str = DEFAULT_CAMERA) -> np.ndarray | None:
    """Board-plane hit of the wrist optical axis, or None if the axis misses the plane."""
    cid = mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_CAMERA, camera)
    cam = np.asarray(sim.data.cam_xpos[cid], dtype=float)
    direction = -np.asarray(sim.data.cam_xmat[cid], dtype=float).reshape(3, 3)[:, 2]
    surface = scene._board(cfg)[3]
    if direction[2] >= -1e-6:
        return None
    t = (surface - cam[2]) / direction[2]
    if t <= 0.0:
        return None
    return (cam + t * direction)[:2]


def _looks_at_board(sim, cfg: dict, camera: str = DEFAULT_CAMERA) -> bool:
    """True when the wrist camera is aimed at the board, not past its edge."""
    hit = _look_xy(sim, cfg, camera)
    if hit is None:
        return False
    origin = np.asarray(cfg.get("sim", {}).get("board", {}).get("origin", [0.16, -0.1165])[:2], dtype=float)
    size = float(cfg.get("sim", {}).get("board", {}).get("square_size", 0.040375))
    lo = origin - LOOK_BOARD_MARGIN_M
    hi = origin + 8.0 * size + LOOK_BOARD_MARGIN_M
    return bool(lo[0] <= hit[0] <= hi[0] and lo[1] <= hit[1] <= hi[1])


def _square_view(sim, pt: np.ndarray, fy: float, w: int, h: int, camera: str) -> tuple[float, float, float, float]:
    R, t = _mujoco_cv_extrinsics(sim, camera)
    pc = (pt - t) @ R
    z = float(pc[2])
    u = float(fy * pc[0] / max(z, 1e-6) + (w - 1) / 2)
    v = float(fy * pc[1] / max(z, 1e-6) + (h - 1) / 2)
    ray = (pt - t) / np.linalg.norm(pt - t)
    return z, u, v, float(-ray[2])


def cover_counts(sim, cfg: dict, poses: list[dict[str, float]], camera: str = DEFAULT_CAMERA) -> np.ndarray:
    """How many of `poses` see each square under the current camera, at the planned joints."""
    squares, pts = _board_squares(cfg)
    fy, w, h, cos_tilt = _view_params(sim, cfg, camera)
    snap = sim.qpos()
    count = np.zeros(len(squares), dtype=int)
    try:
        for q in poses:
            sim.set_qpos({**snap, **q, "gripper": SCAN_GRIPPER}, hold=False)
            count += _seen_mask(sim, pts, fy, w, h, cos_tilt, camera).astype(int)
    finally:
        sim.set_qpos(snap, hold=True)
    return count


def missing_squares(sim, cfg: dict, poses: list[dict[str, float]], camera: str = DEFAULT_CAMERA) -> list[str]:
    squares, _ = _board_squares(cfg)
    count = cover_counts(sim, cfg, poses, camera)
    return [squares[i] for i in range(len(squares)) if int(count[i]) < COVER_TARGET]


def _poses_usable(sim, cfg: dict, poses: list[dict[str, float]], camera: str = DEFAULT_CAMERA) -> bool:
    """Cover is complete, every pose aims the wrist camera at the board, and no pose makes the arm touch itself."""
    if missing_squares(sim, cfg, poses, camera):
        return False
    snap = sim.qpos()
    try:
        for q in poses:
            sim.set_qpos({**snap, **q, "gripper": SCAN_GRIPPER}, hold=False)
            if not _looks_at_board(sim, cfg, camera) or self_gap(sim) < SELF_MARGIN:
                return False
        return True
    finally:
        sim.set_qpos(snap, hold=True)


def _joint_limits(sim) -> dict[str, np.ndarray]:
    return {j: np.array(sim.model.jnt_range[sim._joint[j]], dtype=float) for j in SCAN_JOINTS}


def _pack(q: dict[str, float]) -> np.ndarray:
    return np.array([q[j] for j in SCAN_JOINTS], dtype=float)


def _unpack(x: np.ndarray) -> dict[str, float]:
    return {j: float(x[k]) for k, j in enumerate(SCAN_JOINTS)}


def _collect_candidates(sim, cfg: dict, camera: str, snap: dict, seed: int, n: int) -> list[tuple[dict, np.ndarray]]:
    surface = scene._board(cfg)[3]
    _, pts = _board_squares(cfg)
    fy, w, h, cos_tilt = _view_params(sim, cfg, camera)
    geoms = _robot_geoms(sim)
    lo, hi = _board_box(cfg)
    cands: list[tuple[dict, np.ndarray]] = []
    for q in _samples(sim, n=n, seed=seed):
        sim.set_qpos({**snap, **q, "gripper": SCAN_GRIPPER}, hold=False)
        if not _clear(sim, geoms, lo, hi, surface):
            continue
        seen = _seen_mask(sim, pts, fy, w, h, cos_tilt, camera)
        if seen.any() and _looks_at_board(sim, cfg, camera):
            cands.append((q, seen))
    return cands


def _greedy_cover_from(
    cands: list[tuple[dict, np.ndarray]], count: np.ndarray, already: list[dict]
) -> tuple[list[dict], np.ndarray, list[tuple[dict, np.ndarray]]]:
    chosen: list[dict] = []
    left = list(cands)
    count = count.copy()
    while len(already) + len(chosen) < MAX_VIEWS and left:
        need = count < COVER_TARGET
        if not need.any():
            break
        gains = [int((s & need).sum()) for _, s in left]
        best = max(gains) if gains else 0
        if best == 0:
            break
        # Same gain: keep the view whose joints sit farthest from poses already chosen,
        # so the second look at a square is a new place, not a twitch beside the first.
        prior = already + chosen
        tied = [i for i, g in enumerate(gains) if g == best]
        if prior:
            def _sep(i: int) -> float:
                q = left[i][0]
                return min(sum((q[j] - p[j]) ** 2 for j in SCAN_JOINTS) for p in prior)
            k = max(tied, key=_sep)
        else:
            k = tied[0]
        q, s = left.pop(k)
        chosen.append(q)
        count += s.astype(int)
    return chosen, count, left


def _refine_square(sim, cfg: dict, camera: str, snap: dict, square_i: int, seeds: list[dict], rng: np.random.Generator) -> dict | None:
    """Local search from near views until this square meets the scan visibility test."""
    surface = scene._board(cfg)[3]
    _, pts = _board_squares(cfg)
    fy, w, h, cos_tilt = _view_params(sim, cfg, camera)
    geoms = _robot_geoms(sim)
    lo, hi = _board_box(cfg)
    lim = _joint_limits(sim)
    lo_j = np.array([lim[j][0] for j in SCAN_JOINTS])
    hi_j = np.array([lim[j][1] for j in SCAN_JOINTS])
    pt = pts[square_i]

    def evaluate(x: np.ndarray) -> tuple[bool, tuple, dict]:
        q = _unpack(x)
        sim.set_qpos({**snap, **q, "gripper": SCAN_GRIPPER}, hold=False)
        clear = _clear(sim, geoms, lo, hi, surface)
        z, u, v, tilt = _square_view(sim, pt, fy, w, h, camera)
        seen = (
            clear and z > VIEW_MIN_M and z < min(VIEW_MAX_M, D405_FAR)
            and VIEW_MARGIN_PX < u < w - VIEW_MARGIN_PX
            and VIEW_MARGIN_PX < v < h - VIEW_MARGIN_PX
            and tilt > cos_tilt
            and _looks_at_board(sim, cfg, camera)
        )
        du = 0.0 if VIEW_MARGIN_PX < u < w - VIEW_MARGIN_PX else min(abs(u - VIEW_MARGIN_PX), abs(u - (w - VIEW_MARGIN_PX)))
        dv = 0.0 if VIEW_MARGIN_PX < v < h - VIEW_MARGIN_PX else min(abs(v - VIEW_MARGIN_PX), abs(v - (h - VIEW_MARGIN_PX)))
        score = (1 if clear else 0, 1 if z > VIEW_MIN_M else 0, 1 if tilt > cos_tilt else 0, -(du + dv), z)
        return seen, score, q

    for seed_q in seeds:
        mean = _pack(seed_q)
        std = np.full(len(SCAN_JOINTS), 0.25)
        for _ in range(REFINE_GENS):
            pop: list[tuple[tuple, np.ndarray]] = []
            for _k in range(REFINE_POP):
                x = np.clip(mean + rng.normal(0.0, std), lo_j, hi_j)
                seen, score, q = evaluate(x)
                if seen:
                    return q
                pop.append((score, x))
            pop.sort(key=lambda row: row[0], reverse=True)
            elite = np.stack([row[1] for row in pop[: max(8, REFINE_POP // 8)]])
            mean = elite.mean(axis=0)
            std = np.maximum(elite.std(axis=0), 0.02)
    return None


def _near_seeds(sim, cfg: dict, camera: str, snap: dict, square_i: int, seed: int, n: int) -> list[dict]:
    """Clear poses where the square is close to a legal scan view."""
    surface = scene._board(cfg)[3]
    _, pts = _board_squares(cfg)
    fy, w, h, _ = _view_params(sim, cfg, camera)
    geoms = _robot_geoms(sim)
    lo, hi = _board_box(cfg)
    pt = pts[square_i]
    found: list[tuple[float, dict]] = []
    for q in _samples(sim, n=n, seed=seed):
        sim.set_qpos({**snap, **q, "gripper": SCAN_GRIPPER}, hold=False)
        if not _clear(sim, geoms, lo, hi, surface):
            continue
        z, u, v, tilt = _square_view(sim, pt, fy, w, h, camera)
        if z > 0.09 and -50 <= u < w + 50 and -50 <= v < h + 50 and tilt > 0.3 and _looks_at_board(sim, cfg, camera):
            found.append((z, q))
    found.sort(key=lambda row: row[0], reverse=True)
    return [q for _, q in found[:REFINE_SEEDS]]


@probing
def plan_scan_poses(sim, cfg: dict, camera: str = DEFAULT_CAMERA) -> list[dict[str, float]]:
    """Arm poses whose wrist views cover every square COVER_TARGET times, or ScanCoverError."""
    squares, _ = _board_squares(cfg)
    snap = sim.qpos()
    pool: list[tuple[dict, np.ndarray]] = []
    chosen: list[dict] = []
    count = np.zeros(len(squares), dtype=int)
    try:
        for round_i in range(SCAN_SEARCH_ROUNDS):
            pool.extend(_collect_candidates(sim, cfg, camera, snap, seed=round_i, n=SCAN_SAMPLES))
            added, count, pool = _greedy_cover_from(pool, count, chosen)
            chosen.extend(added)
            if np.all(count >= COVER_TARGET):
                break
            rng = np.random.default_rng(100 + round_i)
            for i, sq_count in enumerate(count):
                if int(sq_count) >= COVER_TARGET:
                    continue
                seeds = _near_seeds(sim, cfg, camera, snap, i, seed=1000 + 17 * round_i + i, n=SCAN_SAMPLES)
                for _need in range(COVER_TARGET - int(sq_count)):
                    q = _refine_square(sim, cfg, camera, snap, i, seeds, rng)
                    if q is None:
                        break
                    sim.set_qpos({**snap, **q, "gripper": SCAN_GRIPPER}, hold=False)
                    fy, w, h, cos_tilt = _view_params(sim, cfg, camera)
                    _, pts = _board_squares(cfg)
                    seen = _seen_mask(sim, pts, fy, w, h, cos_tilt, camera)
                    if seen[i] and _looks_at_board(sim, cfg, camera):
                        chosen.append(q)
                        count += seen.astype(int)
                        seeds = [s for s in seeds if any(abs(s[j] - q[j]) > 1e-6 for j in SCAN_JOINTS)]
            if np.all(count >= COVER_TARGET):
                break
        if not np.all(count >= COVER_TARGET):
            missed = [squares[i] for i in range(len(squares)) if int(count[i]) < COVER_TARGET]
            raise ScanCoverError(
                f"scan cover misses {missed} under the current wrist camera "
                f"(need {COVER_TARGET} views each)"
            )
        chosen = _prune_cover(sim, cfg, chosen, camera)
        if len(chosen) > MAX_VIEWS:
            raise ScanCoverError(f"scan cover needs {len(chosen)} views, cap is {MAX_VIEWS}")
    finally:
        sim.set_qpos(snap, hold=True)
    return _tour(sim, cfg, snap, chosen, camera)


def _prune_cover(sim, cfg: dict, poses: list[dict], camera: str) -> list[dict]:
    """Drop a view that adds no square still short of COVER_TARGET."""
    kept = list(poses)
    changed = True
    while changed and kept:
        changed = False
        for i in range(len(kept) - 1, -1, -1):
            trial = kept[:i] + kept[i + 1 :]
            if trial and not missing_squares(sim, cfg, trial, camera):
                kept = trial
                changed = True
                break
    return kept


def _headroom(sim, geoms, lo, hi, surface) -> tuple[float, int]:
    """(metres, geom): how far the lowest robot part is above the pieces, or above the table beside the board."""
    c = _geom_corners(sim, geoms)
    over = (c[..., 0] > lo[0]) & (c[..., 0] < hi[0]) & (c[..., 1] > lo[1]) & (c[..., 1] < hi[1])
    room = (c[..., 2] - surface - np.where(over, SCAN_CLEAR_M, 0.01)).min(axis=1)
    k = int(np.argmin(room))
    return float(room[k]), int(geoms[k])


def _clear(sim, geoms, lo, hi, surface) -> bool:
    """The robot is above the pieces and the table, and the arm does not touch itself."""
    return _headroom(sim, geoms, lo, hi, surface)[0] >= 0.0 and self_gap(sim) >= SELF_MARGIN


def _go(sim, cfg: dict, pose: dict[str, float], duration: float) -> None:
    """Drive to a scan pose above the pieces, by another way if the straight one is blocked. ScanCoverError if there is none.

    The scan is what finds the pieces, so the way stays above the tallest one
    everywhere on the board. A drive that starts lower may only rise.
    """
    geoms, surface = _robot_geoms(sim), scene._board(cfg)[3]
    lo, hi = _board_box(cfg)
    floor = min(0.0, _headroom(sim, geoms, lo, hi, surface)[0]) - 5e-4

    def too_low() -> dict | None:
        room, g = _headroom(sim, geoms, lo, hi, surface)
        if room >= floor:
            return None
        part = sim.body_name(int(sim.model.geom_bodyid[g]))
        return {"robot": part, "body": "the height of the pieces", "clearance_mm": round(room * 1000.0, 2)}

    path = plan_drive(sim, {**pose, "gripper": SCAN_GRIPPER}, [], surface + SCAN_CLEAR_M + 0.03, rule=too_low)
    hit = sim._drive_hit if path is None else None
    for q in path or []:
        if not move_qpos(sim, q, duration=duration / len(path)):
            hit = drive_hit(sim, [q])
            break
    if hit is not None:
        raise ScanCoverError(
            f"no way to a scan pose: {hit['robot']} would come within {hit['clearance_mm']} mm of {hit['body']}"
        )


@probing
def transit_clear(sim, cfg: dict, a: dict, b: dict) -> bool:
    """Joint-space line a→b keeps every robot geom above the pieces."""
    geoms = _robot_geoms(sim)
    lo, hi = _board_box(cfg)
    surface = scene._board(cfg)[3]
    snap = sim.qpos()
    try:
        for k in range(1, TRANSIT_CHECKS + 1):
            u = k / TRANSIT_CHECKS
            sim.set_qpos({**snap, **{j: a[j] + (b[j] - a[j]) * u for j in SCAN_JOINTS}}, hold=False)
            if not _clear(sim, geoms, lo, hi, surface):
                return False
        return True
    finally:
        sim.set_qpos(snap, hold=True)


def _pose_looks(sim, cfg: dict, poses: list[dict], camera: str) -> list[np.ndarray | None]:
    snap = sim.qpos()
    looks: list[np.ndarray | None] = []
    try:
        for q in poses:
            sim.set_qpos({**snap, **q, "gripper": SCAN_GRIPPER}, hold=False)
            looks.append(_look_xy(sim, cfg, camera))
    finally:
        sim.set_qpos(snap, hold=True)
    return looks


def _tour(sim, cfg: dict, start: dict, poses: list[dict], camera: str = DEFAULT_CAMERA) -> list[dict]:
    """Visit looks that move across the board, preferring joint moves that stay clear of the pieces."""
    left = list(poses)
    looks = _pose_looks(sim, cfg, left, camera)
    out: list[dict] = []
    cur = {j: float(start[j]) for j in SCAN_JOINTS}
    cur_look = None
    while left:
        dist = [sum((p[j] - cur[j]) ** 2 for j in SCAN_JOINTS) for p in left]
        order = list(np.argsort(dist))
        if cur_look is not None:
            stepped = [
                int(k) for k in order
                if looks[int(k)] is not None and float(np.linalg.norm(looks[int(k)] - cur_look)) >= LOOK_STEP_M
            ]
            if stepped:
                order = stepped + [int(k) for k in order if int(k) not in stepped]
        pick = next((int(k) for k in order if transit_clear(sim, cfg, cur, left[int(k)])), int(order[0]))
        cur = left.pop(pick)
        cur_look = looks.pop(pick)
        out.append(cur)
    return out


_POSE_CACHE: dict[str, list[dict]] = {}
POSE_FILE = Path(__file__).resolve().parents[1] / "data" / "scan_poses.json"


def _pose_key(sim, cfg: dict, camera: str = DEFAULT_CAMERA) -> str:
    b = cfg.get("sim", {}).get("board", {})
    parts = [b.get("origin", []), b.get("square_size"), b.get("yaw", 0.0), b.get("surface_z"),
             cfg.get("sim", {}).get("arm_base_position", []), SCAN_CLEAR_M, VIEW_MIN_M, VIEW_MAX_TILT_DEG, SCAN_SAMPLES,
             SCAN_GRIPPER, COVER_TARGET, LOOK_BOARD_MARGIN_M, LOOK_STEP_M, _camera_fingerprint(sim, cfg, camera)]
    return json.dumps(parts)


@probing
def scan_poses(sim, cfg: dict, camera: str = DEFAULT_CAMERA) -> list[dict[str, float]]:
    """Scan poses for this board, arm, and wrist camera. Cached poses that miss a square are replanned."""
    key = _pose_key(sim, cfg, camera)
    if key in _POSE_CACHE:
        poses = _POSE_CACHE[key]
        if _poses_usable(sim, cfg, poses, camera):
            return poses
    disk = json.loads(POSE_FILE.read_text()) if POSE_FILE.exists() else {}
    poses = disk.get(key)
    if poses is not None and not _poses_usable(sim, cfg, poses, camera):
        poses = None
    if poses is None:
        poses = plan_scan_poses(sim, cfg, camera)
        if not _poses_usable(sim, cfg, poses, camera):
            missed = missing_squares(sim, cfg, poses, camera)
            raise ScanCoverError(f"planned scan cover still misses {missed}")
        disk[key] = poses
        POSE_FILE.parent.mkdir(parents=True, exist_ok=True)
        POSE_FILE.write_text(json.dumps(disk, indent=1))
    if not _poses_usable(sim, cfg, poses, camera):
        missed = missing_squares(sim, cfg, poses, camera)
        raise ScanCoverError(f"cached scan poses miss {missed} under the current wrist camera")
    _POSE_CACHE[key] = poses
    return poses


@dataclass
class Scan:
    hm: scene.HeightMap
    bright: np.ndarray  # (nx, ny) mean luminance of piece-height points; nan = none
    views: int = 0
    pieces: list[dict] = field(default_factory=list)


def arm_geoms(sim) -> np.ndarray:
    """Every geom on the arm's kinematic tree (base included)."""
    base = sim.body_id("base")
    geoms = []
    for g in range(sim.model.ngeom):
        b = int(sim.model.geom_bodyid[g])
        while b > 0 and b != base:
            b = int(sim.model.body_parentid[b])
        if b == base:
            geoms.append(g)
    return np.array(geoms, dtype=int)


def robot_pixels(sim, obs, geoms: np.ndarray, camera: str = DEFAULT_CAMERA) -> np.ndarray:
    """(H, W) True where the arm model at its measured pose covers the pixel.

    Renders the controller's own model (for a Robot, the belief copy whose arm
    follows joint readings), never the world.
    """
    h, w = np.asarray(obs.depth).shape
    r = getattr(sim, "_seg_renderer", None)
    if r is None or r.width != w or r.height != h:
        r = mujoco.Renderer(sim.model, height=h, width=w)
        r.enable_segmentation_rendering()
        sim._seg_renderer = r
    r.update_scene(sim.data, camera=camera)
    seg = r.render()
    ids, types = seg[..., 0], seg[..., 1]
    return (types == int(mujoco.mjtObj.mjOBJ_GEOM)) & np.isin(ids, geoms)


def _observe(sim, obs, geoms) -> tuple[np.ndarray, np.ndarray]:
    """World points and their luminance, arm self-returns removed."""
    depth = np.asarray(obs.depth, dtype=np.float64)
    valid = np.isfinite(depth) & (depth > obs.near) & (depth < obs.far)
    pts = unproject(obs)
    lum = (np.asarray(obs.rgb, dtype=np.float64)[valid] / 255.0).mean(axis=1)
    keep = ~robot_pixels(sim, obs, geoms)[valid]
    return pts[keep], lum[keep]


def _fuse_brightness(hm: scene.HeightMap, acc: np.ndarray, cnt: np.ndarray, pts: np.ndarray, lum: np.ndarray) -> None:
    hgt = pts[:, 2] - hm.surface_z
    i = np.floor((pts[:, 0] - hm.origin[0]) / hm.cell).astype(int)
    j = np.floor((pts[:, 1] - hm.origin[1]) / hm.cell).astype(int)
    nx, ny = hm.shape
    m = (hgt > scene.OCCUPIED_H_M) & (hgt < scene.Z_MAX_M) & (i >= 0) & (i < nx) & (j >= 0) & (j < ny)
    np.add.at(acc, (i[m], j[m]), lum[m])
    np.add.at(cnt, (i[m], j[m]), 1)


def _square_index(square: str) -> int:
    return 8 * FILES.index(square[0]) + int(square[1]) - 1


def _poses_for_squares(sim, cfg: dict, squares: list[str]) -> list[dict[str, float]]:
    """Smallest subset of the cached cover that still sees each named square."""
    all_squares, pts = _board_squares(cfg)
    index = {sq: i for i, sq in enumerate(all_squares)}
    want = [index[sq] for sq in squares if sq in index]
    if not want:
        return []
    poses = scan_poses(sim, cfg)
    fy, w, h, cos_tilt = _view_params(sim, cfg, DEFAULT_CAMERA)
    snap = sim.qpos()
    masks = []
    try:
        for q in poses:
            sim.set_qpos({**snap, **q, "gripper": SCAN_GRIPPER}, hold=False)
            masks.append(_seen_mask(sim, pts, fy, w, h, cos_tilt, DEFAULT_CAMERA))
    finally:
        sim.set_qpos(snap, hold=True)
    need = np.zeros(len(all_squares), dtype=int)
    want_mask = np.zeros(len(all_squares), dtype=bool)
    want_mask[want] = True
    chosen: list[dict[str, float]] = []
    left = list(range(len(poses)))
    while np.any(need[want] < 1) and left:
        gains = [int((masks[k] & want_mask & (need < 1)).sum()) for k in left]
        best = int(np.argmax(gains))
        if gains[best] == 0:
            break
        k = left.pop(best)
        chosen.append(poses[k])
        need += masks[k].astype(int)
    missed = [all_squares[i] for i in want if int(need[i]) < 1]
    if missed:
        raise ScanCoverError(f"moved squares not seen by the cached scan cover: {missed}")
    return chosen


def _square_mask(hm: scene.HeightMap, cfg: dict, squares: list[str]) -> np.ndarray:
    idx = hm.square_cells(cfg)
    mask = np.zeros(hm.shape, dtype=bool)
    for sq in squares:
        mask |= idx == _square_index(sq)
    return mask


def scan_squares(sim, cfg: dict, squares: list[str], prior: Scan, duration: float = 0.6) -> Scan:
    """Look again only at squares where a piece moved. Other cells stay from the last sweep."""
    squares = [sq for sq in squares if sq]
    hm = scene.HeightMap(
        origin=np.array(prior.hm.origin, dtype=float),
        cell=float(prior.hm.cell),
        surface_z=float(prior.hm.surface_z),
        height=np.array(prior.hm.height, dtype=float),
        hits=np.array(prior.hm.hits, dtype=np.int32),
    )
    bright = np.array(prior.bright, dtype=float)
    if not squares:
        out = Scan(hm=hm, bright=bright, views=0)
        out.pieces = detect_pieces(out, cfg)
        return out
    mask = _square_mask(hm, cfg, squares)
    hm.height[mask] = np.nan
    hm.hits[mask] = 0
    bright[mask] = np.nan
    acc = np.zeros(hm.shape)
    cnt = np.zeros(hm.shape, dtype=np.int32)
    geoms = arm_geoms(sim)
    poses = _poses_for_squares(sim, cfg, squares)
    views = 0
    for q in poses:
        _go(sim, cfg, q, duration)
        pts, lum = _observe(sim, capture(sim), geoms)
        if len(pts):
            cell_i = np.floor((pts[:, 0] - hm.origin[0]) / hm.cell).astype(int)
            cell_j = np.floor((pts[:, 1] - hm.origin[1]) / hm.cell).astype(int)
            nx, ny = hm.shape
            inside = (cell_i >= 0) & (cell_i < nx) & (cell_j >= 0) & (cell_j < ny)
            keep = np.zeros(len(pts), dtype=bool)
            keep[inside] = mask[cell_i[inside], cell_j[inside]]
            pts, lum = pts[keep], lum[keep]
        scene.integrate_points(hm, pts)
        _fuse_brightness(hm, acc, cnt, pts, lum)
        views += 1
    seen = cnt > 0
    bright[seen] = acc[seen] / cnt[seen]
    out = Scan(hm=hm, bright=bright, views=views)
    out.pieces = detect_pieces(out, cfg)
    return out


def scan_board(sim, cfg: dict, duration: float = 0.6) -> Scan:
    """Visit scan poses, fuse depth and brightness. Caller raises the arm first."""
    hm = scene.empty_heightmap(cfg)
    acc = np.zeros(hm.shape)
    cnt = np.zeros(hm.shape, dtype=np.int32)
    views = 0
    geoms = arm_geoms(sim)
    poses = scan_poses(sim, cfg)
    missed = missing_squares(sim, cfg, poses)
    if missed:
        raise ScanCoverError(f"refusing to scan: poses miss {missed} under the current wrist camera")
    squares, board_pts = _board_squares(cfg)
    fy, w, h, cos_tilt = _view_params(sim, cfg, DEFAULT_CAMERA)
    actual = np.zeros(len(squares), dtype=int)
    for q in poses:
        _go(sim, cfg, q, duration)
        actual += _seen_mask(sim, board_pts, fy, w, h, cos_tilt, DEFAULT_CAMERA).astype(int)
        pts, lum = _observe(sim, capture(sim), geoms)
        scene.integrate_points(hm, pts)
        _fuse_brightness(hm, acc, cnt, pts, lum)
        views += 1
    unseen = [squares[i] for i in range(len(squares)) if int(actual[i]) < 1]
    if unseen:
        raise ScanCoverError(f"scan reached poses that never saw {unseen}")
    bright = np.where(cnt > 0, acc / np.maximum(cnt, 1), np.nan)
    out = Scan(hm=hm, bright=bright, views=views)
    out.pieces = detect_pieces(out, cfg)
    return out


def _components(mask: np.ndarray) -> list[np.ndarray]:
    """4-connected components of a boolean grid → list of (k, 2) index arrays."""
    seen = np.zeros_like(mask, dtype=bool)
    comps = []
    nx, ny = mask.shape
    for i0, j0 in zip(*np.nonzero(mask)):
        if seen[i0, j0]:
            continue
        stack = [(i0, j0)]
        seen[i0, j0] = True
        cells = []
        while stack:
            i, j = stack.pop()
            cells.append((i, j))
            for a, b in ((i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1)):
                if 0 <= a < nx and 0 <= b < ny and mask[a, b] and not seen[a, b]:
                    seen[a, b] = True
                    stack.append((a, b))
        comps.append(np.array(cells, dtype=int))
    return comps


MERGE_M = 0.02  # blob centers closer than this are one man split by an occlusion gap (squares are 40 mm apart)


def _merge_fragments(comps: list[np.ndarray], X: np.ndarray, Y: np.ndarray) -> list[np.ndarray]:
    comps = sorted(comps, key=len, reverse=True)
    out: list[np.ndarray] = []
    centers: list[np.ndarray] = []
    for c in comps:
        xy = np.array([X[c[:, 0], c[:, 1]].mean(), Y[c[:, 0], c[:, 1]].mean()])
        near = [k for k, o in enumerate(centers) if np.linalg.norm(o - xy) < MERGE_M]
        if near:
            k = near[0]
            out[k] = np.vstack([out[k], c])
        else:
            out.append(c)
            centers.append(xy)
    return out


TALL_M = 0.030  # only upright men reach this; lying ones stay under their ~24 mm width
UPRIGHT_R_M = 0.016  # widest base radius (12 mm) + margin


def _split_tall(comps: list[np.ndarray], h: np.ndarray, X: np.ndarray, Y: np.ndarray) -> list[np.ndarray]:
    """Blobs touching each other: each tall core keeps its base disk, leftovers become their own blobs."""
    out: list[np.ndarray] = []
    for c in comps:
        tall = h[c[:, 0], c[:, 1]] > TALL_M
        if not tall.any():
            out.append(c)
            continue
        mask = np.zeros(h.shape, dtype=bool)
        mask[c[tall, 0], c[tall, 1]] = True
        cores = _merge_fragments(_components(mask), X, Y)
        centers = np.array([[X[k[:, 0], k[:, 1]].mean(), Y[k[:, 0], k[:, 1]].mean()] for k in cores])
        xy = np.stack([X[c[:, 0], c[:, 1]], Y[c[:, 0], c[:, 1]]], axis=1)
        d = np.linalg.norm(xy[:, None, :] - centers[None, :, :], axis=2)
        near, owner = d.min(axis=1) <= UPRIGHT_R_M, d.argmin(axis=1)
        out.extend(c[near & (owner == k)] for k in range(len(cores)))
        rest = np.zeros(h.shape, dtype=bool)
        rest[c[~near, 0], c[~near, 1]] = True
        out.extend(_components(rest))
    return out


def detect_pieces(scan: Scan, cfg: dict) -> list[dict]:
    """Blobs above the board → xy, square, height, footprint, color."""
    hm = scan.hm
    known = hm.known()
    h = np.where(known, hm.height, 0.0)
    occ = h > scene.OCCUPIED_H_M
    X, Y = hm.centers()
    sq_idx = hm.square_cells(cfg)
    comps = _split_tall(_merge_fragments(_components(occ), X, Y), h, X, Y)
    comps = [c for c in comps if len(c) >= PIECE_MIN_CELLS]
    label = np.full(hm.shape, -1, dtype=int)
    for k, comp in enumerate(comps):
        label[comp[:, 0], comp[:, 1]] = k
    out = []
    for k, comp in enumerate(comps):
        ci, cj = comp[:, 0], comp[:, 1]
        hs = h[ci, cj]
        top = float(hs.max())
        upper = hs > 0.5 * top
        x = float(X[ci[upper], cj[upper]].mean())
        y = float(Y[ci[upper], cj[upper]].mean())
        sq = int(sq_idx[int(round(np.mean(ci))), int(round(np.mean(cj)))])
        b = scan.bright[ci[upper], cj[upper]]
        lum = float(np.nanmean(b)) if np.isfinite(b).any() else float("nan")
        out.append(
            {
                "xy": [x, y],
                "square": None if sq < 0 else f"{FILES[sq // 8]}{sq % 8 + 1}",
                "top_h": top,
                "cells": int(len(comp)),
                "white": bool(lum > BRIGHT_WHITE) if math.isfinite(lum) else None,
                "lum": lum,
                "patch": _patch(hm, x, y, np.where((label >= 0) & (label != k), np.nan, hm.height)),
            }
        )
    return out


PATCH_HALF = 16  # cells: 49 x 49 at 1.5 mm = 73 mm


def _patch(hm: scene.HeightMap, x: float, y: float, height: np.ndarray | None = None) -> np.ndarray:
    """Height patch centered on (x, y); nan where unknown, off-map, or another blob."""
    height = hm.height if height is None else height
    ci = int(np.floor((x - hm.origin[0]) / hm.cell))
    cj = int(np.floor((y - hm.origin[1]) / hm.cell))
    n = 2 * PATCH_HALF + 1
    out = np.full((n, n), np.nan)
    nx, ny = hm.shape
    for a in range(n):
        i = ci - PATCH_HALF + a
        if not 0 <= i < nx:
            continue
        j0, j1 = cj - PATCH_HALF, cj + PATCH_HALF + 1
        lo, hi = max(0, j0), min(ny, j1)
        out[a, lo - j0 : hi - j0] = height[i, lo:hi]
    return out


TEMPLATE_YAWS = 12
_TEMPLATES: dict | None = None


def _isolated_patch(sim, cfg: dict, body: str, xy, yaw: float) -> np.ndarray | None:
    surface = scene._board(cfg)[3]
    half = 0.045
    n = int(round(2 * half / scene.CELL_M))
    hm = scene.HeightMap(
        origin=np.array([xy[0] - half, xy[1] - half]),
        cell=scene.CELL_M,
        surface_z=surface,
        height=np.full((n, n), np.nan),
        hits=np.zeros((n, n), dtype=np.int32),
    )
    sim.place_object(body, [xy[0], xy[1], surface], (math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)))
    truth = scene.truth_heightmap(sim, hm)
    blobs = detect_pieces(Scan(hm=truth, bright=np.full(truth.shape, np.nan)), cfg)
    if not blobs:
        return None
    return max(blobs, key=lambda b: b["cells"])["patch"]


def piece_templates(cfg: dict) -> dict[str, list[np.ndarray]]:
    """Height patches of each piece model alone on the board, at TEMPLATE_YAWS yaws.

    Built from the piece CAD (the scene XML), never from the live world.
    """
    global _TEMPLATES
    if _TEMPLATES is not None:
        return _TEMPLATES
    from mj import Sim
    from pickup import FULL_BOARD_XML
    from scenario import STARTING_AT

    sim = Sim(xml_path=FULL_BOARD_XML, cfg=cfg)
    free = [mujoco.mj_id2name(sim.model, mujoco.mjtObj.mjOBJ_BODY, int(sim.model.jnt_bodyid[j]))
            for j in range(sim.model.njnt) if int(sim.model.jnt_type[j]) == int(mujoco.mjtJoint.mjJNT_FREE)]
    park = {name: [2.0 + 0.1 * k, 0.0, -1.0] for k, name in enumerate(free)}
    for name, xyz in park.items():
        sim.place_object(name, xyz)
    xy = square_to_world("d4", cfg)
    out: dict[str, list[np.ndarray]] = {}
    for kind in ("pawn", "rook", "knight", "bishop", "queen", "king"):
        body = next(n for n in free if n.startswith(kind + "_"))
        pats = []
        for k in range(TEMPLATE_YAWS):
            p = _isolated_patch(sim, cfg, body, xy, 2 * math.pi * k / TEMPLATE_YAWS)
            if p is not None:
                pats.append(p)
        sim.place_object(body, park[body])
        out[kind] = pats
    sim.close()
    _TEMPLATES = out
    return out


MATCH_SHIFT = 2
MATCH_MIN_H = 0.003


def match(patch: np.ndarray, templates: dict[str, list[np.ndarray]]) -> dict:
    """Best piece kind and yaw for an observed height patch: mean |dh| over seen cells, small shifts allowed."""
    known = np.isfinite(patch)
    P = np.where(known, patch, 0.0)
    scores: dict[str, float] = {}
    yaws: dict[str, float] = {}
    for kind, pats in templates.items():
        best, best_yaw = float("inf"), 0.0
        for y, T in enumerate(pats):
            T0 = np.nan_to_num(T, nan=0.0)
            for di in range(-MATCH_SHIFT, MATCH_SHIFT + 1):
                for dj in range(-MATCH_SHIFT, MATCH_SHIFT + 1):
                    Ts = np.roll(np.roll(T0, di, axis=0), dj, axis=1)
                    m = known & ((P > MATCH_MIN_H) | (Ts > MATCH_MIN_H))
                    if m.sum() < PIECE_MIN_CELLS:
                        continue
                    d = float(np.abs(P[m] - Ts[m]).mean())
                    if d < best:
                        best, best_yaw = d, 2 * math.pi * y / TEMPLATE_YAWS
        scores[kind] = best
        yaws[kind] = best_yaw
    ranked = sorted(scores, key=scores.get)
    kind = ranked[0]
    margin = scores[ranked[1]] - scores[kind] if len(ranked) > 1 else float("inf")
    return {"kind": kind, "score": scores[kind], "margin": margin, "yaw": yaws[kind], "scores": scores,
            "seen": float(known.mean())}


def classify(patch: np.ndarray, templates: dict[str, list[np.ndarray]]) -> tuple[str, float, dict[str, float]]:
    m = match(patch, templates)
    return m["kind"], m["score"], m["scores"]
