"""Approach stage: look again if the first look gave no shape fit, plan one checked joint path to the grasp, follow it."""

from __future__ import annotations

import numpy as np

from clearance import JAW_BODIES, obstacle_bodies, plan_approach
from ik import EE_SITE, gripper_tilt_deg, joint_limit_margin
from mj import ARM_JOINTS, JOINT_NAMES, Sim
import pickup
from pickup import (
    _drive_arm,
    _grasp_xy_for_roll,
    _reach_observe,
    _tid,
    _xyz,
    bystander_contact,
    locate_queen,
    log_state,
    min_jaw_gap,
    open_gripper,
    piece_top_xyz,
    queen_tilt_deg,
    queen_upright,
)
from sensor import wrist_sees_point
from stages import register
from stages.types import Fail, Move


def _approach_contact(desc: dict) -> bool:
    """True if descend/IK goal involved target or environment contact."""
    if desc.get("first_contact_jaw"):
        return True
    if int(desc.get("pre_close_contacts") or 0) > 0:
        return True
    if float(desc.get("queen_xy_mm") or 0.0) > 1.0:
        return True
    ikj = desc.get("ik_jaw") or {}
    if int(ikj.get("n_contact") or 0) > 0:
        return True
    gap = ikj.get("min_gap_mm")
    if gap is not None and float(gap) < 0.0:
        return True
    return False


def _contact_jaws(hits: list[dict]) -> list[str]:
    names = []
    if any(h["other"] == "gripper" for h in hits):
        names.append("fixed")
    if any(h["other"] == "moving_jaw_so101_v1" for h in hits):
        names.append("moving")
    return names


def _descend_fail_reason(desc: dict) -> str:
    return "APPROACH_COLLISION" if _approach_contact(desc) else "APPROACH_TRACK_FAIL"


def _follow_q_path(sim: Sim, path_q: list[dict], duration: float, guard=None) -> bool:
    """Track a list of joint configurations with ctrl only, guard checked every step."""
    segs = max(1, len(path_q) - 1)
    n_total = max(30, int(duration / sim.dt))
    per = max(4, n_total // segs)
    cur = sim.qpos()
    for goal in path_q:
        for i in range(per):
            u = (i + 1) / per
            cmd = {k: cur[k] + (goal.get(k, cur[k]) - cur[k]) * u for k in cur}
            sim.set_ctrl(cmd)
            sim.step()
            if guard is not None:
                hit = guard()
                if hit:
                    sim._last_abort = hit
                    sim.hold(sim.qpos())
                    return False
        cur = {k: goal.get(k, cur[k]) for k in cur}
    sim.hold(cur)
    sim.step(20)
    return True


def physical_descend(sim: Sim, target, path_q: list[dict], duration: float = 1.2) -> dict:
    """Follow the planned joint path (pre -> grasp) with the bystander guard."""
    tid = _tid(sim)
    q0, _ = sim.object_pose(tid)
    target_ee = np.asarray(target, dtype=np.float64)
    bystanders = [n for n in obstacle_bodies(sim, skip={tid}) if n != "board"]
    sim._last_abort = None
    guard = (lambda: bystander_contact(sim, bystanders)) if bystanders else None
    _follow_q_path(sim, path_q, duration, guard=guard)
    aborted = getattr(sim, "_last_abort", None)
    pos, _ = sim.site_pose(EE_SITE)
    qpos, qquat = sim.object_pose(tid)
    err_mm = float(np.linalg.norm(pos - target_ee)) * 1000
    hits = jaw_contacts(sim, tid)
    return {
        "ok": err_mm < 20.0 and not aborted,
        "aborted": aborted,
        "tilt_deg": gripper_tilt_deg(sim),
        "ik_solved": True,
        "first_contact_step": None,
        "first_contact_jaw": _contact_jaws(hits) if hits else None,
        "peak_force": {n: 0.0 for n in JOINT_NAMES},
        "samples": [],
        "ee_requested": _xyz(target_ee),
        "ee_actual": _xyz(pos),
        "ee_err_mm": err_mm,
        "ik_residual_mm": err_mm,
        "approach_reached": err_mm < 8.0,
        "joint_limit_margin_rad": joint_limit_margin(sim),
        "ik_jaw": jaw_snapshot(sim, tid),
        "queen_xy_mm": float(np.linalg.norm(qpos[:2] - q0[:2])) * 1000,
        "queen_tilt_deg": queen_tilt_deg(qquat),
        "pre_close_contacts": len(hits),
        "pre_close_gap_mm": min_jaw_gap(sim, tid) * 1000,
        "jaw_before_close": jaw_snapshot(sim, tid),
        "saturated": [],
        "path_replay": True,
    }


DRIVE_RAD_PER_S = 1.5
DRIVE_ARRIVE_RAD = 0.05


def _follow_drive(sim: Sim, path: list[dict]) -> bool:
    """Drive the arm through joint waypoints at a bounded speed. False if it stops short of the last.

    A 180 deg wrist flip in 0.35 s saturated the shoulder and elbow servos and
    the arm sagged onto the rank below.
    """
    grip = float(sim.qpos()["gripper"])
    for q in path:
        far = max(abs(float(q[j]) - float(sim.qpos()[j])) for j in ARM_JOINTS)
        _drive_arm(sim, [q], grip, duration=max(0.1, far / DRIVE_RAD_PER_S))
    sim.step(20)
    return max(abs(float(path[-1][j]) - float(sim.qpos()[j])) for j in ARM_JOINTS) <= DRIVE_ARRIVE_RAD


def jaw_contacts(sim: Sim, object_id: str | None = None) -> list[dict]:
    tid = object_id or _tid(sim)
    return [
        c
        for c in sim.contacts_with(tid)
        if c["other"] in JAW_BODIES and (c["force"] > 0.02 or c["dist"] < 0.0)
    ]


def jaw_snapshot(sim: Sim, object_id: str | None = None) -> dict:
    """Open-jaw geometry relative to the target. Evaluation only."""
    tid = object_id or _tid(sim)
    qpos, _ = sim.object_pose(tid)
    ee, _ = sim.site_pose(EE_SITE)
    fix = sim.geom_xpos("fixed_jaw_sph_tip1")
    mov = sim.geom_xpos("moving_jaw_sph_tip1")
    pinch = 0.5 * (fix + mov)
    hits = jaw_contacts(sim, tid)
    return {
        "ee_xy_mm": [float(ee[0] * 1000), float(ee[1] * 1000)],
        "queen_xy_mm": [float(qpos[0] * 1000), float(qpos[1] * 1000)],
        "fixed_tip_xy_mm": [float(fix[0] * 1000), float(fix[1] * 1000)],
        "moving_tip_xy_mm": [float(mov[0] * 1000), float(mov[1] * 1000)],
        "pinch_xy_mm": [float(pinch[0] * 1000), float(pinch[1] * 1000)],
        "fixed_to_queen_xy_mm": [float((fix[0] - qpos[0]) * 1000), float((fix[1] - qpos[1]) * 1000)],
        "moving_to_queen_xy_mm": [float((mov[0] - qpos[0]) * 1000), float((mov[1] - qpos[1]) * 1000)],
        "pinch_to_queen_xy_mm": [float((pinch[0] - qpos[0]) * 1000), float((pinch[1] - qpos[1]) * 1000)],
        "jaw_gap_mm": float(sim.jaw_gap() * 1000),
        "min_gap_mm": float(min_jaw_gap(sim, tid) * 1000),
        "contact_jaws": _contact_jaws(hits),
        "n_contact": len(hits),
    }


def run(m: Move, planner=plan_approach):
    """Look again if the piece has no shape fit yet, plan the approach, follow it down to the grasp."""
    sim, cfg, sc, result, tid, surface, source, use_vision, queen_xyz, grasp_z, geom, open_g, plan_xy, grasp_xy, pre, actual = m.sim, m.cfg, m.sc, m.result, m.tid, m.surface, m.source, m.use_vision, m.queen_xyz, m.grasp_z, m.geom, m.open_g, m.plan_xy, m.grasp_xy, m.pre, m.actual
    clutter = [n for n in obstacle_bodies(sim, skip={tid}) if n != "board"]
    result["occupied_neighbors"] = sorted(clutter)

    # Nothing touches the piece after `locate`, and a second look repeats the
    # first shape fit, including its errors, so it adds nothing. Only an
    # estimate without a fit is looked at again.
    if use_vision and not sc.get("_from_nest") and not result.get("shape_fitted"):
        top = piece_top_xyz(cfg, tid, source, xy=queen_xyz)
        look = _reach_observe(sim, cfg, top, tid)
        if look is None or not wrist_sees_point(sim, top):
            fail = getattr(sim, "_last_look_fail", None) or {}
            result["failure_reason"] = "LOOK_FAIL"
            result["failure_check"] = fail.get("check") or "wrist_sees_point"
            result["failure_target"] = _xyz(fail.get("target") or top)
            result["ee_requested"] = result["failure_target"]
            log_state(sim, "fail_relook", extra={"target": result["failure_target"], "check": result["failure_check"]})
            return Fail("approach", result["failure_reason"], "pick")
        log_state(sim, "003_relook", extra={"target": _xyz(look)})
        refined = locate_queen(sim, cfg, result, source)
        if refined is None or result.get("top_in_frame") is False or not wrist_sees_point(sim, top):
            result["failure_reason"] = "LOOK_FAIL"
            result["failure_check"] = "wrist_sees_point"
            result["failure_target"] = _xyz(top)
            result["ee_requested"] = result["failure_target"]
            log_state(sim, "fail_relook", extra={"target": _xyz(top), "check": "wrist_sees_point"})
            return Fail("approach", result["failure_reason"], "pick")
        queen_xyz = refined
        # Looked up on the module: the perception_error suite wraps it to inject error.
        plan_xy = pickup.perceived_xy(sim, queen_xyz)

    def _grasp_for_roll(roll: float | None) -> list[float]:
        # The pinch axis rotates with wrist roll, so the fixed-pad shift does too.
        xy = _grasp_xy_for_roll(sim, plan_xy, surface + grasp_z, geom, roll)
        return [xy[0], xy[1], surface + grasp_z]

    approach = planner(
        sim,
        pre,
        [grasp_xy[0], grasp_xy[1], surface + grasp_z],
        open_g,
        clutter,
        source=None if sc.get("_from_nest") else source,
        cfg=cfg,
        scenario=sc,
        grasp_for_roll=_grasp_for_roll,
        target=tid,
    )
    pre = list(approach["pre"])
    _plan_keys = ("ok", "roll", "gripper", "tried", "reachable", "rank", "reason", "pre_offset_xy", "block", "statuses", "degraded", "min_gap_mm")
    result["approach_plan"] = {k: approach.get(k) for k in _plan_keys}
    if not approach["ok"]:
        result["failure_reason"] = (
            "NO_COLLISION_FREE_APPROACH" if approach.get("reachable") else "IK_NO_SOLUTION"
        )
        result["failure_check"] = approach.get("reason") or "plan_approach"
        result["failure_target"] = _xyz(pre)
        result["ee_requested"] = result["failure_target"]
        log_state(sim, "fail_pregrasp", extra={"target": _xyz(pre), "approach": result["approach_plan"], "check": result["failure_check"]})
        return Fail("approach", result["failure_reason"], "pick")
    grasp = list(approach["grasp"])

    g_ap = float(approach["gripper"])
    result["approach_gripper"] = None if abs(g_ap - open_g) < 0.02 else g_ap
    if abs(g_ap - float(sim.qpos()["gripper"])) > 0.01:
        open_gripper(sim, g_ap, steps=40)
    if not _follow_drive(sim, approach["drive_q"]):
        result["failure_reason"] = "APPROACH_TRACK_FAIL"
        result["failure_check"] = "drive"
        result["failure_target"] = _xyz(pre)
        result["ee_requested"] = result["failure_target"]
        log_state(sim, "fail_pregrasp", extra={"target": result["failure_target"], "check": result["failure_check"]})
        return Fail("approach", result["failure_reason"], "pick")
    result["pregrasp_reached"] = True
    log_state(sim, "003_pregrasp", extra={"target": _xyz(pre), "approach_gripper": result.get("approach_gripper"), "approach_roll": approach.get("roll")})

    if not queen_upright(sim.object_pose(tid)[1]):
        result["failure_reason"] = "APPROACH_COLLISION"
        result["failure_check"] = "queen_upright"
        result["failure_target"] = _xyz(pre)
        log_state(sim, "fail_pregrasp_knock")
        return Fail("approach", result["failure_reason"], "pick")

    result["pose_used_for_grasp"] = [float(plan_xy[0]), float(plan_xy[1]), float(np.asarray(queen_xyz)[2])]
    result["perception_error"] = [
        float((plan_xy[0] - actual[0]) * 1000.0),
        float((plan_xy[1] - actual[1]) * 1000.0),
    ]
    result["ee_requested"] = _xyz(grasp)
    desc = physical_descend(sim, grasp, approach["path_q"])
    # Guard tripped: a robot link touched a bystander on the way down.
    if desc.get("aborted"):
        result["descend_aborted"] = desc["aborted"]
        _follow_q_path(sim, approach["path_q"][::-1], 0.6)
        result["failure_reason"] = "APPROACH_COLLISION"
        result["failure_check"] = "descend_guard"
        result["failure_target"] = _xyz(grasp)
        log_state(sim, "fail_descend", extra={"target": _xyz(grasp), "aborted": desc["aborted"]})
        return Fail("approach", result["failure_reason"])
    result["descend"] = {k: v for k, v in desc.items() if k not in ("samples", "ik_jaw", "jaw_before_close")}
    result["ik_solved"] = bool(desc.get("ik_solved"))
    result["ik_residual_mm"] = desc.get("ik_residual_mm")
    result["ee_actual"] = desc.get("ee_actual")
    result["ee_err_mm"] = desc.get("ee_err_mm")
    result["approach_reached"] = bool(desc.get("approach_reached"))
    result["joint_limit_margin_rad"] = desc.get("joint_limit_margin_rad")
    result["pre_close_contacts"] = desc.get("pre_close_contacts", 0)
    result["pre_close_gap_mm"] = desc.get("pre_close_gap_mm")
    result["first_contact_jaw"] = desc.get("first_contact_jaw")
    result["ik_jaw"] = desc.get("ik_jaw")
    result["jaw_before_close"] = desc.get("jaw_before_close")
    if not desc.get("ik_solved") or not desc["ok"]:
        result["failure_reason"] = _descend_fail_reason(desc)
        result["failure_check"] = "physical_descend"
        result["failure_target"] = _xyz(grasp)
        log_state(sim, "fail_descend", extra={"target": _xyz(grasp), "ee_err_mm": desc.get("ee_err_mm")})
        return Fail("approach", result["failure_reason"])
    log_state(
        sim,
        "004_descend",
        extra={
            "target": _xyz(grasp),
            "ee_err_mm": round(desc["ee_err_mm"], 2),
            "pre_close_contacts": desc["pre_close_contacts"],
            "pre_close_gap_mm": round(desc["pre_close_gap_mm"], 2),
            "queen_xy_mm": round(desc["queen_xy_mm"], 2),
            "saturated": desc["saturated"],
        },
    )

    if not queen_upright(sim.object_pose(tid)[1]):
        result["failure_reason"] = "APPROACH_COLLISION"
        result["failure_check"] = "queen_upright"
        result["failure_target"] = _xyz(grasp)
        log_state(sim, "fail_descend_knock")
        return Fail("approach", result["failure_reason"], "pick")
    m.plan_xy = plan_xy
    m.grasp = grasp
    # The pinch must not yaw around the stem while the piece is held.
    m.hold = ("wrist_roll",)
    m.clutter = clutter


@register("approach", "vertical_column")
class VerticalColumn:
    """Collision-free vertical approach, re-look if the piece has no shape fit, pregrasp, descend to the grasp."""

    def plan(self, sim, pre, grasp, open_g, clutter, **kw) -> dict:
        """Collision-free pregrasp/roll/aperture for a grasp; also how unstack judges blockers."""
        return plan_approach(sim, pre, grasp, open_g, clutter, **kw)

    def run(self, m):
        return run(m, planner=self.plan)
