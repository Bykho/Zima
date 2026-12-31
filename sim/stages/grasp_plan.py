"""Grasp-plan stage: grasp point, height and pregrasp for the piece."""

from __future__ import annotations

from mj import Sim
import pickup
from pickup import (
    _grasp_xy_for_roll,
    _xyz,
    find_pregrasp_pose,
    log_state,
)
from stages import register
from stages.types import Fail, Move


def _seeded_grasp_xy(sim: Sim, cfg: dict, piece_xy, geom: dict | None, z: float) -> list[float]:
    """Grasp EE XY from the pinch model at the current wrist roll."""
    del cfg
    return _grasp_xy_for_roll(sim, piece_xy, z, geom, None)


def plan(m: Move):
    """Grasp XY from the pinch model, pregrasp pose."""
    sim, cfg, result, surface, queen_xyz, grasp_z, geom, pre_z = m.sim, m.cfg, m.result, m.surface, m.queen_xyz, m.grasp_z, m.geom, m.pre_z
    # Looked up on the module: the perception_error suite wraps it to inject error.
    plan_xy = pickup.perceived_xy(sim, queen_xyz)
    grasp_xy = _seeded_grasp_xy(sim, cfg, plan_xy, geom, surface + grasp_z)
    pre = find_pregrasp_pose(sim, cfg, grasp_xy)
    if pre is None:
        result["failure_reason"] = "IK_NO_SOLUTION"
        result["ee_requested"] = _xyz([grasp_xy[0], grasp_xy[1], surface + pre_z])
        result["failure_check"] = "find_pregrasp_pose"
        result["failure_target"] = result["ee_requested"]
        log_state(sim, "fail_pregrasp", extra={"target": result["ee_requested"], "check": "find_pregrasp_pose"})
        return Fail("grasp_plan", result["failure_reason"], "pick")
    m.plan_xy = plan_xy
    m.grasp_xy = grasp_xy
    m.pre = pre


@register("grasp_plan", "piece_table")
class PieceTable:
    """Grasp point, height and pregrasp from the piece table plus the fixed-pad shift."""

    def plan(self, m):
        return plan(m)
