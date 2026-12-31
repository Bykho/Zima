"""Observe stage: where the piece is before the pick, and whether it is placed after."""

from __future__ import annotations

import numpy as np

from pickup import (
    _perceiving,
    _reach_observe,
    _xyz,
    piece_top_xyz,
    bowl_contains,
    grasp_acquired,
    locate_queen,
    log_state,
    object_on_board,
    queen_upright,
    verify_piece,
)
from squares import nest_xyz, square_to_world
import stages
from stages import register
from stages.types import Fail, Move

_IK_LOOK_CHECKS = {"pose_reaches", "solve_ik"}


def _record_look_fail(sim, result: dict, fallback) -> None:
    """Name the look check that failed and the target it tried. IK only if IK failed."""
    fail = getattr(sim, "_last_look_fail", None) or {}
    check = fail.get("check") or "_reach_observe"
    target = fail.get("target") or fallback
    result["failure_check"] = check
    result["failure_target"] = _xyz(target)
    result["ee_requested"] = result["failure_target"]
    result["failure_reason"] = "IK_NO_SOLUTION" if check in _IK_LOOK_CHECKS else "LOOK_FAIL"


def _placed(sim, cfg: dict, tid: str, source: str, dest: str, dest_xy, surface: float, off_board: bool, xy_tol: float) -> tuple[bool, float | None]:
    """Is the released piece where it should be, and how far off is it (mm)?

    The wrist camera judges when perceiving: with a look at the square, or a scan
    of the two squares if the arm cannot aim the camera at one so close to its base.
    """
    xyz, quat = sim.object_pose(tid)
    if off_board:
        return bool(bowl_contains(xyz, dest_xy)), None
    if _perceiving(sim):
        look = verify_piece(sim, cfg, tid, dest)
        if not look["looked"]:
            sim._moved_squares = {*(getattr(sim, "_moved_squares", None) or ()), source, dest}
            stages.resolve(cfg)["board_observe"].scan(sim, cfg)
        if tid not in sim.known:
            return False, None
        xyz, quat = sim.object_pose(tid)
        standing = bool(queen_upright(quat))
    else:
        standing = bool(queen_upright(quat, tilt_max=0.5) and object_on_board(sim, surface, object_id=tid))
    off = float(np.hypot(xyz[0] - dest_xy[0], xyz[1] - dest_xy[1]))
    return bool(standing and off <= xy_tol), round(off * 1000.0, 1)


def locate(m: Move):
    """Wrist look over the source; `queen_xyz` is the believed piece position."""
    sim, cfg, sc, result, tid, surface, source, use_vision, grasp_z = m.sim, m.cfg, m.sc, m.result, m.tid, m.surface, m.source, m.use_vision, m.grasp_z
    if sc.get("_from_nest"):
        # Nest is off the commanded square; do not hover the empty source.
        queen_xyz, _ = sim.object_pose(tid)
        nest_z = float(nest_xyz(cfg)[2])
        grasp_z = max(0.030, float(queen_xyz[2]) - surface + 0.022, nest_z - surface + 0.008)
        log_state(sim, "002_observe", extra={"from_nest": True, "target": _xyz(queen_xyz)})
    elif use_vision:
        prior = square_to_world(source, cfg, z=surface)
        top = piece_top_xyz(cfg, tid, source)
        look = _reach_observe(sim, cfg, top, tid)
        if look is None:
            _record_look_fail(sim, result, top)
            log_state(sim, "fail_observe", extra={"target": result["failure_target"], "check": result["failure_check"]})
            return Fail("observe", result["failure_reason"], "pick")
        log_state(sim, "002_observe", extra={"target": _xyz(look)})
        queen_xyz = locate_queen(sim, cfg, result, source)
        if queen_xyz is not None and result.get("top_in_frame") is False:
            result["failure_reason"] = "LOOK_FAIL"
            result["failure_check"] = "wrist_sees_point"
            result["failure_target"] = _xyz(top)
            log_state(sim, "fail_observe", extra={"target": _xyz(top), "check": "wrist_sees_point"})
            return Fail("observe", result["failure_reason"], "pick")
        if queen_xyz is None and tid not in sim.known:
            result["failure_reason"] = "PERCEPTION_FAIL"
            result["queen_detected"] = False
            result["failure_check"] = "locate_queen"
            result["failure_target"] = _xyz(prior)
            log_state(sim, "fail_observe", extra={"target": _xyz(prior), "seen": False, "check": "locate_queen"})
            return Fail("observe", result["failure_reason"])
        if queen_xyz is None:
            # Commanded square is already the prior. Empty cloud on rank 8
            # (b8c6 after g1f3) should not abort the move.
            queen_xyz = prior
            result["queen_detected"] = True
            result["perception_fallback"] = "square"
        else:
            result["queen_detected"] = True
    else:
        queen_xyz, _ = sim.object_pose(tid)
        observe = _reach_observe(sim, cfg, queen_xyz, tid)
        if observe is None:
            _record_look_fail(sim, result, queen_xyz)
            log_state(sim, "fail_observe", extra={"target": result["failure_target"], "check": result["failure_check"]})
            return Fail("observe", result["failure_reason"], "pick")
        log_state(sim, "002_observe", extra={"target": _xyz(observe)})
        queen_xyz, _ = sim.object_pose(tid)
    m.queen_xyz = queen_xyz
    m.grasp_z = grasp_z


def confirm(m: Move):
    """Placed? The robot's own check (wrist look at the destination), then the final phase log."""
    sim, cfg, result, tid, surface, dest, dest_xy, off_board, retreated, high = m.sim, m.cfg, m.result, m.tid, m.surface, m.dest, m.dest_xy, m.off_board, m.retreated, m.high
    still_held = bool(grasp_acquired(sim, tid) and float(sim.object_pose(tid)[0][2]) > surface + 0.012)
    placed, result["placed_off_mm"] = _placed(sim, cfg, tid, m.source, dest, dest_xy, surface, off_board, m.xy_tol)
    result["placement_success"] = placed and not still_held
    result["retreat_success"] = bool(retreated)
    if not retreated:
        result["ik_fail_phase"] = "010_final"
        log_state(sim, "fail_retreat", extra={"target": _xyz(high)})
    log_state(sim, "010_final")

    if not result["placement_success"]:
        result["failure_reason"] = "RELEASE_FAILURE" if still_held else "PLACEMENT_POSITION_ERROR"
        result["failure_check"] = "grasp_acquired" if still_held else "_placed"
        result["failure_target"] = _xyz(square_to_world(dest, cfg, z=surface))
        return Fail("confirm", result["failure_reason"], "place")


@register("board_observe", "wrist_scan")
class WristScan:
    """Whole-board wrist scan, classified and written into the belief (`perceive.perceive_board`)."""

    def scan(self, sim, cfg: dict, full: bool = False) -> dict:
        from perceive import perceive_board

        return perceive_board(sim, cfg, full=full)


@register("observe", "wrist_vision")
class WristVision:
    """Reach an observe pose over the source and estimate the piece XY from the wrist depth image."""

    def locate(self, m):
        return locate(m)

    def confirm(self, m):
        return confirm(m)
