"""Keyboard helpers for sync.py run."""

from __future__ import annotations

from arm import JOINT_NAMES

SELECT_KEYS = {ord(str(i)): i - 1 for i in range(1, 7)}


def clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def nudge(
    targets: dict[str, float],
    limits: dict[str, tuple[float, float]],
    joint: str,
    delta: float,
) -> dict[str, float]:
    lo, hi = limits[joint]
    out = dict(targets)
    out[joint] = clamp(targets[joint] + delta, lo, hi)
    return out


def apply_key_event(
    targets: dict[str, float],
    limits: dict[str, tuple[float, float]],
    home: dict[str, float],
    *,
    selected: int,
    step: float,
    key: int,
    gripper_open: bool,
    above_board: dict[str, float] | None = None,
) -> tuple[dict[str, float], int, float, bool, bool]:
    """Returns (targets, selected, step, gripper_open, changed)."""
    changed = False
    if key in SELECT_KEYS:
        return targets, SELECT_KEYS[key], step, gripper_open, True
    if key in (ord("+"), ord("=")):
        return targets, selected, min(0.25, step * 1.5), gripper_open, True
    if key == ord("-"):
        return targets, selected, max(0.005, step / 1.5), gripper_open, True
    if key == ord("r"):
        return {n: home.get(n, 0.0) for n in JOINT_NAMES}, selected, step, home.get("gripper", 0.8) > 0.4, True
    if key == ord("b") and above_board:
        t = {n: above_board.get(n, home.get(n, 0.0)) for n in JOINT_NAMES}
        return t, selected, step, t.get("gripper", 0.8) > 0.4, True
    if key == ord("g"):
        gripper_open = not gripper_open
        t = dict(targets)
        t["gripper"] = 0.8 if gripper_open else 0.0
        return t, selected, step, gripper_open, True
    if key == ord("p"):
        from poses import save_pose

        name = f"saved_{int(targets['shoulder_pan']*100)}"
        save_pose(name, targets)
        return targets, selected, step, gripper_open, True
    return targets, selected, step, gripper_open, changed
