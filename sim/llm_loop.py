#!/usr/bin/env python3
"""Three chess pickups from the wrist camera, joint encoders, and gripper load.

The model sees a D405 color JPEG, a 6×8 depth grid from that image, the six
joint encoders, and gripper load. Those are the real arm's sensors. Piece
poses and every other simulator quantity stay out of the prompt. The real
wall is `open_robot(..., "real")`. One reply is six joint targets plus a
hold, or done.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sim"))

from mj import DEBUG_DIR, JOINT_NAMES, Sim, load_config
from robot import GRIP_LOAD_HELD, GroundTruthAccess, open_robot, world_of
from scenario import HIDE_XYZ, PIECE_BODIES
from squares import square_to_world

IMG_W = 160
IMG_H = 120
DEPTH_ROWS = 6
DEPTH_COLS = 8
DEPTH_FAR_M = 2.0
HOLD_MIN_S = 0.25
HOLD_MAX_S = 1.0
MAX_CALLS = 6
API_TIMEOUT_S = 180
LIFT_M = 0.03
EPISODES = (("queen", "d6"), ("pawn", "e7"), ("pawn", "f6"))
WEDGE_POS = np.array([0.0, -0.03526, 0.06326])
WEDGE_QUAT = np.array([0.0, 0.0, 0.623099, 0.782143])  # MuJoCo wxyz
OBS_KEYS = ("encoders_rad", "gripper_load", "depth_m")

SYSTEM = """You control a 6-joint arm one move at a time. Each turn you receive only what the real arm provides: a wrist-camera color image, a depth grid from that image, the six joint encoders, and the gripper load. You do not receive object coordinates.

Pick up the chess piece in the camera view and lift it clear of the board while the gripper is holding it.

Reply with one JSON object and no other text.
A move is {"joints": {"shoulder_pan": <rad>, "shoulder_lift": <rad>, "elbow_flex": <rad>, "wrist_flex": <rad>, "wrist_roll": <rad>, "gripper": <rad>}, "hold": <seconds>}.
hold is from 0.25 to 1.0. The position servos move toward those targets during the hold. Increasing the gripper joint opens the jaws; decreasing it closes them. gripper_load is signed actuator effort; a large negative value means the jaws are squeezing something.
The depth grid has 6 rows and 8 columns of median depth in meters. Row 0 is the top of the image and column 0 is the left. null means no return within 2 meters.
When the piece is in the gripper and clear of the board, reply {"done": true}.
"""


def _square_in(text: str, square: str) -> bool:
    return re.search(rf"(?i)(?<![a-z0-9]){re.escape(square)}(?![a-z0-9])", text) is not None


def assert_static_prompt() -> None:
    for _, square in EPISODES:
        if _square_in(SYSTEM, square):
            raise RuntimeError("static prompt names a spawn square")


def depth_grid(depth: np.ndarray) -> list:
    """Median meters per cell. null when the cell has no return within 2 m."""
    image = np.asarray(depth, dtype=np.float64)
    height, width = image.shape
    grid = []
    for row in range(DEPTH_ROWS):
        y0, y1 = row * height // DEPTH_ROWS, (row + 1) * height // DEPTH_ROWS
        cells = []
        for col in range(DEPTH_COLS):
            x0, x1 = col * width // DEPTH_COLS, (col + 1) * width // DEPTH_COLS
            finite = image[y0:y1, x0:x1]
            finite = finite[np.isfinite(finite)]
            if finite.size == 0:
                cells.append(None)
                continue
            med = float(np.median(finite))
            cells.append(None if med <= 0.0 or med > DEPTH_FAR_M else round(med, 4))
        grid.append(cells)
    return grid


def jpeg_b64(rgb: np.ndarray) -> str:
    import cv2

    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 80])
    if not ok:
        raise RuntimeError("jpeg encode failed")
    return base64.b64encode(buf.tobytes()).decode("ascii")


def observe(sim) -> dict:
    """Color, depth, encoders, gripper load. No piece pose and no other sim state."""
    rgb = sim.render("wrist_cam", IMG_W, IMG_H)
    depth = sim.render_depth("wrist_cam", IMG_W, IMG_H)
    q = sim.qpos()
    load = float(sim.actuator_forces()[sim._act["gripper"]])
    return {
        "jpeg_b64": jpeg_b64(rgb),
        "encoders_rad": {name: round(float(q[name]), 4) for name in JOINT_NAMES},
        "gripper_load": round(load, 4),
        "depth_m": depth_grid(depth),
    }


def observation_text(obs: dict, square: str, spawn) -> str:
    payload = {key: obs[key] for key in OBS_KEYS}
    if set(payload) != set(OBS_KEYS):
        raise RuntimeError("observation has extra fields")
    if list(payload["encoders_rad"]) != list(JOINT_NAMES):
        raise RuntimeError("encoders are not the six arm joints")
    grid = payload["depth_m"]
    if len(grid) != DEPTH_ROWS or any(len(row) != DEPTH_COLS for row in grid):
        raise RuntimeError("depth grid is not 6 by 8")
    text = json.dumps(payload)
    if _square_in(text, square):
        raise RuntimeError("prompt names the spawn square")
    x, y, z = (float(v) for v in spawn)
    for prec in (2, 3, 4):
        bits = [f"{v:.{prec}f}" for v in (x, y, z)]
        if ", ".join(bits) in text or " ".join(bits) in text:
            raise RuntimeError("prompt contains a piece coordinate")
    return text


def camera_mount_ok(sim) -> tuple[bool, str]:
    import mujoco

    bid = mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_BODY, "camera_mount")
    pos = np.asarray(sim.model.body_pos[bid], dtype=np.float64)
    quat = np.asarray(sim.model.body_quat[bid], dtype=np.float64)
    ok = np.allclose(pos, WEDGE_POS, atol=1e-5) and np.allclose(quat, WEDGE_QUAT, atol=1e-5)
    detail = f"pos {np.round(pos, 5).tolist()} quat {np.round(quat, 6).tolist()}"
    return bool(ok), detail


def vertical_seed(cfg: dict) -> dict:
    pose = cfg["poses"]["vertical_seed"]
    return {name: float(pose[name]) for name in JOINT_NAMES}


def open_episode(body: str, square: str):
    cfg = load_config()
    world = Sim(cfg=cfg)
    surface = float(cfg["sim"]["board"]["surface_z"])
    for name in PIECE_BODIES:
        if name != body:
            world.place_object(name, HIDE_XYZ)
    spawn = square_to_world(square, cfg, z=surface)
    if not world.place_object(body, spawn):
        raise RuntimeError(f"scene has no {body}")
    world.pose_arm_for_setup(vertical_seed(cfg))
    world.step(max(1, int(round(0.2 / world.dt))))
    robot = open_robot(world, "real")
    try:
        robot.object_pose(body)
    except GroundTruthAccess:
        pass
    else:
        raise RuntimeError("real wall returned a piece pose")
    z0 = float(world_of(robot).object_pose(body)[0][2])
    return robot, z0, spawn


def clip_joints(sim, joints: dict) -> dict:
    current = sim.qpos()
    command = {}
    for name in JOINT_NAMES:
        raw = joints.get(name, current[name])
        lo, hi = sim.model.actuator_ctrlrange[sim._act[name]]
        command[name] = float(np.clip(float(raw), float(lo), float(hi)))
    return command


def apply_action(sim, action: dict) -> float:
    joints = action.get("joints")
    if not isinstance(joints, dict):
        raise ValueError("joints")
    hold = float(action.get("hold", 0.5))
    if not np.isfinite(hold):
        hold = 0.5
    hold = float(np.clip(hold, HOLD_MIN_S, HOLD_MAX_S))
    sim.set_ctrl(clip_joints(sim, joints))
    sim.step(max(1, int(round(hold / sim.dt))))
    return hold


def parse_action(text: str) -> dict:
    raw = text.strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?\s*", "", raw)
        raw = re.sub(r"\s*```$", "", raw)
    try:
        obj = json.loads(raw)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", raw, re.S)
        if match is None:
            raise ValueError("no json")
        obj = json.loads(match.group(0))
    if not isinstance(obj, dict):
        raise ValueError("not an object")
    return obj


def scrub(text: str) -> str:
    return re.sub(r"sk-[A-Za-z0-9_\-]+", "sk-…", text)


def chat_url() -> str:
    base = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
    if base.endswith("/chat/completions"):
        return base
    return base + "/chat/completions"


def chat(user_text: str, image_b64: str) -> str:
    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        raise RuntimeError("OPENAI_API_KEY is missing")
    body = {
        "model": os.environ.get("OPENAI_MODEL", "gpt-6.3-astra"),
        "max_completion_tokens": 4096,
        "messages": [
            {"role": "system", "content": SYSTEM},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": user_text},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"}},
                ],
            },
        ],
    }
    req = urllib.request.Request(
        chat_url(),
        data=json.dumps(body).encode(),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=API_TIMEOUT_S) as resp:
            data = json.load(resp)
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")[:500]
        raise RuntimeError(f"HTTP {exc.code}: {scrub(detail)}") from None
    message = data["choices"][0]["message"]
    content = message.get("content") or ""
    if not content and message.get("refusal"):
        raise RuntimeError(f"model refusal: {scrub(str(message.get('refusal')))[:300]}")
    return content


def judge(sim, body: str, z0: float) -> tuple[float, float, bool]:
    """After the model has stopped. Not written back into the prompt."""
    z = float(world_of(sim).object_pose(body)[0][2])
    lift = z - z0
    load = float(sim.actuator_forces()[sim._act["gripper"]])
    return lift, load, lift >= LIFT_M and load < -GRIP_LOAD_HELD


def _why(ok: bool, said_done: bool, calls: int, error: str | None, lift: float, load: float) -> str:
    if error and not said_done and calls <= 1:
        return error
    parts = ["model said done" if said_done else f"stopped after {calls} calls"]
    parts.append(f"lift {lift * 100:.1f} cm")
    parts.append(f"gripper load {load:.3f}")
    if ok:
        parts.append("lifted and held")
    elif lift < LIFT_M and not load < -GRIP_LOAD_HELD:
        parts.append("not lifted and not holding")
    elif lift < LIFT_M:
        parts.append("lift under 3 cm")
    else:
        parts.append("gripper not holding")
    if error:
        parts.append(error)
    return "; ".join(parts)


def run_episode(body: str, square: str) -> dict:
    label = f"{body}_{square}"
    t0 = time.perf_counter()
    sim, z0, spawn = open_episode(body, square)
    said_done = False
    calls = 0
    error = None
    sim_s = 0.0
    frames = DEBUG_DIR / "llm_loop" / label
    frames.mkdir(parents=True, exist_ok=True)
    try:
        for k in range(MAX_CALLS):
            obs = observe(sim)
            text = observation_text(obs, square, spawn)
            (frames / f"{k:02d}.jpg").write_bytes(base64.b64decode(obs["jpeg_b64"]))
            calls += 1
            try:
                reply = chat(text, obs["jpeg_b64"])
            except Exception as exc:  # noqa: BLE001 — the episode result is the failure
                error = scrub(str(exc))
                print(f"{label} call {calls} error {error}", flush=True)
                break
            try:
                action = parse_action(reply)
            except (ValueError, json.JSONDecodeError):
                print(f"{label} call {calls} unreadable reply", flush=True)
                continue
            if action.get("done") is True:
                said_done = True
                print(f"{label} call {calls} done", flush=True)
                break
            try:
                hold = apply_action(sim, action)
            except (TypeError, ValueError):
                print(f"{label} call {calls} invalid joints", flush=True)
                continue
            sim_s += hold
            print(f"{label} call {calls} hold {hold:.2f}s", flush=True)
        lift, load, ok = judge(sim, body, z0)
    finally:
        sim.close()
    wall = round(time.perf_counter() - t0, 1)
    row = {
        "episode": label,
        "done": bool(ok),
        "why": _why(ok, said_done, calls, error, lift, load),
        "time_s": wall,
        "sim_s": round(sim_s, 2),
        "calls": calls,
        "said_done": said_done,
        "lift_cm": round(lift * 100, 2),
        "gripper_load": round(load, 4),
    }
    print(json.dumps(row), flush=True)
    return row


def finite_depths(grid: list) -> list[float]:
    return [float(v) for row in grid for v in row if v is not None]


def check() -> int:
    assert_static_prompt()
    cfg = load_config()
    world = Sim(cfg=cfg)
    ok, detail = camera_mount_ok(world)
    print(f"wedge {'ok' if ok else 'MISMATCH'} {detail}")
    world.close()
    if not ok:
        return 1
    failed = False
    for body, square in EPISODES:
        sim, _z0, spawn = open_episode(body, square)
        try:
            obs = observe(sim)
            text = observation_text(obs, square, spawn)
            payload = json.loads(text)
            depths = finite_depths(payload["depth_m"])
            span = f"{min(depths):.3f}..{max(depths):.3f} m" if depths else "empty"
            print(
                f"{body}_{square} keys={list(payload)} encoders={len(payload['encoders_rad'])} "
                f"depth_cells={len(depths)}/{DEPTH_ROWS * DEPTH_COLS} {span} load={payload['gripper_load']}"
            )
        except Exception as exc:  # noqa: BLE001 — the check reports the failure
            print(f"{body}_{square} CHECK FAILED {exc}")
            failed = True
        finally:
            sim.close()
    return 1 if failed else 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="wiring only; no model call")
    args = parser.parse_args()
    if args.check:
        return check()
    if not os.environ.get("OPENAI_API_KEY"):
        print("OPENAI_API_KEY is missing")
        return 2
    assert_static_prompt()
    out = DEBUG_DIR / "llm_loop" / "results.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for body, square in EPISODES:
        rows.append(run_episode(body, square))
        out.write_text(json.dumps(rows, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
