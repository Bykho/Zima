#!/usr/bin/env python3
"""Persistent code session for one chess pickup.

The model writes Python in one session and calls tools: wrist color, depth,
a pixel unprojected from that depth, six encoders, gripper load, and a
guarded gripper-frame move. Before any physical move it has to compile an
approach, close, and lift and read that path back. A gripper that misses
the planned pose by more than 10 mm stops; the camera comes back and the
session continues. Piece poses are not in the session. No grasp macro.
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

from ik import EE_SITE, solve_ik
from mj import DEBUG_DIR, JOINT_NAMES, Sim, load_config
from rgbd import K_from_fovy
from robot import GRIP_LOAD_HELD, GroundTruthAccess, open_robot, world_of
from scenario import HIDE_XYZ, PIECE_BODIES
from sensor import _mujoco_cv_extrinsics
from squares import square_to_world

IMG_W = 160
IMG_H = 120
DEPTH_ROWS = 6
DEPTH_COLS = 8
DEPTH_FAR_M = 2.0
MISS_M = 0.010
STEP_M = 0.015
MAX_SEGMENTS = 8
MAX_CALLS = 60
API_TIMEOUT_S = 180
LIFT_M = 0.03
EPISODES = (("queen", "d6"), ("pawn", "e7"), ("pawn", "f6"))
WEDGE_POS = np.array([0.0, -0.03526, 0.06326])
WEDGE_QUAT = np.array([0.0, 0.0, 0.623099, 0.782143])
STAGES = ("approach", "close", "lift")

SYSTEM = """You control one robot arm by Python. The session is persistent: names you assign are still there on the next turn. Reply with one python block and no other text.

Tools, and nothing else about the scene:
- image() attaches the wrist color image. It returns width and height.
- depth() returns a 6 by 8 grid of median depth in meters. Row 0 is the top of the image, column 0 is the left. null means no return within 2 meters.
- pixel(u, v) turns that pixel of the same depth image into a 3D point in meters. u is the column, v is the row. The point is a camera measurement.
- encoders() returns the six joint angles in radians.
- load() returns gripper actuator load. A large negative value means the jaws are squeezing.
- preview(approach, close, lift) compiles those three gripper poses and prints the path. The arm does not move. Each pose is {"xyz": [x, y, z], "gripper": radians}. xyz is the gripper frame in the same frame pixel() uses. Increasing the gripper joint opens the jaws.
- move_gripper(x, y, z, gripper) moves the gripper frame toward that pose. The turn then stops so you get the camera. The receipt is distance moved, stop reason, jaw opening, and load.
- done() ends the session when the task in the user message is finished.

The first physical move is refused until preview has shown the approach, close, and lift. If the gripper misses a planned pose by more than 10 mm, that move stops and the camera comes back. Write a new preview and continue.
"""

PICKUP_TASK = (
    "Pick up the chess piece in the wrist view and lift it clear of the board while the gripper is holding it. "
    "Call done() when it is held clear."
)

MOVE_TASK = """Play this chess move and no other: {src} to {dst}.

The piece standing on {src} is the one to move. {dst} is the square it must stand on when you finish. Measure both with pixel() before you grasp, and keep those points. If a square is not in the wrist view, preview a viewpoint with the jaw open and move there, then measure again.

Set the piece down upright on the destination, base on the board, within about a centimeter of the square center, and back the gripper off so it is not touching that piece. Do not move any other piece. Grasp with a preview of approach, close, and lift. The piece does not sit on the gripper frame. After it is held, measure the piece and the destination again and shift the gripper so the piece, not the gripper frame, is over the square center. Preview that set-down before you carry it: approach above the square with the jaw still closed, lower until the piece base is on the board with the jaw closed, then open the jaw only enough to let go. A full swing of the jaw hits a neighbor. Measure once more. If the piece is still off the center, grasp it and set it down again. Back off and call done() once it is standing and the gripper has left it.
"""


class Pause(Exception):
    """Return the camera and receipt to the model. The session stays open."""


class Done(Exception):
    """The model ended the session."""


def _square_in(text: str, square: str) -> bool:
    return re.search(rf"(?i)(?<![a-z0-9]){re.escape(square)}(?![a-z0-9])", text) is not None


def assert_static_prompt() -> None:
    for _, square in EPISODES:
        if _square_in(SYSTEM, square):
            raise RuntimeError("static prompt names a spawn square")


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
        raise RuntimeError(f"scene has no body {body}")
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
    return robot, z0


def depth_grid(depth: np.ndarray) -> list:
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


def _r(values, nd=4) -> list:
    return [round(float(v), nd) for v in values]


def ee_xyz(sim) -> np.ndarray:
    pos, _ = world_of(sim).site_pose(EE_SITE)
    return np.asarray(pos, dtype=np.float64)


def jaw_opening(sim) -> float:
    return float(world_of(sim).jaw_gap())


def gripper_load(sim) -> float:
    return float(sim.actuator_forces()[sim._act["gripper"]])


def encoders(sim) -> dict:
    q = sim.qpos()
    return {name: round(float(q[name]), 4) for name in JOINT_NAMES}


def clip_joints(sim, joints: dict) -> dict:
    current = sim.qpos()
    command = {}
    for name in JOINT_NAMES:
        raw = joints.get(name, current[name])
        lo, hi = sim.model.actuator_ctrlrange[sim._act[name]]
        command[name] = float(np.clip(float(raw), float(lo), float(hi)))
    return command


def _segment_miss(point, start, end) -> float:
    start = np.asarray(start, dtype=np.float64)
    end = np.asarray(end, dtype=np.float64)
    point = np.asarray(point, dtype=np.float64)
    span = end - start
    length = float(np.linalg.norm(span))
    if length < 1e-9:
        return float(np.linalg.norm(point - end))
    along = float(np.clip(np.dot(point - start, span) / (length * length), 0.0, 1.0))
    return float(np.linalg.norm(point - (start + along * span)))


def _restore(sim, qpos: dict, ctrl: np.ndarray) -> None:
    sim.set_qpos(qpos, hold=False)
    sim.data.ctrl[:] = ctrl


def solve_joints(sim, target) -> tuple[bool, dict | None, np.ndarray | None]:
    """IK on the belief. Restores encoders and servo targets. Does not step."""
    saved_q = sim.qpos()
    saved_ctrl = np.array(sim.data.ctrl, dtype=float, copy=True)
    ok = bool(solve_ik(sim, np.asarray(target, dtype=np.float64), ori_weight=0.0))
    goal = sim.qpos() if ok else None
    pred = sim.site_pose(EE_SITE)[0].copy() if ok else None
    _restore(sim, saved_q, saved_ctrl)
    return ok, goal, pred


def servo(sim, goal_q: dict, planned_a, planned_b) -> tuple[str, float]:
    """Track goal joints. Stop when the gripper frame leaves the segment by 10 mm."""
    start = sim.qpos()
    dist = float(np.linalg.norm(np.asarray(planned_b) - np.asarray(planned_a)))
    duration = float(np.clip(dist / 0.04, 0.35, 1.2))
    n = max(1, int(round(duration / sim.dt)))
    goal = clip_joints(sim, goal_q)
    for i in range(n):
        u = (i + 1) / n
        smooth = u * u * (3.0 - 2.0 * u)
        cmd = {name: start[name] + (goal[name] - start[name]) * smooth for name in JOINT_NAMES}
        sim.set_ctrl(cmd)
        sim.step()
        miss = _segment_miss(ee_xyz(sim), planned_a, planned_b)
        if miss > MISS_M:
            sim.hold(sim.qpos())
            return "diverged", miss
    sim.hold(goal)
    sim.step(max(1, int(round(0.12 / sim.dt))))
    miss = float(np.linalg.norm(ee_xyz(sim) - np.asarray(planned_b, dtype=np.float64)))
    if miss > MISS_M:
        return "diverged", miss
    return "reached", miss


def _pose(raw) -> tuple[np.ndarray, float]:
    if not isinstance(raw, dict) or "xyz" not in raw or "gripper" not in raw:
        raise ValueError("pose needs xyz and gripper")
    xyz = np.asarray(raw["xyz"], dtype=np.float64).reshape(3)
    if not np.all(np.isfinite(xyz)):
        raise ValueError("xyz is not finite")
    gripper = float(raw["gripper"])
    if not np.isfinite(gripper):
        raise ValueError("gripper is not finite")
    return xyz, gripper


class Session:
    def __init__(self, sim):
        self.sim = sim
        self.lines: list[str] = []
        self.preview_shown = False
        self.plan: list[dict] = []
        self.stage = {name: "not_started" for name in STAGES}
        self.moves: list[dict] = []
        self.model_done = False
        self.physical = False
        self.jpeg = ""
        self.ns = {"__builtins__": self._builtins()}
        self.ns.update(
            image=self.tool_image,
            depth=self.tool_depth,
            pixel=self.tool_pixel,
            encoders=self.tool_encoders,
            load=self.tool_load,
            preview=self.tool_preview,
            move_gripper=self.tool_move,
            done=self.tool_done,
        )

    def _builtins(self):
        safe = {
            "abs": abs,
            "min": min,
            "max": max,
            "round": round,
            "len": len,
            "range": range,
            "float": float,
            "int": int,
            "str": str,
            "bool": bool,
            "list": list,
            "dict": dict,
            "tuple": tuple,
            "sum": sum,
            "enumerate": enumerate,
            "zip": zip,
            "sorted": sorted,
            "reversed": reversed,
            "print": self._print,
            "True": True,
            "False": False,
            "None": None,
        }
        return safe

    def _print(self, *args) -> None:
        self.lines.append(" ".join(str(a) for a in args))

    def say(self, text: str) -> None:
        self.lines.append(text)

    def capture(self) -> tuple[np.ndarray, np.ndarray]:
        rgb = self.sim.render("wrist_cam", IMG_W, IMG_H)
        depth = self.sim.render_depth("wrist_cam", IMG_W, IMG_H)
        self.jpeg = jpeg_b64(rgb)
        return rgb, np.asarray(depth, dtype=np.float64)

    def tool_image(self) -> dict:
        self.capture()
        out = {"width": IMG_W, "height": IMG_H}
        self.say(f"image {out}")
        return out

    def tool_depth(self) -> list:
        _, depth = self.capture()
        grid = depth_grid(depth)
        self.say("depth " + json.dumps(grid))
        return grid

    def tool_pixel(self, u, v) -> dict:
        _, depth = self.capture()
        col = int(round(float(u)))
        row = int(round(float(v)))
        if col < 0 or row < 0 or col >= IMG_W or row >= IMG_H:
            out = {"xyz": None, "reason": "pixel outside the image"}
            self.say("pixel " + json.dumps(out))
            return out
        z = float(depth[row, col])
        if not np.isfinite(z) or z <= 0.0 or z > DEPTH_FAR_M:
            out = {"xyz": None, "reason": "no depth at that pixel"}
            self.say("pixel " + json.dumps(out))
            return out
        arm = world_of(self.sim)
        import mujoco

        cid = mujoco.mj_name2id(arm.model, mujoco.mjtObj.mjOBJ_CAMERA, "wrist_cam")
        K = K_from_fovy(IMG_W, IMG_H, float(arm.model.cam_fovy[cid]))
        R, t = _mujoco_cv_extrinsics(arm, "wrist_cam")
        fx, fy = float(K[0, 0]), float(K[1, 1])
        cx, cy = float(K[0, 2]), float(K[1, 2])
        cam = np.array([(col - cx) * z / fx, (row - cy) * z / fy, z], dtype=np.float64)
        world = R @ cam + t
        out = {"xyz": _r(world), "depth_m": round(z, 4)}
        self.say("pixel " + json.dumps(out))
        return out

    def tool_encoders(self) -> dict:
        out = encoders(self.sim)
        self.say("encoders " + json.dumps(out))
        return out

    def tool_load(self) -> float:
        value = round(gripper_load(self.sim), 4)
        self.say(f"load {value}")
        return value

    def tool_done(self) -> None:
        self.say("done")
        raise Done()

    def tool_preview(self, approach, close, lift) -> dict:
        named = (("approach", approach), ("close", close), ("lift", lift))
        poses = []
        for name, raw in named:
            xyz, gripper = _pose(raw)
            poses.append((name, xyz, gripper))
        saved_q = self.sim.qpos()
        saved_ctrl = np.array(self.sim.data.ctrl, dtype=float, copy=True)
        cursor = dict(saved_q)
        plan = []
        shown = ["preview. the arm has not moved."]
        try:
            for name, target, gripper in poses:
                self.sim.set_qpos(cursor, hold=False)
                origin = self.sim.site_pose(EE_SITE)[0].copy()
                dist = float(np.linalg.norm(target - origin))
                count = max(1, int(np.ceil(dist / STEP_M)))
                for i in range(1, count + 1):
                    wp = origin + (target - origin) * (i / count)
                    self.sim.set_qpos(cursor, hold=False)
                    ok, goal, pred = solve_joints(self.sim, wp)
                    final = i == count
                    if ok and final:
                        goal = dict(goal)
                        goal["gripper"] = gripper
                    item = {
                        "stage": name,
                        "xyz": _r(wp),
                        "gripper": round(gripper if final else float(cursor["gripper"]), 4),
                        "final": final,
                        "ik": "ok" if ok else "ik_failed",
                        "predicted": None if pred is None else _r(pred),
                    }
                    if ok:
                        miss = float(np.linalg.norm(pred - wp))
                        item["predicted_miss_mm"] = round(miss * 1000.0, 1)
                        cursor = dict(goal)
                    plan.append(item)
                    shown.append(
                        f"{name} {'end' if final else 'via'} xyz {item['xyz']} gripper {item['gripper']} "
                        f"{item['ik']} predicted {item['predicted']}"
                    )
                    if not ok:
                        break
        finally:
            _restore(self.sim, saved_q, saved_ctrl)
        self.plan = plan
        self.preview_shown = True
        text = "\n".join(shown)
        self.say(text)
        raise Pause()

    def _match_stage(self, xyz: np.ndarray, reason: str) -> None:
        for item in self.plan:
            if not item["final"] or item["ik"] != "ok":
                continue
            if float(np.linalg.norm(np.asarray(item["xyz"]) - xyz)) <= MISS_M:
                if reason == "reached":
                    self.stage[item["stage"]] = "reached"
                elif self.stage[item["stage"]] != "reached":
                    self.stage[item["stage"]] = reason

    def tool_move(self, x, y, z, gripper) -> dict:
        target = np.array([float(x), float(y), float(z)], dtype=np.float64)
        grip = float(gripper)
        if not self.preview_shown:
            receipt = self._receipt(0.0, "no_preview", "the approach, close, and lift have not been shown")
            self.moves.append(receipt)
            self.say("move " + json.dumps(receipt))
            raise Pause()
        if not np.all(np.isfinite(target)) or not np.isfinite(grip):
            receipt = self._receipt(0.0, "bad_pose", "pose is not finite")
            self.moves.append(receipt)
            self.say("move " + json.dumps(receipt))
            raise Pause()
        start = ee_xyz(self.sim)
        reason = "reached"
        note = ""
        segments = 0
        while True:
            here = ee_xyz(self.sim)
            delta = target - here
            dist = float(np.linalg.norm(delta))
            if dist <= MISS_M:
                break
            if segments >= MAX_SEGMENTS:
                reason = "partial"
                note = f"still {dist * 1000:.0f} mm from the planned pose"
                break
            step = min(STEP_M, dist)
            wp = here + delta / dist * step
            ok, goal, pred = solve_joints(self.sim, wp)
            if not ok or goal is None:
                reason = "ik_failed"
                note = "inverse kinematics did not reach the next point"
                break
            if float(np.linalg.norm(pred - wp)) > MISS_M:
                reason = "ik_failed"
                note = "the solved pose misses the waypoint by more than 10 mm"
                break
            goal = dict(goal)
            goal["gripper"] = grip if dist <= STEP_M + 1e-9 else self.sim.qpos()["gripper"]
            seg_reason, _miss = servo(self.sim, goal, here, wp)
            segments += 1
            self.physical = True
            if seg_reason != "reached":
                reason = "diverged"
                note = "gripper left the planned segment by more than 10 mm"
                break
        if reason == "reached":
            here = ee_xyz(self.sim)
            held = dict(self.sim.qpos())
            held["gripper"] = grip
            seg_reason, miss = servo(self.sim, held, here, here)
            self.physical = True
            if seg_reason != "reached" or miss > MISS_M:
                reason = "diverged"
                note = "closing the jaw moved the gripper more than 10 mm"
            else:
                final_miss = float(np.linalg.norm(ee_xyz(self.sim) - target))
                if final_miss > MISS_M:
                    reason = "diverged"
                    note = f"gripper is {final_miss * 1000:.1f} mm from the planned pose"
        elif reason == "partial":
            pass
        travelled = float(np.linalg.norm(ee_xyz(self.sim) - start))
        receipt = self._receipt(travelled, reason, note, planned=_r(target), gripper=round(grip, 4))
        self._match_stage(target, "reached" if reason == "reached" else reason)
        self.moves.append(receipt)
        self.say("move " + json.dumps(receipt))
        raise Pause()

    def _receipt(self, distance: float, reason: str, note: str = "", planned=None, gripper=None) -> dict:
        out = {
            "distance_m": round(float(distance), 4),
            "stop": reason,
            "jaw_m": round(jaw_opening(self.sim), 4),
            "load": round(gripper_load(self.sim), 4),
            "encoders_rad": encoders(self.sim),
        }
        if planned is not None:
            out["planned_xyz"] = planned
        if gripper is not None:
            out["gripper_cmd"] = gripper
        if note:
            out["note"] = note
        return out

    def run(self, code: str) -> str:
        self.lines = []
        banned = ("import ", "open(", "exec(", "eval(", "object_pose", "__", "subprocess", "breakpoint(")
        if any(token in code for token in banned):
            self.say("refused: the script asks for something outside the tools")
            return "\n".join(self.lines)
        count = [0]

        def trace(frame, event, arg):
            if frame.f_code.co_filename == "<session>" and event == "line":
                count[0] += 1
                if count[0] > 8000:
                    raise RuntimeError("script too long")
            return trace

        self.ns["__builtins__"]["print"] = self._print
        try:
            sys.settrace(trace)
            exec(compile(code, "<session>", "exec"), self.ns, self.ns)
        except Pause:
            pass
        except Done:
            self.model_done = True
        except Exception as exc:
            self.say(f"error: {type(exc).__name__}: {exc}")
        finally:
            sys.settrace(None)
        if not self.lines:
            self.say("(no tool was called)")
        return "\n".join(self.lines)


def extract_code(text: str) -> str:
    blocks = re.findall(r"```(?:python)?\s*(.*?)```", text, flags=re.S)
    if blocks:
        return "\n".join(blocks).strip()
    return text.strip()


def scrub(text: str) -> str:
    return re.sub(r"sk-[A-Za-z0-9_\-]+", "sk-…", text)


def chat_url() -> str:
    base = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
    if base.endswith("/chat/completions"):
        return base
    return base + "/chat/completions"


def for_api(messages: list) -> list:
    """Keep every receipt and the latest wrist image. Earlier frames are already in the session."""
    last_user = max(i for i, message in enumerate(messages) if message["role"] == "user")
    packed = []
    for i, message in enumerate(messages):
        content = message["content"]
        if i != last_user and isinstance(content, list):
            text = "\n".join(part["text"] for part in content if part.get("type") == "text")
            packed.append({"role": message["role"], "content": text})
        else:
            packed.append(message)
    return packed


def chat(messages: list) -> str:
    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        raise RuntimeError("OPENAI_API_KEY is missing")
    body = {
        "model": os.environ.get("OPENAI_MODEL", "gpt-6.3-astra"),
        "max_completion_tokens": 8000,
        "messages": messages,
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
    z = float(world_of(sim).object_pose(body)[0][2])
    lift = z - z0
    load = gripper_load(sim)
    return lift, load, lift >= LIFT_M and load < -GRIP_LOAD_HELD


def opening_text(session: Session, task: str) -> str:
    grid = session.tool_depth()
    q = session.tool_encoders()
    load = session.tool_load()
    session.lines.clear()
    return (
        task.strip()
        + "\n\nWrist color image attached, "
        f"{IMG_W} by {IMG_H}.\n"
        f"encoders {json.dumps(q)}\n"
        f"load {load}\n"
        f"depth {json.dumps(grid)}\n"
        "No preview yet. The arm has not moved. Write Python."
    )


def converse(sim, task: str, log_path: Path, frame_dir: Path, label: str) -> dict:
    frame_dir.mkdir(parents=True, exist_ok=True)
    log_path.write_text("")
    session = Session(sim)
    t0 = time.perf_counter()
    messages = [
        {"role": "system", "content": SYSTEM},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": opening_text(session, task)},
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{session.jpeg}"}},
            ],
        },
    ]
    error = None
    calls = 0
    for k in range(MAX_CALLS):
        calls = k + 1
        try:
            reply = chat(for_api(messages))
        except Exception as exc:  # noqa: BLE001 — the episode result is the failure
            error = scrub(str(exc))
            print(f"{label} call {calls} error {error}", flush=True)
            break
        code = extract_code(reply)
        receipt = session.run(code)
        session.capture()
        (frame_dir / f"{k:02d}.jpg").write_bytes(base64.b64decode(session.jpeg))
        record = {"call": calls, "code": code, "receipt": receipt, "stages": dict(session.stage)}
        with log_path.open("a") as handle:
            handle.write(json.dumps(record) + "\n")
        print(f"{label} call {calls} stages {session.stage} physical {session.physical}", flush=True)
        print(receipt, flush=True)
        messages.append({"role": "assistant", "content": reply})
        messages.append(
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": receipt},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{session.jpeg}"}},
                ],
            }
        )
        if session.model_done:
            break
    if session.model_done:
        why = "model called done"
    elif error:
        why = error
    elif calls >= MAX_CALLS:
        why = f"stopped after {calls} calls"
    else:
        why = "stopped"
    return {
        "session": session,
        "calls": calls,
        "why": why,
        "time_s": round(time.perf_counter() - t0, 1),
    }


def run_episode(body: str, square: str) -> dict:
    assert_static_prompt()
    label = f"{body}_{square}"
    log_path = DEBUG_DIR / "llm_loop" / f"{label}_code.log"
    frame_dir = DEBUG_DIR / "llm_loop" / f"{label}_code"
    sim, z0 = open_episode(body, square)
    try:
        turn = converse(sim, PICKUP_TASK, log_path, frame_dir, label)
        lift, load, ok = judge(sim, body, z0)
    finally:
        sim.close()
    session = turn["session"]
    row = {
        "episode": label,
        "done": bool(ok),
        "why": turn["why"],
        "time_s": turn["time_s"],
        "calls": turn["calls"],
        "preview": session.preview_shown,
        "stages": session.stage,
        "moves": session.moves,
        "physical": session.physical,
        "lift_cm": round(lift * 100.0, 2),
        "gripper_load": round(load, 4),
    }
    out = DEBUG_DIR / "llm_loop" / f"{label}_code.json"
    out.write_text(json.dumps(row, indent=2))
    print(json.dumps(row, indent=2), flush=True)
    return row


def open_board():
    from pickup import FULL_BOARD_XML

    cfg = load_config()
    world = Sim(xml_path=FULL_BOARD_XML, cfg=cfg)
    ok, detail = camera_mount_ok(world)
    if not ok:
        world.close()
        raise RuntimeError(f"wedge camera mismatch {detail}")
    world.pose_arm_for_setup(vertical_seed(cfg))
    world.step(max(1, int(round(0.2 / world.dt))))
    robot = open_robot(world, "real")
    try:
        robot.object_pose("pawn_e2")
    except GroundTruthAccess:
        pass
    else:
        robot.close()
        raise RuntimeError("real wall returned a piece pose")
    return robot, cfg


def score_uci(sim, cfg, occ: dict, snap: dict, uci: str) -> dict:
    from evaluate_move import score_board_move

    src, dst = uci[:2], uci[2:]
    scored = score_board_move(world_of(sim), cfg, snap, occ.get(src), occ.get(dst), dst)
    final = scored.get("mover_final") or {}
    return {
        "move": uci,
        "placed": bool(scored["ok"]),
        "error_mm": final.get("off_dest_mm"),
        "z_mm": final.get("z_mm"),
        "tilt_deg": final.get("tilt"),
        "at_rest": final.get("at_rest"),
        "robot_contact": final.get("robot_contact"),
        "disturbed": scored["disturbed"],
        "victim_gone": scored["victim_gone"],
    }


def play_moves(moves: list[str]) -> list[dict]:
    from evaluate_move import board_snapshot

    assert_static_prompt()
    sim, cfg = open_board()
    rows = []
    try:
        for uci in moves:
            src, dst = uci[:2], uci[2:]
            if src == dst:
                raise ValueError(uci)
            occ, snap = board_snapshot(world_of(sim), cfg)
            if src not in occ:
                rows.append({"move": uci, "placed": False, "error_mm": None, "why": "source square is empty"})
                break
            label = f"move_{uci}"
            hint = ""
            if uci == moves[0] and src in occ and dst not in occ:
                hint = (
                    "White pieces are the light ones nearest the arm. Black pieces are the dark ones on the far rank. "
                    "A pawn directly in front of its own king is the e-file pawn.\n\n"
                )
            turn = converse(
                sim,
                hint + MOVE_TASK.format(src=src, dst=dst),
                DEBUG_DIR / "llm_loop" / f"{label}_code.log",
                DEBUG_DIR / "llm_loop" / label,
                label,
            )
            scored = score_uci(sim, cfg, occ, snap, uci)
            session = turn["session"]
            row = scored | {
                "why": turn["why"],
                "time_s": turn["time_s"],
                "calls": turn["calls"],
                "physical": session.physical,
                "log": str(DEBUG_DIR / "llm_loop" / f"{label}_code.log"),
            }
            rows.append(row)
            print(json.dumps(row, indent=2), flush=True)
            if not row["placed"]:
                break
    finally:
        sim.close()
    out = DEBUG_DIR / "llm_loop" / ("line_" + "_".join(moves) + ".json")
    out.write_text(json.dumps(rows, indent=2))
    return rows


def replay_moves(moves: list[str], video: Path) -> Path:
    from pickup import VideoRecorder

    sim, _cfg = open_board()
    rec = VideoRecorder(sim, video)
    overview = sim.render("debug_overview", rec.width, rec.height)
    side = sim.render("debug_side", rec.width, rec.height)
    rec.frames.append(np.hstack([overview, side]))
    sim.on_step = rec.grab
    try:
        for uci in moves:
            log_path = DEBUG_DIR / "llm_loop" / f"move_{uci}_code.log"
            codes = [json.loads(line)["code"] for line in log_path.read_text().splitlines() if line.strip()]
            session = Session(sim)
            for code in codes:
                session.run(code)
        sim.step(max(1, int(round(0.8 / sim.dt))))
    finally:
        rec.save()
        sim.close()
    print(f"video {video} frames {len(rec.frames)}", flush=True)
    return video


def check() -> int:
    assert_static_prompt()
    cfg = load_config()
    world = Sim(cfg=cfg)
    ok, detail = camera_mount_ok(world)
    print(f"wedge {'ok' if ok else 'MISMATCH'} {detail}")
    world.close()
    if not ok:
        return 1
    sim, _z0 = open_episode("queen", "d6")
    try:
        before = encoders(sim)
        here = ee_xyz(sim)
        session = Session(sim)
        point = session.tool_pixel(IMG_W // 2, IMG_H // 2)
        session.tool_preview(
            {"xyz": _r(here + np.array([0.0, 0.0, 0.02])), "gripper": before["gripper"]},
            {"xyz": _r(here + np.array([0.0, 0.0, 0.02])), "gripper": before["gripper"] - 0.2},
            {"xyz": _r(here + np.array([0.0, 0.0, 0.05])), "gripper": before["gripper"] - 0.2},
        )
    except Pause:
        pass
    after = encoders(sim)
    drifted = max(abs(after[name] - before[name]) for name in JOINT_NAMES)
    print(f"preview_shown {session.preview_shown} encoder_drift {drifted:.6f} pixel {point}")
    if drifted > 1e-6 or not session.preview_shown:
        sim.close()
        return 1
    target = here + np.array([0.0, 0.0, 0.02])
    try:
        session.tool_move(float(target[0]), float(target[1]), float(target[2]), before["gripper"])
    except Pause:
        pass
    moved = float(np.linalg.norm(ee_xyz(sim) - here))
    miss = float(np.linalg.norm(ee_xyz(sim) - target))
    print(f"guard_move stop {session.moves[-1]['stop']} distance_m {moved:.4f} miss_m {miss:.4f}")
    sim.close()
    if session.moves[-1]["stop"] != "reached" or miss > MISS_M:
        return 1
    return 0


def parse_episode(text: str) -> tuple[str, str]:
    body, _, square = text.partition("_")
    if (body, square) not in EPISODES:
        raise SystemExit(f"unknown episode {text}")
    return body, square


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="wiring and one guarded 10 mm move; no model call")
    parser.add_argument("--move", action="append", default=None, help="uci move, repeated for a line")
    parser.add_argument("--video", default="", help="mp4 path for a replay of --move")
    parser.add_argument("--replay-only", action="store_true", help="record --video from saved --move logs")
    parser.add_argument("episodes", nargs="*", help="pawn_e7 pawn_f6")
    args = parser.parse_args()
    if args.check:
        return check()
    if args.move and args.replay_only:
        if not args.video:
            print("replay needs --video")
            return 2
        replay_moves(args.move, Path(args.video))
        return 0
    if args.move:
        if not os.environ.get("OPENAI_API_KEY"):
            print("OPENAI_API_KEY is missing")
            return 2
        play_moves(args.move)
        if args.video:
            replay_moves(args.move, Path(args.video))
        return 0
    if not os.environ.get("OPENAI_API_KEY"):
        print("OPENAI_API_KEY is missing")
        return 2
    chosen = [parse_episode(text) for text in args.episodes] or [("queen", "d6")]
    for body, square in chosen:
        run_episode(body, square)
    return 0


if __name__ == "__main__":
    sys.exit(main())
