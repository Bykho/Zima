"""Sim pose library — config.yaml + sim_poses.json."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
POSES_FILE = ROOT / "data" / "sim_poses.json"


def load_saved() -> dict[str, dict[str, float]]:
    if not POSES_FILE.exists():
        return {}
    with open(POSES_FILE) as f:
        return json.load(f)


def save_pose(name: str, joints: dict[str, float]):
    POSES_FILE.parent.mkdir(parents=True, exist_ok=True)
    all_poses = load_saved()
    all_poses[name] = {k: round(v, 4) for k, v in joints.items()}
    with open(POSES_FILE, "w") as f:
        json.dump(all_poses, f, indent=2)
    return name
