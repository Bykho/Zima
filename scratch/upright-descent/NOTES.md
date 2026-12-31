# Upright descent: parked diagnosis

Work in progress, not for merge. All of it was measured on main at `9603f96`, whose
model has the camera on the moving jaw. The camera moves to the fixed gripper body
first, so every collision result here has to be measured again on the corrected model.
Nothing in `sim/` is changed on this branch.

## Causes found for `c6 d4`

1. `_descend_column` (`sim/stages/approach.py`): `solve_ik_down` at the grasp works
   (0.6 deg lean). `plumb.solve_plumb` above it fails its 2 deg limit at 14.6 deg.
   This is reach, not a stuck solver: `wrist_flex` is at its stop, and over that grasp
   the arm can point straight down only up to about 90 mm. At 120 mm the least lean is
   about 15 deg. It returned None in all 558 paths planned on the two boards.
   No reason is recorded because only `plumb.plan` sets `plumb_fail`.
2. `verify_approach` (`sim/clearance.py`) puts the start of the descent at 53 deg.
   `_pose_for_candidate` returns the lock `("wrist_roll",)` for both of its modes, so
   `lock_flex = "wrist_flex" in tuple(lock)` is always False. The check therefore
   re-solves with `wrist_flex` locked where the look left it, and `approach.run` runs
   that path instead of the planner's. The planner's own path is 14.5 deg at the top
   and 1.8 deg at the grasp.
3. The 7.5 mm push did not happen to the real knight. The leaned hand pressed the open
   moving jaw into the board (43 N), the gripper load read as a grip, and
   `RealRobot.attach` moved the believed knight.

## Planning survey

32 squares, 9 shifts, two boards. See `survey-summary.txt`: A is main, B is the
grasp-first prototype in `proto.py`. The board 4 rows are the board before `c6 d4`.

- Main ends more than 5 deg over the least reachable lean in 9 and 23 of 279 paths
  (a2, a7, c6), and refuses h8 in all 9 shifts on both boards.
- The prototype never ends more than 3 deg over it, but on the start board it also
  refuses h1 in 7 of 9 shifts.
- `protoF.py` (only make `verify_approach` keep the planner's mode) has not been run.

## Files

`repl.py` stops a run at a move and serves commands, `survey.py` is the planning
survey, `least.py` solves reach exactly, `agg.py` makes the summary, `push.py` traces
the false push, `shifted_estimate.py` shifts the c6 estimate in a full run. Paths
inside them point at `/tmp/col` and `/tmp/zima-main`.
