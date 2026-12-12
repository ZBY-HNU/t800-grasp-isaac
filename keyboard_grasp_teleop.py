#!/usr/bin/env python3
"""Upper-body joint-slider teleop for the T800 Pro table grasp.

Opens the table_4 scene, starts from the geometric nominal squat pose
(table_2/grasp_pose.json) and shows a Kit window with one slider per upper-body
joint (waist/head, left arm, left hand). The right arm and hand are mirrored
from the left every frame, so only the left side needs to be posed. The legs
stay at the nominal squat and are not exposed as sliders.
"Record seed" writes the wrist pose relative to the table frame plus the hand
joint angles to table_4/teleop_grasp_seed.json for RL.

Run:
    OMNI_KIT_ACCEPT_EULA=YES /home/aris/venvs/isaacsim/bin/python keyboard_grasp_teleop.py

The window has three buttons: "Record seed", "Reset nominal" (restore the
geometric nominal pose) and "Zero arms/hands" (all left arm/hand sliders to 0).
"""

from __future__ import annotations

import argparse
import datetime
import json
import math
import os
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SCENE = str(ROOT / "table_4_scene.usda")
POSE_JSON = str(ROOT / "table_2" / "grasp_pose.json")
SEED_OUT = str(ROOT / "table_4" / "teleop_grasp_seed.json")
URDF = str(HERE / "t800pro_43dof" / "urdf" / "serial_t800pro.urdf")

# Head-down pose from t800_calib/head_pitch_calibration.json: commanded 0.4rad
# measured floor_pitch = 0.36859rad.
HEAD_PITCH_DEG = math.degrees(0.36859)

LEG_JOINTS = [
    "J00_HIP_PITCH_L", "J01_HIP_ROLL_L", "J02_HIP_YAW_L", "J03_KNEE_PITCH_L", "J04_ANKLE_PITCH_L", "J05_ANKLE_ROLL_L",
    "J06_HIP_PITCH_R", "J07_HIP_ROLL_R", "J08_HIP_YAW_R", "J09_KNEE_PITCH_R", "J10_ANKLE_PITCH_R", "J11_ANKLE_ROLL_R",
]
ARM_JOINTS = [
    "J13_SHOULDER_PITCH_L", "J14_SHOULDER_ROLL_L", "J15_SHOULDER_YAW_L",
    "J16_ELBOW_PITCH_L", "J17_ELBOW_YAW_L", "J18_WRIST_PITCH_L", "J19_WRIST_ROLL_L",
]
ARM_JOINTS_R = [
    "J27_SHOULDER_PITCH_R", "J28_SHOULDER_ROLL_R", "J29_SHOULDER_YAW_R",
    "J30_ELBOW_PITCH_R", "J31_ELBOW_YAW_R", "J32_WRIST_PITCH_R", "J33_WRIST_ROLL_R",
]
HAND_JOINTS = [
    "J20_THUMB_BASE_L", "J21_THUMB_MID_L", "J22_THUMB_TIP_L",
    "J23_INDEX_BASE_L", "J24_INDEX_TIP_L", "J25_MIDDLE_BASE_L", "J26_MIDDLE_TIP_L",
]
HAND_JOINTS_R = [
    "J34_THUMB_BASE_R", "J35_THUMB_MID_R", "J36_THUMB_TIP_R",
    "J37_INDEX_BASE_R", "J38_INDEX_TIP_R", "J39_MIDDLE_BASE_R", "J40_MIDDLE_TIP_R",
]

JOINT_GROUPS = [
    ("Waist / head", ["J12_TORSO_YAW", "J41_HEAD_PITCH", "J42_HEAD_YAW"]),
    ("Left arm", ARM_JOINTS),
    ("Left hand", HAND_JOINTS),
]
ALL_JOINT_NAMES = (
    ["J12_TORSO_YAW"]
    + LEG_JOINTS
    + ARM_JOINTS
    + ARM_JOINTS_R
    + HAND_JOINTS
    + HAND_JOINTS_R
    + ["J41_HEAD_PITCH", "J42_HEAD_YAW"]
)

# Right side follows the left: (left name, right name, sign).
MIRROR = list(zip(ARM_JOINTS, ARM_JOINTS_R, [+1, -1, -1, +1, -1, +1, -1])) + list(
    zip(HAND_JOINTS, HAND_JOINTS_R, [-1, +1, +1, -1, -1, -1, -1])
)


def mirror_left_to_right(targets):
    for left, right, sign in MIRROR:
        targets[right] = sign * float(targets[left])


def load_limits():
    root = ET.parse(URDF).getroot()
    limits = {}
    for joint in root.findall("joint"):
        lim = joint.find("limit")
        if lim is not None:
            limits[joint.get("name")] = (
                math.degrees(float(lim.get("lower", "-180"))),
                math.degrees(float(lim.get("upper", "180"))),
            )
    return limits


def make_drive(stage, joint_name):
    from pxr import UsdPhysics
    prim = stage.GetPrimAtPath(f"/World/RobotMount/Robot/joints/{joint_name}")
    drive = UsdPhysics.DriveAPI.Get(prim, "angular")
    if drive is None:
        drive = UsdPhysics.DriveAPI.Apply(prim, "angular")
    return drive


def set_gain(stage, joint_name, stiffness, damping):
    drive = make_drive(stage, joint_name)
    drive.GetStiffnessAttr().Set(float(stiffness))
    drive.GetDampingAttr().Set(float(damping))


def set_target(stage, joint_name, degrees):
    make_drive(stage, joint_name).GetTargetPositionAttr().Set(float(degrees))


def set_base_kinematic(stage):
    """Hold the base kinematic for teleop.

    Do NOT add a world fixed joint here: with this Pro asset the fixed joint
    conflicted with the articulation root and the leg drives stopped tracking
    (knee flipped backwards).  Kinematic base + drives is what pose_grasp_scene.py
    uses and it keeps the nominal squat/knee direction correct.
    """
    stage.GetPrimAtPath("/World/RobotMount/Robot/LINK_BASE").GetAttribute(
        "physics:kinematicEnabled"
    ).Set(True)


def configure_gains(stage):
    groups = [
        (["J00_HIP_PITCH_L", "J01_HIP_ROLL_L", "J02_HIP_YAW_L", "J03_KNEE_PITCH_L", "J04_ANKLE_PITCH_L", "J05_ANKLE_ROLL_L"], [1080, 480, 880, 1000, 800, 100], [25, 25, 25, 25, 2, 2]),
        (["J06_HIP_PITCH_R", "J07_HIP_ROLL_R", "J08_HIP_YAW_R", "J09_KNEE_PITCH_R", "J10_ANKLE_PITCH_R", "J11_ANKLE_ROLL_R"], [1080, 480, 880, 1000, 800, 100], [25, 25, 25, 25, 2, 2]),
        (["J12_TORSO_YAW"], [200], [1]),
        (ARM_JOINTS, [300, 300, 300, 300, 300, 50, 50], [5, 5, 5, 5, 5, 2, 2]),
        (HAND_JOINTS, [50] * 7, [0.5] * 7),
        (ARM_JOINTS_R, [300, 300, 300, 300, 300, 50, 50], [5, 5, 5, 5, 5, 2, 2]),
        (HAND_JOINTS_R, [50] * 7, [0.5] * 7),
        (["J41_HEAD_PITCH", "J42_HEAD_YAW"], [100, 100], [1, 1]),
    ]
    for names, stiffness, damping in groups:
        for name, k, d in zip(names, stiffness, damping):
            set_gain(stage, name, k, d)


def apply_targets(stage, targets, limits):
    for name, degrees in targets.items():
        lo, hi = limits.get(name, (-180.0, 180.0))
        set_target(stage, name, max(lo, min(hi, degrees)))


def _matrix_rows(m):
    return [[float(m[r][c]) for c in range(4)] for r in range(4)]


def _pose_record(rel):
    from pxr import Gf  # noqa: F401

    p = rel.ExtractTranslation()
    q = rel.ExtractRotationQuat()
    im = q.GetImaginary()
    return {
        "matrix": _matrix_rows(rel),
        "position": [float(p[0]), float(p[1]), float(p[2])],
        "quat_wxyz": [float(q.GetReal()), float(im[0]), float(im[1]), float(im[2])],
    }


def _base_table_record(T_table, T_inv, T_base) -> dict:
    """Standing pose of LINK_BASE relative to the table (xy + yaw + full pose)."""
    rel = _pose_record(T_base * T_inv)
    m = rel["matrix"]
    # Row-vector convention: yaw = atan2(m[0][1], m[0][0]).
    rel["yaw_deg"] = math.degrees(math.atan2(m[0][1], m[0][0]))
    rel["xy"] = [rel["position"][0], rel["position"][1]]
    return rel


def read_actual_joint_deg(stage, joint_name: str) -> float | None:
    """Read the simulated joint position (USD angular state is in degrees)."""
    prim = stage.GetPrimAtPath(f"/World/RobotMount/Robot/joints/{joint_name}")
    if not prim:
        return None
    attr = prim.GetAttribute("state:angular:physics:position")
    if not attr or not attr.IsValid():
        return None
    value = attr.Get()
    return None if value is None else float(value)


def save_grasp(stage, targets, out_path: Path, actual_deg_override: dict | None = None,
               extra: dict | None = None):
    from pxr import Usd, UsdGeom

    table = stage.GetPrimAtPath("/World/Table2")
    if not table:
        print("Cannot record: /World/Table2 not found")
        return
    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    T_table = cache.GetLocalToWorldTransform(table)
    T_inv = T_table.GetInverse()
    T_base = cache.GetLocalToWorldTransform(
        stage.GetPrimAtPath("/World/RobotMount/Robot/LINK_BASE")
    )
    print("table_world_pos", [round(float(v), 4) for v in T_table.ExtractTranslation()])

    # Actual simulated joint positions.  The seed must use these, not the slider
    # targets: if the hand is blocked by the table or the drives lag, target and
    # actual diverge and a mixed seed cannot be replayed.
    actual_deg = {}
    joint_values_source = "actual"
    if actual_deg_override:
        # Measured from the link transforms (works with a kinematic base, where
        # the USD joint-state attributes stay at zero).
        actual_deg = {
            name: float(actual_deg_override.get(name, targets.get(name, 0.0)))
            for name in ALL_JOINT_NAMES
        }
        joint_values_source = "measured_from_links"
    else:
        for name in ALL_JOINT_NAMES:
            actual = read_actual_joint_deg(stage, name)
            if actual is None:
                actual = float(targets.get(name, 0.0))
            actual_deg[name] = actual
        if not any(abs(actual_deg[name]) > 1e-6 for name in ALL_JOINT_NAMES):
            # Kinematic base + ignored articulation root can leave the USD joint state
            # at zero; fall back to targets but tell the user.
            actual_deg = {name: float(targets.get(name, 0.0)) for name in ALL_JOINT_NAMES}
            joint_values_source = "target_fallback"

    data = {
        "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
        "scene": stage.GetRootLayer().identifier,
        "table_prim": "/World/Table2",
        "description": "actual joint positions + table-relative wrist/fingertip (targets kept for comparison)",
        "T_table_wrist_L": None,
        "T_table_wrist_R": None,
        "hand_joints_deg_L": {name: actual_deg[name] for name in HAND_JOINTS},
        "hand_joints_deg_R": {name: actual_deg[name] for name in HAND_JOINTS_R},
        "hand_joints_deg_target_L": {name: float(targets.get(name, 0.0)) for name in HAND_JOINTS},
        "hand_joints_deg_target_R": {name: float(targets.get(name, 0.0)) for name in HAND_JOINTS_R},
        "arm_joints_deg_L": {name: actual_deg[name] for name in ARM_JOINTS},
        "arm_joints_deg_R": {name: actual_deg[name] for name in ARM_JOINTS_R},
        "all_joints_deg_actual": actual_deg,
        "all_joints_deg_target": {name: float(targets.get(name, 0.0)) for name in ALL_JOINT_NAMES},
        "joint_values_source": joint_values_source,
        "joint_order": ALL_JOINT_NAMES,
        "table_world": _matrix_rows(T_table),
        "base_world": _matrix_rows(T_base),
        "base_table": _base_table_record(T_table, T_inv, T_base),
        "fingertips_table_L": {},
        "fingertips_table_R": {},
    }
    max_diff = 0.0
    for name in ALL_JOINT_NAMES:
        raw = float(targets.get(name, 0.0)) - actual_deg[name]
        wrapped = abs((raw + 180.0) % 360.0 - 180.0)
        max_diff = max(max_diff, wrapped)
    data["max_target_actual_diff_deg"] = max_diff

    warnings = []
    if joint_values_source == "target_fallback":
        warnings.append(
            "joint state unavailable (kinematic base / ignored articulation root); "
            "all_joints_deg_actual contains target values"
        )
    if max_diff > 2.0:
        warnings.append(
            f"target/actual joint difference {max_diff:.2f} deg > 2 deg; "
            "the seed uses actual values, but the slider target was not reached"
        )

    for side, wrist in (("L", "LINK_WRIST_ROLL_L"), ("R", "LINK_WRIST_ROLL_R")):
        prim = stage.GetPrimAtPath(f"/World/RobotMount/Robot/{wrist}")
        if not prim:
            print(f"Cannot record {wrist}")
            continue
        T_wrist = cache.GetLocalToWorldTransform(prim)
        print(f"wrist_world_{side}", [round(float(v), 4) for v in T_wrist.ExtractTranslation()])
        # Gf.Matrix4d uses the row-vector convention: world = local * T, so the
        # table-relative pose is T_wrist * T_table^{-1}, NOT T_table^{-1} * T_wrist.
        # The old order rotated the table offset by the wrist orientation and
        # corrupted the recorded table-relative pose.
        rel = T_wrist * T_inv
        data[f"T_table_wrist_{side}"] = _pose_record(rel)
        for finger in ("LINK_THUMB_TIP", "LINK_INDEX_TIP", "LINK_MIDDLE_TIP"):
            name = f"{finger}_{side}"
            fp = stage.GetPrimAtPath(f"/World/RobotMount/Robot/{name}")
            if fp:
                T_fp = cache.GetLocalToWorldTransform(fp)
                p = (T_fp * T_inv).ExtractTranslation()
                data[f"fingertips_table_{side}"][name] = [float(p[0]), float(p[1]), float(p[2])]
                inside = (-0.75 <= p[0] <= 0.75) and (-0.30 <= p[1] <= 0.30)
                if inside and p[2] < 0.70 - 0.005:
                    warnings.append(
                        f"{name} is inside the table footprint and below the tabletop: "
                        f"x={p[0]:.3f}, y={p[1]:.3f}, z={p[2]:.3f}"
                    )

    data["validation_warnings"] = warnings
    if extra:
        data.update(extra)
    for warning in warnings:
        print(f"[SEED WARNING] {warning}")
    if warnings:
        print("[SEED WARNING] seed saved, but this pose may not be physically graspable")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(f"Recorded grasp seed (actual joint values): {out_path}")


def set_viewport_camera():
    """Pose a teleop camera and make it the active viewport camera."""
    import time

    import numpy as np
    from pxr import Gf, UsdGeom
    from scipy.spatial.transform import Rotation
    import omni.usd

    try:
        from omni.kit.viewport.utility import get_active_viewport
    except Exception as exc:  # noqa: BLE001
        print(f"viewport utility unavailable: {exc}")
        return

    stage = omni.usd.get_context().get_stage()
    eye = np.array([1.6, -1.7, 1.5], dtype=float)
    target = np.array([0.0, 0.0, 0.75], dtype=float)
    forward = target - eye
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    rotation = np.column_stack([right, up, -forward])
    xyzw = Rotation.from_matrix(rotation).as_quat()
    quat = Gf.Quatf(float(xyzw[3]), float(xyzw[0]), float(xyzw[1]), float(xyzw[2]))

    cam = UsdGeom.Camera.Define(stage, "/World/TeleopCam")
    xf = UsdGeom.Xformable(cam.GetPrim())
    tr = cam.GetPrim().GetAttribute("xformOp:translate")
    if tr:
        tr.Set(Gf.Vec3d(*eye))
    else:
        xf.AddTranslateOp().Set(Gf.Vec3d(*eye))
    orient = cam.GetPrim().GetAttribute("xformOp:orient")
    if orient:
        orient.Set(quat)
    else:
        xf.AddOrientOp().Set(quat)
    cam.GetFocalLengthAttr().Set(24.0)
    cam.GetHorizontalApertureAttr().Set(20.955)
    cam.GetVerticalApertureAttr().Set(20.955 * 9.0 / 16.0)
    cam.GetClippingRangeAttr().Set(Gf.Vec2f(0.01, 100.0))

    viewport = None
    for _ in range(60):
        viewport = get_active_viewport()
        if viewport is not None:
            break
        time.sleep(0.05)
    if viewport is None:
        print("No active viewport: open Window -> Viewports -> Viewport 1.")
        return
    try:
        viewport.set_active_camera("/World/TeleopCam")
        print("Active viewport camera: /World/TeleopCam")
    except Exception as exc:  # noqa: BLE001
        print(f"Could not set TeleopCam active ({exc}); select it in the Stage tree.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene", default=SCENE)
    parser.add_argument("--pose", default=POSE_JSON)
    parser.add_argument("--seed-out", default=SEED_OUT)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--test-save", action="store_true", help="Save the initial pose and exit (headless test)")
    parser.add_argument(
        "--heavy-table",
        action="store_true",
        help="Make the table dynamic/heavy so it reacts to contact (does NOT stop the kinematic hand from clipping)",
    )
    args = parser.parse_args()

    from isaacsim import SimulationApp

    app = SimulationApp({
        "headless": args.headless,
        "multi_gpu": False,
        "experience": "/home/aris/venvs/isaacsim/lib/python3.12/site-packages/isaacsim/apps/isaacsim.exp.full.kit",
    })

    import omni.usd
    from isaacsim.core.api import World
    from pxr import Gf, UsdPhysics

    scene_path = str(Path(args.scene).expanduser().resolve())
    if not omni.usd.get_context().open_stage(scene_path):
        raise RuntimeError(f"Failed to open stage: {scene_path}")
    for _ in range(200):
        if omni.usd.get_context().get_stage_loading_status()[2] == 0:
            break
        app.update()
    app.update()
    stage = omni.usd.get_context().get_stage()

    pose = json.loads(Path(args.pose).read_text(encoding="utf-8"))
    mount = stage.GetPrimAtPath("/World/RobotMount")
    mount.GetAttribute("xformOp:translate").Set(Gf.Vec3d(-0.55, 0.0, float(pose["base_z"])))
    table = stage.GetPrimAtPath("/World/Table2")
    if table:
        if args.heavy_table:
            # NOTE: this only gives the table a contact reaction. The hand is
            # still kinematic (base is kinematic), so it is NOT stopped by the
            # table and will still visually clip. Real collision requires a
            # fixed-base articulation with dynamic links.
            table.GetAttribute("physics:kinematicEnabled").Set(False)
            mass_api = UsdPhysics.MassAPI(table)
            if mass_api:
                mass_api.GetMassAttr().Set(1.0e5)
                inertia = mass_api.GetDiagonalInertiaAttr().Get()
                if inertia is not None:
                    mass_api.GetDiagonalInertiaAttr().Set(inertia * 1.0e4)
            for attr in ("physics:linearDamping", "physics:angularDamping"):
                if table.GetAttribute(attr):
                    table.GetAttribute(attr).Set(100.0)
            print("heavy table: dynamic, mass=1e5, damping=100 (kinematic hand still clips)")
        elif table.GetAttribute("physics:kinematicEnabled"):
            # NOTE: a kinematic robot base + kinematic table means no
            # hand/table collision. Proper fix: fixed-base articulation
            # (Isaac Lab fix_root_link=True) or --heavy-table; see HANDOFF 3.7.3.
            table.GetAttribute("physics:kinematicEnabled").Set(True)

    set_base_kinematic(stage)
    configure_gains(stage)
    limits = load_limits()

    targets = {name: float(pose["joints_deg"].get(name, 0.0)) for name in ALL_JOINT_NAMES}
    targets["J12_TORSO_YAW"] = 0.0
    targets["J41_HEAD_PITCH"] = HEAD_PITCH_DEG
    targets["J42_HEAD_YAW"] = 0.0

    world = World(physics_prim_path="/World/physicsScene")
    world.reset()
    world.step(render=False)

    # Drive-target control only.  We intentionally do NOT use the Articulation API:
    # the scene holds LINK_BASE kinematic, and Isaac Sim warns that
    # "ArticulationRootAPI definition on a kinematic rigid body is not allowed".
    # The old teleport path could silently fall back to drives, making the recorded
    # hand targets diverge from the actual link transforms.  Always driving and
    # recording actual state avoids that.  (Hand/foot drives still work with a
    # kinematic base, as in pose_grasp_scene.py.)
    def push_joints():
        mirror_left_to_right(targets)
        apply_targets(stage, targets, limits)

    push_joints()

    if args.test_save:
        for _ in range(120):
            world.step(render=False)
        save_grasp(stage, targets, Path(args.seed_out))
        app.close()
        return

    import omni.ui as ui

    print(__doc__)
    app.update()
    set_viewport_camera()

    models = {}

    def sync_models():
        for name, model in models.items():
            model.set_value(float(targets[name]))

    def reset_nominal():
        for name in ALL_JOINT_NAMES:
            targets[name] = float(pose["joints_deg"].get(name, 0.0))
        targets["J12_TORSO_YAW"] = 0.0
        targets["J41_HEAD_PITCH"] = HEAD_PITCH_DEG
        targets["J42_HEAD_YAW"] = 0.0
        sync_models()

    def zero_arms_hands():
        for name in ARM_JOINTS + HAND_JOINTS:
            targets[name] = 0.0
        targets["J12_TORSO_YAW"] = 0.0
        mirror_left_to_right(targets)
        sync_models()

    def add_row(name):
        lo, hi = limits.get(name, (-180.0, 180.0))
        model = ui.SimpleFloatModel(float(targets[name]))
        models[name] = model
        model.add_value_changed_fn(
            lambda m, n=name: targets.__setitem__(n, float(m.get_value_as_float()))
        )
        with ui.HStack(height=20):
            ui.Label(name, width=200, style={"font_size": 11})
            ui.FloatDrag(model, min=lo, max=hi, step=0.25)

    def record_seed():
        mirror_left_to_right(targets)
        save_grasp(stage, targets, Path(args.seed_out))

    window = ui.Window("T800 Pro joint sliders", width=460, height=680)
    with window.frame:
        with ui.VStack(spacing=4):
            with ui.HStack(height=28, spacing=4):
                ui.Button("Record seed", clicked_fn=record_seed)
                ui.Button("Reset nominal", clicked_fn=reset_nominal)
                ui.Button("Zero arms/hands", clicked_fn=zero_arms_hands)
            with ui.ScrollingFrame():
                with ui.VStack(spacing=2):
                    for title, names in JOINT_GROUPS:
                        frame = ui.CollapsableFrame(title)
                        with frame:
                            with ui.VStack(spacing=1):
                                for name in names:
                                    add_row(name)

    while app.is_running():
        push_joints()
        world.step(render=True)

    app.close()


if __name__ == "__main__":
    main()
