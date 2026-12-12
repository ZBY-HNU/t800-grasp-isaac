#!/usr/bin/env python3
"""Table_3 grasp teleop: squat policy drives the legs, sliders drive the arms.

Arm/hand/torso/head joint sliders come from ``keyboard_grasp_teleop.py``
(stereo_vision/; L->R mirroring, nominal pose from table_2/grasp_pose.json).
Differences:

  * scene is ``table_3_tagged_teleop_scene.usda`` next to this file: the tagged
    table_3 (AprilTag stickers) with a DYNAMIC 10 kg table and the robot on a
    dynamic base (not kinematic);
  * the 12 leg joints are driven by the squat policy ``model_5741.pt`` at
    100 Hz (200 Hz physics) on top of its IK height reference;
  * extra sliders: base-height target (ramped at 0.10 m/s) and base X/Y
    (teleports the robot; ik mode moves the kinematic mount instead);
  * the robot respawns at the stand pose when it falls (or via "Respawn").

"Record seed" writes the table-relative wrist/fingertip poses plus the actual
joint angles to ``seeds/teleop_grasp_seed.json``.

Run (from anywhere):
    OMNI_KIT_ACCEPT_EULA=YES /home/aris/venvs/isaacsim/bin/python \
        /home/aris/grasp_bucket/real2sim/vision_grasp/grasp_teleop_table3_policy.py
    # quick headless check of the policy loop (no UI)
    ... grasp_teleop_table3_policy.py --headless --test-steps 300
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))  # keyboard_grasp_teleop.py ships in this folder
import keyboard_grasp_teleop as base  # noqa: E402

SCENE = str(HERE / "table_3_tagged_teleop_scene.usda")
POSE_JSON = str(HERE / "data" / "grasp_pose.json")
SEED_OUT = str(HERE / "seeds" / "teleop_grasp_seed.json")
IK_TABLE = HERE / "data" / "ik_table.npz"
URDF = str(HERE / "t800pro_43dof" / "urdf" / "serial_t800pro.urdf")
# The USD wrist joint frames and the ankle pitch/roll axes do not match the URDF,
# so the link-transform FK is not trustworthy there; the seed keeps the commanded
# value for them (the legs/arms are IK/drive-tracked, so targets are accurate).
FK_UNTRUSTED = {
    "J18_WRIST_PITCH_L", "J19_WRIST_ROLL_L", "J32_WRIST_PITCH_R", "J33_WRIST_ROLL_R",
    "J04_ANKLE_PITCH_L", "J10_ANKLE_PITCH_R", "J05_ANKLE_ROLL_L", "J11_ANKLE_ROLL_R",
}
DEFAULT_CKPT = str(HERE / "policy" / "model_5741.pt")

# Policy action/observation order: articulation order (L/R interleaved by type).
LEG_ORDER = [
    "J00_HIP_PITCH_L", "J06_HIP_PITCH_R",
    "J01_HIP_ROLL_L", "J07_HIP_ROLL_R",
    "J02_HIP_YAW_L", "J08_HIP_YAW_R",
    "J03_KNEE_PITCH_L", "J09_KNEE_PITCH_R",
    "J04_ANKLE_PITCH_L", "J10_ANKLE_PITCH_R",
    "J05_ANKLE_ROLL_L", "J11_ANKLE_ROLL_R",
]
LEG_DEFAULT = np.array(
    [-0.06, -0.06, 0.0, 0.0, 0.0, 0.0, 0.12, 0.12, -0.06, -0.06, 0.0, 0.0], dtype=np.float64
)
ACTION_SCALE = np.array([0.5, 0.5, 0.2, 0.2, 0.2, 0.2, 0.5, 0.5, 0.5, 0.5, 0.2, 0.2])

# Training-time PD for the legs (the policy residual was learned with these).
# Units are N.m/rad and N.m/(rad/s), as used by Isaac Lab's implicit actuators.
# UsdPhysics angular drives expect per-DEGREE gains, so they are converted when
# written to the stage (see LEG_GAIN_RAD_TO_DEG).
LEG_GAINS = {
    "HIP_PITCH": (180.0, 5.0),
    "KNEE_PITCH": (180.0, 5.0),
    "HIP_ROLL": (100.0, 3.0),
    "HIP_YAW": (100.0, 3.0),
    "ANKLE": (40.0, 2.0),
}
LEG_GAIN_RAD_TO_DEG = math.pi / 180.0
NON_LEG_JOINTS = [
    n for n in base.ALL_JOINT_NAMES if n not in base.LEG_JOINTS
]
STAND_TARGET = 1.005  # height command used by the env on reset


def leg_gains(name: str) -> tuple[float, float]:
    for key in sorted(LEG_GAINS, key=len, reverse=True):
        if key in name:
            return LEG_GAINS[key]
    raise KeyError(name)


def load_policy(path: str):
    import torch
    import torch.nn as nn

    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    state = ckpt["actor_state_dict"]
    if any(k.startswith("obs_normalizer") for k in state):
        raise RuntimeError("checkpoint contains an observation normalizer, not supported")
    layers: list[nn.Module] = []
    idx = 0
    while f"mlp.{idx}.weight" in state:
        weight = state[f"mlp.{idx}.weight"]
        layers.append(nn.Linear(weight.shape[1], weight.shape[0]))
        if f"mlp.{idx + 2}.weight" in state:
            layers.append(nn.ELU())
        idx += 2
    net = nn.Sequential(*layers)
    net.load_state_dict({k[len("mlp."):]: v for k, v in state.items() if k.startswith("mlp.")})
    net.eval()
    return net


def load_ik_table(path: Path):
    data = np.load(path)
    names = [str(x) for x in data["names"]]
    cols = [names.index(n) for n in LEG_ORDER]
    return data["heights"].astype(np.float64), data["joints"].astype(np.float64)[:, cols]


def ik_ref(heights: np.ndarray, joints: np.ndarray, height: float) -> np.ndarray:
    h = float(np.clip(height, heights[0], heights[-1]))
    return np.array([np.interp(h, heights, joints[:, j]) for j in range(joints.shape[1])])


def quat_wxyz_to_matrix(q: np.ndarray) -> np.ndarray:
    w, x, y, z = [float(v) for v in q]
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def load_urdf_joints(path: str):
    """Revolute joint chain of the URDF: (name, parent, child, xyz, rpy, axis)."""
    import xml.etree.ElementTree as ET

    root = ET.parse(path).getroot()
    joints = []
    for joint in root.findall("joint"):
        if joint.get("type") not in ("revolute", "continuous"):
            continue
        origin = joint.find("origin")
        xyz = [float(v) for v in (origin.get("xyz", "0 0 0") if origin is not None else "0 0 0").split()]
        rpy = [float(v) for v in (origin.get("rpy", "0 0 0") if origin is not None else "0 0 0").split()]
        axis_el = joint.find("axis")
        axis = [float(v) for v in (axis_el.get("xyz", "1 0 0") if axis_el is not None else "1 0 0").split()]
        joints.append((joint.get("name"), joint.find("parent").get("link"),
                       joint.find("child").get("link"), xyz, rpy, axis))
    return joints


def _rpy_matrix(r: float, p: float, y: float) -> np.ndarray:
    cr, sr = math.cos(r), math.sin(r)
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]])
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]])
    return rz @ ry @ rx


def _gf_matrix(T) -> np.ndarray:
    """Gf.Matrix4d (row-vector convention) -> 4x4 numpy in column-vector convention."""
    m = np.array([[float(T[i][j]) for j in range(4)] for i in range(4)])
    return m.T


def measured_joint_degrees(stage, joints) -> dict:
    """Joint angles from the link world transforms (works with a kinematic base)."""
    from pxr import Usd, UsdGeom

    cache = UsdGeom.XformCache(Usd.TimeCode.Default())

    def link_world(link: str) -> np.ndarray:
        prim = stage.GetPrimAtPath(f"/World/RobotMount/Robot/{link}")
        return _gf_matrix(cache.GetLocalToWorldTransform(prim))

    transforms = {}
    angles = {}
    for name, parent, child, _xyz, rpy, axis in joints:
        for link in (parent, child):
            if link not in transforms:
                transforms[link] = link_world(link)
        rel = np.linalg.inv(transforms[parent]) @ transforms[child]
        rot = _rpy_matrix(*rpy).T @ rel[:3, :3]
        a = np.asarray(axis, dtype=float)
        a = a / np.linalg.norm(a)
        sin_t = 0.5 * ((rot[2, 1] - rot[1, 2]) * a[0]
                       + (rot[0, 2] - rot[2, 0]) * a[1]
                       + (rot[1, 0] - rot[0, 1]) * a[2])
        cos_t = 0.5 * (np.trace(rot) - 1.0)
        angles[name] = math.degrees(math.atan2(sin_t, cos_t))
    return angles


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene", default=SCENE)
    parser.add_argument("--pose", default=POSE_JSON)
    parser.add_argument("--seed-out", default=SEED_OUT)
    parser.add_argument("--checkpoint", default=DEFAULT_CKPT)
    parser.add_argument("--squat-height", type=float, default=0.90, help="initial height target [m]")
    parser.add_argument("--height-rate", type=float, default=0.10, help="target ramp rate [m/s]")
    parser.add_argument("--base-height", type=float, default=1.07,
                        help="initial base height [m]; slightly above stand so the "
                             "straight-leg spawn pose does not penetrate the floor")
    parser.add_argument("--base-x", type=float, default=-0.55, help="initial base x [m]")
    parser.add_argument("--base-y", type=float, default=0.0, help="initial base y [m]")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--test-steps", type=int, default=0,
                        help="run N policy steps headless, save a seed and exit")
    parser.add_argument("--leg-gain-scale", type=float, default=1.0,
                        help="extra scale on top of the training leg gains (debug)")
    parser.add_argument("--train-arm-gains", action="store_true",
                        help="use the training-time upper-body gains instead of the teleop gains")
    parser.add_argument("--leg-mode", choices=("policy", "ik"), default="policy",
                        help="policy: dynamic base driven by model_5741; "
                             "ik: kinematic base + IK leg pose at the slider height")
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--neutral-arms", action="store_true",
                        help="start with all non-leg joints at 0 (test only)")
    parser.add_argument("--hold", type=float, default=None,
                        help="test only: skip the policy and hold the IK pose at this height")
    args = parser.parse_args()

    from isaacsim import SimulationApp

    app = SimulationApp({
        "headless": args.headless,
        "multi_gpu": False,
        "experience": "/home/aris/venvs/isaacsim/lib/python3.12/site-packages/isaacsim/apps/isaacsim.exp.full.kit",
    })

    import omni.usd
    from isaacsim.core.api import World
    from isaacsim.core.prims import SingleArticulation
    from pxr import Gf, UsdPhysics  # noqa: F401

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
    mount.GetAttribute("xformOp:translate").Set(
        Gf.Vec3d(float(args.base_x), float(args.base_y), float(args.base_height)))
    base_xy = {"x": float(args.base_x), "y": float(args.base_y)}

    # Dynamic base for the policy; kinematic base for the IK fallback mode.
    link_base = stage.GetPrimAtPath("/World/RobotMount/Robot/LINK_BASE")
    if args.leg_mode == "policy":
        if link_base.GetAttribute("physics:kinematicEnabled"):
            link_base.GetAttribute("physics:kinematicEnabled").Set(False)
    else:
        link_base.GetAttribute("physics:kinematicEnabled").Set(True)

    # Arms/hands/torso/head keep the teleop gains; legs use the training gains.
    base.configure_gains(stage)
    for name in base.LEG_JOINTS:
        kp, kd = leg_gains(name)
        # USD angular drives are per degree; the training gains are per radian.
        base.set_gain(stage, name,
                      kp * LEG_GAIN_RAD_TO_DEG * args.leg_gain_scale,
                      kd * LEG_GAIN_RAD_TO_DEG * args.leg_gain_scale)
    if args.train_arm_gains:
        groups = [
            (base.ARM_JOINTS, [50, 50, 50, 50, 50, 20, 20], [0.3, 0.3, 0.3, 0.3, 0.3, 1.0, 1.0]),
            (base.ARM_JOINTS_R, [50, 50, 50, 50, 50, 20, 20], [0.3, 0.3, 0.3, 0.3, 0.3, 1.0, 1.0]),
            (base.HAND_JOINTS, [10] * 7, [0.5] * 7),
            (base.HAND_JOINTS_R, [10] * 7, [0.5] * 7),
            (["J12_TORSO_YAW"], [100], [3]),
            (["J41_HEAD_PITCH", "J42_HEAD_YAW"], [50, 50], [0.3, 0.3]),
        ]
        for names, stiffness, damping in groups:
            for name, k, d in zip(names, stiffness, damping):
                base.set_gain(stage, name, k, d)
    limits = base.load_limits()
    urdf_joints = load_urdf_joints(URDF)

    heights, joint_table = load_ik_table(IK_TABLE)
    lo_h, hi_h = float(heights[0]), float(heights[-1])

    targets = {name: float(pose["joints_deg"].get(name, 0.0)) for name in base.ALL_JOINT_NAMES}
    targets["J12_TORSO_YAW"] = 0.0
    targets["J41_HEAD_PITCH"] = base.HEAD_PITCH_DEG
    targets["J42_HEAD_YAW"] = 0.0
    if args.neutral_arms:
        for name in NON_LEG_JOINTS:
            targets[name] = 0.0
        targets["J41_HEAD_PITCH"] = base.HEAD_PITCH_DEG

    stand_q = ik_ref(heights, joint_table, STAND_TARGET)
    for i, name in enumerate(LEG_ORDER):
        targets[name] = float(np.degrees(stand_q[i]))

    world = World(physics_prim_path="/World/physicsScene", physics_dt=0.005, rendering_dt=0.01)
    world.reset()
    world.step(render=False)
    art = None
    leg_idx = np.zeros(12, dtype=int)
    if args.leg_mode == "policy":
        # A kinematic base is not a valid articulation view, so only wrap it when
        # the policy mode makes the base dynamic.
        art = SingleArticulation("/World/RobotMount/Robot", reset_xform_properties=False)
        art.initialize()
        dof_names = list(art.dof_names)
        leg_idx = np.array([dof_names.index(n) for n in LEG_ORDER])

        # Rotor inertia used during training (the USD asset does not carry it).
        armature = np.array([[
            0.2427264, 0.2427264,  # hip pitch L/R
            0.14110848, 0.14110848,  # hip roll L/R
            0.0448737, 0.0448737,  # hip yaw L/R
            0.2427264, 0.2427264,  # knee L/R
            0.0354625, 0.0354625,  # ankle pitch L/R
            0.0354625, 0.0354625,  # ankle roll L/R
        ]])
        art._articulation_view.set_armatures(armature, joint_indices=leg_idx.tolist())

        # The USD asset spawns with every joint at zero and the robot dropped
        # from --base-height, which is far outside the training reset
        # distribution (the policy sees straight legs).  Training resets start
        # from the IK stand pose at ~1.0121 m, so write that state here.
        art.set_joint_positions(np.asarray(np.radians(stand_q), dtype=np.float32),
                                joint_indices=leg_idx.tolist())
        art.set_world_pose(position=np.array([base_xy["x"], base_xy["y"], 1.0121]),
                           orientation=np.array([1.0, 0.0, 0.0, 0.0]))

    policy = None if args.leg_mode == "ik" else load_policy(args.checkpoint)
    import torch

    print(f"[INFO] scene: {scene_path}")
    print(f"[INFO] leg mode: {args.leg_mode}")
    print(f"[INFO] policy: {args.checkpoint if policy is not None else '-'}")
    print(f"[INFO] height range: {lo_h:.2f}..{hi_h:.2f} m, initial target {args.squat_height:.2f}")
    print(f"[INFO] physics_dt={world.get_physics_dt():.4f} rendering_dt={world.get_rendering_dt():.4f}")
    hp_drive = base.make_drive(stage, "J00_HIP_PITCH_L")
    print(f"[INFO] hip pitch drive stiffness={hp_drive.GetStiffnessAttr().Get()} "
          f"damping={hp_drive.GetDampingAttr().Get()} maxForce={hp_drive.GetMaxForceAttr().Get()}")
    if art is not None:
        print(f"[INFO] leg armatures={np.round(np.asarray(art._articulation_view.get_armatures())[0], 4).tolist()}")

    target_h = STAND_TARGET
    prev_action = np.zeros(12)
    debug_n = 0

    def apply_legs(q_rad: np.ndarray) -> None:
        # No limit clipping here: the policy was trained with raw targets (the
        # implicit actuator saturates on torque, not on the target).
        for i, name in enumerate(LEG_ORDER):
            deg = float(np.degrees(q_rad[i]))
            base.set_target(stage, name, deg)
            targets[name] = deg

    def push_non_leg() -> None:
        base.mirror_left_to_right(targets)
        for name in NON_LEG_JOINTS:
            lo, hi = limits.get(name, (-180.0, 180.0))
            base.set_target(stage, name, max(lo, min(hi, targets[name])))

    def base_world_z() -> float:
        from pxr import Usd, UsdGeom
        cache = UsdGeom.XformCache(Usd.TimeCode.Default())
        prim = stage.GetPrimAtPath("/World/RobotMount/Robot/LINK_BASE")
        return float(cache.GetLocalToWorldTransform(prim).ExtractTranslation()[2])

    def debug_dump() -> None:
        if art is None:
            return
        raw_pos = np.asarray(art.get_joint_positions())[leg_idx]
        raw_vel = np.asarray(art.get_joint_velocities())[leg_idx]
        print(f"   art raw pos {np.round(raw_pos[:3], 3).tolist()} "
              f"vel {np.round(raw_vel[:3], 3).tolist()}")
        for name in LEG_ORDER[:3]:
            prim = stage.GetPrimAtPath(f"/World/RobotMount/Robot/joints/{name}")
            p = prim.GetAttribute("state:angular:physics:position").Get()
            v = prim.GetAttribute("state:angular:physics:velocity").Get()
            print(f"   usd {name} pos={p} vel={v}")

    def policy_step(desired: float) -> float:
        nonlocal target_h, prev_action, debug_n
        if args.hold is not None:
            apply_legs(ik_ref(heights, joint_table, args.hold))
            if args.debug and debug_n == 10:
                debug_dump()
            debug_n += 1
            return float(art.get_world_pose()[0][2])
        target_h += float(np.clip(desired - target_h, -args.height_rate * 0.01, args.height_rate * 0.01))
        pos, quat = art.get_world_pose()
        rot = quat_wxyz_to_matrix(quat)
        ang_b = rot.T @ np.asarray(art.get_angular_velocity())
        # Articulation API: positions in rad, velocities in rad/s (verified against
        # the USD joint state attributes).
        q = np.asarray(art.get_joint_positions())[leg_idx]
        qd = np.asarray(art.get_joint_velocities())[leg_idx]
        h = float(pos[2])
        obs = np.concatenate([
            ang_b,
            -rot[2, :],
            q - LEG_DEFAULT,
            qd,
            prev_action,
            [h],
            [target_h],
            [h - target_h],
        ]).astype(np.float32)
        with torch.inference_mode():
            action = policy(torch.from_numpy(obs).unsqueeze(0))[0].numpy()
        q_cmd = ik_ref(heights, joint_table, target_h) + ACTION_SCALE * action
        apply_legs(q_cmd)
        prev_action = action
        if args.debug and debug_n == 10:
            debug_dump()
        if args.debug and debug_n % 10 == 0:
            print(f"  [dbg {debug_n:3d}] z={h:.4f} q_deg={np.round(np.degrees(q), 1).tolist()}")
            print(f"             qd={np.round(qd, 3).tolist()}")
            print(f"             act={np.round(np.asarray(art.get_angular_velocity()), 3).tolist()}"
                  f" ang_b={np.round(ang_b, 3).tolist()} grav={np.round(-rot[2, :], 3).tolist()}")
            print(f"             target_deg={np.round(np.degrees(q_cmd), 1).tolist()}")
            print(f"             action={np.round(action, 2).tolist()}")
        debug_n += 1
        return h

    def ik_step(desired: float) -> float:
        """Kinematic base + IK legs at the slider height (no policy)."""
        nonlocal target_h
        target_h += float(np.clip(desired - target_h, -args.height_rate * 0.01, args.height_rate * 0.01))
        apply_legs(ik_ref(heights, joint_table, target_h))
        mount.GetAttribute("xformOp:translate").Set(
            Gf.Vec3d(base_xy["x"], base_xy["y"], target_h))
        return base_world_z()

    joint_offset: dict[str, float] = {}

    def calibrate() -> None:
        """One-time per-joint offset between commanded and link-measured angles.

        The USD wrist/hand joint frames are not identical to the URDF ones, so a
        constant offset shows up even at a static pose; measuring at the settled
        startup pose removes it while keeping the pose-dependent sag.
        """
        if joint_offset:
            return
        measured = measured_joint_degrees(stage, urdf_joints)
        joint_offset.update({n: float(targets.get(n, 0.0)) - v for n, v in measured.items()})
        print(f"[SEED] calibrated joint offsets for {len(joint_offset)} joints")

    def save_seed() -> None:
        """Record actual joint angles (from the link transforms) + table-relative base pose."""
        measured = measured_joint_degrees(stage, urdf_joints)
        measured = {n: v + joint_offset.get(n, 0.0) for n, v in measured.items()}
        for name in FK_UNTRUSTED:
            measured[name] = float(targets.get(name, 0.0))
        diffs = [
            abs((float(targets.get(n, 0.0)) - v + 180.0) % 360.0 - 180.0)
            for n, v in measured.items() if n in targets
        ]
        print(f"[SEED] measured joint angles from link transforms; "
              f"max |target - actual| = {max(diffs):.2f} deg")
        base.save_grasp(
            stage, targets, Path(args.seed_out),
            actual_deg_override=measured,
            extra={"base_sliders": {"x": base_xy["x"], "y": base_xy["y"], "squat": target_h},
                   "fk_untrusted_joints": sorted(FK_UNTRUSTED)},
        )

    def step_once(desired: float) -> float:
        if args.leg_mode == "ik":
            return ik_step(desired)
        return policy_step(desired)

    STAND_HEIGHT = 1.0121  # base height of the IK stand pose (training reset)

    def reset_robot() -> None:
        """Respawn the robot at the IK stand pose (after a fall or on demand)."""
        nonlocal target_h, prev_action
        q_stand = np.asarray(np.radians(ik_ref(heights, joint_table, STAND_TARGET)),
                             dtype=np.float32)
        if art is None:
            mount.GetAttribute("xformOp:translate").Set(
                Gf.Vec3d(base_xy["x"], base_xy["y"], STAND_TARGET))
        else:
            art.set_joint_positions(q_stand, joint_indices=leg_idx.tolist())
            art.set_joint_velocities(np.zeros(12, dtype=np.float32),
                                     joint_indices=leg_idx.tolist())
            art.set_world_pose(position=np.array([base_xy["x"], base_xy["y"], STAND_HEIGHT]),
                               orientation=np.array([1.0, 0.0, 0.0, 0.0]))
            art.set_linear_velocity(np.zeros(3))
            art.set_angular_velocity(np.zeros(3))
        apply_legs(ik_ref(heights, joint_table, STAND_TARGET))
        target_h = STAND_TARGET
        prev_action = np.zeros(12)
        print(f"[RESET] respawn at x={base_xy['x']:.2f} y={base_xy['y']:.2f}")

    def teleport_base() -> None:
        """Keep the xy sliders meaningful while the policy drives a dynamic base."""
        if art is None:
            return  # ik_step already moves the kinematic mount every step
        pos, quat = art.get_world_pose()
        art.set_world_pose(
            position=np.array([base_xy["x"], base_xy["y"], float(pos[2])]),
            orientation=np.asarray(quat))
        art.set_linear_velocity(np.zeros(3))
        art.set_angular_velocity(np.zeros(3))

    def fallen() -> bool:
        if art is None:
            return False
        pos, quat = art.get_world_pose()
        upright = float(quat_wxyz_to_matrix(quat)[2, 2])  # +1 upright, -1 upside down
        return float(pos[2]) < 0.65 or upright < 0.5

    push_non_leg()
    world.step(render=False)

    if args.test_steps > 0:
        desired = float(np.clip(args.squat_height, lo_h, hi_h))
        for i in range(args.test_steps):
            h = step_once(desired)
            push_non_leg()
            world.step(render=False)
            world.step(render=False)
            world.render()
            if i % 50 == 0 or i == args.test_steps - 1:
                print(f"step {i:4d} base_z={h:.4f} target={target_h:.4f} "
                      f"err={(h - target_h) * 1000:+.1f} mm")
            if i == 100:
                calibrate()
        if not joint_offset:
            calibrate()
        save_seed()
        app.close()
        return

    import omni.ui as ui

    squat_model = ui.SimpleFloatModel(float(np.clip(args.squat_height, lo_h, hi_h)))
    base_x_model = ui.SimpleFloatModel(base_xy["x"])
    base_y_model = ui.SimpleFloatModel(base_xy["y"])
    base_x_model.add_value_changed_fn(
        lambda m: (base_xy.__setitem__("x", float(m.get_value_as_float())), teleport_base()))
    base_y_model.add_value_changed_fn(
        lambda m: (base_xy.__setitem__("y", float(m.get_value_as_float())), teleport_base()))
    models = {}

    def sync_models() -> None:
        for name, model in models.items():
            model.set_value(float(targets[name]))

    def reset_nominal() -> None:
        for name in NON_LEG_JOINTS:
            targets[name] = float(pose["joints_deg"].get(name, 0.0))
        targets["J12_TORSO_YAW"] = 0.0
        targets["J41_HEAD_PITCH"] = base.HEAD_PITCH_DEG
        targets["J42_HEAD_YAW"] = 0.0
        sync_models()

    def zero_arms_hands() -> None:
        for name in base.ARM_JOINTS + base.HAND_JOINTS:
            targets[name] = 0.0
        targets["J12_TORSO_YAW"] = 0.0
        base.mirror_left_to_right(targets)
        sync_models()

    def add_row(name: str) -> None:
        lo, hi = limits.get(name, (-180.0, 180.0))
        model = ui.SimpleFloatModel(float(targets[name]))
        models[name] = model
        model.add_value_changed_fn(
            lambda m, n=name: targets.__setitem__(n, float(m.get_value_as_float()))
        )
        with ui.HStack(height=20):
            ui.Label(name, width=200, style={"font_size": 11})
            ui.FloatDrag(model=model, min=lo, max=hi, step=0.25)

    def record_seed() -> None:
        save_seed()

    window = ui.Window("T800 Pro teleop (table_3, policy legs)", width=470, height=700)
    with window.frame:
        with ui.VStack(spacing=4):
            with ui.HStack(height=26):
                ui.Label("Squat height target [m]", width=170, style={"font_size": 11})
                ui.FloatDrag(model=squat_model, min=lo_h, max=hi_h, step=0.005, width=180)
            with ui.HStack(height=26):
                ui.Label("Base X [m]", width=70, style={"font_size": 11})
                ui.FloatDrag(model=base_x_model, min=-1.0, max=-0.1, step=0.01, width=90)
                ui.Label("Base Y [m]", width=70, style={"font_size": 11})
                ui.FloatDrag(model=base_y_model, min=-0.4, max=0.4, step=0.01, width=90)
            with ui.HStack(height=28, spacing=4):
                ui.Button("Record seed", clicked_fn=record_seed)
                ui.Button("Reset nominal", clicked_fn=reset_nominal)
                ui.Button("Zero arms/hands", clicked_fn=zero_arms_hands)
                ui.Button("Respawn", clicked_fn=reset_robot)
            with ui.ScrollingFrame():
                with ui.VStack(spacing=2):
                    for title, names in base.JOINT_GROUPS:
                        frame = ui.CollapsableFrame(title)
                        with frame:
                            with ui.VStack(spacing=1):
                                for name in names:
                                    add_row(name)

    if not args.headless:
        base.set_viewport_camera()

    step = 0
    while app.is_running():
        desired = float(np.clip(squat_model.get_value_as_float(), lo_h, hi_h))
        if fallen():
            reset_robot()
        step_once(desired)
        push_non_leg()
        world.step(render=False)
        world.step(render=False)
        world.render()
        if step == 100:
            calibrate()
        if step % 100 == 0:
            z = float(art.get_world_pose()[0][2]) if art is not None else base_world_z()
            print(f"t={step * 0.01:5.1f}s base_z={z:.4f} target={target_h:.4f} "
                  f"err={(z - target_h) * 1000:+.1f} mm")
        step += 1

    app.close()


if __name__ == "__main__":
    main()
