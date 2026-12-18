"""众擎（EngineAI）T800 Pro 官方 ROS 2 SDK 适配层（对齐 engineai-robotics/engineai_ros2_workspace）。

模块职责（仿真在环与真机部署 100% 共用同一套控制端代码，`core/` 与 `eval/` 零修改）：
  1. 严格对齐众擎官方 ROS 2 协议：
       * 环境约定：`ROS_DOMAIN_ID=69`，`RMW_IMPLEMENTATION=rmw_cyclonedds_cpp`
       * 控制话题：`/hardware/joint_command`（50 DOF 全身关节数组：`position` [rad]、
         `velocity` [rad/s]、`feed_forward_torque` [N·m]、`stiffness` [N·m/rad]、
         `damping` [N·m/(rad/s)]、`parallel_parser_type`）
       * 状态反馈：`/hardware/joint_state`（位置 [rad]、速度 [rad/s]、实测力矩 [N·m]）
       * 头部相机：`/camera/left/image_raw` (`sensor_msgs/Image`, 640×544 RGB) 与
         `/camera/left/camera_info` (`sensor_msgs/CameraInfo`, 动态内参 `K`)
       * 底座与下肢协同：`/hardware/base_pose` (`geometry_msgs/PoseStamped`)、
         `/lower_body/command` 与 `/lower_body/status`
  2. 协议传输自适应：
       * 若宿主环境已编译众擎官方自定义消息包 `interface_protocol.msg.{JointCommand, JointState}`（真机环境），
         直接使用原生自定义消息收发；
       * 若仿真宿主未编译 `interface_protocol`（如云端 Ubuntu 24.04 + Isaac Sim 内置 Jazzy），自动回退到
         字段 100% 同构的 CycloneDDS 线协议（`std_msgs/String` 序列化 `JointCommand` JSON + 标准
         `sensor_msgs/JointState`），确保仿真在环与真机走完全一致的 50 DOF 弧度 + SI 刚度打包链路。
  3. 同步模式：
       * `sim_sync=True`（默认仿真在环）：与 `isaac_engineai_bridge.py` 逐拍握手（每帧指令均真实经
         ROS 2 CycloneDDS 跨进程收发），保证无丢帧、可复现物理；
       * `sim_sync=False`（`--real-time` 真机部署）：按 100 Hz 挂钟实时 `spin_once` 收发。
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .lower_body_bridge import LEG_SAFE_LIMITS_DEG
from ..core.kinematics_ik import ARM_L, ARM_R, CAMERA_LINK, HAND_L, HAND_R, URDFModel, WRIST_JOINTS
from ..core.transforms import make_T

# 众擎官方默认 ROS 2 通信配置（engineai-robotics/engineai_ros2_workspace）
ENGINEAI_DEFAULT_DOMAIN_ID = 69
ENGINEAI_DEFAULT_RMW = "rmw_cyclonedds_cpp"

TOPIC_JOINT_COMMAND = "/hardware/joint_command"
TOPIC_JOINT_OVERRIDE = "/motion/joint_override_command"
TOPIC_JOINT_STATE = "/hardware/joint_state"
TOPIC_MOTION_STATE = "/motion/motion_state"
TOPIC_SET_MOTION_STATE = "/motion/set_motion_state"
TOPIC_HEAD_CAMERA_IMAGE = "/camera/left/image_raw"
TOPIC_HEAD_CAMERA_COMPRESSED = "/camera/left/image_raw/compressed"
TOPIC_HEAD_CAMERA_INFO = "/camera/left/camera_info"
TOPIC_HEAD_CAMERA_REQUEST = "/camera/left/request"
TOPIC_BASE_POSE = "/hardware/base_pose"
TOPIC_LOWER_CMD = "/lower_body/command"
TOPIC_LOWER_STATUS = "/lower_body/status"
# 仅用于仿真审计记录与 5 张截图保存（严禁用于视觉定位，真机可不发布）
TOPIC_SIM_TABLE_GT = "/sim/table_pose_gt"
TOPIC_SIM_VERIFY_CMD = "/sim/verify_frame_cmd"
TOPIC_SIM_VERIFY_ACK = "/sim/verify_frame_ack"
TOPIC_SIM_SHUTDOWN = "/sim/shutdown"

CLASSIC_PARSER = 0
RL_PARSER = 1


def get_movable_joint_order(urdf: URDFModel) -> list[str]:
    """返回 URDF 中所有可动关节顺序（过滤 fixed 关节，严格对齐真机 43 DoF J00..J42 索引）。"""
    return [name for name, j in urdf.joints.items() if str(getattr(j, "jtype", "revolute")) != "fixed"]

_BUNDLED_ROS2_RCLPY_CANDIDATES = (
    "/root/venvs/isaacsim/lib/python3.12/site-packages/isaacsim/exts/isaacsim.ros2.core/jazzy/rclpy",
    "/home/aris/venvs/isaacsim/lib/python3.12/site-packages/isaacsim/exts/isaacsim.ros2.core/jazzy/rclpy",
)


def ensure_ros2_python_path() -> None:
    """若未 source 系统 /opt/ros，则自动挂载 Isaac Sim 内置 ROS 2 Jazzy 的 rclpy 路径。"""
    os.environ.setdefault("ROS_DOMAIN_ID", str(ENGINEAI_DEFAULT_DOMAIN_ID))
    os.environ.setdefault("RMW_IMPLEMENTATION", ENGINEAI_DEFAULT_RMW)
    try:
        import rclpy  # noqa: F401
        return
    except ImportError:
        pass
    for cand in _BUNDLED_ROS2_RCLPY_CANDIDATES:
        if Path(cand).is_dir() and cand not in sys.path:
            sys.path.insert(0, cand)
            return


def quat_xyzw_to_matrix(q: tuple[float, float, float, float]) -> np.ndarray:
    x, y, z, w = [float(v) for v in q]
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)


@dataclass
class EngineAIJointGains:
    """众擎 T800 Pro 官方上肢 PD 参数（对齐 t800pro/pd_joint_test.yaml，SI 单位：N·m/rad, N·m/(rad/s)）。"""
    arm_kp_rad: float = 120.0
    arm_kd_rad: float = 1.5
    wrist_kp_rad: float = 30.0
    wrist_kd_rad: float = 0.8
    finger_kp_rad: float = 20.0
    finger_kd_rad: float = 0.30   # [官方空摆值: 0.04] 接触抓取时适当加大手指阻尼，抑制 500 Hz 碰硬铝管时的弹性回弹尖峰
    torso_kp_rad: float = 200.0
    torso_kd_rad: float = 1.0
    head_kp_rad: float = 100.0
    head_kd_rad: float = 1.0


def build_upper_body_rad_dict(
    urdf: URDFModel,
    arm_L: np.ndarray,
    arm_R: np.ndarray,
    hand_L: np.ndarray,
    hand_R: np.ndarray,
    torso_yaw_rad: float | None = None,
    head_pitch_rad: float | None = None,
    head_yaw_rad: float | None = None,
) -> dict[str, float]:
    """将 `core/` 输出的左右臂/手弧度向量转为标准 `{关节名: 目标弧度}` 并按 URDF 限位裁剪。"""
    raw: dict[str, float] = {}
    for names, vals in ((ARM_L, arm_L), (ARM_R, arm_R), (HAND_L, hand_L), (HAND_R, hand_R)):
        for n, v in zip(names, vals):
            raw[n] = float(v)
    if torso_yaw_rad is not None:
        raw["J12_TORSO_YAW"] = float(torso_yaw_rad)
    if head_pitch_rad is not None:
        raw["J41_HEAD_PITCH"] = float(head_pitch_rad)
    if head_yaw_rad is not None:
        raw["J42_HEAD_YAW"] = float(head_yaw_rad)

    names_list = list(raw.keys())
    lo, hi = urdf.limits(names_list)
    return {
        n: float(np.clip(raw[n], lo[i], hi[i]))
        for i, n in enumerate(names_list)
    }


def pack_engineai_joint_command_payload(
    joint_order: list[str],
    targets_rad: dict[str, float],
    current_q_rad: dict[str, float] | None = None,
    gains: EngineAIJointGains | None = None,
    parallel_parser_type: int = CLASSIC_PARSER,
    seq: int = 0,
    gain_scale: float = 1.0,
    ff_torques_nm: dict[str, float] | None = None,
) -> dict[str, Any]:
    """按众擎 `JointCommand.msg` 协议打包全机关节指令字典（纯 Python，可离线单测）。"""
    g = gains or EngineAIJointGains()
    g_scale = max(0.05, float(gain_scale))
    cur = current_q_rad or {}
    ff_map = ff_torques_nm or {}
    wrist_set = set(WRIST_JOINTS)
    hand_set = set(HAND_L + HAND_R)
    arm_set = set(ARM_L + ARM_R) - wrist_set

    positions, velocities, ff_torques, kps, kds = [], [], [], [], []
    for jn in joint_order:
        if jn in targets_rad:
            pos = float(targets_rad[jn])
            if jn in LEG_SAFE_LIMITS_DEG:
                lo_d, hi_d = LEG_SAFE_LIMITS_DEG[jn]
                pos = float(np.clip(pos, math.radians(lo_d), math.radians(hi_d)))
            if jn in hand_set:
                kp, kd = g.finger_kp_rad * g_scale, g.finger_kd_rad * g_scale
            elif jn in wrist_set:
                kp, kd = g.wrist_kp_rad * g_scale, g.wrist_kd_rad * g_scale
            elif jn in arm_set:
                kp, kd = g.arm_kp_rad * g_scale, g.arm_kd_rad * g_scale
            elif jn == "J12_TORSO_YAW":
                kp, kd = g.torso_kp_rad * g_scale, g.torso_kd_rad * g_scale
            else:
                kp, kd = g.head_kp_rad * g_scale, g.head_kd_rad * g_scale
            ff = float(ff_map.get(jn, 0.0))
        else:
            # 未由上肢控制的关节（如下肢 12 关节）保持当前位姿且增益置 0，交由下肢控制器接管
            pos = float(cur.get(jn, 0.0))
            kp, kd = 0.0, 0.0
            ff = 0.0
        positions.append(pos)
        velocities.append(0.0)
        ff_torques.append(ff)
        kps.append(kp)
        kds.append(kd)

    return {
        "seq": int(seq),
        "joint_names": list(joint_order),
        "position": positions,
        "velocity": velocities,
        "feed_forward_torque": ff_torques,
        "torque": list(ff_torques),
        "stiffness": kps,
        "damping": kds,
        "parallel_parser_type": int(parallel_parser_type),
    }


def pack_engineai_override_command_payload(
    joint_order: list[str],
    targets_rad: dict[str, float],
    gains: EngineAIJointGains | None = None,
    seq: int = 0,
    gain_scale: float = 1.0,
    ff_torques_nm: dict[str, float] | None = None,
) -> dict[str, Any]:
    """按众擎官方 `JointOverrideCommand.msg` 打包纯上肢+灵巧手覆盖指令（绝不包含下肢 12 关节）。

    配合真机 `lower_body_balance`（下肢平衡、上肢低阻尼）模式使用：
      * 仅填充 `joint_indices`（上肢 J12..J42 对应序号）与等长目标位置/速度/前馈重力补偿力矩/刚度/阻尼；
      * 显式过滤任何属于下肢 `LEG_SAFE_LIMITS_DEG` 的关节，从协议层彻底杜绝误覆盖下肢平衡控制。
    """
    g = gains or EngineAIJointGains()
    g_scale = max(0.05, float(gain_scale))
    ff_map = ff_torques_nm or {}
    wrist_set = set(WRIST_JOINTS)
    hand_set = set(HAND_L + HAND_R)
    arm_set = set(ARM_L + ARM_R) - wrist_set

    indices: list[int] = []
    names: list[str] = []
    positions: list[float] = []
    velocities: list[float] = []
    ff_torques: list[float] = []
    kps: list[float] = []
    kds: list[float] = []

    for idx, jn in enumerate(joint_order):
        if jn not in targets_rad or jn in LEG_SAFE_LIMITS_DEG:
            continue
        pos = float(targets_rad[jn])
        if jn in hand_set:
            kp, kd = g.finger_kp_rad * g_scale, g.finger_kd_rad * g_scale
        elif jn in wrist_set:
            kp, kd = g.wrist_kp_rad * g_scale, g.wrist_kd_rad * g_scale
        elif jn in arm_set:
            kp, kd = g.arm_kp_rad * g_scale, g.arm_kd_rad * g_scale
        elif jn == "J12_TORSO_YAW":
            kp, kd = g.torso_kp_rad * g_scale, g.torso_kd_rad * g_scale
        else:
            kp, kd = g.head_kp_rad * g_scale, g.head_kd_rad * g_scale
        indices.append(int(idx))
        names.append(jn)
        positions.append(pos)
        velocities.append(0.0)
        ff_torques.append(float(ff_map.get(jn, 0.0)))
        kps.append(kp)
        kds.append(kd)

    return {
        "seq": int(seq),
        "mode": "override",
        "weight": 1.0,
        "joint_indices": indices,
        "joint_names": names,
        "target_positions": positions,
        "target_velocities": velocities,
        "feed_forward_torque": ff_torques,
        "torque": list(ff_torques),
        "stiffness": kps,
        "damping": kds,
    }


class EngineAIRos2LowerBodyBridge:
    """经 ROS 2 话题协同的下肢接口封装（仿真在环与真机共用 `/lower_body/command` & `/lower_body/status`）。"""

    def __init__(
        self,
        table_cfg: dict,
        pub_lower_cmd: Any,
        fixed_target_z: float | None = None,
        disabled: bool = False,
    ):
        sim_cfg = table_cfg["sim"]
        self.disabled = bool(disabled)
        self.min_safe_z = float(sim_cfg.get("min_safe_base_z_m", 0.62))
        self.max_safe_z = float(sim_cfg.get("max_base_z_m", 1.01))
        self.desired_z = float(fixed_target_z) if fixed_target_z is not None else float(
            table_cfg["scene"]["base_default_xyz_m"][2]
        )
        self._pub_lower_cmd = pub_lower_cmd
        self._height_rate = 0.08
        self._status: dict[str, Any] = {
            "leg_mode": "lower_body_balance" if self.disabled else "engineai_ros2",
            "base_z": round(self.desired_z, 4),
            "target_z": round(self.desired_z, 4),
            "ramped_z": round(self.desired_z, 4),
            "err_z_mm": 0.0,
            "is_reached": True,
            "is_stable": True,
            "stable_ticks": 25,
            "fault": False,
        }

    def update_from_ros(self, status_dict: dict[str, Any]) -> None:
        self._status = dict(status_dict)

    def _publish_cmd(self, payload: dict[str, Any]) -> None:
        if self.disabled or self._pub_lower_cmd is None:
            return
        from std_msgs.msg import String
        msg = String()
        msg.data = json.dumps(payload)
        self._pub_lower_cmd.publish(msg)

    def set_height_rate(self, rate_mps: float) -> None:
        self._height_rate = max(0.01, float(rate_mps))
        if not self.disabled:
            self._publish_cmd({"op": "set_height_rate", "rate_mps": self._height_rate})

    def request_target_base_z(self, target_z: float) -> dict:
        if self.disabled:
            cur_z = float(self._status.get("base_z", self.desired_z))
            return {
                "accepted": False,
                "reason": "upper_body_only_lower_disabled",
                "target_base_z_m": round(cur_z, 4),
            }
        raw = float(target_z)
        clamped = float(np.clip(raw, self.min_safe_z, self.max_safe_z))
        self.desired_z = clamped
        self._status["is_stable"] = False
        self._status["is_reached"] = False
        self._publish_cmd({"op": "request_target_base_z", "target_base_z": clamped})
        return {
            "accepted": True,
            "requested_target_z_m": round(raw, 4),
            "target_base_z_m": round(clamped, 4),
            "clamped_by_safety_limit": abs(clamped - raw) > 1e-6,
            "min_safe_z_m": self.min_safe_z,
            "max_safe_z_m": self.max_safe_z,
        }

    def request_base_adjust(self, dz: float, dx: float = 0.0, dy: float = 0.0, dyaw: float = 0.0) -> dict:
        if self.disabled:
            cur_z = float(self._status.get("base_z", self.desired_z))
            return {"accepted": False, "reason": "upper_body_only_lower_disabled", "target_base_z_m": round(cur_z, 4)}
        self._status["is_stable"] = False
        self._status["is_reached"] = False
        self._publish_cmd({
            "op": "request_base_adjust",
            "dz": float(dz),
            "dx": float(dx),
            "dy": float(dy),
            "dyaw": float(dyaw),
        })
        cur_z = float(self._status.get("base_z", self.desired_z))
        clamped = float(np.clip(cur_z + float(dz), self.min_safe_z, self.max_safe_z))
        self.desired_z = clamped
        return {"accepted": True, "target_base_z_m": round(clamped, 4)}

    def get_lower_body_status(self) -> dict:
        return dict(self._status)


class EngineAIRos2Env:
    """众擎 T800 Pro 官方 ROS 2 SDK 环境封装（仿真在环与真机 100% 同一套实现）。"""

    def __init__(
        self,
        table_cfg: dict,
        urdf: URDFModel,
        gains: EngineAIJointGains | None = None,
        fixed_lower_z: float | None = None,
        sim_sync: bool = True,
        connect_timeout_s: float = 60.0,
        upper_body_only: bool = False,
        cmd_mode: str = "auto",
        gain_scale: float = 1.0,
        camera_topic: str = TOPIC_HEAD_CAMERA_IMAGE,
        camera_info_topic: str = TOPIC_HEAD_CAMERA_INFO,
        override_topic: str = TOPIC_JOINT_OVERRIDE,
        use_yaml_camera_info: bool = False,
    ):
        ensure_ros2_python_path()
        try:
            import rclpy
            from geometry_msgs.msg import PoseStamped
            from sensor_msgs.msg import CameraInfo, CompressedImage, Image, JointState as StdJointState
            from std_msgs.msg import String
        except ImportError as exc:
            raise RuntimeError(
                "未检测到 ROS 2 (rclpy)。请确保已安装 ROS 2 或使用 /root/venvs/isaacsim/bin/python 并设置 "
                "LD_LIBRARY_PATH=.../isaacsim.ros2.core/jazzy/lib。"
            ) from exc

        self._native_idl = False
        self._NativeJointOverrideCommand = None
        self._NativeMotionState = None
        try:
            from interface_protocol.msg import JointCommand as NativeJointCommand
            from interface_protocol.msg import JointState as NativeJointState
            self._native_idl = True
        except ImportError:
            NativeJointCommand = None
            NativeJointState = None
        try:
            from interface_protocol.msg import JointOverrideCommand as NativeJointOverrideCommand
            self._NativeJointOverrideCommand = NativeJointOverrideCommand
        except ImportError:
            pass
        try:
            from interface_protocol.msg import MotionState as NativeMotionState
            self._NativeMotionState = NativeMotionState
        except ImportError:
            pass

        self.table_cfg = table_cfg
        self.urdf = urdf
        self.gains = gains or EngineAIJointGains()
        self.gain_scale = max(0.05, float(gain_scale))
        self.joint_order = get_movable_joint_order(urdf)
        self.sim_sync = bool(sim_sync)
        self.upper_body_only = bool(upper_body_only)
        if cmd_mode == "auto":
            self.cmd_mode = "override" if self.upper_body_only else "joint_command"
        else:
            self.cmd_mode = str(cmd_mode)
        self.camera_topic = str(camera_topic)
        self.camera_info_topic = str(camera_info_topic)
        self.override_topic = str(override_topic)
        self.use_yaml_camera_info = bool(use_yaml_camera_info)

        self._rclpy = rclpy
        self._String = String
        self._NativeJointCommand = NativeJointCommand

        if not rclpy.ok():
            rclpy.init()
        self.node = rclpy.create_node("t800_grasp_engineai_sdk_controller")

        # 发布端：按 cmd_mode 选择官方上肢覆盖话题（lower_body_balance）或底层全机 JointCommand
        self._pub_cmd = None
        self._pub_override = None
        if self._native_idl:
            self.node.create_subscription(NativeJointState, TOPIC_JOINT_STATE, self._on_joint_state, 10)
        else:
            self.node.create_subscription(StdJointState, TOPIC_JOINT_STATE, self._on_joint_state, 10)

        if self.cmd_mode == "override":
            if self._NativeJointOverrideCommand is not None:
                self._pub_override = self.node.create_publisher(
                    self._NativeJointOverrideCommand, self.override_topic, 10
                )
                proto_desc = f"native interface_protocol/JointOverrideCommand -> {self.override_topic}"
            else:
                self._pub_override = self.node.create_publisher(String, self.override_topic, 10)
                proto_desc = f"wire-compatible JointOverrideCommand(upper-only J12..J42) -> {self.override_topic}"
        else:
            if self._native_idl:
                self._pub_cmd = self.node.create_publisher(NativeJointCommand, TOPIC_JOINT_COMMAND, 10)
                proto_desc = f"native interface_protocol/JointCommand -> {TOPIC_JOINT_COMMAND}"
            else:
                self._pub_cmd = self.node.create_publisher(String, TOPIC_JOINT_COMMAND, 10)
                proto_desc = f"wire-compatible JointCommand(43-DOF rad/SI) -> {TOPIC_JOINT_COMMAND}"

        self._pub_lower_cmd = None if self.upper_body_only else self.node.create_publisher(String, TOPIC_LOWER_CMD, 10)
        self._pub_cam_req = self.node.create_publisher(String, TOPIC_HEAD_CAMERA_REQUEST, 10)
        self._pub_verify_cmd = self.node.create_publisher(String, TOPIC_SIM_VERIFY_CMD, 10)
        self._pub_shutdown = self.node.create_publisher(String, TOPIC_SIM_SHUTDOWN, 10)

        # 订阅端：底座 6D 位姿、头部相机 RGB/内参、下肢状态、运动状态机、仿真真值表位姿（仅审计）
        self.node.create_subscription(PoseStamped, TOPIC_BASE_POSE, self._on_base_pose, 10)
        self.node.create_subscription(Image, self.camera_topic, self._on_camera_image, 5)
        cam_comp_topic = (
            f"{self.camera_topic}/compressed"
            if not self.camera_topic.endswith("/compressed")
            else self.camera_topic
        )
        self.node.create_subscription(CompressedImage, cam_comp_topic, self._on_camera_compressed, 5)
        self.node.create_subscription(CameraInfo, self.camera_info_topic, self._on_camera_info, 5)
        self.node.create_subscription(String, TOPIC_LOWER_STATUS, self._on_lower_status, 10)
        self.node.create_subscription(PoseStamped, TOPIC_SIM_TABLE_GT, self._on_table_gt, 10)
        self.node.create_subscription(String, TOPIC_SIM_VERIFY_ACK, self._on_verify_ack, 10)
        if self._NativeMotionState is not None:
            self.node.create_subscription(self._NativeMotionState, TOPIC_MOTION_STATE, self._on_motion_state, 10)

        self._latest_q: dict[str, float] = {}
        self._latest_tau: dict[str, float] = {}
        self._latest_tick_id: int = -1
        self._latest_motion_state: str | None = None
        self._cmd_seq: int = 0
        self._pending_targets_rad: dict[str, float] | None = None

        self._base_T = make_T(np.eye(3), [0.0, 0.0, float(fixed_lower_z or table_cfg["scene"]["base_default_xyz_m"][2])])
        self._table_gt_T = make_T(np.eye(3), table_cfg["scene"]["table_world_xyz_m"])
        self.has_gt_table_pose: bool = False
        self._latest_image: np.ndarray | None = None
        self._latest_image_seq: int = -1
        self._cam_req_seq: int = 0
        self._K_dyn: np.ndarray | None = None
        if self.use_yaml_camera_info:
            cam_cfg = table_cfg["camera"]
            self._K_dyn = np.array([
                [float(cam_cfg["fx"]), 0.0, float(cam_cfg["cx"])],
                [0.0, float(cam_cfg["fy"]), float(cam_cfg["cy"])],
                [0.0, 0.0, 1.0],
            ], dtype=np.float64)
        self._verify_ack_seq: int = -1
        self._verify_req_seq: int = 0

        self._torso_yaw_rad = 0.0
        self._head_pitch_rad = float(table_cfg["scene"]["head_pitch_rad"])
        self._head_yaw_rad = float(table_cfg["scene"]["head_yaw_rad"])

        self.lower_bridge = EngineAIRos2LowerBodyBridge(
            table_cfg=table_cfg,
            pub_lower_cmd=self._pub_lower_cmd,
            fixed_target_z=fixed_lower_z,
            disabled=self.upper_body_only,
        )

        print(
            f"[EngineAI-SDK] 控制器已启动: DOMAIN_ID={os.environ.get('ROS_DOMAIN_ID')} "
            f"RMW={os.environ.get('RMW_IMPLEMENTATION')} mode={'sim_sync' if self.sim_sync else 'real_time'} "
            f"upper_only={self.upper_body_only} gain_scale={self.gain_scale:.2f} "
            f"protocol=({proto_desc}) dof={len(self.joint_order)}",
            flush=True,
        )
        if self.upper_body_only and not self.sim_sync:
            print(
                "[EngineAI-SDK][SAFE] 真机纯上肢模式已激活：绝不发送下肢关节指令（J00..J11）。"
                "请先确认真机已挂龙门架且处于众擎 lower_body_balance（下肢平衡、上肢低阻尼）状态！",
                flush=True,
            )
        self._wait_for_hardware_ready(connect_timeout_s)

    def _wait_for_hardware_ready(self, timeout_s: float) -> None:
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout_s:
            self._rclpy.spin_once(self.node, timeout_sec=0.05)
            cam_ready = (self._K_dyn is not None) or self.use_yaml_camera_info
            if self._latest_q and cam_ready:
                print(
                    f"[EngineAI-SDK] 已握手连通硬件/仿真桥: joints={len(self._latest_q)} "
                    f"base_z={self._base_T[2,3]:.4f}m fx={self._K_dyn[0,0]:.2f} "
                    f"motion_state={self._latest_motion_state or 'N/A'} has_gt={self.has_gt_table_pose}",
                    flush=True,
                )
                return
        raise RuntimeError(
            f"等待 {timeout_s:.0f}s 仍未收到 {TOPIC_JOINT_STATE} / {self.camera_info_topic}；"
            f"请确认已启动 isaac_engineai_bridge.py 或已接入真机 ROS_DOMAIN_ID=69 网络"
            f"（若真机不发布 CameraInfo 可加 --use-yaml-camera-info）。"
        )

    # ---- ROS 2 回调 ---------------------------------------------------------
    def _on_joint_state(self, msg: Any) -> None:
        names = getattr(msg, "name", None) or self.joint_order
        pos = getattr(msg, "position", [])
        eff = getattr(msg, "torque", None) or getattr(msg, "effort", [])
        for i, n in enumerate(names):
            if i < len(pos):
                self._latest_q[n] = float(pos[i])
            if i < len(eff):
                self._latest_tau[n] = float(eff[i])
        fid = getattr(getattr(msg, "header", None), "frame_id", "")
        if isinstance(fid, str) and fid.startswith("tick_"):
            try:
                self._latest_tick_id = int(fid.split("_", 1)[1])
            except ValueError:
                pass

    def _on_base_pose(self, msg: Any) -> None:
        p = msg.pose.position
        q = msg.pose.orientation
        self._base_T = make_T(quat_xyzw_to_matrix((q.x, q.y, q.z, q.w)), [p.x, p.y, p.z])

    def _on_table_gt(self, msg: Any) -> None:
        p = msg.pose.position
        q = msg.pose.orientation
        self._table_gt_T = make_T(quat_xyzw_to_matrix((q.x, q.y, q.z, q.w)), [p.x, p.y, p.z])
        self.has_gt_table_pose = True

    def _on_motion_state(self, msg: Any) -> None:
        for attr in ("current_motion_task", "motion_state", "state", "name"):
            if hasattr(msg, attr):
                self._latest_motion_state = str(getattr(msg, attr))
                return

    def _on_lower_status(self, msg: Any) -> None:
        try:
            self.lower_bridge.update_from_ros(json.loads(msg.data))
        except Exception:  # noqa: BLE001
            pass

    def _on_camera_info(self, msg: Any) -> None:
        if len(msg.k) == 9 and msg.k[0] > 0:
            self._K_dyn = np.asarray(msg.k, dtype=np.float64).reshape(3, 3)

    def _on_camera_image(self, msg: Any) -> None:
        arr = np.frombuffer(msg.data, dtype=np.uint8)
        h, w = int(msg.height), int(msg.width)
        enc = str(getattr(msg, "encoding", "rgb8")).lower()
        img_rgb = None
        if enc in ("rgb8", "bgr8") and arr.size == h * w * 3:
            img = arr.reshape((h, w, 3))
            img_rgb = img[:, :, ::-1].copy() if enc == "bgr8" else img.copy()
        elif enc in ("rgba8", "bgra8") and arr.size == h * w * 4:
            img = arr.reshape((h, w, 4))[:, :, :3]
            img_rgb = img[:, :, ::-1].copy() if enc == "bgra8" else img.copy()
        elif enc == "mono8" and arr.size == h * w:
            gray = arr.reshape((h, w))
            img_rgb = np.stack([gray, gray, gray], axis=-1)
        elif arr.size == h * w * 3:
            img_rgb = arr.reshape((h, w, 3)).copy()
        if img_rgb is not None:
            self._latest_image = img_rgb
            fid = getattr(msg.header, "frame_id", "")
            if fid.startswith("cam_"):
                try:
                    self._latest_image_seq = int(fid.split("_", 1)[1])
                except ValueError:
                    self._latest_image_seq += 1
            else:
                self._latest_image_seq += 1

    def _on_camera_compressed(self, msg: Any) -> None:
        import cv2
        buf = np.frombuffer(msg.data, dtype=np.uint8)
        bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if bgr is not None and bgr.size > 0:
            self._latest_image = bgr[:, :, ::-1].copy()  # BGR -> RGB
            fid = getattr(msg.header, "frame_id", "")
            if fid.startswith("cam_"):
                try:
                    self._latest_image_seq = int(fid.split("_", 1)[1])
                except ValueError:
                    self._latest_image_seq += 1
            else:
                self._latest_image_seq += 1

    def _on_verify_ack(self, msg: Any) -> None:
        try:
            d = json.loads(msg.data)
            self._verify_ack_seq = int(d.get("seq", -1))
        except Exception:  # noqa: BLE001
            pass

    # ---- 与 IsaacGraspEnv 完全一致的对外控制/观测接口 -----------------------
    def set_upper_body_targets_rad(
        self,
        arm_L: np.ndarray,
        arm_R: np.ndarray,
        hand_L: np.ndarray,
        hand_R: np.ndarray,
    ) -> None:
        self._pending_targets_rad = build_upper_body_rad_dict(
            self.urdf,
            arm_L,
            arm_R,
            hand_L,
            hand_R,
            torso_yaw_rad=self._torso_yaw_rad,
            head_pitch_rad=self._head_pitch_rad,
            head_yaw_rad=self._head_yaw_rad,
        )

    def set_torso_yaw_rad(self, yaw_rad: float) -> None:
        self._torso_yaw_rad = float(yaw_rad)

    def set_payload_mass_kg(self, total_mass_kg: float) -> None:
        """设置全身抬升阶段双腕共同承担的外部负载质量（kg，纯上肢模式始终为 0.0）。"""
        self._payload_mass_kg = max(0.0, float(total_mass_kg))

    def _publish_joint_command(self, seq: int) -> None:
        targets = self._pending_targets_rad or {
            "J12_TORSO_YAW": self._torso_yaw_rad,
            "J41_HEAD_PITCH": self._head_pitch_rad,
            "J42_HEAD_YAW": self._head_yaw_rad,
        }
        # 基于 URDF 惯量计算双臂 14 关节（肩/肘/腕）静态重力补偿前馈力矩，消除官方实机软 PD 下的手臂自重下垂
        q_gc = dict(self._latest_q)
        q_gc.update(targets)
        g_base = self._base_T[:3, :3].T @ np.array([0.0, 0.0, -9.81], dtype=float)
        ff_torques = self.urdf.gravity_torques(ARM_L + ARM_R, q_gc, g_base=g_base)
        # 全身抬升/保持阶段叠加外部负载（如 10 kg 桌子，每腕 5 kg）前馈补偿，仅作用于大臂 10 关节，绝不叠加到手腕/手指
        payload_kg = float(getattr(self, "_payload_mass_kg", 0.0))
        if payload_kg > 1e-4 and not self.upper_body_only:
            half_m = 0.5 * payload_kg
            extra_m = {
                "LINK_WRIST_ROLL_L": (half_m, (0.0, 0.0, 0.0)),
                "LINK_WRIST_ROLL_R": (half_m, (0.0, 0.0, 0.0)),
            }
            arm_big = ARM_L[:5] + ARM_R[:5]
            ff_with_load = self.urdf.gravity_torques(arm_big, q_gc, g_base=g_base, extra_link_masses=extra_m)
            for jn in arm_big:
                ff_torques[jn] = ff_with_load[jn]

        if self.cmd_mode == "override":
            payload = pack_engineai_override_command_payload(
                self.joint_order,
                targets,
                self.gains,
                seq=seq,
                gain_scale=self.gain_scale,
                ff_torques_nm=ff_torques,
            )
            if self._NativeJointOverrideCommand is not None:
                msg = self._NativeJointOverrideCommand()
                if hasattr(msg, "weight"):
                    msg.weight = float(payload["weight"])
                if hasattr(msg, "joint_indices"):
                    msg.joint_indices = payload["joint_indices"]
                for attr in ("position", "target_positions", "positions"):
                    if hasattr(msg, attr):
                        setattr(msg, attr, payload["target_positions"])
                        break
                for attr in ("velocity", "target_velocities", "velocities"):
                    if hasattr(msg, attr):
                        setattr(msg, attr, payload["target_velocities"])
                        break
                if hasattr(msg, "feed_forward_torque"):
                    msg.feed_forward_torque = payload["feed_forward_torque"]
                if hasattr(msg, "torque"):
                    msg.torque = payload["torque"]
                if hasattr(msg, "stiffness"):
                    msg.stiffness = payload["stiffness"]
                if hasattr(msg, "damping"):
                    msg.damping = payload["damping"]
                self._pub_override.publish(msg)
            else:
                msg = self._String()
                msg.data = json.dumps(payload)
                self._pub_override.publish(msg)
            return

        payload = pack_engineai_joint_command_payload(
            self.joint_order,
            targets,
            self._latest_q,
            self.gains,
            CLASSIC_PARSER,
            seq=seq,
            gain_scale=self.gain_scale,
            ff_torques_nm=ff_torques,
        )
        if self._native_idl:
            msg = self._NativeJointCommand()
            msg.position = payload["position"]
            msg.velocity = payload["velocity"]
            msg.feed_forward_torque = payload["feed_forward_torque"]
            if hasattr(msg, "torque"):
                msg.torque = payload["torque"]
            msg.stiffness = payload["stiffness"]
            msg.damping = payload["damping"]
            if hasattr(msg, "parallel_parser_type"):
                msg.parallel_parser_type = payload["parallel_parser_type"]
            self._pub_cmd.publish(msg)
        else:
            msg = self._String()
            msg.data = json.dumps(payload)
            self._pub_cmd.publish(msg)

    def step_control(self) -> None:
        self._cmd_seq += 1
        seq = self._cmd_seq
        self._publish_joint_command(seq)
        if self.sim_sync:
            t0 = time.monotonic()
            while self._latest_tick_id < seq:
                self._rclpy.spin_once(self.node, timeout_sec=0.005)
                if time.monotonic() - t0 > 45.0:
                    raise RuntimeError(f"等待仿真桥步进回执超时 (seq={seq}, last_tick={self._latest_tick_id})")
        else:
            dt = 1.0 / float(self.table_cfg["sim"]["control_hz"])
            t_end = time.monotonic() + dt
            while time.monotonic() < t_end:
                self._rclpy.spin_once(self.node, timeout_sec=max(0.001, t_end - time.monotonic()))

    def get_base_world_pose(self) -> np.ndarray:
        return self._base_T.copy()

    def get_table_world_pose(self) -> np.ndarray:
        return self._table_gt_T.copy()

    def get_camera_pose_in_base(self) -> np.ndarray:
        q_head = {
            "J12_TORSO_YAW": float(self._latest_q.get("J12_TORSO_YAW", self._torso_yaw_rad)),
            "J41_HEAD_PITCH": float(self._latest_q.get("J41_HEAD_PITCH", self._head_pitch_rad)),
            "J42_HEAD_YAW": float(self._latest_q.get("J42_HEAD_YAW", self._head_yaw_rad)),
        }
        return self.urdf.fk(CAMERA_LINK, q_head)

    def get_camera_intrinsics(self) -> np.ndarray | None:
        return None if self._K_dyn is None else self._K_dyn.copy()

    def get_head_camera_image(self) -> np.ndarray:
        if self.sim_sync:
            self._cam_req_seq += 1
            req_id = self._cam_req_seq
            msg = self._String()
            msg.data = json.dumps({"seq": req_id})
            self._pub_cam_req.publish(msg)
            t0 = time.monotonic()
            while self._latest_image_seq < req_id:
                self._rclpy.spin_once(self.node, timeout_sec=0.01)
                if time.monotonic() - t0 > 45.0:
                    raise RuntimeError(f"等待头部相机帧超时 (req={req_id})")
        else:
            t0 = time.monotonic()
            while self._latest_image is None and time.monotonic() - t0 < 5.0:
                self._rclpy.spin_once(self.node, timeout_sec=0.01)
            if self._latest_image is None:
                raise RuntimeError(f"尚未收到真机头部相机图像（话题 {self.camera_topic}）")
        return self._latest_image.copy()

    def capture_verify_frame(self, save_path: Path | str, caption: str = "") -> Path | None:
        if not self.sim_sync:
            return None
        self._verify_req_seq += 1
        seq = self._verify_req_seq
        msg = self._String()
        msg.data = json.dumps({"seq": seq, "save_path": str(save_path), "caption": caption})
        self._pub_verify_cmd.publish(msg)
        t0 = time.monotonic()
        while self._verify_ack_seq < seq and time.monotonic() - t0 < 15.0:
            self._rclpy.spin_once(self.node, timeout_sec=0.01)
        return Path(save_path)

    def get_finger_torques_nm(self) -> dict[str, float]:
        return {n: float(self._latest_tau.get(n, 0.0)) for n in HAND_L + HAND_R}

    def get_wrist_torques_nm(self) -> dict[str, float]:
        return {n: float(self._latest_tau.get(n, 0.0)) for n in WRIST_JOINTS}

    def get_contact_forces(self) -> dict[str, dict[str, tuple[float, float]]]:
        f_torq = self.get_finger_torques_nm()
        out: dict[str, dict[str, tuple[float, float]]] = {"L": {}, "R": {}}
        for side, hlist in (("L", HAND_L), ("R", HAND_R)):
            out[side]["THUMB"] = (abs(f_torq[hlist[1]]) / 0.04, abs(f_torq[hlist[0]]) / 0.06)
            out[side]["INDEX"] = (abs(f_torq[hlist[3]]) / 0.04, abs(f_torq[hlist[4]]) / 0.04)
            out[side]["MIDDLE"] = (abs(f_torq[hlist[5]]) / 0.04, abs(f_torq[hlist[6]]) / 0.04)
            out[side]["PALM"] = (0.0, 0.0)
        return out

    def close(self) -> None:
        if self.sim_sync:
            try:
                msg = self._String()
                msg.data = json.dumps({"shutdown": True})
                self._pub_shutdown.publish(msg)
                self._rclpy.spin_once(self.node, timeout_sec=0.05)
            except Exception:  # noqa: BLE001
                pass
        self.node.destroy_node()
        if self._rclpy.ok():
            self._rclpy.shutdown()
