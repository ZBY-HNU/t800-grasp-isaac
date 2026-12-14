"""众擎（EngineAI）T800 Pro 官方 ROS 2 SDK 适配层（对齐 engineai-robotics/engineai_ros2_workspace）。

模块职责（部署真机时替换 `adapters/isaac_env.py`，`core/` 与 `eval/` 零修改）：
  1. 严格对齐众擎官方 ROS 2 协议：
       * 控制话题：`/hardware/joint_command`（消息类型：`JointCommand.msg`）
       * 状态反馈：`/hardware/joint_state`（消息类型：`JointState.msg`）
       * 字段约定：`position` [rad]、`velocity` [rad/s]、`feed_forward_torque` [N·m]、
         `stiffness` [N·m/rad]、`damping` [N·m/(rad/s)]、`parallel_parser_type`
         （`0 = CLASSIC_PARSER`, `1 = RL_PARSER`）
       * 环境约定：`ROS_DOMAIN_ID=69`，`RMW_IMPLEMENTATION=rmw_cyclonedds_cpp`
  2. 接收 `core/` 输出的标准 `{关节名: 目标弧度}`（经 URDF 限位裁剪），按全机 43 DoF 关节顺序
     组装为标准 `JointCommand` 消息并附带安全力矩/刚度参数下发；
  3. 预留 `EngineAIRos2LowerBodyBridge` 与下肢同事封装对接（`request_target_base_z` /
     `get_lower_body_status`）。
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Any

import numpy as np
from .lower_body_bridge import LEG_SAFE_LIMITS_DEG

from ..core.kinematics_ik import ARM_L, ARM_R, HAND_L, HAND_R, URDFModel, WRIST_JOINTS
from ..core.transforms import make_T

# 众擎官方默认 ROS 2 通信配置（engineai-robotics/engineai_ros2_workspace）
ENGINEAI_DEFAULT_DOMAIN_ID = 69
ENGINEAI_DEFAULT_RMW = "rmw_cyclonedds_cpp"
TOPIC_JOINT_COMMAND = "/hardware/joint_command"
TOPIC_JOINT_STATE = "/hardware/joint_state"
TOPIC_HEAD_CAMERA_IMAGE = "/camera/left/image_raw"
TOPIC_HEAD_CAMERA_INFO = "/camera/left/camera_info"

CLASSIC_PARSER = 0
RL_PARSER = 1


@dataclass
class EngineAIJointGains:
    """众擎真机上肢柔顺 PD 参数（SI 国际单位：N·m/rad, N·m/(rad/s)）。"""
    arm_kp_rad: float = 120.0
    arm_kd_rad: float = 6.0
    wrist_kp_rad: float = 40.0
    wrist_kd_rad: float = 3.0
    finger_kp_rad: float = 15.0
    finger_kd_rad: float = 1.0
    torso_kp_rad: float = 120.0
    torso_kd_rad: float = 5.0
    head_kp_rad: float = 40.0
    head_kd_rad: float = 2.0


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
) -> dict[str, Any]:
    """按众擎 `JointCommand.msg` 协议打包全机关节指令字典（纯 Python，可离线单测）。"""
    g = gains or EngineAIJointGains()
    cur = current_q_rad or {}
    wrist_set = set(WRIST_JOINTS)
    hand_set = set(HAND_L + HAND_R)
    arm_set = set(ARM_L + ARM_R) - wrist_set

    positions, velocities, ff_torques, kps, kds = [], [], [], [], []
    for jn in joint_order:
        if jn in targets_rad:
            pos = float(targets_rad[jn])
            if jn in hand_set:
                kp, kd = g.finger_kp_rad, g.finger_kd_rad
            elif jn in wrist_set:
                kp, kd = g.wrist_kp_rad, g.wrist_kd_rad
            elif jn in arm_set:
                kp, kd = g.arm_kp_rad, g.arm_kd_rad
            elif jn == "J12_TORSO_YAW":
                kp, kd = g.torso_kp_rad, g.torso_kd_rad
            else:
                kp, kd = g.head_kp_rad, g.head_kd_rad
        else:
            # 未由上肢控制的关节（如下肢 12 关节）保持当前位姿且增益置 0，交由下肢控制器接管
            pos = float(cur.get(jn, 0.0))
            kp, kd = 0.0, 0.0
        positions.append(pos)
        velocities.append(0.0)
        ff_torques.append(0.0)
        kps.append(kp)
        kds.append(kd)

    return {
        "joint_names": list(joint_order),
        "position": positions,
        "velocity": velocities,
        "feed_forward_torque": ff_torques,
        "stiffness": kps,
        "damping": kds,
        "parallel_parser_type": int(parallel_parser_type),
    }


class EngineAIRos2LowerBodyBridge:
    """真机下肢协同桥接占位封装（待同事提供真机下肢话题/服务后直接接入）。"""

    def __init__(self, table_cfg: dict, fixed_target_z: float | None = None):
        sim_cfg = table_cfg["sim"]
        self.min_safe_z = float(sim_cfg.get("min_safe_base_z_m", 0.82))
        self.max_safe_z = float(sim_cfg.get("max_base_z_m", 1.01))
        self.desired_z = float(fixed_target_z) if fixed_target_z is not None else float(sim_cfg.get("default_base_z_m", 1.00))
        self._last_base_z = self.desired_z
        self._height_rate = 0.08
        self._is_stable = True

    def set_height_rate(self, rate_mps: float) -> None:
        self._height_rate = max(0.01, float(rate_mps))

    def request_target_base_z(self, target_z: float) -> dict:
        clamped = float(np.clip(target_z, self.min_safe_z, self.max_safe_z))
        self.desired_z = clamped
        print(f"[EngineAI-Lower] 请下肢控制器将骨盆高度平滑调至 target_base_z={clamped:.3f} m (rate={self._height_rate:.3f} m/s)", flush=True)
        return {"accepted": True, "target_base_z_m": round(clamped, 4)}

    def request_base_adjust(self, dz: float, dx: float = 0.0, dy: float = 0.0, dyaw: float = 0.0) -> dict:
        return self.request_target_base_z(self._last_base_z + float(dz))

    def get_lower_body_status(self) -> dict:
        err_z = self._last_base_z - self.desired_z
        return {
            "leg_mode": "engineai_ros2",
            "base_z": round(self._last_base_z, 4),
            "target_z": round(self.desired_z, 4),
            "ramped_z": round(self.desired_z, 4),
            "err_z_mm": round(err_z * 1000.0, 2),
            "is_reached": abs(err_z) <= 0.008,
            "is_stable": bool(self._is_stable),
            "stable_ticks": 25 if self._is_stable else 0,
            "fault": False,
        }


class EngineAIRos2Env:
    """众擎 T800 Pro 真机 ROS 2 环境封装（与 `IsaacGraspEnv` 保持完全一致的读写接口）。"""

    def __init__(
        self,
        table_cfg: dict,
        urdf: URDFModel,
        gains: EngineAIJointGains | None = None,
        fixed_lower_z: float | None = None,
    ):
        os.environ.setdefault("ROS_DOMAIN_ID", str(ENGINEAI_DEFAULT_DOMAIN_ID))
        os.environ.setdefault("RMW_IMPLEMENTATION", ENGINEAI_DEFAULT_RMW)

        try:
            import rclpy
            from rclpy.node import Node
        except ImportError as exc:
            raise RuntimeError(
                "未检测到 ROS 2 Humble (rclpy)。请先在真机/Ubuntu 22.04 环境安装 ROS 2 Humble 并编译 "
                "https://github.com/engineai-robotics/engineai_ros2_workspace 后再使用 --backend engineai_ros2"
            ) from exc

        try:
            from interface_protocol.msg import JointCommand, JointState  # 众擎官方 ROS 2 消息包
        except ImportError as exc:
            raise RuntimeError(
                "未检测到众擎官方消息包 interface_protocol (JointCommand/JointState)。"
                "请先 clone 并 colcon build https://github.com/engineai-robotics/engineai_ros2_workspace 并 source install/setup.bash"
            ) from exc

        self.table_cfg = table_cfg
        self.urdf = urdf
        self.gains = gains or EngineAIJointGains()
        self.joint_order = list(urdf.joints.keys())
        self._JointCommand = JointCommand
        self._rclpy = rclpy

        if not rclpy.ok():
            rclpy.init()
        self.node: Node = rclpy.create_node("t800_grasp_upper_body")
        self._pub_cmd = self.node.create_publisher(JointCommand, TOPIC_JOINT_COMMAND, 10)
        self._latest_q: dict[str, float] = {}
        self._latest_tau: dict[str, float] = {}
        self._latest_image: np.ndarray | None = None
        self._K_dyn: np.ndarray | None = None
        self._torso_yaw_rad = 0.0
        self._head_pitch_rad = float(table_cfg["scene"]["head_pitch_rad"])
        self._head_yaw_rad = float(table_cfg["scene"]["head_yaw_rad"])

        self.node.create_subscription(JointState, TOPIC_JOINT_STATE, self._on_joint_state, 10)
        self.lower_bridge = EngineAIRos2LowerBodyBridge(table_cfg, fixed_target_z=fixed_lower_z)

    def _on_joint_state(self, msg: Any) -> None:
        names = getattr(msg, "name", None) or self.joint_order
        pos = getattr(msg, "position", [])
        eff = getattr(msg, "torque", None) or getattr(msg, "effort", [])
        for i, n in enumerate(names):
            if i < len(pos):
                self._latest_q[n] = float(pos[i])
            if i < len(eff):
                self._latest_tau[n] = float(eff[i])

    def set_upper_body_targets_rad(
        self,
        arm_L: np.ndarray,
        arm_R: np.ndarray,
        hand_L: np.ndarray,
        hand_R: np.ndarray,
    ) -> None:
        targets = build_upper_body_rad_dict(
            self.urdf,
            arm_L,
            arm_R,
            hand_L,
            hand_R,
            torso_yaw_rad=self._torso_yaw_rad,
            head_pitch_rad=self._head_pitch_rad,
            head_yaw_rad=self._head_yaw_rad,
        )
        payload = pack_engineai_joint_command_payload(
            self.joint_order, targets, self._latest_q, self.gains, CLASSIC_PARSER
        )
        msg = self._JointCommand()
        msg.position = payload["position"]
        msg.velocity = payload["velocity"]
        msg.feed_forward_torque = payload["feed_forward_torque"]
        msg.stiffness = payload["stiffness"]
        msg.damping = payload["damping"]
        if hasattr(msg, "parallel_parser_type"):
            msg.parallel_parser_type = payload["parallel_parser_type"]
        self._pub_cmd.publish(msg)

    def set_torso_yaw_rad(self, yaw_rad: float) -> None:
        self._torso_yaw_rad = float(yaw_rad)

    def step_control(self) -> None:
        self._rclpy.spin_once(self.node, timeout_sec=1.0 / float(self.table_cfg["sim"]["control_hz"]))

    def get_base_world_pose(self) -> np.ndarray:
        z = float(self.lower_bridge.get_lower_body_status()["base_z"])
        return make_T(np.eye(3), [0.0, 0.0, z])

    def get_camera_pose_in_base(self) -> np.ndarray:
        q_head = {
            "J12_TORSO_YAW": self._torso_yaw_rad,
            "J41_HEAD_PITCH": self._head_pitch_rad,
            "J42_HEAD_YAW": self._head_yaw_rad,
        }
        return self.urdf.fk("LINK_O2S_LEFT_RGB", q_head)

    def get_camera_intrinsics(self) -> np.ndarray | None:
        return self._K_dyn

    def get_head_camera_image(self) -> np.ndarray:
        if self._latest_image is None:
            raise RuntimeError(f"尚未收到真机头部相机图像（话题 {TOPIC_HEAD_CAMERA_IMAGE}）")
        return self._latest_image.copy()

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
        self.node.destroy_node()
        if self._rclpy.ok():
            self._rclpy.shutdown()
