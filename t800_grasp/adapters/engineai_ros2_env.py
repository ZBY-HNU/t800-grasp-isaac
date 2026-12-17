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
TOPIC_JOINT_STATE = "/hardware/joint_state"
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
    seq: int = 0,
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
            if jn in LEG_SAFE_LIMITS_DEG:
                lo_d, hi_d = LEG_SAFE_LIMITS_DEG[jn]
                pos = float(np.clip(pos, math.radians(lo_d), math.radians(hi_d)))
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
        "seq": int(seq),
        "joint_names": list(joint_order),
        "position": positions,
        "velocity": velocities,
        "feed_forward_torque": ff_torques,
        "stiffness": kps,
        "damping": kds,
        "parallel_parser_type": int(parallel_parser_type),
    }


class EngineAIRos2LowerBodyBridge:
    """经 ROS 2 话题协同的下肢接口封装（仿真在环与真机共用 `/lower_body/command` & `/lower_body/status`）。"""

    def __init__(self, table_cfg: dict, pub_lower_cmd: Any, fixed_target_z: float | None = None):
        sim_cfg = table_cfg["sim"]
        self.min_safe_z = float(sim_cfg.get("min_safe_base_z_m", 0.62))
        self.max_safe_z = float(sim_cfg.get("max_base_z_m", 1.01))
        self.desired_z = float(fixed_target_z) if fixed_target_z is not None else float(
            table_cfg["scene"]["base_default_xyz_m"][2]
        )
        self._pub_lower_cmd = pub_lower_cmd
        self._height_rate = 0.08
        self._status: dict[str, Any] = {
            "leg_mode": "engineai_ros2",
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
        from std_msgs.msg import String
        msg = String()
        msg.data = json.dumps(payload)
        self._pub_lower_cmd.publish(msg)

    def set_height_rate(self, rate_mps: float) -> None:
        self._height_rate = max(0.01, float(rate_mps))
        self._publish_cmd({"op": "set_height_rate", "rate_mps": self._height_rate})

    def request_target_base_z(self, target_z: float) -> dict:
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
        try:
            from interface_protocol.msg import JointCommand as NativeJointCommand
            from interface_protocol.msg import JointState as NativeJointState
            self._native_idl = True
        except ImportError:
            NativeJointCommand = None
            NativeJointState = None

        self.table_cfg = table_cfg
        self.urdf = urdf
        self.gains = gains or EngineAIJointGains()
        self.joint_order = list(urdf.joints.keys())
        self.sim_sync = bool(sim_sync)
        self._rclpy = rclpy
        self._String = String
        self._NativeJointCommand = NativeJointCommand

        if not rclpy.ok():
            rclpy.init()
        self.node = rclpy.create_node("t800_grasp_engineai_sdk_controller")

        # 发布端：众擎官方 /hardware/joint_command + 下肢/相机/仿真截图辅助话题
        if self._native_idl:
            self._pub_cmd = self.node.create_publisher(NativeJointCommand, TOPIC_JOINT_COMMAND, 10)
            self.node.create_subscription(NativeJointState, TOPIC_JOINT_STATE, self._on_joint_state, 10)
            proto_desc = "native interface_protocol/JointCommand"
        else:
            self._pub_cmd = self.node.create_publisher(String, TOPIC_JOINT_COMMAND, 10)
            self.node.create_subscription(StdJointState, TOPIC_JOINT_STATE, self._on_joint_state, 10)
            proto_desc = "wire-compatible EngineAI JointCommand(50-DOF rad/SI) + sensor_msgs/JointState"

        self._pub_lower_cmd = self.node.create_publisher(String, TOPIC_LOWER_CMD, 10)
        self._pub_cam_req = self.node.create_publisher(String, TOPIC_HEAD_CAMERA_REQUEST, 10)
        self._pub_verify_cmd = self.node.create_publisher(String, TOPIC_SIM_VERIFY_CMD, 10)
        self._pub_shutdown = self.node.create_publisher(String, TOPIC_SIM_SHUTDOWN, 10)

        # 订阅端：底座 6D 位姿、头部相机 RGB/内参、下肢状态、仿真真值表位姿（仅审计）
        self.node.create_subscription(PoseStamped, TOPIC_BASE_POSE, self._on_base_pose, 10)
        self.node.create_subscription(Image, TOPIC_HEAD_CAMERA_IMAGE, self._on_camera_image, 5)
        self.node.create_subscription(CompressedImage, TOPIC_HEAD_CAMERA_COMPRESSED, self._on_camera_compressed, 5)
        self.node.create_subscription(CameraInfo, TOPIC_HEAD_CAMERA_INFO, self._on_camera_info, 5)
        self.node.create_subscription(String, TOPIC_LOWER_STATUS, self._on_lower_status, 10)
        self.node.create_subscription(PoseStamped, TOPIC_SIM_TABLE_GT, self._on_table_gt, 10)
        self.node.create_subscription(String, TOPIC_SIM_VERIFY_ACK, self._on_verify_ack, 10)

        self._latest_q: dict[str, float] = {}
        self._latest_tau: dict[str, float] = {}
        self._latest_tick_id: int = -1
        self._cmd_seq: int = 0
        self._pending_targets_rad: dict[str, float] | None = None

        self._base_T = make_T(np.eye(3), [0.0, 0.0, float(fixed_lower_z or table_cfg["scene"]["base_default_xyz_m"][2])])
        self._table_gt_T = make_T(np.eye(3), table_cfg["scene"]["table_world_xyz_m"])
        self._latest_image: np.ndarray | None = None
        self._latest_image_seq: int = -1
        self._cam_req_seq: int = 0
        self._K_dyn: np.ndarray | None = None
        self._verify_ack_seq: int = -1
        self._verify_req_seq: int = 0

        self._torso_yaw_rad = 0.0
        self._head_pitch_rad = float(table_cfg["scene"]["head_pitch_rad"])
        self._head_yaw_rad = float(table_cfg["scene"]["head_yaw_rad"])

        self.lower_bridge = EngineAIRos2LowerBodyBridge(
            table_cfg=table_cfg,
            pub_lower_cmd=self._pub_lower_cmd,
            fixed_target_z=fixed_lower_z,
        )

        print(
            f"[EngineAI-SDK] 控制器已启动: DOMAIN_ID={os.environ.get('ROS_DOMAIN_ID')} "
            f"RMW={os.environ.get('RMW_IMPLEMENTATION')} mode={'sim_sync' if self.sim_sync else 'real_time'} "
            f"protocol=({proto_desc}) dof={len(self.joint_order)}",
            flush=True,
        )
        self._wait_for_hardware_ready(connect_timeout_s)

    def _wait_for_hardware_ready(self, timeout_s: float) -> None:
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout_s:
            self._rclpy.spin_once(self.node, timeout_sec=0.05)
            if self._latest_q and self._K_dyn is not None:
                print(
                    f"[EngineAI-SDK] 已握手连通硬件/仿真桥: joints={len(self._latest_q)} "
                    f"base_z={self._base_T[2,3]:.4f}m fx={self._K_dyn[0,0]:.2f}",
                    flush=True,
                )
                return
        raise RuntimeError(
            f"等待 {timeout_s:.0f}s 仍未收到 {TOPIC_JOINT_STATE} / {TOPIC_HEAD_CAMERA_INFO}；"
            f"请确认已启动 isaac_engineai_bridge.py 或已接入真机 ROS_DOMAIN_ID=69 网络。"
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
        expected = int(msg.height) * int(msg.width) * 3
        if arr.size == expected:
            self._latest_image = arr.reshape((int(msg.height), int(msg.width), 3)).copy()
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

    def _publish_joint_command(self, seq: int) -> None:
        targets = self._pending_targets_rad or {
            "J12_TORSO_YAW": self._torso_yaw_rad,
            "J41_HEAD_PITCH": self._head_pitch_rad,
            "J42_HEAD_YAW": self._head_yaw_rad,
        }
        payload = pack_engineai_joint_command_payload(
            self.joint_order, targets, self._latest_q, self.gains, CLASSIC_PARSER, seq=seq
        )
        if self._native_idl:
            msg = self._NativeJointCommand()
            msg.position = payload["position"]
            msg.velocity = payload["velocity"]
            msg.feed_forward_torque = payload["feed_forward_torque"]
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
                raise RuntimeError(f"尚未收到真机头部相机图像（话题 {TOPIC_HEAD_CAMERA_IMAGE}）")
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
