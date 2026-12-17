"""Isaac Sim ↔ 众擎官方 ROS 2 SDK 硬件模拟桥（Virtual T800 Pro Hardware Driver）。

定位与用法：
  * 本模块充当“虚拟众擎 T800 Pro 机载底层驱动”，运行在独立进程中驱动 Isaac Sim 物理引擎；
  * 上层抓取主程序只需运行 `python -m t800_grasp.run_grasp --backend engineai_ros2`（与上真机 100% 同一套代码）；
  * 双方完全跨进程通过 ROS 2 CycloneDDS（`ROS_DOMAIN_ID=69`, `RMW_IMPLEMENTATION=rmw_cyclonedds_cpp`）收发：
      - 订阅 `/hardware/joint_command`（50 DOF 弧度数组 `position [rad]` + SI 刚度 `stiffness [N·m/rad]`）
      - 订阅 `/lower_body/command`（`request_target_base_z` / `request_base_adjust` / `set_height_rate`）
      - 发布 `/hardware/joint_state`（真实 PhysX 关节位置 [rad]、速度 [rad/s]、力矩 [N·m]）
      - 发布 `/hardware/base_pose`、`/lower_body/status`、`/camera/left/image_raw`（640×544 RGB）与 `/camera/left/camera_info`
  * 部署真机时，只需关闭本仿真桥节点、将控制端切入 `--real-time` 直连真机网口，上层与 SDK 代码零改动。
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np

from .engineai_ros2_env import (
    ENGINEAI_DEFAULT_DOMAIN_ID,
    ENGINEAI_DEFAULT_RMW,
    TOPIC_BASE_POSE,
    TOPIC_HEAD_CAMERA_COMPRESSED,
    TOPIC_HEAD_CAMERA_IMAGE,
    TOPIC_HEAD_CAMERA_INFO,
    TOPIC_HEAD_CAMERA_REQUEST,
    TOPIC_JOINT_COMMAND,
    TOPIC_JOINT_OVERRIDE,
    TOPIC_JOINT_STATE,
    TOPIC_LOWER_CMD,
    TOPIC_LOWER_STATUS,
    TOPIC_SIM_SHUTDOWN,
    TOPIC_SIM_TABLE_GT,
    TOPIC_SIM_VERIFY_ACK,
    TOPIC_SIM_VERIFY_CMD,
    ensure_ros2_python_path,
    get_movable_joint_order,
)
from .isaac_env import IsaacGraspEnv
from .lower_body_bridge import LEG_SAFE_LIMITS_DEG
from ..core.config_loader import DEFAULT_TABLE_YAML, load_table_config
from ..core.kinematics_ik import URDFModel

PKG_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = PKG_ROOT.parent
DEFAULT_URDF = WORKSPACE_ROOT / "t800pro_43dof" / "urdf" / "serial_t800pro.urdf"


def mat_to_quat_xyzw(R: np.ndarray) -> tuple[float, float, float, float]:
    """3x3 旋转矩阵转四元数 (x, y, z, w)。"""
    tr = float(R[0, 0] + R[1, 1] + R[2, 2])
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    return (float(x), float(y), float(z), float(w))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Isaac Sim ↔ 众擎官方 ROS 2 SDK 虚拟真机硬件桥")
    p.add_argument("--leg-mode", choices=("ik", "policy"), default="ik", help="下肢模式：ik 或 policy")
    p.add_argument("--base-x", type=float, default=None, help="初始基座 X（m）")
    p.add_argument("--base-y", type=float, default=None, help="初始基座 Y（m）")
    p.add_argument("--init-stand-z", type=float, default=None, help="初始站高（m，默认读取 table_params.yaml）")
    p.add_argument("--table-elevate-m", type=float, default=0.0, help="运行时将桌子整体垫高的高度（m，如 0.30 模拟真机垫高桌子）")
    p.add_argument("--physics-hz", type=int, default=500, help="底层 PhysX PD 内环频率（Hz，默认 500 Hz 对齐众擎真机/官方 MuJoCo）")
    p.add_argument("--legacy-isaac-pd", action="store_true", help="回退到旧版 Isaac 硬编码 PD（默认启用官方 SI->USD 单位换算 PD）")
    p.add_argument("--headless", action="store_true", help="无界面模式运行仿真桥")
    p.add_argument("--table-yaml", default=str(DEFAULT_TABLE_YAML), help="桌子配置文件路径")
    p.add_argument("--record-video", default=None, help="可选：录制 10 fps 双视角 H.264 MP4 视频路径")
    p.add_argument("--max-idle-seconds", type=float, default=120.0, help="无控制器连接时的最大等待超时（s）")
    return p.parse_args()


class IsaacEngineAIBridge:
    """将 IsaacGraspEnv 封装为标准众擎 ROS 2 硬件驱动节点。"""

    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.table_cfg = load_table_config(args.table_yaml)
        self.urdf = URDFModel.load(DEFAULT_URDF)
        default_xyz = self.table_cfg["scene"]["base_default_xyz_m"]
        base_xy = (
            float(args.base_x) if args.base_x is not None else float(default_xyz[0]),
            float(args.base_y) if args.base_y is not None else float(default_xyz[1]),
        )
        init_z = float(args.init_stand_z) if args.init_stand_z is not None else float(default_xyz[2])

        # 1) 先启动 Isaac Sim 仿真环境（默认启用官方 T800 Pro SI->USD 单位换算 PD + 500 Hz 物理内环）
        self.use_official_pd = not bool(getattr(args, "legacy_isaac_pd", False))
        self.movable_joint_order = get_movable_joint_order(self.urdf)
        self._applied_gains_rad: dict[str, tuple[float, float]] = {}
        self.env = IsaacGraspEnv(
            table_cfg=self.table_cfg,
            urdf=self.urdf,
            leg_mode=args.leg_mode,
            base_xy=base_xy,
            squat_height=init_z,
            table_elevate_m=float(args.table_elevate_m),
            headless=args.headless,
            use_official_pd=self.use_official_pd,
            physics_hz_override=int(getattr(args, "physics_hz", 500)),
        )

        # 2) 初始化 ROS 2 CycloneDDS（ROS_DOMAIN_ID=69）
        ensure_ros2_python_path()
        import rclpy
        from geometry_msgs.msg import PoseStamped
        from sensor_msgs.msg import CameraInfo, CompressedImage, Image, JointState as StdJointState
        from std_msgs.msg import String

        self._rclpy = rclpy
        self._PoseStamped = PoseStamped
        self._CameraInfo = CameraInfo
        self._CompressedImage = CompressedImage
        self._Image = Image
        self._JointState = StdJointState
        self._String = String

        if not rclpy.ok():
            rclpy.init()
        self.node = rclpy.create_node("isaac_engineai_virtual_hardware")

        self._pub_js = self.node.create_publisher(StdJointState, TOPIC_JOINT_STATE, 10)
        self._pub_base = self.node.create_publisher(PoseStamped, TOPIC_BASE_POSE, 10)
        self._pub_lower = self.node.create_publisher(String, TOPIC_LOWER_STATUS, 10)
        self._pub_cam = self.node.create_publisher(Image, TOPIC_HEAD_CAMERA_IMAGE, 5)
        self._pub_cam_comp = self.node.create_publisher(CompressedImage, TOPIC_HEAD_CAMERA_COMPRESSED, 5)
        self._pub_cinfo = self.node.create_publisher(CameraInfo, TOPIC_HEAD_CAMERA_INFO, 5)
        self._pub_table_gt = self.node.create_publisher(PoseStamped, TOPIC_SIM_TABLE_GT, 10)
        self._pub_verify_ack = self.node.create_publisher(String, TOPIC_SIM_VERIFY_ACK, 10)

        self.node.create_subscription(String, TOPIC_JOINT_COMMAND, self._on_joint_cmd, 10)
        self.node.create_subscription(String, TOPIC_JOINT_OVERRIDE, self._on_joint_cmd, 10)
        self.node.create_subscription(String, TOPIC_LOWER_CMD, self._on_lower_cmd, 10)
        self.node.create_subscription(String, TOPIC_HEAD_CAMERA_REQUEST, self._on_cam_req, 10)
        self.node.create_subscription(String, TOPIC_SIM_VERIFY_CMD, self._on_verify_cmd, 10)
        self.node.create_subscription(String, TOPIC_SIM_SHUTDOWN, self._on_shutdown, 10)

        self._pending_cmd_queue: list[dict[str, Any]] = []
        self._pending_cam_reqs: list[int] = []
        self._pending_verify_cmds: list[dict[str, Any]] = []
        self._shutdown_requested = False
        self._tick_count = 0
        self._total_sdk_cmds = 0
        self._last_activity_t = time.monotonic()

        # 可选 10 fps 双视角录屏
        self._ff: subprocess.Popen | None = None
        self._video_frames = 0
        self._pano_cam = None
        self._close_cam = None
        if args.record_video:
            out_mp4 = Path(args.record_video)
            out_mp4.parent.mkdir(parents=True, exist_ok=True)
            self._ff = subprocess.Popen(
                [
                    "/usr/local/bin/ffmpeg",
                    "-y",
                    "-f", "rawvideo",
                    "-vcodec", "rawvideo",
                    "-pix_fmt", "bgr24",
                    "-s", "1600x600",
                    "-r", "10",
                    "-i", "-",
                    "-c:v", "libx264",
                    "-preset", "fast",
                    "-crf", "22",
                    "-pix_fmt", "yuv420p",
                    "-movflags", "+faststart",
                    str(out_mp4),
                ],
                stdin=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
            )

        # 预热头部与双视角验证相机渲染管线（循环等待直至首帧 RGBA 非空，避免不同 GPU 首帧延迟导致报错）
        self._pano_cam, self._close_cam = self.env._ensure_verify_cameras()
        for _w in range(60):
            self.env.world.render()
            if _w >= 8:
                _h_rgba = self.env._camera_sensor.get_rgba() if self.env._camera_sensor is not None else None
                if _h_rgba is not None and _h_rgba.size > 0:
                    break
        _ = self.env.get_head_camera_image()
        _ = self._pano_cam.get_rgba()
        _ = self._close_cam.get_rgba()

        print(
            f"[Isaac-EngineAI-Bridge] 虚拟真机硬件桥已就绪: DOMAIN_ID={ENGINEAI_DEFAULT_DOMAIN_ID} "
            f"RMW={ENGINEAI_DEFAULT_RMW} leg_mode={args.leg_mode} init_xy={base_xy} "
            f"init_z={init_z:.3f}m table_elevate={float(args.table_elevate_m):+.3f}m "
            f"official_pd={self.use_official_pd} physics_hz={getattr(args, 'physics_hz', 500)}Hz/100Hz",
            flush=True,
        )

    # ---- ROS 2 订阅回调 -----------------------------------------------------
    def _on_joint_cmd(self, msg: Any) -> None:
        try:
            payload = json.loads(msg.data)
            self._pending_cmd_queue.append(payload)
            self._last_activity_t = time.monotonic()
        except Exception as exc:  # noqa: BLE001
            print(f"[Isaac-EngineAI-Bridge][WARN] JointCommand 解析失败: {exc}", flush=True)

    def _on_lower_cmd(self, msg: Any) -> None:
        try:
            d = json.loads(msg.data)
            op = d.get("op")
            if op == "set_height_rate":
                self.env.lower_bridge.set_height_rate(float(d["rate_mps"]))
            elif op == "request_target_base_z":
                self.env.lower_bridge.request_target_base_z(float(d["target_base_z"]))
            elif op == "request_base_adjust":
                self.env.lower_bridge.request_base_adjust(
                    dz=float(d.get("dz", 0.0)),
                    dx=float(d.get("dx", 0.0)),
                    dy=float(d.get("dy", 0.0)),
                    dyaw=float(d.get("dyaw", 0.0)),
                )
            self._last_activity_t = time.monotonic()
        except Exception as exc:  # noqa: BLE001
            print(f"[Isaac-EngineAI-Bridge][WARN] LowerBodyCmd 解析失败: {exc}", flush=True)

    def _on_cam_req(self, msg: Any) -> None:
        try:
            d = json.loads(msg.data)
            self._pending_cam_reqs.append(int(d.get("seq", 0)))
            self._last_activity_t = time.monotonic()
        except Exception:  # noqa: BLE001
            pass

    def _on_verify_cmd(self, msg: Any) -> None:
        try:
            self._pending_verify_cmds.append(json.loads(msg.data))
            self._last_activity_t = time.monotonic()
        except Exception:  # noqa: BLE001
            pass

    def _on_shutdown(self, msg: Any) -> None:
        self._shutdown_requested = True

    # ---- 在虚拟硬件边界解析众擎 43-DOF 弧度协议（含 SI PD 刚度/阻尼实时换算）并写入 Isaac Sim ----
    def _apply_joint_target_and_gains(
        self,
        jn: str,
        q_rad: float,
        dq_rad: float,
        kp_rad: float,
        kd_rad: float,
        ff_tau_nm: float = 0.0,
    ) -> None:
        if not math.isfinite(q_rad):
            return
        # 当启用官方实机 SI PD 时，USD DriveAPI 本身无前馈力矩字段，利用数学恒等式
        # τ = kp*(q_cmd - q) + τ_ff = kp*((q_cmd + τ_ff/kp) - q) 精确实现重力补偿前馈，
        # 同时 100% 保持官方实机 PD 刚度/阻尼（120/30/20 N·m/rad）与 500 Hz 内环不变。
        q_eff_rad = float(q_rad)
        if self.use_official_pd and math.isfinite(ff_tau_nm) and abs(ff_tau_nm) > 1e-6 and kp_rad > 1e-3:
            q_eff_rad += float(ff_tau_nm) / float(kp_rad)
        deg = math.degrees(q_eff_rad)
        lo, hi = self.env.limits_deg.get(jn, (-180.0, 180.0))
        clamped_deg = max(lo, min(hi, deg))
        drv = self.env.teleop_mod.make_drive(self.env.stage, jn)
        drv.GetTargetPositionAttr().Set(float(clamped_deg))
        if math.isfinite(dq_rad):
            drv.GetTargetVelocityAttr().Set(float(math.degrees(dq_rad)))
        self.env._last_cmd_deg[jn] = clamped_deg

        # 实时同步官方 ROS 2 传来的 SI 刚度/阻尼 (N·m/rad, N·m·s/rad) -> USD DriveAPI (N·m/deg) 与 PhysX 运行时增益
        if self.use_official_pd and math.isfinite(kp_rad) and math.isfinite(kd_rad):
            prev = self._applied_gains_rad.get(jn)
            if prev is None or abs(prev[0] - kp_rad) > 1e-4 or abs(prev[1] - kd_rad) > 1e-5:
                r2d = math.pi / 180.0
                drv.GetStiffnessAttr().Set(float(kp_rad * r2d))
                drv.GetDampingAttr().Set(float(kd_rad * r2d))
                if self.env.art is not None and jn in self.env._dof_map:
                    try:
                        idx = self.env._dof_map[jn]
                        # ArticulationView.set_gains 使用 SI 国际单位 (N·m/rad, N·m·s/rad)
                        self.env.art._articulation_view.set_gains(
                            kps=np.array([kp_rad], dtype=np.float32),
                            kds=np.array([kd_rad], dtype=np.float32),
                            joint_indices=np.array([idx], dtype=np.int32),
                        )
                    except Exception:  # noqa: BLE001
                        pass
                self._applied_gains_rad[jn] = (kp_rad, kd_rad)

    def _apply_engineai_joint_command(self, payload: dict[str, Any]) -> int:
        if payload.get("mode") == "override" or "joint_indices" in payload:
            indices = payload["joint_indices"]
            pos_rad = payload.get("target_positions") or payload.get("position") or []
            vel_rad = payload.get("target_velocities") or payload.get("velocity") or [0.0] * len(pos_rad)
            ff_rad = payload.get("feed_forward_torque") or payload.get("torque") or [0.0] * len(pos_rad)
            kps_rad = payload["stiffness"]
            kds_rad = payload.get("damping") or [0.0] * len(pos_rad)
            names = payload.get("joint_names")
            weight = float(payload.get("weight", 1.0))
            if len(indices) != len(pos_rad) or len(indices) != len(kps_rad):
                raise ValueError(
                    f"JointOverrideCommand 长度不一致: idx={len(indices)} pos={len(pos_rad)} kp={len(kps_rad)}"
                )
            if weight <= 0.0:
                self._total_sdk_cmds += 1
                return int(payload.get("seq", self._total_sdk_cmds))
            for k, (j_idx, q_r, dq_r, ff_t, kp_r, kd_r) in enumerate(
                zip(indices, pos_rad, vel_rad, ff_rad, kps_rad, kds_rad)
            ):
                if float(kp_r) <= 0.0:
                    continue
                idx_i = int(j_idx)
                if names and k < len(names):
                    jn = str(names[k])
                elif 0 <= idx_i < len(self.movable_joint_order):
                    jn = self.movable_joint_order[idx_i]
                else:
                    continue
                if jn in LEG_SAFE_LIMITS_DEG:
                    continue  # 上肢覆盖指令严禁覆盖下肢 12 关节
                self._apply_joint_target_and_gains(
                    jn, float(q_r), float(dq_r), float(kp_r) * weight, float(kd_r) * weight, float(ff_t) * weight
                )
            self._total_sdk_cmds += 1
            return int(payload.get("seq", self._total_sdk_cmds))

        names = payload["joint_names"]
        pos_rad = payload["position"]
        vel_rad = payload.get("velocity") or [0.0] * len(pos_rad)
        ff_rad = payload.get("feed_forward_torque") or payload.get("torque") or [0.0] * len(pos_rad)
        kps_rad = payload["stiffness"]
        kds_rad = payload.get("damping") or [0.0] * len(pos_rad)
        if len(names) != len(pos_rad) or len(names) != len(kps_rad):
            raise ValueError(f"JointCommand 长度不一致: names={len(names)} pos={len(pos_rad)} kp={len(kps_rad)}")
        for jn, q_r, dq_r, ff_t, kp_r, kd_r in zip(names, pos_rad, vel_rad, ff_rad, kps_rad, kds_rad):
            if float(kp_r) <= 0.0:
                continue  # 增益为 0 的关节（下肢 12 轴）由下肢控制器接管，不覆盖
            self._apply_joint_target_and_gains(jn, float(q_r), float(dq_r), float(kp_r), float(kd_r), float(ff_t))
        self._total_sdk_cmds += 1
        return int(payload.get("seq", self._total_sdk_cmds))

    # ---- 发布真实物理状态、相机内参/图像、底座位姿与下肢状态 ----------------
    def _publish_pose(self, pub: Any, T: np.ndarray, frame_id: str) -> None:
        msg = self._PoseStamped()
        msg.header.frame_id = frame_id
        msg.pose.position.x = float(T[0, 3])
        msg.pose.position.y = float(T[1, 3])
        msg.pose.position.z = float(T[2, 3])
        qx, qy, qz, qw = mat_to_quat_xyzw(T[:3, :3])
        msg.pose.orientation.x = qx
        msg.pose.orientation.y = qy
        msg.pose.orientation.z = qz
        msg.pose.orientation.w = qw
        pub.publish(msg)

    def _publish_camera_info(self) -> None:
        K = self.env.get_camera_intrinsics()
        if K is None:
            cam_cfg = self.table_cfg["camera"]
            K = np.array([
                [cam_cfg["fx"], 0.0, cam_cfg["cx"]],
                [0.0, cam_cfg["fy"], cam_cfg["cy"]],
                [0.0, 0.0, 1.0],
            ], dtype=np.float64)
        msg = self._CameraInfo()
        msg.header.frame_id = "LINK_O2S_LEFT_RGB"
        msg.width = int(self.table_cfg["camera"]["resolution"][0])
        msg.height = int(self.table_cfg["camera"]["resolution"][1])
        msg.k = [float(v) for v in K.reshape(9)]
        self._pub_cinfo.publish(msg)

    def _publish_state(self, tick_seq: int) -> None:
        # 1) 底座 6D 位姿 + 桌体审计真值位姿 + 下肢状态
        T_base = self.env.get_base_world_pose()
        T_table = self.env.get_table_world_pose()
        self._publish_pose(self._pub_base, T_base, "world")
        self._publish_pose(self._pub_table_gt, T_table, "world")

        st_msg = self._String()
        st_msg.data = json.dumps(self.env.lower_bridge.get_lower_body_status())
        self._pub_lower.publish(st_msg)

        # 2) 全身真实关节状态（位置 rad / 速度 rad/s / 真实 PhysX 力矩 N·m）
        js = self._JointState()
        js.header.frame_id = f"tick_{tick_seq}"
        if self.env.art is not None:
            dof_names = list(self.env.art.dof_names)
            pos = np.asarray(self.env.art.get_joint_positions(), dtype=np.float64).reshape(-1)
            vel = np.asarray(self.env.art.get_joint_velocities(), dtype=np.float64).reshape(-1)
            eff = np.asarray(self.env.art.get_measured_joint_efforts(), dtype=np.float64).reshape(-1)
            js.name = dof_names
            js.position = [float(v) for v in pos]
            js.velocity = [float(v) for v in vel]
            js.effort = [float(abs(v)) for v in eff]
        self._pub_js.publish(js)

    def _publish_head_camera_image(self, req_seq: int) -> None:
        import cv2
        rgb = self.env.get_head_camera_image()
        bgr = rgb[:, :, ::-1]
        ok, enc = cv2.imencode(".png", bgr)
        if not ok:
            raise RuntimeError("头部相机 PNG 无损编码失败")
        cimg = self._CompressedImage()
        cimg.header.frame_id = f"cam_{req_seq}"
        cimg.format = "png"
        cimg.data = enc.tobytes()
        self._publish_camera_info()
        self._pub_cam_comp.publish(cimg)
        if req_seq == 1:
            print(
                f"[Isaac-EngineAI-Bridge] 首帧头部相机已通过 ROS 2 发布: "
                f"shape={rgb.shape} lossless_png={len(cimg.data)} bytes",
                flush=True,
            )

    def _record_video_frame_if_due(self) -> None:
        if self._ff is None or self._ff.stdin is None:
            return
        if self._tick_count % 10 != 1:
            return
        import cv2
        if self._pano_cam is None:
            self._pano_cam, self._close_cam = self.env._ensure_verify_cameras()
            for _ in range(3):
                self.env.world.render()
        else:
            self.env.world.render()
        rp = self._pano_cam.get_rgba()
        rc = self._close_cam.get_rgba()
        if rp is None or rp.size == 0 or rc is None or rc.size == 0:
            return
        bp = np.asarray(rp[:, :, :3], dtype=np.uint8)[:, :, ::-1].copy()
        bc = np.asarray(rc[:, :, :3], dtype=np.uint8)[:, :, ::-1].copy()
        if bp.shape[:2] != (600, 800):
            bp = cv2.resize(bp, (800, 600))
        if bc.shape[:2] != (600, 800):
            bc = cv2.resize(bc, (800, 600))
        combo = np.hstack([bp, bc])
        bz = float(self.env.get_base_world_pose()[2, 3])
        tz = float(self.env.get_table_world_pose()[2, 3])
        rise_mm = max(0.0, tz * 1000.0)
        sim_t = self._tick_count * 0.01
        cv2.rectangle(combo, (0, 0), (1600, 36), (20, 20, 20), -1)
        cv2.putText(
            combo,
            f"ENGINEAI ROS2 SDK | t={sim_t:5.1f}s | base_z={bz:.3f}m | rise={rise_mm:4.1f}mm",
            (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 1, cv2.LINE_AA,
        )
        cv2.putText(
            combo,
            "HAND / TABLE_LEG CLOSEUP (DOMAIN=69, 43-DOF OFFICIAL PD 500Hz)",
            (812, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 255, 200), 1, cv2.LINE_AA,
        )
        self._ff.stdin.write(combo.tobytes())
        self._video_frames += 1

    def run(self) -> None:
        last_hb = 0.0
        try:
            while not self._shutdown_requested:
                # 尽量一次性把当前队列里的 ROS 消息收干净
                for _ in range(8):
                    self._rclpy.spin_once(self.node, timeout_sec=0.002)

                # 空闲握手心跳（每 0.1 s 发布一次初始状态与相机内参）
                now = time.monotonic()
                if self._total_sdk_cmds == 0 and (now - last_hb >= 0.1):
                    self._publish_camera_info()
                    self._publish_state(0)
                    last_hb = now

                # 处理相机取帧请求
                while self._pending_cam_reqs:
                    req_seq = self._pending_cam_reqs.pop(0)
                    self._publish_head_camera_image(req_seq)

                # 处理 5 张核查截图请求
                while self._pending_verify_cmds:
                    vc = self._pending_verify_cmds.pop(0)
                    self.env.capture_verify_frame(vc["save_path"], vc.get("caption", ""))
                    ack = self._String()
                    ack.data = json.dumps({"seq": int(vc.get("seq", 0))})
                    self._pub_verify_ack.publish(ack)

                # 处理控制步指令（逐拍执行物理并回发真实关节状态）
                while self._pending_cmd_queue:
                    cmd = self._pending_cmd_queue.pop(0)
                    seq = self._apply_engineai_joint_command(cmd)
                    self.env.step_control()
                    self._tick_count += 1
                    self._record_video_frame_if_due()
                    self._publish_state(seq)

                if now - self._last_activity_t > float(self.args.max_idle_seconds):
                    print(f"[Isaac-EngineAI-Bridge] 超过 {self.args.max_idle_seconds:.0f}s 无控制消息，自动退出。", flush=True)
                    break
        finally:
            print(
                f"[Isaac-EngineAI-Bridge] 结束退出: sdk_cmds={self._total_sdk_cmds} "
                f"ticks={self._tick_count} video_frames={self._video_frames}",
                flush=True,
            )
            if self._ff is not None:
                if self._ff.stdin:
                    self._ff.stdin.close()
                self._ff.wait()
            self.node.destroy_node()
            if self._rclpy.ok():
                self._rclpy.shutdown()
            self.env.close()


def main() -> None:
    args = parse_args()
    bridge = IsaacEngineAIBridge(args)
    bridge.run()


if __name__ == "__main__":
    main()
