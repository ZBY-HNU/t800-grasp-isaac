"""Isaac Sim 场景与传感/执行薄封装层（将来迁移 ROS 2 时仅替换 adapters/ 目录）。

模块职责：
  1. 启动 Isaac Sim 6.0.1（可选 `--headless`），加载同事交付的 `table_3_tagged_teleop_scene.usda`；
  2. 配置 200 Hz 物理（`physics_dt=0.005`）/ 100 Hz 控制（每控制步 2 个物理步 + 渲染）；
  3. 头部相机取图与 `T_base_cam` 外参读取：
       * 显式处理 USD `Gf.Matrix4d` 行向量约定 → NumPy 列向量转置；
       * 显式处理 USD 相机系（-Z 朝前、+Y 朝上）→ 光学系（+Z 朝前、-Y 朝上 / +Y 朝下）的
         绕 X 轴 180° 翻转矩阵 `USD_CAM_TO_OPTICAL = diag(1, -1, -1, 1)`；
  4. **关闭自动镜像**，按度（deg）独立下发左右臂（7+7）与左右手（7+7）目标角，并按 URDF 限位裁剪；
     遵循 README §5.2 约定：上肢遥操作增益本来就是按度标定的，不再乘 `pi/180`；
  5. 读取 6 个指尖 + 掌心（L/R）的三维接触力并分解为 `(法向承重分量, 侧向剪切分量)` 作为触觉代理；
  6. 读取手指 14 关节与手腕 4 关节（J18/J19/J32/J33）的实时力矩（优先读 Articulation 实测力矩，
     在 `ik` 运动学底座模式下自动回退为 PD 跟踪误差估算力矩，供防断指安全审计）。
"""
from __future__ import annotations

import math
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np

from ..core.config_loader import WORKSPACE_ROOT
from ..core.kinematics_ik import ARM_L, ARM_R, CAMERA_LINK, HAND_L, HAND_R, URDFModel, WRIST_JOINTS
from ..core.transforms import inv_T, make_T, quat_wxyz_to_matrix
from .lower_body_bridge import LowerBodyBridge

# USD 相机系（-Z 朝前、+Y 朝上、+X 朝右） -> OpenCV 光学系（+Z 朝前、+Y 朝下、+X 朝右）
# 等价于绕 X 轴旋转 180°：diag(1, -1, -1, 1)
USD_CAM_TO_OPTICAL = np.diag([1.0, -1.0, -1.0, 1.0])

# 指尖与掌心对应的 USD link 名称（用于接触力代理查询）
CONTACT_LINK_MAP = {
    "L": {
        "THUMB": "LINK_THUMB_TIP_L",
        "INDEX": "LINK_INDEX_TIP_L",
        "MIDDLE": "LINK_MIDDLE_TIP_L",
        "PALM": "LINK_WRIST_ROLL_L",
    },
    "R": {
        "THUMB": "LINK_THUMB_TIP_R",
        "INDEX": "LINK_INDEX_TIP_R",
        "MIDDLE": "LINK_MIDDLE_TIP_R",
        "PALM": "LINK_WRIST_ROLL_R",
    },
}


def gf_matrix_to_numpy(gf_mat: Any) -> np.ndarray:
    """USD `Gf.Matrix4d`（行向量约定）-> NumPy 4×4（列向量约定，需转置）。"""
    m = np.array([[float(gf_mat[r][c]) for c in range(4)] for r in range(4)], dtype=np.float64)
    return m.T


class IsaacGraspEnv:
    """Isaac Sim 仿真环境薄封装，向上肢 `GraspFSM` 提供标准读写接口。"""

    def __init__(
        self,
        table_cfg: dict,
        urdf: URDFModel,
        leg_mode: str = "ik",
        base_xy: tuple[float, float] | None = None,
        squat_height: float | None = None,
        headless: bool = False,
        experience_kit: str = "/home/aris/venvs/isaacsim/lib/python3.12/site-packages/isaacsim/apps/isaacsim.exp.full.kit",
    ):
        os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
        self.table_cfg = table_cfg
        self.urdf = urdf
        self.leg_mode = str(leg_mode)
        self.headless = bool(headless)

        scene_cfg = table_cfg["scene"]
        sim_cfg = table_cfg["sim"]
        self.robot_prim = str(scene_cfg["robot_prim"])
        self.table_prim = str(scene_cfg["table_prim"])

        default_xyz = scene_cfg["base_default_xyz_m"]
        init_xy = base_xy if base_xy is not None else (float(default_xyz[0]), float(default_xyz[1]))
        init_z = float(squat_height) if squat_height is not None else float(sim_cfg["default_base_z_m"])

        # 1) 启动 Isaac Sim SimulationApp
        from isaacsim import SimulationApp
        self.app = SimulationApp({
            "headless": self.headless,
            "multi_gpu": False,
            "experience": experience_kit,
        })

        import omni.usd
        from isaacsim.core.api import World
        from isaacsim.core.prims import SingleArticulation
        from pxr import Gf

        scene_path = str((WORKSPACE_ROOT / scene_cfg["usd_path"]).resolve())
        if not omni.usd.get_context().open_stage(scene_path):
            raise RuntimeError(f"无法打开 Isaac 场景：{scene_path}")
        for _ in range(200):
            if omni.usd.get_context().get_stage_loading_status()[2] == 0:
                break
            self.app.update()
        self.app.update()
        self.stage = omni.usd.get_context().get_stage()

        # 2) 设置初始站位与底座动力学模式
        mount = self.stage.GetPrimAtPath(scene_cfg["robot_mount_prim"])
        spawn_z = 1.07 if self.leg_mode == "policy" else init_z
        mount.GetAttribute("xformOp:translate").Set(Gf.Vec3d(init_xy[0], init_xy[1], spawn_z))

        link_base = self.stage.GetPrimAtPath(f"{self.robot_prim}/LINK_BASE")
        if self.leg_mode == "policy":
            if link_base.GetAttribute("physics:kinematicEnabled"):
                link_base.GetAttribute("physics:kinematicEnabled").Set(False)
        else:
            link_base.GetAttribute("physics:kinematicEnabled").Set(True)

        # 3) 配置上肢遥操作增益（按度标定，遵循 README §5.2，不乘 pi/180）
        ws = str(WORKSPACE_ROOT)
        if ws not in sys.path:
            sys.path.insert(0, ws)
        import grasp_teleop_table3_policy as leg_mod
        import keyboard_grasp_teleop as teleop_mod
        self.teleop_mod = teleop_mod
        teleop_mod.configure_gains(self.stage)
        # 必须在 world.reset() 之前设置 12 个腿关节的 USD 驱动增益（与同事脚本 L270-275 一致），
        # 否则 PhysX 会缓存过小的默认刚度导致腿关节乱晃！
        for name in teleop_mod.LEG_JOINTS:
            kp, kd = leg_mod.leg_gains(name)
            teleop_mod.set_gain(
                self.stage,
                name,
                kp * leg_mod.LEG_GAIN_RAD_TO_DEG,
                kd * leg_mod.LEG_GAIN_RAD_TO_DEG,
            )
        # ik 模式下在 world.reset() 前也先写入初始 IK 腿部目标角
        if self.leg_mode == "ik":
            heights, joint_table = leg_mod.load_ik_table(leg_mod.IK_TABLE)
            q_init = leg_mod.ik_ref(heights, joint_table, init_z)
            for i, name in enumerate(leg_mod.LEG_ORDER):
                teleop_mod.set_target(self.stage, name, float(np.degrees(q_init[i])))
        self.limits_deg = teleop_mod.load_limits()

        # 头部默认俯仰角（看向桌面 AprilTag）与躯干归零
        teleop_mod.set_target(self.stage, "J12_TORSO_YAW", 0.0)
        teleop_mod.set_target(self.stage, "J41_HEAD_PITCH", math.degrees(float(scene_cfg["head_pitch_rad"])))
        teleop_mod.set_target(self.stage, "J42_HEAD_YAW", math.degrees(float(scene_cfg["head_yaw_rad"])))

        # 4) 初始化 World（200 Hz 物理 / 100 Hz 渲染与控制）
        physics_dt = 1.0 / float(sim_cfg["physics_hz"])
        control_dt = 1.0 / float(sim_cfg["control_hz"])
        self._substeps = max(1, int(round(control_dt / physics_dt)))
        self.world = World(physics_prim_path="/World/physicsScene", physics_dt=physics_dt, rendering_dt=control_dt)
        self.world.reset()
        self.world.step(render=False)

        # 5) 动态底座下初始化 SingleArticulation（用于策略观测与关节力矩读取）
        self.art = None
        self._dof_map: dict[str, int] = {}
        if self.leg_mode == "policy":
            self.art = SingleArticulation(self.robot_prim, reset_xform_properties=False)
            self.art.initialize()
            self._dof_map = {n: i for i, n in enumerate(self.art.dof_names)}

        # 6) 构建下肢协同桥接器（接管 12 个腿关节）
        self.lower_bridge = LowerBodyBridge(
            stage=self.stage,
            art=self.art,
            leg_mode=self.leg_mode,
            table_cfg=table_cfg,
            initial_base_xy=init_xy,
            initial_squat_height=init_z,
        )

        # 7) 头部相机与接触力传感器句柄（按需挂载，缺失时降级不崩溃）
        self._camera_prim_path = self._find_camera_prim()
        self._camera_sensor = self._init_camera_sensor()
        self._contact_sensors = self._init_contact_sensors()
        self._last_cmd_deg: dict[str, float] = {}

        if not self.headless:
            teleop_mod.set_viewport_camera()

    def _find_camera_prim(self) -> str | None:
        for path in self.table_cfg["camera"].get("usd_camera_candidates", []):
            prim = self.stage.GetPrimAtPath(path)
            if prim and prim.IsValid():
                return path
        return None

    def _init_camera_sensor(self):
        if self._camera_prim_path is None:
            print("[WARN] 未在 USD Stage 中找到头部相机 Prim，图像感知将无法出图（可用 --use-gt-pose 调试）", flush=True)
            return None
        try:
            from isaacsim.sensors.camera import Camera
            w, h = self.table_cfg["camera"]["resolution"]
            cam = Camera(prim_path=self._camera_prim_path, resolution=(int(w), int(h)))
            cam.initialize()
            return cam
        except Exception as exc:  # noqa: BLE001
            print(f"[WARN] 头部相机传感器初始化失败（{exc}），可用 --use-gt-pose 调试", flush=True)
            return None

    def _init_contact_sensors(self) -> dict:
        """在 6 个指尖 + 2 个掌心上挂载 PhysX ContactSensor（若环境不支持则返回空字典，走代理回退）。"""
        sensors = {"L": {}, "R": {}}
        try:
            from isaacsim.sensors.physics import ContactSensor
            for side in ("L", "R"):
                for part, link_name in CONTACT_LINK_MAP[side].items():
                    prim_path = f"{self.robot_prim}/{link_name}/contact_sensor_{part.lower()}"
                    cs = ContactSensor(
                        prim_path=prim_path,
                        name=f"cs_{side}_{part}",
                        min_threshold=0.0,
                        max_threshold=500.0,
                        radius=-1.0,
                    )
                    cs.initialize()
                    sensors[side][part] = cs
        except Exception as exc:  # noqa: BLE001
            print(f"[WARN] ContactSensor 挂载受限（{exc}），将回退到关节力矩代理触觉", flush=True)
            return {}
        return sensors

    # ---- 上肢控制下发（独立左右臂/手，关闭自动镜像） ------------------------
    def set_upper_body_targets_rad(
        self,
        arm_L: np.ndarray,
        arm_R: np.ndarray,
        hand_L: np.ndarray,
        hand_R: np.ndarray,
    ) -> None:
        """按度（deg）独立下发左右臂与左右手关节目标（严格关闭自动镜像）。"""
        pairs = (
            list(zip(ARM_L, arm_L))
            + list(zip(ARM_R, arm_R))
            + list(zip(HAND_L, hand_L))
            + list(zip(HAND_R, hand_R))
        )
        for name, rad in pairs:
            deg = math.degrees(float(rad))
            lo, hi = self.limits_deg.get(name, (-180.0, 180.0))
            deg_clamped = max(lo, min(hi, deg))
            self.teleop_mod.set_target(self.stage, name, deg_clamped)
            self._last_cmd_deg[name] = deg_clamped

    def step_control(self) -> None:
        """推进 1 个 100 Hz 控制步（下肢步进 + 2 个 200 Hz 物理步 + 渲染）。"""
        self.lower_bridge.step_lower_body()
        for _ in range(self._substeps):
            self.world.step(render=False)
        self.world.render()

    # ---- 位姿与外参读取（显式 USD 行向量转置 + 相机光学系翻转） --------------
    def _link_world_pose(self, prim_path: str) -> np.ndarray:
        from pxr import Usd, UsdGeom
        cache = UsdGeom.XformCache(Usd.TimeCode.Default())
        prim = self.stage.GetPrimAtPath(prim_path)
        if not prim or not prim.IsValid():
            raise RuntimeError(f"USD Prim 不存在：{prim_path}")
        return gf_matrix_to_numpy(cache.GetLocalToWorldTransform(prim))

    def get_base_world_pose(self) -> np.ndarray:
        if self.art is not None:
            pos, quat = self.art.get_world_pose()
            return make_T(quat_wxyz_to_matrix(quat), pos)
        return self._link_world_pose(f"{self.robot_prim}/LINK_BASE")

    def get_table_world_pose(self) -> np.ndarray:
        return self._link_world_pose(self.table_prim)

    def get_camera_pose_in_base(self) -> np.ndarray:
        """返回 `T_base_cam`（光学系：+Z 朝前、+Y 朝下）。

        若 USD 中存在相机 Prim，则显式右乘 `USD_CAM_TO_OPTICAL` 完成 -Z/+Y → +Z/-Y 翻转；
        否则回退到 URDF 中 `LINK_O2S_LEFT_RGB` 的实时正运动学外参。
        """
        if self._camera_prim_path is not None:
            T_w_base = self.get_base_world_pose()
            T_w_cam_usd = self._link_world_pose(self._camera_prim_path)
            return inv_T(T_w_base) @ T_w_cam_usd @ USD_CAM_TO_OPTICAL
        q_head = {
            "J12_TORSO_YAW": 0.0,
            "J41_HEAD_PITCH": float(self.table_cfg["scene"]["head_pitch_rad"]),
            "J42_HEAD_YAW": float(self.table_cfg["scene"]["head_yaw_rad"]),
        }
        return self.urdf.fk(CAMERA_LINK, q_head)

    def get_head_camera_image(self) -> np.ndarray:
        """读取头部相机 BGR 图像（640×544×3 uint8）。"""
        if self._camera_sensor is None:
            raise RuntimeError("头部相机传感器未初始化，请检查 USD 相机路径或使用 --use-gt-pose")
        rgba = self._camera_sensor.get_rgba()
        if rgba is None or rgba.size == 0:
            raise RuntimeError("头部相机尚未出图")
        rgb = np.asarray(rgba[:, :, :3], dtype=np.uint8)
        return rgb[:, :, ::-1].copy()  # RGB -> BGR（供 OpenCV ArUco 使用）

    # ---- 力矩与三维接触力代理读取（供 SafetyLogger 与触觉闭环） --------------
    def _read_joint_torques(self, joint_names: list[str], kp_deg_fallback: float) -> dict[str, float]:
        out = {}
        if self.art is not None:
            try:
                efforts = np.asarray(self.art.get_measured_joint_efforts(), dtype=float)
                for n in joint_names:
                    idx = self._dof_map.get(n)
                    out[n] = float(efforts[idx]) if (idx is not None and idx < len(efforts)) else 0.0
                return out
            except Exception:  # noqa: BLE001
                pass
        # 回退方案（ik 运动学底座模式）：根据 USD 驱动位置误差估算准静态力矩 τ ≈ kp_deg * (cmd_deg - actual_deg)
        for n in joint_names:
            actual = self.teleop_mod.read_actual_joint_deg(self.stage, n)
            cmd = self._last_cmd_deg.get(n, 0.0)
            out[n] = kp_deg_fallback * (cmd - actual) if actual is not None else 0.0
        return out

    def get_finger_torques_nm(self) -> dict[str, float]:
        return self._read_joint_torques(HAND_L + HAND_R, kp_deg_fallback=50.0 * math.pi / 180.0)

    def get_wrist_torques_nm(self) -> dict[str, float]:
        return self._read_joint_torques(WRIST_JOINTS, kp_deg_fallback=50.0 * math.pi / 180.0)

    def get_contact_forces(self) -> dict[str, dict[str, tuple[float, float]]]:
        """读取左右手 6 个指尖 + 掌心的接触力，分解为 `(法向承重分量 N, 侧向剪切分量 N)`。"""
        out: dict[str, dict[str, tuple[float, float]]] = {"L": {}, "R": {}}
        if self._contact_sensors:
            for side in ("L", "R"):
                for part, cs in self._contact_sensors[side].items():
                    frame = cs.get_current_frame()
                    if frame and frame.get("in_contact", False):
                        f_vec = np.asarray(frame.get("force", [0.0, 0.0, 0.0]), dtype=float)
                        if f_vec.size == 3:
                            # 世界系下以竖直 Z 分量近似支撑法向，水平 XY 合力近似侧向剪切
                            fn = abs(float(f_vec[2]))
                            ft = float(math.hypot(f_vec[0], f_vec[1]))
                        else:
                            fn, ft = abs(float(f_vec.ravel()[0])), 0.0
                        out[side][part] = (fn, ft)
                    else:
                        out[side][part] = (0.0, 0.0)
            return out

        # 若无 ContactSensor，用手指关节力矩 / 有效力臂（~0.04 m）做一阶触觉代理
        f_torq = self.get_finger_torques_nm()
        for side, hlist in (("L", HAND_L), ("R", HAND_R)):
            out[side]["THUMB"] = (abs(f_torq[hlist[1]]) / 0.04, abs(f_torq[hlist[0]]) / 0.06)
            out[side]["INDEX"] = (abs(f_torq[hlist[3]]) / 0.04, abs(f_torq[hlist[4]]) / 0.04)
            out[side]["MIDDLE"] = (abs(f_torq[hlist[5]]) / 0.04, abs(f_torq[hlist[6]]) / 0.04)
            out[side]["PALM"] = (0.0, 0.0)
        return out

    def close(self) -> None:
        self.app.close()
