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
        app_cfg = {"headless": self.headless, "multi_gpu": False}
        if not self.headless and experience_kit and Path(experience_kit).exists():
            app_cfg["experience"] = experience_kit
        self.app = SimulationApp(app_cfg)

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
        try:
            import carb.settings
            _s = carb.settings.get_settings()
            _s.set("/rtx/post/aa/op", 0)
            _s.set("/rtx/post/dlss/execMode", 3)
        except Exception:  # noqa: BLE001
            pass

        # 2) 设置初始站位与底座动力学模式
        mount = self.stage.GetPrimAtPath(scene_cfg["robot_mount_prim"])
        spawn_z = 1.07 if self.leg_mode == "policy" else init_z
        mount.GetAttribute("xformOp:translate").Set(Gf.Vec3d(init_xy[0], init_xy[1], spawn_z))

        link_base = self.stage.GetPrimAtPath(f"{self.robot_prim}/LINK_BASE")
        # PhysX 严禁在带 ArticulationRootAPI 的刚体上启用 kinematicEnabled=True；
        # ik 模式改用 UsdPhysics.FixedJoint 将 LINK_BASE 锚定到世界系，彻底杜绝腿乱飞同时保留上肢真实物理碰撞与力矩！
        if link_base.GetAttribute("physics:kinematicEnabled"):
            link_base.GetAttribute("physics:kinematicEnabled").Set(False)
        if self.leg_mode == "ik":
            from pxr import UsdPhysics
            joint = UsdPhysics.FixedJoint.Define(self.stage, "/World/BaseFixedJoint")
            joint.CreateBody1Rel().SetTargets([link_base.GetPath()])
            joint.CreateLocalPos0Attr().Set(Gf.Vec3f(float(init_xy[0]), float(init_xy[1]), float(init_z)))
            joint.CreateLocalRot0Attr().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
            joint.CreateLocalPos1Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
            joint.CreateLocalRot1Attr().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))

        # 3) 配置上肢遥操作增益（按度标定，遵循 README §5.2，不乘 pi/180）
        ws = str(WORKSPACE_ROOT)
        if ws not in sys.path:
            sys.path.insert(0, ws)
        import grasp_teleop_table3_policy as leg_mod
        import keyboard_grasp_teleop as teleop_mod
        self.teleop_mod = teleop_mod
        teleop_mod.configure_gains(self.stage)
        # 调柔手腕与手指 PD 并显式核对/锁定 DriveAPI maxForce（1.1 / 5.0 N·m），零修改同事原始脚本
        from pxr import UsdPhysics as _UsdPhysics
        finger_max_f = float(sim_cfg.get("finger_torque_limit_nm", 1.1))
        wrist_max_f = float(sim_cfg.get("wrist_torque_limit_nm", 5.0))
        finger_drv_max = min(finger_max_f, 0.95)
        wrist_drv_max = min(wrist_max_f, 4.50)
        for _jn in ARM_L[:5] + ARM_R[:5]:
            _drv = teleop_mod.make_drive(self.stage, _jn)
            _drv.GetStiffnessAttr().Set(200.0)
            _drv.GetDampingAttr().Set(8.0)
        for _jn in HAND_L + HAND_R:
            _drv = teleop_mod.make_drive(self.stage, _jn)
            _drv.GetStiffnessAttr().Set(0.5)
            _drv.GetDampingAttr().Set(0.12)
            _drv.GetMaxForceAttr().Set(finger_drv_max)
        for _jn in WRIST_JOINTS:
            _drv = teleop_mod.make_drive(self.stage, _jn)
            _drv.GetStiffnessAttr().Set(3.5)
            _drv.GetDampingAttr().Set(0.50)
            _drv.GetMaxForceAttr().Set(wrist_drv_max)
        print(
            f"[INFO] 已配置上肢柔顺 PD 与 DriveAPI.maxForce: "
            f"arm(kp=200, kd=8), finger(kp=0.5, kd=0.12, maxForce={finger_drv_max:.2f}/{finger_max_f:.1f} N·m), "
            f"wrist(kp=3.5, kd=0.50, maxForce={wrist_drv_max:.2f}/{wrist_max_f:.1f} N·m)",
            flush=True,
        )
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
            z_lo = float(heights[0])
            q_init = leg_mod.ik_ref(heights, joint_table, max(init_z, z_lo)).copy()
            if init_z < z_lo:
                q_68 = q_init.copy()
                q_68[0] = q_68[1] = math.radians(-55.0)
                q_68[2] = math.radians(-8.0)
                q_68[3] = math.radians(8.0)
                q_68[4] = q_68[5] = 0.0
                q_68[6] = q_68[7] = math.radians(110.0)
                q_68[8] = q_68[9] = math.radians(-39.0)
                alpha = float(np.clip((z_lo - init_z) / max(1e-6, z_lo - 0.68), 0.0, 1.15))
                q_init = q_init + alpha * (q_68 - q_init)
            self._ik_q_init = q_init.copy()
            for i, name in enumerate(leg_mod.LEG_ORDER):
                deg_val = float(np.degrees(q_init[i]))
                teleop_mod.set_target(self.stage, name, deg_val)
                _jp = self.stage.GetPrimAtPath(f"{self.robot_prim}/joints/{name}")
                if _jp.IsValid():
                    _attr = _jp.GetAttribute("state:angular:physics:position")
                    if _attr.IsValid():
                        _attr.Set(deg_val)
                    _vattr = _jp.GetAttribute("state:angular:physics:velocity")
                    if _vattr.IsValid():
                        _vattr.Set(0.0)
        self.limits_deg = teleop_mod.load_limits()

        # 头部默认俯仰角（看向桌面 AprilTag）与躯干归零；
        # 双臂落地时微微收在身侧（肩微后收 +10°、肘微屈 -25°），防止站稳/下蹲阶段误碰桌沿把桌子推远！
        teleop_mod.set_target(self.stage, "J12_TORSO_YAW", 0.0)
        self._head_pitch_rad = float(scene_cfg["head_pitch_rad"])
        self._head_yaw_rad = float(scene_cfg["head_yaw_rad"])
        for _hj in ("J41_HEAD_PITCH", "J42_HEAD_YAW"):
            _hdrv = teleop_mod.make_drive(self.stage, _hj)
            _hdrv.GetStiffnessAttr().Set(200.0)
            _hdrv.GetDampingAttr().Set(5.0)
            _hdrv.GetMaxForceAttr().Set(50.0)
        teleop_mod.set_target(self.stage, "J41_HEAD_PITCH", math.degrees(self._head_pitch_rad))
        teleop_mod.set_target(self.stage, "J42_HEAD_YAW", math.degrees(self._head_yaw_rad))
        for jn, deg in (
            ("J13_SHOULDER_PITCH_L", 10.0), ("J27_SHOULDER_PITCH_R", 10.0),
            ("J16_ELBOW_PITCH_L", -25.0), ("J30_ELBOW_PITCH_R", -25.0),
        ):
            teleop_mod.set_target(self.stage, jn, deg)

        # 4) 初始化 World（200 Hz 物理 / 100 Hz 渲染与控制）
        physics_dt = 1.0 / float(sim_cfg["physics_hz"])
        control_dt = 1.0 / float(sim_cfg["control_hz"])
        self._substeps = max(1, int(round(control_dt / physics_dt)))
        self.world = World(physics_prim_path="/World/physicsScene", physics_dt=physics_dt, rendering_dt=control_dt)
        self.world.reset()
        self.world.step(render=False)

        # 5) 初始化 SingleArticulation（policy 与 ik 模式均开启，用于位姿与真实关节力矩读取）
        self.art = SingleArticulation(self.robot_prim, reset_xform_properties=False)
        self.art.initialize()
        self._dof_map: dict[str, int] = {n: i for i, n in enumerate(self.art.dof_names)}
        if "J41_HEAD_PITCH" in self._dof_map:
            self.art.set_joint_positions(
                np.array([self._head_pitch_rad], dtype=np.float32),
                joint_indices=[self._dof_map["J41_HEAD_PITCH"]],
            )
        if self.leg_mode == "ik" and hasattr(self, "_ik_q_init"):
            _leg_idx = [self._dof_map[n] for n in leg_mod.LEG_ORDER if n in self._dof_map]
            _leg_pos = np.array([self._ik_q_init[i] for i, n in enumerate(leg_mod.LEG_ORDER) if n in self._dof_map], dtype=np.float32)
            self.art.set_joint_positions(_leg_pos, joint_indices=_leg_idx)
            self.art.set_joint_velocities(np.zeros_like(_leg_pos), joint_indices=_leg_idx)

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
        # 若同事 USD 中未内置相机 Prim，按 URDF 外参动态挂载到 LINK_HEAD_YAW/head_cam（零修改原 USD 文件）
        head_path = f"{self.robot_prim}/LINK_HEAD_YAW"
        head_prim = self.stage.GetPrimAtPath(head_path)
        if head_prim and head_prim.IsValid():
            from pxr import Gf, UsdGeom
            cam_path = f"{head_path}/head_cam"
            cam_usd = UsdGeom.Camera.Define(self.stage, cam_path)
            # 由 URDF 计算 LINK_HEAD_YAW -> LINK_O2S_LEFT_RGB 相对外参，并转为 USD 相机系（-Z 朝前, +Y 朝上）
            q_zero = {"J12_TORSO_YAW": 0.0, "J41_HEAD_PITCH": 0.0, "J42_HEAD_YAW": 0.0}
            T_base_head = self.urdf.fk("LINK_HEAD_YAW", q_zero)
            T_base_opt = self.urdf.fk(CAMERA_LINK, q_zero)
            T_head_usd = inv_T(T_base_head) @ T_base_opt @ USD_CAM_TO_OPTICAL.T
            # USD Gf.Matrix4d 采用行向量约定，需转置
            m = T_head_usd.T
            gf_mat = Gf.Matrix4d(
                float(m[0, 0]), float(m[0, 1]), float(m[0, 2]), float(m[0, 3]),
                float(m[1, 0]), float(m[1, 1]), float(m[1, 2]), float(m[1, 3]),
                float(m[2, 0]), float(m[2, 1]), float(m[2, 2]), float(m[2, 3]),
                float(m[3, 0]), float(m[3, 1]), float(m[3, 2]), float(m[3, 3]),
            )
            xformable = UsdGeom.Xformable(cam_usd.GetPrim())
            xformable.ClearXformOpOrder()
            xformable.AddTransformOp().Set(gf_mat)
            # 按 table_params.yaml 内参设置针孔焦距（horizontalAperture=20.955mm）
            w, h = self.table_cfg["camera"]["resolution"]
            fx = float(self.table_cfg["camera"]["fx"])
            horiz_ap = 20.955
            vert_ap = horiz_ap * float(h) / float(w)
            focal_len = fx * horiz_ap / float(w)
            cam_usd.CreateHorizontalApertureAttr().Set(horiz_ap)
            cam_usd.CreateVerticalApertureAttr().Set(vert_ap)
            cam_usd.CreateFocalLengthAttr().Set(focal_len)
            cam_usd.CreateClippingRangeAttr().Set(Gf.Vec2f(0.05, 100.0))
            print(f"[INFO] 已按 URDF 外参动态挂载头部相机：{cam_path} (f={focal_len:.2f}mm)", flush=True)
            return cam_path
        return None

    def _init_camera_sensor(self):
        if self._camera_prim_path is None:
            print("[WARN] 未在 USD Stage 中找到头部相机 Prim，图像感知将无法出图（可用 --use-gt-pose 调试）", flush=True)
            return None
        try:
            from isaacsim.sensors.camera import Camera
            w, h = self.table_cfg["camera"]["resolution"]
            w, h = int(w), int(h)
            if (w, h) != (640, 544):
                w, h = 640, 544
            cam = Camera(prim_path=self._camera_prim_path, resolution=(w, h))
            cam.initialize()
            try:
                import carb.settings
                carb.settings.get_settings().set("/rtx/post/aa/op", 0)
            except Exception:  # noqa: BLE001
                pass
            K_mat = np.asarray(cam.get_intrinsics_matrix(), dtype=np.float64)
            print(
                f"[INFO] 头部相机已锁定分辨率 {cam.get_resolution()}，"
                f"动态内参 fx={K_mat[0,0]:.2f} fy={K_mat[1,1]:.2f} cx={K_mat[0,2]:.2f} cy={K_mat[1,2]:.2f}",
                flush=True,
            )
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

    def set_torso_yaw_rad(self, yaw_rad: float) -> None:
        """设置躯干偏航角 J12_TORSO_YAW（rad），用于像人一样自然转腰正对桌子。"""
        deg = math.degrees(float(yaw_rad))
        lo, hi = self.limits_deg.get("J12_TORSO_YAW", (-45.0, 45.0))
        deg_clamped = max(lo, min(hi, deg))
        self.teleop_mod.set_target(self.stage, "J12_TORSO_YAW", deg_clamped)
        self._last_cmd_deg["J12_TORSO_YAW"] = deg_clamped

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

    def get_camera_intrinsics(self) -> np.ndarray | None:
        """动态读取 Isaac Sim Camera.get_intrinsics_matrix() 真实内参矩阵（3×3）。"""
        if self._camera_sensor is None:
            return None
        return np.asarray(self._camera_sensor.get_intrinsics_matrix(), dtype=np.float64)

    def _ensure_verify_cameras(self) -> tuple[Any, Any]:
        if hasattr(self, "_verify_cams") and self._verify_cams is not None:
            return self._verify_cams
        from isaacsim.sensors.camera import Camera
        from pxr import Gf, UsdGeom

        def _make_lookat_cam(prim_path: str, eye: tuple[float, float, float], target: tuple[float, float, float], focal_mm: float = 24.0):
            cam_usd = UsdGeom.Camera.Define(self.stage, prim_path)
            e = np.array(eye, dtype=float)
            t = np.array(target, dtype=float)
            fwd = t - e
            fwd /= np.linalg.norm(fwd)
            up = np.array([0.0, 0.0, 1.0], dtype=float)
            right = np.cross(fwd, up)
            right /= np.linalg.norm(right)
            up_ortho = np.cross(right, fwd)
            # USD camera: +X right, +Y up, -Z forward
            T = np.eye(4, dtype=float)
            T[:3, 0] = right
            T[:3, 1] = up_ortho
            T[:3, 2] = -fwd
            T[:3, 3] = e
            m = T.T
            gf_mat = Gf.Matrix4d(*[float(m[r, c]) for r in range(4) for c in range(4)])
            xf = UsdGeom.Xformable(cam_usd.GetPrim())
            xf.ClearXformOpOrder()
            xf.AddTransformOp().Set(gf_mat)
            cam_usd.CreateHorizontalApertureAttr().Set(36.0)
            cam_usd.CreateVerticalApertureAttr().Set(27.0)
            cam_usd.CreateFocalLengthAttr().Set(float(focal_mm))
            cam_usd.CreateClippingRangeAttr().Set(Gf.Vec2f(0.05, 50.0))
            c = Camera(prim_path=prim_path, resolution=(800, 600))
            c.initialize()
            return c

        pano = _make_lookat_cam("/World/VerifyPanoCam", (-1.25, -1.20, 1.35), (0.0, 0.0, 0.72), focal_mm=24.0)
        closeup = _make_lookat_cam("/World/VerifyCloseupCam", (-0.32, 0.78, 0.84), (-0.12, 0.25, 0.72), focal_mm=32.0)
        self._verify_cams = (pano, closeup)
        return self._verify_cams

    def capture_verify_frame(self, save_path: Path | str, caption: str = "") -> Path | None:
        """保存核查截图（左：全景第三人称；右：手部与桌腿特写），Headless 与 GUI 通用。"""
        try:
            import cv2
            pano, closeup = self._ensure_verify_cameras()
            # 额外渲染 3 帧确保新相机画面刷新到位
            for _ in range(3):
                self.world.render()
            rgba_p = pano.get_rgba()
            rgba_c = closeup.get_rgba()
            if rgba_p is None or rgba_p.size == 0 or rgba_c is None or rgba_c.size == 0:
                return None
            bgr_p = np.asarray(rgba_p[:, :, :3], dtype=np.uint8)[:, :, ::-1].copy()
            bgr_c = np.asarray(rgba_c[:, :, :3], dtype=np.uint8)[:, :, ::-1].copy()
            if bgr_p.shape[:2] != (600, 800):
                bgr_p = cv2.resize(bgr_p, (800, 600))
            if bgr_c.shape[:2] != (600, 800):
                bgr_c = cv2.resize(bgr_c, (800, 600))
            combo = np.hstack([bgr_p, bgr_c])
            cv2.rectangle(combo, (0, 0), (combo.shape[1], 36), (20, 20, 20), -1)
            cv2.putText(combo, f"PANORAMA | {caption}", (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(combo, "HAND / TABLE_LEG CLOSEUP", (812, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 255, 200), 1, cv2.LINE_AA)
            out = Path(save_path)
            out.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out), combo)
            return out
        except Exception as exc:  # noqa: BLE001
            print(f"[WARN] 核查截图保存失败({save_path}): {exc}", flush=True)
            return None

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
