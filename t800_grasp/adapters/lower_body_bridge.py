"""下肢协同桥接层：外层封装同事的 `grasp_teleop_table3_policy.py` 与 `keyboard_grasp_teleop.py`。

模块职责（Isaac Sim 薄封装层；将来切 ROS 2 时仅替换本目录）：
  1. 复用同事原包的 `load_policy()`、`load_ik_table()`、`ik_ref()`、`LEG_ORDER`、`LEG_DEFAULT`、
     `ACTION_SCALE`、`leg_gains()`、`LEG_GAIN_RAD_TO_DEG` 与 `keyboard_grasp_teleop.set_target()`，
     **零修改**任何原始交付文件；
  2. 同时兼容两种下肢驱动模式：
       * `--leg-mode ik`：运动学底座 + IK 腿参考表（适合纯上身抓取调试）；
       * `--leg-mode policy`：动态底座 + 100 Hz 蹲起策略 `model_5741.pt`（含训练 armature 与
         README §5.2 的 `pi/180` USD 驱动增益单位换算）；
  3. 向上肢状态机暴露干净的异步 Python 接口：
       * `request_base_adjust(dz, dx=0.0, dy=0.0, dyaw=0.0) -> dict`（含安全高度下限限幅）；
       * `get_lower_body_status() -> dict`（返回 `base_z`、`target_z`、`is_reached`、`is_stable`、
         `fault` 摔倒判定）；
       * `step_lower_body()`（每个 100 Hz 控制步由 `IsaacGraspEnv.step_control()` 调用）。
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

from ..core.config_loader import WORKSPACE_ROOT
from ..core.transforms import quat_wxyz_to_matrix


def _import_colleague_modules():
    """按需导入同事原包模块（保持根目录洁净，不修改原文件）。"""
    ws = str(WORKSPACE_ROOT)
    if ws not in sys.path:
        sys.path.insert(0, ws)
    import grasp_teleop_table3_policy as leg_mod  # noqa: E402
    import keyboard_grasp_teleop as teleop_mod    # noqa: E402
    return leg_mod, teleop_mod


class LowerBodyBridge:
    """上肢 -> 下肢异步协同桥接器（兼容 `ik` 与 `policy` 双模式）。"""

    def __init__(
        self,
        stage: Any,
        art: Any | None,
        leg_mode: str,
        table_cfg: dict,
        initial_base_xy: tuple[float, float],
        initial_squat_height: float,
        height_rate_mps: float = 0.10,
        checkpoint_path: str | None = None,
        leg_gain_scale: float = 1.0,
    ):
        self.stage = stage
        self.art = art
        self.leg_mode = str(leg_mode)
        self.height_rate = float(height_rate_mps)
        self.dt = 1.0 / float(table_cfg["sim"]["control_hz"])

        self.leg_mod, self.teleop_mod = _import_colleague_modules()

        # 加载 IK 高度参考表（来自同事包 data/ik_table.npz）
        self.heights, self.joint_table = self.leg_mod.load_ik_table(self.leg_mod.IK_TABLE)
        sim_cfg = table_cfg["sim"]
        default_min_z = 0.80 if self.leg_mode == "ik" else min(0.82, float(sim_cfg.get("min_safe_base_z_m", 0.86)))
        self.min_safe_z = max(float(self.heights[0]), default_min_z)
        self.max_safe_z = min(float(self.heights[-1]), float(sim_cfg.get("max_base_z_m", 1.01)))
        self.reached_tol_m = float(sim_cfg.get("base_z_reached_tol_m", 0.008))
        self.stable_req_ticks = int(sim_cfg.get("base_stable_ticks", 25))
        self.fall_z_m = float(sim_cfg.get("base_fall_z_m", 0.65))
        self.fall_upright_min = float(sim_cfg.get("base_fall_upright_min", 0.5))

        self.base_xy = [float(initial_base_xy[0]), float(initial_base_xy[1])]
        self.desired_z = float(np.clip(initial_squat_height, self.min_safe_z, self.max_safe_z))
        self.ramped_z = float(self.leg_mod.STAND_TARGET if self.leg_mode == "policy" else self.desired_z)
        self.prev_action = np.zeros(12, dtype=np.float64)
        self.leg_idx = np.zeros(12, dtype=int)
        self.policy = None

        self._stable_ticks = 0
        self._last_base_z = self.ramped_z
        self._last_fault = False
        self._pending_xy_yaw = {"dx": 0.0, "dy": 0.0, "dyaw": 0.0}

        # 配置腿部 USD 驱动增益：严格遵循 README §5.2，训练增益（N·m/rad）必须乘 pi/180 转为每度！
        for name in self.teleop_mod.LEG_JOINTS:
            kp, kd = self.leg_mod.leg_gains(name)
            self.teleop_mod.set_gain(
                self.stage,
                name,
                kp * self.leg_mod.LEG_GAIN_RAD_TO_DEG * float(leg_gain_scale),
                kd * self.leg_mod.LEG_GAIN_RAD_TO_DEG * float(leg_gain_scale),
            )

        if self.leg_mode == "policy":
            if self.art is None:
                raise RuntimeError("leg_mode='policy' 需要动态底座的 SingleArticulation 实例")
            dof_names = list(self.art.dof_names)
            self.leg_idx = np.array([dof_names.index(n) for n in self.leg_mod.LEG_ORDER], dtype=int)
            # 注入与训练一致的转子惯量 armature（同事脚本 L321-329）
            armature = np.array([[
                0.2427264, 0.2427264,
                0.14110848, 0.14110848,
                0.0448737, 0.0448737,
                0.2427264, 0.2427264,
                0.0354625, 0.0354625,
                0.0354625, 0.0354625,
            ]])
            self.art._articulation_view.set_armatures(armature, joint_indices=self.leg_idx.tolist())
            ckpt = checkpoint_path or self.leg_mod.DEFAULT_CKPT
            self.policy = self.leg_mod.load_policy(ckpt)
            self._init_stand_pose()
        else:
            # ik 模式下直接按初始高度设置腿部 IK
            q_init = self.leg_mod.ik_ref(self.heights, self.joint_table, self.ramped_z)
            self._apply_legs_rad(q_init)

    def _init_stand_pose(self) -> None:
        """策略模式启动时写入训练站姿 reset 分布（1.0121 m），防止直腿初始态摔倒。"""
        stand_q = self.leg_mod.ik_ref(self.heights, self.joint_table, self.leg_mod.STAND_TARGET)
        self.art.set_joint_positions(
            np.asarray(stand_q, dtype=np.float32),
            joint_indices=self.leg_idx.tolist(),
        )
        self.art.set_world_pose(
            position=np.array([self.base_xy[0], self.base_xy[1], 1.0121]),
            orientation=np.array([1.0, 0.0, 0.0, 0.0]),
        )
        self._apply_legs_rad(stand_q)

    def _apply_legs_rad(self, q_rad: np.ndarray) -> None:
        """按度写入 12 个腿关节目标（不裁剪，与策略训练一致）。"""
        for i, name in enumerate(self.leg_mod.LEG_ORDER):
            self.teleop_mod.set_target(self.stage, name, float(np.degrees(q_rad[i])))

    def _read_base_z_and_upright(self) -> tuple[float, float]:
        if self.art is not None:
            pos, quat = self.art.get_world_pose()
            upright = float(quat_wxyz_to_matrix(quat)[2, 2])
            return float(pos[2]), upright
        from pxr import Usd, UsdGeom
        cache = UsdGeom.XformCache(Usd.TimeCode.Default())
        prim = self.stage.GetPrimAtPath("/World/RobotMount")
        T = cache.GetLocalToWorldTransform(prim)
        return float(T.ExtractTranslation()[2]), 1.0

    # ---- 对外暴露的异步 Python 接口（供上肢 GraspFSM 调用） ----------------
    def request_base_adjust(
        self,
        dz: float,
        dx: float = 0.0,
        dy: float = 0.0,
        dyaw: float = 0.0,
    ) -> dict:
        """异步请求下肢调整目标高度（附带 dx/dy/dyaw 导航建议记录与安全高度限幅）。"""
        raw_target = self._last_base_z + float(dz)
        clamped_z = float(np.clip(raw_target, self.min_safe_z, self.max_safe_z))
        was_clamped = abs(clamped_z - raw_target) > 1e-6

        self.desired_z = clamped_z
        self._stable_ticks = 0
        self._pending_xy_yaw = {"dx": float(dx), "dy": float(dy), "dyaw": float(dyaw)}
        return {
            "accepted": True,
            "requested_dz_m": round(float(dz), 4),
            "target_base_z_m": round(clamped_z, 4),
            "clamped_by_safety_limit": was_clamped,
            "min_safe_z_m": self.min_safe_z,
            "note": "本阶段仅执行 dz 高度调节，dx/dy/dyaw 留给下肢导航节点",
        }

    def get_lower_body_status(self) -> dict:
        """查询下肢当前高度、到位标志、连续稳态标志与摔倒故障状态。"""
        err_z = self._last_base_z - self.desired_z
        is_reached = abs(err_z) <= self.reached_tol_m
        is_stable = is_reached and (self._stable_ticks >= self.stable_req_ticks) and (not self._last_fault)
        return {
            "leg_mode": self.leg_mode,
            "base_z": round(self._last_base_z, 4),
            "target_z": round(self.desired_z, 4),
            "ramped_z": round(self.ramped_z, 4),
            "err_z_mm": round(err_z * 1000.0, 2),
            "is_reached": bool(is_reached),
            "is_stable": bool(is_stable),
            "stable_ticks": int(self._stable_ticks),
            "fault": bool(self._last_fault),
        }

    # ---- 每个 100 Hz 控制步推进下肢 ---------------------------------------
    def step_lower_body(self) -> dict:
        """推进一步下肢控制（ik 或 policy），并更新连续稳态计数器与摔倒判定。"""
        max_step = self.height_rate * self.dt
        self.ramped_z += float(np.clip(self.desired_z - self.ramped_z, -max_step, max_step))

        if self.leg_mode == "ik":
            from pxr import Gf
            q_ik = self.leg_mod.ik_ref(self.heights, self.joint_table, self.ramped_z)
            self._apply_legs_rad(q_ik)
            mount = self.stage.GetPrimAtPath("/World/RobotMount")
            mount.GetAttribute("xformOp:translate").Set(
                Gf.Vec3d(self.base_xy[0], self.base_xy[1], self.ramped_z)
            )
            base_z, upright = self._read_base_z_and_upright()
            self._last_fault = False
        else:
            import torch
            pos, quat = self.art.get_world_pose()
            rot = quat_wxyz_to_matrix(quat)
            ang_b = rot.T @ np.asarray(self.art.get_angular_velocity())
            q = np.asarray(self.art.get_joint_positions())[self.leg_idx]
            qd = np.asarray(self.art.get_joint_velocities())[self.leg_idx]
            base_z = float(pos[2])
            upright = float(rot[2, 2])
            obs = np.concatenate([
                ang_b,
                -rot[2, :],
                q - self.leg_mod.LEG_DEFAULT,
                qd,
                self.prev_action,
                [base_z],
                [self.ramped_z],
                [base_z - self.ramped_z],
            ]).astype(np.float32)
            with torch.inference_mode():
                action = self.policy(torch.from_numpy(obs).unsqueeze(0))[0].numpy()
            q_cmd = self.leg_mod.ik_ref(self.heights, self.joint_table, self.ramped_z) + self.leg_mod.ACTION_SCALE * action
            self._apply_legs_rad(q_cmd)
            self.prev_action = action
            self._last_fault = bool(base_z < self.fall_z_m or upright < self.fall_upright_min)

        self._last_base_z = base_z
        if abs(base_z - self.desired_z) <= self.reached_tol_m and not self._last_fault:
            self._stable_ticks += 1
        else:
            self._stable_ticks = 0
        return self.get_lower_body_status()
