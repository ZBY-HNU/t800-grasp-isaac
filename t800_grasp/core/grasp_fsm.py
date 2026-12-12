"""统一抓取状态机模块（零 Isaac 依赖，严禁 import isaacsim）。

模块职责：
  实现从视觉感知到 10–20 s 保持期安全审计的完整闭环状态机：
    WAIT → PERCEIVE → BASE_ADJUST（请求下肢调高并等待站稳）→ REPERCEIVE_LOCK（复测收敛并冻结锁姿）
    → BRANCH_PLAN（16 起点整链规划与可达闸门）→ HAND_OPEN → APPROACH → PREGRASP → GRASP（关节空间余弦插值）
    → DISTURBANCE_GATE（抓前扰动闸门）→ HAND_CLOSE（锁死双臂关节 + 100 Hz 触觉闭环）
    → LIFT（方案 B 下肢微抬 / 方案 A 上肢抬升）→ HOLD（10–20 s 保持期监控）→ DONE / GRASP_FAILED

架构解耦：
  * 本模块只依赖抽象接口 `env` 与 `lower_bridge`（鸭子类型 / Protocol），不直接接触任何 USD/PhysX API；
  * 仿真运行时由 `adapters/isaac_env.py` 与 `adapters/lower_body_bridge.py` 提供实现；
  * 未来迁移 ROS 2 真机时，本模块一行不用改，只需替换 `adapters/` 目录。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .base_adjust import compute_base_adjustment, format_adjustment
from .config_loader import grasp_poses_in_world
from .kinematics_ik import ARM, HAND, ArmIK, URDFModel, chain_out_of_reach, plan_branch
from .transforms import cosine_profile, inv_T, make_T, rot_angle
from .vision_pnp import PoseFilter, TableDetector
from ..eval.safety_logger import SafetyLogger


@dataclass
class FSMConfig:
    """状态机运行时可调参数。"""
    mode: str = "crossbeam"
    lift_plan: str | None = None          # None 时取 grasp_modes.yaml 默认值（B）
    hold_seconds: float = 12.0            # 保持期时长（推荐 10–20 s）
    wait_seconds: float = 1.0             # 启动稳定等待时长
    perceive_frames: int = 5              # 每次视觉感知采集帧数（多帧中值+EMA）
    base_adjust_timeout_s: float = 8.0    # 等待下肢调高站稳的最大超时
    squat_override_dz: float | None = None
    use_gt_table_pose: bool = False       # 调试开关：True 时跳过 PnP 直接用真值位姿
    speed: float = 1.0                    # 动作速度倍率（如 0.3 表示 0.3 倍慢动作便于观察）
    output_dir: Path = field(default_factory=lambda: Path("t800_grasp/outputs"))


class GraspFSM:
    """T800 Pro 双臂抓取统一状态机。"""

    def __init__(
        self,
        env: Any,
        lower_bridge: Any,
        urdf: URDFModel,
        table_cfg: dict,
        mode_cfg: dict,
        home_posture: dict,
        fsm_cfg: FSMConfig,
    ):
        self.env = env
        self.lower = lower_bridge
        self.urdf = urdf
        self.table_cfg = table_cfg
        self.mode_cfg = mode_cfg
        self.home_posture = dict(home_posture)
        self.cfg = fsm_cfg

        self.control_hz = float(table_cfg["sim"]["control_hz"])
        self.dt = 1.0 / self.control_hz
        self.sim_time = 0.0
        self.state = "WAIT"

        # 纯 URDF 运动学双臂 IK
        self.arms = {side: ArmIK(urdf, side, home_posture) for side in ("L", "R")}

        # 视觉检测器 + 多帧滤波器（含伸手前冻结锁姿）
        self.detector = TableDetector(table_cfg)
        self.pose_filter = PoseFilter(window_size=7, ema_alpha=0.35, min_samples=3)

        # 手指开/闭目标与方向符号（左手闭合为负角、右手为正角，由 URDF 限位自动确定）
        d = mode_cfg["derived"]
        self.finger_sign: dict[str, np.ndarray] = {}
        self.finger_open_rad: dict[str, np.ndarray] = {}
        self.finger_close_rad: dict[str, np.ndarray] = {}
        self.finger_limits: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for side in ("L", "R"):
            lo, hi = urdf.limits(HAND[side])
            signs = np.array([-1.0 if h <= 0.0 else 1.0 for h in hi], dtype=float)
            self.finger_sign[side] = signs
            self.finger_open_rad[side] = signs * d["finger_open"]
            self.finger_close_rad[side] = signs * d["finger_close"]
            self.finger_limits[side] = (lo, hi)

        # 承重指 / 加压指 / 辅助指掩码（展开到 7 关节，避免 3 位截断 Bug）
        self.hook_fingers = tuple(mode_cfg["hook_fingers"])
        squeeze_names = tuple(mode_cfg.get("squeeze_fingers", ("THUMB", "INDEX", "MIDDLE")))
        assist_names = tuple(mode_cfg.get("assist_fingers", ()))
        self.squeeze_mask = {
            side: np.array([any(f in jn for f in squeeze_names) for jn in HAND[side]], dtype=bool)
            for side in ("L", "R")
        }
        self.assist_mask = {
            side: np.array([any(f in jn for f in assist_names) for jn in HAND[side]], dtype=bool)
            for side in ("L", "R")
        }
        self.assist_fingers = assist_names

        # 安全审计记录器
        self.logger = SafetyLogger(
            mode=mode_cfg["name"],
            hook_fingers=self.hook_fingers,
            finger_torque_limit_nm=float(table_cfg["sim"]["finger_torque_limit_nm"]),
            wrist_torque_limit_nm=float(table_cfg["sim"]["wrist_torque_limit_nm"]),
            tactile_slip_threshold_n=float(mode_cfg.get("tactile_threshold_n", 1.0)),
            table_near_end_x_m=float(table_cfg["table"]["near_end_x_m"]),
            table_top_z_m=float(table_cfg["table"]["top_z_m"]),
        )

        # 运行时状态量
        self.arm_cmd_rad: dict[str, np.ndarray] = {
            side: np.array([float(home_posture.get(j, 0.0)) for j in ARM[side]], dtype=float)
            for side in ("L", "R")
        }
        self.hand_cmd_rad: dict[str, np.ndarray] = {
            side: self.finger_open_rad[side].copy() for side in ("L", "R")
        }
        self.arm_locked = False
        self.table_ref: np.ndarray | None = None
        self.last_base_adjust: dict | None = None

    # ---- 基础步进与日志 ----------------------------------------------------
    def _set_state(self, state: str, **info) -> None:
        self.state = state
        detail = " ".join(f"{k}={v}" for k, v in info.items())
        print(f"[{self.sim_time:6.2f} s] {state} {detail}".rstrip(), flush=True)

    def _step(self, record_safety: bool = True) -> dict:
        """推进 1 个控制步（100 Hz = 2 个 200 Hz 物理步），并可选写入安全审计采样。"""
        self.env.set_upper_body_targets_rad(
            arm_L=self.arm_cmd_rad["L"],
            arm_R=self.arm_cmd_rad["R"],
            hand_L=self.hand_cmd_rad["L"],
            hand_R=self.hand_cmd_rad["R"],
        )
        self.env.step_control()
        self.sim_time += self.dt

        status = self.lower.get_lower_body_status()
        if record_safety:
            self.logger.record(
                sim_time_s=self.sim_time,
                state=self.state,
                finger_torques_nm=self.env.get_finger_torques_nm(),
                wrist_torques_nm=self.env.get_wrist_torques_nm(),
                contacts=self.env.get_contact_forces(),
                table_pose_world=self.env.get_table_world_pose(),
                base_z_m=float(status["base_z"]),
            )
        return status

    def _wait_seconds(self, seconds: float) -> bool:
        steps = max(1, int(round(seconds * self.control_hz)))
        for _ in range(steps):
            st = self._step()
            if st.get("fault", False):
                return False
        return True

    def _move_arms_cosine(self, q_targets: dict[str, np.ndarray], seconds: float) -> bool:
        """关节空间余弦缓入缓出插值（起止速度为 0，避免冲击）。"""
        starts = {s: self.arm_cmd_rad[s].copy() for s in ("L", "R")}
        eff_seconds = seconds / max(0.05, float(self.cfg.speed))
        steps = max(1, int(round(eff_seconds * self.control_hz)))
        for i in range(1, steps + 1):
            s = cosine_profile(i, steps)
            for side in ("L", "R"):
                self.arm_cmd_rad[side] = starts[side] + s * (q_targets[side] - starts[side])
            st = self._step()
            if st.get("fault", False):
                return False
        return True

    def _move_hands_cosine(self, ratio: float, seconds: float) -> bool:
        """手指在 open(0.0) 与 close(1.0) 之间余弦插值。"""
        starts = {s: self.hand_cmd_rad[s].copy() for s in ("L", "R")}
        goals = {
            s: self.finger_open_rad[s] + float(ratio) * (self.finger_close_rad[s] - self.finger_open_rad[s])
            for s in ("L", "R")
        }
        eff_seconds = seconds / max(0.05, float(self.cfg.speed))
        steps = max(1, int(round(eff_seconds * self.control_hz)))
        for i in range(1, steps + 1):
            s = cosine_profile(i, steps)
            for side in ("L", "R"):
                self.hand_cmd_rad[side] = starts[side] + s * (goals[side] - starts[side])
            st = self._step()
            if st.get("fault", False):
                return False
        return True

    # ---- 视觉感知 + 多帧滤波 + 冻结锁姿 ------------------------------------
    def _perceive_table(self, label: str, freeze_after: bool = False) -> np.ndarray:
        """多帧感知桌子 6D 位姿并做中值 + EMA 滤波，可选在收敛后冻结锁姿。"""
        self.pose_filter.reset()
        T_filtered = None
        for _ in range(max(1, self.cfg.perceive_frames)):
            self._step(record_safety=False)
            if self.cfg.use_gt_table_pose:
                T_world_raw = self.env.get_table_world_pose()
            else:
                img = self.env.get_head_camera_image()
                T_cam_table, _, info = self.detector.estimate(img)
                if T_cam_table is None:
                    continue
                T_world_base = self.env.get_base_world_pose()
                T_base_cam = self.env.get_camera_pose_in_base()
                T_world_raw = T_world_base @ T_base_cam @ T_cam_table
            T_filtered, stats = self.pose_filter.update(T_world_raw)

        if T_filtered is None:
            raise RuntimeError(f"{label} 阶段未能检测到足够 AprilTag（需 ≥ {self.detector.min_tags} 个）")

        if freeze_after:
            T_filtered = self.pose_filter.freeze()

        stats = self.pose_filter.stats()
        self._set_state(
            label,
            samples=stats.sample_count,
            pos_std_mm=f"{stats.pos_std_mm:.2f}",
            rot_std_deg=f"{stats.rot_std_deg:.2f}",
            frozen=stats.frozen,
        )
        return T_filtered

    # ---- 触觉力闭环（100 Hz 换算） ----------------------------------------
    def _part_total_force(self, contacts: dict, side: str, part: str) -> float:
        fn, ft = contacts[side][part]
        return float(math.hypot(fn, ft))

    def _close_fingers_tactile(self, ramp_seconds: float = 1.5) -> tuple[bool, dict]:
        """手指闭合斜坡 + 100 Hz 触觉力闭环加压 + 辅助指独立加压。"""
        if not self._move_hands_cosine(1.0, ramp_seconds):
            return False, self.env.get_contact_forces()

        thr = float(self.mode_cfg.get("tactile_threshold_n", 1.0))
        stable_req = int(self.mode_cfg.get("tactile_stable_ticks", 16))
        interval = int(self.mode_cfg.get("tactile_squeeze_interval_ticks", 6))
        max_extra = int(self.mode_cfg.get("tactile_extra_steps", 40))
        step_rad = float(self.mode_cfg.get("tactile_step_rad", 0.01))
        tip_factor = float(self.mode_cfg.get("squeeze_tip_factor", 1.0))

        stable = {"L": 0, "R": 0}
        forces = self.env.get_contact_forces()

        for _ in range(max_extra):
            # 连续 stable_req 个控制 tick 均达标才算稳定扣紧
            for _ in range(interval):
                st = self._step()
                if st.get("fault", False):
                    return False, self.env.get_contact_forces()
                forces = self.env.get_contact_forces()
                for side in ("L", "R"):
                    min_f = min(self._part_total_force(forces, side, p) for p in self.hook_fingers)
                    stable[side] = stable[side] + 1 if min_f >= thr else 0
                if all(v >= stable_req for v in stable.values()):
                    break
            if all(v >= stable_req for v in stable.values()):
                break

            # 对尚未达标的手执行一次微加压（注意：指尖乘以 squeeze_tip_factor）
            for side in ("L", "R"):
                if stable[side] >= stable_req:
                    continue
                lo, hi = self.finger_limits[side]
                for j, (jname, allowed) in enumerate(zip(HAND[side], self.squeeze_mask[side])):
                    if not allowed:
                        continue
                    delta = step_rad * self.finger_sign[side][j]
                    if "_TIP_" in jname:
                        delta *= tip_factor
                    self.hand_cmd_rad[side][j] = float(np.clip(self.hand_cmd_rad[side][j] + delta, lo[j], hi[j]))

        ok = all(
            min(self._part_total_force(forces, side, p) for p in self.hook_fingers) >= thr
            for side in ("L", "R")
        )
        if not ok:
            return False, forces

        # 辅助指（如 crossbeam 拇指抵端面）单独加压并封顶，避免把桌子推脱钩
        if self.assist_fingers:
            a_thr = float(self.mode_cfg.get("assist_threshold_n", 1.0))
            a_cap = float(self.mode_cfg.get("assist_max_extra_rad", 0.15))
            a_extra = {"L": 0.0, "R": 0.0}
            for _ in range(max_extra):
                forces = self.env.get_contact_forces()
                todo = [
                    side for side in ("L", "R")
                    if min(self._part_total_force(forces, side, p) for p in self.assist_fingers) < a_thr
                    and a_extra[side] < a_cap
                ]
                if not todo:
                    break
                for side in todo:
                    lo, hi = self.finger_limits[side]
                    for j, allowed in enumerate(self.assist_mask[side]):
                        if allowed:
                            delta = step_rad * self.finger_sign[side][j]
                            self.hand_cmd_rad[side][j] = float(np.clip(self.hand_cmd_rad[side][j] + delta, lo[j], hi[j]))
                    a_extra[side] += step_rad
                for _ in range(interval):
                    self._step()

        return True, self.env.get_contact_forces()

    # ---- 扰动与桌端高度辅助 -----------------------------------------------
    def _table_disturbance(self) -> tuple[float, float]:
        """返回相对锁姿参考 `table_ref` 的桌体扰动：(位移 mm, 转角 deg)。"""
        if self.table_ref is None:
            return 0.0, 0.0
        now = self.env.get_table_world_pose()
        pos_mm = float(np.linalg.norm(now[:3, 3] - self.table_ref[:3, 3])) * 1000.0
        ang_deg = math.degrees(rot_angle(now[:3, :3], self.table_ref[:3, :3]))
        return pos_mm, ang_deg

    def _table_near_end_z(self) -> float:
        T = self.env.get_table_world_pose()
        p = np.array([float(self.table_cfg["table"]["near_end_x_m"]), 0.0, float(self.table_cfg["table"]["top_z_m"])])
        return float((T[:3, :3] @ p + T[:3, 3])[2])

    # ---- 主执行流程 --------------------------------------------------------
    def run(self) -> dict:
        """执行完整抓取流程，返回包含成败原因、指标路径与审计摘要的字典。"""
        self._set_state("WAIT", mode=self.mode_cfg["name"])
        if not self._wait_seconds(self.cfg.wait_seconds):
            return self._finish(False, "lower_body_fault_during_wait")

        # 1) 初次多帧感知
        T_world_table = self._perceive_table("PERCEIVE", freeze_after=False)

        # 2) 下肢协同高度计算与等待站稳
        T_world_base = self.env.get_base_world_pose()
        adj = compute_base_adjustment(
            self.arms, T_world_table, T_world_base, self.mode_cfg, self.table_cfg
        )
        self.last_base_adjust = adj
        dz_req = float(self.cfg.squat_override_dz) if self.cfg.squat_override_dz is not None else float(adj["dz"])
        self._set_state("BASE_ADJUST", req_dz=f"{dz_req:+.3f}m", info=format_adjustment(adj))
        if abs(dz_req) > 1e-4:
            self.lower.request_base_adjust(dz=dz_req, dx=adj["dx"], dy=adj["dy"], dyaw=adj["dyaw"])
            max_ticks = int(round(self.cfg.base_adjust_timeout_s * self.control_hz))
            settled = False
            for _ in range(max_ticks):
                st = self._step()
                if st.get("fault", False):
                    return self._finish(False, "lower_body_fault_during_base_adjust")
                if st.get("is_stable", False):
                    settled = True
                    break
            if not settled:
                return self._finish(False, "base_adjust_timeout_not_stable")

        # 3) 站稳后复测并伸手前冻结锁姿
        T_world_table = self._perceive_table("REPERCEIVE_LOCK", freeze_after=True)
        self.table_ref = self.env.get_table_world_pose()  # 扰动闸门基线

        # 4) 生成四阶段世界位姿 -> 转换到当前基座系 -> 16 起点整链分支规划
        poses_world = grasp_poses_in_world(T_world_table, self.mode_cfg, self.table_cfg)
        T_base_world = inv_T(self.env.get_base_world_pose())
        labels = ["APPROACH", "PREGRASP", "GRASP", "LIFT"]
        seq_base = []
        for lb in labels:
            step_dict = {}
            for side in ("L", "R"):
                pw, Rw = poses_world[lb][side]
                Tb = T_base_world @ make_T(Rw, pw)
                step_dict[side] = (Tb[:3, 3].copy(), Tb[:3, :3].copy())
            seq_base.append(step_dict)

        seeds = int(self.mode_cfg.get("branch_seeds", 16))
        chain = plan_branch(self.arms, seq_base, seeds=seeds, max_iter=80)
        tol_pos = float(self.mode_cfg.get("reach_tol_pos_m", 0.010))
        tol_rot = math.radians(float(self.mode_cfg.get("reach_tol_rot_deg", 3.0)))
        bad = chain_out_of_reach(chain, labels, tol_pos, tol_rot)
        self._set_state(
            "BRANCH_PLAN",
            worst_pos_mm=f"{max(chain[s][i][1] for s in ('L','R') for i in range(4))*1000:.2f}",
            worst_rot_deg=f"{math.degrees(max(chain[s][i][2] for s in ('L','R') for i in range(4))):.2f}",
            out_of_reach=len(bad),
        )
        if bad:
            detail = "; ".join(f"{lb}/{s}:{ep*1000:.1f}mm/{math.degrees(er):.2f}deg" for lb, s, ep, er in bad)
            return self._finish(False, f"branch_plan_out_of_reach ({detail})")

        # 5) 张手 -> 关节空间余弦插值（APPROACH -> PREGRASP -> GRASP）
        self._set_state("HAND_OPEN")
        if not self._move_hands_cosine(0.0, 0.8):
            return self._finish(False, "lower_body_fault_during_hand_open")

        for idx, (lb, dur) in enumerate((("APPROACH", 2.5), ("PREGRASP", 1.8), ("GRASP", 1.8))):
            self._set_state(lb)
            q_tgt = {side: chain[side][idx][0] for side in ("L", "R")}
            if not self._move_arms_cosine(q_tgt, dur):
                return self._finish(False, f"lower_body_fault_during_{lb.lower()}")

        # 6) 抓前扰动闸门（防碰撞撞歪桌子）
        d_mm, d_deg = self._table_disturbance()
        self._set_state("DISTURBANCE_GATE", shift_mm=f"{d_mm:.2f}", rot_deg=f"{d_deg:.2f}")
        if d_mm > float(self.mode_cfg.get("disturbance_tol_mm", 2.0)) or d_deg > float(self.mode_cfg.get("disturbance_tol_deg", 1.0)):
            return self._finish(False, f"table_disturbed_before_close ({d_mm:.2f}mm/{d_deg:.2f}deg)")

        # 7) 锁死双臂关节 + 触觉力闭环闭合
        self.arm_locked = True
        self.arm_cmd_rad = {side: chain[side][2][0].copy() for side in ("L", "R")}
        self._set_state("HAND_CLOSE", arm_locked=True)
        ok_tactile, forces = self._close_fingers_tactile(1.5)
        if not ok_tactile:
            return self._finish(False, "tactile_threshold_not_reached")

        # 8) 抬升（默认方案 B：锁双臂关节 + 下肢起身；备选方案 A：纯上肢关节空间抬升）
        plan_name = (self.cfg.lift_plan or str(self.mode_cfg.get("lift_plan", "B"))).upper()
        target_rise = float(self.mode_cfg.get("lift_target_rise_m", 0.04))
        z0 = self._table_near_end_z()
        self._set_state("LIFT", plan=plan_name, z0=f"{z0:.4f}", target_rise=f"{target_rise:.3f}m")

        if plan_name == "B":
            # 方案 B：保持双臂关节角锁死，分步请求下肢起身直到桌端实测抬升达到 target_rise
            lift_vec = np.asarray(self.mode_cfg["lift_rise_m"], dtype=float).reshape(-1)
            nominal_rise = float(lift_vec[-1])
            cmd_rise = min(nominal_rise * 1.8, 0.08)
            self.lower.request_base_adjust(dz=+cmd_rise)
            max_lift_ticks = int(round(3.5 * self.control_hz))
            for _ in range(max_lift_ticks):
                st = self._step()
                if st.get("fault", False):
                    return self._finish(False, "lower_body_fault_during_lift")
                if self._table_near_end_z() - z0 >= target_rise:
                    # 到位后锁定当前高度不再继续上升
                    self.lower.request_base_adjust(dz=0.0)
                    break
        else:
            # 方案 A：保持下肢不动，双臂沿 q_grasp -> q_lift 推进直到桌端达标
            q_start = {s: chain[s][2][0].copy() for s in ("L", "R")}
            q_end = {s: chain[s][3][0].copy() for s in ("L", "R")}
            steps = int(round(2.5 * self.control_hz))
            for i in range(1, steps + 1):
                scale = 1.8 * i / steps
                for side in ("L", "R"):
                    lo, hi = self.arms[side].lo, self.arms[side].hi
                    self.arm_cmd_rad[side] = np.clip(q_start[side] + scale * (q_end[side] - q_start[side]), lo, hi)
                st = self._step()
                if st.get("fault", False):
                    return self._finish(False, "lower_body_fault_during_lift")
                if self._table_near_end_z() - z0 >= target_rise:
                    break

        # 9) 10–20 s 保持期安全监控
        self._set_state("HOLD", duration_s=f"{self.cfg.hold_seconds:.1f}")
        if not self._wait_seconds(self.cfg.hold_seconds):
            return self._finish(False, "lower_body_fault_during_hold")

        return self._finish(True, "ok")

    def _finish(self, success: bool, reason: str) -> dict:
        self._set_state("DONE" if success else "GRASP_FAILED", reason=reason)
        self.logger.set_metadata(
            success=success,
            reason=reason,
            lift_plan=(self.cfg.lift_plan or self.mode_cfg.get("lift_plan", "B")),
            base_adjust=self.last_base_adjust,
        )
        metrics_path = self.logger.export_json(self.cfg.output_dir)
        summary = self.logger.summarize()
        return {
            "success": success and (not summary["hold_audit"]["slipped"]),
            "reason": reason,
            "metrics_path": str(metrics_path),
            "summary": summary,
        }
