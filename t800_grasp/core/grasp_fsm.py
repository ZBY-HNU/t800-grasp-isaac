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

from .base_adjust import compute_base_adjustment, compute_online_target_base_z, format_adjustment
from .config_loader import grasp_poses_in_world
from .kinematics_ik import ARM, HAND, ArmIK, URDFModel, chain_out_of_reach, plan_branch
from .transforms import cosine_profile, inv_T, make_T, rot_angle
from .vision_pnp import PoseFilter, TableDetector
from ..eval.safety_logger import SafetyLogger


@dataclass
class FSMConfig:
    """状态机运行时可调参数。"""
    mode: str = "table_leg"
    lift_plan: str | None = None          # None 时：upper_body_only 默认 "none"，否则默认 "B"
    upper_body_only: bool = False         # True：纯上肢调试模式（跳过下肢下蹲/不发下肢指令，配合众擎 lower_body_balance）
    dry_run: bool = False                 # True：无桌空跑校验（跑视觉+IK+伸手到 GRASP 预览，跳过夹紧与抬升）
    hold_seconds: float = 12.0            # 保持期时长（推荐 10–20 s）
    wait_seconds: float = 1.0             # 启动稳定等待时长
    perceive_frames: int = 5              # 每次视觉感知采集帧数（多帧中值+EMA）
    base_adjust_timeout_s: float = 8.0    # 等待下肢调高站稳的最大超时
    squat_override_dz: float | None = None
    speed: float = 1.0                    # 动作速度倍率（如 0.3 表示 0.3 倍慢动作便于观察）
    output_dir: Path = field(default_factory=lambda: Path("t800_grasp/outputs"))
    verify_frames_dir: Path | None = None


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

        # 运行时状态量：优先读取当前实测上肢角（避免低阻尼官方 PD 下开场阶跃抖动），未就绪时回退到柔和收拢姿
        tuck_defaults = {
            "J13_SHOULDER_PITCH_L": math.radians(10.0), "J27_SHOULDER_PITCH_R": math.radians(10.0),
            "J16_ELBOW_PITCH_L": math.radians(-25.0), "J30_ELBOW_PITCH_R": math.radians(-25.0),
        }
        measured_q = getattr(self.env, "_latest_q", None) or {}
        self.arm_cmd_rad: dict[str, np.ndarray] = {
            side: np.array([
                float(measured_q.get(j, tuck_defaults.get(j, home_posture.get(j, 0.0))))
                for j in ARM[side]
            ], dtype=float)
            for side in ("L", "R")
        }
        self.hand_cmd_rad: dict[str, np.ndarray] = {
            side: self.finger_open_rad[side].copy() for side in ("L", "R")
        }
        self.arm_locked = False
        self.table_ref: np.ndarray | None = None
        self.last_base_adjust: dict | None = None
        self.online_height_info: dict | None = None
        self.vision_audit: dict = {
            "perceive_err_mm": None,
            "reperceive_err_mm": None,
            "perceive_grasp_err_mm": None,
            "reperceive_grasp_err_mm": None,
            "perceive_ids": [],
            "reperceive_ids": [],
            "perceive_reproj_px": None,
            "reperceive_reproj_px": None,
        }
        self.preclose_disturbance_mm: float = 0.0
        self.preclose_disturbance_deg: float = 0.0
        self.saved_verify_frames: list[str] = []
        self._last_visual_table_pose: np.ndarray = make_T(np.eye(3), table_cfg["scene"]["table_world_xyz_m"])
        if hasattr(self.env, "get_camera_intrinsics"):
            K_dyn = self.env.get_camera_intrinsics()
            if K_dyn is not None:
                self.detector.set_intrinsics(K_dyn)

    def _has_gt_table_pose(self) -> bool:
        return bool(getattr(self.env, "has_gt_table_pose", True))

    def _effective_lift_plan(self) -> str:
        if self.cfg.lift_plan is not None:
            return str(self.cfg.lift_plan).strip().lower()
        if self.cfg.upper_body_only:
            return "none"
        return str(self.mode_cfg.get("lift_plan", "B")).strip().lower()

    def _table_pose_for_audit(self) -> np.ndarray:
        if self._has_gt_table_pose():
            return self.env.get_table_world_pose()
        return self._last_visual_table_pose.copy()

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
                table_pose_world=self._table_pose_for_audit(),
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
    def _save_verify_frame(self, filename: str, caption: str) -> None:
        if self.cfg.verify_frames_dir is None or not hasattr(self.env, "capture_verify_frame"):
            return
        out_path = Path(self.cfg.verify_frames_dir) / filename
        saved = self.env.capture_verify_frame(out_path, caption=caption)
        if saved is not None:
            self.saved_verify_frames.append(str(saved))
            print(f"[FRAME] saved {saved}", flush=True)

    def _perceive_table(self, label: str, freeze_after: bool = False) -> np.ndarray:
        """多帧感知桌子 6D 位姿并做中值 + EMA 滤波，可选在收敛后冻结锁姿。"""
        self.pose_filter.reset()
        T_filtered = None
        last_ids: list[int] = []
        last_reproj: float | None = None
        got_valid = 0
        max_attempts = max(15, self.cfg.perceive_frames * 4)
        for _ in range(max_attempts):
            self._step(record_safety=False)
            img = self.env.get_head_camera_image()
            T_cam_table, _, info = self.detector.estimate(img)
            if T_cam_table is None:
                continue
            last_ids = list(info.get("detected_ids", []))
            last_reproj = float(info.get("reproj_px", 0.0))
            T_world_base = self.env.get_base_world_pose()
            T_base_cam = self.env.get_camera_pose_in_base()
            T_world_raw = T_world_base @ T_base_cam @ T_cam_table
            T_filtered, stats = self.pose_filter.update(T_world_raw)
            got_valid += 1
            if got_valid >= self.cfg.perceive_frames:
                break

        if T_filtered is None:
            raise RuntimeError(f"{label} 阶段未能检测到足够 AprilTag（需 ≥ {self.detector.min_tags} 个）")

        if freeze_after:
            T_filtered = self.pose_filter.freeze()
        self._last_visual_table_pose = T_filtered.copy()

        # 仅用于仿真审计与验收判定：真机无上帝视角桌体真值时跳过 GT 误差对比
        prefix = "reperceive" if "REPERCEIVE" in label else "perceive"
        origin_err_mm: float | None = None
        grasp_err_mm: float | None = None
        if self._has_gt_table_pose():
            T_gt = self.env.get_table_world_pose()
            origin_err_mm = float(np.linalg.norm(T_filtered[:3, 3] - T_gt[:3, 3])) * 1000.0
            hook_t = np.asarray(self.mode_cfg["derived"]["hook_table_m"], dtype=float).reshape(3)
            p_grasp_t = np.array([hook_t[0], 0.0, hook_t[2]], dtype=float)
            p_est = T_filtered[:3, :3] @ p_grasp_t + T_filtered[:3, 3]
            p_gt = T_gt[:3, :3] @ p_grasp_t + T_gt[:3, 3]
            grasp_err_mm = float(np.linalg.norm(p_est - p_gt)) * 1000.0

        self.vision_audit[f"{prefix}_err_mm"] = None if origin_err_mm is None else round(origin_err_mm, 3)
        self.vision_audit[f"{prefix}_grasp_err_mm"] = None if grasp_err_mm is None else round(grasp_err_mm, 3)
        self.vision_audit[f"{prefix}_ids"] = last_ids
        self.vision_audit[f"{prefix}_reproj_px"] = None if last_reproj is None else round(last_reproj, 4)

        stats = self.pose_filter.stats()
        self._set_state(
            label,
            samples=stats.sample_count,
            ids=last_ids,
            reproj_px=f"{last_reproj:.2f}" if last_reproj is not None else "GT",
            origin_err_mm=f"{origin_err_mm:.2f}" if origin_err_mm is not None else "REAL_NO_GT",
            grasp_err_mm=f"{grasp_err_mm:.2f}" if grasp_err_mm is not None else "REAL_NO_GT",
            pos_std_mm=f"{stats.pos_std_mm:.2f}",
            frozen=stats.frozen,
        )
        return T_filtered

    # ---- 触觉力闭环（100 Hz 换算） ----------------------------------------
    def _part_total_force(self, contacts: dict, side: str, part: str) -> float:
        fn, ft = contacts[side][part]
        return float(math.hypot(fn, ft))

    def _side_grasp_engaged(self, forces: dict, side: str, thr: float) -> bool:
        """判定单手是否真正双侧包紧桌腿（避免仅大拇指单侧受力、食指/中指悬空也误判达标）。"""
        total_f = sum(self._part_total_force(forces, side, p) for p in self.hook_fingers)
        if total_f < max(thr * 2.0, 2.0):
            return False
        if "THUMB" in self.hook_fingers and any(p in self.hook_fingers for p in ("INDEX", "MIDDLE")):
            thumb_f = self._part_total_force(forces, side, "THUMB")
            oppose_f = sum(self._part_total_force(forces, side, p) for p in ("INDEX", "MIDDLE") if p in self.hook_fingers)
            return (thumb_f >= thr) and (oppose_f >= thr)
        return True

    def _close_fingers_tactile(self, ramp_seconds: float = 1.5) -> tuple[bool, dict]:
        """柔顺触觉力控手指闭合斜坡（单指连续触碰去抖即停，抗单帧颤振）+ 100 Hz 对向触觉闭环微加压。"""
        starts = {s: self.hand_cmd_rad[s].copy() for s in ("L", "R")}
        goals = {s: self.finger_close_rad[s].copy() for s in ("L", "R")}
        eff_seconds = ramp_seconds / max(0.05, float(self.cfg.speed))
        steps = max(1, int(round(eff_seconds * self.control_hz)))
        # 单指持续触碰软限幅（0.35 N·m 连续 2 tick = 20 ms 立即柔和停推，防止继续顶进硬铝管引发反冲尖峰）
        joint_soft_cap_nm = 0.35
        wrist_pause_cap_nm = 3.20
        debounce_ticks = 2
        frozen_mask = {s: np.zeros(len(HAND[s]), dtype=bool) for s in ("L", "R")}
        hit_counts = {s: np.zeros(len(HAND[s]), dtype=int) for s in ("L", "R")}
        prog = {s: np.zeros(len(HAND[s]), dtype=float) for s in ("L", "R")}

        for i in range(1, steps + 1):
            frac = cosine_profile(i, steps)
            f_torq = self.env.get_finger_torques_nm()
            w_torq = self.env.get_wrist_torques_nm()
            w_max_side = {
                "L": max(abs(w_torq.get("J18_WRIST_PITCH_L", 0.0)), abs(w_torq.get("J19_WRIST_ROLL_L", 0.0))),
                "R": max(abs(w_torq.get("J32_WRIST_PITCH_R", 0.0)), abs(w_torq.get("J33_WRIST_ROLL_R", 0.0))),
            }
            for side in ("L", "R"):
                # 手腕瞬态偏高时仅暂停该 10 ms 控制步推进，绝不永久冻死整只手！
                if w_max_side[side] >= wrist_pause_cap_nm:
                    continue
                for j, jname in enumerate(HAND[side]):
                    if frozen_mask[side][j]:
                        continue
                    if abs(f_torq.get(jname, 0.0)) >= joint_soft_cap_nm:
                        hit_counts[side][j] += 1
                        if hit_counts[side][j] >= debounce_ticks:
                            frozen_mask[side][j] = True
                        continue
                    hit_counts[side][j] = 0
                    prog[side][j] = min(1.0, max(prog[side][j], frac))
                    self.hand_cmd_rad[side][j] = starts[side][j] + prog[side][j] * (goals[side][j] - starts[side][j])
            st = self._step()
            if st.get("fault", False):
                return False, self.env.get_contact_forces()

        thr = float(self.mode_cfg.get("tactile_threshold_n", 1.0))
        stable_req = int(self.mode_cfg.get("tactile_stable_ticks", 16))
        interval = int(self.mode_cfg.get("tactile_squeeze_interval_ticks", 6))
        max_extra = max(int(self.mode_cfg.get("tactile_extra_steps", 40)), 40)
        step_rad = max(float(self.mode_cfg.get("tactile_step_rad", 0.01)), 0.015)
        tip_factor = float(self.mode_cfg.get("squeeze_tip_factor", 1.0))

        stable = {"L": 0, "R": 0}
        forces = self.env.get_contact_forces()

        for _ in range(max_extra):
            # 连续 stable_req 个控制 tick 且拇指 + 食/中指对向两侧均检测到接触才算稳定包牢
            for _ in range(interval):
                st = self._step()
                if st.get("fault", False):
                    return False, self.env.get_contact_forces()
                forces = self.env.get_contact_forces()
                for side in ("L", "R"):
                    engaged = self._side_grasp_engaged(forces, side, thr)
                    stable[side] = stable[side] + 1 if engaged else 0
                if all(v >= stable_req for v in stable.values()):
                    break
            if all(v >= stable_req for v in stable.values()):
                break

            # 按手指分组独立补压：哪一侧/哪根指头还没碰到桌腿就继续柔和包紧（单关节力矩软限幅 0.50 N·m）
            f_torq_sq = self.env.get_finger_torques_nm()
            w_torq_sq = self.env.get_wrist_torques_nm()
            for side in ("L", "R"):
                if stable[side] >= stable_req:
                    continue
                w_side = max(
                    abs(w_torq_sq.get("J18_WRIST_PITCH_L" if side == "L" else "J32_WRIST_PITCH_R", 0.0)),
                    abs(w_torq_sq.get("J19_WRIST_ROLL_L" if side == "L" else "J33_WRIST_ROLL_R", 0.0)),
                )
                if w_side >= wrist_pause_cap_nm:
                    continue
                lo, hi = self.finger_limits[side]
                for j, (jname, allowed) in enumerate(zip(HAND[side], self.squeeze_mask[side])):
                    if not allowed or abs(f_torq_sq.get(jname, 0.0)) >= 0.50:
                        continue
                    part_key = "THUMB" if "THUMB" in jname else ("INDEX" if "INDEX" in jname else "MIDDLE")
                    # 已明显贴紧承力的手指组不再盲目加压，让尚未贴紧的对向手指优先包到位
                    if self._part_total_force(forces, side, part_key) >= max(thr * 4.0, 4.0):
                        continue
                    delta = step_rad * self.finger_sign[side][j]
                    if "_TIP_" in jname:
                        delta *= tip_factor
                    self.hand_cmd_rad[side][j] = float(np.clip(self.hand_cmd_rad[side][j] + delta, lo[j], hi[j]))

        ok = all(self._side_grasp_engaged(forces, side, thr) for side in ("L", "R"))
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
        if self.table_ref is None or not self._has_gt_table_pose():
            return 0.0, 0.0
        now = self.env.get_table_world_pose()
        pos_mm = float(np.linalg.norm(now[:3, 3] - self.table_ref[:3, 3])) * 1000.0
        ang_deg = math.degrees(rot_angle(now[:3, :3], self.table_ref[:3, :3]))
        return pos_mm, ang_deg

    def _table_near_end_z(self) -> float:
        T = self._table_pose_for_audit()
        p = np.array([float(self.table_cfg["table"]["near_end_x_m"]), 0.0, float(self.table_cfg["table"]["top_z_m"])])
        return float((T[:3, :3] @ p + T[:3, 3])[2])

    # ---- 主执行流程 --------------------------------------------------------
    def run(self) -> dict:
        """执行完整抓取流程，返回包含成败原因、指标路径与审计摘要的字典。"""
        self._set_state("WAIT", mode=self.mode_cfg["name"])
        # 等待初始站高稳定（policy 模式下允许最多 3.0 s 沉降到初始站高）
        wait_min_ticks = int(round(self.cfg.wait_seconds * self.control_hz))
        wait_max_ticks = int(round(max(self.cfg.wait_seconds, 3.0) * self.control_hz))
        for _tick in range(wait_max_ticks):
            st = self._step()
            if st.get("fault", False):
                return self._finish(False, "lower_body_fault_during_wait")
            if _tick >= wait_min_ticks and st.get("is_stable", False):
                break
        init_z_now = float(self.env.get_base_world_pose()[2, 3])
        self._save_verify_frame("01_initial_stand.png", f"01 INITIAL STAND | base_z={init_z_now:.3f}m")

        # 1) 初次多帧真实视觉感知
        T_world_table = self._perceive_table("PERCEIVE", freeze_after=False)

        # 2) 在线计算抓点相对高度与理论最佳站高
        T_world_base = self.env.get_base_world_pose()
        z_base_curr = float(T_world_base[2, 3])
        T_base_table = inv_T(T_world_base) @ T_world_table
        online_info = compute_online_target_base_z(
            z_base_curr=z_base_curr,
            T_base_table=T_base_table,
            mode_cfg=self.mode_cfg,
            table_cfg=self.table_cfg,
            T_world_base=T_world_base,
        )
        self.online_height_info = online_info
        self.last_base_adjust = online_info
        target_base_z = float(online_info["target_base_z_m"])

        if self.cfg.upper_body_only:
            # 纯上肢调试模式：保持下肢站立平衡完全不动，跳过下蹲并在当前站高复测锁姿
            settled_z = z_base_curr
            self.online_height_info["settled_base_z_m"] = round(settled_z, 4)
            self.online_height_info["skipped_upper_body_only"] = True
            self._set_state(
                "BASE_ADJUST_SKIPPED",
                reason="upper_body_only",
                z_curr=f"{z_base_curr:.4f}m",
                z_grasp_in_base=f"{online_info['z_grasp_in_base_m']:+.4f}m",
                z_grasp_abs=f"{online_info['z_grasp_abs_m']:.4f}m",
            )
            T_world_table = self._perceive_table("REPERCEIVE_LOCK", freeze_after=True)
            self.table_ref = self._table_pose_for_audit()
            self._save_verify_frame(
                "02_squat_settled.png",
                f"02 UPPER-BODY-ONLY STAND | base_z={settled_z:.3f}m grasp_dz={online_info['z_grasp_in_base_m']:+.3f}m",
            )
        else:
            print(f"=== 推荐下肢固定目标高度 target_base_z = {target_base_z:.3f} m ===", flush=True)
            self._set_state(
                "BASE_ADJUST",
                z_curr=f"{online_info['z_base_curr_m']:.4f}m",
                z_grasp_in_base=f"{online_info['z_grasp_in_base_m']:+.4f}m",
                z_grasp_abs=f"{online_info['z_grasp_abs_m']:.4f}m",
                target_base_z=f"{target_base_z:.4f}m",
                dz=f"{online_info['dz']:+.4f}m",
            )
            if hasattr(self.lower, "request_target_base_z"):
                self.lower.request_target_base_z(target_base_z)
            else:
                self.lower.request_base_adjust(dz=float(online_info["dz"]))
            max_ticks = int(round(max(self.cfg.base_adjust_timeout_s, 10.0) * self.control_hz))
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
            settled_z = float(self.env.get_base_world_pose()[2, 3])
            self.online_height_info["settled_base_z_m"] = round(settled_z, 4)

            # 3) 站稳后复测；若粗蹲前高视角测高偏差 > 2 mm，则用低视角高精度复测做一次细调，确保任意初始高度收敛到同一 target_base_z
            T_world_table = self._perceive_table("REPERCEIVE_LOCK", freeze_after=False)
            T_world_base_chk = self.env.get_base_world_pose()
            fine_info = compute_online_target_base_z(
                z_base_curr=float(T_world_base_chk[2, 3]),
                T_base_table=inv_T(T_world_base_chk) @ T_world_table,
                mode_cfg=self.mode_cfg,
                table_cfg=self.table_cfg,
                T_world_base=T_world_base_chk,
            )
            fine_target_z = float(fine_info["target_base_z_m"])
            if abs(fine_target_z - settled_z) > 0.002:
                self._set_state(
                    "BASE_ADJUST_FINE",
                    z_curr=f"{settled_z:.4f}m",
                    target_base_z=f"{fine_target_z:.4f}m",
                    dz=f"{fine_target_z - settled_z:+.4f}m",
                )
                if hasattr(self.lower, "request_target_base_z"):
                    self.lower.request_target_base_z(fine_target_z)
                else:
                    self.lower.request_base_adjust(dz=float(fine_target_z - settled_z))
                fine_ticks = int(round(3.0 * self.control_hz))
                for _ in range(fine_ticks):
                    st = self._step()
                    if st.get("fault", False):
                        return self._finish(False, "lower_body_fault_during_base_adjust_fine")
                    if st.get("is_stable", False):
                        break
                settled_z = float(self.env.get_base_world_pose()[2, 3])
                target_base_z = fine_target_z
                self.online_height_info = fine_info
                self.online_height_info["settled_base_z_m"] = round(settled_z, 4)
                self.last_base_adjust = self.online_height_info
                print(f"=== 细调收敛目标高度 target_base_z = {target_base_z:.3f} m (实测 {settled_z:.4f} m) ===", flush=True)
                T_world_table = self._perceive_table("REPERCEIVE_LOCK", freeze_after=True)
            else:
                self.pose_filter.freeze()
            self.table_ref = self._table_pose_for_audit()  # 扰动闸门基线
            self._save_verify_frame(
                "02_squat_settled.png",
                f"02 SQUAT SETTLED | target={target_base_z:.3f}m actual={settled_z:.3f}m",
            )

        # 3.5) 若下肢策略下蹲导致机身偏航，用真实腰部关节 J12_TORSO_YAW 自然转腰正对桌子
        T_world_base_now = self.env.get_base_world_pose()
        R_base_table = inv_T(T_world_base_now)[:3, :3] @ T_world_table[:3, :3]
        yaw_diff = float(math.atan2(R_base_table[1, 0], R_base_table[0, 0]))
        torso_yaw = float(np.clip(yaw_diff, -0.50, 0.50))
        if abs(torso_yaw) > math.radians(1.5) and hasattr(self.env, "set_torso_yaw_rad"):
            self._set_state("TORSO_ALIGN", torso_yaw_deg=f"{math.degrees(torso_yaw):+.1f}")
            steps_align = max(1, int(round((0.6 / max(0.05, float(self.cfg.speed))) * self.control_hz)))
            for i in range(1, steps_align + 1):
                self.env.set_torso_yaw_rad(cosine_profile(i, steps_align) * torso_yaw)
                st = self._step()
                if st.get("fault", False):
                    return self._finish(False, "lower_body_fault_during_torso_align")
            self.home_posture["J12_TORSO_YAW"] = torso_yaw
            self.arms = {side: ArmIK(self.urdf, side, self.home_posture) for side in ("L", "R")}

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
        b_pos = self.env.get_base_world_pose()[:3, 3]
        t_pos = T_world_table[:3, 3]
        self._set_state(
            "BRANCH_PLAN",
            base_xyz=f"[{b_pos[0]:.3f},{b_pos[1]:.3f},{b_pos[2]:.3f}]",
            table_xyz=f"[{t_pos[0]:.3f},{t_pos[1]:.3f},{t_pos[2]:.3f}]",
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

        for idx, (lb, dur) in enumerate((("APPROACH", 2.5), ("PREGRASP", 1.8), ("GRASP", 2.0))):
            self._set_state(lb)
            q_tgt = {side: chain[side][idx][0] for side in ("L", "R")}
            if not self._move_arms_cosine(q_tgt, dur):
                return self._finish(False, f"lower_body_fault_during_{lb.lower()}")
            _dm, _dd = self._table_disturbance()
            print(f"[{self.sim_time:6.2f} s]   after {lb}: table_shift={_dm:.2f}mm rot={_dd:.2f}deg", flush=True)
            if lb == "PREGRASP":
                self._save_verify_frame("03_pregrasp.png", f"03 PREGRASP | t={self.sim_time:.1f}s")

        # 6) 抓前扰动闸门（仿真有真值时严格 < 3.0 mm；真机无外部动捕真值时自动跳过）
        if self._has_gt_table_pose():
            d_mm, d_deg = self._table_disturbance()
            self.preclose_disturbance_mm = round(float(d_mm), 3)
            self.preclose_disturbance_deg = round(float(d_deg), 3)
            self._set_state("DISTURBANCE_GATE", shift_mm=f"{d_mm:.2f}", rot_deg=f"{d_deg:.2f}")
            if d_mm >= float(self.mode_cfg.get("disturbance_tol_mm", 3.0)) or d_deg > float(self.mode_cfg.get("disturbance_tol_deg", 3.0)):
                return self._finish(False, f"table_disturbed_before_close ({d_mm:.2f}mm/{d_deg:.2f}deg)")
        else:
            self._set_state("DISTURBANCE_GATE", mode="REAL_NO_GT_SKIPPED")

        if self.cfg.dry_run:
            # 无桌空跑校验模式：到达 GRASP 后暂停观察，跳过夹紧与抬升
            self._set_state("DRY_RUN_HOLD", duration_s="3.0")
            self._save_verify_frame("04_grasp_closeup.png", f"04 DRY_RUN GRASP PREVIEW | t={self.sim_time:.1f}s")
            if not self._wait_seconds(3.0):
                return self._finish(False, "lower_body_fault_during_dry_run")
            return self._finish(True, "ok")

        # 7) 锁死双臂关节 + 柔顺斜坡 + 触觉力闭环闭合
        self.arm_locked = True
        self.arm_cmd_rad = {side: chain[side][2][0].copy() for side in ("L", "R")}
        self._set_state("HAND_CLOSE", arm_locked=True)
        ok_tactile, forces = self._close_fingers_tactile(4.5)
        self._save_verify_frame("04_grasp_closeup.png", f"04 GRASP CLOSEUP | t={self.sim_time:.1f}s")
        if not ok_tactile:
            return self._finish(False, "tactile_threshold_not_reached")

        # 8) 抬升（none=只抓稳不抬 / A=纯上肢微抬 / B=锁双臂+下肢两段式柔顺起身）
        plan_name = self._effective_lift_plan()
        target_rise = float(self.mode_cfg.get("lift_target_rise_m", 0.04))
        z0 = self._table_near_end_z()
        if plan_name == "none":
            self._set_state("LIFT_SKIPPED", plan="none", note="grasp_and_hold_only")
        elif plan_name == "a":
            self._set_state("LIFT", plan="A", z0=f"{z0:.4f}", target_rise=f"{target_rise:.3f}m")
            q_start = {s: chain[s][2][0].copy() for s in ("L", "R")}
            q_end = {s: chain[s][3][0].copy() for s in ("L", "R")}
            eff_dur = 3.5 / max(0.05, float(self.cfg.speed))
            steps = max(1, int(round(eff_dur * self.control_hz)))
            for i in range(1, steps + 1):
                s = 1.6 * cosine_profile(i, steps)
                for side in ("L", "R"):
                    lo, hi = self.arms[side].lo, self.arms[side].hi
                    self.arm_cmd_rad[side] = np.clip(q_start[side] + s * (q_end[side] - q_start[side]), lo, hi)
                st = self._step()
                if st.get("fault", False):
                    return self._finish(False, "lower_body_fault_during_lift")
                if self._has_gt_table_pose() and (self._table_near_end_z() - z0 >= target_rise):
                    break
        else:
            # 方案 B：保持双臂关节角锁死，两段式柔顺起身——前 1.8 cm / 桌端未起抬前以 0.010 m/s 极慢轻触梁底，
            # 消除食指/拇指顶梁瞬态冲击；确认桌面随动抬离 ≥ 3 mm 后再平稳提速至 0.025 m/s 完成 40 mm 抬升
            self._set_state("LIFT", plan="B", z0=f"{z0:.4f}", target_rise=f"{target_rise:.3f}m")
            lift_vec = np.asarray(self.mode_cfg["lift_rise_m"], dtype=float).reshape(-1)
            nominal_rise = float(lift_vec[-1])
            cmd_rise = min(nominal_rise * 1.8, 0.08)
            base_z_lift0 = float(self.env.get_base_world_pose()[2, 3])
            if hasattr(self.lower, "set_height_rate"):
                self.lower.set_height_rate(0.010)
            self.lower.request_base_adjust(dz=+cmd_rise)
            soft_phase = True
            table_mass_kg = float(self.table_cfg.get("table", {}).get("total_mass_kg", 10.0))
            payload_ramp_ticks = max(1, int(round(1.5 * self.control_hz)))
            max_lift_ticks = int(round(9.0 * self.control_hz))
            for _lt in range(1, max_lift_ticks + 1):
                if hasattr(self.env, "set_payload_mass_kg"):
                    self.env.set_payload_mass_kg(table_mass_kg * min(1.0, _lt / payload_ramp_ticks))
                st = self._step()
                if st.get("fault", False):
                    return self._finish(False, "lower_body_fault_during_lift")
                rise_now = self._table_near_end_z() - z0
                base_dz_now = float(self.env.get_base_world_pose()[2, 3]) - base_z_lift0
                if soft_phase and (rise_now >= 0.003 or base_dz_now >= 0.018):
                    soft_phase = False
                    if hasattr(self.lower, "set_height_rate"):
                        self.lower.set_height_rate(0.025)
                if rise_now >= target_rise:
                    # 到位后锁定当前高度不再继续上升
                    self.lower.request_base_adjust(dz=0.0)
                    break

        # 9) 保持期安全监控（第 10 s 或结束时自动保存 05_lift_hold_10s.png）
        self._set_state("HOLD", duration_s=f"{self.cfg.hold_seconds:.1f}", plan=plan_name)
        hold_total_ticks = max(1, int(round(self.cfg.hold_seconds * self.control_hz)))
        shot_tick = min(hold_total_ticks, int(round(10.0 * self.control_hz)))
        for _ht in range(1, hold_total_ticks + 1):
            st = self._step()
            if st.get("fault", False):
                return self._finish(False, "lower_body_fault_during_hold")
            if _ht == shot_tick:
                rise_now = (self._table_near_end_z() - z0) * 1000.0
                bz_now = float(self.env.get_base_world_pose()[2, 3])
                self._save_verify_frame(
                    "05_lift_hold_10s.png",
                    f"05 HOLD({plan_name.upper()}) | rise={rise_now:.1f}mm base_z={bz_now:.3f}m",
                )

        return self._finish(True, "ok")

    def _finish(self, success: bool, reason: str) -> dict:
        summary = self.logger.summarize()
        plan_name = self._effective_lift_plan()
        has_gt = self._has_gt_table_pose()
        # 严格验收判据：任一红线未达标一律判 False
        fail_reasons: list[str] = []
        if not success:
            fail_reasons.append(reason)
        if not (self.online_height_info and self.online_height_info.get("online_computed")):
            fail_reasons.append("online_height_not_computed")
        if has_gt:
            v_err = self.vision_audit.get("reperceive_grasp_err_mm")
            if v_err is None or v_err >= 5.0:
                fail_reasons.append(f"vision_err_ge_5mm ({v_err})")
            if self.preclose_disturbance_mm >= 3.0:
                fail_reasons.append(f"preclose_disturbance_ge_3mm ({self.preclose_disturbance_mm:.2f}mm)")
        else:
            reproj = self.vision_audit.get("reperceive_reproj_px")
            if reproj is None or reproj > float(self.table_cfg["apriltag"].get("max_reprojection_px", 3.0)):
                fail_reasons.append(f"vision_reproj_over_limit ({reproj})")
        if not summary.get("active_work_within_limits", False):
            aw = summary.get("phase_torques", {}).get("active_work", {})
            fail_reasons.append(
                f"active_torque_over_limit (finger={aw.get('finger_peak_nm')}Nm, wrist={aw.get('wrist_peak_nm')}Nm)"
            )
        if not self.cfg.dry_run:
            if summary["hold_audit"]["slipped"]:
                fail_reasons.append("hold_slipped")
            if has_gt and plan_name != "none" and summary["hold_audit"]["table_rise_mm"] < 20.0:
                fail_reasons.append(f"table_rise_lt_20mm ({summary['hold_audit']['table_rise_mm']:.1f}mm)")

        final_success = len(fail_reasons) == 0
        final_reason = "ok" if final_success else "; ".join(fail_reasons)

        self._set_state("DONE" if final_success else "GRASP_FAILED", reason=final_reason)
        self.logger.set_metadata(
            success=final_success,
            reason=final_reason,
            lift_plan=plan_name.upper() if plan_name != "none" else "NONE",
            upper_body_only=self.cfg.upper_body_only,
            dry_run=self.cfg.dry_run,
            has_gt_table_pose=has_gt,
            base_adjust=self.last_base_adjust,
            online_height_info=self.online_height_info,
            vision_audit=self.vision_audit,
            preclose_disturbance_mm=self.preclose_disturbance_mm,
            preclose_disturbance_deg=self.preclose_disturbance_deg,
            verify_frames=self.saved_verify_frames,
        )
        metrics_path = self.logger.export_json(self.cfg.output_dir)
        summary = self.logger.summarize()
        return {
            "success": final_success,
            "reason": final_reason,
            "metrics_path": str(metrics_path),
            "summary": summary,
        }
