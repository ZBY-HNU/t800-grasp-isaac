"""防断指安全审计与指标记录模块（零 Isaac 依赖）。

模块职责：
  全程按控制步（100 Hz）采样上肢力矩、指尖/掌心三维接触力分解、桌体位姿与基座高度，
  在任务结束后统计并导出 `t800_grasp/outputs/<mode>_metrics.json`，给出 5 项量化防断指证据：
    1. 手指 14 关节实时力矩峰值/均值，以及相对 1.1 N·m 物理上限的占用率（%）；
    2. 手腕 4 关节（J18/J19/J32/J33）力矩峰值/均值，以及相对 5.0 N·m 上限的占用率（%）；
    3. 接触力法向分量（承重）vs 侧向剪切分量（别劲）分解，定量区分掌心托举与手指别劲；
    4. 起抬瞬间（LIFT 阶段）手指与手腕力矩冲击峰值；
    5. 10–20 s 保持期的承重部位最小力、力衰减率、桌体滑移漂移量及综合打滑判定。
"""
from __future__ import annotations

import datetime
import json
from pathlib import Path

import numpy as np

from ..core.kinematics_ik import HAND_L, HAND_R, WRIST_JOINTS

ALL_FINGER_JOINTS = HAND_L + HAND_R
CONTACT_PARTS = ("THUMB", "INDEX", "MIDDLE", "PALM")


class SafetyLogger:
    """抓取全过程安全审计采样器。"""

    def __init__(
        self,
        mode: str,
        hook_fingers: tuple[str, ...],
        finger_torque_limit_nm: float = 1.1,
        wrist_torque_limit_nm: float = 5.0,
        tactile_slip_threshold_n: float = 1.0,
        table_near_end_x_m: float = -0.60,
        table_top_z_m: float = 0.80,
    ):
        self.mode = str(mode)
        self.hook_fingers = tuple(hook_fingers)
        self.finger_limit = float(finger_torque_limit_nm)
        self.wrist_limit = float(wrist_torque_limit_nm)
        self.slip_threshold = float(tactile_slip_threshold_n)
        self.table_near_end_x = float(table_near_end_x_m)
        self.table_top_z = float(table_top_z_m)

        self.samples: list[dict] = []
        self._table_z0: float | None = None
        self._hold_start_pos: np.ndarray | None = None
        self._extra_meta: dict = {}

    def set_metadata(self, **kwargs) -> None:
        """附加运行元信息（如 leg_mode、squat_height、IK 残差等）。"""
        self._extra_meta.update(kwargs)

    def _table_end_z(self, T_world_table: np.ndarray) -> float:
        p = np.array([self.table_near_end_x, 0.0, self.table_top_z], dtype=float)
        return float((T_world_table[:3, :3] @ p + T_world_table[:3, 3])[2])

    def record(
        self,
        sim_time_s: float,
        state: str,
        finger_torques_nm: dict[str, float],
        wrist_torques_nm: dict[str, float],
        contacts: dict[str, dict[str, tuple[float, float]]],
        table_pose_world: np.ndarray,
        base_z_m: float,
    ) -> None:
        """记录单个控制步的安全审计数据。

        参数约定：
          * `finger_torques_nm`：{关节名: 实时力矩 N·m}（14 关节，取绝对值统计）；
          * `wrist_torques_nm`：{J18/J19/J32/J33: 实时力矩 N·m}；
          * `contacts`：`{"L": {"THUMB": (f_normal, f_shear), ..., "PALM": (fn, ft)}, "R": {...}}`，
            单位 N；法向分量表示沿支撑面法向（近似竖直承重），剪切分量表示侧向别劲/摩擦。
        """
        end_z = self._table_end_z(table_pose_world)
        if self._table_z0 is None:
            self._table_z0 = end_z
        if state == "HOLD" and self._hold_start_pos is None:
            self._hold_start_pos = table_pose_world[:3, 3].copy()

        f_torq = {j: abs(float(finger_torques_nm.get(j, 0.0))) for j in ALL_FINGER_JOINTS}
        w_torq = {j: abs(float(wrist_torques_nm.get(j, 0.0))) for j in WRIST_JOINTS}

        norm_contacts = {}
        for side in ("L", "R"):
            norm_contacts[side] = {}
            side_c = contacts.get(side, {})
            for part in CONTACT_PARTS:
                val = side_c.get(part, (0.0, 0.0))
                if isinstance(val, (int, float)):
                    norm_contacts[side][part] = (float(val), 0.0)
                else:
                    norm_contacts[side][part] = (abs(float(val[0])), abs(float(val[1])))

        self.samples.append({
            "t": float(sim_time_s),
            "state": str(state),
            "finger_torques": f_torq,
            "wrist_torques": w_torq,
            "contacts": norm_contacts,
            "table_pos": table_pose_world[:3, 3].copy(),
            "table_end_z": end_z,
            "base_z": float(base_z_m),
        })

    def summarize(self) -> dict:
        """汇总全程 5 大防断指安全指标并返回可序列化字典。"""
        if not self.samples:
            raise RuntimeError("SafetyLogger 尚未记录任何样本，无法汇总")

        # 1) 手指 14 关节力矩统计
        f_per_joint = {}
        f_peak_val, f_peak_joint = 0.0, ALL_FINGER_JOINTS[0]
        f_all_means = []
        for j in ALL_FINGER_JOINTS:
            arr = np.array([s["finger_torques"][j] for s in self.samples], dtype=float)
            pk, mn = float(arr.max()), float(arr.mean())
            f_per_joint[j] = {
                "peak_nm": round(pk, 4),
                "mean_nm": round(mn, 4),
                "peak_utilization_pct": round(100.0 * pk / self.finger_limit, 2),
                "mean_utilization_pct": round(100.0 * mn / self.finger_limit, 2),
            }
            f_all_means.append(mn)
            if pk > f_peak_val:
                f_peak_val, f_peak_joint = pk, j

        # 2) 手腕 4 关节力矩统计
        w_per_joint = {}
        w_peak_val, w_peak_joint = 0.0, WRIST_JOINTS[0]
        w_all_means = []
        for j in WRIST_JOINTS:
            arr = np.array([s["wrist_torques"][j] for s in self.samples], dtype=float)
            pk, mn = float(arr.max()), float(arr.mean())
            w_per_joint[j] = {
                "peak_nm": round(pk, 4),
                "mean_nm": round(mn, 4),
                "peak_utilization_pct": round(100.0 * pk / self.wrist_limit, 2),
                "mean_utilization_pct": round(100.0 * mn / self.wrist_limit, 2),
            }
            w_all_means.append(mn)
            if pk > w_peak_val:
                w_peak_val, w_peak_joint = pk, j

        # 3) 接触力法向 vs 侧向剪切分解（聚焦 LIFT + HOLD 承重阶段，若无则取全程）
        load_samples = [s for s in self.samples if s["state"] in ("LIFT", "HOLD")] or self.samples
        palm_fn_list, palm_ft_list = [], []
        fing_fn_list, fing_ft_list = [], []
        part_breakdown = {}
        for side in ("L", "R"):
            part_breakdown[side] = {}
            for part in CONTACT_PARTS:
                fns = np.array([s["contacts"][side][part][0] for s in load_samples], dtype=float)
                fts = np.array([s["contacts"][side][part][1] for s in load_samples], dtype=float)
                part_breakdown[side][part] = {
                    "normal_mean_n": round(float(fns.mean()), 3),
                    "normal_peak_n": round(float(fns.max()), 3),
                    "shear_mean_n": round(float(fts.mean()), 3),
                    "shear_peak_n": round(float(fts.max()), 3),
                }
        for s in load_samples:
            p_fn = sum(s["contacts"][side]["PALM"][0] for side in ("L", "R"))
            p_ft = sum(s["contacts"][side]["PALM"][1] for side in ("L", "R"))
            f_fn = sum(s["contacts"][side][p][0] for side in ("L", "R") for p in ("THUMB", "INDEX", "MIDDLE"))
            f_ft = sum(s["contacts"][side][p][1] for side in ("L", "R") for p in ("THUMB", "INDEX", "MIDDLE"))
            palm_fn_list.append(p_fn)
            palm_ft_list.append(p_ft)
            fing_fn_list.append(f_fn)
            fing_ft_list.append(f_ft)

        palm_fn_mean = float(np.mean(palm_fn_list))
        palm_ft_mean = float(np.mean(palm_ft_list))
        fing_fn_mean = float(np.mean(fing_fn_list))
        fing_ft_mean = float(np.mean(fing_ft_list))
        total_fn = palm_fn_mean + fing_fn_mean
        palm_load_share_pct = (100.0 * palm_fn_mean / total_fn) if total_fn > 1e-6 else 0.0
        finger_shear_ratio = (fing_ft_mean / fing_fn_mean) if fing_fn_mean > 1e-6 else 0.0

        # 4) 起抬瞬间（LIFT 阶段）力矩冲击峰值
        lift_samples = [s for s in self.samples if s["state"] == "LIFT"] or load_samples
        lift_f_peak = max(
            max(s["finger_torques"].values()) for s in lift_samples
        )
        lift_w_peak = max(
            max(s["wrist_torques"].values()) for s in lift_samples
        )

        # 5) 保持期（10–20 s HOLD 阶段）审计：承重最小力、力衰减率、桌体滑移漂移、打滑判定
        hold_samples = [s for s in self.samples if s["state"] == "HOLD"]
        if hold_samples:
            hold_duration = float(hold_samples[-1]["t"] - hold_samples[0]["t"])
            # 每步取两只手承重部位（hook_fingers，可含 PALM）中的最小总接触力
            hook_series = []
            for s in hold_samples:
                per_hand = []
                for side in ("L", "R"):
                    side_f = 0.0
                    for part in self.hook_fingers:
                        fn, ft = s["contacts"][side][part]
                        side_f += float(np.hypot(fn, ft))
                    per_hand.append(side_f)
                hook_series.append(min(per_hand) if per_hand else 0.0)
            hook_arr = np.asarray(hook_series, dtype=float)
            hold_min_force = float(hook_arr.min())
            k = max(1, len(hook_arr) // 5)  # 前 20% vs 后 20% 均值计算力衰减率
            f_head = float(hook_arr[:k].mean())
            f_tail = float(hook_arr[-k:].mean())
            decay_pct = (100.0 * max(0.0, f_head - f_tail) / f_head) if f_head > 1e-6 else 0.0

            p0 = hold_samples[0]["table_pos"]
            drifts = [float(np.linalg.norm(s["table_pos"] - p0)) * 1000.0 for s in hold_samples]
            table_drift_mm = max(drifts)
            table_rise_mm = (hold_samples[-1]["table_end_z"] - (self._table_z0 or 0.0)) * 1000.0
            slipped = bool(
                (hold_min_force < self.slip_threshold)
                or (decay_pct > 30.0)
                or (table_drift_mm > 15.0)
            )
            base_z_min = float(min(s["base_z"] for s in hold_samples))
        else:
            hold_duration = 0.0
            hold_min_force = 0.0
            decay_pct = 0.0
            table_drift_mm = 0.0
            table_rise_mm = (self.samples[-1]["table_end_z"] - (self._table_z0 or 0.0)) * 1000.0
            slipped = True
            base_z_min = float(min(s["base_z"] for s in self.samples))

        # 分阶段力矩峰值表（全阶段诚实记录，严禁过滤隐藏）
        phase_groups = {
            "settling": {"WAIT", "PERCEIVE", "BASE_ADJUST", "BASE_ADJUST_FINE", "REPERCEIVE_LOCK", "TORSO_ALIGN"},
            "approach": {"BRANCH_PLAN", "HAND_OPEN", "APPROACH", "PREGRASP", "GRASP", "DISTURBANCE_GATE"},
            "hand_close": {"HAND_CLOSE"},
            "lift": {"LIFT"},
            "hold": {"HOLD"},
            "active_work": {
                "HAND_OPEN", "APPROACH", "PREGRASP", "GRASP",
                "DISTURBANCE_GATE", "HAND_CLOSE", "LIFT", "HOLD",
            },
        }
        phase_torques = {}
        for pname, pstates in phase_groups.items():
            psamps = [s for s in self.samples if s["state"] in pstates]
            if psamps:
                pf_pk = max(max(s["finger_torques"].values()) for s in psamps)
                pw_pk = max(max(s["wrist_torques"].values()) for s in psamps)
            else:
                pf_pk, pw_pk = 0.0, 0.0
            phase_torques[pname] = {
                "sample_count": len(psamps),
                "finger_peak_nm": round(float(pf_pk), 4),
                "finger_utilization_pct": round(100.0 * float(pf_pk) / self.finger_limit, 2),
                "wrist_peak_nm": round(float(pw_pk), 4),
                "wrist_utilization_pct": round(100.0 * float(pw_pk) / self.wrist_limit, 2),
            }
        active_f_peak = phase_torques["active_work"]["finger_peak_nm"]
        active_w_peak = phase_torques["active_work"]["wrist_peak_nm"]
        active_within_limits = bool(
            (active_f_peak <= self.finger_limit) and (active_w_peak <= self.wrist_limit)
        )

        f_util_peak = 100.0 * f_peak_val / self.finger_limit
        w_util_peak = 100.0 * w_peak_val / self.wrist_limit
        if slipped or f_util_peak >= 95.0 or w_util_peak >= 95.0:
            verdict = "UNSAFE"
        elif f_util_peak >= 75.0 or w_util_peak >= 75.0 or finger_shear_ratio > 0.65:
            verdict = "CAUTION"
        else:
            verdict = "SAFE"

        return {
            "mode": self.mode,
            "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
            "sample_count": len(self.samples),
            "meta": dict(self._extra_meta),
            "finger_torque": {
                "limit_nm": self.finger_limit,
                "peak_nm": round(f_peak_val, 4),
                "mean_nm": round(float(np.mean(f_all_means)), 4),
                "peak_utilization_pct": round(f_util_peak, 2),
                "mean_utilization_pct": round(100.0 * float(np.mean(f_all_means)) / self.finger_limit, 2),
                "peak_joint": f_peak_joint,
                "per_joint": f_per_joint,
            },
            "wrist_torque": {
                "limit_nm": self.wrist_limit,
                "peak_nm": round(w_peak_val, 4),
                "mean_nm": round(float(np.mean(w_all_means)), 4),
                "peak_utilization_pct": round(w_util_peak, 2),
                "mean_utilization_pct": round(100.0 * float(np.mean(w_all_means)) / self.wrist_limit, 2),
                "peak_joint": w_peak_joint,
                "per_joint": w_per_joint,
            },
            "contact_force_decomposition": {
                "palm_normal_mean_n": round(palm_fn_mean, 3),
                "palm_shear_mean_n": round(palm_ft_mean, 3),
                "finger_normal_mean_n": round(fing_fn_mean, 3),
                "finger_shear_mean_n": round(fing_ft_mean, 3),
                "palm_load_share_pct": round(palm_load_share_pct, 2),
                "finger_shear_to_normal_ratio": round(finger_shear_ratio, 3),
                "by_part": part_breakdown,
            },
            "lift_impulse": {
                "finger_torque_peak_nm": round(float(lift_f_peak), 4),
                "finger_utilization_pct": round(100.0 * float(lift_f_peak) / self.finger_limit, 2),
                "wrist_torque_peak_nm": round(float(lift_w_peak), 4),
                "wrist_utilization_pct": round(100.0 * float(lift_w_peak) / self.wrist_limit, 2),
            },
            "hold_audit": {
                "hold_duration_s": round(hold_duration, 2),
                "hook_fingers": list(self.hook_fingers),
                "min_load_force_n": round(hold_min_force, 3),
                "force_decay_rate_pct": round(decay_pct, 2),
                "table_drift_mm": round(table_drift_mm, 2),
                "table_rise_mm": round(table_rise_mm, 2),
                "min_base_z_m": round(base_z_min, 4),
                "slipped": slipped,
            },
            "phase_torques": phase_torques,
            "active_work_within_limits": active_within_limits,
            "safety_verdict": verdict,
        }

    def export_json(self, output_dir: str | Path) -> Path:
        """导出 `<output_dir>/<mode>_metrics.json`。"""
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / f"{self.mode}_metrics.json"
        summary = self.summarize()
        path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return path
