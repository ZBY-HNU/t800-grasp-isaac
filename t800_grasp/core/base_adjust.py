"""上肢 -> 下肢 / 导航协同调整模块（零 Isaac / 零 MuJoCo 依赖）。

模块职责：
  1. 根据视觉测得的桌子世界位姿 `T_world_table` 与当前机器人基座位姿 `T_world_base`，
     在预抓取 / 抓取 / 抬升 × 左右手共 6 个腕部目标上评估双臂工作空间可达性；
  2. **修复 MuJoCo 旧版 Bug（交接报告 §4.2 P0-3）**：
     旧版将位置残差(m)与姿态残差(rad)混在同一个 `max(ep, er) > max(0.010, radians(3.0))` 里比较，
     导致位置误差要到 52.4 mm 才判不可达；本版改为**位置 ≤ 10 mm 且姿态 ≤ 3° 分别判定**；
  3. **加入下肢安全高度下限约束**：
     结合同事蹲起策略 `model_5741.pt` 的已验证稳定带（≥ 0.86 m 稳定，0.78~0.80 m 约 10 s 失稳），
     对候选 `dz` 施加 `base_z_now + dz >= min_safe_z`（默认 0.86 m）限幅；
  4. 输出标准字典 `{dx, dy, dz, dyaw, need_adjust, residual_m, residual_now_m, dz_vision_m}`
     （另附 `residual_rot_deg` / `residual_now_rot_deg` / `target_base_z_m` 供审计），
     未来切 ROS 2 时直接映射到下肢调整 Topic / Service。

坐标系与单位约定：
  * `dx / dy / dz`：基座坐标系下的平移（m），`dz < 0` 表示下蹲，`dz > 0` 表示起身；
  * `dyaw`：绕世界 Z 轴的偏航（rad），右手系；
  * 本阶段仿真仅将 `dz` 发送给下肢策略 / IK 桥接器，`dx / dy / dyaw` 仅输出建议不驱动底盘行走。
"""
from __future__ import annotations

import itertools
import math

import numpy as np

from .config_loader import wrist_pose_in_table
from .transforms import inv_T, make_T, mirror_pose, rot_z

REACH_TOL_POS_M = 0.010              # 位置可达阈值：10 mm
REACH_TOL_ROT_RAD = math.radians(3.0)  # 姿态可达阈值：3°


def is_pose_reachable(
    err_pos_m: float,
    err_rot_rad: float,
    tol_pos_m: float = REACH_TOL_POS_M,
    tol_rot_rad: float = REACH_TOL_ROT_RAD,
) -> bool:
    """位置(m)与姿态(rad)**分别判定**可达性（修复旧版 max(m, rad) 混比 Bug）。"""
    return (err_pos_m <= tol_pos_m) and (err_rot_rad <= tol_rot_rad)


def _combined_score(err_pos_m: float, err_rot_rad: float, tol_pos_m: float, tol_rot_rad: float) -> float:
    """无量纲排序分：用于两个不可达候选之间的优劣排序（位置/姿态各自按阈值归一化）。"""
    return (err_pos_m / max(tol_pos_m, 1e-6)) + (err_rot_rad / max(tol_rot_rad, 1e-6))


def grasp_targets_in_world(table_pose_world: np.ndarray, mode_cfg: dict, table_cfg: dict) -> dict:
    """生成左右手「PREGRASP / GRASP / LIFT」三个阶段在世界坐标系下的腕部目标位姿。"""
    lift_vec = np.asarray(mode_cfg["lift_rise_m"], dtype=float).reshape(-1)
    if lift_vec.size == 1:
        lift_vec = np.array([0.0, 0.0, float(lift_vec[0])])
    else:
        lift_vec = lift_vec.reshape(3)

    pregrasp_off = np.asarray(mode_cfg["pregrasp_offset_m"], dtype=float).reshape(3)
    T_table_grasp_L = wrist_pose_in_table(0.0, mode_cfg, table_cfg)

    out = {}
    for state, offset in (("PREGRASP", pregrasp_off), ("GRASP", np.zeros(3)), ("LIFT", lift_vec)):
        T_t = T_table_grasp_L.copy()
        T_t[:3, 3] += offset
        for side in ("L", "R"):
            T_side = T_t if side == "L" else mirror_pose(T_t)
            T_w = table_pose_world @ T_side
            out[(state, side)] = (T_w[:3, 3].copy(), T_w[:3, :3].copy())
    return out


def compute_base_adjustment(
    arms: dict,
    table_pose_world: np.ndarray,
    base_pose_world: np.ndarray,
    mode_cfg: dict,
    table_cfg: dict,
    dz_list=(0.0, -0.02, -0.04, -0.06, -0.08, -0.10),
    dx_list=(-0.05, 0.0, 0.05),
    dy_list=(-0.05, 0.0, 0.05),
    dyaw_list=(-0.15, 0.0, 0.15),
    seeds: int = 12,
    min_safe_z: float | None = None,
    max_safe_z: float | None = None,
) -> dict:
    """评估上肢工作空间并给出基座协同调整量。

    参数：
      * `arms`：`{"L": ArmIK, "R": ArmIK}`（纯 URDF 运动学求解器，零 Isaac 依赖）；
      * `table_pose_world`：视觉测得的 `T_world_table` (4×4)；
      * `base_pose_world`：机器人当前基座位姿 `T_world_base` (4×4)；
      * `mode_cfg` / `table_cfg`：由 `config_loader` 加载的配置字典；
      * `min_safe_z`：下肢允许的最低安全高度（m），默认取 `table_cfg["sim"]["min_safe_base_z_m"]`（0.86 m）。
    """
    sim_cfg = table_cfg.get("sim", {})
    if min_safe_z is None:
        min_safe_z = float(sim_cfg.get("min_safe_base_z_m", 0.86))
    if max_safe_z is None:
        max_safe_z = float(sim_cfg.get("max_base_z_m", 1.01))

    tol_pos = float(mode_cfg.get("reach_tol_pos_m", REACH_TOL_POS_M))
    tol_rot = math.radians(float(mode_cfg.get("reach_tol_rot_deg", 3.0)))

    base_z_now = float(base_pose_world[2, 3])
    dz_lo = min(0.0, min_safe_z - base_z_now)
    dz_hi = max(0.0, max_safe_z - base_z_now)

    targets_world = grasp_targets_in_world(table_pose_world, mode_cfg, table_cfg)
    bank = {s: arms[s].random_seeds(seeds, rng_seed=3) for s in ("L", "R")}

    def evaluate(dx: float, dy: float, dz: float, dyaw: float, seed_bank: dict) -> tuple[float, float]:
        """在候选基座位姿下评估 6 个目标，分别返回 (最坏位置残差 m, 最坏姿态残差 rad)。"""
        # 候选基座位姿：先在当前基座系平移 (dx, dy, dz)，再绕世界 Z 偏航 dyaw
        T_cand = base_pose_world.copy()
        T_cand[:3, 3] = base_pose_world[:3, 3] + base_pose_world[:3, :3] @ np.array([dx, dy, dz])
        T_cand[:3, :3] = rot_z(dyaw) @ base_pose_world[:3, :3]
        T_cand_inv = inv_T(T_cand)

        worst_pos, worst_rot = 0.0, 0.0
        for (state, side), (pw, Rw) in targets_world.items():
            T_in_base = T_cand_inv @ make_T(Rw, pw)
            _, ep, er = arms[side].solve(
                arms[side].q_nominal,
                T_in_base[:3, 3],
                T_in_base[:3, :3],
                max_iter=60,
                seeds=seed_bank[side],
            )
            worst_pos = max(worst_pos, ep)
            worst_rot = max(worst_rot, er)
        return worst_pos, worst_rot

    # 1) 视觉先验下蹲量：模式建议下蹲 + 桌子原点高度偏置，并受安全高度下限约束
    squat_nominal = float(mode_cfg.get("squat_dz_m", 0.0))
    dz_vision_raw = squat_nominal + float(table_pose_world[2, 3])
    dz_vision = float(np.clip(dz_vision_raw, dz_lo, dz_hi))

    # 2) 先评估当前站位（不动）与视觉先验站高
    ep0, er0 = evaluate(0.0, 0.0, 0.0, 0.0, bank)
    ep_v, er_v = evaluate(0.0, 0.0, dz_vision, 0.0, bank)

    best = dict(dx=0.0, dy=0.0, dz=dz_vision, dyaw=0.0, ep=ep_v, er=er_v)

    # 3) 仅当先验站高不可达时，才在安全高度范围内搜索其他 dz
    if not is_pose_reachable(best["ep"], best["er"], tol_pos, tol_rot):
        dz_candidates = sorted(
            {float(np.clip(z, dz_lo, dz_hi)) for z in (0.0, dz_vision, *dz_list)},
            reverse=True,
        )
        for dz in dz_candidates:
            if abs(dz - dz_vision) < 1e-6:
                continue
            ep, er = evaluate(0.0, 0.0, dz, 0.0, bank)
            if _combined_score(ep, er, tol_pos, tol_rot) < _combined_score(best["ep"], best["er"], tol_pos, tol_rot):
                best = dict(dx=0.0, dy=0.0, dz=dz, dyaw=0.0, ep=ep, er=er)

    # 4) 若单靠安全范围内的 dz 仍不可达，再搜索 dx / dy / dyaw（仅作导航建议）
    if not is_pose_reachable(best["ep"], best["er"], tol_pos, tol_rot):
        # 用当前 dz 下的抓取解作为单起点，加速粗网格搜索
        T_dz = base_pose_world.copy()
        T_dz[:3, 3] = base_pose_world[:3, 3] + base_pose_world[:3, :3] @ np.array([0.0, 0.0, best["dz"]])
        T_dz_inv = inv_T(T_dz)
        single = {}
        for s in ("L", "R"):
            pw, Rw = targets_world[("GRASP", s)]
            T_b = T_dz_inv @ make_T(Rw, pw)
            q_s, _, _ = arms[s].solve(arms[s].q_nominal, T_b[:3, 3], T_b[:3, :3], max_iter=60, seeds=bank[s])
            single[s] = [q_s]
        for dx, dy, dyaw in itertools.product(dx_list, dy_list, dyaw_list):
            if dx == 0.0 and dy == 0.0 and dyaw == 0.0:
                continue
            ep, er = evaluate(dx, dy, best["dz"], dyaw, single)
            if _combined_score(ep, er, tol_pos, tol_rot) < _combined_score(best["ep"], best["er"], tol_pos, tol_rot):
                best = dict(dx=dx, dy=dy, dz=best["dz"], dyaw=dyaw, ep=ep, er=er)

    moved = any(abs(best[k]) > 1e-6 for k in ("dx", "dy", "dz", "dyaw"))
    need_adjust = (not is_pose_reachable(ep0, er0, tol_pos, tol_rot)) or moved

    return {
        "dx": round(float(best["dx"]), 3),
        "dy": round(float(best["dy"]), 3),
        "dz": round(float(best["dz"]), 3),
        "dyaw": round(float(best["dyaw"]), 3),
        "need_adjust": bool(need_adjust),
        "residual_m": round(float(best["ep"]), 4),
        "residual_now_m": round(float(ep0), 4),
        "dz_vision_m": round(float(dz_vision), 3),
        # 扩展审计字段（与旧版 8 个标准键兼容）
        "residual_rot_deg": round(math.degrees(float(best["er"])), 2),
        "residual_now_rot_deg": round(math.degrees(float(er0)), 2),
        "target_base_z_m": round(base_z_now + float(best["dz"]), 4),
        "reachable": is_pose_reachable(best["ep"], best["er"], tol_pos, tol_rot),
    }


def format_adjustment(adj: dict) -> str:
    """格式化为单行日志（方便直接映射成 ROS 2 消息/日志）。"""
    return (
        "base_adjust {dx=%+.3f m, dy=%+.3f m, dz=%+.3f m, dyaw=%+.3f rad, "
        "need_adjust=%s, residual=%.4f m / %.2f deg (now %.4f m / %.2f deg), "
        "dz_vision=%+.3f m, target_z=%.3f m}"
        % (
            adj["dx"],
            adj["dy"],
            adj["dz"],
            adj["dyaw"],
            adj["need_adjust"],
            adj.get("residual_m", 0.0),
            adj.get("residual_rot_deg", 0.0),
            adj.get("residual_now_m", 0.0),
            adj.get("residual_now_rot_deg", 0.0),
            adj.get("dz_vision_m", 0.0),
            adj.get("target_base_z_m", 0.0),
        )
    )


def table_height(table_pose: np.ndarray) -> float:
    """返回桌子原点世界高度（T_world_table 平移的 z 分量）。"""
    return float(table_pose[2, 3])


def compute_online_target_base_z(
    z_base_curr: float,
    T_base_table: np.ndarray,
    mode_cfg: dict,
    table_cfg: dict,
    T_world_base: np.ndarray | None = None,
) -> dict:
    """基于当前骨盆高度 + 真实视觉测得的抓点相对高度，在线算出唯一绝对下蹲高度 target_base_z。

    计算链（不依赖 --squat-height 或真值位姿，从任意初始站高启动均收敛到同一绝对高度）：
      1. 取抓取模式在桌子系下的对称抓点中心 p_grasp_in_table = [hook_x, 0.0, hook_z]；
      2. 用真实视觉 T_base_table = T_base_cam @ T_cam_table 变换到当前基座系得到 z_grasp_in_base；
      3. 叠加当前骨盆世界高度 z_base_curr（若提供 T_world_base 则考虑微小俯仰/横滚）得到抓点绝对高度 z_grasp_abs；
      4. 加上标定最佳高度差 optimal_base_minus_grasp_z_m 并按安全带 [min_safe_z, max_safe_z] 限幅，
         得到唯一绝对目标高度 target_base_z。
    """
    sim_cfg = table_cfg.get("sim", {})
    min_safe_z = float(sim_cfg.get("min_safe_base_z_m", 0.82))
    max_safe_z = float(sim_cfg.get("max_base_z_m", 1.01))

    hook_table = np.asarray(mode_cfg["derived"]["hook_table_m"], dtype=float).reshape(3)
    p_grasp_in_table = np.array([hook_table[0], 0.0, hook_table[2]], dtype=float)
    p_grasp_in_base = T_base_table[:3, :3] @ p_grasp_in_table + T_base_table[:3, 3]
    z_grasp_in_base = float(p_grasp_in_base[2])

    z_base_now = float(z_base_curr)
    if T_world_base is not None:
        z_grasp_abs = float((T_world_base[:3, :3] @ p_grasp_in_base)[2] + z_base_now)
    else:
        z_grasp_abs = z_base_now + z_grasp_in_base

    offset_z = float(mode_cfg.get("optimal_base_minus_grasp_z_m", 0.100))
    target_z_raw = z_grasp_abs + offset_z
    target_z = float(np.clip(target_z_raw, min_safe_z, max_safe_z))
    clamped = abs(target_z - target_z_raw) > 1e-6
    dz = target_z - z_base_now

    return {
        "online_computed": True,
        "z_base_curr_m": round(z_base_now, 4),
        "z_grasp_in_base_m": round(z_grasp_in_base, 4),
        "z_grasp_abs_m": round(z_grasp_abs, 4),
        "optimal_offset_z_m": round(offset_z, 4),
        "target_base_z_raw_m": round(target_z_raw, 4),
        "target_base_z_m": round(target_z, 4),
        "dz": round(dz, 4),
        "dx": 0.0,
        "dy": 0.0,
        "dyaw": 0.0,
        "need_adjust": abs(dz) > 0.005,
        "clamped": bool(clamped),
        "min_safe_z_m": min_safe_z,
        "max_safe_z_m": max_safe_z,
    }
