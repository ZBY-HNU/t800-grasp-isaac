"""YAML 配置加载与派生几何量动态计算模块（零 Isaac 依赖）。

模块职责：
  1. 读取 `configs/table_params.yaml`，根据原始量动态计算所有派生桌子几何量
     （桌板底面、横梁/纵梁包络区间、桌腿中心、总质量等），避免换桌时遗漏联动项；
  2. 读取 `configs/grasp_modes.yaml`，结合桌子几何与手部几何动态计算 `crossbeam` 与
     `table_leg` 两套抓取模式的腕部旋转矩阵、抓取锚点（桌子系）以及闭合关节角；
  3. 提供 `wrist_pose_in_table()` 与 `grasp_poses_in_world()`（含右手 `MIRROR_Y` 镜像），
     作为全包唯一的抓取位姿生成入口；
  4. 提供 `check_frame_beam_clearance()`，定量检查抓取点与新增纵梁 `FrameBeamFront/Back`
     的防干涉间隙（mm）。

坐标系约定：
  * 桌子系：原点在地面投影中心，-x 朝机器人，+y 朝机器人左手，+z 竖直向上；
  * 腕系（LINK_WRIST_ROLL_L）：手指指向 -z，食指→中指方向为 +x，掌心法向朝 -y。
"""
from __future__ import annotations

import copy
import math
from pathlib import Path

import numpy as np
import yaml

from .transforms import make_T, mirror_pose, rot_x, rot_y, rot_z

PKG_ROOT = Path(__file__).resolve().parent.parent
WORKSPACE_ROOT = PKG_ROOT.parent
DEFAULT_TABLE_YAML = PKG_ROOT / "configs" / "table_params.yaml"
DEFAULT_MODES_YAML = PKG_ROOT / "configs" / "grasp_modes.yaml"
DEFAULT_URDF = WORKSPACE_ROOT / "t800pro_43dof" / "urdf" / "serial_t800pro.urdf"

# crossbeam 基准手腕姿态（桌子系）：掌心(-y)正对桌端面(+x)，手指(-z)竖直朝下(-z)，食指侧(+x)朝 +y
_NOMINAL_END_ROT = np.array([
    [0.0, -1.0, 0.0],
    [1.0,  0.0, 0.0],
    [0.0,  0.0, 1.0],
], dtype=float)

# table_leg 基准手腕姿态（桌子系）：腕系 +x(虎口/拇指侧)->+z(朝上)，掌心(-y)->-y(朝桌内)，
# 手指(-z)->+x(水平向前伸向圆柱桌腿)，左右手经 MIRROR_Y 后完全对称包握近端两根桌腿。
_NOMINAL_LEG_ROT = np.array([
    [0.0, 0.0, -1.0],
    [0.0, 1.0,  0.0],
    [1.0, 0.0,  0.0],
], dtype=float)


def load_table_config(path: str | Path = DEFAULT_TABLE_YAML) -> dict:
    """加载 `table_params.yaml` 并动态填充所有派生几何量。"""
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    t = cfg["table"]
    hx, hy, hz = [float(v) for v in t["half_xyz_m"]]
    top_z = float(t["top_z_m"])
    bottom_z = top_z - 2.0 * hz

    # 桌板派生量
    t["size_xyz_m"] = [2.0 * hx, 2.0 * hy, 2.0 * hz]
    t["bottom_z_m"] = bottom_z
    t["near_end_x_m"] = -hx
    t["far_end_x_m"] = hx
    t["total_mass_kg"] = float(t["top_mass_kg"]) + 4.0 * float(t["leg_mass_kg"])

    # 桌腿派生量
    leg = t["leg"]
    leg["x_m"] = hx - float(leg["inset_x_m"])

    # 端面横梁 CrossBeamNear/Far 派生量
    cb = t["crossbeam"]
    cb_hx, cb_hy, cb_hz = [float(v) for v in cb["half_xyz_m"]]
    cb_cx = hx - float(cb["inset_x_m"])
    cb_cz = bottom_z - cb_hz
    cb["center_x_m"] = cb_cx
    cb["center_z_m"] = cb_cz
    cb["bottom_z_m"] = cb_cz - cb_hz
    cb["near_x_range_m"] = [-cb_cx - cb_hx, -cb_cx + cb_hx]
    cb["z_range_m"] = [cb_cz - cb_hz, bottom_z]

    # 新增纵梁 FrameBeamFront/Back 派生量
    fb = t["frame_beam"]
    fb_hx, fb_hy, fb_hz = [float(v) for v in fb["half_xyz_m"]]
    fb_y = float(fb["y_m"])
    fb["center_z_m"] = bottom_z - fb_hz
    fb["bottom_z_m"] = bottom_z - 2.0 * fb_hz
    fb["x_range_m"] = [-fb_hx, fb_hx]
    fb["y_range_pos_m"] = [fb_y - fb_hy, fb_y + fb_hy]
    fb["y_range_neg_m"] = [-fb_y - fb_hy, -fb_y + fb_hy]
    fb["z_range_m"] = [bottom_z - 2.0 * fb_hz, bottom_z]

    # 规范化 apriltag 的整型键
    tags_norm = {}
    for k, v in cfg["apriltag"]["tags"].items():
        tags_norm[int(k)] = v
    cfg["apriltag"]["tags"] = tags_norm

    return cfg


def _compute_mode_derived(mode_name: str, raw: dict, table_cfg: dict) -> dict:
    """由单模式的原始配置 + 桌子/手部几何，计算派生旋转矩阵、抓取锚点与手指闭角。"""
    m = copy.deepcopy(raw)
    m["name"] = mode_name
    t = table_cfg["table"]
    hg = table_cfg["hand_geometry"]

    index_base = np.asarray(hg["index_base_wrist_m"], dtype=float)
    middle_base = np.asarray(hg["middle_base_wrist_m"], dtype=float)
    finger_tip_r = float(hg["finger_tip_radius_m"])
    palm_half_t = float(hg["palm_half_thickness_m"])

    anchor_type = str(m["anchor_type"])
    orient = m["orientation"]

    if anchor_type == "index_pip":
        # crossbeam 构型：掌心正对桌端面，自动计算 roll 抹平食指与中指高度差
        yaw = math.radians(float(orient.get("yaw_deg", 0.0)))
        tilt = math.radians(float(orient["tilt_deg"]))
        if orient.get("auto_level_roll", True):
            roll = float(math.atan2(middle_base[2] - index_base[2], -(middle_base[0] - index_base[0])))
        else:
            roll = math.radians(float(orient.get("roll_deg", 0.0)))
        rot = rot_z(yaw) @ rot_y(-tilt) @ rot_x(roll) @ _NOMINAL_END_ROT

        # 远节水平总弯曲角 T = atan2(cos(roll), tan(tilt))，按 0.6/0.4 分配给根/尖关节
        total_curl = float(math.atan2(math.cos(roll), math.tan(tilt)))
        fc = m["finger_close_raw"]
        idx_base = float(fc.get("index_base_ratio", 0.6)) * total_curl
        idx_tip = float(fc.get("index_tip_ratio", 0.4)) * total_curl
        finger_close = np.array([
            float(fc["thumb_base"]), float(fc["thumb_mid"]), float(fc.get("thumb_tip", 0.0)),
            idx_base, idx_tip, idx_base, idx_tip,
        ], dtype=float)

        # 食指 PIP 关节在桌子系下的抓取点
        anchor = m["anchor_raw"]
        hx = float(t["half_xyz_m"][0])
        hook_x = -(hx - float(anchor["end_inset_x_m"]))
        hook_y = float(anchor["y_m"])
        hook_z = float(t["crossbeam"]["bottom_z_m"]) - finger_tip_r - float(anchor["clearance_z_m"])

        m["derived"] = {
            "yaw_rad": yaw,
            "tilt_rad": tilt,
            "roll_rad": roll,
            "rot": rot,
            "total_curl_rad": total_curl,
            "index_base_curl_rad": idx_base,
            "index_tip_curl_rad": idx_tip,
            "finger_open": np.asarray(m["finger_open"], dtype=float),
            "finger_close": finger_close,
            "hook_table_m": np.array([hook_x, hook_y, hook_z], dtype=float),
        }

    elif anchor_type == "leg_wrap":
        # table_leg 构型：双手从正前方(-x)水平直推，虎口对准近端圆柱桌腿并紧贴横梁/纵梁底面下方
        yaw = math.radians(float(orient.get("yaw_deg", 0.0)))
        pitch = math.radians(float(orient.get("pitch_deg", 0.0)))
        roll = math.radians(float(orient.get("roll_deg", 0.0)))
        rot = rot_z(yaw) @ rot_y(pitch) @ rot_x(roll) @ _NOMINAL_LEG_ROT

        fc = m["finger_close_raw"]
        finger_close = np.array([
            float(fc["thumb_base"]), float(fc["thumb_mid"]), float(fc.get("thumb_tip", 0.0)),
            float(fc["index_base"]), float(fc["index_tip"]),
            float(fc["middle_base"]), float(fc["middle_tip"]),
        ], dtype=float)

        anchor = m["anchor_raw"]
        leg_x = float(t["leg"]["x_m"])       # 0.55 m -> 近端腿中心 x = -0.55 m
        leg_y = float(t["leg"]["y_m"])       # 0.25 m -> 左腿中心 y = +0.25 m
        leg_r = float(t["leg"]["radius_m"])  # 0.025 m
        hook_x = -leg_x - float(anchor["clearance_x_m"])
        hook_y = leg_y + leg_r + float(anchor["clearance_y_m"])
        hook_z = float(t["crossbeam"]["bottom_z_m"]) - float(anchor["beam_clearance_z_m"])

        m["derived"] = {
            "yaw_rad": yaw,
            "pitch_rad": pitch,
            "roll_rad": roll,
            "rot": rot,
            "palm_normal_table": -rot[:, 1],  # 掌心法向（朝向桌腿内侧 -y）
            "finger_dir_table": -rot[:, 2],   # 手指伸出方向（朝向桌腿 +x）
            "web_up_table": rot[:, 0],        # 虎口/大拇指侧方向（朝上 +z，顶住梁底防滑）
            "index_base_curl_rad": float(fc["index_base"]),
            "index_tip_curl_rad": float(fc["index_tip"]),
            "finger_open": np.asarray(m["finger_open"], dtype=float),
            "finger_close": finger_close,
            "hook_table_m": np.array([hook_x, hook_y, hook_z], dtype=float),
        }
    else:
        raise ValueError(f"未知的抓取锚点类型 anchor_type={anchor_type!r}")

    return m


def load_grasp_modes(
    modes_yaml: str | Path = DEFAULT_MODES_YAML,
    table_cfg: dict | None = None,
) -> dict[str, dict]:
    """加载 `grasp_modes.yaml` 并为每个模式动态计算派生量。"""
    if table_cfg is None:
        table_cfg = load_table_config()
    raw = yaml.safe_load(Path(modes_yaml).read_text(encoding="utf-8"))
    modes = {}
    for name, cfg in raw["modes"].items():
        modes[name] = _compute_mode_derived(name, cfg, table_cfg)
    return modes


def wrist_pose_in_table(rise=0.0, mode_cfg: dict | None = None, table_cfg: dict | None = None) -> np.ndarray:
    """反推左手手腕（`LINK_WRIST_ROLL_L`）在桌子坐标系下的 4×4 目标位姿。

    参数：
      * `rise`：抬升位移（标量表示纯 +z，3 维向量表示桌子系 [dx, dy, dz]）；
      * `mode_cfg`：`load_grasp_modes()` 返回的单模式配置字典；
      * `table_cfg`：`load_table_config()` 返回的桌子配置字典。
    """
    if table_cfg is None:
        table_cfg = load_table_config()
    if mode_cfg is None:
        mode_cfg = load_grasp_modes(table_cfg=table_cfg)["crossbeam"]

    d = mode_cfg["derived"]
    rot = d["rot"]
    hg = table_cfg["hand_geometry"]

    if mode_cfg["anchor_type"] == "index_pip":
        # 食指根 + 旋转后的近节向量 = 腕系下 PIP 关节位置
        index_base = np.asarray(hg["index_base_wrist_m"], dtype=float)
        index_prox = np.asarray(hg["index_proximal_m"], dtype=float)
        angle = -float(d["index_base_curl_rad"])  # 左手闭合为负角
        c, s = math.cos(angle), math.sin(angle)
        prox_rot = np.array([
            index_prox[0],
            index_prox[1] * c - index_prox[2] * s,
            index_prox[1] * s + index_prox[2] * c,
        ])
        wrist_p = d["hook_table_m"] - rot @ (index_base + prox_rot)
    elif mode_cfg["anchor_type"] == "leg_wrap":
        # 掌心/虎口包握中心 -> 反推手腕原点
        palm_local = np.asarray(hg["palm_support_wrist_m"], dtype=float)
        wrist_p = d["hook_table_m"] - rot @ palm_local
    else:
        raise ValueError(f"不支持的 anchor_type={mode_cfg['anchor_type']!r}")

    if np.isscalar(rise):
        offset = np.array([0.0, 0.0, float(rise)], dtype=float)
    else:
        offset = np.asarray(rise, dtype=float).reshape(3)

    return make_T(rot, wrist_p + offset)


def grasp_poses_in_world(table_pose_world: np.ndarray, mode_cfg: dict, table_cfg: dict) -> dict:
    """计算 APPROACH / PREGRASP / GRASP / LIFT 四个阶段左右手在世界系下的腕部目标位姿。

    右手位姿统一由左手通过 `MIRROR_Y @ pose @ MIRROR_Y` 镜像生成。
    """
    T_grasp = wrist_pose_in_table(0.0, mode_cfg, table_cfg)
    T_pregrasp = T_grasp.copy()
    T_pregrasp[:3, 3] += np.asarray(mode_cfg["pregrasp_offset_m"], dtype=float).reshape(3)
    T_approach = T_pregrasp.copy()
    T_approach[:3, 3] += np.asarray(mode_cfg["approach_offset_m"], dtype=float).reshape(3)
    T_lift = wrist_pose_in_table(mode_cfg["lift_rise_m"], mode_cfg, table_cfg)

    poses = {}
    for state, T_t in (
        ("APPROACH", T_approach),
        ("PREGRASP", T_pregrasp),
        ("GRASP", T_grasp),
        ("LIFT", T_lift),
    ):
        by_side = {}
        for side in ("L", "R"):
            T_side = T_t if side == "L" else mirror_pose(T_t)
            T_w = table_pose_world @ T_side
            by_side[side] = (T_w[:3, 3].copy(), T_w[:3, :3].copy())
        poses[state] = by_side
    return poses


def check_frame_beam_clearance(mode_cfg: dict, table_cfg: dict) -> dict:
    """检查抓取锚点与新增纵梁 `FrameBeamFront`（y∈[0.235, 0.265], z∈[0.75, 0.78], x∈[-0.55, 0.55]）的防干涉间隙。

    返回字典包含：
      * `is_clear`：锚点是否完全处于纵梁包络之外；
      * `min_clearance_mm`：到纵梁 AABB 的最小欧氏间隙（mm，>0 表示无干涉）。
    """
    fb = table_cfg["table"]["frame_beam"]
    p = mode_cfg["derived"]["hook_table_m"]
    lo = np.array([fb["x_range_m"][0], fb["y_range_pos_m"][0], fb["z_range_m"][0]], dtype=float)
    hi = np.array([fb["x_range_m"][1], fb["y_range_pos_m"][1], fb["z_range_m"][1]], dtype=float)
    # 点到 AABB 的有符号距离（外部 > 0，内部 <= 0）
    outside = np.maximum(np.maximum(lo - p, 0.0), p - hi)
    dist_out = float(np.linalg.norm(outside))
    if dist_out > 0.0:
        clearance_m = dist_out
    else:
        clearance_m = -float(np.min(np.minimum(p - lo, hi - p)))
    return {
        "hook_table_m": p.tolist(),
        "frame_beam_aabb_lo": lo.tolist(),
        "frame_beam_aabb_hi": hi.tolist(),
        "min_clearance_mm": round(clearance_m * 1000.0, 2),
        "is_clear": clearance_m > 0.005,  # 至少 5 mm 几何安全间隙
    }
