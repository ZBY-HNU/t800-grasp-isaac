"""纯 Python 离线自检脚本（零 Isaac 依赖，Windows 本地直接运行）。

模块职责：
  在不依赖 Isaac Sim / PyTorch / OpenCV 的纯 Python + NumPy + PyYAML 环境下，依次校验：
    1. 零 Isaac 依赖静态检查（core/ 与 eval/ 源码严禁 import isaacsim）；
    2. YAML 配置加载与派生几何量动态计算（table_3 几何、CrossBeamNear、FrameBeamFront/Back、4 个 36h11 标签）；
    3. crossbeam 与 corner 双模式的抓取位姿反推、右手 MIRROR_Y 镜像对称性、以及防纵梁干涉检查；
    4. URDF 运动学 FK/IK 收敛、16 起点整链分支规划（APPROACH → PREGRASP → GRASP → LIFT）与物理限位余量；
    5. vision_pnp 4 码 16 角点几何与 PoseFilter（中值抗野值 + EMA/SLERP + 伸手前冻结锁姿）单元测试；
    6. base_adjust 位置(10 mm)与姿态(3°)判据分离单元测试 + 下肢安全高度下限(0.86 m)约束检查；
    7. safety_logger + compare.py 模拟 12 s 保持数据全流程导出与双方案对比报告验证。

运行命令：
  python -m t800_grasp.tests.test_offline
"""
from __future__ import annotations

import math
import tempfile
from pathlib import Path

import numpy as np

from ..core.base_adjust import (
    REACH_TOL_POS_M,
    REACH_TOL_ROT_RAD,
    compute_base_adjustment,
    format_adjustment,
    is_pose_reachable,
)
from ..core.config_loader import (
    DEFAULT_URDF,
    PKG_ROOT,
    check_frame_beam_clearance,
    grasp_poses_in_world,
    load_grasp_modes,
    load_table_config,
    wrist_pose_in_table,
)
from ..core.kinematics_ik import (
    ARM_L,
    ARM_R,
    HAND_L,
    HAND_R,
    WRIST_JOINTS,
    ArmIK,
    URDFModel,
    chain_out_of_reach,
    plan_branch,
)
from ..core.transforms import inv_T, make_T, mirror_pose, rot_z
from ..core.vision_pnp import PoseFilter, TableDetector
from ..eval.compare import run_compare
from ..eval.safety_logger import SafetyLogger

HOME_POSTURE = {
    "J12_TORSO_YAW": 0.0,
    "J16_ELBOW_PITCH_L": -0.3,
    "J30_ELBOW_PITCH_R": -0.3,
    "J41_HEAD_PITCH": 0.36859,
    "J42_HEAD_YAW": 0.0,
}


def test_zero_isaac_dependency() -> None:
    """检查 1：使用 AST 解析校验 core/ 与 eval/ 严禁导入 isaacsim / omni / pxr。"""
    import ast
    forbidden = ("isaacsim", "omni", "pxr")
    for sub in ("core", "eval"):
        for py_file in (PKG_ROOT / sub).glob("*.py"):
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        assert not alias.name.startswith(forbidden), f"{py_file} 违反零 Isaac 依赖红线：{alias.name}"
                elif isinstance(node, ast.ImportFrom):
                    mod = node.module or ""
                    assert not mod.startswith(forbidden), f"{py_file} 违反零 Isaac 依赖红线：{mod}"
    print("[PASS] 1. 零 Isaac 依赖 AST 静态检查（core/ 与 eval/ 均无 isaacsim/omni/pxr 导入）")


def test_yaml_and_derived_geometry() -> tuple[dict, dict]:
    """检查 2：YAML 原始量加载与派生几何量自动计算。"""
    tcfg = load_table_config()
    modes = load_grasp_modes(table_cfg=tcfg)

    t = tcfg["table"]
    assert math.isclose(t["bottom_z_m"], 0.78, abs_tol=1e-6)
    assert math.isclose(t["total_mass_kg"], 10.0, abs_tol=1e-6)
    assert np.allclose(t["crossbeam"]["near_x_range_m"], [-0.56, -0.54], atol=1e-6)
    assert math.isclose(t["crossbeam"]["bottom_z_m"], 0.74, abs_tol=1e-6)
    assert np.allclose(t["frame_beam"]["y_range_pos_m"], [0.235, 0.265], atol=1e-6)
    assert np.allclose(t["frame_beam"]["z_range_m"], [0.75, 0.78], atol=1e-6)

    assert tcfg["apriltag"]["dictionary"] == "DICT_APRILTAG_36h11"
    assert set(tcfg["apriltag"]["tags"].keys()) == {10, 11, 12, 13}
    assert "crossbeam" in modes and "table_leg" in modes
    assert math.isclose(modes["crossbeam"]["squeeze_tip_factor"], -1.0, abs_tol=1e-6)
    assert modes["crossbeam"]["lift_plan"] == "B"
    assert modes["table_leg"]["lift_plan"] == "B"

    print(
        f"[PASS] 2. YAML 加载与派生几何校验 "
        f"(桌底={t['bottom_z_m']:.2f}m, CrossBeamNear x={t['crossbeam']['near_x_range_m']}, "
        f"FrameBeam y={t['frame_beam']['y_range_pos_m']}, 4x36h11 ID=10..13)"
    )
    return tcfg, modes


def test_grasp_geometry_and_clearance(tcfg: dict, modes: dict) -> None:
    """检查 3：双模式抓取位姿反推、右手镜像对称性与防纵梁干涉检查。"""
    T_table = make_T(np.eye(3), tcfg["scene"]["table_world_xyz_m"])
    for name in ("crossbeam", "table_leg"):
        mcfg = modes[name]
        T_w_L = wrist_pose_in_table(0.0, mcfg, tcfg)
        T_w_R = mirror_pose(T_w_L)
        # 验证刚体合法性（det(R) = +1）与左右手关于 y=0 镜像对称
        assert math.isclose(float(np.linalg.det(T_w_L[:3, :3])), 1.0, abs_tol=1e-6)
        assert math.isclose(float(np.linalg.det(T_w_R[:3, :3])), 1.0, abs_tol=1e-6)
        assert math.isclose(T_w_L[1, 3], -T_w_R[1, 3], abs_tol=1e-6)
        assert math.isclose(T_w_L[0, 3], T_w_R[0, 3], abs_tol=1e-6)
        assert math.isclose(T_w_L[2, 3], T_w_R[2, 3], abs_tol=1e-6)

        poses_w = grasp_poses_in_world(T_table, mcfg, tcfg)
        assert set(poses_w.keys()) == {"APPROACH", "PREGRASP", "GRASP", "LIFT"}

        clr = check_frame_beam_clearance(mcfg, tcfg)
        assert clr["is_clear"], f"{name} 与纵梁发生干涉：{clr}"
        extra = ""
        if name == "table_leg":
            wu = mcfg["derived"]["web_up_table"]
            pn = mcfg["derived"]["palm_normal_table"]
            assert wu[0] > 0.85, f"table_leg 虎口未正对桌腿 +x：{wu}"
            assert pn[1] < -0.9, f"table_leg 掌心未朝向桌腿内侧 -y：{pn}"
            extra = f", web_x=+{wu[0]:.2f}, palm_y={pn[1]:.2f}"
        print(
            f"[PASS] 3.{name:9s} 几何与防纵梁干涉校验 "
            f"(anchor={np.round(clr['hook_table_m'], 3).tolist()}, "
            f"纵梁最小间隙={clr['min_clearance_mm']:.1f} mm{extra})"
        )


def test_urdf_fk_ik_and_branch_planning(tcfg: dict, modes: dict) -> dict:
    """检查 4：URDF 正逆运动学收敛、16 起点整链规划与关节余量统计。"""
    urdf = URDFModel.load(DEFAULT_URDF)
    arms = {s: ArmIK(urdf, s, HOME_POSTURE) for s in ("L", "R")}

    # 4a) 单点 FK -> IK 往返精度自检
    for side in ("L", "R"):
        q_test = np.array([-0.35, 0.20 if side == "L" else -0.20, 0.10, -1.10, 0.30, 0.10, -0.15])
        T_gt = arms[side].fk(q_test)
        q_sol, ep, er = arms[side].solve(arms[side].q_nominal, T_gt[:3, 3], T_gt[:3, :3], max_iter=80)
        assert ep < 1e-3 and er < math.radians(0.5), f"{side} FK->IK 往返失败：ep={ep}, er={er}"
        assert np.all(q_sol >= arms[side].lo - 1e-9) and np.all(q_sol <= arms[side].hi + 1e-9)

    # 4b) 双模式 16 起点整链规划（APPROACH -> PREGRASP -> GRASP -> LIFT）
    # 测试基座站位：默认 base_x = -0.35（离表近端 -0.15 间隙 0.20 m）
    #   * corner 在 base_z = 0.90 m（稳定带中心，无需下蹲）；
    #   * crossbeam 在 base_z = 0.82 m（MuJoCo 标定舒适高度）及 0.86 m（策略稳定带下沿）分别汇报。
    T_table = make_T(np.eye(3), tcfg["scene"]["table_world_xyz_m"])
    bx, by, _ = tcfg["scene"]["base_default_xyz_m"]
    labels = ["APPROACH", "PREGRASP", "GRASP", "LIFT"]
    ik_summary = {}

    eval_cases = [
        ("crossbeam", 0.82, True),   # MuJoCo 标定高度（必须全链 < 10 mm / 3°）
        ("crossbeam", 0.86, False),  # 策略稳定带下沿诊断对比
        ("table_leg", 0.86, True),   # 策略稳定带下沿（必须全链 < 10 mm / 3°）
    ]
    for mode_name, base_z, must_pass in eval_cases:
        mcfg = modes[mode_name]
        poses_w = grasp_poses_in_world(T_table, mcfg, tcfg)
        T_base_world = inv_T(make_T(np.eye(3), [bx, by, base_z]))
        seq_base = []
        for lb in labels:
            seq_base.append({
                s: (
                    (T_base_world @ make_T(poses_w[lb][s][1], poses_w[lb][s][0]))[:3, 3],
                    (T_base_world @ make_T(poses_w[lb][s][1], poses_w[lb][s][0]))[:3, :3],
                )
                for s in ("L", "R")
            })
        ch = plan_branch(arms, seq_base, seeds=16, max_iter=80)
        tol_pos = float(mcfg["reach_tol_pos_m"])
        tol_rot = math.radians(float(mcfg["reach_tol_rot_deg"]))
        bad = chain_out_of_reach(ch, labels, tol_pos, tol_rot)

        worst_pos_mm = max(ch[s][i][1] for s in ("L", "R") for i in range(4)) * 1000.0
        worst_rot_deg = math.degrees(max(ch[s][i][2] for s in ("L", "R") for i in range(4)))
        min_margin_deg = math.degrees(
            min(float(arms[s].joint_margins(ch[s][i][0]).min()) for s in ("L", "R") for i in range(4))
        )
        # 确认所有解均严格处于物理限位内（余量 ≥ 0.05 rad ≈ 2.86°）
        assert min_margin_deg >= math.degrees(0.05) - 0.1, f"{mode_name} 关节余量不足：{min_margin_deg:.2f}°"
        if must_pass:
            assert len(bad) == 0, f"{mode_name}@{base_z}m 整链规划超阈值：{bad}"

        key = f"{mode_name}@{base_z:.2f}m"
        ik_summary[key] = {
            "worst_pos_mm": round(worst_pos_mm, 3),
            "worst_rot_deg": round(worst_rot_deg, 3),
            "min_joint_margin_deg": round(min_margin_deg, 2),
            "out_of_reach": len(bad),
        }
        tag = "PASS" if len(bad) == 0 else "INFO"
        print(
            f"[{tag}] 4. URDF 16起点整链IK {key:17s} | "
            f"最坏残差={worst_pos_mm:.2f} mm / {worst_rot_deg:.2f} deg | "
            f"最小关节物理余量={min_margin_deg:.2f} deg | 超限阶段={len(bad)}"
        )
    return ik_summary


def test_vision_corners_and_pose_filter(tcfg: dict) -> None:
    """检查 5：4 码 16 角点几何与 PoseFilter 中值抗野值 + 冻结锁姿。"""
    det = TableDetector(tcfg)
    assert len(det.object_points) == 4
    total_corners = sum(pts.shape[0] for pts in det.object_points.values())
    assert total_corners == 16
    for tid, pts in det.object_points.items():
        # 验证边长 = 0.10 m 且位于 z = 0.8005 m 平面
        assert np.allclose(pts[:, 2], 0.8005, atol=1e-6)
        side_len = float(np.linalg.norm(pts[1] - pts[0]))
        assert math.isclose(side_len, 0.10, abs_tol=1e-6), f"tag {tid} 边长错误：{side_len}"

    # 滤波测试：注入 1 帧 15 cm 野值，验证中值滤波将其剔除 + freeze() 后锁死不变
    pf = PoseFilter(window_size=5, ema_alpha=0.5, min_samples=3)
    T_true = make_T(rot_z(0.05), [0.45, 0.0, 0.0])
    rng = np.random.default_rng(1)
    for i in range(5):
        noise_p = rng.normal(0.0, 0.001, 3)
        if i == 2:
            noise_p = np.array([0.15, -0.10, 0.08])  # 注入大幅野值
        T_obs = make_T(rot_z(0.05 + (0.2 if i == 2 else 0.001)), T_true[:3, 3] + noise_p)
        T_est, st = pf.update(T_obs)
    err_mm = float(np.linalg.norm(T_est[:3, 3] - T_true[:3, 3])) * 1000.0
    assert err_mm < 5.0, f"PoseFilter 抗野值失败：误差 {err_mm:.2f} mm"

    T_locked = pf.freeze()
    assert pf.is_frozen
    # 冻结后再塞入完全错误的位姿，输出必须纹丝不动
    T_after, _ = pf.update(make_T(rot_z(1.2), [2.0, 2.0, 1.0]))
    assert np.allclose(T_after, T_locked, atol=1e-12)
    print(f"[PASS] 5. 视觉 4码16角点与 PoseFilter 抗野值/冻结锁姿校验 (野值150mm下滤波误差={err_mm:.2f} mm)")


def test_base_adjust_separated_criteria(tcfg: dict, modes: dict) -> None:
    """检查 6：base_adjust 位置(10 mm)与姿态(3°)判据分离 + 安全高度下限约束。"""
    # 6a) 显式回归旧版 Bug：15 mm 位置误差 + 0.5° 姿态误差
    # 旧版 max(0.015, 0.0087) <= max(0.010, 0.0524) 会错误返回 True！
    assert not is_pose_reachable(0.015, math.radians(0.5), REACH_TOL_POS_M, REACH_TOL_ROT_RAD)
    # 5 mm 位置误差 + 4.0° 姿态误差也必须返回 False
    assert not is_pose_reachable(0.005, math.radians(4.0), REACH_TOL_POS_M, REACH_TOL_ROT_RAD)
    # 8 mm + 2.5° 才返回 True
    assert is_pose_reachable(0.008, math.radians(2.5), REACH_TOL_POS_M, REACH_TOL_ROT_RAD)

    # 6b) 完整调用 compute_base_adjustment，校验 8 个标准键名与 min_safe_z = 0.86 m 约束
    urdf = URDFModel.load(DEFAULT_URDF)
    arms = {s: ArmIK(urdf, s, HOME_POSTURE) for s in ("L", "R")}
    T_table = make_T(np.eye(3), tcfg["scene"]["table_world_xyz_m"])
    T_base = make_T(np.eye(3), tcfg["scene"]["base_default_xyz_m"])

    adj_cn = compute_base_adjustment(arms, T_table, T_base, modes["table_leg"], tcfg, seeds=8)
    required_keys = {
        "dx", "dy", "dz", "dyaw", "need_adjust", "residual_m", "residual_now_m", "dz_vision_m"
    }
    assert required_keys.issubset(adj_cn.keys())
    assert adj_cn["target_base_z_m"] >= 0.86 - 1e-6
    assert adj_cn["reachable"] is True

    adj_cb = compute_base_adjustment(arms, T_table, T_base, modes["crossbeam"], tcfg, seeds=8, min_safe_z=0.86)
    assert adj_cb["target_base_z_m"] >= 0.86 - 1e-6  # 安全高度下限生效，不会压到 0.86 以下
    print(f"[PASS] 6. base_adjust 判据分离与安全下限校验 | table_leg: {format_adjustment(adj_cn)}")


def test_safety_logger_and_compare() -> None:
    """检查 7：SafetyLogger 5 项防断指指标导出 + compare.py 生成并排对比报告。"""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        for mode, hook, palm_fn, fing_fn, fing_ft, f_torq_peak, w_torq_peak, bz in (
            ("crossbeam", ("INDEX", "MIDDLE"), 0.2, 11.0, 4.2, 0.92, 3.1, 0.86),
            ("table_leg", ("PALM", "THUMB", "INDEX", "MIDDLE"), 18.5, 4.5, 1.1, 0.42, 2.4, 0.90),
        ):
            logger = SafetyLogger(mode=mode, hook_fingers=hook)
            # 模拟 LIFT (2 s) + HOLD (12 s)，共 140 采样点
            for i in range(140):
                t = i * 0.1
                state = "LIFT" if i < 20 else "HOLD"
                imp = 1.15 if i == 10 else 1.0  # 起抬瞬间冲击
                f_torq = {j: f_torq_peak * 0.6 for j in HAND_L + HAND_R}
                f_torq["J23_INDEX_BASE_L"] = min(1.08, f_torq_peak * imp)
                w_torq = {j: w_torq_peak * 0.7 for j in WRIST_JOINTS}
                w_torq["J18_WRIST_PITCH_L"] = w_torq_peak * imp
                contacts = {
                    s: {
                        "THUMB": (2.0, 0.5),
                        "INDEX": (fing_fn, fing_ft),
                        "MIDDLE": (fing_fn * 0.95, fing_ft * 0.9),
                        "PALM": (palm_fn, 0.8 if palm_fn > 1.0 else 0.1),
                    }
                    for s in ("L", "R")
                }
                rise = 0.04 * min(1.0, i / 20.0)
                drift = 0.002 * ((i - 20) / 120.0) if i >= 20 else 0.0
                T_tab = make_T(np.eye(3), [0.45 + drift, 0.0, rise])
                logger.record(t, state, f_torq, w_torq, contacts, T_tab, bz)
            out_json = logger.export_json(tmp_dir)
            assert out_json.exists()

        md, report_path = run_compare(tmp_dir)
        assert report_path.exists()
        assert "crossbeam" in md and "table_leg" in md and "1.1 N·m" in md and "5.0 N·m" in md
        print(f"[PASS] 7. SafetyLogger 5 项防断指指标与 compare.py 对比报告生成校验 (report={report_path.name})")


def main() -> None:
    print("=" * 72)
    print("T800 Pro 上肢抓取包 t800_grasp 离线自检（零 Isaac 依赖）")
    print("=" * 72)
    test_zero_isaac_dependency()
    tcfg, modes = test_yaml_and_derived_geometry()
    test_grasp_geometry_and_clearance(tcfg, modes)
    test_urdf_fk_ik_and_branch_planning(tcfg, modes)
    test_vision_corners_and_pose_filter(tcfg)
    test_base_adjust_separated_criteria(tcfg, modes)
    test_safety_logger_and_compare()
    print("=" * 72)
    print("ALL OFFLINE SELF-TESTS PASSED!")
    print("=" * 72)


if __name__ == "__main__":
    main()
