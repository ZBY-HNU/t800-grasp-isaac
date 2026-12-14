#!/usr/bin/env python3
"""T800 Pro 上肢双臂抓取主运行入口（Isaac Sim 6.0.1）。

模块职责：
  解析命令行参数，加载 YAML 配置与 URDF 运动学模型，组装 `IsaacGraspEnv`、
  `LowerBodyBridge` 与 `GraspFSM`，执行完整的双臂抓取与 10–20 s 保持期安全审计，
  最终自动导出 `t800_grasp/outputs/<mode>_metrics.json`。

直接 Python 命令行启动示例（RTX 服务器）：
  OMNI_KIT_ACCEPT_EULA=YES /home/aris/venvs/isaacsim/bin/python -m t800_grasp.run_grasp \
      --mode table_leg --leg-mode policy --squat-height 0.90 --hold-seconds 12 --headless
"""
from __future__ import annotations

import argparse
from pathlib import Path

from .core.config_loader import (
    DEFAULT_MODES_YAML,
    DEFAULT_TABLE_YAML,
    DEFAULT_URDF,
    PKG_ROOT,
    load_grasp_modes,
    load_table_config,
)
from .core.grasp_fsm import FSMConfig, GraspFSM
from .core.kinematics_ik import URDFModel

# 零空间参考姿态（来自 MuJoCo 验证通过的 poses.json，双肘微弯 -0.3 rad，头俯仰 0.3686 rad）
DEFAULT_HOME_POSTURE = {
    "J12_TORSO_YAW": 0.0,
    "J16_ELBOW_PITCH_L": -0.3,
    "J30_ELBOW_PITCH_R": -0.3,
    "J41_HEAD_PITCH": 0.36859,
    "J42_HEAD_YAW": 0.0,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="T800 Pro 双臂视觉抓取主入口（crossbeam / table_leg）")
    parser.add_argument("--mode", choices=("crossbeam", "table_leg"), default="table_leg",
                        help="抓取构型：crossbeam（扣横梁）或 table_leg（虎口包握近端桌腿）")
    parser.add_argument("--backend", choices=("isaac", "engineai_ros2"), default="isaac",
                        help="运行后端：isaac（Isaac Sim 仿真）或 engineai_ros2（众擎官方 ROS 2 JointCommand 真机接口）")
    parser.add_argument("--leg-mode", choices=("ik", "policy"), default="ik",
                        help="下肢模式：ik（纯上身调试）或 policy（联动 model_5741.pt）")
    parser.add_argument("--squat-height", type=float, default=None,
                        help="禁止正式验收使用：若手动指定将标记为作弊并判 False")
    parser.add_argument("--init-stand-z", type=float, default=None,
                        help="初始站立骨盆高度（m，默认读取 table_params.yaml 锁定最佳站高 0.68 m，可手动指定 0.95/1.00 等测试收敛）")
    parser.add_argument("--verify-frames-dir", default=str(PKG_ROOT / "outputs" / "verify_frames"),
                        help="5 张核查截图输出目录")
    parser.add_argument("--base-x", type=float, default=None, help="覆盖初始基座 X（m）")
    parser.add_argument("--base-y", type=float, default=None, help="覆盖初始基座 Y（m）")
    parser.add_argument("--lift-plan", choices=("A", "B"), default=None,
                        help="抬升方案：B=锁上肢+下肢起身（默认），A=纯上肢抬升")
    parser.add_argument("--hold-seconds", type=float, default=12.0,
                        help="起抬后保持期监控时长（s，推荐 10–20 s）")
    parser.add_argument("--speed", type=float, default=1.0,
                        help="上肢动作速度倍率（如 0.3 为 0.3 倍慢动作便于观察）")
    parser.add_argument("--headless", action="store_true", help="无界面模式运行")
    parser.add_argument("--use-gt-pose", action="store_true",
                        help="调试开关：跳过视觉 PnP，直接使用场景真值桌子位姿")
    parser.add_argument("--table-yaml", default=str(DEFAULT_TABLE_YAML), help="桌子与标签配置文件路径")
    parser.add_argument("--modes-yaml", default=str(DEFAULT_MODES_YAML), help="抓取模式配置文件路径")
    parser.add_argument("--output-dir", default=str(PKG_ROOT / "outputs"), help="安全审计 JSON 输出目录")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    table_cfg = load_table_config(args.table_yaml)
    modes = load_grasp_modes(args.modes_yaml, table_cfg)
    mode_cfg = modes[args.mode]
    urdf = URDFModel.load(DEFAULT_URDF)

    default_xyz = table_cfg["scene"]["base_default_xyz_m"]
    base_xy = (
        float(args.base_x) if args.base_x is not None else float(default_xyz[0]),
        float(args.base_y) if args.base_y is not None else float(default_xyz[1]),
    )

    init_z = float(args.squat_height) if args.squat_height is not None else (float(args.init_stand_z) if args.init_stand_z is not None else float(default_xyz[2]))
    if args.backend == "engineai_ros2":
        from .adapters.engineai_ros2_env import EngineAIRos2Env
        env = EngineAIRos2Env(table_cfg=table_cfg, urdf=urdf, fixed_lower_z=init_z)
    else:
        # 延迟导入 Isaac 适配层，保持本文件静态检查时不强绑定 isaacsim
        from .adapters.isaac_env import IsaacGraspEnv
        env = IsaacGraspEnv(
            table_cfg=table_cfg,
            urdf=urdf,
            leg_mode=args.leg_mode,
            base_xy=base_xy,
            squat_height=init_z,
            headless=args.headless,
        )
    try:
        fsm_cfg = FSMConfig(
            mode=args.mode,
            lift_plan=args.lift_plan,
            hold_seconds=args.hold_seconds,
            speed=args.speed,
            use_gt_table_pose=args.use_gt_pose,
            output_dir=Path(args.output_dir),
            verify_frames_dir=Path(args.verify_frames_dir) if args.verify_frames_dir else None,
            used_manual_squat_height=(args.squat_height is not None),
        )
        fsm = GraspFSM(
            env=env,
            lower_bridge=env.lower_bridge,
            urdf=urdf,
            table_cfg=table_cfg,
            mode_cfg=mode_cfg,
            home_posture=DEFAULT_HOME_POSTURE,
            fsm_cfg=fsm_cfg,
        )
        result = fsm.run()
        s = result["summary"]
        print("=" * 72)
        print(f"[RESULT] mode={args.mode} leg_mode={args.leg_mode} success={result['success']} reason={result['reason']}")
        print(f"[RESULT] verdict={s['safety_verdict']} finger_peak={s['finger_torque']['peak_nm']:.3f}Nm "
              f"({s['finger_torque']['peak_utilization_pct']:.1f}%) "
              f"wrist_peak={s['wrist_torque']['peak_nm']:.3f}Nm "
              f"({s['wrist_torque']['peak_utilization_pct']:.1f}%)")
        print(f"[RESULT] hold={s['hold_audit']['hold_duration_s']:.1f}s "
              f"min_force={s['hold_audit']['min_load_force_n']:.2f}N "
              f"drift={s['hold_audit']['table_drift_mm']:.2f}mm slipped={s['hold_audit']['slipped']}")
        print(f"[RESULT] metrics saved to: {result['metrics_path']}")
        print("=" * 72)
        if not args.headless:
            print("[INFO] 实验结束，GUI 画面保持常驻（可自由旋转视角/查看关节，手动关闭窗口或按 Ctrl+C 退出）...", flush=True)
            while env.app.is_running():
                env.world.render()
    except Exception:
        import traceback
        traceback.print_exc()
        raise
    finally:
        env.close()


if __name__ == "__main__":
    main()
