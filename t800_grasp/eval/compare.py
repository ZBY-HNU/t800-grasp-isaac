"""双抓取方案（crossbeam vs table_leg）防断指安全性一键对比脚本。

模块职责（零 Isaac 依赖）：
  读取 `t800_grasp/outputs/crossbeam_metrics.json` 与 `t800_grasp/outputs/table_leg_metrics.json`，
  在终端打印并排量化对比表格，并生成 `t800_grasp/outputs/comparison_report.md` 安全性结论报告。

直接 Python 命令行运行：
  python -m t800_grasp.eval.compare
  python -m t800_grasp.eval.compare --outputs-dir t800_grasp/outputs
"""
from __future__ import annotations

import argparse
import datetime
import json
from pathlib import Path

DEFAULT_OUTPUTS_DIR = Path(__file__).resolve().parent.parent / "outputs"


def _load_metrics(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"未找到指标文件：{path}")
    return json.loads(path.read_text(encoding="utf-8"))


def build_comparison_markdown(cb: dict, cn: dict) -> str:
    """根据两份 metrics JSON 生成 Markdown 并排对比报告。"""
    rows = [
        (
            "安全综合评级",
            cb["safety_verdict"],
            cn["safety_verdict"],
            "综合力矩上限与打滑判据",
        ),
        (
            "手指力矩峰值 / 上限占用率 (1.1 N·m)",
            f"{cb['finger_torque']['peak_nm']:.3f} N·m ({cb['finger_torque']['peak_utilization_pct']:.1f}%)",
            f"{cn['finger_torque']['peak_nm']:.3f} N·m ({cn['finger_torque']['peak_utilization_pct']:.1f}%)",
            f"峰值关节：{cb['finger_torque']['peak_joint']} vs {cn['finger_torque']['peak_joint']}",
        ),
        (
            "手指 14 关节力矩均值 / 占用率",
            f"{cb['finger_torque']['mean_nm']:.3f} N·m ({cb['finger_torque']['mean_utilization_pct']:.1f}%)",
            f"{cn['finger_torque']['mean_nm']:.3f} N·m ({cn['finger_torque']['mean_utilization_pct']:.1f}%)",
            "越低越不易疲劳断指",
        ),
        (
            "手腕力矩峰值 / 上限占用率 (5.0 N·m)",
            f"{cb['wrist_torque']['peak_nm']:.3f} N·m ({cb['wrist_torque']['peak_utilization_pct']:.1f}%)",
            f"{cn['wrist_torque']['peak_nm']:.3f} N·m ({cn['wrist_torque']['peak_utilization_pct']:.1f}%)",
            f"峰值关节：{cb['wrist_torque']['peak_joint']} vs {cn['wrist_torque']['peak_joint']}",
        ),
        (
            "起抬瞬间手指冲击峰值",
            f"{cb['lift_impulse']['finger_torque_peak_nm']:.3f} N·m ({cb['lift_impulse']['finger_utilization_pct']:.1f}%)",
            f"{cn['lift_impulse']['finger_torque_peak_nm']:.3f} N·m ({cn['lift_impulse']['finger_utilization_pct']:.1f}%)",
            "LIFT 阶段瞬态冲击",
        ),
        (
            "起抬瞬间手腕冲击峰值",
            f"{cb['lift_impulse']['wrist_torque_peak_nm']:.3f} N·m ({cb['lift_impulse']['wrist_utilization_pct']:.1f}%)",
            f"{cn['lift_impulse']['wrist_torque_peak_nm']:.3f} N·m ({cn['lift_impulse']['wrist_utilization_pct']:.1f}%)",
            "LIFT 阶段瞬态冲击",
        ),
        (
            "掌心法向托举承重占比",
            f"{cb['contact_force_decomposition']['palm_load_share_pct']:.1f}% ({cb['contact_force_decomposition']['palm_normal_mean_n']:.2f} N)",
            f"{cn['contact_force_decomposition']['palm_load_share_pct']:.1f}% ({cn['contact_force_decomposition']['palm_normal_mean_n']:.2f} N)",
            "越高说明手掌承重越多、手指越安全",
        ),
        (
            "手指侧向剪切 / 法向比（别劲指标）",
            f"{cb['contact_force_decomposition']['finger_shear_to_normal_ratio']:.3f} (剪 {cb['contact_force_decomposition']['finger_shear_mean_n']:.2f} N)",
            f"{cn['contact_force_decomposition']['finger_shear_to_normal_ratio']:.3f} (剪 {cn['contact_force_decomposition']['finger_shear_mean_n']:.2f} N)",
            "越低说明侧向别劲越小",
        ),
        (
            "保持时长 (s)",
            f"{cb['hold_audit']['hold_duration_s']:.1f} s",
            f"{cn['hold_audit']['hold_duration_s']:.1f} s",
            "目标 10–20 s 长时间稳定性审计",
        ),
        (
            "保持期承重最小力 (N)",
            f"{cb['hold_audit']['min_load_force_n']:.2f} N",
            f"{cn['hold_audit']['min_load_force_n']:.2f} N",
            "低于 1.0 N 判打滑",
        ),
        (
            "保持期力衰减率 (%)",
            f"{cb['hold_audit']['force_decay_rate_pct']:.1f}%",
            f"{cn['hold_audit']['force_decay_rate_pct']:.1f}%",
            "高于 30% 判缓慢失稳/打滑",
        ),
        (
            "保持期桌体滑移漂移 (mm) / 抬升 (mm)",
            f"{cb['hold_audit']['table_drift_mm']:.2f} mm / +{cb['hold_audit']['table_rise_mm']:.1f} mm",
            f"{cn['hold_audit']['table_drift_mm']:.2f} mm / +{cn['hold_audit']['table_rise_mm']:.1f} mm",
            "漂移 > 15 mm 判打滑",
        ),
        (
            "保持期最低基座高度 (m)",
            f"{cb['hold_audit']['min_base_z_m']:.3f} m",
            f"{cn['hold_audit']['min_base_z_m']:.3f} m",
            "≥ 0.86 m 为下肢策略稳定带",
        ),
        (
            "是否打滑",
            "是 (SLIP)" if cb["hold_audit"]["slipped"] else "否 (OK)",
            "是 (SLIP)" if cn["hold_audit"]["slipped"] else "否 (OK)",
            "力阈值 + 衰减率 + 漂移联合判定",
        ),
    ]

    # 安全性自动对比结论
    cb_f = cb["finger_torque"]["peak_utilization_pct"]
    cn_f = cn["finger_torque"]["peak_utilization_pct"]
    safer_finger = "table_leg" if cn_f < cb_f else "crossbeam"
    diff_f = abs(cb_f - cn_f)

    lines = [
        "# T800 Pro 双方案抓取防断指安全对比报告",
        "",
        f"> 生成时间：{datetime.datetime.now().isoformat(timespec='seconds')}  ",
        f"> 数据来源：`crossbeam_metrics.json`（{cb.get('timestamp', '-')}） vs `table_leg_metrics.json`（{cn.get('timestamp', '-')}）",
        "",
        "## 1. 并排量化指标对比",
        "",
        "| 指标 | crossbeam（扣抓横梁） | table_leg（虎口包握桌腿） | 判据与说明 |",
        "| --- | --- | --- | --- |",
    ]
    for metric, v_cb, v_cn, note in rows:
        lines.append(f"| {metric} | {v_cb} | {v_cn} | {note} |")

    lines += [
        "",
        "## 2. 防断指安全性结论",
        "",
        f"- **手指力矩余量**：`{safer_finger}` 方案手指力矩峰值占用率更低（领先 **{diff_f:.1f} 个百分点**，相对于 1.1 N·m 物理上限）。",
        f"- **承重分配**：`table_leg` 掌心法向承重占比为 **{cn['contact_force_decomposition']['palm_load_share_pct']:.1f}%**，"
        f"`crossbeam` 为 **{cb['contact_force_decomposition']['palm_load_share_pct']:.1f}%**；"
        "掌心与虎口承重比例越高，三指越只需承担环抱防滑职责，断指风险越低。",
        f"- **下肢稳定带适配**：`table_leg` 保持期最低基座高度 **{cn['hold_audit']['min_base_z_m']:.3f} m**，"
        f"`crossbeam` 为 **{cb['hold_audit']['min_base_z_m']:.3f} m**（同事策略 `model_5741.pt` 在 ≥ 0.86 m 长期稳定）。",
        f"- **综合结论**：`crossbeam` = **{cb['safety_verdict']}**，`table_leg` = **{cn['safety_verdict']}**。"
        "建议在 RTX 服务器上实跑完整 10–20 s 保持实验后，结合本报告决定最终主推构型。",
        "",
    ]
    return "\n".join(lines)


def run_compare(outputs_dir: str | Path = DEFAULT_OUTPUTS_DIR) -> tuple[str, Path]:
    """读取双方案 JSON，生成 Markdown 报告并写入 `<outputs_dir>/comparison_report.md`。"""
    out = Path(outputs_dir)
    cb = _load_metrics(out / "crossbeam_metrics.json")
    cn = _load_metrics(out / "table_leg_metrics.json")
    md = build_comparison_markdown(cb, cn)
    report_path = out / "comparison_report.md"
    report_path.write_text(md, encoding="utf-8")
    return md, report_path


def main() -> None:
    parser = argparse.ArgumentParser(description="对比 crossbeam 与 table_leg 防断指安全指标并生成报告")
    parser.add_argument("--outputs-dir", default=str(DEFAULT_OUTPUTS_DIR), help="metrics JSON 所在目录")
    args = parser.parse_args()
    md, report_path = run_compare(args.outputs_dir)
    print(md)
    print(f"[INFO] 对比报告已写入：{report_path}")


if __name__ == "__main__":
    main()
