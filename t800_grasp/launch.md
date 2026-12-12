# `t800_grasp` 启动命令清单（全直接 Python 命令行，无 `.bat`）

> 所有命令均在工作区根目录（含 `t800_grasp/` 与 `table_3_tagged_teleop_scene.usda` 的目录）下执行。

---

## 1. 本地 Windows 离线自检（零 Isaac 依赖）

验证 YAML 派生计算、防纵梁干涉、URDF 16 起点整链 IK、视觉滤波锁姿、`base_adjust` 判据分离以及安全审计对比报告：

```powershell
# 若默认 python 已装 numpy + pyyaml：
python -m t800_grasp.tests.test_offline

# 本机 Miniconda 环境示例：
E:\MiniConda\python.exe -m t800_grasp.tests.test_offline
```

---

## 2. RTX 服务器 —— 纯上身调试模式（`--leg-mode ik`，运动学底座 + IK 腿）

先在无下肢扰动下验证视觉 PnP、抓取接触几何、防穿模与触觉闭环（建议首次上机先跑本段）：

```bash
# 2.1 先跑 corner 模式（原生适配 0.90 m 稳定带，无头模式 + 12 s 保持期审计）
OMNI_KIT_ACCEPT_EULA=YES /home/aris/venvs/isaacsim/bin/python -m t800_grasp.run_grasp \
    --mode corner --leg-mode ik --squat-height 0.90 --hold-seconds 12 --headless

# 2.2 再跑 crossbeam 模式（无头模式 + 12 s 保持期审计）
OMNI_KIT_ACCEPT_EULA=YES /home/aris/venvs/isaacsim/bin/python -m t800_grasp.run_grasp \
    --mode crossbeam --leg-mode ik --squat-height 0.90 --hold-seconds 12 --headless

# 2.3 如需 GUI 可视化观察接触细节（去掉 --headless；若头部相机 Prim 尚未校准可临时加 --use-gt-pose）
OMNI_KIT_ACCEPT_EULA=YES /home/aris/venvs/isaacsim/bin/python -m t800_grasp.run_grasp \
    --mode corner --leg-mode ik --squat-height 0.90 --hold-seconds 12 --use-gt-pose
```

---

## 3. RTX 服务器 —— 下肢策略联调模式（`--leg-mode policy`，联动 `model_5741.pt`）

在纯上身通过后，切换动态底座 + 100 Hz 蹲起策略进行完整 Sim2Sim 闭环与 15 s 防断指安全审计：

```bash
# 3.1 corner 模式 + 下肢策略闭环（15 s 保持）
OMNI_KIT_ACCEPT_EULA=YES /home/aris/venvs/isaacsim/bin/python -m t800_grasp.run_grasp \
    --mode corner --leg-mode policy --squat-height 0.90 --hold-seconds 15 --headless

# 3.2 crossbeam 模式 + 下肢策略闭环（15 s 保持，默认方案 B 下肢微抬）
OMNI_KIT_ACCEPT_EULA=YES /home/aris/venvs/isaacsim/bin/python -m t800_grasp.run_grasp \
    --mode crossbeam --leg-mode policy --squat-height 0.90 --hold-seconds 15 --headless

# 3.3 若需对比方案 A（纯上肢抬升）
OMNI_KIT_ACCEPT_EULA=YES /home/aris/venvs/isaacsim/bin/python -m t800_grasp.run_grasp \
    --mode corner --leg-mode policy --squat-height 0.90 --lift-plan A --hold-seconds 15 --headless
```

---

## 4. 一键生成双方案防断指对比报告

跑完 `crossbeam` 与 `corner` 后，自动读取 `t800_grasp/outputs/{crossbeam,corner}_metrics.json`，在终端输出表格并生成 `t800_grasp/outputs/comparison_report.md`：

```bash
python -m t800_grasp.eval.compare
```

---

## 5. 旧版参考项目与交接文档地址（只读参考，严禁修改）

- **旧版 MuJoCo 参考项目根目录**：  
  `D:\xwechat_files\wxid_apmjw31iq0jh22_b25c\msg\file\2026-12\vision_grasp_standalone\vision_grasp_standalone`
- **MuJoCo → Isaac Sim 迁移交接报告**：  
  `D:\xwechat_files\wxid_apmjw31iq0jh22_b25c\msg\file\2026-12\vision_grasp_standalone\vision_grasp_standalone\mujoco_sim\ISAAC_MIGRATION_HANDOVER.md`
- **旧版 MuJoCo 核心源码参考**：  
  `D:\xwechat_files\wxid_apmjw31iq0jh22_b25c\msg\file\2026-12\vision_grasp_standalone\vision_grasp_standalone\mujoco_sim\{config.py,vision.py,ik.py,base_adjust.py,run_sim.py,poses.json}`
