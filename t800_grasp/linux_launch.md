# T800 Pro 云端常用指令速查

> **注意**：VNC 桌面终端默认是 `vipuser`，跑仿真前**必须先切 `root` 或在 SSH (`root`) 里带 `DISPLAY=:0` 执行**，否则会报 `user.config.json` 权限错并黑屏。

---

## 1. 连接服务器 & 启动 VNC

```bash
# 本地 Windows 终端 SSH 登录（电信优先；重启实例后端口以控制台为准）
ssh root@180.127.11.169 -p 21424

# 启动 VNC（启动后浏览器访问 http://180.127.11.169:21476/vnc.html ，密码 t800grasp）
bash /root/start_vnc.sh
```

---

## 2. 运行仿真（推荐在 SSH `root` 终端执行，画面会自动弹到 VNC）

```bash
cd /root/vision_grasp_handoff

# ① 标准水平包握桌腿 + 真实视觉 + 3D 实时画面（默认锁定站位 -0.50, 0.0, 0.68m；跑完窗口不关）
DISPLAY=:0 /root/venvs/isaacsim/bin/python -m t800_grasp.run_grasp --mode table_leg --leg-mode ik --hold-seconds 12

# ② 无界面快速验收（自动保存 5 张核查图与指标 JSON）
/root/venvs/isaacsim/bin/python -m t800_grasp.run_grasp --mode table_leg --leg-mode ik --hold-seconds 12 --headless

# ③ 测试从任意初始高度（如 0.95 m / 1.00 m）在线下蹲收敛到最佳高度
/root/venvs/isaacsim/bin/python -m t800_grasp.run_grasp --mode table_leg --leg-mode ik --init-stand-z 0.95 --hold-seconds 12 --headless

# ④ 联动同事动态下肢策略（model_5741.pt，3D 画面）
DISPLAY=:0 /root/venvs/isaacsim/bin/python -m t800_grasp.run_grasp --mode table_leg --leg-mode policy --hold-seconds 12

# ⑤ 真机众擎官方 ROS 2 SDK 后端（需先 source ROS 2 环境）
ROS_DOMAIN_ID=69 RMW_IMPLEMENTATION=rmw_cyclonedds_cpp \
  /root/venvs/isaacsim/bin/python -m t800_grasp.run_grasp --backend engineai_ros2 --mode table_leg --hold-seconds 12

# ⑥ 纯 Python 离线自检（不启 Isaac Sim，15 秒）
/root/venvs/isaacsim/bin/python -m t800_grasp.tests.test_offline
```

*(若必须在 VNC 桌面终端里直接敲，先执行 `sudo -i` 切到 `root`，再运行上面的命令。)*

---

## 3. 查看结果 / 截图 / 停进程

```bash
# 看结构化安全与抓取指标 JSON
cat /root/vision_grasp_handoff/t800_grasp/outputs/table_leg_metrics.json

# 看 5 张核查截图目录
ls -lh /root/vision_grasp_handoff/t800_grasp/outputs/verify_frames/

# 强制停止卡住的仿真
pkill -9 -f run_grasp

# 看 GPU 显存占用
nvidia-smi
```

---

## 4. 常用参数速查

| 参数 | 默认值 / 可选值 | 说明 |
| --- | --- | --- |
| `--mode` | `table_leg` / `crossbeam` | 抓取方式：水平包握桌腿（默认）/ 扣抓横梁 |
| `--leg-mode` | `ik` / `policy` | `ik` = 固定骨盆+运动学下蹲（调上肢/任意高度）；`policy` = 同事动态下肢策略 |
| `--backend` | `isaac` / `engineai_ros2` | 仿真后端 / 众擎官方 ROS 2 `JointCommand` 真机后端 |
| `--base-x` / `--base-y` | `-0.50` / `0.0` | 机器人固定站位 X/Y（m） |
| `--init-stand-z` | `0.68` | 初始骨盆站高（m），可改 `0.95` / `1.00` 测试在线算高收敛 |
| `--hold-seconds` | `12.0` | 抬起后保持监控时长（s） |
| `--speed` | `1.0` | 上肢动作速度倍率（如 `0.5` 慢放观察） |
| `--headless` | 开关 | 无界面模式（只跑物理与保存截图/指标） |
| `--use-gt-pose` | 开关（验收禁开） | 跳过视觉 PnP 直接读真值（仅调试用，开启将判 `success=False`） |
