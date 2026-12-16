# T800 Pro 云端常用指令速查

> **注意**：VNC 桌面终端默认是 `vipuser`，跑仿真前**必须先切 `root` 或在 SSH (`root`) 里带 `DISPLAY=:0` 执行**，否则会报 `user.config.json` 权限错并黑屏。

---

## 1. 连接服务器 & 启动 VNC

```bash
# 本地 Windows 终端 SSH 登录（电信优先；重启实例后端口以控制台为准）
ssh root@180.127.11.177 -p 28536

# 启动 VNC（启动后浏览器访问 http://180.127.11.177:28594/vnc.html ，密码 t800grasp）
bash /root/start_vnc.sh
```

---

## 2. 运行仿真（推荐在 SSH `root` 终端执行，画面会自动弹到 VNC）

```bash
cd /root/vision_grasp_handoff
source /root/venvs/isaacsim/bin/activate
export DISPLAY=:0
export XAUTHORITY=/run/user/1000/gdm/Xauthority
export OMNI_KIT_ACCEPT_EULA=YES

# ① 标准水平包握桌腿 + 真实视觉 + 3D 实时画面（默认锁定站位 -0.50, 0.0, 0.68m；跑完窗口不关）
python -m t800_grasp.run_grasp --mode table_leg --leg-mode ik --hold-seconds 12

# ② 无界面快速验收（自动保存 5 张核查图与指标 JSON）
python -m t800_grasp.run_grasp --mode table_leg --leg-mode ik --hold-seconds 12 --headless

# ③ 测试从任意初始高度（如 0.95 m / 1.00 m）在线下蹲收敛到最佳高度
python -m t800_grasp.run_grasp --mode table_leg --leg-mode ik --init-stand-z 0.95 --hold-seconds 12 --headless

# ④ 联动同事动态下肢策略（model_5741.pt，3D 画面）
python -m t800_grasp.run_grasp --mode table_leg --leg-mode policy --hold-seconds 12

# ⑤ 真机众擎官方 ROS 2 SDK 后端（需先 source ROS 2 环境）
ROS_DOMAIN_ID=69 RMW_IMPLEMENTATION=rmw_cyclonedds_cpp \
  python -m t800_grasp.run_grasp --backend engineai_ros2 --mode table_leg --hold-seconds 12

# ⑥ 纯 Python 离线自检（不启 Isaac Sim，15 秒）
python -m t800_grasp.tests.test_offline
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

---

## 5. 版本管理：查看、切换并启动指定历史版本

### 已有已验证版本标签（Git Tags）
| 标签名 | 说明 |
| --- | --- |
| `baseline-v1.0-horiz-table-leg` | 首次定型的水平包握桌腿（食指位于横梁下 `beam_clearance_z=0.055`，外层下肢限位，SDK 适配） |
| **`baseline-v1.1-z-converged`（当前推荐）** | 在 v1.0 基础上加入**两段式柔顺起抬 + 低视角高度细调**，`0.68 / 0.95 / 1.00 m` 三组初始高度全部 `success=True` (`CAUTION`)，含 `12_14baseline.md` 与 `model_5741.pt` 下限报告 |

### 在终端切换到某一个版本并运行
```bash
# 1) 查看全部可用版本标签（本地 Windows Git Bash / PowerShell 或云端仓库目录均适用）
git tag -n

# 2) 切换到指定版本（例如切回 v1.0 或 v1.1）
git checkout baseline-v1.1-z-converged
# 若要切回旧版：git checkout baseline-v1.0-horiz-table-leg

# 3) 切完版本后，直接运行第 2 节的启动命令即可，例如：
cd /root/vision_grasp_handoff
source /root/venvs/isaacsim/bin/activate
export DISPLAY=:0
export XAUTHORITY=/run/user/1000/gdm/Xauthority
export OMNI_KIT_ACCEPT_EULA=YES
python -m t800_grasp.run_grasp --mode table_leg --leg-mode ik --init-stand-z 1.00 --hold-seconds 12

# 4) 测完切回最新主线 main
git checkout main
```

### 云端重新开机后一键同步本地最新代码到云端（在本地 Windows PowerShell 执行）
```powershell
# 端口按智星云最新 SSH 端口替换（当前 RTX 5090 为 28536）
scp -P 28536 -r e:\vision_grasp_handoff\t800_grasp\adapters e:\vision_grasp_handoff\t800_grasp\configs e:\vision_grasp_handoff\t800_grasp\core e:\vision_grasp_handoff\t800_grasp\eval e:\vision_grasp_handoff\t800_grasp\run_grasp.py e:\vision_grasp_handoff\t800_grasp\linux_launch.md e:\vision_grasp_handoff\t800_grasp\12_14baseline.md root@180.127.11.177:/root/vision_grasp_handoff/t800_grasp/
```
