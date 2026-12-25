# Lite3-Quadruped-Inspection

[![Python](https://img.shields.io/badge/Python-3.8%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![YOLOv5](https://img.shields.io/badge/YOLOv5-v6.0-00FFFF?logo=pytorch&logoColor=white)](https://github.com/ultralytics/yolov5)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.x-5C3EE8?logo=opencv&logoColor=white)](https://opencv.org/)
[![Platform](https://img.shields.io/badge/Robot-DeepRobotics%20Lite3-FF6F00)](#硬件与运行环境)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

基于 **云深处绝影 Lite3（DeepRobotics Lite3）** 四足机器人的工业巡检与应急联动核心代码仓库（中国高校智能机器人创意大赛 · 足式机器人挑战赛四足大型组参赛核心工程整理版）。

本项目采用 **“深度学习（YOLOv5）+ 传统机器视觉（OpenCV 几何与色彩空间分析）+ 有限状态机决策 + UDP 高频步态控制”** 技术路线，在机载边缘计算平台（Jetson Nano / Jetson Xavier NX）上实现多目标工业场景的自主移动巡检、抗旋转指针式仪表读数、实时中文语音播报及身体姿态交互反馈。

---

## 核心特性

- **抗旋转指针仪表读数（YOLOv5 + 霍夫圆几何解算）**  
  引入 `watch`（表盘外框）、`pointer`（指针中心）与 `start`（零位基准星标）三级目标联合检测。在表盘 ROI 内通过霍夫圆变换（`cv2.HoughCircles`）定位几何圆心，以基准星标动态校准相对零点，解决表盘倾斜或任意角度旋转安装下的读数偏差问题。
- **色彩空间二次校验（YOLOv5 + OpenCV HSV 主色调峰值）**  
  针对赛场复杂光照下红色与橙色圆锥桶易混淆的问题，对检测框 ROI 计算 HSV 空间 Hue 通道直方图峰值（`0–180`），实现红/橙路标的高鲁棒性区分。
- **最大面积前景优先策略**  
  多巡检点并排场景下，按检测框像素面积 `width × height` 结合置信度阈值筛选前景主目标，自动滤除相邻工位或远景背景中的干扰表盘与标识。
- **边缘端时序加速与抗抖滤波（`5 帧推理 + 12 过 8 多数表决`）**  
  每 5 帧执行一次 YOLOv5 推理、中间 4 帧复用空间缓存以保障机载端实时帧率；同时维护长度为 12 的滑动时间窗，至少 8 次结果一致（`≥ 2/3`）方锁定状态输出，消除瞬时误检与边界跳变。
- **双相机三级顺序巡检状态机 + 20Hz UDP 运动控制 + 异步语音播报**  
  自动调度广角相机与表盘相机完成 **“区域圆锥桶颜色 → 工位数字编号 → 指针仪表状态”** 串行锁定；通过守护线程异步调用腾讯云 TTS 播报结果（如 `"红色区域1号仪表盘异常:偏低"`），同时驱动绝影 Lite3 执行点头（异常）或摇头（正常）动作并记录异常工位供第二关救援任务联动。

---

## 系统架构与工作流

```mermaid
flowchart LR
    subgraph Perception["感知层 (Dual-Camera + YOLOv5 + OpenCV)"]
        C2["广角/前视相机"] --> CONE["Stage 1: 圆锥桶检测<br/>YOLOv5 + HSV 主色调校验"]
        C2 --> NUM["Stage 2: 工位编号检测<br/>数字 1–6 最大面积筛选"]
        C1["表盘相机"] --> DIAL["Stage 3: 指针仪表读数<br/>watch/start/pointer + 霍夫圆角度解算"]
    end

    subgraph Decision["决策与滤波层 (State Machine)"]
        CONE -->|"12 过 8 锁定颜色"| NUM
        NUM -->|"12 过 8 锁定编号"| DIAL
        DIAL -->|"12 过 8 锁定状态"| JUDGE{"表盘状态判定"}
    end

    subgraph Execution["执行层 (Lite3 UDP + Async TTS)"]
        JUDGE -->|"0.3 ≤ v < 0.7 (正常)"| SHAKE["摇头两次 (0x21010135)"]
        JUDGE -->|"v < 0.3 偏低 / v ≥ 0.7 偏高"| NOD["点头两次 (0x21010130)<br/>记入第二关异常救援队列"]
        JUDGE --> TTS["多线程腾讯云 TTS 实时语音播报"]
    end
```

### 指针角度解算原理

1. **ROI 裁剪与圆心提取**：将 `watch` 检测框裁剪为局部 ROI，经灰度化与 `5×5` 高斯滤波后执行霍夫梯度圆检测，获取表盘圆心 $(c_x, c_y)$ 与半径 $r$（校验指针中心距圆心不超过 $1.2r$）。
2. **基准校准与归一化**：分别计算指针中心 $(p_x, p_y)$ 与基准星标 $(s_x, s_y)$ 相对圆心的极角：
   $$\theta_{\text{pointer}} = \operatorname{atan2}(p_y - c_y,\; p_x - c_x)\cdot\frac{180}{\pi}, \qquad \theta_{\text{base}} = \operatorname{atan2}(s_y - c_y,\; s_x - c_x)\cdot\frac{180}{\pi}$$
   扣除机械零位偏置 $\Delta\theta = 50^\circ$ 后归一化至 $[0^\circ, 360^\circ)$。
3. **零点防跳变与量程映射**：将 $(340^\circ, 360^\circ)$ 吸附为 $0^\circ$ 防止零位附近角度跳变，按 $0^\circ\text{–}270^\circ$ 有效量程线性映射至归一化读数 $v \in [0, 1]$：
   - $0.0 \le v < 0.3$ → **`异常:偏低`**（黄色区间）
   - $0.3 \le v < 0.7$ → **`正常`**（绿色区间）
   - $0.7 \le v \le 1.0$ → **`异常:偏高`**（红色区间）

---

## 目录结构

```text
Lite3-Quadruped-Inspection/
├── configs/
│   └── settings.py             # 统一配置中心（权重路径、相机编号、Lite3 IP/端口、滤波阈值、环境变量）
├── src/
│   ├── vision/
│   │   ├── model_loader.py     # YOLOv5 模型加载与缓存（支持离线本地仓库或在线 torch.hub）
│   │   ├── dial_detector.py    # 指针式仪表检测、霍夫圆拟合与抗旋转角度读数解算
│   │   ├── cone_detector.py    # 四色圆锥桶检测 + OpenCV HSV 主色调直方图二次校验
│   │   ├── number_detector.py  # 工位数字（1–6）检测与最大面积目标筛选
│   │   └── pipeline.py         # 双相机三级顺序巡检状态机（圆锥桶 -> 数字 -> 仪表盘）
│   ├── control/
│   │   └── lite3_controller.py # 云深处绝影 Lite3 UDP 二进制运动与姿态控制器（>=20Hz）
│   └── utils/
│       └── tts_voice.py        # 腾讯云 TTS 实时中文语音合成与多线程异步播报
├── scripts/
│   ├── run_mission.py          # 全流程自主比赛任务入口（第一关 6 点位巡检 + 第二关异常区域救援联动）
│   ├── run_vision_pipeline.py  # 双相机三级视觉巡检独立调试与可视化脚本
│   └── run_single_dial.py      # 单相机指针仪表读数演示脚本（预选赛基线）
├── weights/
│   ├── best71_3.pt             # 预选赛 3 类表盘模型（start, watch, pointer）
│   ├── best_fn.pt              # 国赛 11 类表盘 + 四色圆锥桶 + 四色小球模型
│   └── best_num.pt             # 国赛 17 类全量模型（含表盘 3 类 + 数字 1–6 + 圆锥桶 4 类 + 小球 4 类）
├── .env.example                # 环境变量配置模板
├── .gitattributes              # Git LFS 大文件追踪配置（weights/*.pt）
├── requirements.txt            # Python 依赖清单
└── LICENSE                     # MIT 开源许可证
```

---

## 模型权重与实验指标

### 1. 模型权重说明（`weights/`）

| 权重文件 | 类别数 | 覆盖目标类别 | 适用模块 |
| :--- | :---: | :--- | :--- |
| `best71_3.pt` | 3 | `start`, `watch`, `pointer` | `scripts/run_single_dial.py`（预选赛纯表盘识别） |
| `best_fn.pt` | 11 | `start`, `watch`, `pointer`, `T_yellow`, `T_red`, `T_blue`, `T_orange`, `ball_red`, `ball_orange`, `ball_yellow`, `ball_blue` | `src/vision/cone_detector.py`（圆锥桶与救援球识别） |
| `best_num.pt` | 17 | 上述 11 类 + 数字 `1`, `2`, `3`, `4`, `5`, `6` | `src/vision/dial_detector.py`、`number_detector.py`（国赛主模型） |

### 2. 小样本防过拟合训练策略与实测表现

基于赛场实采 **500 张** 多光照/多距离（$\ge 1\text{m}$）/多倾角原图 + OpenCV 旋转、非等比拉伸、高斯/运动模糊扩增 **3,000 张** 样本，基于 `yolov5s.pt` 迁移训练（`AdamW`、`lr0=0.001` 余弦退火、`weight_decay=1e-4`、`MixUp=30%`、冻结骨干前 `10%` 层、`Patience=40` 早停、最大 `300` Epochs）：

| 评估项 | 实测指标 |
| :--- | :--- |
| 表盘目标检测精度（`mAP@0.5` / `mAP@0.5:0.95`） | **0.97** / **0.85** |
| 四色圆锥桶识别准确率（YOLO + HSV 二次校验） | **> 98%** |
| 工位数字（`1–6`）识别准确率 | **99%** |
| 6 工位表盘状态判定与点头/摇头动作匹配率 | **100%**（单点响应 `< 6s`） |
| 9m × 3m 模拟赛场巡检导航平均总耗时 | **98s**（任务限时阈值 `≤ 120s`） |

---

## 硬件与运行环境

- **四足机器人平台**：云深处绝影 Lite3（DeepRobotics Lite3）
- **机载计算单元**：NVIDIA Jetson Nano 8GB / Jetson Xavier NX 8GB（Ubuntu 18.04）
- **视觉传感器**：机载彩色相机 + 广角巡检相机
- **软件环境**：Python 3.8+（兼容机载 Conda Python 3.6+）、PyTorch、YOLOv5 v6.0、OpenCV

---

## 快速开始

### 1. 克隆仓库与安装依赖

本仓库使用 **Git LFS** 管理 `weights/*.pt` 模型权重：

```bash
git lfs install
git clone https://github.com/pop2112/Lite3-Quadruped-Inspection.git
cd Lite3-Quadruped-Inspection

pip install -r requirements.txt
```

> **机载离线部署提示（推荐）**：比赛场地或机载无外网环境下，请提前下载 [YOLOv5 v6.0](https://github.com/ultralytics/yolov5/tree/v6.0) 至本地（例如放入项目根目录 `./yolov5` 或通过环境变量 `YOLOV5_DIR` 指定路径），模型加载器将自动切换为 `source='local'` 离线加载。

### 2. 配置环境变量

复制 `.env.example` 为 `.env`，按实际硬件修改相机编号、机器狗 IP 及腾讯云语音合成密钥（若未配置 TTS 密钥，程序会自动降级为终端文本播报，不会中断巡检流程）：

```bash
cp .env.example .env
```

### 3. 运行示例

- **单相机指针仪表读数演示**（无需连接机器狗运动主机）：
  ```bash
  python scripts/run_single_dial.py --cam 0 --weights weights/best71_3.pt
  ```

- **双相机三级顺序巡检状态机可视化调试**（`圆锥桶 -> 数字 -> 仪表盘`，按 `q` 退出）：
  ```bash
  python scripts/run_vision_pipeline.py --cam-dial 2 --cam-cone 3
  ```

- **全流程比赛自主巡检与救援联动任务**：
  ```bash
  # 连接绝影 Lite3 实机运行（默认目标 192.168.1.120:43893）
  python scripts/run_mission.py --ip 192.168.1.120 --port 43893 --cam-dial 2 --cam-cone 3

  # 无硬件条件下的动作序列干跑自检（Dry-Run 模式）
  python scripts/run_mission.py --dry-run
  ```

---

## 绝影 Lite3 UDP 控制指令速查

`src/control/lite3_controller.py` 采用小端序 12 字节二进制报文 `struct.pack("<3i", code, value, cmd_type)`，轴控制指令需以 **$\ge 20\text{Hz}$**（默认间隔 `0.05s`）持续发送：

| 功能动作 | 指令码 (`code`) | 默认参数值 (`value`) | 方法名 |
| :--- | :---: | :---: | :--- |
| 起立 / 趴下切换 | `0x21010202` | `0` | `stand_up()` |
| 移动模式（Locomotion） | `0x21010D06` | `0` | `locomotion_mode()` |
| 原地姿态模式（In-place） | `0x21010D05` | `0` | `inplace_mode()` |
| 常规步态 / 低速步态 | `0x21010401` / `0x21010300` | `0` | `general_gait()` / `low_speed_gait()` |
| 自主模式 / 手动模式 | `0x21010C03` / `0x21010C02` | `0` | `autonomous_mode()` / `manual_mode()` |
| 前进 / 点头反馈 | `0x21010130` | `13000` / `18000` | `forward()` / `nod()` |
| 左移 / 右移 | `0x21010131` | `-20000` / `20000` | `move_left()` / `move_right()` |
| 左转 / 右转 / 摇头反馈 | `0x21010135` | `-20000` / `20000` / `30000` | `turn_left()` / `turn_right()` / `shake_head()` |

---

## 开源许可

本项目采用 [MIT License](LICENSE) 开源。
