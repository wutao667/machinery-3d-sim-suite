# 工程机械 3D 资产库与 MuJoCo 多机工地仿真套件

**在线 3D 机械展厅 (GitHub Pages)**: https://wutao667.github.io/machinery-3d-sim-suite/

集成了 **3D 机械展示展厅（Three.js PBR）**、**SimReady 工程机械物理资产库（MuJoCo 4.x MJCF + Blender Cycles PBR）** 以及 **多机协同 MuJoCo 工地仿真引擎**，支持自动驾驶算法测试评估、驾驶室/车顶雷达传感器仿真、键盘实时驾驶及展厅与工地的双向实时联动。

---

## 目录结构

```text
machinery-3d-sim-suite/
├── docs/                      # 3D 网页展厅（GitHub Pages 发布目录）
│   ├── index.html             # 独立 360° 旋转展厅（自动识别公网 / 本地 / 远程工地服务器）
│   ├── catalog.json           # 统一设备目录元数据
│   ├── serve_gallery.py       # 本地静态展厅服务 (8090)
│   └── models/*.glb           # 展厅高精度 PBR 模型
├── assets/                    # 统一 SimReady 物理资产库
│   ├── sany_sw956e/           # 三一 SW956E 纯电动轮式装载机 (19.0 t, 7-DoF)
│   ├── komatsu_d475a/         # 小松 D475A (#10) 矿用履带推土机 (115.3 t, 11-DoF + Blender Cycles 脚本)
│   └── export_to_library.py   # MuJoCo -> GLB 资产导出工具
└── construction_site/         # 统一 MuJoCo 多机工地仿真引擎
    ├── sim_plugin.py          # 动态多机装配 (MjSpec.attach) + 实时热重载 + 统一车辆控制
    ├── site_streamer.py       # 驾驶室 RGB / 车顶雷达 BEV+Depth 视频流 + Fleet REST API (8082)
    ├── viewer_plugin.py       # Dear ImGui 车队控制与遥测面板
    ├── patch_webviewer_ui.py  # WebViewer 增强补丁（滚轮缩放、驾驶室/雷达画中画、键盘驾驶）
    ├── patch_site_bridge_ui.py# 工地顶部车队栏 + 展厅选车弹窗补丁
    └── requirements.txt       # Python 依赖（支持 Windows 与 Linux 服务器部署）
```

---

## 快速本地/服务器启动（工地仿真）

### 1. 安装依赖（Python 3.12 + CUDA PyTorch + Genesis）
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install -r construction_site/requirements.txt
```

### 2. 启动 3D 展厅（端口 `8090`）与 Genesis GPU MPM 多机工地（端口 `8081` + API `8082`）
```bash
# 终端 1：启动本地 3D 展厅
python docs/serve_gallery.py

# 终端 2：启动 Genesis GPU MPM 多机工地（服务器部署时可加环境变量 SITE_HOST=0.0.0.0）
python construction_site/genesis_site.py
```

#### 本机发布与开发隔离

稳定服务从仓库外的版本快照启动。每次发布使用独立目录，只打包测试通过的提交，保留上一版目录用于回退。开发测试不要使用稳定目录的车队文件和生成缓存。两套服务共用 GPU，跑基准时可先暂停其他实例并记录原状态。

| 环境 | 工地 | 车队 API | 数据 |
| --- | --- | --- | --- |
| 稳定版 | [8181](http://127.0.0.1:8181/) | [8182](http://127.0.0.1:8182/api/fleet) | 版本目录内的独立车队和缓存 |
| 开发测试（按需启动） | [8281](http://127.0.0.1:8281/) | [8282](http://127.0.0.1:8282/api/fleet) | 测试目录内的独立副本 |

从项目根目录用 PowerShell 创建候选版本。请先运行测试并确认通过，提交相关文件后再打包。首次发布可复制开发车队作为初始数据，后续升级请在旧服务停止接收修改后复制其最新的 `construction_site/fleet.json`。

```powershell
python -m unittest discover -s construction_site -p 'test_*.py'
if ($LASTEXITCODE) { throw "Tests failed" }
$rev = git rev-parse --short HEAD
$dest = Join-Path (Split-Path $PWD.Path) "site-releases/$rev"
New-Item -ItemType Directory -Path $dest -ErrorAction Stop
git archive --format=zip --output="$dest/source.zip" HEAD assets docs/catalog.json construction_site
if ($LASTEXITCODE) { throw "Archive failed" }
python -m zipfile -e "$dest/source.zip" $dest
if ($LASTEXITCODE) { throw "Extract failed" }
```

在已准备好车队文件的版本目录中运行以下命令。开发测试请在单独副本中将两个端口分别设为 8281 和 8282。网页由 `site_http.py` 注入对应的 API 端口。

```powershell
$env:SITE_HOST = "127.0.0.1"
$env:SITE_UI_PORT = "8181"
$env:SITE_API_PORT = "8182"
python construction_site/genesis_site.py --soil interactive --idle-timeout 60
```

发布后检查 [健康状态](http://127.0.0.1:8181/healthz)、车队数量、仿真时钟和三路视频。两个端口的 `/healthz` 在建场或重建、停止、非休眠时心跳超过 30 秒未更新时返回 503，正常运行或空闲休眠时返回 200。健康检查不唤醒休眠服务。车队更新通过同目录临时文件原子替换，写入失败时恢复内存状态。遇到无法解析的车队文件会保留原文件并报错，需先修复或恢复备份。

### 3. 性能观察与基准测试

工地面板分别显示主画面生成帧率（FPS）、物理步频（Hz）和实时率（RTF）。物理步长为 1/60 秒，60 步/秒对应 1× 实时。主画面帧率统计服务端新生成的画面，客户端实际接收速率还受网络和读取速度影响。

取消“显示传感器画面”可断开本页的驾驶室和雷达流。切换到后台标签页时，本页暂停请求三路画面，返回后恢复。没有其他订阅者时服务端会停止对应渲染，物理仿真继续运行。

多实例共用一张 GPU 时，可为允许中断的网页演示启用空闲休眠。例如：

```powershell
python construction_site/genesis_site.py --soil interactive --idle-timeout 60
```

最后一个 HTTP GET 或 POST 请求结束 60 秒后，服务在步与步之间等待，保留场景和显存。**仿真时钟和自动作业一起停止**。下一个请求唤醒仿真，沿用原手动暂停状态，不补算休眠时间。唤醒时首个遥测响应可能仍显示上次快照 `idle=true`，下一轮更新后恢复。持续的视频流或周期性遥测请求会保持运行，包括后台标签页仍在轮询的情况。需要休眠时请关闭页面并断开轮询。默认值 0 关闭休眠，持续运行的作业请保留默认值。原生 `--gui` 窗口不支持休眠。

在项目根目录使用 Genesis 环境运行以下命令，无需启动 Web 服务：

```bash
python construction_site/benchmark_site.py --steps 180
```

工地服务和基准脚本都接受 `--soil`，启动时选择，切换模式需要重启进程。

| 参数 | 用途 | 物理差异 |
| --- | --- | --- |
| `--soil full`（默认） | 铲装、卸料和物料接触测试 | 双料堆，开启 CPIC 薄壁接触 |
| `--soil fast` | 快速联调 | 保留双料堆和刚体耦合，关闭 CPIC，薄壁铲斗可能漏料，不适合评估装载量 |
| `--soil interactive` | 带双料堆的交互驾驶 | 无 CPIC，网格密度 6.5 格/米，粒径 0.185 米，5 个子步，主画面 800×450 |
| `--soil off` | 纯驾驶和巡检 | 移除两座料堆和 MPM 求解，禁用自动铲装 |

交互模式保留 1/60 秒物理步长、车辆碰撞、驾驶室和雷达输出。较粗的土壤采样和较少的子步会改变接触行为及数值稳定性，精确铲装测试请用 `full`。服务启动时显式指定的 `--grid-density`、`--particle-size`、`--substeps` 优先于预设。主视频流会在新帧就绪时发送，长时间无新帧时每两秒重复一次最近画面以检测断开。

路锥和后方三面墙位于 MPM 计算域外，仅参与刚体碰撞。两堆之间的蓝色接料仓位于计算域内，四面墙与颗粒耦合。仓口中心为 (10.3, 0)，内宽 2.9 × 3.3 米，仓沿高 0.65 米。

#### 装载机单趟入仓

稳定版选择中央起点的 WA380，按 R 重置整个工地，再点击自动铲沙或自动铲碎石。车辆入堆、收斗、倒车、转向送至中间料仓，翻斗后停车。路径针对起点 (0, 0)、航向 0° 和空旷通道调试。其他起点可能偏离料仓。手动操作可先试动臂 7°、斗角 −1°，慢速入堆，按 ← 收斗、↑ 举升，移动到料仓上方再按 → 卸料。

交互模式用两种摩擦角的 MPM 颗粒材料近似沙土与碎石。生成的装载机碰撞板加厚以适应网格，翻斗下限扩展至 −1.45 弧度。未按实机液压行程标定。粗网格仍有漏料，颗粒数不能直接换算为实车吨位。

用以下命令逐粒验证两种物料的入仓过程。测试在内存中设置车队，静置 180 步后启动，记录同一批颗粒的举升、运输和落仓情况。每种物料至少 10 个颗粒须越过斗刃并留在仓内。此测试额外读取 GPU 状态，帧率请用 benchmark_site.py 单独测量。

```powershell
python construction_site/benchmark_loading.py --monolithic --model komatsu_wa380
python construction_site/benchmark_loading.py --monolithic --model sany_sw956e
```

工地和基准都可使用 `--active-pile both|sand|gravel`。默认两堆均为动态材料。单堆模式只计算指定料堆的粒子，另一堆保留固定碰撞网格，无法铲取，需重启才能切换。该选项与 `--soil off` 的组合只接受默认值 `both`。

```bash
python construction_site/genesis_site.py --soil interactive --active-pile sand
python construction_site/benchmark_site.py --soil interactive --active-pile sand --seconds 1800
```

三路相机在物理步之间按墙钟时间调度，主画面、驾驶室、雷达的目标上限分别为 40、10、8 FPS。渲染仍在仿真线程，JPEG 编码和深度图后处理使用后台线程，每路最多一个待完成任务。服务端 `main_fps` 统计完成编码的帧数。

基准读取当前车队，在内存中对选中的装载机启用自动铲装（默认沙堆，单碎石堆时改为碎石），关闭土壤时默认巡检。预热 20 步后，连续测量三路画面开启和无订阅两个阶段，各 180 步。`camera_ms` 统计主线程每步相机耗时，不含后台编码耗时。指定 `--seconds` 时改为持续请求三路画面，每分钟输出步频、帧率及可选的进程常驻内存（需 psutil）。发现活动车辆位姿非有限或场景重建时测试报错。基准不包含 HTTP 传输。要比较相同驾驶任务下的开销，可统一用巡检模式：

```bash
python construction_site/benchmark_site.py --mode patrol --soil full
python construction_site/benchmark_site.py --mode patrol --soil fast
python construction_site/benchmark_site.py --mode patrol --soil interactive
python construction_site/benchmark_site.py --mode patrol --soil off
```

#### 本机验证记录（2026-12-25）

RTX 4060，Genesis 1.7.0，双装载机，WA380 自动铲沙，交互模式。保留了本机已有仿真进程，结果受 GPU 共享影响。以下为每组约 40 秒的本机 HTTP 采样，逐路比较相邻 JPEG 字节，统计有效变化帧率。作业状态循环经过铲装、举升和卸料，未测量实际装载质量。

| 配置 | 主画面 FPS | 驾驶室 FPS | 雷达 FPS | 物理步/秒 |
| --- | ---: | ---: | ---: | ---: |
| 605d5ca 双动态堆 | 26.40 | 8.82 | 6.59 | 26.40 |
| 异步处理和分路调度，双动态堆 | 25.89 | 9.84 | 7.95 | 26.86 |
| 异步处理和分路调度，沙堆动态、碎石固定 | 28.26 | 9.83 | 7.91 | 30.04 |

单动态沙堆持续测试使用上面的 `--seconds 1800` 命令。三路持续请求，统计服务端指标，不含 HTTP。每个版本测一次，帧率变化也可能受本机负载影响。

| 30 分钟记录 | 平均物理步频 | 主画面平均 FPS | 首分钟 RSS | 末分钟 RSS |
| --- | ---: | ---: | ---: | ---: |
| [8bc34a4 基线](construction_site/benchmarks/interactive_sand_4060.csv) | 31.45 Hz | 28.84 | 1553.9 MiB | 1745.0 MiB |
| [内存修复后](construction_site/benchmarks/interactive_sand_4060_memory_fix.csv) | 32.59 Hz | 29.75 | 1581.7 MiB | 1581.0 MiB |

项目内的 `genesis_compat.py` 仅在仿真运行期间调整进程内的依赖行为，退出时还原。Genesis 1.7.0 使用 Numba 命名元组传递 OpenGL 函数，避免每次渲染增加地址表引用。在 Windows、Genesis 1.7.0、Quadrants 1.6.0、CUDA 算力 8.9 的组合下，另关闭刚体约束求解循环的计算图重放，保留动力学、碰撞检测和积分的计算图。其他版本或设备需要独立验证。升级依赖后请重新跑持续测试，核对内存和帧率。

用 Genesis 环境执行 `python construction_site/test_site_performance.py` 可检查料堆指令、调度、图像缓存、函数引用与兼容设置还原。

#### 车辆控制性能回归

无原生 GUI 时，工地按车辆和控制类型缓存已下发的 PD 目标，只下发变化的目标。自动铲装会复用同一车辆上一步结束时的遥测位姿。场景重建后两项缓存同时失效。若在仿真循环外直接修改实体控制或位姿，需同步使缓存失效。

```bash
python construction_site/benchmark_site.py --soil interactive --active-pile sand --steps 900 --physics-only --sample-state
```

`--physics-only` 从预热开始跳过所有相机请求，只跑一个计时阶段，仍然执行车辆控制和遥测。`--sample-state` 从预热第 1 步开始计数，每 50 步按车队顺序采样各车 qpos，结束后打印摘要。对比时固定车队、初始状态、驱动和步数。摘要相同只表示采样点吻合，不覆盖粒子状态和采样间隔内的运动。

#### 离屏渲染性能（2026-12-26）

在 Windows、Genesis 1.7.0、Pyglet 2.1.19 的离屏模式中，绑定前复用当前窗口上下文的显卡能力信息，仍执行实际绑定和解绑。主相机姿态不变时跳过重复设置，画面继续渲染。原生 GUI 不启用这两项优化。

本机 RTX 4060、双装载机、交互模式、动态沙堆、固定碎石堆、三路持续请求。预热 40 步，在同一进程中依次关闭、开启、开启、关闭两项优化，每段 600 步。各段作业时刻不同，以下为两段算术平均，不含 HTTP。

| 两项优化 | 相机主线程耗时/物理步 | 物理步频 | 主画面生成帧率 |
| --- | ---: | ---: | ---: |
| 关闭 | 9.43 ms | 36.69 Hz | 32.30 FPS |
| 开启 | 7.11 ms | 40.68 Hz | 34.03 FPS |

#### 相机帧复制和调度（2026-12-26）

保留上面的离屏优化。对每像素跨 4 字节的 RGB 视图按通道复制，编码线程仍使用独立副本。调度改用 `time.perf_counter()`，避免本机 Windows 的 `time.monotonic()` 以 15.625 ms 为单位判断 25 ms 的主画面周期。

沿用上面的工况和四段交叉测试方法，每段开始时清空相机截止时间，避免跨时钟比较。以下为独立一轮测试，帧率统计到编码完成，不含网络传输和浏览器显示。

| 帧复制和调度 | 相机主线程耗时/步 | 物理步频 | 主画面 FPS | 驾驶室 FPS | 雷达 FPS |
| --- | ---: | ---: | ---: | ---: | ---: |
| 改动前 | 7.24 ms | 39.63 Hz | 33.88 | 10.00 | 8.02 |
| 改动后 | 6.32 ms | 41.49 Hz | 35.46 | 10.02 | 8.02 |

运行 `python construction_site/benchmark_site.py --soil interactive --active-pile sand --steps 450 --sample-state` 可检查当前版本的三路生成帧率和停止请求后的物理步频。固定步数测试在第 20 步预热结束后开始计时。

交互模式的子步为 3.33 ms，高于本机 Genesis 给出的建议值 3.08 ms。对稳定性敏感的测试可用 `--substeps 6` 缩短子步，性能需另测。

#### 小车队刚体求解选项（实验性）

Genesis 1.7.0 可通过 `--monolithic` 让单个仿真环境中的小车队使用整体式牛顿迭代。它减少了多次启动 GPU 内核的开销，保持物理步长、子步、迭代上限和土壤配置。求解顺序变化会导致车辆轨迹和接触结果变化。需要复现原有轨迹时请保留默认配置。

```bash
python construction_site/genesis_site.py --soil interactive --active-pile sand --monolithic
python construction_site/benchmark_site.py --soil interactive --active-pile sand --monolithic --steps 450 --sample-state
python construction_site/benchmark_site.py --soil interactive --active-pile sand --monolithic --seconds 180
```

每次重建场景时重新选择。超过 32 个自由度、多环境、需要梯度或需要多块矩阵分解时回退到 Genesis 默认配置。其他 Genesis 版本不支持该参数。基准日志和 `/api/telemetry` 的 `solver_mode` 会显示实际采用的配置。该选项依赖 Genesis 内部配置接口，未修改虚拟环境。

本机 RTX 4060、双装载机（26 自由度）、交互模式、动态沙堆，三路持续请求。在同一进程内依次使用默认、整体式、整体式、默认配置，每轮重新建场，预热 20 步后计时 900 步。以下为各两轮的平均值，不含 HTTP。

| 配置 | 物理步频 | 主画面 FPS | 驾驶室 FPS | 雷达 FPS |
| --- | ---: | ---: | ---: | ---: |
| 默认 | 41.27 Hz | 35.63 | 10.02 | 8.00 |
| 整体式 | 46.81 Hz | 36.90 | 9.99 | 7.98 |

每 50 步采样两车，同配置两轮的 qpos 摘要一致。两种配置间的 36 个车辆位置样本最大差异为 7.2 cm。该值只描述本次采样，不能用作长期误差上限。另一次 180 秒整体式连续测试的平均步频为 47.74 Hz，主画面约 37 FPS，第 60 秒和第 180 秒的进程常驻内存分别为 1575.8 和 1576.3 MiB。

#### 粒子渲染同步（2026-12-26）

Genesis 1.7.0 离屏渲染时，对一次更新至少 256 个实例、仅包含有限平移的粒子批次，直接写入连续的实例矩阵区间。包围盒由各轴的位移极值与原始几何包围盒计算。旋转、缩放、实例数不符等情况沿用 Genesis 更新逻辑。此优化在两种求解配置下均自动启用，首次使用需编译 Numba 函数。

在上述双装载机、单动态沙堆工况下固定使用 `--monolithic`。同进程按关闭、开启、开启、关闭粒子优化的顺序重建场景，每轮预热 20 步、计时 900 步，持续请求三路画面。各轮采集的两车 qpos 摘要相同。

| 粒子优化 | 相机主线程耗时/步 | 物理步频 | 主画面 FPS | 驾驶室 FPS | 雷达 FPS |
| --- | ---: | ---: | ---: | ---: | ---: |
| 关闭 | 5.95 ms | 46.11 Hz | 36.58 | 10.02 | 8.02 |
| 开启 | 4.82 ms | 49.41 Hz | 37.11 | 9.99 | 8.02 |

#### 相机调度与状态回读（2026-12-26）

Genesis 1.7.0 单环境离屏透视相机直接使用 CPU 上的变换矩阵，保留世界坐标偏移和视场角。活动车辆的位置、四元数和线速度合并回读。单次慢步跨过两个画面截止时间时，下一步即可按需生成新帧。延迟达到两个完整周期时重新计时，避免断开后重连时积压请求。

本机 RTX 4060、双装载机、交互模式、动态沙堆、整体式求解器。在本机回环地址启动独立服务，三个客户端分别持续读取 `/main.mjpg`、`/stream.mjpg` 和 `/radar.mjpg`。预热 100 步后按收到的完整 JPEG 计数，包含 HTTP 传输，不含浏览器解码与显示。

| 时间段 | 物理步频 | 主画面 FPS | 驾驶室 FPS | 雷达 FPS | 进程常驻内存 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 第 1 分钟 | 50.90 Hz | 39.35 | 9.98 | 7.97 | 1581.08 MiB |
| 第 2 分钟 | 52.24 Hz | 39.44 | 9.98 | 8.00 | 1579.79 MiB |

另在同一进程内按关闭、开启、开启、关闭上述三项改动的顺序重建场景，每轮预热 20 步、计时 900 步，三路持续请求，不含 HTTP。两轮平均物理步频从 49.01 Hz 提高至 50.39 Hz，主画面从 36.78 FPS 提高至 39.30 FPS，四轮车辆 qpos 采样摘要一致。采用默认求解器和双动态料堆单独验证相机矩阵时，8 个采样时刻的三路 JPEG 均逐字节一致。

#### 物理子步的 CUDA Graph 优化（2026-12-26）

在 Windows、CUDA 算力 8.9、Genesis 1.7.0、Quadrants 1.6.0 上，`interactive` 模式默认对 10 个固定计算内核启用额外的 CUDA Graph，包括刚体约束初始化、粒子与网格传递、网格更新等。此前出现内存增长的动态约束循环仍关闭图重放。其他环境保持原配置。服务与基准均可用 `--no-step-graphs` 关闭这项优化，基准日志与 `/api/telemetry` 中的 `step_graphs` 表示额外配置是否启用。进程启动前指定 `QD_GRAPH=0` 会禁用 Quadrants 的全部计算图。

本机 RTX 4060、双装载机、交互模式，三路持续请求。每组开关对照各启动独立进程，预热 20 步，随后三路开启和无订阅各 450 步。数据不含 HTTP。

| 工况 | 三路开启，优化前 → 后 | 无订阅，优化前 → 后 | 主画面 FPS，优化前 → 后 |
| --- | ---: | ---: | ---: |
| 整体式求解、单动态沙堆 | 50.26 → 58.96 Hz | 74.67 → 88.06 Hz | 39.32 → 39.83 |
| 默认求解、双动态料堆 | 37.53 → 41.85 Hz | 57.54 → 64.90 Hz | 36.28 → 38.13 |

在单动态沙堆、整体式求解配置下，另做了同一进程内的八轮测试。依次启用 0、1、3、10、10、3、1、0 个额外计算图内核，每轮重建场景，预热 20 步后计时 450 步。按内核数量分组，平均步频分别为 50.13、53.76、57.65、59.59 Hz。该进程首次和末次建场后的常驻内存分别为 1578 和 1772 MiB，反复建场的内存增长仍需排查。

```bash
python construction_site/benchmark_site.py --soil interactive --active-pile sand --monolithic --steps 450 --sample-state --sample-particles --no-step-graphs
python construction_site/benchmark_site.py --soil interactive --active-pile sand --monolithic --steps 450 --sample-state --sample-particles
```

`--sample-particles` 每 50 步回读所有 MPM 粒子的位置和速度，检查有限性并计算摘要，会增加回读开销。以上两种工况各自在开关优化前后的 18 次粒子采样摘要与 36 个车辆 qpos 采样摘要一致。比较时应固定求解器、车队、料堆和总步数。

同一台机器上，使用 `--soil interactive --active-pile sand --monolithic` 和额外计算图，启动独立回环 HTTP 服务，预热 100 步后让三个客户端连续接收完整 JPEG。每分钟物理步频为 62.12、62.95、60.82 Hz，三分钟平均 61.96 Hz，主画面约 39.97 FPS，驾驶室约 9.99 FPS，雷达约 8.00 FPS。物理步长仍为 1/60 秒，未锁定墙钟速度。固定场景进程常驻内存在第 60、180 秒分别为 1582.19、1582.24 MiB。较短的固定步数测试低于 60 Hz，不能保证每步都满足实时截止时间。

另用两个独立进程各建场 10 次，每次三路相机运行 30 步后等待编码完成并执行垃圾回收。第 1 至第 10 次建场间，关闭额外计算图时进程常驻内存增加 213.92 MiB，开启时增加 210.77 MiB。每次回收后通过弱引用检查，均只有当前 Scene 存活。该测试尚未确定增长来源。

#### 普通复位与车队重建（2026-12-26）

车队版本不变时，复位调用 `scene.reset()`，恢复车辆与土壤初态，清空控制缓存并恢复相机初始方向，再应用当前视角。车队版本变化、复位失败或物理异常仍完整建场。Genesis 1.7.0 的渲染器在同一引擎内复用函数签名匹配的五个 Numba 渲染函数，每次建场仍从新 OpenGL 上下文加载函数地址。

使用 Genesis 环境和 psutil 运行以下两组测试。脚本不启动 HTTP 服务，也不写入车队文件。第二条命令在内存中模拟车队版本变化，车队内容保持一致。

```bash
python construction_site/benchmark_resets.py --monolithic
python construction_site/benchmark_resets.py --monolithic --rebuild
```

本机 RTX 4060、两台装载机、交互模式、单动态沙堆。每组 10 轮，每轮 30 步，在第 1、10、30 步对比车辆 qpos、粒子位置和速度、三路 JPEG 摘要。两组中各轮均与各自首轮一致。延迟从发出复位请求计到场景就绪，共 9 次，不含首帧编码。内存按每轮结束后等待编码完成并执行垃圾回收后的进程常驻内存计算。

| 操作 | 延迟中位数 | 第 1 至第 10 轮常驻内存增量 |
| --- | ---: | ---: |
| 普通复位 | 2.13 ms | 小于 0.01 MiB |
| 完整重建 | 1463.06 ms | 126.73 MiB |

普通复位避免了反复建场的开销。频繁更换车队时仍有内存增长。按墙钟请求画面时，中间渲染步数可能不同，驾驶室和雷达画面不保证逐字节一致，因此脚本固定相机采样步数。

#### 车队切换时复用物理配置缓存

Genesis 1.7.0 完整重建场景时，在旧场景销毁前暂缓释放缓存，等新场景接管相同的配置和材料后再恢复释放。这样可以避免反复为相同配置编译物理内核。恢复操作也覆盖建场失败的情况。首次建场和普通复位不改变缓存策略。

用以下命令在内存中交替使用完整车队和移除末台车辆的车队，要求初始车队至少有两台车。基准始终驾驶第一台车，不修改车队文件。脚本按车队规模分别检查车辆、粒子与三路 JPEG 摘要，并分别报告常驻内存增量。

```bash
python construction_site/benchmark_resets.py --monolithic --alternate --runs 12
```

本机 RTX 4060、交互模式、动态沙堆、整体式求解器，每轮 30 步。以下两组分别启动独立进程，各进行 11 次切换，均保留上一轮的 Numba 渲染函数复用。关闭组仅跳过新增的物理配置缓存保留逻辑。

| 指标 | 关闭 | 开启 |
| --- | ---: | ---: |
| 切换耗时中位数 | 1455.99 ms | 650.19 ms |
| 双车常驻内存增量（第 1 到 11 轮） | 139.81 MiB | 20.82 MiB |
| 单车常驻内存增量（第 2 到 12 轮） | 128.42 MiB | 12.64 MiB |

同一车队版本号变化但内容不变时，使用上节的 10 轮 `--rebuild` 测试，开启后中位延迟为 666.82 ms，常驻内存增加 29.54 MiB。短测仍有增长，不能据此推断长时间反复切换的内存上限。

#### 料堆文件与内核复用

料堆 OBJ 文件缺失或内容不一致时才写入。对于上述 Windows、Genesis 1.7.0、Quadrants 1.6.0、算力 8.9 的组合，运行期间最多缓存 16 个三分量浮点或整数填充值，避免 Quadrants 按新向量对象重复编译相同内核。退出时还原原始填充函数。

用 `python construction_site/benchmark_resets.py --monolithic --alternate --runs 36` 复测。脚本在 Windows 上也报告进程句柄数和私有内存。额外在每次建场完成时采样，原先每轮增加 5 个矩阵填充内核版本，优化后 36 轮均保持 4 个版本。句柄数在第 2 轮为 626，第 36 轮为 621。每轮固定采样的车辆、粒子和三路 JPEG 摘要均与相同规模的首轮一致。

本次切换延迟中位数为 686.49 ms。常驻内存按车队规模分别增长 39.81 MiB（双车）和 27.91 MiB（单车）。本轮改动消除了测试中的重复编译和句柄累积，仍有其他内存增长。

#### 复用 OpenGL 函数原型

在 Windows 上，Genesis 1.7.0 的渲染器首次加载完整的 28 个 OpenGL 函数后，后续建场复用 ctypes 函数原型。每个上下文仍重新获取函数地址，缺少扩展时回退到 Genesis 加载器。这样避免了每次建场向 Numba 注册新类型和属性。

独立创建并销毁 81 个离屏窗口，从第 1 次到第 81 次，原实现的 Numba 类型注册表从 35 项增至 115 项，进程常驻内存增加 11.37 MiB。复用原型后注册表保持 35 项，常驻内存增加 1.34 MiB。

在上述交替切换基准中改用 `--runs 60`，分别使用原加载器与原型复用路径，各运行一个独立进程。两组均通过车辆、粒子和三路 JPEG 的轮间一致性检查。

| 指标 | 每次重新注册 | 复用原型 |
| --- | ---: | ---: |
| 重建延迟中位数 | 684.90 ms | 642.25 ms |
| 双车常驻内存增量 | 37.45 MiB | 42.38 MiB |
| 单车常驻内存增量 | 26.79 MiB | 33.66 MiB |

本次对照验证了注册表不再持续增长。完整仿真的常驻内存增量并未减少，单次对照也不足以确定长期延迟收益。

#### 建场数组的零拷贝视图

Genesis 1.7.0 和 Quadrants 1.6.0 下，一些渲染和错误状态数组缓存了通过 DLPack 共享存储的 PyTorch 视图。原先销毁场景后仍有数组持有这些视图，连续四次销毁后分别观察到 7、14、21、28 个残留数组。现在建场期间通过弱引用记录新增数组，场景销毁后仅解除 Genesis 注册的视图缓存及关联的重置回调。已有外部视图仍可持有底层存储。车辆模型元数据在同一次建场内按型号复用，生成的 MJCF 内容未变时保留文件。

运行 `python construction_site/benchmark_resets.py --monolithic --alternate --runs 60`。在上述配置下，基准会在场景销毁时打印 `cached_views`，表示跟踪到的数组中仍有缓存视图的数量。60 次销毁后该值都为 0，按车队规模核对的车辆、粒子和图像采样一致。重建延迟中位数 661.86 ms，双车和单车的常驻内存增量分别为 31.04 和 20.82 MiB。视图计数不覆盖其他原生分配，进程常驻内存仍有增长。

#### 双动态料堆的单步延迟

`benchmark_site.py` 跳过前 20 步预热，在相机调度结束时记录相邻两步的时间差。输出 `step_p50_ms`、`step_p95_ms`、`step_p99_ms` 和超过 60 Hz 单步预算（16.67 ms）的比例 `over_60Hz_pct`。统计包含控制、物理、状态回读和相机调度，启用采样时也包含采样开销。异步 JPEG 编码完成时间和 HTTP 传输延迟不在测量范围内。定时测试每 60 秒及结束时分别汇报当段分布。

固定步数测试会先模拟三个相机订阅者，再在同一条轨迹的后半段断开。要对比同一段铲装动作，请单独运行第二条命令，与第一条命令的前 450 步比较。

```powershell
python construction_site/benchmark_site.py --soil interactive --steps 450 --sample-state --sample-particles
python construction_site/benchmark_site.py --soil interactive --steps 450 --sample-state --sample-particles --physics-only
```

RTX 4060、默认求解器、双动态料堆、自动铲沙的本地单次测量如下。主视角在三路订阅时为 38.24 FPS。

| 前 450 步 | 步频 Hz | P50 ms | P95 ms | P99 ms | 超预算占比 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 三路订阅 | 42.81 | 21.28 | 37.63 | 41.63 | 90.9% |
| 全程无相机 | 61.80 | 13.57 | 29.52 | 31.46 | 21.8% |

测试时同一 GPU 上另有旧版工地服务在运行。临时手动暂停旧服务后，三路订阅复测为 51.95 Hz，主视角 40.06 FPS，P95 为 24.31 ms，P99 为 26.35 ms。两次 900 步的车辆和粒子采样摘要一致。该对照反映同卡负载的影响，不能归为求解器提速。做性能对比时请记录其他实例的运行状态。

#### 离屏彩色图像和粒子矩阵

Genesis 1.7.0 的离屏渲染器每次读取彩色帧都会新分配一块 Numba RGBA 缓冲区。对于完整的倒序 RGB 视图，Pillow 按 RGBX 格式引用底层分配并忽略第四通道，省去仿真线程逐通道打包的开销。原生 GUI、非匹配布局和雷达深度图仍先复制。粒子位姿上传使用 Numba 转置固定大小的 4×4 矩阵。

RTX 4060、交互模式、双动态料堆、默认求解器，旧服务在两次测试期间均临时暂停。按上面的三路订阅命令测量，优化前后各一次，均开启车辆及粒子采样。前 450 步相机平均耗时从 4.79 降至 4.01 ms/步，仿真步频从 51.93 升至 53.80 Hz，主视角从 39.93 到 40.05 FPS，单步 P95 从 24.58 降至 23.91 ms。两组完整 900 步的车辆和粒子采样摘要一致。单次对照不能确定每项改动的独立收益。

### 4. 连接远程工地服务器（可选）
工地部署到云服务器后，可直接通过 URL 参数让 GitHub Pages 展厅联动远程工地：
```text
https://wutao667.github.io/machinery-3d-sim-suite/?site=https://<your-site-host>&api=https://<your-api-host>
```
