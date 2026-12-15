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

### 1. 安装依赖（Python 3.10+）
```bash
pip install -r construction_site/requirements.txt
```

### 2. 应用 WebViewer 增强 UI 补丁（首次部署运行一次）
```bash
python construction_site/patch_webviewer_ui.py
python construction_site/patch_site_bridge_ui.py
```

### 3. 启动 3D 展厅（端口 `8090`）与 MuJoCo 多机工地（端口 `8081` + API `8082`）
```bash
# 终端 1：启动本地 3D 展厅
python docs/serve_gallery.py

# 终端 2：启动 MuJoCo 多机工地（服务器部署时可加环境变量 SITE_HOST=0.0.0.0）
python <path-to-studiod.py> --workspace_dir=./construction_site --trust_workspace_plugins
```

### 4. 连接远程工地服务器（可选）
工地部署到云服务器后，可直接通过 URL 参数让 GitHub Pages 展厅联动远程工地：
```text
https://wutao667.github.io/machinery-3d-sim-suite/?site=https://<your-site-host>&api=https://<your-api-host>
```
