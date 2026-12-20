"""Idempotent patcher for MuJoCo Studio WebViewer (`mujoco_studio_wasm/dist/index.html`).

Adds:
  1. Natural mouse wheel zoom inversion (scroll up = zoom in, scroll down = zoom out)
  2. Draggable Picture-in-Picture (PiP) Cab View camera window (cab / front / rear)
  3. Draggable Picture-in-Picture (PiP) Roof Forward Radar/LiDAR window (dual / BEV / range)
  4. Keyboard driving HUD & SDL2 key-conflict interceptor (W/S/A/D, Arrows, X, R)

Usage:
  python patch_webviewer_ui.py
"""

from __future__ import annotations

import pathlib
import mujoco_studio_wasm

WHEEL_MARKER = "// Invert mouse wheel zoom direction"
PIP_MARKER = "<!-- Draggable Picture-in-Picture (PiP) Cab Camera Window -->"

WHEEL_SNIPPET = """      // Invert mouse wheel zoom direction (scroll up = zoom in, scroll down = zoom out).
      window.addEventListener(
        "wheel",
        (e) => {
          if (e.__invertedWheel) return;
          e.preventDefault();
          e.stopImmediatePropagation();
          const synthetic = new WheelEvent("wheel", {
            deltaX: e.deltaX,
            deltaY: -e.deltaY,
            deltaZ: e.deltaZ,
            deltaMode: e.deltaMode,
            clientX: e.clientX,
            clientY: e.clientY,
            screenX: e.screenX,
            screenY: e.screenY,
            ctrlKey: e.ctrlKey,
            shiftKey: e.shiftKey,
            altKey: e.altKey,
            metaKey: e.metaKey,
            bubbles: true,
            cancelable: true,
          });
          synthetic.__invertedWheel = true;
          e.target.dispatchEvent(synthetic);
        },
        { capture: true, passive: false },
      );

      // Clipboard paste: stop Ctrl+V / Cmd+V before SDL2 so the browser fires"""

PIP_SNIPPET = """    <!-- Real-time Resource Download Progress Tracker (hooks before async web_client.js) -->
    <div id="site-loading-hud" style="
      position: fixed; top: 50%; left: 50%; transform: translate(-50%, -50%);
      background: rgba(13, 19, 32, 0.94); border: 1px solid rgba(56, 189, 248, 0.50);
      border-radius: 16px; padding: 20px 26px; z-index: 9995; text-align: left;
      font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', 'PingFang SC', 'Microsoft YaHei', sans-serif;
      color: #e2e8f0; box-shadow: 0 16px 48px rgba(0, 0, 0, 0.72); backdrop-filter: blur(10px);
      pointer-events: none; width: min(360px, 88vw); transition: opacity 0.35s ease;
    ">
      <div style="display:flex; justify-content:space-between; align-items:baseline; margin-bottom:10px;">
        <span style="font-size: 14px; font-weight: 700; color: #f8fafc;">正在加载 MuJoCo 3D 工地</span>
        <span id="site-loading-pct" style="font-size: 15px; font-weight: 800; color: #38bdf8; font-variant-numeric: tabular-nums;">5%</span>
      </div>
      <div style="width:100%; height:8px; background:rgba(148,163,184,0.18); border-radius:999px; overflow:hidden;">
        <div id="site-loading-bar" style="
          width: 5%; height: 100%; border-radius: 999px;
          background: linear-gradient(90deg, #0284c7, #38bdf8, #f59e0b);
          transition: width 0.22s ease-out;
        "></div>
      </div>
      <div id="site-loading-sub" style="font-size: 12px; color: #94a3b8; margin-top: 9px;">① 正在下载 WebAssembly 渲染引擎...</div>
    </div>
    <script>
      (function () {
        // 1. Cap HiDPI devicePixelRatio at 1.25 to prevent 2.5K/4K integrated GPU WebGL2 VRAM exhaustion on reload
        try {
          const origDpr = window.devicePixelRatio || 1;
          if (origDpr > 1.25) {
            Object.defineProperty(window, "devicePixelRatio", {
              get: () => 1.25,
              configurable: true,
            });
          }
        } catch (_) {}

        const hud = document.getElementById("site-loading-hud");
        const bar = document.getElementById("site-loading-bar");
        const pctEl = document.getElementById("site-loading-pct");
        const subEl = document.getElementById("site-loading-sub");

        function showWebglAlert(title, detail) {
          if (!hud) return;
          hud.style.display = "block";
          hud.style.opacity = "1";
          hud.style.pointerEvents = "auto";
          hud.style.borderColor = "rgba(248, 113, 113, 0.7)";
          hud.innerHTML =
            '<div style="font-size:14px;font-weight:700;color:#f87171;margin-bottom:8px;">' + title + '</div>' +
            '<div style="font-size:12px;color:#cbd5e1;line-height:1.55;margin-bottom:12px;">' + detail + '</div>' +
            '<button onclick="location.reload()" style="background:#0284c7;color:#fff;border:none;border-radius:8px;padding:6px 14px;font-size:12px;font-weight:700;cursor:pointer;">重新加载页面</button>';
        }

        // 2. Pre-flight WebGL2 availability check + runtime webglcontextlost listener
        try {
          const probe = document.createElement("canvas");
          const gl2 = probe.getContext("webgl2");
          if (!gl2) {
            showWebglAlert(
              "当前浏览器已禁用或临时锁定 WebGL2",
              "3D 物理画布需要 WebGL2 支持。请彻底退出并重启浏览器（任务栏后台进程一并退出），或在 chrome://settings/system 中开启「使用图形加速功能」后重试。"
            );
            return;
          }
          gl2.getExtension("WEBGL_lose_context")?.loseContext();
        } catch (_) {}

        const mainCanvas = document.getElementById("canvas");
        if (mainCanvas) {
          mainCanvas.addEventListener("webglcontextlost", () => {
            showWebglAlert(
              "GPU 3D 渲染上下文已断开 (WebGL Context Lost)",
              "显卡驱动或浏览器回收了当前 WebGL2 上下文。点击下方按钮刷新恢复，如仍黑屏请彻底重启浏览器。"
            );
          }, false);
        }

        let progress = 5;
        let wasmDone = false;
        let assetsDone = 0;
        const ASSETS_TOTAL = 29;
        let modelStarted = false;
        let modelChunksDone = 0;
        let modelInflight = 0;
        let sceneParsed = false;
        let finished = false;
        const tStart = Date.now();

        function setProgress(val, text) {
          if (finished) return;
          if (val > progress) progress = Math.min(99, val);
          bar.style.width = Math.round(progress) + "%";
          pctEl.textContent = Math.round(progress) + "%";
          if (text) subEl.textContent = text;
        }

        function finishLoading() {
          if (finished) return;
          finished = true;
          bar.style.width = "100%";
          pctEl.textContent = "100%";
          subEl.textContent = "3D 场景渲染就绪，正在进入工地...";
          // Wait 2 animation frames so the first WebGL2 3D frame is painted before fading out!
          requestAnimationFrame(() => requestAnimationFrame(() => {
            if (hud) {
              hud.style.opacity = "0";
              setTimeout(() => { hud.style.display = "none"; }, 320);
            }
          }));
        }

        // Exact completion signal from MuJoCo WebViewer once BOTH /model download AND parseModelBuffer finish!
        const origLog = console.log.bind(console);
        console.log = function (...args) {
          origLog(...args);
          if (!finished && args.length > 0 && typeof args[0] === "string") {
            const msg = args[0];
            if (msg.startsWith("[model] downloaded") || msg.startsWith("[model] cache hit")) {
              sceneParsed = true;
              finishLoading();
            }
          }
        };

        // Smooth creeping progress during large downloads (WASM & /model chunks)
        const creepTimer = setInterval(() => {
          if (finished) { clearInterval(creepTimer); return; }
          if (!wasmDone && progress < 32) {
            setProgress(progress + 1.0);
          } else if (modelStarted && !sceneParsed && progress < 92) {
            setProgress(progress + 0.9);
          }
          // Ultimate safety fallback (45s max) so HUD can never stay stuck if console format changes
          if (Date.now() - tStart > 45000 && wasmDone && modelStarted && modelInflight === 0) {
            finishLoading();
            clearInterval(creepTimer);
          }
        }, 400);

        // Transparent fetch observer (never alters or consumes response streams!)
        const origFetch = window.fetch.bind(window);
        window.fetch = function (input, init) {
          const url = typeof input === "string" ? input : (input && input.url) || "";
          const isModelReq = url.includes("/model");
          if (url.includes("web_client.wasm")) {
            setProgress(10, "① 正在下载 WebAssembly 渲染引擎...");
          } else if (isModelReq) {
            modelStarted = true;
            modelInflight++;
            setProgress(Math.max(66, progress), "③ 正在下载 3D 工地与机械模型数据包...");
          }
          const p = origFetch(input, init);
          p.then((resp) => {
            if (url.includes("web_client.wasm")) {
              wasmDone = true;
              setProgress(35, "② 正在加载渲染着色器与材质 (0 / " + ASSETS_TOTAL + ")...");
            } else if (url.includes("assets/")) {
              wasmDone = true;
              assetsDone = Math.min(ASSETS_TOTAL, assetsDone + 1);
              const pVal = 35 + (assetsDone / ASSETS_TOTAL) * 28;
              setProgress(pVal, "② 正在加载渲染着色器与材质 (" + assetsDone + " / " + ASSETS_TOTAL + ")...");
            } else if (isModelReq) {
              modelInflight = Math.max(0, modelInflight - 1);
              modelChunksDone++;
              const mPct = Math.min(93, 66 + modelChunksDone * 7);
              if (modelInflight === 0) {
                setProgress(95, "④ 模型下载完成，正在解析 3D 网格与上传显卡...");
              } else {
                setProgress(mPct, "③ 正在下载 3D 工地与机械模型 (已完成 " + modelChunksDone + " 块)...");
              }
            }
          }).catch(() => {
            if (isModelReq) modelInflight = Math.max(0, modelInflight - 1);
          });
          return p;
        };
      })();
    </script>

    <script async src="web_client.js"></script>

    <!-- Draggable Picture-in-Picture (PiP) Cab Camera Window -->
    <div id="cab-pip" style="
      position: fixed; top: 86px; right: 18px; width: 384px;
      background: rgba(24, 26, 32, 0.90); border: 1px solid rgba(255, 255, 255, 0.18);
      border-radius: 8px; box-shadow: 0 8px 28px rgba(0, 0, 0, 0.55); overflow: hidden;
      z-index: 9999; font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
      color: #eef1f6; backdrop-filter: blur(6px);
    ">
      <div id="cab-pip-header" style="
        display: flex; align-items: center; justify-content: space-between;
        padding: 6px 10px; background: rgba(38, 42, 52, 0.95); cursor: move;
        font-size: 12px; font-weight: 600; border-bottom: 1px solid rgba(255, 255, 255, 0.10);
      ">
        <span>驾驶室视角 (Cab View)</span>
        <div style="display: flex; gap: 4px; align-items: center;">
          <button data-cam="cab_driver" class="cab-cam-btn" style="background:#3b82f6;color:#fff;border:none;border-radius:4px;padding:2px 6px;font-size:11px;cursor:pointer;">驾驶室</button>
          <button data-cam="front_rgb" class="cab-cam-btn" style="background:#374151;color:#d1d5db;border:none;border-radius:4px;padding:2px 6px;font-size:11px;cursor:pointer;">车顶前视</button>
          <button data-cam="rear_rgb" class="cab-cam-btn" style="background:#374151;color:#d1d5db;border:none;border-radius:4px;padding:2px 6px;font-size:11px;cursor:pointer;">车尾倒车</button>
          <button id="cab-pip-toggle" title="折叠/展开" style="background:transparent;color:#d1d5db;border:1px solid rgba(255,255,255,0.2);border-radius:4px;padding:1px 6px;font-size:11px;cursor:pointer;">—</button>
        </div>
      </div>
      <div id="cab-pip-body" style="width: 384px; height: 240px; background: #111318; position: relative;">
        <img id="cab-pip-img" src="" alt="Cab Camera"
             style="width: 100%; height: 100%; object-fit: cover; display: block;" />
      </div>
    </div>

    <!-- Draggable Picture-in-Picture (PiP) Roof Forward Radar / LiDAR Window -->
    <div id="radar-pip" style="
      position: fixed; top: 374px; right: 18px; width: 384px;
      background: rgba(10, 16, 24, 0.92); border: 1px solid rgba(56, 189, 248, 0.35);
      border-radius: 8px; box-shadow: 0 8px 28px rgba(0, 0, 0, 0.60); overflow: hidden;
      z-index: 9998; font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
      color: #e0f2fe; backdrop-filter: blur(6px);
    ">
      <div id="radar-pip-header" style="
        display: flex; align-items: center; justify-content: space-between;
        padding: 6px 10px; background: rgba(14, 28, 42, 0.96); cursor: move;
        font-size: 12px; font-weight: 600; border-bottom: 1px solid rgba(56, 189, 248, 0.22);
      ">
        <span>车顶前向雷达 (Roof Radar/LiDAR)</span>
        <div style="display: flex; gap: 4px; align-items: center;">
          <button data-view="dual" class="radar-view-btn" style="background:#0284c7;color:#fff;border:none;border-radius:4px;padding:2px 6px;font-size:11px;cursor:pointer;">双视图</button>
          <button data-view="bev" class="radar-view-btn" style="background:#1e293b;color:#cbd5e1;border:none;border-radius:4px;padding:2px 6px;font-size:11px;cursor:pointer;">俯视BEV</button>
          <button data-view="range" class="radar-view-btn" style="background:#1e293b;color:#cbd5e1;border:none;border-radius:4px;padding:2px 6px;font-size:11px;cursor:pointer;">前向点云</button>
          <button id="radar-pip-toggle" title="折叠/展开" style="background:transparent;color:#cbd5e1;border:1px solid rgba(255,255,255,0.2);border-radius:4px;padding:1px 6px;font-size:11px;cursor:pointer;">—</button>
        </div>
      </div>
      <div id="radar-pip-body" style="width: 384px; height: 240px; background: #060d14; position: relative;">
        <img id="radar-pip-img" src="" alt="Roof Radar"
             style="width: 100%; height: 100%; object-fit: cover; display: block;" />
      </div>
    </div>

    <!-- Keyboard Driving HUD & Key Interceptor -->
    <div id="kb-drive-hud" style="
      position: fixed; bottom: 34px; left: 50%; transform: translateX(-50%);
      background: rgba(15, 23, 42, 0.88); border: 1px solid rgba(59, 130, 246, 0.45);
      border-radius: 999px; padding: 5px 14px; z-index: 9999;
      font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
      font-size: 12px; color: #e2e8f0; display: flex; align-items: center; gap: 10px;
      box-shadow: 0 4px 16px rgba(0, 0, 0, 0.45); backdrop-filter: blur(6px);
    ">
      <button id="kb-drive-toggle" style="
        background: #22c55e; color: #052e16; border: none; border-radius: 999px;
        padding: 2px 10px; font-size: 11px; font-weight: 700; cursor: pointer;
      ">键盘驾驶: 开</button>
      <span id="kb-drive-hint"><b>W/S</b> 进退 &nbsp;|&nbsp; <b>A/D</b> 转向 &nbsp;|&nbsp; <b>↑/↓</b> 动臂 &nbsp;|&nbsp; <b>←/→</b> 铲斗 &nbsp;|&nbsp; <b>X</b> 急停 &nbsp;|&nbsp; <b>R</b> 复位</span>
    </div>
    <script>
      (function () {
        function wirePip(pipId, headerId, bodyId, toggleId) {
          const pip = document.getElementById(pipId);
          const header = document.getElementById(headerId);
          const body = document.getElementById(bodyId);
          const toggleBtn = document.getElementById(toggleId);
          ["mousedown", "pointerdown", "wheel", "touchstart"].forEach((evt) => {
            pip.addEventListener(evt, (e) => e.stopPropagation());
          });
          let collapsed = false;
          toggleBtn.addEventListener("click", (e) => {
            e.stopPropagation();
            collapsed = !collapsed;
            body.style.display = collapsed ? "none" : "block";
            toggleBtn.textContent = collapsed ? "+" : "—";
          });
          let dragging = false, sx = 0, sy = 0, ol = 0, ot = 0;
          header.addEventListener("mousedown", (e) => {
            if (e.target.tagName === "BUTTON") return;
            dragging = true;
            const r = pip.getBoundingClientRect();
            pip.style.right = "auto"; pip.style.left = r.left + "px"; pip.style.top = r.top + "px";
            sx = e.clientX; sy = e.clientY; ol = r.left; ot = r.top;
            e.preventDefault();
          });
          window.addEventListener("mousemove", (e) => {
            if (!dragging) return;
            pip.style.left = Math.max(0, ol + (e.clientX - sx)) + "px";
            pip.style.top = Math.max(0, ot + (e.clientY - sy)) + "px";
          });
          window.addEventListener("mouseup", () => { dragging = false; });
        }
        wirePip("cab-pip", "cab-pip-header", "cab-pip-body", "cab-pip-toggle");
        wirePip("radar-pip", "radar-pip-header", "radar-pip-body", "radar-pip-toggle");

        const IS_LOCAL_HOST = ["localhost", "127.0.0.1"].includes(window.location.hostname);
        const API_BASE = IS_LOCAL_HOST ? "http://127.0.0.1:8082" : window.location.origin;

        const cabImg = document.getElementById("cab-pip-img");
        const cabBody = document.getElementById("cab-pip-body");
        const cabToggle = document.getElementById("cab-pip-toggle");
        const radarImg = document.getElementById("radar-pip-img");
        const radarBody = document.getElementById("radar-pip-body");
        const radarToggle = document.getElementById("radar-pip-toggle");
        let curCabCam = "cab_driver";
        let curRadarView = "dual";

        function setCabStream(on) {
          cabImg.src = on ? (API_BASE + "/stream.mjpg?cam=" + encodeURIComponent(curCabCam) + "&t=" + Date.now()) : "";
        }
        function setRadarStream(on) {
          radarImg.src = on ? (API_BASE + "/radar.mjpg?view=" + encodeURIComponent(curRadarView) + "&t=" + Date.now()) : "";
        }

        // On remote WAN, keep PiP streams collapsed during initial load so 100% bandwidth goes to WASM + 3D model!
        if (IS_LOCAL_HOST) {
          setCabStream(true);
          setRadarStream(true);
        } else {
          cabBody.style.display = "none";
          cabToggle.textContent = "+";
          radarBody.style.display = "none";
          radarToggle.textContent = "+";
        }

        cabToggle.addEventListener("click", () => {
          setCabStream(cabBody.style.display !== "none");
        });
        radarToggle.addEventListener("click", () => {
          setRadarStream(radarBody.style.display !== "none");
        });

        const cabBtns = document.querySelectorAll(".cab-cam-btn");
        cabBtns.forEach((btn) => btn.addEventListener("click", (e) => {
          e.stopPropagation();
          curCabCam = btn.dataset.cam;
          cabBody.style.display = "block";
          cabToggle.textContent = "—";
          setCabStream(true);
          cabBtns.forEach((b) => { b.style.background = b === btn ? "#3b82f6" : "#374151"; b.style.color = b === btn ? "#fff" : "#d1d5db"; });
        }));

        const radarBtns = document.querySelectorAll(".radar-view-btn");
        radarBtns.forEach((btn) => btn.addEventListener("click", (e) => {
          e.stopPropagation();
          curRadarView = btn.dataset.view;
          radarBody.style.display = "block";
          radarToggle.textContent = "—";
          setRadarStream(true);
          radarBtns.forEach((b) => { b.style.background = b === btn ? "#0284c7" : "#1e293b"; b.style.color = b === btn ? "#fff" : "#cbd5e1"; });
        }));

        const hud = document.getElementById("kb-drive-hud");
        const kbBtn = document.getElementById("kb-drive-toggle");
        let enabled = true;
        const state = { w: false, s: false, a: false, d: false, up: false, down: false, left: false, right: false, t: false, g: false, f: false, h: false, q: false, e: false, stop: false };
        const keyMap = {
          KeyW: "w", KeyS: "s", KeyA: "a", KeyD: "d",
          ArrowUp: "up", ArrowDown: "down", ArrowLeft: "left", ArrowRight: "right",
          KeyI: "up", KeyK: "down", KeyJ: "left", KeyL: "right",
          KeyT: "t", KeyG: "g", KeyF: "f", KeyH: "h", KeyQ: "q", KeyE: "e",
          KeyX: "stop",
        };
        const hintEl = document.getElementById("kb-drive-hint");
        async function syncKbHint() {
          try {
            const r = await fetch(API_BASE + "/api/fleet");
            const fl = await r.json();
            const m = (fl.machines || [])[fl.active_index || 0];
            if (hintEl && m && (m.model_id === "sunward_swe215erc" || m.model_id === "doosan_dx60e")) {
              hintEl.innerHTML = '<b>左手(ISO): W/S</b> 小臂伸收 &nbsp;<b>A/D</b> 回转 &nbsp;|&nbsp; <b>右手: ↑/↓</b> 大臂落抬 &nbsp;<b>←/→</b> 挖斗收翻 &nbsp;|&nbsp; <b>履带: T/G</b> 进退 <b>F/H</b> 转向 &nbsp;|&nbsp; <b>R</b> 复位';
            } else if (hintEl) {
              hintEl.innerHTML = '<b>W/S</b> 进退 &nbsp;|&nbsp; <b>A/D</b> 转向 &nbsp;|&nbsp; <b>↑/↓</b> 动臂 &nbsp;|&nbsp; <b>←/→</b> 铲斗 &nbsp;|&nbsp; <b>X</b> 急停 &nbsp;|&nbsp; <b>R</b> 复位';
            }
          } catch (_) {}
        }
        syncKbHint();
        setInterval(syncKbHint, 2000);
        function pushState(resetFlag) {
          const payload = Object.assign({}, state, { reset: !!resetFlag });
          fetch(API_BASE + "/keys", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(payload),
          }).catch(() => {});
        }
        hud.addEventListener("mousedown", (e) => e.stopPropagation());
        kbBtn.addEventListener("click", (e) => {
          e.stopPropagation();
          enabled = !enabled;
          kbBtn.textContent = enabled ? "键盘驾驶: 开" : "键盘驾驶: 关";
          kbBtn.style.background = enabled ? "#22c55e" : "#475569";
          kbBtn.style.color = enabled ? "#052e16" : "#e2e8f0";
          if (!enabled) { Object.keys(state).forEach((k) => state[k] = false); pushState(false); }
        });
        window.addEventListener("keydown", (e) => {
          if (!enabled || e.ctrlKey || e.metaKey || e.altKey) return;
          if (e.code === "KeyR") { e.preventDefault(); e.stopImmediatePropagation(); if (!e.repeat) pushState(true); return; }
          const k = keyMap[e.code]; if (!k) return;
          e.preventDefault(); e.stopImmediatePropagation();
          if (!state[k]) { state[k] = true; pushState(false); }
        }, true);
        window.addEventListener("keyup", (e) => {
          if (!enabled) return;
          const k = keyMap[e.code]; if (!k) return;
          e.preventDefault(); e.stopImmediatePropagation();
          if (state[k]) { state[k] = false; pushState(false); }
        }, true);
        window.addEventListener("blur", () => {
          let changed = false;
          Object.keys(state).forEach((k) => { if (state[k]) { state[k] = false; changed = true; } });
          if (changed) pushState(false);
        });
      })();
    </script>
  </body>"""


def main() -> None:
  idx = pathlib.Path(mujoco_studio_wasm.__file__).parent / "dist" / "index.html"
  html = idx.read_text(encoding="utf-8")
  changed = False

  if WHEEL_MARKER not in html:
    target = "      // Clipboard paste: stop Ctrl+V / Cmd+V before SDL2 so the browser fires"
    if target in html:
      html = html.replace(target, WHEEL_SNIPPET, 1)
      changed = True

  if PIP_MARKER not in html:
    target = '    <script async src="web_client.js"></script>\n  </body>'
    if target in html:
      html = html.replace(target, PIP_SNIPPET, 1)
      changed = True

  if changed:
    idx.write_text(html, encoding="utf-8")
    print(f"Patched MuJoCo Studio WebViewer UI: {idx}")
  else:
    print(f"Already patched: {idx}")


if __name__ == "__main__":
  main()
