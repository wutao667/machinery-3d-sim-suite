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

PIP_SNIPPET = """    <script async src="web_client.js"></script>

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

    <!-- Centered WAN Loading Progress Overlay (auto-hides once 3D canvas starts rendering) -->
    <div id="site-loading-hud" style="
      position: fixed; top: 50%; left: 50%; transform: translate(-50%, -50%);
      background: rgba(15, 23, 42, 0.92); border: 1px solid rgba(56, 189, 248, 0.45);
      border-radius: 14px; padding: 18px 26px; z-index: 9990; text-align: center;
      font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', 'PingFang SC', 'Microsoft YaHei', sans-serif;
      color: #e2e8f0; box-shadow: 0 12px 40px rgba(0, 0, 0, 0.65); backdrop-filter: blur(8px);
      pointer-events: none; min-width: 280px;
    ">
      <div style="font-size: 14px; font-weight: 700; color: #38bdf8;">正在加载 MuJoCo 3D 工地引擎...</div>
      <div id="site-loading-sub" style="font-size: 12px; color: #94a3b8; margin-top: 6px;">首次加载需下载 WebAssembly 与 3D 模型，请稍候</div>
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
      <span><b>W/S</b> 进退 &nbsp;|&nbsp; <b>A/D</b> 转向 &nbsp;|&nbsp; <b>↑/↓</b> 动臂 &nbsp;|&nbsp; <b>←/→</b> 铲斗 &nbsp;|&nbsp; <b>X</b> 急停 &nbsp;|&nbsp; <b>R</b> 复位</span>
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

        // Auto-hide centered loading overlay once SDL2/WebGL initializes canvas dimensions
        const loadHud = document.getElementById("site-loading-hud");
        const loadTimer = setInterval(() => {
          const c = document.getElementById("canvas");
          if (c && c.width > 300 && c.height > 150) {
            if (loadHud) loadHud.style.display = "none";
            clearInterval(loadTimer);
          }
        }, 400);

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
        const state = { w: false, s: false, a: false, d: false, up: false, down: false, left: false, right: false, stop: false };
        const keyMap = {
          KeyW: "w", KeyS: "s", KeyA: "a", KeyD: "d",
          ArrowUp: "up", ArrowDown: "down", ArrowLeft: "left", ArrowRight: "right",
          KeyI: "up", KeyK: "down", KeyJ: "left", KeyL: "right", KeyX: "stop",
        };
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
