"""Idempotent patcher adding the Construction Site <-> 3D Gallery Bridge UI to MuJoCo WebViewer.

Injects:
  1. Top-center Construction Site Fleet Toolbar:
     - '+ 从展厅添加机械' button -> opens instant native Gallery Picker Modal (loaded live from /api/catalog)
     - '← 3D 展厅' button -> jump to http://127.0.0.1:8090/
     - Deployed Fleet Pills -> click to switch active driving + Cab/Radar camera, or '×' to remove
  2. Native Gallery Picker Modal (zero WebGL conflict with MuJoCo WASM canvas!)
"""

from __future__ import annotations

import pathlib
import re
import mujoco_studio_wasm

START_MARKER = "<!-- SITE_GALLERY_BRIDGE_START -->"
END_MARKER = "<!-- SITE_GALLERY_BRIDGE_END -->"

BRIDGE_SNIPPET = f"""{START_MARKER}
    <!-- Construction Site <-> 3D Machinery Gallery Bridge Bar -->
    <div id="site-fleet-bar" style="
      position: fixed; top: 10px; left: 50%; transform: translateX(-50%);
      background: rgba(13, 19, 32, 0.92); border: 1px solid rgba(56, 189, 248, 0.42);
      border-radius: 999px; padding: 5px 12px; z-index: 10000;
      font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', 'PingFang SC', 'Microsoft YaHei', sans-serif;
      font-size: 12px; color: #e2e8f0; display: flex; align-items: center; gap: 8px;
      box-shadow: 0 6px 24px rgba(0, 0, 0, 0.55); backdrop-filter: blur(8px);
      max-width: 92vw; flex-wrap: wrap;
    ">
      <button id="btn-open-gallery-picker" style="
        background: linear-gradient(135deg, #f59e0b, #ea580c); color: #fff; border: none;
        border-radius: 999px; padding: 4px 12px; font-size: 12px; font-weight: 700;
        cursor: pointer; white-space: nowrap; box-shadow: 0 2px 10px rgba(234, 88, 12, 0.4);
      ">+ 从展厅添加机械</button>
      <button id="btn-back-gallery" style="
        background: #1e293b; color: #cbd5e1; border: 1px solid rgba(148, 163, 184, 0.3);
        border-radius: 999px; padding: 4px 10px; font-size: 11px; font-weight: 600;
        cursor: pointer; white-space: nowrap;
      ">← 3D 展厅</button>
      <span style="color: rgba(148,163,184,0.45);">|</span>
      <span style="color: #94a3b8; font-size: 11px; white-space: nowrap;">在场设备:</span>
      <div id="site-fleet-pills" style="display: flex; align-items: center; gap: 6px; flex-wrap: wrap;"></div>
    </div>

    <!-- Native Gallery Picker Modal (Zero WebGL conflict, instant catalog sync) -->
    <div id="gallery-picker-modal" style="
      display: none; position: fixed; inset: 0; background: rgba(5, 9, 17, 0.80);
      z-index: 10050; align-items: center; justify-content: center; padding: 20px;
      backdrop-filter: blur(5px);
      font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', 'PingFang SC', 'Microsoft YaHei', sans-serif;
    ">
      <div style="
        width: min(920px, 92vw); max-height: 84vh;
        background: #0f1522; border: 1px solid rgba(56, 189, 248, 0.45);
        border-radius: 16px; overflow: hidden; display: flex; flex-direction: column;
        box-shadow: 0 24px 70px rgba(0, 0, 0, 0.80); color: #e2e8f0;
      ">
        <div style="
          display: flex; align-items: center; justify-content: space-between; gap: 12px;
          padding: 14px 18px; background: #141c2c; border-bottom: 1px solid rgba(148,163,184,0.16);
        ">
          <div>
            <div style="font-size: 15px; font-weight: 700; color: #f8fafc;">从 3D 机械展厅选取设备添加到当前工地</div>
            <div style="font-size: 12px; color: #94a3b8; margin-top: 2px;">点击任意设备即可立即投放到工地空位，支持多台机械同场协同仿真</div>
          </div>
          <div style="display: flex; gap: 8px; align-items: center;">
            <a id="link-full-gallery" href="https://wutao667.github.io/machinery-3d-sim-suite/" target="_blank" style="
              background: #1e293b; color: #38bdf8; border: 1px solid rgba(56,189,248,0.35);
              border-radius: 8px; padding: 5px 11px; font-size: 12px; font-weight: 600;
              text-decoration: none;
            ">打开完整 3D 展厅 ↗</a>
            <button id="btn-close-gallery-picker" style="
              background: #1e293b; color: #f8fafc; border: 1px solid rgba(148,163,184,0.3);
              border-radius: 8px; padding: 5px 12px; font-size: 12px; cursor: pointer;
            ">关闭 (ESC)</button>
          </div>
        </div>
        <div style="
          display: flex; align-items: center; gap: 8px; padding: 12px 18px;
          background: #111827; border-bottom: 1px solid rgba(148,163,184,0.12); flex-wrap: wrap;
        ">
          <input id="picker-search" type="text" placeholder="搜索型号、品牌或类别..." style="
            background: #0b0f17; color: #f8fafc; border: 1px solid rgba(148,163,184,0.25);
            border-radius: 8px; padding: 6px 12px; font-size: 12px; width: 220px; outline: none;
          " />
          <div id="picker-cats" style="display: flex; gap: 6px; flex-wrap: wrap;"></div>
        </div>
        <div id="picker-grid" style="
          padding: 16px 18px; overflow-y: auto;
          display: grid; grid-template-columns: repeat(auto-fill, minmax(380px, 1fr)); gap: 14px;
        "></div>
      </div>
    </div>

    <script>
      (function () {{
        const IS_LOCAL = ["localhost", "127.0.0.1"].includes(window.location.hostname);
        const SITE_API = IS_LOCAL ? "http://127.0.0.1:8082" : window.location.origin;
        const GALLERY_URL = IS_LOCAL ? "http://127.0.0.1:8090/" : "https://wutao667.github.io/machinery-3d-sim-suite/";
        const fullGalleryLink = document.getElementById("link-full-gallery");
        if (fullGalleryLink) fullGalleryLink.href = GALLERY_URL;
        const fleetBar = document.getElementById("site-fleet-bar");
        const pillsEl = document.getElementById("site-fleet-pills");
        const modal = document.getElementById("gallery-picker-modal");
        const pickerGrid = document.getElementById("picker-grid");
        const pickerCats = document.getElementById("picker-cats");
        const pickerSearch = document.getElementById("picker-search");

        let catalogModels = [];
        let pickerCat = "全部";

        // Block mouse/wheel/key propagation to MuJoCo SDL2 canvas
        ["mousedown", "pointerdown", "wheel", "touchstart"].forEach((evt) => {{
          fleetBar.addEventListener(evt, (e) => e.stopPropagation());
          modal.addEventListener(evt, (e) => e.stopPropagation());
        }});
        ["keydown", "keyup"].forEach((evt) => {{
          modal.addEventListener(evt, (e) => {{
            if (e.key !== "Escape") e.stopPropagation();
          }});
        }});

        async function loadCatalogAndRender() {{
          try {{
            const resp = await fetch(SITE_API + "/api/catalog");
            const data = await resp.json();
            catalogModels = data.models || [];
            renderPickerCats();
            renderPickerCards();
          }} catch (err) {{
            pickerGrid.innerHTML = `<div style="color:#f87171;padding:12px;">无法读取展厅目录: ${{err.message}}</div>`;
          }}
        }}

        function renderPickerCats() {{
          const cats = ["全部", ...new Set(catalogModels.map((m) => m.category))];
          pickerCats.innerHTML = "";
          cats.forEach((c) => {{
            const b = document.createElement("button");
            b.textContent = c;
            const act = c === pickerCat;
            b.style.cssText = act
              ? "background:#38bdf8;color:#082f49;border:none;border-radius:999px;padding:4px 11px;font-size:12px;font-weight:700;cursor:pointer;"
              : "background:#1e293b;color:#cbd5e1;border:1px solid rgba(148,163,184,0.25);border-radius:999px;padding:4px 11px;font-size:12px;cursor:pointer;";
            b.onclick = () => {{ pickerCat = c; renderPickerCats(); renderPickerCards(); }};
            pickerCats.appendChild(b);
          }});
        }}

        function renderPickerCards() {{
          const q = (pickerSearch.value || "").trim().toLowerCase();
          const list = catalogModels.filter((m) => {{
            const catOk = pickerCat === "全部" || m.category === pickerCat;
            const hay = `${{m.name}} ${{m.subtitle}} ${{m.brand}} ${{m.category}} ${{(m.tags || []).join(" ")}}`.toLowerCase();
            return catOk && (!q || hay.includes(q));
          }});
          pickerGrid.innerHTML = "";
          list.forEach((m) => {{
            const card = document.createElement("div");
            card.style.cssText = "background:#151e30;border:1px solid rgba(148,163,184,0.20);border-radius:12px;padding:14px 16px;display:flex;flex-direction:column;gap:10px;";
            const specsHtml = Object.entries(m.specs || {{}}).slice(0, 4).map(([k, v]) =>
              `<div style="background:#0c1220;border:1px solid rgba(148,163,184,0.12);border-radius:7px;padding:5px 8px;">
                <div style="font-size:10px;color:#94a3b8;">${{k}}</div>
                <div style="font-size:12px;font-weight:600;color:#f1f5f9;margin-top:1px;">${{v}}</div>
              </div>`
            ).join("");
            const tagsHtml = (m.tags || []).slice(0, 5).map((t) =>
              `<span style="font-size:11px;background:rgba(148,163,184,0.14);color:#cbd5e1;padding:2px 7px;border-radius:4px;">${{t}}</span>`
            ).join("");
            card.innerHTML = `
              <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:8px;">
                <div>
                  <span style="font-size:11px;font-weight:700;color:#38bdf8;">${{m.brand}} · ${{m.category}}</span>
                  <div style="font-size:16px;font-weight:700;color:#f8fafc;margin-top:2px;">${{m.name}}</div>
                  <div style="font-size:12px;color:#94a3b8;">${{m.subtitle}}</div>
                </div>
                <span style="font-size:11px;color:#cbd5e1;background:#0b1220;border:1px solid rgba(148,163,184,0.2);padding:3px 8px;border-radius:999px;white-space:nowrap;">
                  ${{(m.stats?.triangles || 0).toLocaleString()}} tris
                </span>
              </div>
              <div style="display:grid;grid-template-columns:1fr 1fr;gap:6px;">${{specsHtml}}</div>
              <div style="display:flex;flex-wrap:wrap;gap:5px;">${{tagsHtml}}</div>
              <div style="display:flex;gap:8px;margin-top:auto;padding-top:6px;">
                <button class="pk-add-btn" style="
                  flex:1;background:linear-gradient(135deg,#0284c7,#2563eb);color:#fff;border:none;
                  border-radius:8px;padding:8px 12px;font-size:13px;font-weight:700;cursor:pointer;
                ">+ 添加到此工地</button>
                <button class="pk-solo-btn" style="
                  background:rgba(245,158,11,0.16);color:#fcd34d;border:1px solid rgba(245,158,11,0.4);
                  border-radius:8px;padding:8px 10px;font-size:12px;font-weight:600;cursor:pointer;
                ">切换为单机</button>
              </div>
            `;
            card.querySelector(".pk-add-btn").onclick = async (e) => {{
              e.stopPropagation();
              await fetch(SITE_API + "/api/fleet/add", {{
                method: "POST",
                headers: {{ "Content-Type": "application/json" }},
                body: JSON.stringify({{ model_id: m.id }}),
              }});
              closePicker();
              lastSig = "";
              refreshFleet();
            }};
            card.querySelector(".pk-solo-btn").onclick = async (e) => {{
              e.stopPropagation();
              await fetch(SITE_API + "/api/fleet/enter", {{
                method: "POST",
                headers: {{ "Content-Type": "application/json" }},
                body: JSON.stringify({{ model_id: m.id }}),
              }});
              closePicker();
              lastSig = "";
              refreshFleet();
            }};
            pickerGrid.appendChild(card);
          }});
        }}

        pickerSearch.addEventListener("input", renderPickerCards);

        function openPicker() {{
          modal.style.display = "flex";
          loadCatalogAndRender();
        }}
        function closePicker() {{
          modal.style.display = "none";
        }}

        document.getElementById("btn-open-gallery-picker").addEventListener("click", (e) => {{
          e.stopPropagation();
          openPicker();
        }});
        document.getElementById("btn-back-gallery").addEventListener("click", (e) => {{
          e.stopPropagation();
          window.location.href = GALLERY_URL;
        }});
        document.getElementById("btn-close-gallery-picker").addEventListener("click", (e) => {{
          e.stopPropagation();
          closePicker();
        }});
        modal.addEventListener("click", (e) => {{
          if (e.target === modal) closePicker();
        }});
        window.addEventListener("keydown", (e) => {{
          if (e.key === "Escape" && modal.style.display === "flex") {{
            e.stopPropagation();
            closePicker();
          }}
        }}, true);

        let lastSig = "";
        async function refreshFleet() {{
          try {{
            const resp = await fetch(SITE_API + "/api/fleet");
            if (!resp.ok) return;
            const fleet = await resp.json();
            const sig = JSON.stringify(fleet);
            if (sig === lastSig) return;
            lastSig = sig;
            renderFleetPills(fleet);
          }} catch (_) {{}}
        }}

        function renderFleetPills(fleet) {{
          const machines = fleet.machines || [];
          const activeIdx = fleet.active_index || 0;
          pillsEl.innerHTML = "";
          machines.forEach((m, idx) => {{
            const isAct = idx === activeIdx;
            const wrap = document.createElement("div");
            wrap.style.cssText = isAct
              ? "display:inline-flex;align-items:center;gap:4px;background:#0284c7;color:#fff;border:1px solid #38bdf8;border-radius:999px;padding:3px 9px;font-size:11px;font-weight:700;cursor:pointer;"
              : "display:inline-flex;align-items:center;gap:4px;background:#1e293b;color:#cbd5e1;border:1px solid rgba(148,163,184,0.28);border-radius:999px;padding:3px 9px;font-size:11px;font-weight:600;cursor:pointer;";
            const label = document.createElement("span");
            label.textContent = `#${{idx + 1}} ${{m.name}}` + (isAct ? " [驾驶中]" : "");
            wrap.appendChild(label);
            wrap.addEventListener("click", async (e) => {{
              e.stopPropagation();
              await fetch(SITE_API + "/api/fleet/select", {{
                method: "POST",
                headers: {{ "Content-Type": "application/json" }},
                body: JSON.stringify({{ index: idx }}),
              }});
              lastSig = "";
              refreshFleet();
            }});
            if (machines.length > 1) {{
              const rm = document.createElement("span");
              rm.textContent = "×";
              rm.title = "从工地移除";
              rm.style.cssText = "margin-left:3px;padding:0 4px;border-radius:999px;background:rgba(0,0,0,0.28);font-weight:700;";
              rm.addEventListener("click", async (e) => {{
                e.stopPropagation();
                await fetch(SITE_API + "/api/fleet/remove", {{
                  method: "POST",
                  headers: {{ "Content-Type": "application/json" }},
                  body: JSON.stringify({{ instance_id: m.instance_id }}),
                }});
                lastSig = "";
                refreshFleet();
              }});
              wrap.appendChild(rm);
            }}
            pillsEl.appendChild(wrap);
          }});
        }}

        refreshFleet();
        setInterval(refreshFleet, 1200);
      }})();
    </script>
{END_MARKER}"""


def main() -> None:
  dist_html = pathlib.Path(mujoco_studio_wasm.__file__).resolve().parent / "dist" / "index.html"
  text = dist_html.read_text(encoding="utf-8")

  if START_MARKER in text and END_MARKER in text:
    pattern = re.compile(re.escape(START_MARKER) + r".*?" + re.escape(END_MARKER), re.DOTALL)
    new_text = pattern.sub(BRIDGE_SNIPPET, text)
    action = "Updated existing"
  else:
    assert "</body>" in text, "</body> not found in MuJoCo WebViewer index.html"
    new_text = text.replace("</body>", BRIDGE_SNIPPET + "\n  </body>", 1)
    action = "Injected new"

  dist_html.write_text(new_text, encoding="utf-8")
  print(f"{action} Site<->Gallery Bridge UI into {dist_html}")


if __name__ == "__main__":
  main()
