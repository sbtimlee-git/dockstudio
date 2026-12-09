"""DockStudio Streamlit Prototype: PDB Search -> Prep -> Vina Docking -> 3D Viewer -> MD Export."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import List, Optional

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from dockstudio.analysis import BindingContact, find_binding_contacts
from dockstudio.core.models import DockingBox, DockingResult, PreparedLigand, PreparedReceptor
from dockstudio.docking import VinaDockingEngine
from dockstudio.ligand import prepare_ligand_from_sdf, prepare_ligand_from_smiles
from dockstudio.md import build_md_export_bundle, extract_single_pose_sdf
from dockstudio.md.export import OPENMM_MD_TEMPLATE
from dockstudio.pdb import inspect_pdb_ligands, prepare_receptor, search_pdb

WORK_ROOT = Path("runs/streamlit_workspace")


def _parse_resi_int(resseq: str) -> int:
    m = re.search(r"-?\d+", str(resseq))
    return int(m.group(0)) if m else 0


def render_3dmol_viewer(
    receptor_pdb_text: str,
    box: Optional[DockingBox] = None,
    ref_ligand_text: Optional[str] = None,
    ref_format: str = "sdf",
    docked_ligand_sdf: Optional[str] = None,
    highlighted_contacts: Optional[List[BindingContact]] = None,
    show_toolbar: bool = False,
    initial_show_protein: bool = True,
    initial_show_ball_and_stick: bool = True,
    initial_show_ref: bool = True,
    initial_show_interactions: bool = True,
    initial_show_box: bool = False,
    view_storage_key: Optional[str] = None,
    enable_click_toggle: bool = True,
    height: int = 540,
) -> None:
    """Embed an interactive 3Dmol.js viewer with zero-reload client-side toggles & locked camera."""
    rec_js = json.dumps(receptor_pdb_text)
    ref_js = json.dumps(ref_ligand_text) if ref_ligand_text else "null"
    dock_js = json.dumps(docked_ligand_sdf) if docked_ligand_sdf else "null"
    box_js = (
        json.dumps(
            {
                "cx": box.center[0],
                "cy": box.center[1],
                "cz": box.center[2],
                "sx": box.size[0],
                "sy": box.size[1],
                "sz": box.size[2],
            }
        )
        if box
        else "null"
    )
    contacts_payload = [
        {
            "chain": c.chain_id,
            "resname": c.resname,
            "resi": _parse_resi_int(c.resseq),
            "label": f"{c.chain_id}:{c.resname}{c.resseq}",
            "rec_atom": c.closest_receptor_atom,
            "rec_xyz": list(c.receptor_atom_xyz),
            "lig_xyz": list(c.ligand_atom_xyz),
            "dist": c.min_distance_a,
            "ctype": c.contact_type,
        }
        for c in (highlighted_contacts or [])
    ]
    contacts_js = json.dumps(contacts_payload)
    storage_key_js = json.dumps(view_storage_key)

    toolbar_html = ""
    total_height = height + 12
    if show_toolbar:
        total_height = height + 62
        ref_chk_html = (
            '<label class="ds-chk"><input type="checkbox" id="chk-ref"><span>원본 공결정 리간드</span></label>'
            if (ref_ligand_text and ref_ligand_text.strip())
            else ""
        )
        box_chk_html = (
            '<label class="ds-chk"><input type="checkbox" id="chk-box"><span>Docking Box</span></label>'
            if box
            else ""
        )
        toolbar_html = f"""
        <div class="ds-toolbar">
          <div class="ds-toolbar-left">
            <label class="ds-chk"><input type="checkbox" id="chk-bs"><span>작용기</span></label>
            <span class="ds-prot-group">
              <label class="ds-chk"><input type="checkbox" id="chk-prot"><span>단백질 구조</span></label>
              <select id="sel-prot-style" class="ds-select" title="단백질 표현 방식">
                <option value="cartoon">Ribbon (Cartoon)</option>
                <option value="ball_stick">Ball-and-Stick</option>
                <option value="sphere">Space Filling</option>
                <option value="surface">Surface</option>
              </select>
            </span>
            {ref_chk_html}
            <label class="ds-chk"><input type="checkbox" id="chk-int"><span>상호작용</span></label>
            {box_chk_html}
          </div>
          <button id="btn-reset-view" class="ds-btn" title="카메라 시점 초기화">↺ 시점 초기화</button>
        </div>
        """

    html = f"""
    <style>
      body {{ margin: 0; padding: 0; background: transparent; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }}
      .ds-toolbar {{
        display: flex;
        align-items: center;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 10px;
        padding: 8px 12px;
        margin-bottom: 8px;
        background: #111827;
        border: 1px solid #334155;
        border-radius: 10px;
        color: #f1f5f9;
        font-size: 13px;
      }}
      .ds-toolbar-left {{
        display: flex;
        align-items: center;
        flex-wrap: wrap;
        gap: 16px;
      }}
      .ds-prot-group {{
        display: inline-flex;
        align-items: center;
        gap: 8px;
        padding: 2px 6px 2px 8px;
        background: rgba(30, 41, 59, 0.72);
        border: 1px solid #334155;
        border-radius: 7px;
      }}
      .ds-select {{
        background: #0f172a;
        color: #e2e8f0;
        border: 1px solid #475569;
        border-radius: 5px;
        padding: 2px 6px;
        font-size: 12px;
        cursor: pointer;
        outline: none;
      }}
      .ds-select:hover:not(:disabled) {{
        border-color: #94a3b8;
      }}
      .ds-select:disabled {{
        opacity: 0.42;
        cursor: not-allowed;
      }}
      .ds-chk {{
        display: inline-flex;
        align-items: center;
        gap: 6px;
        cursor: pointer;
        user-select: none;
        color: #e2e8f0;
      }}
      .ds-chk input[type="checkbox"] {{
        width: 15px;
        height: 15px;
        accent-color: #ff4b4b;
        cursor: pointer;
        margin: 0;
      }}
      .ds-btn {{
        background: #1e293b;
        color: #e2e8f0;
        border: 1px solid #475569;
        border-radius: 6px;
        padding: 4px 10px;
        font-size: 12px;
        cursor: pointer;
      }}
      .ds-btn:hover {{
        background: #334155;
        border-color: #94a3b8;
      }}
      .ds-zoom-panel {{
        position: absolute;
        right: 12px;
        top: 50%;
        transform: translateY(-50%);
        z-index: 15;
        display: flex;
        flex-direction: column;
        align-items: center;
        gap: 6px;
        padding: 8px 6px;
        background: rgba(15, 23, 42, 0.86);
        border: 1px solid rgba(148, 163, 184, 0.32);
        border-radius: 12px;
        user-select: none;
        backdrop-filter: blur(4px);
      }}
      .ds-zoom-pct {{
        font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
        font-size: 11px;
        font-weight: 600;
        color: #38bdf8;
        min-width: 38px;
        text-align: center;
      }}
      .ds-zoom-btn {{
        width: 26px;
        height: 24px;
        border-radius: 6px;
        border: 1px solid #475569;
        background: #1e293b;
        color: #f1f5f9;
        font-size: 15px;
        font-weight: 700;
        line-height: 1;
        cursor: pointer;
        display: flex;
        align-items: center;
        justify-content: center;
        padding: 0;
      }}
      .ds-zoom-btn:hover {{
        background: #334155;
        border-color: #94a3b8;
      }}
      .ds-zoom-track {{
        position: relative;
        width: 8px;
        height: 150px;
        background: #334155;
        border-radius: 999px;
        cursor: ns-resize;
        margin: 4px 0;
      }}
      .ds-zoom-fill {{
        position: absolute;
        left: 0;
        right: 0;
        bottom: 0;
        background: linear-gradient(180deg, #38bdf8, #0284c7);
        border-radius: 999px;
        pointer-events: none;
      }}
      .ds-zoom-thumb {{
        position: absolute;
        left: 50%;
        width: 18px;
        height: 18px;
        transform: translate(-50%, 50%);
        background: #f8fafc;
        border: 2px solid #38bdf8;
        border-radius: 50%;
        box-shadow: 0 1px 4px rgba(0, 0, 0, 0.55);
        cursor: grab;
      }}
      .ds-zoom-thumb:active {{
        cursor: grabbing;
        transform: translate(-50%, 50%) scale(1.12);
      }}
    </style>
    {toolbar_html}
    <div style="position: relative; width: 100%; height: {height}px; border: 1px solid #334155; border-radius: 10px; overflow: hidden; background: #0f172a;">
      <div id="viewer" style="width: 100%; height: 100%;"></div>
      <div style="position: absolute; top: 10px; left: 12px; z-index: 10; background: rgba(15, 23, 42, 0.78); color: #e2e8f0; padding: 6px 10px; border-radius: 8px; font-size: 12px; border: 1px solid rgba(148,163,184,0.25); pointer-events: none;">
        <span>💡 <b>좌클릭</b>: 회전 | <b>우클릭</b>: 평행이동 | <b>휠·우측 바</b>: 확대/축소 | <b>잔기 클릭</b>: 작용기 토글</span>
        <span id="picked-info" style="margin-left: 8px; color: #fbbf24; font-weight: 600;"></span>
      </div>
      <div class="ds-zoom-panel" id="zoom-panel" title="위아래로 드래그하거나 +/- 버튼으로 확대/축소">
        <div class="ds-zoom-pct" id="zoom-pct">100%</div>
        <button type="button" class="ds-zoom-btn" id="zoom-in-btn" title="확대">+</button>
        <div class="ds-zoom-track" id="zoom-track">
          <div class="ds-zoom-fill" id="zoom-fill" style="height: 50%;"></div>
          <div class="ds-zoom-thumb" id="zoom-thumb" style="bottom: 50%;"></div>
        </div>
        <button type="button" class="ds-zoom-btn" id="zoom-out-btn" title="축소">−</button>
      </div>
    </div>
    <script src="https://3dmol.org/build/3Dmol-min.js"></script>
    <script>
      (function() {{
        const elem = document.getElementById("viewer");
        const pickedInfo = document.getElementById("picked-info");
        const viewer = $3Dmol.createViewer(elem, {{ backgroundColor: "#0f172a" }});

        const recData = {rec_js};
        viewer.addModel(recData, "pdb");

        const refData = {ref_js};
        let mRef = null;
        let zoomTarget = {{ model: 0 }};
        if (refData) {{
          mRef = viewer.addModel(refData, {json.dumps(ref_format)});
          zoomTarget = {{ model: mRef.getID() }};
        }}

        const dockData = {dock_js};
        if (dockData) {{
          const mDock = viewer.addModel(dockData, "sdf");
          mDock.setStyle({{}}, {{
            stick: {{ colorscheme: "cyanCarbon", radius: 0.22 }},
            sphere: {{ colorscheme: "cyanCarbon", scale: 0.26 }}
          }});
          zoomTarget = {{ model: mDock.getID() }};
        }}

        const box = {box_js};
        const contacts = {contacts_js};
        const enableClick = {json.dumps(enable_click_toggle)};
        const storageKey = {storage_key_js};

        const state = {{
          showBallStick: {json.dumps(initial_show_ball_and_stick)},
          showProtein: {json.dumps(initial_show_protein)},
          proteinStyle: "cartoon",
          showRef: {json.dumps(initial_show_ref)},
          showInteractions: {json.dumps(initial_show_interactions)},
          showBox: {json.dumps(initial_show_box)},
        }};

        // Restore saved toggle states if user adjusted Streamlit sliders while staying on same pose
        if (storageKey) {{
          try {{
            const savedState = localStorage.getItem("ds_state_" + storageKey);
            if (savedState) {{
              Object.assign(state, JSON.parse(savedState));
            }}
          }} catch (e) {{}}
        }}

        function persistState() {{
          if (!storageKey) return;
          try {{
            localStorage.setItem("ds_state_" + storageKey, JSON.stringify(state));
          }} catch (e) {{}}
        }}

        function persistCamera() {{
          if (!storageKey) return;
          try {{
            const v = viewer.getView();
            if (v && v.length === 8) {{
              localStorage.setItem("ds_cam_" + storageKey, JSON.stringify(v));
            }}
          }} catch (e) {{}}
        }}

        // Track active Ball-and-Stick residues as Map<"chain:resi", {{chain, resi, label, xyz}}>
        const activeResidues = new Map();
        for (const c of contacts) {{
          activeResidues.set(c.chain + ":" + c.resi, {{
            chain: c.chain,
            resi: c.resi,
            label: c.label,
            xyz: c.rec_xyz
          }});
        }}

        let surfaceActive = false;

        function redrawScene() {{
          viewer.removeAllLabels();
          viewer.removeAllShapes();

          // 1. Protein structure (Ribbon / Ball-and-Stick / Space Filling / Surface)
          const hasHighlights = state.showBallStick && activeResidues.size > 0;
          const wantSurface = state.showProtein && state.proteinStyle === "surface";
          if (!wantSurface && surfaceActive) {{
            viewer.removeAllSurfaces();
            surfaceActive = false;
          }}

          if (state.showProtein) {{
            if (state.proteinStyle === "cartoon") {{
              viewer.setStyle({{ model: 0 }}, {{
                cartoon: {{ color: "spectrum", opacity: hasHighlights ? 0.62 : 0.88 }}
              }});
            }} else if (state.proteinStyle === "ball_stick") {{
              viewer.setStyle({{ model: 0 }}, {{}});
              viewer.setStyle(
                {{ model: 0, predicate: function(a) {{ return a.elem !== "H"; }} }},
                {{
                  stick: {{ radius: 0.10, colorscheme: "default", opacity: hasHighlights ? 0.55 : 0.90 }},
                  sphere: {{ scale: 0.20, colorscheme: "default", opacity: hasHighlights ? 0.55 : 0.90 }}
                }}
              );
            }} else if (state.proteinStyle === "sphere") {{
              viewer.setStyle({{ model: 0 }}, {{}});
              viewer.setStyle(
                {{ model: 0, predicate: function(a) {{ return a.elem !== "H"; }} }},
                {{
                  sphere: {{ scale: 1.0, colorscheme: "default", opacity: hasHighlights ? 0.52 : 0.92 }}
                }}
              );
            }} else if (state.proteinStyle === "surface") {{
              viewer.setStyle({{ model: 0 }}, {{}});
              if (!surfaceActive) {{
                viewer.addSurface(
                  $3Dmol.SurfaceType.VDW,
                  {{ opacity: 0.72, colorscheme: "whiteCarbon" }},
                  {{ model: 0 }}
                );
                surfaceActive = true;
              }}
            }}
          }} else {{
            viewer.setStyle({{ model: 0 }}, {{}});
          }}

          // 2. Selected interacting protein residues (Ball-and-Stick)
          if (state.showBallStick) {{
            const replaceResidueStyle = (
              state.showProtein && (state.proteinStyle === "ball_stick" || state.proteinStyle === "sphere")
            );
            activeResidues.forEach((r) => {{
              const sel = {{ model: 0, chain: r.chain, resi: r.resi }};
              const styleObj = {{
                stick: {{ radius: 0.16, colorscheme: "orangeCarbon" }},
                sphere: {{ scale: 0.26, colorscheme: "orangeCarbon" }}
              }};
              if (replaceResidueStyle) {{
                viewer.setStyle(sel, styleObj);
              }} else {{
                viewer.addStyle(sel, styleObj);
              }}
              if (state.showInteractions && r.xyz) {{
                viewer.addLabel(r.label, {{
                  position: {{ x: r.xyz[0], y: r.xyz[1], z: r.xyz[2] }},
                  backgroundColor: "rgba(15, 23, 42, 0.82)",
                  fontColor: "#fde68a",
                  fontSize: 11,
                  borderColor: "#f59e0b",
                  borderThickness: 1,
                  inFront: true
                }});
              }}
            }});
          }}

          // 3. Co-crystal reference ligand
          if (mRef) {{
            if (state.showRef) {{
              mRef.setStyle({{}}, {{
                stick: {{ colorscheme: "greenCarbon", radius: 0.20, opacity: 0.85 }}
              }});
            }} else {{
              mRef.setStyle({{}}, {{}});
            }}
          }}

          // 4. Unified Interaction lines & distance labels
          if (state.showInteractions) {{
            for (const c of contacts) {{
              const isPolar = c.ctype.indexOf("Polar") !== -1;
              const isHydro = c.ctype.indexOf("Hydrophobic") !== -1;
              const lineColor = isPolar ? "#fde047" : (isHydro ? "#34d399" : "#94a3b8");
              viewer.addCylinder({{
                start: {{ x: c.lig_xyz[0], y: c.lig_xyz[1], z: c.lig_xyz[2] }},
                end: {{ x: c.rec_xyz[0], y: c.rec_xyz[1], z: c.rec_xyz[2] }},
                radius: isPolar ? 0.065 : 0.045,
                dashed: true,
                dashLength: 0.22,
                gapLength: 0.15,
                color: lineColor,
                fromCap: 1,
                toCap: 1
              }});
              if (isPolar) {{
                viewer.addLabel(c.dist.toFixed(2) + " Å", {{
                  position: {{
                    x: (c.lig_xyz[0] + c.rec_xyz[0]) / 2,
                    y: (c.lig_xyz[1] + c.rec_xyz[1]) / 2,
                    z: (c.lig_xyz[2] + c.rec_xyz[2]) / 2
                  }},
                  backgroundColor: "rgba(0,0,0,0.65)",
                  fontColor: "#fef08a",
                  fontSize: 10,
                  inFront: true
                }});
              }}
            }}
          }}

          // 5. Docking Box
          if (box && state.showBox) {{
            viewer.addBox({{
              center: {{ x: box.cx, y: box.cy, z: box.cz }},
              dimensions: {{ w: box.sx, h: box.sy, d: box.sz }},
              color: "#f59e0b",
              opacity: 0.16,
              wireframe: false
            }});
            viewer.addBox({{
              center: {{ x: box.cx, y: box.cy, z: box.cz }},
              dimensions: {{ w: box.sx, h: box.sy, d: box.sz }},
              color: "#fbbf24",
              wireframe: true
            }});
          }}

          viewer.render();
        }}

        const protStyleEl = document.getElementById("sel-prot-style");
        function syncProtStyleControl() {{
          if (!protStyleEl) return;
          protStyleEl.value = state.proteinStyle || "cartoon";
          protStyleEl.disabled = !state.showProtein;
        }}
        if (protStyleEl) {{
          protStyleEl.addEventListener("change", function() {{
            state.proteinStyle = protStyleEl.value;
            persistState();
            redrawScene();
          }});
        }}

        // Bind instant zero-reload toolbar checkboxes
        function bindToggle(id, prop) {{
          const el = document.getElementById(id);
          if (!el) return;
          el.checked = !!state[prop];
          el.addEventListener("change", function() {{
            state[prop] = el.checked;
            syncProtStyleControl();
            persistState();
            redrawScene();
          }});
        }}
        bindToggle("chk-bs", "showBallStick");
        bindToggle("chk-prot", "showProtein");
        bindToggle("chk-ref", "showRef");
        bindToggle("chk-int", "showInteractions");
        bindToggle("chk-box", "showBox");
        syncProtStyleControl();

        const CAMERA_Z = 150.0;
        const ZOOM_MIN = 0.25;  // 25%
        const ZOOM_MAX = 4.0;   // 400%
        let defaultView = null;

        const zoomPctEl = document.getElementById("zoom-pct");
        const zoomTrackEl = document.getElementById("zoom-track");
        const zoomFillEl = document.getElementById("zoom-fill");
        const zoomThumbEl = document.getElementById("zoom-thumb");
        const zoomInBtn = document.getElementById("zoom-in-btn");
        const zoomOutBtn = document.getElementById("zoom-out-btn");

        function getCurrentZoomRatio() {{
          if (!defaultView) return 1.0;
          const v = viewer.getView();
          const defDist = Math.max(1.0, CAMERA_Z - defaultView[3]);
          const curDist = Math.max(1.0, CAMERA_Z - v[3]);
          return defDist / curDist;
        }}

        function ratioToSliderNorm(ratio) {{
          const clamped = Math.min(ZOOM_MAX, Math.max(ZOOM_MIN, ratio));
          const logMin = Math.log(ZOOM_MIN);
          const logMax = Math.log(ZOOM_MAX);
          return (Math.log(clamped) - logMin) / (logMax - logMin);
        }}

        function sliderNormToRatio(norm) {{
          const c = Math.min(1.0, Math.max(0.0, norm));
          const logMin = Math.log(ZOOM_MIN);
          const logMax = Math.log(ZOOM_MAX);
          return Math.exp(logMin + c * (logMax - logMin));
        }}

        function syncZoomUI() {{
          const ratio = getCurrentZoomRatio();
          const pct = Math.round(ratio * 100);
          if (zoomPctEl) zoomPctEl.textContent = pct + "%";
          const normPct = (ratioToSliderNorm(ratio) * 100).toFixed(1) + "%";
          if (zoomFillEl) zoomFillEl.style.height = normPct;
          if (zoomThumbEl) zoomThumbEl.style.bottom = normPct;
        }}

        function applyZoomRatio(targetRatio) {{
          if (!defaultView) return;
          const clamped = Math.min(ZOOM_MAX, Math.max(ZOOM_MIN, targetRatio));
          const defDist = Math.max(1.0, CAMERA_Z - defaultView[3]);
          const newZ = Math.min(CAMERA_Z - 2.0, CAMERA_Z - (defDist / clamped));
          const v = viewer.getView();
          v[3] = newZ;
          viewer.setView(v);
          viewer.render();
          syncZoomUI();
          persistCamera();
        }}

        // Vertical zoom slider pointer interaction
        if (zoomTrackEl) {{
          let draggingZoom = false;
          function updateZoomFromClientY(clientY) {{
            const rect = zoomTrackEl.getBoundingClientRect();
            const norm = 1.0 - (clientY - rect.top) / Math.max(1, rect.height);
            applyZoomRatio(sliderNormToRatio(norm));
          }}
          zoomTrackEl.addEventListener("pointerdown", function(e) {{
            e.preventDefault();
            e.stopPropagation();
            draggingZoom = true;
            if (zoomTrackEl.setPointerCapture) {{
              try {{ zoomTrackEl.setPointerCapture(e.pointerId); }} catch (err) {{}}
            }}
            updateZoomFromClientY(e.clientY);
          }});
          window.addEventListener("pointermove", function(e) {{
            if (!draggingZoom) return;
            updateZoomFromClientY(e.clientY);
          }});
          window.addEventListener("pointerup", function() {{
            draggingZoom = false;
          }});
        }}
        if (zoomInBtn) {{
          zoomInBtn.addEventListener("click", function(e) {{
            e.stopPropagation();
            applyZoomRatio(getCurrentZoomRatio() * 1.2);
          }});
        }}
        if (zoomOutBtn) {{
          zoomOutBtn.addEventListener("click", function(e) {{
            e.stopPropagation();
            applyZoomRatio(getCurrentZoomRatio() / 1.2);
          }});
        }}

        // Right-click drag -> Pan (translate modelGroup.position so left-drag stays rotate & wheel stays zoom)
        let isPanning = false;
        let panStartX = 0;
        let panStartY = 0;
        let panStartView = null;

        elem.addEventListener("contextmenu", function(e) {{
          e.preventDefault();
        }});

        elem.addEventListener("mousedown", function(e) {{
          if (e.button === 2) {{
            e.preventDefault();
            e.stopPropagation();
            e.stopImmediatePropagation();
            isPanning = true;
            panStartX = e.clientX;
            panStartY = e.clientY;
            panStartView = viewer.getView().slice();
            elem.style.cursor = "grabbing";
          }}
        }}, true);

        window.addEventListener("mousemove", function(e) {{
          if (!isPanning || !panStartView) return;
          e.preventDefault();
          const dx = e.clientX - panStartX;
          const dy = e.clientY - panStartY;
          if (typeof viewer.screenOffsetToModel === "function") {{
            const rx = (viewer.renderer && typeof viewer.renderer.getXRatio === "function")
              ? viewer.renderer.getXRatio() : 1.0;
            const ry = (viewer.renderer && typeof viewer.renderer.getYRatio === "function")
              ? viewer.renderer.getYRatio() : 1.0;
            const offset = viewer.screenOffsetToModel(rx * dx, ry * dy);
            const v = panStartView.slice();
            v[0] = panStartView[0] + offset.x;
            v[1] = panStartView[1] + offset.y;
            v[2] = panStartView[2] + offset.z;
            viewer.setView(v);
            viewer.render();
          }}
        }});

        window.addEventListener("mouseup", function(e) {{
          if (isPanning && e.button === 2) {{
            isPanning = false;
            panStartView = null;
            elem.style.cursor = "";
            persistCamera();
          }}
        }});

        const resetBtn = document.getElementById("btn-reset-view");
        if (resetBtn) {{
          resetBtn.addEventListener("click", function() {{
            if (storageKey) {{
              try {{ localStorage.removeItem("ds_cam_" + storageKey); }} catch (e) {{}}
            }}
            if (defaultView) {{
              viewer.setView(defaultView.slice());
            }} else {{
              viewer.setView([0, 0, 0, 0, 0, 0, 0, 1]);
              viewer.zoomTo(zoomTarget, 0);
            }}
            viewer.render();
            syncZoomUI();
            persistCamera();
          }});
        }}

        if (enableClick) {{
          viewer.setClickable({{ model: 0 }}, true, function(atom) {{
            if (!atom) return;
            const key = atom.chain + ":" + atom.resi;
            const lbl = atom.chain + ":" + atom.resn + atom.resi;
            if (activeResidues.has(key)) {{
              activeResidues.delete(key);
              pickedInfo.textContent = "해제: " + lbl;
            }} else {{
              activeResidues.set(key, {{
                chain: atom.chain,
                resi: atom.resi,
                label: lbl,
                xyz: [atom.x, atom.y, atom.z]
              }});
              if (!state.showBallStick) {{
                state.showBallStick = true;
                const bsEl = document.getElementById("chk-bs");
                if (bsEl) bsEl.checked = true;
                persistState();
              }}
              pickedInfo.textContent = "선택: " + lbl;
            }}
            redrawScene();
          }});
        }}

        redrawScene();

        // Compute canonical initial view (identity rotation + centered pan + default zoom)
        viewer.setView([0, 0, 0, 0, 0, 0, 0, 1]);
        viewer.zoomTo(zoomTarget, 0);
        defaultView = viewer.getView().slice();

        // Restore exact previous camera angle/pan/zoom if available
        let restoredCam = false;
        if (storageKey) {{
          try {{
            const rawCam = localStorage.getItem("ds_cam_" + storageKey);
            if (rawCam) {{
              const camArr = JSON.parse(rawCam);
              if (Array.isArray(camArr) && camArr.length === 8) {{
                viewer.setView(camArr);
                viewer.render();
                restoredCam = true;
              }}
            }}
          }} catch (e) {{}}
        }}
        if (!restoredCam) {{
          viewer.render();
          persistCamera();
        }}
        syncZoomUI();

        elem.addEventListener("mouseup", function() {{
          requestAnimationFrame(function() {{
            syncZoomUI();
            persistCamera();
          }});
        }});
        // Mouse wheel: wheel UP (deltaY < 0) -> Zoom IN, wheel DOWN (deltaY > 0) -> Zoom OUT
        elem.addEventListener("wheel", function(e) {{
          e.preventDefault();
          e.stopPropagation();
          e.stopImmediatePropagation();
          if (e.deltaY === 0) return;
          const mag = Math.min(Math.abs(e.deltaY), 150);
          const factor = Math.exp(-Math.sign(e.deltaY) * mag * 0.0014);
          applyZoomRatio(getCurrentZoomRatio() * factor);
        }}, {{ capture: true, passive: false }});
        elem.addEventListener("touchend", function() {{
          requestAnimationFrame(function() {{
            syncZoomUI();
            persistCamera();
          }});
        }}, {{ passive: true }});
      }})();
    </script>
    """
    components.html(html, height=total_height)


def main() -> None:
    st.set_page_config(page_title="DockStudio Prototype", page_icon="🧬", layout="wide")
    st.title("🧬 DockStudio — Docking & MD-Ready Workbench (Prototype)")
    st.caption(
        "RCSB PDB 검색 → OpenMM/PDBFixer 전처리 → AutoDock Vina 도킹 → 3D 포즈·작용기 분석 → OpenMM MD 패키지 내보내기"
    )

    for key, default in [
        ("search_hits", []),
        ("selected_pdb_id", "1HSG"),
        ("uploaded_pdb_path", None),
        ("prepared_receptor", None),
        ("prepared_ligand", None),
        ("docking_result", None),
    ]:
        if key not in st.session_state:
            st.session_state[key] = default

    with st.sidebar:
        st.header("빠른 시작 (벤치마크)")
        if st.button("🚀 1HSG 벤치마크 불러오기 (HIV-1 Protease + MK1)", use_container_width=True):
            st.session_state["selected_pdb_id"] = "1HSG"
            st.session_state["uploaded_pdb_path"] = None
            with st.spinner("1HSG 다운로드 및 pH 7.4 전처리 중..."):
                rec = prepare_receptor(
                    pdb_id_or_path="1HSG",
                    work_dir=WORK_ROOT / "1HSG",
                    ph=7.4,
                    ligand_resname="MK1",
                    box_padding_size=22.0,
                )
                st.session_state["prepared_receptor"] = rec
                st.session_state["prepared_ligand"] = None
                st.session_state["docking_result"] = None
            st.success("1HSG 전처리 완료! [2. 전처리 & 포켓] 또는 [3. 도킹 실행] 탭으로 이동하세요.")

        st.divider()
        st.subheader("현재 세션 상태")
        sidebar_status_slot = st.empty()

    def render_sidebar_status(docking_running: bool = False) -> None:
        rec_state: Optional[PreparedReceptor] = st.session_state["prepared_receptor"]
        lig_state: Optional[PreparedLigand] = st.session_state["prepared_ligand"]
        res_state: Optional[DockingResult] = st.session_state["docking_result"]
        dock_status = (
            "🔄 실행 중..."
            if docking_running
            else ("✅ 완료" if res_state else "⏳ 대기")
        )
        with sidebar_status_slot.container():
            st.write(f"**PDB 파일:** `{st.session_state['selected_pdb_id']}`")
            st.write(f"**단백질 전처리:** {'✅ 완료' if rec_state else '⏳ 대기'}")
            st.write(f"**리간드 전처리:** {'✅ 완료' if lig_state else '⏳ 대기'}")
            st.write(f"**도킹 결과:** {dock_status}")

    render_sidebar_status()

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "1. PDB 검색 / 업로드",
            "2. 구조 전처리 & 포켓/리간드",
            "3. Docking 실행 & 3D 분석",
            "4. 확장 로드맵 (PPI & MD)",
        ]
    )

    # ------------------------------------------------------------------
    # TAB 1: RCSB PDB Search & Local PDB/mmCIF Upload
    # ------------------------------------------------------------------
    with tab1:
        st.subheader("RCSB PDB 단백질 구조 검색")
        col_q, col_res, col_n = st.columns([4, 1.5, 1.5])
        default_query = (
            "1HSG"
            if st.session_state["uploaded_pdb_path"]
            else st.session_state["selected_pdb_id"]
        )
        query = col_q.text_input(
            "키워드 또는 4자리 PDB ID",
            value=default_query,
            placeholder="예: 1HSG, HIV-1 protease, EGFR kinase",
        )
        max_res = col_res.number_input("최대 해상도 (Å)", min_value=0.0, max_value=10.0, value=3.0, step=0.5)
        max_rows = col_n.number_input("결과 개수", min_value=1, max_value=30, value=10, step=1)

        if st.button("🔍 RCSB PDB 검색", type="primary"):
            with st.spinner("RCSB PDB 검색 중..."):
                hits = search_pdb(
                    query=query,
                    max_results=int(max_rows),
                    max_resolution=float(max_res) if max_res > 0 else None,
                )
                st.session_state["search_hits"] = hits

        hits = st.session_state["search_hits"]
        if hits:
            df_hits = pd.DataFrame(
                [
                    {
                        "PDB ID": h.pdb_id,
                        "해상도 (Å)": h.resolution,
                        "실험법": h.experimental_method,
                        "리간드": ", ".join(h.ligands[:5]),
                        "제목": h.title,
                    }
                    for h in hits
                ]
            )
            st.dataframe(df_hits, use_container_width=True, hide_index=True)

            chosen = st.selectbox(
                "전처리할 PDB ID 선택",
                options=[h.pdb_id for h in hits],
                index=0,
            )
            if st.button("이 PDB 선택하기"):
                st.session_state["selected_pdb_id"] = chosen
                st.session_state["uploaded_pdb_path"] = None
                st.session_state["prepared_receptor"] = None
                st.session_state["prepared_ligand"] = None
                st.session_state["docking_result"] = None
                render_sidebar_status()
                st.success(f"`{chosen}` 선택 완료 — [2. 구조 전처리 & 포켓/리간드] 탭에서 전처리를 진행하세요.")
        else:
            st.info("검색어를 입력하고 검색 버튼을 누르거나, 아래에서 로컬 PDB/mmCIF 파일을 직접 업로드하세요.")

        st.divider()
        st.subheader("📁 로컬 PDB / mmCIF 파일 업로드")
        st.caption("직접 보유한 결정 구조, AlphaFold/Boltz 예측 구조, 변이체 단백질 파일(.pdb, .cif, .mmcif)을 바로 불러올 수 있습니다.")
        uploaded_pdb = st.file_uploader(
            "단백질 구조 파일 선택 (.pdb, .cif, .mmcif)",
            type=["pdb", "cif", "mmcif"],
            key="pdb_file_uploader",
        )
        if uploaded_pdb is not None:
            upload_dir = WORK_ROOT / "uploads"
            upload_dir.mkdir(parents=True, exist_ok=True)
            safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", uploaded_pdb.name)
            saved_path = upload_dir / safe_name
            saved_path.write_bytes(uploaded_pdb.getvalue())

            detected = inspect_pdb_ligands(saved_path, fetch_ccd=False)
            lig_summary = (
                ", ".join(f"{l.resname}({l.num_atoms} atoms)" for l in detected[:5])
                if detected
                else "감지된 공결정 리간드 없음 (Apo 구조)"
            )
            st.info(
                f"**업로드됨:** `{uploaded_pdb.name}` ({len(uploaded_pdb.getvalue()) / 1024:.1f} KB) · **공결정 리간드:** {lig_summary}"
            )

            ub1, ub2 = st.columns(2)
            if ub1.button("📁 이 파일 선택하기", use_container_width=True):
                st.session_state["selected_pdb_id"] = uploaded_pdb.name
                st.session_state["uploaded_pdb_path"] = str(saved_path.resolve())
                st.session_state["prepared_receptor"] = None
                st.session_state["prepared_ligand"] = None
                st.session_state["docking_result"] = None
                render_sidebar_status()
                st.success(f"`{uploaded_pdb.name}` 선택 완료 — [2. 구조 전처리 & 포켓/리간드] 탭에서 전처리를 진행하세요.")

            if ub2.button("⚡ 업로드 파일 바로 pH 7.4 전처리", type="primary", use_container_width=True):
                safe_dir = re.sub(r"[^A-Za-z0-9_-]+", "_", saved_path.stem).strip("_") or "uploaded"
                with st.spinner(f"`{uploaded_pdb.name}` OpenMM pH 7.4 전처리 중..."):
                    rec = prepare_receptor(
                        pdb_id_or_path=saved_path,
                        work_dir=WORK_ROOT / f"upload_{safe_dir}",
                        ph=7.4,
                    )
                    st.session_state["selected_pdb_id"] = uploaded_pdb.name
                    st.session_state["uploaded_pdb_path"] = str(saved_path.resolve())
                    st.session_state["prepared_receptor"] = rec
                    st.session_state["prepared_ligand"] = None
                    st.session_state["docking_result"] = None
                render_sidebar_status()
                st.success(f"`{uploaded_pdb.name}` 전처리 완료 ({rec.backend}) — [2. 구조 전처리] 또는 [3. 도킹 실행] 탭으로 이동하세요.")

    # ------------------------------------------------------------------
    # TAB 2: Receptor Prep, Ligand Input & Docking Box
    # ------------------------------------------------------------------
    with tab2:
        st.subheader("단백질 전처리 (PDBFixer + OpenMM pH 7.4)")
        uploaded_path_str: Optional[str] = st.session_state["uploaded_pdb_path"]
        using_local_file = bool(uploaded_path_str and Path(uploaded_path_str).exists())

        if using_local_file:
            info_c, sw_c = st.columns([4, 1.5], vertical_alignment="center")
            info_c.info(f"📁 업로드된 로컬 파일 사용 중: **`{st.session_state['selected_pdb_id']}`**")
            if sw_c.button("🔄 RCSB ID 입력으로 전환", use_container_width=True):
                st.session_state["uploaded_pdb_path"] = None
                st.session_state["selected_pdb_id"] = "1HSG"
                render_sidebar_status()
                st.rerun()

        c1, c2, c3, c4 = st.columns([2, 1.5, 1.5, 1.5])
        if using_local_file:
            c1.text_input("로컬 구조 파일", value=st.session_state["selected_pdb_id"], disabled=True)
            pdb_id_input = st.session_state["selected_pdb_id"]
        else:
            pdb_id_input = c1.text_input("PDB ID", value=st.session_state["selected_pdb_id"])
        ph_val = c2.number_input("목표 pH", min_value=4.0, max_value=10.0, value=7.4, step=0.2)
        lig_res_hint = c3.text_input(
            "공결정 리간드 ID (선택)",
            value="MK1" if (not using_local_file and pdb_id_input.upper() == "1HSG") else "",
        )
        keep_waters = c4.checkbox("결정수(HOH) 보존", value=False)

        prep_btn_label = "⚙️ 업로드 단백질 전처리 실행" if using_local_file else "⚙️ 단백질 다운로드 & 전처리 실행"
        if st.button(prep_btn_label, type="primary"):
            if using_local_file and uploaded_path_str:
                src_path = Path(uploaded_path_str)
                safe_dir = re.sub(r"[^A-Za-z0-9_-]+", "_", src_path.stem).strip("_") or "uploaded"
                target_input: str | Path = src_path
                target_work_dir = WORK_ROOT / f"upload_{safe_dir}"
                display_label = st.session_state["selected_pdb_id"]
            else:
                clean_id = pdb_id_input.strip().upper()
                target_input = clean_id
                target_work_dir = WORK_ROOT / clean_id
                display_label = clean_id

            with st.spinner(f"`{display_label}` OpenMM pH {ph_val:.1f} 양성자화 중..."):
                rec = prepare_receptor(
                    pdb_id_or_path=target_input,
                    work_dir=target_work_dir,
                    ph=float(ph_val),
                    ligand_resname=lig_res_hint.strip().upper() or None,
                    keep_waters=keep_waters,
                )
                st.session_state["selected_pdb_id"] = display_label
                st.session_state["prepared_receptor"] = rec
                st.session_state["docking_result"] = None
            render_sidebar_status()
            st.success(f"`{display_label}` 전처리 완료 ({rec.backend})")

        rec: Optional[PreparedReceptor] = st.session_state["prepared_receptor"]
        if rec is not None:
            m1, m2, m3 = st.columns(3)
            m1.metric("백엔드", rec.backend)
            m2.metric("추가된 총 수소", rec.total_hydrogens)
            m3.metric("극성 수소결합 공여체 (HD)", rec.polar_hd_donors)

            if rec.detected_ligands:
                st.markdown("**감지된 공결정 리간드:**")
                lig_rows = [
                    {
                        "Resname": l.resname,
                        "Chain": l.chain_id,
                        "Heavy Atoms": l.num_atoms,
                        "Center (X, Y, Z)": str(l.center),
                        "SMILES": (l.smiles[:60] + "...") if l.smiles and len(l.smiles) > 60 else (l.smiles or ""),
                    }
                    for l in rec.detected_ligands
                ]
                st.dataframe(pd.DataFrame(lig_rows), use_container_width=True, hide_index=True)

            st.divider()
            st.subheader("리간드 입력 (디자인한 분자 또는 공결정 Redocking)")
            lig_mode = st.radio(
                "리간드 입력 방식",
                options=["SMILES 직접 입력 (또는 공결정 SMILES)", "SDF 파일 업로드"],
                horizontal=True,
            )
            default_smiles = (
                rec.selected_ligand.smiles
                if rec.selected_ligand and rec.selected_ligand.smiles
                else ""
            )
            default_lig_name = (
                f"{rec.selected_ligand.resname}_redock"
                if rec.selected_ligand
                else "designed_ligand"
            )

            if lig_mode.startswith("SMILES"):
                lc1, lc2 = st.columns([3, 1.5])
                smiles_in = lc1.text_input("리간드 SMILES", value=default_smiles)
                lig_name_in = lc2.text_input("리간드 이름", value=default_lig_name)
                if st.button("🧪 3D Conformer 생성 & PDBQT 준비"):
                    with st.spinner("RDKit ETKDGv3 + MMFF94s + Meeko 변환 중..."):
                        lig = prepare_ligand_from_smiles(
                            smiles=smiles_in,
                            name=lig_name_in,
                            output_dir=WORK_ROOT / rec.pdb_id,
                        )
                        st.session_state["prepared_ligand"] = lig
                    render_sidebar_status()
                    st.success(f"리간드 `{lig.name}` 준비 완료 (Heavy atoms: {lig.num_heavy_atoms}, Charge: {lig.net_charge})")
            else:
                uploaded = st.file_uploader("SDF 파일 업로드", type=["sdf", "mol"])
                if uploaded is not None and st.button("🧪 업로드 SDF 준비"):
                    tmp_sdf = WORK_ROOT / rec.pdb_id / uploaded.name
                    tmp_sdf.parent.mkdir(parents=True, exist_ok=True)
                    tmp_sdf.write_bytes(uploaded.getvalue())
                    with st.spinner("SDF 로드 & Meeko 변환 중..."):
                        lig = prepare_ligand_from_sdf(
                            sdf_path=tmp_sdf,
                            output_dir=WORK_ROOT / rec.pdb_id,
                        )
                        st.session_state["prepared_ligand"] = lig
                    render_sidebar_status()
                    st.success(f"리간드 `{lig.name}` 준비 완료!")

            st.divider()
            st.subheader("결합 부위(Docking Box) 미리보기")
            bc1, bc2, bc3, bc4 = st.columns(4)
            cx = bc1.number_input("Center X (Å)", value=float(rec.suggested_box.center[0]), step=0.5)
            cy = bc2.number_input("Center Y (Å)", value=float(rec.suggested_box.center[1]), step=0.5)
            cz = bc3.number_input("Center Z (Å)", value=float(rec.suggested_box.center[2]), step=0.5)
            box_sz = bc4.slider("Box Size (Å)", min_value=12.0, max_value=36.0, value=float(rec.suggested_box.size[0]), step=1.0)
            st.session_state["docking_box"] = DockingBox(center=(cx, cy, cz), size=(box_sz, box_sz, box_sz))

            rec_pdb_text = Path(rec.receptor_pdb_path).read_text(encoding="utf-8")
            ref_text = (
                Path(rec.reference_ligand_sdf_path).read_text(encoding="utf-8")
                if rec.reference_ligand_sdf_path and Path(rec.reference_ligand_sdf_path).exists()
                else None
            )
            st.caption("초록색: 공결정 기준 리간드 | 노란 박스: Docking 탐색 영역")
            render_3dmol_viewer(
                receptor_pdb_text=rec_pdb_text,
                box=st.session_state["docking_box"],
                ref_ligand_text=ref_text,
                ref_format="sdf",
                show_toolbar=False,
                initial_show_protein=True,
                initial_show_ball_and_stick=False,
                initial_show_ref=True,
                initial_show_interactions=False,
                initial_show_box=True,
                view_storage_key=f"prep_{rec.pdb_id}",
                height=440,
            )

    # ------------------------------------------------------------------
    # TAB 3: Docking Execution & 3D Analysis
    # ------------------------------------------------------------------
    with tab3:
        rec = st.session_state["prepared_receptor"]
        lig = st.session_state["prepared_ligand"]
        if rec is None:
            st.warning("먼저 [2. 구조 전처리 & 포켓/리간드] 탭에서 단백질을 전처리하세요.")
        else:
            if lig is None and rec.selected_ligand and rec.selected_ligand.smiles:
                st.info("리간드가 아직 준비되지 않았습니다. 실행 버튼을 누르면 공결정 리간드 SMILES로 자동 준비 후 도킹합니다.")

            dc1, dc2, dc3 = st.columns(3)
            exhaustiveness = dc1.slider("Exhaustiveness (정밀도 vs 속도)", min_value=2, max_value=32, value=8, step=2)
            n_poses = dc2.slider("출력 포즈 개수", min_value=1, max_value=20, value=9)
            seed = dc3.number_input("Random Seed", min_value=1, max_value=99999, value=42)

            # Side-by-side Run Button + Real-Time Progress Bar
            btn_col, prog_col = st.columns([1.2, 2.8], vertical_alignment="center")
            run_clicked = btn_col.button(
                "🚀 AutoDock Vina 도킹 실행", type="primary", use_container_width=True
            )
            progress_slot = prog_col.empty()

            if run_clicked:
                render_sidebar_status(docking_running=True)
                progress_bar = progress_slot.progress(0.0, text="도킹 초기화 중...")

                def _on_progress(frac: float, message: str) -> None:
                    progress_bar.progress(min(1.0, max(0.0, float(frac))), text=message)

                if lig is None:
                    if rec.selected_ligand and rec.selected_ligand.smiles:
                        _on_progress(0.02, "공결정 리간드 3D Conformer 생성 중...")
                        lig = prepare_ligand_from_smiles(
                            smiles=rec.selected_ligand.smiles,
                            name=f"{rec.selected_ligand.resname}_redock",
                            output_dir=WORK_ROOT / rec.pdb_id,
                        )
                        st.session_state["prepared_ligand"] = lig
                        render_sidebar_status(docking_running=True)
                    else:
                        progress_slot.empty()
                        render_sidebar_status(docking_running=False)
                        st.error("리간드를 먼저 준비해 주세요.")
                        st.stop()

                box: DockingBox = st.session_state.get("docking_box", rec.suggested_box)
                engine = VinaDockingEngine()
                result = engine.dock(
                    receptor=rec,
                    ligand=lig,
                    box=box,
                    output_dir=WORK_ROOT / rec.pdb_id / "docking",
                    exhaustiveness=int(exhaustiveness),
                    n_poses=int(n_poses),
                    seed=int(seed),
                    reference_sdf=rec.reference_ligand_sdf_path,
                    progress_callback=_on_progress,
                )
                st.session_state["docking_result"] = result
                render_sidebar_status(docking_running=False)
                st.success(f"도킹 완료! ({result.elapsed_seconds:.2f}초 소요)")
            else:
                prev_res: Optional[DockingResult] = st.session_state["docking_result"]
                if prev_res is not None:
                    progress_slot.progress(1.0, text=f"최근 도킹 완료 ({prev_res.elapsed_seconds:.2f}s)")
                else:
                    progress_slot.caption("대기 중 — 실행 버튼을 누르면 실시간 진행률이 여기에 표시됩니다.")

            res: Optional[DockingResult] = st.session_state["docking_result"]
            if res is not None and res.poses:
                top1 = res.poses[0]
                k1, k2, k3 = st.columns(3)
                k1.metric("Top-1 친화도 (ΔG)", f"{top1.affinity_kcal_mol:.2f} kcal/mol")
                k2.metric(
                    "Top-1 Redocking RMSD",
                    f"{top1.rmsd_to_reference:.3f} Å" if top1.rmsd_to_reference is not None else "N/A",
                    delta="PASS (< 2.0 Å)" if (top1.rmsd_to_reference is not None and top1.rmsd_to_reference < 2.0) else None,
                )
                k3.metric("실행 시간", f"{res.elapsed_seconds:.2f} s")

                pose_df = pd.DataFrame(
                    [
                        {
                            "Rank": p.rank,
                            "Affinity ΔG (kcal/mol)": p.affinity_kcal_mol,
                            "Inter (kcal/mol)": p.inter_kcal_mol,
                            "Intra (kcal/mol)": p.intra_kcal_mol,
                            "RMSD l.b. vs #1 (Å)": p.rmsd_lb,
                            "RMSD u.b. vs #1 (Å)": p.rmsd_ub,
                            "Crystal RMSD (Å)": p.rmsd_to_reference,
                        }
                        for p in res.poses
                    ]
                )
                st.dataframe(pose_df, use_container_width=True, hide_index=True)

                st.divider()
                st.subheader("🔬 3D 포즈 분석")

                vc1, vc2, vc3 = st.columns([1.2, 1.3, 2.5])
                selected_rank = vc1.selectbox(
                    "확인할 포즈 선택",
                    options=[p.rank for p in res.poses],
                    index=0,
                )
                cutoff_a = vc2.slider("상호작용 탐색 반경 (Å)", min_value=3.0, max_value=5.0, value=4.0, step=0.2)
                select_mode = vc3.radio(
                    "작용기 표시 영역",
                    options=["극성/수소결합 잔기", "전체 상호작용 잔기", "직접 선택"],
                    horizontal=True,
                )

                pose_sdf_text = extract_single_pose_sdf(res.docked_sdf_path, pose_rank=selected_rank)
                contacts = find_binding_contacts(res.receptor_pdb_path, pose_sdf_text, cutoff_a=float(cutoff_a))

                polar_contacts = [c for c in contacts if "Polar" in c.contact_type]
                if select_mode == "극성/수소결합 잔기":
                    highlighted = polar_contacts if polar_contacts else contacts[:6]
                elif select_mode == "전체 상호작용 잔기":
                    highlighted = contacts
                else:
                    label_map = {
                        f"{c.residue_label} ({c.min_distance_a:.2f} Å · {c.contact_type.split()[0]})": c
                        for c in contacts
                    }
                    default_labels = [
                        k for k, c in label_map.items()
                        if ("Polar" in c.contact_type) or (c in contacts[:5])
                    ]
                    chosen_labels = st.multiselect(
                        "작용기로 표시할 단백질 잔기 선택",
                        options=list(label_map.keys()),
                        default=default_labels,
                    )
                    highlighted = [label_map[k] for k in chosen_labels]

                rec_pdb_text = Path(res.receptor_pdb_path).read_text(encoding="utf-8")
                ref_text = (
                    Path(rec.reference_ligand_sdf_path).read_text(encoding="utf-8")
                    if rec.reference_ligand_sdf_path and Path(rec.reference_ligand_sdf_path).exists()
                    else None
                )
                legend_parts = [
                    "하늘색: 도킹 포즈",
                    "주황색: 선택된 단백질 작용기",
                    "노란 점선: 수소결합 후보",
                ]
                if ref_text:
                    legend_parts.append("초록색: 원본 공결정 리간드")
                st.caption(" | ".join(legend_parts))
                render_3dmol_viewer(
                    receptor_pdb_text=rec_pdb_text,
                    box=res.box,
                    ref_ligand_text=ref_text,
                    ref_format="sdf",
                    docked_ligand_sdf=pose_sdf_text,
                    highlighted_contacts=highlighted,
                    show_toolbar=True,
                    initial_show_protein=True,
                    initial_show_ball_and_stick=True,
                    initial_show_ref=True,
                    initial_show_interactions=True,
                    initial_show_box=False,
                    view_storage_key=f"dock_{rec.pdb_id}_pose{selected_rank}",
                    enable_click_toggle=True,
                    height=540,
                )

                if contacts:
                    with st.expander(f"🔗 결합 포켓 상호작용 잔기 ({cutoff_a:.1f} Å 이내, 총 {len(contacts)}개)", expanded=True):
                        st.dataframe(
                            pd.DataFrame(
                                [
                                    {
                                        "표시 중": "✅" if c in highlighted else "",
                                        "Chain": c.chain_id,
                                        "Residue": f"{c.resname} {c.resseq}",
                                        "Receptor Atom": c.closest_receptor_atom,
                                        "Ligand Atom": c.closest_ligand_atom,
                                        "Distance (Å)": c.min_distance_a,
                                        "Interaction": c.contact_type,
                                    }
                                    for c in contacts
                                ]
                            ),
                            use_container_width=True,
                            hide_index=True,
                        )

                dl1, dl2 = st.columns(2)
                dl1.download_button(
                    "📥 도킹 포즈 전체 다운로드 (.sdf)",
                    data=Path(res.docked_sdf_path).read_bytes(),
                    file_name=Path(res.docked_sdf_path).name,
                    mime="chemical/x-mdl-sdfile",
                    use_container_width=True,
                )
                md_zip = build_md_export_bundle(
                    res.receptor_pdb_path, res.docked_sdf_path, pose_rank=selected_rank
                )
                dl2.download_button(
                    f"📦 Pose #{selected_rank} → OpenMM MD 확장 번들 다운로드 (.zip)",
                    data=md_zip,
                    file_name=f"{rec.pdb_id.lower()}_pose{selected_rank}_openmm_md.zip",
                    mime="application/zip",
                    use_container_width=True,
                )

    # ------------------------------------------------------------------
    # TAB 4: PPI & MD Roadmap
    # ------------------------------------------------------------------
    with tab4:
        st.subheader("확장 슬롯: Protein–Protein Docking (Phase 3) & OpenMM MD (Phase 4)")
        st.markdown(
            """
- **Protein–Protein Docking (`src/dockstudio/docking/ppi_stub.py`)**:
  - `DockingEngine` 추상 인터페이스에 **Boltz-2 (AI Co-folding)** 또는 **HADDOCK3 / LightDock** 백엔드를 추가하는 구조로 설계되어 있습니다.
  - 현재 생성된 `receptor_pH7.4.pdb`를 그대로 재사용합니다.
- **OpenMM MD Simulation (`src/dockstudio/md/export.py`)**:
  - 도킹 결과가 결합 차수·형식 전하가 보존된 `.sdf`로 저장되므로, 3번 탭에서 다운로드한 `.zip` 번들을 GPU 환경(Google Colab GPU 또는 Linux GPU 워크스테이션)에 올려 `python run_openmm_md.py`만 실행하면 바로 MD를 돌릴 수 있습니다.
            """
        )
        with st.expander("자동 생성되는 OpenMM + OpenFF MD 스크립트 미리보기 (`run_openmm_md.py`)"):
            st.code(OPENMM_MD_TEMPLATE, language="python")


if __name__ == "__main__":
    main()
