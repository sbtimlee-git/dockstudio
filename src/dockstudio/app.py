"""DockStudio Streamlit Prototype: PDB Search -> Prep -> Vina Docking -> 3D Viewer -> MD Export."""

from __future__ import annotations

import importlib.metadata
import json
import platform
import re
import subprocess
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from dockstudio.analysis import BindingContact, find_binding_contacts
from dockstudio.core.models import DockingBox, DockingResult, PreparedLigand, PreparedReceptor
from dockstudio.docking import (
    BatchCandidateInput,
    BatchDockingSummary,
    VinaDockingEngine,
    detect_metal_coordination_sites,
    dock_ensemble,
    dock_multi_microstate,
    dock_multi_pocket,
    parse_csv_candidates,
    parse_sdf_candidates,
    parse_smiles_text,
    prepare_nmr_ensemble,
    run_batch_docking,
)
from dockstudio.ligand import (
    compute_ligand_properties,
    enumerate_ph_microstates,
    mol_to_png_data_uri,
    prepare_ligand_from_sdf,
    prepare_ligand_from_smiles,
    recommended_exhaustiveness,
)
from dockstudio.md import (
    MDTrajectoryAnalysis,
    OPENMM_MD_TEMPLATE,
    analyze_md_trajectory,
    build_colab_md_notebook_json,
    build_md_export_bundle,
    extract_single_pose_sdf,
    generate_openmm_md_snapshots,
    load_ensemble_from_structures,
)
from dockstudio.pdb import (
    DetectedPocket,
    detect_binding_pockets,
    evaluate_torsion_budget,
    inspect_pdb_ligands,
    inspect_structure_metadata,
    list_pocket_flexible_candidates,
    prepare_receptor,
    search_pdb,
)
from dockstudio.ppi import PPIDockingEngine, PPIDockingResult
from dockstudio.protac import (
    BUILTIN_LINKERS,
    LinkerScreeningResult,
    PROTACDockingPipeline,
    TernaryDockingResult,
    analyze_ligand_protein_contacts,
    analyze_protac_interactions,
    prepare_5t35_example,
    screen_protac_linkers,
)
from dockstudio.i18n import (
    LANG_EN,
    LANG_KR,
    format_complexity_warn,
    format_torsion_budget_msg,
    get_changelog_rows,
    get_engine_rows,
    get_lang,
    get_nav_items,
    get_tab7_markdown,
    tr,
)
from dockstudio.ui_ternary_viewer import render_ternary_3dmol_viewer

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
    lang: Optional[str] = None,
) -> None:
    """Embed an interactive 3Dmol.js viewer with zero-reload client-side toggles & locked camera."""
    is_en = (lang or get_lang()) == LANG_EN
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

    lbl_residues = "Residues" if is_en else "작용기"
    lbl_protein = "Protein" if is_en else "단백질 구조"
    lbl_prot_title = "Protein representation" if is_en else "단백질 표현 방식"
    lbl_ref_lig = "Co-crystal Ligand" if is_en else "원본 공결정 리간드"
    lbl_interactions = "Interactions" if is_en else "상호작용"
    lbl_reset = "↺ Reset View" if is_en else "↺ 시점 초기화"
    lbl_reset_title = "Reset camera view" if is_en else "카메라 시점 초기화"
    hint_html = (
        "💡 <b>Left-drag</b>: Rotate | <b>Right-drag</b>: Pan | <b>Wheel / Bar</b>: Zoom | <b>Click residue</b>: Toggle sticks"
        if is_en
        else "💡 <b>좌클릭</b>: 회전 | <b>우클릭</b>: 평행이동 | <b>휠·우측 바</b>: 확대/축소 | <b>잔기 클릭</b>: 작용기 토글"
    )
    lbl_zoom_panel_title = "Drag up/down or click +/- to zoom" if is_en else "위아래로 드래그하거나 +/- 버튼으로 확대/축소"
    lbl_zoom_in = "Zoom in" if is_en else "확대"
    lbl_zoom_out = "Zoom out" if is_en else "축소"
    js_selected_prefix = json.dumps("Selected: " if is_en else "선택: ")
    js_removed_prefix = json.dumps("Removed: " if is_en else "해제: ")

    toolbar_html = ""
    total_height = height + 12
    if show_toolbar:
        total_height = height + 62
        ref_chk_html = (
            f'<label class="ds-chk"><input type="checkbox" id="chk-ref"><span>{lbl_ref_lig}</span></label>'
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
            <label class="ds-chk"><input type="checkbox" id="chk-bs"><span>{lbl_residues}</span></label>
            <span class="ds-prot-group">
              <label class="ds-chk"><input type="checkbox" id="chk-prot"><span>{lbl_protein}</span></label>
              <select id="sel-prot-style" class="ds-select" title="{lbl_prot_title}">
                <option value="cartoon">Ribbon (Cartoon)</option>
                <option value="ball_stick">Ball-and-Stick</option>
                <option value="sphere">Space Filling</option>
                <option value="surface">Surface</option>
              </select>
            </span>
            {ref_chk_html}
            <label class="ds-chk"><input type="checkbox" id="chk-int"><span>{lbl_interactions}</span></label>
            {box_chk_html}
          </div>
          <button id="btn-reset-view" class="ds-btn" title="{lbl_reset_title}">{lbl_reset}</button>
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
        <span>{hint_html}</span>
        <span id="picked-info" style="margin-left: 8px; color: #fbbf24; font-weight: 600;"></span>
      </div>
      <div class="ds-zoom-panel" id="zoom-panel" title="{lbl_zoom_panel_title}">
        <div class="ds-zoom-pct" id="zoom-pct">100%</div>
        <button type="button" class="ds-zoom-btn" id="zoom-in-btn" title="{lbl_zoom_in}">+</button>
        <div class="ds-zoom-track" id="zoom-track">
          <div class="ds-zoom-fill" id="zoom-fill" style="height: 50%;"></div>
          <div class="ds-zoom-thumb" id="zoom-thumb" style="bottom: 50%;"></div>
        </div>
        <button type="button" class="ds-zoom-btn" id="zoom-out-btn" title="{lbl_zoom_out}">−</button>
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
              pickedInfo.textContent = {js_removed_prefix} + lbl;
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
              pickedInfo.textContent = {js_selected_prefix} + lbl;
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


@st.cache_data(ttl=300)
def _get_build_info(lang: str = LANG_KR) -> Dict[str, object]:
    """Collect runtime, package, and git build metadata for the DockStudio start page."""
    repo_root = Path(__file__).resolve().parents[2]

    def _git(args: List[str]) -> str:
        try:
            out = subprocess.check_output(
                ["git", *args],
                cwd=str(repo_root),
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=3,
            ).strip()
            return out or "N/A"
        except Exception:
            return "N/A"

    def _pkg_ver(dist_name: str) -> str:
        try:
            return importlib.metadata.version(dist_name)
        except Exception:
            return "—"

    app_version = _pkg_ver("dockstudio")
    if app_version == "—":
        app_version = "0.1.0"

    commit_hash = _git(["rev-parse", "--short", "HEAD"])
    commit_date = _git(["log", "-1", "--format=%cd", "--date=format:%Y-%m-%d %H:%M"])
    commit_count = _git(["rev-list", "--count", "HEAD"])
    branch_name = _git(["rev-parse", "--abbrev-ref", "HEAD"])

    is_wsl = "microsoft" in platform.release().lower()
    os_label = f"{platform.system()} {platform.release().split('-')[0]}"
    if is_wsl:
        os_label += " (WSL2)"

    return {
        "app_version": app_version,
        "commit_hash": commit_hash,
        "commit_date": commit_date,
        "commit_count": commit_count,
        "branch_name": branch_name,
        "python_version": platform.python_version(),
        "os_label": os_label,
        "arch": platform.machine(),
        "engine_rows": get_engine_rows(_pkg_ver, lang=lang),
    }


def render_home_page() -> None:
    """Render the DockStudio start page showing project changelog and build/runtime metadata."""
    lang = get_lang()
    info = _get_build_info(lang)

    st.title("🧬 DockStudio")
    st.caption(
        tr(
            "RCSB PDB 검색·업로드 → OpenMM/PDBFixer pH 7.4 전처리 → AutoDock Vina 단일·배치 도킹 → "
            "대칭형 PPI & PROTAC 삼중복합체 도킹 → 3Dmol.js 세분화 상호작용 분석 → OpenMM MD 연동",
            "RCSB PDB Search & Upload → OpenMM/PDBFixer pH 7.4 Prep → AutoDock Vina Single & Batch Docking → "
            "Symmetric PPI & PROTAC Ternary Complex Docking → 3Dmol.js Granular Interaction Analysis → OpenMM MD Bridge",
            lang,
        )
    )
    st.info(
        tr(
            "왼쪽 메뉴에서 **1~7번 작업 단계**를 선택하거나, 왼쪽 하단 **Example** 버튼(`1HSG`, `5T35`)으로 "
            "검증용 벤치마크 구조를 바로 불러와 시작할 수 있습니다.",
            "Choose a workflow step (**1–7**) from the left sidebar, or click an **Example** button (`1HSG`, `5T35`) "
            "at the bottom-left to load a verified benchmark structure right away.",
            lang,
        )
    )

    st.divider()
    st.subheader(tr("빌드 및 실행 환경 정보", "Build & Runtime Environment", lang))
    m1, m2, m3, m4 = st.columns(4)
    m1.metric(tr("버전", "Version", lang), f"v{info['app_version']}")
    m2.metric(
        tr("빌드 커밋", "Build Commit", lang),
        f"{info['commit_hash']} (#{info['commit_count']})",
        help=f"Branch: {info['branch_name']}",
    )
    m3.metric(tr("최근 빌드 일시", "Last Build", lang), str(info["commit_date"]))
    m4.metric(tr("런타임", "Runtime", lang), f"Python {info['python_version']}")

    st.caption(
        tr(
            f"실행 플랫폼: `{info['os_label']}` ({info['arch']}) · 저장소 브랜치: `{info['branch_name']}`",
            f"Platform: `{info['os_label']}` ({info['arch']}) · Git Branch: `{info['branch_name']}`",
            lang,
        )
    )

    with st.expander(tr("설치된 핵심 계산화학 엔진 버전", "Installed Computational Chemistry Engines", lang), expanded=True):
        st.dataframe(
            pd.DataFrame(info["engine_rows"]),
            width="stretch",
            hide_index=True,
        )

    st.divider()
    st.subheader(tr("업데이트 내역", "Release History", lang))
    changelog_rows = get_changelog_rows(lang)
    col_cfg = (
        {
            "Phase": st.column_config.TextColumn("Phase", width="small"),
            "Highlights": st.column_config.TextColumn("Highlights", width="medium"),
            "Details": st.column_config.TextColumn("Details", width="large"),
        }
        if lang == LANG_EN
        else {
            "단계": st.column_config.TextColumn("단계", width="small"),
            "주요 업데이트": st.column_config.TextColumn("주요 업데이트", width="medium"),
            "상세 내용": st.column_config.TextColumn("상세 내용", width="large"),
        }
    )
    st.dataframe(
        pd.DataFrame(changelog_rows),
        width="stretch",
        hide_index=True,
        column_config=col_cfg,
    )


def main() -> None:
    st.set_page_config(page_title="DockStudio", page_icon="🧬", layout="wide")

    st.markdown(
        """
        <style>
        section[data-testid="stSidebar"] .stButton > button {
            justify-content: flex-start;
            text-align: left;
            padding-left: 0.75rem;
        }
        section[data-testid="stSidebar"] .st-key-nav_brand_home button {
            border: none !important;
            background: transparent !important;
            box-shadow: none !important;
            padding: 0.45rem 0.1rem !important;
            justify-content: center !important;
            text-align: center !important;
            min-height: 3.5rem !important;
        }
        section[data-testid="stSidebar"] .st-key-nav_brand_home button p,
        section[data-testid="stSidebar"] .st-key-nav_brand_home button span,
        section[data-testid="stSidebar"] .st-key-nav_brand_home button div[data-testid="stMarkdownContainer"] p {
            font-size: 2.2rem !important;
            font-weight: 800 !important;
            line-height: 1.15 !important;
            letter-spacing: -0.02em !important;
            white-space: nowrap !important;
        }
        section[data-testid="stSidebar"] .st-key-nav_brand_home button:hover {
            background: rgba(255, 255, 255, 0.06) !important;
        }
        section[data-testid="stSidebar"] .st-key-lang_kr button,
        section[data-testid="stSidebar"] .st-key-lang_en button {
            justify-content: center !important;
            text-align: center !important;
            padding: 0.2rem 0.4rem !important;
            min-height: 2.0rem !important;
            font-weight: 600 !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    for key, default in [
        ("lang", LANG_KR),
        ("active_page", "home"),
        ("search_hits", []),
        ("selected_pdb_id", "1HSG"),
        ("uploaded_pdb_path", None),
        ("prepared_receptor", None),
        ("prepared_ligand", None),
        ("docking_result", None),
        ("detected_pockets", []),
        ("docking_box", None),
        ("box_version", 0),
        ("batch_summary", None),
        ("batch_smiles_text", ""),
        ("ppi_a_label", None),
        ("ppi_a_pdb", None),
        ("ppi_a_lig_label", None),
        ("ppi_a_lig_sdf", None),
        ("ppi_b_label", None),
        ("ppi_b_pdb", None),
        ("ppi_b_lig_label", None),
        ("ppi_b_lig_sdf", None),
        ("ppi_result", None),
        ("protac_poi_label", None),
        ("protac_poi_pdb", None),
        ("protac_wha_label", None),
        ("protac_wha_sdf", None),
        ("protac_e3_label", None),
        ("protac_e3_pdb", None),
        ("protac_whb_label", None),
        ("protac_whb_sdf", None),
        ("protac_smiles_input", ""),
        ("protac_ref_e3_pdb", None),
        ("protac_ref_sdf", None),
        ("protac_result", None),
        ("protac_linker_screen_result", None),
        ("md_traj_analysis", None),
    ]:
        if key not in st.session_state:
            st.session_state[key] = default

    lang = get_lang()

    with st.sidebar:
        if st.button("🧬 DockStudio", key="nav_brand_home", width="stretch"):
            st.session_state["active_page"] = "home"
            st.rerun()

        lc_kr, lc_en = st.columns(2)
        if lc_kr.button(
            "🇰🇷 KR",
            key="lang_kr",
            type="primary" if lang == LANG_KR else "secondary",
            width="stretch",
        ):
            if lang != LANG_KR:
                st.session_state["lang"] = LANG_KR
                st.rerun()
        if lc_en.button(
            "🇺🇸 EN",
            key="lang_en",
            type="primary" if lang == LANG_EN else "secondary",
            width="stretch",
        ):
            if lang != LANG_EN:
                st.session_state["lang"] = LANG_EN
                st.rerun()

        st.divider()

        current_page = st.session_state["active_page"]
        for page_key, page_label in get_nav_items(lang):
            if st.button(
                page_label,
                key=f"nav_{page_key}",
                type="primary" if current_page == page_key else "secondary",
                width="stretch",
            ):
                st.session_state["active_page"] = page_key
                st.rerun()

        st.divider()
        st.subheader("Example")
        if st.button("1HSG (HIV-1 Protease / MK1)", width="stretch"):
            st.session_state["selected_pdb_id"] = "1HSG"
            st.session_state["uploaded_pdb_path"] = None
            with st.spinner(tr("1HSG 다운로드 및 pH 7.4 전처리 중...", "Downloading 1HSG & running pH 7.4 prep...", lang)):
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
                st.session_state["detected_pockets"] = []
                st.session_state["docking_box"] = rec.suggested_box
                st.session_state["box_version"] += 1
                st.session_state["batch_summary"] = None
            st.success(
                tr(
                    "1HSG 전처리 완료! [2. 구조 전처리], [3. 단일 Docking], 또는 [4. 배치 스크리닝]으로 이동하세요.",
                    "1HSG ready! Go to [2. Prep & Pocket/Ligand], [3. Single Docking], or [4. Batch Screening].",
                    lang,
                )
            )

        if st.button("5T35 (BRD4 + VHL / MZ1 PROTAC)", width="stretch"):
            with st.spinner(tr("5T35 (BRD4+JQ1 / VHL+VH032 / MZ1) 준비 중...", "Preparing 5T35 (BRD4+JQ1 / VHL+VH032 / MZ1)...", lang)):
                ex = prepare_5t35_example(WORK_ROOT / "example_5t35")
                # Populate Tab 5 (PPI / Molecular Glue)
                st.session_state["ppi_a_label"] = ex["poi_label"]
                st.session_state["ppi_a_pdb"] = ex["poi_pdb"]
                st.session_state["ppi_a_lig_label"] = ex["warhead_a_label"]
                st.session_state["ppi_a_lig_sdf"] = ex["warhead_a_sdf"]
                st.session_state["ppi_b_label"] = ex["e3_label"]
                st.session_state["ppi_b_pdb"] = ex["e3_pdb"]
                st.session_state["ppi_b_lig_label"] = ex["warhead_b_label"]
                st.session_state["ppi_b_lig_sdf"] = ex["warhead_b_sdf"]
                st.session_state["ppi_result"] = None
                # Populate Tab 6 (PROTAC Ternary Complex)
                st.session_state["protac_poi_label"] = ex["poi_label"]
                st.session_state["protac_poi_pdb"] = ex["poi_pdb"]
                st.session_state["protac_wha_label"] = ex["warhead_a_label"]
                st.session_state["protac_wha_sdf"] = ex["warhead_a_sdf"]
                st.session_state["protac_e3_label"] = ex["e3_label"]
                st.session_state["protac_e3_pdb"] = ex["e3_pdb"]
                st.session_state["protac_whb_label"] = ex["warhead_b_label"]
                st.session_state["protac_whb_sdf"] = ex["warhead_b_sdf"]
                st.session_state["protac_smiles_input"] = ex["protac_smiles"]
                st.session_state["protac_ref_e3_pdb"] = ex["reference_e3_pdb"]
                st.session_state["protac_ref_sdf"] = ex["reference_protac_sdf"]
                st.session_state["protac_result"] = None
            st.success(
                tr(
                    "5T35 예제 준비 완료! [5. PPI 분석] 또는 [6. PROTAC 삼중복합체]로 이동하세요.",
                    "5T35 example ready! Go to [5. PPI Analysis] or [6. PROTAC Ternary].",
                    lang,
                )
            )

    active_page = st.session_state["active_page"]

    # ------------------------------------------------------------------
    # HOME: DockStudio Start Page (Changelog & Build Info)
    # ------------------------------------------------------------------
    if active_page == "home":
        render_home_page()

    # ------------------------------------------------------------------
    # TAB 1: RCSB PDB Search & Local PDB/mmCIF Upload
    # ------------------------------------------------------------------
    elif active_page == "tab1":
        st.subheader(tr("RCSB PDB 단백질 구조 검색", "RCSB PDB Structure Search", lang))
        col_q, col_res, col_n = st.columns([4, 1.5, 1.5])
        default_query = (
            "1HSG"
            if st.session_state["uploaded_pdb_path"]
            else st.session_state["selected_pdb_id"]
        )
        query = col_q.text_input(
            tr("키워드 또는 4자리 PDB ID", "Keyword or 4-letter PDB ID", lang),
            value=default_query,
            placeholder=tr("예: 1HSG, HIV-1 protease, EGFR kinase", "e.g., 1HSG, HIV-1 protease, EGFR kinase", lang),
        )
        max_res = col_res.number_input(tr("최대 해상도 (Å)", "Max Resolution (Å)", lang), min_value=0.0, max_value=10.0, value=3.0, step=0.5)
        max_rows = col_n.number_input(tr("결과 개수", "Max Results", lang), min_value=1, max_value=30, value=10, step=1)

        if st.button(tr("🔍 RCSB PDB 검색", "🔍 Search RCSB PDB", lang), type="primary"):
            with st.spinner(tr("RCSB PDB 검색 중...", "Searching RCSB PDB...", lang)):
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
                        tr("해상도 (Å)", "Resolution (Å)", lang): h.resolution,
                        tr("실험법", "Method", lang): h.experimental_method,
                        tr("리간드", "Ligands", lang): ", ".join(h.ligands[:5]),
                        tr("제목", "Title", lang): h.title,
                    }
                    for h in hits
                ]
            )
            st.dataframe(df_hits, width="stretch", hide_index=True)

            chosen = st.selectbox(
                tr("전처리할 PDB ID 선택", "Select PDB ID for Preparation", lang),
                options=[h.pdb_id for h in hits],
                index=0,
            )
            if st.button(tr("이 PDB 선택하기", "Select This PDB", lang)):
                st.session_state["selected_pdb_id"] = chosen
                st.session_state["uploaded_pdb_path"] = None
                st.session_state["prepared_receptor"] = None
                st.session_state["prepared_ligand"] = None
                st.session_state["docking_result"] = None
                st.success(
                    tr(
                        f"`{chosen}` 선택 완료 — [2. 구조 전처리 & 포켓/리간드] 탭에서 전처리를 진행하세요.",
                        f"Selected `{chosen}` — proceed to [2. Prep & Pocket / Ligand].",
                        lang,
                    )
                )
        else:
            st.info(
                tr(
                    "검색어를 입력하고 검색 버튼을 누르거나, 아래에서 로컬 PDB/mmCIF 파일을 직접 업로드하세요.",
                    "Enter a query and click Search, or upload a local PDB/mmCIF file below.",
                    lang,
                )
            )

        st.divider()
        st.subheader(tr("📁 로컬 PDB / mmCIF 파일 업로드", "📁 Upload Local PDB / mmCIF File", lang))
        st.caption(
            tr(
                "직접 보유한 결정 구조, AlphaFold/Boltz 예측 구조, 변이체 단백질 파일(.pdb, .cif, .mmcif)을 바로 불러올 수 있습니다.",
                "Load custom crystal structures, AlphaFold/Boltz/Chai predictions, or mutant structures (.pdb, .cif, .mmcif).",
                lang,
            )
        )
        uploaded_pdb = st.file_uploader(
            tr("단백질 구조 파일 선택 (.pdb, .cif, .mmcif)", "Choose Protein Structure File (.pdb, .cif, .mmcif)", lang),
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
                else tr("감지된 공결정 리간드 없음 (Apo 구조)", "No co-crystal ligand detected (Apo structure)", lang)
            )
            st.info(
                tr(
                    f"**업로드됨:** `{uploaded_pdb.name}` ({len(uploaded_pdb.getvalue()) / 1024:.1f} KB) · **공결정 리간드:** {lig_summary}",
                    f"**Uploaded:** `{uploaded_pdb.name}` ({len(uploaded_pdb.getvalue()) / 1024:.1f} KB) · **Co-crystal Ligands:** {lig_summary}",
                    lang,
                )
            )

            ub1, ub2 = st.columns(2)
            if ub1.button(tr("📁 이 파일 선택하기", "📁 Select This File", lang), width="stretch"):
                st.session_state["selected_pdb_id"] = uploaded_pdb.name
                st.session_state["uploaded_pdb_path"] = str(saved_path.resolve())
                st.session_state["prepared_receptor"] = None
                st.session_state["prepared_ligand"] = None
                st.session_state["docking_result"] = None
                st.success(
                    tr(
                        f"`{uploaded_pdb.name}` 선택 완료 — [2. 구조 전처리 & 포켓/리간드] 탭에서 전처리를 진행하세요.",
                        f"Selected `{uploaded_pdb.name}` — proceed to [2. Prep & Pocket / Ligand].",
                        lang,
                    )
                )

            if ub2.button(tr("⚡ 업로드 파일 바로 pH 7.4 전처리", "⚡ Quick pH 7.4 Prep Now", lang), type="primary", width="stretch"):
                safe_dir = re.sub(r"[^A-Za-z0-9_-]+", "_", saved_path.stem).strip("_") or "uploaded"
                with st.spinner(tr(f"`{uploaded_pdb.name}` OpenMM pH 7.4 전처리 중...", f"Preparing `{uploaded_pdb.name}` with OpenMM at pH 7.4...", lang)):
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
                    st.session_state["detected_pockets"] = []
                    st.session_state["docking_box"] = rec.suggested_box
                    st.session_state["box_version"] += 1
                    st.session_state["batch_summary"] = None
                st.success(
                    tr(
                        f"`{uploaded_pdb.name}` 전처리 완료 ({rec.backend}) — [2. 구조 전처리], [3. 단일 Docking], 또는 [4. 배치 스크리닝] 탭으로 이동하세요.",
                        f"`{uploaded_pdb.name}` prepared ({rec.backend}) — proceed to Tab 2, 3, or 4.",
                        lang,
                    )
                )

    # ------------------------------------------------------------------
    # TAB 2: Receptor Prep, Ligand Input & Docking Box
    # ------------------------------------------------------------------
    elif active_page == "tab2":
        st.subheader(tr("단백질 전처리 (PDBFixer + OpenMM pH 7.4)", "Protein Preparation (PDBFixer + OpenMM pH 7.4)", lang))
        uploaded_path_str: Optional[str] = st.session_state["uploaded_pdb_path"]
        using_local_file = bool(uploaded_path_str and Path(uploaded_path_str).exists())

        if using_local_file:
            info_c, sw_c = st.columns([4, 1.5], vertical_alignment="center")
            info_c.info(
                tr(
                    f"📁 업로드된 로컬 파일 사용 중: **`{st.session_state['selected_pdb_id']}`**",
                    f"📁 Using uploaded local file: **`{st.session_state['selected_pdb_id']}`**",
                    lang,
                )
            )
            if sw_c.button(tr("🔄 RCSB ID 입력으로 전환", "🔄 Switch to RCSB ID", lang), width="stretch"):
                st.session_state["uploaded_pdb_path"] = None
                st.session_state["selected_pdb_id"] = "1HSG"
                st.rerun()

        cur_rec_prev: Optional[PreparedReceptor] = st.session_state["prepared_receptor"]
        c1, c2, c3, c4 = st.columns([1.8, 1.1, 1.4, 1.7])
        if using_local_file:
            c1.text_input(tr("로컬 구조 파일", "Local Structure File", lang), value=st.session_state["selected_pdb_id"], disabled=True)
            pdb_id_input = st.session_state["selected_pdb_id"]
        else:
            pdb_id_input = c1.text_input("PDB ID", value=st.session_state["selected_pdb_id"])
        ph_val = c2.number_input(tr("목표 pH", "Target pH", lang), min_value=4.0, max_value=10.0, value=7.4, step=0.2)
        lig_res_hint = c3.text_input(
            tr("공결정 리간드 ID (선택)", "Co-crystal Ligand ID (opt.)", lang),
            value="MK1" if (not using_local_file and pdb_id_input.upper() == "1HSG") else "",
        )
        chain_hint_default = (
            ", ".join(cur_rec_prev.selected_chains)
            if (cur_rec_prev and cur_rec_prev.pdb_id == pdb_id_input.strip().upper() and cur_rec_prev.selected_chains != cur_rec_prev.available_chains)
            else ""
        )
        chains_text = c4.text_input(
            tr("유지할 체인 (비우면 전체, 예: A)", "Keep Chains (blank=all, e.g. A)", lang),
            value=chain_hint_default,
            help=tr(
                "동종 다량체(예: 4량체 1SWB)나 비대칭 단위에 복수 체인이 있을 때 'A'만 지정하면 가짜 빈공간 오탐을 방지합니다.",
                "Specify a monomer chain (e.g., 'A') on homo-multimers like 1SWB to avoid false inter-chain pockets.",
                lang,
            ),
        )

        opt1, opt2, opt3, opt4 = st.columns([1.4, 1.4, 1.6, 1.4])
        keep_metals = opt1.checkbox(
            tr("촉매 금속 이온 유지 (Zn/Mg/Fe)", "Keep Catalytic Metals (Zn/Mg/Fe)", lang),
            value=True,
            help=tr(
                "Carbonic Anhydrase II(Zn²⁺), 키나아제(Mg²⁺) 등 금속효소의 활성 부위 금속 이온을 보존합니다.",
                "Retains active-site catalytic metal ions (e.g., Zn²⁺ in CA-II, Mg²⁺ in kinases).",
                lang,
            ),
        )
        keep_waters = opt2.checkbox(
            tr("포켓 보존 물분자(HOH) 유지", "Keep Pocket Waters (HOH)", lang),
            value=False,
            help=tr(
                "공결정 리간드 주변 5.5 Å 이내의 보존 결정수(BRD4/HSP90 등)를 함께 유지합니다.",
                "Retains conserved crystallographic waters within 5.5 Å of the co-crystal ligand (e.g., BRD4/HSP90).",
                lang,
            ),
        )
        keep_cofactors_txt = opt3.text_input(
            tr("추가 보조인자 유지 (선택, 예: HEM,NAD)", "Keep Cofactors (opt., e.g. HEM,NAD)", lang),
            value="",
        )
        max_model_n = cur_rec_prev.num_models if (cur_rec_prev and cur_rec_prev.pdb_id == pdb_id_input.strip().upper()) else 50
        model_index = opt4.number_input(
            tr(f"NMR 모델 번호 (1~{max_model_n})", f"NMR Model Index (1–{max_model_n})", lang),
            min_value=1,
            max_value=max(1, int(max_model_n)),
            value=int(cur_rec_prev.selected_model) if (cur_rec_prev and cur_rec_prev.pdb_id == pdb_id_input.strip().upper()) else 1,
            step=1,
            help=tr(
                "다중 모델 NMR 구조(예: 1Z1M 24모델)에서 특정 컨포메이션을 선택해 전처리할 수 있습니다.",
                "Select a specific model from multi-model NMR ensembles (e.g., 1Z1M with 24 models).",
                lang,
            ),
        )

        prep_btn_label = (
            tr("⚙️ 업로드 단백질 전처리 실행", "⚙️ Prepare Uploaded Protein", lang)
            if using_local_file
            else tr("⚙️ 단백질 다운로드 & 전처리 실행", "⚙️ Download & Prepare Protein", lang)
        )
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

            sel_chains_list = [c.strip().upper() for c in re.split(r"[,\s]+", chains_text) if c.strip()] or None
            keep_cof_set = {r.strip().upper() for r in re.split(r"[,\s]+", keep_cofactors_txt) if r.strip()} or None

            with st.spinner(
                tr(
                    f"`{display_label}` OpenMM pH {ph_val:.1f} 양성자화 중...",
                    f"Protonating `{display_label}` with OpenMM at pH {ph_val:.1f}...",
                    lang,
                )
            ):
                rec = prepare_receptor(
                    pdb_id_or_path=target_input,
                    work_dir=target_work_dir,
                    ph=float(ph_val),
                    ligand_resname=lig_res_hint.strip().upper() or None,
                    chains=sel_chains_list,
                    model_index=int(model_index),
                    keep_metals=bool(keep_metals),
                    keep_waters=bool(keep_waters),
                    keep_resnames=keep_cof_set,
                )
                st.session_state["selected_pdb_id"] = display_label
                st.session_state["prepared_receptor"] = rec
                st.session_state["docking_result"] = None
                st.session_state["detected_pockets"] = []
                st.session_state["docking_box"] = rec.suggested_box
                st.session_state["box_version"] += 1
                st.session_state["batch_summary"] = None
            st.success(tr(f"`{display_label}` 전처리 완료 ({rec.backend})", f"`{display_label}` prepared ({rec.backend})", lang))

        rec: Optional[PreparedReceptor] = st.session_state["prepared_receptor"]
        if rec is not None:
            m1, m2, m3, m4 = st.columns(4)
            m1.metric(tr("유지 체인 / 모델", "Chains / Model", lang), f"{','.join(rec.selected_chains)} (M#{rec.selected_model}/{rec.num_models})")
            m2.metric(tr("총 수소 / 극성 HD", "Total H / Polar HD", lang), f"{rec.total_hydrogens} / {rec.polar_hd_donors}")
            m3.metric(
                tr("유지 금속·보조인자", "Kept Metals / Cofactors", lang),
                ", ".join(rec.kept_metals_cofactors) if rec.kept_metals_cofactors else tr("없음", "None", lang),
            )
            m4.metric(tr("백엔드", "Backend", lang), "OpenMM AMBER14" if "openmm" in rec.backend else rec.backend)

            if len(rec.available_chains) > 1 and len(rec.selected_chains) > 1:
                st.info(
                    tr(
                        f"💡 이 구조에는 복수 체인(`{', '.join(rec.available_chains)}`)이 포함되어 있습니다. "
                        "Apo 포켓 자동 탐지 시 단량체 체인(예: `A`)만 선택해 전처리하면 다량체 사이 가짜 빈공간 오탐을 줄일 수 있습니다.",
                        f"💡 Multiple chains detected (`{', '.join(rec.available_chains)}`). "
                        "For Apo pocket detection, keeping a single monomer chain (e.g., `A`) avoids false inter-subunit cavities.",
                        lang,
                    )
                )
            if rec.num_models > 1:
                st.info(
                    tr(
                        f"🧬 NMR 다중 모델 구조({rec.num_models}개 모델)가 감지되었습니다! "
                        "3번 탭의 **Ensemble 도킹**으로 여러 모델을 한 번에 비교 탐색할 수 있습니다.",
                        f"🧬 Multi-model NMR ensemble detected ({rec.num_models} models)! "
                        "Use **Ensemble Docking** in Tab 3 to dock across multiple conformations at once.",
                        lang,
                    )
                )

            if rec.detected_ligands:
                st.markdown(tr("**감지된 공결정 리간드:**", "**Detected Co-crystal Ligands:**", lang))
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
                st.dataframe(pd.DataFrame(lig_rows), width="stretch", hide_index=True)

            st.divider()
            st.subheader(tr("리간드 입력 (디자인한 분자 또는 공결정 Redocking)", "Ligand Input (Designed Molecule or Redocking)", lang))
            lm_c1, lm_c2 = st.columns([2.4, 1.6], vertical_alignment="center")
            lig_mode_labels = {
                "smiles": tr("SMILES 직접 입력 (또는 공결정 SMILES)", "SMILES Input (or Co-crystal SMILES)", lang),
                "sdf": tr("SDF 파일 업로드", "Upload SDF File", lang),
            }
            lig_mode = lm_c1.radio(
                tr("리간드 입력 방식", "Ligand Input Mode", lang),
                options=["smiles", "sdf"],
                format_func=lambda k: lig_mode_labels[k],
                horizontal=True,
                key="tab2_lig_mode",
            )
            apply_ph = lm_c2.checkbox(
                tr(f"pH {rec.ph:.1f} 자동 이온화 (Dimorphite-DL)", f"pH {rec.ph:.1f} Auto-Ionization (Dimorphite-DL)", lang),
                value=True,
                help=tr(
                    "카복실산(-COO⁻), 지방족 아민(-NH₃⁺) 등 생리적 pH 전하 상태를 자동 생성하고 미소상태를 선택할 수 있습니다.",
                    "Automatically generates physiological pH protonation microstates (e.g., -COO⁻, -NH₃⁺).",
                    lang,
                ),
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

            if lig_mode == "smiles":
                lc1, lc2 = st.columns([3, 1.5])
                smiles_in = lc1.text_input(tr("리간드 SMILES", "Ligand SMILES", lang), value=default_smiles)
                lig_name_in = lc2.text_input(tr("리간드 이름", "Ligand Name", lang), value=default_lig_name)

                chosen_micro_smi: Optional[str] = None
                if apply_ph and smiles_in.strip():
                    try:
                        has_metal = bool(rec.kept_metals_cofactors)
                        ms_list = enumerate_ph_microstates(
                            smiles_in.strip(),
                            ph=rec.ph,
                            max_states=6,
                            include_metal_zbg=has_metal,
                        )
                        if len(ms_list) > 1:
                            ms_idx = st.selectbox(
                                tr(
                                    f"pH {rec.ph:.1f} 이온화 미소상태 선택 ({len(ms_list)}개 후보)",
                                    f"Select pH {rec.ph:.1f} Ionization Microstate ({len(ms_list)} states)",
                                    lang,
                                ),
                                options=list(range(len(ms_list))),
                                format_func=lambda i: (
                                    f"#{i + 1} (q={int(ms_list[i]['net_charge']):+d}"
                                    f"{tr(', 기본 권장', ', default', lang) if ms_list[i]['is_default'] else ''}"
                                    f"{', ' + str(ms_list[i]['zbg_note']) if ms_list[i].get('zbg_note') else ''}"
                                    f") — {str(ms_list[i]['smiles'])[:70]}"
                                ),
                            )
                            chosen_micro_smi = str(ms_list[ms_idx]["smiles"])
                    except Exception:
                        pass

                if st.button(tr("🧪 3D Conformer 생성 & PDBQT 준비", "🧪 Generate 3D Conformer & PDBQT", lang)):
                    with st.spinner(
                        tr(
                            "pH 이온화 + RDKit ETKDGv3 + MMFF94s + Meeko 변환 중...",
                            "Running pH ionization + RDKit ETKDGv3 + MMFF94s + Meeko...",
                            lang,
                        )
                    ):
                        lig = prepare_ligand_from_smiles(
                            smiles=smiles_in,
                            name=lig_name_in,
                            output_dir=WORK_ROOT / rec.pdb_id,
                            ph=rec.ph,
                            apply_ph_protonation=apply_ph,
                            selected_microstate_smiles=chosen_micro_smi,
                        )
                        st.session_state["prepared_ligand"] = lig
                    st.success(
                        tr(
                            f"리간드 `{lig.name}` 준비 완료 (Heavy atoms: {lig.num_heavy_atoms}, 회전결합: {lig.num_rotatable_bonds}, Net Charge: {lig.net_charge:+d})",
                            f"Ligand `{lig.name}` ready (Heavy atoms: {lig.num_heavy_atoms}, Rotatable bonds: {lig.num_rotatable_bonds}, Net Charge: {lig.net_charge:+d})",
                            lang,
                        )
                    )
            else:
                uploaded = st.file_uploader(tr("SDF 파일 업로드", "Upload SDF File", lang), type=["sdf", "mol"])
                if uploaded is not None and st.button(tr("🧪 업로드 SDF 준비", "🧪 Prepare Uploaded SDF", lang)):
                    tmp_sdf = WORK_ROOT / rec.pdb_id / uploaded.name
                    tmp_sdf.parent.mkdir(parents=True, exist_ok=True)
                    tmp_sdf.write_bytes(uploaded.getvalue())
                    with st.spinner(tr("SDF 로드 & Meeko 변환 중...", "Loading SDF & converting via Meeko...", lang)):
                        lig = prepare_ligand_from_sdf(
                            sdf_path=tmp_sdf,
                            output_dir=WORK_ROOT / rec.pdb_id,
                            ph=rec.ph,
                            apply_ph_protonation=apply_ph,
                        )
                        st.session_state["prepared_ligand"] = lig
                    st.success(
                        tr(
                            f"리간드 `{lig.name}` 준비 완료 (회전결합: {lig.num_rotatable_bonds}, Net Charge: {lig.net_charge:+d})",
                            f"Ligand `{lig.name}` ready (Rotatable bonds: {lig.num_rotatable_bonds}, Net Charge: {lig.net_charge:+d})",
                            lang,
                        )
                    )

            cur_lig: Optional[PreparedLigand] = st.session_state["prepared_ligand"]
            if cur_lig is not None:
                props = compute_ligand_properties(cur_lig.smiles)
                if props is not None:
                    pm1, pm2, pm3, pm4, pm5, pm6 = st.columns(6)
                    pm1.metric(tr("순전하 (pH)", "Net Charge", lang), f"{props.net_charge:+d}")
                    pm2.metric(tr("회전 결합", "Rot. Bonds", lang), f"{cur_lig.num_rotatable_bonds}")
                    pm3.metric("MW", f"{props.mw:.1f}")
                    pm4.metric("cLogP", f"{props.clogp:.2f}")
                    pm5.metric("TPSA", f"{props.tpsa:.1f} Å²")
                    pm6.metric(
                        "Lipinski Ro5",
                        "✅ Pass"
                        if props.lipinski_pass
                        else tr(f"⚠️ 위반 {props.lipinski_violations}", f"⚠️ {props.lipinski_violations} viol.", lang),
                    )
                comp_warn = format_complexity_warn(cur_lig.num_rotatable_bonds, lang)
                if comp_warn:
                    st.warning(f"⚠️ {comp_warn}")
                if cur_lig.ph_protonated and cur_lig.input_smiles and cur_lig.smiles != cur_lig.input_smiles:
                    st.caption(
                        tr(
                            f"이온화 반영 SMILES (pH {cur_lig.ph:.1f}): `{cur_lig.smiles}`",
                            f"Ionized SMILES (pH {cur_lig.ph:.1f}): `{cur_lig.smiles}`",
                            lang,
                        )
                    )

            st.divider()
            st.subheader(tr("결합 부위(Docking Box) 설정 & Apo 포켓 자동 탐지", "Binding Site (Docking Box) & Apo Pocket Detection", lang))

            pk_c1, pk_c2 = st.columns([1.8, 3.2], vertical_alignment="center")
            if pk_c1.button(tr("🔎 결합 포켓 자동 탐지 (Druggability)", "🔎 Detect Binding Pockets (Druggability)", lang), width="stretch"):
                with st.spinner(
                    tr(
                        "SAS 3.1 Å LIGSITE PSP + 소수성·방향족 Druggability 포켓 탐색 중...",
                        "Running SAS 3.1 Å LIGSITE PSP + chemical druggability pocket scan...",
                        lang,
                    )
                ):
                    detected_pockets = detect_binding_pockets(rec.receptor_pdb_path, top_n=5)
                    st.session_state["detected_pockets"] = detected_pockets
                if detected_pockets:
                    st.success(
                        tr(
                            f"상위 결합 포켓 {len(detected_pockets)}개를 탐지했습니다!",
                            f"Detected top {len(detected_pockets)} binding pockets!",
                            lang,
                        )
                    )
                else:
                    st.warning(
                        tr(
                            "뚜렷한 매몰 포켓을 찾지 못했습니다. 좌표를 직접 지정해 주세요.",
                            "No buried pocket found. Please set Docking Box coordinates manually.",
                            lang,
                        )
                    )
            pk_c2.caption(
                tr(
                    "소수성·방향족·극성 앵커·금속이온을 함께 반영하는 Druggability 스코어로 얕은 Apo 포켓도 우선 탐지합니다.",
                    "Chemical druggability scoring (hydrophobic/aromatic/polar/metal anchors) prioritizes true ligandable Apo pockets.",
                    lang,
                )
            )

            pockets: List[DetectedPocket] = st.session_state["detected_pockets"]
            if pockets:
                st.dataframe(
                    pd.DataFrame(
                        [
                            {
                                "Pocket": f"#{p.rank}",
                                "Druggability (0–1)": p.druggability_score,
                                "Score": p.score,
                                tr("부피 (Å³)", "Volume (Å³)", lang): p.volume_a3,
                                tr("매몰도 (/7)", "Buriedness (/7)", lang): p.buriedness,
                                "Center (X, Y, Z)": f"({p.center[0]:.2f}, {p.center[1]:.2f}, {p.center[2]:.2f})",
                                tr("주요 포켓 잔기", "Lining Residues", lang): ", ".join(p.lining_residues[:8]),
                            }
                            for p in pockets
                        ]
                    ),
                    width="stretch",
                    hide_index=True,
                )
                ap1, ap2 = st.columns([2, 1.5], vertical_alignment="bottom")
                chosen_pk_idx = ap1.selectbox(
                    tr("Docking Box에 적용할 탐지 포켓 선택", "Choose Detected Pocket for Docking Box", lang),
                    options=list(range(len(pockets))),
                    format_func=lambda i: (
                        f"Pocket #{pockets[i].rank} — Druggability {pockets[i].druggability_score:.2f}, "
                        f"Score {pockets[i].score:.0f}, {tr('부피', 'Vol', lang)} {pockets[i].volume_a3:.0f} Å³ ({', '.join(pockets[i].lining_residues[:4])})"
                    ),
                )
                if ap2.button(tr("✅ 선택한 포켓을 Docking Box에 적용", "✅ Apply Selected Pocket to Box", lang), type="primary", width="stretch"):
                    st.session_state["docking_box"] = pockets[chosen_pk_idx].to_docking_box()
                    st.session_state["box_version"] += 1
                    st.rerun()

            active_box: DockingBox = st.session_state["docking_box"] or rec.suggested_box
            bv = st.session_state["box_version"]
            bc1, bc2, bc3, bc4 = st.columns(4)
            cx = bc1.number_input("Center X (Å)", value=float(active_box.center[0]), step=0.5, key=f"bx_{bv}")
            cy = bc2.number_input("Center Y (Å)", value=float(active_box.center[1]), step=0.5, key=f"by_{bv}")
            cz = bc3.number_input("Center Z (Å)", value=float(active_box.center[2]), step=0.5, key=f"bz_{bv}")
            box_sz = bc4.slider("Box Size (Å)", min_value=12.0, max_value=36.0, value=float(active_box.size[0]), step=1.0, key=f"bsz_{bv}")
            st.session_state["docking_box"] = DockingBox(center=(cx, cy, cz), size=(box_sz, box_sz, box_sz))

            rec_pdb_text = Path(rec.receptor_pdb_path).read_text(encoding="utf-8")
            ref_text = (
                Path(rec.reference_ligand_sdf_path).read_text(encoding="utf-8")
                if rec.reference_ligand_sdf_path and Path(rec.reference_ligand_sdf_path).exists()
                else None
            )
            st.caption(
                tr(
                    "초록색: 공결정 기준 리간드 | 노란 박스: Docking 탐색 영역",
                    "Green: Reference co-crystal ligand | Yellow box: Docking search region",
                    lang,
                )
            )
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
                lang=lang,
            )

    # ------------------------------------------------------------------
    # TAB 3: Docking Execution & 3D Analysis
    # ------------------------------------------------------------------
    elif active_page == "tab3":
        rec = st.session_state["prepared_receptor"]
        lig = st.session_state["prepared_ligand"]
        if rec is None:
            st.warning(
                tr(
                    "먼저 [2. 구조 전처리 & 포켓/리간드] 탭에서 단백질을 전처리하세요.",
                    "Please prepare a receptor first in [2. Prep & Pocket / Ligand].",
                    lang,
                )
            )
        else:
            if lig is None and rec.selected_ligand and rec.selected_ligand.smiles:
                st.info(
                    tr(
                        "리간드가 아직 준비되지 않았습니다. 실행 버튼을 누르면 공결정 리간드 SMILES로 자동 준비 후 도킹합니다.",
                        "No ligand prepared yet. Clicking Run will auto-prepare the co-crystal ligand SMILES before docking.",
                        lang,
                    )
                )

            rec_exh = 8
            if lig is not None:
                rec_exh, _ = recommended_exhaustiveness(lig.num_rotatable_bonds)
                comp_warn = format_complexity_warn(lig.num_rotatable_bonds, lang)
                if comp_warn:
                    st.warning(f"⚠️ {comp_warn}")

            dc1, dc2, dc3, dc4 = st.columns([1.6, 1.2, 1.0, 1.2])
            exhaustiveness = dc1.slider(
                tr("Exhaustiveness (정밀도 vs 속도)", "Exhaustiveness (Accuracy vs Speed)", lang),
                min_value=2,
                max_value=32,
                value=int(rec_exh),
                step=2,
            )
            n_poses = dc2.slider(tr("출력 포즈 개수", "Number of Poses", lang), min_value=1, max_value=20, value=9)
            seed = dc3.number_input("Random Seed", min_value=1, max_value=99999, value=42)
            sf_labels = {
                "vina": "Vina (Default)",
                "vinardo": tr("Vinardo (수소결합·정전기 강화)", "Vinardo (H-bond / Polar)", lang),
            }
            scoring_fn = dc4.selectbox(
                tr("스코어링 함수", "Scoring Function", lang),
                options=["vina", "vinardo"],
                format_func=lambda k: sf_labels[k],
                key="single_sf",
                help=tr(
                    "Vina는 범용 표준, Vinardo는 극성/수소결합 및 좁은 채널 포켓에서 대안 스코어링으로 유용합니다.",
                    "Vina is the general-purpose standard; Vinardo offers sharper H-bond/polar weighting for narrow/polar pockets.",
                    lang,
                ),
            )

            active_box: DockingBox = st.session_state.get("docking_box") or rec.suggested_box

            # Phase 5: AutoDock4Zn-style Directional Metal Coordination (TZ) Mode
            detected_metal_sites = detect_metal_coordination_sites(
                rec.receptor_pdbqt_path,
                box_center=active_box.center,
                box_size=active_box.size,
            )
            use_metal_coord: Optional[bool] = None
            if detected_metal_sites:
                metal_summary_str = ", ".join(
                    f"{m['label']} ({tr('단백질 배위', 'protein donors', lang)} {m['protein_donors']}{tr('개', '', lang)})"
                    for m in detected_metal_sites
                )
                use_metal_coord = st.checkbox(
                    tr(
                        f"🧲 금속 배위 TZ 스코어링 활성화 (AutoDock4Zn 방식 · 박스 내 탐지: {metal_summary_str})",
                        f"🧲 Enable Metal Coordination TZ Scoring (AutoDock4Zn-style · detected: {metal_summary_str})",
                        lang,
                    ),
                    value=True,
                    help=tr(
                        "활성 부위 촉매 금속 이온(Zn²⁺/Fe/Cu/Mg/Mn 등)의 열린 배위 자리에 방향성 킬레이션 에너지 우물을 추가합니다.",
                        "Injects directional chelation wells at open coordination sites of active-site catalytic metals (Zn²⁺/Fe/Cu/Mg/Mn).",
                        lang,
                    ),
                )

            # P1 + Phase 5: Flexible Side-Chain Docking (--flex) + Live Torsion Budget Guard
            selected_flex_residues: List[str] = []
            with st.expander(
                tr(
                    "🤸 유연 측쇄 도킹 (Flexible Side-Chains, Cryptic/유도적합 대응)",
                    "🤸 Flexible Side-Chain Docking (--flex, Cryptic / Induced-Fit Pockets)",
                    lang,
                ),
                expanded=False,
            ):
                st.caption(
                    tr(
                        "AutoDock Vina 네이티브 `--flex` 모드로 포켓 주변 핵심 잔기 1~4개의 측쇄를 회전 허용합니다 "
                        "(예: IL-2 Cryptic 포켓 `A:PHE42, A:MET39, A:TYR45`).",
                        "Uses native AutoDock Vina `--flex` to allow 1–4 key pocket side chains to rotate "
                        "(e.g., IL-2 cryptic pocket `A:PHE42, A:MET39, A:TYR45`).",
                        lang,
                    )
                )
                flex_cands = list_pocket_flexible_candidates(
                    rec.receptor_pdb_path, center=active_box.center, radius_a=7.5, max_residues=14
                )
                cand_labels = [str(c["label"]) for c in flex_cands]
                chosen_flex = st.multiselect(
                    tr(
                        "포켓 주변 유연 측쇄 선택 (총 회전 자유도 ≤ 16 권장)",
                        "Select Flexible Pocket Side Chains (total DOF ≤ 16 recommended)",
                        lang,
                    ),
                    options=cand_labels,
                    default=[],
                    help=tr(
                        "거리가 가깝고 부피가 큰 측쇄(PHE/TYR/TRP/ARG/MET/LYS 등) 순으로 자동 정렬됩니다.",
                        "Ranked automatically by proximity and steric bulk (PHE/TYR/TRP/ARG/MET/LYS, etc.).",
                        lang,
                    ),
                )
                manual_flex_txt = st.text_input(
                    tr(
                        "직접 잔기 지정 (선택, 쉼표 구분 예: A:PHE42, A:ARG38)",
                        "Manual Residue Spec (optional, comma-separated e.g. A:PHE42, A:ARG38)",
                        lang,
                    ),
                    value="",
                )
                manual_list = [s.strip() for s in re.split(r"[,\s]+", manual_flex_txt) if s.strip()]
                selected_flex_residues = list(dict.fromkeys(chosen_flex + manual_list))
                if selected_flex_residues:
                    lig_rot = lig.num_rotatable_bonds if lig is not None else 0
                    t_budget = evaluate_torsion_budget(
                        ligand_rot_bonds=lig_rot,
                        flex_residues=selected_flex_residues,
                        receptor_pdb=rec.receptor_pdb_path,
                    )
                    per_res_txt = ", ".join(
                        f"{r['label']} (+{r['torsions']})" for r in t_budget["per_residue"]
                    )
                    st.caption(
                        tr(
                            f"선택 측쇄 자유도 분해: `{per_res_txt}` · "
                            f"**총 회전 자유도(DOF) = {t_budget['total_torsions']}개** "
                            f"(리간드 {t_budget['ligand_torsions']} + 측쇄 {t_budget['flex_torsions']}) · "
                            f"권장 exhaustiveness: `{t_budget['recommended_exhaustiveness']}`",
                            f"Side-chain torsion breakdown: `{per_res_txt}` · "
                            f"**Total Rotatable DOF = {t_budget['total_torsions']}** "
                            f"(ligand {t_budget['ligand_torsions']} + side chains {t_budget['flex_torsions']}) · "
                            f"Recommended exhaustiveness: `{t_budget['recommended_exhaustiveness']}`",
                            lang,
                        )
                    )
                    budget_msg = format_torsion_budget_msg(t_budget, lang)
                    if t_budget["level"] == "high":
                        st.error(f"🚨 {budget_msg}")
                    elif t_budget["level"] == "caution":
                        st.warning(f"⚠️ {budget_msg}")
                    else:
                        st.success(f"✅ {budget_msg}")

            # P1 + P2 + Phase 5: Advanced Docking Modes (Multi-Pocket Apo, NMR/OpenMM-MD/Boltz-2 Ensemble, Multi-Microstate)
            with st.expander(
                tr(
                    "🧭 고급 탐색 모드 (Apo 다중 포켓 · NMR/로컬 MD/Boltz-2 Ensemble · 다중 pH 미소상태)",
                    "🧭 Advanced Search Modes (Apo Multi-Pocket · NMR/Local MD/Boltz-2 Ensemble · Multi-pH Microstates)",
                    lang,
                ),
                expanded=False,
            ):
                adv_t1, adv_t2, adv_t3 = st.tabs(
                    [
                        tr("🔎 Apo 다중 포켓 탐색", "🔎 Apo Multi-Pocket", lang),
                        tr("🧬 Ensemble 도킹 (NMR / MD·Boltz-2)", "🧬 Ensemble Docking (NMR / MD·Boltz-2)", lang),
                        tr("⚗️ 다중 pH 미소상태", "⚗️ Multi-pH Microstates", lang),
                    ]
                )

                with adv_t1:
                    st.caption(
                        tr(
                            "Apo 단백질에서 Druggability 상위 포켓(Top-K)에 자동 도킹해 최저 ΔG 포켓을 자동 선별합니다.",
                            "Automatically docks into the Top-K druggable Apo pockets and selects the lowest-ΔG binding site.",
                            lang,
                        )
                    )
                    mp_k = st.slider(
                        tr("탐색할 상위 포켓 수 (Top-K)", "Top-K Pockets to Dock", lang),
                        min_value=2,
                        max_value=5,
                        value=3,
                        key="mp_top_k",
                    )
                    run_mp_clicked = st.button(
                        tr("🔎 Top-K Apo 다중 포켓 자동 도킹 실행", "🔎 Run Top-K Apo Multi-Pocket Docking", lang),
                        width="stretch",
                    )

                with adv_t2:
                    st.caption(
                        tr(
                            "NMR 다중 모델(예: 1Z1M 24모델), 로컬 OpenMM 암묵 용매(OBC2) 단기 MD 이완 스냅샷, "
                            "또는 외부 MD 궤적(.pdb 다중 프레임)·Boltz-2/Chai-1/AlphaFold3 예측 구조들에 일괄 도킹해 최적 컨포메이션을 선별합니다.",
                            "Dock across NMR multi-model ensembles (e.g., 1Z1M), locally generated OpenMM implicit-solvent (OBC2) MD snapshots, "
                            "or uploaded MD trajectories (.pdb) & Boltz-2/Chai-1/AlphaFold3 structures to select the best conformation.",
                            lang,
                        )
                    )
                    ens_mode_labels = {
                        "nmr": tr("현재 구조의 NMR 다중 모델 자동 추출", "Extract NMR Multi-Model Ensemble from Current Structure", lang),
                        "local_md": tr("로컬 OpenMM 단기 MD 컨포머 자동 생성 (OBC2 암묵 용매)", "Generate Local OpenMM Short MD Conformers (OBC2 Implicit Solvent)", lang),
                        "external": tr("외부 MD 궤적(.pdb) · Boltz-2/Chai-1/AF3 스냅샷 업로드", "Upload External MD Trajectory (.pdb) or Boltz-2/Chai-1/AF3 Snapshots", lang),
                    }
                    ens_mode = st.radio(
                        tr("Ensemble 입력 소스", "Ensemble Source", lang),
                        options=["nmr", "local_md", "external"],
                        format_func=lambda k: ens_mode_labels[k],
                        horizontal=False,
                        key="ens_mode_key",
                    )
                    ens_max_models = 4
                    md_n_snaps = 3
                    md_steps = 125
                    md_temp_k = 330.0
                    ens_uploads = None

                    if ens_mode == "nmr":
                        ens_max_models = st.slider(
                            tr("추출할 NMR 대표 모델 수", "Representative NMR Models", lang),
                            min_value=2,
                            max_value=12,
                            value=min(6, max(2, rec.num_models)),
                            key="ens_max_m",
                        )
                    elif ens_mode == "local_md":
                        st.info(
                            tr(
                                "CPU에서 OpenMM `amber14-all + implicit/obc2` (0.9 nm cutoff · 2 fs 안정화)로 Cα 약한 구속 조건 하에 "
                                "단기 Langevin MD를 돌려 포켓 루프와 측쇄가 이완된 컨포머를 빠르게 생성합니다.",
                                "Runs fast OpenMM `amber14-all + implicit/obc2` (0.9 nm cutoff, 2 fs stabilized) Langevin MD on CPU "
                                "with gentle Cα restraints to relax pocket loops and side chains.",
                                lang,
                            )
                        )
                        mc1, mc2, mc3 = st.columns(3)
                        md_n_snaps = mc1.slider(tr("생성 스냅샷 수", "Snapshots", lang), min_value=2, max_value=6, value=3, key="md_n_snaps")
                        md_steps = mc2.slider(tr("스냅샷당 MD 스텝 (2 fs/step)", "MD Steps / Snapshot (2 fs)", lang), min_value=50, max_value=300, value=125, step=25, key="md_steps")
                        md_temp_k = mc3.slider(tr("시뮬레이션 온도 (K)", "Temperature (K)", lang), min_value=300, max_value=360, value=330, step=10, key="md_temp")
                    else:
                        ens_max_models = st.slider(
                            tr("다중 프레임 PDB 파일당 최대 추출 프레임 수", "Max Frames per Multi-Model PDB", lang),
                            min_value=2,
                            max_value=12,
                            value=6,
                            key="ens_max_ext",
                        )
                        ens_uploads = st.file_uploader(
                            tr(
                                "외부 MD 궤적 1개(다중 MODEL .pdb) 또는 Boltz-2/Chai-1/AF3 스냅샷 여러 개 업로드 (.pdb / .cif)",
                                "Upload a multi-MODEL MD trajectory (.pdb) or multiple Boltz-2/Chai-1/AF3 structures (.pdb / .cif)",
                                lang,
                            ),
                            type=["pdb", "cif", "mmcif"],
                            accept_multiple_files=True,
                            key="ens_files",
                        )

                    ens_box_labels = {
                        "fixed": tr("현재 지정된 Docking Box 유지", "Keep Current Docking Box", lang),
                        "auto_pocket": tr("각 모델마다 Apo 1순위 포켓 자동 탐지", "Auto-Detect Top-1 Apo Pocket per Model", lang),
                    }
                    ens_box_mode = st.radio(
                        tr("각 컨포메이션의 도킹 박스 기준", "Docking Box Strategy per Conformation", lang),
                        options=["fixed", "auto_pocket"],
                        format_func=lambda k: ens_box_labels[k],
                        horizontal=True,
                        key="ens_box_mode_key",
                    )
                    run_ens_clicked = st.button(tr("🧬 Ensemble 도킹 실행", "🧬 Run Ensemble Docking", lang), width="stretch")

                with adv_t3:
                    st.caption(
                        tr(
                            "Dimorphite-DL이 생성한 상위 pH 7.4 이온화 상태들을 모두 도킹해 최저 ΔG 상태를 자동 선별합니다.",
                            "Docks top Dimorphite-DL pH 7.4 ionization microstates and selects the lowest-ΔG state.",
                            lang,
                        )
                    )
                    ms_max = st.slider(tr("테스트할 최대 미소상태 수", "Max Microstates to Test", lang), min_value=2, max_value=6, value=4, key="ms_max_n")
                    run_ms_clicked = st.button(
                        tr("⚗️ 다중 pH 미소상태 자동 도킹 실행", "⚗️ Run Multi-pH Microstate Docking", lang),
                        width="stretch",
                    )

            # Side-by-side Run Button + Real-Time Progress Bar
            btn_col, prog_col = st.columns([1.2, 2.8], vertical_alignment="center")
            run_clicked = btn_col.button(
                tr("🚀 AutoDock Vina 도킹 실행", "🚀 Run AutoDock Vina Docking", lang),
                type="primary",
                width="stretch",
            )
            progress_slot = prog_col.empty()

            def _ensure_ligand(on_prog) -> PreparedLigand:
                cur_l = st.session_state["prepared_ligand"]
                if cur_l is not None:
                    return cur_l
                if rec.selected_ligand and rec.selected_ligand.smiles:
                    on_prog(0.02, tr("공결정 리간드 3D Conformer 생성 중...", "Generating 3D conformer from co-crystal SMILES...", lang))
                    built = prepare_ligand_from_smiles(
                        smiles=rec.selected_ligand.smiles,
                        name=f"{rec.selected_ligand.resname}_redock",
                        output_dir=WORK_ROOT / rec.pdb_id,
                        ph=rec.ph,
                    )
                    st.session_state["prepared_ligand"] = built
                    return built
                progress_slot.empty()
                st.error(tr("리간드를 먼저 준비해 주세요.", "Please prepare a ligand first.", lang))
                st.stop()

            if run_clicked:
                progress_bar = progress_slot.progress(0.0, text=tr("도킹 초기화 중...", "Initializing docking...", lang))

                def _on_progress(frac: float, message: str) -> None:
                    progress_bar.progress(min(1.0, max(0.0, float(frac))), text=message)

                lig = _ensure_ligand(_on_progress)
                engine = VinaDockingEngine()
                result = engine.dock(
                    receptor=rec,
                    ligand=lig,
                    box=active_box,
                    output_dir=WORK_ROOT / rec.pdb_id / "docking",
                    exhaustiveness=int(exhaustiveness),
                    n_poses=int(n_poses),
                    seed=int(seed),
                    reference_sdf=rec.reference_ligand_sdf_path,
                    flex_residues=selected_flex_residues or None,
                    enable_metal_coordination=use_metal_coord,
                    scoring_function=scoring_fn,
                    progress_callback=_on_progress,
                )
                st.session_state["docking_result"] = result
                st.success(tr(f"도킹 완료! ({result.elapsed_seconds:.2f}초 소요)", f"Docking complete! ({result.elapsed_seconds:.2f} s)", lang))

            elif run_mp_clicked:
                progress_bar = progress_slot.progress(0.0, text=tr("Apo 다중 포켓 탐색 초기화 중...", "Initializing Apo multi-pocket scan...", lang))

                def _on_mp_prog(frac: float, message: str) -> None:
                    progress_bar.progress(min(1.0, max(0.0, float(frac))), text=message)

                lig = _ensure_ligand(_on_mp_prog)
                cur_pockets: List[DetectedPocket] = st.session_state["detected_pockets"]
                if not cur_pockets:
                    _on_mp_prog(0.05, tr("Druggability Apo 포켓 탐지 중...", "Detecting druggable Apo pockets...", lang))
                    cur_pockets = detect_binding_pockets(rec.receptor_pdb_path, top_n=max(5, int(mp_k)))
                    st.session_state["detected_pockets"] = cur_pockets
                if not cur_pockets:
                    st.error(tr("탐지된 Apo 포켓이 없습니다.", "No Apo pockets detected.", lang))
                else:
                    result = dock_multi_pocket(
                        receptor=rec,
                        ligand=lig,
                        pockets=cur_pockets,
                        output_dir=WORK_ROOT / rec.pdb_id / "docking_multipocket",
                        top_k=int(mp_k),
                        exhaustiveness=int(exhaustiveness),
                        n_poses=int(n_poses),
                        seed=int(seed),
                        flex_residues=selected_flex_residues or None,
                        enable_metal_coordination=use_metal_coord,
                        scoring_function=scoring_fn,
                        reference_sdf=rec.reference_ligand_sdf_path,
                        progress_callback=_on_mp_prog,
                    )
                    st.session_state["docking_result"] = result
                    st.session_state["docking_box"] = result.box
                    st.success(tr(f"다중 포켓 도킹 완료! ({result.elapsed_seconds:.2f}초 소요)", f"Multi-pocket docking complete! ({result.elapsed_seconds:.2f} s)", lang))

            elif run_ens_clicked:
                progress_bar = progress_slot.progress(0.0, text=tr("Ensemble 도킹 초기화 중...", "Initializing ensemble docking...", lang))

                def _on_ens_prog(frac: float, message: str) -> None:
                    progress_bar.progress(min(1.0, max(0.0, float(frac))), text=message)

                lig = _ensure_ligand(_on_ens_prog)
                ens_receptors = []
                if ens_mode == "nmr":
                    if rec.num_models <= 1:
                        st.warning(
                            tr(
                                "현재 구조는 단일 모델입니다. '로컬 OpenMM 단기 MD 컨포머 자동 생성' 또는 "
                                "'외부 MD/Boltz-2 스냅샷 업로드' 모드를 사용하거나 NMR PDB(예: 1Z1M)를 불러오세요.",
                                "Current structure has only 1 model. Use 'Local OpenMM Short MD Conformers', "
                                "'Upload External Snapshots', or load a multi-model NMR PDB (e.g., 1Z1M).",
                                lang,
                            )
                        )
                    else:
                        ens_receptors = prepare_nmr_ensemble(
                            pdb_id_or_path=rec.raw_path,
                            work_dir=WORK_ROOT / rec.pdb_id / "nmr_ensemble",
                            max_models=int(ens_max_models),
                            chains=rec.selected_chains or None,
                            ph=rec.ph,
                            keep_metals=bool(rec.kept_metals_cofactors),
                            keep_waters=rec.kept_waters,
                            progress_callback=_on_ens_prog,
                        )
                elif ens_mode == "local_md":
                    ens_receptors = [("Original (0.00 ps)", rec)] + generate_openmm_md_snapshots(
                        receptor_pdb=rec.receptor_pdb_path,
                        output_dir=WORK_ROOT / rec.pdb_id / "openmm_md_ensemble",
                        n_snapshots=int(md_n_snaps),
                        steps_per_snapshot=int(md_steps),
                        temperature_k=float(md_temp_k),
                        ph=rec.ph,
                        keep_metals=bool(rec.kept_metals_cofactors),
                        progress_callback=_on_ens_prog,
                    )
                elif ens_uploads:
                    up_dir = WORK_ROOT / rec.pdb_id / "uploaded_ensemble"
                    up_dir.mkdir(parents=True, exist_ok=True)
                    saved_paths: List[Path] = []
                    for idx_u, uf in enumerate(ens_uploads, start=1):
                        sf = up_dir / f"{idx_u:02d}_{re.sub(r'[^A-Za-z0-9._-]+', '_', uf.name)}"
                        sf.write_bytes(uf.getvalue())
                        saved_paths.append(sf)
                    ens_receptors = load_ensemble_from_structures(
                        structure_paths=saved_paths,
                        work_dir=up_dir / "prepared",
                        max_frames_per_file=int(ens_max_models),
                        ph=rec.ph,
                        keep_metals=True,
                        progress_callback=_on_ens_prog,
                    )
                else:
                    st.warning(
                        tr(
                            "다중 프레임 MD 궤적(`.pdb`) 1개 이상 또는 스냅샷(`.pdb`/`.cif`) 파일들을 업로드해 주세요.",
                            "Please upload a multi-frame MD trajectory (`.pdb`) or structure snapshots (`.pdb`/`.cif`).",
                            lang,
                        )
                    )

                if ens_receptors:
                    use_fixed_box = ens_box_mode == "fixed"
                    result = dock_ensemble(
                        receptors=ens_receptors,
                        ligand=lig,
                        output_dir=WORK_ROOT / rec.pdb_id / "docking_ensemble",
                        fixed_box=active_box if use_fixed_box else None,
                        exhaustiveness=min(int(exhaustiveness), 6),
                        n_poses=int(n_poses),
                        seed=int(seed),
                        flex_residues=selected_flex_residues or None,
                        enable_metal_coordination=use_metal_coord,
                        scoring_function=scoring_fn,
                        progress_callback=_on_ens_prog,
                    )
                    st.session_state["docking_result"] = result
                    st.success(
                        tr(
                            f"Ensemble 도킹 완료! ({len(ens_receptors)}개 컨포메이션, {result.elapsed_seconds:.2f}초)",
                            f"Ensemble docking complete! ({len(ens_receptors)} conformations, {result.elapsed_seconds:.2f} s)",
                            lang,
                        )
                    )

            elif run_ms_clicked:
                progress_bar = progress_slot.progress(0.0, text=tr("다중 pH 미소상태 도킹 초기화 중...", "Initializing multi-pH microstate docking...", lang))

                def _on_ms_prog(frac: float, message: str) -> None:
                    progress_bar.progress(min(1.0, max(0.0, float(frac))), text=message)

                lig = _ensure_ligand(_on_ms_prog)
                src_smi = lig.input_smiles or lig.smiles
                result, best_lig, ms_rows = dock_multi_microstate(
                    receptor=rec,
                    input_smiles=src_smi,
                    ligand_name=lig.name,
                    box=active_box,
                    output_dir=WORK_ROOT / rec.pdb_id / "docking_microstates",
                    ph=rec.ph,
                    max_states=int(ms_max),
                    exhaustiveness=int(exhaustiveness),
                    n_poses=int(n_poses),
                    seed=int(seed),
                    flex_residues=selected_flex_residues or None,
                    enable_metal_coordination=use_metal_coord,
                    scoring_function=scoring_fn,
                    include_metal_zbg=bool(detected_metal_sites),
                    reference_sdf=rec.reference_ligand_sdf_path,
                    progress_callback=_on_ms_prog,
                )
                st.session_state["prepared_ligand"] = best_lig
                st.session_state["docking_result"] = result
                st.dataframe(pd.DataFrame(ms_rows), width="stretch", hide_index=True)
                st.success(
                    tr(
                        f"다중 미소상태 도킹 완료! 최적 전하 q={best_lig.net_charge:+d}",
                        f"Multi-microstate docking complete! Best charge q={best_lig.net_charge:+d}",
                        lang,
                    )
                )
            else:
                prev_res: Optional[DockingResult] = st.session_state["docking_result"]
                if prev_res is not None:
                    progress_slot.progress(
                        1.0,
                        text=tr(f"최근 도킹 완료 ({prev_res.elapsed_seconds:.2f}s)", f"Last docking complete ({prev_res.elapsed_seconds:.2f}s)", lang),
                    )
                else:
                    progress_slot.caption(
                        tr(
                            "대기 중 — 실행 버튼을 누르면 실시간 진행률이 여기에 표시됩니다.",
                            "Idle — click Run to view real-time docking progress here.",
                            lang,
                        )
                    )

            res: Optional[DockingResult] = st.session_state["docking_result"]
            if res is not None and res.poses:
                top1 = res.poses[0]
                k1, k2, k3 = st.columns(3)
                k1.metric(tr("Top-1 친화도 (ΔG)", "Top-1 Affinity (ΔG)", lang), f"{top1.affinity_kcal_mol:.2f} kcal/mol")
                k2.metric(
                    "Top-1 Redocking RMSD",
                    f"{top1.rmsd_to_reference:.3f} Å" if top1.rmsd_to_reference is not None else "N/A",
                    delta="PASS (< 2.0 Å)" if (top1.rmsd_to_reference is not None and top1.rmsd_to_reference < 2.0) else None,
                )
                k3.metric(tr("실행 시간", "Elapsed Time", lang), f"{res.elapsed_seconds:.2f} s")

                if res.metal_coordination_active:
                    if res.metal_coordination_info:
                        mc_badges = []
                        for mc in res.metal_coordination_info:
                            d_val = mc.get("coord_dist_a")
                            d_str = f"{float(d_val):.2f} Å" if d_val is not None else "N/A"
                            flag = tr("✅ 직접 배위", "✅ Coordinated", lang) if mc.get("coordinated") else tr("⚠️ 비배위", "⚠️ Uncoordinated", lang)
                            mc_badges.append(
                                f"`{mc.get('label', mc.get('metal', 'METAL'))}` ↔ `{mc.get('closest_ligand_atom', '?')}` ({d_str} · {flag})"
                            )
                        st.info(tr("🧲 금속 배위 TZ 스코어링 적용됨: ", "🧲 Metal Coordination TZ Active: ", lang) + " | ".join(mc_badges))
                    else:
                        st.info(
                            tr(
                                "🧲 금속 배위 TZ 스코어링 적용됨 (AutoDock4Zn 방향성 그리드 보강)",
                                "🧲 Metal Coordination TZ Scoring Active (AutoDock4Zn directional grid)",
                                lang,
                            )
                        )
                if res.flexible_residues:
                    st.info(
                        tr(
                            f"🤸 유연 측쇄 적용됨: `{', '.join(res.flexible_residues)}` (아래 3D 뷰어에 회전된 측쇄 반영)",
                            f"🤸 Flexible Side Chains Active: `{', '.join(res.flexible_residues)}` (moved side chains shown in 3D below)",
                            lang,
                        )
                    )
                if res.multi_pocket_summary:
                    with st.expander(tr("🔎 다중 포켓 탐색 비교 결과", "🔎 Multi-Pocket Docking Comparison", lang), expanded=True):
                        st.dataframe(pd.DataFrame(res.multi_pocket_summary), width="stretch", hide_index=True)
                if res.ensemble_summary:
                    with st.expander(tr("🧬 Ensemble 컨포메이션 비교 결과", "🧬 Ensemble Conformation Comparison", lang), expanded=True):
                        st.dataframe(
                            pd.DataFrame(
                                [
                                    {
                                        "Conformation": r["conformation"],
                                        "Top-1 ΔG (kcal/mol)": r["top1_affinity_kcal_mol"],
                                        "RMSD (Å)": r["top1_rmsd"],
                                        tr("소요 (s)", "Time (s)", lang): r["elapsed_s"],
                                    }
                                    for r in res.ensemble_summary
                                ]
                            ),
                            width="stretch",
                            hide_index=True,
                        )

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
                st.dataframe(pose_df, width="stretch", hide_index=True)

                st.divider()
                st.subheader(tr("🔬 3D 포즈 분석", "🔬 3D Pose Analysis", lang))

                vc1, vc2, vc3 = st.columns([1.2, 1.3, 2.5])
                selected_rank = vc1.selectbox(
                    tr("확인할 포즈 선택", "Select Pose", lang),
                    options=[p.rank for p in res.poses],
                    index=0,
                )
                cutoff_a = vc2.slider(tr("상호작용 탐색 반경 (Å)", "Interaction Cutoff (Å)", lang), min_value=3.0, max_value=5.0, value=4.0, step=0.2)
                sel_mode_labels = {
                    "polar": tr("극성/수소결합 잔기", "Polar / H-bond Residues", lang),
                    "all": tr("전체 상호작용 잔기", "All Contact Residues", lang),
                    "manual": tr("직접 선택", "Manual Select", lang),
                }
                select_mode = vc3.radio(
                    tr("작용기 표시 영역", "Highlighted Residues", lang),
                    options=["polar", "all", "manual"],
                    format_func=lambda k: sel_mode_labels[k],
                    horizontal=True,
                    key="tab3_select_mode",
                )

                pose_sdf_text = extract_single_pose_sdf(res.docked_sdf_path, pose_rank=selected_rank)
                contacts = find_binding_contacts(res.receptor_pdb_path, pose_sdf_text, cutoff_a=float(cutoff_a))

                polar_contacts = [c for c in contacts if "Polar" in c.contact_type]
                if select_mode == "polar":
                    highlighted = polar_contacts if polar_contacts else contacts[:6]
                elif select_mode == "all":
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
                        tr("작용기로 표시할 단백질 잔기 선택", "Select Protein Residues to Highlight", lang),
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
                    tr("하늘색: 도킹 포즈", "Cyan: Docked pose", lang),
                    tr("주황색: 선택된 단백질 작용기", "Orange: Selected pocket residues", lang),
                    tr("노란 점선: 수소결합 후보", "Yellow dashed: H-bond candidates", lang),
                ]
                if ref_text:
                    legend_parts.append(tr("초록색: 원본 공결정 리간드", "Green: Co-crystal ligand", lang))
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
                    lang=lang,
                )

                if contacts:
                    with st.expander(
                        tr(
                            f"🔗 결합 포켓 상호작용 잔기 ({cutoff_a:.1f} Å 이내, 총 {len(contacts)}개)",
                            f"🔗 Pocket Interaction Residues (within {cutoff_a:.1f} Å, {len(contacts)} total)",
                            lang,
                        ),
                        expanded=True,
                    ):
                        st.dataframe(
                            pd.DataFrame(
                                [
                                    {
                                        tr("표시 중", "Shown", lang): "✅" if c in highlighted else "",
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
                            width="stretch",
                            hide_index=True,
                        )

                dl1, dl2 = st.columns(2)
                dl1.download_button(
                    tr("📥 도킹 포즈 전체 다운로드 (.sdf)", "📥 Download All Docked Poses (.sdf)", lang),
                    data=Path(res.docked_sdf_path).read_bytes(),
                    file_name=Path(res.docked_sdf_path).name,
                    mime="chemical/x-mdl-sdfile",
                    width="stretch",
                )
                md_zip = build_md_export_bundle(
                    res.receptor_pdb_path, res.docked_sdf_path, pose_rank=selected_rank
                )
                dl2.download_button(
                    tr(
                        f"📦 Pose #{selected_rank} → OpenMM MD 확장 번들 다운로드 (.zip)",
                        f"📦 Pose #{selected_rank} → OpenMM MD Export Bundle (.zip)",
                        lang,
                    ),
                    data=md_zip,
                    file_name=f"{rec.pdb_id.lower()}_pose{selected_rank}_openmm_md.zip",
                    mime="application/zip",
                    width="stretch",
                )

    # ------------------------------------------------------------------
    # TAB 4: Multi-Ligand Batch Virtual Screening
    # ------------------------------------------------------------------
    elif active_page == "tab4":
        st.subheader(tr("🧪 다중 리간드 배치 스크리닝 (Batch Docking)", "🧪 Multi-Ligand Batch Virtual Screening", lang))
        rec = st.session_state["prepared_receptor"]
        if rec is None:
            st.warning(
                tr(
                    "먼저 [2. 구조 전처리 & 포켓/리간드] 탭(또는 왼쪽 Example)에서 단백질을 전처리하세요.",
                    "Please prepare a receptor first in [2. Prep & Pocket / Ligand] (or via Example in the sidebar).",
                    lang,
                )
            )
        else:
            batch_box: DockingBox = st.session_state["docking_box"] or rec.suggested_box
            st.caption(
                tr(
                    f"대상 단백질: **`{st.session_state['selected_pdb_id']}`** (pH {rec.ph:.1f}) · "
                    f"Docking Box 중심: `({batch_box.center[0]:.2f}, {batch_box.center[1]:.2f}, {batch_box.center[2]:.2f})` · "
                    f"크기: `{batch_box.size[0]:.1f} Å`",
                    f"Target Protein: **`{st.session_state['selected_pdb_id']}`** (pH {rec.ph:.1f}) · "
                    f"Box Center: `({batch_box.center[0]:.2f}, {batch_box.center[1]:.2f}, {batch_box.center[2]:.2f})` · "
                    f"Size: `{batch_box.size[0]:.1f} Å`",
                    lang,
                )
            )

            in_mode_labels = {
                "smiles": tr("SMILES 목록 직접 입력", "SMILES List Input", lang),
                "csv": tr("CSV 파일 업로드", "Upload CSV File", lang),
                "sdf": tr("다중 SDF 파일 업로드", "Upload Multi-Molecule SDF", lang),
            }
            in_mode = st.radio(
                tr("후보 분자 입력 방식", "Candidate Input Mode", lang),
                options=["smiles", "csv", "sdf"],
                format_func=lambda k: in_mode_labels[k],
                horizontal=True,
                key="batch_input_mode_key",
            )

            candidates: List[BatchCandidateInput] = []
            if in_mode == "smiles":
                ex_c1, ex_c2 = st.columns([1.8, 3.2], vertical_alignment="center")
                if ex_c1.button(
                    tr("📋 예시 분자 4종 채우기 (1HSG 테스트용)", "📋 Fill 4 Sample Ligands (for 1HSG)", lang),
                    width="stretch",
                ):
                    st.session_state["batch_smiles_text"] = "\n".join(
                        [
                            "Indinavir_MK1,CC(C)(C)NC(=O)[C@@H]1C[N@@](CC[N@]1C[C@H](C[C@@H](Cc2ccccc2)C(=O)N[C@H]3c4ccccc4C[C@H]3O)O)Cc5cccnc5",
                            "Ibuprofen,CC(C)Cc1ccc(C(C)C(=O)O)cc1",
                            "Caffeine,Cn1cnc2c1c(=O)n(C)c(=O)n2C",
                            "Aspirin,CC(=O)Oc1ccccc1C(=O)O",
                        ]
                    )
                ex_c2.caption(
                    tr(
                        "한 줄에 하나씩 `이름,SMILES` 또는 `SMILES`만 입력하세요. (`#`으로 시작하는 줄은 무시)",
                        "Enter one molecule per line as `Name,SMILES` or `SMILES` only (lines starting with `#` are ignored).",
                        lang,
                    )
                )

                smiles_text = st.text_area(
                    tr("후보 분자 SMILES 목록", "Candidate SMILES List", lang),
                    value=st.session_state["batch_smiles_text"],
                    height=150,
                    placeholder="Compound_A,CC(=O)Oc1ccccc1C(=O)O\nCompound_B,CC(C)Cc1ccc(C(C)C(=O)O)cc1",
                )
                st.session_state["batch_smiles_text"] = smiles_text
                candidates = parse_smiles_text(smiles_text)
            elif in_mode == "csv":
                csv_up = st.file_uploader(tr("후보 분자 CSV 업로드", "Upload Candidate CSV", lang), type=["csv"], key="batch_csv_up")
                if csv_up is not None:
                    raw_csv = csv_up.getvalue()
                    preview_cands, cols = parse_csv_candidates(raw_csv)
                    if cols:
                        cc1, cc2 = st.columns(2)
                        default_smi_i = next(
                            (i for i, c in enumerate(cols) if "smiles" in c.lower() or c.lower() == "smi"),
                            len(cols) - 1,
                        )
                        smi_col = cc1.selectbox(tr("SMILES 컬럼", "SMILES Column", lang), options=cols, index=default_smi_i)
                        auto_lbl = tr("(자동 번호)", "(Auto-number)", lang)
                        name_opts = [auto_lbl] + [c for c in cols if c != smi_col]
                        default_name_i = next(
                            (i for i, c in enumerate(name_opts) if any(k in c.lower() for k in ("name", "id", "compound"))),
                            0,
                        )
                        name_col_sel = cc2.selectbox(tr("이름/ID 컬럼", "Name / ID Column", lang), options=name_opts, index=default_name_i)
                        candidates, _ = parse_csv_candidates(
                            raw_csv,
                            smiles_col=smi_col,
                            name_col=None if name_col_sel == auto_lbl else name_col_sel,
                        )
            else:
                sdf_up = st.file_uploader(tr("다중 분자 SDF 업로드", "Upload Multi-Molecule SDF", lang), type=["sdf"], key="batch_sdf_up")
                if sdf_up is not None:
                    candidates = parse_sdf_candidates(sdf_up.getvalue())

            if candidates:
                st.info(
                    tr(
                        f"인식된 후보 분자: **{len(candidates)}개** ({', '.join(c.name for c in candidates[:6])}{' ...' if len(candidates) > 6 else ''})",
                        f"Parsed candidates: **{len(candidates)}** ({', '.join(c.name for c in candidates[:6])}{' ...' if len(candidates) > 6 else ''})",
                        lang,
                    )
                )

            bo1, bo2, bo3, bo4, bo5 = st.columns([1.3, 1.1, 0.9, 1.2, 0.9], vertical_alignment="center")
            batch_exh = bo1.slider(
                tr("Exhaustiveness (배치 권장: 4~8)", "Exhaustiveness (Batch rec.: 4–8)", lang),
                min_value=2,
                max_value=16,
                value=4,
                step=2,
                key="batch_exh",
            )
            batch_poses = bo2.slider(tr("분자당 포즈 수", "Poses / Ligand", lang), min_value=1, max_value=9, value=3, key="batch_poses")
            batch_seed = bo3.number_input("Random Seed", min_value=1, max_value=99999, value=42, key="batch_seed")
            batch_sf_labels = {
                "vina": "Vina",
                "vinardo": "Vinardo",
            }
            batch_sf = bo4.selectbox(
                tr("스코어링 함수", "Scoring", lang),
                options=["vina", "vinardo"],
                format_func=lambda k: batch_sf_labels[k],
                key="batch_sf",
            )
            batch_ph_ion = bo5.checkbox(tr(f"pH {rec.ph:.1f} 이온화", f"pH {rec.ph:.1f} Ionize", lang), value=True, key="batch_ph_ion")

            batch_metals = detect_metal_coordination_sites(
                rec.receptor_pdbqt_path,
                box_center=batch_box.center,
                box_size=batch_box.size,
            )
            batch_metal_tz: Optional[bool] = None
            if batch_metals:
                bm_str = ", ".join(m["label"] for m in batch_metals)
                batch_metal_tz = st.checkbox(
                    tr(
                        f"🧲 금속 배위 TZ 그리드 보강 활성화 (탐지: {bm_str}) · 전체 배치 분자 단일 패스 맵 재사용",
                        f"🧲 Enable Metal-TZ Grid Augmentation (detected: {bm_str}) · Single-Pass Map Reuse",
                        lang,
                    ),
                    value=True,
                    key="batch_metal_tz",
                )
            else:
                st.caption(
                    tr(
                        "⚡ 단일 패스 그리드 맵 재사용 자동 적용 (수용체 그리드 1회 계산 후 모든 후보 분자에 공유)",
                        "⚡ Single-pass receptor grid-map reuse enabled automatically (computed once, shared across all ligands).",
                        lang,
                    )
                )

            bb_col, bp_col = st.columns([1.2, 2.8], vertical_alignment="center")
            run_batch_clicked = bb_col.button(
                tr("🚀 배치 도킹 실행", "🚀 Run Batch Docking", lang),
                type="primary",
                width="stretch",
                disabled=(len(candidates) == 0),
            )
            batch_prog_slot = bp_col.empty()

            if run_batch_clicked and candidates:
                batch_bar = batch_prog_slot.progress(
                    0.0,
                    text=tr(f"배치 도킹 시작 ({len(candidates)}개 분자)...", f"Starting batch docking ({len(candidates)} ligands)...", lang),
                )

                def _on_batch_progress(frac: float, msg: str) -> None:
                    batch_bar.progress(min(1.0, max(0.0, float(frac))), text=msg)

                summary = run_batch_docking(
                    receptor=rec,
                    candidates=candidates,
                    box=batch_box,
                    output_dir=WORK_ROOT / rec.pdb_id / "batch_docking",
                    ph=rec.ph,
                    apply_ph_protonation=batch_ph_ion,
                    exhaustiveness=int(batch_exh),
                    n_poses=int(batch_poses),
                    seed=int(batch_seed),
                    scoring_function=batch_sf,
                    enable_metal_coordination=batch_metal_tz,
                    progress_callback=_on_batch_progress,
                )
                st.session_state["batch_summary"] = summary
                ok_cnt = sum(1 for it in summary.items if it.status == "ok")
                st.success(
                    tr(
                        f"배치 스크리닝 완료! ({ok_cnt}/{len(summary.items)}개 성공, {summary.total_elapsed_seconds:.1f}초 소요)",
                        f"Batch screening complete! ({ok_cnt}/{len(summary.items)} succeeded in {summary.total_elapsed_seconds:.1f} s)",
                        lang,
                    )
                )
            else:
                prev_batch: Optional[BatchDockingSummary] = st.session_state["batch_summary"]
                if prev_batch is not None:
                    batch_prog_slot.progress(
                        1.0,
                        text=tr(
                            f"최근 배치 도킹 완료 ({len(prev_batch.items)}개, {prev_batch.total_elapsed_seconds:.1f}s)",
                            f"Last batch run complete ({len(prev_batch.items)} ligands, {prev_batch.total_elapsed_seconds:.1f}s)",
                            lang,
                        ),
                    )
                else:
                    batch_prog_slot.caption(
                        tr(
                            "후보 분자를 입력한 뒤 실행 버튼을 누르면 분자별 실시간 진행률이 표시됩니다.",
                            "Enter candidate ligands and click Run to view per-ligand progress here.",
                            lang,
                        )
                    )

            summary: Optional[BatchDockingSummary] = st.session_state["batch_summary"]
            if summary is not None and summary.items:
                st.divider()
                st.subheader(tr("📊 배치 스크리닝 랭킹 & 분자 물성 비교", "📊 Batch Screening Ranking & Physicochemical Properties", lang))

                col_2d = tr("2D 구조", "2D Structure", lang)
                table_rows = []
                csv_rows = []
                for idx, it in enumerate(summary.items, start=1):
                    p = it.properties
                    img_uri = (
                        mol_to_png_data_uri(it.ionized_smiles or it.input_smiles)
                        if it.status == "ok"
                        else ""
                    )
                    row_common = {
                        "Rank": idx if it.status == "ok" else None,
                        tr("이름", "Name", lang): it.name,
                        "ΔG (kcal/mol)": it.top1_affinity_kcal_mol,
                        "LE (-ΔG/HA)": it.ligand_efficiency,
                        tr("전하", "Charge", lang): p.net_charge if p else None,
                        "MW": p.mw if p else None,
                        "cLogP": p.clogp if p else None,
                        "TPSA (Å²)": p.tpsa if p else None,
                        "HBD/HBA": f"{p.hbd}/{p.hba}" if p else "",
                        "RotB": p.rotatable_bonds if p else None,
                        "Lipinski": (
                            "✅ Pass" if p.lipinski_pass else tr(f"⚠️ 위반 {p.lipinski_violations}", f"⚠️ {p.lipinski_violations} viol.", lang)
                        )
                        if p
                        else "",
                        tr("상태", "Status", lang): "OK" if it.status == "ok" else f"Error: {it.error_message}",
                    }
                    table_rows.append({col_2d: img_uri, **row_common})
                    csv_rows.append(
                        {
                            **row_common,
                            "Input SMILES": it.input_smiles,
                            "Ionized SMILES": it.ionized_smiles or "",
                        }
                    )

                st.dataframe(
                    pd.DataFrame(table_rows),
                    width="stretch",
                    hide_index=True,
                    row_height=76,
                    column_config={
                        col_2d: st.column_config.ImageColumn(col_2d, width="small"),
                        "ΔG (kcal/mol)": st.column_config.NumberColumn(format="%.3f"),
                        "LE (-ΔG/HA)": st.column_config.NumberColumn(format="%.3f"),
                    },
                )

                bdl1, bdl2 = st.columns(2)
                csv_bytes = pd.DataFrame(csv_rows).to_csv(index=False).encode("utf-8-sig")
                bdl1.download_button(
                    tr("📥 랭킹·물성 결과 다운로드 (.csv)", "📥 Download Ranking & Properties (.csv)", lang),
                    data=csv_bytes,
                    file_name=f"{rec.pdb_id.lower()}_batch_screening.csv",
                    mime="text/csv",
                    width="stretch",
                )
                if summary.combined_sdf_path and Path(summary.combined_sdf_path).exists():
                    bdl2.download_button(
                        tr("📥 전체 Top-1 포즈 통합 다운로드 (.sdf)", "📥 Download All Top-1 Poses (.sdf)", lang),
                        data=Path(summary.combined_sdf_path).read_bytes(),
                        file_name=f"{rec.pdb_id.lower()}_batch_top_poses.sdf",
                        mime="chemical/x-mdl-sdfile",
                        width="stretch",
                    )

                ok_items = [it for it in summary.items if it.status == "ok" and it.docking_result]
                if ok_items:
                    st.divider()
                    st.subheader(tr("🔬 선택 후보 3D 포즈 분석", "🔬 Selected Hit 3D Pose Analysis", lang))
                    bv1, bv2 = st.columns([2.2, 1.5])
                    chosen_hit_idx = bv1.selectbox(
                        tr("3D로 확인할 후보 분자 선택", "Select Hit to Inspect in 3D", lang),
                        options=list(range(len(ok_items))),
                        format_func=lambda i: (
                            f"#{i + 1} {ok_items[i].name} (ΔG = {ok_items[i].top1_affinity_kcal_mol:.2f} kcal/mol, "
                            f"LE = {ok_items[i].ligand_efficiency})"
                        ),
                    )
                    hit_cutoff = bv2.slider(
                        tr("상호작용 탐색 반경 (Å)", "Interaction Cutoff (Å)", lang),
                        min_value=3.0,
                        max_value=5.0,
                        value=4.0,
                        step=0.2,
                        key="batch_cutoff",
                    )
                    chosen_hit = ok_items[chosen_hit_idx]
                    assert chosen_hit.docking_result is not None

                    hit_pose_sdf = extract_single_pose_sdf(chosen_hit.docking_result.docked_sdf_path, pose_rank=1)
                    hit_contacts = find_binding_contacts(rec.receptor_pdb_path, hit_pose_sdf, cutoff_a=float(hit_cutoff))
                    polar_hit = [c for c in hit_contacts if "Polar" in c.contact_type]
                    hit_highlighted = polar_hit if polar_hit else hit_contacts[:6]

                    rec_pdb_text = Path(rec.receptor_pdb_path).read_text(encoding="utf-8")
                    ref_text = (
                        Path(rec.reference_ligand_sdf_path).read_text(encoding="utf-8")
                        if rec.reference_ligand_sdf_path and Path(rec.reference_ligand_sdf_path).exists()
                        else None
                    )
                    render_3dmol_viewer(
                        receptor_pdb_text=rec_pdb_text,
                        box=chosen_hit.docking_result.box,
                        ref_ligand_text=ref_text,
                        ref_format="sdf",
                        docked_ligand_sdf=hit_pose_sdf,
                        highlighted_contacts=hit_highlighted,
                        show_toolbar=True,
                        initial_show_protein=True,
                        initial_show_ball_and_stick=True,
                        initial_show_ref=bool(ref_text),
                        initial_show_interactions=True,
                        initial_show_box=False,
                        view_storage_key=f"batch_{rec.pdb_id}_{chosen_hit.name}",
                        enable_click_toggle=True,
                        height=520,
                        lang=lang,
                    )

                    hit_md_zip = build_md_export_bundle(
                        rec.receptor_pdb_path, chosen_hit.docking_result.docked_sdf_path, pose_rank=1
                    )
                    st.download_button(
                        tr(
                            f"📦 `{chosen_hit.name}` Pose #1 → OpenMM MD 확장 번들 다운로드 (.zip)",
                            f"📦 `{chosen_hit.name}` Pose #1 → OpenMM MD Export Bundle (.zip)",
                            lang,
                        ),
                        data=hit_md_zip,
                        file_name=f"{rec.pdb_id.lower()}_{chosen_hit.name}_openmm_md.zip",
                        mime="application/zip",
                        width="stretch",
                    )

    # ------------------------------------------------------------------
    # TAB 5: Unified-Unit PPI Analysis (Apo/Holo Symmetric, Any Combination)
    # ------------------------------------------------------------------
    elif active_page == "tab5":
        st.subheader(tr("🤝 PPI 분석", "🤝 PPI Analysis", lang))
        st.caption(
            tr(
                "**리간드 docking된 구조 한 단백질로 사용 가능** — 단백질 A·B 각각 리간드가 없어도(Apo) 있더라도(Holo) "
                "하나의 덩어리로 인식해 4가지 조합(Apo–Apo, Holo A–Apo B, Apo A–Holo B, Holo A–Holo B) 모두 동일하게 PPI 분석을 수행합니다.",
                "**Ligand-docked complexes can be used as a single protein unit** — Units A and B can each be Apo or Holo, "
                "supporting all 4 combinations symmetrically (Apo–Apo, Holo A–Apo B, Apo A–Holo B, Holo A–Holo B).",
                lang,
            )
        )

        cur_single_res: Optional[DockingResult] = st.session_state["docking_result"]
        cur_single_rec: Optional[PreparedReceptor] = st.session_state["prepared_receptor"]
        cur_single_lig: Optional[PreparedLigand] = st.session_state["prepared_ligand"]

        def _render_ppi_unit_card(side: str, title: str) -> None:
            side_u = side.upper()
            k_lbl = f"ppi_{side}_label"
            k_pdb = f"ppi_{side}_pdb"
            k_llbl = f"ppi_{side}_lig_label"
            k_lsdf = f"ppi_{side}_lig_sdf"
            k_up_pid = f"ppi_last_up_{side}_pid"
            k_up_lid = f"ppi_last_up_{side}_lid"

            st.markdown(title)

            # Symmetric import from Tab 2/3 (safe isolated copies so A and B never overwrite each other)
            if cur_single_rec is not None:
                if cur_single_res is not None and cur_single_res.poses:
                    pose_opts = [p.rank for p in cur_single_res.poses]
                    sel_imp_rank = st.selectbox(
                        tr(
                            f"가져올 도킹 포즈 (3번 탭 → 덩어리 {side_u})",
                            f"Docked Pose to Import (Tab 3 → Unit {side_u})",
                            lang,
                        ),
                        options=pose_opts,
                        index=0,
                        format_func=lambda r: f"Pose #{r}",
                        key=f"ppi_imp_pose_{side}",
                    )
                    ic1, ic2 = st.columns(2)
                    if ic1.button(
                        tr(f"📥 단백질+리간드 → 덩어리 {side_u} (Holo)", f"📥 Protein+Ligand → Unit {side_u} (Holo)", lang),
                        width="stretch",
                        key=f"ppi_import_holo_{side}",
                    ):
                        in_dir = WORK_ROOT / "ppi_inputs"
                        in_dir.mkdir(parents=True, exist_ok=True)
                        p_dst = in_dir / f"unit{side_u}_receptor.pdb"
                        p_dst.write_bytes(Path(cur_single_rec.receptor_pdb_path).read_bytes())
                        l_dst = in_dir / f"unit{side_u}_ligand.sdf"
                        l_dst.write_text(
                            extract_single_pose_sdf(cur_single_res.docked_sdf_path, int(sel_imp_rank)),
                            encoding="utf-8",
                        )
                        st.session_state[k_lbl] = st.session_state["selected_pdb_id"]
                        st.session_state[k_pdb] = str(p_dst.resolve())
                        lig_base = cur_single_lig.name if cur_single_lig else f"docked_lig_{side_u}"
                        st.session_state[k_llbl] = f"{lig_base} (Pose #{sel_imp_rank})"
                        st.session_state[k_lsdf] = str(l_dst.resolve())
                        st.session_state["ppi_result"] = None
                        st.rerun()
                    if ic2.button(
                        tr(f"📥 단백질만 → 덩어리 {side_u} (Apo)", f"📥 Protein Only → Unit {side_u} (Apo)", lang),
                        width="stretch",
                        key=f"ppi_import_apo_{side}",
                    ):
                        in_dir = WORK_ROOT / "ppi_inputs"
                        in_dir.mkdir(parents=True, exist_ok=True)
                        p_dst = in_dir / f"unit{side_u}_receptor.pdb"
                        p_dst.write_bytes(Path(cur_single_rec.receptor_pdb_path).read_bytes())
                        st.session_state[k_lbl] = st.session_state["selected_pdb_id"]
                        st.session_state[k_pdb] = str(p_dst.resolve())
                        st.session_state[k_llbl] = None
                        st.session_state[k_lsdf] = None
                        st.session_state["ppi_result"] = None
                        st.rerun()
                else:
                    if st.button(
                        tr(f"📥 현재 전처리 단백질 → 덩어리 {side_u} (Apo)", f"📥 Prepared Protein → Unit {side_u} (Apo)", lang),
                        width="stretch",
                        key=f"ppi_import_apo_only_{side}",
                    ):
                        in_dir = WORK_ROOT / "ppi_inputs"
                        in_dir.mkdir(parents=True, exist_ok=True)
                        p_dst = in_dir / f"unit{side_u}_receptor.pdb"
                        p_dst.write_bytes(Path(cur_single_rec.receptor_pdb_path).read_bytes())
                        st.session_state[k_lbl] = st.session_state["selected_pdb_id"]
                        st.session_state[k_pdb] = str(p_dst.resolve())
                        st.session_state[k_llbl] = None
                        st.session_state[k_lsdf] = None
                        st.session_state["ppi_result"] = None
                        st.rerun()

            up_p = st.file_uploader(
                tr(f"단백질 {side_u} (.pdb / .cif, 필수)", f"Protein {side_u} (.pdb / .cif, required)", lang),
                type=["pdb", "cif", "mmcif"],
                key=f"ppi_up_{side}",
            )
            if up_p is not None and up_p.file_id != st.session_state.get(k_up_pid):
                p_out = WORK_ROOT / "ppi_inputs" / f"unit{side_u}_{re.sub(r'[^A-Za-z0-9._-]+', '_', up_p.name)}"
                p_out.parent.mkdir(parents=True, exist_ok=True)
                p_out.write_bytes(up_p.getvalue())
                st.session_state[k_up_pid] = up_p.file_id
                st.session_state[k_lbl] = up_p.name
                st.session_state[k_pdb] = str(p_out.resolve())
                st.session_state["ppi_result"] = None

            up_l = st.file_uploader(
                tr(f"결합 리간드 {side_u} (.sdf / .mol, 선택)", f"Bound Ligand {side_u} (.sdf / .mol, optional)", lang),
                type=["sdf", "mol"],
                key=f"ppi_up_l{side}",
            )
            if up_l is not None and up_l.file_id != st.session_state.get(k_up_lid):
                l_out = WORK_ROOT / "ppi_inputs" / f"lig{side_u}_{re.sub(r'[^A-Za-z0-9._-]+', '_', up_l.name)}"
                l_out.parent.mkdir(parents=True, exist_ok=True)
                l_out.write_bytes(up_l.getvalue())
                st.session_state[k_up_lid] = up_l.file_id
                st.session_state[k_llbl] = up_l.name
                st.session_state[k_lsdf] = str(l_out.resolve())
                st.session_state["ppi_result"] = None

            # Status + symmetric clear buttons
            if st.session_state[k_pdb]:
                if st.session_state[k_lsdf]:
                    st.success(
                        tr(
                            f"✅ 덩어리 {side_u} (Holo): `{st.session_state[k_lbl]}` + `{st.session_state[k_llbl]}`",
                            f"✅ Unit {side_u} (Holo): `{st.session_state[k_lbl]}` + `{st.session_state[k_llbl]}`",
                            lang,
                        )
                    )
                    bc1, bc2 = st.columns(2)
                    if bc1.button(
                        tr(f"🗑️ 리간드 {side_u} 제거 (Apo)", f"🗑️ Remove Ligand {side_u} (Apo)", lang),
                        key=f"ppi_clear_l{side}",
                        width="stretch",
                    ):
                        st.session_state[k_lsdf] = None
                        st.session_state[k_llbl] = None
                        st.session_state["ppi_result"] = None
                        st.rerun()
                    if bc2.button(
                        tr(f"🗑️ 덩어리 {side_u} 초기화", f"🗑️ Clear Unit {side_u}", lang),
                        key=f"ppi_clear_all_{side}",
                        width="stretch",
                    ):
                        st.session_state[k_pdb] = None
                        st.session_state[k_lbl] = None
                        st.session_state[k_lsdf] = None
                        st.session_state[k_llbl] = None
                        st.session_state["ppi_result"] = None
                        st.rerun()
                else:
                    st.success(
                        tr(
                            f"✅ 덩어리 {side_u} (Apo): `{st.session_state[k_lbl]}`",
                            f"✅ Unit {side_u} (Apo): `{st.session_state[k_lbl]}`",
                            lang,
                        )
                    )
                    if st.button(
                        tr(f"🗑️ 덩어리 {side_u} 초기화", f"🗑️ Clear Unit {side_u}", lang),
                        key=f"ppi_clear_all_{side}",
                        width="stretch",
                    ):
                        st.session_state[k_pdb] = None
                        st.session_state[k_lbl] = None
                        st.session_state["ppi_result"] = None
                        st.rerun()
            else:
                st.info(
                    tr(
                        f"단백질 {side_u}를 업로드하거나 2·3번 탭 결과 / 왼쪽 **Example**에서 불러오세요.",
                        f"Upload Protein {side_u}, import from Tabs 2–3, or load from sidebar **Example**.",
                        lang,
                    )
                )

        pa_col, pb_col = st.columns(2)
        with pa_col:
            _render_ppi_unit_card("a", tr("#### 🔵 덩어리 A (고정)", "#### 🔵 Unit A (Fixed)", lang))
        with pb_col:
            _render_ppi_unit_card("b", tr("#### 🟣 덩어리 B (탐색 대상)", "#### 🟣 Unit B (Mobile)", lang))

        st.divider()
        ready_ppi = bool(
            st.session_state["ppi_a_pdb"] and Path(st.session_state["ppi_a_pdb"]).exists()
            and st.session_state["ppi_b_pdb"] and Path(st.session_state["ppi_b_pdb"]).exists()
        )
        if ready_ppi:
            has_la = bool(st.session_state["ppi_a_lig_sdf"] and Path(st.session_state["ppi_a_lig_sdf"]).exists())
            has_lb = bool(st.session_state["ppi_b_lig_sdf"] and Path(st.session_state["ppi_b_lig_sdf"]).exists())
            tag_a = f"Holo A (`{st.session_state['ppi_a_label']}` + `{st.session_state['ppi_a_lig_label']}`)" if has_la else f"Apo A (`{st.session_state['ppi_a_label']}`)"
            tag_b = f"Holo B (`{st.session_state['ppi_b_label']}` + `{st.session_state['ppi_b_lig_label']}`)" if has_lb else f"Apo B (`{st.session_state['ppi_b_label']}`)"
            st.info(
                tr(
                    f"현재 PPI 분석 조합: **{tag_a}  ↔  {tag_b}** (각 덩어리를 하나의 강체 단위로 계산)",
                    f"Active PPI Mode: **{tag_a}  ↔  {tag_b}** (each unit docked as a rigid body)",
                    lang,
                )
            )

        pp1, pp2, pp3 = st.columns([1.8, 1.4, 1.0])
        ppi_samples = pp1.slider(tr("전역 PPI 샘플 수", "Global PPI Samples", lang), min_value=1000, max_value=15000, value=4000, step=1000, key="ppi_samples")
        ppi_poses_n = pp2.slider(tr("출력 클러스터 수", "Output Clusters", lang), min_value=3, max_value=15, value=8, key="ppi_poses_n")
        ppi_seed = pp3.number_input("Seed", min_value=1, max_value=99999, value=42, key="ppi_seed")

        ppi_refine_on = st.checkbox(
            tr(
                "✨ 상위 3개 PPI 클러스터 OpenMM OBC2 인터페이스 측쇄 국소 완화 (강체 측쇄 충돌 해소)",
                "✨ OpenMM OBC2 Local Interface Side-Chain Refinement on Top-3 Clusters (Resolves Rigid Clashes)",
                lang,
            ),
            value=False,
            key="ppi_refine_on",
            help=tr(
                "Cα 골격을 고정한 채 AMBER14+OBC2 암묵 용매에서 인터페이스 측쇄만 빠르게 에너지 최소화하여 강체 도킹의 측쇄 충돌을 해소합니다.",
                "Harmonically tethers Cα backbone while minimizing interface side chains in AMBER14+OBC2 implicit solvent to eliminate steric clashes.",
                lang,
            ),
        )

        ppi_btn_c, ppi_prog_c = st.columns([1.3, 2.7], vertical_alignment="center")
        run_ppi_clicked = ppi_btn_c.button(
            tr("🚀 PPI 분석 실행", "🚀 Run PPI Analysis", lang),
            type="primary",
            width="stretch",
            disabled=not ready_ppi,
        )
        ppi_prog_slot = ppi_prog_c.empty()

        if run_ppi_clicked and ready_ppi:
            ppi_bar = ppi_prog_slot.progress(0.0, text=tr("PPI 분석 초기화 중...", "Initializing PPI analysis...", lang))

            def _on_ppi_prog(frac: float, msg: str) -> None:
                ppi_bar.progress(min(1.0, max(0.0, float(frac))), text=msg)

            try:
                ppi_eng = PPIDockingEngine()
                ppi_res = ppi_eng.dock(
                    protein_a_pdb=st.session_state["ppi_a_pdb"],
                    protein_b_pdb=st.session_state["ppi_b_pdb"],
                    warhead_a_sdf=st.session_state["ppi_a_lig_sdf"],
                    warhead_b_sdf=st.session_state["ppi_b_lig_sdf"],
                    output_dir=WORK_ROOT / "ppi_free_runs",
                    constraint=None,
                    n_samples=int(ppi_samples),
                    n_refine=max(35, int(ppi_poses_n) * 4),
                    n_poses=int(ppi_poses_n),
                    cluster_rmsd_a=4.5,
                    seed=int(ppi_seed),
                    refine_top_k=3 if ppi_refine_on else 0,
                    progress_callback=_on_ppi_prog,
                )
                st.session_state["ppi_result"] = ppi_res
                st.success(
                    tr(
                        f"PPI 분석 완료! ({len(ppi_res.poses)}개 클러스터, {ppi_res.elapsed_seconds:.1f}초 소요)",
                        f"PPI analysis complete! ({len(ppi_res.poses)} clusters in {ppi_res.elapsed_seconds:.1f} s)",
                        lang,
                    )
                )
            except Exception as exc:
                ppi_prog_slot.empty()
                st.error(tr(f"PPI 분석 중 오류 발생: {exc}", f"PPI analysis error: {exc}", lang))
        else:
            prev_ppi: Optional[PPIDockingResult] = st.session_state["ppi_result"]
            if prev_ppi is not None:
                ppi_prog_slot.progress(
                    1.0,
                    text=tr(
                        f"최근 PPI 분석 완료 ({len(prev_ppi.poses)}개, {prev_ppi.elapsed_seconds:.1f}s)",
                        f"Last PPI run complete ({len(prev_ppi.poses)} clusters, {prev_ppi.elapsed_seconds:.1f}s)",
                        lang,
                    ),
                )
            else:
                ppi_prog_slot.caption(
                    tr(
                        "덩어리 A·B를 준비한 뒤 실행 버튼을 누르세요 (리간드 유무 무관).",
                        "Prepare Units A & B (with or without ligands) and click Run.",
                        lang,
                    )
                )

        ppi_res: Optional[PPIDockingResult] = st.session_state["ppi_result"]
        if ppi_res is not None and ppi_res.poses:
            st.divider()
            top_p = ppi_res.poses[0]
            pm1, pm2, pm3, pm4 = st.columns(4)
            pm1.metric("Top-1 PPI Score", f"{top_p.metrics.ppi_score:.2f}")
            pm2.metric(tr("염다리 / 수소결합", "Salt Bridges / H-bonds", lang), f"{top_p.metrics.salt_bridge_count} / {top_p.metrics.hbond_count}")
            pm3.metric(tr("근사 BSA", "Approx. BSA", lang), f"{top_p.metrics.approx_bsa_a2:.0f} Å²")
            pm4.metric(tr("클러스터 크기", "Cluster Size", lang), f"{top_p.cluster_size}")

            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Rank": p.rank,
                            "PPI Score": p.metrics.ppi_score,
                            tr("염다리", "Salt Bridges", lang): p.metrics.salt_bridge_count,
                            tr("수소결합", "H-bonds", lang): p.metrics.hbond_count,
                            tr("소수성", "Hydrophobic", lang): p.metrics.hydrophobic_contact_count,
                            tr("충돌", "Clashes", lang): (
                                f"{p.clashes_before_refine} → {p.metrics.clash_count}"
                                if (p.interface_refined and p.clashes_before_refine is not None)
                                else str(p.metrics.clash_count)
                            ),
                            tr("근사 BSA (Å²)", "Approx. BSA (Å²)", lang): p.metrics.approx_bsa_a2,
                            tr("클러스터 수", "Cluster Size", lang): p.cluster_size,
                            tr("측쇄 완화", "Refined", lang): "✨ OBC2" if p.interface_refined else "Rigid",
                        }
                        for p in ppi_res.poses
                    ]
                ),
                width="stretch",
                hide_index=True,
            )

            st.divider()
            st.subheader(tr("🔬 3D PPI 인터페이스 분석", "🔬 3D PPI Interface Analysis", lang))
            sel_p_idx = st.selectbox(
                tr("3D로 확인할 PPI 클러스터 선택", "Select PPI Cluster for 3D Inspection", lang),
                options=list(range(len(ppi_res.poses))),
                format_func=lambda i: (
                    f"Rank #{ppi_res.poses[i].rank} — PPI {ppi_res.poses[i].metrics.ppi_score:.2f} "
                    f"({tr('염다리', 'Salt', lang)} {ppi_res.poses[i].metrics.salt_bridge_count}, "
                    f"{tr('수소결합', 'H-bond', lang)} {ppi_res.poses[i].metrics.hbond_count}, "
                    f"BSA {ppi_res.poses[i].metrics.approx_bsa_a2:.0f} Å²)"
                ),
                key="sel_ppi_rank",
            )
            sel_p = ppi_res.poses[sel_p_idx]
            if sel_p.complex_pdb_path:
                lig_a_path = st.session_state["ppi_a_lig_sdf"]
                lig_b_path = sel_p.transformed_ligand_b_sdf_path
                lig_a_txt_sdf = Path(lig_a_path).read_text(encoding="utf-8") if (lig_a_path and Path(lig_a_path).exists()) else None
                lig_b_txt_sdf = Path(lig_b_path).read_text(encoding="utf-8") if (lig_b_path and Path(lig_b_path).exists()) else None

                lig_a_contacts = (
                    analyze_ligand_protein_contacts(sel_p.complex_pdb_path, lig_a_path, part_name="Ligand A")
                    if lig_a_txt_sdf
                    else []
                )
                lig_b_contacts = (
                    analyze_ligand_protein_contacts(sel_p.complex_pdb_path, lig_b_path, part_name="Ligand B")
                    if lig_b_txt_sdf
                    else []
                )

                st.caption(
                    tr(
                        "파란색(Chain A): 단백질 A | 보라색(Chain B): 단백질 B | 주황색: 인터페이스 작용기 | "
                        "분홍 점선: 염다리 | 노란 점선: PPI 수소결합 | 하늘/보라 점선: 리간드–단백질 상호작용",
                        "Blue (Chain A): Protein A | Violet (Chain B): Protein B | Orange: Interface residues | "
                        "Pink dashed: Salt bridge | Yellow dashed: PPI H-bond | Cyan/Violet dashed: Ligand–Protein contacts",
                        lang,
                    )
                )
                render_ternary_3dmol_viewer(
                    complex_pdb_text=Path(sel_p.complex_pdb_path).read_text(encoding="utf-8"),
                    ligand_a_sdf_text=lig_a_txt_sdf,
                    ligand_b_sdf_text=lig_b_txt_sdf,
                    ppi_contacts=sel_p.metrics.contacts,
                    warhead_a_contacts=lig_a_contacts,
                    warhead_b_contacts=lig_b_contacts,
                    label_a_part=tr("리간드 A–단백질", "Ligand A–Protein", lang),
                    label_b_part=tr("리간드 B–단백질", "Ligand B–Protein", lang),
                    view_storage_key=f"ppi_free_rank{sel_p.rank}_{len(ppi_res.poses)}",
                    height=540,
                    lang=lang,
                )

                it1, it2, it3 = st.tabs(
                    [
                        tr(f"① 단백질 간 PPI ({len(sel_p.metrics.contacts)})", f"① Protein–Protein PPI ({len(sel_p.metrics.contacts)})", lang),
                        tr(f"② 리간드 A ↔ 단백질 ({len(lig_a_contacts)})", f"② Ligand A ↔ Protein ({len(lig_a_contacts)})", lang),
                        tr(f"③ 리간드 B ↔ 단백질 ({len(lig_b_contacts)})", f"③ Ligand B ↔ Protein ({len(lig_b_contacts)})", lang),
                    ]
                )
                with it1:
                    if sel_p.metrics.contacts:
                        st.dataframe(
                            pd.DataFrame(
                                [
                                    {
                                        tr("단백질 A", "Protein A", lang): f"A:{c.resname_a}{c.resseq_a} ({c.atom_a})",
                                        tr("단백질 B", "Protein B", lang): f"B:{c.resname_b}{c.resseq_b} ({c.atom_b})",
                                        "Distance (Å)": c.distance_a,
                                        "Interaction": c.interaction_type,
                                    }
                                    for c in sel_p.metrics.contacts
                                ]
                            ),
                            width="stretch",
                            hide_index=True,
                        )
                    else:
                        st.info(tr("탐지된 단백질 간 접촉이 없습니다.", "No protein–protein contacts detected.", lang))
                with it2:
                    if lig_a_contacts:
                        st.dataframe(
                            pd.DataFrame(
                                [
                                    {
                                        tr("대상 단백질", "Target Protein", lang): (
                                            f"Chain {c.protein_chain} ({tr('단백질 A', 'Protein A', lang) if c.protein_chain == 'A' else tr('단백질 B · 교차접촉', 'Protein B · Cross', lang)})"
                                        ),
                                        "Residue": f"{c.protein_chain}:{c.resname}{c.resseq}",
                                        "Protein Atom": c.protein_atom,
                                        "Ligand Atom": c.ligand_atom,
                                        "Distance (Å)": c.distance_a,
                                        "Interaction": c.interaction_type,
                                    }
                                    for c in lig_a_contacts
                                ]
                            ),
                            width="stretch",
                            hide_index=True,
                        )
                    else:
                        st.info(tr("리간드 A가 없거나 4.0 Å 이내 접촉이 없습니다.", "No Ligand A loaded or no contacts within 4.0 Å.", lang))
                with it3:
                    if lig_b_contacts:
                        st.dataframe(
                            pd.DataFrame(
                                [
                                    {
                                        tr("대상 단백질", "Target Protein", lang): (
                                            f"Chain {c.protein_chain} ({tr('단백질 A · 교차접촉', 'Protein A · Cross', lang) if c.protein_chain == 'A' else tr('단백질 B', 'Protein B', lang)})"
                                        ),
                                        "Residue": f"{c.protein_chain}:{c.resname}{c.resseq}",
                                        "Protein Atom": c.protein_atom,
                                        "Ligand Atom": c.ligand_atom,
                                        "Distance (Å)": c.distance_a,
                                        "Interaction": c.interaction_type,
                                    }
                                    for c in lig_b_contacts
                                ]
                            ),
                            width="stretch",
                            hide_index=True,
                        )
                    else:
                        st.info(tr("리간드 B가 없거나 4.0 Å 이내 접촉이 없습니다.", "No Ligand B loaded or no contacts within 4.0 Å.", lang))

                st.download_button(
                    tr(f"📥 Rank #{sel_p.rank} PPI 복합체 다운로드 (.pdb)", f"📥 Download Rank #{sel_p.rank} PPI Complex (.pdb)", lang),
                    data=Path(sel_p.complex_pdb_path).read_bytes(),
                    file_name=f"ppi_rank{sel_p.rank}_complex.pdb",
                    mime="chemical/x-pdb",
                    width="stretch",
                )

    # ------------------------------------------------------------------
    # TAB 6: PROTAC Ternary Complex Docking (Exit-Vector + Linker Bridging)
    # ------------------------------------------------------------------
    elif active_page == "tab6":
        st.subheader(tr("🧬 PROTAC 삼중복합체 도킹 (출구 제약 + 링커 연결)", "🧬 PROTAC Ternary Complex Docking (Exit-Vector + Linker Bridging)", lang))
        st.caption(
            tr(
                "① POI(+Warhead A)와 E3 Ligase(+Warhead B)를 각각 한 덩어리(Holo)로 묶어 출구 거리 제약 PPI 도킹을 수행한 뒤, "
                "② 두 Warhead 사이를 링커로 연결(MMFF94s 3D 피팅)해 **단백질 간 / Warhead A·B–단백질 / 링커–단백질** 상호작용을 세분화 분석합니다.",
                "① Runs exit-vector-constrained Holo–Holo PPI docking for POI(+Warhead A) and E3(+Warhead B), then "
                "② bridges both warheads via a linker (MMFF94s 3D fitting) with 4-way granular interaction analysis (**PPI / Warhead A·B–Protein / Linker–Protein**).",
                lang,
            )
        )

        cur_single_res: Optional[DockingResult] = st.session_state["docking_result"]
        cur_single_rec: Optional[PreparedReceptor] = st.session_state["prepared_receptor"]
        cur_single_lig: Optional[PreparedLigand] = st.session_state["prepared_ligand"]

        # Section 1: Holo Unit A & Holo Unit B Inputs
        ha_col, hb_col = st.columns(2)
        with ha_col:
            st.markdown(tr("#### 🔵 덩어리 A — POI + Warhead A", "#### 🔵 Unit A — POI + Warhead A", lang))
            if cur_single_res is not None and cur_single_rec is not None:
                if st.button(
                    tr("📥 3번 탭 단일 도킹 결과 → 덩어리 A로 가져오기", "📥 Import Tab 3 Docking Result → Unit A", lang),
                    width="stretch",
                    key="import_to_a",
                ):
                    top_sdf_path = WORK_ROOT / "protac_inputs" / f"wha_{cur_single_rec.pdb_id}.sdf"
                    top_sdf_path.parent.mkdir(parents=True, exist_ok=True)
                    top_sdf_path.write_text(
                        extract_single_pose_sdf(cur_single_res.docked_sdf_path, pose_rank=1),
                        encoding="utf-8",
                    )
                    st.session_state["protac_poi_label"] = st.session_state["selected_pdb_id"]
                    st.session_state["protac_poi_pdb"] = cur_single_res.receptor_pdb_path
                    st.session_state["protac_wha_label"] = cur_single_lig.name if cur_single_lig else "docked_warhead_A"
                    st.session_state["protac_wha_sdf"] = str(top_sdf_path.resolve())
                    st.session_state["protac_ref_e3_pdb"] = None
                    st.session_state["protac_ref_sdf"] = None
                    st.success(tr("단일 도킹 결과를 덩어리 A(POI + Warhead A)에 반영했습니다.", "Imported docking result into Unit A (POI + Warhead A).", lang))

            poi_up = st.file_uploader(tr("POI 단백질 (.pdb / .cif)", "POI Protein (.pdb / .cif)", lang), type=["pdb", "cif", "mmcif"], key="up_poi_pdb")
            if poi_up is not None:
                p_out = WORK_ROOT / "protac_inputs" / f"poi_{re.sub(r'[^A-Za-z0-9._-]+', '_', poi_up.name)}"
                p_out.parent.mkdir(parents=True, exist_ok=True)
                p_out.write_bytes(poi_up.getvalue())
                st.session_state["protac_poi_label"] = poi_up.name
                st.session_state["protac_poi_pdb"] = str(p_out.resolve())

            wha_up = st.file_uploader(tr("결합된 Warhead A (.sdf)", "Bound Warhead A (.sdf)", lang), type=["sdf", "mol"], key="up_wha_sdf")
            if wha_up is not None:
                w_out = WORK_ROOT / "protac_inputs" / f"wha_{re.sub(r'[^A-Za-z0-9._-]+', '_', wha_up.name)}"
                w_out.parent.mkdir(parents=True, exist_ok=True)
                w_out.write_bytes(wha_up.getvalue())
                st.session_state["protac_wha_label"] = wha_up.name
                st.session_state["protac_wha_sdf"] = str(w_out.resolve())

            if st.session_state["protac_poi_pdb"] and st.session_state["protac_wha_sdf"]:
                st.success(
                    tr(
                        f"✅ 준비됨: `{st.session_state['protac_poi_label']}` + `{st.session_state['protac_wha_label']}`",
                        f"✅ Ready: `{st.session_state['protac_poi_label']}` + `{st.session_state['protac_wha_label']}`",
                        lang,
                    )
                )
            else:
                st.info(
                    tr(
                        "왼쪽 사이드바 **Example → 5T35**를 누르거나 POI + Warhead A를 불러오세요.",
                        "Click **Example → 5T35** in the sidebar or upload POI + Warhead A.",
                        lang,
                    )
                )

        with hb_col:
            st.markdown(tr("#### 🟣 덩어리 B — E3 Ligase + Warhead B", "#### 🟣 Unit B — E3 Ligase + Warhead B", lang))
            if cur_single_res is not None and cur_single_rec is not None:
                if st.button(
                    tr("📥 3번 탭 단일 도킹 결과 → 덩어리 B로 가져오기", "📥 Import Tab 3 Docking Result → Unit B", lang),
                    width="stretch",
                    key="import_to_b",
                ):
                    top_sdf_path = WORK_ROOT / "protac_inputs" / f"whb_{cur_single_rec.pdb_id}.sdf"
                    top_sdf_path.parent.mkdir(parents=True, exist_ok=True)
                    top_sdf_path.write_text(
                        extract_single_pose_sdf(cur_single_res.docked_sdf_path, pose_rank=1),
                        encoding="utf-8",
                    )
                    st.session_state["protac_e3_label"] = st.session_state["selected_pdb_id"]
                    st.session_state["protac_e3_pdb"] = cur_single_res.receptor_pdb_path
                    st.session_state["protac_whb_label"] = cur_single_lig.name if cur_single_lig else "docked_warhead_B"
                    st.session_state["protac_whb_sdf"] = str(top_sdf_path.resolve())
                    st.session_state["protac_ref_e3_pdb"] = None
                    st.session_state["protac_ref_sdf"] = None
                    st.success(tr("단일 도킹 결과를 덩어리 B(E3 + Warhead B)에 반영했습니다.", "Imported docking result into Unit B (E3 + Warhead B).", lang))

            e3_up = st.file_uploader(tr("E3 Ligase 단백질 (.pdb / .cif)", "E3 Ligase Protein (.pdb / .cif)", lang), type=["pdb", "cif", "mmcif"], key="up_e3_pdb")
            if e3_up is not None:
                e_out = WORK_ROOT / "protac_inputs" / f"e3_{re.sub(r'[^A-Za-z0-9._-]+', '_', e3_up.name)}"
                e_out.parent.mkdir(parents=True, exist_ok=True)
                e_out.write_bytes(e3_up.getvalue())
                st.session_state["protac_e3_label"] = e3_up.name
                st.session_state["protac_e3_pdb"] = str(e_out.resolve())

            whb_up = st.file_uploader(tr("결합된 Warhead B (.sdf)", "Bound Warhead B (.sdf)", lang), type=["sdf", "mol"], key="up_whb_sdf")
            if whb_up is not None:
                wb_out = WORK_ROOT / "protac_inputs" / f"whb_{re.sub(r'[^A-Za-z0-9._-]+', '_', whb_up.name)}"
                wb_out.parent.mkdir(parents=True, exist_ok=True)
                wb_out.write_bytes(whb_up.getvalue())
                st.session_state["protac_whb_label"] = whb_up.name
                st.session_state["protac_whb_sdf"] = str(wb_out.resolve())

            if st.session_state["protac_e3_pdb"] and st.session_state["protac_whb_sdf"]:
                st.success(
                    tr(
                        f"✅ 준비됨: `{st.session_state['protac_e3_label']}` + `{st.session_state['protac_whb_label']}`",
                        f"✅ Ready: `{st.session_state['protac_e3_label']}` + `{st.session_state['protac_whb_label']}`",
                        lang,
                    )
                )
            else:
                st.info(
                    tr(
                        "왼쪽 사이드바 **Example → 5T35**를 누르거나 E3 + Warhead B를 불러오세요.",
                        "Click **Example → 5T35** in the sidebar or upload E3 + Warhead B.",
                        lang,
                    )
                )

        st.divider()
        st.markdown(tr("#### 🔗 링커 연결 설정 (PROTAC 구성)", "#### 🔗 Linker Configuration (PROTAC Assembly)", lang))
        protac_mode_labels = {
            "full_smiles": tr("전체 PROTAC SMILES 직접 입력 (Warhead 자동 매핑)", "Full PROTAC SMILES Input (Auto Warhead Mapping)", lang),
            "builtin_linker": tr("단일 내장/커스텀 링커 선택", "Single Built-in / Custom Linker", lang),
            "multi_linker": tr("🧪 다중 링커 일괄 스크리닝 (Multi-Linker Screening)", "🧪 Multi-Linker Batch Screening", lang),
        }
        protac_mode = st.radio(
            tr("PROTAC 정의 방식", "PROTAC Definition Mode", lang),
            options=["full_smiles", "builtin_linker", "multi_linker"],
            format_func=lambda k: protac_mode_labels[k],
            horizontal=True,
            key="protac_def_mode_key",
        )

        chosen_protac_smiles: Optional[str] = None
        chosen_linker_smiles: Optional[str] = None
        selected_screen_linkers: List[object] = []
        default_span = (5.0, 14.0)

        if protac_mode == "full_smiles":
            smi_in = st.text_input(
                tr("전체 PROTAC SMILES", "Full PROTAC SMILES", lang),
                value=st.session_state["protac_smiles_input"],
                placeholder=tr(
                    "Warhead A – Linker – Warhead B가 모두 연결된 전체 PROTAC SMILES 입력",
                    "Enter complete PROTAC SMILES connecting Warhead A – Linker – Warhead B",
                    lang,
                ),
            )
            st.session_state["protac_smiles_input"] = smi_in
            chosen_protac_smiles = smi_in.strip() or None
        elif protac_mode == "builtin_linker":
            lk_c1, lk_c2 = st.columns([2, 2.5])
            preset_names = [f"{p.name} ({p.min_span_a:.0f}~{p.max_span_a:.0f} Å) — {p.description}" for p in BUILTIN_LINKERS] + [
                tr("커스텀 링커 SMILES 직접 입력 ([*:1]...[*:2])", "Custom Linker SMILES ([*:1]...[*:2])", lang)
            ]
            sel_lk_idx = lk_c1.selectbox(tr("링커 선택", "Select Linker", lang), options=list(range(len(preset_names))), format_func=lambda i: preset_names[i], index=2)
            if sel_lk_idx < len(BUILTIN_LINKERS):
                preset = BUILTIN_LINKERS[sel_lk_idx]
                chosen_linker_smiles = lk_c2.text_input(tr("선택된 링커 SMILES", "Selected Linker SMILES", lang), value=preset.smiles, disabled=True)
                default_span = (preset.min_span_a, preset.max_span_a)
            else:
                chosen_linker_smiles = lk_c2.text_input(
                    tr("커스텀 링커 SMILES ([*:1], [*:2] 포함)", "Custom Linker SMILES (with [*:1], [*:2])", lang),
                    value="[*:1]CCOCCOCCOCC(=O)[*:2]",
                ).strip() or None
        else:
            st.caption(
                tr(
                    "하나의 공유 Holo-PPI 앙상블을 생성한 뒤 선택한 모든 링커를 한 번에 피팅·스코어링하여 최적 링커 길이를 자동 비교합니다.",
                    "Generates one shared Holo-PPI ensemble and fits/scores every selected linker in parallel span windows to rank optimal linker length & chemistry.",
                    lang,
                )
            )
            builtin_labels = [f"{p.name} ({p.min_span_a:.0f}~{p.max_span_a:.0f} Å)" for p in BUILTIN_LINKERS]
            default_sel = [builtin_labels[i] for i in (1, 2, 4, 6) if i < len(builtin_labels)]
            chosen_multi_labels = st.multiselect(
                tr("스크리닝할 내장 링커 선택", "Select Built-in Linkers to Screen", lang),
                options=builtin_labels,
                default=default_sel,
                key="protac_multi_linkers_sel",
            )
            label_to_preset = {f"{p.name} ({p.min_span_a:.0f}~{p.max_span_a:.0f} Å)": p for p in BUILTIN_LINKERS}
            selected_screen_linkers = [label_to_preset[lbl] for lbl in chosen_multi_labels if lbl in label_to_preset]

            custom_multi_txt = st.text_area(
                tr(
                    "추가 커스텀 링커 (선택, 한 줄당 `이름,SMILES` 형식 · `[*:1]`과 `[*:2]` 포함)",
                    "Optional Custom Linkers (one `Name,SMILES` per line with `[*:1]` and `[*:2]`)",
                    lang,
                ),
                value="",
                height=72,
                placeholder="Custom_PEG2_Amide,[*:1]CCOCCOCC(=O)[*:2]",
                key="protac_custom_multi_txt",
            )
            for ln_i, raw_ln in enumerate(custom_multi_txt.splitlines(), start=1):
                raw_ln = raw_ln.strip()
                if not raw_ln or raw_ln.startswith("#"):
                    continue
                if "," in raw_ln:
                    cn, cs = raw_ln.split(",", 1)
                    if cs.strip():
                        selected_screen_linkers.append((cn.strip() or f"Custom_{ln_i}", cs.strip()))
                else:
                    selected_screen_linkers.append((f"Custom_{ln_i}", raw_ln))

        if protac_mode != "multi_linker":
            pc1, pc2, pc3, pc4 = st.columns([1.8, 1.4, 1.2, 1.0])
            span_range = pc1.slider(
                tr("출구 원자 거리 범위 (Å)", "Exit-Vector Distance Span (Å)", lang),
                min_value=3.5,
                max_value=22.0,
                value=(float(default_span[0]), float(default_span[1])),
                step=0.5,
                key="protac_span",
            )
            n_ppi_samples = pc2.slider(tr("Holo-PPI 샘플 수", "Holo-PPI Samples", lang), min_value=2000, max_value=16000, value=6000, step=1000, key="protac_samples")
            n_ppi_clusters = pc3.slider(tr("링커 피팅 클러스터", "Linker-Fit Clusters", lang), min_value=5, max_value=20, value=10, step=1, key="protac_clusters")
            protac_seed = pc4.number_input("Seed", min_value=1, max_value=99999, value=42, key="protac_seed")
        else:
            span_range = (4.0, 18.0)
            pc2, pc3, pc4 = st.columns([1.6, 1.4, 1.0])
            n_ppi_samples = pc2.slider(tr("공유 Holo-PPI 샘플 수", "Shared Holo-PPI Samples", lang), min_value=2000, max_value=16000, value=6000, step=1000, key="protac_samples")
            n_ppi_clusters = pc3.slider(tr("공유 PPI 클러스터 수", "Shared PPI Clusters", lang), min_value=8, max_value=30, value=16, step=2, key="protac_clusters")
            protac_seed = pc4.number_input("Seed", min_value=1, max_value=99999, value=42, key="protac_seed")

        protac_refine_on = st.checkbox(
            tr(
                "✨ 상위 삼중복합체 OpenMM OBC2 인터페이스 측쇄 국소 완화 (강체 PPI 측쇄 충돌 해소)",
                "✨ OpenMM OBC2 Local Interface Side-Chain Refinement on Top Ternary Poses",
                lang,
            ),
            value=False,
            key="protac_refine_on",
        )

        has_holo_files = all(
            st.session_state[k] and Path(st.session_state[k]).exists()
            for k in ("protac_poi_pdb", "protac_wha_sdf", "protac_e3_pdb", "protac_whb_sdf")
        )
        if protac_mode == "multi_linker":
            ready_holo = has_holo_files and len(selected_screen_linkers) >= 1
            run_btn_lbl = tr(
                f"🚀 다중 링커 일괄 스크리닝 ({len(selected_screen_linkers)}종)",
                f"🚀 Screen {len(selected_screen_linkers)} Linkers",
                lang,
            )
        else:
            ready_holo = has_holo_files and bool(chosen_protac_smiles or chosen_linker_smiles)
            run_btn_lbl = tr("🚀 PROTAC 삼중복합체 도킹 실행", "🚀 Run PROTAC Ternary Docking", lang)

        pbtn_col, pprog_col = st.columns([1.3, 2.7], vertical_alignment="center")
        run_protac_clicked = pbtn_col.button(
            run_btn_lbl,
            type="primary",
            width="stretch",
            disabled=not ready_holo,
        )
        protac_prog_slot = pprog_col.empty()

        if run_protac_clicked and ready_holo:
            p_bar = protac_prog_slot.progress(0.0, text=tr("PROTAC 삼중복합체 도킹 초기화 중...", "Initializing PROTAC ternary docking...", lang))

            def _on_protac_prog(frac: float, msg: str) -> None:
                p_bar.progress(min(1.0, max(0.0, float(frac))), text=msg)

            try:
                if protac_mode == "multi_linker":
                    scr_res = screen_protac_linkers(
                        poi_pdb=st.session_state["protac_poi_pdb"],
                        warhead_a_sdf=st.session_state["protac_wha_sdf"],
                        e3_pdb=st.session_state["protac_e3_pdb"],
                        warhead_b_sdf=st.session_state["protac_whb_sdf"],
                        linkers=selected_screen_linkers,
                        output_dir=WORK_ROOT / "protac_linker_screening",
                        n_ppi_samples=int(n_ppi_samples),
                        n_ppi_clusters=int(n_ppi_clusters),
                        n_output_poses_per_linker=5,
                        n_linker_confs=6,
                        seed=int(protac_seed),
                        refine_top_k=1 if protac_refine_on else 0,
                        progress_callback=_on_protac_prog,
                    )
                    st.session_state["protac_linker_screen_result"] = scr_res
                    best_ok = next((it for it in scr_res.items if it.status == "ok" and it.result and it.result.poses), None)
                    if best_ok is not None:
                        st.session_state["protac_result"] = best_ok.result
                    ok_cnt = sum(1 for it in scr_res.items if it.status == "ok")
                    st.success(
                        tr(
                            f"다중 링커 스크리닝 완료! ({ok_cnt}/{len(scr_res.items)}종 피팅 성공, {scr_res.elapsed_seconds:.1f}초 소요)",
                            f"Multi-linker screening complete! ({ok_cnt}/{len(scr_res.items)} fitted in {scr_res.elapsed_seconds:.1f} s)",
                            lang,
                        )
                    )
                else:
                    pipeline = PROTACDockingPipeline()
                    t_res = pipeline.run(
                        poi_pdb=st.session_state["protac_poi_pdb"],
                        warhead_a_sdf=st.session_state["protac_wha_sdf"],
                        e3_pdb=st.session_state["protac_e3_pdb"],
                        warhead_b_sdf=st.session_state["protac_whb_sdf"],
                        output_dir=WORK_ROOT / "protac_ternary_runs",
                        protac_smiles=chosen_protac_smiles,
                        linker_smiles=chosen_linker_smiles,
                        min_linker_dist_a=float(span_range[0]),
                        max_linker_dist_a=float(span_range[1]),
                        n_ppi_samples=int(n_ppi_samples),
                        n_ppi_clusters=int(n_ppi_clusters),
                        n_output_poses=min(10, int(n_ppi_clusters)),
                        n_linker_confs=6,
                        seed=int(protac_seed),
                        reference_e3_pdb=st.session_state["protac_ref_e3_pdb"],
                        reference_protac_sdf=st.session_state["protac_ref_sdf"],
                        refine_top_k=3 if protac_refine_on else 0,
                        progress_callback=_on_protac_prog,
                    )
                    st.session_state["protac_result"] = t_res
                    st.success(
                        tr(
                            f"PROTAC 삼중복합체 도킹 완료! ({len(t_res.poses)}개 후보, {t_res.elapsed_seconds:.1f}초 소요)",
                            f"PROTAC ternary docking complete! ({len(t_res.poses)} poses in {t_res.elapsed_seconds:.1f} s)",
                            lang,
                        )
                    )
            except Exception as exc:
                protac_prog_slot.empty()
                st.error(tr(f"PROTAC 도킹 중 오류 발생: {exc}", f"PROTAC docking error: {exc}", lang))
        else:
            prev_t: Optional[TernaryDockingResult] = st.session_state["protac_result"]
            if prev_t is not None:
                protac_prog_slot.progress(
                    1.0,
                    text=tr(
                        f"최근 삼중복합체 도킹 완료 ({len(prev_t.poses)}개 후보, {prev_t.elapsed_seconds:.1f}s)",
                        f"Last ternary docking complete ({len(prev_t.poses)} poses, {prev_t.elapsed_seconds:.1f}s)",
                        lang,
                    ),
                )
            else:
                protac_prog_slot.caption(
                    tr(
                        "덩어리 A·B와 링커(또는 PROTAC SMILES)를 준비한 뒤 실행 버튼을 누르세요.",
                        "Prepare Units A & B and a linker (or full PROTAC SMILES), then click Run.",
                        lang,
                    )
                )

        # Multi-linker screening comparison table + one-click linker selector for 3D viewer below
        scr_res_saved: Optional[LinkerScreeningResult] = st.session_state.get("protac_linker_screen_result")
        if scr_res_saved is not None and scr_res_saved.items:
            st.divider()
            st.subheader(tr("🏆 다중 링커 스크리닝 비교 결과", "🏆 Multi-Linker Screening Comparison", lang))
            scr_rows = []
            for it in scr_res_saved.items:
                scr_rows.append(
                    {
                        "Rank": it.rank,
                        tr("링커", "Linker", lang): it.linker_name,
                        tr("스팬 (Å)", "Span (Å)", lang): f"{it.min_span_a:.1f}–{it.max_span_a:.1f}",
                        tr("상태", "Status", lang): "✅ OK" if it.status == "ok" else ("⚠️ No fit" if it.status == "no_fit" else "❌ Error"),
                        "Best Ternary Score": it.best_ternary_score,
                        "Best PPI Score": it.best_ppi_score,
                        tr("링커 ΔE (kcal/mol)", "Linker ΔE", lang): it.best_linker_strain_kcal_mol,
                        tr("링커 충돌", "Clashes", lang): it.best_linker_clashes,
                        tr("출구 거리 (Å)", "Exit Dist (Å)", lang): it.best_exit_dist_a,
                        tr("피팅 포즈", "Fitted Poses", lang): it.n_fitted_poses,
                    }
                )
            st.dataframe(pd.DataFrame(scr_rows), width="stretch", hide_index=True)

            ok_items = [it for it in scr_res_saved.items if it.status == "ok" and it.result and it.result.poses]
            if ok_items:
                sel_scr_idx = st.selectbox(
                    tr("🔎 3D 삼중복합체 및 상호작용을 확인할 링커 선택", "🔎 Select Screened Linker for 3D Inspection", lang),
                    options=list(range(len(ok_items))),
                    format_func=lambda i: (
                        f"Rank #{ok_items[i].rank} · {ok_items[i].linker_name} — "
                        f"Ternary {ok_items[i].best_ternary_score:.2f} (PPI {ok_items[i].best_ppi_score:.2f}, "
                        f"ΔE {ok_items[i].best_linker_strain_kcal_mol:.1f} kcal/mol)"
                    ),
                    key="sel_screened_linker_3d",
                )
                st.session_state["protac_result"] = ok_items[sel_scr_idx].result

        t_res: Optional[TernaryDockingResult] = st.session_state["protac_result"]
        if t_res is not None and t_res.poses:
            st.divider()
            top_t = t_res.poses[0]
            tm1, tm2, tm3, tm4 = st.columns(4)
            tm1.metric("Top-1 Ternary Score", f"{top_t.ternary_score:.2f}")
            tm2.metric("Top-1 PPI Score", f"{top_t.ppi_metrics.ppi_score:.2f}")
            tm3.metric(tr("링커 변형 에너지 (ΔE)", "Linker Strain (ΔE)", lang), f"{top_t.linker_strain_kcal_mol:.1f} kcal/mol")
            tm4.metric(tr("링커 충돌 / 근사 BSA", "Linker Clashes / BSA", lang), f"{top_t.linker_clashes} / {top_t.ppi_metrics.approx_bsa_a2:.0f} Å²")

            t_rows = []
            for p in t_res.poses:
                m = p.ppi_metrics
                row = {
                    "Rank": p.rank,
                    "Ternary Score": p.ternary_score,
                    "PPI Score": m.ppi_score,
                    tr("염다리", "Salt Bridges", lang): m.salt_bridge_count,
                    tr("수소결합", "H-bonds", lang): m.hbond_count,
                    tr("소수성", "Hydrophobic", lang): m.hydrophobic_contact_count,
                    tr("근사 BSA (Å²)", "Approx. BSA (Å²)", lang): m.approx_bsa_a2,
                    tr("링커 ΔE (kcal/mol)", "Linker ΔE (kcal/mol)", lang): p.linker_strain_kcal_mol,
                    tr("링커 충돌", "Linker Clashes", lang): p.linker_clashes,
                    "WH-A/B RMSD (Å)": f"{p.warhead_a_rmsd_a:.2f} / {p.warhead_b_rmsd_a:.2f}",
                    tr("출구 거리 (Å)", "Exit Dist (Å)", lang): m.exit_distance_a,
                    tr("측쇄 완화", "Refined", lang): "✨ OBC2" if p.interface_refined else "Rigid",
                }
                if p.l_rmsd_a is not None:
                    row["E3 L-RMSD (Å)"] = p.l_rmsd_a
                t_rows.append(row)
            st.dataframe(pd.DataFrame(t_rows), width="stretch", hide_index=True)

            st.divider()
            st.subheader(tr("🔬 3D 삼중복합체 포즈 & 세분화 상호작용 분석", "🔬 3D Ternary Pose & Granular Interaction Analysis", lang))
            sv1, sv2 = st.columns([2.5, 1.3])
            sel_t_idx = sv1.selectbox(
                tr("3D로 확인할 삼중복합체 포즈 선택", "Select Ternary Pose for 3D Inspection", lang),
                options=list(range(len(t_res.poses))),
                format_func=lambda i: (
                    f"Rank #{t_res.poses[i].rank} — Ternary {t_res.poses[i].ternary_score:.2f} "
                    f"(PPI {t_res.poses[i].ppi_metrics.ppi_score:.2f}, {tr('염다리', 'Salt', lang)} {t_res.poses[i].ppi_metrics.salt_bridge_count}, "
                    f"{tr('링커', 'Linker', lang)} ΔE {t_res.poses[i].linker_strain_kcal_mol:.1f} kcal/mol)"
                ),
            )
            t_cutoff = sv2.slider(
                tr("리간드·링커 탐색 반경 (Å)", "Ligand / Linker Cutoff (Å)", lang),
                min_value=3.0,
                max_value=5.0,
                value=4.0,
                step=0.2,
                key="protac_cutoff",
            )
            sel_t = t_res.poses[sel_t_idx]

            if sel_t.complex_pdb_path and sel_t.protac_sdf_path:
                breakdown = analyze_protac_interactions(
                    complex_pdb_path=sel_t.complex_pdb_path,
                    protac_sdf_path=sel_t.protac_sdf_path,
                    warhead_a_sdf=t_res.warhead_a_sdf,
                    warhead_b_sdf=t_res.warhead_b_sdf,
                    ppi_contacts=sel_t.ppi_metrics.contacts,
                    cutoff_a=float(t_cutoff),
                )

                st.caption(
                    tr(
                        "파랑(Chain A): POI | 보라(Chain B): E3 | 하늘: PROTAC | 주황: 작용기 | "
                        "분홍/노랑 점선: 단백질 간(PPI) | 하늘 점선: Warhead A–단백질 | 보라 점선: Warhead B–단백질 | 연두 점선: 링커–단백질",
                        "Blue (Chain A): POI | Violet (Chain B): E3 | Cyan: PROTAC | Orange: Residues | "
                        "Pink/Yellow dashed: PPI | Cyan dashed: Warhead A–Protein | Violet dashed: Warhead B–Protein | Lime dashed: Linker–Protein",
                        lang,
                    )
                )
                render_ternary_3dmol_viewer(
                    complex_pdb_text=Path(sel_t.complex_pdb_path).read_text(encoding="utf-8"),
                    protac_sdf_text=Path(sel_t.protac_sdf_path).read_text(encoding="utf-8"),
                    ppi_contacts=breakdown.ppi_contacts,
                    warhead_a_contacts=breakdown.warhead_a_contacts,
                    warhead_b_contacts=breakdown.warhead_b_contacts,
                    linker_contacts=breakdown.linker_contacts,
                    label_a_part=tr("Warhead A–단백질", "Warhead A–Protein", lang),
                    label_b_part=tr("Warhead B–단백질", "Warhead B–Protein", lang),
                    view_storage_key=f"ternary_rank{sel_t.rank}_{len(t_res.poses)}",
                    height=560,
                    lang=lang,
                )

                # 4-way granular interaction tables
                sub1, sub2, sub3, sub4 = st.tabs(
                    [
                        tr(f"① 단백질 간 PPI ({len(breakdown.ppi_contacts)})", f"① Protein–Protein PPI ({len(breakdown.ppi_contacts)})", lang),
                        tr(f"② Warhead A ↔ 단백질 ({len(breakdown.warhead_a_contacts)})", f"② Warhead A ↔ Protein ({len(breakdown.warhead_a_contacts)})", lang),
                        tr(f"③ Warhead B ↔ 단백질 ({len(breakdown.warhead_b_contacts)})", f"③ Warhead B ↔ Protein ({len(breakdown.warhead_b_contacts)})", lang),
                        tr(f"④ 링커 ↔ 단백질 ({len(breakdown.linker_contacts)})", f"④ Linker ↔ Protein ({len(breakdown.linker_contacts)})", lang),
                    ]
                )
                with sub1:
                    if breakdown.ppi_contacts:
                        st.dataframe(
                            pd.DataFrame(
                                [
                                    {
                                        "POI (Chain A)": f"A:{c.resname_a}{c.resseq_a} ({c.atom_a})",
                                        "E3 (Chain B)": f"B:{c.resname_b}{c.resseq_b} ({c.atom_b})",
                                        "Distance (Å)": c.distance_a,
                                        "Interaction": c.interaction_type,
                                    }
                                    for c in breakdown.ppi_contacts
                                ]
                            ),
                            width="stretch",
                            hide_index=True,
                        )
                    else:
                        st.info(tr("탐지된 단백질 간 접촉이 없습니다.", "No protein–protein contacts detected.", lang))

                def _render_part_table(part_contacts, primary_chain: str) -> None:
                    if not part_contacts:
                        st.info(tr(f"{t_cutoff:.1f} Å 이내 상호작용이 없습니다.", f"No contacts found within {t_cutoff:.1f} Å.", lang))
                        return
                    st.dataframe(
                        pd.DataFrame(
                            [
                                {
                                    tr("대상 단백질", "Target Protein", lang): (
                                        f"Chain {c.protein_chain} ({'POI' if c.protein_chain == 'A' else 'E3'}"
                                        + (tr(" · 교차접촉", " · Cross", lang) if (primary_chain and c.protein_chain != primary_chain) else "")
                                        + ")"
                                    ),
                                    "Residue": f"{c.protein_chain}:{c.resname}{c.resseq}",
                                    "Protein Atom": c.protein_atom,
                                    "PROTAC Atom": c.ligand_atom,
                                    "Distance (Å)": c.distance_a,
                                    "Interaction": c.interaction_type,
                                }
                                for c in part_contacts
                            ]
                        ),
                        width="stretch",
                        hide_index=True,
                    )

                with sub2:
                    _render_part_table(breakdown.warhead_a_contacts, primary_chain="A")
                with sub3:
                    _render_part_table(breakdown.warhead_b_contacts, primary_chain="B")
                with sub4:
                    _render_part_table(breakdown.linker_contacts, primary_chain="")

                tdl1, tdl2, tdl3 = st.columns(3)
                tdl1.download_button(
                    tr(f"📥 Rank #{sel_t.rank} 단백질 복합체 (.pdb)", f"📥 Rank #{sel_t.rank} Protein Complex (.pdb)", lang),
                    data=Path(sel_t.complex_pdb_path).read_bytes(),
                    file_name=f"protac_ternary_rank{sel_t.rank}_complex.pdb",
                    mime="chemical/x-pdb",
                    width="stretch",
                )
                tdl2.download_button(
                    f"📥 Rank #{sel_t.rank} PROTAC 3D (.sdf)",
                    data=Path(sel_t.protac_sdf_path).read_bytes(),
                    file_name=f"protac_ternary_rank{sel_t.rank}_ligand.sdf",
                    mime="chemical/x-mdl-sdfile",
                    width="stretch",
                )
                t_md_zip = build_md_export_bundle(
                    sel_t.complex_pdb_path, sel_t.protac_sdf_path, pose_rank=1
                )
                tdl3.download_button(
                    tr(
                        f"📦 Rank #{sel_t.rank} → OpenMM 삼중복합체 MD 번들 (.zip)",
                        f"📦 Rank #{sel_t.rank} → OpenMM Ternary MD Bundle (.zip)",
                        lang,
                    ),
                    data=t_md_zip,
                    file_name=f"protac_ternary_rank{sel_t.rank}_openmm_md.zip",
                    mime="application/zip",
                    width="stretch",
                )

    # ------------------------------------------------------------------
    # TAB 7: MD & Roadmap
    # ------------------------------------------------------------------
    elif active_page == "tab7":
        st.subheader(
            tr(
                "OpenMM MD · Colab GPU & Co-folding(Boltz-2 / Chai-1 / AF3) 연동",
                "OpenMM MD · Colab GPU & Co-folding (Boltz-2 / Chai-1 / AF3) Bridge",
                lang,
            )
        )
        st.markdown(get_tab7_markdown(lang))

        colab_nb_json = build_colab_md_notebook_json()
        c_dl1, c_dl2 = st.columns(2)
        c_dl1.download_button(
            tr(
                "📓 Google Colab GPU OpenMM MD 노트북 다운로드 (.ipynb)",
                "📓 Download Google Colab GPU OpenMM MD Notebook (.ipynb)",
                lang,
            ),
            data=colab_nb_json.encode("utf-8"),
            file_name="DockStudio_OpenMM_MD_Colab.ipynb",
            mime="application/x-ipynb+json",
            type="primary",
            width="stretch",
        )
        c_dl2.download_button(
            tr(
                "🐍 독립 실행용 OpenMM MD 스크립트 다운로드 (`run_openmm_md.py`)",
                "🐍 Download Standalone OpenMM MD Script (`run_openmm_md.py`)",
                lang,
            ),
            data=OPENMM_MD_TEMPLATE.encode("utf-8"),
            file_name="run_openmm_md.py",
            mime="text/x-python",
            width="stretch",
        )

        st.divider()
        st.subheader(
            tr(
                "📈 MD 궤적 분석기 (Backbone/Ligand RMSD · Cα RMSF · H-Bond 점유율)",
                "📈 MD Trajectory Analyzer (Backbone/Ligand RMSD · Cα RMSF · H-Bond Occupancy)",
                lang,
            )
        )
        st.caption(
            tr(
                "Google Colab이나 로컬 OpenMM에서 생성된 `Topology (.pdb)` + `Trajectory (.dcd)` 쌍, "
                "또는 다중 프레임 `Multi-MODEL .pdb` 파일(예: Tab 3 로컬 MD 스냅샷)을 업로드하면 "
                "물/이온을 자동 제거한 뒤 Kabsch 정렬 기반 RMSD · RMSF · 지속 상호작용 점유율을 즉시 시각화합니다.",
                "Upload a `Topology (.pdb)` + `Trajectory (.dcd)` pair from Colab/OpenMM, or a single `Multi-MODEL .pdb` "
                "(e.g., Tab 3 local MD snapshots). Solvent & buffer ions are auto-stripped for Kabsch RMSD, Cα RMSF, and persistent contact occupancy.",
                lang,
            )
        )

        tu1, tu2 = st.columns(2)
        traj_pdb_up = tu1.file_uploader(
            tr("1) 토폴로지 PDB 또는 다중 프레임 PDB (`.pdb`, 필수)", "1) Topology PDB or Multi-MODEL PDB (`.pdb`, required)", lang),
            type=["pdb"],
            key="md_traj_pdb_up",
        )
        traj_dcd_up = tu2.file_uploader(
            tr("2) MD 궤적 바이너리 DCD (`.dcd`, 다중 프레임 PDB 사용 시 생략 가능)", "2) Binary MD Trajectory DCD (`.dcd`, optional for Multi-MODEL PDB)", lang),
            type=["dcd"],
            key="md_traj_dcd_up",
        )

        ta1, ta2, ta3 = st.columns([1.2, 1.2, 1.2], vertical_alignment="bottom")
        traj_max_frames = ta1.slider(
            tr("최대 분석 프레임 수 (자동 스트라이드)", "Max Frames to Analyze (Auto-Stride)", lang),
            min_value=20,
            max_value=500,
            value=250,
            step=10,
            key="md_traj_max_f",
        )
        traj_min_occ = ta2.slider(
            tr("최소 상호작용 점유율 (%)", "Min Contact Occupancy (%)", lang),
            min_value=5,
            max_value=80,
            value=10,
            step=5,
            key="md_traj_min_occ",
        )
        run_traj_btn = ta3.button(
            tr("📊 궤적 분석 실행", "📊 Analyze Trajectory", lang),
            type="primary",
            width="stretch",
            disabled=(traj_pdb_up is None),
            key="run_md_traj_analyze",
        )

        if run_traj_btn and traj_pdb_up is not None:
            traj_dir = WORK_ROOT / "md_trajectory_analysis"
            traj_dir.mkdir(parents=True, exist_ok=True)
            saved_pdb = traj_dir / re.sub(r"[^A-Za-z0-9._-]+", "_", traj_pdb_up.name)
            saved_pdb.write_bytes(traj_pdb_up.getvalue())
            saved_dcd: Optional[Path] = None
            if traj_dcd_up is not None:
                saved_dcd = traj_dir / re.sub(r"[^A-Za-z0-9._-]+", "_", traj_dcd_up.name)
                saved_dcd.write_bytes(traj_dcd_up.getvalue())

            with st.spinner(tr("MD 궤적 파싱 및 Kabsch RMSD / RMSF / 접촉 점유율 계산 중...", "Parsing trajectory and computing Kabsch RMSD / RMSF / contacts...", lang)):
                try:
                    t_analysis = analyze_md_trajectory(
                        topology_pdb=saved_pdb,
                        dcd_path=saved_dcd,
                        max_frames=int(traj_max_frames),
                        min_occupancy_pct=float(traj_min_occ),
                    )
                    st.session_state["md_traj_analysis"] = t_analysis
                    st.success(
                        tr(
                            f"궤적 분석 완료! ({t_analysis.n_frames_analyzed}/{t_analysis.n_frames_total} 프레임, 모드: `{t_analysis.analysis_mode}`)",
                            f"Trajectory analysis complete! ({t_analysis.n_frames_analyzed}/{t_analysis.n_frames_total} frames, mode: `{t_analysis.analysis_mode}`)",
                            lang,
                        )
                    )
                except Exception as exc:
                    st.error(tr(f"궤적 분석 오류: {exc}", f"Trajectory analysis error: {exc}", lang))

        md_ana: Optional[MDTrajectoryAnalysis] = st.session_state.get("md_traj_analysis")
        if md_ana is not None:
            for w_txt in md_ana.warnings:
                st.warning(w_txt)

            mm1, mm2, mm3, mm4 = st.columns(4)
            mm1.metric(
                tr("분석 프레임 (전체)", "Frames Analyzed", lang),
                f"{md_ana.n_frames_analyzed} / {md_ana.n_frames_total}",
                help=f"Stride = {md_ana.stride}",
            )
            mm2.metric(
                tr("평균 Backbone Cα RMSD", "Mean Backbone Cα RMSD", lang),
                f"{md_ana.mean_backbone_rmsd_a:.2f} Å",
                delta=f"max {md_ana.max_backbone_rmsd_a:.2f} Å",
                delta_color="off",
            )
            if md_ana.mean_ligand_rmsd_a is not None:
                lbl_lig = (
                    tr(f"평균 리간드 RMSD ({md_ana.ligand_resname or 'LIG'})", f"Mean Ligand RMSD ({md_ana.ligand_resname or 'LIG'})", lang)
                    if md_ana.analysis_mode == "protein_ligand"
                    else tr("평균 Chain B Cα RMSD", "Mean Chain B Cα RMSD", lang)
                )
                mm3.metric(
                    lbl_lig,
                    f"{md_ana.mean_ligand_rmsd_a:.2f} Å",
                    delta=f"max {md_ana.max_ligand_rmsd_a:.2f} Å",
                    delta_color="off",
                )
            else:
                mm3.metric(tr("분석 모드", "Analysis Mode", lang), md_ana.analysis_mode)
            mm4.metric(
                tr("지속 접촉 잔기 수", "Persistent Contacts", lang),
                f"{len(md_ana.contact_occupancy_rows)}",
            )

            ch1, ch2 = st.columns(2)
            with ch1:
                st.markdown(tr("##### 📉 RMSD 궤적 (Å)", "##### 📉 RMSD vs Frame (Å)", lang))
                rmsd_dict: Dict[str, object] = {
                    "Frame": md_ana.frame_indices,
                    "Backbone Cα RMSD (Å)": md_ana.backbone_rmsd_a,
                }
                if md_ana.ligand_rmsd_a and len(md_ana.ligand_rmsd_a) == len(md_ana.frame_indices):
                    sec_col = (
                        f"Ligand ({md_ana.ligand_resname or 'LIG'}) RMSD (Å)"
                        if md_ana.analysis_mode == "protein_ligand"
                        else "Chain B Cα RMSD (Å)"
                    )
                    rmsd_dict[sec_col] = md_ana.ligand_rmsd_a
                rmsd_df = pd.DataFrame(rmsd_dict).set_index("Frame")
                st.line_chart(rmsd_df, width="stretch")

            with ch2:
                st.markdown(tr("##### 🌊 잔기별 Cα RMSF (Å)", "##### 🌊 Per-Residue Cα RMSF (Å)", lang))
                if md_ana.rmsf_rows:
                    rmsf_df = pd.DataFrame(md_ana.rmsf_rows)
                    st.line_chart(rmsf_df.set_index("residue_idx")[["rmsf_a"]], width="stretch")

            if md_ana.contact_occupancy_rows:
                st.markdown(
                    tr(
                        "##### 🧲 지속 상호작용 점유율 (H-Bond / 염다리 / 소수성 접촉)",
                        "##### 🧲 Persistent Contact Occupancy (H-Bond / Salt Bridge / Hydrophobic)",
                        lang,
                    )
                )
                occ_df = pd.DataFrame(md_ana.contact_occupancy_rows)
                st.dataframe(occ_df, width="stretch", hide_index=True)
                st.download_button(
                    tr("📥 접촉 점유율 CSV 다운로드", "📥 Download Contact Occupancy CSV", lang),
                    data=occ_df.to_csv(index=False).encode("utf-8-sig"),
                    file_name="md_contact_occupancy.csv",
                    mime="text/csv",
                )
            else:
                st.info(
                    tr(
                        "설정된 최소 점유율 기준을 만족하는 리간드/체인 간 접촉이 없습니다 (Apo 단백질이거나 기준치를 낮춰 보세요).",
                        "No persistent ligand/inter-chain contacts exceeded the occupancy threshold (Apo protein or lower the threshold).",
                        lang,
                    )
                )

        st.divider()
        with st.expander(
            tr(
                "자동 생성되는 OpenMM + OpenFF MD 스크립트 미리보기 (`run_openmm_md.py`)",
                "Preview Auto-Generated OpenMM + OpenFF MD Script (`run_openmm_md.py`)",
                lang,
            )
        ):
            st.code(OPENMM_MD_TEMPLATE, language="python")


if __name__ == "__main__":
    main()
