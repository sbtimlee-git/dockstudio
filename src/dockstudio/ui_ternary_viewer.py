"""Interactive 3Dmol.js viewer for PPI / Molecular Glue and PROTAC Ternary Complexes with granular interaction toggles."""

from __future__ import annotations

import json
import re
from typing import List, Optional

import streamlit.components.v1 as components

from dockstudio.ppi.models import PPIContact
from dockstudio.protac.interactions import LigandPartContact


def _parse_resi_int(resseq: str) -> int:
    m = re.search(r"-?\d+", str(resseq))
    return int(m.group(0)) if m else 0


def _serialize_lig_contacts(contacts: Optional[List[LigandPartContact]]) -> list[dict]:
    return [
        {
            "chain": c.protein_chain,
            "resi": _parse_resi_int(c.resseq),
            "label": f"{c.protein_chain}:{c.resname}{c.resseq}",
            "prot_xyz": list(c.protein_xyz),
            "lig_xyz": list(c.ligand_xyz),
            "dist": c.distance_a,
            "ctype": c.interaction_type,
        }
        for c in (contacts or [])
    ]


def render_ternary_3dmol_viewer(
    complex_pdb_text: str,
    protac_sdf_text: Optional[str] = None,
    ligand_a_sdf_text: Optional[str] = None,
    ligand_b_sdf_text: Optional[str] = None,
    ppi_contacts: Optional[List[PPIContact]] = None,
    warhead_a_contacts: Optional[List[LigandPartContact]] = None,
    warhead_b_contacts: Optional[List[LigandPartContact]] = None,
    linker_contacts: Optional[List[LigandPartContact]] = None,
    label_a_part: Optional[str] = None,
    label_b_part: Optional[str] = None,
    view_storage_key: Optional[str] = None,
    height: int = 560,
    lang: str = "KR",
) -> None:
    """Render Chain A (blue) + Chain B (violet) + optional PROTAC/Ligands with granular interaction toggles."""
    is_en = lang == "EN"
    if label_a_part is None:
        label_a_part = "Warhead A–Protein" if is_en else "Warhead A–단백질"
    if label_b_part is None:
        label_b_part = "Warhead B–Protein" if is_en else "Warhead B–단백질"

    complex_js = json.dumps(complex_pdb_text)
    protac_js = json.dumps(protac_sdf_text) if protac_sdf_text else "null"
    lig_a_js = json.dumps(ligand_a_sdf_text) if ligand_a_sdf_text else "null"
    lig_b_js = json.dumps(ligand_b_sdf_text) if ligand_b_sdf_text else "null"
    storage_key_js = json.dumps(view_storage_key)

    ppi_payload = [
        {
            "chain_a": c.chain_a,
            "resi_a": _parse_resi_int(c.resseq_a),
            "label_a": f"A:{c.resname_a}{c.resseq_a}",
            "xyz_a": list(c.xyz_a),
            "chain_b": c.chain_b,
            "resi_b": _parse_resi_int(c.resseq_b),
            "label_b": f"B:{c.resname_b}{c.resseq_b}",
            "xyz_b": list(c.xyz_b),
            "dist": c.distance_a,
            "ctype": c.interaction_type,
        }
        for c in (ppi_contacts or [])
    ]
    ppi_js = json.dumps(ppi_payload)
    wha_js = json.dumps(_serialize_lig_contacts(warhead_a_contacts))
    whb_js = json.dumps(_serialize_lig_contacts(warhead_b_contacts))
    lnk_js = json.dumps(_serialize_lig_contacts(linker_contacts))

    has_any_lig = bool(protac_sdf_text or ligand_a_sdf_text or ligand_b_sdf_text)
    lig_chk_label = "PROTAC" if protac_sdf_text else ("Ligands" if is_en else "리간드")
    lig_chk_html = (
        f'<label class="ds-chk"><input type="checkbox" id="chk-lig"><span>{lig_chk_label}</span></label>'
        if has_any_lig
        else ""
    )

    show_wha_toggle = bool(warhead_a_contacts or protac_sdf_text or ligand_a_sdf_text)
    show_whb_toggle = bool(warhead_b_contacts or protac_sdf_text or ligand_b_sdf_text)
    show_lnk_toggle = bool(linker_contacts or protac_sdf_text)

    lbl_ppi_toggle = "Protein–Protein (PPI)" if is_en else "단백질 간(PPI)"
    lbl_lnk_toggle = "Linker–Protein" if is_en else "링커–단백질"
    int_toggles = [f'<label class="ds-chk"><input type="checkbox" id="chk-int-ppi"><span>{lbl_ppi_toggle}</span></label>']
    if show_wha_toggle:
        int_toggles.append(
            f'<label class="ds-chk"><input type="checkbox" id="chk-int-a"><span>{label_a_part}</span></label>'
        )
    if show_whb_toggle:
        int_toggles.append(
            f'<label class="ds-chk"><input type="checkbox" id="chk-int-b"><span>{label_b_part}</span></label>'
        )
    if show_lnk_toggle:
        int_toggles.append(
            f'<label class="ds-chk"><input type="checkbox" id="chk-int-lnk"><span>{lbl_lnk_toggle}</span></label>'
        )
    int_group_html = "".join(int_toggles)

    lbl_display = "Display" if is_en else "표시"
    lbl_residues = "Residues" if is_en else "작용기"
    lbl_protein = "Protein" if is_en else "단백질 구조"
    lbl_prot_title = "Protein representation" if is_en else "단백질 표현 방식"
    lbl_reset = "↺ Reset View" if is_en else "↺ 시점 초기화"
    lbl_reset_title = "Reset camera view" if is_en else "카메라 시점 초기화"
    lbl_interactions = "Interactions" if is_en else "상호작용"
    hint_html = (
        "💡 <b>Left-drag</b>: Rotate | <b>Right-drag</b>: Pan | <b>Wheel / Bar</b>: Zoom | <b>Click residue</b>: Toggle sticks"
        if is_en
        else "💡 <b>좌클릭</b>: 회전 | <b>우클릭</b>: 평행이동 | <b>휠·우측 바</b>: 확대/축소 | <b>잔기 클릭</b>: 작용기 토글"
    )
    js_selected_prefix = json.dumps("Selected: " if is_en else "선택: ")
    js_removed_prefix = json.dumps("Removed: " if is_en else "해제: ")

    html = f"""
    <style>
      body {{ margin: 0; padding: 0; background: transparent; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }}
      .ds-toolbar {{
        display: flex;
        flex-direction: column;
        gap: 6px;
        padding: 8px 12px;
        margin-bottom: 8px;
        background: #111827;
        border: 1px solid #334155;
        border-radius: 10px;
        color: #f1f5f9;
        font-size: 13px;
      }}
      .ds-row {{
        display: flex;
        align-items: center;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 10px;
      }}
      .ds-row-left {{
        display: flex;
        align-items: center;
        flex-wrap: wrap;
        gap: 14px;
      }}
      .ds-tag {{
        font-size: 11px;
        font-weight: 600;
        color: #94a3b8;
        letter-spacing: 0.02em;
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
      .ds-select:disabled {{ opacity: 0.42; cursor: not-allowed; }}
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
      .ds-btn:hover {{ background: #334155; border-color: #94a3b8; }}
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
        cursor: pointer;
        display: flex;
        align-items: center;
        justify-content: center;
        padding: 0;
      }}
      .ds-zoom-btn:hover {{ background: #334155; }}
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
    </style>

    <div class="ds-toolbar">
      <div class="ds-row">
        <div class="ds-row-left">
          <span class="ds-tag">{lbl_display}</span>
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
          {lig_chk_html}
        </div>
        <button id="btn-reset-view" class="ds-btn" title="{lbl_reset_title}">{lbl_reset}</button>
      </div>
      <div class="ds-row" style="border-top: 1px solid #1e293b; padding-top: 6px;">
        <div class="ds-row-left">
          <span class="ds-tag">{lbl_interactions}</span>
          {int_group_html}
        </div>
      </div>
    </div>

    <div style="position: relative; width: 100%; height: {height}px; border: 1px solid #334155; border-radius: 10px; overflow: hidden; background: #0f172a;">
      <div id="viewer" style="width: 100%; height: 100%;"></div>
      <div style="position: absolute; top: 10px; left: 12px; z-index: 10; background: rgba(15, 23, 42, 0.80); color: #e2e8f0; padding: 6px 10px; border-radius: 8px; font-size: 12px; border: 1px solid rgba(148,163,184,0.25); pointer-events: none;">
        <span>{hint_html}</span>
        <span id="picked-info" style="margin-left: 8px; color: #fbbf24; font-weight: 600;"></span>
      </div>
      <div class="ds-zoom-panel" id="zoom-panel">
        <div class="ds-zoom-pct" id="zoom-pct">100%</div>
        <button type="button" class="ds-zoom-btn" id="zoom-in-btn">+</button>
        <div class="ds-zoom-track" id="zoom-track">
          <div class="ds-zoom-fill" id="zoom-fill" style="height: 50%;"></div>
          <div class="ds-zoom-thumb" id="zoom-thumb" style="bottom: 50%;"></div>
        </div>
        <button type="button" class="ds-zoom-btn" id="zoom-out-btn">−</button>
      </div>
    </div>

    <script src="https://3dmol.org/build/3Dmol-min.js"></script>
    <script>
      (function() {{
        const elem = document.getElementById("viewer");
        const pickedInfo = document.getElementById("picked-info");
        const viewer = $3Dmol.createViewer(elem, {{ backgroundColor: "#0f172a" }});

        viewer.addModel({complex_js}, "pdb");

        const protacData = {protac_js};
        const ligAData = {lig_a_js};
        const ligBData = {lig_b_js};

        let mProtac = null, mLigA = null, mLigB = null;
        let zoomTarget = {{ model: 0 }};

        if (protacData) {{
          mProtac = viewer.addModel(protacData, "sdf");
          zoomTarget = {{ model: mProtac.getID() }};
        }} else {{
          if (ligAData) {{
            mLigA = viewer.addModel(ligAData, "sdf");
            zoomTarget = {{ model: mLigA.getID() }};
          }}
          if (ligBData) {{
            mLigB = viewer.addModel(ligBData, "sdf");
          }}
        }}

        const ppiContacts = {ppi_js};
        const whaContacts = {wha_js};
        const whbContacts = {whb_js};
        const lnkContacts = {lnk_js};
        const storageKey = {storage_key_js};

        const state = {{
          showBallStick: true,
          showProtein: true,
          proteinStyle: "cartoon",
          showLigands: true,
          showIntPPI: true,
          showIntA: true,
          showIntB: true,
          showIntLnk: true,
        }};

        if (storageKey) {{
          try {{
            const s = localStorage.getItem("ds_tstate_" + storageKey);
            if (s) Object.assign(state, JSON.parse(s));
          }} catch (e) {{}}
        }}
        function persistState() {{
          if (!storageKey) return;
          try {{ localStorage.setItem("ds_tstate_" + storageKey, JSON.stringify(state)); }} catch (e) {{}}
        }}
        function persistCamera() {{
          if (!storageKey) return;
          try {{
            const v = viewer.getView();
            if (v && v.length === 8) localStorage.setItem("ds_tcam_" + storageKey, JSON.stringify(v));
          }} catch (e) {{}}
        }}

        // User-clicked extra residues
        const manualResidues = new Map();
        let surfaceActive = false;

        function buildActiveResidues() {{
          const resMap = new Map();
          if (state.showIntPPI) {{
            let added = 0;
            for (const c of ppiContacts) {{
              if (c.ctype === "Salt bridge" || c.ctype === "H-bond candidate") {{
                resMap.set("A:" + c.resi_a, {{ chain: "A", resi: c.resi_a, label: c.label_a, xyz: c.xyz_a }});
                resMap.set("B:" + c.resi_b, {{ chain: "B", resi: c.resi_b, label: c.label_b, xyz: c.xyz_b }});
                added++;
              }}
            }}
            if (added === 0) {{
              for (const c of ppiContacts.slice(0, 5)) {{
                resMap.set("A:" + c.resi_a, {{ chain: "A", resi: c.resi_a, label: c.label_a, xyz: c.xyz_a }});
                resMap.set("B:" + c.resi_b, {{ chain: "B", resi: c.resi_b, label: c.label_b, xyz: c.xyz_b }});
              }}
            }}
          }}
          function addLigContacts(list) {{
            for (const c of list) {{
              if (c.ctype.indexOf("Polar") !== -1) {{
                resMap.set(c.chain + ":" + c.resi, {{ chain: c.chain, resi: c.resi, label: c.label, xyz: c.prot_xyz }});
              }}
            }}
          }}
          if (state.showIntA) addLigContacts(whaContacts);
          if (state.showIntB) addLigContacts(whbContacts);
          if (state.showIntLnk) addLigContacts(lnkContacts);

          manualResidues.forEach((v, k) => {{
            if (v === null) resMap.delete(k);
            else resMap.set(k, v);
          }});
          return resMap;
        }}

        function drawLigContactLines(list, lineColor, labelColor) {{
          for (const c of list) {{
            const isPolar = c.ctype.indexOf("Polar") !== -1;
            if (!isPolar) continue;
            viewer.addCylinder({{
              start: {{ x: c.lig_xyz[0], y: c.lig_xyz[1], z: c.lig_xyz[2] }},
              end: {{ x: c.prot_xyz[0], y: c.prot_xyz[1], z: c.prot_xyz[2] }},
              radius: 0.055,
              dashed: true,
              dashLength: 0.20,
              gapLength: 0.14,
              color: lineColor,
              fromCap: 1,
              toCap: 1
            }});
            viewer.addLabel(c.dist.toFixed(2) + " Å", {{
              position: {{
                x: (c.lig_xyz[0] + c.prot_xyz[0]) / 2,
                y: (c.lig_xyz[1] + c.prot_xyz[1]) / 2,
                z: (c.lig_xyz[2] + c.prot_xyz[2]) / 2
              }},
              backgroundColor: "rgba(0,0,0,0.65)",
              fontColor: labelColor,
              fontSize: 10,
              inFront: true
            }});
          }}
        }}

        function redrawScene() {{
          viewer.removeAllLabels();
          viewer.removeAllShapes();

          const activeRes = buildActiveResidues();
          const hasHighlights = state.showBallStick && activeRes.size > 0;
          const wantSurface = state.showProtein && state.proteinStyle === "surface";
          if (!wantSurface && surfaceActive) {{
            viewer.removeAllSurfaces();
            surfaceActive = false;
          }}

          if (state.showProtein) {{
            const op = hasHighlights ? 0.68 : 0.90;
            if (state.proteinStyle === "cartoon") {{
              viewer.setStyle({{ model: 0, chain: "A" }}, {{ cartoon: {{ color: "#38bdf8", opacity: op }} }});
              viewer.setStyle({{ model: 0, chain: "B" }}, {{ cartoon: {{ color: "#c084fc", opacity: op }} }});
            }} else if (state.proteinStyle === "ball_stick") {{
              viewer.setStyle({{ model: 0 }}, {{}});
              viewer.setStyle({{ model: 0, chain: "A", predicate: function(a) {{ return a.elem !== "H"; }} }}, {{
                stick: {{ radius: 0.10, colorscheme: "blueCarbon", opacity: op }},
                sphere: {{ scale: 0.19, colorscheme: "blueCarbon", opacity: op }}
              }});
              viewer.setStyle({{ model: 0, chain: "B", predicate: function(a) {{ return a.elem !== "H"; }} }}, {{
                stick: {{ radius: 0.10, colorscheme: "purpleCarbon", opacity: op }},
                sphere: {{ scale: 0.19, colorscheme: "purpleCarbon", opacity: op }}
              }});
            }} else if (state.proteinStyle === "sphere") {{
              viewer.setStyle({{ model: 0 }}, {{}});
              viewer.setStyle({{ model: 0, chain: "A", predicate: function(a) {{ return a.elem !== "H"; }} }}, {{
                sphere: {{ scale: 1.0, color: "#38bdf8", opacity: 0.58 }}
              }});
              viewer.setStyle({{ model: 0, chain: "B", predicate: function(a) {{ return a.elem !== "H"; }} }}, {{
                sphere: {{ scale: 1.0, color: "#c084fc", opacity: 0.58 }}
              }});
            }} else if (state.proteinStyle === "surface") {{
              viewer.setStyle({{ model: 0 }}, {{}});
              if (!surfaceActive) {{
                viewer.addSurface($3Dmol.SurfaceType.VDW, {{ opacity: 0.65, color: "#38bdf8" }}, {{ model: 0, chain: "A" }});
                viewer.addSurface($3Dmol.SurfaceType.VDW, {{ opacity: 0.65, color: "#c084fc" }}, {{ model: 0, chain: "B" }});
                surfaceActive = true;
              }}
            }}
          }} else {{
            viewer.setStyle({{ model: 0 }}, {{}});
          }}

          const anyIntOn = state.showIntPPI || state.showIntA || state.showIntB || state.showIntLnk;
          if (state.showBallStick) {{
            const replace = state.showProtein && (state.proteinStyle === "ball_stick" || state.proteinStyle === "sphere");
            activeRes.forEach((r) => {{
              const sel = {{ model: 0, chain: r.chain, resi: r.resi }};
              const stObj = {{
                stick: {{ radius: 0.16, colorscheme: "orangeCarbon" }},
                sphere: {{ scale: 0.25, colorscheme: "orangeCarbon" }}
              }};
              if (replace) viewer.setStyle(sel, stObj);
              else viewer.addStyle(sel, stObj);
              if (anyIntOn && r.xyz) {{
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

          // Render PROTAC or independent Ligand A / Ligand B
          if (mProtac) {{
            mProtac.setStyle({{}}, state.showLigands ? {{
              stick: {{ colorscheme: "cyanCarbon", radius: 0.23 }},
              sphere: {{ colorscheme: "cyanCarbon", scale: 0.27 }}
            }} : {{}});
          }}
          if (mLigA) {{
            mLigA.setStyle({{}}, state.showLigands ? {{
              stick: {{ colorscheme: "cyanCarbon", radius: 0.22 }},
              sphere: {{ colorscheme: "cyanCarbon", scale: 0.26 }}
            }} : {{}});
          }}
          if (mLigB) {{
            mLigB.setStyle({{}}, state.showLigands ? {{
              stick: {{ colorscheme: "greenCarbon", radius: 0.22 }},
              sphere: {{ colorscheme: "greenCarbon", scale: 0.26 }}
            }} : {{}});
          }}

          // 1. Protein-Protein Interaction lines
          if (state.showIntPPI) {{
            for (const c of ppiContacts) {{
              const isSB = c.ctype === "Salt bridge";
              const isHB = c.ctype === "H-bond candidate";
              if (!isSB && !isHB) continue;
              viewer.addCylinder({{
                start: {{ x: c.xyz_a[0], y: c.xyz_a[1], z: c.xyz_a[2] }},
                end: {{ x: c.xyz_b[0], y: c.xyz_b[1], z: c.xyz_b[2] }},
                radius: isSB ? 0.08 : 0.06,
                dashed: true,
                dashLength: 0.24,
                gapLength: 0.15,
                color: isSB ? "#f472b6" : "#fde047",
                fromCap: 1,
                toCap: 1
              }});
              viewer.addLabel(c.dist.toFixed(2) + " Å", {{
                position: {{
                  x: (c.xyz_a[0] + c.xyz_b[0]) / 2,
                  y: (c.xyz_a[1] + c.xyz_b[1]) / 2,
                  z: (c.xyz_a[2] + c.xyz_b[2]) / 2
                }},
                backgroundColor: "rgba(0,0,0,0.68)",
                fontColor: isSB ? "#fbcfe8" : "#fef08a",
                fontSize: 10,
                inFront: true
              }});
            }}
          }}

          // 2. Warhead/Ligand A - Protein lines (Sky Blue)
          if (state.showIntA) drawLigContactLines(whaContacts, "#38bdf8", "#bae6fd");
          // 3. Warhead/Ligand B - Protein lines (Violet)
          if (state.showIntB) drawLigContactLines(whbContacts, "#c084fc", "#e9d5ff");
          // 4. Linker - Protein lines (Emerald Green)
          if (state.showIntLnk) drawLigContactLines(lnkContacts, "#4ade80", "#bbf7d0");

          viewer.render();
        }}

        const protStyleEl = document.getElementById("sel-prot-style");
        function syncProtStyle() {{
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
        function bindToggle(id, prop) {{
          const el = document.getElementById(id);
          if (!el) return;
          el.checked = !!state[prop];
          el.addEventListener("change", function() {{
            state[prop] = el.checked;
            syncProtStyle();
            persistState();
            redrawScene();
          }});
        }}
        bindToggle("chk-bs", "showBallStick");
        bindToggle("chk-prot", "showProtein");
        bindToggle("chk-lig", "showLigands");
        bindToggle("chk-int-ppi", "showIntPPI");
        bindToggle("chk-int-a", "showIntA");
        bindToggle("chk-int-b", "showIntB");
        bindToggle("chk-int-lnk", "showIntLnk");
        syncProtStyle();

        // Zoom bar & inverted wheel
        const CAMERA_Z = 150.0, ZOOM_MIN = 0.25, ZOOM_MAX = 4.0;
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
          return Math.max(1.0, CAMERA_Z - defaultView[3]) / Math.max(1.0, CAMERA_Z - v[3]);
        }}
        function syncZoomUI() {{
          const r = getCurrentZoomRatio();
          if (zoomPctEl) zoomPctEl.textContent = Math.round(r * 100) + "%";
          const clamped = Math.min(ZOOM_MAX, Math.max(ZOOM_MIN, r));
          const norm = (Math.log(clamped) - Math.log(ZOOM_MIN)) / (Math.log(ZOOM_MAX) - Math.log(ZOOM_MIN));
          const pct = (norm * 100).toFixed(1) + "%";
          if (zoomFillEl) zoomFillEl.style.height = pct;
          if (zoomThumbEl) zoomThumbEl.style.bottom = pct;
        }}
        function applyZoomRatio(targetRatio) {{
          if (!defaultView) return;
          const c = Math.min(ZOOM_MAX, Math.max(ZOOM_MIN, targetRatio));
          const defDist = Math.max(1.0, CAMERA_Z - defaultView[3]);
          const v = viewer.getView();
          v[3] = Math.min(CAMERA_Z - 2.0, CAMERA_Z - (defDist / c));
          viewer.setView(v);
          viewer.render();
          syncZoomUI();
          persistCamera();
        }}

        if (zoomTrackEl) {{
          let dragging = false;
          function updY(y) {{
            const rect = zoomTrackEl.getBoundingClientRect();
            const norm = Math.min(1.0, Math.max(0.0, 1.0 - (y - rect.top) / Math.max(1, rect.height)));
            const ratio = Math.exp(Math.log(ZOOM_MIN) + norm * (Math.log(ZOOM_MAX) - Math.log(ZOOM_MIN)));
            applyZoomRatio(ratio);
          }}
          zoomTrackEl.addEventListener("pointerdown", function(e) {{
            e.preventDefault(); e.stopPropagation(); dragging = true;
            if (zoomTrackEl.setPointerCapture) try {{ zoomTrackEl.setPointerCapture(e.pointerId); }} catch (err) {{}}
            updY(e.clientY);
          }});
          window.addEventListener("pointermove", function(e) {{ if (dragging) updY(e.clientY); }});
          window.addEventListener("pointerup", function() {{ dragging = false; }});
        }}
        if (zoomInBtn) zoomInBtn.addEventListener("click", function(e) {{ e.stopPropagation(); applyZoomRatio(getCurrentZoomRatio() * 1.2); }});
        if (zoomOutBtn) zoomOutBtn.addEventListener("click", function(e) {{ e.stopPropagation(); applyZoomRatio(getCurrentZoomRatio() / 1.2); }});

        // Right-click drag pan
        let isPanning = false, panX = 0, panY = 0, panView = null;
        elem.addEventListener("contextmenu", function(e) {{ e.preventDefault(); }});
        elem.addEventListener("mousedown", function(e) {{
          if (e.button === 2) {{
            e.preventDefault(); e.stopPropagation(); e.stopImmediatePropagation();
            isPanning = true; panX = e.clientX; panY = e.clientY; panView = viewer.getView().slice();
            elem.style.cursor = "grabbing";
          }}
        }}, true);
        window.addEventListener("mousemove", function(e) {{
          if (!isPanning || !panView) return;
          e.preventDefault();
          if (typeof viewer.screenOffsetToModel === "function") {{
            const rx = (viewer.renderer && viewer.renderer.getXRatio) ? viewer.renderer.getXRatio() : 1.0;
            const ry = (viewer.renderer && viewer.renderer.getYRatio) ? viewer.renderer.getYRatio() : 1.0;
            const off = viewer.screenOffsetToModel(rx * (e.clientX - panX), ry * (e.clientY - panY));
            const v = panView.slice();
            v[0] = panView[0] + off.x; v[1] = panView[1] + off.y; v[2] = panView[2] + off.z;
            viewer.setView(v); viewer.render();
          }}
        }});
        window.addEventListener("mouseup", function(e) {{
          if (isPanning && e.button === 2) {{ isPanning = false; panView = null; elem.style.cursor = ""; persistCamera(); }}
        }});

        // Inverted mouse wheel: UP -> Zoom IN, DOWN -> Zoom OUT
        elem.addEventListener("wheel", function(e) {{
          e.preventDefault(); e.stopPropagation(); e.stopImmediatePropagation();
          if (e.deltaY === 0) return;
          const factor = Math.exp(-Math.sign(e.deltaY) * Math.min(Math.abs(e.deltaY), 150) * 0.0014);
          applyZoomRatio(getCurrentZoomRatio() * factor);
        }}, {{ capture: true, passive: false }});

        // Click residue to toggle Ball-and-Stick
        viewer.setClickable({{ model: 0 }}, true, function(atom) {{
          if (!atom) return;
          const key = atom.chain + ":" + atom.resi;
          const lbl = atom.chain + ":" + atom.resn + atom.resi;
          const curActive = buildActiveResidues();
          if (curActive.has(key)) {{
            manualResidues.set(key, null);
            pickedInfo.textContent = {js_removed_prefix} + lbl;
          }} else {{
            manualResidues.set(key, {{ chain: atom.chain, resi: atom.resi, label: lbl, xyz: [atom.x, atom.y, atom.z] }});
            if (!state.showBallStick) {{
              state.showBallStick = true;
              const el = document.getElementById("chk-bs");
              if (el) el.checked = true;
              persistState();
            }}
            pickedInfo.textContent = {js_selected_prefix} + lbl;
          }}
          redrawScene();
        }});

        const resetBtn = document.getElementById("btn-reset-view");
        if (resetBtn) {{
          resetBtn.addEventListener("click", function() {{
            if (storageKey) try {{ localStorage.removeItem("ds_tcam_" + storageKey); }} catch (e) {{}}
            if (defaultView) viewer.setView(defaultView.slice());
            viewer.render(); syncZoomUI(); persistCamera();
          }});
        }}

        redrawScene();
        viewer.setView([0, 0, 0, 0, 0, 0, 0, 1]);
        viewer.zoomTo(zoomTarget, 0);
        if (protacData || ligAData) {{
          const v0 = viewer.getView();
          v0[3] = CAMERA_Z - (CAMERA_Z - v0[3]) * 1.45;
          viewer.setView(v0);
        }}
        defaultView = viewer.getView().slice();

        let restored = false;
        if (storageKey) {{
          try {{
            const raw = localStorage.getItem("ds_tcam_" + storageKey);
            if (raw) {{
              const arr = JSON.parse(raw);
              if (Array.isArray(arr) && arr.length === 8) {{ viewer.setView(arr); viewer.render(); restored = true; }}
            }}
          }} catch (e) {{}}
        }}
        if (!restored) {{ viewer.render(); persistCamera(); }}
        syncZoomUI();

        elem.addEventListener("mouseup", function() {{ requestAnimationFrame(function() {{ syncZoomUI(); persistCamera(); }}); }});
      }})();
    </script>
    """
    components.html(html, height=height + 96)
