"""DockStudio Streamlit Prototype: PDB Search -> Prep -> Vina Docking -> 3D Viewer -> MD Export."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from dockstudio.analysis import find_binding_contacts
from dockstudio.core.models import DockingBox, DockingResult, PreparedLigand, PreparedReceptor
from dockstudio.docking import VinaDockingEngine
from dockstudio.ligand import prepare_ligand_from_sdf, prepare_ligand_from_smiles
from dockstudio.md import build_md_export_bundle, extract_single_pose_sdf
from dockstudio.md.export import OPENMM_MD_TEMPLATE
from dockstudio.pdb import prepare_receptor, search_pdb

WORK_ROOT = Path("runs/streamlit_workspace")


def render_3dmol_viewer(
    receptor_pdb_text: str,
    box: Optional[DockingBox] = None,
    ref_ligand_text: Optional[str] = None,
    ref_format: str = "sdf",
    docked_ligand_sdf: Optional[str] = None,
    height: int = 520,
) -> None:
    """Embed an interactive 3Dmol.js molecular viewer inside Streamlit."""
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

    html = f"""
    <div id="viewer" style="width: 100%; height: {height}px; position: relative; border: 1px solid #e2e8f0; border-radius: 10px; overflow: hidden;"></div>
    <script src="https://3dmol.org/build/3Dmol-min.js"></script>
    <script>
      (function() {{
        const elem = document.getElementById("viewer");
        const viewer = $3Dmol.createViewer(elem, {{ backgroundColor: "#0f172a" }});

        const recData = {rec_js};
        viewer.addModel(recData, "pdb");
        viewer.setStyle({{ model: 0 }}, {{
          cartoon: {{ color: "spectrum", opacity: 0.85 }}
        }});

        const refData = {ref_js};
        let zoomTarget = {{ model: 0 }};
        if (refData) {{
          const mRef = viewer.addModel(refData, {json.dumps(ref_format)});
          mRef.setStyle({{}}, {{
            stick: {{ colorscheme: "greenCarbon", radius: 0.22 }}
          }});
          zoomTarget = {{ model: mRef.getID() }};
        }}

        const dockData = {dock_js};
        if (dockData) {{
          const mDock = viewer.addModel(dockData, "sdf");
          mDock.setStyle({{}}, {{
            stick: {{ colorscheme: "cyanCarbon", radius: 0.25 }}
          }});
          zoomTarget = {{ model: mDock.getID() }};
        }}

        const box = {box_js};
        if (box) {{
          viewer.addBox({{
            center: {{ x: box.cx, y: box.cy, z: box.cz }},
            dimensions: {{ w: box.sx, h: box.sy, d: box.sz }},
            color: "#f59e0b",
            opacity: 0.22,
            wireframe: false
          }});
          viewer.addBox({{
            center: {{ x: box.cx, y: box.cy, z: box.cz }},
            dimensions: {{ w: box.sx, h: box.sy, d: box.sz }},
            color: "#fbbf24",
            wireframe: true
          }});
        }}

        viewer.zoomTo(zoomTarget);
        viewer.render();
      }})();
    </script>
    """
    components.html(html, height=height + 12)


def main() -> None:
    st.set_page_config(page_title="DockStudio Prototype", page_icon="🧬", layout="wide")
    st.title("🧬 DockStudio — Docking & MD-Ready Workbench (Prototype)")
    st.caption(
        "RCSB PDB 검색 → OpenMM/PDBFixer 전처리 → AutoDock Vina 도킹 → 3D 포즈 분석 → OpenMM MD 패키지 내보내기"
    )

    for key, default in [
        ("search_hits", []),
        ("selected_pdb_id", "1HSG"),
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
        st.write(f"**선택 PDB:** `{st.session_state['selected_pdb_id']}`")
        rec_state: Optional[PreparedReceptor] = st.session_state["prepared_receptor"]
        lig_state: Optional[PreparedLigand] = st.session_state["prepared_ligand"]
        res_state: Optional[DockingResult] = st.session_state["docking_result"]
        st.write(f"**수용체 전처리:** {'✅ 완료' if rec_state else '⏳ 대기'}")
        st.write(f"**리간드 전처리:** {'✅ 완료' if lig_state else '⏳ 대기'}")
        st.write(f"**도킹 결과:** {'✅ 완료' if res_state else '⏳ 대기'}")

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "1. PDB 검색",
            "2. 구조 전처리 & 포켓/리간드",
            "3. Docking 실행 & 3D 분석",
            "4. 확장 로드맵 (PPI & MD)",
        ]
    )

    # ------------------------------------------------------------------
    # TAB 1: RCSB PDB Search
    # ------------------------------------------------------------------
    with tab1:
        st.subheader("RCSB PDB 단백질 구조 검색")
        col_q, col_res, col_n = st.columns([4, 1.5, 1.5])
        query = col_q.text_input(
            "키워드 또는 4자리 PDB ID",
            value=st.session_state["selected_pdb_id"],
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
                st.success(f"`{chosen}` 선택 완료 — [2. 구조 전처리 & 포켓/리간드] 탭에서 전처리를 진행하세요.")
        else:
            st.info("검색어를 입력하고 검색 버튼을 누르거나, 왼쪽 사이드바에서 **1HSG 벤치마크**를 바로 불러오세요.")

    # ------------------------------------------------------------------
    # TAB 2: Receptor Prep, Ligand Input & Docking Box
    # ------------------------------------------------------------------
    with tab2:
        st.subheader("단백질 전처리 (PDBFixer + OpenMM pH 7.4)")
        c1, c2, c3, c4 = st.columns([2, 1.5, 1.5, 1.5])
        pdb_id_input = c1.text_input("PDB ID", value=st.session_state["selected_pdb_id"])
        ph_val = c2.number_input("목표 pH", min_value=4.0, max_value=10.0, value=7.4, step=0.2)
        lig_res_hint = c3.text_input("공결정 리간드 ID (선택)", value="MK1" if pdb_id_input.upper() == "1HSG" else "")
        keep_waters = c4.checkbox("결정수(HOH) 보존", value=False)

        if st.button("⚙️ 단백질 다운로드 & 전처리 실행", type="primary"):
            with st.spinner(f"{pdb_id_input.upper()} 다운로드 및 OpenMM pH {ph_val:.1f} 양성자화 중..."):
                rec = prepare_receptor(
                    pdb_id_or_path=pdb_id_input.strip().upper(),
                    work_dir=WORK_ROOT / pdb_id_input.strip().upper(),
                    ph=float(ph_val),
                    ligand_resname=lig_res_hint.strip().upper() or None,
                    keep_waters=keep_waters,
                )
                st.session_state["selected_pdb_id"] = rec.pdb_id
                st.session_state["prepared_receptor"] = rec
                st.session_state["docking_result"] = None
            st.success(f"`{rec.pdb_id}` 전처리 완료 ({rec.backend})")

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
                st.info("리간드가 아직 준비되지 않았습니다. 아래 버튼을 누르면 공결정 리간드 SMILES로 자동 준비 후 도킹합니다.")

            dc1, dc2, dc3 = st.columns(3)
            exhaustiveness = dc1.slider("Exhaustiveness (정밀도 vs 속도)", min_value=2, max_value=32, value=8, step=2)
            n_poses = dc2.slider("출력 포즈 개수", min_value=1, max_value=20, value=9)
            seed = dc3.number_input("Random Seed", min_value=1, max_value=99999, value=42)

            if st.button("🚀 AutoDock Vina 도킹 실행", type="primary"):
                if lig is None:
                    if rec.selected_ligand and rec.selected_ligand.smiles:
                        lig = prepare_ligand_from_smiles(
                            smiles=rec.selected_ligand.smiles,
                            name=f"{rec.selected_ligand.resname}_redock",
                            output_dir=WORK_ROOT / rec.pdb_id,
                        )
                        st.session_state["prepared_ligand"] = lig
                    else:
                        st.error("리간드를 먼저 준비해 주세요.")
                        st.stop()

                box: DockingBox = st.session_state.get("docking_box", rec.suggested_box)
                with st.spinner("AutoDock Vina 도킹 실행 중 (사무용 CPU 기준 약 10~40초)..."):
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
                    )
                    st.session_state["docking_result"] = result
                st.success(f"도킹 완료! ({result.elapsed_seconds:.2f}초 소요)")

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

                selected_rank = st.selectbox(
                    "3D로 확인할 포즈 선택",
                    options=[p.rank for p in res.poses],
                    index=0,
                )
                pose_sdf_text = extract_single_pose_sdf(res.docked_sdf_path, pose_rank=selected_rank)
                rec_pdb_text = Path(res.receptor_pdb_path).read_text(encoding="utf-8")
                ref_text = (
                    Path(rec.reference_ligand_sdf_path).read_text(encoding="utf-8")
                    if rec.reference_ligand_sdf_path and Path(rec.reference_ligand_sdf_path).exists()
                    else None
                )
                st.caption("초록색: 원본 공결정 리간드 | 하늘색(Cyan): 선택된 도킹 포즈")
                render_3dmol_viewer(
                    receptor_pdb_text=rec_pdb_text,
                    box=res.box,
                    ref_ligand_text=ref_text,
                    ref_format="sdf",
                    docked_ligand_sdf=pose_sdf_text,
                    height=520,
                )

                contacts = find_binding_contacts(res.receptor_pdb_path, pose_sdf_text, cutoff_a=4.0)
                if contacts:
                    with st.expander(f"🔗 결합 포켓 상호작용 잔기 (4.0 Å 이내, {len(contacts)}개)", expanded=True):
                        st.dataframe(
                            pd.DataFrame(
                                [
                                    {
                                        "Chain": c.chain_id,
                                        "Residue": f"{c.resname} {c.resseq}",
                                        "Closest Atom": c.closest_receptor_atom,
                                        "Min Distance (Å)": c.min_distance_a,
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
