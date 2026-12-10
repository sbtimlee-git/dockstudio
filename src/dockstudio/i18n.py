"""Bilingual (KR / EN) localization helpers for DockStudio UI."""

from __future__ import annotations

from typing import Callable, Dict, List, Optional, Tuple

import streamlit as st

LANG_KR = "KR"
LANG_EN = "EN"


def get_lang() -> str:
    """Return active UI language ('KR' or 'EN') from Streamlit session state."""
    try:
        val = st.session_state.get("lang", LANG_KR)
        return LANG_EN if val == LANG_EN else LANG_KR
    except Exception:
        return LANG_KR


def tr(kr: str, en: str, lang: Optional[str] = None) -> str:
    """Return Korean or English string according to active language."""
    active = lang if lang in (LANG_KR, LANG_EN) else get_lang()
    return en if active == LANG_EN else kr


def get_nav_items(lang: Optional[str] = None) -> List[Tuple[str, str]]:
    """Return localized sidebar navigation items."""
    is_en = (lang or get_lang()) == LANG_EN
    if is_en:
        return [
            ("tab1", "1. PDB Search / Upload"),
            ("tab2", "2. Prep & Pocket / Ligand"),
            ("tab3", "3. Single Docking & 3D"),
            ("tab4", "4. Batch Screening"),
            ("tab5", "5. PPI Analysis"),
            ("tab6", "6. PROTAC Ternary"),
            ("tab7", "7. MD & Trajectory"),
        ]
    return [
        ("tab1", "1. PDB 검색 / 업로드"),
        ("tab2", "2. 구조 전처리 & 포켓/리간드"),
        ("tab3", "3. 단일 Docking & 3D 분석"),
        ("tab4", "4. 배치 스크리닝 (다중 분자)"),
        ("tab5", "5. PPI 분석"),
        ("tab6", "6. PROTAC 삼중복합체"),
        ("tab7", "7. MD & 궤적 분석"),
    ]


def get_engine_rows(pkg_ver_fn: Callable[[str], str], lang: Optional[str] = None) -> List[Dict[str, str]]:
    """Return localized computational chemistry engine table for the Start Page."""
    is_en = (lang or get_lang()) == LANG_EN
    engines = [
        (
            "AutoDock Vina",
            "vina",
            "저분자 도킹 스코어링·샘플링 엔진",
            "Small-molecule docking scoring & sampling engine",
        ),
        (
            "RDKit",
            "rdkit",
            "분자 2D/3D 생성, MMFF94s 최적화, 물성·RMSD 계산",
            "2D/3D conformer generation, MMFF94s minimization, properties & RMSD",
        ),
        (
            "OpenMM",
            "openmm",
            "단백질 pH 7.4 수소화 & MD 시뮬레이션 엔진",
            "Protein pH 7.4 protonation & MD simulation engine",
        ),
        (
            "PDBFixer",
            "pdbfixer",
            "결손 잔기·원자 보정 및 수용체 전처리",
            "Missing residue/atom repair & receptor preparation",
        ),
        (
            "Meeko",
            "meeko",
            "리간드 PDBQT 변환 및 도킹 포즈 SDF 복원",
            "Ligand PDBQT preparation & docked-pose SDF reconstruction",
        ),
        (
            "Dimorphite-DL",
            "dimorphite-dl",
            "생리적 pH 7.4 리간드 이온화 상태 생성",
            "Physiological pH 7.4 ligand protonation microstate enumeration",
        ),
        (
            "Gemmi",
            "gemmi",
            "PDB / mmCIF 구조 파싱",
            "PDB / mmCIF macromolecular structure parsing",
        ),
        (
            "SciPy / NumPy",
            "scipy",
            "LIGSITE 포켓 탐지, 강체 PPI 탐색·최적화",
            "LIGSITE pocket detection & rigid-body PPI sampling/refinement",
        ),
        (
            "Streamlit",
            "streamlit",
            "인터랙티브 웹 UI 프레임워크",
            "Interactive web UI framework",
        ),
    ]
    if is_en:
        return [
            {"Module": label, "Package": pkg, "Version": pkg_ver_fn(pkg), "Role": role_en}
            for label, pkg, _role_kr, role_en in engines
        ]
    return [
        {"모듈": label, "패키지": pkg, "버전": pkg_ver_fn(pkg), "역할": role_kr}
        for label, pkg, role_kr, _role_en in engines
    ]


def get_changelog_rows(lang: Optional[str] = None) -> List[Dict[str, str]]:
    """Return localized changelog rows for the Start Page."""
    is_en = (lang or get_lang()) == LANG_EN
    entries = [
        (
            "Phase 6",
            "pH 7.4 대표 미소상태·ZBG 보정 · Vinardo · 배치 맵 재사용 · PROTAC 다중 링커 스크리닝 · OpenMM 측쇄 완화 · MD 궤적 분석기",
            (
                "Dimorphite-DL pH 7.4 대표 이온화 선택 보정(피페라진/디아민 생리적 q=+1 우선) 및 금속효소 ZBG 탈양성자화(설폰아미드/하이드록사메이트/티올) 지원, "
                "Vina / Vinardo 스코어링 함수 선택기, 배치 스크리닝 단일 패스 그리드 맵 재사용(2~5× 가속) 및 Metal-TZ 지원, "
                "Tab 6 PROTAC 다중 링커 일괄 스크리닝(공유 Holo-PPI 풀 + 랭킹 비교표 + 원클릭 3D 전환), "
                "Tab 5/6 OpenMM OBC2 인터페이스 측쇄 국소 완화(강체 충돌 해소), "
                "Tab 7 순수 Python/NumPy MD 궤적 분석기(.pdb+.dcd 및 다중 프레임 .pdb → Backbone/Ligand RMSD · Cα RMSF · H-bond 점유율) 추가."
            ),
            "pH 7.4 Microstate & ZBG Fix · Vinardo · Batch Map Reuse · PROTAC Multi-Linker Screen · OpenMM Interface Refine · MD Trajectory Analyzer",
            (
                "Physiological pH 7.4 dominant microstate fix (mono-protonated q=+1 for piperazines/diamines) + metalloenzyme ZBG deprotonation "
                "(sulfonamide/hydroxamate/thiolate), Vina/Vinardo scoring selector, single-pass batch grid-map reuse (2–5× faster) with Metal-TZ, "
                "Tab 6 PROTAC multi-linker batch screening (shared Holo-PPI pool + ranked table + 3D inspection), "
                "Tab 5/6 OpenMM OBC2 local interface side-chain refinement, and Tab 7 zero-dependency MD trajectory analyzer "
                "(.pdb+.dcd & multi-MODEL .pdb → Backbone/Ligand RMSD, Cα RMSF & H-bond occupancy)."
            ),
        ),
        (
            "Phase 5",
            "금속효소 배위 TZ 스코어링 · 유연 측쇄 자유도(DOF) 가드 · 로컬 OpenMM MD & Colab GPU 브리지",
            (
                "AutoDock4Zn 방식 방향성 금속 배위(TZ) 그리드 보강으로 Zn/Fe/Cu/Mg/Mn 금속효소 킬레이션 도킹 정밀도 대폭 개선, "
                "유연 측쇄(--flex) 선택 시 리간드+측쇄 총 회전 자유도(DOF) 실시간 계산 및 >16 경고·exhaustiveness 가이드 추가, "
                "로컬 OpenMM AMBER14+OBC2 단기 MD 컨포머 자동 생성기·다중 프레임 MD(.pdb)/Boltz-2/Chai-1/AF3 스냅샷 로더·"
                "Google Colab 원클릭 GPU MD 노트북(.ipynb) 번들 및 EN/KR 언어 전환 토글 탑재."
            ),
            "Metalloenzyme TZ Scoring · Flex DOF Guard · Local OpenMM MD & Colab GPU Bridge · EN/KR UI",
            (
                "AutoDock4Zn-style directional metal coordination (TZ) grid augmentation for Zn/Fe/Cu/Mg/Mn metalloenzymes, "
                "live flexible side-chain (--flex) total torsion DOF budget guard (>16 warning & exhaustiveness advice), "
                "local OpenMM AMBER14+OBC2 fast MD conformer generator, multi-frame MD (.pdb) & Boltz-2/Chai-1/AF3 snapshot loader, "
                "one-click Google Colab GPU MD notebook (.ipynb) export, and full EN/KR bilingual toggle."
            ),
        ),
        (
            "Phase 4",
            "체인·금속이온·NMR 모델 전처리, Druggability 포켓, 유연 측쇄(--flex) & Ensemble 도킹",
            (
                "수용체 체인 선택(다량체 오탐 방지), 촉매 금속 이온(Zn/Mg/Fe)·보조인자·포켓 보존 물분자 유지, "
                "SAS 3.1 Å Druggability 포켓 스코어러 + Top-K Apo 다중 포켓 도킹, AutoDock Vina 네이티브 유연 측쇄(--flex) 및 이동 측쇄 3D 복원, "
                "NMR 다중 모델 / MD·Boltz-2 스냅샷 Ensemble 도킹, Dimorphite-DL pH 7.4 미소상태 선택 및 고회전결합 복잡도 가드 추가."
            ),
            "Chain/Metal/NMR Prep, Druggability Pockets, Flexible Side-Chains (--flex) & Ensemble Docking",
            (
                "Receptor chain filtering (avoids multimer false pockets), catalytic metal (Zn/Mg/Fe), cofactor & conserved pocket water retention, "
                "SAS 3.1 Å druggability pocket scoring + Top-K Apo multi-pocket docking, native AutoDock Vina flexible side-chains (--flex) with 3D reconstruction, "
                "NMR multi-model / MD / Boltz-2 ensemble docking, Dimorphite-DL pH 7.4 microstate selection, and rotatable-bond complexity guard."
            ),
        ),
        (
            "Phase 3.5",
            "PPI 분석 대칭 구조 개편 · PROTAC 탭 분리 & 4분류 상호작용 분석",
            (
                "5번 탭을 리간드 유무와 무관한 대칭형 PPI 분석(Apo–Apo, Holo–Apo, Apo–Holo, Holo–Holo)으로 개편하고 "
                "6번 탭을 출구·링커 기반 PROTAC 삼중복합체 전용으로 분리. "
                "단백질 간(PPI), 리간드/Warhead A–단백질, 리간드/Warhead B–단백질, 링커–단백질 4분류 3D 토글·테이블 제공 및 "
                "좌측 내비게이션·시작 페이지 UI 적용."
            ),
            "Symmetric PPI Tab · Dedicated PROTAC Tab & 4-Way Granular Interaction Analysis",
            (
                "Redesigned Tab 5 for symmetric Apo/Holo PPI analysis across all 4 combinations (Apo–Apo, Holo–Apo, Apo–Holo, Holo–Holo) "
                "and dedicated Tab 6 to exit-vector + linker PROTAC ternary complexes. Added 4-way 3D interaction toggles & tables "
                "(PPI, Warhead A–Protein, Warhead B–Protein, Linker–Protein) plus left sidebar navigation and start page."
            ),
        ),
        (
            "Phase 3",
            "Holo–Holo PROTAC 삼중복합체 도킹 & 5T35 (BRD4–VHL/MZ1) 벤치마크",
            (
                "POI+Warhead A / E3+Warhead B 홀로(Holo) 강체 PPI 샘플러(5T35 Top-5 L-RMSD 5.20 Å), "
                "내장 8종 링커 라이브러리 + 사용자 SMILES 공유결합 연결, "
                "MMFF94s 제약 3D 링커 피팅(Warhead 고정 RMSD 0.18–0.27 Å), 전용 3D 삼중복합체 뷰어 및 OpenMM 삼중복합체 MD 번들 구현."
            ),
            "Holo–Holo PROTAC Ternary Complex Docking & 5T35 (BRD4–VHL/MZ1) Benchmark",
            (
                "Holo rigid-body PPI sampler for POI+Warhead A / E3+Warhead B (5T35 Top-5 L-RMSD 5.20 Å), "
                "8 built-in linkers + custom SMILES covalent bridging, MMFF94s constrained 3D linker fitting "
                "(warhead anchor RMSD 0.18–0.27 Å), dedicated 3D ternary viewer, and OpenMM ternary MD export bundle."
            ),
        ),
        (
            "Phase 2.5",
            "pH 7.4 이온화 · Apo 포켓 자동 탐지 · 다중 분자 배치 스크리닝",
            (
                "Dimorphite-DL 생리적 pH 7.4 리간드 이온화, 순수 NumPy/SciPy LIGSITE 7축 PSP Apo 포켓 탐지(1HSG 오차 0.53 Å), "
                "SMILES/CSV/SDF 다중 분자 배치 도킹·2D 구조 썸네일·Lipinski Ro5·LE(리간드 효율) 랭킹 테이블 및 로컬 PDB/mmCIF 업로드 지원."
            ),
            "pH 7.4 Ionization · Apo Pocket Detection · Multi-Ligand Batch Virtual Screening",
            (
                "Dimorphite-DL physiological pH 7.4 ionization, pure NumPy/SciPy 7-axis LIGSITE PSP Apo pocket detection (1HSG error 0.53 Å), "
                "SMILES/CSV/SDF batch docking with 2D thumbnails, Lipinski Ro5, ligand efficiency (LE) ranking, and local PDB/mmCIF upload."
            ),
        ),
        (
            "Phase 2",
            "인터랙티브 3Dmol.js 뷰어 고도화 & 실시간 도킹 진행률",
            (
                "클라이언트 측 카메라 고정 토글(리로드 없음), 단백질 4종 표현(Ribbon / Ball-and-Stick / Space Filling / Surface), "
                "클릭 잔기 작용기 강조, 우클릭 평행이동·마우스 휠 줌·우측 수직 줌 바·시점 전체 초기화, AutoDock Vina 실시간 진행 바 추가."
            ),
            "Interactive 3Dmol.js Viewer Upgrade & Real-Time Docking Progress",
            (
                "Zero-reload client-side toggles with locked camera, 4 protein representations (Ribbon / Ball-and-Stick / Space Filling / Surface), "
                "click-to-toggle residue sticks, right-drag pan, mouse-wheel zoom, vertical zoom bar, full view reset, and real-time Vina progress bar."
            ),
        ),
        (
            "Phase 1",
            "DockStudio 초기 프로토타입 구축 (1HSG 벤치마크 통과)",
            (
                "RCSB PDB 검색 API v2/GraphQL 연동, OpenMM+PDBFixer pH 7.4 전처리, RDKit+Meeko 리간드 준비, "
                "AutoDock Vina 도킹 엔진(1HSG HIV-1 Protease + MK1 Redocking Top-1 ΔG -11.22 kcal/mol, RMSD 1.061 Å), "
                "OpenMM + OpenFF Sage MD .zip 내보내기 및 WSL2 + Python 3.12 (uv) 원클릭 환경 구성."
            ),
            "Initial DockStudio Prototype (1HSG Benchmark Passed)",
            (
                "RCSB PDB Search API v2/GraphQL, OpenMM+PDBFixer pH 7.4 prep, RDKit+Meeko ligand prep, "
                "AutoDock Vina engine (1HSG HIV-1 Protease + MK1 Redocking Top-1 ΔG -11.22 kcal/mol, RMSD 1.061 Å), "
                "OpenMM + OpenFF Sage MD .zip export, and WSL2 + Python 3.12 (uv) setup."
            ),
        ),
    ]
    if is_en:
        return [
            {"Phase": ph, "Highlights": hi_en, "Details": det_en}
            for ph, _hi_kr, _det_kr, hi_en, det_en in entries
        ]
    return [
        {"단계": ph, "주요 업데이트": hi_kr, "상세 내용": det_kr}
        for ph, hi_kr, det_kr, _hi_en, _det_en in entries
    ]


def format_complexity_warn(num_rotatable_bonds: int, lang: Optional[str] = None) -> Optional[str]:
    """Return localized rotatable-bond complexity warning if applicable."""
    is_en = (lang or get_lang()) == LANG_EN
    n = int(num_rotatable_bonds)
    if n >= 15:
        return (
            f"High ligand flexibility ({n} rotatable bonds) — Vina Monte Carlo sampling can slow down "
            "or fail to converge. Recommended exhaustiveness: 4–6 on office CPUs (or pre-screen with rigid fragments)."
            if is_en
            else f"회전 결합이 매우 많습니다({n}개). AutoDock Vina 탐색 시간이 크게 늘어나고 수렴이 어려울 수 있어 "
            "사무용 PC에서는 exhaustiveness 4~6을 권장합니다."
        )
    if n >= 11:
        return (
            f"Elevated ligand flexibility ({n} rotatable bonds) — recommended exhaustiveness: 6 for balanced speed/accuracy."
            if is_en
            else f"회전 결합이 다소 많습니다({n}개). 속도와 정확도 균형을 위해 exhaustiveness 6을 권장합니다."
        )
    return None


def format_torsion_budget_msg(budget: Dict[str, object], lang: Optional[str] = None) -> str:
    """Return localized torsion budget advisory message for --flex docking."""
    is_en = (lang or get_lang()) == LANG_EN
    if not is_en:
        return str(budget["message"])

    total = int(budget["total_torsions"])
    lig_t = int(budget["ligand_torsions"])
    flex_t = int(budget["flex_torsions"])
    per_res = budget.get("per_residue", [])
    heavy_res = [str(r["label"]) for r in per_res if int(r["torsions"]) >= 4]  # type: ignore[index]
    level = str(budget["level"])

    if level == "high":
        trim_hint = f" Consider excluding high-DOF residues `{', '.join(heavy_res)}`." if heavy_res else ""
        return (
            f"Total rotatable DOF is {total} (ligand {lig_t} + side chains {flex_t}), exceeding the recommended cap (16). "
            f"High risk of slow Vina Monte Carlo convergence on CPU.{trim_hint} "
            "(Try 2–3 key side chains or switch to Ensemble Docking.)"
        )
    if level == "caution":
        return (
            f"Total rotatable DOF is {total} (ligand {lig_t} + side chains {flex_t}) — "
            "moderate-to-high complexity; exhaustiveness 4–6 is recommended on office PCs."
        )
    return f"Total rotatable DOF is {total} (ligand {lig_t} + side chains {flex_t}) — well within the stable search budget."


def get_tab7_markdown(lang: Optional[str] = None) -> str:
    """Return localized Tab 7 (MD & Co-folding Bridge) documentation markdown."""
    if (lang or get_lang()) == LANG_EN:
        return """
- **1) One-Click OpenMM MD Bundles (Tabs 3, 4 & 6 `.zip` Exports)**:
  - Every exported MD `.zip` bundle automatically includes 4 files: **`receptor_prepared.pdb` + `ligand_pose.sdf` + `run_openmm_md.py` + `DockStudio_OpenMM_MD_Colab.ipynb`**.
  - Upload `DockStudio_OpenMM_MD_Colab.ipynb` to **Google Colab GPU (T4/L4/A100)** and run the cells in order to execute AMBER ff14SB + OpenFF Sage + TIP3P NPT MD, plot backbone Cα RMSD, and automatically download water-stripped **`md_ensemble_snapshots.pdb`**.
- **2) Round-Trip Workflow for Large Backbone Flexibility (DFG-flip · Helix-12 Switch · Domain Hinge)**:
  - **Fast Local Relaxation (CPU 15–35 s)**: Tab 3 → `🧭 Advanced Search Modes` → `🧬 Ensemble Docking` → **Local OpenMM Short MD Conformer Generator (OBC2 Implicit Solvent)**.
  - **Large Backbone Rearrangements (GPU MD / Co-folding)**:
    1. Prepare `md_ensemble_snapshots.pdb` (multi-`MODEL` trajectory from the Colab notebook above) OR multiple predicted structures (`.pdb`/`.cif`) from **Boltz-2 / Chai-1 / AlphaFold3**.
    2. Upload them under Tab 3 → `🧬 Ensemble Docking` → **Upload External MD Trajectory (.pdb) or Boltz-2/Chai-1/AF3 Snapshots** to automatically split, prepare, dock, and rank the optimal receptor conformation.
        """
    return """
- **1) 원클릭 OpenMM MD 번들 (3·4·6번 탭 `.zip` 내보내기)**:
  - 모든 MD 번들(`.zip`)에는 **`receptor_prepared.pdb` + `ligand_pose.sdf` + `run_openmm_md.py` + `DockStudio_OpenMM_MD_Colab.ipynb`** 4개 파일이 자동 포함됩니다.
  - **Google Colab GPU (T4/L4/A100)**에 `DockStudio_OpenMM_MD_Colab.ipynb`를 업로드하고 셀을 순서대로 실행하면 AMBER ff14SB + OpenFF Sage + TIP3P NPT MD 실행 후 Backbone RMSD 플롯과 **`md_ensemble_snapshots.pdb`(물 제거 다중 프레임)**를 자동 다운로드합니다.
- **2) 대규모 백본 변형(DFG-flip · Helix-12 스위치 · 도메인 힌지) 대응 라운드트립**:
  - **경량 로컬 완화 (CPU 15~35초)**: 3번 탭 → `🧭 고급 탐색 모드` → `🧬 Ensemble 도킹` → **로컬 OpenMM 단기 MD 컨포머 자동 생성 (OBC2 암묵 용매)**
  - **대규모 백본 변형 (GPU MD / Co-folding)**:
    1. 위 Colab MD 노트북에서 추출한 `md_ensemble_snapshots.pdb` (다중 `MODEL` 궤적), 또는 **Boltz-2 / Chai-1 / AlphaFold3**로 예측한 복수 구조(`.pdb`/`.cif`)를 준비합니다.
    2. 3번 탭 → `🧬 Ensemble 도킹` → **외부 MD 궤적(.pdb) · Boltz-2/Chai-1/AF3 스냅샷 업로드**에 올리면 다중 프레임을 자동 분해·전처리해 일괄 도킹 및 최적 컨포메이션 선별을 수행합니다.
        """
