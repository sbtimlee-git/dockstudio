# DockStudio

RCSB PDB 검색/로컬 업로드 → OpenMM/PDBFixer pH 7.4 전처리 → AutoDock Vina 단일·배치 도킹 → **Holo–Holo PROTAC 삼중복합체(POI + E3 + Linker) 도킹** → 3Dmol.js 시각화 → OpenMM MD 확장 패키지 내보내기까지 연결한 모듈형 신약·구조생물학 워크벤치입니다.

## Windows 사무용 PC 설치 가이드 (WSL2 Ubuntu + `uv`)

### 1. WSL2 (Ubuntu) 설치 (Windows PowerShell 관리자 모드, 최초 1회)
```powershell
wsl --install -d Ubuntu
```

### 2. Ubuntu 터미널에서 `uv` 설치, 저장소 클론 및 의존성 동기화
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
source $HOME/.local/bin/env

git clone https://github.com/sbtimlee-git/dockstudio.git
cd dockstudio
uv sync
```

### 3. 웹 UI 실행 (Windows 브라우저에서 `http://localhost:8501` 접속)
```bash
uv run streamlit run src/dockstudio/app.py --server.headless true
```

### 4. 검증 벤치마크 실행 (CLI)
- **저분자 Redocking (`1HSG`, HIV-1 Protease + Indinavir)**:
  ```bash
  uv run python scripts/run_1hsg_benchmark.py
  ```
- **PROTAC 제약 PPI (`5T35`, BRD4 BD2 + VHL)**:
  ```bash
  uv run python scripts/run_5t35_ppi_benchmark.py
  ```
- **Holo–Holo PROTAC 삼중복합체 + MZ1 링커 피팅 (`5T35`)**:
  ```bash
  uv run python scripts/run_5t35_protac_benchmark.py
  ```

## 디렉토리 구조
- `src/dockstudio/core/`: 공통 Pydantic 데이터 모델
- `src/dockstudio/pdb/`: RCSB PDB 검색(`search.py`), OpenMM/PDBFixer 전처리(`prepare.py`), Apo 포켓 자동 탐지(`pockets.py`)
- `src/dockstudio/ligand/`: Dimorphite-DL pH 이온화 & RDKit 3D/Meeko 준비(`prepare.py`), 물성·2D 썸네일(`properties.py`)
- `src/dockstudio/docking/`: AutoDock Vina 실시간 엔진(`vina_engine.py`, `vina_worker.py`), 다중 분자 배치 스크리닝(`batch.py`)
- `src/dockstudio/ppi/`: Holo–Holo 단백질–단백질 인터페이스 스코어러(`scoring.py`) & 제약 강체 샘플러(`sampler.py`)
- `src/dockstudio/protac/`: PROTAC 링커 라이브러리·공유결합 연결·MMFF94s 3D 피팅(`linker.py`) & 삼중복합체 파이프라인(`pipeline.py`)
- `src/dockstudio/analysis/`: 결합 포켓 3D 상호작용 잔기 분석(`contacts.py`)
- `src/dockstudio/md/`: OpenMM + OpenFF MD 확장 `.zip` 번들 생성기(`export.py`)
- `src/dockstudio/app.py`: Streamlit + 3Dmol.js 인터랙티브 웹 UI
