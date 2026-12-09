# DockStudio (Prototype)

RCSB PDB 검색 → OpenMM/PDBFixer 전처리 → AutoDock Vina 도킹 → 3Dmol.js 시각화 → OpenMM MD 확장 패키지 내보내기까지 연결한 모듈형 프로토타입입니다.

## Windows 사무용 PC 설치 가이드 (WSL2 Ubuntu + `uv`)

Windows 네이티브 환경보다 **WSL2(Ubuntu)**에서 실행하면 `openmm`, `pdbfixer`, `rdkit`, `vina`, `meeko`가 충돌 없이 10초 내외로 설치되며, 추후 PPI(HADDOCK3/Boltz-2) 및 OpenMM MD 확장 시에도 그대로 이어갈 수 있습니다.

### 1. WSL2 (Ubuntu) 설치 (Windows PowerShell 관리자 모드, 최초 1회)
```powershell
wsl --install -d Ubuntu
```
설치 후 PC를 재부팅하고 Ubuntu 터미널을 열어 계정을 생성합니다.

### 2. Ubuntu 터미널에서 `uv` 설치, 저장소 클론 및 의존성 동기화
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
source $HOME/.local/bin/env

git clone https://github.com/sbtimlee-git/dockstudio.git
cd dockstudio
uv sync
```

### 3. `1HSG` 벤치마크 검증 실행 (CLI)
HIV-1 Protease (`1HSG`) + Indinavir (`MK1`) Redocking 테스트:
```bash
uv run python scripts/run_1hsg_benchmark.py
```

### 4. 웹 UI 실행 (Windows 브라우저에서 접속)
```bash
uv run streamlit run src/dockstudio/app.py
```
터미널에 출력되는 `http://localhost:8501`을 Windows의 Chrome/Edge에서 그대로 열면 됩니다.

## 디렉토리 구조
- `src/dockstudio/core/models.py`: 공통 Pydantic 데이터 모델
- `src/dockstudio/pdb/`: RCSB PDB 검색(`search.py`) 및 PDBFixer+OpenMM 전처리(`prepare.py`)
- `src/dockstudio/ligand/`: RDKit 3D conformer 생성 및 Meeko PDBQT 변환
- `src/dockstudio/docking/`: `DockingEngine` 인터페이스, `VinaDockingEngine`, PPI 확장 스텁(`ppi_stub.py`)
- `src/dockstudio/md/`: OpenMM + OpenFF MD 확장용 `.zip` 번들 생성기(`export.py`)
- `src/dockstudio/app.py`: Streamlit + 3Dmol.js 프로토타입 웹 UI
- `scripts/run_1hsg_benchmark.py`: `1HSG` Redocking 자동 검증 스크립트
