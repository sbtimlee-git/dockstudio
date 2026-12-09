# DockStudio

RCSB PDB 검색/로컬 업로드 → OpenMM/PDBFixer pH 7.4 전처리 → AutoDock Vina 단일·배치 도킹 → **일반/Molecular Glue PPI & Holo–Holo PROTAC 삼중복합체 도킹** → 3Dmol.js 세분화 상호작용 시각화 → OpenMM MD 확장 패키지 내보내기까지 연결한 모듈형 신약·구조생물학 워크벤치입니다.

## Windows 사무용 PC 설치 가이드 (WSL2 Ubuntu + `uv`)

### 1. WSL2 (Ubuntu) 설치 (Windows PowerShell 관리자 모드, 최초 1회)
```powershell
wsl --install -d Ubuntu
```
> **최초 설치 시 재부팅 필수**: WSL2를 처음 켜는 PC에서는 위 명령어가 먼저 Windows 기능(`Linux용 Windows 하위 시스템`, `가상 머신 플랫폼`)만 활성화하고 **재부팅**을 요구합니다. 재부팅 후 Ubuntu 창이 자동으로 뜨면 사용할 Linux 아이디·비밀번호를 설정하세요(비밀번호 입력 시 화면에 글자가 표시되지 않는 것이 정상입니다).

#### `wsl --install -d Ubuntu`로 Ubuntu가 바로 깔리지 않았을 때
WSL 설정만 바뀌고 실제 Ubuntu 배포판은 설치되지 않는 경우가 자주 있습니다. 아래 순서대로 진행하면 해결됩니다.

1. **PC 재부팅 후 설치 상태 확인** (PowerShell 관리자 모드):
   ```powershell
   wsl --list --verbose
   ```
   - 목록에 `Ubuntu`가 없고 비어 있거나 설치된 배포판이 없다고 나오면, WSL 커널을 최신화한 뒤 다시 설치합니다.
   ```powershell
   wsl --update
   wsl --set-default-version 2
   wsl --install -d Ubuntu
   ```
2. **위 명령어로도 설치가 안 되거나 구버전 Windows 10인 경우** (수동 기능 활성화 후 재부팅):
   ```powershell
   dism.exe /online /enable-feature /featurename:Microsoft-Windows-Subsystem-Linux /all /norestart
   dism.exe /online /enable-feature /featurename:VirtualMachinePlatform /all /norestart
   ```
   - 실행 후 **반드시 PC 재부팅** → 재부팅 후 PowerShell 관리자 모드에서 `wsl --update` → `wsl --set-default-version 2` → `wsl --install -d Ubuntu` 실행.
3. **사내 방화벽/네트워크 문제로 CLI 다운로드가 막힐 때**:
   - **Microsoft Store** 앱에서 `Ubuntu` (또는 `Ubuntu 24.04 LTS`)를 검색해 직접 설치한 뒤, 시작 메뉴에서 Ubuntu를 실행해 초기 계정을 생성합니다.
   - 설치 후 PowerShell에서 `wsl -l -v`의 `VERSION`이 `1`로 되어 있다면 `wsl --set-version Ubuntu 2`로 전환합니다.
4. **가상화 오류(`0x80370102` 등)가 뜨는 경우**:
   - PC 부팅 시 BIOS/UEFI 설정에서 가상화 기능(`Intel VT-x` 또는 `AMD-V` / `SVM Mode`)을 `Enabled`로 켜야 WSL2가 동작합니다.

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
