# Win7 빌드 완료 후 MSVCP140.dll / CreateFile2 실행 오류

`WIN7_build_only.bat`는 끝나지만 생성한 앱을 실행할 때 오류가 발생하는 경우를 대상으로 합니다. `CreateFile2`는 Windows 8부터 제공되므로, 이 함수를 정적으로 참조하는 DLL은 Win7에서 로드되지 않습니다. pandas만 재설치해도 빌드 PC나 이전 배포 폴더의 DLL이 다시 포함되면 같은 오류가 납니다.

## 수정 내용

- Win7 전용 spec이 빌드 PC의 System32/PATH에서 우연히 발견한 `msvcp140.dll`을 그대로 배포하지 않도록 변경했습니다.
- 저장소의 SHA-256 manifest로 검증한 scikit-learn 휠의 `msvcp140.dll`과 pandas 휠의 `vcruntime140_1.dll`, 현재 Python 3.8 설치본의 `vcruntime140.dll`을 별도 빌드 폴더에 준비합니다.
- 휠에서 선택한 버전은 각각 14.36.32532.0과 14.29.30139.0입니다. Python 런타임 버전은 실제 설치본을 검사합니다. 세 파일 모두 x64 PE, 검토된 버전 범위, 알려진 Win8+ 정적 API 참조 여부를 확인합니다.
- PyInstaller 의존성 수집이 끝난 뒤 루트 및 pandas/sklearn 하위 폴더의 같은 DLL 이름을 검증된 파일로 고정합니다. 데이터 파일로 수집된 중복 DLL도 같은 기준을 적용합니다.
- 결과 폴더의 `runtime_manifest.json`에 사용한 파일의 버전·출처·SHA-256을 남깁니다.
- 네이티브 파일을 읽거나 분석하지 못한 경우 최종 호환성 검사는 성공으로 처리하지 않습니다.
- 전제조건 설치본은 Microsoft의 VC++ 2019 14.29.30157 링크와 별도 파일명을 사용하도록 변경했습니다. 기존 최신 버전 설치본을 이름만 바꿔서 사용하지 마세요.

## 적용 순서

1. 수정된 저장소를 최신 상태로 받습니다. 기존 모델·입력 데이터 폴더는 유지합니다.
2. 이미 `WIN7_prepare.bat`로 환경을 준비했다면 `WIN7_build_only.bat`를 다시 실행합니다. 이 변경 때문에 pandas를 다시 설치할 필요는 없습니다.
3. 빌드 완료 및 최종 PE 검사 통과를 확인합니다. 오류가 있으면 해당 파일과 메시지를 먼저 확인합니다.
4. 새로 생성된 **`ChamberInspect_WIN7` 폴더 전체**를 사용합니다. EXE 하나만 이전 배포 폴더에 덮어쓰면 이전 DLL이 남습니다.
5. 새 폴더의 `ChamberInspect.exe`를 실행합니다. 모델 경로를 확인한 뒤 샘플 로그로 검사와 상세 그래프를 확인합니다.

새 폴더에 `msvcp140.dll`, `vcruntime140.dll`, `vcruntime140_1.dll`, `runtime_manifest.json`이 있어야 합니다. 시스템의 `kernel32.dll`이나 System32 DLL을 수동 교체하지 않습니다. 이미 설치된 시스템 VC++ 런타임을 앱 빌드가 제거하거나 변경하지 않습니다.

Python 설치본 자체가 실행되지 않으면 이 빌드 변경을 적용할 수 없습니다. 그 경우에는 공식 Python 3.8 x64 설치본과 Win7 SP1/UCRT 전제조건을 먼저 복구해야 합니다. 현재 오류가 다른 DLL을 가리킨다면 오류창의 전체 파일 경로와 `build` 폴더의 로그를 기준으로 추가 확인합니다.

## 검증 범위

이 환경은 Linux이므로 실제 Win7 EXE 빌드·실행은 검증하지 못했습니다. 검증한 내용은 휠 해시, 실제 동봉 DLL의 정적 API 참조, 잘못된 아키텍처·CreateFile2 참조·손상 파일 거부, PyInstaller DLL 선택 및 기존 오프라인 빌드 테스트입니다. 정적 검사만으로 지연 로드, 운영체제 패치, 모든 실행 경로의 호환성까지 보증하지는 않습니다.

## 공식 근거

- [Microsoft: CreateFile2 최소 지원 클라이언트](https://learn.microsoft.com/en-us/windows/win32/api/fileapi/nf-fileapi-createfile2)
- [Microsoft: 최신 VC++ Runtime의 지원 OS](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist)
- [Microsoft: Visual C++ 파일의 앱 로컬 배포](https://learn.microsoft.com/en-us/cpp/windows/redistributing-visual-cpp-files)

공식 VC++ 2019 설치본: https://aka.ms/vs/16/release/14.29.30157/VC_redist.x64.exe
