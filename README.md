# EDC 스크리닝 PoC — 켐토피아팀

BUS939-940 Agentic AI · 그룹과제 제출용 코드 저장소입니다.
내분비계 교란물질(EDC, 이디씨) 후보를 가려내 규제 대응 컨설팅의 예비 검토
단계를 지원하는 스크리닝 서비스의 프로토타입과, 그 모델을 만든 학습·검증
스크립트가 모두 들어 있습니다.

**동작 중인 PoC — http://211.37.147.174:3000/**

직접 실행하지 않고 바로 보실 수 있도록 올려 둔 시연 서버입니다. 이
저장소와 같은 코드가 돌고 있습니다. 로그인 계정은 아래 「시연 계정」 과
같고, 비밀번호는 저장소에 두지 않았습니다.

---

## 1. 폴더

```
.
├─ edc_platform/        프로토타입 · 화면(web) · 기록(api) · 추론(model) 3계층
│   ├─ web/             Next.js 15 · 화면 21개
│   ├─ api/             Node 22 · Fastify · 라우트 7종 · 데이터베이스
│   ├─ model/           Python · FastAPI · 화학 계산 · 모델 추론 · 문서 생성
│   ├─ deploy/          systemd 유닛 · 서버 배포 절차
│   └─ docs/            스키마 · 화면정의서 · 사용자 권한 설계
├─ edc_screening_app/   Streamlit 판(선행 구현) + 화학·모델 공통 모듈 + 모델 가중치
│   ├─ core/            featurize · ad · similarity · predict · xai_local · render
│   ├─ models/          Overall 모델 · 전처리 객체 · 참조표
│   ├─ models_endpoints/ 수용체 7종 모델
│   └─ templates/       QPRF · Screening Report 양식
├─ modeling/            모델을 만든 스크립트 (단계별 4묶음)
│   ├─ 피처전략_AB비교/
│   ├─ 스캐폴드_모델링/    Overall 최종 모델 학습 · 등급 경계 · XAI · 독립검증
│   ├─ 모델_3종_비교/
│   └─ 엔드포인트_7종/     수용체 7종 모델 학습 · 선정 · 통계검증
└─ notebooks/           통계검증 노트북 3종
```

**`edc_platform` 과 `edc_screening_app` 은 같은 부모 폴더 아래 있어야 합니다.**
모델 서비스가 두 단계 위에서 `edc_screening_app/core` 를 찾아 import 합니다
(`edc_platform/model/app.py`). 저장소를 그대로 clone 하면 이 조건이 맞습니다.

### 제외된 파일

비밀정보(`.env` · 데이터베이스 · API 키), 의존성과 빌드 산출물,
학습 데이터와 중간 산출물, 교체된 구버전 모델을 제외했습니다.

---

## 2. 프로토타입 실행

올려 둔 시연 서버(http://211.37.147.174:3000/)로 바로 보실 수 있습니다.
아래는 직접 실행하는 절차입니다.

### 준비

| 계층 | 런타임 | 설치 |
|---|---|---|
| model | Python 3.11 | `pip install -r edc_platform/model/requirements.txt` 와 `-r edc_screening_app/requirements.txt` |
| api | Node 22.5 이상 | `cd edc_platform/api && npm install` |
| web | Node 22.5 이상 | `cd edc_platform/web && npm install` |

환경변수는 각 계층의 `.env.example` 을 복사해 쓰십시오.

```bash
cp edc_platform/api/.env.example   edc_platform/api/.env
cp edc_platform/model/.env.example edc_platform/model/.env
cp edc_platform/web/.env.local.example edc_platform/web/.env.local
```

`api/.env` 의 `JWT_SECRET` 은 예시 값이 들어 있습니다. 로컬 시연은 그대로
돌아가고, 외부에 노출되는 환경에서는 반드시 바꿔야 합니다.
`model/.env` 의 `CTX_API_KEY` 는 EPA CompTox 공개 API 키 자리이며 비어
있습니다. 비워 두어도 판정은 전부 동작하고, 결과 화면의 「규제기관 평가」
구역만 빠집니다.

### 데이터베이스 만들기 (최초 1회)

비밀번호를 환경변수로 직접 정해 넣습니다. 소스에 비밀번호를 두지
않았으므로, 넣지 않으면 시드가 멈춥니다.

```bash
cd edc_platform/api
SEED_PASSWORD='정하신값' SEED_ADMIN_PASSWORD='정하신값' npm run seed
```

Windows PowerShell 이라면 먼저 넣고 돌립니다.

```powershell
$env:SEED_PASSWORD="정하신값"; $env:SEED_ADMIN_PASSWORD="정하신값"; npm run seed
```

계정 테이블과 시연 계정 세 개(분석가 · 컨설턴트 · 기업 고객)가
만들어집니다. 저장소에는 데이터베이스 파일을 담지 않았습니다.

### 실행 — 포트 세 개

| 포트 | 계층 | 명령 |
|---|---|---|
| 8000 | model | `cd edc_platform/model && python -m uvicorn app:app --port 8000` |
| 4000 | api | `cd edc_platform/api && npm run build && npm start` |
| 3000 | web | `cd edc_platform/web && npm run build && npm start` |

**순서가 있습니다.** model → api → web. 모델 서비스는 참조표 5,631건과 학습
산출물을 읽으므로 뜨는 데 10초쯤 걸립니다. 브라우저에서
`http://localhost:3000` 을 엽니다.

Windows 라면 `edc_platform/start-demo.bat` 이 세 서버를 순서대로 띄우고
브라우저를 열어 줍니다. 내릴 때는 `stop-demo.bat`, 코드를 고친 뒤에는
`rebuild.bat`. 자세한 안내는 `edc_platform/demo-servers-README.md` 에
있습니다.

Ubuntu 서버에 올리는 절차와 systemd 유닛은 `edc_platform/deploy/README.md`
에 있습니다. **모델 서비스(8000)와 api(4000)는 외부에 열지 않습니다.**

### 시연 계정

```
analyst@chemtopia.test    consultant@chemtopia.test    customer@chemtopia.test
```

세 계정은 같은 판정 결과를 어느 깊이까지 펼쳐 보이는지가 다릅니다.
비밀번호는 시드를 돌릴 때 넣은 `SEED_PASSWORD` 입니다. 역할별 화면을
보려면 로그아웃하고 해당 계정으로 다시 로그인합니다. 시연 서버
(http://211.37.147.174:3000/)의 비밀번호는 저장소에 담지 않았습니다.

이 공개판에는 **비밀번호를 소스에 둔 시연 버튼과 계정 전환 버튼을 넣지
않았습니다.** 발표용으로 쓰던 바로 들어가기 경로(`/demo`)와 역할 전환
버튼도 함께 빼 두었습니다. 판정 · 보고서 · 적용범위 등 기능은 모두
그대로입니다.

### 판정 한 건

물질 등록 화면에서 CAS 번호 · 물질명 · SMILES 중 하나로 물질을 넣고
판정을 요청합니다. 디스크립터 계산 · 모델 추론 · SHAP · 유사물질 조회
5,631건을 실제로 모두 돌리므로 **한 건에 7~8초** 걸립니다. 시연에 쓴
물질은 비스페놀 A(BPA, 비스페놀 에이, `CC(C)(c1ccc(O)cc1)c1ccc(O)cc1`)
입니다.

### Streamlit 판

선행 구현이며 같은 `core` 모듈을 씁니다. 3계층을 띄우지 않고 화학·모델
코드만 확인할 때 쓰십시오.

```bash
cd edc_screening_app
pip install -r requirements.txt
streamlit run Home.py
```

---

## 3. 모델

| 항목 | 값 |
|---|---|
| 데이터 | Tox21 원본 7,581행 → 모델링 대상 7,039행 |
| 분할 | Train 5,631 / Test 1,408 (`random_split_v1.csv`) · Test 는 Test1 1,126 + Test2 282 |
| Overall 모델 | XGBoost · 입력 1,186열 (분자기술자 12 + MACCS 150 + Morgan 빈도 1,024) |
| 판정 임계값 | 0.5524 (검증 OOF 에서 고정) |
| 등급 경계 | 0.866063 / 0.738070 |
| Test1 성능 | AUPRC 0.6146 · AUROC 0.7688 |
| 수용체별 모델 | NR-ER · NR-AR · NR-Aromatase · NR-AhR · NR-PPAR-gamma · NR-ER-LBD · NR-AR-LBD 7종, 각자 임계값 |
| 적용 범위(AD) | 6방법 구현 · 기본 4방법 반영 (descriptor_range · fragments · similarity · leverage) |

가중치는 `edc_screening_app/models/` 와 `models_endpoints/` 에 들어 있어
추가 학습 없이 바로 추론됩니다.

### 모델링 스크립트

`modeling/` 아래 네 묶음은 각자 `README.md` 와 `requirements.txt` 를
가집니다. **판본을 맞춰 돌려야 합니다** — xgboost 판본이 다르면 결과가
달라집니다(각 README 에 실측 차이를 적어 두었습니다). 학습에 쓴 환경은
Python 3.12.0 입니다.

받은 분할·fold 파일과 계산한 피처 행렬 등 데이터는 용량 때문에 저장소에
담지 않았습니다. 각 묶음 README 의 「받은 데이터」 표가 어떤 파일이
필요한지와 어떤 스크립트가 무엇을 만드는지를 적고 있습니다.

### 노트북

`notebooks/` 의 세 건은 모델 선정과 검증의 통계 근거입니다. 셀 출력을
그대로 담아 두었으므로 다시 돌리지 않고 읽을 수 있습니다.

| 파일 | 내용 |
|---|---|
| `오버럴_후보모델_통계검증_20261115.ipynb` | Overall 후보 모델 간 성능 차이 검정 |
| `최종모델_XAI_AD_독립검증_20261116.ipynb` | 최종 모델의 XAI · 적용범위 · Test 검증 |
| `엔드포인트7종_3자비교_통계검증_20261201.ipynb` | 수용체 7종 모델 3자 비교와 최종 선정 |

---

## 4. 주의 사항

- **이 시스템은 규제기관의 최종 판정을 대체하지 않습니다.** 어떤 물질을
  먼저 정밀 시험 · 문헌 검토 · 자료 구매 대상으로 삼을지 판단하는 의사결정
  지원 도구입니다.
- **적용 범위를 벗어난 물질은 등급을 부여하지 않고 보류합니다.** 사람이
  검토하도록 검토 대기함으로 넘깁니다.
- Test 데이터는 모델 선정 과정에 이미 쓰인 자료이므로, 결함 없는 외부
  검증이 아니라 공통 비교 분할입니다.
