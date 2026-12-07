# 엔드포인트 7종 확장 — 조합 탐색

NR 핵수용체 7종에 대해 오버럴 모델의 exhaustive feature combination 절차를
반복한다. 설계는 `docs/설계_엔드포인트7종_확장_20261122.md`.

담당 박선하 · 공유 기한 2026-11-23(월) 19:30

---

## 1. 폴더

```
엔드포인트_7종/
├─ README.md          이 문서
├─ requirements.txt   버전 핀
├─ 머신B_실행지시.md    머신 B 에 그대로 붙이는 지시문
├─ docs/              설계
├─ code/              모듈 7개
├─ data/원본/          원본 사본 + 출처.md (해시 기록)
├─ bundle/            전송용 입력 (build_bundle.py 가 만든다 · 3.2MB)
└─ outputs/
   ├─ jobs/<job_id>/  metrics.json · predictions.csv · manifest.json
   └─ *.csv · *.md    합본 결과
```

**이 폴더는 바깥 경로를 참조하지 않는다.** 원본 5개를 `data/원본/` 으로 복사해
두고 거기서만 읽는다. 출처와 SHA-256 은 `data/원본/출처.md`.
폴더를 통째로 옮기면 그대로 재현된다 — `python code/selftest.py` 로 확인한다.

## 2. 모듈

| 파일 | 역할 | 의존 |
|---|---|---|
| `spec.py` | 고정 조건 한 군데 — 블록 정의 · 모델 설정 · 엔드포인트 | 없음 |
| `registry.py` | 95조합 레지스트리 · job 목록 · 실행 우선순위 | pandas |
| `build_bundle.py` | 번들 생성. **RDKit 을 쓰는 유일한 파일** | + rdkit · pyarrow |
| `blocks.py` | 번들 읽기 · 해시 대조 · 조합 행렬 조립 · `Mor_B` 재현 | numpy · pandas |
| `models.py` | 모델 생성 · Pipeline · 평가 | + scikit-learn |
| `runner.py` | job 실행 · 원자적 저장 · resume · 워커 병렬 | 위와 같음 |
| `merge.py` | job → 결과 표 · 엔드포인트별 선정 · 요약 md | 위와 같음 |
| `tune.py` | **2단계** — 후보 선정 · 비용 실측 · 튜닝 실행 · 집계 | 위와 같음 |
| `selftest.py` | 원본 해시부터 2단계 집계까지 84개 항목 점검 | 위와 같음 |

`models.py` 는 xgboost 를 **쓸 때만** import 한다. XGB 를 돌리지 않는 머신은
numpy · pandas · scipy · scikit-learn 만 있으면 된다.

## 3. 실행 순서

환경은 `캡스톤/.venv_3120` (Python 3.12.0). 버전은 `requirements.txt`.
명령은 `모델링/엔드포인트_7종/` 에서 실행한다.

```bash
# 점검 — 새 머신에서 가장 먼저
python code/selftest.py                       70개 항목 (약 1분)
python code/selftest.py --rebuild             번들 재생성까지 (RDKit 필요)

# 0단계 · 번들 생성 (이미 만들어져 있으므로 평소에는 돌릴 필요가 없다)
python code/registry.py                       격자 점검
python code/build_bundle.py                   bundle/ 생성
python code/blocks.py                         번들 로드 · 해시 · 분할 점검

# 실행 전
python code/runner.py --njobs-check --models RF,XGB
python code/runner.py --dry-run               돌릴 job 수

# 본 실행 — 노트북 담당
python code/runner.py --models RF,XGB --workers 6

# 합본 (두 머신 job 을 jobs/ 에 모은 뒤)
python code/merge.py

# 2단계 · 하이퍼파라미터 튜닝 (1단계 합본 뒤)
python code/tune.py --select                  후보만 보기
python code/tune.py --probe                   설정별 상대비용 실측
python code/tune.py --estimate --workers 10   예상 소요
python code/tune.py --workers 10              본 실행
python code/tune.py --merge                   집계
```

`--models` · `--endpoints` · `--combos` · `--phases` · `--limit` 로 범위를
좁힐 수 있다.

### job 산출물은 OneDrive 밖에 쓴다

이 폴더는 `C:\Users\user\OneDrive\...` 안에 있다. 본 실행은 **job 폴더
13,300개 · 파일 39,900개 · 763MB** 를 만든다(실측 job당 58.7KB 환산).
OneDrive 가 켜져 있으면 작은 파일 4만 개를 동기화하려 들고, 업로드 중 파일
핸들을 잡으면 원자적 저장이나 해시 대조가 간헐적으로 실패할 수 있다.

그래서 `--out` 으로 OneDrive 밖에 쓴다.

```bash
python code/runner.py --out C:/edc_ep7 --models RF,XGB --workers 6
python code/merge.py  --out C:/edc_ep7
```

합본이 끝나면 **결과 파일 4개만** 이 폴더의 `outputs/` 로 옮긴다 —
`엔드포인트7종_fold.csv` · `_조합결과.csv` · `_선정.csv` · `_요약.md`.
job 폴더는 중간 산출물이라 옮기지 않는다(필요하면 압축해 따로 보관).

지금 이 노트북에서 OneDrive 프로세스는 돌지 않고 있지만, 재부팅이나 사용자가
켜면 시작된다. 5시간 실행 중에 그렇게 되는 쪽을 피한다.

### job 폴더를 만났을 때의 처리

| 상태 | 처리 |
|---|---|
| 정상 완료 (manifest `COMPLETE` + 해시 일치) | 건너뛴다 |
| 없음 | 돌린다 |
| 반쪽 저장 · 손상 | 지우고 다시 돌린다 |
| **`run_signature` 가 다름** | **지우지 않고 실행을 멈춘다** |

마지막 줄이 중요하다. 다른 조건으로 돈 결과가 섞여 들어온 상황인데 조용히
지우면 무엇이 섞였는지 알 수 없게 된다. `outputs/다른번들_job.txt` 에 목록을
남기고 멈춘다. `merge.py` 도 같은 기준으로 거부하고 `outputs/거부된_job.txt` 에 적는다.

## 4. 두 머신 분담

| | 사양 | 담당 | 벽시계 |
|---|---|---|---:|
| 노트북 | i5-1135G7 · 4코어/8스레드 · 16GB | RF · XGB | **~8.4h** (실측 환산) |
| 머신 B | i9-10900F · 10코어/20스레드 · 32GB | LR · SVM | ~7h (미실측) |

병렬 배수를 실측했다 — XGB 95조합 1 fold 를 워커 6개로 8.1분(직렬 환산
16.5분), **2.0배**다. 코어 수보다 훨씬 낮은데, XGB `hist` 가 메모리 대역폭을
많이 써서 듀얼채널 랩톱에서는 워커를 늘려도 그만큼 안 빨라진다.

머신 B 지시문은 `머신B_실행지시.md`. 끝나면 머신 B 의 `outputs/jobs/` 를
노트북 쪽 같은 경로에 **합쳐 넣고** `python code/merge.py` 를 돌린다.
job 폴더 이름이 겹치지 않으므로 그냥 복사해 넣으면 된다.

`run_signature` 에 라이브러리 버전을 넣지 않았으므로 두 머신 결과가 섞여도
검증기가 거부하지 않는다. 대신 job 마다 환경이 기록되고, 요약 md 가 머신별
job 수와 버전 분포를 적는다.

## 5. 고정한 조건

| 항목 | 값 |
|---|---|
| 타깃 | NR 7종 — ER · AhR · Aromatase · ER-LBD · AR · AR-LBD · PPAR-gamma |
| 미측정 | 라벨 `-1` 인 행만 제외 · **fold 배정은 불변** |
| Train | 5,631 명단 → 엔드포인트별 유효 4,495 ~ 5,550 |
| CV | 받은 `random_cv_fold` 5-fold · random 만 (scaffold 제외) |
| SEED | 42 |
| 조합 | 95 (= 4 × 2 × 4 × 3 − 1) · 오버럴 53조합 전부 포함 + 신규 42 |
| 모델 | LR · RF · XGB · SVM — 오버럴 baseline 그대로 |
| 전처리 | `SimpleImputer(median)` → `VarianceThreshold(0)` → (LR·SVM만) `StandardScaler` |
| 입체중심 | `FindMolChiralCenters(mol, includeUnassigned=True)` — 아래 참고 |
| 주 지표 | AUPRC · 보조 AUROC · 임계 0.5 기술 지표 · `auprc_lift` |
| 튜닝 격자 | LR 7 · RF 18 · XGB 24 · SVM 12 — 오버럴 `search_spaces` 그대로 · `CFG000` = baseline |

### `desc_Stereocenters` 는 정의가 두 개다

`prepared.parquet` 에 저장된 값은 `CalcNumAtomStereoCenters(AddHs(mol))` 이고
**RF 시절 정의**다. 오버럴 exhaustive(`Modeling_07` 셀 7-3)와 현재 PoC 최종
XGB(`core/predict.py`)는 `FindMolChiralCenters(mol, includeUnassigned=True)` 를
쓴다. `build_bundle.py` 가 이 열만 후자로 덮어쓴다 — 원본 파일은 고치지 않는다.
5,631건 중 1건이 달라지고, `selftest.py` 3-2절이 매번 대조한다.

**엔드포인트 사이에서 AUPRC 를 비교하지 않는다.** 양성비가 2.94%~12.86% 로
갈리고 양성비가 AUPRC 의 바닥값이다. 그래서 `auprc_lift = AUPRC / 양성비` 를
같이 적고, 조합 선정은 같은 엔드포인트 안에서만 한다.

## 6. 재현성

| 보장 | 확인 방법 |
|---|---|
| 바깥 경로 참조 없음 | `data/원본/` 사본만 읽는다 · `selftest.py` 1절 |
| 원본이 바뀌지 않았음 | `data/원본/출처.md` 의 SHA-256 5건 대조 |
| 번들 입력이 같음 | `spec.json` 의 블록별 SHA-256 · `Bundle.verify()` 가 로드마다 대조 |
| 번들 생성이 결정적 | `selftest.py --rebuild` — 다시 만들어도 `run_signature` 동일 |
| 입체중심이 오버럴 정의 | `selftest.py` 3-2절 — RDKit 로 재계산해 불일치 0 |
| `Mor_B` 어휘가 원 구현과 같음 | `selftest.py` 4절 — 파이썬 `Counter` 재구현과 1,024개 **순서까지** 일치 |
| 누출 없음 | 어휘가 학습부에서만 뽑히고 fold 5개가 서로 다름 · imputer 중앙값이 학습부 값 |
| 받은 분할을 안 건드림 | 번들의 fold 배열이 받은 CSV 와 비트 단위 동일 |
| 같은 입력 → 같은 결과 | 두 번 학습한 점수가 비트 단위 동일 |
| job 무결성 | manifest 의 `status` + 두 파일 SHA-256 · 서명 다른 job 은 거부 |

`run_signature` 는 **조건**(격자 · fold · 행 정체성 · 파라미터 · 타깃 · 입력 해시)
으로만 만든다. 라이브러리 버전은 넣지 않는다 — 두 머신 결과를 합쳐야 하기
때문이다. 환경은 job 마다 기록되고 요약 md 가 머신별 job 수와 버전 분포를 적는다.

## 7. 현재 상태

- 설계 · 원본 사본 · 번들 · 코드 작성 완료
- `python code/selftest.py --rebuild` **84개 항목 전부 통과** (2단계 포함)
- 캡스톤 폴더 밖으로 복사해 번들까지 재생성 — `run_signature` 동일
- `n_jobs` 불변성 통과 — RF·XGB 차이 `0.000e+00`
- MACCS 167 · M_A 150 · M_B 156 이 PoC 최종모델 `maccs_matrix.npz` 와 불일치 0
- 오버럴 `run_spec.json` 과 4모델 하이퍼파라미터 · 전처리 · seed 대조 완료
- 95조합 전수(LR · 최소양성 엔드포인트) · 극단 조합 7열/2,407열 × 4모델 전부 성공
- SVM 재현성 비트 단위 동일 · 병렬 배수 2.0 실측 · 메모리 6워커 2.1GB
- 본 실행 미착수
- 2단계 코드(`tune.py`) 작성·점검 완료 — 1단계 결과가 나오면 바로 돌릴 수 있다
- Test1 / Test2 는 이 단계에서 열지 않는다
