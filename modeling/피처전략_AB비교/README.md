# Feature Strategy A&B 비교 — 모델링

가이드 `data/참조문서/Feature Strategy A&B 비교 작업 가이드.pdf` 를 따라
전략 A(Feature Audit 기반) · 전략 B(expanded descriptor) 를 **동일 조건**에서 비교한다.
전략 간 차이는 **Feature 뿐**이고, 데이터·분할·CV·모델·평가는 전부 같다.

담당 · 박선하 — A·B 양쪽 16개 조합을 모두 실행 (팀원 윤민경이 동일 가이드로 독립 실행)

---

## 1. 폴더

```
모델링/
├─ README.md             이 문서
├─ requirements.txt      실행 환경 (Python 3.12.0, 캡스톤/.venv_3120)
├─ code/                 모듈 23개
├─ data/                 받은 파일 + 계산한 Feature
├─ docs/                 설계 문서
└─ outputs/              결과 CSV · 엑셀 · 요약 md
    └─ 보고서/           완성 문서 (PDF · HTML)
```

## 2. 받은 데이터 — 수정하지 않는다

| 경로 | 파일 | 내용 |
|---|---|---|
| `data/index/` | `modeling_dataset_v1_index.csv` | 전체 7,039행. 여기서 쓰는 것은 `smiles_canonical` 하나 |
| | `duplicate_inchikey_qc_v1.csv` | 중복 InChIKey 점검 기록 |
| `data/split/` | `random_split_v1.csv` | Train / Test 분할 |
| `data/train/` | `random_cv_fold_assignment_v1.csv` | **Train 5,631 + random 5-fold.** 이 파일이 Train 명단 그 자체다 |
| | `scaffold_cv_diagnostic_v1.csv` | scaffold 5-fold 배정 |
| `data/test/` | `test1_test2_split_v1.csv` | Test1 / Test2 분할 |

**분할·fold 는 받은 것을 그대로 쓴다. 재생성하지 않는다.** (가이드 체크리스트 1~3번)

직접 계산해 추가한 것은 `data/features/` 뿐이고, **전부 `code/` 안의 스크립트가 만든다.**

| 파일 | 내용 | 만드는 코드 |
|---|---|---|
| `prepared.parquet` | 7,581행 × 2,266열 · 원본 + 계산 5열 | `build_prepared.py` |
| `B_디스크립터184_계산값.parquet` | 7,039행 × 189열 (식별 4 + 184 + `desc_imputed`) | `build_desc185.py` |
| `B_디스크립터184_목록.csv` | 채택한 184종 목록 | `build_desc185.py` |
| `B_디스크립터217_전체판정.csv` | 217 → 184 판정 근거 (상수 3 · Ipc · Pearson \|r\| ≥ 0.95 29쌍) | `build_desc185.py` |
| `desc217_캐시.parquet` | 217종 계산 중간물 (없으면 약 2분 30초 재계산) | `build_desc185.py` |

원본은 `캡스톤/data/EDC_PredDB/processed/with_descriptors.csv` (7,581행 × 2,261열) 하나다.

## 3. 고정한 조건

| 항목 | 값 | 위치 |
|---|---|---|
| SEED | 42 | `common.SEED` |
| 타깃 | `label_EDC_overall` | `common.TARGET` |
| 조인 키 | `mol_id` | `common.KEY` |
| CV group key | `inchikey_rdkit` | `common.GROUP` |
| Train | 5,631 (assert 로 고정) | `common.load_train_splits()` |
| 양성비 | 0.2541 — **AUPRC 의 바닥값** | |
| 모델 | lr · rf · xgb · svm 4종, 가이드 7절 설정 그대로 | `pipeline.make_model()` |
| 주 지표 | AUPRC (보조 AUROC) · fold 5개의 mean / SD / min / max | `evaluate.py` |
| 판정 기준 | \|차이\| ≥ 0.5 × SD (SD = 두 후보 fold SD 중 큰 쪽) — **통계 검정이 아니라 자체 기준** | |

### 누출 방지 — 전처리는 전부 fold 학습부 안에서

`pipeline.make_pipeline()` 이 조립하는 순서. 전부 Pipeline 안에 있어서
`fit` 이 호출되는 fold 의 학습부만 보고 결정된다.

```
SimpleImputer(median) → VarianceThreshold(0.0) → StandardScaler(lr·svm만)
                      → MorganFolder(어휘를 학습부에서만 수집)
                      → 모델 (xgb 의 scale_pos_weight 도 fold 안에서 계산)
```

## 4. 실행 순서

환경은 `캡스톤/.venv_3120` 을 쓴다. 명령은 `모델링/` 에서 실행한다.

```bash
# 0단계 · Feature 생성 — 받은 원본에서 data/features 를 만든다
#          이미 만들어져 있으므로 평소에는 돌릴 필요가 없다 (--force 로 재생성)
python code/build_prepared.py       # with_descriptors.csv → prepared.parquet
python code/build_desc185.py        # prepared.parquet → B 디스크립터 184 + desc_imputed

# Phase 1 · 전략 내부 후보 선정 (A-M1/M2, A-Mor1/Mor2, B-Mor1/Mor2)
python code/run_phase1.py
python code/make_xlsx.py phase1

# Phase 2 · 8개 조합 본 실험 (A1~A8 · B1~B8 × 모델 4 × CV 2 = 128)
python code/run_phase2.py --cv random   --tag random
python code/run_phase2.py --cv scaffold --tag scaffold
python code/merge_phase2.py
python code/make_xlsx.py phase2

# Phase 3 · A/B 전략 수준 비교 (새로 학습하지 않는다. Phase 2 를 짝지어 읽는다)
python code/run_phase3.py

# Phase 4 · Minimal Bridge 2×2 (교차 4개만 새로 학습)
python code/run_phase4.py --cv random   --tag random
python code/run_phase4.py --cv scaffold --tag scaffold
python code/merge_phase4.py
python code/make_xlsx.py phase4

# 요약 · 보고서
python code/make_summary.py all
python code/make_report.py          # 보고서/통합보고서.pdf (A4)
python code/make_deck.py            # 보고서/통합보고서_16x9.pdf (공유용)
python code/make_desc_dict.py       # 디스크립터185_사전.xlsx
```

`--resume` 를 주면 `*_log.jsonl` 에 끝난 것으로 기록된 건을 건너뛴다.

### 보조 실험 · Phase 2R (중복 열 제거)

설계 `docs/Phase2R_중복제거_설계.md`. **가이드 준거 수치는 원본 Phase 2** 이고,
2R 은 「조합 안의 중복이 결과를 만들었는가」만 묻는다. random CV 만 돈다.

```bash
python code/run_phase2r.py --preflight   # 모델 없이 제거 목록만
python code/run_phase2r.py --verify      # 임계 1.01 → 아무것도 안 떨어짐 → Phase 2 와 동일해야 함
python code/run_phase2r.py               # 본 실행 (36건)
python code/merge_phase2r.py
```

## 5. 모듈

| 파일 | 역할 |
|---|---|
| `build_prepared.py` | 0단계 · 원본 CSV → `prepared.parquet` (입체중심 재계산 · scaffold · InChIKey14) |
| `build_desc185.py` | 0단계 · 217종 계산 → **Train 에서만** 0.95 greedy → 184 + `desc_imputed` |
| `common.py` | 공통분 — 경로 · 상수 · Train 읽기 · fold |
| `data_a.py` | 전략 A Feature (D 12 / F 7 / M 159·150 / Mor 2048·4096) |
| `data_b.py` | 전략 B Feature (D 184+1 / F 7 / M 156 / Mor 1024 freq·modulo) |
| `data_bridge.py` | Phase 4 2×2 격자 조합 |
| `fingerprint.py` | Morgan 1,024 — frequency / modulo 두 방식의 transformer |
| `pipeline.py` | 조합 + 모델 → `Pipeline` **조립만** 한다 |
| `evaluate.py` | 지표 계산 · fold 집계 · 결과 스키마 한 줄 |
| `dedup.py` | `DropCorrelated` — Jaccard(이진) / Pearson(연속), 임계 0.95. Phase 2R 전용 |
| `run_phase1~4.py`, `run_phase2r.py` | 실행 루프 |
| `merge_phase2/2r/4.py`, `run_phase3.py` | 집계·비교 |
| `make_xlsx.py` | 결과 CSV → 필터 달린 엑셀 |
| `make_summary.py` | 요약 md — 숫자가 아니라 판정 근거를 남긴다 |
| `make_report.py` | Phase 1~4 통합 보고서 (A4 HTML→PDF) |
| `make_deck.py` | 16:9 공유용 덱 |
| `make_desc_dict.py` | B-D 185종 사전 |

보고서 PDF 변환은 playwright 를 쓴다. 없으면 `--html` 로 HTML 만 만들 수 있다.

## 6. 산출물

| 단계 | 런 수 | 파일 |
|---|---|---|
| Phase 1 | 48 | `phase1_results.csv` · `_folds.csv` · `_log.jsonl` · `_결과.xlsx` · `_요약.md` |
| Phase 2 random | 64 | `phase2_random_*` |
| Phase 2 scaffold | 64 | `phase2_scaffold_*` |
| Phase 2 합본 | — | `phase2_results.csv` · `phase2_folds.csv` · `phase2_결과.xlsx` · `_요약.md` |
| Phase 3 | 0 (재집계) | `phase3_비교.csv` · `phase3_결과.xlsx` · `_요약.md` |
| Phase 4 | 32 | `phase4_random_*` · `phase4_scaffold_*` · `phase4_2x2.csv` · `phase4_결과.xlsx` · `_요약.md` |
| Phase 2R | 36 | `phase2r_*` + `_제거목록.csv` · `_사전점검.csv` · `_대조.csv` |
| 보고서 | — | `보고서/통합보고서.pdf` (A4 16쪽) · `보고서/통합보고서_16x9.pdf` (14장) |
| 사전 | — | `디스크립터185_사전.xlsx` · `_사전.md` |

`*_log.jsonl` 에 런마다 하이퍼파라미터 · 피처 수 · 소요시간이 남는다.

## 7. 현재 상태 · 미결

- Phase 1~4 완료. Phase 2R(보조) 완료 — 36건 전부 판정 변화 없음
- **Phase 5(검증 설계) 이후는 아직 하지 않았다.** 교수님 피드백 후 진행
- 학습된 모델 객체와 OOF 예측은 저장하지 않았다 — 점수만 남겼다
- AUPRC 집계 방식이 팀원과 다르다. 우리는 **fold 평균**, 팀원은 **pooled OOF**.
  차이는 0.001~0.004 로 판정이 뒤집히지는 않지만 체크리스트 9번상 하나로 맞춰야 한다.
  pooled 로 맞추려면 OOF 예측을 저장하지 않았으므로 Phase 1·2·4 재실행이 필요하다
- Test1 / Test2 의 역할 배정을 확정해야 Phase 5 를 시작할 수 있다
