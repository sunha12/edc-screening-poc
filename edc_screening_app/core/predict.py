# -*- coding: utf-8 -*-
"""실제 모델 추론 — `dummy.py` 를 대체한다.

무엇이 바뀌나
    `dummy.py` 는 SMILES 해시로 확률을 만들었다. 이 모듈은 학습·검증을 마친
    **XGBoost**를 불러 실제 확률을 낸다.

        xgb · C023 / CFG007 · D12_F0_M150_MorF1024 · 1,186차원
        Train 5,631건 학습 · 임계값 0.552381 (유병률 기준 · random OOF)

    2026-10-27 팀 선정 모델이다. 공통 Validation(Sub-train 4,504 /
    Validation 1,127)에서 세 후보를 같은 Top-k 로 비교해 AUPRC 0.6701,
    Recall@286 0.5958, 고유 FN 2건으로 골랐다. 직전까지 이 자리에 있던
    랜덤 포레스트(RF_Seonha)는 같은 비교에서 선정되지 않은 후보다.

    팀원이 저장한 산출물은 맨 XGBClassifier 와 전처리 dict 두 개라,
    `scripts/wrap_xgb_c023.py` 가 아래 파이프라인 모양으로 감싼다.
    감싼 뒤 Test1 1,126건으로 팀원 점수와 대조해 최대 오차 3e-08,
    Top-k 선정 불일치 0건을 확인했다.

endpoint 7종 — 이 모듈이 아니라 `predict_endpoints.py` 가 낸다
    이 모듈의 모델은 **EDC Overall 하나**다. 「이 물질이 EDC 후보인가」에
    답한다. NR-ER · NR-AR 같은 endpoint 별 모델은 각자 다른 Feature 조합으로
    따로 학습해 `predict_endpoints.py` 가 들고 있다.

    그 7종이 모두 있으면 화면의 7칸은 실제 확률이 되고
    `Assessment.endpoints_dummy` 가 False 로 선다. 하나라도 없으면
    `dummy.py` 의 휴리스틱이 그 자리를 채우고 깃발이 True 로 서서 화면과
    보고서가 그 구간에 경고를 띄운다. **이 구분을 지우지 말 것.**

피처를 여기서 다시 만드는 이유
    `featurize.py` 를 그대로 쓰면 **학습 때와 다른 값**이 들어간다.
    학습 데이터(`prepared.parquet`)와 400개 분자 × 162열을 맞대어 보고
    세 가지를 찾았다 —

      1. 디스크립터는 **소수 4자리로 반올림**되어 저장되었다.
      2. `desc_Stereocenters` 는 `featurize` 의 두 함수 중 어느 것도 아니다.
         **모델마다 다르다** — RF 는 `CalcNumAtomStereoCenters(AddHs(mol))`,
         지금 쓰는 XGB 는 `FindMolChiralCenters(includeUnassigned=True)` 로
         학습했다. 3,000건 중 2건(0.1%)만 값이 다르지만, 학습과 추론이
         같은 정의를 써야 하므로 모델을 바꾸면 이 줄도 같이 바꾼다.
      3. MACCS 는 `featurize` 와 완전히 같다 (6,000건 전부 일치).

    1·2 를 맞춘 뒤 64,800건 비교에서 불일치 0 이 되었다. 이 조합을 바꾸면
    앱의 예측이 검증된 모델과 조용히 어긋난다.

Morgan 은 손대지 않는다
    1,024 어휘는 학습 때 고른 것이고 **joblib 안에 들어 있다**
    (`MorganFolder.vocab_`). 파이프라인에 `smiles_canonical` 열을 넘기면
    알아서 접는다. 앱의 `featurize` 가 쓰는 Morgan 2048 modulo 와는 다른
    공간이므로 섞지 않는다.
"""
from __future__ import annotations

import functools
import json
import pathlib
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors as _rdmd

from . import ad as _ad
from . import dummy as _dummy
from . import identify as _id
from . import predict_endpoints as _eps
from . import similarity as _sim
from .schema import Assessment

MODEL_DIR = pathlib.Path(__file__).resolve().parents[1] / "models"
#: 팀원이 보낸 산출물 두 개. **바이트 그대로** 둔다 — 다시 저장하거나
#: 다른 모양으로 감싸지 않는다. 모델이 갱신되면 이 두 파일만 갈아 끼운다.
MODEL_PATH = MODEL_DIR / "xgb_c023_train5631_model_v1.joblib"
PREP_PATH = MODEL_DIR / "xgb_c023_train5631_preprocess_v1.joblib"
SPEC_PATH = MODEL_DIR / "최종모델.json"

#: 모델 파이프라인이 Morgan 원재료로 받는 열 이름. 학습 때와 같아야 한다.
SMILES_COLUMN = "smiles_canonical"

#: 디스크립터 저장 자릿수. `prepared.parquet` 이 이 자리로 반올림되어 있다.
DECIMALS = 4


@dataclass(frozen=True)
class Screening:
    """EDC Overall 결과 · 모델이 실제로 답하는 하나의 질문."""

    probability: float
    threshold: float
    positive: bool
    grade: Optional[str]            # High · Medium · Low · 음성이면 None
    t_low: float
    t_high: float
    model_name: str


class ModelUnavailable(RuntimeError):
    """모델 파일이 없거나 열 수 없다. 호출부가 더미로 물러설 수 있게 한다."""


@functools.lru_cache(maxsize=1)
def spec() -> dict[str, Any]:
    """`최종모델.json` · 임계값과 학습 조건이 적혀 있다."""
    if not SPEC_PATH.exists():
        raise ModelUnavailable(f"모델 사양이 없습니다 · {SPEC_PATH}")
    return json.loads(SPEC_PATH.read_text(encoding="utf-8"))


@functools.lru_cache(maxsize=1)
def model() -> Any:
    """분류기 · 팀원이 저장한 XGBClassifier 를 그대로 돌려준다."""
    if not MODEL_PATH.exists():
        raise ModelUnavailable(f"모델 파일이 없습니다 · {MODEL_PATH}")
    import joblib

    try:
        return joblib.load(MODEL_PATH)
    except Exception as e:  # noqa: BLE001
        raise ModelUnavailable(f"모델을 열 수 없습니다 · {type(e).__name__}: {e}") from e


@functools.lru_cache(maxsize=1)
def prep() -> dict[str, Any]:
    """전처리 · 학습 때 fit 한 객체들이 담긴 사전.

    담긴 것 · `imputer_dense` `variance_dense` `imputer_morgan`
    `variance_morgan` `D12` `M150` `vocab_hashes` `feature_names`
    `morgan_radius`

    **여기 있는 것으로만 변환한다.** 같은 계산을 다시 짜지 않는다 —
    중앙값 하나만 달라도 학습 때와 다른 값이 모델에 들어간다.
    """
    if not PREP_PATH.exists():
        raise ModelUnavailable(f"전처리 파일이 없습니다 · {PREP_PATH}")
    import joblib

    try:
        return joblib.load(PREP_PATH)
    except Exception as e:  # noqa: BLE001
        raise ModelUnavailable(f"전처리를 열 수 없습니다 · {type(e).__name__}: {e}") from e


def morgan_bits(mol: Chem.Mol) -> np.ndarray:
    """Morgan 1,024칸 이진 벡터 · 학습 때 고른 어휘로 접는다.

    반지름 2 의 unfolded 해시를 뽑아 어휘에 있는 것만 해당 칸에 1 을
    세운다. 어휘 밖 부분구조는 버린다 — 그 비율이 적용범위 지표다.
    어휘는 전처리 파일 안의 `vocab_hashes` 순서가 곧 칸 번호다.
    """
    from rdkit.Chem import rdFingerprintGenerator

    pos = _vocab()
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=prep()["morgan_radius"])
    out = np.zeros((1, len(pos)), dtype=np.uint8)
    for h in gen.GetSparseCountFingerprint(mol).GetNonzeroElements():
        c = pos.get(int(h))
        if c is not None:
            out[0, c] = 1
    return out


@functools.lru_cache(maxsize=1)
def _vocab() -> dict[int, int]:
    """해시 → 칸 번호."""
    return {int(h): i for i, h in enumerate(prep()["vocab_hashes"])}


def transform(frame: pd.DataFrame, mol: Chem.Mol) -> np.ndarray:
    """모델 입력 한 줄 · 학습 때와 **같은 순서**로 태운다.

        밀집(D12+M150) → 중앙값 대치 → 분산 0 제거
        Morgan(1024)   → 중앙값 대치 → 분산 0 제거
        두 결과를 그 순서로 이어 붙인다

    순서를 바꾸면 모델이 다른 칸을 보게 된다. 에러는 나지 않고 확률만
    조용히 틀린다. (Modeling_10 Cell 10-4 와 같은 차례)
    """
    pr = prep()
    dense = frame[list(dense_columns())].to_numpy(dtype=float)
    d = pr["variance_dense"].transform(pr["imputer_dense"].transform(dense))
    m = pr["variance_morgan"].transform(pr["imputer_morgan"].transform(morgan_bits(mol)))
    return np.hstack([d, m])


def available() -> bool:
    """모델을 쓸 수 있는가. 화면이 「더미」 배너를 띄울지 정할 때 본다."""
    try:
        model()
        prep()
        spec()
        return True
    except ModelUnavailable:
        return False


@functools.lru_cache(maxsize=1)
def dense_columns() -> tuple[str, ...]:
    """모델이 요구하는 162개 밀집 열. **전처리 파일에서 직접 읽는다** —
    목록을 여기 적어 두면 모델을 바꿨을 때 어긋난다."""
    pr = prep()
    return tuple(list(pr["D12"]) + list(pr["M150"]))


def features(mol: Chem.Mol) -> pd.DataFrame:
    """분자 하나를 모델 입력 한 줄로 만든다.

    학습 때와 같은 값이 나오도록 위 주석의 1·2 를 지킨다. 결측은 채우지
    않는다 — 파이프라인의 `SimpleImputer(median)` 가 학습 때 본 중앙값으로
    메운다. 여기서 0 으로 채우면 그 중앙값이 무의미해진다.
    """
    from . import featurize as F

    desc, _ = F.compute_descriptors(mol)
    maccs = F.compute_maccs(mol)

    row: dict[str, Any] = {}
    for col in dense_columns():
        if col == "desc_Stereocenters":
            # XGB C023 이 학습한 정의 (Modeling_10 Cell 10-3). `featurize` 의
            # `_stereocenters` 도 `_stereocenters_incl_unassigned` 도 이
            # 값과 다르다 — 모델을 바꾸지 않는 한 바꾸지 말 것.
            #
            # RF 를 되살릴 때는 아래로 되돌린다.
            #   float(_rdmd.CalcNumAtomStereoCenters(Chem.AddHs(mol)))
            row[col] = float(len(Chem.FindMolChiralCenters(mol, includeUnassigned=True)))
        elif col.startswith("desc_"):
            v = desc.get(col)
            row[col] = np.nan if v is None or pd.isna(v) else round(float(v), DECIMALS)
        elif col.startswith("MACCS_"):
            row[col] = float(maccs[int(col.split("_")[1])])
        else:
            raise ModelUnavailable(f"알 수 없는 입력 열 · {col}")

    # Morgan 은 `transform()` 이 분자에서 직접 접으므로 이 표에는 밀집
    # 열만 담는다. SMILES 열은 되짚기·기록용으로만 남겨 둔다.
    row[SMILES_COLUMN] = Chem.MolToSmiles(mol)
    return pd.DataFrame([row])


# 양성 판정 임계값 · **유병률 기준** (지도교수 2026-10 미팅)
#
#   점수를 내림차순으로 세워 **실제 양성 개수만큼** 내려간 자리에서 자른다.
#   random OOF 5,631건 중 실제 양성 1,431건(25.41%) → 1,431번째 점수.
#
#       0.5523809790611267
#                  예측 양성 1,431 (25.41%) · Recall 0.5940 · Precision 0.5940
#                  F1 0.5940 · MCC 0.4557
#
#   **자리를 줄이지 않는다.** 반올림하면 바로 그 1,431번째 물질이
#   임계값 아래로 떨어져 예측 양성이 1,430건이 된다.
#
#   출처 · 팀원 결과 폴더의 XGB C023 / CFG007 random 5-fold OOF
#   (exhaustive_feature_combination/tuning_8_shortlist_random_v1/jobs/
#    RANDOM_C023_XGB_CFG007_F1~F5). 모델을 고른 **뒤에** 자르는 값이라
#   재튜닝이 아니다. 모델마다 점수 분포가 달라 RF 의 0.4363 을 그대로
#   쓰면 훨씬 많은 물질이 양성으로 넘어간다.
#
#   예측 양성 수 = 실제 양성 수 이므로 FP 와 FN 이 같아지고(591건),
#   그래서 Recall 과 Precision 이 수학적으로 일치한다.
#
# 이전 모델(RF_Seonha) 값 · 0.43625684590520364
#   예측 양성 1,431 · Recall 0.5870 · Precision 0.5870 · MCC 0.4463
#   같은 규칙·같은 5,631건이라 바로 비교된다. XGB 가 양성 10건을 더 잡는다.
THRESHOLD = 0.5523809790611267


def screen(mol: Chem.Mol) -> Screening:
    """EDC Overall 확률과 등급.

    등급과 양성 판정은 **서로 다른 질문**이라 기준이 다르다. 양성 판정이
    「EDC 후보인가」를 가르고, 등급은 그 **후보들 사이에서만** 순서를
    정한다. 그래서 음성에는 등급이 없다.

      양성 판정  확률 ≥ 0.5524          「EDC 후보인가」 · 유병률 기준
      등급       양성 중 상위 20% High   「먼저 볼 순서」 · `grade_bounds()`
                 상위 50% 까지 Medium
                 나머지 Low
                 음성은 None
    """
    s = spec()
    p = float(model().predict_proba(transform(features(mol), mol))[:, 1][0])
    t = THRESHOLD
    t_low, t_high = grade_bounds()
    return Screening(
        probability=p,
        threshold=t,
        positive=p >= t,
        # 등급은 양성에만 매긴다. 음성은 None — 「스크리닝 통과」다.
        grade=(None if p < t else
               "High" if p >= t_high else
               ("Medium" if p >= t_low else "Low")),
        t_low=t_low,
        t_high=t_high,
        # 「칸」은 RF 후보 명명 체계에서 쓰던 값이라 지금 모델에는 없다.
        # 사양에 남아 있으면 붙이고 없으면 조용히 뺀다.
        model_name=("EDC-Screen EDC Overall · "
                    f"{s['모델']} · {s['조합']}"
                    + (f" · 칸{s['칸']}" if s.get("칸") else "")),
    )


#: 등급 칸의 구성 · `grade_bounds()` 의 경계로 잘랐을 때 나오는 수치다.
#  화면이 이 값을 따로 들고 있지 않게 여기 한 곳에만 둔다 — 경계를
#  바꾸면 아래 표도 같이 고쳐야 한다.
GRADE_BANDS = [
    {"grade": "High", "n": 287, "shareOfPositive": 0.201,
     "observedRate": 0.920, "test1": 0.957},
    {"grade": "Medium", "n": 429, "shareOfPositive": 0.300,
     "observedRate": 0.634, "test1": 0.586},
    {"grade": "Low", "n": 715, "shareOfPositive": 0.500,
     "observedRate": 0.439, "test1": 0.423},
    {"grade": "등급 없음", "n": 4200, "shareOfPositive": None,
     "observedRate": 0.138, "test1": 0.152},
]


@functools.lru_cache(maxsize=1)
def grade_bounds() -> tuple[float, float]:
    """등급 경계 · XGB C023 의 random OOF 5,631 중 **양성 1,431건**에서 잡은 값.

    등급은 **양성으로 판정된 건에만** 매긴다. 음성 건에는 매기지 않는다 —
    음성 4,200건을 어떻게 쪼개도 칸의 실측 양성률이 0.275 를 넘지 못해
    등급으로 구분할 내용이 없다(가장 높은 칸 0.50~0.5524 의 251건).

    경계는 양성 안에서의 **백분위**다.

        t_high 0.866063  양성 중 상위 20% 자리
        t_low  0.73807   양성 중 상위 50% 자리

                건수    양성 중   구간 실측 양성률   Test1
        High     287     20.1%        0.920         0.957
        Medium   429     30.0%        0.634         0.586
        Low      715     50.0%        0.439         0.423
        등급 없음  4,200   —            0.138         0.152

    구간 실측 양성률은 **그 칸에 든 물질 중 Tox21 실측 라벨이 양성인
    비율**이다. 모델 점수가 아니라 정답지로 센 값이고, 경계를 정할 때만
    쓴다 — 운영에서는 점수가 어느 칸에 떨어지는지만 본다. Test1 1,126건은
    경계를 정할 때 쓰지 않았고 검증에만 썼다.

    **백분위로 잡은 이유** · 검토 물량에 맞춰 옮길 수 있는 형태로 둔다.
    켐토피아의 월 검토 가능 물량을 받으면 상위 비율만 고치면 된다.
    2026-11-16 미팅 전 임시값이다.

    이전 값 · 0.1979100555181503 / THRESHOLD(0.5523809790611267)
        t_low 는 전체 양성의 90% 가 잡히는 자리, t_high 는 양성 판정
        임계값과 같은 값이었다. 그 결과 Medium 2,479건(실측 양성률
        0.176) · Low 1,721건(0.084) 이 둘 다 음성 구간에 들어가고,
        검토할 양성 1,431건은 전부 High 한 칸에 묶여 순서가 나오지
        않았다. 「놓치지 않기」는 양성 판정 임계값이 이미 담당하므로
        등급은 그 위에서 순서를 정하는 데만 쓴다.
    이전 모델(RF) 값 · 0.1688 / 0.4362568
    """
    return 0.73807, 0.866063


def grade_from_nr(n_active: int) -> str:
    """NR 5종 중 양성 개수로 등급을 매긴다.

        3개 이상  High
        2개       Medium
        1개 이하  Low

    입력이 되는 양성 개수는 `predict_endpoints` 의 7종 모델이 각자의
    유병률 기준 임계값으로 판정한 결과다. 7종이 갖춰지지 않았을 때만
    `dummy.endpoint_predictions` 의 자리표시가 들어오고, 그때는
    `endpoints_dummy` 가 True 로 서서 화면이 경고를 띄운다.

    이전에는 EDC Overall 확률을 t_low(0.1686) · t_high(0.3511) 로 잘라
    등급을 냈다. 그 경계값은 `grade_bounds()` 에 남겨 두었다 — 화면이
    아직 그 값을 함께 보여 주기 때문이다.
    """
    if n_active >= 3:
        return "High"
    if n_active >= 2:
        return "Medium"
    return "Low"


def make_assessment(query: str, input_type: str = "smiles", lookup: bool = False,
                    force_withheld: bool = False, ident=None) -> Assessment:
    """실제 모델로 판정한다. 모양은 `make_dummy_assessment` 와 같다.

    endpoint 7종은 `predict_endpoints` 의 모델이 낸다. 7종이 갖춰지지
    않았을 때만 더미 휴리스틱으로 물러서고 `endpoints_dummy=True` 를 달아
    화면·보고서가 그 구간만 경고하게 한다. 종합 확률·등급·적용범위·
    유사물질은 모두 실제 계산이다.
    """
    if ident is None:
        ident = _id.identify(query, input_type=input_type, lookup=lookup)
    if not ident.ok:
        raise ValueError(ident.error)
    mol = ident.mol

    sc = screen(mol)

    # endpoint 7종 · 모델이 갖춰져 있으면 실제 확률, 아니면 더미 자리표시.
    eps_real = _eps.available()
    eps = (_eps.predictions(mol) if eps_real
           else _dummy.endpoint_predictions(mol, ident.smiles))

    feats = _dummy.feature_dict(mol)
    ad = _ad.judge(mol, features=feats)
    if force_withheld:
        ad.descriptor_range_ok = False
        ad.out_of_range = ad.out_of_range or ["desc_logP", "desc_TPSA"]
        ad.max_similarity = 0.31

    analogs = _sim.top_analogs(mol, endpoint="EDC_overall", top_n=5)
    hit = _sim.lookup_training(mol)

    n_act = sum(1 for e in eps if not e.is_lbd and e.label == "Active")
    lbd_act = any(e.is_lbd and e.label == "Active" for e in eps)

    unc = _sim.build_uncertainty(
        analogs,
        predicted_label="Active" if sc.positive else "Inactive",
        # random OOF 5,631건 · 임계값 0.552381 에서의 실측치.
        # QPRF 3.4 (2) 문장에 그대로 들어가므로 모델을 바꾸면 같이 바꾼다.
        endpoint_recall=0.5940,
        endpoint_auprc=0.6472,
        split_used="random 5-fold OOF",
        in_training_set=hit is not None,
        training_actual_label=(hit["labels"].get("EDC_overall") if hit else None),
        risk_flag_consistent=(n_act > 0) == lbd_act,
        unassigned_stereocenter=_id.has_unassigned_stereocenter(mol),
    )

    withheld = not ad.within
    return Assessment(
        identity=ident,
        overall_label="Active" if sc.positive else "Inactive",
        overall_probability=round(sc.probability, 4),
        endpoints=eps, ad=ad, analogs=analogs, uncertainty=unc,
        grade=None if withheld else sc.grade,
        withheld=withheld,
        t_low=sc.t_low, t_high=sc.t_high,
        overall_model_name=sc.model_name,
        qmrf_id="EDC-Screen-QMRF-v1.0",
        is_dummy=False,
        endpoints_dummy=not eps_real,
    )


def status() -> dict[str, Any]:
    """모델 정보 화면이 읽는 요약. 모델이 없으면 그 사실을 그대로 돌려준다."""
    if not available():
        return {"ready": False, "reason": f"{MODEL_PATH.name} 을 찾을 수 없습니다."}
    s = spec()
    t_low, t_high = grade_bounds()
    return {
        "ready": True,
        "model": s["모델"],
        "combo": s["조합"],
        "dim": s["명목차원"],
        "settings": s["설정"],
        "threshold": THRESHOLD,
        "thresholdBasis": "실제 양성 비율 25.41% 지점",
        "tLow": t_low,
        "tHigh": t_high,
        "gradeBands": GRADE_BANDS,
        "trainedOn": s["학습"]["n"],
        "positives": s["학습"]["양성"],
        "builtAt": s["만든_시각"],
        "endpointsDummy": not _eps.available(),
        # endpoint 7종은 각자 다른 조합·설정·임계값을 쓴다. 한 줄로 요약할 수
        # 없으므로 모델 정보 화면이 읽을 표를 그대로 넘긴다.
        "endpointModels": _eps.status(),
        # 모델이 **실제로 쓰는** 열. 후보 목록이 아니다 — 화면이 고르기
        # 전의 후보 공간을 모델 문서인 양 보여 주지 않게 여기서 못 박는다.
        "features": _feature_summary(),
    }


def _feature_summary() -> dict[str, Any]:
    """조합 `D12_F0_M150_MorF1024` 를 열 목록에서 직접 센다."""
    cols = dense_columns()
    desc = [c for c in cols if c.startswith("desc_")]
    maccs = sorted(int(c.split("_")[1]) for c in cols if c.startswith("MACCS_"))
    flags = [c for c in cols if not c.startswith(("desc_", "MACCS_"))]
    n_mor = int(model().n_features_in_) - len(cols)
    excluded = sorted(set(range(167)) - set(maccs))
    return {
        "descriptors": desc,
        "maccsUsed": len(maccs),
        "maccsExcluded": excluded,
        "maccsBits": _maccs_top(maccs, n=None),
        "flags": flags,
        "morgan": n_mor,
        "total": int(model().n_features_in_),
    }


@functools.lru_cache(maxsize=1)
def _maccs_train_counts() -> tuple[int, ...]:
    """학습셋에서 각 MACCS 비트가 1 인 분자 수.

    `maccs_matrix.npz` 는 적용범위 판정이 쓰려고 만들어 둔 학습셋 행렬이다
    (Train 5,631 · packbits). 여기서는 열 합만 꺼내 쓴다.
    """
    import numpy as np
    path = MODEL_DIR / "maccs_matrix.npz"
    if not path.exists():
        return ()
    d = np.load(path, allow_pickle=True)
    n_bits = int(d["n_bits"][0])
    m = np.unpackbits(d["maccs"], axis=1)[:, :n_bits]
    return tuple(int(v) for v in m.sum(axis=0))


@functools.lru_cache(maxsize=1)
def _maccs_labels() -> dict[int, str]:
    """비트별 설명. RDKit MACCS 정의의 **주석**을 그대로 읽는다.

    `C=O` · `6M Ring` · `A!CH2!A` 같은 MACCS 축약표기다. 우리가 번역해
    적으면 지어낸 말이 되므로 원문을 그대로 쓴다.

    정규식으로 블록을 떼지 않고 줄 단위로 읽는다 — 줄바꿈 escape 가
    섞이면 읽기 어려워진다.
    """
    import inspect
    import re
    from rdkit.Chem import MACCSkeys as _mk

    src = inspect.getsource(_mk)
    idx = src.find("smartsPatts")
    if idx < 0:
        return {}
    row = re.compile(r"\s*(\d+):\s*\(.*?\),\s*#\s*(.+)$")
    out: dict[int, str] = {}
    for line in src[idx:].splitlines()[1:]:
        if line.startswith("}"):
            break
        m = row.match(line)
        if m:
            out[int(m.group(1))] = m.group(2).strip()
    return out

@functools.lru_cache(maxsize=1)
def _maccs_labels_ko() -> dict[str, str]:
    """비트 설명의 한글 번역. `models/maccs_ko.json` 에 있다.

    RDKit 주석은 MACCS 축약표기(`QCH2A` · `A!A$A!A`)라 그대로는 안 읽힌다.
    규칙으로 풀 수 있는 것만 옮겨 두었고, 없으면 원문을 쓴다.
    """
    import json
    path = MODEL_DIR / "maccs_ko.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


@functools.lru_cache(maxsize=1)
def _maccs_train_n() -> int:
    """위 행렬의 분자 수."""
    import numpy as np
    path = MODEL_DIR / "maccs_matrix.npz"
    if not path.exists():
        return 0
    return int(np.load(path, allow_pickle=True)["maccs"].shape[0])


def _maccs_top(bits: list[int], n: int | None = 12) -> list[dict[str, Any]]:
    """**쓰는** 비트 전부. 학습셋에서 자주 켜지는 순서로 준다 (n 이 있으면 그만큼).

    이 모델이 실제로 보는 부분구조가 무엇인지 보여 주는 자리다.
    제외한 비트를 늘어놓는 것은 안 쓰는 것을 설명하는 셈이라 뺐다.
    SMARTS 는 RDKit 이 가진 MACCS 정의 그대로다.
    """
    from rdkit.Chem import MACCSkeys as _mk

    labels = _maccs_labels()
    labels_ko = _maccs_labels_ko()
    counts = _maccs_train_counts()
    total = _maccs_train_n()

    rows = []
    for b in bits:
        pat = _mk.smartsPatts.get(b)
        smarts = pat[0] if pat else None
        if smarts == "?":          # RDKit 이 구현하지 않은 자리
            smarts = None
        c = counts[b] if b < len(counts) else 0
        rows.append({
            "bit": b,
            "label": labels_ko.get(str(b)) or labels.get(b),
            "smarts": smarts,
            "nActive": c,
            "ratio": round(c / total, 4) if total else None,
        })
    rows.sort(key=lambda r: -r["nActive"])
    return rows if n is None else rows[:n]
