"""세 후보의 **전체 정의**. 설정을 바꿀 곳은 여기 한 군데뿐이다.

출처
  ① 박선하 RF        `박선하_RF_모델스펙.pdf`
  ② 윤민경 XGB       `3모델비교규칙정리.pdf` §1 「대표 후보 · XGB」
  ③ 켐토피아 재현     `3모델비교규칙정리.pdf` §1 「켐토피아 재현 후보」

규율 (안내 §5)
  이미 확정한 Feature 와 Hyperparameter 를 **이번에 바꾸지 않는다.**
  맞추는 것은 데이터뿐이다. 이 파일을 고치는 것은 조건을 바꾸는 것이므로,
  고칠 일이 생기면 먼저 윤민경 님과 합의한다.

누수 방지
  중앙값 · Morgan 어휘 · VarianceThreshold 는 전부 `Pipeline` 안에 있다.
  sklearn 이 `fit` 을 학습부에만 부르므로 Validation 에는 `transform` 만 간다.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

import common as C
from fingerprint import MorganFolder


# ══════════════════════════════════════════════════════════════════
#  1부 · XGB 래퍼 — scale_pos_weight 를 자동으로 둘지 고정할지
# ══════════════════════════════════════════════════════════════════

class XGB(BaseEstimator, ClassifierMixin):
    """`scale_pos_weight` 를 **fit 시점에** 정하는 얇은 래퍼.

    왜 필요한가 · 두 XGB 후보의 불균형 처리가 다르다.
      ② 윤민경   해당 fit 의 음성/양성 비율 (자동)
      ③ 켐토피아  3.14 고정 (회사 보고값)
    자동 쪽을 바깥에서 계산해 넘기는 구조면 넘기는 것을 잊었을 때 조용히
    1.0 이 된다. 여기서 `y` 로 직접 계산하므로 잊을 수가 없다.

    인자 · spw · None 이면 자동 · 숫자면 그 값으로 고정
    주의 · sklearn 의 get_params/clone 은 __init__ 서명을 읽는다.
           **params 로 받으면 clone 때 설정이 사라진다 — 전부 적어 둔다.
    """

    def __init__(self, n_estimators=500, max_depth=6, learning_rate=0.01,
                 min_child_weight=1, subsample=0.8, colsample_bytree=0.8,
                 reg_lambda=1.0, reg_alpha=0.0,
                 objective="binary:logistic", eval_metric="logloss",
                 tree_method="hist", random_state=C.SEED, n_jobs=1,
                 spw=None):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.min_child_weight = min_child_weight
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.reg_lambda = reg_lambda
        self.reg_alpha = reg_alpha
        self.objective = objective
        self.eval_metric = eval_metric
        self.tree_method = tree_method
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.spw = spw

    def fit(self, X, y, **fit_params):
        y = np.asarray(y)
        pos = int((y == 1).sum())
        neg = len(y) - pos
        self.scale_pos_weight_ = (float(self.spw) if self.spw is not None
                                  else (float(neg / pos) if pos else 1.0))
        self.model_ = XGBClassifier(
            n_estimators=self.n_estimators, max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            min_child_weight=self.min_child_weight,
            subsample=self.subsample, colsample_bytree=self.colsample_bytree,
            reg_lambda=self.reg_lambda, reg_alpha=self.reg_alpha,
            objective=self.objective, eval_metric=self.eval_metric,
            tree_method=self.tree_method, random_state=self.random_state,
            n_jobs=self.n_jobs, scale_pos_weight=self.scale_pos_weight_)
        self.model_.fit(X, y, **fit_params)
        self.classes_ = self.model_.classes_
        return self

    def predict_proba(self, X):
        return self.model_.predict_proba(X)

    def predict(self, X):
        return self.model_.predict(X)


# ══════════════════════════════════════════════════════════════════
#  2부 · 후보 정의
# ══════════════════════════════════════════════════════════════════

@dataclass(frozen=True)
class Candidate:
    id: str
    owner: str
    algo: str                       # 'rf' | 'xgb'
    dense: list[str]                # 밀집 열 (순서가 결과를 바꾼다)
    morgan: dict | None             # None 이면 Morgan 안 씀
    params: dict = field(default_factory=dict)
    note: str = ""

    @property
    def nominal_dim(self) -> int:
        return len(self.dense) + (self.morgan["n_bits"] if self.morgan else 0)


MOR = {"mode": "frequency", "n_bits": 1024, "radius": 2}

CANDIDATES: dict[str, Candidate] = {
    "PSH_RF": Candidate(
        id="PSH_RF_D12_F0_M150_MorF1024",
        owner="박선하",
        algo="rf",
        dense=C.DESC12 + C.MACCS150,            # 12 + 150 = 162
        morgan=MOR,                              # + 1,024 = 1,186
        params=dict(n_estimators=300, max_depth=None, min_samples_leaf=2,
                    max_features="sqrt", class_weight="balanced",
                    random_state=C.SEED, n_jobs=1),
        note="Morgan 2048 을 빈도 기준 1,024 로 접어 충돌 0",
    ),
    "YMK_XGB": Candidate(
        id="YMK_XGB_D12_F0_M150_MorF1024",
        owner="윤민경",
        algo="xgb",
        dense=C.DESC12 + C.MACCS150,            # ①과 동일
        morgan=MOR,
        params=dict(n_estimators=300, max_depth=6, learning_rate=0.03,
                    min_child_weight=1, subsample=0.8, colsample_bytree=0.8,
                    reg_lambda=1.0, reg_alpha=0.0,
                    objective="binary:logistic", eval_metric="logloss",
                    tree_method="hist", random_state=C.SEED, n_jobs=1,
                    spw=None),                   # 자동 — 해당 fit 의 음성/양성
        note="피처는 ①과 같다. 차이는 알고리즘뿐",
    ),
    "CHEMTOPIA_XGB": Candidate(
        id="CHEMTOPIA_XGB_192",
        owner="켐토피아 재현",
        algo="xgb",
        dense=C.DESC18 + C.FLAG7 + C.MACCS167,  # 18 + 7 + 167 = 192
        morgan=None,                             # Morgan 제외
        params=dict(n_estimators=500, max_depth=6, learning_rate=0.01,
                    min_child_weight=1, subsample=0.8, colsample_bytree=0.8,
                    reg_lambda=1.0, reg_alpha=0.0,
                    objective="binary:logistic", eval_metric="logloss",
                    tree_method="hist", random_state=C.SEED, n_jobs=1,
                    spw=3.14),                   # 고정 — 회사 보고값
        note="보고서에 없는 항목은 [재현값] · 회사 원설정 주장 아님",
    ),
}

ORDER = ["PSH_RF", "YMK_XGB", "CHEMTOPIA_XGB"]


# ══════════════════════════════════════════════════════════════════
#  3부 · 파이프라인 조립
# ══════════════════════════════════════════════════════════════════

#: 분산 0 인 열을 Sub-train 기준으로 떨어뜨릴지.
#:
#: **True 가 안내와 맞는다** · 규칙정리 §1 이 ①② 에 「결측·필터도 학습측
#: Fit」, ③ 에 「같은 학습측 전처리 원칙 적용」 이라고 적고 있다. 그 '필터'가
#: 이것이다.
#: 다만 ③ 은 걸면 MACCS 상수 5개가 빠져 **192 → 187** 로 보고된다.
#: 켐토피아 원본은 192 그대로였다. XGB 는 상수 열을 분기에 쓰지 않으므로
#: 점수는 같고 **보고하는 차원만** 달라진다. 끄고 돌려 볼 수 있게 스위치로 둔다.
DROP_CONSTANT = True


def make_pipeline(c: Candidate, drop_constant: bool = DROP_CONSTANT) -> Pipeline:
    """후보 하나의 전처리 + 모델.

    밀집 가지 · SimpleImputer(median) → [VarianceThreshold(0)]
    Morgan 가지 · MorganFolder(frequency, 1024) → [VarianceThreshold(0)]
    스케일링 · 없다. RF · XGB 는 쓰지 않는다.

    열 순서 · [dense 그대로] ++ [MorganFreq_0 … 1023].
             RF 는 분기마다 열 인덱스로 추출하므로 **순서가 결과를 바꾼다.**
    """
    def tail():
        return [("vt", VarianceThreshold(0.0))] if drop_constant else []

    parts = [("num",
              Pipeline([("imp", SimpleImputer(strategy="median"))] + tail()),
              c.dense)]
    if c.morgan is not None:
        parts.append(("mor",
                      Pipeline([("fp", MorganFolder(**c.morgan))] + tail()),
                      C.SMILES))

    pre = ColumnTransformer(parts, remainder="drop", sparse_threshold=0.0)
    model = (RandomForestClassifier(**c.params) if c.algo == "rf"
             else XGB(**c.params))
    return Pipeline([("pre", pre), ("model", model)])


def feature_frame(df, c: Candidate):
    """후보가 쓰는 열만 남긴 표. Morgan 후보면 SMILES 를 끼워 보낸다.

    주의 · SMILES 는 피처가 아니라 원재료다. ColumnTransformer 의 'mor'
           가지가 받아서 1,024열로 바꾼다.
    """
    cols = list(c.dense) + ([C.SMILES] if c.morgan is not None else [])
    return df[cols]
