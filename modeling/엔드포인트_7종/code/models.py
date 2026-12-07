"""모델 생성과 평가. 오버럴 `make_tuning_model` · `evaluate_tuning_predictions`
를 그대로 옮긴 것이다. 설정을 바꿀 곳은 `spec.BASELINE_PARAMS` 뿐이다.

xgboost 는 **쓸 때만** import 한다. 머신 B 는 XGB 를 돌리지 않으므로
numpy · pandas · scikit-learn 만으로 이 모듈이 돌아간다.
"""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

import spec as S

#: 표준화를 거치는 모델. 오버럴과 같다.
SCALED = {"LR", "SVM"}


def make_model(name: str, y_train, params: dict | None = None,
               n_jobs: int = 1):
    """모델 하나. 불균형 처리와 random_state 는 고정이다.

    `n_jobs` 는 **수치에 영향을 주지 않는 범위에서만** 바꾼다. RF 는 나무를
    독립적으로 심어 n_jobs 에 결과가 좌우되지 않는다. XGB `hist` 는 스레드 수가
    바뀌면 합산 순서가 바뀔 수 있으므로 한 머신에서 같은 값으로만 돌린다.
    """
    y = np.asarray(y_train, dtype=int)
    assert set(np.unique(y)) == {0, 1}, "학습부에 두 클래스가 다 있어야 한다"
    neg, pos = int((y == 0).sum()), int((y == 1).sum())

    base = dict(S.BASELINE_PARAMS[name])
    base.update(params or {})

    if name == "LR":
        model = LogisticRegression(random_state=S.SEED, **base)
    elif name == "RF":
        model = RandomForestClassifier(random_state=S.SEED, n_jobs=n_jobs,
                                       **base)
    elif name == "SVM":
        model = SVC(random_state=S.SEED, **base)
    elif name == "XGB":
        from xgboost import XGBClassifier
        model = XGBClassifier(random_state=S.SEED, n_jobs=n_jobs,
                              scale_pos_weight=neg / pos, **base)
    else:
        raise ValueError(f"모르는 모델 · {name}")

    p = model.get_params()
    assert p["random_state"] == S.SEED
    if name in ("LR", "RF", "SVM"):
        assert p["class_weight"] == "balanced"
    if name == "SVM":
        assert p["probability"] is True and p["kernel"] == "rbf"
    if name == "XGB":
        assert np.isclose(p["scale_pos_weight"], neg / pos)
    return model


def make_pipeline(name: str, y_train, params: dict | None = None,
                  n_jobs: int = 1) -> Pipeline:
    """전처리 + 모델. 전처리가 전부 Pipeline 안에 있어 fold 학습부만 본다."""
    steps = [("impute", SimpleImputer(strategy="median")),
             ("variance", VarianceThreshold(threshold=0.0))]
    if name in SCALED:
        steps.append(("scale", StandardScaler()))
    steps.append(("model", make_model(name, y_train, params, n_jobs)))
    return Pipeline(steps)


def evaluate(y_true, y_score) -> dict[str, float]:
    """AUPRC·AUROC 는 확률 기반 · precision/recall/F1 은 임계 0.5."""
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(y_score, dtype=float)
    assert y.shape == s.shape
    assert set(np.unique(y)) == {0, 1}
    assert np.isfinite(s).all() and ((s >= 0) & (s <= 1)).all()
    pred = (s >= S.DECISION_THRESHOLD).astype(int)
    return {
        "auprc": float(average_precision_score(y, s)),
        "auroc": float(roc_auc_score(y, s)),
        "precision_05": float(precision_score(y, pred, zero_division=0)),
        "recall_05": float(recall_score(y, pred, zero_division=0)),
        "f1_05": float(f1_score(y, pred, zero_division=0)),
    }
