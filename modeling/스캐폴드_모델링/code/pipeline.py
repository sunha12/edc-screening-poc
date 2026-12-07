"""조합 + 모델 → 바로 `fit` 할 수 있는 Pipeline 하나. A·B 공용 · 가이드 준거.

이 모듈이 하는 일 — **조립뿐이다**
  ① 가이드 7절이 지정한 모델 4종을 그 설정 그대로 만든다
  ② 전처리를 조립한다 (결측 대치 · 분산 필터 · 스케일링 · Morgan 생성)
  ③ 둘을 붙여 `Pipeline` 을 돌려준다

이 모듈이 하지 않는 일
  · fold 를 돌지 않는다 — 실행 루프는 `run_phase1.py` · `run_phase2.py`
  · 지표를 계산하지 않는다 — `evaluate.py`
  · 전략을 가리지 않는다 — A 든 B 든 `xy()` 가 준 (X, mor) 만 받는다

누출을 막는 장치는 **전부 Pipeline 안에** 있다. 그래서 `fit` 이 학습부에만 닿는다.
  · 중앙값 대치    SimpleImputer   … fold 학습부의 중앙값만 쓴다
  · 분산 필터      VarianceThreshold
  · 표준화         StandardScaler  … LR·SVM 만
  · Morgan 어휘    MorganFolder    … fold 학습부의 상위 N개 해시만 쓴다
  · 불균형 가중    XGBBalanced     … fold 학습부 라벨로 scale_pos_weight 계산

사용
  python code/pipeline.py                      조립 점검
  X, y, mor = B.xy(tr, "B7")
  pipe = make_pipeline("rf", X, mor)
  pipe.fit(X.loc[fit_idx], y.loc[fit_idx])
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

import common as C
from fingerprint import MorganFolder

# ══════════════════════════════════════════════════════════════════
#  1부 · 상수 — 가이드 7절 그대로. 탐색하지 않는다.
# ══════════════════════════════════════════════════════════════════

#: 스케일링이 필요한 모델. 트리 계열은 분할 기준이 순서라서 스케일이 의미 없다.
#: 가이드 · 「LR / SVM 만 StandardScaler 사용; RF / XGB 는 scaling 없음」
NEEDS_SCALING = {"lr", "svm"}

MODEL_PARAMS = {
    "lr":  dict(C=1.0, class_weight="balanced", max_iter=2000, random_state=C.SEED),
    "rf":  dict(n_estimators=500, class_weight="balanced",
                random_state=C.SEED, n_jobs=-1),
    "xgb": dict(n_estimators=500, learning_rate=0.05, max_depth=6, subsample=0.8,
                colsample_bytree=0.8, eval_metric="logloss",
                random_state=C.SEED, n_jobs=-1),
    #: cache_size 는 커널 캐시(MB)다 — **결과에 영향이 없고 속도만 바뀐다.**
    #: 기본 200 은 5,631×4,505 커널에 작아 캐시 미스가 난다.
    "svm": dict(C=1.0, gamma="scale", class_weight="balanced",
                probability=True, random_state=C.SEED, cache_size=1000),
}

MODELS = list(MODEL_PARAMS)


# ══════════════════════════════════════════════════════════════════
#  2부 · XGBBalanced — scale_pos_weight 를 fit 안에서 계산
# ══════════════════════════════════════════════════════════════════

class XGBBalanced(BaseEstimator, ClassifierMixin):
    """XGBoost 에 `scale_pos_weight` 를 **fit 시점에** 넣는 얇은 래퍼.

    역할 · 가이드 · 「scale_pos_weight = n_negative / n_positive,
           **반드시 각 training fold 에서만 계산**」
           바깥에서 계산해 넘기는 구조면 넘기는 것을 잊었을 때 조용히 1.0 이 된다.
           여기서 `y` 로 직접 계산하므로 잊을 수가 없다.
    주의 · `Pipeline` 안에 있으면 sklearn 이 학습부로만 `fit` 을 부르므로,
           가중치도 자동으로 그 fold 의 값이 된다.
    """

    def __init__(self, n_estimators=500, learning_rate=0.05, max_depth=6,
                 subsample=0.8, colsample_bytree=0.8, eval_metric="logloss",
                 random_state=C.SEED, n_jobs=-1,
                 reg_lambda=1, min_child_weight=1):
        # sklearn 의 get_params/clone 은 __init__ 서명을 읽는다.
        # **params 로 받으면 get_params() 가 비어 clone 때 설정이 전부 사라진다.
        # 튜닝에서 바꾸는 값도 **여기 적혀 있어야** 받아들여진다 —
        # 기본값은 XGBClassifier 기본과 같게 두어 가이드 칸의 거동이 바뀌지 않는다.
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.eval_metric = eval_metric
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.reg_lambda = reg_lambda
        self.min_child_weight = min_child_weight

    def fit(self, X, y, **fit_params):
        y = np.asarray(y)
        pos = int((y == 1).sum())
        neg = len(y) - pos
        self.scale_pos_weight_ = float(neg / pos) if pos else 1.0

        from xgboost import XGBClassifier
        self.model_ = XGBClassifier(scale_pos_weight=self.scale_pos_weight_,
                                    **self.get_params())
        self.model_.fit(X, y, **fit_params)
        self.classes_ = self.model_.classes_
        return self

    def predict(self, X):
        return self.model_.predict(X)

    def predict_proba(self, X):
        return self.model_.predict_proba(X)


# ══════════════════════════════════════════════════════════════════
#  3부 · 모델 만들기
# ══════════════════════════════════════════════════════════════════

def make_model(name: str, params: dict | None = None):
    """모델 하나를 만든다. 기본은 가이드 설정 그대로.

    역할 · 설정을 코드 한 곳에만 둔다. 어디서도 값을 바꿔 쓰지 않는다.
    인자 · name   · 'lr' | 'rf' | 'xgb' | 'svm'
           params · **전체** 설정을 주면 그것으로 만든다 (튜닝용).
                    비우면 `MODEL_PARAMS[name]`. 일부만 덮어쓰는 방식이 아니라
                    통째로 바꾼다 — 반쯤 섞인 설정이 조용히 생기지 않도록.
    """
    p = dict(MODEL_PARAMS[name] if params is None else params)
    if name == "lr":
        return LogisticRegression(**p)
    if name == "rf":
        return RandomForestClassifier(**p)
    if name == "svm":
        return SVC(**p)
    if name == "xgb":
        return XGBBalanced(**p)
    raise ValueError(f"모르는 모델 · {name!r} (가능 · {MODELS})")


# ══════════════════════════════════════════════════════════════════
#  4부 · 전처리 조립
# ══════════════════════════════════════════════════════════════════

def make_preprocessor(dense_cols: list[str], mor: dict | None = None,
                      scale: bool = False) -> ColumnTransformer:
    """숫자 열과 SMILES 열을 서로 다르게 처리해 한 행렬로 합친다.

        dense_cols  →  SimpleImputer(median) → VarianceThreshold(0) → [StandardScaler]
        SMILES      →  MorganFolder(**mor)   → VarianceThreshold(0) → [StandardScaler]

    인자 · dense_cols · 표에 있는 피처 열
           mor        · MorganFolder 설정 dict. None 이면 Morgan 갈래를 만들지 않는다
           scale      · LR·SVM 이면 True
    주의 · 대치를 분산 필터보다 먼저 한다 — NaN 위에서는 분산을 계산할 수 없다.
           Morgan 쪽에 대치가 없는 이유는 출력이 0/1 이라 결측이 없기 때문이다.
           Morgan 쪽에도 분산 필터를 거는 이유는 modulo 에서 학습부 전 구간 0 인
           열이 생길 수 있어서다(A-Mor2 4,096 은 검증부에서 616열이 0 이었다).
           **이진 열도 표준화된다** — 가이드가 「LR / SVM 만 StandardScaler」라고만
           하고 열을 가리지 않았으므로 문구대로 따른다.
    """
    def tail():
        steps = [("var", VarianceThreshold(threshold=0.0))]
        if scale:
            steps.append(("sc", StandardScaler()))
        return steps

    parts = [("num", Pipeline([("imp", SimpleImputer(strategy="median"))] + tail()),
              dense_cols)]
    if mor is not None:
        parts.append(("mor", Pipeline([("fp", MorganFolder(**mor))] + tail()),
                      C.SMILES))

    return ColumnTransformer(parts, remainder="drop", sparse_threshold=0.0)


# ══════════════════════════════════════════════════════════════════
#  5부 · 둘을 붙인다
# ══════════════════════════════════════════════════════════════════

def make_pipeline(model: str, X: pd.DataFrame, mor: dict | None = None,
                  params: dict | None = None) -> Pipeline:
    """조합 + 모델 → 바로 `fit` 할 수 있는 Pipeline.

    역할 · 이 함수 하나로 A1~A8 · B1~B8 × 모델 4종 × Morgan 후보가 전부 나온다.
    인자 · model · 'lr' | 'rf' | 'xgb' | 'svm'
           X     · `xy()` 또는 `phase1_xy()` 가 준 프레임. 열 목록을 여기서 읽는다
           mor   · 같이 받은 Morgan 설정 (없으면 None)
           params · 모델 설정 전량 (튜닝용). 비우면 가이드 설정
    주의 · 밀집 열은 `X.columns` 에서 SMILES 를 뺀 나머지로 잡는다.
           호출부가 열 목록을 따로 들고 다닐 필요가 없다.
    """
    dense_cols = [c for c in X.columns if c != C.SMILES]
    if mor is not None and C.SMILES not in X.columns:
        raise ValueError(f"Morgan 설정을 받았는데 X 에 {C.SMILES} 열이 없다")
    if mor is None and C.SMILES in X.columns:
        raise ValueError(f"X 에 {C.SMILES} 가 있는데 Morgan 설정이 없다")

    return Pipeline([
        ("pre", make_preprocessor(dense_cols, mor, scale=model in NEEDS_SCALING)),
        ("model", make_model(model, params)),
    ])


# ══════════════════════════════════════════════════════════════════
#  6부 · 조립 점검 — python code/pipeline.py 로 실행
# ══════════════════════════════════════════════════════════════════

#: 설계서 명목 차원. 실제는 VarianceThreshold 가 학습부 상수열을 떨어뜨려
#: fold 마다 몇 개 적을 수 있다 — 가이드가 지정한 전처리라 정상이다.
#: **Phase 1 선정 기준**이다 — A 는 A-M2(150) · A-Mor1(2048), B 는 B-Mor1(1024).
#: 선정 전 A-M1(159) 기준으로 적어 두면 차이가 상수열 제거로 잘못 보고된다.
NOMINAL = {
    "A1": 12, "A2": 19, "A3": 162, "A4": 2060,          # D 12 + M 150 + Mor 2048
    "A5": 169, "A6": 2067, "A7": 2210, "A8": 2217,
    "B1": 185, "B2": 192, "B3": 341, "B4": 1209,        # D 185 + M 156 + Mor 1024
    "B5": 348, "B6": 1216, "B7": 1365, "B8": 1372,
}


def _check_strategy(mod, label: str, df, fit_idx, val_idx) -> None:
    """한 전략의 8개 조합을 변환해 차원과 일관성을 확인한다."""
    print(f"\n[{label}] 8개 조합")
    print(f"  {'':<4}{'X 열':>7}{'변환 후':>9}{'명목':>8}{'차':>5}   사유")
    for combo in mod.COMBOS:
        X, y, mor = mod.xy(df, combo)
        pipe_cols = make_preprocessor(
            [c for c in X.columns if c != C.SMILES], mor,
            scale=False).fit_transform(X.loc[fit_idx], y.loc[fit_idx])
        n_rf = pipe_cols.shape[1]

        # 스케일링이 차원을 바꾸면 안 된다
        n_lr = make_preprocessor(
            [c for c in X.columns if c != C.SMILES], mor,
            scale=True).fit_transform(X.loc[fit_idx], y.loc[fit_idx]).shape[1]
        assert n_lr == n_rf, f"{combo} · rf {n_rf} vs lr {n_lr}"

        # 학습부와 검증부의 열 수가 같아야 한다
        pre = make_preprocessor([c for c in X.columns if c != C.SMILES], mor)
        pre.fit(X.loc[fit_idx], y.loc[fit_idx])
        assert pre.transform(X.loc[val_idx]).shape[1] == n_rf, f"{combo} · 검증부 열 수 불일치"

        gap = NOMINAL[combo] - n_rf
        why = "" if gap == 0 else f"학습부 상수열 {gap}개 제거"
        print(f"  {combo:<4}{X.shape[1]:>7,}{n_rf:>9,}{NOMINAL[combo]:>8,}{-gap:>5}   {why}")


def _check_phase1(mod, label: str, df, fit_idx, val_idx) -> None:
    """Phase 1 후보가 같은 조건에서 변환되는지 확인한다."""
    print(f"\n[{label}] Phase 1 후보")
    print(f"  {'후보':<9}{'X 열':>7}{'Morgan':>18}{'변환 후':>9}")
    for cand in mod.PHASE1:
        X, y, mor = mod.phase1_xy(df, cand)
        pre = make_preprocessor([c for c in X.columns if c != C.SMILES], mor)
        n = pre.fit_transform(X.loc[fit_idx], y.loc[fit_idx]).shape[1]
        assert pre.transform(X.loc[val_idx]).shape[1] == n
        spec = f"{mor['n_bits']} {mor['mode']}" if mor else "—"
        print(f"  {cand:<9}{X.shape[1]:>7,}{spec:>18}{n:>9,}")


def main() -> None:
    import warnings

    import data_a as A
    import data_b as B
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.metrics import average_precision_score, roc_auc_score

    tr_a, tr_b = A.load(), B.load()
    fit_idx, val_idx = C.cv_folds(tr_b, "random")[0]
    print(f"Train {len(tr_b):,} · fold0 학습부 {len(fit_idx):,} / 검증부 {len(val_idx):,}")

    _check_strategy(B, "Strategy B", tr_b, fit_idx, val_idx)
    _check_phase1(B, "Strategy B", tr_b, fit_idx, val_idx)
    _check_strategy(A, "Strategy A", tr_a, fit_idx, val_idx)
    _check_phase1(A, "Strategy A", tr_a, fit_idx, val_idx)

    # ── XGBBalanced 가 fold 학습부 라벨로 가중치를 계산하는가
    y = tr_b[C.TARGET]
    X, _, mor = B.xy(tr_b, "B1")
    m = XGBBalanced(**MODEL_PARAMS["xgb"]).fit(X.loc[fit_idx], y.loc[fit_idx])
    pos = int(y.loc[fit_idx].sum())
    print(f"\nXGBBalanced · scale_pos_weight {m.scale_pos_weight_:.4f}"
          f"  (학습부 음성 {len(fit_idx)-pos:,} / 양성 {pos:,}"
          f" = {(len(fit_idx)-pos)/pos:.4f})")

    # ── 실제로 한 번 학습까지 · B3 · rf
    X, y, mor = B.xy(tr_b, "B3")
    pipe = make_pipeline("rf", X, mor)
    pipe.fit(X.loc[fit_idx], y.loc[fit_idx])
    p = pipe.predict_proba(X.loc[val_idx])[:, 1]
    print(f"\nB3 · rf · fold0   AUPRC {average_precision_score(y.loc[val_idx], p):.4f}"
          f"  AUROC {roc_auc_score(y.loc[val_idx], p):.4f}")

    # ── B8 · lr 수렴 확인 · 전 열 표준화라 1,372차원에서 수렴 못 할 수 있다
    X, y, mor = B.xy(tr_b, "B8")
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always", ConvergenceWarning)
        pipe = make_pipeline("lr", X, mor)
        pipe.fit(X.loc[fit_idx], y.loc[fit_idx])
    conv = [x for x in w if issubclass(x.category, ConvergenceWarning)]
    p = pipe.predict_proba(X.loc[val_idx])[:, 1]
    print(f"B8 · lr · fold0   AUPRC {average_precision_score(y.loc[val_idx], p):.4f}"
          f"  수렴 경고 {'있음 ← 기록할 것' if conv else '없음'}")


if __name__ == "__main__":
    main()
