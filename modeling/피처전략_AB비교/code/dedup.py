"""중복 열 제거 · Phase 2R 전용.

조합 안에 **같은 정보를 담은 열**이 들어 있다. Train 5,631 에서 확인했다.
  Flag 7 중 6개가 MACCS 비트와 값까지 완전히 같다
  B 기준 MACCS↔Morgan 17쌍 · D↔Morgan 4쌍 · Morgan 내부 34쌍

이 모듈은 그것을 **fold 학습부 안에서** 떨어뜨린다. 전체 Train 에서 미리
지우면 검증부 정보가 제거 결정에 들어간다 — 대치·Morgan 어휘와 같은 원칙이다.

파이프라인에서의 자리
    pre(ColumnTransformer)  →  DropCorrelated  →  model

ColumnTransformer **뒤**에 둔다. D·F·M 과 Morgan 의 교차 중복을 보려면 두
갈래가 합쳐진 뒤여야 한다. Morgan 은 그 안에서 생성되기 때문이다.
표준화 뒤에 와도 결과는 같다 — Pearson 상관은 선형 변환에 불변이다.

사용
  python code/dedup.py                    점검
  from dedup import make_pipeline_dedup
  pipe = make_pipeline_dedup("rf", X, mor)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline

import common as C
import pipeline as P

#: 프로젝트가 이미 쓰는 기준. 쌍의 종류에 따라 지표가 다르다.
#:   이진 ↔ 이진   Jaccard >= 0.95   팀원 2차 EDA(maccs_redundant_bits.csv)
#:   연속이 끼면   |Pearson| >= 0.95  B 디스크립터 217→184 · MACCS 167→156
#: 둘 다 프로젝트에 이미 있던 기준이고, 각자 맞는 자리에 쓴다.
#:
#: 왜 비트에 Pearson 을 쓰지 않나 · 둘 다 대부분 0 인 희소 비트 쌍은
#: (0,0) 일치가 상관을 끌어올린다. Jaccard 는 (0,0)을 세지 않는다.
#: 실측 · B8 에서 Pearson 79쌍 vs Jaccard 57쌍이고, Jaccard 만 잡는 쌍은 0 이다.
THRESHOLD = 0.95

#: 같은 정보면 해석 가능한 쪽을 남긴다. 앞이 우선.
PRIORITY = ("D", "M", "F", "Mor")


def block_of(name: str) -> str:
    """ColumnTransformer 가 붙인 이름에서 블록을 읽는다.

    `num__desc_MW` → D · `num__MACCS_12` → M · `mor__Mor_freq_7` → Mor
    """
    if name.startswith("mor__"):
        return "Mor"
    body = name.split("__", 1)[-1]
    if body in C.FLAG7:
        return "F"
    if body.startswith("MACCS_"):
        return "M"
    return "D"


class DropCorrelated(BaseEstimator, TransformerMixin):
    """|r| >= threshold 인 열을 greedy 로 떨어뜨린다.

    입력은 **열 이름이 있는 DataFrame** 이어야 한다. 이름에서 블록을 읽어
    우선순위를 매기기 때문이다. `pre.set_output(transform="pandas")` 가 필요하다.

    남기는 규칙 · PRIORITY 순으로 훑으면서, 이미 남긴 열과 |r| 가 기준을
    넘으면 버린다. 같은 블록 안에서는 원래 열 순서를 따른다 — 결정적이다.

    주의 · greedy 는 순서에 의존한다. 「최적의 부분집합」이 아니다.
           B 의 디스크립터 217→184 도 같은 방식이므로 관례와 일치한다.
    """

    def __init__(self, threshold: float = THRESHOLD,
                 priority: tuple = PRIORITY):
        self.threshold = threshold
        self.priority = priority

    def fit(self, X, y=None):
        if not isinstance(X, pd.DataFrame):
            raise TypeError(
                "DropCorrelated 는 열 이름이 필요하다 — "
                "pre.set_output(transform='pandas') 를 켤 것")
        names = list(X.columns)
        self.feature_names_in_ = np.asarray(names, dtype=object)

        rank = {b: i for i, b in enumerate(self.priority)}
        order = sorted(range(len(names)),
                       key=lambda i: (rank.get(block_of(names[i]), 99), i))

        M = X.to_numpy(dtype=np.float32)
        with np.errstate(invalid="ignore", divide="ignore"):
            corr = np.nan_to_num(np.corrcoef(M, rowvar=False), nan=0.0)

        # 이진 판별은 **고유값 2개**로 한다. lr·svm 은 표준화를 거쳐
        # 0/1 이 아니라 두 개의 다른 숫자가 되기 때문이다.
        lo = M.min(axis=0)
        binary = np.array([len(np.unique(M[:, j])) == 2
                           for j in range(M.shape[1])])
        on = (M > lo).astype(np.int32)           # 큰 쪽을 「켜짐」으로
        inter = on.T @ on
        cnt = on.sum(axis=0)
        union = cnt[:, None] + cnt[None, :] - inter
        with np.errstate(divide="ignore", invalid="ignore"):
            jac = np.where(union > 0, inter / union, 0.0)

        both_bin = binary[:, None] & binary[None, :]
        sim = np.where(both_bin, jac, np.abs(corr))
        metric = np.where(both_bin, "Jaccard", "Pearson")
        sup = {nm: (int(cnt[j]) if binary[j] else -1)
               for j, nm in enumerate(names)}

        keep: list[int] = []
        dropped = []
        for i in order:
            hit = next((k for k in keep if sim[i, k] >= self.threshold), None)
            if hit is None:
                keep.append(i)
            else:
                dropped.append({
                    "버린 열": names[i], "버린 블록": block_of(names[i]),
                    "남긴 열": names[hit], "남긴 블록": block_of(names[hit]),
                    "지표": str(metric[i, hit]),
                    "유사도": round(float(sim[i, hit]), 4),
                    "버린 열 support": sup[names[i]],
                    "남긴 열 support": sup[names[hit]],
                })

        self.kept_ = [names[i] for i in sorted(keep)]      # 원래 순서 유지
        self.dropped_ = pd.DataFrame(dropped)
        self.n_dropped_ = len(dropped)
        return self

    def transform(self, X):
        if not isinstance(X, pd.DataFrame):
            raise TypeError("DropCorrelated.transform 도 DataFrame 이어야 한다")
        return X[self.kept_]

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        return np.asarray(self.kept_, dtype=object)


def make_pipeline_dedup(model: str, X: pd.DataFrame, mor: dict | None = None,
                        threshold: float = THRESHOLD) -> Pipeline:
    """Phase 2 파이프라인 + 중복 제거 한 단계.

    threshold 를 1 보다 크게 주면 아무것도 떨어지지 않는다 —
    원본 Phase 2 와 같은지 확인할 때 쓴다.
    """
    dense = [c for c in X.columns if c != C.SMILES]
    if mor is not None and C.SMILES not in X.columns:
        raise ValueError(f"Morgan 설정을 받았는데 X 에 {C.SMILES} 열이 없다")
    if mor is None and C.SMILES in X.columns:
        raise ValueError(f"X 에 {C.SMILES} 가 있는데 Morgan 설정이 없다")

    pre = P.make_preprocessor(dense, mor, scale=model in P.NEEDS_SCALING)
    pre.set_output(transform="pandas")          # 열 이름을 살린다
    return Pipeline([
        ("pre", pre),
        ("dedup", DropCorrelated(threshold=threshold)),
        ("model", P.make_model(model)),
    ])


def main() -> None:
    import data_a as A
    import data_b as B

    print(f"중복 제거 기준 |r| >= {THRESHOLD} · 우선순위 {' > '.join(PRIORITY)}")
    for mod, name in ((A, "A"), (B, "B")):
        df = mod.load()
        fit_idx, _ = C.cv_folds(df, "random")[0]
        print(f"\n[Strategy {name}] fold1 학습부 {len(fit_idx):,}행")
        print(f"  {'조합':<5}{'전처리 후':>9}{'제거':>6}{'남은 열':>8}   버린 블록")
        for combo in mod.COMBOS:
            X, y, mor = mod.xy(df, combo)
            pipe = make_pipeline_dedup("rf", X, mor)
            pre, dd = pipe.named_steps["pre"], pipe.named_steps["dedup"]
            Xt = pre.fit_transform(X.loc[fit_idx], y.loc[fit_idx])
            dd.fit(Xt)
            kinds = (dd.dropped_["버린 블록"].value_counts().to_dict()
                     if dd.n_dropped_ else {})
            print(f"  {combo:<5}{Xt.shape[1]:>9,}{dd.n_dropped_:>6}"
                  f"{len(dd.kept_):>8,}   {kinds or ''}")


if __name__ == "__main__":
    main()
