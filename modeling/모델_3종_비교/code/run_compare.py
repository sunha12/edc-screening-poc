"""세 후보를 Sub-train 4,504 로 학습하고 **같은 Validation 1,127** 에서 겨룬다.

규율
  · Test1 · Test2 를 **읽지 않는다.** `split.check_no_test` 가 mol_id 목록만
    보고 혼입 여부를 확인할 뿐이다.
  · AUPRC · AUROC 는 **임계값 없이** 잰다 (안내 §5).
  · Top-k 는 순위 비교용 보조 지표다. Sub-train 양성률에서 **미리** 정하고
    Validation 라벨을 보고 바꾸지 않는다.
  · 중앙값 · Morgan 어휘는 `Pipeline` 안에 있어 Sub-train 에서만 fit 된다.

맞대결
  AUPRC 차이의 구간은 **같은 재표본에서** 두 후보를 재어 짝지어 뺀다.
  따로 뽑으면 표본 변동이 두 번 들어가 구간이 과하게 넓어진다.

출력
  outputs/예측/<후보>_validation.csv      mol_id · 라벨 · 점수 · 모델ID · 구분
  outputs/보고서/3모델비교.xlsx            성능 · 맞대결 · Top-k · 학습기록 · 환경

사용
  python code/run_compare.py                      전부
  python code/run_compare.py --only PSH_RF        하나만
  python code/run_compare.py --boot 2000
"""
from __future__ import annotations

import argparse
import platform
import sys
import time
from datetime import datetime

import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import average_precision_score, roc_auc_score

import candidates as CAND
import common as C
import split as S

BOOT = 2000


# ══════════════════════════════════════════════════════════════════
#  1부 · 후보 하나 돌리기
# ══════════════════════════════════════════════════════════════════

def run_one(key: str, df: pd.DataFrame, sub, val) -> tuple[np.ndarray, dict]:
    """Sub-train 적합 → Validation 예측. 반환 · (점수, 학습기록)"""
    c = CAND.CANDIDATES[key]
    X = CAND.feature_frame(df, c)
    y = df[C.TARGET].to_numpy().astype(int)

    print(f"\n[{key}] {c.owner} · {c.algo} · 명목 {c.nominal_dim:,}차원")
    pipe = CAND.make_pipeline(c)
    t0 = time.time()
    pipe.fit(X[sub], y[sub])
    sec = time.time() - t0

    p = pipe.predict_proba(X[val])[:, 1]

    # 학습기록 · 어휘가 Sub-train 에서만 만들어졌다는 증거를 남긴다
    rec: dict = {"후보": key, "model_id": c.id, "담당": c.owner,
                 "알고리즘": c.algo, "명목차원": c.nominal_dim,
                 "적합초": round(sec, 1), "n_subtrain": int(sub.sum())}

    pre = pipe.named_steps["pre"]
    dims = {}
    for name, trans, cols in pre.transformers_:
        if name == "remainder":         # remainder='drop' — 차원에 넣지 않는다
            continue
        last = trans[-1] if hasattr(trans, "__getitem__") else trans
        n = (last.get_support().sum() if hasattr(last, "get_support")
             else len(cols) if isinstance(cols, list) else None)
        dims[name] = int(n) if n is not None else None
    rec["실제차원"] = int(sum(v for v in dims.values() if v))
    rec["가지별 차원"] = " · ".join(f"{k} {v}" for k, v in dims.items())

    if c.morgan is not None:
        fp = pre.named_transformers_["mor"].named_steps["fp"]
        rec["어휘 fit 분자수"] = int(fp.n_fit_)
        rec["어휘 크기"] = len(fp.vocab_) if fp.vocab_ else None
        rec["coverage"] = round(float(fp.coverage_), 4)
        rec["n_env"] = int(fp.n_env_)

    mdl = pipe.named_steps["model"]
    if hasattr(mdl, "scale_pos_weight_"):
        rec["scale_pos_weight"] = round(float(mdl.scale_pos_weight_), 4)
        rec["spw 방식"] = "고정" if c.params.get("spw") is not None else "자동"
    else:
        rec["scale_pos_weight"] = "-"
        rec["spw 방식"] = "class_weight=balanced"

    print(f"  실제 {rec['실제차원']:,}차원 ({rec['가지별 차원']}) · {sec:.1f}초")
    if "어휘 fit 분자수" in rec:
        print(f"  어휘 · fit {rec['어휘 fit 분자수']:,}분자 · "
              f"coverage {rec['coverage']} · 환경 {rec['n_env']:,}")
    print(f"  불균형 · {rec['spw 방식']} {rec['scale_pos_weight']}")
    return p, rec


# ══════════════════════════════════════════════════════════════════
#  2부 · 지표
# ══════════════════════════════════════════════════════════════════

def topk_metrics(y: np.ndarray, p: np.ndarray, k: int) -> dict:
    """상위 k 건을 양성으로 보았을 때. **순위 비교용 보조 지표다.**

    주의 · 신규 물질에 적용할 고정 확률 임계값이 아니다 (안내 §5).
           동점 때문에 실제 선택 건수가 k 와 다를 수 있어 그 수도 남긴다.
    """
    cut = np.sort(p)[::-1][k - 1]
    pred = (p >= cut).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    return {"k": k, "실제 선택": int(pred.sum()), "컷 확률": round(float(cut), 4),
            "TP": tp, "FP": fp, "FN": fn, "TN": tn,
            "Recall": round(tp / (tp + fn), 4) if tp + fn else None,
            "Precision": round(tp / (tp + fp), 4) if tp + fp else None}


def boot_idx(y: np.ndarray, n: int, seed: int = C.SEED) -> list[np.ndarray]:
    """층화 분자 부트스트랩 색인. 양성·음성을 각각 같은 수만큼 다시 뽑는다."""
    rng = np.random.default_rng(seed)
    pos = np.flatnonzero(y == 1)
    neg = np.flatnonzero(y == 0)
    return [np.concatenate([rng.choice(pos, len(pos), replace=True),
                            rng.choice(neg, len(neg), replace=True)])
            for _ in range(n)]


def band(y, p, idxs) -> tuple[float, float]:
    v = [average_precision_score(y[i], p[i]) for i in idxs]
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


def duel(y, pa, pb, idxs) -> dict:
    """같은 재표본에서 둘을 재어 짝지어 뺀다."""
    d = [average_precision_score(y[i], pa[i]) - average_precision_score(y[i], pb[i])
         for i in idxs]
    lo, hi = np.percentile(d, [2.5, 97.5])
    return {"AUPRC 차": round(float(np.mean(d)), 4),
            "95% 하한": round(float(lo), 4), "95% 상한": round(float(hi), 4),
            "0 포함": "예" if lo <= 0 <= hi else "아니오"}


# ══════════════════════════════════════════════════════════════════
#  3부 · 본체
# ══════════════════════════════════════════════════════════════════

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", help="후보 하나만 (PSH_RF · YMK_XGB · CHEMTOPIA_XGB)")
    ap.add_argument("--boot", type=int, default=BOOT)
    a = ap.parse_args()

    df = S.load()                       # QC 실패면 여기서 멈춘다
    sub, val = S.masks(df)
    y_val = df.loc[val, C.TARGET].to_numpy().astype(int)

    # Top-k 는 **Validation 라벨을 보기 전에** Sub-train 양성률로 정한다
    rate = float(df.loc[sub, C.TARGET].mean())
    k = int(round(rate * int(val.sum())))
    print(f"Sub-train {int(sub.sum()):,} · Validation {int(val.sum()):,}")
    print(f"Top-k · Sub-train 양성률 {rate:.6f} × {int(val.sum()):,} = {k}건")

    keys = [a.only] if a.only else CAND.ORDER
    scores: dict[str, np.ndarray] = {}
    recs: list[dict] = []
    for key in keys:
        p, rec = run_one(key, df, sub, val)
        scores[key] = p
        recs.append(rec)

    idxs = boot_idx(y_val, a.boot)
    print(f"\n부트스트랩 {a.boot:,}회 · 층화 분자")

    perf, topk = [], []
    pred_dir = C.outdir("예측")
    for key in keys:
        p = scores[key]
        c = CAND.CANDIDATES[key]
        lo, hi = band(y_val, p, idxs)
        perf.append({"후보": key, "model_id": c.id, "담당": c.owner,
                     "AUPRC": round(float(average_precision_score(y_val, p)), 4),
                     "AUPRC 95% 하한": round(lo, 4),
                     "AUPRC 95% 상한": round(hi, 4),
                     "AUROC": round(float(roc_auc_score(y_val, p)), 4),
                     "n": int(val.sum()), "양성": int(y_val.sum())})
        topk.append({"후보": key, **topk_metrics(y_val, p, k)})

        out = pred_dir / f"{key}_validation.csv"
        pd.DataFrame({C.KEY: df.loc[val, C.KEY].to_numpy(),
                      C.TARGET: y_val, "score": p,
                      "model_id": c.id, "split": "validation"}
                     ).to_csv(out, index=False, encoding="utf-8-sig")
        print(f"  {out.name}")

    duels = []
    for i, ka in enumerate(keys):
        for kb in keys[i + 1:]:
            duels.append({"A": ka, "B": kb,
                          **duel(y_val, scores[ka], scores[kb], idxs)})

    env = pd.DataFrame([
        {"항목": "실행 시각", "값": datetime.now().isoformat(timespec="seconds")},
        {"항목": "분할", "값": "three_model_comparison_split v1 (윤민경)"},
        {"항목": "Sub-train / Validation", "값": f"{int(sub.sum())} / {int(val.sum())}"},
        {"항목": "AUPRC 계산", "값": "sklearn.metrics.average_precision_score (계단식 AP)"},
        {"항목": "부트스트랩", "값": f"층화 분자 {a.boot:,}회 · seed {C.SEED}"},
        {"항목": "Top-k", "값": f"Sub-train 양성률 {rate:.6f} × {int(val.sum())} = {k}"},
        {"항목": "VarianceThreshold", "값": f"drop_constant={CAND.DROP_CONSTANT}"},
        {"항목": "Test 접근", "값": "없음 — Test1·Test2 를 읽지 않았다"},
        {"항목": "python", "값": platform.python_version()},
        {"항목": "scikit-learn", "값": sklearn.__version__},
        {"항목": "platform", "값": platform.platform()},
    ])

    out = C.outdir("보고서") / "3모델비교.xlsx"
    with pd.ExcelWriter(out, engine="openpyxl") as w:
        pd.DataFrame(perf).to_excel(w, sheet_name="성능", index=False)
        pd.DataFrame(duels).to_excel(w, sheet_name="맞대결", index=False)
        pd.DataFrame(topk).to_excel(w, sheet_name="Top-k", index=False)
        pd.DataFrame(recs).to_excel(w, sheet_name="학습기록", index=False)
        S.qc(df).to_excel(w, sheet_name="QC", index=False)
        env.to_excel(w, sheet_name="환경", index=False)

    print(f"\n{pd.DataFrame(perf).to_string(index=False)}")
    if duels:
        print(f"\n{pd.DataFrame(duels).to_string(index=False)}")
    print(f"\n→ {out.relative_to(C.BASE)}")


if __name__ == "__main__":
    sys.exit(main())
