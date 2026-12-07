"""예측 확률 → 점수. 가이드 7절 「평가 지표와 선정 기준」 그대로.

이 모듈이 하는 일
  ① `metrics()`   fold 하나의 지표를 낸다
  ② `aggregate()` fold 5개를 mean · SD · min · max · range 로 묶는다
  ③ `result_row()` 가이드 8절의 결과 스키마 한 줄을 만든다

가이드가 정한 것
  Primary      AUPRC · AUROC
  Stability    fold 별 AUPRC/AUROC + mean + SD + min/max/range
  Secondary    threshold **0.5** 에서 Precision · Recall · F1
  Threshold 최적화는 Feature/Model/Validation design 이 정해진 뒤 별도 단계다 —
  여기서 임계값을 찾지 않는다.

보고하지 않는 것
  · accuracy — 양성 25% 데이터에서 전부 음성으로 찍어도 75% 가 나온다
  · T_LOW · T_HIGH — 설계서 v3 에서 threshold 최적화 단계로 옮겼다

구버전과 다른 점 · fold 편차를 `"0.685~0.975"` 같은 **문자열이 아니라 숫자 열**로 낸다.
그래야 조합을 편차 기준으로 정렬하거나 집계할 수 있다.

사용
  python code/evaluate.py                     자체 점검
  m = metrics(y_val, proba)                   fold 하나
  agg = aggregate([m1, m2, m3, m4, m5])       5개 묶기
  row = result_row("B7_rf_RandomCV", ..., agg)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, f1_score,
                             precision_score, recall_score, roc_auc_score)

#: 가이드 · 「Secondary @ 0.5 · 동일 threshold 0.5 에서 보조 보고」
THRESHOLD = 0.5

#: 편차를 집계할 지표. 가이드 · 「fold 별 AUPRC/AUROC + mean + SD + min/max/range」
STABILITY_KEYS = ("AUPRC", "AUROC")

#: 한 fold 에서 내는 지표 전부. 순서가 결과 파일의 열 순서가 된다.
METRIC_KEYS = ("AUPRC", "AUROC", "Precision", "Recall", "F1")


# ══════════════════════════════════════════════════════════════════
#  1부 · fold 하나의 지표
# ══════════════════════════════════════════════════════════════════

def metrics(y_true, proba, threshold: float = THRESHOLD) -> dict:
    """정답과 예측 확률을 받아 한 fold 의 지표를 낸다.

    역할 · 지표 계산을 한 곳에만 둔다. 어디서도 직접 계산하지 않는다.
    인자 · y_true    · 0/1
           proba     · 양성 확률 (predict_proba 의 2번째 열)
           threshold · 판정 기준. 가이드가 0.5 로 고정했다
    반환 · AUPRC · AUROC · Precision · Recall · F1 · n · 양성 · TP/FP/TN/FN
    주의 · 한 fold 의 라벨이 한 종류뿐이면 AUPRC·AUROC 를 낼 수 없다 → NaN
    """
    y = np.asarray(y_true).astype(int)
    p = np.asarray(proba, dtype=float)
    if len(y) != len(p):
        raise ValueError(f"길이가 다르다 · y {len(y)} vs p {len(p)}")

    pred = (p >= threshold).astype(int)
    pos = int(y.sum())
    both = 0 < pos < len(y)                     # 두 클래스가 다 있어야 순위 지표가 나온다

    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())

    return {
        "AUPRC": float(average_precision_score(y, p)) if both else np.nan,
        "AUROC": float(roc_auc_score(y, p)) if both else np.nan,
        "Precision": float(precision_score(y, pred, zero_division=0)),
        "Recall": float(recall_score(y, pred, zero_division=0)),
        "F1": float(f1_score(y, pred, zero_division=0)),
        "n": len(y),
        "양성": pos,
        "양성비": float(y.mean()),
        "TP": tp, "FP": fp, "TN": tn, "FN": fn,
        "임계값": threshold,
    }


# ══════════════════════════════════════════════════════════════════
#  2부 · fold 5개 묶기
# ══════════════════════════════════════════════════════════════════

def aggregate(fold_metrics: list[dict],
              keys: tuple[str, ...] = STABILITY_KEYS) -> dict:
    """fold 별 지표를 mean · SD · min · max · range 로 묶는다.

    역할 · 가이드 Phase 1 선정 기준 3순위 「Fold stability」를 수치로 만든다.
           AUPRC 0.66 하나만 보면 안정적인 값인지 운인지 알 수 없다.
    인자 · fold_metrics · `metrics()` 결과 리스트 (보통 5개)
           keys         · 편차를 낼 지표. 기본은 AUPRC · AUROC
    반환 · `AUPRC_mean` · `AUPRC_sd` · `AUPRC_min` · `AUPRC_max` · `AUPRC_range`
           · … · 그 외 지표는 평균만 (`Precision_mean` 등)
           · `n_folds` · `n_total` · `양성_total`
    주의 · SD 는 표본표준편차(ddof=1)다. fold 가 1개면 NaN 이 된다.
    """
    if not fold_metrics:
        raise ValueError("fold 지표가 비어 있다")

    out: dict = {"n_folds": len(fold_metrics)}

    # 편차까지 내는 지표
    for k in keys:
        v = np.array([m[k] for m in fold_metrics], dtype=float)
        ok = v[~np.isnan(v)]
        if len(ok) == 0:
            out |= {f"{k}_{s}": np.nan for s in ("mean", "sd", "min", "max", "range")}
            continue
        out[f"{k}_mean"] = float(ok.mean())
        out[f"{k}_sd"] = float(ok.std(ddof=1)) if len(ok) > 1 else np.nan
        out[f"{k}_min"] = float(ok.min())
        out[f"{k}_max"] = float(ok.max())
        out[f"{k}_range"] = float(ok.max() - ok.min())

    # 나머지 지표는 평균만
    for k in METRIC_KEYS:
        if k in keys:
            continue
        v = np.array([m[k] for m in fold_metrics], dtype=float)
        ok = v[~np.isnan(v)]
        out[f"{k}_mean"] = float(ok.mean()) if len(ok) else np.nan

    out["n_total"] = int(sum(m["n"] for m in fold_metrics))
    out["양성_total"] = int(sum(m["양성"] for m in fold_metrics))
    return out


def fold_table(fold_metrics: list[dict]) -> pd.DataFrame:
    """fold 별 지표를 표로. 결과 파일에 함께 남겨 어느 fold 가 튀는지 본다."""
    rows = []
    for i, m in enumerate(fold_metrics, 1):
        rows.append({"fold": i, **{k: m[k] for k in METRIC_KEYS},
                     "n": m["n"], "양성": m["양성"], "양성비": m["양성비"]})
    return pd.DataFrame(rows)


# ══════════════════════════════════════════════════════════════════
#  3부 · 결과 한 줄 — 가이드 8절 스키마
# ══════════════════════════════════════════════════════════════════

#: xgb 의 scale_pos_weight 를 **어디서** 계산했는지. 적는 문구가 사실이어야 한다.
#:   fold  · Phase 1~4 · CV 학습부마다 계산
#:   train · Phase 5·6 · fold 가 없다. Train 전체로 한 번 계산
SPW_SCOPE = {"fold": "fold별 계산", "train": "Train 전체에서 계산"}


def model_params_text(model: str, scope: str = "fold") -> str:
    """모델 설정을 한 줄 문자열로. 가이드 · 「Model / parameters · 동일 공통 설정 명시」

    역할 · 결과 파일만 보고도 어떤 설정으로 돌렸는지 알 수 있게 한다.
           팀원과 수치를 비교할 때 설정이 같았는지 여기서 확인한다.
    인자 · scope · xgb 의 scale_pos_weight 계산 범위. CV 면 'fold', 전체 적합이면 'train'
    """
    import pipeline as P
    if scope not in SPW_SCOPE:
        raise ValueError(f"scope 은 {list(SPW_SCOPE)} · 받은 값 {scope!r}")
    p = P.MODEL_PARAMS[model]
    txt = " · ".join(f"{k}={v}" for k, v in p.items())
    if model == "xgb":
        txt += f" · scale_pos_weight={SPW_SCOPE[scope]}"
    return txt


def result_row(experiment_id: str, strategy: str, feature_set: str,
               feature_count: int, model: str, cv_type: str,
               agg: dict, morgan: dict | None = None, note: str = "") -> dict:
    """가이드 8절 「결과 파일에 반드시 남길 최소 정보」 한 줄.

    인자 · experiment_id · 'B4_XGB_RandomCV' 같은 식별자
           strategy      · 'A' | 'B'
           feature_set   · 'B7' · 'B-Mor1' 등
           feature_count · **실제 model input dimension** (전처리 후)
           model         · 'lr' | 'rf' | 'xgb' | 'svm'
           cv_type       · 'random' | 'scaffold'
           agg           · `aggregate()` 결과
           morgan        · 쓴 Morgan 설정 (없으면 None)
           note          · 수렴 경고 등 남길 말
    """
    return {
        "experiment_id": experiment_id,
        "strategy": strategy,
        "feature_set": feature_set,
        "feature_count": feature_count,
        "model": model,
        "model_params": model_params_text(model),
        "morgan": (f"{morgan['n_bits']} {morgan['mode']}" if morgan else "—"),
        "cv_type": cv_type,
        **agg,
        "note": note,
    }


# ══════════════════════════════════════════════════════════════════
#  4부 · 자체 점검 — python code/evaluate.py 로 실행
# ══════════════════════════════════════════════════════════════════

def main() -> None:
    rng = np.random.default_rng(42)

    # ── 극단 세 가지로 metrics() 가 맞게 도는지
    print("metrics() 점검")
    y = np.array([1] * 25 + [0] * 75)                     # 양성 25% · 우리 데이터와 같은 비율
    cases = [
        ("완벽한 예측", np.where(y == 1, 0.9, 0.1)),
        ("아무 정보 없음", np.full(100, 0.3)),
        ("순위는 완벽", np.where(y == 1, 0.4, 0.2)),       # 순서는 맞는데 전부 0.5 미만
        ("전부 양성이라 찍음", np.full(100, 0.9)),
    ]
    print(f"  {'':<18}{'AUPRC':>8}{'AUROC':>8}{'Prec':>8}{'Rec':>8}{'F1':>8}")
    for name, p in cases:
        m = metrics(y, p)
        print(f"  {name:<18}{m['AUPRC']:>8.4f}{m['AUROC']:>8.4f}"
              f"{m['Precision']:>8.4f}{m['Recall']:>8.4f}{m['F1']:>8.4f}")
    print("  → 「순위는 완벽」이 AUPRC·AUROC 1.0 인데 Recall 0 이다.")
    print("    확률이 전부 0.5 미만이라 아무것도 양성으로 판정하지 못한다.")
    print("    순위 지표와 판정 지표가 다른 것을 재므로 둘 다 봐야 한다.")

    # ── 한 클래스뿐인 fold
    m = metrics(np.zeros(50, dtype=int), rng.random(50))
    print(f"\n  양성이 0 인 fold · AUPRC {m['AUPRC']} · AUROC {m['AUROC']}  ← NaN 이 맞다")

    # ── aggregate() 가 편차를 숫자로 내는지
    print("\naggregate() 점검 · fold 5개")
    folds = []
    for ap in (0.6281, 0.6565, 0.6412, 0.6734, 0.6578):
        yv = (rng.random(1127) < 0.2541).astype(int)   # 우리 양성비 25.41%
        mm = metrics(yv, rng.random(1127))
        mm["AUPRC"], mm["AUROC"] = ap, ap + 0.14       # 값만 바꿔 집계를 본다
        folds.append(mm)
    agg = aggregate(folds)
    for k in ("AUPRC_mean", "AUPRC_sd", "AUPRC_min", "AUPRC_max", "AUPRC_range"):
        print(f"  {k:<14}{agg[k]:.4f}")
    print(f"  {'AUROC_mean':<14}{agg['AUROC_mean']:.4f}"
          f"   {'Precision_mean':<16}{agg['Precision_mean']:.4f}")
    print(f"  전부 float 인가 · "
          f"{all(isinstance(agg[k], float) for k in agg if k.endswith(('_mean','_sd','_range')))}")

    print("\nfold_table()")
    print(fold_table(folds)[["fold", "AUPRC", "AUROC", "n", "양성"]].to_string(index=False))

    print("\nresult_row() · 가이드 8절 스키마")
    row = result_row("B7_rf_RandomCV", "B", "B7", 1364, "rf", "random", agg,
                     morgan={"n_bits": 1024, "mode": "frequency"})
    print(f"  열 {len(row)}개 · {list(row)[:8]}")
    print(f"  model_params · {row['model_params']}")
    print(f"  morgan       · {row['morgan']}")
    print(f"  xgb 는 끝에  · …{model_params_text('xgb')[-28:]}")

    print("\n가이드 8절 요구 항목 대조")
    need = {
        "Experiment ID": "experiment_id", "Feature Strategy": "strategy",
        "Feature Set": "feature_set", "Feature count": "feature_count",
        "Model": "model", "parameters": "model_params", "CV type": "cv_type",
        "AUPRC": "AUPRC_mean", "AUROC": "AUROC_mean", "Precision": "Precision_mean",
        "Recall": "Recall_mean", "F1": "F1_mean",
        "stability mean": "AUPRC_mean", "stability SD": "AUPRC_sd",
        "stability min": "AUPRC_min", "stability max": "AUPRC_max",
        "stability range": "AUPRC_range",
    }
    miss = [k for k, v in need.items() if v not in row]
    print(f"  {len(need)-len(miss)} / {len(need)} 충족"
          + (f" · 빠진 것 {miss}" if miss else " · 빠진 것 없음"))
    print("  fold 별 값은 fold_table() 이 따로 낸다 (가이드 · 'CV type / fold')")
    print("\n만들지 않은 것 · threshold 최적화 — 가이드가 별도 단계로 미뤘다")


if __name__ == "__main__":
    main()
