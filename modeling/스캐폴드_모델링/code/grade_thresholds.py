"""검토 등급 임계값 두 개 — 기획서 05-5 의 방법을 지금 모델에 적용한다.

**임계값이 두 개인 이유 · 근거를 서로 다른 데서 가져오기 위해서다.**
하나의 최적화 기준으로 둘을 동시에 정하면 근거가 약해진다 (기획서 05-5).

  t_low   Low 경계 · **리스크 허용치**가 정한다
          Low 로 분류된 물질은 검토하지 않는다 — 여기가 진짜 위험한 컷이다.
          검증셋에서 **Recall 0.90** 을 달성하는 임계값에서 역산한다.
  t_high  High 경계 · **자원 제약**이 정한다
          정밀검토는 컨설턴트 역량만큼만 가능하다.
          **Precision ≥ 0.50** 이 되는 지점 — 「정밀검토 2건 중 1건은 실제
          위험물질」로 설명된다.

이 모듈이 정하지 않는 것
  · **등급을 줄지 말지는 여기서 정하지 않는다.** 적용범위 판정(`ad.py`)을
    통과한 물질에만 등급을 매긴다 — 판정보류가 먼저다 (기획서 05-10).
  · 같은 등급 안의 정렬도 여기 없다 (Risk Flag → Active endpoint 수 → 확률).

왜 OOF 로 재는가 · 임계값은 **Train 에서만** 정한다. Test 를 보고 정하면 그
자료가 더는 평가에 쓸 수 없다. 지금 쓰는 F-beta 최대 임계값도 같은 자료에서 나왔다.

출력 · outputs/보고서/등급체계.xlsx
앞선 단계 · python code/select_final.py   (확정 설정과 F2 임계값)
사용 · python code/grade_thresholds.py
환경 · README §11
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import build_final_model as B
import common as C

RECALL_TARGET = 0.90        # t_low · 리스크 허용치 (기획서 09-1 #1)
PRECISION_TARGET = 0.50     # t_high · 자원 제약 (기획서 09-1 #2)
OUT_XLSX = C.REPORT / "등급체계.xlsx"


def oof() -> pd.DataFrame:
    """확정 설정의 random OOF 예측 + 라벨."""
    f = B.spec_of()
    p = pd.read_parquet(
        C.PRED / "oof_tune_random"
        / f"{f.모델}-c{int(f.칸):02d}__{f.조합}.parquet")
    tr = C.load_train_splits()[[C.KEY, C.TARGET]]
    return p.merge(tr, on=C.KEY)


def sweep(y: np.ndarray, s: np.ndarray) -> pd.DataFrame:
    """임계값마다 Recall · Precision · 예측 양성 비율. **스윕 전체를 남긴다** —
    목표값이 바뀌면 이 표에서 다시 읽으면 된다 (기획서 05-5)."""
    pos = int(y.sum())
    rows = []
    for t in np.unique(np.round(s, 4)):
        pr = s >= t
        tp = int((pr & (y == 1)).sum())
        fp = int((pr & (y == 0)).sum())
        rows.append({"임계값": float(t), "Recall": tp / pos,
                     "Precision": tp / (tp + fp) if tp + fp else 1.0,
                     "예측 양성": int(pr.sum()), "예측 양성 비율": float(pr.mean()),
                     "TP": tp, "FP": fp, "FN": pos - tp})
    return pd.DataFrame(rows)


def thresholds(sw: pd.DataFrame) -> tuple[float, float]:
    """t_low · t_high. 목표를 만족하는 것 중 **가장 엄격한 쪽**을 고른다."""
    lo = sw[sw.Recall >= RECALL_TARGET]
    hi = sw[sw.Precision >= PRECISION_TARGET]
    if lo.empty or hi.empty:
        raise SystemExit("목표를 만족하는 임계값이 없다 — 목표치를 다시 보라")
    return float(lo.임계값.max()), float(hi.임계값.min())


def grades(y: np.ndarray, s: np.ndarray, t_low: float,
           t_high: float) -> pd.DataFrame:
    """등급별 분자 수와 그 안의 실제 양성. **적용범위를 통과한 물질 기준이다.**"""
    rows = []
    for name, m, desc in (
            ("High", s >= t_high, "즉시 정밀검토"),
            ("Medium", (s >= t_low) & (s < t_high), "축약 검토"),
            ("Low", s < t_low, "기록 보관")):
        n = int(m.sum())
        rows.append({"등급": name, "행동": desc, "분자": n,
                     "비율": n / len(s), "그중 실제 양성": int(y[m].sum()),
                     "양성률": float(y[m].mean()) if n else np.nan})
    return pd.DataFrame(rows)


def main() -> None:
    f = B.spec_of()
    d = oof()
    y, s = d[C.TARGET].to_numpy(), d.p.to_numpy()
    sw = sweep(y, s)
    t_low, t_high = thresholds(sw)
    g = grades(y, s, t_low, t_high)
    missed = int(y[s < t_low].sum())

    card = pd.DataFrame([
        {"항목": "자료", "값": f"random OOF {len(d):,} · 양성 {int(y.sum()):,} "
                            f"({y.mean() * 100:.1f}%)"},
        {"항목": "모델", "값": f"{f.모델} · {f.조합} · 칸{int(f.칸)}"},
        {"항목": "t_low", "값": f"{t_low:.4f}"},
        {"항목": "t_low 근거", "값": f"Recall ≥ {RECALL_TARGET} 를 주는 임계값 · "
                                 "리스크 허용치가 정한다"},
        {"항목": "t_high", "값": f"{t_high:.4f}"},
        {"항목": "t_high 근거", "값": f"Precision ≥ {PRECISION_TARGET} 가 되는 지점 · "
                                  "자원 제약이 정한다"},
        {"항목": "Low 로 가는 양성", "값": f"{missed}개 "
                                     f"({missed / y.sum() * 100:.1f}%) — "
                                     f"Recall {RECALL_TARGET} 의 뜻"},
        {"항목": f"(참고) {f.get('임계값 기준', 'F-beta 최대')}",
         "값": f"{float(f.임계값):.4f} · 양성/음성 두 갈래로 "
                                    "자를 때 쓰는 값. 등급과는 별개다"},
        {"항목": "적용 순서", "값": "적용범위 판정이 먼저다 — 통과한 물질에만 "
                                "등급을 매긴다 (기획서 05-10)"},
    ])

    C.REPORT.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(OUT_XLSX, engine="openpyxl") as w:
        card.to_excel(w, sheet_name="요약", index=False)
        g.to_excel(w, sheet_name="등급 분포", index=False)
        sw.to_excel(w, sheet_name="임계값 스윕", index=False)

    print(f"random OOF {len(d):,} · 양성 {int(y.sum()):,} ({y.mean() * 100:.1f}%)")
    print(f"\n  t_low  {t_low:.4f}   Recall ≥ {RECALL_TARGET}")
    print(f"  t_high {t_high:.4f}   Precision ≥ {PRECISION_TARGET}")
    print(f"\n{g.round(4).to_string(index=False)}")
    print(f"\nLow 로 흘려보내는 양성 {missed}개 "
          f"({missed / y.sum() * 100:.1f}%)")
    print(f"\n{OUT_XLSX}")


if __name__ == "__main__":
    main()
