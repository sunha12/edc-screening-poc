# -*- coding: utf-8 -*-
"""Test1 · Test2 · 합산(Test1+2) 성능을 신뢰구간과 함께 낸다.

`최종모델_7종_Test평가.py` 가 저장한 분자별 예측을 다시 집계만 한다 —
모델을 다시 돌리지 않는다.

합산을 두는 이유
    오버럴 모델은 Test1 을 최종 성능으로, Test2 를 후보 맞대결로 나눠 썼다.
    엔드포인트 7종 트랙은 **Test2 를 한 번도 쓰지 않았으므로** 둘을 합쳐도
    독립성이 깨지지 않는다. 엔드포인트별 양성이 7~119건으로 적어 합치면
    구간이 눈에 띄게 좁아진다. 오버럴과 나란히 둘 때만 Test1 만 본다.

입력 · outputs/최종모델_7종/Test예측.csv · <ep>.json
출력 · outputs/최종모델_7종/Test성능_구간.csv

사용 · python code/최종모델_7종_Test합산.py <ROOT>
"""
from __future__ import annotations

import ctypes
import json
import pathlib
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score as ap
from sklearn.metrics import roc_auc_score as auc

try:
    ctypes.windll.kernel32.SetPriorityClass(
        ctypes.windll.kernel32.GetCurrentProcess(), 0x00004000)
except Exception:
    pass

ROOT = pathlib.Path(sys.argv[1])
MDIR = ROOT / "outputs" / "최종모델_7종"
B, SEED = 2000, 42
ORDER = ["NR-AR", "NR-AR-LBD", "NR-ER", "NR-ER-LBD",
         "NR-AhR", "NR-Aromatase", "NR-PPAR-gamma"]


def boot_ci(y: np.ndarray, s: np.ndarray, fn) -> tuple[float, float]:
    """행 복원추출 95% 구간 — 3자 비교의 기준 A 와 같은 방식이다."""
    rng = np.random.default_rng(SEED)
    n = len(y)
    out = []
    for _ in range(B):
        k = rng.integers(0, n, n)
        if y[k].sum() in (0, len(k)):
            continue
        out.append(fn(y[k], s[k]))
    lo, hi = np.percentile(out, [2.5, 97.5])
    return float(lo), float(hi)


def counts(y, s, thr):
    yh, yb = s >= thr, y.astype(bool)
    tp, fp = int((yb & yh).sum()), int((~yb & yh).sum())
    fn_, tn = int((yb & ~yh).sum()), int((~yb & ~yh).sum())
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn_) if tp + fn_ else 0.0
    return {"TP": tp, "FP": fp, "FN": fn_, "TN": tn, "예측양성": tp + fp,
            "정밀도": round(p, 4), "재현율": round(r, 4),
            "F1": round(2 * p * r / (p + r), 4) if p + r else 0.0}


pred = pd.read_csv(MDIR / "Test예측.csv", encoding="utf-8-sig")
rows, rows_ci = [], []
for ep in ORDER:
    sp = json.loads((MDIR / f"{ep}.json").read_text(encoding="utf-8"))
    thr = float(sp["임계값"]["threshold"])
    g = pred[pred.endpoint == ep]
    for tag, sub in (("Test1", g[g.분할 == "test1"]),
                     ("Test2", g[g.분할 == "test2"]),
                     ("Test1+2 합산", g)):
        y = sub.y_true.to_numpy(int)
        s = sub.y_score.to_numpy(float)
        a_lo, a_hi = boot_ci(y, s, ap)
        r_lo, r_hi = boot_ci(y, s, auc)
        # 같은 「상위 k 자르기」 규칙을 세 가지로 적용한다.
        #   고정점수   Train OOF 에서 뽑은 점수를 그대로 쓴다
        #   Train유병률 Train 양성비 × 이번 묶음 건수 만큼 위에서 자른다 — 라벨을 안 본다
        #   Test유병률  이번 묶음의 실제 양성 수만큼 자른다 — 라벨을 보므로 평가용이다
        tr = sp["학습"]
        k_tr = max(1, int(round(tr["양성비"] * len(y))))
        k_te = int(y.sum())
        cut = lambda k: float(np.sort(s)[::-1][min(k, len(s)) - 1])
        for 기준, th in (("고정 점수(Train OOF)", thr),
                       ("Train 유병률 상위 k", cut(k_tr)),
                       ("Test 유병률 상위 k", cut(k_te))):
            rows.append({"endpoint": ep, "분할": tag, "기준": 기준,
                         "n": len(y), "양성": k_te,
                         "k": k_tr if 기준 == "Train 유병률 상위 k" else (
                             k_te if 기준 == "Test 유병률 상위 k" else None),
                         "임계값": round(float(th), 6),
                         "AUPRC": round(float(ap(y, s)), 4),
                         "AUROC": round(float(auc(y, s)), 4),
                         **counts(y, s, th)})
        rows_ci.append({
            "endpoint": ep, "분할": tag,
            "모델": f"{sp['모델']} {sp['조합']} {sp['설정']}",
            "n": len(y), "양성": int(y.sum()),
            "양성률": round(float(y.mean()), 4),
            "AUPRC": round(float(ap(y, s)), 4),
            "AUPRC 하한": round(a_lo, 4), "AUPRC 상한": round(a_hi, 4),
            "AUPRC 폭": round(a_hi - a_lo, 4),
            "AUROC": round(float(auc(y, s)), 4),
            "AUROC 하한": round(r_lo, 4), "AUROC 상한": round(r_hi, 4),
            "Train OOF AUPRC": sp["폴드OOF"]["auprc"],
            "임계값": round(thr, 6), **counts(y, s, thr),
        })
    print(f"  {ep} 완료", flush=True)

d = pd.DataFrame(rows_ci)
d.to_csv(MDIR / "Test성능_구간.csv", index=False, encoding="utf-8-sig")
t = pd.DataFrame(rows)
t.to_csv(MDIR / "Test임계값_비교.csv", index=False, encoding="utf-8-sig")
pd.set_option("display.width", 250)
for tag in ("Test1", "Test2", "Test1+2 합산"):
    print(f"\n══ {tag} ══")
    print(d[d.분할 == tag][["endpoint", "n", "양성", "AUPRC", "AUPRC 하한",
                          "AUPRC 상한", "AUPRC 폭", "AUROC", "Train OOF AUPRC",
                          "TP", "FP", "FN", "재현율", "정밀도"]].to_string(index=False))
for 기준 in ("고정 점수(Train OOF)", "Train 유병률 상위 k", "Test 유병률 상위 k"):
    print(f"\n══ Test1+2 합산 · {기준} ══")
    print(t[(t.기준 == 기준) & (t.분할 == "Test1+2 합산")]
          [["endpoint", "n", "양성", "k", "임계값", "예측양성", "TP", "FP", "FN",
            "재현율", "정밀도", "F1"]].to_string(index=False))
print(f"\n저장 · {MDIR / 'Test성능_구간.csv'}"
      f"\n       {MDIR / 'Test임계값_비교.csv'}")
