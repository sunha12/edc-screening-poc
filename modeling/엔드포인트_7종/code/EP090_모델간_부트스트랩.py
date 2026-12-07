# -*- coding: utf-8 -*-
"""지정 조합(EP090 — D_CT 18 + F 7 + M_B 156) 안에서 네 알고리즘을 통계 비교한다.

엔드포인트마다 모델별 최고 설정을 하나씩 골라 5-fold OOF 예측을 모으고,
OOF AUPRC 가 가장 높은 모델을 기준으로 행 단위 paired bootstrap 을 돌린다.
비교 단위가 「조합 후보」가 아니라 **알고리즘**이라는 점만 후보3종 쪽과 다르다.

  python code/EP090_모델간_부트스트랩.py <PROJ_ROOT> <OUT_DIR>
"""
import pathlib
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

ROOT = pathlib.Path(sys.argv[1])
OUT = pathlib.Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "outputs/켐토피아_EP090"
JOBS = OUT / "tuning_jobs"
B, SEED = 2000, 42
ORDER = ["NR-AR", "NR-AR-LBD", "NR-AhR", "NR-Aromatase", "NR-ER",
         "NR-ER-LBD", "NR-PPAR-gamma"]
MODELS = ["RF", "XGB", "SVM", "LR"]

t = pd.read_csv(OUT / "엔드포인트7종_튜닝결과.csv")
t = t[t.status == "COMPLETE"]


def oof(ep, combo, model, cfg):
    parts = []
    for f in range(1, 6):
        p = JOBS / f"{ep}_{combo}_{model}_{cfg}_F{f}" / "predictions.csv"
        if not p.is_file():
            return None
        parts.append(pd.read_csv(p, usecols=["mol_id", "y_true", "y_score"]))
    return pd.concat(parts, ignore_index=True).set_index("mol_id")


pair, solo = [], []
for ep in ORDER:
    g = t[t.endpoint == ep]
    best, data = {}, {}
    for m in MODELS:
        gm = g[g.model == m]
        if not len(gm):
            continue
        r = gm.loc[gm.fold_mean_auprc.idxmax()]
        d = oof(ep, r.endpoint_combination_id, m, r.config_id)
        if d is None:
            print(f"!! {ep} {m} 예측 없음", flush=True)
            continue
        best[m], data[m] = r, d
    if len(data) < 2:
        continue

    ids = None
    for d in data.values():
        ids = d.index if ids is None else ids.intersection(d.index)
    ids = pd.Index(sorted(set(ids)))
    y = data[next(iter(data))].loc[ids].y_true.to_numpy()
    s = {m: d.loc[ids].y_score.to_numpy() for m, d in data.items()}
    ap = {m: average_precision_score(y, v) for m, v in s.items()}
    ref = max(ap, key=ap.get)

    rng = np.random.default_rng(SEED)
    n = len(ids)
    dl = {m: [] for m in s if m != ref}
    own = {m: [] for m in s}
    for _ in range(B):
        idx = rng.integers(0, n, n)
        yy = y[idx]
        if yy.sum() == 0 or yy.sum() == len(yy):
            continue
        a = {m: average_precision_score(yy, v[idx]) for m, v in s.items()}
        for m in own:
            own[m].append(a[m])
        for m in dl:
            dl[m].append(a[ref] - a[m])

    for m in MODELS:
        if m not in data:
            continue
        r = best[m]
        lo_o, hi_o = np.percentile(own[m], [2.5, 97.5])
        solo.append(dict(endpoint=ep, model=m, 설정=r.config_id,
                         cv_auprc=float(r.fold_mean_auprc),
                         oof_auprc=ap[m], ci025=lo_o, ci975=hi_o,
                         n행=n, B=len(own[m])))
        if m == ref:
            pair.append(dict(endpoint=ep, model=m, 설정=r.config_id,
                             cv_auprc=float(r.fold_mean_auprc),
                             oof_auprc=ap[m], 관측차=0.0, ci025=np.nan,
                             ci975=np.nan, CI0포함=True, 기준=True,
                             n행=n, B=B))
            continue
        dd = np.asarray(dl[m])
        lo, hi = np.percentile(dd, [2.5, 97.5])
        pair.append(dict(endpoint=ep, model=m, 설정=r.config_id,
                         cv_auprc=float(r.fold_mean_auprc),
                         oof_auprc=ap[m], 관측차=ap[ref] - ap[m],
                         ci025=lo, ci975=hi, CI0포함=bool(lo <= 0 <= hi),
                         기준=False, n행=n, B=len(dd)))
    print(f"  {ep} 기준 {ref} · 행 {n:,}", flush=True)

pd.DataFrame(pair).to_csv(OUT / "EP090_모델간_부트스트랩.csv",
                          index=False, encoding="utf-8-sig")
pd.DataFrame(solo).to_csv(OUT / "EP090_모델별_개별CI.csv",
                          index=False, encoding="utf-8-sig")
print("\n저장 · EP090_모델간_부트스트랩.csv · EP090_모델별_개별CI.csv")
