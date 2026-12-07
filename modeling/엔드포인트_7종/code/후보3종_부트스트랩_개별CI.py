# -*- coding: utf-8 -*-
"""후보 3종 각자의 OOF AUPRC 95% CI — 유효 행 단위 부트스트랩 (B=2000 · seed 42).

`후보3종_부트스트랩.py` 와 같은 재표본(같은 seed · 같은 유효 행 집합)을 쓰되,
1위와의 차가 아니라 **후보 각자의 AP 분포**를 모아 백분위 구간을 낸다.
확정 판정은 짝지은 차의 CI(엔드포인트7종_부트스트랩_후보3종.csv)로 하고,
이 파일은 그림에 세 구간을 그리기 위한 것이다.

출력 — outputs/엔드포인트7종_부트스트랩_후보3종_개별.csv
사용 — python code/후보3종_부트스트랩_개별CI.py <프로젝트 루트>
"""
import pathlib
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

ROOT = pathlib.Path(sys.argv[1])
JOBS = ROOT / "outputs/후보3종_jobs"
B, SEED = 2000, 42
ORDER = ["NR-AR", "NR-AR-LBD", "NR-ER", "NR-ER-LBD",
         "NR-AhR", "NR-Aromatase", "NR-PPAR-gamma"]

c = pd.read_csv(ROOT / "outputs/엔드포인트7종_후보3종.csv")


def oof(ep, combo, model, cfg):
    parts = []
    for f in range(1, 6):
        p = JOBS / f"{ep}_{combo}_{model}_{cfg}_F{f}" / "predictions.csv"
        if not p.is_file():
            return None
        parts.append(pd.read_csv(p, usecols=["mol_id", "y_true", "y_score"]))
    return pd.concat(parts, ignore_index=True).set_index("mol_id")


rows = []
for ep in ORDER:
    data = {}
    for r in c[c.endpoint == ep].itertuples(index=False):
        d = oof(ep, r.조합, r.model, r.설정)
        if d is None:
            print(f"!! {ep} {r.후보} 예측 없음", flush=True)
            continue
        data[r.후보] = (r, d)
    if not data:
        continue

    ids = None
    for w, (r, d) in data.items():
        ids = d.index if ids is None else ids.intersection(d.index)
    ids = pd.Index(sorted(set(ids)))
    y = data["1위"][1].loc[ids].y_true.to_numpy()
    s = {w: d.loc[ids].y_score.to_numpy() for w, (r, d) in data.items()}
    ap = {w: average_precision_score(y, v) for w, v in s.items()}

    rng = np.random.default_rng(SEED)
    n = len(ids)
    dist = {w: [] for w in s}
    for _ in range(B):
        idx = rng.integers(0, n, n)
        yy = y[idx]
        if yy.sum() == 0 or yy.sum() == len(yy):
            continue
        for w in dist:
            dist[w].append(average_precision_score(yy, s[w][idx]))
    for w, (r, d) in data.items():
        a = np.array(dist[w])
        lo, hi = np.percentile(a, [2.5, 97.5])
        rows.append(dict(endpoint=ep, 후보=w, model=r.model, 조합=r.조합,
                         설정=r.설정, 열수=int(r.열수), oof_auprc=ap[w],
                         ci025=lo, ci975=hi, B=len(a), n유효행=n))
    print(f"  {ep} 완료 · 유효 행 {n:,}", flush=True)

out = pd.DataFrame(rows)
out.to_csv(ROOT / "outputs/엔드포인트7종_부트스트랩_후보3종_개별.csv",
           index=False, encoding="utf-8-sig")
pd.set_option("display.width", 220)
print()
print(out.round(4).to_string(index=False))
