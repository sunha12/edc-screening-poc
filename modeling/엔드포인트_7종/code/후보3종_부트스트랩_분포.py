# -*- coding: utf-8 -*-
"""짝지은 차의 부트스트랩 분포를 그대로 저장한다 (B=2000 · seed 42).

`후보3종_부트스트랩.py` 와 같은 재표본에서 나온 1위 − 후보 차를 재표본마다
그대로 남긴다. 그림(히스토그램)에서 쓴다.

출력 — outputs/엔드포인트7종_부트스트랩_차분포.csv  (endpoint · 후보 · i · 차)
사용 — python code/후보3종_부트스트랩_분포.py <프로젝트 루트>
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
        data[r.후보] = d
    if "1위" not in data:
        continue

    ids = None
    for w, d in data.items():
        ids = d.index if ids is None else ids.intersection(d.index)
    ids = pd.Index(sorted(set(ids)))
    y = data["1위"].loc[ids].y_true.to_numpy()
    s = {w: d.loc[ids].y_score.to_numpy() for w, d in data.items()}

    rng = np.random.default_rng(SEED)
    n, i = len(ids), 0
    for _ in range(B):
        idx = rng.integers(0, n, n)
        yy = y[idx]
        if yy.sum() == 0 or yy.sum() == len(yy):
            continue
        a0 = average_precision_score(yy, s["1위"][idx])
        for w in s:
            if w == "1위":
                continue
            rows.append((ep, w, i,
                         a0 - average_precision_score(yy, s[w][idx])))
        i += 1
    print(f"  {ep} 완료 · 재표본 {i:,}", flush=True)

out = pd.DataFrame(rows, columns=["endpoint", "후보", "i", "차"])
out.to_csv(ROOT / "outputs/엔드포인트7종_부트스트랩_차분포.csv",
           index=False, encoding="utf-8-sig")
print(out.groupby(["endpoint", "후보"]).차.describe()[
    ["count", "mean", "min", "max"]].round(4).to_string())
