# -*- coding: utf-8 -*-
"""후보 3종의 OOF 혼동행렬 — 임계값 0.5 (fold 예측을 모두 모아 한 번에 센다).

출력 — outputs/엔드포인트7종_후보3종_혼동행렬.csv
사용 — python code/후보3종_혼동행렬.py <프로젝트 루트>
"""
import pathlib
import sys

import pandas as pd

ROOT = pathlib.Path(sys.argv[1])
JOBS = ROOT / "outputs/후보3종_jobs"
THR = 0.5
ORDER = ["NR-AR", "NR-AR-LBD", "NR-ER", "NR-ER-LBD",
         "NR-AhR", "NR-Aromatase", "NR-PPAR-gamma"]

c = pd.read_csv(ROOT / "outputs/엔드포인트7종_후보3종.csv")
rows = []
for ep in ORDER:
    for r in c[c.endpoint == ep].itertuples(index=False):
        parts = []
        for f in range(1, 6):
            p = JOBS / f"{ep}_{r.조합}_{r.model}_{r.설정}_F{f}" / "predictions.csv"
            if not p.is_file():
                parts = None
                break
            parts.append(pd.read_csv(p, usecols=["y_true", "y_score"]))
        if parts is None:
            print(f"!! {ep} {r.후보} 예측 없음", flush=True)
            continue
        d = pd.concat(parts, ignore_index=True)
        yh = (d.y_score >= THR)
        y = d.y_true.astype(bool)
        tp = int((y & yh).sum())
        fp = int((~y & yh).sum())
        fn = int((y & ~yh).sum())
        tn = int((~y & ~yh).sum())
        rows.append(dict(endpoint=ep, 후보=r.후보, model=r.model, 조합=r.조합,
                         설정=r.설정, 임계값=THR, TP=tp, FP=fp, FN=fn, TN=tn,
                         정밀도=tp / (tp + fp) if tp + fp else 0.0,
                         재현율=tp / (tp + fn) if tp + fn else 0.0))

out = pd.DataFrame(rows)
out.to_csv(ROOT / "outputs/엔드포인트7종_후보3종_혼동행렬.csv",
           index=False, encoding="utf-8-sig")
pd.set_option("display.width", 220)
print(out.round(4).to_string(index=False))
