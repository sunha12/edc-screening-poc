# -*- coding: utf-8 -*-
"""후보 3종 — 1위를 기준으로 한 화합물 단위 paired bootstrap (B=2000 · seed 42)."""
import sys, pathlib, json
import numpy as np, pandas as pd
from sklearn.metrics import average_precision_score

ROOT = pathlib.Path(sys.argv[1])
JOBS = ROOT / "outputs/후보3종_jobs"
B, SEED = 2000, 42
ORDER = ["NR-AR", "NR-AR-LBD", "NR-AhR", "NR-Aromatase", "NR-ER",
         "NR-ER-LBD", "NR-PPAR-gamma"]

c = pd.read_csv(ROOT / "outputs/엔드포인트7종_후보3종.csv")
fold = pd.read_csv(ROOT / "outputs/엔드포인트7종_튜닝_fold.csv")
fold = fold.set_index(["endpoint", "endpoint_combination_id", "model",
                       "config_id", "fold"])


def oof(ep, combo, model, cfg):
    parts, chk = [], []
    for f in range(1, 6):
        jid = f"{ep}_{combo}_{model}_{cfg}_F{f}"
        p = JOBS / jid / "predictions.csv"
        if not p.is_file():
            return None, None
        d = pd.read_csv(p, usecols=["mol_id", "y_true", "y_score"])
        parts.append(d)
        got = average_precision_score(d.y_true.to_numpy(), d.y_score.to_numpy())
        want = float(fold.loc[(ep, combo, model, cfg, f), "auprc"])
        chk.append((f, got, want, abs(got - want)))
    return pd.concat(parts, ignore_index=True).set_index("mol_id"), chk


rows, checks = [], []
for ep in ORDER:
    g = c[c.endpoint == ep]
    data = {}
    for r in g.itertuples(index=False):
        d, chk = oof(ep, r.조합, r.model, r.설정)
        if d is None:
            print(f"!! {ep} {r.후보} 예측 없음", flush=True); continue
        data[r.후보] = (r, d)
        for f, got, want, dev in chk:
            checks.append(dict(endpoint=ep, 후보=r.후보, fold=f,
                               재실행=got, 기존=want, 차=dev))
    if "1위" not in data:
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
    dl = {w: [] for w in s if w != "1위"}
    for _ in range(B):
        idx = rng.integers(0, n, n)
        yy = y[idx]
        if yy.sum() == 0 or yy.sum() == len(yy):
            continue
        a0 = average_precision_score(yy, s["1위"][idx])
        for w in dl:
            dl[w].append(a0 - average_precision_score(yy, s[w][idx]))
    for w, (r, d) in data.items():
        if w == "1위":
            rows.append(dict(endpoint=ep, 후보=w, model=r.model, 조합=r.조합,
                             설정=r.설정, cv_auprc=float(r.auprc),
                             oof_auprc=ap[w], 열수=int(r.열수), 관측차=0.0,
                             ci025=np.nan, ci975=np.nan, CI0포함=True,
                             n화합물=n, B=B, 기준=True))
            continue
        dd = np.array(dl[w])
        lo, hi = np.percentile(dd, [2.5, 97.5])
        rows.append(dict(endpoint=ep, 후보=w, model=r.model, 조합=r.조합,
                         설정=r.설정, cv_auprc=float(r.auprc),
                         oof_auprc=ap[w], 열수=int(r.열수),
                         관측차=ap["1위"] - ap[w], ci025=lo, ci975=hi,
                         CI0포함=bool(lo <= 0 <= hi), n화합물=n, B=len(dd),
                         기준=False))
    print(f"  {ep} 완료 · 화합물 {n:,}", flush=True)

out = pd.DataFrame(rows)
out.to_csv(ROOT / "outputs/엔드포인트7종_부트스트랩_후보3종.csv",
           index=False, encoding="utf-8-sig")
ck = pd.DataFrame(checks)
ck.to_csv(ROOT / "outputs/엔드포인트7종_후보3종_재현검증.csv",
          index=False, encoding="utf-8-sig")
pd.set_option("display.width", 250)
print()
print(out.round(4).to_string(index=False))
print()
print(f"재현 검증 · fold {len(ck)}건 · 최대 오차 {ck.차.max():.3e}")
print("CI 가 0 을 포함하지 않는 건:",
      int((~out[~out.기준].CI0포함).sum()), "/", int((~out.기준).sum()))
