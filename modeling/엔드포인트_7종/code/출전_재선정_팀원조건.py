# -*- coding: utf-8 -*-
"""내 출전 모델을 팀원 조건으로 다시 뽑는다.

지금까지 비교에 들어간 확정 7종은 내 규칙 — 「95% CI 가 0 을 포함하는 후보 중
열 수 최소」 — 로 고른 것이다. 팀원은 자기 격자에서 성능 위주로 골랐으므로
선정 철학이 서로 달랐다. 여기서는 **내 후보 3종 안에서만** 팀원 조건을
적용한다. 팀원 모델은 보지 않으므로 결과를 보고 유리한 쪽을 집는 게 아니다.

  ① 예측 성능   후보끼리 짝지은 부트스트랩 95% CI · 유의하게 진 후보 탈락
  ② 강건성      Fold SD · Min · Range 의 다수결 · 갈리면 ③ 으로
  ③ 복잡도      Feature 수 (적은 쪽)
  ④ Screening   F1 @0.5 (높은 쪽)

입력 · outputs/후보3종_jobs/<ep>_<조합>_<model>_<설정>_F1~F5/predictions.csv
       outputs/엔드포인트7종_튜닝결과.csv       (열 수)
       outputs/엔드포인트7종_튜닝_확정.csv      (지금 출전 중인 모델 · 대조용)
출력 · outputs/엔드포인트7종_출전_팀원조건.csv

사용 · python code/출전_재선정_팀원조건.py <ROOT>
"""
from __future__ import annotations

import ctypes
import pathlib
import re
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score as ap

try:
    ctypes.windll.kernel32.SetPriorityClass(
        ctypes.windll.kernel32.GetCurrentProcess(), 0x00004000)
except Exception:
    pass

ROOT = pathlib.Path(sys.argv[1])
JOBS = ROOT / "outputs" / "후보3종_jobs"
B, SEED = 2000, 42
ORDER = ["NR-AR", "NR-AR-LBD", "NR-ER", "NR-ER-LBD",
         "NR-AhR", "NR-Aromatase", "NR-PPAR-gamma"]

tun = pd.read_csv(ROOT / "outputs" / "엔드포인트7종_튜닝결과.csv", encoding="utf-8-sig")
NCOL = {(r.endpoint, r.endpoint_combination_id, r.model, r.config_id): int(r.n_features)
        for r in tun.itertuples(index=False)}
now = pd.read_csv(ROOT / "outputs" / "엔드포인트7종_튜닝_확정.csv",
                  encoding="utf-8-sig").set_index("endpoint")


def candidates(ep: str) -> list[tuple[str, str, str]]:
    """후보3종_jobs 폴더 이름에서 그 엔드포인트의 후보를 읽는다."""
    seen = {}
    for d in JOBS.glob(f"{ep}_*_F1"):
        m = re.fullmatch(rf"{re.escape(ep)}_(EP\d+)_(\w+?)_(CFG\d+)_F1", d.name)
        if m:
            seen[m.groups()] = True
    return sorted(seen)


def oof(ep, combo, model, cfg) -> pd.DataFrame:
    return pd.concat(
        [pd.read_csv(JOBS / f"{ep}_{combo}_{model}_{cfg}_F{f}" / "predictions.csv")
         .assign(fold=f) for f in range(1, 6)], ignore_index=True)


def f1_at(y, s, thr=0.5) -> float:
    yh, yb = s >= thr, y.astype(bool)
    tp, fp = int((yb & yh).sum()), int((~yb & yh).sum())
    fn = int((yb & ~yh).sum())
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return 2 * p * r / (p + r) if p + r else 0.0


def least(d):
    lo = min(d.values())
    return [k for k, v in d.items() if round(v, 4) == round(lo, 4)]


def most(d):
    hi = max(d.values())
    return [k for k, v in d.items() if round(v, 4) == round(hi, 4)]


rows, detail = [], []
for ep in ORDER:
    cands = candidates(ep)
    D = {c: oof(ep, *c) for c in cands}
    base = D[cands[0]][["mol_id", "y_true"]].copy()
    base["mol_id"] = base.mol_id.astype(str)
    S = {}
    for c in cands:
        d = D[c].copy()
        d["mol_id"] = d.mol_id.astype(str)
        S[c] = base.merge(d[["mol_id", "y_score"]], on="mol_id",
                          validate="one_to_one").y_score.to_numpy(float)
    y = base.y_true.to_numpy()

    folds = {c: D[c].groupby("fold").apply(
        lambda x: ap(x.y_true, x.y_score), include_groups=False).to_numpy() for c in cands}
    aupr = {c: float(folds[c].mean()) for c in cands}
    sd = {c: float(folds[c].std(ddof=1)) for c in cands}
    mn = {c: float(folds[c].min()) for c in cands}
    rg = {c: float(folds[c].max() - folds[c].min()) for c in cands}
    nc = {c: NCOL[(ep,) + c] for c in cands}
    f1 = {c: f1_at(y, S[c]) for c in cands}

    # ① 성능 — 짝지은 부트스트랩, 유의하게 진 후보 탈락
    rng = np.random.default_rng(SEED)
    n = len(y)
    idx = rng.integers(0, n, size=(B, n))
    beaten, sig = set(), []
    for i, a in enumerate(cands):
        for b in cands[i + 1:]:
            d = np.array([ap(y[k], S[a][k]) - ap(y[k], S[b][k]) for k in idx])
            lo, hi = np.percentile(d, [2.5, 97.5])
            if lo <= 0 <= hi:
                continue
            obs = ap(y, S[a]) - ap(y, S[b])
            win, lose = (a, b) if obs > 0 else (b, a)
            beaten.add(lose)
            sig.append(f"{win[0]} {win[2]} > {lose[0]} {lose[2]}")
    alive = [c for c in cands if c not in beaten]

    if len(alive) == 1:
        pick, step = alive[0], "① 성능 · 통계"
    else:
        sub = {"SD": least({c: sd[c] for c in alive}),
               "Min": most({c: mn[c] for c in alive}),
               "Range": least({c: rg[c] for c in alive})}
        tally = {c: sum(c in v for v in sub.values()) for c in alive}
        rob = most(tally)
        pick, step = None, ""
        for key, cand, label in (("②", rob, f"② 강건성"),
                                 ("③", least({c: nc[c] for c in alive}), "③ 열 수"),
                                 ("④", most({c: f1[c] for c in alive}), "④ F1@0.5")):
            if len(cand) == 1:
                pick = cand[0]
                step = f"{label} ({tally[pick]}/3 지표)" if key == "②" else label
                break
        if pick is None:
            pick, step = alive[0], "모두 동점"

    cur = (now.loc[ep, "확정_조합"], now.loc[ep, "확정_model"], now.loc[ep, "확정_설정"])
    rows.append({
        "endpoint": ep,
        "출전_조합": pick[0], "출전_model": pick[1], "출전_설정": pick[2],
        "출전_열수": nc[pick], "출전_AUPRC": round(aupr[pick], 4),
        "출전_SD": round(sd[pick], 4), "출전_Min": round(mn[pick], 4),
        "출전_Range": round(rg[pick], 4), "출전_F1": round(f1[pick], 4),
        "결정 단계": step, "① 유의쌍": " · ".join(sig) or "없음",
        "기존 확정": f"{cur[1]} {cur[0]} {cur[2]}",
        "기존 열수": nc.get((cur[0], cur[1], cur[2]), -1),
        "바뀜": "교체" if (pick[0], pick[1], pick[2]) != cur else "그대로",
    })
    for c in cands:
        detail.append({"endpoint": ep, "후보": f"{c[1]} {c[0]} {c[2]}",
                       "열수": nc[c], "AUPRC": round(aupr[c], 4),
                       "SD": round(sd[c], 4), "Min": round(mn[c], 4),
                       "Range": round(rg[c], 4), "F1@0.5": round(f1[c], 4),
                       "①탈락": "탈락" if c in beaten else "",
                       "선정": "★" if c == pick else ""})
    print(f"  {ep:14} {rows[-1]['출전_model']} {rows[-1]['출전_조합']} "
          f"{rows[-1]['출전_설정']} ({nc[pick]:,}열) · {step} · {rows[-1]['바뀜']}",
          flush=True)

d = pd.DataFrame(rows)
out = ROOT / "outputs" / "엔드포인트7종_출전_팀원조건.csv"
d.to_csv(out, index=False, encoding="utf-8-sig")
dd = pd.DataFrame(detail)
dd.to_csv(ROOT / "outputs" / "엔드포인트7종_출전_후보상세.csv",
          index=False, encoding="utf-8-sig")

pd.set_option("display.width", 250)
print("\n══ 후보별 상세 ══")
print(dd.to_string(index=False))
print("\n══ 출전 모델 ══")
print(d[["endpoint", "출전_model", "출전_조합", "출전_설정", "출전_열수",
         "출전_AUPRC", "결정 단계", "기존 확정", "기존 열수", "바뀜"]].to_string(index=False))
print(f"\n교체 {int((d.바뀜 == '교체').sum())} / 7")
print(f"저장 · {out}")
