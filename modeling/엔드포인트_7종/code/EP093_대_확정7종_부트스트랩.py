"""95조합 확정 7종 vs 켐토피아 EP093 최고치 — 짝지은 행 수준 부트스트랩.

기준은 기존 선정 결과(확정·최고)이고, 후보는 EP093(D_CT 18 + F 7 + M_CT 167 = 192열)
안에서 pooled OOF AP 가 가장 높은 모델이다. Δ = AP(기준) − AP(EP093) 이므로
Δ 가 양수면 기존 선정이 높다. 95% CI 가 0 을 품으면 둘은 구분되지 않는다.

사용 · python code/EP093_대_확정7종_부트스트랩.py <ROOT>
"""
from __future__ import annotations

import pathlib
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

ROOT = pathlib.Path(sys.argv[1])
OLD_JOBS = ROOT / "outputs" / "후보3종_jobs"
NEW_OUT = ROOT / "outputs" / "켐토피아_EP093"
NEW_JOBS = NEW_OUT / "tuning_jobs"
B, SEED = 2000, 42
MODELS = ["RF", "XGB", "SVM", "LR"]


def oof(jobs: pathlib.Path, ep: str, combo: str, model: str, cfg: str) -> pd.Series:
    """5 폴드 predictions.csv 를 이어 붙여 mol_id 색인 점수를 낸다."""
    parts = []
    for d in sorted(jobs.glob(f"{ep}_{combo}_{model}_{cfg}_F*")):
        p = d / "predictions.csv"
        if p.exists():
            parts.append(pd.read_csv(p))
    if not parts:
        return pd.Series(dtype=float)
    df = pd.concat(parts, ignore_index=True)
    return df.set_index("mol_id")[["y_true", "y_score"]]


def paired_ci(y: np.ndarray, a: np.ndarray, b: np.ndarray) -> tuple[float, float, float]:
    """Δ = AP(a) − AP(b) 의 관측차와 95% percentile CI."""
    obs = average_precision_score(y, a) - average_precision_score(y, b)
    rng = np.random.default_rng(SEED)
    n = len(y)
    d = np.empty(B)
    for i in range(B):
        idx = rng.integers(0, n, n)
        yy = y[idx]
        if yy.sum() == 0 or yy.sum() == n:      # 한쪽만 뽑히면 AP 가 정의되지 않는다
            d[i] = np.nan
            continue
        d[i] = (average_precision_score(yy, a[idx])
                - average_precision_score(yy, b[idx]))
    d = d[~np.isnan(d)]
    return obs, float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


conf = pd.read_csv(ROOT / "outputs" / "엔드포인트7종_튜닝_확정.csv", encoding="utf-8-sig")
new = pd.read_csv(NEW_OUT / "엔드포인트7종_튜닝결과.csv", encoding="utf-8-sig")
new = new[new.status == "COMPLETE"]

rows = []
for r in conf.itertuples(index=False):
    ep = r.endpoint

    # EP093 쪽 — 모델별 최고 설정을 CV 로 고른 뒤 pooled OOF AP 가 가장 높은 모델
    g = new[new.endpoint == ep]
    best = None
    for m in MODELS:
        gm = g[g.model == m]
        if gm.empty:
            continue
        cfg = gm.loc[gm.fold_mean_auprc.idxmax()].config_id
        o = oof(NEW_JOBS, ep, "EP093", m, cfg)
        if o.empty:
            continue
        ap = average_precision_score(o.y_true.values, o.y_score.values)
        if best is None or ap > best[2]:
            best = (m, cfg, ap, o)
    if best is None:
        print(f"{ep} · EP093 예측 없음 — 건너뜀")
        continue
    nm, ncfg, nap, no = best

    for 역할, model, combo, cfg, 열수 in [
        ("확정", r.확정_model, r.확정_조합, r.확정_설정, int(r.확정_열수)),
        ("최고", r.최고_model, r.최고_조합, r.최고_설정, int(r.최고_열수)),
    ]:
        oo = oof(OLD_JOBS, ep, combo, model, cfg)
        if oo.empty:
            print(f"{ep} · {역할} {combo} {model} {cfg} 예측 없음 — 건너뜀")
            continue

        j = oo.join(no, how="inner", lsuffix="_old", rsuffix="_new")
        assert (j.y_true_old == j.y_true_new).all(), f"{ep} {역할} 라벨 불일치"
        y = j.y_true_old.values.astype(int)
        obs, lo, hi = paired_ci(y, j.y_score_old.values, j.y_score_new.values)

        rows.append({
            "endpoint": ep, "역할": 역할,
            "기준_model": model, "기준_조합": combo, "기준_설정": cfg, "기준_열수": 열수,
            "기준_OOF_AP": round(average_precision_score(y, j.y_score_old.values), 4),
            "EP093_model": nm, "EP093_설정": ncfg, "EP093_열수": 192,
            "EP093_OOF_AP": round(average_precision_score(y, j.y_score_new.values), 4),
            "관측차": round(obs, 4), "ci025": round(lo, 4), "ci975": round(hi, 4),
            "CI0포함": bool(lo <= 0 <= hi),
            "n행": len(j), "n행_기준측": len(oo), "n행_EP093측": len(no),
            "B": B, "seed": SEED,
        })
        print(f"  {ep:14s} {역할} {model} {combo} {열수}열 vs EP093 {nm} 192열 · 행 {len(j):,}")

out = pd.DataFrame(rows)
p = NEW_OUT / "EP093_대_확정7종_부트스트랩.csv"
out.to_csv(p, index=False, encoding="utf-8-sig")
print(f"\n저장 · {p.name}")
