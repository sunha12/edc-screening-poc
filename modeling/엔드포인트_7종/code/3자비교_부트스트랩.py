"""확정 7종 · 켐토피아 192열 · 팀원 대표 7종 — 세 모델 짝지은 부트스트랩.

세 모델이 같은 Frozen 5-Fold 의 같은 분자를 예측했으므로 행 단위로 짝지어 비교한다.
자가 두 가지라 둘 다 돌려 결론이 뒤집히는 엔드포인트가 있는지 함께 본다.

  기준 A (내 방식) · 5폴드 예측을 합쳐 AP 한 번 계산 · 층화 없이 행 복원추출 · B 2,000 · seed 42
  기준 B (팀원 방식) · 폴드 안에서 음성·양성 각각 복원추출 · 폴드별 AP 차의 5폴드 평균 · B 1,000 · seed 20261130

입력 · outputs/후보3종_jobs/*/predictions.csv            (확정 7종)
       outputs/켐토피아_EP093/tuning_jobs/*/predictions.csv (켐토피아 192열)
       outputs/팀원_OOF/*.json.gz                         (팀원 대표 7종)
출력 · outputs/3자비교/3자비교_부트스트랩.csv
       outputs/3자비교/3자비교_폴드별.csv

사용 · python code/3자비교_부트스트랩.py <ROOT>
"""
from __future__ import annotations

import gzip
import json
import pathlib
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score as ap

ROOT = pathlib.Path(sys.argv[1])
OUT = ROOT / "outputs" / "3자비교"
OLD_JOBS = ROOT / "outputs" / "후보3종_jobs"
E9_JOBS = ROOT / "outputs" / "켐토피아_EP093" / "tuning_jobs"
TEAM_OOF = ROOT / "outputs" / "팀원_OOF"

B_A, SEED_A = 2000, 42                  # 내 방식
B_B, SEED_B = 1000, 20261130            # 팀원 방식
MODELS = ["RF", "XGB", "SVM", "LR"]

# 팀원 대표 7종 — 받은 04H 노트북 CHOICES 그대로
TEAM = {
    "NR-ER": "NR_ER__E085__RF__CFG010",
    "NR-AR": "NR_AR__E073__RF__CFG002",
    "NR-ER-LBD": "NR_ER_LBD__E083__RF__CFG009",
    "NR-AR-LBD": "NR_AR_LBD__E032__RF__CFG012",
    "NR-Aromatase": "NR_Aromatase__E095__RF__CFG013",
    "NR-AhR": "NR_AhR__E073__RF__CFG000",
    "NR-PPAR-gamma": "NR_PPAR_gamma__E095__RF__CFG000",
}


def from_jobs(jobs: pathlib.Path, ep: str, combo: str, model: str, cfg: str) -> pd.DataFrame:
    """내 폴드 예측 — 폴드 번호를 붙여 이어 붙인다."""
    parts = []
    for d in sorted(jobs.glob(f"{ep}_{combo}_{model}_{cfg}_F*")):
        p = d / "predictions.csv"
        if p.exists():
            q = pd.read_csv(p)
            q["fold"] = int(d.name.rsplit("_F", 1)[1])
            parts.append(q)
    if not parts:
        return pd.DataFrame()
    return pd.concat(parts, ignore_index=True)[["mol_id", "y_true", "y_score", "fold"]]


def from_team(key: str) -> pd.DataFrame:
    """팀원 폴드 예측 — oof/<task_key>.json.gz 5개."""
    parts = []
    for f in range(1, 6):
        o = json.loads(gzip.decompress((TEAM_OOF / f"{key}__F{f}.json.gz").read_bytes()))
        assert o["task_key"] == f"{key}__F{f}", key
        parts.append(pd.DataFrame({"mol_id": o["mol_id"], "y_true": o["y_true"],
                                   "y_score": o["score"], "fold": f}))
    return pd.concat(parts, ignore_index=True)


def ci_pooled(y: np.ndarray, a: np.ndarray, b: np.ndarray) -> tuple[float, float, float]:
    """기준 A · 합친 OOF 에서 AP 차 · 층화 없이 행 복원추출."""
    obs = ap(y, a) - ap(y, b)
    rng = np.random.default_rng(SEED_A)
    n = len(y)
    d = np.empty(B_A)
    for i in range(B_A):
        idx = rng.integers(0, n, n)
        yy = y[idx]
        if yy.sum() == 0 or yy.sum() == n:
            d[i] = np.nan
            continue
        d[i] = ap(yy, a[idx]) - ap(yy, b[idx])
    d = d[~np.isnan(d)]
    return obs, float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def ci_foldwise(j: pd.DataFrame, ca: str, cb: str) -> tuple[float, float, float, int]:
    """기준 B · 폴드별 층화 복원추출 · 폴드 AP 차의 평균."""
    groups, per_fold = [], []
    for _, g in j.groupby("fold"):
        y = g.y_true.to_numpy(int)
        a = g[ca].to_numpy(float)
        b = g[cb].to_numpy(float)
        groups.append((y, a, b, np.flatnonzero(y == 0), np.flatnonzero(y == 1)))
        per_fold.append(ap(y, a) - ap(y, b))
    obs = float(np.mean(per_fold))
    wins = int(sum(1 for v in per_fold if v > 0))
    rng = np.random.default_rng(SEED_B)
    boot = np.empty(B_B)
    for i in range(B_B):
        dd = []
        for y, a, b, i0, i1 in groups:
            ids = np.r_[rng.choice(i0, len(i0), replace=True),
                        rng.choice(i1, len(i1), replace=True)]
            dd.append(ap(y[ids], a[ids]) - ap(y[ids], b[ids]))
        boot[i] = np.mean(dd)
    lo, hi = np.quantile(boot, [0.025, 0.975])
    return obs, float(lo), float(hi), wins


# 환경변수 EDC_확정표 로 출전 모델 표를 바꿔 끼울 수 있다.
# 기본은 내 규칙(CI 동점 중 열 수 최소)으로 고른 엔드포인트7종_튜닝_확정.csv,
# 팀원 조건으로 다시 뽑은 판은 엔드포인트7종_출전_팀원조건.csv 다.
import os as _os
_CONF = ROOT / "outputs" / _os.environ.get("EDC_확정표", "엔드포인트7종_튜닝_확정.csv")
conf = pd.read_csv(_CONF,
                   encoding="utf-8-sig").set_index("endpoint")
e9t = pd.read_csv(ROOT / "outputs" / "켐토피아_EP093" / "엔드포인트7종_튜닝결과.csv",
                  encoding="utf-8-sig")
e9t = e9t[e9t.status == "COMPLETE"]

rows, folds = [], []
for ep in conf.index:
    r = conf.loc[ep]

    # 확정 7종
    fx = from_jobs(OLD_JOBS, ep, r.확정_조합, r.확정_model, r.확정_설정)

    # 켐토피아 192열 — 모델별 최고 CV 설정 중 합친 OOF AP 가 가장 높은 모델
    g = e9t[e9t.endpoint == ep]
    best = None
    for m in MODELS:
        gm = g[g.model == m]
        if gm.empty:
            continue
        cfg = gm.loc[gm.fold_mean_auprc.idxmax()].config_id
        o = from_jobs(E9_JOBS, ep, "EP093", m, cfg)
        if o.empty:
            continue
        s = ap(o.y_true.values, o.y_score.values)
        if best is None or s > best[2]:
            best = (m, cfg, s, o)
    e9m, e9c, _, e9 = best

    # 팀원 대표
    tm = from_team(TEAM[ep])

    j = (fx.rename(columns={"y_score": "s_fx"})
         .merge(e9.rename(columns={"y_score": "s_e9"}), on=["mol_id", "y_true", "fold"],
                validate="one_to_one")
         .merge(tm.rename(columns={"y_score": "s_tm"}), on=["mol_id", "y_true", "fold"],
                validate="one_to_one"))
    assert len(j) == len(fx) == len(e9) == len(tm), f"{ep} 행 불일치"
    assert j.fold.nunique() == 5
    y = j.y_true.to_numpy(int)

    name = {"확정": f"{r.확정_model} {r.확정_조합} {r.확정_설정}",
            "켐토피아": f"{e9m} EP093 {e9c}",
            "팀원": TEAM[ep].split("__", 1)[1].replace("__", " ")}
    col = {"확정": "s_fx", "켐토피아": "s_e9", "팀원": "s_tm"}

    for _, g in j.groupby("fold"):
        folds.append({"endpoint": ep, "fold": int(g.fold.iloc[0]), "n": len(g),
                      "양성": int(g.y_true.sum()),
                      "확정_AP": round(ap(g.y_true, g.s_fx), 6),
                      "켐토피아_AP": round(ap(g.y_true, g.s_e9), 6),
                      "팀원_AP": round(ap(g.y_true, g.s_tm), 6)})

    for lhs, rhs in [("확정", "켐토피아"), ("확정", "팀원"), ("팀원", "켐토피아")]:
        a, b = j[col[lhs]].to_numpy(float), j[col[rhs]].to_numpy(float)
        oa, la, ha = ci_pooled(y, a, b)
        ob, lb, hb, wins = ci_foldwise(j, col[lhs], col[rhs])
        rows.append({
            "endpoint": ep, "비교": f"{lhs} − {rhs}",
            "좌": name[lhs], "우": name[rhs],
            "A_관측차": round(oa, 4), "A_ci025": round(la, 4), "A_ci975": round(ha, 4),
            "A_CI0포함": bool(la <= 0 <= ha),
            "B_관측차": round(ob, 4), "B_ci025": round(lb, 4), "B_ci975": round(hb, 4),
            "B_CI0포함": bool(lb <= 0 <= hb),
            "B_우세폴드": f"{wins}/5",
            "두기준_일치": bool((la <= 0 <= ha) == (lb <= 0 <= hb)),
            "n행": len(j), "B_A": B_A, "seed_A": SEED_A, "B_B": B_B, "seed_B": SEED_B,
        })
        print(f"  {ep:14s} {lhs:5s}−{rhs:5s}  A {oa:+.4f} [{la:+.4f},{ha:+.4f}] "
              f"{'0포함' if la <= 0 <= ha else '0제외'}   "
              f"B {ob:+.4f} [{lb:+.4f},{hb:+.4f}] {'0포함' if lb <= 0 <= hb else '0제외'}  {wins}/5")

OUT.mkdir(parents=True, exist_ok=True)
d = pd.DataFrame(rows)
d.to_csv(OUT / "3자비교_부트스트랩.csv", index=False, encoding="utf-8-sig")
pd.DataFrame(folds).to_csv(OUT / "3자비교_폴드별.csv", index=False, encoding="utf-8-sig")
print(f"\n두 기준 판정 불일치 {int((~d.두기준_일치).sum())} / {len(d)} 쌍")
print(f"저장 · {OUT}")
