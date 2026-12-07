# -*- coding: utf-8 -*-
"""오버럴 선정 기준 ②번 — 「어디서 틀리는가」를 엔드포인트 7종에 그대로 적용한다.

`모델링/모델_3종_비교/docs/3모델_비교_결과.md` 5장과 같은 검정이다.

  1. 유병률 임계값(양성 수 k 번째)으로 세 모델의 맞/틀림을 분자마다 센다.
  2. 세 모델이 모두 맞춘 분자를 **기준 모집단**으로 둔다.
  3. 한 모델만 틀린 분자 n 건의 물성 평균을, 기준 모집단에서 n 건을 2,000번
     뽑아 만든 분포와 대조한다. 95% 구간 밖이면 그 모델의 **고유 약점**이다.

오버럴 때와 다른 점 하나 — 그쪽은 Validation 1,127 한 벌이었고 여기는 5폴드
OOF 다. 분자마다 점수가 한 번씩만 있으므로 같은 방식으로 셀 수 있다.

입력 · outputs/후보3종_jobs · outputs/켐토피아_EP093/tuning_jobs · outputs/팀원_OOF
       data/원본/prepared.parquet
출력 · outputs/3자비교/3자비교_오류분해.csv
       outputs/3자비교/3자비교_고유약점.csv

사용 · python code/3자비교_오분류성격.py <ROOT>
"""
from __future__ import annotations

import ctypes
import gzip
import json
import pathlib
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score as ap

try:  # 작업 PC 가 느려지지 않게 한 단계 낮춘다 (Windows)
    ctypes.windll.kernel32.SetPriorityClass(
        ctypes.windll.kernel32.GetCurrentProcess(), 0x00004000)
except Exception:
    pass

ROOT = pathlib.Path(sys.argv[1])
OUT = ROOT / "outputs" / "3자비교"
OLD_JOBS = ROOT / "outputs" / "후보3종_jobs"
E9_JOBS = ROOT / "outputs" / "켐토피아_EP093" / "tuning_jobs"
TEAM_OOF = ROOT / "outputs" / "팀원_OOF"
MODELS = ["RF", "XGB", "SVM", "LR"]
B, SEED = 2000, 42

ORDER = ["NR-AR", "NR-AR-LBD", "NR-ER", "NR-ER-LBD",
         "NR-AhR", "NR-Aromatase", "NR-PPAR-gamma"]
WHO = ["확정 7종", "팀원 대표 7종", "켐토피아 192열"]

TEAM = {
    "NR-ER": "NR_ER__E085__RF__CFG010",
    "NR-AR": "NR_AR__E073__RF__CFG002",
    "NR-ER-LBD": "NR_ER_LBD__E083__RF__CFG009",
    "NR-AR-LBD": "NR_AR_LBD__E032__RF__CFG012",
    "NR-Aromatase": "NR_Aromatase__E095__RF__CFG013",
    "NR-AhR": "NR_AhR__E073__RF__CFG000",
    "NR-PPAR-gamma": "NR_PPAR_gamma__E095__RF__CFG000",
}

# 오버럴 4-4 와 같은 축 + 라벨 품질 두 가지 (4-3)
AXES = ["desc_MW", "desc_logP", "desc_TPSA", "desc_HBD", "desc_HBA",
        "desc_RotBonds", "desc_AromaticRings", "desc_FractionCSP3",
        "desc_HeavyAtoms", "라벨_Medium비율", "측정_endpoint수"]
AXKO = {"desc_MW": "MW", "desc_logP": "logP", "desc_TPSA": "TPSA",
        "desc_HBD": "HBD", "desc_HBA": "HBA", "desc_RotBonds": "RotBonds",
        "desc_AromaticRings": "방향족 고리", "desc_FractionCSP3": "CSP3 비율",
        "desc_HeavyAtoms": "HeavyAtoms", "라벨_Medium비율": "Medium 라벨 비율",
        "측정_endpoint수": "측정된 endpoint 수"}


def from_jobs(jobs, ep, combo, model, cfg):
    parts = []
    for d in sorted(jobs.glob(f"{ep}_{combo}_{model}_{cfg}_F*")):
        p = d / "predictions.csv"
        if p.exists():
            parts.append(pd.read_csv(p))
    if not parts:
        return pd.DataFrame()
    return pd.concat(parts, ignore_index=True)[["mol_id", "y_true", "y_score"]]


def from_team(key):
    parts = []
    for f in range(1, 6):
        o = json.loads(gzip.decompress((TEAM_OOF / f"{key}__F{f}.json.gz").read_bytes()))
        parts.append(pd.DataFrame({"mol_id": o["mol_id"], "y_true": o["y_true"],
                                   "y_score": o["score"]}))
    return pd.concat(parts, ignore_index=True)


def topk_pred(y, s):
    """유병률 임계값 — 양성 수 k 번째에서 자른다."""
    return s >= float(np.sort(s)[::-1][int(y.sum()) - 1])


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

prep = pd.read_parquet(
    ROOT / "data" / "원본" / "prepared.parquet",
    columns=["mol_id", "label_confidence", "label_measured_count"]
            + [c for c in AXES if c.startswith("desc_")])
prep["mol_id"] = prep.mol_id.astype(str)
prep["라벨_Medium비율"] = (prep.label_confidence.astype(str)
                        .str.lower().eq("medium")).astype(float)
prep["측정_endpoint수"] = prep.label_measured_count.astype(float)
prep = prep.drop_duplicates("mol_id").set_index("mol_id")

rng = np.random.default_rng(SEED)
split_rows, weak_rows = [], []

for ep in ORDER:
    r = conf.loc[ep]
    d = {"확정 7종": from_jobs(OLD_JOBS, ep, r.확정_조합, r.확정_model, r.확정_설정)}

    best = None
    g = e9t[e9t.endpoint == ep]
    for m in MODELS:
        gm = g[g.model == m]
        if gm.empty:
            continue
        cfg = gm.loc[gm.fold_mean_auprc.idxmax()].config_id
        o = from_jobs(E9_JOBS, ep, "EP093", m, cfg)
        if o.empty:
            continue
        sc = ap(o.y_true.values, o.y_score.values)
        if best is None or sc > best[0]:
            best = (sc, o)
    d["켐토피아 192열"] = best[1]
    d["팀원 대표 7종"] = from_team(TEAM[ep])

    for k in d:
        d[k]["mol_id"] = d[k].mol_id.astype(str)

    j = d["확정 7종"].rename(columns={"y_score": "s0"})
    j = j.merge(d["팀원 대표 7종"].rename(columns={"y_score": "s1"})[["mol_id", "s1"]],
                on="mol_id", validate="one_to_one")
    j = j.merge(d["켐토피아 192열"].rename(columns={"y_score": "s2"})[["mol_id", "s2"]],
                on="mol_id", validate="one_to_one")

    y = j.y_true.to_numpy().astype(bool)
    ok = np.column_stack([topk_pred(y, j[c].to_numpy(float)) == y
                          for c in ("s0", "s1", "s2")])
    nwrong = (~ok).sum(axis=1)

    # ── 오류 분해 (오버럴 3장)
    for lab, mask in (("셋 다 틀림", nwrong == 3), ("둘이 틀림", nwrong == 2),
                      ("하나만 틀림", nwrong == 1), ("셋 다 맞춤", nwrong == 0)):
        split_rows.append({"endpoint": ep, "구분": lab,
                           "실제 양성": int((mask & y).sum()),
                           "실제 음성": int((mask & ~y).sum()),
                           "계": int(mask.sum())})

    # ── 모델별 고유 약점 (오버럴 5장)
    # 기준 모집단 두 가지
    #  쉬움  오버럴 문서가 쓴 그대로 — 셋 다 맞춘 분자
    #  경계  한 모델만 틀린 분자 전체 — 「경계에 있다」는 성질을 상쇄하고
    #        **그 모델만의 성향**을 남긴다. 아래 해석은 이쪽을 본다
    BASES = {"쉬움": np.flatnonzero(nwrong == 0),
             "경계": np.flatnonzero(nwrong == 1)}
    P = prep.reindex(j.mol_id.to_numpy())
    for i, who in enumerate(WHO):
        only = np.flatnonzero((nwrong == 1) & ~ok[:, i])
        n = len(only)
        if n == 0:
            continue
        pred_i = topk_pred(y, j[f"s{i}"].to_numpy(float))
        for bname, base in BASES.items():
            row0 = {"endpoint": ep, "모델군": who, "기준": bname, "혼자 틀린 수": n,
                    "FP": int((pred_i[only] & ~y[only]).sum()),
                    "FN": int((~pred_i[only] & y[only]).sum()),
                    "기준 모집단": len(base)}
            out = 0
            for ax in AXES:
                v = P[ax].to_numpy(float)
                obs = float(np.nanmean(v[only]))
                draw = rng.choice(base, size=(B, n), replace=True)
                dist = np.nanmean(v[draw], axis=1)
                lo, hi = np.percentile(dist, [2.5, 97.5])
                outside = (obs < lo) or (obs > hi)
                out += bool(outside)
                row0[f"{AXKO[ax]}"] = round(obs, 4)
                row0[f"{AXKO[ax]}_기준95"] = f"{lo:.3f}~{hi:.3f}"
                row0[f"{AXKO[ax]}_판정"] = "밖" if outside else "안"
            row0["밖인 축"] = out
            row0["약점"] = "있음" if out else "없음"
            weak_rows.append(row0)

    print(f"  {ep:14} 셋 다 맞춤 {int((nwrong == 0).sum()):,} · "
          f"셋 다 틀림 {int((nwrong == 3).sum()):,} · "
          f"하나만 틀림 {int((nwrong == 1).sum()):,}", flush=True)

sp = pd.DataFrame(split_rows)
wk = pd.DataFrame(weak_rows)
OUT.mkdir(parents=True, exist_ok=True)
sp.to_csv(OUT / "3자비교_오류분해.csv", index=False, encoding="utf-8-sig")
wk.to_csv(OUT / "3자비교_고유약점.csv", index=False, encoding="utf-8-sig")

pd.set_option("display.width", 250)
print("\n══ 오류 분해 ══")
print(sp.pivot(index="endpoint", columns="구분", values="계")
      .reindex(ORDER)[["셋 다 맞춤", "하나만 틀림", "둘이 틀림", "셋 다 틀림"]]
      .to_string())
print("\n══ 고유 약점 · 밖인 축 수 ══")
print(wk.pivot(index=["endpoint", "모델군"], columns="기준", values="밖인 축")
      .reset_index().to_string(index=False))
for bname in ("쉬움", "경계"):
    print(f"\n── 기준 「{bname}」 · 95% 밖으로 나온 축")
    sub = wk[wk.기준 == bname]
    if not (sub.밖인축 if False else sub["밖인 축"]).any():
        print("   없음 — 세 모델 모두 고유 약점이 확인되지 않는다")
    for _, r in sub.iterrows():
        axes = [AXKO[a] for a in AXES if r[AXKO[a] + "_판정"] == "밖"]
        if axes:
            print(f"  {r.endpoint:14} {r.모델군:12} n={r['혼자 틀린 수']:3} "
                  f"(FP {r.FP}/FN {r.FN}) · "
                  + " · ".join(f"{a} {r[a]}" for a in axes))
print(f"\n저장 · {OUT / '3자비교_오류분해.csv'}\n       {OUT / '3자비교_고유약점.csv'}")
