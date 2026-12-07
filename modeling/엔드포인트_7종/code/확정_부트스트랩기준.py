# -*- coding: utf-8 -*-
"""확정 모델을 부트스트랩 기준으로 다시 고른다.

기준 — 후보 3종(1위 · 2위 · 단순성) 중 1위와의 차가 95% CI 로 0 을 포함하는
      후보만 남기고, 그중 열 수가 가장 적은 것을 확정한다. CI 는 화합물 단위
      복원추출 2,000회(seed 42) · 5-fold OOF 예측을 모아 계산한 값이다.
      1위와 구분되는(CI 가 0 을 제외하는) 후보는 성능 손실이 확인되므로 버린다.

입력 — outputs/엔드포인트7종_튜닝결과.csv
      outputs/엔드포인트7종_부트스트랩_후보3종.csv
출력 — outputs/엔드포인트7종_튜닝_확정.csv

사용 — python code/확정_부트스트랩기준.py <프로젝트 루트>
"""
import pathlib
import sys

import numpy as np
import pandas as pd

ROOT = pathlib.Path(sys.argv[1])
OUT = ROOT / "outputs"

t = pd.read_csv(OUT / "엔드포인트7종_튜닝결과.csv")
t = t[t.status == "COMPLETE"]
boot = pd.read_csv(OUT / "엔드포인트7종_부트스트랩_후보3종.csv")

ORDER = ["NR-AR", "NR-AR-LBD", "NR-ER", "NR-ER-LBD",
         "NR-AhR", "NR-Aromatase", "NR-PPAR-gamma"]


def cfg000_of(g, row):
    return g[(g.model == row.model)
             & (g.endpoint_combination_id == row.endpoint_combination_id)
             & (g.config_id == "CFG000")]


def block(tag, row, g):
    """tune.py 의 최고/확정 블록과 같은 열을 만든다."""
    same = cfg000_of(g, row)
    base = float(same.fold_mean_auprc.iloc[0]) if len(same) else np.nan
    sd_row = float(row.fold_sd_auprc) if pd.notna(row.fold_sd_auprc) else 0.0
    sd_0 = (float(same.fold_sd_auprc.iloc[0])
            if len(same) and pd.notna(same.fold_sd_auprc.iloc[0]) else 0.0)
    sd_judge = max(sd_row, sd_0)
    gain = row.fold_mean_auprc - base if np.isfinite(base) else np.nan
    return {
        f"{tag}_model": row.model,
        f"{tag}_조합": row.endpoint_combination_id,
        f"{tag}_설정": row.config_id,
        f"{tag}_config_params": row.config_params,
        f"{tag}_AUPRC": round(float(row.fold_mean_auprc), 4),
        f"{tag}_SD": round(sd_row, 4),
        f"{tag}_CFG000_SD": round(sd_0, 4),
        f"{tag}_판정_SD": round(sd_judge, 4),
        f"{tag}_lift": round(float(row.auprc_lift), 2),
        f"{tag}_열수": int(row.n_features),
        f"{tag}_CFG000_AUPRC": round(base, 4) if np.isfinite(base) else None,
        f"{tag}_개선폭": round(float(gain), 4) if np.isfinite(gain) else None,
        f"{tag}_판정": ("튜닝 효과 있음"
                      if np.isfinite(gain) and gain >= 0.5 * sd_judge
                      else "0.5×SD 미만 — baseline 과 구분 안 됨"),
    }


def find(g, r):
    m = g[(g.model == r.model) & (g.endpoint_combination_id == r["조합"])
          & (g.config_id == r["설정"])]
    assert len(m) == 1, (r.endpoint, r["후보"], len(m))
    return m.iloc[0]


fin = []
for ep in ORDER:
    g = t[t.endpoint == ep].sort_values("fold_mean_auprc", ascending=False)
    bb = boot[boot.endpoint == ep]
    best = find(g, bb[bb.기준].iloc[0])          # 부트스트랩 기준행 = fold 평균 1위

    ok = bb[bb.CI0포함].sort_values(["열수", "cv_auprc"], ascending=[True, False])
    sel = ok.iloc[0]                              # 구분 안 되는 후보 중 열 수 최소
    pick = find(g, sel)

    drop = bb[~bb.CI0포함]
    droptxt = " · ".join(
        f"{r.후보} {r.model} {r.조합} {r.설정} ({r.열수:,}열) "
        f"CI [{r.ci025:+.4f}, {r.ci975:+.4f}] 0 제외"
        for r in drop.itertuples(index=False)) or "없음"

    같음 = (pick.model == best.model
           and pick.endpoint_combination_id == best.endpoint_combination_id
           and pick.config_id == best.config_id)
    fin.append(
        {"endpoint": ep} | block("최고", best, g) | block("확정", pick, g)
        | {"확정이_최고와_같음": 같음,
           "최고와_차이": round(float(best.fold_mean_auprc
                                  - pick.fold_mean_auprc), 4),
           "확정_후보": sel.후보,
           "최고_OOF_AUPRC": round(float(bb[bb.기준].iloc[0].oof_auprc), 4),
           "확정_OOF_AUPRC": round(float(sel.oof_auprc), 4),
           "확정_관측차": round(float(sel.관측차), 4),
           "확정_CI025": None if pd.isna(sel.ci025) else round(float(sel.ci025), 4),
           "확정_CI975": None if pd.isna(sel.ci975) else round(float(sel.ci975), 4),
           "확정_CI0포함": bool(sel.CI0포함),
           "선정근거": "부트스트랩 95% CI 가 0 을 포함하는 후보 중 열 수 최소",
           "제외된_후보": droptxt,
           "부트스트랩_B": int(sel.B),
           "부트스트랩_seed": 42,
           "부트스트랩_n화합물": int(sel.n화합물),
           "부트스트랩_후보수": int(len(bb)),
           "튜닝_설정수": int(len(g))})

f = pd.DataFrame(fin)
f.to_csv(OUT / "엔드포인트7종_튜닝_확정.csv", index=False, encoding="utf-8-sig")
print(f[["endpoint", "확정_후보", "확정_model", "확정_조합", "확정_설정",
         "확정_AUPRC", "확정_열수", "확정_관측차", "확정_CI025", "확정_CI975",
         "확정이_최고와_같음"]].to_string(index=False))
