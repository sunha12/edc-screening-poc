# -*- coding: utf-8 -*-
"""튜닝 후 엔드포인트별 후보군 3종(모델 무관) — 1위 · 2위 · 단순성."""
import pandas as pd, sys, pathlib
ROOT = pathlib.Path(sys.argv[1])
t = pd.read_csv(ROOT / "outputs/엔드포인트7종_튜닝결과.csv")
t = t[t.status == "COMPLETE"]
ORDER = ["NR-AR", "NR-AR-LBD", "NR-AhR", "NR-Aromatase", "NR-ER", "NR-ER-LBD", "NR-PPAR-gamma"]
rows = []
for ep in ORDER:
    g = t[t.endpoint == ep]
    # (모델, 조합) 별 최고 설정만 남긴다
    b = (g.sort_values("fold_mean_auprc", ascending=False)
          .drop_duplicates(["model", "endpoint_combination_id"])
          .reset_index(drop=True))
    top = b.iloc[0]
    tol = 0.5 * b.fold_sd_auprc.combine(top.fold_sd_auprc, max)
    ok = b[b.fold_mean_auprc >= top.fold_mean_auprc - tol]
    simple = ok.sort_values(["n_features", "fold_mean_auprc"],
                            ascending=[True, False]).iloc[0]
    picks = [("1위", b.iloc[0]), ("2위", b.iloc[1])]
    key = lambda r: (r.model, r.endpoint_combination_id, r.config_id)
    if key(simple) not in [key(r) for _, r in picks]:
        picks.append(("단순성", simple))
    else:
        # 1·2위 중 하나가 이미 최소 열수면 다음 후보를 단순성으로
        cands = ok.sort_values(["n_features", "fold_mean_auprc"], ascending=[True, False])
        for _, r in cands.iterrows():
            if key(r) not in [key(x) for _, x in picks]:
                picks.append(("단순성", r)); break
    for w, r in picks:
        rows.append(dict(endpoint=ep, 후보=w, model=r.model, 조합=r.endpoint_combination_id,
                         설정=r.config_id, auprc=round(float(r.fold_mean_auprc), 4),
                         sd=round(float(r.fold_sd_auprc), 4), lift=round(float(r.auprc_lift), 2),
                         열수=int(r.n_features), 초=round(float(r.total_seconds), 1),
                         허용폭=round(0.5 * max(float(r.fold_sd_auprc), float(top.fold_sd_auprc)), 4)))
d = pd.DataFrame(rows)
print(d.to_string(index=False))
print()
print("후보 수", len(d), "· 재실행 job", len(d) * 5,
      "· 예상 총 초(머신B 기준)", round(d.초.sum(), 0), f"= {d.초.sum()/60:.1f}분")
d.to_csv(ROOT / "outputs/엔드포인트7종_후보3종.csv", index=False, encoding="utf-8-sig")
