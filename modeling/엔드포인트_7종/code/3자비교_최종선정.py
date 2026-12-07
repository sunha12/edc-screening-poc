# -*- coding: utf-8 -*-
"""엔드포인트 7종 최종 운영 모델 선정 — 통계 우선, 동점이면 팀원 조건.

규칙
  1단계 · 통계 검증 (기준 A · 95% 신뢰구간)
         어떤 모델이 다른 모델에게 유의하게 졌으면 그 모델은 탈락한다.
         남은 모델이 하나면 그것으로 끝난다.
  2단계 · 남은 모델이 둘 이상이면 팀원 평가 원칙을 **순서대로** 적용한다.
         팀원 보고서 14쪽 — 「5-Fold Mean AUPRC → 동일 Fold 강건성 →
         Feature 복잡도·해석성 → Screening 지표」. 앞 조건이 가르면 거기서
         끝나고, 가르지 못할 때만 다음으로 내려간다.
           ① 예측 성능   Mean AUPRC — 1단계 신뢰구간이 0 을 포함하면 동점
           ② 강건성      Fold SD · Min · Range — 셋의 다수결. 갈리면 ③ 으로
           ③ 복잡도·해석성  Feature 수 (적은 쪽)
           ④ Screening 적합성  F1 @0.5 (높은 쪽)
         팀원 본인도 NR-ER-LBD 에서 이렇게 골랐다 — AUPRC 0.55953 인 E094 를
         두고 0.55825 인 E083 을 택했다 (Feature 2,233 → 1,202).

입력 · outputs/3자비교/3자비교_부트스트랩.csv
       outputs/3자비교/3자비교_모델별성능.csv
       outputs/3자비교/3자비교_폴드별.csv
       outputs/3자비교/3자비교_혼동행렬.csv
출력 · outputs/3자비교/3자비교_최종선정.csv

사용 · python code/3자비교_최종선정.py <ROOT>
"""
from __future__ import annotations

import pathlib
import sys

import numpy as np
import pandas as pd

ROOT = pathlib.Path(sys.argv[1])
OUT = ROOT / "outputs" / "3자비교"
MINUS = "−"

ORDER = ["NR-AR", "NR-AR-LBD", "NR-ER", "NR-ER-LBD",
         "NR-AhR", "NR-Aromatase", "NR-PPAR-gamma"]
WHO = ["확정 7종", "팀원 대표 7종", "켐토피아 192열"]
SHORT = {"확정 7종": "확정", "팀원 대표 7종": "팀원", "켐토피아 192열": "켐토피아"}

boot = pd.read_csv(OUT / "3자비교_부트스트랩.csv", encoding="utf-8-sig")
perf = pd.read_csv(OUT / "3자비교_모델별성능.csv", encoding="utf-8-sig")
fold = pd.read_csv(OUT / "3자비교_폴드별.csv", encoding="utf-8-sig")
cm = pd.read_csv(OUT / "3자비교_혼동행렬.csv", encoding="utf-8-sig")
cm05 = cm[cm.기준 == "0.5"].set_index(["endpoint", "모델군"])

P = perf.set_index(["Endpoint", "모델군"])
FOLDCOL = {"확정 7종": "확정_AP", "팀원 대표 7종": "팀원_AP", "켐토피아 192열": "켐토피아_AP"}

rows = []
for ep in ORDER:
    fr = fold[fold.endpoint == ep]
    stat = {w: P.loc[(ep, w)] for w in WHO}
    aps = {w: fr[FOLDCOL[w]].to_numpy(float) for w in WHO}

    # ── 1단계 · 유의하게 진 모델을 떨군다
    beaten, sig = set(), []
    for r in boot[boot.endpoint == ep].itertuples(index=False):
        if bool(r.A_CI0포함):
            continue
        lhs, rhs = [x.strip() for x in r.비교.split(MINUS)]
        full = {v: k for k, v in SHORT.items()}
        win, lose = (lhs, rhs) if float(r.A_관측차) > 0 else (rhs, lhs)
        beaten.add(full[lose])
        sig.append(f"{SHORT[full[win]]} > {SHORT[full[lose]]}")
    alive = [w for w in WHO if w not in beaten]

    def least(d):
        lo = min(d.values())
        return [k for k, v in d.items() if round(v, 4) == round(lo, 4)]

    def most(d):
        hi = max(d.values())
        return [k for k, v in d.items() if round(v, 4) == round(hi, 4)]

    # ── 2단계 · 팀원 조건 ②③④ 를 한꺼번에
    vote = {}
    if len(alive) == 1:
        pick, step, why = alive[0], "1단계 · 통계", " · ".join(sig)
        tally = {alive[0]: 3}
    else:
        sd = {w: float(stat[w].폴드SD_AUPRC) for w in alive}
        mn = {w: float(aps[w].min()) for w in alive}
        rg = {w: float(aps[w].max() - aps[w].min()) for w in alive}
        nc = {w: int(stat[w]["열 수"]) for w in alive}
        f1 = {w: float(cm05.loc[(ep, w), "F1"]) for w in alive}

        # ② 강건성 — 세 지표의 다수결. 갈리면 ② 로는 못 가른 것이다
        sub = {"SD": least(sd), "Min": most(mn), "Range": least(rg)}
        tally = {w: sum(w in v for v in sub.values()) for w in alive}
        rob = most(tally)
        vote = {"②": rob, "③": least(nc), "④": most(f1)}

        # 앞 조건이 가르면 거기서 끝난다
        pick, step = None, ""
        for key, label in (("②", "② 강건성"), ("③", "③ 복잡도 · 열 수"),
                           ("④", "④ Screening · F1@0.5")):
            if len(vote[key]) == 1:
                pick = vote[key][0]
                step = (f"{label} ({tally[pick]}/3 지표)" if key == "②" else label)
                break
        if pick is None:
            pick, step = alive[0], "②③④ 모두 동점"
        why = " · ".join(
            f"{SHORT[w]} SD {sd[w]:.4f}/Min {mn[w]:.4f}/Range {rg[w]:.4f}/"
            f"{nc[w]:,}열/F1 {f1[w]:.4f}" for w in alive)

    r0 = {"endpoint": ep, "선정": SHORT[pick], "결정 단계": step, "근거": why,
          "1단계 유의쌍": " · ".join(sig) if sig else "없음 (세 쌍 모두 0 포함)",
          "탈락": " · ".join(SHORT[w] for w in WHO if w in beaten) or "없음",
          "생존": " · ".join(SHORT[w] for w in alive),
          "②강건성": "/".join(SHORT[w] for w in vote.get("②", [])) or "—",
          "③열수": "/".join(SHORT[w] for w in vote.get("③", [])) or "—",
          "④F1": "/".join(SHORT[w] for w in vote.get("④", [])) or "—",
          "②지표": " · ".join(f"{SHORT[w]} {tally.get(w, 0)}/3" for w in alive)}
    for w in WHO:
        s, a = stat[w], aps[w]
        r0[f"{SHORT[w]}_모델"] = f"{s.알고리즘} {s.조합} {s.설정}"
        r0[f"{SHORT[w]}_AUPRC"] = round(float(s.폴드평균_AUPRC), 4)
        r0[f"{SHORT[w]}_SD"] = round(float(s.폴드SD_AUPRC), 4)
        r0[f"{SHORT[w]}_Min"] = round(float(a.min()), 4)
        r0[f"{SHORT[w]}_Range"] = round(float(a.max() - a.min()), 4)
        r0[f"{SHORT[w]}_열수"] = int(s["열 수"])
        r0[f"{SHORT[w]}_F1"] = round(float(cm05.loc[(ep, w), "F1"]), 4)
    rows.append(r0)

d = pd.DataFrame(rows)
d.to_csv(OUT / "3자비교_최종선정.csv", index=False, encoding="utf-8-sig")

pd.set_option("display.width", 250)
print(d[["endpoint", "생존", "②강건성", "②지표", "③열수", "④F1", "선정", "결정 단계"]]
      .to_string(index=False))
print()
for _, r in d.iterrows():
    print(f"── {r.endpoint}  →  {r.선정}   ({r['결정 단계']})")
    print(f"   1단계 · {r['1단계 유의쌍']}")
    print(f"   지표  · {r.근거}")
print(f"\n선정 분포 · " + " · ".join(
    f"{k} {v}종" for k, v in d.선정.value_counts().items()))
print(f"저장 · {OUT / '3자비교_최종선정.csv'}")
