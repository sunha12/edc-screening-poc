# -*- coding: utf-8 -*-
"""최종 선정 7종을 학습 스크립트가 읽는 표로 만든다.

선정 결과(`3자비교_최종선정.csv`)는 내 모델과 팀원 모델이 섞여 있다.
팀원 모델도 같은 번들·같은 피처 조합이므로 여기서 학습할 수 있다 —
조합 `E0xx` 를 `EP0xx` 로 맞추고, 설정값은 팀원 결과 zip 에서 꺼낸 것을 쓴다.

팀원 RF 고정값은 그쪽 `run_manifest.json` 의 `baseline_models.RF` 에 있다 —
n_estimators 500 · class_weight balanced · random_state 42 로 내 쪽과 같다.

입력 · outputs/3자비교/3자비교_최종선정.csv
       outputs/팀원_설정값.csv
       outputs/엔드포인트7종_튜닝결과.csv
출력 · outputs/최종선정_학습표.csv

사용 · python code/최종선정_학습표.py <ROOT>
"""
from __future__ import annotations

import json
import pathlib
import sys

import pandas as pd

ROOT = pathlib.Path(sys.argv[1])
OUT = ROOT / "outputs"
ORDER = ["NR-AR", "NR-AR-LBD", "NR-ER", "NR-ER-LBD",
         "NR-AhR", "NR-Aromatase", "NR-PPAR-gamma"]

#: 팀원 RF 고정값 — 팀원 run_manifest.json `baseline_models.RF`
TEAM_RF_FIXED = {"n_estimators": 500}

sel = pd.read_csv(OUT / "3자비교" / "3자비교_최종선정.csv", encoding="utf-8-sig").set_index("endpoint")
team = pd.read_csv(OUT / "팀원_설정값.csv", encoding="utf-8-sig")
team = team[team.역할 == "대표"].set_index("endpoint")
mine = pd.read_csv(OUT / "엔드포인트7종_튜닝결과.csv", encoding="utf-8-sig")
MY = {(r.endpoint, r.endpoint_combination_id, r.model, r.config_id): r.config_params
      for r in mine.itertuples(index=False)}

rows = []
for ep in ORDER:
    r = sel.loc[ep]
    who = r.선정
    m, combo, cfg = str(r[f"{who}_모델"]).split()

    if who == "팀원":
        t = team.loc[ep]
        assert (t.조합, t.알고리즘, t.설정) == (combo, m, cfg), (ep, combo, cfg)
        p = json.loads(t.config_params)
        if m == "RF":
            p = {**TEAM_RF_FIXED, **p}
        src = "팀원 결과 zip (run_manifest 고정값 + config_params)"
        reg = "EP" + combo[1:]          # 팀원 E0xx = 내 EP0xx 와 같은 조합
    else:
        key = (ep, combo, m, cfg)
        assert key in MY, key
        p = json.loads(MY[key])
        src = "내 튜닝결과"
        reg = combo

    rows.append({
        "endpoint": ep,
        "선정": who,
        "확정_model": m,
        "확정_조합": reg,
        "확정_설정": cfg,
        "원래_조합": combo,
        "확정_config_params": json.dumps(p, ensure_ascii=False),
        "설정_출처": src,
        "OOF_출처": "팀원_OOF" if who == "팀원" else "후보3종_jobs",
    })

d = pd.DataFrame(rows)
d.to_csv(OUT / "최종선정_학습표.csv", index=False, encoding="utf-8-sig")
pd.set_option("display.width", 220)
print(d[["endpoint", "선정", "확정_model", "확정_조합", "확정_설정",
         "확정_config_params", "OOF_출처"]].to_string(index=False))
print(f"\n저장 · {OUT / '최종선정_학습표.csv'}")
