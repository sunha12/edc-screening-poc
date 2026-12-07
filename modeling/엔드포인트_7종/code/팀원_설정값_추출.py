# -*- coding: utf-8 -*-
"""팀원 결과 zip 에서 하이퍼파라미터와 폴드별 성능을 꺼낸다.

zip 안의 JSON 을 **읽기만** 한다 — 풀지 않고, 코드를 돌리지 않는다.

입력 · 팀원/Endpoints_results.zip
출력 · outputs/팀원_설정값.csv          대표 7종 + 팀원 E093 7종의 설정과 폴드별 성능
       outputs/팀원_설정_대조.csv       같은 조합·설정을 내 쪽과 맞대 본 결과

사용 · python -I code/팀원_설정값_추출.py <ROOT>
"""
from __future__ import annotations

import json
import pathlib
import sys
import zipfile

import pandas as pd

ROOT = pathlib.Path(sys.argv[1])
ZIP = ROOT / "팀원" / "Endpoints_results.zip"
OUT = ROOT / "outputs"

TEAM = {
    "NR-ER": ("NR_ER__E085__RF__CFG010", "NR_ER__E093__RF__CFG002"),
    "NR-AR": ("NR_AR__E073__RF__CFG002", "NR_AR__E093__RF__CFG005"),
    "NR-ER-LBD": ("NR_ER_LBD__E083__RF__CFG009", "NR_ER_LBD__E093__RF__CFG000"),
    "NR-AR-LBD": ("NR_AR_LBD__E032__RF__CFG012", "NR_AR_LBD__E093__RF__CFG009"),
    "NR-Aromatase": ("NR_Aromatase__E095__RF__CFG013", "NR_Aromatase__E093__RF__CFG013"),
    "NR-AhR": ("NR_AhR__E073__RF__CFG000", "NR_AhR__E093__XGB__CFG007"),
    "NR-PPAR-gamma": ("NR_PPAR_gamma__E095__RF__CFG000", "NR_PPAR_gamma__E093__RF__CFG013"),
}

zf = zipfile.ZipFile(ZIP)
#: completed/ 밑의 작업 기록만 본다 (oof/ 는 예측값이라 여기선 안 쓴다)
done = [n for n in zf.namelist() if "/completed/" in n and n.endswith(".json")]

rows = []
for ep, keys in TEAM.items():
    for role, key in zip(("대표", "E093"), keys):
        got = sorted(n for n in done if n.rsplit("/", 1)[1].startswith(key + "__F"))
        if not got:
            print(f"  없음 · {key}")
            continue
        folds = [json.loads(zf.read(n)) for n in got]
        a = folds[0]
        rows.append({
            "endpoint": ep, "역할": role,
            "조합": a["combo_id"], "알고리즘": a["model"], "설정": a["config_id"],
            "config_params": json.dumps(a["config_params"], ensure_ascii=False),
            "피처 구성(팀원 표기)": a.get("signature", ""),
            "열 수": a.get("n_features_in"),
            "전처리 후 열 수": a.get("n_features_after_preprocess"),
            "config_hash": a["config_hash"],
            "폴드평균 AUPRC": round(sum(f["auprc"] for f in folds) / len(folds), 6),
            "폴드수": len(folds),
            **{f"F{f['fold']} AUPRC": round(f["auprc"], 6) for f in folds},
        })
        print(f"  {ep:14} {role:4} {a['model']} {a['combo_id']} {a['config_id']} · "
              f"{a['config_params']}", flush=True)

d = pd.DataFrame(rows)
OUT.mkdir(parents=True, exist_ok=True)
d.to_csv(OUT / "팀원_설정값.csv", index=False, encoding="utf-8-sig")

# ── 같은 조합·설정이 내 격자에도 있으면 맞대 본다
mine = pd.read_csv(OUT / "엔드포인트7종_튜닝결과.csv", encoding="utf-8-sig")
mine = mine[mine.status == "COMPLETE"] if "status" in mine else mine
M = {(r.endpoint, r.endpoint_combination_id, r.model, r.config_id): r
     for r in mine.itertuples(index=False)}
cmp_rows = []
for r in rows:
    if r["역할"] != "대표":
        continue
    k = (r["endpoint"], "EP" + r["조합"][1:], r["알고리즘"], r["설정"])
    m = M.get(k)
    tp = json.loads(r["config_params"])
    mp = json.loads(m.config_params) if m is not None else {}
    same = all(str(mp.get(x)) == str(tp.get(x)) for x in tp) if m is not None else None
    cmp_rows.append({
        "endpoint": r["endpoint"],
        "조합·설정": f"{r['알고리즘']} {r['조합']} {r['설정']}",
        "팀원 설정": r["config_params"],
        "내 쪽 같은 번호 존재": "있음" if m is not None else "없음",
        "내 설정": json.dumps(mp, ensure_ascii=False) if m is not None else "",
        "설정 일치": ("일치" if same else "불일치") if m is not None else "—",
        "팀원 AUPRC": r["폴드평균 AUPRC"],
        "내 AUPRC": round(float(m.fold_mean_auprc), 6) if m is not None else None,
        "차이": (round(r["폴드평균 AUPRC"] - float(m.fold_mean_auprc), 6)
               if m is not None else None),
    })
c = pd.DataFrame(cmp_rows)
c.to_csv(OUT / "팀원_설정_대조.csv", index=False, encoding="utf-8-sig")

pd.set_option("display.width", 250)
print("\n══ 대표 7종 설정 대조 ══")
print(c.to_string(index=False))
print(f"\n저장 · {OUT / '팀원_설정값.csv'}\n       {OUT / '팀원_설정_대조.csv'}")
