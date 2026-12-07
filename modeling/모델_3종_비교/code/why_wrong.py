"""틀린 분자를 무리별로 추적한다 — 셋 다 / 둘이 / 하나가 틀린 경우.

무리
  맞은수 0  셋 다 틀림   181건   전체 오류의 74%
  맞은수 1  둘이 틀림     62건
  맞은수 2  하나만 틀림   62건
  맞은수 3  셋 다 맞춤   822건   ← 기준

  각 무리를 다시 **놓친 양성(FN)** 과 **헛짚은 음성(FP)** 로 나눈다.
  방향이 반대인 오류를 섞어 평균 내면 서로 지운다.

재는 것
  물성      MW · logP · TPSA · HBD · HBA · RotBonds · 방향족 · CSP3 · QED
  라벨      Medium 비율 · 측정된 endpoint 수 · (양성이면) active 개수
  적용범위   Sub-train 5-NN 평균 Tanimoto 거리 (ECFP4) — 학습 공간에서 얼마나 먼가
  이웃      MACCS / Morgan 이웃 10개의 양성률

검정
  기준 무리(셋 다 맞춤 822)에서 **같은 크기로** 2,000번 뽑아 분포를 만들고,
  관측값이 95% 밖이면 「우연이 아니다」 로 본다. n 이 작은 무리에서 평균이
  흔들리는 것을 패턴으로 오독하지 않으려는 장치다.

사용 · python code/why_wrong.py
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import MACCSkeys, rdFingerprintGenerator

import common as C
import misclass as M
import split as S

RDLogger.DisableLog("rdApp.*")
NN = 10
AD_K = 5
_ECFP = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

METRICS = [
    ("MW", "desc_MW"), ("logP", "desc_logP"), ("TPSA", "desc_TPSA"),
    ("HBD", "desc_HBD"), ("HBA", "desc_HBA"), ("RotBonds", "desc_RotBonds"),
    ("방향족고리", "desc_AromaticRings"), ("CSP3비율", "desc_FractionCSP3"),
    ("QED", "desc_QED"),
    ("Medium라벨", "_medium"), ("측정endpoint수", "label_measured_count"),
    ("active개수", "active_수"),
    ("AD거리", "_ad"), ("MACCS이웃양성률", "_mac"), ("Morgan이웃양성률", "_mor"),
]


def fps(smiles):
    mac, ecf = [], []
    for s in smiles:
        m = Chem.MolFromSmiles(s)
        mac.append(None if m is None else MACCSkeys.GenMACCSKeys(m))
        ecf.append(None if m is None else _ECFP.GetFingerprint(m))
    return mac, ecf


def enrich(t: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
    """이웃 기반 지표를 붙인다. Sub-train 만 이웃 풀로 쓴다."""
    sub, val = S.masks(df)
    g_sub, g_val = df[sub], df[val].reset_index(drop=True)
    mac_s, ecf_s = fps(g_sub[C.SMILES].tolist())
    y_s = g_sub[C.TARGET].to_numpy().astype(int)
    keep = [i for i, a in enumerate(mac_s) if a is not None]
    mac_s, ecf_s, y_s = [mac_s[i] for i in keep], [ecf_s[i] for i in keep], y_s[keep]
    mac_v, ecf_v = fps(g_val[C.SMILES].tolist())

    ad, mac_r, mor_r = [], [], []
    for qm, qe in zip(mac_v, ecf_v):
        if qe is None:
            ad.append(np.nan); mac_r.append(np.nan); mor_r.append(np.nan); continue
        se = np.array(DataStructs.BulkTanimotoSimilarity(qe, ecf_s))
        top = np.argsort(se)[::-1]
        ad.append(float(1 - se[top[:AD_K]].mean()))
        mor_r.append(float(y_s[top[:NN]].mean()))
        sm = np.array(DataStructs.BulkTanimotoSimilarity(qm, mac_s))
        mac_r.append(float(y_s[np.argsort(sm)[::-1][:NN]].mean()))

    t = t.set_index(C.KEY).loc[g_val[C.KEY]].reset_index()
    t["_ad"], t["_mac"], t["_mor"] = ad, mac_r, mor_r
    t["_medium"] = (t.label_confidence == "Medium").astype(float)
    return t


def test(t: pd.DataFrame) -> pd.DataFrame:
    base = t[t.맞은수 == 3]
    rng = np.random.default_rng(C.SEED)
    groups = []
    # `맞은수` 는 **맞춘 모델 수**다. 셋 다 틀리면 0 이다 — 뒤집지 않는다.
    for hit, name in ((0, "셋 다 틀림"), (1, "둘이 틀림"), (2, "하나만 틀림")):
        for tag, m in (("놓친 양성", (t.맞은수 == hit) & (t.y == 1)),
                       ("헛짚은 음성", (t.맞은수 == hit) & (t.y == 0))):
            groups.append((f"{name} · {tag}", t[m]))

    rows = []
    for name, g in groups:
        r = {"무리": name, "n": len(g)}
        for label, col in METRICS:
            if col == "active_수" and (g.y == 0).all():
                r[label] = "-"
                continue
            obs = float(g[col].mean())
            null = np.array([base[col].sample(len(g), random_state=int(s)).mean()
                             for s in rng.integers(0, 10**6, 2000)])
            lo, hi = np.percentile(null, [2.5, 97.5])
            out = obs < lo or obs > hi
            r[label] = f"{obs:.2f}{'*' if out else ''}"
        rows.append(r)

    b = {"무리": "기준 · 셋 다 맞춤", "n": len(base)}
    for label, col in METRICS:
        b[label] = f"{base[col].mean():.2f}"
    rows.append(b)
    return pd.DataFrame(rows)


def main() -> None:
    df = S.load()
    t = M.table()
    print("이웃·적용범위 계산 …")
    t = enrich(t, df)
    r = test(t)
    print("\n* 는 기준 무리에서 같은 크기로 뽑은 분포의 95% 밖 (= 우연 아님)\n")
    print(r.set_index("무리").T.to_string())

    out = C.outdir("보고서") / "오류_무리별.xlsx"
    with pd.ExcelWriter(out, engine="openpyxl") as w:
        r.to_excel(w, sheet_name="검정", index=False)
        t.to_excel(w, sheet_name="분자별", index=False)
    print(f"\n→ {out.relative_to(C.BASE)}")


if __name__ == "__main__":
    sys.exit(main())
