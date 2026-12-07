"""켐토피아만 틀린 분자는 왜 틀렸나 — 이웃을 두 방식으로 찾아 비교한다.

물음
  켐토피아 후보는 구조를 **MACCS 167** 로만 본다. 나머지 둘은 거기에
  **Morgan 1,024** 를 더 본다. 그렇다면 켐토피아만 틀린 분자는
  「MACCS 로 보면 양성 이웃이 많은데, Morgan 으로 보면 음성 이웃이 많은」
  분자일 것이다. 그것이 사실인지 센다.

방법
  Validation 분자마다 Sub-train 4,504 중 가장 닮은 10개를 찾는다.
    MACCS 이웃   MACCS 167 비트의 Tanimoto
    Morgan 이웃  ECFP4 (radius 2, 2048) 의 Tanimoto
  각각의 이웃 10개 중 양성 비율을 낸다.
    MACCS 양성률 − Morgan 양성률 = **신호 어긋남**
  이 값이 켐토피아만 틀린 분자에서 유독 큰지 본다.

비교 기준
  셋 다 맞춘 822건에서 같은 크기로 2,000번 뽑아 만든 분포. 거기서 벗어나야
  「우연이 아니다」 라고 말할 수 있다.

사용 · python code/why_chemtopia.py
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
_ECFP = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def fps(smiles: list[str]):
    """(MACCS, ECFP4) 두 벌. 파싱 실패는 None 으로 둔다."""
    mac, ecf = [], []
    for s in smiles:
        m = Chem.MolFromSmiles(s)
        mac.append(None if m is None else MACCSkeys.GenMACCSKeys(m))
        ecf.append(None if m is None else _ECFP.GetFingerprint(m))
    return mac, ecf


def neigh_rate(q, pool, y_pool, k: int = NN) -> float:
    """질의 분자와 가장 닮은 k개 이웃의 양성 비율."""
    if q is None:
        return np.nan
    sim = np.array(DataStructs.BulkTanimotoSimilarity(q, pool))
    top = np.argsort(sim)[::-1][:k]
    return float(y_pool[top].mean())


def main() -> None:
    df = S.load()
    sub, val = S.masks(df)
    t = M.table()

    print("지문 계산 …")
    g_sub = df[sub]
    mac_s, ecf_s = fps(g_sub[C.SMILES].tolist())
    y_s = g_sub[C.TARGET].to_numpy().astype(int)
    keep = [i for i, a in enumerate(mac_s) if a is not None]
    mac_s = [mac_s[i] for i in keep]
    ecf_s = [ecf_s[i] for i in keep]
    y_s = y_s[keep]

    g_val = df[val].reset_index(drop=True)
    mac_v, ecf_v = fps(g_val[C.SMILES].tolist())

    print(f"Sub-train 이웃 풀 {len(mac_s):,} · Validation {len(mac_v):,}\n")
    t = t.set_index(C.KEY).loc[g_val[C.KEY]].reset_index()
    t["MACCS_이웃양성률"] = [neigh_rate(q, mac_s, y_s) for q in mac_v]
    t["Morgan_이웃양성률"] = [neigh_rate(q, ecf_s, y_s) for q in ecf_v]
    t["신호어긋남"] = t["MACCS_이웃양성률"] - t["Morgan_이웃양성률"]

    base = t[t.맞은수 == 3]
    rng = np.random.default_rng(C.SEED)
    print("■ 신호 어긋남 = MACCS 이웃 양성률 − Morgan 이웃 양성률")
    print("   (+ 이면 MACCS 로만 보면 더 양성처럼 보인다는 뜻)\n")

    rows = []
    for m in M.MODELS:
        for tag, mask in (("FP (음성→양성)", (t[m] == 1) & (t.y == 0)),
                          ("FN (양성→음성)", (t[m] == 0) & (t.y == 1))):
            gg = t[(t.맞은수 == 2) & mask]
            if len(gg) < 5:
                continue
            obs = float(gg.신호어긋남.mean())
            null = np.array([base.신호어긋남.sample(len(gg), random_state=int(s)).mean()
                             for s in rng.integers(0, 10**6, 2000)])
            lo, hi = np.percentile(null, [2.5, 97.5])
            rows.append({"모델": m, "유형": tag, "n": len(gg),
                         "관측": round(obs, 4),
                         "기준 95%": f"{lo:+.4f}~{hi:+.4f}",
                         "판정": "밖" if (obs < lo or obs > hi) else "안",
                         "MACCS 이웃": round(float(gg.MACCS_이웃양성률.mean()), 3),
                         "Morgan 이웃": round(float(gg.Morgan_이웃양성률.mean()), 3)})
    r = pd.DataFrame(rows)
    print(r.to_string(index=False))
    print(f"\n기준(셋 다 맞춤 {len(base)}건) 신호어긋남 평균 "
          f"{base.신호어긋남.mean():+.4f} · "
          f"MACCS 이웃 {base.MACCS_이웃양성률.mean():.3f} · "
          f"Morgan 이웃 {base.Morgan_이웃양성률.mean():.3f}")

    out = C.outdir("보고서") / "켐토피아_원인.xlsx"
    with pd.ExcelWriter(out, engine="openpyxl") as w:
        r.to_excel(w, sheet_name="검정", index=False)
        t.to_excel(w, sheet_name="분자별", index=False)
    print(f"\n→ {out.relative_to(C.BASE)}")


if __name__ == "__main__":
    sys.exit(main())
