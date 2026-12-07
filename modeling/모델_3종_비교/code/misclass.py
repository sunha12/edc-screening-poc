"""오분류 표 — 세 후보가 **어느 분자에서** 틀렸나.

왜 하나
  AUPRC 맞대결 구간이 세 쌍 다 0 을 품었다. 숫자로는 못 고른다.
  교수님 지시 · 「유독 오분류가 되는 데이터 포인트들이 있을 것이다.
  각각 어떤 부분에서 실수하는지 추려 보라」

판정 기준
  Top-k 286 (Sub-train 양성률 × 1,127). **순위 비교용**이지 신규 물질에
  적용할 임계값이 아니다 — 안내 §5.

나누는 칸
  맞은수 3 · 셋 다 맞춤        쉬운 분자
  맞은수 0 · 셋 다 틀림        공통 난제   ← 왜 아무도 못 푸나
  맞은수 2 · 한 모델만 틀림     고유 약점   ← 그 모델이 뭘 놓치나

사용 · python code/misclass.py
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

import common as C

K = 286
MODELS = ["PSH_RF", "YMK_XGB", "CHEMTOPIA_XGB"]

#: 1차 스크리닝 라벨을 만드는 NR5. LBD 2종은 Risk Flag 라 빠져 있다.
NR5 = ["NR-ER", "NR-AR", "NR-Aromatase", "NR-AhR", "NR-PPAR-gamma"]
EXTRA = ["NR-ER-LBD", "NR-AR-LBD"]
PROPS = ["desc_MW", "desc_logP", "desc_TPSA", "desc_HBD", "desc_HBA",
         "desc_RotBonds", "desc_AromaticRings", "desc_FractionCSP3",
         "desc_HeavyAtoms", "desc_QED"]


def table() -> pd.DataFrame:
    """분자 1,127행 × (후보별 판정 · 맞은수 · 라벨 메타 · 물성)."""
    pred = {}
    base = None
    for m in MODELS:
        p = C.OUT / "예측" / f"{m}_validation.csv"
        if not p.exists():
            raise SystemExit(f"{p.name} 가 없다 — 먼저 run_compare.py")
        d = pd.read_csv(p)
        cut = np.sort(d["score"].to_numpy())[::-1][K - 1]
        pred[m] = (d["score"].to_numpy() >= cut).astype(int)
        pred[m + "_score"] = d["score"].to_numpy()
        base = d if base is None else base

    t = pd.DataFrame({C.KEY: base[C.KEY], "y": base[C.TARGET], **pred})
    t["맞은수"] = sum((t[m] == t["y"]).astype(int) for m in MODELS)

    meta = pd.read_parquet(
        C.SCAFFOLD / "features" / "prepared.parquet",
        columns=[C.KEY, "label_confidence", "label_measured_count"]
        + NR5 + EXTRA + PROPS)
    t = t.merge(meta, on=C.KEY, how="left")

    # 양성이면 어느 endpoint 때문인가. -1 미측정 / 0 inactive / 1 active
    t["active_수"] = (t[NR5] == 1).sum(axis=1)
    t["미측정_수"] = (t[NR5] == -1).sum(axis=1)
    t["무리"] = np.where(t["맞은수"] == 3, "셋 다 맞춤",
                np.where(t["맞은수"] == 0, "공통 난제", "갈림"))
    return t


def _summary(t: pd.DataFrame, mask, name: str) -> dict:
    g = t[mask]
    r = {"무리": name, "n": len(g), "양성": int((g.y == 1).sum())}
    r["Medium 라벨"] = f"{(g.label_confidence == 'Medium').mean():.1%}"
    r["측정 endpoint 수"] = round(float(g.label_measured_count.mean()), 2)
    pos = g[g.y == 1]
    r["양성의 active 수"] = round(float(pos.active_수.mean()), 2) if len(pos) else None
    r["양성 중 active 1개뿐"] = (f"{(pos.active_수 == 1).mean():.1%}"
                              if len(pos) else None)
    for c in PROPS:
        r[c.replace("desc_", "")] = round(float(g[c].mean()), 2)
    return r


def main() -> None:
    t = table()
    print(f"Validation {len(t):,} · 양성 {int(t.y.sum())} · Top-k {K}\n")

    print("■ 무리별 개수")
    print(t.groupby(["y", "맞은수"]).size().unstack(fill_value=0).to_string())

    rows = [
        _summary(t, t.맞은수 == 3, "셋 다 맞춤"),
        _summary(t, (t.맞은수 == 0) & (t.y == 1), "공통 난제 · 놓친 양성"),
        _summary(t, (t.맞은수 == 0) & (t.y == 0), "공통 난제 · 헛짚은 음성"),
    ]
    s = pd.DataFrame(rows).set_index("무리").T
    print(f"\n■ 무리별 성격\n{s.to_string()}")

    out = C.outdir("보고서") / "오분류.xlsx"
    with pd.ExcelWriter(out, engine="openpyxl") as w:
        t.to_excel(w, sheet_name="분자별", index=False)
        pd.DataFrame(rows).to_excel(w, sheet_name="무리별", index=False)
    print(f"\n→ {out.relative_to(C.BASE)}")


if __name__ == "__main__":
    sys.exit(main())
