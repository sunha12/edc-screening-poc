"""Phase 4 Bridge · A·B 블록을 섞은 최소 교차 조합.

가이드 5절
  MACCS   A3 = D_A+M_A / B3 = D_B+M_B    추가 · **D_A+M_B** / **D_B+M_A**
  Morgan  A4 = D_A+Mor_A / B4 = D_B+Mor_B 추가 · **D_A+Mor_B** / **D_B+Mor_A**

목적 · Descriptor 를 고정하고 fingerprint 만 바꿔 **M_A vs M_B · Mor_A vs Mor_B**
       를 본다. Phase 3 은 두 블록이 동시에 달라 블록 하나의 효과를 못 봤다.

A3·B3·A4·B4 는 Phase 2 에서 이미 돌렸다 — 여기서는 **교차 4개만** 새로 돌린다.
넷을 합치면 2×2 가 되어 블록 효과를 떼어 볼 수 있다.

        M_A        M_B
  D_A   A3         DA_MB
  D_B   DB_MA      B3

Phase 1 선정 후보를 쓴다 · M_A = A-M2(150) · Mor_A = A-Mor1(2048 modulo)
                          M_B = 156        · Mor_B = B-Mor1(1024 frequency)

사용 · python code/data_bridge.py
"""
from __future__ import annotations

import pandas as pd

import common as C
import data_a as A
import data_b as B
from common import KEY, SMILES, TARGET  # noqa: F401

#: 교차 조합 4개. 블록 이름은 전략을 붙여 구분한다.
CROSS = {
    "DA_MB":   dict(desc="A", maccs="B", morgan=None),
    "DB_MA":   dict(desc="B", maccs="A", morgan=None),
    "DA_MorB": dict(desc="A", maccs=None, morgan="B"),
    "DB_MorA": dict(desc="B", maccs=None, morgan="A"),
}

#: 2×2 를 이루는 짝. Phase 2 결과와 함께 읽어야 의미가 생긴다.
GRIDS = {
    "MACCS":  dict(rows=("D_A", "D_B"), cols=("M_A", "M_B"),
                   cells={("D_A", "M_A"): "A3", ("D_A", "M_B"): "DA_MB",
                          ("D_B", "M_A"): "DB_MA", ("D_B", "M_B"): "B3"}),
    "Morgan": dict(rows=("D_A", "D_B"), cols=("Mor_A", "Mor_B"),
                   cells={("D_A", "Mor_A"): "A4", ("D_A", "Mor_B"): "DA_MorB",
                          ("D_B", "Mor_A"): "DB_MorA", ("D_B", "Mor_B"): "B4"}),
}


def load() -> pd.DataFrame:
    """Train 5,631 + A·B 양쪽 블록 전부.

    A-D 12 · B-D 185 · Flag 7 · MACCS 167 이 한 표에 들어간다.
    이름 체계가 달라(desc_MW vs MolWt) 섞일 염려가 없다.
    """
    df = C.load_train(A.DESC12 + C.FLAG7 + [f"MACCS_{i}" for i in range(167)])

    d = pd.read_parquet(C.DATA / "features" / "B_디스크립터184_계산값.parquet")
    cols = [KEY] + B.descriptor_names() + ["desc_imputed"]
    d = d.loc[d[KEY].isin(set(df[KEY])), cols]

    out = df.merge(d, on=KEY)
    assert len(out) == len(df), f"조인으로 행이 바뀌었다 {len(df)} → {len(out)}"
    return out


def blocks(df: pd.DataFrame | None = None) -> dict[str, list[str]]:
    """전략별 블록 이름표. Phase 1 선정 후보를 쓴다."""
    return {
        "D_A": list(A.DESC12),
        "D_B": B.descriptor_names() + ["desc_imputed"],
        "M_A": A.maccs_columns(A.MACCS_DEFAULT),     # A-M2 · 150
        "M_B": B.MACCS156,                           # 156
        "F": C.FLAG7,
    }


def morgan_spec(which: str) -> dict:
    """Mor_A = A-Mor1(2048 modulo) · Mor_B = B-Mor1(1024 frequency)"""
    return (A.MOR_CANDIDATES[A.MOR_DEFAULT] if which == "A"
            else B.MOR_CANDIDATES[B.MOR_DEFAULT])


def xy(df: pd.DataFrame, cross: str):
    """교차 조합 하나의 X · y · Morgan 설정."""
    if cross not in CROSS:
        raise KeyError(f"모르는 조합 · {cross!r} (가능 · {list(CROSS)})")
    spec = CROSS[cross]
    bl = blocks(df)
    cols = list(bl[f"D_{spec['desc']}"])
    if spec["maccs"]:
        cols += bl[f"M_{spec['maccs']}"]
    mor = morgan_spec(spec["morgan"]) if spec["morgan"] else None
    return C.xy(df, cols, mor is not None) + (mor,)


def main() -> None:
    df = load()
    bl = blocks(df)
    print(f"Train {len(df):,}행 × {df.shape[1]}열")
    for k, v in bl.items():
        print(f"  {k:<5}{len(v):>5}")
    print(f"  Mor_A  {morgan_spec('A')}")
    print(f"  Mor_B  {morgan_spec('B')}")

    print(f"\n교차 조합 4개")
    print(f"  {'':<10}{'구성':<20}{'X 열':>7}{'Morgan':>18}{'최종':>9}")
    for k in CROSS:
        X, y, mor = xy(df, k)
        spec = CROSS[k]
        name = f"D_{spec['desc']}" + (f" + M_{spec['maccs']}" if spec["maccs"]
                                      else f" + Mor_{spec['morgan']}")
        mt = f"{mor['n_bits']} {mor['mode']}" if mor else "—"
        n = X.shape[1] - (1 if mor else 0) + (mor["n_bits"] if mor else 0)
        print(f"  {k:<10}{name:<20}{X.shape[1]:>7,}{mt:>18}{n:>9,}")

    print(f"\n2×2 구조 — Phase 2 결과와 합쳐야 의미가 생긴다")
    for g, spec in GRIDS.items():
        print(f"  [{g}]")
        print(f"    {'':<7}" + "".join(f"{c:>11}" for c in spec["cols"]))
        for r in spec["rows"]:
            print(f"    {r:<7}" + "".join(f"{spec['cells'][(r, c)]:>11}"
                                          for c in spec["cols"]))

    # A·B 디스크립터가 섞이지 않는지
    ov = set(bl["D_A"]) & set(bl["D_B"])
    print(f"\n  D_A ∩ D_B · {len(ov)}개 {sorted(ov) if ov else '(없음)'}")
    print(f"  M_A ∩ M_B · {len(set(bl['M_A']) & set(bl['M_B']))}개"
          f"  (같은 MACCS 표준이라 겹치는 것이 정상)")


if __name__ == "__main__":
    main()
