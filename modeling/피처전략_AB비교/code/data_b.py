"""**Strategy B** 의 Feature 정의. 가이드 2절 B-D / B-F / B-M / B-Mor.

Strategy B 의 방향 · expanded descriptor + 1,024 Morgan 재구성
  RDKit descriptor pool 을 넓게 쓰고 강한 상관만 제거하며,
  Morgan 은 1,024 차원 방식으로 재구성한다.

  B-D    디스크립터 **184 + desc_imputed = 185**
         217 → 상수 3 제외 → Ipc 제외 → Pearson |r| ≥ 0.95 greedy → 184
  B-F    Structure Flag **7**            A/B 공통 (common.FLAG7)
  B-M    MACCS **156**                   167 − 상수 5 − 상관 6
  B-Mor  Morgan **1,024**                Phase 1 에서 frequency vs modulo 중 선정

공통분(Train 명단 · fold · 경로)은 `common.py` 에 있다. 여기는 Feature 만 다룬다.

사용
  python code/data_b.py                 점검
  import data_b as B
  tr   = B.load()                       Train 5,631 + B 피처
  X, y, mor = B.xy(tr, "B7")
"""
from __future__ import annotations

import pandas as pd

import common as C
from common import (DATA, FLAG7, GROUP, KEY, OUT, SEED, SMILES,  # noqa: F401
                    TARGET, cv_folds, load_scaffold_folds)

# ══════════════════════════════════════════════════════════════════
#  Strategy B 의 블록 정의
# ══════════════════════════════════════════════════════════════════

#: B-M · MACCS 156 = 167 − 11. 제외 목록은 가이드 B-M 에 적힌 그대로다.
MACCS_DROP_CONST = [0, 1, 2, 4, 166]            # 전 구간 0 — 어떤 분자에도 안 나타남
MACCS_DROP_CORR = [55, 60, 61, 118, 127, 33]    # Pearson 0.95 (55↔60, 127↔143 은 r=1.0)
MACCS156 = [f"MACCS_{i}" for i in range(167)
            if i not in set(MACCS_DROP_CONST + MACCS_DROP_CORR)]

#: B-Mor · Phase 1 후보 둘. 선정 전까지는 둘 다 돌린다.
MOR_CANDIDATES = {
    "B-Mor1": dict(n_bits=1024, mode="frequency"),   # 빈도 상위 1,024 · 충돌 0 · rare tail 제외
    "B-Mor2": dict(n_bits=1024, mode="modulo"),      # hash % 1024 · 충돌 있음
}
MOR_DEFAULT = "B-Mor1"        # Phase 1 선정 · random 4판 전승 · 해석 가능

COMBOS = C.make_combos("B")                      # B1 ~ B8


def descriptor_names() -> list[str]:
    """B-D 의 디스크립터 184종. 출처는 목록 파일 하나뿐이다."""
    t = pd.read_csv(DATA / "features" / "B_디스크립터184_목록.csv", encoding="utf-8-sig")
    names = t[t.columns[0]].tolist()
    assert len(names) == 184, f"목록이 184종이 아니다 · {len(names)}"
    return names


def feature_columns(df: pd.DataFrame | None = None) -> dict[str, list[str]]:
    """블록별 열 이름표. 이름을 직접 적거나 목록 파일에서 읽는다 — 역산하지 않는다."""
    blocks = {"D": descriptor_names() + ["desc_imputed"], "F": FLAG7, "M": MACCS156}
    if df is not None:
        missing = [c for b in blocks.values() for c in b if c not in df.columns]
        if missing:
            raise KeyError(f"프레임에 없는 열 · {missing[:5]}")
    return blocks


# ══════════════════════════════════════════════════════════════════
#  읽기와 조합
# ══════════════════════════════════════════════════════════════════

def load(verbose: bool = False) -> pd.DataFrame:
    """Train 5,631 + Strategy B 의 피처.

    역할 · 공통 뼈대(`common.load_train`)에 B-D 를 더 붙인다.
           B-D 만 파일이 달라서(`B_디스크립터184_계산값.parquet`) 여기서 읽는다.
    반환 · 5,631행 × 365열
           받은 그대로 · mol_id · inchikey_rdkit · label · confidence · random_cv_fold
           붙인 것      · smiles_canonical · D 185 · F 7 · MACCS 167
    주의 · 결측(10종 × 60건)을 채우지 않는다. 대치는 fold 학습부에서.
    """
    df = C.load_train(FLAG7 + [f"MACCS_{i}" for i in range(167)])

    d = pd.read_parquet(DATA / "features" / "B_디스크립터184_계산값.parquet")
    cols = [KEY] + descriptor_names() + ["desc_imputed"]
    missing = [c for c in cols if c not in d.columns]
    if missing:
        raise KeyError(f"계산값 파일에 없는 열 · {missing[:5]}")
    d = d.loc[d[KEY].isin(set(df[KEY])), cols]

    out = df.merge(d, on=KEY)
    assert len(out) == len(df), f"조인으로 행이 바뀌었다 {len(df)} → {len(out)}"

    if verbose:
        b = feature_columns(out)
        print(f"B · Train {len(out):,}행 · D {len(b['D'])} · F {len(b['F'])} · M {len(b['M'])}")
    return out


def combo_columns(combo: str, df: pd.DataFrame | None = None) -> tuple[list[str], bool]:
    """조합 하나가 쓰는 열 이름 + Morgan 필요 여부."""
    return C.combo_columns(combo, COMBOS, feature_columns(df))


def xy(df: pd.DataFrame, combo: str, morgan: str = MOR_DEFAULT):
    """조합 하나의 **X · y · Morgan 설정**을 돌려준다.

    역할 · 「B7 의 입력을 달라」 한 줄로 끝낸다.
    반환 · (X, y, mor) · `phase1_xy()` 와 같은 모양이라 호출부가 구분할 것이 없다
           mor · Morgan 조합이면 설정 dict, 아니면 None
    인자 · morgan · Phase 1 에서 고른 후보. 기본값을 바꾸면 Phase 2 전체가 따라간다.
    주의 · Morgan 1,024 는 여기서 만들지 않는다. **원재료인 SMILES 열을 끼워 보내고,
           파이프라인이 fold 학습부에서 1,024열로 바꾼다**(가이드 규칙).
    """
    cols, need_mor = combo_columns(combo, df)
    X, y = C.xy(df, cols, need_mor)
    return X, y, (MOR_CANDIDATES[morgan] if need_mor else None)


# ══════════════════════════════════════════════════════════════════
#  Phase 1 · Strategy 내부 후보 선정
# ══════════════════════════════════════════════════════════════════

#: 가이드 Phase 1 표 · B 는 Morgan 한 그룹만 후보가 둘이다(D·M 은 이미 확정).
#:   비교    B-Mor1(1024 frequency) vs B-Mor2(1024 modulo)
#:   고정 조건  동일 D_B + 동일 모델/CV
#:   확인 목적  frequency 방식의 이득이 rare tail 손실보다 큰가
PHASE1 = {
    "B-Mor1": dict(blocks=("D",), morgan=MOR_CANDIDATES["B-Mor1"]),
    "B-Mor2": dict(blocks=("D",), morgan=MOR_CANDIDATES["B-Mor2"]),
}


def phase1_xy(df: pd.DataFrame, candidate: str):
    """Phase 1 후보 하나의 **X · y · Morgan 설정**을 돌려준다.

    역할 · 「B-Mor1 과 B-Mor2 를 같은 조건에서 비교」를 한 줄로 만든다.
           D 블록은 양쪽이 같고 Morgan 만 다르다.
    반환 · (X, y, mor) · mor 은 MorganFolder 에 넘길 설정 dict
           X 에는 D 열 + `smiles_canonical` 이 들어 있다.
    예   · X, y, mor = phase1_xy(tr, "B-Mor1")
           pipe = make_pipeline_from(X, "rf", mor)      # 파이프라인이 1,024열 생성
    """
    if candidate not in PHASE1:
        raise KeyError(f"모르는 후보 · {candidate!r} (가능 · {list(PHASE1)})")
    spec = PHASE1[candidate]
    blocks = feature_columns(df)
    cols = [c for b in spec["blocks"] for c in blocks[b]]
    X, y = C.xy(df, cols, spec["morgan"] is not None)
    return X, y, spec["morgan"]


# ══════════════════════════════════════════════════════════════════
#  점검
# ══════════════════════════════════════════════════════════════════

def main() -> None:
    df = load()
    b = feature_columns(df)
    print(f"Strategy B · Train {len(df):,}행 × {df.shape[1]}열")
    print(f"  D {len(b['D']):>4}  디스크립터 184 + desc_imputed")
    print(f"  F {len(b['F']):>4}  A/B 공통")
    print(f"  M {len(b['M']):>4}  MACCS 167 − 상수 5 − 상관 6")
    print(f"  Mor 1,024  Phase 1 후보 · {list(MOR_CANDIDATES)}")

    na = df[b["D"]].isna().sum()
    print(f"\n결측 · D 블록 {int((na>0).sum())}종 · 최대 {int(na.max())}건"
          f" · desc_imputed=1 {int(df.desc_imputed.sum())}건")
    print(f"  F · M 블록 결측 {int(df[b['F']+b['M']].isna().sum().sum())}건")

    print(f"\n[기본] 8개 조합 · xy(tr, 조합)")
    print(f"  {'':<4}{'구성':<20}{'X 열':>7}{'파이프라인 후':>13}")
    for k, v in COMBOS.items():
        X, _, _ = xy(df, k)
        cols, need_mor = combo_columns(k, df)
        print(f"  {k:<4}{' + '.join(v):<20}{X.shape[1]:>7,}"
              f"{len(cols) + (1024 if need_mor else 0):>13,}")

    print(f"\n[Phase 1] 후보 비교 · phase1_xy(tr, 후보)")
    print(f"  {'후보':<9}{'구성':<14}{'X 열':>7}{'Morgan':>18}{'파이프라인 후':>13}")
    for k in PHASE1:
        X, y, mor = phase1_xy(df, k)
        blocks = " + ".join(PHASE1[k]["blocks"]) + (" + Mor" if mor else "")
        spec = f"{mor['n_bits']} {mor['mode']}" if mor else "—"
        after = X.shape[1] - (1 if mor else 0) + (mor["n_bits"] if mor else 0)
        print(f"  {k:<9}{blocks:<14}{X.shape[1]:>7,}{spec:>18}{after:>13,}")
    print("  → 같은 D 블록 위에서 Morgan 접는 방식만 바꿔 비교한다")


if __name__ == "__main__":
    main()
