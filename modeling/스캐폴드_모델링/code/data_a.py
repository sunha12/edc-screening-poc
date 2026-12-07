"""**Strategy A** 의 Feature 정의. 가이드 1절 A-D / A-F / A-M / A-Mor.

Strategy A 의 방향 · Feature Audit 기반
  각 representation 의 구조와 의미를 확인하고, 명백한 중복·불안정성은 정리하되
  구조 정보 손실은 보수적으로 관리한다.

  A-D    디스크립터 **12**              18종을 audit 한 뒤 12종으로 정리
  A-F    Structure Flag **7**           A/B 공통 (common.FLAG7)
  A-M    MACCS **159 또는 150**         Phase 1 에서 둘 중 하나 선정
  A-Mor  Morgan **2,048 또는 4,096**    Phase 1 에서 둘 중 하나 선정

**이 모듈은 팀원 1(Strategy A)의 정의다.** 우리가 쓰는 곳은 Phase 4 Bridge 뿐이다 —
`D_A + M_B` · `D_B + M_A` · `D_A + Mor_B` · `D_B + Mor_A` 네 조합.
Phase 2·3 의 A1~A8 은 팀원이 돌리고 우리는 결과만 받는다.

주의 · A-D 12종은 `prepared.parquet` 의 `desc_*` 열에서 가져온다. 팀원이 실제로
       같은 값을 쓰는지는 **대조해 봐야 한다**(아래 main 의 경고 참고).

사용
  python code/data_a.py                 점검
  import data_a as A
  tr   = A.load()
  X, y, mor = A.xy(tr, "A7")
"""
from __future__ import annotations

import pandas as pd

import common as C
from common import (DATA, FLAG7, GROUP, KEY, OUT, SEED, SMILES,  # noqa: F401
                    TARGET, cv_folds, load_scaffold_folds)

# ══════════════════════════════════════════════════════════════════
#  Strategy A 의 블록 정의
# ══════════════════════════════════════════════════════════════════

#: A-D · 디스크립터 12종. 가이드 1절 표 순서 그대로.
DESC12 = [
    "desc_MW",                  # 분자량
    "desc_logP",                # 지용성
    "desc_HBD",                 # Hydrogen-bond donor 수
    "desc_HBA",                 # Hydrogen-bond acceptor 수
    "desc_RotBonds",            # 회전 가능 결합
    "desc_AromaticRings",       # 방향족 고리 수
    "desc_NumAliphaticRings",   # 지방족 고리 수
    "desc_FractionCSP3",        # sp3 carbon 비율
    "desc_Stereocenters",       # 입체중심 수 — RDKit 재계산값
    "desc_QED",                 # drug-likeness summary
    "desc_MaxPartialCharge",    # 최대 부분전하
    "desc_MinPartialCharge",    # 최소 부분전하
]

#: A-M · Phase 1 후보 둘. 제외 bit 는 가이드 1절 표 그대로다.
MACCS_CANDIDATES = {
    # 구조 의미 보존을 우선한 보수적 후보
    "A-M1": [0, 1, 2, 4, 166, 6, 10, 35],
    # high-redundancy cluster 를 추가 정리한 후보
    "A-M2": [0, 1, 2, 4, 6, 10, 24, 32, 35, 51, 55, 56, 61, 110, 118, 127, 166],
}
MACCS_DEFAULT = "A-M2"          # Phase 1 선정 · 차이 0.001 → 더 작은 쪽

#: A-Mor · Phase 1 후보 둘. 둘 다 표준 hashed(modulo) 이고 hash space 만 다르다.
MOR_CANDIDATES = {
    "A-Mor1": dict(n_bits=2048, mode="modulo"),   # 현재 baseline representation
    "A-Mor2": dict(n_bits=4096, mode="modulo"),   # hash space 확대 → collision 감소 확인
}
MOR_DEFAULT = "A-Mor1"        # Phase 1 선정 · 2승 2패 → 차원·시간 절반

COMBOS = C.make_combos("A")                       # A1 ~ A8


def maccs_columns(candidate: str = MACCS_DEFAULT) -> list[str]:
    """A-M 후보 하나의 열 이름. 가이드가 적은 제외 bit 를 뺀 나머지다."""
    if candidate not in MACCS_CANDIDATES:
        raise KeyError(f"모르는 후보 · {candidate!r} (가능 · {list(MACCS_CANDIDATES)})")
    drop = set(MACCS_CANDIDATES[candidate])
    return [f"MACCS_{i}" for i in range(167) if i not in drop]


def feature_columns(df: pd.DataFrame | None = None,
                    maccs: str = MACCS_DEFAULT) -> dict[str, list[str]]:
    """블록별 열 이름표. A-M 은 Phase 1 선정 결과에 따라 달라진다."""
    blocks = {"D": list(DESC12), "F": FLAG7, "M": maccs_columns(maccs)}
    if df is not None:
        missing = [c for b in blocks.values() for c in b if c not in df.columns]
        if missing:
            raise KeyError(f"프레임에 없는 열 · {missing[:5]}")
    return blocks


# ══════════════════════════════════════════════════════════════════
#  읽기와 조합
# ══════════════════════════════════════════════════════════════════

def load(verbose: bool = False) -> pd.DataFrame:
    """Train 5,631 + Strategy A 의 피처.

    역할 · A 는 디스크립터도 `prepared.parquet` 에 있어서 공통 뼈대 한 번으로 끝난다.
    반환 · 5,631행 × 193열
           받은 그대로 · mol_id · inchikey_rdkit · label · confidence · random_cv_fold
           붙인 것      · smiles_canonical · D 12 · F 7 · MACCS 167
    """
    df = C.load_train(DESC12 + FLAG7 + [f"MACCS_{i}" for i in range(167)])
    if verbose:
        b = feature_columns(df)
        print(f"A · Train {len(df):,}행 · D {len(b['D'])} · F {len(b['F'])} · M {len(b['M'])}")
    return df


def combo_columns(combo: str, df: pd.DataFrame | None = None,
                  maccs: str = MACCS_DEFAULT) -> tuple[list[str], bool]:
    """조합 하나가 쓰는 열 이름 + Morgan 필요 여부."""
    return C.combo_columns(combo, COMBOS, feature_columns(df, maccs))


def xy(df: pd.DataFrame, combo: str,
       maccs: str = MACCS_DEFAULT, morgan: str = MOR_DEFAULT):
    """조합 하나의 **X · y · Morgan 설정**을 돌려준다.

    역할 · 「A7 의 입력을 달라」 한 줄로 끝낸다.
    반환 · (X, y, mor) · `phase1_xy()` 와 같은 모양이라 호출부가 구분할 것이 없다
           mor · Morgan 조합이면 설정 dict, 아니면 None
    인자 · maccs · morgan · Phase 1 에서 고른 후보.
           기본값을 바꾸면 Phase 2 전체가 따라간다.
    """
    cols, need_mor = combo_columns(combo, df, maccs)
    X, y = C.xy(df, cols, need_mor)
    return X, y, (MOR_CANDIDATES[morgan] if need_mor else None)


# ══════════════════════════════════════════════════════════════════
#  Phase 1 · Strategy 내부 후보 선정
# ══════════════════════════════════════════════════════════════════

#: 가이드 Phase 1 표 · A 는 두 그룹이 후보 둘씩이다.
#:   ① A-M1(159)  vs A-M2(150)    고정 조건 동일 D_A · 확인 목적 추가 pruning 이 나은가
#:   ② A-Mor1(2048) vs A-Mor2(4096) 고정 조건 동일 D_A · 확인 목적 hash space 확대 효과
PHASE1 = {
    "A-M1":   dict(blocks=("D", "M"), maccs="A-M1", morgan=None),
    "A-M2":   dict(blocks=("D", "M"), maccs="A-M2", morgan=None),
    "A-Mor1": dict(blocks=("D",), maccs=None, morgan=MOR_CANDIDATES["A-Mor1"]),
    "A-Mor2": dict(blocks=("D",), maccs=None, morgan=MOR_CANDIDATES["A-Mor2"]),
}

#: 어느 쌍끼리 비교하는지. Phase 1 은 그룹 안에서만 겨룬다.
PHASE1_PAIRS = {
    "MACCS":  ("A-M1", "A-M2"),
    "Morgan": ("A-Mor1", "A-Mor2"),
}


def phase1_xy(df: pd.DataFrame, candidate: str):
    """Phase 1 후보 하나의 **X · y · Morgan 설정**을 돌려준다.

    역할 · 「A-M1 vs A-M2」와 「A-Mor1 vs A-Mor2」를 같은 조건에서 비교하게 한다.
           두 비교 모두 D 블록을 고정하고 한 블록만 바꾼다.
    반환 · (X, y, mor) · mor 은 MorganFolder 에 넘길 설정 dict (MACCS 비교면 None)
    예   · X, y, mor = phase1_xy(tr, "A-M1")    → D 12 + MACCS 159 = 171열 · mor None
           X, y, mor = phase1_xy(tr, "A-Mor2")  → D 12 + SMILES 1 = 13열 · mor 4096
    """
    if candidate not in PHASE1:
        raise KeyError(f"모르는 후보 · {candidate!r} (가능 · {list(PHASE1)})")
    spec = PHASE1[candidate]
    blocks = feature_columns(df, spec["maccs"] or MACCS_DEFAULT)
    cols = [c for b in spec["blocks"] for c in blocks[b]]
    X, y = C.xy(df, cols, spec["morgan"] is not None)
    return X, y, spec["morgan"]


# ══════════════════════════════════════════════════════════════════
#  점검
# ══════════════════════════════════════════════════════════════════

def main() -> None:
    df = load()
    print(f"Strategy A · Train {len(df):,}행 × {df.shape[1]}열")
    for cand in MACCS_CANDIDATES:
        b = feature_columns(df, cand)
        print(f"  {cand} · D {len(b['D'])} · F {len(b['F'])} · M {len(b['M']):>3}"
              f"  (제외 {len(MACCS_CANDIDATES[cand])}개)")
    print(f"  A-Mor 후보 · "
          + " · ".join(f"{k} {v['n_bits']}" for k, v in MOR_CANDIDATES.items()))

    na = df[DESC12].isna().sum()
    bad = na[na > 0]
    print(f"\n결측 · D 블록 {len(bad)}종" + (f" · {dict(bad)}" if len(bad) else ""))

    print(f"\n[기본] 8개 조합 · xy(tr, 조합)      (A-M1 · A-Mor1 기준)")
    print(f"  {'':<4}{'구성':<20}{'X 열':>7}{'파이프라인 후':>13}")
    for k, v in COMBOS.items():
        X, _, _ = xy(df, k)
        cols, need_mor = combo_columns(k, df)
        n_mor = MOR_CANDIDATES[MOR_DEFAULT]["n_bits"] if need_mor else 0
        print(f"  {k:<4}{' + '.join(v):<20}{X.shape[1]:>7,}{len(cols) + n_mor:>13,}")

    print(f"\n[Phase 1] 후보 비교 · phase1_xy(tr, 후보)")
    print(f"  {'그룹':<8}{'후보':<9}{'구성':<14}{'X 열':>7}{'Morgan':>16}{'파이프라인 후':>13}")
    for grp, pair in PHASE1_PAIRS.items():
        for k in pair:
            X, y, mor = phase1_xy(df, k)
            blocks = " + ".join(PHASE1[k]["blocks"]) + (" + Mor" if mor else "")
            mtxt = f"{mor['n_bits']} {mor['mode']}" if mor else "—"
            after = X.shape[1] - (1 if mor else 0) + (mor["n_bits"] if mor else 0)
            print(f"  {grp:<8}{k:<9}{blocks:<14}{X.shape[1]:>7,}{mtxt:>16}{after:>13,}")
    print("  → 그룹 안에서만 겨룬다. D 블록은 양쪽이 같다")

    print("\n[출처] A-D 12종은 켐토피아 제공 계산값(with_descriptors.csv)이다.")
    print("  A·B 가 같은 원천을 쓰므로 따로 대조할 것이 없다.")
    print("  desc_Stereocenters 만 원본이 전 구간 0 이라 SMILES 에서 재계산해 덮어썼다")
    print("  — 가이드 A-D 9번의 「RDKit 재계산값 사용」과 일치한다.")
    print("  A-M1 167 − 8 = 159 · A-M2 167 − 17 = 150 · 가이드 수치와 맞는다.")


if __name__ == "__main__":
    main()
