"""두 전략이 공유하는 것 — Train 명단 · fold · 경로 · 가이드 상수.

전략 A·B 가 다른 것은 **Feature 뿐**이다. 데이터·분할·CV·모델·평가는 같아야 한다
(가이드 체크리스트 1~3번). 그 공통분을 여기 모아 둔다.

  data_a.py  Strategy A 의 Feature 정의
  data_b.py  Strategy B 의 Feature 정의
  둘 다 이 모듈의 `load_train()` · `cv_folds()` 를 쓴다.

이 모듈이 하지 않는 일
  · **Test 를 읽지 않는다.** Phase 1~4 는 Train 만 쓴다.
  · 받은 파일을 고치거나 합치지 않는다 — 나뉘어 온 대로 따로 읽는다.
  · 결측을 채우지 않는다 — 대치는 fold 학습부에서 파이프라인이 한다.

사용 · python code/common.py      공통분 점검
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

# ══════════════════════════════════════════════════════════════════
#  상수 — 가이드가 고정한 값. 바꾸면 팀원과 수치가 어긋난다.
# ══════════════════════════════════════════════════════════════════

BASE = Path(__file__).resolve().parents[1]          # …/모델링
DATA = BASE / "data"
OUT = BASE / "outputs"                              # 결과를 쓸 곳 — 여기서는 쓰지 않는다
REPORT = OUT / "보고서"                              # 완성 문서 · 원자료와 섞지 않는다

SEED = 42                                           # 체크리스트 10번
TARGET = "label_EDC_overall"
KEY = "mol_id"                                      # 모든 조인의 기준키
GROUP = "inchikey_rdkit"                            # CV group key
SMILES = "smiles_canonical"                         # Morgan 입력 (피처가 아니다)

#: Structure Flag 7종 · **A/B 공통**이라 어느 쪽도 바꿀 수 없다.
FLAG7 = ["has_halogen", "has_nitrogen", "has_sulfur", "has_phosphorus",
         "has_oxygen", "is_aromatic_rich", "n_OH"]

#: Phase 2 의 8개 조합 구조. A 는 A1~A8, B 는 B1~B8 로 같은 순서를 쓴다.
COMBO_BLOCKS = {
    1: ("D",),                      # Descriptor baseline
    2: ("D", "F"),                  # Flag 의 추가 효과
    3: ("D", "M"),                  # MACCS 의 추가 효과
    4: ("D", "Mor"),                # Morgan 의 추가 효과
    5: ("D", "F", "M"),
    6: ("D", "F", "Mor"),
    7: ("D", "M", "Mor"),           # 두 fingerprint 의 상보성
    8: ("D", "F", "M", "Mor"),      # 전체
}


# ══════════════════════════════════════════════════════════════════
#  1부 · 받은 파일 읽기 — 파일별로 따로
# ══════════════════════════════════════════════════════════════════

def load_index() -> pd.DataFrame:
    """전체 명단 7,039행.

    역할 · 여기서 가져오는 것은 `smiles_canonical` 하나다 —
           라벨·inchikey 는 Train 파일에 이미 들어 있다.
    """
    return pd.read_csv(DATA / "index" / "modeling_dataset_v1_index.csv")


def load_train_splits() -> pd.DataFrame:
    """**Train 5,631 + random fold.** 받은 파일 하나를 그대로 읽는다.

    역할 · `random_cv_fold_assignment_v1.csv` 가 이미 Train 명단 그 자체다 —
           mol_id · inchikey_rdkit · 라벨 · 신뢰도 · fold 가 다 들어 있다.
           **합치지 않는다. 읽기만 한다.**
    """
    df = pd.read_csv(DATA / "train" / "random_cv_fold_assignment_v1.csv")
    assert len(df) == 5631, f"Train 이 5,631 이 아니다 · {len(df)}"
    return df


def load_scaffold_folds() -> pd.DataFrame:
    """scaffold fold 배정을 **따로** 읽는다. Phase 5 비교용.

    주의 · 이 파일만 mol_id 가 없어 inchikey_rdkit 으로 붙인다.
           중복 3건이 있어 접기 전에 같은 InChIKey 가 서로 다른 fold 에
           들어가 있지 않은지 검사한다.
    """
    sca = pd.read_csv(DATA / "train" / "scaffold_cv_diagnostic_v1.csv")
    n_fold = sca.groupby(GROUP)["scaffold_fold"].nunique()
    if n_fold.max() > 1:
        bad = n_fold[n_fold > 1].index.tolist()
        raise ValueError(f"같은 InChIKey 가 서로 다른 scaffold fold 에 있다 · {bad[:5]}")
    sca1 = sca.drop_duplicates(GROUP)[[GROUP, "scaffold_fold", "murcko_scaffold"]]

    base = load_train_splits()[[KEY, GROUP]]
    df = base.merge(sca1, on=GROUP)
    assert len(df) == len(base), f"조인으로 행이 바뀌었다 {len(base)} → {len(df)}"
    return df[[KEY, "scaffold_fold", "murcko_scaffold"]]


def load_train(extra_cols: list[str]) -> pd.DataFrame:
    """Train 5,631 + 요청한 피처 열.

    역할 · 두 전략이 공통으로 쓰는 뼈대. **먼저 Train 으로 범위를 확정하고**
           그 분자들의 피처만 `prepared.parquet` 에서 읽어 붙인다.
    인자 · extra_cols · prepared.parquet 에서 가져올 열 이름
    반환 · 받은 Train 파일 5열 + smiles_canonical + extra_cols
    주의 · 전략별 디스크립터는 파일이 달라서 여기서 읽지 않는다.
           `data_a.load()` / `data_b.load()` 가 각자 붙인다.
    """
    sp = load_train_splits()
    ids = set(sp[KEY])                                  # ← Train 으로 범위 확정

    idx = load_index()
    smi = idx.loc[idx[KEY].isin(ids), [KEY, SMILES]]

    prep = pd.read_parquet(DATA / "features" / "prepared.parquet",
                           columns=[KEY] + extra_cols)
    prep = prep[prep[KEY].isin(ids)]

    df = sp.merge(smi, on=KEY).merge(prep, on=KEY)
    assert len(df) == len(sp), f"조인으로 행이 바뀌었다 {len(sp)} → {len(df)}"
    return df


# ══════════════════════════════════════════════════════════════════
#  2부 · fold 꺼내기
# ══════════════════════════════════════════════════════════════════

def cv_folds(df: pd.DataFrame, scheme: str = "random") -> list[tuple[pd.Index, pd.Index]]:
    """Train 의 (학습부, 검증부) 인덱스 5쌍.

    역할 · 받은 fold 배정을 sklearn 이 쓰는 모양으로 바꿔 준다.
           fold 를 새로 만들지 않는다 — 가이드가 재생성을 금지했다.
    인자 · scheme · 'random'   양성비 폭 0.07%p   ← Phase 1~4 는 이것만
                    'scaffold' 양성비 폭 25.52%p (Phase 5 비교용)
    """
    if scheme == "random":
        fold = df["random_cv_fold"]
    elif scheme == "scaffold":
        sca = load_scaffold_folds().set_index(KEY)["scaffold_fold"]
        fold = df[KEY].map(sca)
    else:
        raise ValueError(f"scheme 은 'random' 또는 'scaffold' · 받은 값 {scheme!r}")

    if fold.isna().any():
        raise ValueError(f"{scheme} fold 에 결측이 있다 · {int(fold.isna().sum())}건")
    # k 번 fold 가 검증부, 나머지 4개가 학습부
    return [(df.index[fold != k], df.index[fold == k]) for k in sorted(fold.unique())]


# ══════════════════════════════════════════════════════════════════
#  3부 · 조합 공통 로직 — data_a · data_b 가 가져다 쓴다
# ══════════════════════════════════════════════════════════════════

def make_combos(prefix: str) -> dict[str, tuple[str, ...]]:
    """'A' 또는 'B' 를 붙여 A1~A8 / B1~B8 을 만든다."""
    return {f"{prefix}{i}": blocks for i, blocks in COMBO_BLOCKS.items()}


def combo_columns(combo: str, combos: dict, blocks: dict) -> tuple[list[str], bool]:
    """조합 하나가 쓰는 표의 열 이름 + Morgan 필요 여부."""
    if combo not in combos:
        raise KeyError(f"모르는 조합 · {combo!r} (가능 · {list(combos)})")
    cols = [c for b in combos[combo] if b != "Mor" for c in blocks[b]]
    return cols, ("Mor" in combos[combo])


def xy(df: pd.DataFrame, cols: list[str], need_mor: bool) -> tuple[pd.DataFrame, pd.Series]:
    """X 와 y. Morgan 조합이면 원재료인 SMILES 열을 끼워 보낸다."""
    use = cols + [SMILES] if need_mor else cols
    return df[use].copy(), df[TARGET].copy()


# ══════════════════════════════════════════════════════════════════
#  4부 · 점검 — python code/common.py 로 실행
# ══════════════════════════════════════════════════════════════════

def main() -> None:
    df = load_train(FLAG7)
    print(f"Train {len(df):,}행 × {df.shape[1]}열")
    print(f"  {list(df.columns[:6])} + Flag 7")
    print(f"\n양성 {int(df[TARGET].sum()):,} / {len(df):,} ({df[TARGET].mean()*100:.2f}%)")
    print("  Test 1,408 은 이 모듈이 읽지 않는다")

    for scheme in ("random", "scaffold"):
        folds = cv_folds(df, scheme)
        rates = [df.loc[va, TARGET].mean() * 100 for _, va in folds]
        print(f"\n{scheme} CV · 검증부 {[len(v) for _, v in folds]}")
        print("  양성비 " + " · ".join(f"{r:.2f}%" for r in rates)
              + f"   폭 {max(rates)-min(rates):.2f}%p")

    print(f"\n조합 구조 (A·B 공통)")
    for i, bl in COMBO_BLOCKS.items():
        print(f"  {i} · {' + '.join(bl)}")


if __name__ == "__main__":
    main()
