"""받은 train 5,631 에 Bemis-Murcko scaffold 5-fold 를 배정한다 — 표준 방식.

받은 파일은 하나도 건드리지 않는다. train/test 분할도 받은 그대로다.
바꾸는 것은 train 안의 fold 배정 기준 하나뿐이다 —
`random_cv_fold_assignment_v1.csv` 의 random_cv_fold 자리에 scaffold_cv_fold 가 들어간다.

알고리즘 · DeepChem `ScaffoldSplitter` 와 같다.
  ① 분자마다 Murcko scaffold SMILES 를 구한다 (`includeChirality=False`, DeepChem 기본값)
  ② 같은 scaffold 문자열끼리 group 으로 묶는다
     고리가 없는 분자는 빈 문자열이 되어 **전부 한 group** 이 된다.
     표준 구현이 scaffold 문자열을 그대로 group 키로 쓰기 때문이다.
     받은 파일의 `[NO_MURCKO_SCAFFOLD]` 가 바로 이 group 이다. 같은 규약을 쓴다.
  ③ group 을 크기 내림차순으로 정렬해 그때그때 **가장 작은 fold** 에 통째로 넣는다

**층화하지 않는다.** scaffold split 은 골격 분포가 어긋난 상황의 성능을 비관적으로
재는 장치다. 골격이 어긋나면 라벨 분포도 같이 어긋나는 것이 정상이고, fold 별
양성비가 벌어지는 것은 버그가 아니라 이 split 이 보여주려는 신호다. 라벨을 보고
group 배치를 정하면 그 신호가 지워져 split 이 낙관적으로 바뀐다.

쓰는 법 · 모델 선정에는 쓰지 않는다. random CV 로 고르고, 이 fold 는 미지 골격
          일반화 점검에 **fold 별로** 본다. 5-fold 평균·SD 로 뭉치면 안 된다.

출력 · data/train/scaffold_cv_fold_assignment_v1.csv
입력 · 같은 폴더의 data/ — 받은 자료를 복사해 왔다. 폴더 밖을 읽지 않는다.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")

BASE = Path(__file__).resolve().parents[1]       # …/스캐폴드_모델링
DATA = BASE / "data"                            # 이 폴더 안에서만 읽고 쓴다

KEY, GROUP, Y = "mol_id", "inchikey_rdkit", "label_EDC_overall"
SMILES = "smiles_canonical"
NOSCAF = "[NO_MURCKO_SCAFFOLD]"          # 받은 파일과 같은 표기
N_FOLD = 5
OUT = DATA / "train" / "scaffold_cv_fold_assignment_v1.csv"


def murcko(smiles: pd.Series) -> pd.Series:
    """Murcko scaffold SMILES. 고리가 없으면 빈 문자열이 된다 (알고리즘 ② 참조)."""
    v = []
    for s in smiles:
        m = Chem.MolFromSmiles(s)
        if m is None:
            v.append(None)
            continue
        try:
            v.append(MurckoScaffold.MurckoScaffoldSmiles(mol=m, includeChirality=False))
        except Exception:
            v.append(None)
    return pd.Series(v, index=smiles.index, dtype=object)


def assign_folds(group_size: "pd.Series[int]") -> dict[str, int]:
    """크기 내림차순으로 가장 작은 fold 에 넣는다 (알고리즘 ③).

    주의 · 크기가 같은 group 끼리는 scaffold 문자열 사전순으로 깬다.
           정렬 순서를 고정하지 않으면 실행마다 fold 3~5 가 달라진다.
    """
    order = sorted(group_size.items(), key=lambda kv: (-kv[1], kv[0]))
    load = [0] * N_FOLD
    out: dict[str, int] = {}
    for scaffold, n in order:
        k = min(range(N_FOLD), key=lambda i: load[i])
        out[scaffold] = k + 1
        load[k] += n
    return out


def main() -> None:
    # ── 1. 받은 train 명단 (이 파일이 train 그 자체다) ──────────────
    tr = pd.read_csv(DATA / "train" / "random_cv_fold_assignment_v1.csv")
    assert len(tr) == 5631, f"train 이 5,631 이 아니다 · {len(tr)}"

    idx = pd.read_csv(DATA / "index" / "modeling_dataset_v1_index.csv",
                      usecols=[KEY, GROUP, SMILES])
    df = tr.merge(idx[[KEY, SMILES]], on=KEY, how="left")
    assert len(df) == len(tr), f"조인으로 행이 바뀌었다 {len(tr)} → {len(df)}"
    assert df[SMILES].notna().all(), "SMILES 결측이 있다"

    # ── 2. scaffold 계산 ──────────────────────────────────────────
    df["murcko_scaffold"] = murcko(df[SMILES])
    assert df["murcko_scaffold"].notna().all(), "RDKit 이 파싱하지 못한 분자가 있다"

    # 같은 InChIKey 인데 토토머 표기가 달라 scaffold 가 갈리는 3쌍이 있다
    # (바르비투르산·시아누르산 계열의 케토형 ↔ 엔올형).
    # 대표를 하나로 통일해야 중복쌍이 서로 다른 fold 로 가지 않는다.
    # 규칙 · 데이터셋 전체에서 더 흔한 scaffold 를 대표로 (동률이면 사전순).
    #        흔한 쪽이 표준 표기이고, 이 규칙이 받은 diagnostic 3쌍 모두와 일치한다.
    freq = df["murcko_scaffold"].value_counts()
    rep = (df.groupby(GROUP)["murcko_scaffold"]
             .apply(lambda s: min(s.unique(), key=lambda v: (-freq[v], v))))
    n_fix = int((df[GROUP].map(rep) != df["murcko_scaffold"]).sum())
    df["murcko_scaffold"] = df[GROUP].map(rep)

    acyclic = df["murcko_scaffold"] == ""
    df.loc[acyclic, "murcko_scaffold"] = NOSCAF

    print(f"train {len(df):,}건 · 비고리 {int(acyclic.sum()):,}건(한 group) · "
          f"고리 scaffold {df.loc[~acyclic, 'murcko_scaffold'].nunique():,}종 · "
          f"group 합계 {df['murcko_scaffold'].nunique():,}개")
    if n_fix:
        print(f"  InChIKey 대표 scaffold 로 통일한 행 {n_fix}건 (토토머 표기 차이)")

    # ── 3. fold 배정 ──────────────────────────────────────────────
    size = df.groupby("murcko_scaffold").size()
    df["scaffold_cv_fold"] = df["murcko_scaffold"].map(assign_folds(size))

    # ── 4. 검증 ───────────────────────────────────────────────────
    assert df["scaffold_cv_fold"].between(1, N_FOLD).all(), "fold 번호가 1~5 가 아니다"
    ng = df.groupby("murcko_scaffold")["scaffold_cv_fold"].nunique()
    assert ng.max() == 1, f"같은 scaffold 가 여러 fold 에 갈렸다 · {ng[ng > 1].index[:5].tolist()}"
    nd = df.groupby(GROUP)["scaffold_cv_fold"].nunique()
    assert nd.max() == 1, f"같은 InChIKey 가 여러 fold 에 갈렸다 · {nd[nd > 1].index[:5].tolist()}"
    assert set(df[KEY]) == set(tr[KEY]), "train 명단이 바뀌었다"
    assert df[KEY].is_unique, "mol_id 가 중복이다"

    # ── 5. 저장 — 받은 random 파일과 같은 5열 + scaffold 열 ─────────
    cols = [KEY, GROUP, Y, "label_confidence", "murcko_scaffold", "scaffold_cv_fold"]
    df[cols].to_csv(OUT, index=False, encoding="utf-8")   # 받은 파일과 같이 BOM 없음
    print(f"저장 · {OUT.relative_to(BASE)}  ({len(df):,}행 · {len(cols)}열)")

    # ── 6. fold 구성 보고 ─────────────────────────────────────────
    g = df.groupby("scaffold_cv_fold").agg(n=(Y, "size"), 양성=(Y, "sum"))
    g["양성비%"] = (g["양성"] / g["n"] * 100).round(2)
    g["group수"] = df.groupby("scaffold_cv_fold")["murcko_scaffold"].nunique()
    g["최대group"] = df.groupby("scaffold_cv_fold")["murcko_scaffold"].apply(
        lambda s: f"{s.value_counts().index[0][:22]} ({s.value_counts().iloc[0]})")
    print()
    print("── fold 구성 ──")
    print(g.to_string())
    print(f"양성비 폭 {g['양성비%'].max() - g['양성비%'].min():.2f}%p  "
          "← scaffold split 에서는 벌어지는 것이 정상이다")

    # ── 7. 받은 파일과 대조 ───────────────────────────────────────
    # 주의 · 받은 파일은 중복 InChIKey 3건이 있어 접지 않고 조인하면 행이 늘어난다.
    sca = pd.read_csv(DATA / "train" / "scaffold_cv_diagnostic_v1.csv")
    s1 = sca.drop_duplicates(GROUP)[[GROUP, "murcko_scaffold", "scaffold_fold"]].rename(
        columns={"murcko_scaffold": "받은scaffold", "scaffold_fold": "받은fold"})
    c = df[[GROUP, "murcko_scaffold", "scaffold_cv_fold"]].merge(s1, on=GROUP, how="left")
    assert len(c) == len(df), f"대조 조인으로 행이 바뀌었다 {len(df)} → {len(c)}"
    agree = (c["murcko_scaffold"] == c["받은scaffold"]).mean() * 100
    print()
    print(f"받은 diagnostic 과 scaffold 문자열 일치 {agree:.2f}%  ({len(c):,}건 기준)")
    print(f"fold 배정 일치 {(c['scaffold_cv_fold'] == c['받은fold']).mean() * 100:.2f}%")
    print("우리 fold(행) × 받은 fold(열):")
    print(pd.crosstab(c["scaffold_cv_fold"], c["받은fold"]).to_string())


if __name__ == "__main__":
    main()
