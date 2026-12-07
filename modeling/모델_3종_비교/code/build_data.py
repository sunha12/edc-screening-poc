"""스캐폴드 원본에서 **필요한 열만** 뽑아 이 폴더에 슬림 표를 만든다. 1회성.

왜 복사하나
  `prepared.parquet` 는 2,266열이고 이번 비교가 쓰는 것은 196열뿐이다.
  원본을 건드리지 않으면서 이 폴더만으로 재현되게 한다.

가져오는 열 (196)
  키·라벨   mol_id · inchikey_rdkit · label_EDC_overall · smiles_canonical
  디스크립터 desc_ 18        → 켐토피아 후보가 통째로, D12 는 그 부분집합
  Flag      FLAG7 7         → 켐토피아 후보
  MACCS     MACCS_0~166 167 → 켐토피아 후보가 통째로, M150 은 그 부분집합

  Morgan 은 열이 아니다. `smiles_canonical` 에서 fold 안에서 만든다.

출처
  prepared.parquet                  디스크립터 · Flag · MACCS
  modeling_dataset_v1_index.csv     smiles_canonical

사용 · python code/build_data.py
"""
from __future__ import annotations

import sys

import pandas as pd

import common as C


def main() -> None:
    need = C.DESC18 + C.FLAG7 + C.MACCS167
    prep_path = C.SCAFFOLD / "features" / "prepared.parquet"
    idx_path = C.SCAFFOLD / "index" / "modeling_dataset_v1_index.csv"
    for p in (prep_path, idx_path):
        if not p.exists():
            raise SystemExit(f"원본이 없다 · {p}")

    prep = pd.read_parquet(prep_path, columns=[C.KEY] + need)
    idx = pd.read_csv(idx_path, usecols=[C.KEY, C.SMILES])
    asn = C.load_assignment()[[C.KEY, C.GROUP, C.TARGET]]

    df = asn.merge(idx, on=C.KEY, how="left").merge(prep, on=C.KEY, how="left")

    # 조인이 행을 바꾸거나 빈 칸을 만들면 여기서 멈춘다.
    if len(df) != len(asn):
        raise SystemExit(f"조인으로 행이 바뀌었다 {len(asn)} → {len(df)}")
    miss = df[[C.SMILES] + need].isna().all(axis=1).sum()
    if miss:
        raise SystemExit(f"피처가 통째로 빈 분자 {miss}건 — mol_id 가 안 맞는다")
    if df[C.SMILES].isna().any():
        raise SystemExit(f"SMILES 결측 {df[C.SMILES].isna().sum()}건")

    C.DATA.mkdir(parents=True, exist_ok=True)
    df.to_parquet(C.SLIM, index=False)

    print(f"{C.SLIM.name} · {len(df):,}행 × {df.shape[1]}열")
    print(f"  desc_ {len(C.DESC18)} · FLAG7 {len(C.FLAG7)} · "
          f"MACCS {len(C.MACCS167)} + 키·라벨·SMILES 4")
    na = df[need].isna().sum()
    print(f"  결측 있는 열 · {na[na > 0].to_dict()}")
    print(f"  양성 {int(df[C.TARGET].sum()):,} / {len(df):,} "
          f"({df[C.TARGET].mean():.2%})")


if __name__ == "__main__":
    sys.exit(main())
