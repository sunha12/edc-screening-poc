"""0단계-① 원본 CSV → `data/features/prepared.parquet`.

이 파일 뒤로는 전부 이 parquet 하나를 읽는다. 원본 CSV 를 직접 읽는 모듈은 없다.

입력 · <이 폴더의 두 단계 위>/data/EDC_PredDB/processed/with_descriptors.csv
       7,581행 × 2,261열 · 35MB · **이 폴더 밖에 있다**
       없으면 0단계를 건너뛰면 된다 — data/features/ 에 산출물이 들어 있다
출력 · 스캐폴드_모델링/data/features/prepared.parquet          7,581행 × 2,266열

원본에 더하는 5열
  desc_Stereocenters      원본이 전 구간 0 이라 SMILES 에서 다시 센다 (덮어쓰기)
  label_EDC_overall_LBD   NR5 + LBD2 OR · 비교용 라벨
  key14                   InChIKey 앞 14자 · 파일의 inchikey 는 자리표시자다
  scaffold                Murcko scaffold SMILES
  nonstd_element          표준 유기원소 밖 원소 포함 여부 · 부분전하 결측 사유
  charge_imputed          부분전하 대치 표시 (실제 대치는 fold 안에서)

사용 · python code/build_prepared.py [--out <경로>] [--force]
"""
from __future__ import annotations

import argparse
import re
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors as rdmd
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")

BASE = Path(__file__).resolve().parents[1]              # …/스캐폴드_모델링
RAW = (BASE.parents[1] / "data" / "EDC_PredDB" / "processed"
       / "with_descriptors.csv")   # 이 폴더 밖 · 없으면 0단계를 건너뛴다
DEFAULT_OUT = BASE / "data" / "features" / "prepared.parquet"

N_RAW = 7581
NR5 = ["NR-ER", "NR-AR", "NR-Aromatase", "NR-AhR", "NR-PPAR-gamma"]
LBD2 = ["NR-ER-LBD", "NR-AR-LBD"]
CHARGE = ["desc_MaxPartialCharge", "desc_MinPartialCharge"]
ORGANIC = {"C", "H", "N", "O", "S", "P", "F", "Cl", "Br", "I",
           "c", "n", "o", "s", "p"}


def _mols(smiles: pd.Series):
    for s in smiles:
        yield Chem.MolFromSmiles(s) if isinstance(s, str) else None


def stereocenters(smiles: pd.Series) -> pd.Series:
    """R/S 표기와 무관한 **전체** 입체중심 수. 표기 없는 것도 포함한다."""
    v = [np.nan if m is None else rdmd.CalcNumAtomStereoCenters(Chem.AddHs(m))
         for m in _mols(smiles)]
    return pd.Series(v, index=smiles.index, dtype=float)


def inchikey14(smiles: pd.Series) -> pd.Series:
    v = [Chem.MolToInchiKey(m).split("-")[0] if m else None
         for m in _mols(smiles)]
    return pd.Series(v, index=smiles.index, dtype=object)


def murcko(smiles: pd.Series) -> pd.Series:
    """고리가 없는 분자는 빈 문자열이 된다. 그대로 둔다."""
    v = []
    for m in _mols(smiles):
        try:
            v.append(MurckoScaffold.MurckoScaffoldSmiles(mol=m) if m else None)
        except Exception:
            v.append(None)
    return pd.Series(v, index=smiles.index, dtype=object)


def nonstandard(smiles: pd.Series) -> pd.Series:
    """Gasteiger 부분전하 계산이 실패하는 이유가 이것이다."""
    v = [not set(re.findall(r"\[([A-Z][a-z]?)", s)).issubset(ORGANIC)
         if isinstance(s, str) else False for s in smiles]
    return pd.Series(v, index=smiles.index, dtype=bool)


def build(out: Path) -> pd.DataFrame:
    if not RAW.exists():
        raise SystemExit(f"원본이 없다 · {RAW}")
    df = pd.read_csv(RAW, low_memory=False)
    if len(df) != N_RAW:
        raise SystemExit(f"행 수가 다르다 · {len(df)} (={N_RAW} 이어야 한다)")
    print(f"원본 {df.shape[0]:,}행 × {df.shape[1]:,}열")

    df["desc_Stereocenters"] = stereocenters(df["smiles_canonical"])

    m7 = df[NR5 + LBD2].to_numpy()
    df["label_EDC_overall_LBD"] = np.where(
        (m7 == -1).all(axis=1), -1, (m7 == 1).any(axis=1).astype(int))

    df["key14"] = inchikey14(df["smiles_canonical"])
    df["scaffold"] = murcko(df["smiles_canonical"])
    df["nonstd_element"] = nonstandard(df["smiles_canonical"])
    df["charge_imputed"] = df[CHARGE].isna().any(axis=1).astype(int)

    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    print(f"\n{out}")
    print(f"  {df.shape[0]:,}행 × {df.shape[1]:,}열")
    print(f"  label_confidence != Low · {(df.label_confidence != 'Low').sum():,}건")
    print(f"  입체중심 > 0 · {(df.desc_Stereocenters > 0).sum():,}건")
    print(f"  scaffold 빈 문자열 · {(df.scaffold == '').sum():,}건")
    print(f"  부분전하 대치 대상 · {int(df.charge_imputed.sum()):,}건")
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--force", action="store_true", help="있어도 다시 만든다")
    a = ap.parse_args()
    o = Path(a.out)
    if o.exists() and not a.force:
        raise SystemExit(f"이미 있다 · {o}\n다시 만들려면 --force")
    build(o)
