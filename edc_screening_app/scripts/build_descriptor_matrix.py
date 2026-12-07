# -*- coding: utf-8 -*-
"""학습셋 Descriptor 행렬 저장 — Leverage · Euclidean 판정에 필요

ad_reference.json의 ZtZ_inv만으로 Leverage는 계산되지만, Euclidean 판정은
입력물질과 학습셋 각 물질의 거리를 재야 하므로 행렬 자체가 필요하다.
"""
import pathlib, sys, numpy as np, pandas as pd
from rdkit import Chem, RDLogger
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); RDLogger.DisableLog("rdApp.*")
from core import featurize as F

SRC = pathlib.Path(r"C:\Users\user\OneDrive\바탕 화면\claude\캡스톤\data\EDC_PredDB\processed\with_descriptors.csv")
df = pd.read_csv(SRC, usecols=["mol_id", "smiles_canonical", "label_confidence"])
# 학습셋·기술자 모두 build_ad_reference.py 와 같아야 한다 — 둘이 어긋나면
# ad.judge 가 (n, 18) 행렬에 12개짜리 기준을 맞추려다 깨진다.
SPLIT = (SRC.parents[3] / "모델링" / "스캐폴드_모델링" / "data" / "train"
         / "random_cv_fold_assignment_v1.csv")
keep = set(pd.read_csv(SPLIT, usecols=["mol_id"]).mol_id)
tr = df[df.mol_id.isin(keep)].reset_index(drop=True)
from core import predict as P
model_desc = {c for c in P.dense_columns() if c.startswith("desc_")}
cols = [c for c in F.DESCRIPTOR_COLUMNS if c in model_desc]
print(f"학습셋 {len(tr)}건 · 기술자 {len(cols)}개")
rows, ids = [], []
for mid, smi in zip(tr.mol_id, tr.smiles_canonical):
    m = Chem.MolFromSmiles(smi)
    if m is None:
        continue
    d, _ = F.compute_descriptors(m)
    rows.append([d[c] for c in cols]); ids.append(mid)
X = np.array(rows, dtype=np.float32)
out = ROOT / "models" / "descriptor_matrix.npz"
np.savez_compressed(out, X=X, columns=np.array(cols, dtype=object),
                    mol_id=np.array(ids, dtype=object))
print(f"{X.shape} -> {out.name}  {out.stat().st_size/1024:.0f} KB  "
      f"(NaN {int(np.isnan(X).sum())}개는 로드 시 median으로 대치)")
