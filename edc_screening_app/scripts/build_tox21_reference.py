# -*- coding: utf-8 -*-
"""학습셋 참조 테이블 생성 — 산출물 A2

유사물질 조회와 실측값 제시의 원본. 서비스가 런타임에 읽는 핵심 파일이다.

현재 채워지는 컬럼
------------------
mol_id · smiles_canonical · inchikey · scaffold
NR 5종 + LBD 2종 라벨 · label_EDC_overall
label_measured_count · label_confidence

아직 비어 있는 컬럼 (모델 확정 후 추가)
--------------------------------------
oof_pred_* · oof_proba_*   산출물 D3
  유사물질 카드의 Predicted Endpoint와 국소 정확도에 필요하다.
  반드시 out-of-fold 예측이어야 한다. in-sample 예측을 쓰면 거의 모두
  Correct로 나와 국소 정확도가 1.0에 붙고 판정 기준으로 쓸 수 없다.
split_assignment           산출물 D4
"""
import datetime as dt
import json
import pathlib
import sys

import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
RDLogger.DisableLog("rdApp.*")

SRC = pathlib.Path(
    r"C:\Users\user\OneDrive\바탕 화면\claude\캡스톤"
    r"\data\EDC_PredDB\processed\with_descriptors.csv"
)
OUT = ROOT / "data"
NR5 = ["NR-ER", "NR-AR", "NR-Aromatase", "NR-AhR", "NR-PPAR-gamma"]
LBD = ["NR-ER-LBD", "NR-AR-LBD"]

keep = ["mol_id", "smiles_canonical", "inchikey", "label_confidence",
        "label_measured_count", "label_EDC_overall"] + NR5 + LBD
df = pd.read_csv(SRC, usecols=keep)
tr = df[df.label_confidence != "Low"].reset_index(drop=True)

scaf, ok = [], []
for smi in tr.smiles_canonical:
    m = Chem.MolFromSmiles(smi)
    ok.append(m is not None)
    try:
        scaf.append(MurckoScaffold.MurckoScaffoldSmiles(smi) if m is not None else None)
    except Exception:  # noqa: BLE001
        scaf.append(None)
tr["scaffold"] = scaf
tr = tr[pd.Series(ok)].reset_index(drop=True)

# OOF 예측 자리를 미리 만들어 둔다 — 모델 확정 후 채운다
for c in NR5 + LBD + ["EDC_overall"]:
    tr[f"oof_pred_{c}"] = pd.NA
    tr[f"oof_proba_{c}"] = pd.NA
tr["split_assignment"] = pd.NA

OUT.mkdir(parents=True, exist_ok=True)
p = OUT / "tox21_reference.parquet"
tr.to_parquet(p, index=False)

meta = {
    "generated_at": dt.datetime.now().isoformat(timespec="seconds"),
    "generated_from": str(SRC),
    "n_molecules": int(len(tr)),
    "n_unique_scaffolds": int(tr.scaffold.nunique()),
    "columns_filled": [c for c in tr.columns if not c.startswith(("oof_", "split_"))],
    "columns_pending": [c for c in tr.columns if c.startswith(("oof_", "split_"))],
    "pending_note": "oof_* 는 산출물 D3 · split_assignment 는 D4. 모델 확정 후 채운다. "
                    "반드시 out-of-fold 예측을 써야 한다.",
    "status": "잠정본 · 최종 전처리 확정 후 재생성 필요",
}
(OUT / "tox21_reference_meta.json").write_text(
    json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

print(f"{len(tr)}건 · 컬럼 {len(tr.columns)}개 · {p.stat().st_size/1024:.0f} KB -> {p.name}")
print(f"  고유 scaffold {tr.scaffold.nunique()}개")
print(f"  label_confidence {tr.label_confidence.value_counts().to_dict()}")
print(f"  채워진 컬럼 {len(meta['columns_filled'])}개 · 대기 {len(meta['columns_pending'])}개")
