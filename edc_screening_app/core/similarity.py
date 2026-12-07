# -*- coding: utf-8 -*-
"""유사 구조 물질 조회 — QPRF 3.3.나

켐토피아 실물의 6필드 + ProtoPRED의 Correct 필드를 채운다.
  SMILES · Actual Endpoint · Predicted Endpoint · Used in Model ·
  Tanimoto 유사도 · Label Confidence · Reference

이것이 컨설턴트가 고객에게 제시할 수 있는 가장 직관적인 근거다.
켐토피아 검토의견의 XAI 이원화에서 "유사 물질 사례"가 이 칸이다.

유사도는 MACCS Tanimoto를 쓴다 (기획서 09-1 결정 13).
ProtoPRED Annex 1과 같은 기준이라 비교가 가능하고, 167비트가 정의된
부분구조이므로 결과를 설명할 수 있다.
"""
from __future__ import annotations

import json
import pathlib
from dataclasses import dataclass
from functools import lru_cache
from typing import Optional

import numpy as np
import pandas as pd
from rdkit import Chem

from . import ad as _ad
from . import identify as _id
from .schema import NO_INFO, SimilarAnalog, Uncertainty

_ROOT = pathlib.Path(__file__).resolve().parents[1]
_DATA = _ROOT / "data"

# Tox21 라벨 컬럼 ↔ endpoint 이름
ENDPOINT_COLUMN = {
    "NR-ER": "NR-ER", "NR-AR": "NR-AR", "NR-Aromatase": "NR-Aromatase",
    "NR-AhR": "NR-AhR", "NR-PPAR-gamma": "NR-PPAR-gamma",
    "NR-ER-LBD": "NR-ER-LBD", "NR-AR-LBD": "NR-AR-LBD",
    "EDC_overall": "label_EDC_overall",
}
DEFAULT_TOP_N = 5          # QPRF 실물 두 건 모두 유사물질 5개
TOX21_REFERENCE = "Tox21 (PubChem BioAssay)"


# ---------------------------------------------------------------- 참조 테이블
@dataclass
class ReferenceTable:
    """산출물 A2 · tox21_reference.parquet 를 담는다."""

    df: pd.DataFrame
    by_mol_id: dict[str, int]
    meta: dict

    @property
    def has_oof(self) -> bool:
        """OOF 예측이 채워져 있는지. 없으면 국소 정확도를 산출하지 않는다."""
        cols = [c for c in self.df.columns if c.startswith("oof_pred_")]
        return bool(cols) and bool(self.df[cols].notna().any().any())


@lru_cache(maxsize=1)
def load_table(path: Optional[str] = None) -> ReferenceTable:
    p = pathlib.Path(path) if path else _DATA / "tox21_reference.parquet"
    df = pd.read_parquet(p)
    mpath = p.with_name(p.stem + "_meta.json")
    meta = json.loads(mpath.read_text(encoding="utf-8")) if mpath.exists() else {}
    return ReferenceTable(
        df=df,
        by_mol_id={str(v): i for i, v in enumerate(df["mol_id"])},
        meta=meta,
    )


# ---------------------------------------------------------------- 라벨 변환
def _label_str(v) -> str:
    """Tox21 라벨 → Active / Inactive. 결측이나 -1은 No Information."""
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return NO_INFO
    try:
        iv = int(v)
    except (TypeError, ValueError):
        return NO_INFO
    if iv == 1:
        return "Active"
    if iv == 0:
        return "Inactive"
    return NO_INFO      # -1 = 측정 endpoint 없음


# ---------------------------------------------------------------- 조회
def top_analogs(
    mol: Chem.Mol,
    endpoint: str = "EDC_overall",
    top_n: int = DEFAULT_TOP_N,
    include_self: bool = True,
    with_svg: bool = True,
    ref: Optional[_ad.ADReference] = None,
    table: Optional[ReferenceTable] = None,
) -> list[SimilarAnalog]:
    """유사도 상위 N개를 SimilarAnalog로 돌려준다.

    Parameters
    ----------
    endpoint : 어느 endpoint의 실측값을 보여줄지. Overall QPRF면 "EDC_overall".
               유사물질 표의 내용이 endpoint마다 달라지는 이유가 이것이다.
    include_self : 입력 물질이 학습셋에 있으면 유사도 1.000으로 1순위가 된다.
                   켐토피아·ProtoPRED 실물 모두 포함하므로 기본 포함
                   (기획서 09-3 결정 12).
    """
    ref = ref or _ad.load_reference()
    table = table or load_table()

    col = ENDPOINT_COLUMN.get(endpoint, endpoint)
    if col not in table.df.columns:
        raise KeyError(f"참조 테이블에 '{col}' 컬럼이 없습니다")

    q_canon = Chem.MolToSmiles(mol)
    sims = ref.similarities(mol)
    order = np.argsort(-sims)

    oof_pred_col = f"oof_pred_{endpoint}"
    has_oof = oof_pred_col in table.df.columns

    out: list[SimilarAnalog] = []
    for i in order:
        mol_id = ref.train_ids[int(i)]
        row_i = table.by_mol_id.get(mol_id)
        if row_i is None:
            continue
        row = table.df.iloc[row_i]
        smi = str(row["smiles_canonical"])
        is_self = smi == q_canon
        if is_self and not include_self:
            continue

        pred = NO_INFO
        if has_oof:
            pred = _label_str(row[oof_pred_col])

        m = Chem.MolFromSmiles(smi)
        out.append(SimilarAnalog(
            smiles=smi,
            actual=_label_str(row[col]),
            predicted=pred,
            in_training_set=True,
            similarity=round(float(sims[int(i)]), 3),
            label_confidence=str(row["label_confidence"]),
            reference=TOX21_REFERENCE,
            mol_id=mol_id,
            svg=_id.structure_svg(m, size=(150, 110)) if (with_svg and m) else "",
            is_self=is_self,
        ))
        if len(out) >= top_n:
            break
    return out


# ---------------------------------------------------------------- 국소 성능
def local_performance(
    analogs: list[SimilarAnalog], predicted_label: Optional[str] = None
) -> dict[str, Optional[float]]:
    """유사물질 기반 국소 지표 — ProtoPRED 7.4 방식.

    두 지표가 다르다.
      local_accuracy  유사물질에서 모델이 실측값을 맞춘 비율 (OOF 예측 필요)
      agreement       유사물질의 실측값이 입력 물질 예측값과 같은 비율

    ProtoPRED 예제는 "유사체의 90.0%가 예측 물질과 같은 실측값을 가지며
    국소 정확도는 1.0"이라고 둘 다 기재한다.
    """
    scored = [g for g in analogs if g.correct is not None]
    local_acc = (
        round(sum(1 for g in scored if g.correct) / len(scored), 3) if scored else None
    )

    agreement = None
    if predicted_label in ("Active", "Inactive"):
        known = [g for g in analogs if g.actual in ("Active", "Inactive")]
        if known:
            agreement = round(
                sum(1 for g in known if g.actual == predicted_label) / len(known), 3
            )
    return {
        "local_accuracy": local_acc,
        "agreement": agreement,
        "n_scored": len(scored),
        "n_analogs": len(analogs),
    }


def confidence_counts(analogs: list[SimilarAnalog]) -> dict[str, int]:
    """유사물질들의 Label Confidence 분포.

    신규 물질에는 Label Confidence가 존재하지 않는다. 그 물질을 Tox21에서
    측정한 적이 없기 때문이다. 따라서 예측 근거의 라벨 품질은 유사물질을
    경유해 제시하는 것이 유일한 경로다 (기획서 05-8).
    """
    counts = {"High": 0, "Medium": 0, "Low": 0}
    for g in analogs:
        if g.label_confidence in counts:
            counts[g.label_confidence] += 1
    return {k: v for k, v in counts.items() if v}


def build_uncertainty(
    analogs: list[SimilarAnalog],
    predicted_label: Optional[str],
    endpoint_recall: Optional[float] = None,
    endpoint_auprc: Optional[float] = None,
    split_used: str = "Scaffold Split",
    in_training_set: bool = False,
    training_actual_label: Optional[str] = None,
    risk_flag_consistent: bool = True,
    unassigned_stereocenter: bool = False,
) -> Uncertainty:
    """QPRF 3.4 예측의 불확실성을 조립한다.

    켐토피아 실물에서 No Information으로 비어 있던 칸이다.
    채울 수 있는 항목만 채우고, 없는 것은 문장에서 "확인할 수 없다"로 나간다.
    """
    perf = local_performance(analogs, predicted_label)
    return Uncertainty(
        analog_confidence_counts=confidence_counts(analogs),
        endpoint_recall=endpoint_recall,
        endpoint_auprc=endpoint_auprc,
        split_used=split_used,
        local_accuracy=perf["local_accuracy"],
        analog_agreement=perf["agreement"],
        in_training_set=in_training_set,
        training_actual_label=training_actual_label,
        risk_flag_consistent=risk_flag_consistent,
        unassigned_stereocenter=unassigned_stereocenter,
    )


# ---------------------------------------------------------------- 학습셋 조회
@lru_cache(maxsize=1)
def training_ids() -> frozenset:
    """**실제로 학습에 들어간** mol_id 집합.

    참조표는 7,039건인데 학습셋은 5,631건이다 — 전처리에서 라벨 신뢰도
    Low 542건을 떨어낸 뒤 학습했다. 둘을 섞으면 「학습에 쓴 물질」과
    「참조표에만 있는 물질」이 구별되지 않아, QPRF 3.4 (4) 가 학습에
    쓰지 않은 물질을 두고 「학습 데이터에 포함되어 있다」고 적는다.

    목록은 OOF 산출물에서 읽는다. 그 파일이 곧 학습 5,631건이다.
    """
    p = pathlib.Path(__file__).resolve().parents[1] / "models" / "oof_errors.parquet"
    if not p.exists():
        return frozenset()
    return frozenset(pd.read_parquet(p)["mol_id"].astype(str))


def lookup_training(mol: Chem.Mol, table: Optional[ReferenceTable] = None) -> Optional[dict]:
    """입력 물질이 **학습셋에** 있으면 그 행을 돌려준다.

    있으면 실측 Label과 Label Confidence를 예측값과 나란히 표시한다.
    ProtoPRED QPRF 7.5 Other reliable information과 같은 방식이다.

    참조표에 있어도 학습에 쓰이지 않았으면 None 이다 — 이 함수의 답이
    QPRF 3.4 (4) 「학습 데이터에 포함」 문장을 가르기 때문이다.
    """
    table = table or load_table()
    q = Chem.MolToSmiles(mol)
    hit = table.df.index[table.df["smiles_canonical"] == q]
    if len(hit) == 0:
        return None
    row = table.df.loc[hit[0]]
    ids = training_ids()
    if ids and str(row["mol_id"]) not in ids:
        return None
    return {
        "mol_id": str(row["mol_id"]),
        "label_confidence": str(row["label_confidence"]),
        "label_measured_count": int(row["label_measured_count"]),
        "labels": {ep: _label_str(row[c]) for ep, c in ENDPOINT_COLUMN.items()
                   if c in table.df.columns},
    }
