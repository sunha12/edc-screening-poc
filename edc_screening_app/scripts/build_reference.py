# -*- coding: utf-8 -*-
"""학습셋 참조 산출물 생성 — 모델링 산출물 A3 · B1 · B2

EDA/모델링_산출물_명세.pdf 의 항목을 실제 파일로 만든다.
전처리(Low Confidence 542건 제외 → 7,039건)를 재현한 뒤 계산한다.

생성 파일
---------
models/descriptor_stats.json      B1 · AD i번 판정 기준 · QMRF 5.4
models/fingerprint_used_bits.json B2 · AD ii번 판정 기준
models/active_ratio.json          A3 · QMRF 6.5
models/preprocess_log.json        A1 · QMRF 6.6

주의 · 이 산출물은 전처리가 확정되기 전의 잠정본이다. 최종 전처리가
확정되면 다시 생성해야 한다. 각 파일에 generated_from을 기록한다.
"""
from __future__ import annotations

import datetime as dt
import json
import pathlib
import sys

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
RDLogger.DisableLog("rdApp.*")

from core import featurize as F  # noqa: E402

SRC = pathlib.Path(
    r"C:\Users\user\OneDrive\바탕 화면\claude\캡스톤"
    r"\data\EDC_PredDB\processed\with_descriptors.csv"
)
OUT = ROOT / "models"
NR5 = ["NR-ER", "NR-AR", "NR-Aromatase", "NR-AhR", "NR-PPAR-gamma"]
LBD = ["NR-ER-LBD", "NR-AR-LBD"]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    stamp = dt.datetime.now().isoformat(timespec="seconds")
    meta = {
        "generated_at": stamp,
        "generated_from": str(SRC),
        "status": "확정 · Train 5,631 기준",
    }

    need = ["mol_id", "smiles_canonical", "label_confidence", "label_measured_count",
            "label_EDC_overall"] + NR5 + LBD
    df = pd.read_csv(SRC, usecols=need)
    n_total = len(df)

    # 전처리 재현 · Low Confidence 제외
    keep = df.label_confidence != "Low"
    prepared = df[keep].reset_index(drop=True)

    # Active 비율은 **학습에 실제로 쓴 5,631건**에서 센다. 전처리를 통과한
    # 7,039건에는 Test1·Test2 가 섞여 있어, 같은 화면의 다른 수치(학습
    # 양성 1,431건)와 어긋났다.
    split = (SRC.parents[3] / "모델링" / "스캐폴드_모델링" / "data" / "train"
             / "random_cv_fold_assignment_v1.csv")
    train_ids = set(pd.read_csv(split, usecols=["mol_id"]).mol_id)
    train = prepared[prepared.mol_id.isin(train_ids)].reset_index(drop=True)
    assert len(train) == len(train_ids), f"{len(train)} != {len(train_ids)}"
    n_train = len(train)
    print(f"전체 {n_total} → 전처리 {len(prepared)} → Train {n_train}")

    (OUT / "preprocess_log.json").write_text(
        json.dumps({**meta, "steps": [
            {"step": "원본", "n_in": n_total, "n_excluded": 0, "reason": "-", "n_out": n_total},
            {"step": "Low Confidence 제외", "n_in": n_total,
             "n_excluded": int((~keep).sum()),
             "reason": "측정된 NR endpoint가 0~1개로 정보 부족",
             "n_out": n_train},
        ]}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"전처리 · {n_total} → {n_train} (Low {int((~keep).sum())}건 제외)")

    # A3 · endpoint별 Active 비율
    ratios = {}
    for c in NR5 + LBD + ["label_EDC_overall"]:
        s = train[c]
        v = s[s.isin([0, 1])]
        ratios[c] = {
            "n_measured": int(v.size), "n_active": int((v == 1).sum()),
            "n_inactive": int((v == 0).sum()),
            "active_ratio": round(float((v == 1).mean()), 4) if v.size else None,
            "n_missing": int(s.size - v.size),
        }
    (OUT / "active_ratio.json").write_text(
        json.dumps({**meta, "endpoints": ratios}, ensure_ascii=False, indent=2),
        encoding="utf-8")
    print("\nendpoint별 Active 비율")
    for c, r in ratios.items():
        print(f"  {c:20s} {r['n_active']:>5}/{r['n_measured']:<5} "
              f"{(r['active_ratio'] or 0) * 100:5.1f}%  결측 {r['n_missing']}")

    # B1 · B2 — feature 계산
    print(f"\nfeature 계산 중 ({n_train}건)...")
    desc_rows, maccs_rows, morgan_rows, n_bad = [], [], [], 0
    for i, smi in enumerate(train.smiles_canonical):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            n_bad += 1
            continue
        f = F.featurize(mol)
        desc_rows.append(f.descriptors)
        maccs_rows.append(f.maccs)
        morgan_rows.append(f.morgan)
        if (i + 1) % 2000 == 0:
            print(f"  {i + 1}/{n_train}")
    print(f"  완료 · 파싱 실패 {n_bad}건")

    stats = F.descriptor_stats(desc_rows)
    zero_var = F.zero_variance_columns(stats)
    (OUT / "descriptor_stats.json").write_text(
        json.dumps({**meta, "n_molecules": len(desc_rows),
                    "zero_variance_columns": zero_var,
                    "note": "median은 계산 실패 항목의 대치값으로 사용한다",
                    "stats": stats}, ensure_ascii=False, indent=2), encoding="utf-8")

    used = F.fingerprint_used_bits(maccs_rows, morgan_rows)
    (OUT / "fingerprint_used_bits.json").write_text(
        json.dumps({**meta, "n_molecules": len(maccs_rows),
                    "maccs_n_used": len(used["maccs_used"]),
                    "morgan_n_used": len(used["morgan_used"]),
                    "ad_basis": "AD ii번 판정은 MACCS 기준 (기획서 09-1 결정 3)",
                    **used}, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\nDescriptor 통계 · {len(stats)}개")
    print(f"  분산 0 컬럼 · {zero_var or '없음'}")
    for c in ("desc_MW", "desc_logP", "desc_Stereocenters", "desc_MaxPartialCharge"):
        s = stats[c]
        print(f"  {c:24s} min {s['min']:>10.4f}  max {s['max']:>10.4f}  "
              f"mean {s['mean']:>9.4f}  결측 {s['n_missing']}")
    print(f"\nfingerprint 사용 비트")
    print(f"  MACCS  {len(used['maccs_used'])}/167")
    print(f"  Morgan {len(used['morgan_used'])}/2048")

    print("\n조합별 Chemicals/Descriptors ratio (QMRF 4.7)")
    ex = zero_var
    for combo in F.FEATURE_COMBOS:
        n = len(F.combo_columns(combo, ex))
        print(f"  {combo:12s} feature {n:>5}개  ratio {len(desc_rows) / n:8.1f}")


if __name__ == "__main__":
    main()
