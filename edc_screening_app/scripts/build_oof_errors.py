# -*- coding: utf-8 -*-
"""모델 진단 산출물 생성 — 분석가 화면이 쓴다.

분석가는 모델을 **개발하고 고치는** 사람이다. 그 사람에게 필요한 것은
판정 한 건의 결과가 아니라 「무엇을 틀렸고 왜 틀렸나」다. 그러려면
학습셋 전체에 대한 모델의 예측이 있어야 하는데, 학습에 쓴 물질을 그
모델로 다시 예측하면 당연히 잘 맞는다(in-sample). 그래서 **교차검증
중 자기 폴드가 학습에 빠진 상태에서 낸 예측**(out-of-fold)을 쓴다.

생성 파일
---------
models/oof_errors.parquet   물질별 OOF 확률 · 실측 · 예측 · 오분류 칸
models/oof_errors.json      혼동행렬 요약과 지표

주의 · OOF 파일은 **배포 모델과 같은 설정**의 것이어야 한다. 후보별
OOF 가 여러 벌 있는데, 설정이 다르면 같은 물질의 확률이 달라져 화면의
혼동행렬이 모델 정보에 적힌 지표와 어긋난다. 아래 SOURCE 는 임계값
0.5523809790611267 을 낳은 바로 그 폴드들이다 — 팀원 결과 폴더의
XGB C023 / CFG007 random 5-fold (예측 양성 1,431건 = 실제 양성 수,
Recall = Precision = 0.5940, MCC 0.4557).

폴드 다섯 벌을 이어 붙이면 학습 5,631건이 한 번씩 나온다. 각 물질의
점수는 **자기 폴드가 학습에서 빠진 상태**에서 나온 것이라, 학습한
물질을 다시 맞혀 생기는 낙관을 피한다.

이전 모델(RF_Seonha)로 되돌릴 때는 아래 주석의 경로를 쓴다.
"""
from __future__ import annotations

import datetime as dt
import json
import pathlib
import sys

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core import predict as P  # noqa: E402

# RF 로 되돌릴 때 ·
#   ROOT.parents[0] / "모델링" / "스캐폴드_모델링" / "outputs" / "예측"
#     / "oof_tune_random" / "rf-c08__D12_F0_M150_MorF1024.parquet"
JOBS = (ROOT.parents[0] / "최종 선정 모델" / "EDC_results"
        / "exhaustive_feature_combination" / "tuning_8_shortlist_random_v1" / "jobs")
SOURCE = JOBS / "RANDOM_C023_XGB_CFG007_F*"
REFERENCE = ROOT / "data" / "tox21_reference.parquet"
OUT_DIR = ROOT / "models"


def _load_folds() -> pd.DataFrame:
    """폴드 다섯 벌을 이어 붙여 `mol_id · y · p` 로 맞춘다."""
    import glob  # noqa: PLC0415

    files = sorted(glob.glob(str(JOBS / "RANDOM_C023_XGB_CFG007_F*" / "predictions.csv")))
    if len(files) != 5:
        raise SystemExit(f"폴드 파일이 5개가 아닙니다 · {len(files)}개")
    d = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    d = d.rename(columns={"y_true": "y", "y_score": "p"})
    if d["mol_id"].duplicated().any():
        raise SystemExit("폴드가 겹칩니다. 같은 물질이 두 번 나옵니다.")
    return d[["mol_id", "y", "p"]]


def main() -> None:
    oof = _load_folds()
    ref = pd.read_parquet(REFERENCE)

    keep = ["mol_id", "smiles_canonical", "inchikey", "label_confidence",
            "scaffold", "label_measured_count"]
    df = oof.merge(ref[keep], on="mol_id", how="left")
    if df["smiles_canonical"].isna().any():
        raise SystemExit("참조표에 없는 mol_id 가 있습니다. 두 산출물의 세대가 다릅니다.")

    t = P.THRESHOLD
    df["pred"] = (df["p"] >= t).astype(int)

    # 혼동행렬 네 칸. 분석가 화면이 이 이름으로 거른다.
    cell = np.where(df["y"] == 1,
                    np.where(df["pred"] == 1, "TP", "FN"),
                    np.where(df["pred"] == 1, "FP", "TN"))
    df["cell"] = cell
    # 임계값에서 얼마나 멀리 틀렸나. **크게 틀린 것부터** 보는 데 쓴다.
    df["margin"] = (df["p"] - t).abs().round(6)
    df["p"] = df["p"].round(6)

    cols = ["mol_id", "smiles_canonical", "inchikey", "y", "p", "pred", "cell",
            "margin", "label_confidence", "scaffold", "label_measured_count"]
    out = df[cols].rename(columns={"smiles_canonical": "smiles"})
    out.to_parquet(OUT_DIR / "oof_errors.parquet", index=False)

    n = {k: int((df["cell"] == k).sum()) for k in ("TP", "FP", "FN", "TN")}
    tp, fp, fn, tn = n["TP"], n["FP"], n["FN"], n["TN"]
    recall = tp / (tp + fn) if tp + fn else 0.0
    prec = tp / (tp + fp) if tp + fp else 0.0
    f1 = 2 * prec * recall / (prec + recall) if prec + recall else 0.0
    denom = float(np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))) or 1.0
    mcc = (tp * tn - fp * fn) / denom

    #  AUPRC 는 임계값과 무관한 지표라 위 네 칸에서는 안 나온다. 점수
    #  전체를 써서 따로 잰다. 양성비(무작위 분류기의 AUPRC)로 나눈 값을
    #  함께 적어 둔다 — AUPRC 는 양성비가 다르면 비교가 안 되기 때문이다.
    from sklearn.metrics import average_precision_score
    auprc = float(average_precision_score(df["y"], df["p"]))
    prevalence = float(df["y"].mean())
    lift = auprc / prevalence if prevalence else 0.0

    # 오분류가 **어떤 골격에 몰려 있나.** 모델을 고칠 때 한 건씩이 아니라
    # 묶음으로 보게 된다.
    fnd = df[df["cell"] == "FN"]
    top_scaffold = [
        {"scaffold": str(k), "n": int(v)}
        for k, v in fnd["scaffold"].value_counts().head(10).items()
    ]

    meta = {
        "model": P.status().get("model"),
        "combo": P.status().get("combo"),
        "threshold": t,
        "split": "random 5-fold OOF",
        "source": str(SOURCE.relative_to(ROOT.parents[0])),
        "folds": 5,
        "nTotal": int(len(df)),
        "counts": n,
        "metrics": {"recall": round(recall, 4), "precision": round(prec, 4),
                    "f1": round(f1, 4), "mcc": round(mcc, 4),
                    "auprc": round(auprc, 4),
                    "prevalence": round(prevalence, 4),
                    "auprcLift": round(lift, 2)},
        "fnConfidence": {str(k): int(v)
                         for k, v in fnd["label_confidence"].value_counts().items()},
        "fnTopScaffolds": top_scaffold,
        "generatedAt": dt.datetime.now().isoformat(timespec="seconds"),
    }
    (OUT_DIR / "oof_errors.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"TP {tp} · FP {fp} · FN {fn} · TN {tn}")
    print(f"Recall {recall:.4f} · Precision {prec:.4f} · F1 {f1:.4f} · MCC {mcc:.4f}")
    print(f"→ {OUT_DIR / 'oof_errors.parquet'}")


if __name__ == "__main__":
    main()
