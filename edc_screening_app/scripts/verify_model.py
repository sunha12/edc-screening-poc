# -*- coding: utf-8 -*-
"""앱의 추론 경로가 팀원 평가 결과를 재현하는지 확인한다.

왜 필요한가
-----------
팀원은 노트북에서 디스크립터를 CSV 에서 읽어 모델을 돌렸고, 앱은
SMILES 에서 매번 새로 계산한다. 같은 모델이라도 **중간 경로가 다르다.**
열 순서가 어긋나거나, Morgan 을 다르게 접거나, 대치와 분산 제거 순서가
바뀌면 에러 없이 **확률만 조용히 틀린다.**

그래서 팀원이 저장해 둔 Test1 점수와 맞대어 본다. 이 시험은 생각이
아니라 **경로**를 검증하므로, `predict.py` 나 전처리를 손대면 다시
돌려야 한다.

보는 것 둘
  1. 서비스가 실모델로 도는가 — 사양 파일까지 있어야 한다. 하나라도
     없으면 더미로 물러서는데, 점수가 나오므로 눈으로는 모른다
  2. 그 모델의 예측이 팀원 평가와 같은가

통과 기준 · 소수 6자리 일치 + Top-k 선정 불일치 0건

실행 · python scripts/verify_model.py
"""
from __future__ import annotations

import pathlib
import sys
import warnings

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
RDLogger.DisableLog("rdApp.*")
warnings.filterwarnings("ignore")

from core import predict as P  # noqa: E402

CAP = ROOT.parent
TEAM = CAP / "최종 선정 모델" / "EDC_results" / "modeling_10_xgb_c023_test1_v1"
RAW = CAP / "data" / "EDC_PredDB" / "processed" / "with_descriptors.csv"
TEST = CAP / "모델링" / "data" / "test" / "test1_test2_split_v1.csv"
TOL = 1e-6


def check_ready() -> None:
    """서비스가 **실모델로 도는지** 먼저 본다.

    예측 경로만 확인하면 놓치는 사고가 있다. `predict.model()` 과
    `transform()` 은 멀쩡한데 사양 파일(`최종모델.json`)이 없으면,
    `available()` 이 False 가 되어 서비스가 조용히 **더미 휴리스틱**으로
    물러선다. 점수는 나오지만 모델이 낸 값이 아니다.

    실제로 서버 배포에서 이 일이 났다 — zip 이 한글 파일명을 깨뜨려
    사양 파일만 사라졌는데, 이 시험은 통과했고 화면에는 더미 값이
    떴다. 그래서 여기서 먼저 막는다.
    """
    missing = [p for p in (P.MODEL_PATH, P.PREP_PATH, P.SPEC_PATH) if not p.exists()]
    if missing:
        raise SystemExit("필요한 파일이 없습니다:\n  "
                         + "\n  ".join(str(m) for m in missing))
    if not P.available():
        raise SystemExit("모델을 쓸 수 없는 상태입니다. 더미로 물러서게 됩니다.")
    s = P.spec()
    print(f"모델 · {s['모델']} · {s['조합']}")
    print(f"임계값 {P.THRESHOLD} · 등급경계 {P.grade_bounds()}")


def main() -> None:
    check_ready()
    ts = pd.read_csv(TEST)
    ids = ts.loc[ts.test_split_v2.eq("test1"), "mol_id"].tolist()
    raw = pd.read_csv(RAW, low_memory=False).set_index("mol_id")
    theirs = pd.read_csv(TEAM / "xgb_c023_test1_predictions_v1.csv").set_index("mol_id")
    print(f"Test1 {len(ids):,}건 · 앱 경로로 다시 점수를 낸다")

    mine, keep = [], []
    for mid in ids:
        mol = Chem.MolFromSmiles(str(raw.at[mid, "smiles_canonical"]))
        if mol is None:
            continue
        Z = P.transform(P.features(mol), mol)
        mine.append(float(P.model().predict_proba(Z)[0, 1]))
        keep.append(mid)
    mine = np.asarray(mine)

    ref = theirs.loc[keep, "XGB_C023_score"].to_numpy()
    d = np.abs(mine - ref)
    k = int(theirs["XGB_C023_topk"].sum())
    sel = np.zeros(len(mine), dtype=int)
    sel[np.argsort(-mine, kind="stable")[:k]] = 1
    flip = int((sel != theirs.loc[keep, "XGB_C023_topk"].to_numpy()).sum())

    print(f"  대조 {len(keep):,}건 · 최대 오차 {d.max():.3e} · 평균 {d.mean():.3e}")
    print(f"  Top-k {k} 재현 · 선정 불일치 {flip}건")
    n_pos = int((mine >= P.THRESHOLD).sum())
    print(f"  임계값 {P.THRESHOLD:.6f} 적용 시 양성 {n_pos}건 ({n_pos / len(mine):.1%})")

    if d.max() > TOL or flip:
        raise SystemExit("\n검증 실패 · 앱 경로가 팀원 점수와 어긋납니다.")
    print("\n검증 통과 · 앱의 추론 경로가 팀원 평가와 같은 값을 냅니다.")


if __name__ == "__main__":
    main()
