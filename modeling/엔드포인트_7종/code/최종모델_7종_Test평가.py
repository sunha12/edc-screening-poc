# -*- coding: utf-8 -*-
"""최종 7종을 Test1 · Test2 에서 평가한다 — 독립 평가, 한 번만 연다.

학습은 Train 5,631 전체로 끝냈고(`최종모델_7종_학습.py`), 여기서는 그 모델을
**건드리지 않고** 테스트 분자에만 적용한다. 임계값도 여기서 다시 고르지 않는다 —
사양 json 에 적힌 값, 즉 Train 폴드 OOF 에서 뽑은 유병률 기준 임계값을 쓴다.

테스트 분자의 입력은 `edc_screening_app/core/endpoint_features.py` 가 만든다.
그 모듈은 Train 5,631건에서 번들과 셀 단위 불일치 0 으로 대조해 둔 것이고,
번들과 같은 RDKit 2026.03.3 에서 돌려야 한다 (.venv_3120).

  고정 임계값   Train OOF 에서 뽑은 값 — 운영에서 실제로 쓸 판정이다
  테스트 유병률  참고용 — 테스트 라벨을 보고 자르므로 전향적 성능이 아니다

입력 · outputs/최종모델_7종/<ep>.joblib · <ep>.json
       data/원본/prepared.parquet
       ../data/split/random_split_v1.csv · ../data/test/test1_test2_split_v1.csv
출력 · outputs/최종모델_7종/Test평가.csv
       outputs/최종모델_7종/Test예측.csv

사용 · <.venv_3120>/python.exe code/최종모델_7종_Test평가.py <ROOT> <edc_screening_app 경로>
"""
from __future__ import annotations

import ctypes
import json
import pathlib
import sys
import time
import warnings

warnings.filterwarnings("ignore")

import joblib
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from sklearn.metrics import average_precision_score as ap
from sklearn.metrics import roc_auc_score as auc

RDLogger.DisableLog("rdApp.*")
try:
    ctypes.windll.kernel32.SetPriorityClass(
        ctypes.windll.kernel32.GetCurrentProcess(), 0x00004000)
except Exception:
    pass

ROOT = pathlib.Path(sys.argv[1])
APP = pathlib.Path(sys.argv[2])
sys.path.insert(0, str(APP))
from core import endpoint_features as EF            # noqa: E402

MDIR = ROOT / "outputs" / "최종모델_7종"
ORDER = ["NR-AR", "NR-AR-LBD", "NR-ER", "NR-ER-LBD",
         "NR-AhR", "NR-Aromatase", "NR-PPAR-gamma"]
MISSING = -1


def counts(y: np.ndarray, s: np.ndarray, thr: float) -> dict:
    yh, yb = s >= thr, y.astype(bool)
    tp, fp = int((yb & yh).sum()), int((~yb & yh).sum())
    fn, tn = int((yb & ~yh).sum()), int((~yb & ~yh).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    return {"임계값": round(float(thr), 6), "TP": tp, "FP": fp, "FN": fn, "TN": tn,
            "예측양성": tp + fp, "정밀도": round(prec, 4), "재현율": round(rec, 4),
            "F1": round(2 * prec * rec / (prec + rec), 4) if prec + rec else 0.0,
            "특이도": round(tn / (tn + fp), 4) if tn + fp else 0.0}


def main() -> None:
    DATA = ROOT / "data" / "원본"
    prep = pd.read_parquet(DATA / "prepared.parquet",
                           columns=["mol_id", "smiles"] + ORDER)
    prep["mol_id"] = prep.mol_id.astype(str)
    prep = prep.drop_duplicates("mol_id").set_index("mol_id")

    split = pd.read_csv(ROOT.parent / "data" / "split" / "random_split_v1.csv")
    t12 = pd.read_csv(ROOT.parent / "data" / "test" / "test1_test2_split_v1.csv")
    split["mol_id"] = split.mol_id.astype(str)
    t12["mol_id"] = t12.mol_id.astype(str)
    part = dict(zip(t12.mol_id, t12.test_split_v2))
    for m in split.loc[split.random_split_v1 == "train", "mol_id"]:
        part[m] = "train"
    print(f"분할 · train {sum(v == 'train' for v in part.values()):,} · "
          f"test1 {sum(v == 'test1' for v in part.values()):,} · "
          f"test2 {sum(v == 'test2' for v in part.values()):,}")

    #: 테스트 분자는 한 번만 RDKit 으로 읽는다 (7종이 같은 분자를 쓴다)
    tids = [m for m, v in part.items() if v in ("test1", "test2") and m in prep.index]
    mols = {}
    t0 = time.perf_counter()
    for m in tids:
        mols[m] = Chem.MolFromSmiles(prep.loc[m, "smiles"])
    bad = [m for m, x in mols.items() if x is None]
    print(f"테스트 분자 {len(tids):,}건 파싱 {time.perf_counter() - t0:.0f}초 · "
          f"실패 {len(bad)}건")

    rows, preds = [], []
    for ep in ORDER:
        sp = json.loads((MDIR / f"{ep}.json").read_text(encoding="utf-8"))
        mdl = joblib.load(MDIR / f"{ep}.joblib")
        thr = float(sp["임계값"]["threshold"])

        for tag in ("test1", "test2"):
            ids = [m for m in tids if part[m] == tag and mols[m] is not None
                   and int(prep.loc[m, ep]) != MISSING]
            if not ids:
                continue
            t1 = time.perf_counter()
            X = np.vstack([EF.build_row(mols[m], sp) for m in ids])
            y = prep.loc[ids, ep].to_numpy(int)
            s = mdl.predict_proba(X)[:, 1]
            # 구조와 임계값을 함께 적는다 — 이 파일 하나로 FN·FP 를 가를 수
            # 있어야 다른 사람이 mol_id 로 다시 조인하지 않는다.
            preds += [{"endpoint": ep, "분할": tag, "mol_id": m,
                       "smiles": prep.loc[m, "smiles"],
                       "y_true": int(a), "y_score": float(b),
                       "임계값": round(thr, 6)}
                      for m, a, b in zip(ids, y, s)]

            base = {"endpoint": ep, "분할": tag,
                    "모델": f"{sp['모델']} {sp['조합']} {sp['설정']}",
                    "열수": int(sp["열수"]),
                    "측정 화합물": len(ids), "양성": int(y.sum()),
                    "양성률": round(float(y.mean()), 4),
                    "AUPRC": round(float(ap(y, s)), 6),
                    "AUROC": round(float(auc(y, s)), 6),
                    "Train OOF AUPRC": sp["폴드OOF"]["auprc"]}
            rows.append({**base, "기준": "고정 임계값(Train OOF)",
                         **counts(y, s, thr)})
            k = int(y.sum())
            tt = float(np.sort(s)[::-1][k - 1]) if k else thr
            rows.append({**base, "기준": "테스트 유병률(참고)", **counts(y, s, tt)})
            print(f"  {ep:14} {tag} · n {len(ids):,} 양성 {int(y.sum()):>3} · "
                  f"AUPRC {ap(y, s):.4f} (OOF {sp['폴드OOF']['auprc']:.4f}) · "
                  f"{time.perf_counter() - t1:.0f}초", flush=True)

    d = pd.DataFrame(rows)
    d.to_csv(MDIR / "Test평가.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(preds).to_csv(MDIR / "Test예측.csv", index=False,
                               encoding="utf-8-sig")
    pd.set_option("display.width", 250)
    for k in ("고정 임계값(Train OOF)", "테스트 유병률(참고)"):
        print(f"\n══ {k} ══")
        print(d[d.기준 == k].drop(columns=["기준", "모델"]).to_string(index=False))
    print(f"\n저장 · {MDIR / 'Test평가.csv'}\n       {MDIR / 'Test예측.csv'}")


if __name__ == "__main__":
    main()
