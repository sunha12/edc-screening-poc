"""Phase 4 · Minimal Bridge Experiment.

Descriptor 를 고정하고 fingerprint 만 바꿔 **블록 자체의 효과**를 본다.
교차 4개만 새로 돌린다 — A3·B3·A4·B4 는 Phase 2 에 이미 있다.

        M_A        M_B                  Mor_A      Mor_B
  D_A   A3  (P2)   DA_MB   (새로)  D_A   A4  (P2)   DA_MorB (새로)
  D_B   DB_MA(새로) B3     (P2)    D_B   DB_MorA(새로) B4    (P2)

출력 · outputs/phase4{태그}_results.csv · _folds.csv · _log.jsonl
       (merge 후) outputs/phase4_2x2.csv · phase4_요약.md

사용
  python code/run_phase4.py --cv random   --tag _random
  python code/run_phase4.py --cv scaffold --tag _scaffold
  python code/merge_phase4.py
"""
from __future__ import annotations

import argparse
import json
import time
import warnings
from datetime import datetime

import pandas as pd
from sklearn.exceptions import ConvergenceWarning

import common as C
import data_bridge as BR
import evaluate as E
import pipeline as P

CV_SCHEMES = ("random", "scaffold")


def run_cross(cross: str, model: str, cv: str,
              df: pd.DataFrame) -> tuple[dict, list[dict], str]:
    X, y, mor = BR.xy(df, cross)
    folds, notes, dims = [], [], []

    for fit_idx, val_idx in C.cv_folds(df, cv):
        pipe = P.make_pipeline(model, X, mor)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always", ConvergenceWarning)
            pipe.fit(X.loc[fit_idx], y.loc[fit_idx])
        if any(issubclass(x.category, ConvergenceWarning) for x in w):
            notes.append("수렴 경고")
        Xv = pipe.named_steps["pre"].transform(X.loc[val_idx])
        dims.append(Xv.shape[1])
        folds.append(E.metrics(y.loc[val_idx],
                               pipe.named_steps["model"].predict_proba(Xv)[:, 1]))

    note = f"{len(notes)}/5 fold 수렴 경고" if notes else ""
    if len(set(dims)) > 1:
        note = (note + " · " if note else "") + f"차원 {min(dims)}~{max(dims)}"
    row = E.result_row(f"{cross}_{model}_{cv}CV", "Bridge", cross,
                       max(dims), model, cv, E.aggregate(folds), mor, note)
    return row, folds, note


def done_keys(log, results) -> set[str]:
    """끝난 experiment_id. 로그와 결과 파일이 어긋나면 멈춘다.

    로그는 건마다 append 되지만 results.csv 는 실행이 **끝까지 가야** 쓰인다.
    중간에 끊기면 로그에만 남는데, 그대로 --resume 하면 그 건들을 건너뛰고
    결과 파일에도 없어서 조용히 빠진다. 그래서 여기서 막는다.
    """
    if not log.exists():
        return set()
    logged = {json.loads(l)["experiment_id"]
              for l in log.open(encoding="utf-8") if json.loads(l).get("ok")}
    if not logged:
        return set()
    if not results.exists():
        raise SystemExit(
            f"로그에 {len(logged)}건이 끝났다고 적혀 있는데 {results.name} 가 없다.\n"
            f"  그대로 이어 돌리면 그 {len(logged)}건이 최종 파일에서 빠진다.\n"
            f"  {log.name} 을 지우고 처음부터 돌리거나, --resume 없이 돌릴 것.")
    have = set(pd.read_csv(results, encoding="utf-8-sig").experiment_id)
    miss = logged - have
    if miss:
        raise SystemExit(
            f"로그에는 있는데 {results.name} 에 없는 건 {len(miss)}개 · "
            f"{sorted(miss)[:5]}\n"
            f"  {log.name} 을 지우고 처음부터 돌릴 것.")
    return logged


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="lr,rf,xgb,svm")
    ap.add_argument("--cv", default=",".join(CV_SCHEMES))
    ap.add_argument("--tag", default="")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    models = [m.strip() for m in args.models.split(",")]
    schemes = [c.strip() for c in args.cv.split(",")]
    bad = [m for m in models if m not in P.MODELS] + \
          [c for c in schemes if c not in CV_SCHEMES]
    if bad:
        raise SystemExit(f"모르는 값 · {bad}")

    C.OUT.mkdir(parents=True, exist_ok=True)
    tag = args.tag
    log = C.OUT / f"phase4{tag}_log.jsonl"
    path = C.OUT / f"phase4{tag}_results.csv"
    skip = done_keys(log, path) if args.resume else set()
    if skip:
        print(f"이어서 실행 · 끝난 {len(skip)}건 건너뜀")

    df = BR.load()
    n_total = len(BR.CROSS) * len(models) * len(schemes)
    rows, fold_rows, k = [], [], 0
    t0 = time.time()
    print(f"Bridge · Train {len(df):,} · 교차 {list(BR.CROSS)}")

    for cv in schemes:
        for cross in BR.CROSS:
            for model in models:
                k += 1
                eid = f"{cross}_{model}_{cv}CV"
                if eid in skip:
                    continue
                print(f"  [{k}/{n_total}] {cv:<9}{cross:<9}{model:<5} 실행 중…",
                      end="\r", flush=True)
                t1 = time.time()
                try:
                    row, folds, note = run_cross(cross, model, cv, df)
                except Exception as e:
                    with log.open("a", encoding="utf-8") as f:
                        f.write(json.dumps({"ok": False, "experiment_id": eid,
                                            "error": repr(e),
                                            "ts": datetime.now().isoformat()},
                                           ensure_ascii=False) + "\n")
                    print(f"  [{k}/{n_total}] {cv:<9}{cross:<9}{model:<5} 실패 · {e}")
                    continue

                sec = time.time() - t1
                rows.append(row)
                ft = E.fold_table(folds)
                ft.insert(0, "cv_type", cv)
                ft.insert(0, "model", model)
                ft.insert(0, "cross", cross)
                fold_rows.append(ft)
                print(f"  [{k}/{n_total}] {cv:<9}{cross:<9}{model:<5}"
                      f"{row['feature_count']:>6,}열"
                      f"  AUPRC {row['AUPRC_mean']:.4f} ±{row['AUPRC_sd']:.4f}"
                      f"  AUROC {row['AUROC_mean']:.4f}  {sec:>5.0f}초 {note}")
                with log.open("a", encoding="utf-8") as f:
                    f.write(json.dumps({"ok": True, **row,
                                        "seconds": round(sec, 1),
                                        "ts": datetime.now().isoformat()},
                                       ensure_ascii=False) + "\n")

    if not rows:
        raise SystemExit("새로 돌린 건이 없다")

    res = pd.DataFrame(rows)
    if args.resume and path.exists():
        old = pd.read_csv(path, encoding="utf-8-sig")
        res = pd.concat([old[~old.experiment_id.isin(res.experiment_id)], res])
    res.to_csv(path, index=False, encoding="utf-8-sig")

    fold = pd.concat(fold_rows)
    fpath = C.OUT / f"phase4{tag}_folds.csv"
    if args.resume and fpath.exists():
        old = pd.read_csv(fpath, encoding="utf-8-sig")
        key = ["cross", "model", "cv_type"]
        old = old.merge(fold[key].drop_duplicates(), on=key, how="left",
                        indicator=True)
        old = old[old._merge == "left_only"].drop(columns="_merge")
        fold = pd.concat([old, fold])
    fold.to_csv(fpath, index=False, encoding="utf-8-sig")

    print(f"\n총 {len(rows)}건 · {(time.time()-t0)/60:.1f}분"
          f"  → {path.name} · {fpath.name}")
    print("Phase 2 결과와 합쳐 2×2 를 읽으려면 · python code/merge_phase4.py")


if __name__ == "__main__":
    main()
