"""Phase 2 · Main 8-Combination Experiment.

Phase 1 에서 고른 대표 후보만 쓴다 — A-M2(150) · A-Mor1(2048) · B-Mor1(1024 freq).
탈락한 후보는 넣지 않는다.

  1 D            Descriptor baseline
  2 D+F          Structure Flag 의 incremental value
  3 D+M          MACCS 의 incremental value
  4 D+Mor        Morgan 의 incremental value
  5 D+F+M        Flag + MACCS 결합
  6 D+F+Mor      Flag + Morgan 결합
  7 D+M+Mor      두 fingerprint 의 상보성
  8 D+F+M+Mor    전체

A·B 는 섞지 않는다. 각 Strategy 안에서 B1→B2/B3/B4 의 변화로 추가 효과를 본다.

출력 · outputs/phase2{태그}_results.csv   조합 × 모델 × CV 집계
       outputs/phase2{태그}_folds.csv     fold 별 값
       outputs/phase2{태그}_log.jsonl     실행 기록 (append · 중단 후 이어서 가능)

사용
  python code/run_phase2.py [--models rf,xgb] [--strategies A,B]
                            [--cv random] [--resume] [--tag _random]

  병렬로 돌릴 때는 **태그를 달라서 파일이 겹치지 않게** 한다.
  모델 설정은 가이드 그대로 둔다 — n_jobs 를 손대지 않는다.
    python code/run_phase2.py --cv random   --tag _random
    python code/run_phase2.py --cv scaffold --tag _scaffold
  끝나면 `python code/merge_phase2.py` 로 합친다.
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
import data_a as A
import data_b as B
import evaluate as E
import pipeline as P

CV_SCHEMES = ("random", "scaffold")


def run_combo(mod, strategy: str, combo: str, model: str, cv: str,
              df: pd.DataFrame) -> tuple[dict, list[dict], str]:
    """조합 하나 × 모델 하나 × CV 하나를 5-fold 로 돌린다."""
    X, y, mor = mod.xy(df, combo)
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
    row = E.result_row(f"{combo}_{model}_{cv}CV", strategy, combo,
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
    ap.add_argument("--strategies", default="A,B")
    ap.add_argument("--cv", default=",".join(CV_SCHEMES))
    ap.add_argument("--resume", action="store_true", help="끝난 건은 건너뛴다")
    ap.add_argument("--tag", default="", help="출력 파일 접미사 · 병렬 실행 때 쓴다")
    args = ap.parse_args()

    models = [m.strip() for m in args.models.split(",")]
    strategies = [s.strip() for s in args.strategies.split(",")]
    schemes = [c.strip() for c in args.cv.split(",")]
    bad = [m for m in models if m not in P.MODELS] + \
          [c for c in schemes if c not in CV_SCHEMES]
    if bad:
        raise SystemExit(f"모르는 값 · {bad}")

    C.OUT.mkdir(parents=True, exist_ok=True)
    tag = args.tag
    log = C.OUT / f"phase2{tag}_log.jsonl"
    path = C.OUT / f"phase2{tag}_results.csv"
    skip = done_keys(log, path) if args.resume else set()
    if skip:
        print(f"이어서 실행 · 끝난 {len(skip)}건 건너뜀")

    n_total = len(strategies) * 8 * len(models) * len(schemes)
    rows, fold_rows, k = [], [], 0
    t0 = time.time()

    for strategy in strategies:
        mod = {"A": A, "B": B}[strategy]
        df = mod.load()
        sel = (f"MACCS {mod.MACCS_DEFAULT}" if strategy == "A" else "") + \
              f" Morgan {mod.MOR_DEFAULT}"
        print(f"\n[Strategy {strategy}] Train {len(df):,} · 대표 후보 ·{sel}")

        for cv in schemes:
            for combo in mod.COMBOS:
                for model in models:
                    k += 1
                    eid = f"{combo}_{model}_{cv}CV"
                    if eid in skip:
                        continue
                    print(f"  [{k}/{n_total}] {cv:<9}{combo:<4}{model:<5} 실행 중…",
                          end="\r", flush=True)
                    t1 = time.time()
                    try:
                        row, folds, note = run_combo(mod, strategy, combo,
                                                     model, cv, df)
                    except Exception as e:
                        with log.open("a", encoding="utf-8") as f:
                            f.write(json.dumps(
                                {"ok": False, "experiment_id": eid,
                                 "error": repr(e),
                                 "ts": datetime.now().isoformat()},
                                ensure_ascii=False) + "\n")
                        print(f"  [{k}/{n_total}] {cv:<9}{combo:<4}{model:<5} "
                              f"실패 · {e}")
                        continue

                    sec = time.time() - t1
                    rows.append(row)
                    ft = E.fold_table(folds)
                    ft.insert(0, "cv_type", cv)
                    ft.insert(0, "model", model)
                    ft.insert(0, "combo", combo)
                    ft.insert(0, "strategy", strategy)
                    fold_rows.append(ft)

                    print(f"  [{k}/{n_total}] {cv:<9}{combo:<4}{model:<5}"
                          f"{row['feature_count']:>6,}열"
                          f"  AUPRC {row['AUPRC_mean']:.4f} ±{row['AUPRC_sd']:.4f}"
                          f"  AUROC {row['AUROC_mean']:.4f}"
                          f"  {sec:>5.0f}초 {note}")

                    with log.open("a", encoding="utf-8") as f:
                        f.write(json.dumps({"ok": True, **row,
                                            "seconds": round(sec, 1),
                                            "ts": datetime.now().isoformat()},
                                           ensure_ascii=False) + "\n")

    if not rows:
        raise SystemExit("새로 돌린 건이 없다")

    # --resume 이면 이전 결과와 합친다
    res = pd.DataFrame(rows)
    if args.resume and path.exists():
        old = pd.read_csv(path, encoding="utf-8-sig")
        res = pd.concat([old[~old.experiment_id.isin(res.experiment_id)], res])
    res.to_csv(path, index=False, encoding="utf-8-sig")

    fpath = C.OUT / f"phase2{tag}_folds.csv"
    fold = pd.concat(fold_rows)
    if args.resume and fpath.exists():
        old = pd.read_csv(fpath, encoding="utf-8-sig")
        key = ["strategy", "combo", "model", "cv_type"]
        done = fold[key].drop_duplicates()
        old = old.merge(done, on=key, how="left", indicator=True)
        old = old[old._merge == "left_only"].drop(columns="_merge")
        fold = pd.concat([old, fold])
    fold.to_csv(fpath, index=False, encoding="utf-8-sig")

    print(f"\n총 {len(rows)}건 · {(time.time()-t0)/60:.1f}분")
    summarize(res, schemes, strategies)


def summarize(res: pd.DataFrame, schemes: list[str], strategies: list[str]) -> None:
    """A·B 각각 안에서 조합의 incremental value 를 본다. A/B 는 섞지 않는다."""
    base = {"A": "A1", "B": "B1"}

    for strategy in strategies:
        for cv in schemes:
            sub = res[(res.strategy == strategy) & (res.cv_type == cv)]
            if sub.empty:
                continue
            print(f"\n[Strategy {strategy} · {cv} CV]  AUPRC (괄호는 D 대비 증감)")
            models = sorted(sub.model.unique())
            print(f"  {'조합':<5}{'차원':>7}  " + "".join(f"{m:>18}" for m in models))
            for combo in sorted(sub.feature_set.unique()):
                row = sub[sub.feature_set == combo]
                dim = int(row.feature_count.max())
                cells = []
                for m in models:
                    r = row[row.model == m]
                    if r.empty:
                        cells.append(f"{'—':>18}")
                        continue
                    v = r.AUPRC_mean.iloc[0]
                    b = sub[(sub.feature_set == base[strategy]) & (sub.model == m)]
                    d = f"({v - b.AUPRC_mean.iloc[0]:+.3f})" if not b.empty else ""
                    cells.append(f"{v:>9.4f} {d:>8}")
                print(f"  {combo:<5}{dim:>7,}  " + "".join(cells))

            best = sub.loc[sub.AUPRC_mean.idxmax()]
            print(f"  → 최고 · {best.feature_set} / {best.model} "
                  f"{best.AUPRC_mean:.4f} ±{best.AUPRC_sd:.4f}")

    print("\n읽는 법 · 괄호는 D(baseline) 대비 증감이다. 블록을 더해서 얼마나 올랐나를 본다.")
    print("  A/B 는 이 단계에서 비교하지 않는다 — Phase 3 에서 한다.")
    if "scaffold" in schemes:
        print("  scaffold 는 fold 양성비가 10.67~36.19% 라 SD 가 크다. 선정 근거로 쓰지 않는다.")


if __name__ == "__main__":
    main()
