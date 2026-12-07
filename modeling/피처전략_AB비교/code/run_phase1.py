"""Phase 1 · Strategy 내부 후보 선정.

  A  A-M1(159) vs A-M2(150)        동일 D_A + 동일 모델/CV
     A-Mor1(2048) vs A-Mor2(4096)  동일 D_A + 동일 모델/CV
  B  B-Mor1(1024 freq) vs B-Mor2(1024 modulo)   동일 D_B + 동일 모델/CV

가이드가 Phase 1 에 어느 CV 를 쓸지 명시하지 않아(「동일 모델/CV」라고만 함)
random · scaffold 둘 다 돌려 대조한다. 비교는 **같은 CV 안에서만** 한다 —
scaffold 는 fold 양성비가 10.67~36.19% 로 흔들려 AUPRC 의 바닥값이 fold 마다 다르다.
볼 것은 두 CV 가 같은 승자를 가리키는가다.

출력 · outputs/phase1_results.csv    후보 × 모델 × CV 집계
       outputs/phase1_folds.csv      fold 별 값
       outputs/phase1_log.jsonl      실행 기록

사용 · python code/run_phase1.py [--models rf,xgb] [--strategies A,B] [--cv random]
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


def run_candidate(mod, strategy: str, cand: str, model: str, cv: str,
                  df: pd.DataFrame) -> tuple[dict, list[dict], str]:
    """후보 하나 × 모델 하나 × CV 하나를 5-fold 로 돌린다."""
    X, y, mor = mod.phase1_xy(df, cand)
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

    # VarianceThreshold 가 fold 마다 다른 수의 상수열을 뺀다
    note = f"{len(notes)}/5 fold 수렴 경고" if notes else ""
    if len(set(dims)) > 1:
        note = (note + " · " if note else "") + f"차원 {min(dims)}~{max(dims)}"
    row = E.result_row(f"{cand}_{model}_{cv}CV", strategy, cand,
                       max(dims), model, cv, E.aggregate(folds), mor, note)
    return row, folds, note


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="lr,rf,xgb,svm")
    ap.add_argument("--strategies", default="A,B")
    ap.add_argument("--cv", default=",".join(CV_SCHEMES))
    args = ap.parse_args()

    models = [m.strip() for m in args.models.split(",")]
    strategies = [s.strip() for s in args.strategies.split(",")]
    schemes = [c.strip() for c in args.cv.split(",")]
    bad = [m for m in models if m not in P.MODELS] + \
          [c for c in schemes if c not in CV_SCHEMES]
    if bad:
        raise SystemExit(f"모르는 값 · {bad}")

    C.OUT.mkdir(parents=True, exist_ok=True)
    log = C.OUT / "phase1_log.jsonl"
    rows, fold_rows = [], []
    t0 = time.time()

    for strategy in strategies:
        mod = {"A": A, "B": B}[strategy]
        df = mod.load()
        print(f"\n[Strategy {strategy}] Train {len(df):,} · 후보 {list(mod.PHASE1)}")

        for cv in schemes:
            for cand in mod.PHASE1:
                for model in models:
                    t1 = time.time()
                    print(f"  {cv:<9}{cand:<9}{model:<5} 실행 중…",
                          end="\r", flush=True)
                    try:
                        row, folds, note = run_candidate(mod, strategy, cand,
                                                         model, cv, df)
                    except Exception as e:
                        rec = {"ok": False, "cand": cand, "model": model, "cv": cv,
                               "error": repr(e), "ts": datetime.now().isoformat()}
                        with log.open("a", encoding="utf-8") as f:
                            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        print(f"  {cv:<9}{cand:<9}{model:<5} 실패 · {e}")
                        continue

                    sec = time.time() - t1
                    rows.append(row)
                    ft = E.fold_table(folds)
                    ft.insert(0, "cv_type", cv)
                    ft.insert(0, "model", model)
                    ft.insert(0, "candidate", cand)
                    ft.insert(0, "strategy", strategy)
                    fold_rows.append(ft)

                    print(f"  {cv:<9}{cand:<9}{model:<5}{row['feature_count']:>6,}열"
                          f"  AUPRC {row['AUPRC_mean']:.4f} ±{row['AUPRC_sd']:.4f}"
                          f"  AUROC {row['AUROC_mean']:.4f}"
                          f"  {sec:>5.0f}초 {note}")

                    with log.open("a", encoding="utf-8") as f:
                        f.write(json.dumps({"ok": True, **row,
                                            "seconds": round(sec, 1),
                                            "ts": datetime.now().isoformat()},
                                           ensure_ascii=False) + "\n")

    if not rows:
        raise SystemExit("성공한 실행이 없다")

    res = pd.DataFrame(rows)
    res.to_csv(C.OUT / "phase1_results.csv", index=False, encoding="utf-8-sig")
    pd.concat(fold_rows).to_csv(C.OUT / "phase1_folds.csv", index=False,
                                encoding="utf-8-sig")

    print(f"\n총 {len(rows)}건 · {(time.time()-t0)/60:.1f}분")
    print(f"  phase1_results.csv · phase1_folds.csv · phase1_log.jsonl")

    summarize(res, schemes)


def summarize(res: pd.DataFrame, schemes: list[str]) -> None:
    """그룹 안에서만 겨룬다. CV 끼리는 비교하지 않는다."""
    pairs = A.PHASE1_PAIRS | {"B-Morgan": tuple(B.PHASE1)}

    print(f"\n{'그룹':<9}{'CV':<10}{'후보':<9}{'모델':<5}{'열':>7}"
          f"{'AUPRC':>9}{'SD':>8}{'AUROC':>9}")
    for grp, pair in pairs.items():
        for cv in schemes:
            sub = res[(res.feature_set.isin(pair)) & (res.cv_type == cv)]
            if sub.empty:
                continue
            for _, r in sub.sort_values(["model", "feature_set"]).iterrows():
                print(f"  {grp:<9}{cv:<10}{r.feature_set:<9}{r.model:<5}"
                      f"{r.feature_count:>7,}{r.AUPRC_mean:>9.4f}"
                      f"{r.AUPRC_sd:>8.4f}{r.AUROC_mean:>9.4f}")
        print()

    # 두 CV 가 같은 승자를 가리키는가
    if len(schemes) > 1:
        print(f"{'그룹':<9}{'모델':<5}"
              + "".join(f"{cv + ' 승자':>18}" for cv in schemes) + "   일치")
        for grp, pair in pairs.items():
            if res[res.feature_set.isin(pair)].empty:
                continue                                   # 안 돌린 전략은 건너뛴다
            for model in sorted(res.model.unique()):
                win, txt = [], []
                for cv in schemes:
                    sub = res[(res.feature_set.isin(pair)) & (res.cv_type == cv)
                              & (res.model == model)]
                    if sub.empty:
                        win.append(None)
                        txt.append(f"{'—':>18}")
                        continue
                    b = sub.loc[sub.AUPRC_mean.idxmax()]
                    win.append(b.feature_set)
                    txt.append(f"{b.feature_set + f' {b.AUPRC_mean:.4f}':>18}")
                got = {w for w in win if w}
                if len(got) == 0 or None in win:
                    ok = "—"                      # 한쪽이 비면 일치 여부를 말할 수 없다
                else:
                    ok = "○" if len(got) == 1 else "✗ 갈림"
                print(f"  {grp:<9}{model:<5}" + "".join(txt) + f"   {ok}")

    print("\n비교는 같은 CV 안에서만 한다 — scaffold 는 fold 양성비가 10.67~36.19% 라")
    print("AUPRC 의 바닥값이 fold 마다 다르다. random 수치와 직접 비교할 수 없다.")
    print("\n선정 기준 · ① OOF AUPRC ② OOF AUROC ③ fold stability")
    print("           ④ 복잡도(차이가 작으면 단순한 쪽) ⑤ 해석 가능성")
    print("수치만으로 정하지 않는다 — ④⑤ 는 사람이 판단한다.")


if __name__ == "__main__":
    main()
