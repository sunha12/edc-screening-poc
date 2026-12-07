"""Phase 2R · 조합 안의 중복 열을 떼고 Phase 2 를 다시 돌린다.

설계 · docs/Phase2R_중복제거_설계.md

보조 실험이다. 가이드 준거 수치는 **원본 Phase 2** 이고, 이것은
「중복이 결과를 만들었는가」를 묻는다. 팀원 파이프라인에는 이 단계가 없으므로
수치를 직접 비교하지 않는다.

**random CV 만** 돈다. scaffold 는 Phase 1~4 에서 판단에 쓰지 않았다.

순서
  ① --preflight  조합 × fold 별 제거 열 수를 센다 (모델 없음)
                 제거가 0 인 조합은 Phase 2 와 같으므로 돌릴 필요가 없다
  ② 실행         제거가 생기는 조합만
  ③ --verify     중복 제거를 끄면 Phase 2 와 같은 값이 나오는지 확인

출력 · outputs/phase2r_사전점검.csv · _제거목록.csv
       outputs/phase2r_results.csv · _folds.csv · _log.jsonl

사용
  python code/run_phase2r.py --preflight
  python code/run_phase2r.py --verify
  python code/run_phase2r.py
  python code/run_phase2r.py --configs B4,B8 --models rf
"""
from __future__ import annotations

import argparse
import json
import time
import warnings
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning

import common as C
import data_a as A
import data_b as B
import dedup as D
import evaluate as E
import pipeline as P

CV = "random"


def frames() -> dict:
    """전략별 Train 프레임. 한 번만 읽는다."""
    return {"A": A.load(), "B": B.load()}


def module(config: str):
    return A if config.startswith("A") else B


def all_configs() -> list[str]:
    return list(A.COMBOS) + list(B.COMBOS)


# ══════════════════════════════════════════════════════════════════
#  ① 사전 점검 — 모델을 돌리지 않는다
# ══════════════════════════════════════════════════════════════════

def preflight(configs: list[str], fr: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """조합 × fold 별 제거 열 수. 전체 Train 이 아니라 **fold 학습부** 기준."""
    rows, detail = [], []
    for cfg in configs:
        mod = module(cfg)
        df = fr[cfg[0]]
        X, y, mor = mod.xy(df, cfg)
        for k, (fi, _) in enumerate(C.cv_folds(df, CV), 1):
            pipe = D.make_pipeline_dedup("rf", X, mor)
            pre, dd = pipe.named_steps["pre"], pipe.named_steps["dedup"]
            Xt = pre.fit_transform(X.loc[fi], y.loc[fi])
            dd.fit(Xt)
            rows.append({"조합": cfg, "fold": k, "전처리 후": Xt.shape[1],
                         "제거": dd.n_dropped_, "남은 열": len(dd.kept_)})
            if dd.n_dropped_:
                d = dd.dropped_.copy()
                d.insert(0, "fold", k)
                d.insert(0, "조합", cfg)
                detail.append(d)
            print(f"  {cfg:<4} fold{k} · {Xt.shape[1]:>6,}열 -> "
                  f"{len(dd.kept_):>6,}열 (제거 {dd.n_dropped_})", flush=True)
    pre_df = pd.DataFrame(rows)
    det_df = (pd.concat(detail, ignore_index=True) if detail
              else pd.DataFrame(columns=["조합", "fold", "버린 열"]))
    return pre_df, det_df


def changed(pre_df: pd.DataFrame) -> list[str]:
    """fold 중 하나라도 제거가 생긴 조합."""
    g = pre_df.groupby("조합")["제거"].max()
    return [c for c in all_configs() if g.get(c, 0) > 0]


# ══════════════════════════════════════════════════════════════════
#  ② 실행
# ══════════════════════════════════════════════════════════════════

def run_one(cfg: str, model: str, fr: dict,
            threshold: float = D.THRESHOLD) -> tuple[dict, list[dict], str]:
    mod = module(cfg)
    df = fr[cfg[0]]
    X, y, mor = mod.xy(df, cfg)
    folds, notes, dims, drops = [], [], [], []

    for fi, vi in C.cv_folds(df, CV):
        pipe = D.make_pipeline_dedup(model, X, mor, threshold=threshold)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always", ConvergenceWarning)
            pipe.fit(X.loc[fi], y.loc[fi])
        if any(issubclass(x.category, ConvergenceWarning) for x in w):
            notes.append("수렴 경고")
        dd = pipe.named_steps["dedup"]
        drops.append(dd.n_dropped_)
        dims.append(len(dd.kept_))
        folds.append(E.metrics(y.loc[vi], pipe.predict_proba(X.loc[vi])[:, 1]))

    note = f"{len(notes)}/5 fold 수렴 경고" if notes else ""
    note = (note + " · " if note else "") + f"제거 {min(drops)}~{max(drops)}열"
    if len(set(dims)) > 1:
        note += f" · 차원 {min(dims)}~{max(dims)}"
    row = E.result_row(f"{cfg}_{model}_{CV}CV", cfg[0], cfg,
                       max(dims), model, CV, E.aggregate(folds), mor, note)
    row["제거_평균"] = round(float(np.mean(drops)), 1)
    return row, folds, note


def done_keys(log, results) -> set[str]:
    """끝난 experiment_id. 로그와 결과 파일이 어긋나면 멈춘다."""
    if not log.exists():
        return set()
    logged = {json.loads(l)["experiment_id"]
              for l in log.open(encoding="utf-8") if json.loads(l).get("ok")}
    if not logged:
        return set()
    if not results.exists():
        raise SystemExit(
            f"로그에 {len(logged)}건이 끝났다고 적혀 있는데 {results.name} 가 없다.\n"
            f"  {log.name} 을 지우고 처음부터 돌릴 것.")
    have = set(pd.read_csv(results, encoding="utf-8-sig").experiment_id)
    miss = logged - have
    if miss:
        raise SystemExit(f"로그에는 있는데 {results.name} 에 없는 건 "
                         f"{len(miss)}개 · {sorted(miss)[:5]}")
    return logged


# ══════════════════════════════════════════════════════════════════
#  ③ 동치 확인 — 중복 제거를 끄면 Phase 2 와 같아야 한다
# ══════════════════════════════════════════════════════════════════

def verify(fr: dict, cases: list[tuple[str, str]]) -> bool:
    """threshold 를 1 보다 크게 주면 아무것도 떨어지지 않는다.

    그때 값이 원본 Phase 2 와 다르면 파이프라인 자체가 바뀐 것이므로,
    Phase 2R 의 차이를 「중복 제거 때문」이라고 말할 수 없다.
    """
    old = pd.read_csv(C.OUT / "phase2_results.csv", encoding="utf-8-sig")
    old = old[old.cv_type == CV]
    ok = True
    print(f"  {'조합':<5}{'모델':<5}{'Phase 2':>11}{'제거 끔':>11}{'차':>12}  판정")
    for cfg, mdl in cases:
        row, _, _ = run_one(cfg, mdl, fr, threshold=1.01)
        ref = old[(old.feature_set == cfg) & (old.model == mdl)]
        if ref.empty:
            print(f"  {cfg:<5}{mdl:<5}  Phase 2 에 없다")
            ok = False
            continue
        a, b = float(ref.iloc[0].AUPRC_mean), row["AUPRC_mean"]
        same = abs(a - b) < 1e-12
        ok &= same
        print(f"  {cfg:<5}{mdl:<5}{a:>11.6f}{b:>11.6f}{abs(a - b):>12.2e}  "
              + ("동일" if same else "다르다"))
    return ok


# ══════════════════════════════════════════════════════════════════

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="lr,rf,xgb,svm")
    ap.add_argument("--configs", default="")
    ap.add_argument("--preflight", action="store_true")
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    models = [m.strip() for m in args.models.split(",")]
    cfgs = ([c.strip() for c in args.configs.split(",")]
            if args.configs else all_configs())
    bad = ([m for m in models if m not in P.MODELS]
           + [c for c in cfgs if c not in all_configs()])
    if bad:
        raise SystemExit(f"모르는 값 · {bad}")

    C.OUT.mkdir(parents=True, exist_ok=True)
    fr = frames()
    print(f"Train A {len(fr['A']):,} · B {len(fr['B']):,} · {CV} CV")
    print(f"중복 기준 · 이진↔이진 Jaccard >= {D.THRESHOLD} · "
          f"그 외 |Pearson| >= {D.THRESHOLD} · "
          f"우선순위 {' > '.join(D.PRIORITY)}\n")

    if args.verify:
        print("동치 확인 · 중복 제거를 끄고(threshold 1.01) Phase 2 와 대조")
        ok = verify(fr, [("B1", "rf"), ("A2", "lr"), ("B3", "xgb")])
        print("\n" + ("전부 동일 — 파이프라인이 Phase 2 를 그대로 재현한다"
                      if ok else "어긋난 건이 있다 — 원인을 찾아야 한다"))
        return

    pf = C.OUT / "phase2r_사전점검.csv"
    if args.preflight or not pf.exists():
        print("사전 점검 · fold 학습부 기준 제거 열 수 (모델 없음)")
        pre_df, det = preflight(cfgs, fr)
        pre_df.to_csv(pf, index=False, encoding="utf-8-sig")
        det.to_csv(C.OUT / "phase2r_제거목록.csv", index=False,
                   encoding="utf-8-sig")
        g = pre_df.groupby("조합")["제거"].agg(["min", "max"])
        print(f"\n  {'조합':<5}{'제거 최소':>9}{'제거 최대':>9}")
        for c in all_configs():
            if c in g.index:
                print(f"  {c:<5}{int(g.loc[c, 'min']):>9}"
                      f"{int(g.loc[c, 'max']):>9}")
        ch = changed(pre_df)
        print(f"\n  -> 제거가 생기는 조합 {len(ch)}개 · {ch}")
        print("  -> 제거가 0 인 조합은 Phase 2 와 동일하므로 돌리지 않는다")
        print(f"  {pf.name} · phase2r_제거목록.csv ({len(det):,}행)")
        if args.preflight:
            return
    else:
        pre_df = pd.read_csv(pf, encoding="utf-8-sig")

    run_cfgs = [c for c in cfgs if c in changed(pre_df)]
    if not run_cfgs:
        raise SystemExit("제거가 생기는 조합이 없다")

    log = C.OUT / "phase2r_log.jsonl"
    path = C.OUT / "phase2r_results.csv"
    skip = done_keys(log, path) if args.resume else set()
    if skip:
        print(f"이어서 실행 · 끝난 {len(skip)}건 건너뜀")

    n_total = len(run_cfgs) * len(models)
    print(f"\n실행 · 조합 {len(run_cfgs)} × 모델 {len(models)} = {n_total}건")
    rows, fold_rows, k, t0 = [], [], 0, time.time()
    for cfg in run_cfgs:
        for model in models:
            k += 1
            eid = f"{cfg}_{model}_{CV}CV"
            if eid in skip:
                continue
            print(f"  [{k}/{n_total}] {cfg:<4}{model:<5} 실행 중...",
                  end="\r", flush=True)
            t1 = time.time()
            try:
                row, folds, note = run_one(cfg, model, fr)
            except Exception as e:
                with log.open("a", encoding="utf-8") as f:
                    f.write(json.dumps({"ok": False, "experiment_id": eid,
                                        "error": repr(e),
                                        "ts": datetime.now().isoformat()},
                                       ensure_ascii=False) + "\n")
                print(f"  [{k}/{n_total}] {cfg:<4}{model:<5} 실패 · {e}")
                continue

            sec = time.time() - t1
            rows.append(row)
            ft = E.fold_table(folds)
            ft.insert(0, "model", model)
            ft.insert(0, "combo", cfg)
            fold_rows.append(ft)
            print(f"  [{k}/{n_total}] {cfg:<4}{model:<5}"
                  f"{row['feature_count']:>6,}열"
                  f"  AUPRC {row['AUPRC_mean']:.4f} ±{row['AUPRC_sd']:.4f}"
                  f"  {sec:>5.0f}초 {note}")
            with log.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"ok": True, **row, "seconds": round(sec, 1),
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
    fold.to_csv(C.OUT / "phase2r_folds.csv", index=False, encoding="utf-8-sig")

    print(f"\n총 {len(rows)}건 · {(time.time() - t0) / 60:.1f}분 -> {path.name}")
    print("Phase 2 와 대조하려면 · python code/merge_phase2r.py")


if __name__ == "__main__":
    main()
