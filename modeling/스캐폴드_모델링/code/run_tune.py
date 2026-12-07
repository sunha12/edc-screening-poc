"""튜닝 후보 8개 × 격자 → 분할 하나를 전부 돈다.

**두 분할을 각각 따로 돌려 각자의 최선을 찾는다.** random 에서 고른 파라미터를
scaffold 에 씌우면 scaffold 에 불리한 조건을 주는 것이라 두 설계를 비교할 수 없다.

  후보 8개 (select_candidates.pick) × 그 모델의 격자 (hyperparams.cells)
    = lr 2×9 + rf 2×13 + xgb 2×17 + svm 2×12 = 102건 / 분할

남기는 것은 본 실행과 같다
  outputs/oof_tune_{분할}/{모델}-c{칸}__{조합}.parquet   OOF 예측 원본
  outputs/{태그}_log.jsonl                               한 건당 한 줄 · 중단 복구
  outputs/{태그}_cells.csv · _folds.csv                  로그에서 다시 만든다
     **`_results.csv` 를 쓰지 않는다** — `runner.load_results()` 가 그 이름을
     53조합 결과로 읽어 (모델, 조합) 중복으로 멈춘다

사용
  python code/run_tune.py --cv random  --preflight     돌릴 목록만 확인
  python code/run_tune.py --cv random                  전부 (102건)
  python code/run_tune.py --cv random --models svm --slice 0/4
  python code/run_tune.py --cv scaffold --models lr,rf,xgb

중단되면 그냥 다시 실행하면 된다 — 로그에 있는 (조합, 모델, 칸) 은 건너뛴다.
"""
from __future__ import annotations

import os

#: BLAS 스레드 수를 **pandas·numpy 를 들이기 전에** 정한다. 아래에서 정하면
#: 이미 적재된 뒤라 먹지 않는다. 값이 바뀌면 lr 의 AUPRC 가 1e-5 수준에서
#: 달라진다(합산 순서). 본 실행(run_lrrfxgb.py)이 5 였으므로 5 로 맞춘다.
_T = os.environ.get("CAP_THREADS", "5")
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, _T)

import argparse  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from datetime import datetime  # noqa: E402

import pandas as pd  # noqa: E402

import common as C  # noqa: E402
import evaluate as E  # noqa: E402
import featureset as F  # noqa: E402
import hyperparams as HP  # noqa: E402
import pipeline as P  # noqa: E402
import runner as R  # noqa: E402
import select_candidates as S  # noqa: E402


def jobs(models: list[str] | None = None) -> list[dict]:
    """돌 일거리. (후보, 격자 칸) 을 펼친 목록. 순서가 고정이라 조각이 재현된다."""
    sel = S.pick(S.load())
    combos = {s["id"]: s for s in F.enumerate_combos()}
    out = []
    for _, r in sel.iterrows():
        if models and r.model not in models:
            continue
        for cell in HP.cells(r.model):
            out.append({"model": r.model, "combo": r.combo, "순번": int(r["순번"]),
                        "칸": cell["no"], "가이드칸": cell["가이드칸"],
                        "params": cell["params"], "spec": combos[r.combo],
                        "명목차원": int(r["명목차원"])})
    return out


def settings(params: dict) -> str:
    """재개·중복 판정의 키가 되는 설정 문자열. **칸 번호를 쓰지 않는다.**

    격자에 값을 더하면 칸 번호의 뜻이 바뀐다 — 번호로 재개하면 이미 돈 것으로
    착각해 새 값을 건너뛴다. 설정 자체를 키로 쓰면 그 일이 없다.
    """
    return " · ".join(f"{k}={v}" for k, v in params.items()
                      if k not in ("random_state", "eval_metric", "n_jobs"))


def key(j: dict) -> str:
    return f"{j['model']}|{j['combo']}|{settings(j['params'])}"


def done_keys(tag: str) -> set[str]:
    p = C.LOG / f"{tag}_log.jsonl"
    if not p.exists():
        return set()
    out = set()
    for line in p.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            if r.get("ok"):          # 실패는 끝난 것으로 치지 않는다 — 다시 돌린다
                out.add(f"{r['model']}|{r['combo']}|"
                        + " · ".join(f"{k}={v}" for k, v in r["params"].items()
                                     if k != "n_jobs"))
    return out


def run_one(j: dict, df: pd.DataFrame, folds: list, scheme: str,
            n_jobs: int) -> dict:
    """칸 하나를 5-fold 로. `runner.run_combo` 와 같은 구조에 params 만 더한다."""
    X, y, mor = F.xy(df, j["spec"])
    oof_dir = C.PRED / f"oof_tune_{scheme}"
    t0 = time.time()
    fold_metrics, oof_rows = [], []
    for k, (fit_idx, val_idx) in enumerate(folds, start=1):
        params = dict(j["params"])
        if j["model"] in R.TAKES_N_JOBS:
            params["n_jobs"] = n_jobs
        pipe = P.make_pipeline(j["model"], X, mor, params=params)
        pipe.fit(X.loc[fit_idx], y.loc[fit_idx])
        p = pipe.predict_proba(X.loc[val_idx])[:, 1]
        fold_metrics.append({**E.metrics(y.loc[val_idx].to_numpy(), p),
                             "fold": k})
        oof_rows.append(pd.DataFrame({C.KEY: df.loc[val_idx, C.KEY].to_numpy(),
                                      "fold": k,
                                      "y": y.loc[val_idx].to_numpy(), "p": p}))
    oof = pd.concat(oof_rows, ignore_index=True)
    assert len(oof) == len(df), f"OOF 가 {len(df)}행이 아니다 · {len(oof)}"
    assert oof[C.KEY].is_unique, "OOF 에 같은 분자가 두 번 있다"
    oof_dir.mkdir(parents=True, exist_ok=True)
    oof.to_parquet(
        oof_dir / f"{j['model']}-c{j['칸']:02d}__{j['combo']}.parquet",
        index=False)

    pooled = E.metrics(oof["y"].to_numpy(), oof["p"].to_numpy())
    return {"ok": True, "cv": scheme, "model": j["model"], "combo": j["combo"],
            "blas_threads": os.environ.get("OMP_NUM_THREADS", "?"),
            "후보순번": j["순번"], "칸": j["칸"], "가이드칸": j["가이드칸"],
            "명목차원": j["명목차원"], "n_jobs": n_jobs,
            "params": {k: v for k, v in j["params"].items()
                       if k not in ("random_state", "eval_metric", "n_jobs")},
            "seconds": round(time.time() - t0, 1),
            "ts": datetime.now().isoformat(timespec="seconds"),
            "oof": pooled, "agg": E.aggregate(fold_metrics),
            "folds": fold_metrics}


def rebuild(tag: str) -> tuple[int, int]:
    """로그가 원본이다. 표는 거기서 다시 만든다."""
    rows, frows = [], []
    for line in (C.LOG / f"{tag}_log.jsonl").read_text(
            encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if not r.get("ok"):
            continue
        base = {k: r.get(k) for k in ("cv", "model", "combo", "후보순번", "칸",
                                      "가이드칸", "명목차원", "n_jobs",
                                      "blas_threads", "seconds", "ts")}
        base["설정"] = " · ".join(f"{k}={v}" for k, v in r["params"].items())
        rows.append({**base, **{f"oof_{k}": v for k, v in r["oof"].items()},
                     **r["agg"]})
        for m in r["folds"]:
            frows.append({**{k: base[k] for k in ("model", "combo", "칸")}, **m})
    res = pd.DataFrame(rows).sort_values(["model", "후보순번", "칸"])
    res.to_csv(C.LOG / f"{tag}_cells.csv", index=False, encoding="utf-8-sig")
    fl = pd.DataFrame(frows).sort_values(["model", "combo", "칸", "fold"])
    fl.to_csv(C.LOG / f"{tag}_folds.csv", index=False, encoding="utf-8-sig")
    return len(res), len(fl)


def main() -> None:
    ap = argparse.ArgumentParser(description="후보 8개 × 격자 · 분할 하나")
    ap.add_argument("--cv", required=True, choices=("random", "scaffold"))
    ap.add_argument("--models", help="쉼표로 구분. 비우면 전부")
    ap.add_argument("--slice", metavar="k/n", help="일거리를 n 등분해 k 번째만")
    ap.add_argument("--n-jobs", type=int, default=5, help="rf·xgb 에만 전달")
    ap.add_argument("--tag", help="기본 tune_{cv}[_{models}][_s{k}of{n}]")
    ap.add_argument("--preflight", action="store_true", help="목록만 보고 끝")
    ap.add_argument("--no-resume", action="store_true")
    a = ap.parse_args()

    models = [m.strip() for m in a.models.split(",")] if a.models else None
    js = jobs(models)
    if a.slice:
        k, n = (int(x) for x in a.slice.split("/"))
        js = [j for i, j in enumerate(js) if i % n == k]

    tag = a.tag or ("tune_" + a.cv
                    + (f"_{'-'.join(models)}" if models else "")
                    + (f"_s{a.slice.replace('/', 'of')}" if a.slice else ""))
    skip = set() if a.no_resume else done_keys(tag)
    todo = [j for j in js if key(j) not in skip]

    df = F.load()
    folds = C.cv_folds(df, a.cv)
    print(f"[{tag}] 분할 {a.cv} · 일거리 {len(js)}건 · 할 일 {len(todo)}건"
          + (f" · 건너뜀 {len(skip)}건" if skip else ""))
    print(f"  fold {[len(v) for _, v in folds]} · n_jobs={a.n_jobs} · "
          f"BLAS 스레드 {os.environ.get('OMP_NUM_THREADS', '?')} · "
          f"OOF {C.PRED / f'oof_tune_{a.cv}'}", flush=True)
    if a.preflight:
        d = pd.DataFrame([{"모델": j["model"], "조합": j["combo"], "칸": j["칸"],
                           "가이드칸": "○" if j["가이드칸"] else "",
                           "설정": " · ".join(
                               f"{k}={v}" for k, v in j["params"].items()
                               if k not in ("random_state", "eval_metric",
                                            "n_jobs", "class_weight",
                                            "max_iter", "probability"))}
                          for j in todo])
        print(d.to_string(index=False))
        print(f"\n모델별 ·  {d.모델.value_counts().to_dict()}")
        return

    log = C.LOG / f"{tag}_log.jsonl"
    t0 = time.time()
    for i, j in enumerate(todo, start=1):
        try:
            rec = run_one(j, df, folds, a.cv, a.n_jobs)
            msg = (f"oof_AUPRC {rec['oof']['AUPRC']:.4f} · "
                   f"fold평균 {rec['agg']['AUPRC_mean']:.4f}"
                   f"±{rec['agg']['AUPRC_sd']:.4f}")
        except Exception as e:                                # noqa: BLE001
            rec = {"ok": False, "cv": a.cv, "model": j["model"],
                   "combo": j["combo"], "칸": j["칸"],
                   "error": f"{type(e).__name__}: {e}",
                   "ts": datetime.now().isoformat(timespec="seconds")}
            msg = f"실패 · {rec['error'][:70]}"
        with open(log, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False, default=float) + "\n")
        el = time.time() - t0
        print(f"  [{i:3}/{len(todo)}] {j['model']:4} {j['combo']:20} "
              f"c{j['칸']:02d} {rec.get('seconds', 0):6.1f}s  {msg}"
              f"   남은 {el / i * (len(todo) - i) / 60:5.0f}분", flush=True)
        if i % 10 == 0 or i == len(todo):
            rebuild(tag)
    n_res, n_fold = rebuild(tag)
    print(f"[{tag}] 끝 · {(time.time() - t0) / 60:.1f}분 · "
          f"cells {n_res}행 · folds {n_fold}행")


if __name__ == "__main__":
    main()
