"""job 실행기 — 우선순위 큐 · 워커 병렬 · resume.

job 하나 = (엔드포인트, 조합, 모델, fold). 결과를 job 폴더에 따로 쓰므로
**언제 끊어도 그 시점까지의 표가 완성돼 있다.** 다시 돌리면 완료된 job 은
해시까지 검증한 뒤 건너뛴다.

두 머신 분담
  노트북   python code/runner.py --models XGB
  머신 B   python code/runner.py --models LR,RF,SVM --workers 10

우선순위(`registry.phase`)
  1  LR · RF · XGB 전 조합        2  SVM × Morgan 없음
  3  SVM × Mor_B(1,024)          4  SVM × Mor_A(2,048)

사용 예
  python code/runner.py --dry-run                     돌릴 job 수만 본다
  python code/runner.py --models SVM --phases 2        한 단계만
  python code/runner.py --models RF --njobs-check      n_jobs 불변성 점검
"""
from __future__ import annotations

import os

# numpy 를 import 하기 **전에** 스레드를 묶는다. 자식 프로세스가 환경을 물려받아
# 워커끼리 코어를 다투지 않게 한다.
#
# `setdefault` 가 아니라 **덮어쓴다.** 환경에 OMP_NUM_THREADS=8 같은 값이 미리
# 들어 있으면 워커 6개 × 8스레드로 과점유가 되고, 그러면 전체가 느려진다.
# 이 프로그램의 병렬화는 프로세스 단위이고 모델은 단일 스레드로 돌린다.
# 모델 자체의 스레드는 `--njobs` 로만 조절한다(RF·XGB 는 값에 따라 결과가
# 바뀌지 않는 것을 확인했다).
_THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
_THREAD_WAS = {v: os.environ.get(v) for v in _THREAD_VARS}
for _v in _THREAD_VARS:
    os.environ[_v] = "1"

import argparse                                                  # noqa: E402
import hashlib                                                   # noqa: E402
import json                                                      # noqa: E402
import pathlib                                                   # noqa: E402
import platform                                                  # noqa: E402
import shutil                                                    # noqa: E402
import time                                                      # noqa: E402
import uuid                                                      # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402

import numpy as np                                               # noqa: E402
import pandas as pd                                              # noqa: E402
import sklearn                                                   # noqa: E402

import models as M                                               # noqa: E402
import registry as R                                             # noqa: E402
import spec as S                                                 # noqa: E402
from blocks import Bundle                                        # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent

_BUNDLE: Bundle | None = None
_JOBROOT: pathlib.Path | None = None
_NJOBS = 1


def environment() -> dict:
    env = {"host": platform.node(), "python": platform.python_version(),
           "numpy": np.__version__, "pandas": pd.__version__,
           "scikit_learn": sklearn.__version__, "n_jobs": _NJOBS}
    try:
        import xgboost
        env["xgboost"] = xgboost.__version__
    except ImportError:
        pass
    return env


def sha256_file(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ══════════════════════════════════════════════════════════════════
#  완료 job 검증
# ══════════════════════════════════════════════════════════════════

def validate(job_root: pathlib.Path, jid: str, signature: str) -> str:
    """job 폴더 상태를 돌려준다.

    `"ok"`       정상 완료 — 건너뛴다
    `"absent"`   없음 — 돌린다
    `"broken"`   반쪽 저장이나 손상 — 지우고 다시 돌린다
    `"foreign"`  **다른 번들의 결과** — 지우지 않고 실행을 멈춘다

    `foreign` 을 지우지 않는 것이 중요하다. 다른 조건으로 돌린 결과가 섞여
    들어온 상황인데, 조용히 지워 버리면 무엇이 섞였는지 알 수 없게 된다.
    """
    d = job_root / jid
    if not d.is_dir():
        return "absent"
    mf, me, mp = d / "manifest.json", d / "metrics.json", d / "predictions.csv"
    try:
        if not (mf.is_file() and me.is_file() and mp.is_file()):
            return "broken"
        man = json.loads(mf.read_text(encoding="utf-8"))
        if man.get("job_id") != jid:
            return "broken"
        if man.get("run_signature") != signature:
            return "foreign"
        if man.get("status") != "COMPLETE":
            return "broken"
        for name, path in (("metrics.json", me), ("predictions.csv", mp)):
            if sha256_file(path) != man["sha256"][name]:
                return "broken"
    except Exception:                                        # noqa: BLE001
        return "broken"
    return "ok"


# ══════════════════════════════════════════════════════════════════
#  워커
# ══════════════════════════════════════════════════════════════════

def init_worker(bundle_path: str, job_root: str, n_jobs: int) -> None:
    global _BUNDLE, _JOBROOT, _NJOBS
    _NJOBS = n_jobs
    _JOBROOT = pathlib.Path(job_root)
    _BUNDLE = Bundle(bundle_path, verify=False)   # 부모가 이미 검증했다


def run_job(job: dict) -> dict:
    """job 하나를 돌려 원자적으로 저장한다."""
    bd, root = _BUNDLE, _JOBROOT
    jid = job["job_id"]
    t0 = time.perf_counter()

    X_tr, X_va, y_tr, y_va, va_pos, bnames = bd.xy(
        job["endpoint"], job["endpoint_combination_id"], job["fold"])

    pipe = M.make_pipeline(job["model"], y_tr, n_jobs=_NJOBS)
    t_fit = time.perf_counter()
    pipe.fit(X_tr, y_tr)
    fit_seconds = time.perf_counter() - t_fit

    score = pipe.predict_proba(X_va)[:, 1]
    met = M.evaluate(y_va, score)

    n_model = int(pipe.named_steps["variance"].get_support().sum())
    metrics = {
        "job_id": jid, "run_signature": bd.signature,
        "experiment_id": bd.spec["experiment_id"],
        "endpoint": job["endpoint"],
        "endpoint_combination_id": job["endpoint_combination_id"],
        "overall_combination_id": job.get("overall_combination_id", ""),
        "model": job["model"], "fold": job["fold"],
        "cv_design": "RANDOM",
        "feature_blocks": list(bnames),
        "n_features_input": int(X_tr.shape[1]),
        "n_features_model": n_model,
        "n_train": int(len(y_tr)), "n_valid": int(len(y_va)),
        "n_train_positive": int((y_tr == 1).sum()),
        "n_valid_positive": int((y_va == 1).sum()),
        "valid_prevalence": float((y_va == 1).mean()),
        "baseline_params": S.BASELINE_PARAMS[job["model"]],
        "threshold_for_descriptive_metrics": S.DECISION_THRESHOLD,
        **met,
        "auprc_lift": float(met["auprc"] / (y_va == 1).mean()),
        "fit_seconds": fit_seconds,
        "total_seconds": time.perf_counter() - t0,
        "environment": environment(),
    }

    tmp = root / f".tmp_{jid}_{uuid.uuid4().hex}"
    tmp.mkdir(parents=True, exist_ok=False)
    try:
        (tmp / "metrics.json").write_text(
            json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
        pd.DataFrame({"job_id": jid, "mol_id": bd.mol_id[va_pos],
                      "y_true": y_va, "y_score": score}).to_csv(
            tmp / "predictions.csv", index=False, encoding="utf-8")
        (tmp / "manifest.json").write_text(json.dumps({
            "job_id": jid, "status": "COMPLETE",
            "run_signature": bd.signature,
            "environment": environment(),
            "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "sha256": {"metrics.json": sha256_file(tmp / "metrics.json"),
                       "predictions.csv": sha256_file(tmp / "predictions.csv")},
        }, indent=2, ensure_ascii=False), encoding="utf-8")
        final = root / jid
        if final.exists():
            shutil.rmtree(final)
        tmp.replace(final)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    return {"job_id": jid, "auprc": met["auprc"],
            "seconds": metrics["total_seconds"]}


# ══════════════════════════════════════════════════════════════════
#  n_jobs 불변성 점검
# ══════════════════════════════════════════════════════════════════

def njobs_check(bd: Bundle, model: str) -> None:
    """같은 fold 를 n_jobs 1 과 -1 로 돌려 AUPRC 가 같은지 본다.

    같으면 워커 안에서 n_jobs=1 로 고정해 전체를 병렬화해도 된다.
    다르면 그 모델은 한 머신에서 고정된 n_jobs 로만 돌린다.
    """
    ep, cid, fold = "NR-ER", "EP029", 1
    X_tr, X_va, y_tr, y_va, _, _ = bd.xy(ep, cid, fold)
    out = {}
    for nj in (1, -1):
        t = time.perf_counter()
        p = M.make_pipeline(model, y_tr, n_jobs=nj).fit(X_tr, y_tr)
        s = p.predict_proba(X_va)[:, 1]
        out[nj] = (M.evaluate(y_va, s)["auprc"], time.perf_counter() - t)
    a1, t1 = out[1]
    a2, t2 = out[-1]
    print(f"{model} · {ep} {cid} fold {fold}")
    print(f"  n_jobs= 1 · AUPRC {a1:.12f} · {t1:6.1f}초")
    print(f"  n_jobs=-1 · AUPRC {a2:.12f} · {t2:6.1f}초")
    print(f"  차이 {abs(a1 - a2):.3e} → "
          + ("동일 · 워커 병렬 가능" if abs(a1 - a2) < 1e-12
             else "다르다 · 이 모델은 n_jobs 를 고정해 한 머신에서만 돌린다"))


# ══════════════════════════════════════════════════════════════════
#  메인
# ══════════════════════════════════════════════════════════════════

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", default=str(ROOT / "bundle"))
    ap.add_argument("--out", default=str(ROOT / "outputs"))
    ap.add_argument("--models", default=",".join(S.MODELS),
                    help="쉼표 구분 · 예 LR,RF,SVM")
    ap.add_argument("--endpoints", default=",".join(S.ENDPOINTS))
    ap.add_argument("--combos", default="", help="쉼표 구분 EP id · 비우면 전부")
    ap.add_argument("--phases", default="", help="쉼표 구분 1~4 · 비우면 전부")
    ap.add_argument("--folds", default="", help="쉼표 구분 1~5 · 점검용 · 비우면 전부")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--njobs", type=int, default=1,
                    help="모델 내부 스레드. 워커 병렬 시 1 로 둔다")
    ap.add_argument("--limit", type=int, default=0, help="앞에서 N 건만")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--njobs-check", action="store_true")
    a = ap.parse_args()

    global _NJOBS
    _NJOBS = a.njobs

    bd = Bundle(a.bundle)                    # 해시 검증은 여기서 한 번
    print(f"번들 OK · signature {bd.signature[:16]}… · "
          f"생성 {bd.built_on.get('host')} / rdkit {bd.built_on.get('rdkit')}")
    over = {k: v for k, v in _THREAD_WAS.items() if v not in (None, "1")}
    print(f"스레드 · 워커 {a.workers} · 모델 n_jobs {a.njobs} · "
          f"BLAS/OMP 1 로 고정"
          + (f" (환경에 있던 {over} 를 덮어썼다)" if over else ""))

    if a.njobs_check:
        for m in a.models.split(","):
            njobs_check(bd, m.strip())
        return

    out = pathlib.Path(a.out)
    job_root = out / "jobs"
    job_root.mkdir(parents=True, exist_ok=True)
    (out / "run_signature.txt").write_text(bd.signature, encoding="utf-8")

    sel_models = tuple(x.strip() for x in a.models.split(",") if x.strip())
    sel_eps = tuple(x.strip() for x in a.endpoints.split(",") if x.strip())
    for m in sel_models:
        assert m in S.MODELS, f"모르는 모델 · {m}"
    for e in sel_eps:
        assert e in bd.endpoints, f"모르는 엔드포인트 · {e}"

    jobs = R.jobs(bd.registry, models=sel_models, endpoints=sel_eps)
    jobs = jobs.merge(bd.registry[["endpoint_combination_id",
                                   "overall_combination_id"]],
                      on="endpoint_combination_id", how="left")
    if a.combos:
        keep = {x.strip() for x in a.combos.split(",")}
        jobs = jobs[jobs.endpoint_combination_id.isin(keep)]
    if a.phases:
        keep = {int(x) for x in a.phases.split(",")}
        jobs = jobs[jobs.phase.isin(keep)]
    if a.folds:
        keep = {int(x) for x in a.folds.split(",")}
        jobs = jobs[jobs.fold.isin(keep)]

    print(f"\n대상 job {len(jobs):,}건 · 모델 {sel_models} · "
          f"엔드포인트 {len(sel_eps)}개")
    print(jobs.groupby("phase").size().rename("건수").to_string())

    todo, foreign, broken = [], [], []
    skipped = 0
    for j in jobs.to_dict("records"):
        st = validate(job_root, j["job_id"], bd.signature)
        if st == "ok":
            skipped += 1
            continue
        if st == "foreign":
            foreign.append(j["job_id"])
            continue
        if st == "broken":
            broken.append(j["job_id"])
            shutil.rmtree(job_root / j["job_id"], ignore_errors=True)
        todo.append(j)

    if foreign:
        p = out / "다른번들_job.txt"
        p.write_text("\n".join(foreign), encoding="utf-8")
        print(f"\n다른 번들의 결과 {len(foreign):,}건이 섞여 있다 · {p}")
        for jid in foreign[:5]:
            print(f"  {jid}")
        raise SystemExit(
            "실행을 멈춘다. 이 job 들은 지금 번들과 다른 조건으로 돈 것이다.\n"
            "어느 번들에서 왔는지 확인한 뒤 옮기거나 지우고 다시 실행한다.")

    if broken:
        print(f"반쪽/손상 {len(broken):,}건을 지우고 다시 돈다")
    if a.limit:
        todo = todo[:a.limit]
    print(f"완료 건너뜀 {skipped:,} · 실행 {len(todo):,}")

    if a.dry_run or not todo:
        return

    t0 = time.perf_counter()
    done = fail = 0
    errors: list[tuple[str, str]] = []

    def report(k: int) -> None:
        el = time.perf_counter() - t0
        rate = el / max(k, 1)
        left = (len(todo) - k) * rate
        print(f"  {k:,}/{len(todo):,} · 경과 {el / 60:6.1f}분 · "
              f"건당 {rate:5.1f}초 · 남은 예상 {left / 3600:5.2f}시간",
              flush=True)

    if a.workers <= 1:
        init_worker(a.bundle, str(job_root), a.njobs)
        for j in todo:
            try:
                run_job(j)
                done += 1
            except Exception as e:                       # noqa: BLE001
                fail += 1
                errors.append((j["job_id"], repr(e)))
            if (done + fail) % 50 == 0:
                report(done + fail)
    else:
        with ProcessPoolExecutor(max_workers=a.workers,
                                 initializer=init_worker,
                                 initargs=(a.bundle, str(job_root),
                                           a.njobs)) as ex:
            futs = {ex.submit(run_job, j): j for j in todo}
            for k, f in enumerate(as_completed(futs), 1):
                try:
                    f.result()
                    done += 1
                except Exception as e:                   # noqa: BLE001
                    fail += 1
                    errors.append((futs[f]["job_id"], repr(e)))
                if k % 50 == 0 or k == len(todo):
                    report(k)

    el = time.perf_counter() - t0
    print(f"\n완료 {done:,} · 실패 {fail} · 소요 {el / 3600:.2f}시간")
    if errors:
        p = out / f"errors_{time.strftime('%Y%m%d_%H%M%S')}.txt"
        p.write_text("\n".join(f"{a_}\t{b_}" for a_, b_ in errors),
                     encoding="utf-8")
        print(f"실패 목록 · {p}")
        for jid, msg in errors[:5]:
            print(f"  {jid} · {msg[:160]}")


if __name__ == "__main__":
    main()
