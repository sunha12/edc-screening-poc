# -*- coding: utf-8 -*-
"""후보 3종 × 5 fold 재실행 — 화합물 단위 예측을 다시 만든다(부트스트랩용)."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
          "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[v] = "1"
import sys, time, pathlib, platform
import pandas as pd
from concurrent.futures import ProcessPoolExecutor, as_completed

ROOT = pathlib.Path(sys.argv[1])
WORKERS = int(sys.argv[2]) if len(sys.argv) > 2 else 3
sys.path.insert(0, str(ROOT / "code"))
import spec as S
import tune as T


def low():
    try:
        import psutil
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    except Exception:
        pass


def init(bundle, jobroot, njobs):
    low()
    T.init_worker(bundle, jobroot, njobs)


def main():
    cfgmap = {m: {S.config_id(i): i for i in range(len(v))}
              for m, v in S.SEARCH_SPACES.items()}
    c = pd.read_csv(ROOT / "outputs/엔드포인트7종_후보3종.csv")
    jobs = []
    for r in c.itertuples(index=False):
        cfg = cfgmap[r.model][r.설정]
        for f in S.FOLDS:
            jobs.append({"job_id": T.job_id(r.endpoint, r.조합, r.model, cfg, f),
                         "endpoint": r.endpoint, "endpoint_combination_id": r.조합,
                         "model": r.model, "config": cfg, "fold": f})
    jobroot = ROOT / "outputs/후보3종_jobs"
    jobroot.mkdir(parents=True, exist_ok=True)
    low()
    print(f"{platform.node()} · job {len(jobs)} · 워커 {WORKERS} · BELOW_NORMAL",
          flush=True)
    t0 = time.perf_counter()
    done = 0
    with ProcessPoolExecutor(WORKERS, initializer=init,
                             initargs=(str(ROOT / "bundle"), str(jobroot), 1)) as ex:
        futs = {ex.submit(T.run_job, j): j for j in jobs}
        for fu in as_completed(futs):
            j = futs[fu]
            try:
                m = fu.result()
                done += 1
                print(f"[{done:3}/{len(jobs)}] {m['job_id']} auprc {m['auprc']:.4f}"
                      f" · {time.perf_counter() - t0:.0f}s", flush=True)
            except Exception as e:
                print(f"!! {j['job_id']} {e!r}", flush=True)
    print(f"끝 · {time.perf_counter() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
