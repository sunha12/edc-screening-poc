"""lr → rf → xgb 를 119조합씩 순차로 돌린다. 코어 5개를 쓴다.

병렬 배치 (8코어) · 이 스크립트 1개 + run_svm.py 3개 = 4 프로세스
  run_lrrfxgb.py                  코어 5  (rf·xgb 의 n_jobs)
  run_svm.py --slice 0/3 1/3 2/3  코어 각 1  (SVC 는 단일 스레드다)

사용
  python code/run_lrrfxgb.py --selftest          결정성 2회 점검 (본 실행 전)
  python code/run_lrrfxgb.py                     본 실행 · 357건 (3모델 × 119조합)
  python code/run_lrrfxgb.py --limit 6           앞 6건만 시험
  python code/run_lrrfxgb.py --models rf         rf 만 다시

중단되면 그냥 다시 실행하면 된다 — 로그에 있는 조합은 건너뛴다.
"""
from __future__ import annotations

import os

#: BLAS 스레드. numpy 를 들이기 **전에** 정해야 먹는다.
#: lr 이 BLAS 를 쓰므로 n_jobs 와 같은 수로 묶어 다른 프로세스와 다투지 않게 한다.
_T = os.environ.get("CAP_THREADS", "5")
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, _T)

import argparse  # noqa: E402

import runner  # noqa: E402


def _names(tag: str | None, base: str, cv: str, subset: str | None):
    """태그와 OOF 폴더 이름. **방식이 다르면 둘 다 갈라야 한다.**

    OOF 파일명이 `{모델}__{조합}` 이라 폴더를 안 가르면 앞 실행을 덮어쓴다.
    """
    suffix = "" if cv == "scaffold" else f"_{cv}"
    if subset:
        suffix += f"_{subset}"
    return (tag or base + suffix), "oof" + suffix

def main() -> None:
    ap = argparse.ArgumentParser(description="lr·rf·xgb × 조합 격자")
    ap.add_argument("--models", default="lr,rf,xgb", help="쉼표로 구분. 적은 순서로 돈다")
    ap.add_argument("--n-jobs", type=int, default=5, help="rf·xgb 에만 전달")
    ap.add_argument("--tag", help="출력 파일 접두어. 기본은 lrrfxgb[_방식][_부분집합] — **비워 두면 방식마다 자동으로 갈린다**")
    ap.add_argument("--no-resume", action="store_true", help="로그를 무시하고 전부 다시")
    ap.add_argument("--limit", type=int, help="앞에서 이만큼만 (시험용)")
    ap.add_argument("--oof-label", help="OOF 파일명 앞부분. 같은 모델 재실행 시 덮어쓰기 방지")
    ap.add_argument("--selftest", action="store_true", help="같은 값이 두 번 나오는지만 확인")
    ap.add_argument("--cv", default="scaffold", choices=("scaffold", "random"),
                    help="'scaffold'(기본) 또는 'random'")
    ap.add_argument("--subset", help="featureset.SUBSETS 이름 (예 축소53). 비우면 119조합 전부")
    a = ap.parse_args()

    models = [m.strip() for m in a.models.split(",") if m.strip()]
    if a.selftest:
        print(f"결정성 점검 · 모델 {models} · n_jobs={a.n_jobs}")
        ok = runner.selftest(models, a.n_jobs)
        print("→ " + ("모두 완전 일치" if ok else "불일치가 있다 · 본 실행 보류"))
        raise SystemExit(0 if ok else 1)

    tag, oof = _names(a.tag, "lrrfxgb", a.cv, a.subset)
    runner.execute(tag, models, n_jobs=a.n_jobs,
                   scheme=a.cv, subset=a.subset, oof_subdir=oof,
                   resume=not a.no_resume, limit=a.limit,
                   oof_label=a.oof_label)


if __name__ == "__main__":
    main()
