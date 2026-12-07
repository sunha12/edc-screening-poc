"""svm 119조합을 조각내 돌린다. 조각 하나가 프로세스 하나다.

**`SVC` 는 `n_jobs` 가 없다 — 애초에 단일 스레드다.** 그래서 모델 안에서는
병렬화가 안 되고, 조합을 나눠 프로세스를 여럿 띄우는 것이 유일한 방법이다.
게다가 `probability=True` 라 내부에서 Platt 보정 5-fold 를 더 돌아 가장 느리다.

조각은 **돌아가며**(i % n == k) 나눈다. 앞에서 뭉텅이로 자르면 차원이 큰 조합이
한 프로세스에 몰려 조각마다 끝나는 시각이 크게 어긋난다.

사용 (세 개를 동시에 띄운다)
  python code/run_svm.py --slice 0/3
  python code/run_svm.py --slice 1/3
  python code/run_svm.py --slice 2/3

  python code/run_svm.py --slice 0/3 --limit 3     조각 하나만 시험

태그가 조각마다 달라(`svm_s0of3` 등) 서로 파일을 겹쳐 쓰지 않는다.
OOF 파일명도 조합별이라 겹치지 않는다. 중단되면 같은 명령을 다시 실행하면 된다.
"""
from __future__ import annotations

import os

#: BLAS 스레드. numpy 를 들이기 **전에** 정해야 먹는다.
#: 조각 셋이 동시에 도니 각자 1개로 묶어야 서로 코어를 빼앗지 않는다.
_T = os.environ.get("CAP_THREADS", "1")
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, _T)

import argparse  # noqa: E402

import runner  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description="svm × 조합 격자 · 조각 실행")
    ap.add_argument("--slice", required=True, metavar="k/n",
                    help="조합을 n 등분해 k 번째만 (k 는 0 부터)")
    ap.add_argument("--tag", help="기본값 svm_s{k}of{n}")
    ap.add_argument("--no-resume", action="store_true", help="로그를 무시하고 전부 다시")
    ap.add_argument("--limit", type=int, help="앞에서 이만큼만 (시험용)")
    ap.add_argument("--cv", default="scaffold", choices=("scaffold", "random"),
                    help="'scaffold'(기본) 또는 'random'")
    ap.add_argument("--subset", help="featureset.SUBSETS 이름 (예 축소53). 비우면 119조합 전부")
    a = ap.parse_args()

    k, n = (int(x) for x in a.slice.split("/"))
    suffix = "" if a.cv == "scaffold" else f"_{a.cv}"
    if a.subset:
        suffix += f"_{a.subset}"
    tag = a.tag or f"svm{suffix}_s{k}of{n}"
    runner.execute(tag, ["svm"], n_jobs=1, slice_spec=a.slice,
                   scheme=a.cv, subset=a.subset, oof_subdir="oof" + suffix,
                   resume=not a.no_resume, limit=a.limit)


if __name__ == "__main__":
    main()
