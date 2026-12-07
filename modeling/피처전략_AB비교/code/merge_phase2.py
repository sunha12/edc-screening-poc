"""병렬로 돌린 Phase 2 결과를 합친다.

  phase2_random_*.csv + phase2_scaffold_*.csv  →  phase2_results.csv · phase2_folds.csv

사용 · python code/merge_phase2.py
"""
from __future__ import annotations

import pandas as pd

import common as C

TAGS = ("_random", "_scaffold")


def merge(kind: str) -> pd.DataFrame | None:
    parts = []
    for t in TAGS:
        p = C.OUT / f"phase2{t}_{kind}.csv"
        if p.exists():
            d = pd.read_csv(p, encoding="utf-8-sig")
            parts.append(d)
            print(f"  {p.name:<34}{len(d):>5}행")
    if not parts:
        print(f"  phase2*_{kind}.csv 가 없다")
        return None
    out = pd.concat(parts, ignore_index=True)
    key = "experiment_id" if kind == "results" else None
    if key:
        before = len(out)
        out = out.drop_duplicates(key, keep="last")
        if before != len(out):
            print(f"  중복 {before - len(out)}건 제거")
    dst = C.OUT / f"phase2_{kind}.csv"
    out.to_csv(dst, index=False, encoding="utf-8-sig")
    print(f"  → {dst.name:<32}{len(out):>5}행")
    return out


def main() -> None:
    print("results")
    res = merge("results")
    print("folds")
    merge("folds")

    if res is None:
        return
    print(f"\n조합 × 모델 × CV")
    print(pd.crosstab(res.cv_type, res.strategy, margins=True).to_string())
    miss = 2 * 8 * res.model.nunique() * res.cv_type.nunique() - len(res)
    print(f"\n{'전부 모였다' if miss == 0 else f'빠진 건 {miss}건'}")
    if miss:
        want = {f"{s}{i}_{m}_{c}CV"
                for s in "AB" for i in range(1, 9)
                for m in res.model.unique() for c in res.cv_type.unique()}
        print(f"  {sorted(want - set(res.experiment_id))[:10]}")


if __name__ == "__main__":
    main()
