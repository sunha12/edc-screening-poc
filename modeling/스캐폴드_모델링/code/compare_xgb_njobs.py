"""xgb 를 n_jobs=5 와 n_jobs=-1 로 돌린 결과가 얼마나 다른지 잰다.

왜 재는가 · 가이드는 xgb 에 `n_jobs=-1` 을 적어 뒀다. 본 실행은 4 프로세스를
           동시에 돌리려고 `n_jobs=5` 를 썼다. **xgboost 는 스레드 수가 바뀌면
           부동소수점 합산 순서가 바뀌어 결과가 미세하게 달라질 수 있다.**
           rf 는 예측 누적을 단일 스레드로 고정해 n_jobs 와 무관해졌고,
           lr·svm 은 애초에 n_jobs 인자가 없다. **xgb 하나만 남은 문제다.**

비교 대상
  n_jobs=5   outputs/lrrfxgb_results.csv 의 xgb 행 · outputs/oof/xgb__*.parquet
  n_jobs=-1  outputs/xgb_njall_results.csv        · outputs/oof/xgb-njall__*.parquet

판정 기준 (둘 중 하나라도 걸리면 '유의미한 차이')
  ① pooled AUPRC 최대 차이 >= 0.001
     근거 · Phase 1 에서 선정 판단이 갈린 차이가 0.001 수준이었다. 그보다 작으면
            조합 순위를 바꿀 수 없다.
  ② pooled AUPRC 상위 10개 조합의 **구성이 달라짐**
     근거 · 숫자가 조금 달라도 순위가 그대로면 결론이 바뀌지 않는다.

사용 · python code/compare_xgb_njobs.py
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

import common as C

A_TAG, B_TAG = "lrrfxgb", "xgb_njall"
A_OOF, B_OOF = "xgb", "xgb-njall"
EPS_AUPRC = 0.001
TOP_N = 10


def load_side(tag: str, model: str | None = None) -> pd.DataFrame:
    path = C.LOG / f"{tag}_results.csv"
    if not path.exists():
        sys.exit(f"없는 파일 · {path.name} — 해당 실행이 끝나지 않았다")
    df = pd.read_csv(path)
    if model:
        df = df[df["model"] == model]
    return df.set_index("combo").sort_index()


def main() -> None:
    a = load_side(A_TAG, "xgb")
    b = load_side(B_TAG, "xgb")
    both = sorted(set(a.index) & set(b.index))
    print(f"n_jobs=5 {len(a)}조합 · n_jobs=-1 {len(b)}조합 · 공통 {len(both)}조합")
    if len(both) < 119:
        print(f"  주의 · 119개가 아니다. 한쪽이 덜 끝났을 수 있다.")
    if not both:
        sys.exit("공통 조합이 없다")
    a, b = a.loc[both], b.loc[both]

    # ── ① 지표 차이 ────────────────────────────────────────────────
    print()
    print("── pooled OOF 지표 차이 (n_jobs=-1 − n_jobs=5) ──")
    rows = []
    for col in ("oof_AUPRC", "oof_AUROC", "oof_F1"):
        d = (b[col] - a[col]).abs()
        rows.append({"지표": col, "최대차": d.max(), "중앙차": d.median(),
                     "0 아닌 조합": int((d > 0).sum()),
                     "최대차 조합": d.idxmax()})
    print(pd.DataFrame(rows).to_string(index=False,
                                       float_format=lambda x: f"{x:.3e}"))

    dA = (b["oof_AUPRC"] - a["oof_AUPRC"]).abs()

    # ── ② 예측값 자체의 차이 ───────────────────────────────────────
    print()
    print("── OOF 예측 확률 p 의 차이 ──")
    worst, mx = None, 0.0
    miss = 0
    for cid in both:
        pa = C.PRED / "oof" / f"{A_OOF}__{cid}.parquet"
        pb = C.PRED / "oof" / f"{B_OOF}__{cid}.parquet"
        if not (pa.exists() and pb.exists()):
            miss += 1
            continue
        x = pd.read_parquet(pa).sort_values(C.KEY)
        y = pd.read_parquet(pb).sort_values(C.KEY)
        assert (x[C.KEY].to_numpy() == y[C.KEY].to_numpy()).all(), f"분자 명단이 다르다 · {cid}"
        assert (x["fold"].to_numpy() == y["fold"].to_numpy()).all(), f"fold 배정이 다르다 · {cid}"
        d = float(np.abs(x["p"].to_numpy() - y["p"].to_numpy()).max())
        if d > mx:
            mx, worst = d, cid
    print(f"  p 최대 차이 {mx:.3e}   (조합 {worst})")
    if miss:
        print(f"  주의 · OOF 파일이 없는 조합 {miss}개")

    # ── ③ 순위 ────────────────────────────────────────────────────
    print()
    print("── pooled AUPRC 순위 ──")
    ra = a["oof_AUPRC"].rank(ascending=False)
    rb = b["oof_AUPRC"].rank(ascending=False)
    topa = list(a["oof_AUPRC"].sort_values(ascending=False).head(TOP_N).index)
    topb = list(b["oof_AUPRC"].sort_values(ascending=False).head(TOP_N).index)
    same_set = set(topa) == set(topb)
    print(f"  스피어만 상관 {ra.corr(rb, method='spearman'):.6f}")
    print(f"  순위가 바뀐 조합 {int((ra != rb).sum())}개 · "
          f"최대 순위 이동 {int((ra - rb).abs().max())}계단")
    print(f"  상위 {TOP_N} 구성 {'동일' if same_set else '다름'}"
          + ("" if same_set else f" · 빠짐 {set(topa)-set(topb)} · 추가 {set(topb)-set(topa)}"))
    print(f"  1위  n_jobs=5 {topa[0]} ({a.loc[topa[0],'oof_AUPRC']:.6f})")
    print(f"       n_jobs=-1 {topb[0]} ({b.loc[topb[0],'oof_AUPRC']:.6f})")

    # ── ④ 시간 ────────────────────────────────────────────────────
    print()
    print(f"── 소요 ── n_jobs=5 {a['seconds'].sum()/3600:.2f}시간 · "
          f"n_jobs=-1 {b['seconds'].sum()/3600:.2f}시간")

    # ── 판정 ──────────────────────────────────────────────────────
    big = bool(dA.max() >= EPS_AUPRC) or not same_set
    print()
    print("══ 판정 ══")
    print(f"  ① AUPRC 최대차 {dA.max():.3e} {'>=' if dA.max() >= EPS_AUPRC else '<'} "
          f"기준 {EPS_AUPRC}")
    print(f"  ② 상위 {TOP_N} 구성 {'달라짐' if not same_set else '그대로'}")
    print()
    if big:
        print("  → 유의미한 차이. **n_jobs=-1 (xgb_njall) 결과를 쓴다.**")
        print("     가이드가 적은 설정이기도 하다.")
    else:
        print("  → 차이가 판정 기준 아래다. n_jobs=5 결과를 그대로 쓴다.")
        print("     xgb_njall 은 이 확인 자체의 근거로 남긴다.")
    out = C.MID / "xgb_njobs_비교.csv"
    cmp = pd.DataFrame({
        "n_jobs5_AUPRC": a["oof_AUPRC"], "n_jobsAll_AUPRC": b["oof_AUPRC"],
        "차이": b["oof_AUPRC"] - a["oof_AUPRC"],
        "n_jobs5_순위": ra.astype(int), "n_jobsAll_순위": rb.astype(int),
    }).sort_values("n_jobsAll_AUPRC", ascending=False)
    cmp.to_csv(out, encoding="utf-8-sig")
    print(f"\n  표 저장 · {out.name}")


if __name__ == "__main__":
    main()
