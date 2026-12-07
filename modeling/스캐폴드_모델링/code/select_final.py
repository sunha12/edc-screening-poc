"""최종 모델 1개와 임계값 확정. **기준을 돌리기 전에 코드로 못 박는다.**

왜 기준을 먼저 적는가
  지표를 바꾸면 1위가 바뀐다 — AUPRC 는 xgb, MCC 는 rf, F2 는 svm 을 고른다.
  결과를 본 뒤에 지표를 고르면 원하는 모델을 아무거나 1등으로 만들 수 있다.

선정 기준
  1  **random OOF pooled AUPRC 최대**
       순위 품질만 재므로 임계값·확률 보정에 흔들리지 않는다. 후보를 가장 잘
       갈라낸다(6개 설정의 폭 0.077 · F2 는 0.018). scaffold 를 쓰지 않는 이유는
       fold 마다 확률 척도가 달라(예측 평균 0.195~0.467) pooled 값이 fold 신분을
       맞힌 몫만큼 부풀기 때문이다 (eval_test2.fold_contamination).
  2  **동점 판정** · 층화 분자 부트스트랩 2,000회로 `(1위 − 이 칸)` 의 95% 구간이
       0을 포함하면 동점. **조합을 고를 때 쓴 규칙과 같다** (bootstrap_band.py).
  3  **동점이면 2차 기준** 순서대로
       3-1  스레드 수에 결과가 흔들리지 않는 모델 우선
            — xgb 는 n_jobs 값에 따라 결과가 달라진다 (compare_xgb_njobs.py)
       3-2  AUPRC 높은 것
       3-3  격자에서 탐색한 파라미터가 적은 것
       3-4  명목 차원 적은 것
     읽으면 「성능으로 못 가리면 재현성, 재현성이 같으면 성능이 가장 높은 것」이다.
     3-3·3-4 는 거기서도 갈리지 않을 때를 위한 예비다.

임계값
  선정된 모델의 random OOF 에서 **F-beta 최대**. F-beta 는 「어디서 자를까」를
  정하려고 만든 지표이고, beta 가 놓침(FN)과 오탐(FP)의 교환비를 정한다.
  `F_beta = (1+b²)·TP / ((1+b²)·TP + b²·FN + FP)`

  **beta = 1 (F1) 로 쓴다** · 2026-10-19 팀 회의에서 정했다.
    F2(beta=2) 최대 지점은 random OOF 에서 51.1% 를 양성으로 판정한다. 켐토피아의
    실험 비용이 건당 억 단위라, 검토 대상을 절반으로 두는 것은 실무에서 성립하지
    않는다. F1 최대 지점은 31.6% 다.
    **이것은 정책 값이지 데이터가 정해 준 값이 아니다** — 켐토피아 의견을 들은 뒤
    다시 본다. 바꾸려면 아래 `BETA` 하나만 고치고 이 파일을 다시 돌리면 된다.
    바뀌는 것은 임계값과 그에 딸린 지표뿐이고, 모델·조합·AUPRC·AUROC 는 그대로다.

출력 · outputs/보고서/최종선정.xlsx
사용 · python code/select_final.py [--boot 2000] [--margin 0.03]
"""
from __future__ import annotations

import argparse
import re

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score as ap

import common as C
import hyperparams as HP

CV = "random"
#: 임계값을 정하는 F-beta 의 beta. **정책 값이다** — 문서부의 근거를 읽을 것.
#:   1 · 놓침과 오탐을 같게 본다 (F1)      ← 채택 · 예측 양성 31.6%
#:   2 · 놓침 1건을 오탐 4건과 같게 본다 (F2) · 예측 양성 51.1%
BETA = 1
#: 결과가 스레드 수에 의존하는 모델. 3-1 에서 뒤로 민다.
THREAD_SENSITIVE = {"xgb"}
#: 모델별 임계값 표의 행 순서
MODELS = ["lr", "rf", "xgb", "svm"]


def cells() -> pd.DataFrame:
    """random OOF 가 저장된 칸 전부. 파일 이름이 (모델, 칸, 조합)을 담고 있다."""
    rows = []
    for f in sorted((C.PRED / f"oof_tune_{CV}").glob("*.parquet")):
        m = re.fullmatch(r"(\w+)-c(\d+)__(.+)", f.stem)
        if not m:
            continue
        d = pd.read_parquet(f)
        y, p = d.y.to_numpy().astype(int), d.p.to_numpy()
        rows.append({"model": m[1], "칸": int(m[2]), "combo": m[3],
                     "AUPRC": ap(y, p), "path": f})
    return pd.DataFrame(rows).sort_values("AUPRC", ascending=False, ignore_index=True)


#: 부트스트랩 결과를 재사용한다 — 2차 기준 순서만 바꿔 다시 볼 때 몇 분을 아낀다.
TIE_CSV = C.MID / "최종_동점판정.csv"


def tie_set(t: pd.DataFrame, margin: float, n_boot: int) -> pd.DataFrame:
    """1위와 **구분되지 않는** 칸. 짝지은 부트스트랩 95% 구간이 0을 포함하면 동점.

    전 칸을 재면 오래 걸리므로 `margin` 안쪽만 검사한다 — 그 밖은 어차피
    구간이 0을 넘지 못한다.
    """
    top = t.iloc[0]
    if TIE_CSV.exists():
        c = pd.read_csv(TIE_CSV, encoding="utf-8-sig")
        if len(c) and abs(c.AUPRC.max() - top.AUPRC) < 1e-9:
            print(f"  ({TIE_CSV.name} 재사용 · {len(c)}칸)")
            return c.merge(t[["model", "칸", "combo", "path"]],
                           on=["model", "칸", "combo"])
    near = t[t.AUPRC >= top.AUPRC - margin].copy()
    y = pd.read_parquet(top.path).y.to_numpy().astype(int)
    P = np.column_stack([pd.read_parquet(r.path).p.to_numpy()
                         for _, r in near.iterrows()])
    rng = np.random.default_rng(C.SEED)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    B = np.empty((n_boot, P.shape[1]))
    for b in range(n_boot):
        k = np.concatenate([rng.choice(pos, pos.size, True),
                            rng.choice(neg, neg.size, True)])
        yb = y[k]
        for j in range(P.shape[1]):
            B[b, j] = ap(yb, P[k, j])
    dif = B[:, [0]] - B
    near["95% 하한"] = np.percentile(dif, 2.5, axis=0)
    near["95% 상한"] = np.percentile(dif, 97.5, axis=0)
    near["동점"] = (near["95% 하한"] <= 0) & (0 <= near["95% 상한"])
    near.drop(columns="path").to_csv(TIE_CSV, index=False, encoding="utf-8-sig")
    return near


def n_tuned(model: str) -> int:
    """격자에서 탐색한 파라미터 개수. 적을수록 「운 좋은 칸」을 고를 위험이 작다."""
    return len(HP.SEARCH[model])


def fbeta_threshold(y: np.ndarray, p: np.ndarray, beta: int = None) -> dict:
    """F-beta 를 최대로 하는 임계값과 그 지점의 지표.

    beta 가 놓침(FN)과 오탐(FP)의 교환비를 정한다 — **정책 값**이다(문서부).
    지표 계산은 `at()` 한 곳에서 한다.
    """
    b2 = (BETA if beta is None else beta) ** 2
    s = np.argsort(-p)
    ys, ps = y[s], p[s]
    tp = np.cumsum(ys)
    k = np.arange(1, len(ys) + 1)
    rec, pre = tp / ys.sum(), tp / k
    fb = (1 + b2) * pre * rec / (b2 * pre + rec + 1e-12)
    return at(y, p, float(ps[int(np.argmax(fb))]))


#: 옛 이름. 부르는 곳이 남아 있을 수 있어 남겨 둔다.
f2_threshold = fbeta_threshold


def at(y: np.ndarray, p: np.ndarray, t: float) -> dict:
    """임계값 하나에서의 지표 전부."""
    pr = p >= t
    tp = int((pr & (y == 1)).sum()); fp = int((pr & (y == 0)).sum())
    fn = int((~pr & (y == 1)).sum()); tn = int((~pr & (y == 0)).sum())
    rec = tp / (tp + fn); pre = tp / (tp + fp) if tp + fp else 0.0
    spec = tn / (tn + fp)
    f1 = 2 * pre * rec / (pre + rec) if pre + rec else 0.0
    f2 = 5 * pre * rec / (4 * pre + rec) if pre + rec else 0.0
    mcc = ((tp * tn - fp * fn)
           / np.sqrt(float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))))
    return {"임계값": t, "예측 양성": int(pr.sum()), "예측 양성 비율": pr.mean(),
            "Recall": rec, "Precision": pre, "Specificity": spec,
            "F1": f1, "F2": f2, "MCC": float(mcc),
            "Balanced Acc": (rec + spec) / 2,
            "TP": tp, "FP": fp, "FN": fn, "TN": tn}


def sensitivity(y: np.ndarray, p: np.ndarray) -> pd.DataFrame:
    """임계값을 달리하면 무엇이 달라지나 — 고른 지점이 어디쯤인지 보이게.

    임계값은 통계가 아니라 **양성 판정을 몇 건까지 감당할 수 있느냐**가
    정하는 값이다. 그래서 고른 하나만
    적지 않고 주변을 같이 적는다.
    """
    s = np.argsort(-p)
    ys, ps = y[s], p[s]
    tp = np.cumsum(ys); k = np.arange(1, len(ys) + 1)
    rec, pre = tp / ys.sum(), tp / k

    def thr_recall(tgt):
        return float(ps[min(int(np.searchsorted(rec, tgt)), len(ps) - 1)])

    f1 = 2 * pre * rec / (pre + rec + 1e-12)
    f2 = 5 * pre * rec / (4 * pre + rec + 1e-12)
    mark = {1: "F1", 2: "F2"}.get(BETA, f"F{BETA}")
    picks = [("기본 0.5", 0.5),
             (f"F1 최대{'  ← 채택' if BETA == 1 else ''}",
              float(ps[int(np.argmax(f1))])),
             (f"F2 최대{'  ← 채택' if BETA == 2 else ''}",
              float(ps[int(np.argmax(f2))]))]
    picks += [(f"Recall {t:.2f}", thr_recall(t)) for t in (.80, .85, .90, .95)]
    rows = []
    for nm, t in picks:
        rows.append({"지점": nm, **at(y, p, t)})
    return pd.DataFrame(rows)


def fold_profile(win) -> pd.DataFrame:
    """**채택한 칸**의 fold 별 내역. 두 분할 다.

    왜 채택한 칸으로 재는가 · 임계값을 잡는 당사자가 이 칸이다. 다른 칸(xgb 칸14)의
    fold SD 를 인용하면 「이 임계값이 왜 random 에서 나왔나」의 근거가 어긋난다.
    """
    rows = []
    for cv in ("random", "scaffold"):
        f = (C.PRED / f"oof_tune_{cv}"
             / f"{win.model}-c{int(win['칸']):02d}__{win.combo}.parquet")
        if not f.exists():
            continue
        d = pd.read_parquet(f)
        for k, g in d.groupby("fold"):
            rows.append({"분할": cv, "fold": int(k), "n": len(g),
                         "양성비": g.y.mean() * 100,
                         "예측 평균": g.p.mean(),
                         "fold AUPRC": ap(g.y, g.p)})
    t = pd.DataFrame(rows)
    sd = (t.groupby("분할")["fold AUPRC"].std(ddof=1)
           .rename("fold SD").reset_index())
    return t.merge(sd, on="분할")


def funnel(n_all: int, n_near: int, n_tie: int, n_keep: int,
           top, win) -> pd.DataFrame:
    """선정 깔때기 — 몇 칸에서 시작해 어떻게 하나로 줄었나. 3장이 이걸 그린다."""
    return pd.DataFrame([
        {"단계": "1", "무엇을 했나":
            f"random OOF AUPRC 최대 · 1위는 {top.model} 칸{int(top.칸)} "
            f"({top.AUPRC:.4f})", "남는 칸": n_all},
        {"단계": "2", "무엇을 했나":
            "층화 분자 부트스트랩 · (1위 − 이 칸) 95% 구간이 0을 품으면 동점",
            "남는 칸": n_tie},
        {"단계": "3-1", "무엇을 했나":
            "스레드 수에 결과가 흔들리는 모델을 뒤로 — xgb 는 n_jobs 에 따라 달라진다",
            "남는 칸": n_keep},
        {"단계": "3-2", "무엇을 했나":
            f"남은 것 중 AUPRC 최대 → {win.model} 칸{int(win['칸'])} "
            f"({win.AUPRC:.4f})", "남는 칸": 1},
    ])


def per_model_thresholds(t: pd.DataFrame) -> pd.DataFrame:
    """**모델 4종 각각**의 최고 칸에 임계값을 따로 잡는다.

    왜 채택한 하나만 보지 않는가 · 확률 척도가 모델마다 달라 임계값을 옮겨 쓸 수
    없다. 나중에 다른 모델로 가야 할 때 이 표가 없으면 다시 계산해야 한다.
    **선정에 쓰는 표가 아니다** — 선정은 이미 random OOF AUPRC 로 끝났다.
    F2 로 줄 세우면 순위가 달라지므로(svm 이 올라온다) 참고용임을 명시한다.
    """
    rows = []
    for mo in MODELS:
        g = t[t.model == mo]
        if g.empty:
            continue
        r = g.loc[g.AUPRC.idxmax()]
        d = pd.read_parquet(r.path)
        y, p = d.y.to_numpy().astype(int), d.p.to_numpy()
        rows.append({"모델": mo, "칸": int(r["칸"]), "조합": r.combo,
                     "AUPRC": r.AUPRC, **fbeta_threshold(y, p)})
    out = pd.DataFrame(rows)
    return out[["모델", "칸", "조합", "AUPRC", "임계값", "Recall", "Precision",
                "F2", "F1", "MCC", "예측 양성 비율", "FN"]]


def main(n_boot: int, margin: float) -> None:
    t = cells()
    print(f"{CV} OOF 칸 {len(t)}개 · 1위 {t.iloc[0].model} 칸{t.iloc[0].칸} "
          f"{t.iloc[0].combo} {t.iloc[0].AUPRC:.4f}")

    near = tie_set(t, margin, n_boot)
    tied = near[near.동점].copy()
    print(f"\n━━━ 기준 2 · 1위와 구분되지 않는 칸 {len(tied)}개 "
          f"(검사 범위 1위−{margin})")

    import featureset as F
    dims = {s["id"]: F.nominal_dim(s) for s in F.enumerate_combos()}
    tied["차원"] = tied.combo.map(dims)
    tied["스레드 의존"] = tied.model.isin(THREAD_SENSITIVE)
    tied["탐색 파라미터"] = tied.model.map(n_tuned)
    tied = tied.sort_values(["스레드 의존", "AUPRC", "탐색 파라미터", "차원"],
                            ascending=[True, False, True, True],
                            ignore_index=True)
    show = tied[["model", "칸", "combo", "차원", "AUPRC", "95% 하한", "95% 상한",
                 "스레드 의존", "탐색 파라미터"]]
    print(show.head(15).round(4).to_string(index=False))
    if len(show) > 15:
        print(f"  … 외 {len(show)-15}개")

    win = tied.iloc[0]
    print(f"\n━━━ 기준 3 적용 → 최종 모델")
    print(f"  {win.model} · {win.combo} · 칸{win['칸']} · {int(win.차원):,}차원 "
          f"· AUPRC {win.AUPRC:.4f}")
    params = next(c["params"] for c in HP.cells(win.model) if c["no"] == win["칸"])
    print("  " + " · ".join(f"{k}={v}" for k, v in params.items()
                            if k not in ("random_state", "eval_metric", "n_jobs")))

    d = pd.read_parquet(win.path)
    y, p = d.y.to_numpy().astype(int), d.p.to_numpy()
    th = fbeta_threshold(y, p)
    print(f"\n━━━ 임계값 · F{BETA} 최대")
    for k, v in th.items():
        print(f"  {k:14}{v:,.4f}" if isinstance(v, float) else f"  {k:14}{v:,}")

    sens = sensitivity(y, p)
    print("\n━━━ 임계값을 달리하면")
    print(sens[["지점", "임계값", "예측 양성 비율", "Recall", "Precision",
                "F1", "F2", "MCC", "FN"]].round(4).to_string(index=False))

    for _d in (C.REPORT, C.MID, C.PRED):
        _d.mkdir(parents=True, exist_ok=True)
    out = C.REPORT / "최종선정.xlsx"
    n_keep = int((~tied["스레드 의존"]).sum())
    fun = funnel(len(t), len(near), len(tied), n_keep, t.iloc[0], win)
    prof = fold_profile(win)
    pmt = per_model_thresholds(t)
    final = pd.DataFrame([{
        "모델": win.model, "조합": win.combo, "칸": int(win["칸"]),
        "차원": int(win.차원), "AUPRC": win.AUPRC,
        "설정": " · ".join(f"{k}={v}" for k, v in params.items()
                          if k not in ("random_state", "eval_metric", "n_jobs")),
        # 3장 깔때기와 본문이 쓰는 수 — 덱이 손으로 적지 않도록 전부 여기 담는다
        "전체 칸 수": int(len(t)), "검사 칸 수": int(len(near)),
        "동점 칸 수": int(len(tied)), "스레드 비의존 동점": n_keep,
        "동점 AUPRC 폭": float(tied.AUPRC.max() - tied.AUPRC.min()),
        "동점 탐색 파라미터 종류": int(tied["탐색 파라미터"].nunique()),
        "1위 모델": t.iloc[0].model, "1위 칸": int(t.iloc[0].칸),
        "1위 AUPRC": float(t.iloc[0].AUPRC),
        "양성비": float(y.mean()),
        # Precision ÷ 양성비 — 무작위로 같은 수를 뽑았을 때 대비 몇 배인가
        "향상도": float(th["Precision"] / y.mean()),
        "검사 범위": margin, "부트스트랩 횟수": n_boot,
        "임계값 기준": f"F{BETA} 최대",
                     "임계값 자료": f"{CV} OOF {len(y):,}", **th}])
    with pd.ExcelWriter(out, engine="openpyxl") as w:
        final.to_excel(w, sheet_name="최종", index=False)
        fun.to_excel(w, sheet_name="선정 깔때기", index=False)
        sens.to_excel(w, sheet_name="임계값 민감도", index=False)
        prof.to_excel(w, sheet_name="fold 프로필", index=False)
        pmt.to_excel(w, sheet_name="모델별 임계값", index=False)
        near.drop(columns="path").to_excel(w, sheet_name="동점 판정", index=False)
        show.to_excel(w, sheet_name="2차 기준 적용", index=False)
    print("\n━━━ 모델별 임계값 (참고 · 선정에 쓰지 않는다)")
    print(pmt.round(4).to_string(index=False))
    print("\n━━━ 선정 깔때기")
    print(fun.to_string(index=False))
    print(f"\n동점 {len(tied)}칸 · AUPRC 폭 {tied.AUPRC.max()-tied.AUPRC.min():.4f} "
          f"· 탐색 파라미터 종류 {tied['탐색 파라미터'].nunique()} "
          f"· 향상도 {th['Precision']/y.mean():.2f}배")
    print(f"\n{out}")


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--boot", type=int, default=2000)
    a.add_argument("--margin", type=float, default=0.03)
    v = a.parse_args()
    main(v.boot, v.margin)
