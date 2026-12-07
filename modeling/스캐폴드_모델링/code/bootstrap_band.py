"""동점 구간을 **측정해서** 정한다 — 분자 부트스트랩.

왜 다시 재는가
  처음 쓴 폭은 `1위 − 0.5 × fold 흔들림` 이었다. 그런데 fold 흔들림은
  「fold 마다 문제 난이도가 다르다」를 재는 값이고, 두 조합을 비교할 때는
  **같은 fold·같은 분자**로 둘 다 재므로 그 효과가 상쇄된다.
  실제로 짝지어 재보니 차이의 흔들림이 0.002~0.006 으로, 쓰던 폭(0.013~0.017)의
  1/2~1/7 이었다. **폭이 2~7배 넓었다.**

어떻게 재는가
  조합마다 OOF 예측(분자 단위)이 남아 있다. 분자를 복원추출로 다시 뽑아
  모든 조합의 AUPRC 를 **같은 표본에서** 다시 계산한다. 그러면 조합 사이의
  차이가 짝지어져 fold·표본 효과가 상쇄된다 (paired bootstrap).

  **층화 복원추출**을 쓴다 — 양성·음성을 따로 복원추출해 재표본마다 양성비를
  원본과 같게 유지한다. AUPRC 는 바닥값이 양성비라, 재표본마다 양성비가 흔들리면
  그 흔들림이 추정에 섞인다.

  동점 판정 · `1위 − 이 조합` 의 부트스트랩 분포가 **0을 포함**하면 동점.
             (양측 95% · 즉 1위가 더 낫다고 할 수 없는 조합)

주의 · 1위 자체도 같은 데이터에서 고른 것이라 선택 편향이 있다. 그래서
       「1위가 확실히 낫다」가 아니라 **「이 조합을 1위와 구분할 수 없다」**로만 읽는다.

출력 · outputs/보고서/동점구간_부트스트랩.xlsx
       outputs/동점구간_부트스트랩.csv   (select_candidates 가 읽는다)
사용 · python code/bootstrap_band.py [--n 2000] [--cv random]
"""
from __future__ import annotations

import argparse
import pathlib

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score as ap

import common as C
import runner as R

MODELS = ["lr", "rf", "xgb", "svm"]
ALPHA = 0.05                      # 양측 95%
OOF_DIR = {"random": "oof_random_축소53", "scaffold": "oof"}
OUT_CSV = C.MID / "동점구간_부트스트랩.csv"


def load_oof(cv: str, model: str, combos: list[str]):
    """조합별 OOF 를 한 행렬로. 분자 순서를 맞춰 **짝지어** 쓸 수 있게 한다."""
    d = C.PRED / OOF_DIR[cv]
    first = pd.read_parquet(d / f"{model}__{combos[0]}.parquet") \
        .sort_values(C.KEY).reset_index(drop=True)
    y = first.y.to_numpy()
    rows = []
    for c in combos:
        g = pd.read_parquet(d / f"{model}__{c}.parquet") \
            .sort_values(C.KEY).reset_index(drop=True)
        if not np.array_equal(g[C.KEY].to_numpy(), first[C.KEY].to_numpy()):
            raise SystemExit(f"분자 순서가 다르다 · {model} {c}")
        rows.append(g.p.to_numpy())
    return y, np.vstack(rows)


def band(cv: str, n_boot: int, seed: int = 42) -> pd.DataFrame:
    res = R.load_results(cv)
    rng = np.random.default_rng(seed)
    out = []
    for m in MODELS:
        s = res[res.model == m].sort_values("oof_AUPRC", ascending=False)
        combos = s.combo.tolist()
        y, P = load_oof(cv, m, combos)
        n = len(y)
        obs = np.array([ap(y, p) for p in P])
        top = int(obs.argmax())

        pos = np.flatnonzero(y == 1)
        neg = np.flatnonzero(y == 0)
        boot = np.empty((n_boot, len(combos)))
        for b in range(n_boot):
            # 층화 · 양성과 음성을 각각 같은 수만큼 복원추출한다
            k = np.concatenate([rng.choice(pos, pos.size, replace=True),
                                rng.choice(neg, neg.size, replace=True)])
            yk = y[k]
            boot[b] = [ap(yk, p[k]) for p in P]
        diff = boot[:, [top]] - boot            # 1위 − 각 조합
        lo = np.percentile(diff, 100 * ALPHA / 2, axis=0)
        hi = np.percentile(diff, 100 * (1 - ALPHA / 2), axis=0)
        sd = diff.std(axis=0, ddof=1)

        for i, c in enumerate(combos):
            out.append({
                "cv": cv, "model": m, "combo": c,
                "AUPRC": obs[i], "1위": obs[top],
                "차이": obs[top] - obs[i],
                "차이 흔들림": sd[i], "하한": lo[i], "상한": hi[i],
                "동점": bool(lo[i] <= 0 <= hi[i]),
                "1위조합": combos[top],
            })
        print(f"  {m:4} 1위 {combos[top]:20} {obs[top]:.4f} · "
              f"동점 {sum(1 for i in range(len(combos)) if lo[i] <= 0 <= hi[i])}"
              f"/{len(combos)}", flush=True)
    return pd.DataFrame(out)


if __name__ == "__main__":
    ap_ = argparse.ArgumentParser()
    ap_.add_argument("--n", type=int, default=2000, help="재표본 횟수")
    ap_.add_argument("--cv", default="random", choices=("random", "scaffold"))
    a = ap_.parse_args()

    print(f"층화 분자 부트스트랩 {a.n}회 · {a.cv} · 양측 {int((1-ALPHA)*100)}% · "
          f"양성·음성 각각 복원추출")
    d = band(a.cv, a.n)
    d.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")

    for _d in (C.REPORT, C.MID, C.PRED):
        _d.mkdir(parents=True, exist_ok=True)
    out = C.REPORT / "동점구간_부트스트랩.xlsx"
    summ = (d.groupby("model")
              .agg(조합=("combo", "size"), 동점=("동점", "sum"),
                   **{"1위": ("1위", "max"),
                      "차이 흔들림 중앙": ("차이 흔들림", "median")})
              .reset_index())
    with pd.ExcelWriter(out, engine="openpyxl") as w:
        summ.to_excel(w, sheet_name="요약", index=False)
        d.sort_values(["model", "AUPRC"], ascending=[True, False]) \
         .to_excel(w, sheet_name="조합별", index=False)
        for nm in ("요약", "조합별"):
            ws = w.sheets[nm]
            ws.auto_filter.ref = ws.dimensions
            ws.freeze_panes = "A2"
    print(f"\n{OUT_CSV.name} · {out.name}")
    print(summ.round(4).to_string(index=False))
