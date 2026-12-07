"""튜닝 결과 → 엑셀 + 파라미터별 영향. (v1·v2 후보 전부)

읽는 방법은 `docs/하이퍼파라미터_튜닝_가이드.md` §7 에 미리 적어 둔 대로다.
  ① 각 분할에서 각자 최고 칸   ② 가이드 칸 대비 개선
  ③ 두 분할이 같은 칸을 고르나  ④ fold 흔들림

파라미터별 영향은 **묶음 안에서** 본다. (모델, 조합, 분할) 마다 수준이 다르므로
그대로 평균 내면 조합 차이가 섞인다. 그래서 각 묶음의 평균을 빼고 더한다.

출력 · outputs/보고서/튜닝결과.xlsx  (시트 4장)
사용 · python code/analyze_tune.py
"""
from __future__ import annotations

import re

import pandas as pd
from openpyxl.formatting.rule import ColorScaleRule
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

import common as C
import hyperparams as HP
import select_candidates as S

METRIC = "oof_AUPRC"
HEAD = PatternFill("solid", fgColor="1F3864")
BEST = PatternFill("solid", fgColor="E8F3EC")
GUIDE = PatternFill("solid", fgColor="FDF2E3")
MODELS = ["lr", "rf", "xgb", "svm"]


def load() -> pd.DataFrame:
    """**지금 후보의 칸만** 읽는다.

    **v1(1-SE)·v2(부트스트랩) 두 기준의 후보를 모두** 담는다 — 합집합 12쌍.
    기준을 바꾸며 돌린 것을 한 표에서 비교할 수 있어야 한다. `기준` 열에
    v1 / v2 / v1+v2 로 표시한다.
    설정 문자열에서 `n_jobs` 는 뺀다 — 옛 기록에는 있고 새 기록에는 없어서
    안 빼면 같은 칸이 둘로 세어진다.
    """
    fs = sorted(C.LOG.glob("tune_*_cells.csv"))
    if not fs:
        raise SystemExit("tune_*_cells.csv 가 없다")
    d = pd.concat([pd.read_csv(f, encoding="utf-8-sig") for f in fs],
                  ignore_index=True)
    d["설정"] = d.설정.apply(
        lambda s: " · ".join(x for x in str(s).split(" · ")
                             if not x.startswith("n_jobs")))
    # 후보 정의는 select_candidates.tuned() 한 곳에만 있다
    cand = S.tuned(S.load())
    기준 = {(r.model, r.combo): r.기준 for _, r in cand.iterrows()}
    d = d[[(r.model, r.combo) in 기준 for _, r in d.iterrows()]].copy()
    d = d.drop_duplicates(["cv", "model", "combo", "설정"])
    d["기준"] = [기준[(r.model, r.combo)] for _, r in d.iterrows()]
    want = set(기준)
    n_want = sum(len(HP.cells(mo)) for mo, _ in want) * 2
    if len(d) != n_want:
        print(f"  ! 칸이 {len(d)}개다 (기대 {n_want}) — 덜 돈 칸이 있는지 확인할 것")
    dup = d.duplicated(["cv", "model", "combo", "칸"]).sum()
    if dup:
        print(f"  ! 칸 번호 중복 {dup}건 (격자를 바꾼 뒤 기록) — 설정으로 구분함")
    # 설정 문자열에서 탐색 파라미터만 열로 푼다
    for m in MODELS:
        for k in HP.SEARCH[m]:
            if k not in d.columns:
                d[k] = None
    for i, r in d.iterrows():
        for kv in str(r["설정"]).split(" · "):
            k, _, v = kv.partition("=")
            if k in HP.SEARCH[r["model"]]:
                d.at[i, k] = v
    print(f"cells {len(d)}행 · {len(fs)}파일 · 분할 {sorted(d.cv.unique())}")
    return d


def best_table(d: pd.DataFrame) -> pd.DataFrame:
    """① ② ③ ④ · 후보 8개 × 분할 2 = 16행."""
    rows = []
    for (m, c), g in d.groupby(["model", "combo"], sort=False):
        r = {"모델": m, "조합": c, "차원": int(g.명목차원.iloc[0])}
        for cv in ("random", "scaffold"):
            s = g[g.cv == cv]
            base = s[s.가이드칸].iloc[0]
            top = s.loc[s[METRIC].idxmax()]
            p = "R" if cv == "random" else "S"
            r |= {f"{p} 최고칸": int(top.칸), f"{p} AUPRC": top[METRIC],
                  f"{p} 가이드": base[METRIC],
                  f"{p} 개선": top[METRIC] - base[METRIC],
                  f"{p} 흔들림": top.AUPRC_sd,
                  f"{p} 격자폭": s[METRIC].max() - s[METRIC].min(),
                  f"{p} 설정": top.설정}
        r["같은 칸"] = "○" if r["R 최고칸"] == r["S 최고칸"] else "✗"
        rows.append(r)
    cols = ["모델", "조합", "차원", "같은 칸",
            "R 최고칸", "R AUPRC", "R 가이드", "R 개선", "R 흔들림", "R 격자폭",
            "S 최고칸", "S AUPRC", "S 가이드", "S 개선", "S 흔들림", "S 격자폭",
            "R 설정", "S 설정"]
    return pd.DataFrame(rows)[cols]


def marginal(d: pd.DataFrame) -> pd.DataFrame:
    """파라미터 값마다 **묶음 평균 대비** 얼마나 좋은가.

    묶음 = (모델, 조합, 분할). 묶음마다 수준이 달라 그대로 평균 내면 조합 차이가
    섞인다. 묶음 평균을 뺀 값을 모아 평균한다 — 블록 기여를 볼 때 쓴 방법과 같다.
    """
    d = d.copy()
    d["Δ"] = d[METRIC] - d.groupby(["model", "combo", "cv"])[METRIC].transform("mean")
    rows = []
    for m in MODELS:
        dm = d[d.model == m]
        for k in HP.SEARCH[m]:
            sub = dm[dm[k].notna()]
            if sub.empty:
                continue
            g = sub.groupby(k)["Δ"].agg(["mean", "size"])
            # 값 순서는 격자에 적은 순서대로
            order = [str(v) for v in HP.SEARCH[m][k]]
            g = g.reindex([v for v in order if v in g.index])
            spread = g["mean"].max() - g["mean"].min()
            for v, row in g.iterrows():
                rows.append({"모델": m, "파라미터": k, "값": v,
                             "묶음평균 대비": row["mean"], "칸 수": int(row["size"]),
                             "이 파라미터의 폭": spread,
                             "1위": "★" if v == g["mean"].idxmax() else ""})
    return pd.DataFrame(rows)


def width_table(mg: pd.DataFrame) -> pd.DataFrame:
    """어느 파라미터가 성능을 가르는가 — 폭 내림차순."""
    w = (mg.groupby(["모델", "파라미터"])
           .agg(폭=("이 파라미터의 폭", "first"),
                최고값=("값", lambda s: s[mg.loc[s.index, "1위"] == "★"].iloc[0]))
           .reset_index().sort_values(["모델", "폭"], ascending=[True, False]))
    return w


def style(ws, df, dec: dict, hi: dict | None = None):
    for i, name in enumerate(df.columns, 1):
        c = ws.cell(1, i)
        c.fill, c.font = HEAD, Font(color="FFFFFF", bold=True)
        c.alignment = Alignment(horizontal="center", vertical="center",
                                wrap_text=True)
        ws.column_dimensions[get_column_letter(i)].width = max(
            9, min(26, len(str(name)) + 4))
    ws.row_dimensions[1].height = 30
    for name, n in dec.items():
        if name not in df.columns:
            continue
        i = list(df.columns).index(name) + 1
        for r in range(2, len(df) + 2):
            ws.cell(r, i).number_format = "0." + "0" * n
    for name, fill in (hi or {}).items():
        if name not in df.columns:
            continue
        i = list(df.columns).index(name) + 1
        for r in range(2, len(df) + 2):
            if ws.cell(r, i).value:
                ws.cell(r, i).fill = fill
    ws.auto_filter.ref = ws.dimensions
    ws.freeze_panes = "C2"


if __name__ == "__main__":
    d = load()
    bt, mg = best_table(d), marginal(d)
    wt = width_table(mg)

    full = d.sort_values(["model", "combo", "cv", METRIC],
                         ascending=[True, True, True, False])
    full = full[["cv", "model", "combo", "명목차원", "칸", "가이드칸", "설정",
                 METRIC, "AUPRC_mean", "AUPRC_sd", "oof_AUROC", "oof_Recall",
                 "seconds"]].rename(columns={
        "cv": "분할", "model": "모델", "combo": "조합", "명목차원": "차원",
        METRIC: "AUPRC", "AUPRC_mean": "fold평균", "AUPRC_sd": "흔들림",
        "oof_AUROC": "AUROC", "oof_Recall": "Recall", "seconds": "초"})
    full["가이드칸"] = full["가이드칸"].map({True: "○", False: ""})

    C.REPORT.mkdir(parents=True, exist_ok=True)
    out = C.REPORT / "튜닝결과.xlsx"
    d4 = {c: 4 for c in ("R AUPRC", "R 가이드", "R 개선", "R 흔들림", "R 격자폭",
                         "S AUPRC", "S 가이드", "S 개선", "S 흔들림", "S 격자폭",
                         "AUPRC", "fold평균", "흔들림", "AUROC", "Recall",
                         "묶음평균 대비", "이 파라미터의 폭", "폭")}
    d4["초"] = 0
    with pd.ExcelWriter(out, engine="openpyxl") as w:
        for nm, df_ in (("후보별 최고", bt), ("파라미터 영향", mg),
                        ("어느 파라미터가 가르나", wt), (f"전체 {len(full)}칸", full)):
            df_.to_excel(w, sheet_name=nm, index=False)
            style(w.sheets[nm], df_, d4,
                  {"같은 칸": BEST, "1위": BEST, "가이드칸": GUIDE})
        ws = w.sheets[f"전체 {len(full)}칸"]
        i = get_column_letter(list(full.columns).index("AUPRC") + 1)
        ws.conditional_formatting.add(
            f"{i}2:{i}{len(full)+1}",
            ColorScaleRule(start_type="min", start_color="FFFFFF",
                           end_type="max", end_color="7FB77E"))
    print(f"\n{out}")
    print(f"  후보별 최고 {len(bt)}행 · 파라미터 영향 {len(mg)}행 · "
          f"어느 파라미터가 가르나 {len(wt)}행 · 전체 {len(full)}행\n")

    print("━━━ 어느 파라미터가 성능을 가르는가 (묶음평균 대비 폭)")
    print(wt.round(4).to_string(index=False))
    print("\n━━━ 파라미터 값별 (묶음평균 대비 · ★ 가 1위)")
    for m in MODELS:
        print(f"\n[{m}]")
        print(mg[mg.모델 == m][["파라미터", "값", "묶음평균 대비", "칸 수", "1위"]]
              .round(4).to_string(index=False))
