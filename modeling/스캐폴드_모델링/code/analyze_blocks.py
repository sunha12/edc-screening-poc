"""블록별 기여 — 119조합 격자를 블록 축으로 접어 읽는다.

A/B 전략 구분을 풀어 격자로 만든 목적이 이것이다. 두 가지로 본다.

  ① 수준별 평균   한 블록의 수준으로 묶은 평균 AUPRC. 폭이 크면 그 블록이 성능을 가른다
  ② 짝 비교       **다른 세 블록이 같은 조합끼리만** 짝지어 차이를 본다.
                  수준별 평균은 다른 블록이 섞여 있어 느슨하다 — 짝 비교가 블록 하나의 효과다

판정은 하지 않는다. scaffold fold SD 가 0.20 수준이라 어떤 차이도 그 안쪽이다.
대신 **짝 차이의 평균과 흔들림, 그리고 개선된 짝의 비율**을 적는다.

출력 · outputs/보고서/scaffold_블록기여.xlsx
사용 · python code/analyze_blocks.py
"""
from __future__ import annotations

import pandas as pd
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

import common as C
import runner as R

METRIC = "oof_AUPRC"
BLOCKS = {"D": "디스크립터", "F": "플래그", "M": "MACCS", "Mor": "모건"}
BASE = {"D": "D0", "F": "F0", "M": "M0", "Mor": "Mor0"}
ORDER = {
    "D": ["D0", "D12", "D185"],
    "F": ["F0", "F7"],
    "M": ["M0", "M150", "M156", "M159"],
    "Mor": ["Mor0", "MorF1024", "MorM1024", "MorM2048", "MorM4096"],
}
MODELS = ["lr", "rf", "xgb", "svm"]
HEAD = PatternFill("solid", fgColor="1F3864")
SUB = PatternFill("solid", fgColor="DCE6F1")


def load(scheme: str = R.SCHEME) -> pd.DataFrame:
    """그 방식의 results 만. 한 폴더에 두 방식이 섞여 있다."""
    df = R.load_results(scheme)
    print(f"{scheme} · {len(df)}행 · 조합 {df.combo.nunique()}개")
    return df


def marginal(df: pd.DataFrame) -> pd.DataFrame:
    """① 수준별 평균. 폭 = 그 블록 안에서 수준 평균의 최대−최소."""
    rows = []
    for blk, name in BLOCKS.items():
        for model in MODELS:
            d = df[df.model == model]
            g = d.groupby(blk)[METRIC].agg(["mean", "size"])
            g = g.reindex([v for v in ORDER[blk] if v in g.index])
            r = {"블록": name, "모델": model,
                 "폭": g["mean"].max() - g["mean"].min()}
            best = g["mean"].idxmax()
            r["1위 수준"] = best
            for lvl in ORDER[blk]:
                r[lvl] = g["mean"].get(lvl)
            r["조합수/수준"] = int(g["size"].min())
            rows.append(r)
    return pd.DataFrame(rows)


def paired(df: pd.DataFrame) -> pd.DataFrame:
    """② 짝 비교. 다른 세 블록이 같은 조합끼리만 비교한다."""
    rows = []
    for blk in BLOCKS:
        others = [b for b in BLOCKS if b != blk]
        for model in MODELS:
            d = df[df.model == model].set_index(others + [blk])[METRIC]
            for lvl in ORDER[blk]:
                if lvl == BASE[blk]:
                    continue
                a = d.xs(BASE[blk], level=blk)
                b = d.xs(lvl, level=blk)
                common = a.index.intersection(b.index)
                diff = (b.loc[common] - a.loc[common]).astype(float)
                rows.append({
                    "블록": BLOCKS[blk], "모델": model,
                    "비교": f"{lvl} − {BASE[blk]}",
                    "짝 수": len(diff),
                    "평균 차이": diff.mean(),
                    "차이 흔들림": diff.std(),
                    "개선된 짝": int((diff > 0).sum()),
                    "개선 비율": (diff > 0).mean(),
                    "최대 개선": diff.max(),
                    "최대 악화": diff.min(),
                })
    return pd.DataFrame(rows)


def paired_steps(df: pd.DataFrame) -> pd.DataFrame:
    """②-보조 · 같은 블록 안 수준끼리 (예 Morgan 1024 → 4096)."""
    rows = []
    for blk in ("M", "Mor"):
        others = [b for b in BLOCKS if b != blk]
        lv = [v for v in ORDER[blk] if v != BASE[blk]]
        for model in MODELS:
            d = df[df.model == model].set_index(others + [blk])[METRIC]
            for i in range(len(lv)):
                for j in range(i + 1, len(lv)):
                    a, b = d.xs(lv[i], level=blk), d.xs(lv[j], level=blk)
                    cm = a.index.intersection(b.index)
                    diff = (b.loc[cm] - a.loc[cm]).astype(float)
                    rows.append({
                        "블록": BLOCKS[blk], "모델": model,
                        "비교": f"{lv[j]} − {lv[i]}",
                        "짝 수": len(diff), "평균 차이": diff.mean(),
                        "차이 흔들림": diff.std(),
                        "개선 비율": (diff > 0).mean(),
                    })
    return pd.DataFrame(rows)


def style(ws, df, dec: dict[str, int]) -> None:
    for i, name in enumerate(df.columns, 1):
        c = ws.cell(1, i)
        c.fill, c.font = HEAD, Font(color="FFFFFF", bold=True)
        c.alignment = Alignment(horizontal="center", vertical="center",
                                wrap_text=True)
        ws.column_dimensions[get_column_letter(i)].width = max(
            9, min(16, len(name) + 3))
    ws.row_dimensions[1].height = 30
    for name, d in dec.items():
        if name not in df.columns:
            continue
        i = list(df.columns).index(name) + 1
        for r in range(2, len(df) + 2):
            ws.cell(r, i).number_format = "0." + "0" * d
    ws.auto_filter.ref = ws.dimensions
    ws.freeze_panes = "C2"


if __name__ == "__main__":
    df = load()
    m, p, s = marginal(df), paired(df), paired_steps(df)

    C.REPORT.mkdir(parents=True, exist_ok=True)
    out = C.REPORT / "scaffold_블록기여.xlsx"
    d4 = {k: 4 for k in ("폭", "평균 차이", "차이 흔들림", "최대 개선",
                         "최대 악화", "D0", "D12", "D185", "F0", "F7",
                         "M0", "M150", "M156", "M159", "Mor0", "MorF1024",
                         "MorM1024", "MorM2048", "MorM4096")}
    d4["개선 비율"] = 2
    with pd.ExcelWriter(out, engine="openpyxl") as w:
        for nm, d in (("수준별 평균", m), ("짝 비교", p), ("수준끼리 비교", s)):
            d.to_excel(w, sheet_name=nm, index=False)
            style(w.sheets[nm], d, d4)
    print(f"{out}\n  수준별 평균 {len(m)}행 · 짝 비교 {len(p)}행 · 수준끼리 {len(s)}행\n")

    print("━━━ ① 수준별 평균 AUPRC · 폭이 크면 그 블록이 성능을 가른다")
    piv = m.pivot(index="블록", columns="모델", values="폭").reindex(
        list(BLOCKS.values()))[MODELS]
    print(piv.round(4).to_string())
    print("\n━━━ ② 짝 비교 · 다른 세 블록이 같은 조합끼리만")
    for blk in BLOCKS.values():
        sub = p[p.블록 == blk]
        print(f"\n[{blk}]")
        print(sub[["모델", "비교", "짝 수", "평균 차이", "차이 흔들림",
                   "개선 비율"]].to_string(index=False))
