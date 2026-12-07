"""scaffold ↔ random 대조 — 같은 53조합을 두 fold 배정으로 돌린 결과.

다른 것은 **fold 배정뿐**이다. 조합·모델 설정·SEED·지표가 모두 같다.
그래서 두 수치의 차이는 「분할 방식이 만든 차이」로 읽을 수 있다.

읽는 순서
  ① 흔들림      fold SD 가 방식에 따라 얼마나 다른가
  ② 수준        pooled OOF 가 얼마나 낮아지는가 (= 일반화 난이도)
  ③ 순위        같은 조합을 고르게 되는가 (Spearman · 모델별 1위)
  ④ 블록 기여   짝 비교의 방향이 뒤집히는가  ← 이게 핵심이다

출력 · outputs/보고서/scaffold_vs_random.xlsx
사용 · python code/compare_cv.py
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
LEVELS = {"D": ["D0", "D12", "D185"], "F": ["F0", "F7"],
          "M": ["M0", "M150", "M156"],
          "Mor": ["Mor0", "MorM2048", "MorF1024"]}
MODELS = ["lr", "rf", "xgb", "svm"]
HEAD = PatternFill("solid", fgColor="1F3864")
FLIP = PatternFill("solid", fgColor="FDECEC")      # 방향이 뒤집힌 칸


def load() -> pd.DataFrame:
    """두 방식을 합치고, **양쪽에 다 있는 조합만** 남긴다."""
    sc = R.load_results("scaffold")
    rn = R.load_results("random")
    both = set(sc.combo) & set(rn.combo)
    sc, rn = sc[sc.combo.isin(both)], rn[rn.combo.isin(both)]
    print(f"scaffold {len(sc)}행 · random {len(rn)}행 · 공통 조합 {len(both)}개")
    keys = ["model", "combo", "D", "F", "M", "Mor", "명목차원"]
    cols = [METRIC, "oof_AUROC", "AUPRC_mean", "AUPRC_sd", "AUROC_mean",
            "AUROC_sd", "oof_Recall", "seconds"]
    m = sc[keys + cols].merge(rn[["model", "combo"] + cols], on=["model", "combo"],
                              suffixes=("_scaf", "_rand"))
    assert len(m) == len(both) * len(MODELS), f"짝이 안 맞는다 · {len(m)}"
    m["pooled 차이"] = m[f"{METRIC}_rand"] - m[f"{METRIC}_scaf"]
    m["AUROC 차이"] = m["oof_AUROC_rand"] - m["oof_AUROC_scaf"]
    m["SD 비"] = m["AUPRC_sd_scaf"] / m["AUPRC_sd_rand"]
    return m


def per_model(m: pd.DataFrame) -> pd.DataFrame:
    """① 흔들림 · ② 수준 · ③ 순위를 모델별로."""
    rows = []
    for mo in MODELS:
        d = m[m.model == mo]
        rows.append({
            "모델": mo, "조합": len(d),
            "fold SD · scaffold": d.AUPRC_sd_scaf.median(),
            "fold SD · random": d.AUPRC_sd_rand.median(),
            "SD 배수": d.AUPRC_sd_scaf.median() / d.AUPRC_sd_rand.median(),
            "pooled · scaffold": d[f"{METRIC}_scaf"].median(),
            "pooled · random": d[f"{METRIC}_rand"].median(),
            "pooled 차이(중앙)": d["pooled 차이"].median(),
            "AUROC 차이(중앙)": d["AUROC 차이"].median(),
            "순위 상관(Spearman)": d[f"{METRIC}_scaf"].corr(
                d[f"{METRIC}_rand"], method="spearman"),
            "1위 일치": ("○" if d.loc[d[f"{METRIC}_scaf"].idxmax(), "combo"]
                      == d.loc[d[f"{METRIC}_rand"].idxmax(), "combo"] else "✗"),
        })
    return pd.DataFrame(rows)


def top1(m: pd.DataFrame) -> pd.DataFrame:
    """③ 모델별 1위 조합을 나란히."""
    rows = []
    for mo in MODELS:
        d = m[m.model == mo]
        a = d.loc[d[f"{METRIC}_scaf"].idxmax()]
        b = d.loc[d[f"{METRIC}_rand"].idxmax()]
        rows.append({"모델": mo,
                     "scaffold 1위": a.combo, "그 값": a[f"{METRIC}_scaf"],
                     "그 조합의 random 값": a[f"{METRIC}_rand"],
                     "random 1위": b.combo, "그 값 ": b[f"{METRIC}_rand"],
                     "그 조합의 scaffold 값": b[f"{METRIC}_scaf"],
                     "일치": "○" if a.combo == b.combo else "✗"})
    return pd.DataFrame(rows)


def paired(m: pd.DataFrame) -> pd.DataFrame:
    """④ 블록 기여 짝 비교를 두 방식에서. 방향이 뒤집히는지가 핵심이다."""
    rows = []
    for blk, name in BLOCKS.items():
        others = [b for b in BLOCKS if b != blk]
        for mo in MODELS:
            d = m[m.model == mo].set_index(others + [blk])
            for lvl in LEVELS[blk]:
                if lvl == BASE[blk]:
                    continue
                r = {"블록": name, "모델": mo, "비교": f"{lvl} − {BASE[blk]}"}
                for who, col in (("scaffold", f"{METRIC}_scaf"),
                                 ("random", f"{METRIC}_rand")):
                    a = d.xs(BASE[blk], level=blk)[col]
                    b = d.xs(lvl, level=blk)[col]
                    cm = a.index.intersection(b.index)
                    diff = (b.loc[cm] - a.loc[cm]).astype(float)
                    r[f"짝 수"] = len(diff)
                    r[f"평균 차이 · {who}"] = diff.mean()
                    r[f"개선 비율 · {who}"] = (diff > 0).mean()
                r["부호 뒤집힘"] = ("○" if (r["평균 차이 · scaffold"] > 0)
                                != (r["평균 차이 · random"] > 0) else "")
                r["폭 변화"] = r["평균 차이 · random"] - r["평균 차이 · scaffold"]
                rows.append(r)
    return pd.DataFrame(rows)


def style(ws, df: pd.DataFrame, dec: dict[str, int], flip_col: str | None = None):
    for i, name in enumerate(df.columns, 1):
        c = ws.cell(1, i)
        c.fill, c.font = HEAD, Font(color="FFFFFF", bold=True)
        c.alignment = Alignment(horizontal="center", vertical="center",
                                wrap_text=True)
        ws.column_dimensions[get_column_letter(i)].width = max(
            10, min(20, len(name) + 4))
    ws.row_dimensions[1].height = 34
    for name, d in dec.items():
        if name not in df.columns:
            continue
        i = list(df.columns).index(name) + 1
        for r in range(2, len(df) + 2):
            ws.cell(r, i).number_format = "0." + "0" * d
    if flip_col and flip_col in df.columns:
        j = list(df.columns).index(flip_col) + 1
        for r in range(2, len(df) + 2):
            if ws.cell(r, j).value:
                for c in range(1, df.shape[1] + 1):
                    ws.cell(r, c).fill = FLIP
    ws.auto_filter.ref = ws.dimensions
    ws.freeze_panes = "C2"


if __name__ == "__main__":
    m = load()
    pm, t1, pr = per_model(m), top1(m), paired(m)

    d4 = {c: 4 for c in m.columns if m[c].dtype.kind == "f"}
    d4.update({c: 4 for c in pm.columns if pm[c].dtype.kind == "f"})
    d4.update({c: 4 for c in pr.columns if pr[c].dtype.kind == "f"})
    d4["SD 배수"] = 2
    d4["SD 비"] = 2
    for c in pr.columns:
        if c.startswith("개선 비율"):
            d4[c] = 2

    C.REPORT.mkdir(parents=True, exist_ok=True)
    out = C.REPORT / "scaffold_vs_random.xlsx"
    with pd.ExcelWriter(out, engine="openpyxl") as w:
        for nm, d, flip in (("모델별 요약", pm, None), ("모델별 1위", t1, None),
                            ("블록기여 대조", pr, "부호 뒤집힘"),
                            ("조합별 1대1", m, None)):
            d.to_excel(w, sheet_name=nm, index=False)
            style(w.sheets[nm], d, d4, flip)
    print(f"\n{out}")
    print(f"  모델별 요약 {len(pm)}행 · 모델별 1위 {len(t1)}행 · "
          f"블록기여 대조 {len(pr)}행 · 조합별 1대1 {len(m)}행\n")

    print("━━━ ① ② ③ 모델별")
    print(pm.round(4).to_string(index=False))
    print("\n━━━ ③ 모델별 1위")
    print(t1.round(4).to_string(index=False))
    print("\n━━━ ④ 블록 기여 · 부호가 뒤집힌 것")
    f = pr[pr["부호 뒤집힘"] == "○"]
    print(f[["블록", "모델", "비교", "평균 차이 · scaffold", "평균 차이 · random",
             "개선 비율 · scaffold", "개선 비율 · random"]].round(4).to_string(index=False)
          if len(f) else "   없음")
