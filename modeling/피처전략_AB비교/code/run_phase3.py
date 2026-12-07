"""Phase 3 · A/B Strategy 수준 비교.

새로 학습하지 않는다. Phase 2 결과를 짝지어 읽는다.

  A1 vs B1   Descriptor strategy 직접 비교
  A2 vs B2   Descriptor + 공통 Flag 까지 포함한 Strategy 비교
  A3 vs B3   Descriptor + MACCS 누적 구성의 Strategy 비교
  A4 vs B4   Descriptor + Morgan 누적 구성의 Strategy 비교
  A7 vs B7   두 fingerprint 까지 포함한 누적 Strategy 비교
  A8 vs B8   전체 Feature Strategy 비교

해석 주의 (가이드 5절)
  A3 와 B3 는 Descriptor 와 MACCS 가 **동시에** 다르다 — 'MACCS 자체의 차이'가 아니다.
  A4 와 B4 도 Descriptor 와 Morgan 이 동시에 다르다.
  여러 block 이 함께 바뀌는 A/B 비교는 **전체 pipeline/strategy 비교**로만 읽는다.
  블록 하나만 떼어 보려면 Phase 4 Bridge 가 필요하다.

출력 · outputs/phase3_비교.csv      48행 · 기계가 읽을 원자료
       outputs/phase3_결과.xlsx     필터 · AUPRC 행렬 · 승패표
       outputs/phase3_요약.md       해석과 주의사항 — 나중에 왜 그랬는지 알려면 이것

사용 · python code/run_phase3.py
"""
from __future__ import annotations

from datetime import date

import pandas as pd
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

import common as C

#: 가이드 5절 Phase 3 표. A5·A6 은 비교 대상이 아니다.
PAIRS = [(1, "Descriptor strategy 직접 비교"),
         (2, "Descriptor + 공통 Flag"),
         (3, "Descriptor + MACCS 누적"),
         (4, "Descriptor + Morgan 누적"),
         (7, "두 fingerprint 까지 누적"),
         (8, "전체 Feature Strategy")]

#: 블록이 둘 이상 다른 비교 — 단일 블록 효과로 읽으면 안 된다.
MULTI_BLOCK = {3: "D 와 MACCS 가 동시에 다름",
               4: "D 와 Morgan 이 동시에 다름",
               7: "D · MACCS · Morgan 이 동시에 다름",
               8: "네 블록이 동시에 다름"}


def build(res: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for i, label in PAIRS:
        for cv in sorted(res.cv_type.unique()):
            for m in sorted(res.model.unique()):
                a = res[(res.feature_set == f"A{i}") & (res.cv_type == cv)
                        & (res.model == m)]
                b = res[(res.feature_set == f"B{i}") & (res.cv_type == cv)
                        & (res.model == m)]
                if a.empty or b.empty:
                    continue
                a, b = a.iloc[0], b.iloc[0]
                d = b.AUPRC_mean - a.AUPRC_mean          # B − A
                sd = max(a.AUPRC_sd, b.AUPRC_sd)
                rows.append({
                    "쌍": f"A{i} vs B{i}", "비교": label, "CV": cv, "모델": m,
                    "A 차원": int(a.feature_count), "A AUPRC": a.AUPRC_mean,
                    "A SD": a.AUPRC_sd, "A AUROC": a.AUROC_mean,
                    "B 차원": int(b.feature_count), "B AUPRC": b.AUPRC_mean,
                    "B SD": b.AUPRC_sd, "B AUROC": b.AUROC_mean,
                    "B−A": d, "차이÷흔들림": abs(d) / sd if sd else 0,
                    "판정": "차이 없음" if abs(d) < sd / 2 else ("B 우세" if d > 0 else "A 우세"),
                    "해석 주의": MULTI_BLOCK.get(i, ""),
                })
    return pd.DataFrame(rows)


def matrix(cmp: pd.DataFrame, cv: str) -> pd.DataFrame:
    """쌍 × 모델 행렬. 한눈에 비교하려면 48행보다 이쪽이 낫다."""
    sub = cmp[cmp.CV == cv]
    rows = []
    for pair in sub.쌍.unique():
        s = sub[sub.쌍 == pair]
        r = {"쌍": pair, "비교": s.비교.iloc[0],
             "A 차원": int(s["A 차원"].iloc[0]), "B 차원": int(s["B 차원"].iloc[0])}
        for m in sorted(s.모델.unique()):
            x = s[s.모델 == m].iloc[0]
            r[f"{m} A"] = round(x["A AUPRC"], 4)
            r[f"{m} B"] = round(x["B AUPRC"], 4)
            r[f"{m} B−A"] = round(x["B−A"], 4)
            r[f"{m} 판정"] = x.판정
        rows.append(r)
    return pd.DataFrame(rows)


def tally(cmp: pd.DataFrame) -> pd.DataFrame:
    """모델별 승패. 몇 판 중 몇 승인지가 결론의 근거다."""
    rows = []
    for cv in sorted(cmp.CV.unique()):
        for m in sorted(cmp.모델.unique()):
            s = cmp[(cmp.CV == cv) & (cmp.모델 == m)]
            rows.append({"CV": cv, "모델": m, "비교 수": len(s),
                         "B 우세": int((s.판정 == "B 우세").sum()),
                         "A 우세": int((s.판정 == "A 우세").sum()),
                         "차이 없음": int((s.판정 == "차이 없음").sum()),
                         "B−A 평균": round(s["B−A"].mean(), 4),
                         "B−A 최대": round(s["B−A"].max(), 4)})
    return pd.DataFrame(rows)


def write_xlsx(cmp: pd.DataFrame) -> None:
    head = PatternFill("solid", fgColor="1F3864")
    win = PatternFill("solid", fgColor="E8F3EC")
    out = C.OUT / "phase3_결과.xlsx"
    sheets = {"비교": cmp, "AUPRC 행렬 random": matrix(cmp, "random"),
              "AUPRC 행렬 scaffold": matrix(cmp, "scaffold"), "승패": tally(cmp)}
    with pd.ExcelWriter(out, engine="openpyxl") as w:
        for name, df in sheets.items():
            df.to_excel(w, sheet_name=name, index=False)
            ws = w.sheets[name]
            for c in range(1, df.shape[1] + 1):
                cell = ws.cell(1, c)
                cell.fill, cell.font = head, Font(color="FFFFFF", bold=True)
                cell.alignment = Alignment(horizontal="center", wrap_text=True)
                ws.column_dimensions[get_column_letter(c)].width = max(
                    9, min(26, len(str(df.columns[c - 1])) + 4))
            ws.freeze_panes = "C2"
            ws.auto_filter.ref = ws.dimensions
        # 판정이 난 행 강조
        ws = w.sheets["비교"]
        j = list(cmp.columns).index("판정") + 1
        for r in range(2, len(cmp) + 2):
            if ws.cell(r, j).value != "차이 없음":
                for c in range(1, cmp.shape[1] + 1):
                    ws.cell(r, c).fill = win
    print(f"  {out.name}  시트 {len(sheets)}개")


def write_md(cmp: pd.DataFrame) -> None:
    rd = cmp[cmp.CV == "random"]
    t = tally(cmp)
    tr = t[t.CV == "random"]
    L = [f"# Phase 3 · A/B Strategy 수준 비교",
         f"\n{date.today()} · Phase 2 결과를 짝지어 읽었다. 새로 학습하지 않았다.",
         f"\n자료 · `phase3_비교.csv` (원자료 {len(cmp)}행) · `phase3_결과.xlsx` (행렬·승패)",
         "\n## 결론", ""]
    nb = int((rd.판정 == "B 우세").sum())
    na = int((rd.판정 == "A 우세").sum())
    L += [f"random CV {len(rd)}개 비교에서 **B 우세 {nb}건 · A 우세 {na}건 · "
          f"차이 없음 {len(rd)-nb-na}건.**", ""]
    L += ["| 쌍 | 비교 | " + " | ".join(sorted(rd.모델.unique())) + " |",
          "|---|---|" + "---|" * rd.모델.nunique()]
    for pair in rd.쌍.unique():
        s = rd[rd.쌍 == pair]
        cells = []
        for m in sorted(rd.모델.unique()):
            x = s[s.모델 == m].iloc[0]
            cells.append(f"{x['B−A']:+.3f}" if x.판정 != "차이 없음" else "—")
        L.append(f"| {pair} | {s.비교.iloc[0]} | " + " | ".join(cells) + " |")
    L += ["", "값은 **B − A** 다. 양수면 B 우세. `—` 는 차이가 SD 절반 미만이라 판정 보류.", ""]

    L += ["## 모델별 승패 (random)", "",
          "| 모델 | B 우세 | A 우세 | 차이 없음 | B−A 평균 |", "|---|---|---|---|---|"]
    for _, r in tr.iterrows():
        L.append(f"| {r.모델} | {r['B 우세']} | {r['A 우세']} | {r['차이 없음']} | "
                 f"{r['B−A 평균']:+.4f} |")

    L += ["", "## 읽히는 것", "",
          "**디스크립터만 비교하면 B 가 분명히 낫다.** A1 vs B1 은 네 모델 전부 B 우세다. "
          "12종 대 185종의 차이다.", "",
          "**fingerprint 를 더할수록 격차가 사라진다.** rf·xgb 기준 A3·A4·A7·A8 은 전부 "
          "차이 없음이다. A 는 fingerprint 로 디스크립터 부족을 메우고, B 는 디스크립터로 "
          "이미 채워져 있다.", "",
          "**선형 모델에서는 끝까지 B 가 앞선다.** lr·svm 은 6전 전승이고 트리 계열만 "
          "무승부가 난다. 고차원 희소 입력을 트리는 견디지만 선형은 못 견딘다.", "",
          "**최고점은 같다.** A 최고와 B 최고의 차이가 SD 의 수십 분의 1 이다. "
          "다만 B 가 차원이 1.6배 적다.", ""]

    sc = cmp[cmp.CV == "scaffold"]
    L += ["## scaffold CV 는 판정에 쓰지 않았다", "",
          f"{len(sc)}개 비교 중 판정이 난 것은 "
          f"{int((sc.판정 != '차이 없음').sum())}건이다. "
          f"fold 양성비가 10.67~36.19% 로 갈려 AUPRC 의 바닥값이 fold 마다 다르고, "
          f"그래서 SD 가 random 의 6 배가 넘는다. 차이가 잡음에 묻힌다.", "",
          "## 해석 주의 (가이드 5절)", "",
          "A3·A4·A7·A8 과 B3·B4·B7·B8 은 **Descriptor 와 fingerprint 가 동시에 다르다.** "
          "「MACCS 자체의 차이」나 「Morgan 자체의 차이」로 읽으면 안 된다 — "
          "전체 pipeline/strategy 비교로만 읽는다.", "",
          "블록 하나만 떼어 보려면 **Phase 4 Bridge** 가 필요하다 — "
          "`D_A+M_B` · `D_B+M_A` · `D_A+Mor_B` · `D_B+Mor_A`.", ""]

    out = C.OUT / "phase3_요약.md"
    out.write_text("\n".join(L), encoding="utf-8")
    print(f"  {out.name}  {len(L)}줄")


def main() -> None:
    res = pd.read_csv(C.OUT / "phase2_results.csv", encoding="utf-8-sig")
    cmp = build(res)
    out = C.OUT / "phase3_비교.csv"
    cmp.to_csv(out, index=False, encoding="utf-8-sig")

    for cv in sorted(cmp.CV.unique()):
        sub = cmp[cmp.CV == cv]
        print(f"\n[{cv} CV]  AUPRC · B − A 가 양수면 B 우세")
        print(f"  {'쌍':<11}{'모델':<5}{'A 차원':>8}{'A':>9}{'B 차원':>8}{'B':>9}"
              f"{'B−A':>9}{'차이÷흔들림':>11}   판정")
        for pair in sub.쌍.unique():
            for _, r in sub[sub.쌍 == pair].iterrows():
                print(f"  {r.쌍:<11}{r.모델:<5}{r['A 차원']:>8,}{r['A AUPRC']:>9.4f}"
                      f"{r['B 차원']:>8,}{r['B AUPRC']:>9.4f}"
                      f"{r['B−A']:>+9.4f}{r['차이÷흔들림']:>11.2f}   {r.판정}")
            print()

    print("─" * 70)
    rd = cmp[cmp.CV == "random"]
    print(f"random CV · {len(rd)}개 비교 중 판정 "
          f"{int((rd.판정 != '차이 없음').sum())}건")
    for v, n in rd.판정.value_counts().items():
        print(f"  {v:<8}{n}")

    print("\n모델별 승패 (random · 차이 없음 제외)")
    for m in sorted(rd.모델.unique()):
        s = rd[(rd.모델 == m) & (rd.판정 != "차이 없음")]
        print(f"  {m:<5}A 우세 {int((s.판정=='A 우세').sum())} · "
              f"B 우세 {int((s.판정=='B 우세').sum())} · "
              f"무승부 {int((rd.모델==m).sum()) - len(s)}")

    print("\n차원 대비")
    for pair in rd.쌍.unique():
        s = rd[rd.쌍 == pair]
        print(f"  {pair:<11}A {int(s['A 차원'].iloc[0]):>6,}차원  "
              f"B {int(s['B 차원'].iloc[0]):>6,}차원  "
              f"B 가 {int(s['A 차원'].iloc[0]) / int(s['B 차원'].iloc[0]):.1f}배 작다"
              if s['A 차원'].iloc[0] > s['B 차원'].iloc[0] else
              f"  {pair:<11}A {int(s['A 차원'].iloc[0]):>6,}차원  "
              f"B {int(s['B 차원'].iloc[0]):>6,}차원")

    print("\n[해석 주의] 가이드 5절")
    print("  A3·A4·A7·A8 과 B3·B4·B7·B8 은 Descriptor 와 fingerprint 가 동시에 다르다.")
    print("  'MACCS 자체의 차이' · 'Morgan 자체의 차이' 로 읽으면 안 된다 —")
    print("  전체 pipeline/strategy 비교로만 읽는다.")
    print("  블록 하나만 떼어 보려면 Phase 4 Bridge 실험이 필요하다.")
    print("\n저장")
    print(f"  {out.name}  {len(cmp)}행 × {cmp.shape[1]}열")
    write_xlsx(cmp)
    write_md(cmp)


if __name__ == "__main__":
    main()
