"""Phase 4 결과를 Phase 2 와 합쳐 2×2 로 읽는다.

        M_A        M_B                      Mor_A      Mor_B
  D_A   A3         DA_MB            D_A     A4         DA_MorB
  D_B   DB_MA      B3               D_B     DB_MorA    B4

2×2 는 여백이 둘이다. **양쪽 다 본다.**
  fingerprint 축 · 같은 행에서 열을 비교 (Descriptor 고정)
  Descriptor 축  · 같은 열에서 행을 비교 (fingerprint 고정)

Phase 3 는 두 블록이 동시에 달라 어느 쪽도 못 봤다.

출력 · outputs/phase4_results.csv  (random + scaffold 합본)
       outputs/phase4_2x2.csv      2×2 표 (두 축)
       outputs/phase4_요약.md

사용 · python code/merge_phase4.py
"""
from __future__ import annotations

from datetime import date

import pandas as pd

import common as C
import data_bridge as BR

TAGS = ("_random", "_scaffold")

#: 그룹·축마다 블록 이름이 달라(M_B−M_A vs D_B−D_A) 열 이름은 공통으로 쓴다.
#: 무엇을 바꿨는지는 `비교`, 무엇을 고정했는지는 `고정①·고정②` 열에 적는다.
#: 한 표에 합쳐도 빈칸이 생기지 않는다.
CELLS = ("고정①_기준", "고정①_대체", "고정②_기준", "고정②_대체")
DIFF = ("차이 @고정①", "차이 @고정②")


def merge_raw() -> pd.DataFrame:
    parts = []
    for kind in ("results", "folds"):
        got = []
        for t in TAGS:
            p = C.OUT / f"phase4{t}_{kind}.csv"
            if p.exists():
                got.append(pd.read_csv(p, encoding="utf-8-sig"))
                print(f"  {p.name:<32}{len(got[-1]):>5}행")
        if got:
            out = pd.concat(got, ignore_index=True)
            if kind == "results":
                out = out.drop_duplicates("experiment_id", keep="last")
                parts.append(out)
            dst = C.OUT / f"phase4_{kind}.csv"
            out.to_csv(dst, index=False, encoding="utf-8-sig")
            print(f"  → {dst.name:<30}{len(out):>5}행")
    return parts[0] if parts else pd.DataFrame()


def axes(group: str) -> dict[str, dict]:
    """한 그룹에서 볼 수 있는 두 축. swap 이 바꾸는 쪽, hold 가 고정하는 쪽."""
    spec = BR.GRIDS[group]
    return {
        "fingerprint": dict(swap=spec["cols"], hold=spec["rows"],
                            cell=lambda h, s: (h, s)),
        "Descriptor":  dict(swap=spec["rows"], hold=spec["cols"],
                            cell=lambda h, s: (s, h)),
    }


def grid(p4: pd.DataFrame, p2: pd.DataFrame) -> pd.DataFrame:
    """2×2 를 긴 표로. 두 축 모두. Phase 2 와 Phase 4 를 한 자리에 모은다."""
    allres = pd.concat([p2, p4], ignore_index=True)
    rows = []
    for g, spec in BR.GRIDS.items():
        for ax, a in axes(g).items():
            sa, sb = a["swap"]      # 기준 → 대체
            ha, hb = a["hold"]      # 고정① · 고정②
            for cv in sorted(allres.cv_type.dropna().unique()):
                for m in sorted(allres.model.dropna().unique()):
                    def val(h, s):
                        fs = spec["cells"][a["cell"](h, s)]
                        x = allres[(allres.feature_set == fs)
                                   & (allres.cv_type == cv) & (allres.model == m)]
                        return x.iloc[0] if not x.empty else None

                    cell = {(h, s): val(h, s)
                            for h in (ha, hb) for s in (sa, sb)}
                    if any(v is None for v in cell.values()):
                        continue
                    d_1 = cell[(ha, sb)].AUPRC_mean - cell[(ha, sa)].AUPRC_mean
                    d_2 = cell[(hb, sb)].AUPRC_mean - cell[(hb, sa)].AUPRC_mean
                    sd = max(v.AUPRC_sd for v in cell.values())
                    avg = (d_1 + d_2) / 2
                    rows.append({
                        "그룹": g, "축": ax, "CV": cv, "모델": m,
                        "비교": f"{sb}−{sa}", "고정①": ha, "고정②": hb,
                        CELLS[0]: round(cell[(ha, sa)].AUPRC_mean, 4),
                        CELLS[1]: round(cell[(ha, sb)].AUPRC_mean, 4),
                        CELLS[2]: round(cell[(hb, sa)].AUPRC_mean, 4),
                        CELLS[3]: round(cell[(hb, sb)].AUPRC_mean, 4),
                        DIFF[0]: round(d_1, 4),
                        DIFF[1]: round(d_2, 4),
                        "평균 효과": round(avg, 4),
                        "SD": round(sd, 4),
                        "차이÷흔들림": round(abs(avg) / sd, 2) if sd else 0,
                        "방향 일치": "○" if d_1 * d_2 > 0 else "✗",
                        "판정": ("차이 없음" if abs(avg) < sd / 2
                                else (f"{sb} 우세" if avg > 0 else f"{sa} 우세")),
                    })
    return pd.DataFrame(rows)


def interpret(rd: pd.DataFrame) -> list[str]:
    """random CV 2×2 에서 읽히는 것. 숫자는 표에서 가져다 쓴다."""
    fp = rd[rd.축 == "fingerprint"]
    de = rd[rd.축 == "Descriptor"]
    mc = fp[fp.그룹 == "MACCS"]
    mo = fp[fp.그룹 == "Morgan"]
    bl = BR.blocks()
    a_bits = {int(c.split("_")[1]) for c in bl["M_A"]}
    b_bits = {int(c.split("_")[1]) for c in bl["M_B"]}
    lr = mo[mo.모델 == "lr"].iloc[0]
    sv = mo[mo.모델 == "svm"].iloc[0]
    tree = mo[mo.모델.isin(["rf", "xgb"])]
    d_tree = de[de.모델.isin(["rf", "xgb"])]
    d_lin = de[de.모델.isin(["svm", "lr"])]
    L = [
        f"### MACCS · {len(a_bits)} 과 {len(b_bits)} 은 같은 블록이다", "",
        f"네 모델 전부 ±{mc['평균 효과'].abs().max():.4f} 안이고 차이÷흔들림 최대 "
        f"{mc['차이÷흔들림'].max():.2f} 다. 어느 모델에서도 판정이 나지 않는다.", "",
        f"두 블록은 {len(a_bits & b_bits)}개 비트를 공유하고 "
        f"**{len(a_bits ^ b_bits)}개에서만 갈린다** — A 에만 있는 것 "
        f"{sorted(a_bits - b_bits)}, B 에만 있는 것 {sorted(b_bits - a_bits)}. "
        f"그 {len(a_bits ^ b_bits)}개를 바꿔 끼워도 측정값이 움직이지 않는다. "
        f"상관 0.95 와 상수 비트를 서로 다른 기준으로 떨어냈는데 결과가 같다는 뜻이다.", "",
        "### Morgan · 접기 방식만 실제로 다르다", "",
        f"Mor_B(1,024 frequency)가 Mor_A(2,048 modulo)보다 "
        f"**lr 에서 {lr['평균 효과']:+.4f}** (차이÷흔들림 {lr['차이÷흔들림']:.2f}) 높다. "
        f"두 Descriptor 위에서 {lr[DIFF[0]]:+.4f} / {lr[DIFF[1]]:+.4f} 로 방향이 같아 "
        f"**fingerprint 블록 자체의 효과**로 읽을 수 있다. 차원은 절반인데 성능이 높다.", "",
        f"**단 선형·커널 모델에서만 그렇다.** svm 은 {sv['평균 효과']:+.4f} 로 방향은 "
        f"같지만 차이÷흔들림 {sv['차이÷흔들림']:.2f} 로 판정 기준을 넘지 못한다. "
        f"rf·xgb 는 {tree['평균 효과'].min():+.4f}~{tree['평균 효과'].max():+.4f} 로 "
        f"사실상 0 이다. 트리는 비트가 충돌해도 분할로 우회하지만, "
        f"선형 모델은 한 비트에 계수 하나를 주므로 섞인 부분구조를 분리할 수 없다.", "",
        "### Descriptor · 12 대 185 는 **fingerprint 가 작을 때만** 보인다", "",
        f"fingerprint 를 고정하고 D_A(12) → D_B(185) 로 바꾸면 rf·xgb 는 "
        f"{d_tree['평균 효과'].min():+.4f}~{d_tree['평균 효과'].max():+.4f} "
        f"(차이÷흔들림 최대 {d_tree['차이÷흔들림'].max():.2f})로 어느 격자에서도 판정이 "
        f"나지 않는다. **디스크립터를 173개 더 넣어도 트리 성능은 그대로다.**", "",
        f"svm·lr 은 격자에 따라 갈린다.", "",
        *_desc_split(de), "",
        f"**fingerprint 가 1,024~2,048 비트로 커지면 디스크립터 블록 차이가 "
        f"묻힌다**는 뜻이다. 12개든 185개든, Morgan 비트가 그 정보를 이미 담고 있다.", "",
        "### 판정이 난 것만 모으면", "",
        *[f"- {r.축} / {r.그룹} 격자 / {r.모델} · {r.비교} "
          f"{r['평균 효과']:+.4f} (차이÷흔들림 {r['차이÷흔들림']:.2f}) → **{r.판정}**"
          for _, r in rd[rd.판정 != "차이 없음"].iterrows()], "",
        f"나머지 {len(rd[rd.판정 == '차이 없음'])}건은 전부 「차이 없음」이다. "
        f"**블록 선택이 성능을 바꾸는 경우는 거의 없다.**", "",
    ]
    return L + lr_story(rd)


def _desc_split(de: pd.DataFrame) -> list[str]:
    """Descriptor 효과가 격자마다 어떻게 다른지 한 줄씩."""
    out = []
    for grp in BR.GRIDS:
        s = de[(de.그룹 == grp) & de.모델.isin(["svm", "lr"])]
        if s.empty:
            continue
        judged = s[s.판정 != "차이 없음"]
        txt = " · ".join(f"{r.모델} {r['평균 효과']:+.4f} (차이÷흔들림 "
                         f"{r['차이÷흔들림']:.2f})" for _, r in s.iterrows())
        tail = (f"→ {len(judged)}건 판정" if len(judged)
                else "→ 판정 없음")
        out.append(f"- **{grp} 격자**(fingerprint {'150·156' if grp == 'MACCS' else '2,048·1,024'}비트) "
                   f": {txt} {tail}")
    return out


def lr_story(rd: pd.DataFrame) -> list[str]:
    """Phase 2 의 lr 붕괴를 Phase 4 로 되짚는다. 숫자는 두 파일에서 직접 읽는다."""
    p2 = pd.read_csv(C.OUT / "phase2_results.csv", encoding="utf-8-sig")
    p2 = p2[(p2.cv_type == "random") & (p2.model == "lr")]
    base = {k: p2[p2.feature_set == k].AUPRC_mean.iloc[0] for k in ("A1", "B1")}
    m = rd[(rd.그룹 == "Morgan") & (rd.축 == "fingerprint")
           & (rd.모델 == "lr")].iloc[0]
    da_a, da_b = m[CELLS[0]], m[CELLS[1]]
    db_a, db_b = m[CELLS[2]], m[CELLS[3]]
    return [
        "### Phase 2 의 lr 붕괴는 Morgan 탓이 아니라 접는 방식 탓이었다", "",
        f"A4 에서 lr 이 A1({base['A1']:.4f}) 대비 {da_a - base['A1']:+.4f} 로 "
        f"무너졌는데, 같은 자리에 frequency folding 을 끼우면 {da_b:.4f} 로 A1 보다 "
        f"{da_b - base['A1']:+.4f} 가 된다. **modulo 충돌이 깎고 있었다.**", "",
        f"**다만 D_B 위에서는 여전히 손해다.** B1({base['B1']:.4f}) 대비 "
        f"modulo {db_a - base['B1']:+.4f} · frequency {db_b - base['B1']:+.4f} 로, "
        f"접는 방식을 바꿔도 부호가 뒤집히지 않는다. 디스크립터 185개가 이미 담고 있는 "
        f"정보를 Morgan 이 더 주지 못하면서 차원만 늘리는 쪽이 크다. "
        f"**lr 에 Morgan 을 붙일 이유는 없다.**", "",
    ]


def md_table(s: pd.DataFrame) -> list[str]:
    """한 그룹·한 축의 표."""
    r0 = s.iloc[0]
    h1, h2 = r0["고정①"], r0["고정②"]
    sa, sb = r0.비교.split("−")[1], r0.비교.split("−")[0]
    return ([f"| 모델 | {h1}+{sa} | {h1}+{sb} | {h2}+{sa} | {h2}+{sb} "
             f"| 차이 @{h1} | 차이 @{h2} | 평균 효과 | 차이÷흔들림 | 방향 일치 | 판정 |",
             "|---|" + "---|" * 10]
            + [f"| {r.모델} | " + " | ".join(f"{r[c]:.4f}" for c in CELLS)
               + " | " + " | ".join(f"{r[c]:+.4f}" for c in DIFF)
               + f" | {r['평균 효과']:+.4f} | {r['차이÷흔들림']:.2f} | "
                 f"{r['방향 일치']} | {r.판정} |" for _, r in s.iterrows()])


def write_md(g: pd.DataFrame) -> None:
    rd = g[g.CV == "random"]
    L = ["# Phase 4 · Minimal Bridge Experiment", "",
         f"{date.today()} · 교차 4개를 새로 돌리고 Phase 2 의 A3·B3·A4·B4 와 묶었다. "
         f"조합 8개 · 모델 4개 · CV 2개 = 64건.",
         "",
         "Phase 3 는 Descriptor 와 fingerprint 가 **동시에** 달라 블록 하나의 효과를 "
         "볼 수 없었다. 2×2 로 묶으면 한 블록만 바꿔 볼 수 있고, **여백이 둘이라 "
         "양쪽 다 본다.**", "",
         "```", "        M_A        M_B                  Mor_A      Mor_B",
         "  D_A   A3         DA_MB          D_A   A4         DA_MorB",
         "  D_B   DB_MA      B3             D_B   DB_MorA    B4", "```", "",
         "| 축 | 바꾸는 것 | 고정하는 것 |", "|---|---|---|",
         "| fingerprint | 같은 행에서 열 (M_A→M_B · Mor_A→Mor_B) | Descriptor |",
         "| Descriptor | 같은 열에서 행 (D_A→D_B) | fingerprint |", "",
         "아래는 전부 random CV 다. scaffold 는 「쓰지 않은 것」 참고.", ""]

    for ax in ("fingerprint", "Descriptor"):
        L += [f"## {ax} 축", ""]
        for grp in BR.GRIDS:
            s = rd[(rd.축 == ax) & (rd.그룹 == grp)]
            if s.empty:
                continue
            sa, sb = s.iloc[0].비교.split("−")[1], s.iloc[0].비교.split("−")[0]
            L += [f"### {grp} 격자 · {sa} → {sb}", ""] + md_table(s) + [""]

    L += ["값은 **한 블록만 바꿨을 때의 AUPRC 변화**다. "
          "**방향 일치**가 `○` 면 고정한 블록이 무엇이든 같은 방향으로 움직였다는 "
          "뜻이고, 그래야 그 블록 자체의 효과라고 말할 수 있다. "
          "**판정**은 평균 효과가 SD 의 절반을 넘을 때만 낸다.", "",
          "## 읽히는 것", ""]
    L += interpret(rd)

    sd = g.groupby("CV").SD.mean()
    xm = g[(g.CV == "scaffold") & (g["방향 일치"] == "✗")]
    L += ["## 쓰지 않은 것", "",
          f"**scaffold CV 를 판정에 쓰지 않았다.** 2×2 네 칸의 SD 평균이 random "
          f"{sd.get('random', 0):.4f} 대 scaffold {sd.get('scaffold', 0):.4f} 다. "
          f"블록 교체 효과(최대 {g[g.CV == 'random']['평균 효과'].abs().max():.3f})가 "
          f"그 폭에 묻혀 {len(g[g.CV == 'scaffold'])}건 전부 「차이 없음」이 된다. "
          f"수치는 `phase4_2x2.csv` 에 남아 있다.", "",
          f"scaffold 에서 **방향 일치가 `✗`** 로 뜬 {len(xm)}건은 차이가 0 에 가까워 "
          f"부호가 흔들린 것이고, 블록 효과가 엇갈린다는 뜻이 아니다.", "",
          "## 보고할 때", "",
          "**「MACCS 156 이 150 보다 좋다」고 쓸 수 없다.** 두 블록은 측정 한계 안에서 "
          "같다. Phase 3 에서 본 A3 대 B3 차이는 MACCS 가 아니라 **Descriptor 블록**에서 "
          "온 것이다 — 그리고 그 Descriptor 차이도 트리에서는 0 이고 선형·커널에서만 "
          "방향이 보인다.", "",
          "**Morgan 접기 방식은 다르다.** frequency folding 이 1,024 비트로 2,048 "
          "modulo 를 이겼고, 두 Descriptor 위에서 같은 방향이다. 다만 **모델에 따라 "
          "크기가 완전히 다르다** — 선형·커널에서만 나타나고 트리에서는 0 이다. "
          "「frequency folding 이 더 좋다」가 아니라 「충돌이 선형 모델을 깎고, "
          "frequency folding 은 그걸 없앤다」가 측정된 것이다.", ""]
    p = C.OUT / "phase4_요약.md"
    p.write_text("\n".join(L), encoding="utf-8")
    print(f"  {p.name}  {len(L)}줄")


def main() -> None:
    print("합치기")
    p4 = merge_raw()
    if p4.empty:
        raise SystemExit("phase4 결과가 없다")
    p2 = pd.read_csv(C.OUT / "phase2_results.csv", encoding="utf-8-sig")

    g = grid(p4, p2)
    out = C.OUT / "phase4_2x2.csv"
    g.to_csv(out, index=False, encoding="utf-8-sig")
    print(f"  → {out.name:<30}{len(g):>5}행")
    write_md(g)

    for ax in ("fingerprint", "Descriptor"):
        for grp in BR.GRIDS:
            s = g[(g.축 == ax) & (g.그룹 == grp) & (g.CV == "random")]
            if s.empty:
                continue
            r0 = s.iloc[0]
            sa, sb = r0.비교.split("−")[1], r0.비교.split("−")[0]
            print(f"\n[{ax} · {grp} 격자 · random]  {sa} → {sb} "
                  f"({r0['고정①']}·{r0['고정②']} 고정)")
            print(f"  {'모델':<5}{'차이 @'+r0['고정①']:>14}"
                  f"{'차이 @'+r0['고정②']:>14}"
                  f"{'평균':>9}{'차이÷흔들림':>11}{'방향':>6}   판정")
            for _, r in s.iterrows():
                print(f"  {r.모델:<5}" + "".join(f"{r[c]:>+14.4f}" for c in DIFF)
                      + f"{r['평균 효과']:>+9.4f}{r['차이÷흔들림']:>11.2f}"
                      + f"{r['방향 일치']:>6}   {r.판정}")


if __name__ == "__main__":
    main()
