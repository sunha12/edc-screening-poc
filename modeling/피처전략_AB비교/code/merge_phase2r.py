"""Phase 2R 을 Phase 2 와 나란히 읽는다.

중복 열을 떼면 결과가 바뀌는가. 바뀐다면 어느 모델에서 얼마나.

제거가 0 이던 조합(A1·A2·A4·A6·B1·B2·B3)은 Phase 2R 을 돌리지 않았다 —
파이프라인 동치 확인(run_phase2r.py --verify)으로 같은 값임을 확인했으므로
Phase 2 값을 그대로 가져다 쓴다.

출력 · outputs/phase2r_대조.csv · phase2r_요약.md
사용 · python code/merge_phase2r.py
"""
from __future__ import annotations

from datetime import date

import pandas as pd

import common as C
import dedup as D

CV = "random"


def load() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    old = pd.read_csv(C.OUT / "phase2_results.csv", encoding="utf-8-sig")
    old = old[old.cv_type == CV]
    new = pd.read_csv(C.OUT / "phase2r_results.csv", encoding="utf-8-sig")
    pf = pd.read_csv(C.OUT / "phase2r_사전점검.csv", encoding="utf-8-sig")
    return old, new, pf


def compare(old: pd.DataFrame, new: pd.DataFrame,
            pf: pd.DataFrame) -> pd.DataFrame:
    """조합·모델마다 Phase 2 와 Phase 2R 을 한 줄에."""
    drop = pf.groupby("조합")["제거"].agg(["min", "max"])
    rows = []
    for _, o in old.sort_values(["strategy", "feature_set", "model"]).iterrows():
        cfg, mdl = o.feature_set, o.model
        n = new[(new.feature_set == cfg) & (new.model == mdl)]
        ran = not n.empty
        r = n.iloc[0] if ran else o          # 안 돌린 조합은 Phase 2 값 그대로
        d = r.AUPRC_mean - o.AUPRC_mean
        sd = max(o.AUPRC_sd, r.AUPRC_sd)
        lo = int(drop.loc[cfg, "min"]) if cfg in drop.index else 0
        hi = int(drop.loc[cfg, "max"]) if cfg in drop.index else 0
        rows.append({
            "전략": o.strategy, "조합": cfg, "모델": mdl,
            "제거 최소": lo, "제거 최대": hi,
            "재실행": "O" if ran else "—",
            "Phase2 차원": int(o.feature_count),
            "Phase2R 차원": int(r.feature_count),
            "Phase2": round(float(o.AUPRC_mean), 4),
            "Phase2R": round(float(r.AUPRC_mean), 4),
            "변화": round(float(d), 4),
            "SD": round(float(sd), 4),
            "차이÷흔들림": round(abs(d) / sd, 2) if sd else 0,
            "판정": ("변화 없음" if abs(d) < sd / 2
                    else ("개선" if d > 0 else "악화")),
            "Phase2 SD": round(float(o.AUPRC_sd), 4),
            "Phase2R SD": round(float(r.AUPRC_sd), 4),
            "SD 변화": round(float(r.AUPRC_sd - o.AUPRC_sd), 4),
        })
    return pd.DataFrame(rows)


def write_md(t: pd.DataFrame, pf: pd.DataFrame) -> None:
    ran = t[t.재실행 == "O"]
    judged = ran[ran.판정 != "변화 없음"]
    det = pd.read_csv(C.OUT / "phase2r_제거목록.csv", encoding="utf-8-sig")
    kinds = (det["버린 블록"] + " → " + det["남긴 블록"]).value_counts()

    L = ["# Phase 2R · 중복 열을 떼고 다시 돌린 결과", "",
         f"{date.today()} · random CV · 재실행 {ran.조합.nunique()}개 조합 × "
         f"모델 {ran.모델.nunique()}개 = {len(ran)}건", "",
         "**보조 실험이다.** 가이드 준거 수치는 원본 Phase 2 이고, 이것은 "
         "「조합 안의 중복이 결과를 만들었는가」를 묻는다. 팀원 파이프라인에는 "
         "이 단계가 없으므로 수치를 직접 비교하지 않는다.", "",
         "## 무엇을 중복으로 봤나", "",
         f"| 쌍 | 지표 | 기준 |", "|---|---|---|",
         f"| 이진 ↔ 이진 (MACCS·Flag·Morgan) | Jaccard | ≥ {D.THRESHOLD} |",
         f"| 연속이 끼면 (디스크립터) | \\|Pearson\\| | ≥ {D.THRESHOLD} |", "",
         f"둘 다 프로젝트에 이미 있던 기준이다 — 팀원 2차 EDA 가 비트 중복에 "
         f"Jaccard 0.95 를, B 디스크립터 217→184 가 Pearson 0.95 를 썼다. "
         f"같은 정보면 **{' > '.join(D.PRIORITY)}** 순으로 해석 가능한 쪽을 남겼다.", "",
         "제거는 **fold 학습부 안에서만** 했다. 전체 Train 에서 미리 지우면 "
         "검증부 정보가 제거 결정에 들어간다.", "",
         "## 실제로 버린 것", "",
         "| 버린 쪽 → 남긴 쪽 | 건수 |", "|---|---|"]
    for k, v in kinds.items():
        L.append(f"| {k} | {v:,} |")
    L += ["", f"조합×fold 누적 {len(det):,}건 · 유사도 1.0 인 쌍 "
          f"{int((det.유사도 >= 0.9999).sum()):,}건 · "
          f"버린 열 support 최소 {int(det['버린 열 support'].min())}", "",
          "`Flag → MACCS` 는 **매 fold 에서 어김없이 같은 6개**가 떨어진다 — "
          "`has_halogen`·`has_nitrogen`·`has_sulfur`·`has_phosphorus`·"
          "`has_oxygen`·`is_aromatic_rich` 가 MACCS 비트와 값까지 같다.", "",
          "## 결과", "",
          "| 조합 | 모델 | 제거 | Phase2 | Phase2R | 변화 | 차이÷흔들림 | 판정 |",
          "|---|---|---|---|---|---|---|---|"]
    for _, r in ran.iterrows():
        L.append(f"| {r.조합} | {r.모델} | {r['제거 최소']}~{r['제거 최대']} | "
                 f"{r.Phase2:.4f} | {r.Phase2R:.4f} | {r.변화:+.4f} | "
                 f"{r['차이÷흔들림']:.2f} | {r.판정} |")
    L += ["", f"**변화가 확인된 것 {len(judged)}건 / {len(ran)}건.** "
          f"기준은 다른 단계와 같다 — 변화가 흔들림의 0.5배를 넘을 때만 "
          f"변화로 본다.", ""]

    if len(judged):
        L += ["### 변화가 확인된 건", ""]
        for _, r in judged.iterrows():
            L.append(f"- **{r.조합} / {r.모델}** · {r.Phase2:.4f} → "
                     f"{r.Phase2R:.4f} ({r.변화:+.4f} · "
                     f"흔들림의 {r['차이÷흔들림']:.2f}배) → **{r.판정}**")
        L.append("")
    else:
        L += ["**어느 건도 기준을 넘지 못했다.** 중복 열을 떼도 측정 한계 안에서 "
              "결과가 같다는 뜻이다.", ""]

    L += ["### 모델별", "", "| 모델 | 평균 변화 | 최대 변화 | 변화 확인 |",
          "|---|---|---|---|"]
    for mdl in ("rf", "xgb", "svm", "lr"):
        s = ran[ran.모델 == mdl]
        if s.empty:
            continue
        L.append(f"| {mdl} | {s.변화.mean():+.4f} | "
                 f"{s.변화.abs().max():.4f} | "
                 f"{int((s.판정 != '변화 없음').sum())}/{len(s)} |")

    L += ["", "### 흔들림(SD)은 어떻게 되었나", "",
          "중복 열이 있으면 선형 모델의 계수가 쪼개져 fold 간 흔들림이 커질 수 "
          "있다. 제거 후 SD 가 줄었는지 본다.", "",
          "| 모델 | Phase2 SD | Phase2R SD | 변화 |", "|---|---|---|---|"]
    for mdl in ("rf", "xgb", "svm", "lr"):
        s = ran[ran.모델 == mdl]
        if s.empty:
            continue
        L.append(f"| {mdl} | {s['Phase2 SD'].mean():.4f} | "
                 f"{s['Phase2R SD'].mean():.4f} | {s['SD 변화'].mean():+.4f} |")

    L += ["", "## Flag 의 고유 기여", "",
          "Phase 2 에서 「Flag 7 의 incremental value 가 거의 0」이었는데, "
          "**이미 MACCS 에 들어 있어서인지 원래 정보가 없어서인지** 구분되지 "
          "않았다. 중복을 떼면 갈린다.", "",
          "조합 5(D+F+M)에서 Flag 6개가 빠지면 남는 것은 `n_OH` 하나다. "
          "따라서 **A5−A3 · B5−B3 는 「Flag 7 의 기여」가 아니라 "
          "「n_OH 의 고유 기여」**를 재는 것이 된다.", ""]
    rows5 = []
    for st in ("A", "B"):
        a = t[t.조합 == f"{st}5"].set_index("모델")
        b = t[t.조합 == f"{st}3"].set_index("모델")
        for mdl in ("rf", "xgb", "svm", "lr"):
            if mdl in a.index and mdl in b.index:
                o = a.loc[mdl, "Phase2"] - b.loc[mdl, "Phase2"]
                n = a.loc[mdl, "Phase2R"] - b.loc[mdl, "Phase2R"]
                sd = max(a.loc[mdl, "SD"], b.loc[mdl, "SD"])
                rows5.append(
                    f"| {st} | {mdl} | {o:+.4f} | {n:+.4f} | "
                    f"{abs(n) / sd:.2f} | "
                    + ("기여 있음" if abs(n) >= sd / 2 else "기여 없음") + " |")
    if rows5:
        L += ["**F 를 더했을 때의 증감** (조합 3 → 조합 5)", "",
              "| 전략 | 모델 | Phase2 증감 | Phase2R 증감 | ÷흔들림 | 판정 |",
              "|---|---|---|---|---|---|"] + rows5 + [""]
        L += ["Phase2R 쪽이 **중복을 뗀 뒤의 순수한 기여**다. "
              "조합 5 에서는 `n_OH` 하나만 추가되는 셈이므로, 그 값이 0 이면 "
              "**Flag 가 가진 고유 정보가 없다**는 뜻이 된다.", ""]

    L += ["## 읽을 때 주의", "",
          "**파이프라인이 Phase 2 를 그대로 재현하는지 먼저 확인했다.** "
          "중복 제거를 끄면(threshold 1.01) B1/rf·A2/lr·B3/xgb 가 원본과 "
          "소수점까지 같다. 따라서 여기 보이는 차이는 **오직 중복 제거 탓**이다.", "",
          "**트리가 중복에 둔감하다는 것은 전제가 아니었다.** RandomForest 는 "
          "분할마다 피처를 `max_features` 만큼 뽑으므로, 같은 정보가 열 둘로 "
          "들어 있으면 뽑힐 확률이 올라간다. 중복을 떼면 샘플링 분포가 바뀐다.", "",
          "**greedy 제거는 순서에 의존한다.** 「최적의 부분집합」이 아니다. "
          "B 의 디스크립터 217→184 도 같은 방식이므로 관례와는 일치한다.", "",
          "**holdout 을 쓰지 않았다.** 전부 Train 교차검증 추정이다.", ""]

    p = C.OUT / "phase2r_요약.md"
    p.write_text("\n".join(L), encoding="utf-8")
    print(f"  {p.name}  {len(L)}줄")


def main() -> None:
    old, new, pf = load()
    t = compare(old, new, pf)
    out = C.OUT / "phase2r_대조.csv"
    t.to_csv(out, index=False, encoding="utf-8-sig")
    print(f"  → {out.name}  {len(t)}행")
    write_md(t, pf)

    ran = t[t.재실행 == "O"]
    print(f"\n재실행 {len(ran)}건 · 변화 확인 "
          f"{int((ran.판정 != '변화 없음').sum())}건")
    print(f"\n  {'조합':<5}{'모델':<5}{'제거':>8}{'Phase2':>9}{'Phase2R':>9}"
          f"{'변화':>9}{'÷흔들림':>9}   판정")
    for _, r in ran.iterrows():
        print(f"  {r.조합:<5}{r.모델:<5}"
              f"{str(r['제거 최소']) + '~' + str(r['제거 최대']):>8}"
              f"{r.Phase2:>9.4f}{r.Phase2R:>9.4f}{r.변화:>+9.4f}"
              f"{r['차이÷흔들림']:>9.2f}   {r.판정}")


if __name__ == "__main__":
    main()
