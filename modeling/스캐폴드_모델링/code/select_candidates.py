"""튜닝 후보 8개 선정 — 기준을 코드로 못 박는다.

선정 기준 (모델마다 독립 적용)
  1  모델별 2개 · 쿼터
       성능 순으로 8개를 뽑으면 rf·xgb 가 전부 차지한다(상위 10위가 그 둘).
       모델이 갈리는 것이 이 데이터의 가장 확실한 사실이라 쿼터로 묶는다.
  2  random 에서 **1위와 구분되지 않는 조합** (동점 구간)
       층화 분자 부트스트랩 2,000회로 `(1위 − 이 조합)` 의 95% 구간을 재고,
       0을 포함하면 동점으로 본다 — 상수를 손으로 정하지 않는다.
       옛 기준이던 `0.5 × fold SD` 는 1-SE 규칙(0.447×SD)과 계수만 다르고,
       fold SD 는 「fold 마다 난이도가 다르다」를 재는 값이라 두 조합을 **짝지어**
       비교할 때는 과대평가가 된다 (rf 에서 동점 29 → 20).
       random 을 쓰는 이유 · scaffold 는 fold SD 가 5~8배라 조합을 고르는 데 못 쓴다.
  3  동점 구간 안에서 차원 적은 것 우선
       3-1  플래그는 기여가 0이므로 동점이면 넣지 않는다 (블록 기여 분석 근거)
       3-2  블록 구성(어느 블록을 쓰는가)이 같은 조합은 최소 차원 하나로 대표

보류 · 스크리닝 적합성(Recall·FN)은 임계값을 정해야 의미가 생긴다. 지금은 0.5 기준이라
       비교 근거로 쓸 수 없다.

출력 · outputs/보고서/튜닝후보.csv  ← **실제로 튜닝한 12쌍** (v1 ∪ v2)
사용 · python code/select_candidates.py
"""
from __future__ import annotations

import pandas as pd

import common as C
import runner as R

BAR = 0.5                                  # (옛 기준) 동점 구간 = 1위 − BAR × fold SD
METRIC = "oof_AUPRC"
BAND_CSV = C.MID / "동점구간_부트스트랩.csv"
MODE = "bootstrap"                         # "bootstrap" 또는 "sd"
MODELS = ["lr", "rf", "xgb", "svm"]
PER_MODEL = 2
DROP_FLAG = True                           # 3-1
BLOCK_ORDER = (("D", "D0"), ("M", "M0"), ("Mor", "Mor0"))


def shape(r) -> str:
    """블록 구성 — 어느 블록을 쓰는가. 수준(150/156 등)은 보지 않는다."""
    return "+".join(b for b, zero in BLOCK_ORDER if r[b] != zero) or "없음"


def load() -> pd.DataFrame:
    """두 방식을 조합 단위로 합친다. 선정은 random, 대조는 scaffold."""
    rn, sc = R.load_results("random"), R.load_results("scaffold")
    sc = sc[sc.combo.isin(set(rn.combo))]
    keep = [METRIC, "oof_AUROC", "AUPRC_mean", "AUPRC_sd", "AUROC_mean",
            "oof_Recall", "oof_Precision"]
    m = rn[["model", "combo", "no", "D", "F", "M", "Mor", "명목차원"] + keep].merge(
        sc[["model", "combo"] + keep], on=["model", "combo"],
        suffixes=("_r", "_s"))
    m["블록구성"] = m.apply(shape, axis=1)
    m["수준이동"] = m[f"{METRIC}_r"] - m[f"{METRIC}_s"]
    return m


def tie_set(m: pd.DataFrame, model: str, mode: str = MODE) -> set[str]:
    """그 모델에서 1위와 구분되지 않는 조합들.

    bootstrap · 층화 분자 부트스트랩으로 잰 `(1위 − 이 조합)` 의 95% 구간이
                0을 포함하면 동점. 상수를 손으로 정하지 않는다
                (`code/bootstrap_band.py` 가 만든 표를 읽는다)
    sd        · 옛 기준 · 1위 − 0.5 × fold SD. 1-SE 규칙(0.447×SD)과 계수만 다르다
    """
    if mode == "bootstrap":
        if not BAND_CSV.exists():
            raise SystemExit(f"{BAND_CSV.name} 가 없다 — "
                             "python code/bootstrap_band.py 를 먼저 돌릴 것")
        b = pd.read_csv(BAND_CSV, encoding="utf-8-sig")
        b = b[(b.model == model) & b.동점]
        return set(b.combo)
    d = m[m.model == model]
    top = d[f"{METRIC}_r"].max()
    return set(d[d[f"{METRIC}_r"] >= top - BAR * d.AUPRC_sd_r.median()].combo)


def bands(m: pd.DataFrame) -> pd.DataFrame:
    """모델별 동점 구간 폭과 통과 개수 — 기준 2의 적용 결과."""
    rows = []
    for mo in MODELS:
        d = m[m.model == mo]
        sd = d.AUPRC_sd_r.median()
        top = d[f"{METRIC}_r"].max()
        inb = d[f"{METRIC}_r"] >= top - BAR * sd
        sd_s = d.AUPRC_sd_s.median()
        rows.append({
            "모델": mo, "random 1위": top, "fold SD(random)": sd,
            "동점폭": BAR * sd, "동점 안": int(inb.sum()), "전체": len(d),
            "fold SD(scaffold)": sd_s, "SD 배수": sd_s / sd,
            "플래그 제외 후": int((inb & (d.F == "F0")).sum()),
            "블록구성 종류": d[inb & (d.F == "F0")].블록구성.nunique(),
        })
    return pd.DataFrame(rows)


def pick(m: pd.DataFrame, mode: str = MODE) -> pd.DataFrame:
    """기준 1~3 을 순서대로 적용해 모델별 PER_MODEL 개."""
    out = []
    for mo in MODELS:
        d = m[m.model == mo]
        top = d[f"{METRIC}_r"].max()
        band = d[d.combo.isin(tie_set(m, mo, mode))]
        if DROP_FLAG:                                            # 3-1
            band = band[band.F == "F0"]
        rep = (band.sort_values(["명목차원", f"{METRIC}_r"],
                                ascending=[True, False])
                   .groupby("블록구성", as_index=False).first())   # 3-2
        sel = rep.sort_values("명목차원").head(PER_MODEL).copy()
        sel["순번"] = range(1, len(sel) + 1)
        sel["Gap"] = top - sel[f"{METRIC}_r"]
        out.append(sel)
    sel = pd.concat(out, ignore_index=True)
    cols = ["model", "순번", "combo", "no", "블록구성", "명목차원",
            f"{METRIC}_r", "Gap", "AUPRC_mean_r", "AUPRC_sd_r",
            f"{METRIC}_s", "AUPRC_sd_s", "수준이동",
            "oof_AUROC_r", "oof_Recall_r"]
    return sel[cols]


def tuned(m: pd.DataFrame) -> pd.DataFrame:
    """**실제로 튜닝한 후보 전부.** v1(fold SD) ∪ v2(부트스트랩) = 12쌍.

    왜 한쪽 목록만으로는 안 되는가 · 기준을 v1 에서 v2 로 바꾸는 과정에서 두 기준의
    후보를 **모두** 돌렸다(겹침 4). 그래서 v1 목록도 v2 목록도 「무엇을 튜닝했는가」를
    설명하지 못한다. `기준` 열에 v1 / v2 / v1+v2 로 누가 뽑았는지 적는다.

    `analyze_tune.load()` 가 이 함수를 써서 읽을 칸을 고른다 — 정의가 한 곳에만 있다.
    """
    v1 = {(r.model, r.combo) for _, r in pick(m, "sd").iterrows()}
    v2 = {(r.model, r.combo) for _, r in pick(m, "bootstrap").iterrows()}
    rows = []
    for mo, cb in sorted(v1 | v2, key=lambda x: (MODELS.index(x[0]), x[1])):
        r = m[(m.model == mo) & (m.combo == cb)].iloc[0]
        rows.append({"model": mo, "combo": cb, "no": int(r.no),
                     "블록구성": r.블록구성, "명목차원": int(r.명목차원),
                     "기준": ("v1+v2" if (mo, cb) in v1 & v2
                             else "v1" if (mo, cb) in v1 else "v2"),
                     f"{METRIC}_r": r[f"{METRIC}_r"],
                     f"{METRIC}_s": r[f"{METRIC}_s"]})
    return pd.DataFrame(rows)


#: 블록 구성 → 사람이 읽는 이름
FEAT_NAME = {"D": "디스크립터", "D+M": "디스크립터 + MACCS",
             "D+Mor": "디스크립터 + 모건", "D+M+Mor": "디스크립터 + MACCS + 모건"}


def describe(r) -> str:
    """조합 하나를 글로. 수준까지 적어 바로 읽히게."""
    p = [f"디스크립터 {r.D[1:]}종"]
    if r.M != "M0":
        p.append(f"MACCS {r.M[1:]}비트")
    if r.Mor != "Mor0":
        kind = "frequency" if r.Mor.startswith("MorF") else "modulo"
        p.append(f"모건 {r.Mor.replace('MorF', '').replace('MorM', '')}비트 {kind}")
    return " + ".join(p)


if __name__ == "__main__":
    m = load()
    b, s = bands(m), pick(m)
    C.REPORT.mkdir(parents=True, exist_ok=True)
    tuned(m).to_csv(C.REPORT / "튜닝후보.csv", index=False,
                    encoding="utf-8-sig")

    print("━━━ 기준 2·3 적용 결과")
    print(b.round(4).to_string(index=False))
    print(f"\n━━━ 확정 후보 {len(s)}개")
    show = s.merge(m[["model", "combo", "D", "M", "Mor"]],
                   on=["model", "combo"])
    show["구성"] = show.apply(describe, axis=1)
    print(show[["model", "순번", "combo", "명목차원", "구성",
                f"{METRIC}_r", "Gap", f"{METRIC}_s"]].round(4).to_string(index=False))

    t = tuned(m)
    print(f"\n━━━ 실제로 튜닝한 후보 {len(t)}쌍 (v1 ∪ v2)")
    print(t[["model", "combo", "명목차원", "기준"]].to_string(index=False))
    print(f"\n{C.REPORT / '튜닝후보.csv'}")
