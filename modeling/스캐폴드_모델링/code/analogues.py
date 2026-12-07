"""유사물질 — 예측 하나에 붙이는 「내부 증거」.

무엇을 내는가 · 분자 하나마다
  Train 에서 가장 닮은 N개 · 각자의 Tanimoto 와 **그 값이 무작위 쌍 분포에서
  차지하는 위치** · 각자의 실제 라벨과 **켜진 수용체** · **측정한 수용체 개수** ·
  그 이웃들에서 모델이 얼마나 맞혔나(국소 정확도)

왜 「내부」 증거인가 · **외부라고 부르면 안 된다.**
  이웃의 라벨도 우리 정답지(Tox21 NR5)에서 왔다 — 모델 밖 자료가 아니다.
  다만 **다른 분자**의 답이라 순환은 아니다. ProtoPRED 도 QPRF §7.4 에서
  학습·시험셋의 유사물질과 그 실험값을 싣는다.
  질의 분자 자신이 Train 에 있으면 「실측값 있음」으로 따로 표시한다 (ProtoPRED §7.5).

임계값을 두지 않는 이유
  ECFP4 Tanimoto 에 「이 값 이상이면 유사」라고 할 확정된 값이 문헌에 없다.
  ProtoPRED 의 0.575 는 **MACCS 기준**이라 그대로 쓸 수 없다 — 척도가 다르다
  (우리 ECFP4 무작위 쌍 중앙값은 0.075). 같은 구성(무작위 쌍 분포의 95분위)을
  ECFP4 로 재면 0.184 가 나오는데, 그 값으로는 거의 모든 분자가 통과해 자르는 뜻이
  없다. 그래서 **자르지 않고 위치를 적는다** — 상위 N개를 늘 보여주되 유사도마다
  「무작위 쌍의 상위 몇 %」인지를 붙여 보는 사람이 판단하게 한다.
  이웃이 전부 약하다는 것 자체가 정보이고, 적용범위(`ad.py`)가 그것을 따로 잰다.

endpoint 축 · **7개 모델로 늘어나도 이 파일은 그대로 쓴다.**
  이웃 목록은 **구조만으로** 정해져 endpoint 와 무관하다 — 한 번 계산해 돌려 쓴다.
  라벨·기전은 endpoint 별 열에서 읽는다.
  국소 정확도는 **endpoint 마다 다르다**(모델이 다르니까) — `endpoint=` 로 받는다.
  지금 있는 모델은 1차 스크리닝(NR5 OR) 하나뿐이라 나머지는 국소 정확도를 내지
  않고 라벨·기전만 낸다.

라벨 구성 · `label_EDC_overall` = NR5(LBD 제외) 중 하나라도 active
  -1 미측정 · 0 inactive · 1 active 로 저장돼 있다. **측정 개수가 분자마다 다르다** —
  2개만 재고 음성인 분자와 5개를 다 재고 음성인 분자는 증거의 무게가 다르다.
  그래서 이웃마다 「측정」 칸을 같이 낸다.

**Test 를 읽지 않는다.** 설명은 성능 측정이 아니라서 Test 가 필요 없다 —
`explain.py` 와 같다. Train 분자에 붙이되 **fold 규율**을 지킨다. 이웃은 그 분자가
빠진 학습부(4/5)에서 찾고, 모델 점수는 OOF 를 쓴다. 자기 자신이 이웃에 들어오면
Tanimoto 1.0 이 나와 아무 뜻이 없다.

출력 · outputs/보고서/유사물질.xlsx
       outputs/중간/무작위쌍_유사도.npy   (분포 캐시 · 지워도 다시 만든다)
앞선 단계 · python code/ad.py          (같은 ECFP4 지문을 쓴다)
사용 · python code/analogues.py                     Train 전체 + 예시
       python code/analogues.py --mol <mol_id>      한 분자만 자세히
환경 · README §11
"""
from __future__ import annotations

import os

_T = os.environ.get("CAP_THREADS", "5")
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, _T)

import argparse  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from rdkit import DataStructs  # noqa: E402

import ad as A  # noqa: E402
import common as C  # noqa: E402
import endpoints as E  # noqa: E402
import featureset as F  # noqa: E402

N_SHOW = 10                      # 몇 개를 보여주는가. ProtoPRED §7.4 와 같은 수
N_PAIR_MOL = 4000                # 무작위 쌍 분포를 만들 때 뽑는 분자 수
N_PAIR_PER = 500                 # 분자 하나당 뽑는 상대 수 → 쌍 200만
PAIR_NPY = C.MID / "무작위쌍_유사도.npy"
OUT_XLSX = C.REPORT / "유사물질.xlsx"

#: 3단 구조는 `endpoints.py` 한 곳에서 읽는다 — 정의가 두 곳에 있으면 어긋난다.
NR5, LBD = E.NR5, E.LBD
ENDPOINTS = {k: (E.label_col(k), E.NR5 if k == E.SCREEN else [E.label_col(k)])
             for k in E.TIER}
MODELLED = E.MODELLED


# ══════════════════════════════════════════════════════════════════
#  1부 · 무작위 쌍 분포 — 「이 유사도가 높은 값인가」에 답하기 위한 자
# ══════════════════════════════════════════════════════════════════

def pair_dist(fp: list, again: bool = False) -> np.ndarray:
    """Train 분자끼리 무작위로 짝지어 잰 Tanimoto 분포. **정렬해 둔다.**

왜 필요한가 · 0.62 라는 유사도가 높은 값인지 낮은 값인지는 척도를 모르면
말할 수 없다. 지문이 바뀌면 같은 숫자가 다른 뜻이 된다 — ProtoPRED 의 0.575
를 우리가 못 빌려 쓰는 이유가 이것이다.
"""
    C.MID.mkdir(parents=True, exist_ok=True)
    if PAIR_NPY.exists() and not again:
        return np.load(PAIR_NPY)
    rng = np.random.default_rng(C.SEED)
    n = len(fp)
    out = []
    for i in rng.choice(n, min(N_PAIR_MOL, n), replace=False):
        s = np.asarray(DataStructs.BulkTanimotoSimilarity(fp[i], fp))
        s = np.delete(s, i)                         # 자기 자신 제외
        out.append(s[rng.integers(0, len(s), N_PAIR_PER)])
    v = np.sort(np.concatenate(out))
    np.save(PAIR_NPY, v)
    return v


def rarity(sim: float, dist: np.ndarray) -> float:
    """이 유사도보다 높은 무작위 쌍의 비율. 작을수록 드문 닮음이다."""
    return float((len(dist) - np.searchsorted(dist, sim, "right")) / len(dist))


def say_rarity(p: float) -> str:
    """비율을 읽는 말로. 자작 등급을 매기지 않는다 — 숫자를 풀어 쓸 뿐이다."""
    if p < 1e-4:
        return "무작위 쌍의 상위 0.01% 미만"
    return f"무작위 쌍의 상위 {p * 100:.2f}%"


# ══════════════════════════════════════════════════════════════════
#  2부 · 이웃 찾기 — endpoint 와 무관하다. 한 번 계산해 돌려 쓴다
# ══════════════════════════════════════════════════════════════════

def neighbours(q, pool: list, n: int = N_SHOW,
               drop=None) -> list[tuple[int, float]]:
    """가장 닮은 n개의 (pool 안 위치, 유사도).

drop · 이웃에서 뺄 자리(불리언 배열). fold 규율로 같은 fold 를 통째로 뺀다.
"""
    if q is None:
        return []
    s = np.asarray(DataStructs.BulkTanimotoSimilarity(q, pool))
    if drop is not None:
        s = np.where(drop, -1.0, s)
    idx = np.argsort(s)[::-1][:n]
    return [(int(i), float(s[i])) for i in idx]


# ══════════════════════════════════════════════════════════════════
#  3부 · 이웃에 붙일 것 — 라벨 · 기전 · 측정 개수 · 국소 정확도
# ══════════════════════════════════════════════════════════════════

_TRUTH: pd.DataFrame | None = None
_OOF: dict[str, pd.Series | None] = {}


def truth() -> pd.DataFrame:
    """Train 분자의 라벨·기전·측정 개수. `endpoints.truth()` 를 캐시해 쓴다."""
    global _TRUTH
    if _TRUTH is None:
        _TRUTH = E.truth()
    return _TRUTH


def oof(endpoint: str) -> pd.Series | None:
    """그 endpoint 모델의 Train OOF 예측. 모델이 없으면 None. 한 번만 읽는다."""
    if endpoint in _OOF:
        return _OOF[endpoint]
    if endpoint not in MODELLED:
        _OOF[endpoint] = None
        return None
    final = __import__("build_final_model").spec_of()
    f = (C.PRED / "oof_tune_random"
         / f"{final.모델}-c{int(final.칸):02d}__{final.조합}.parquet")
    _OOF[endpoint] = (pd.read_parquet(f).set_index(C.KEY)["p"]
                      if f.exists() else None)
    return _OOF[endpoint]


def local_perf(ids, endpoint: str, t: float) -> dict:
    """이웃들에서 모델이 얼마나 맞혔나. ProtoPRED §7.4 의 local performance.

**OOF 예측으로 잰다** — 이웃들은 학습에 쓰인 분자라 재적합 예측을 쓰면
자기가 본 답을 맞히는 셈이 된다.
"""
    p = oof(endpoint)
    tv = truth().set_index(C.KEY)
    if p is None:
        return {"국소 정확도": np.nan, "국소 n": 0,
                "비고": f"{endpoint} 모델이 아직 없다 — 라벨·기전만 싣는다"}
    ids = [i for i in ids if i in p.index]
    if not ids:
        return {"국소 정확도": np.nan, "국소 n": 0, "비고": "이웃의 OOF 예측 없음"}
    y = tv.loc[ids, ENDPOINTS[endpoint][0]].to_numpy()
    pred = (p.loc[ids].to_numpy() >= t).astype(int)
    ok = (pred == y).mean()
    return {"국소 정확도": float(ok), "국소 n": len(ids), "비고": ""}


# ══════════════════════════════════════════════════════════════════
#  4부 · 분자 하나의 증거표
# ══════════════════════════════════════════════════════════════════

class Finder:
    """Train 지문을 한 번 만들어 들고 있다가 질의마다 이웃을 찾는다."""

    def __init__(self) -> None:
        tr = F.load()
        self.fold_of = dict(zip(tr[C.KEY], tr["random_cv_fold"]))
        self.ids = tr[C.KEY].to_numpy()
        self.smi = tr[C.SMILES].to_numpy()
        self.fp = A.fps(tr[C.SMILES])
        self._ok = [i for i, f in enumerate(self.fp) if f is not None]
        self.pool = [self.fp[i] for i in self._ok]
        self.pool_ids = self.ids[self._ok]
        self.pool_smi = self.smi[self._ok]
        self.dist = pair_dist(self.pool)
        self.truth = truth().set_index(C.KEY)
        self._pos = {m: i for i, m in enumerate(self.pool_ids)}
        #: 풀 분자들의 fold. 질의 분자와 같은 fold 는 이웃에서 뺀다 (fold 규율)
        self.pool_fold = np.array([self.fold_of[m] for m in self.pool_ids])

    def table(self, smiles: str, endpoint: str = E.SCREEN,
              n: int = N_SHOW, mol_id=None) -> pd.DataFrame:
        """이웃 n개의 증거표.

        **fold 규율** · 질의 분자가 Train 에 있으면 **같은 fold 를 통째로 뺀다**.
        자기 자신만 빼면 그 분자를 보고 적합한 모델의 OOF 점수와 짝이 맞지 않는다.

        **고르는 것은 유사도 순, 보여주는 순서는 양성 먼저.**
          고르기 · 가장 닮은 n개. 라벨을 보지 않는다 — 라벨로 고르면 증거가 아니라
                  고른 사람의 주장이 된다. 이웃 10개가 다 음성이면 그것도 증거다.
          보이기 · 그 n개 안에서 양성을 위로 올린다. 읽는 사람이 「무엇과 닮았나」를
                  먼저 보게 되고, 양성이 하나도 없으면 그 사실이 바로 드러난다.
        """
        label_col, mech = ENDPOINTS[endpoint]
        q = A.fps([smiles])[0]
        drop = None
        if mol_id is not None and mol_id in self.fold_of:
            drop = self.pool_fold == self.fold_of[mol_id]
        rows = []
        for i, s in neighbours(q, self.pool, n, drop):
            mid = self.pool_ids[i]
            t = self.truth.loc[mid]
            lab = int(t[label_col])
            rows.append({
                "mol_id": mid, "SMILES": self.pool_smi[i],
                "Tanimoto": s, "드문 정도": say_rarity(rarity(s, self.dist)),
                "라벨": {1: "양성", 0: "음성", -1: "미측정"}[lab],
                "켜진 수용체": t["켜진 수용체"],
                "측정": f"{int(t['측정'])}/5",
                "신뢰도": t["label_confidence"]})
        d = pd.DataFrame(rows)
        if not len(d):
            return d
        # 보여주는 순서만 바꾼다 — 양성 · 음성 · 미측정, 그 안에서 닮은 순
        order = {"양성": 0, "음성": 1, "미측정": 2}
        return (d.assign(_o=d.라벨.map(order))
                 .sort_values(["_o", "Tanimoto"], ascending=[True, False])
                 .drop(columns="_o").reset_index(drop=True))

    def summary(self, tab: pd.DataFrame, endpoint: str, t: float) -> dict:
        """표 하나를 한 줄로. ProtoPRED §7.4 가 「90.0% 가 같은 관측값」이라 적는 꼴."""
        seen = tab[tab.라벨 != "미측정"]
        pos = int((seen.라벨 == "양성").sum())
        mech = pd.Series([m for s in seen["켜진 수용체"] if s != "없음"
                          for m in s.split(" · ")]).value_counts()
        out = {
            "이웃 수": len(tab),
            "최고 Tanimoto": float(tab.Tanimoto.max()) if len(tab) else np.nan,
            "라벨 있는 이웃": len(seen),
            "그중 양성": pos,
            "양성 비율": pos / len(seen) if len(seen) else np.nan,
            "가장 많이 켜진 수용체": (f"{mech.index[0]} {mech.iloc[0]}건"
                               if len(mech) else "없음"),
            "5개 다 잰 이웃": int((tab.측정 == "5/5").sum()),
        }
        out.update(local_perf(list(tab.mol_id), endpoint, t))
        return out


# ══════════════════════════════════════════════════════════════════

def main(a) -> None:
    import build_final_model as B
    t = float(B.spec_of().임계값)
    f = Finder()
    print(f"무작위 쌍 분포 {len(f.dist):,}개 · 중앙값 {np.median(f.dist):.3f} · "
          f"95분위 {np.percentile(f.dist, 95):.3f} · "
          f"99.9분위 {np.percentile(f.dist, 99.9):.3f}")
    print(f"Train 풀 {len(f.pool):,} (지문이 안 만들어진 분자는 뺀다)")
    print("Test 자료는 읽지 않는다 — 이웃은 fold 학습부에서, 점수는 OOF 로")

    tr = F.load()[[C.KEY, C.SMILES, C.TARGET]]
    p = oof(a.endpoint)
    if p is None:
        raise SystemExit(f"{a.endpoint} 의 OOF 예측이 없다 — "
                         f"모델이 있는 것 · {sorted(MODELLED)}")
    tr = tr[tr[C.KEY].isin(p.index)].reset_index(drop=True)

    if a.mol:
        r = tr[tr[C.KEY] == a.mol]
        if not len(r):
            raise SystemExit(f"Train 에 없는 mol_id · {a.mol}")
        r = r.iloc[0]
        score = float(p.loc[a.mol])
        tab = f.table(r[C.SMILES], a.endpoint, a.n, r[C.KEY])
        print(f"\n━━━ {a.mol} · OOF 점수 {score:.4f} "
              f"({'양성' if score >= t else '음성'} · 임계 {t:.4f}) · "
              f"실제 {'양성' if r[C.TARGET] == 1 else '음성'}")
        print(tab.round(3).to_string(index=False))
        for k, v in f.summary(tab, a.endpoint, t).items():
            if v != "" and not (isinstance(v, float) and np.isnan(v)):
                print(f"  {k} · {v}")
        return

    print(f"\nTrain {len(tr):,}개의 이웃 {a.n}개씩 · endpoint {a.endpoint}")
    rows = []
    for _, r in tr.iterrows():
        tab = f.table(r[C.SMILES], a.endpoint, a.n, r[C.KEY])
        score = float(p.loc[r[C.KEY]])
        rows.append({C.KEY: r[C.KEY], "OOF 점수": score,
                     "판정": "양성" if score >= t else "음성",
                     "실제": "양성" if r[C.TARGET] == 1 else "음성",
                     **f.summary(tab, a.endpoint, t)})
    out = pd.DataFrame(rows)

    C.REPORT.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(OUT_XLSX, engine="openpyxl") as w:
        out.to_excel(w, sheet_name="Train 요약", index=False)
        ex = tr.iloc[0]
        f.table(ex[C.SMILES], a.endpoint, a.n,
                ex[C.KEY]).to_excel(w, sheet_name="예시", index=False)
        pd.DataFrame([
            {"항목": "대상", "값": f"Train {len(out):,} · **Test 를 읽지 않았다**"},
            {"항목": "fold 규율", "값": "이웃은 그 분자가 빠진 학습부(4/5)에서 "
                                     "찾는다 · 점수는 random OOF"},
            {"항목": "유사도", "값": f"ECFP4(radius {A.FP_RADIUS} · "
                                  f"{A.FP_BITS:,}비트) Tanimoto"},
            {"항목": "임계값을 두지 않은 이유",
             "값": "ECFP4 에 「이상이면 유사」라고 할 확정값이 문헌에 없다 · "
                   "ProtoPRED 의 0.575 는 MACCS 기준이라 척도가 다르다 "
                   f"(우리 무작위 쌍 중앙값 {np.median(f.dist):.3f})"},
            {"항목": "드문 정도", "값": f"무작위 쌍 {len(f.dist):,}개 분포에서의 위치"},
            {"항목": "보여주는 수", "값": f"{a.n}개 (ProtoPRED QPRF §7.4 와 같은 수)"},
            {"항목": "증거의 성격", "값": "**내부 증거** — 이웃의 라벨도 우리 정답지"
                                      "(Tox21 NR5)에서 왔다"},
            {"항목": "endpoint", "값": f"{a.endpoint} · {E.TIER[a.endpoint][1]}"},
        ]).to_excel(w, sheet_name="방법", index=False)
        E.shape().to_excel(w, sheet_name="Target 3단", index=False)
        A.sources().to_excel(w, sheet_name="출처", index=False)

    y = (out.실제 == "양성").astype(int)
    print(f"\n이웃 양성 비율 ↔ OOF 점수 상관 "
          f"{out[['양성 비율', 'OOF 점수']].corr().iloc[0, 1]:+.3f}")
    print(f"이웃 양성 비율 ↔ 실제 라벨 상관 "
          f"{out.assign(y=y)[['양성 비율', 'y']].corr().iloc[0, 1]:+.3f}")
    from sklearn.metrics import average_precision_score as ap
    print(f"\n예측기로 쓰면 · 이웃 양성비 AUPRC {ap(y, out['양성 비율']):.4f} · "
          f"OOF 점수 AUPRC {ap(y, out['OOF 점수']):.4f} "
          f"(무작위 {y.mean():.4f})")
    print(f"\n{OUT_XLSX}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mol", help="이 mol_id 하나만 자세히")
    ap.add_argument("--endpoint", default=E.SCREEN, choices=list(ENDPOINTS))
    ap.add_argument("-n", type=int, default=N_SHOW)
    main(ap.parse_args())
