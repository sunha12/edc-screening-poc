"""적용범위(AD) 와 예측 신뢰도 — 정의를 코드로 못 박는다.

두 개는 **다른 것을 재고 출처도 다르다.** 한 덩어리로 묶지 않는다.

  적용범위   이 분자가 Train 이 덮는 화학 공간 안에 있는가. **두 기준의 OR 이다** —
             둘 중 하나라도 걸리면 범위 밖. ProtoPRED QPRF §6.1.b 가 네 방법의 OR 로
             잡는 것과 같은 꼴이다 (우리는 둘).
             ① 이웃 거리 · Sahigara 2013 (J Cheminform 5:27) 이 비교 기준으로 쓴 「고전적 kNN」 ·
             k개 최근접 이웃까지의 평균 거리에 Train 분포의 95분위를 임계값으로 쓴다
             (그 논문의 새 제안은 다른 방식이고, 우리는 쓰지 않았다 — `SOURCES` ②).
             Sahigara 2012 (Molecules 17:4791) 의 분류에서 distance-based 에 해당한다.
             ② 디스크립터 범위 · 모델이 쓰는 디스크립터 12개 중 하나라도 Train 의
             최소~최대 밖이면 범위 밖. **맞출 값이 없다** — Train 의 최솟값과 최댓값이
             전부다. 구조가 닮아 보여도 그 값을 본 적이 없으면 믿을 수 없다는 뜻이다.
             계산되지 않은 값(결측)은 **범위 밖이라 단정하지 않고** 검사에서 뺀다 —
             못 쟀다는 것이 범위를 벗어났다는 뜻은 아니다. 몇 건인지는 따로 센다.
             leverage 는 넣지 않았다 · 디스크립터 공간의 선형 가정에 기댄 값인데
             우리 피처 1,186개 중 1,174개가 지문(0/1 비트)이라 맞지 않는다.
  예측 신뢰도 이 예측이 얼마나 틀릴 것 같은가
             Sheridan 2012 (JCIM 52:814) · 축을 구간으로 잘라 표를 만들고 칸마다
             교차검증 오차를 기록해 둔다. 그 논문의 축은 셋(유사도 · 나무 분산 ·
             예측값)인데 우리는 **둘**(나무 분산 · 예측값)만 쓴다 — 유사도는 위의
             적용범위로 따로 뺐다. **이 축소는 우리 판단이다** (이유는 `SOURCES` ③).

왜 두 개를 따로 두는가
  적용범위는 **모델을 쓰지 않고** 구조만으로 정해진다. 예측 신뢰도는 모델의 출력에서
  나온다. 그래서 「범위 밖인데 신뢰도 높음」도, 그 반대도 생긴다. 합쳐서 한 숫자로
  만들면 어느 쪽 때문에 걸렸는지 말할 수 없다.

고정한 값 · 바꾸면 수치가 어긋난다
  K = 5          몇 개 이웃의 거리를 평균하는가. Sahigara 2013 의 고전적 kNN 기준값.
  PCT = 95       Train 분포의 몇 분위를 임계값으로 쓰는가. 같은 기준이 쓴 값 —
                 그 논문은 임계값을 정하는 엄격한 규칙이 문헌에 없어 썼다고 적는다.
  FP             ECFP4 (Morgan radius 2 · 2,048비트) · 유사도 전용. 모델이 쓰는
                 MorF1024 와 **다른 지문**이다 — 그쪽은 빈도 접기를 거친 피처다.
  NB = 3         신뢰도 축을 분위수로 몇 등분하는가.
  MIN_N = 30     그보다 분자가 적은 칸은 전체 평균으로 둔다 (표본이 없는 칸).

범위 밖을 어떻게 하는가 · **점수는 그대로 내고, 점수와 무관하게 검토 대상에 올린다**
  OECD 원칙 3 과 QMRF §5 는 재는 방법과 임계값 외에 **범위 밖일 때 무엇을 하는지**도
  적게 한다. 쓰이는 도구들은 예측을 숨기지 않는다 — ProtoPRED 는 AD 를 신뢰도 점수
  9항목 중 한 항목으로 넣고, OPERA 는 「전역 밖 + 지역 지수 < 0.4 면 unreliable」이라는
  읽는 규칙만 주며, VEGA 는 ADI 로 별 1~3개를 붙인다. 셋 다 예측값은 그대로 싣는다.
  다만 그 셋은 **사람이 물질 하나씩 보는 도구**라 표시에서 끝나도 되지만, 이 모델은
  **검토 순서를 정하는 스크리닝**이라 표시가 곧 행동으로 이어져야 한다. 그래서 표시에
  더해 **검토 대상에 올리는 것까지**를 규칙으로 못 박는다 (`decide()`).

  근거는 두 가지다 — ① 범위 밖 오분류율이 범위 안보다 높은 것이 표본 탓이 아니다
  (차 +0.170 · 95% +0.025~+0.317). ② 그런데 범위 밖에서 점수가 순서를 매기는지는
  말할 수 없다 (AUROC 0.668 · 95% 0.399~0.888 로 0.5 를 포함). 못 믿을 점수에
  판정을 맡기지 않되, 분자를 버리지도 않는다는 뜻이다.

  버리는 쪽(예측도 검토도 안 함)은 택하지 않았다 — Test1 기준 놓침이 62 → 67 로
  늘어난다. FN 에 4배 가중을 둔 F2 로 임계값을 정한 프로젝트와 맞지 않는다.

Train 쪽은 **fold 규율**을 지킨다 — 분자 하나의 이웃거리·나무SD·예측값은 모두
그 분자가 빠진 학습부(4/5)로 잰다. 전체로 재면 자기 자신이 이웃에 들어온다.

Test1 은 **다시 열지 않는다.** 어느 분자가 Test1 이고 라벨과 예측이 무엇인지는
`outputs/예측/test1_예측.parquet` 에 남아 있고, 피처는 전체 명단에서 그 mol_id 만
뽑아 붙인다 (`eval_test1.py` 가 그러라고 남긴 파일이다).

참고한 문헌과 선행 도구는 이 파일의 `SOURCES` 에 있고, 엑셀 「출처」 시트와 보고서
부록으로 **같은 파일 안에** 나간다 — 따로 두면 보고서만 받은 사람이 출처를 못 본다.
출처마다 **원문 요지 / 가져온 것 / 우리가 바꾼 것** 세 칸이다. 위의 상수를 바꾸려면
그 표를 같이 고쳐야 한다.

출력 · outputs/보고서/적용범위.xlsx
       outputs/중간/ad_train축.parquet · ad_test1축.parquet   (캐시 · 지워도 다시 만든다)
앞선 단계 · python code/build_final_model.py · python code/eval_test1.py --confirm
사용 · python code/ad.py            캐시가 있으면 그것을 쓴다
       python code/ad.py --again    캐시를 버리고 다시 계산 (fold 5회 재적합 · 수 분)
환경 · README §11
"""
from __future__ import annotations

import os

#: 본 실행과 같은 BLAS 스레드 수. pandas·numpy 를 들이기 전에 정해야 먹는다.
_T = os.environ.get("CAP_THREADS", "5")
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, _T)

import argparse  # noqa: E402

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from rdkit import Chem, DataStructs, RDLogger  # noqa: E402
from rdkit.Chem import rdFingerprintGenerator  # noqa: E402

import build_final_model as B  # noqa: E402
import common as C  # noqa: E402
import eval_test2 as T2  # noqa: E402
import featureset as F  # noqa: E402
import pipeline as P  # noqa: E402

RDLogger.DisableLog("rdApp.*")

K = 5
PCT = 95
FP_RADIUS, FP_BITS = 2, 2048
NB = 3
MIN_N = 30
KS = (1, 3, 5, 10)                       # k 민감도에서 견주는 값
NBS = (2, 3, 4, 5)                       # 구간 수 민감도에서 견주는 값
N_JOBS = 5
BOOT = 2000                              # 분자 부트스트랩 횟수 (구간 추정)

#: 범위 밖 분자를 어떻게 하는가. **확정된 운영 규칙** — 모듈 문서부의 근거를 읽을 것.
#:   "검토"   점수는 그대로 내고, 점수와 무관하게 검토 대상에 올린다  ← 확정
#:   "표시"   점수를 내고 표시만 붙인다 (판정은 점수대로) — 쓰이는 도구들의 기본
#:   "제외"   예측도 검토도 하지 않는다 — Test1 기준 놓침이 늘어 택하지 않았다
POLICY = "검토"

TRAIN_PQ = C.MID / "ad_train축.parquet"
TEST1_PQ = C.MID / "ad_test1축.parquet"
OUT_XLSX = C.REPORT / "적용범위.xlsx"
#: 적용범위 두 번째 기준이 보는 열. 모델이 실제로 쓰는 디스크립터다.
DESC = F.blocks()["D"]["D12"]
T1_PRED = C.PRED / "test1_예측.parquet"

_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=FP_RADIUS, fpSize=FP_BITS)


# ══════════════════════════════════════════════════════════════════
#  1부 · 적용범위 — 모델을 쓰지 않는다. 구조만으로 정해진다
# ══════════════════════════════════════════════════════════════════

def fps(smiles) -> list:
    """SMILES → ECFP4. 읽히지 않는 분자는 None (거리를 재지 않는다)."""
    out = []
    for s in smiles:
        m = Chem.MolFromSmiles(s)
        out.append(_GEN.GetFingerprint(m) if m else None)
    return out


def kdist(f, pool: list, ks=(K,)) -> dict[int, float]:
    """상위 k개 이웃까지의 **평균 Tanimoto 거리** (거리 = 1 − 유사도).

    k=1 이면 가장 닮은 분자 하나와의 거리다. k 를 키우면 더 먼 이웃이 평균에
    들어와 값이 커지므로, 임계값도 **같은 k 로 재야** 한다.
    """
    if f is None:
        return {k: np.nan for k in ks}
    s = np.sort(np.asarray(DataStructs.BulkTanimotoSimilarity(f, pool)))[::-1]
    return {k: float(1 - s[:k].mean()) for k in ks}


def outside(d: pd.DataFrame, cut: float) -> pd.Series:
    """**적용범위 밖인가 — 두 기준의 OR.** 판정은 여기 한 곳에서만 한다."""
    o = d[f"거리k{K}"] > cut
    if "범위밖_디스크립터" in d.columns:
        o = o | d["범위밖_디스크립터"].astype(bool)
    return o


def cutoff(d: pd.Series, pct: int = PCT) -> float:
    """임계값 = Train 분포의 pct 분위. **Train 에서만 정해진다.**"""
    return float(np.percentile(d.dropna(), pct))



# ── 적용범위 기준 ② · 디스크립터 범위 ─────────────────────────────

def bounds(fit: pd.DataFrame) -> pd.DataFrame:
    """학습부의 디스크립터 최소·최대. **이것이 임계값 전부다 — 고를 값이 없다.**"""
    return pd.DataFrame({"최소": fit[DESC].min(), "최대": fit[DESC].max()})


def out_of_range(df: pd.DataFrame, b: pd.DataFrame) -> pd.DataFrame:
    """열마다 범위 밖인가. 결측은 False — 못 쟀다는 것이 벗어났다는 뜻은 아니다."""
    lo, hi = b["최소"], b["최대"]
    v = df[DESC]
    return (v.lt(lo, axis=1) | v.gt(hi, axis=1)).fillna(False)


def range_flags() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Train(fold 규율)·Test1(Train 전체 기준) 의 범위 밖 여부와, 걸린 열 집계.

    Train 쪽도 fold 규율을 지킨다 — 전체 최소·최대로 재면 모든 Train 분자가
    정의상 범위 안이 되어 분포를 볼 수 없다.
    """
    tr = F.load()
    rows = []
    for fit_idx, val_idx in C.cv_folds(tr, "random"):
        b = bounds(tr.loc[fit_idx])
        o = out_of_range(tr.loc[val_idx], b)
        rows.append(pd.DataFrame({C.KEY: tr.loc[val_idx, C.KEY].to_numpy(),
                                  "범위밖_디스크립터": o.any(axis=1).to_numpy(),
                                  "걸린 열 수": o.sum(axis=1).to_numpy()}))
    trf = pd.concat(rows, ignore_index=True)

    b_all = bounds(tr)
    ids = set(pd.read_parquet(T1_PRED)[C.KEY])
    te = _features(ids)
    o = out_of_range(te, b_all)
    tef = pd.DataFrame({C.KEY: te[C.KEY].to_numpy(),
                        "범위밖_디스크립터": o.any(axis=1).to_numpy(),
                        "걸린 열 수": o.sum(axis=1).to_numpy()})

    hit = pd.DataFrame({
        "열": DESC,
        "Train 최소": b_all["최소"].to_numpy(), "Train 최대": b_all["최대"].to_numpy(),
        "Test1 결측": te[DESC].isna().sum().to_numpy(),
        "Test1 범위 밖": o.sum().to_numpy()})
    return trf, tef, hit.sort_values("Test1 범위 밖", ascending=False,
                                     ignore_index=True)


# ══════════════════════════════════════════════════════════════════
#  2부 · 축 계산 — fold 규율을 지켜 한 번 계산하고 캐시한다
# ══════════════════════════════════════════════════════════════════

def build_train() -> pd.DataFrame:
    """Train 5,631 의 이웃거리 · 나무SD · 예측값. **fold 학습부로만 잰다.**

    fold 마다 확정 설정을 다시 적합한다 — 저장된 최종모델은 5,631 전체로 적합한
    것이라 자기 자신을 본 예측이 나온다. 적합이 맞았는지는 저장된 OOF 예측과
    대조해 확인한다 (`main` 이 출력하고, 어긋나면 멈춘다).
    """
    final = B.spec_of()
    mo, cell, cb = final.모델, int(final.칸), final.조합
    spec = {s["id"]: s for s in F.enumerate_combos()}[cb]
    params = dict(B.params_of(mo, cell))
    params["n_jobs"] = N_JOBS

    tr = F.load()
    X, y, mor = F.xy(tr, spec)
    fp = fps(tr[C.SMILES])
    rows = []
    for i, (fit_idx, val_idx) in enumerate(C.cv_folds(tr, "random"), 1):
        pipe = P.make_pipeline(mo, X, mor, params=params)
        pipe.fit(X.loc[fit_idx], y.loc[fit_idx])
        Z = pipe.named_steps["pre"].transform(X.loc[val_idx])
        votes = np.stack([t.predict_proba(Z)[:, 1]
                          for t in pipe.named_steps["model"].estimators_])
        pool = [fp[j] for j in fit_idx if fp[j] is not None]
        dist = pd.DataFrame([kdist(fp[j], pool, KS) for j in val_idx])
        rows.append(pd.DataFrame({
            C.KEY: tr.loc[val_idx, C.KEY].to_numpy(), "fold": i,
            "y": y.loc[val_idx].to_numpy(),
            "p": votes.mean(axis=0),
            "나무SD": votes.std(axis=0, ddof=1),
            **{f"거리k{k}": dist[k].to_numpy() for k in KS}}))
        print(f"  fold {i} · {len(val_idx):,}건", flush=True)
    return pd.concat(rows, ignore_index=True)


def build_test1() -> pd.DataFrame:
    """Test1 1,126 의 이웃거리 · 나무SD · 예측값.

    이웃은 **Train 5,631 전체**다 — Test1 은 학습에 쓰이지 않았으니 fold 로 나눌
    이유가 없다. 나무SD 는 저장된 최종모델의 나무별 예측에서 나온다.
    """
    pr = pd.read_parquet(T1_PRED)
    pcol = [c for c in pr.columns if c not in (C.KEY, "y")]
    assert len(pcol) == 1, f"예측 열이 하나가 아니다 · {pcol}"
    ids = set(pr[C.KEY])

    final = B.spec_of()
    spec = {s["id"]: s for s in F.enumerate_combos()}[final.조합]
    # 라벨도 예측 파일에서 온다 — `F.xy` 가 라벨 열을 요구하므로 이름만 맞춰 붙인다
    te = _features(ids).merge(pr[[C.KEY, "y"]].rename(columns={"y": C.TARGET}),
                              on=C.KEY)
    X, _, _ = F.xy(te, spec)

    pipe = joblib.load(B.MODEL_PKL)
    Z = pipe.named_steps["pre"].transform(X)
    votes = np.stack([t.predict_proba(Z)[:, 1]
                      for t in pipe.named_steps["model"].estimators_])

    pool = [f for f in fps(_smiles(set(C.load_train_splits()[C.KEY]))) if f]
    dist = pd.DataFrame([kdist(f, pool, KS) for f in fps(te[C.SMILES])])

    out = pd.DataFrame({C.KEY: te[C.KEY].to_numpy(),
                        "나무SD": votes.std(axis=0, ddof=1),
                        **{f"거리k{k}": dist[k].to_numpy() for k in KS}})
    out = out.merge(pr.rename(columns={pcol[0]: "p"}), on=C.KEY)
    assert len(out) == len(pr), f"조인으로 행이 바뀌었다 {len(pr)} → {len(out)}"
    return out


def _smiles(ids: set) -> pd.Series:
    idx = C.load_index()
    return idx.loc[idx[C.KEY].isin(ids), C.SMILES]


def _features(ids: set) -> pd.DataFrame:
    """mol_id 집합의 피처 전부. **분할 파일을 읽지 않는다** — 명단을 받아 쓴다."""
    idx = C.load_index()
    smi = idx.loc[idx[C.KEY].isin(ids), [C.KEY, C.SMILES]]
    prep = pd.read_parquet(C.DATA / "features" / "prepared.parquet",
                           columns=[C.KEY] + F.prepared_columns())
    need = F.blocks()["D"]["D185"]
    d = pd.read_parquet(C.DATA / "features" / "B_디스크립터184_계산값.parquet",
                        columns=[C.KEY] + need)
    out = (smi.merge(prep[prep[C.KEY].isin(ids)], on=C.KEY)
              .merge(d[d[C.KEY].isin(ids)], on=C.KEY))
    assert len(out) == len(ids), f"{len(ids)} 중 {len(out)} 만 붙었다"
    return out.reset_index(drop=True)


def axes(again: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    """캐시를 쓰거나 만든다. 캐시는 중간 산출물이라 지워도 된다."""
    C.MID.mkdir(parents=True, exist_ok=True)
    if again or not TRAIN_PQ.exists():
        print("━━━ Train 축 계산 · fold 5회 재적합")
        build_train().to_parquet(TRAIN_PQ, index=False)
    if again or not TEST1_PQ.exists():
        print("━━━ Test1 축 계산 · 저장된 모델로")
        build_test1().to_parquet(TEST1_PQ, index=False)
    return pd.read_parquet(TRAIN_PQ), pd.read_parquet(TEST1_PQ)


# ══════════════════════════════════════════════════════════════════
#  3부 · 예측 신뢰도 구간표 — Sheridan 2012 의 세 축 중 둘
# ══════════════════════════════════════════════════════════════════

AXES = {"나무SD": "나무SD", "예측값": "p"}


def miscls(d: pd.DataFrame, t: float) -> np.ndarray:
    """오분류 = 임계값으로 자른 판정이 라벨과 다른가. 0 또는 1."""
    return ((d.p.to_numpy() >= t).astype(int) != d.y.to_numpy()).astype(float)


def grid(a: pd.DataFrame, nb: int = NB, axes_: dict | None = None):
    """Train 으로 구간표. 각 축을 **분위수로** nb 등분 → 칸마다 평균 오분류율.

    분위수로 나누는 이유 · 등간격으로 나누면 한쪽 칸에 분자가 몰려 다른 칸이 빈다.
    분자가 MIN_N 미만인 칸은 전체 평균으로 둔다 — 그 칸의 값을 모른다는 뜻이다.
    """
    axes_ = axes_ or AXES
    cuts = {k: np.quantile(a[v], np.linspace(0, 1, nb + 1))
            for k, v in axes_.items()}
    for c in cuts.values():
        c[0], c[-1] = -np.inf, np.inf
    a = a.copy()
    a["_칸"] = list(zip(*(pd.cut(a[v], cuts[k], labels=False,
                                include_lowest=True) for k, v in axes_.items())))
    g = a.groupby("_칸")["오분류"].agg(["mean", "size"])
    base = float(a.오분류.mean())
    tab = {c: (float(r["mean"]) if r["size"] >= MIN_N else base)
           for c, r in g.iterrows()}
    n = {c: int(r["size"]) for c, r in g.iterrows()}
    return cuts, tab, n, base


def expected(b: pd.DataFrame, cuts, tab, base, axes_: dict | None = None):
    """새 분자의 기대 오차 = 그 분자가 떨어지는 칸의 Train 오분류율."""
    axes_ = axes_ or AXES
    key = list(zip(*(pd.cut(b[v], cuts[k], labels=False, include_lowest=True)
                     for k, v in axes_.items())))
    return np.array([tab.get(c, base) for c in key])


def grid_table(tr: pd.DataFrame, te: pd.DataFrame, nb: int = NB) -> pd.DataFrame:
    """칸마다 Train 기대오차와 Test1 실측오차를 나란히."""
    cuts, tab, n, base = grid(tr, nb)
    key = list(zip(*(pd.cut(te[v], cuts[k], labels=False, include_lowest=True)
                     for k, v in AXES.items())))
    te = te.copy()
    te["_칸"] = key
    rows = []
    for c in sorted(tab):
        s = te[te._칸 == c]
        rows.append({
            "나무SD 구간": f"{c[0] + 1}/{nb}", "예측값 구간": f"{c[1] + 1}/{nb}",
            "Train n": n.get(c, 0), "Train 기대오차": tab[c],
            "표본 부족": n.get(c, 0) < MIN_N,
            "Test1 n": len(s),
            "Test1 실측오차": float(s.오분류.mean()) if len(s) else np.nan})
    return pd.DataFrame(rows)


def corr(t: pd.DataFrame) -> float:
    """기대 ↔ 실측 상관. Test1 분자가 있는 칸만 센다."""
    d = t.dropna(subset=["Test1 실측오차"])
    return float(np.corrcoef(d["Train 기대오차"], d["Test1 실측오차"])[0, 1])


# ══════════════════════════════════════════════════════════════════
#  4부 · 민감도 — 고정한 값(K · NB)이 결론을 만드는지 확인한다
# ══════════════════════════════════════════════════════════════════

def k_table(tr: pd.DataFrame, te: pd.DataFrame, t: float) -> pd.DataFrame:
    rows = []
    for k in KS:
        col = f"거리k{k}"
        cut = cutoff(tr[col])
        out = (te[col] > cut).to_numpy()
        y, p = te.y.to_numpy(), te.p.to_numpy()
        rows.append({
            "k": k, "Train 중앙값 거리": float(tr[col].median()),
            f"임계값({PCT}분위)": cut, "유사도 환산": 1 - cut,
            "Test1 범위 밖 n": int(out.sum()),
            "Test1 범위 밖 비율": float(out.mean()),
            "밖 오분류율": float(te[out].오분류.mean()),
            "안 오분류율": float(te[~out].오분류.mean()),
            "밖 FN": int(((p < t) & (y == 1) & out).sum()),
            "밖 FP": int(((p >= t) & (y == 0) & out).sum())})
    return pd.DataFrame(rows)


def nb_table(tr: pd.DataFrame, te: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for nb in NBS:
        g = grid_table(tr, te, nb)
        rows.append({
            "축당 구간 수": nb, "칸 수": nb * nb,
            "표본 부족 칸": int(g["표본 부족"].sum()),
            "Test1 분자가 있는 칸": int(g["Test1 실측오차"].notna().sum()),
            "기대↔실측 상관": corr(g),
            "기대오차 최소 칸": float(g["Train 기대오차"].min()),
            "기대오차 최대 칸": float(g["Train 기대오차"].max())})
    return pd.DataFrame(rows)


def dist_table(tr: pd.DataFrame) -> pd.DataFrame:
    """Train 이웃거리 분포 — 임계값이 어디서 나온 숫자인지 보이게."""
    col = f"거리k{K}"
    return pd.DataFrame([
        {"분위": f"{q}%", "이웃거리": float(np.percentile(tr[col], q)),
         "유사도 환산": 1 - float(np.percentile(tr[col], q)), "임계값": q == PCT}
        for q in (10, 25, 50, 75, 90, 95, 99)])


def t1_table(tr: pd.DataFrame, te: pd.DataFrame, t: float) -> pd.DataFrame:
    """Test1 을 범위 안/밖으로 갈라 본 성능."""
    from sklearn.metrics import average_precision_score as ap
    from sklearn.metrics import roc_auc_score

    cut = cutoff(tr[f"거리k{K}"])
    te = te.copy()
    te["범위 밖"] = outside(te, cut)
    rows = []
    for name, s in (("전체", te), ("범위 안", te[~te["범위 밖"]]),
                    ("범위 밖", te[te["범위 밖"]]),
                    ("└ 거리만", te[te[f"거리k{K}"] > cut]),
                    ("└ 디스크립터만", te[te.get("범위밖_디스크립터", False)
                                    & (te[f"거리k{K}"] <= cut)])):
        y, p = s.y.to_numpy(), s.p.to_numpy()
        pred = p >= t
        tp = int((pred & (y == 1)).sum())
        fn = int((~pred & (y == 1)).sum())
        fp_ = int((pred & (y == 0)).sum())
        two = 0 < y.sum() < len(y)
        rows.append({"구분": name, "n": len(s), "비율": len(s) / len(te),
                     "양성": int(y.sum()), "양성비": float(y.mean()),
                     "오분류율": float(s.오분류.mean()),
                     "AUPRC": ap(y, p) if two else np.nan,
                     "AUROC": roc_auc_score(y, p) if two else np.nan,
                     "Recall": tp / (tp + fn) if tp + fn else np.nan,
                     "Precision": tp / (tp + fp_) if tp + fp_ else np.nan,
                     "TP": tp, "FP": fp_, "FN": fn})
    return pd.DataFrame(rows)


# ══════════════════════════════════════════════════════════════════
#  5부 · 범위 밖 처리 — 확정된 운영 규칙과 그 근거
# ══════════════════════════════════════════════════════════════════

def decide(p, dist, t: float, cut: float, policy: str = POLICY,
           desc_out=None) -> pd.DataFrame:
    """**새 분자에 대한 최종 판정.** 켐토피아가 부를 함수는 이것이다.

    `검토` 규칙 · 점수는 그대로 내고 「범위 밖」을 표시한 뒤, 범위 밖이면 점수와
    무관하게 검토 대상에 올린다. 점수를 숨기지 않는 이유는 쓰이는 도구들이
    그렇게 하기 때문이고(문서부), 점수에 판정을 맡기지 않는 이유는 범위 밖에서
    점수가 순서를 매기는지 확인되지 않았기 때문이다.
    """
    p, dist = np.asarray(p, float), np.asarray(dist, float)
    out = dist > cut
    if desc_out is not None:                 # 기준 ② · 둘의 OR 이 범위 밖이다
        out = out | np.asarray(desc_out, bool)
    if policy == "검토":
        review = (p >= t) | out
    elif policy == "표시":
        review = p >= t
    elif policy == "제외":
        review = (p >= t) & ~out
    else:
        raise ValueError(f"모르는 규칙 · {policy!r} (가능 · 검토/표시/제외)")
    return pd.DataFrame({
        "점수": p, "이웃거리": dist,
        "거리 초과": dist > cut,
        "디스크립터 범위 밖": (np.asarray(desc_out, bool) if desc_out is not None
                         else np.zeros(len(p), bool)),
        "범위 밖": out,
        "검토 대상": review,
        "사유": np.where(out & (p < t), "범위 밖",
                        np.where(review, "점수", ""))})


def policy_table(tr: pd.DataFrame, on: pd.DataFrame, t: float) -> pd.DataFrame:
    """세 규칙을 적용하면 검토량과 놓침이 어떻게 움직이는가.

    **이 표는 모델 성능이 아니다** — 규칙 비교다.

    `on` 에 무엇을 넣는가
      Train 축  OOF 예측으로 잰다. 규칙을 **고르는 근거**는 이쪽을 쓴다 —
                Test1 을 보고 규칙을 고르면 그 자료가 더는 평가에 쓸 수 없다.
      Test1 축  Train 에서 고른 규칙이 안 본 자료에서도 같은 모양인지 **확인**용.
    """
    cut = cutoff(tr[f"거리k{K}"])
    y, pos = on.y.to_numpy(), on.y.to_numpy() == 1
    te = on
    rows = []
    for pol, name in (("표시", "표시만 (점수대로 판정)"),
                      ("검토", "범위 밖은 점수와 무관하게 검토"),
                      ("제외", "범위 밖은 예측도 검토도 안 함")):
        d = decide(te.p, te[f"거리k{K}"], t, cut, pol,
                   te.get("범위밖_디스크립터"))
        r = d["검토 대상"].to_numpy()
        tp, fp = int((r & pos).sum()), int((r & ~pos).sum())
        fn = int((~r & pos).sum())
        rows.append({
            "규칙": name, "확정": pol == POLICY,
            "검토 대상": int(r.sum()), "검토 비율": float(r.mean()),
            "TP": tp, "FP": fp, "놓침(FN)": fn,
            "Recall": tp / (tp + fn), "Precision": tp / (tp + fp),
            "F2": 5 * tp / (5 * tp + 4 * fn + fp),
            "성능 보고 범위": 1.0 if pol != "제외"
            else float((te[f"거리k{K}"] <= cut).mean())})
    return pd.DataFrame(rows)


def evidence(tr: pd.DataFrame, on: pd.DataFrame,
             n: int = BOOT) -> pd.DataFrame:
    """규칙을 그렇게 정한 근거 두 줄. 분자 부트스트랩으로 구간을 잰다.

    `on` · Train 축이면 OOF 로, Test1 축이면 저장된 예측으로 잰다.

    ① 범위 밖이 더 틀리는 것이 표본 탓인가 — 아니라면 표시할 값어치가 있다
    ② 범위 밖에서도 점수가 순서를 매기는가 — 아니라면 점수에 판정을 맡길 수 없다
    """
    from sklearn.metrics import roc_auc_score

    cut = cutoff(tr[f"거리k{K}"])
    te = on
    out = outside(te, cut).to_numpy()
    y, p, err = te.y.to_numpy(), te.p.to_numpy(), te.오분류.to_numpy()
    rng = np.random.default_rng(C.SEED)

    gaps = []
    for _ in range(n):
        i = rng.integers(0, len(te), len(te))
        o = out[i]
        if o.sum() >= 5 and (~o).sum() >= 5:
            gaps.append(err[i][o].mean() - err[i][~o].mean())
    aucs = []
    for _ in range(n):
        i = rng.integers(0, int(out.sum()), int(out.sum()))
        if len(set(y[out][i])) == 2:
            aucs.append(roc_auc_score(y[out][i], p[out][i]))

    def row(name, val, b, reads):
        lo, hi = np.percentile(b, [2.5, 97.5])
        return {"항목": name, "값": val, "95% 하한": lo, "95% 상한": hi,
                "부트스트랩 n": len(b), "읽는 법": reads}

    return pd.DataFrame([
        row("범위 밖 − 범위 안 오분류율", err[out].mean() - err[~out].mean(), gaps,
            "0 을 포함하지 않으면 범위 밖이 더 틀리는 것이 표본 탓이 아니다"),
        row("범위 밖에서의 AUROC", roc_auc_score(y[out], p[out]), aucs,
            "0.5 를 포함하면 범위 밖에서 점수가 순서를 매기는지 말할 수 없다"),
    ])


#: 참고한 문헌과 선행 도구. **출처마다 세 칸** — 원문 요지 / 가져온 것 / 우리가 바꾼 것.
#: 보고서와 같은 파일에 실린다. 이 표를 고치지 않고 위의 상수를 바꾸면 안 된다.
SOURCES = [
    dict(번호="①", 갈래="적용범위", 출처="Sahigara 2012",
         서지="Comparison of Different Approaches to Define the Applicability "
              "Domain of QSAR Models. Molecules 2012, 17(5), 4791-4810. "
              "doi:10.3390/molecules17054791",
         원문="AD 를 정하는 방법을 네 갈래로 나눈다 — 디스크립터 값 범위(range) · "
              "기하학적(geometric) · 거리 기반(distance-based) · "
              "확률밀도 기반(probability density).",
         가져온="우리 방식이 distance-based 라고 말할 수 있는 근거. "
                "QMRF §5 에 「어떤 종류의 방법인가」를 적어야 해서 필요하다.",
         바꾼="없음. 분류를 인용만 한다.", 확인="공개본 직접 확인"),
    dict(번호="②", 갈래="적용범위", 출처="Sahigara 2013",
         서지="Defining a novel k-nearest neighbours approach to assess the "
              "applicability domain of a QSAR model for reliable predictions. "
              "J Cheminform 2013, 5:27. doi:10.1186/1758-2946-5-27",
         원문="두 가지가 따로 있다. (1) 새로 제안한 방법 — 학습 분자마다 임계값을 "
              "따로 둔다. 각 분자의 k개 이웃 평균거리 분포에서 Q1·Q3 와 1.5×IQR "
              "위쪽 울타리로 기준값을 잡고, 그 안에 드는 이웃 거리의 평균을 그 "
              "분자의 임계값으로 삼는다. 시험 분자는 어느 한 학습 분자의 임계값 "
              "안에만 들면 범위 안이다. k 는 Monte Carlo 검증으로 고른다(사례 15). "
              "(2) 비교 기준으로 쓴 「고전적 kNN」 — k개 이웃까지의 평균 거리에 "
              "학습셋 분포의 95분위를 공통 임계값으로 쓴다. k = 5. 95분위를 쓴 "
              "이유를 논문이 직접 적는다 — 임계값을 정하는 규칙이 기존 문헌에 "
              "엄격하게 정해진 것이 없어서다.",
         가져온="(2) 고전적 kNN 을 그대로 쓴다. K=5 도 PCT=95 도 거기서 온다. "
                "「95%가 관행이다」가 아니라 이 논문이 이 방법에 쓴 값이라는 것이 "
                "근거의 전부다.",
         바꾼="(1) 새 제안은 쓰지 않았다. ① k 를 1·3·5·10 으로 바꿔도 Test1 범위 "
              "밖이 3.6~4.3% 로 같아 k 를 최적화할 실익이 없었다. ② 분자마다 "
              "임계값이 다르면 「평균 거리 0.749 초과」 한 줄로 설명되지 않는다 — "
              "QMRF §5 에 적을 임계값이 하나여야 한다. / 거리를 재는 지문은 논문이 "
              "고정하지 않아 우리가 골랐다 — ECFP4 2,048비트 (모델 피처인 MorF1024 "
              "는 빈도 접기를 거쳐 유사도에 맞지 않아 일부러 다른 지문을 썼다).",
         확인="공개본 직접 확인"),
    dict(번호="③", 갈래="예측 신뢰도", 출처="Sheridan 2012",
         서지="Three Useful Dimensions for Domain Applicability in QSAR Models "
              "Using Random Forest. J Chem Inf Model 2012, 52(3), 814-823. "
              "doi:10.1021/ci300004n",
         원문="신뢰도를 학습셋과의 유사도 하나로만 보던 것에 둘을 더한다 — 랜덤포레스트 "
              "나무들 사이 예측의 흩어짐(작을수록 정확하다)과 예측값 자체(값의 어떤 "
              "구간은 본래 더 맞히기 쉽다). 교차검증 오차를 세 축으로 자른 3차원 구간 "
              "배열에 저장해 두고, 새 분자가 떨어지는 칸의 값을 기대 오차로 쓴다.",
         가져온="「예측 신뢰도」의 구조 전체 — 축을 분위수로 자르고, 칸마다 학습셋 "
                "오차를 적어 두고, 새 분자는 떨어진 칸의 값을 읽는다 "
                "(grid() · expected()).",
         바꾼="세 축이 아니라 두 축이다. 유사도는 ②의 적용범위로 따로 뺐다 — 합치면 "
              "「범위 밖이라 걸린 것」과 「나무 의견이 갈려서 걸린 것」을 구분해 말할 "
              "수 없고, 3축 3등분이면 27칸이라 표본 30개 미만인 칸이 생긴다. "
              "**이 축소는 우리 판단이다** — ④가 그러라고 적었다고 확인하지 못했다. / "
              "등분 수 3 도 우리가 골랐다 (2·3·4·5 를 견줘 5등분부터 표본 부족 칸이 "
              "2개 생긴다).",
         확인="출판사 쪽이 막혀 초록·서지만 확인"),
    dict(번호="④", 갈래="예측 신뢰도", 출처="Sheridan 2013",
         서지="Using Random Forest To Model the Domain Applicability of Another "
              "Random Forest Model. J Chem Inf Model 2013, 53(11), 2837-2850.",
         원문="③의 후속. 구간표 대신 예측 오차 자체를 또 하나의 랜덤포레스트로 "
              "모델링한다.",
         가져온="없다. 같은 문제를 다른 방식으로 푼 선행 사례로만 적는다.",
         바꾼="우리는 구간표(③)를 썼다 — 칸마다 숫자가 적혀 있어 받는 쪽이 열어 볼 수 "
              "있고, 오차 모델을 하나 더 두면 그것도 검증 대상이 된다.",
         확인="서지만 확인 · **내용을 근거로 쓴 곳 없음**"),
    dict(번호="⑤", 갈래="범위 밖 처리", 출처="OECD 원칙 3 · QMRF §5",
         서지="OECD Guidance Document on the Validation of (Q)SAR Models — "
              "검증 원칙 3 (defined applicability domain)",
         원문="모델에는 정의된 적용범위가 있어야 하고, 보고서에는 재는 방법 · 임계값 · "
              "범위 밖일 때 무엇을 하는지를 적어야 한다.",
         가져온="보고 항목의 뼈대. 「정의」 시트가 그 세 가지를 각각 한 줄로 채우도록 "
                "만들어져 있다.",
         바꾼="없음.", 확인="표준 문서"),
    dict(번호="⑥", 갈래="범위 밖 처리", 출처="ProtoPRED (ProtoQSAR S.L.)",
         서지="켐토피아가 벤치마크한 상용 플랫폼. 로컬 사본 · "
              "참고자료_ProtoPRED/출력예제/QPRF_예제.pdf (Ames 변이원성 모델)",
         원문="§6.1.b AD 를 네 가지로 재고 하나라도 어긋나면 범위 밖 — Tanimoto-Jaccard "
              "유사도 · Euclidean 거리 · leverage(3p/n) · 디스크립터 범위. 같은 절, "
              "Tanimoto 기준값 0.528 은 외부 집합의 10%에 해당하는 값. §7.4 유사물질 "
              "기준값 0.575 는 25,000개 분자 분포의 95% 분위. §7.6 예측을 숨기지 "
              "않는다 — AD 는 신뢰도 9항목 중 한 항목이고, 기준의 75%/50%/25% 를 "
              "채우면 Highly reliable / Reliable / Lowly reliable 로 적는다. "
              "§7.4 유사물질 10개와 그 근방 모델 정확도(local performance)를 같이 싣는다.",
         가져온="둘. ① 임계값을 분포의 백분위로 잡는 관행 (0.528 = 10%분위 · "
                "0.575 = 95%분위) — 우리 95분위가 지어낸 방식이 아니라는 근거. "
                "② 범위 밖이어도 점수를 낸다 — 우리 규칙의 앞쪽 절반이 여기서 왔다.",
         바꾼="AD 방법이 네 가지가 아니라 하나(거리)다 — 그만큼 우리 범위 판정이 "
              "느슨하다. 유사물질 10개와 local performance 는 아직 안 한다(다음 단계). "
              "ProtoPRED 은 표시에서 끝나지만 우리는 검토 대상에 올리는 것까지 "
              "규칙으로 둔다.",
         확인="프로젝트 안의 PDF 직접 확인"),
    dict(번호="⑦", 갈래="범위 밖 처리", 출처="OPERA (US EPA) · Mansouri 2018",
         서지="OPERA models for predicting physicochemical properties and "
              "environmental fate endpoints. J Cheminform 2018, 10:10. "
              "doi:10.1186/s13321-018-0263-1",
         원문="AD 를 두 갈래로 낸다 — 전역은 leverage 로 재고 임계값 3p/n 을 넘으면 "
              "범위 밖(안·밖 둘 중 하나), 지역은 최근접 5개 이웃으로 0~1 연속 지수를 "
              "낸다. 읽는 규칙을 같이 준다 — 전역 밖이면서 지역 지수 < 0.4 면 신뢰할 수 "
              "없고, 0.4~0.6 주의, > 0.6 이면 쓸 수 있다. 예측값은 그대로 낸다 — "
              "CompTox 화면에 지역 지수 0.11 짜리 예측도 표시된다.",
         가져온="안·밖 판정과 연속 지수를 따로 두고 둘 다 예측 옆에 싣는 모양. "
                "우리 「범위 밖 표시」 + 「신뢰도 구간」 두 갈래가 같은 구조다.",
         바꾼="leverage 를 쓰지 않는다 — 디스크립터 공간의 선형 가정에 기댄 값인데 우리 "
              "모델은 1,186차원에 지문이 섞여 있어 맞지 않는다. 대신 거리 기반(②).",
         확인="공개본 직접 확인"),
    dict(번호="⑧", 갈래="범위 밖 처리", 출처="VEGA · Benfenati 2023",
         서지="The VEGA Tool to Check the Applicability Domain Gives Greater "
              "Confidence in the Prediction of In Silico Models. "
              "Int J Mol Sci 2023. PMC10298077",
         원문="여러 하위 지수를 묶어 0~1 의 적용범위 지수(ADI)를 낸다. 저자들의 경험상 "
              "0.85 초과 high · 0.75~0.85 moderate · 0.75 미만 low 이며 끝점마다 다를 "
              "수 있다고 적는다. 별 1~3개로 표시하고, ADI 가 낮아도 예측값을 같이 "
              "싣는다 (ADI 0.309 인 예시에도 예측값이 적혀 있다).",
         가져온="⑥·⑦ 과 같은 확인 — 낮은 신뢰도도 예측과 함께 낸다. 세 도구가 모두 "
                "같으므로 「예측을 숨기지 않는다」를 관행으로 적을 수 있다.",
         바꾼="여러 지수를 하나로 묶지 않는다 — 묶으면 어느 쪽 때문에 낮은지 말할 수 "
              "없다.", 확인="공개본 직접 확인"),
    dict(번호="⑨", 갈래="범위 밖 처리", 출처="Conformal prediction · Norinder 2014",
         서지="Introducing Conformal Prediction in Predictive Modeling: A "
              "Transparent and Flexible Alternative to Applicability Domain "
              "Determination. J Chem Inf Model 2014, 54(6), 1596-1603. "
              "doi:10.1021/ci5001168",
         원문="유의수준을 정하면 분자마다 예측 집합이 나온다. 집합이 비면 어느 쪽도 "
              "아니라는 뜻이고, 둘 다 들어 있으면 가리지 못했다는 뜻이다. "
              "OECD (Q)SAR 원칙을 만족하는 틀이라고 적는다.",
         가져온="없다. **검토했으나 쓰지 않았다.**",
         바꾼="「예측 안 냄」이 제대로 정의된 출력인 유일한 설계라 우리 질문에 가장 맞는 "
              "방법이지만, 보정셋(calibration set)을 따로 떼어 모델을 다시 설계해야 "
              "한다. Test1 을 이미 한 번 쓴 시점이라 다시 설계할 수 없다. 다음 과제.",
         확인="공개본 직접 확인"),
]


def sources() -> pd.DataFrame:
    """참고한 문헌과 선행 도구. **보고서와 같은 파일에 실린다.**

    따로 두면 보고서만 받은 사람이 출처를 볼 수 없다. 그래서 엑셀의 한 시트이자
    덱의 부록이고, 둘 다 이 표 하나에서 나온다.
    """
    return pd.DataFrame(SOURCES).rename(columns={
        "원문": "원문 요지", "가져온": "가져온 것", "바꾼": "우리가 바꾼 것",
        "확인": "확인 경로"})


def defn(t: float, cut: float, tr: pd.DataFrame) -> pd.DataFrame:
    """확정 정의를 글로. **이 표가 QMRF §5 에 그대로 들어간다.**"""
    return pd.DataFrame([
        {"항목": "Train n", "값": len(tr)},
        {"항목": "적용범위 · 재는 값",
         "값": f"ECFP4(Morgan radius {FP_RADIUS} · {FP_BITS}비트) 기준 최근접 Train "
               f"분자 {K}개까지의 평균 Tanimoto 거리"},
        {"항목": "적용범위 · 임계값",
         "값": f"{cut:.3f} — Train {len(tr):,}개의 같은 값 분포에서 {PCT}분위"},
        {"항목": "적용범위 · 재는 값 ②",
         "값": f"모델이 쓰는 디스크립터 {len(DESC)}개 중 하나라도 Train 의 최소~최대 "
               "밖인가. 맞출 값이 없다 — Train 의 최솟값·최댓값이 전부다. "
               "계산되지 않은 값은 검사에서 뺀다"},
        {"항목": "적용범위 · 판정",
         "값": f"**두 기준의 OR** — 평균 거리 > {cut:.3f} 이거나 디스크립터가 "
               "Train 범위 밖이면 범위 밖"},
        {"항목": "적용범위 · 범위 밖 처리",
         "값": "점수는 그대로 내고 「범위 밖」을 표시한 뒤, 점수와 무관하게 검토 "
               "대상에 올린다 (code/ad.py 의 POLICY · decide())"},
        {"항목": "적용범위 · 출처",
         "값": "① Sahigara 2013 (J Cheminform 5:27) 의 고전적 kNN 비교 기준 · k개 "
               "이웃 평균거리 + Train 분포 95분위 (2012 Molecules 17:4791 분류의 "
               "distance-based) · ② ProtoPRED QPRF §6.1.b 가 쓰는 네 방법 중 "
               "「디스크립터 범위」. leverage 는 선형 가정이라 넣지 않았다"},
        {"항목": "적용범위 · Train 쪽 계산",
         "값": "random CV fold 규율 — 각 분자의 이웃은 그 분자가 빠진 학습부 4/5"},
        {"항목": "신뢰도 · 재는 값",
         "값": f"{len(AXES)}축 — 나무별 예측의 표준편차(나무SD) × 예측값"},
        {"항목": "신뢰도 · 구간",
         "값": f"각 축을 Train 분위수로 {NB}등분 → {NB * NB}칸 · 칸마다 Train "
               f"오분류율을 적어 둔다 (분자 {MIN_N}개 미만인 칸은 전체 평균)"},
        {"항목": "신뢰도 · 출처",
         "값": "Sheridan 2012 (JCIM 52:814) 의 구간표 · 그 논문의 세 축 중 둘만 "
               "쓴다 (유사도는 적용범위로 뺐다 — 축소는 우리 판단)"},
        {"항목": "오분류 기준 임계값",
         "값": f"{t:.10f} — 최종선정.xlsx 「최종」에서 읽는다. 여기서 정하지 않는다"},
        {"항목": "Test1 취급",
         "값": "분할 파일을 다시 읽지 않는다 — mol_id·라벨·예측은 "
               "outputs/예측/test1_예측.parquet 에서 온다"},
    ])


# ══════════════════════════════════════════════════════════════════

def main(a) -> None:
    final = B.spec_of()
    t = float(final.임계값)
    tr, te = axes(a.again)
    trf, tef, hit = range_flags()
    tr, te = tr.merge(trf, on=C.KEY), te.merge(tef, on=C.KEY)
    tr["오분류"], te["오분류"] = miscls(tr, t), miscls(te, t)

    oof = pd.read_parquet(
        C.PRED / "oof_tune_random"
        / f"{final.모델}-c{int(final.칸):02d}__{final.조합}.parquet")
    m = tr.merge(oof[[C.KEY, "p"]], on=C.KEY, suffixes=("", "_저장"))
    gap = float((m.p - m.p_저장).abs().max())
    print(f"\n저장된 random OOF {len(m):,}행과 대조 · 최대 절대차 {gap:.2e} "
          f"{'(머신 입실론 수준)' if gap < 1e-12 else '★ 너무 크다'}")
    if gap >= 1e-12:
        raise SystemExit("fold 재적합이 저장된 OOF 와 다르다 — 쓰면 안 된다")

    cut = cutoff(tr[f"거리k{K}"])
    d, kt = defn(t, cut, tr), k_table(tr, te, t)
    gt, nt, t1 = grid_table(tr, te), nb_table(tr, te), t1_table(tr, te, t)
    pt, ev = policy_table(tr, te, t), evidence(tr, te)
    pt_tr, ev_tr = policy_table(tr, tr, t), evidence(tr, tr)

    C.REPORT.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(OUT_XLSX, engine="openpyxl") as w:
        d.to_excel(w, sheet_name="정의", index=False)
        dist_table(tr).to_excel(w, sheet_name="Train 거리분포", index=False)
        kt.to_excel(w, sheet_name="k 민감도", index=False)
        t1.to_excel(w, sheet_name="Test1 범위", index=False)
        hit.to_excel(w, sheet_name="디스크립터 범위", index=False)
        pt_tr.to_excel(w, sheet_name="범위 밖 처리(Train)", index=False)
        ev_tr.to_excel(w, sheet_name="처리 근거(Train)", index=False)
        pt.to_excel(w, sheet_name="범위 밖 처리", index=False)
        ev.to_excel(w, sheet_name="처리 근거", index=False)
        gt.to_excel(w, sheet_name="신뢰도 구간표", index=False)
        nt.to_excel(w, sheet_name="구간수 민감도", index=False)
        sources().to_excel(w, sheet_name="출처", index=False)
        T2.env_table().to_excel(w, sheet_name="환경", index=False)

    print(f"\n━━━ 확정 정의 · 두 기준의 OR")
    print(f"  ① 이웃 거리 · k={K} · {PCT}분위 → 임계값 {cut:.3f} "
          f"(유사도로는 {1 - cut:.3f})")
    print(f"  ② 디스크립터 {len(DESC)}개가 Train 최소~최대 밖 · "
          f"Train(fold 규율) {int(tr.범위밖_디스크립터.sum()):,}건 · "
          f"Test1 {int(te.범위밖_디스크립터.sum()):,}건")
    print("\n━━━ k 민감도")
    print(kt.round(3).to_string(index=False))
    print("\n━━━ Test1 범위 안/밖")
    print(t1.round(3).to_string(index=False))
    print(f"\n━━━ 범위 밖 처리 · 확정 규칙 「{POLICY}」 · Train OOF 5,631")
    print(pt_tr.round(3).to_string(index=False))
    print("  ↑ 규칙을 고른 근거는 이쪽이다 — Train 만 보고 정했다")
    print("\n━━━ 그렇게 정한 근거 · Train OOF")
    print(ev_tr.round(3).to_string(index=False))
    print(f"\n━━━ 같은 규칙을 Test1 에 적용하면 (확인용)")
    print(pt.round(3).to_string(index=False))
    print("  ↑ 모델 성능이 아니다. 보고하는 성능은 test1_최종평가.xlsx 하나뿐이다")
    print(f"\n━━━ 신뢰도 구간표 {NB}×{NB} · 기대↔실측 상관 {corr(gt):+.3f}")
    print(gt.round(3).to_string(index=False))
    print("\n━━━ 구간 수 민감도")
    print(nt.round(3).to_string(index=False))
    print(f"\n{OUT_XLSX}")


if __name__ == "__main__":
    ap_ = argparse.ArgumentParser()
    ap_.add_argument("--again", action="store_true",
                     help="캐시를 버리고 다시 계산 (fold 5회 재적합)")
    main(ap_.parse_args())
