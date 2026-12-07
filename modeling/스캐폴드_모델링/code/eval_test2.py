"""Test2 282개로 최종 후보를 겨룬다. **Test1 은 읽지 않는다.**

왜 Test2 만인가
  Test1 은 최종 보고용으로 봉인한다. 후보를 고르는 데 쓴 자료로 최종 성능을
  보고하면 그 수치는 낙관 쪽으로 치우친다. 비교는 Test2 에서 하고,
  Test1 은 **모든 결정이 끝난 뒤 한 번만** 연다.
  이 모듈은 분할 파일을 읽자마자 test2 행만 남기고 나머지를 버린다.

무엇을 겨루나
  튜닝 422칸에서 **(분할, 모델)마다 최고 칸**을 꺼낸다. 두 분할이 같은 칸을
  고른 모델(xgb · svm)은 겨룰 상대가 없어 한 번만 돌린다. 칸이 갈린
  모델(lr · rf)만 random 선택 ↔ scaffold 선택의 맞대결이 된다.

어떻게 재나
  Train 5,631 전체로 한 번 적합 → Test2 282 예측. CV 가 아니므로
  xgb 의 scale_pos_weight 는 Train 전체에서 계산된다(evaluate.SPW_SCOPE 'train').
  AUPRC 의 불확실성은 층화 분자 부트스트랩 2,000회로 낸다 —
  맞대결은 **같은 재표본에서** 둘을 재어 짝지어 뺀다(bootstrap_band.py 와 같은 방식).

출력 · outputs/보고서/test2_비교.xlsx (「환경」 시트에 판본을 남긴다)
       outputs/test2_예측.parquet
환경 · README §9 의 조건 (Python 3.12.0 · xgboost 3.4.1 등) — 본 실행과 같아야 한다
사용 · python code/eval_test2.py [--boot 2000]
"""
from __future__ import annotations

import os

#: 튜닝과 같은 BLAS 스레드 수. pandas·numpy 를 들이기 전에 정해야 먹는다.
_T = os.environ.get("CAP_THREADS", "5")
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, _T)

import argparse  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import average_precision_score  # noqa: E402

import analyze_tune as AT  # noqa: E402
import common as C  # noqa: E402
import evaluate as E  # noqa: E402
import featureset as F  # noqa: E402
import hyperparams as HP  # noqa: E402
import pipeline as P  # noqa: E402
import runner as R  # noqa: E402

SPLIT_CSV = C.DATA / "test" / "test1_test2_split_v1.csv"
N_TEST2 = 282
METRIC = "oof_AUPRC"
MODELS = ["lr", "rf", "xgb", "svm"]
N_JOBS = 5                      # 튜닝과 같게. xgb 는 n_jobs 가 결과를 바꾼다


# ══════════════════════════════════════════════════════════════════
#  1부 · Test2 읽기 — test1 은 메모리에 남기지 않는다
# ══════════════════════════════════════════════════════════════════

def load_test2() -> pd.DataFrame:
    """Test2 282 + 조합이 쓸 모든 열. `featureset.load()` 의 Test2 판."""
    sp = pd.read_csv(SPLIT_CSV)
    sp = sp[sp.test_split_v2 == "test2"].copy()      # ← 여기서 test1 을 버린다
    assert len(sp) == N_TEST2, f"Test2 가 {N_TEST2} 가 아니다 · {len(sp)}"
    ids = set(sp[C.KEY])

    idx = C.load_index()
    smi = idx.loc[idx[C.KEY].isin(ids), [C.KEY, C.SMILES]]

    prep = pd.read_parquet(C.DATA / "features" / "prepared.parquet",
                           columns=[C.KEY] + F.prepared_columns())
    prep = prep[prep[C.KEY].isin(ids)]

    need = F.blocks()["D"]["D185"]
    d = pd.read_parquet(C.DATA / "features" / "B_디스크립터184_계산값.parquet",
                        columns=[C.KEY] + need)
    d = d[d[C.KEY].isin(ids)]

    out = sp.merge(smi, on=C.KEY).merge(prep, on=C.KEY).merge(d, on=C.KEY)
    assert len(out) == N_TEST2, f"조인으로 행이 바뀌었다 → {len(out)}"
    miss = [c for c in F.all_columns() if c not in out.columns]
    assert not miss, f"조합이 쓸 열이 빠졌다 · {miss[:5]}"
    return out.reset_index(drop=True)


# ══════════════════════════════════════════════════════════════════
#  2부 · 겨룰 설정 고르기
# ══════════════════════════════════════════════════════════════════

def contenders() -> pd.DataFrame:
    """(분할, 모델)마다 튜닝 최고 칸. 같은 칸을 골랐으면 맞대결이 아니다."""
    d = AT.load()
    rows = []
    for cv in ("random", "scaffold"):
        s = d[d.cv == cv]
        for mo in MODELS:
            g = s[s.model == mo]
            r = g.loc[g[METRIC].idxmax()]
            rows.append({"고른 분할": cv, "model": mo, "combo": r.combo,
                         "칸": int(r.칸), "명목차원": int(r.명목차원),
                         "CV AUPRC": float(r[METRIC]),
                         "CV fold평균": float(r.AUPRC_mean), "설정": r.설정})
    t = pd.DataFrame(rows)
    t["누가 골랐나"] = (t.groupby(["model", "combo", "칸"])["고른 분할"]
                        .transform(lambda s: " + ".join(sorted(s))))
    t["맞대결"] = t.groupby("model")["칸"].transform("nunique") > 1
    return t


def params_of(model: str, cell: int) -> dict:
    for c in HP.cells(model):
        if c["no"] == cell:
            return dict(c["params"])
    raise SystemExit(f"{model} 격자에 칸 {cell} 이 없다")


# ══════════════════════════════════════════════════════════════════
#  3부 · Train 전체 적합 → Test2 예측
# ══════════════════════════════════════════════════════════════════

def fit_predict(tr: pd.DataFrame, te: pd.DataFrame, spec: dict,
                model: str, params: dict) -> np.ndarray:
    Xtr, ytr, mor = F.xy(tr, spec)
    Xte, _, _ = F.xy(te, spec)
    p = dict(params)
    if model in R.TAKES_N_JOBS:
        p["n_jobs"] = N_JOBS
    pipe = P.make_pipeline(model, Xtr, mor, params=p)
    pipe.fit(Xtr, ytr)
    return pipe.predict_proba(Xte[Xtr.columns])[:, 1]


# ══════════════════════════════════════════════════════════════════
#  4부 · 층화 분자 부트스트랩 — 홀로 보는 구간 · 맞대결 차이
# ══════════════════════════════════════════════════════════════════

def boot_matrix(y: np.ndarray, pm: np.ndarray, n: int, seed: int = C.SEED):
    """재표본 n개 × 설정 k개 AUPRC. **같은 재표본**을 모든 설정에 쓴다."""
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    out = np.empty((n, pm.shape[1]))
    for b in range(n):
        k = np.concatenate([rng.choice(pos, pos.size, True),
                            rng.choice(neg, neg.size, True)])
        yb = y[k]
        for j in range(pm.shape[1]):
            out[b, j] = average_precision_score(yb, pm[k, j])
    return out


# ══════════════════════════════════════════════════════════════════
#  5부 · 골격 신규 여부 — Test2 는 어느 집단을 재는가
# ══════════════════════════════════════════════════════════════════

def train_scaffolds() -> set[str]:
    """Train 5,631 의 Murcko 골격. `build_scaffold_folds.py` 가 남긴 것을 읽는다."""
    tr = pd.read_csv(C.DATA / "train" / "scaffold_cv_fold_assignment_v1.csv")
    return set(tr.murcko_scaffold)


def test2_novel(te: pd.DataFrame) -> np.ndarray:
    """Test2 분자마다 '학습에 없던 골격인가'. 골격 계산은 fold 만들 때와 같은 함수."""
    from build_scaffold_folds import NOSCAF, murcko
    sc = murcko(te[C.SMILES])
    sc = sc.where(sc != "", NOSCAF)
    return (~sc.isin(train_scaffolds())).to_numpy()


def cv_mix() -> pd.DataFrame:
    """두 CV 검증부는 각각 어느 집단인가 — Test2 와 같은 자로 잰다.

    scaffold 는 정의상 새 골격 100% 다. random 은 fold 마다 24~30% 로,
    **Test2 와 거의 같은 구성**이다. 그래서 Test2 만으로는 두 설계를 가릴 수 없다.
    """
    sca = pd.read_csv(C.DATA / "train" / "scaffold_cv_fold_assignment_v1.csv",
                      usecols=[C.KEY, "murcko_scaffold", "scaffold_cv_fold"])
    rn = pd.read_csv(C.DATA / "train" / "random_cv_fold_assignment_v1.csv",
                     usecols=[C.KEY, "random_cv_fold", C.TARGET]).merge(sca, on=C.KEY)
    rows = []
    for name, col in (("random CV 검증부", "random_cv_fold"),
                      ("scaffold CV 검증부", "scaffold_cv_fold")):
        n = new = pos = 0
        for k in sorted(rn[col].unique()):
            va, fit = rn[rn[col] == k], set(rn.loc[rn[col] != k, "murcko_scaffold"])
            nv = ~va.murcko_scaffold.isin(fit)
            n += len(va); new += int(nv.sum()); pos += int(va[C.TARGET].sum())
        rows.append({"집단": name, "n": n, "기존 골격": n - new, "새 골격": new,
                     "새 골격 비율": new / n, "양성": pos})
    return pd.DataFrame(rows)


def env_table() -> pd.DataFrame:
    """**어느 환경에서 돌았는지**를 결과 파일에 남긴다.

    왜 남기는가 · 모델을 적합하는 코드는 라이브러리 판본에 따라 숫자가 달라진다.
    본 실행(`runner.write_meta`)은 meta.json 에 판본을 남기는데 이 모듈은 남기지
    않아, 다른 인터프리터로 돌린 것을 한동안 아무도 몰랐다. 같은 일이 반복되지
    않도록 결과 엑셀에 같이 적는다. 맞춰야 할 조건은 README §9 에 있다.
    """
    import platform
    import sys
    import sklearn
    import xgboost
    from rdkit import rdBase
    return pd.DataFrame([
        {"항목": "python", "값": sys.version.split()[0]},
        {"항목": "실행 파일", "값": sys.executable},
        {"항목": "platform", "값": platform.platform()},
        {"항목": "numpy", "값": np.__version__},
        {"항목": "pandas", "값": pd.__version__},
        {"항목": "scikit-learn", "값": sklearn.__version__},
        {"항목": "xgboost", "값": xgboost.__version__},
        {"항목": "rdkit", "값": rdBase.rdkitVersion},
        {"항목": "BLAS 스레드", "값": os.environ.get("OMP_NUM_THREADS", "?")},
        {"항목": "n_jobs", "값": str(N_JOBS)},
        {"항목": "SEED", "값": str(C.SEED)},
    ])


def adversarial_auc() -> float:
    """Train 과 Test2 를 **구분할 수 있는가**. 0.5 면 같은 분포에서 뽑힌 것이다.

    왜 보나 · Test2 로 두 CV 설계를 견주려면 Test2 가 어느 집단인지
             먼저 알아야 한다. 디스크립터 184종으로 Train/Test2 라벨을 맞혀 본다.
    """
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold, cross_val_predict

    cols = [c for c in F.blocks()["D"]["D185"] if c != "desc_imputed"]
    a = pd.read_parquet(C.DATA / "features" / "B_디스크립터184_계산값.parquet",
                        columns=[C.KEY] + cols)
    tr = set(pd.read_csv(C.DATA / "train" / "random_cv_fold_assignment_v1.csv",
                         usecols=[C.KEY])[C.KEY])
    sp = pd.read_csv(SPLIT_CSV)
    t2 = set(sp.loc[sp.test_split_v2 == "test2", C.KEY])
    del sp
    x = pd.concat([a[a[C.KEY].isin(tr)], a[a[C.KEY].isin(t2)]])
    lab = np.r_[np.zeros(len(tr)), np.ones(len(t2))]
    x = x[cols].fillna(x[cols].median())
    p = cross_val_predict(
        RandomForestClassifier(400, n_jobs=N_JOBS, random_state=C.SEED,
                               class_weight="balanced"),
        x, lab, cv=StratifiedKFold(5, shuffle=True, random_state=C.SEED),
        method="predict_proba")[:, 1]
    return float(roc_auc_score(lab, p))


def bias_table(te: pd.DataFrame, novel: np.ndarray) -> pd.DataFrame:
    """Test2 는 Train 과 어디서 다른가 · 새 골격 75개는 Test2 와 어디서 다른가.

    7장의 「scaffold CV 가 새 골격 성능을 맞혔다」는 **두 집단이 같을 때만** 성립한다.
    그 전제를 여기서 깬다 — 새 골격 부분집합은 비고리가 0% 다(구조상 그럴 수밖에
    없다. 비고리는 전부 NOSCAF 한 군으로 묶여 Train 에 이미 있으므로 「새 골격」이
    될 수 없다). scaffold CV 검증부는 그 비고리를 23.1% 품고 있다.
    """
    from build_scaffold_folds import NOSCAF, murcko
    tr = pd.read_csv(C.DATA / "train" / "random_cv_fold_assignment_v1.csv")
    sca = pd.read_csv(C.DATA / "train" / "scaffold_cv_fold_assignment_v1.csv",
                      usecols=[C.KEY, "murcko_scaffold"])
    tr = tr.merge(sca, on=C.KEY)
    sc = murcko(te[C.SMILES]).replace("", NOSCAF)
    sub = te[novel]

    def row(name, f):
        return {"축": name, "Train": f(tr, tr.murcko_scaffold),
                "Test2": f(te, sc), "Test2 새 골격 75": f(sub, sc[novel])}

    rows = [
        row("양성비 %", lambda d, s: d[C.TARGET].mean() * 100),
        row("High 라벨 %",
            lambda d, s: (d.label_confidence == "High").mean() * 100),
        row("비고리 %", lambda d, s: (s == NOSCAF).mean() * 100),
        {"축": "n", "Train": len(tr), "Test2": len(te), "Test2 새 골격 75": len(sub)},
        {"축": "Train/Test2 판별 AUC (0.5=같은 분포)", "Train": np.nan,
         "Test2": adversarial_auc(), "Test2 새 골격 75": np.nan},
    ]
    return pd.DataFrame(rows)


def novelty_table(y, pm, uniq, novel, n_boot) -> pd.DataFrame:
    """설정마다 · 전체 / 기존 골격 / 새 골격 AUPRC. 새 골격 구간도 같이 낸다.

    왜 보나 · Test2 는 기존 골격 73% 라 random CV 검증부와 구성이 같다.
             그 상태로는 두 CV 설계를 가릴 수 없다. **새 골격만 떼어** 재야
             scaffold CV 가 예측한 집단과 맞댈 수 있다.
    """
    rows = []
    for j, (_, r) in enumerate(uniq.iterrows()):
        p = pm[:, j]
        b = boot_matrix(y[novel], p[novel][:, None], n_boot)[:, 0]
        lo, hi = np.percentile(b, [2.5, 97.5])
        rows.append({"모델": r.model, "칸": int(r["칸"]),
                     "전체": average_precision_score(y, p),
                     "기존 골격": average_precision_score(y[~novel], p[~novel]),
                     "새 골격": average_precision_score(y[novel], p[novel]),
                     "새 골격 95% 하한": lo, "새 골격 95% 상한": hi,
                     "CV AUPRC(고른 쪽)": float(r["CV AUPRC"]),
                     "고른 분할": r["고른 분할"]})
    return pd.DataFrame(rows)


# ══════════════════════════════════════════════════════════════════
#  6부 · CV 추정값은 얼마나 흔들리나 — fold SD 가 아니라 구간으로
# ══════════════════════════════════════════════════════════════════

def group_boot(d: pd.DataFrame, n: int, seed: int = C.SEED) -> np.ndarray:
    """**골격 group 을 통째로** 재표본. 「다른 화학 계열이 뽑혔다면」 까지 반영한다.

    분자 단위 부트스트랩은 골격 구성을 고정한 채 분자만 바꾸므로, scaffold 설계가
    실제로 안고 있는 불확실성(어느 계열이 학습에 들어오는가)을 재지 못한다.
    """
    rng = np.random.default_rng(seed)
    gs = d.groupby("murcko_scaffold").indices
    keys = np.array(list(gs))
    y, p = d.y.to_numpy().astype(int), d.p.to_numpy()
    out = []
    for _ in range(n):
        k = np.concatenate([gs[keys[i]]
                            for i in rng.choice(len(keys), len(keys), True)])
        if y[k].min() == y[k].max():
            continue
        out.append(average_precision_score(y[k], p[k]))
    return np.array(out)


def cv_precision(uniq: pd.DataFrame, n_boot: int) -> pd.DataFrame:
    """저장해 둔 OOF 예측으로 **세 가지 흔들림**을 나란히 잰다.

      fold SD      fold 끼리 얼마나 다른가      ← 우리가 보고하는 값이 아니다
      분자 부트    같은 골격 구성에서의 구간
      골격 부트    계열이 바뀌었을 때까지의 구간 ← 진짜 불확실성
    """
    sca = pd.read_csv(C.DATA / "train" / "scaffold_cv_fold_assignment_v1.csv",
                      usecols=[C.KEY, "murcko_scaffold"])
    rows = []
    for _, r in uniq.iterrows():
        for cv in ("random", "scaffold"):
            f = (C.PRED / f"oof_tune_{cv}"
                 / f"{r.model}-c{int(r['칸']):02d}__{r.combo}.parquet")
            if not f.exists():
                continue
            d = pd.read_parquet(f).merge(sca, on=C.KEY)
            y, p = d.y.to_numpy().astype(int), d.p.to_numpy()
            fo = d.groupby("fold").apply(
                lambda s: average_precision_score(s.y, s.p), include_groups=False)
            # 고리 분자만 — Test2 의 「새 골격 75개」와 집단을 맞추기 위해.
            # 비고리는 전부 NOSCAF 한 군이라 Test2 에서 새 골격이 될 수 없다.
            from build_scaffold_folds import NOSCAF
            ring = d.murcko_scaffold != NOSCAF
            ring_ap = average_precision_score(d.loc[ring, "y"], d.loc[ring, "p"])
            mb = boot_matrix(y, p[:, None], n_boot)[:, 0]
            gb = group_boot(d, n_boot)
            mlo, mhi = np.percentile(mb, [2.5, 97.5])
            glo, ghi = np.percentile(gb, [2.5, 97.5])
            rows.append({"모델": r.model, "칸": int(r["칸"]), "분할": cv,
                         "pooled": average_precision_score(y, p),
                         "fold SD": fo.std(ddof=1),
                         "fold 최소": fo.min(), "fold 최대": fo.max(),
                         "고리만 pooled": ring_ap,
                         "분자부트 폭": mhi - mlo,
                         "골격부트 하한": glo, "골격부트 상한": ghi,
                         "골격부트 폭": ghi - glo})
    return pd.DataFrame(rows)


# ══════════════════════════════════════════════════════════════════
#  7부 · fold 흔들림이 pooled 값을 오염시킨다
# ══════════════════════════════════════════════════════════════════

def fold_contamination(uniq: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """pooled OOF 가 **fold 신분**을 맞혀서 번 몫이 얼마인가.

    pooled 는 fold 5개의 예측을 한 줄로 세워 채점한다. scaffold 에서는 fold 마다
    양성비(10.67%~34.33%)가 다르고 모델 출력 수준도 그에 맞춰 달라진다
    (상관 +0.96). 그러면 「fold 1이 아래, fold 3·5가 위」라는 순서가 저절로 생기고
    그게 맞아떨어져 점수를 번다. **화학이 아니라 fold 신분을 맞힌 몫**이다.

    배포 모델은 5,631개 전부로 학습하므로 특정 계열을 못 본 상태가 아니다.
    그 몫은 실전에서 재현되지 않는다 → **과대평가**.

    재는 법 · fold 안에서 백분위로 바꾼 뒤(= fold 간 수준차 제거) 다시 채점한다.
    """
    from scipy.stats import rankdata
    rows, detail = [], []
    for _, r in uniq.iterrows():
        for cv in ("random", "scaffold"):
            f = (C.PRED / f"oof_tune_{cv}"
                 / f"{r.model}-c{int(r['칸']):02d}__{r.combo}.parquet")
            if not f.exists():
                continue
            d = pd.read_parquet(f)
            y, p, fo = (d.y.to_numpy().astype(int), d.p.to_numpy(),
                        d.fold.to_numpy())
            pr = np.empty_like(p)
            for k in np.unique(fo):
                m = fo == k
                pr[m] = rankdata(p[m]) / m.sum()
            fa = np.array([average_precision_score(y[fo == k], p[fo == k])
                           for k in np.unique(fo)])
            rate = np.array([y[fo == k].mean() for k in np.unique(fo)])
            mean_p = np.array([p[fo == k].mean() for k in np.unique(fo)])
            pooled = average_precision_score(y, p)
            rank_pooled = average_precision_score(y, pr)
            rows.append({"모델": r.model, "칸": int(r["칸"]), "분할": cv,
                         "pooled": pooled, "fold 평균": fa.mean(),
                         "fold내 백분위": rank_pooled,
                         "부푼 몫": pooled - rank_pooled,
                         "양성비↔예측평균 상관": float(np.corrcoef(rate, mean_p)[0, 1]),
                         "fold SD": fa.std(ddof=1)})
            if (r.model, int(r["칸"])) == ("xgb", 14):
                for i, k in enumerate(np.unique(fo), 0):
                    detail.append({"분할": cv, "fold": int(k),
                                   "n": int((fo == k).sum()),
                                   "양성비": rate[i] * 100,
                                   "예측 평균": mean_p[i], "fold AUPRC": fa[i]})
    return pd.DataFrame(rows), pd.DataFrame(detail)


def top_duel(y_t2: np.ndarray, pm: np.ndarray, uniq: pd.DataFrame,
             n_boot: int) -> pd.DataFrame:
    """1·2위를 **짝지어** 세 자료에서 비교한다 — 가릴 수 있는가.

    AUPRC 차이는 같은 분자에서 재야 의미가 있다. 재표본마다 두 설정을 모두
    채점하고 빼면 분자 난이도가 상쇄된다.
    """
    pairs = [("xgb", 14, "D12_F0_M150_MorF1024"),
             ("rf", 8, "D12_F0_M150_MorF1024")]
    (ma, ca, cba), (mb, cb_, cbb) = pairs
    out = []
    for cv in ("random", "scaffold"):
        a = pd.read_parquet(C.PRED / f"oof_tune_{cv}" / f"{ma}-c{ca:02d}__{cba}.parquet")
        b = pd.read_parquet(C.PRED / f"oof_tune_{cv}" / f"{mb}-c{cb_:02d}__{cbb}.parquet")
        assert (a[C.KEY].values == b[C.KEY].values).all()
        y = a.y.to_numpy().astype(int)
        bs = boot_matrix(y, np.column_stack([a.p, b.p]), n_boot)
        out.append((f"{cv} CV OOF", len(y),
                    average_precision_score(y, a.p),
                    average_precision_score(y, b.p), bs[:, 0] - bs[:, 1]))
    ia = int(uniq.index[(uniq.model == ma) & (uniq["칸"] == ca)][0])
    ib = int(uniq.index[(uniq.model == mb) & (uniq["칸"] == cb_)][0])
    bs = boot_matrix(y_t2, pm[:, [ia, ib]], n_boot)
    out.append(("Test2", len(y_t2),
                average_precision_score(y_t2, pm[:, ia]),
                average_precision_score(y_t2, pm[:, ib]), bs[:, 0] - bs[:, 1]))
    rows = []
    for nm, n, va, vb, dif in out:
        lo, hi = np.percentile(dif, [2.5, 97.5])
        rows.append({"자료": nm, "n": n, "xgb 칸14": va, "rf 칸8": vb,
                     "차이": va - vb, "95% 하한": lo, "95% 상한": hi,
                     "구간 폭": hi - lo, "xgb 승률": float((dif > 0).mean()),
                     "구분되나": "✗ 동점" if lo <= 0 <= hi else "○"})
    return pd.DataFrame(rows)


def main(n_boot: int) -> None:
    t = contenders()
    uniq = t.drop_duplicates(["model", "combo", "칸"]).reset_index(drop=True)
    print(f"겨룰 설정 {len(uniq)}개 (분할×모델 8 중 중복 {8 - len(uniq)} 접음)")
    print(t[["고른 분할", "model", "combo", "칸", "CV AUPRC", "맞대결"]]
          .round(4).to_string(index=False))

    tr, te = F.load(), load_test2()
    y = te[C.TARGET].to_numpy().astype(int)
    print(f"\nTrain {len(tr):,} · Test2 {len(te)} "
          f"(양성 {int(y.sum())} · {y.mean()*100:.2f}%)")

    combos = {s["id"]: s for s in F.enumerate_combos()}
    preds, rows = [], []
    for _, r in uniq.iterrows():
        t0 = time.time()
        p = fit_predict(tr, te, combos[r.combo], r.model,
                        params_of(r.model, r["칸"]))
        preds.append(p)
        m = E.metrics(y, p)
        who = t.loc[(t.model == r.model) & (t["칸"] == r["칸"]),
                    "누가 골랐나"].iloc[0]
        rows.append({"모델": r.model, "조합": r.combo, "칸": int(r["칸"]),
                     "차원": int(r.명목차원), "누가 골랐나": who,
                     "Test2 AUPRC": m["AUPRC"], "Test2 AUROC": m["AUROC"],
                     "Recall@0.5": m["Recall"], "Precision@0.5": m["Precision"],
                     "F1@0.5": m["F1"], "FN": m["FN"],
                     "CV AUPRC(고른 쪽)": float(r["CV AUPRC"]),
                     "설정": r.설정, "초": round(time.time() - t0, 1)})
        print(f"  {r.model:4} 칸{int(r['칸']):<3} {r.combo:24} "
              f"Test2 AUPRC {m['AUPRC']:.4f}  ({time.time() - t0:.0f}초)")

    pm = np.column_stack(preds)
    res = pd.DataFrame(rows)

    print(f"\n부트스트랩 {n_boot:,}회 …")
    bs = boot_matrix(y, pm, n_boot)
    res["AUPRC 95% 하한"] = np.percentile(bs, 2.5, axis=0)
    res["AUPRC 95% 상한"] = np.percentile(bs, 97.5, axis=0)

    # ── 맞대결 · 칸이 갈린 모델만
    duel = []
    for mo in MODELS:
        s = t[(t.model == mo) & t.맞대결]
        if s.empty:
            continue
        a = s[s["고른 분할"] == "random"].iloc[0]
        b = s[s["고른 분할"] == "scaffold"].iloc[0]
        ia = int(uniq.index[(uniq.model == mo) & (uniq["칸"] == a["칸"])][0])
        ib = int(uniq.index[(uniq.model == mo) & (uniq["칸"] == b["칸"])][0])
        dif = bs[:, ia] - bs[:, ib]
        lo, hi = np.percentile(dif, [2.5, 97.5])
        duel.append({"모델": mo, "random 선택": f"칸{a['칸']}",
                     "scaffold 선택": f"칸{b['칸']}",
                     "Test2 random": res.loc[ia, "Test2 AUPRC"],
                     "Test2 scaffold": res.loc[ib, "Test2 AUPRC"],
                     "차이(R−S)": (res.loc[ia, "Test2 AUPRC"]
                                  - res.loc[ib, "Test2 AUPRC"]),
                     "95% 하한": lo, "95% 상한": hi,
                     "구분되나": "✗ 동점" if lo <= 0 <= hi else "○",
                     "random 이 이긴 비율": float((dif > 0).mean())})
    duel = pd.DataFrame(duel)

    # ── 골격 신규 여부 · CV 추정의 흔들림
    novel = test2_novel(te)
    nv = novelty_table(y, pm, uniq, novel, n_boot)
    mix = pd.concat([pd.DataFrame([{
        "집단": "Test2", "n": len(te), "기존 골격": int((~novel).sum()),
        "새 골격": int(novel.sum()), "새 골격 비율": float(novel.mean()),
        "양성": int(y.sum())}]), cv_mix()], ignore_index=True)
    print(f"\n골격 대조 · Test2 {len(te)}개 중 새 골격 {int(novel.sum())} "
          f"({novel.mean()*100:.1f}%) · 양성 {int(y[novel].sum())}")
    cvp = cv_precision(uniq, n_boot)
    bias = bias_table(te, novel)
    print("\n━━━ Test2 는 어디에 치우쳐 있나")
    print(bias.round(3).to_string(index=False))
    cont, fdet = fold_contamination(uniq)
    duel2 = top_duel(y, pm, uniq, n_boot)

    for _d in (C.REPORT, C.MID, C.PRED):
        _d.mkdir(parents=True, exist_ok=True)
    out = C.REPORT / "test2_비교.xlsx"
    show = res.sort_values("Test2 AUPRC", ascending=False)
    with pd.ExcelWriter(out, engine="openpyxl") as w:
        show.to_excel(w, sheet_name="Test2 성능", index=False)
        if len(duel):
            duel.to_excel(w, sheet_name="맞대결", index=False)
        nv.to_excel(w, sheet_name="골격 신규", index=False)
        mix.to_excel(w, sheet_name="골격 구성", index=False)
        bias.to_excel(w, sheet_name="Test2 치우침", index=False)
        duel2.to_excel(w, sheet_name="1위 맞대결", index=False)
        cont.to_excel(w, sheet_name="fold 오염", index=False)
        fdet.to_excel(w, sheet_name="fold 상세", index=False)
        cvp.to_excel(w, sheet_name="CV 정밀도", index=False)
        t.to_excel(w, sheet_name="어느 칸을 골랐나", index=False)
        env_table().to_excel(w, sheet_name="환경", index=False)

    pq = C.PRED / "test2_예측.parquet"
    cols = {C.KEY: te[C.KEY].to_numpy(), "y": y}
    for i, r in uniq.iterrows():
        cols[f"{r.model}-c{int(r['칸']):02d}"] = preds[i]
    pd.DataFrame(cols).to_parquet(pq, index=False)

    print(f"\n━━━ Test2 성능 ({len(te)}개 · 양성 {int(y.sum())})")
    print(show[["모델", "조합", "칸", "차원", "누가 골랐나", "Test2 AUPRC",
                "AUPRC 95% 하한", "AUPRC 95% 상한", "Test2 AUROC",
                "CV AUPRC(고른 쪽)"]].round(4).to_string(index=False))
    if len(duel):
        print("\n━━━ 맞대결 · random 이 고른 칸 vs scaffold 가 고른 칸")
        print(duel.round(4).to_string(index=False))
    print("\n━━━ 골격 신규 여부로 쪼개면")
    print(nv.round(4).to_string(index=False))
    print("\n━━━ CV 추정값의 흔들림")
    print(cvp.round(4).to_string(index=False))
    print("\n━━━ 1·2위 맞대결 · 가릴 수 있는가")
    print(duel2.round(4).to_string(index=False))
    print("\n━━━ fold 신분이 pooled 를 얼마나 부풀렸나")
    print(cont.round(4).to_string(index=False))
    print("\n━━━ xgb 칸14 의 fold 별 내역")
    print(fdet.round(4).to_string(index=False))
    print(f"\n{out}\n{pq}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=2000)
    main(ap.parse_args().boot)
