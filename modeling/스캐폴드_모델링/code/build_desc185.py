"""0단계-② prepared.parquet → B 전략 디스크립터 185종.

가이드 2절 B-D. 절차는 네 단계다.
  217종 계산 → 상수 제외 → float32 범위 초과 제외 → Pearson |r| ≥ 0.95 greedy
  → 184 (+ desc_imputed 1 = 185)

가이드와 맞춘 것
  · 상관 필터를 **Train 5,631 에서만** 적합한다 — Test1/Test2 정보를 쓰지 않는다
  · 분할은 받은 `data/split/random_split_v1.csv` 를 그대로 쓴다
  · RDKit 버전이 수치를 가른다 (체크리스트 11번). 가이드 기준은 2026.03.3 이다

입력 · data/features/prepared.parquet
       data/split/random_split_v1.csv
출력 · data/features/B_디스크립터184_계산값.parquet   7,039행 × 189열
       (4 식별열 + 디스크립터 184 + desc_imputed 1)
       data/features/B_디스크립터184_목록.csv          184행
       data/features/B_디스크립터217_전체판정.csv      217행 · 제외 사유
       data/features/desc217_캐시.parquet              계산 중간물 (재계산 생략용)

사용 · python code/build_desc185.py [--out <폴더>] [--force]
"""
from __future__ import annotations

import argparse
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import rdkit
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors

RDLogger.DisableLog("rdApp.*")

BASE = Path(__file__).resolve().parents[1]               # …/스캐폴드_모델링
FEAT = BASE / "data" / "features"
SPLIT = BASE / "data" / "split" / "random_split_v1.csv"
PREPARED = FEAT / "prepared.parquet"

GUIDE_RDKIT = "2026.03.3"
CORR_THR = 0.95
F32CAP = 3.0e35
N_TARGET = 7039
N_TRAIN = 5631

FILES = ("B_디스크립터184_계산값.parquet", "B_디스크립터184_목록.csv",
         "B_디스크립터217_전체판정.csv")
CACHE = "desc217_캐시.parquet"


def compute217(smiles: list[str]) -> pd.DataFrame:
    """RDKit descList 전종. 실패한 칸은 NaN 으로 둔다 — 대치는 fold 안에서."""
    names = [n for n, _ in Descriptors.descList]
    fns = dict(Descriptors.descList)
    rows, t0 = [], time.time()
    for k, s in enumerate(smiles):
        m = Chem.MolFromSmiles(s)
        r = {}
        for n in names:
            try:
                v = fns[n](m)
                r[n] = float(v) if v is not None else np.nan
            except Exception:
                r[n] = np.nan
        rows.append(r)
        if (k + 1) % 1500 == 0:
            print(f"    {k+1:,}/{len(smiles):,} · {time.time()-t0:.0f}초", flush=True)
    return pd.DataFrame(rows, columns=names).replace([np.inf, -np.inf], np.nan)


def greedy_decorrelate(X: pd.DataFrame, thr: float):
    """|r| 가 가장 큰 쌍부터 하나씩 떨어뜨린다. 평균 상관이 큰 쪽을 버린다."""
    _c = X.corr().abs().to_numpy().copy()
    np.fill_diagonal(_c, 0.0)
    C = pd.DataFrame(_c, index=X.columns, columns=X.columns)
    keep, log, order = list(X.columns), [], 0
    while True:
        sub = C.loc[keep, keep]
        p = sub.where(np.triu(np.ones(sub.shape), 1).astype(bool)).stack()
        p = p[p >= thr]
        if p.empty:
            break
        a, b = p.idxmax()
        r = float(p.max())
        drop, partner = (a, b) if sub[a].mean() >= sub[b].mean() else (b, a)
        keep.remove(drop)
        order += 1
        log.append({"디스크립터": drop, "짝 디스크립터": partner,
                    "|r|": round(r, 4), "제거 순서": order})
    return keep, pd.DataFrame(log)


def select(A: pd.DataFrame):
    """상수·과대값 제외 후 0.95 greedy. (통과목록, 상수, 과대값, 제거로그)"""
    const = [c for c in A.columns if A[c].nunique(dropna=True) <= 1]
    A1 = A.drop(columns=const)
    huge = [c for c in A1.columns if A1[c].abs().max() > F32CAP]
    A2 = A1.drop(columns=huge)
    A2f = A2.fillna(A2.median()).clip(lower=-F32CAP, upper=F32CAP)
    keep, log = greedy_decorrelate(A2f, CORR_THR)
    return keep, const, huge, log


def main(out: Path) -> None:
    print(f"RDKit {rdkit.__version__} · descList {len(Descriptors.descList)}종")
    if rdkit.__version__ != GUIDE_RDKIT:
        print(f"  ! 가이드 기준은 {GUIDE_RDKIT} 다 — 수치가 어긋날 수 있다")

    df = pd.read_parquet(PREPARED)
    d = df[df.label_confidence != "Low"].reset_index(drop=True)
    if len(d) != N_TARGET:
        raise SystemExit(f"대상이 {N_TARGET} 이 아니다 · {len(d)}")

    cache = out / CACHE
    if cache.exists():
        A = pd.read_parquet(cache).replace([np.inf, -np.inf], np.nan)
        print(f"대상 {len(d):,}건 · 캐시 사용 {cache.name}")
    else:
        print(f"대상 {len(d):,}건 · 217종 계산")
        A = compute217(d["smiles_canonical"].tolist())
        out.mkdir(parents=True, exist_ok=True)
        A.to_parquet(cache)
        print(f"  저장 · {cache.name}")
    if len(A) != len(d):
        raise SystemExit(f"캐시 행 수가 다르다 · {len(A)} vs {len(d)}")

    spl = pd.read_csv(SPLIT)
    role = d[["mol_id"]].merge(spl[["mol_id", "random_split_v1"]],
                               on="mol_id", how="left")
    is_train = (role["random_split_v1"] == "train").to_numpy()
    if is_train.sum() != N_TRAIN:
        raise SystemExit(f"Train 이 {N_TRAIN} 이 아니다 · {is_train.sum()}")
    print(f"  Train {is_train.sum():,} / Test {(~is_train).sum():,}")

    keep, const, huge, log = select(A[is_train])          # 기준 · Train 에서만
    keep_all, _, _, _ = select(A)                         # 대조 · 전체
    print(f"\n[Train {N_TRAIN:,} 기준] 상수 {len(const)} {const}"
          f" · 과대값 {len(huge)} {huge} · 상관 제거 {len(log)} → {len(keep)}종")
    print(f"[전체 {N_TARGET:,} 기준]  → {len(keep_all)}종")
    print(f"  Train 기준에만 통과 · {sorted(set(keep)-set(keep_all)) or '없음'}")
    print(f"  전체 기준에만 통과 · {sorted(set(keep_all)-set(keep)) or '없음'}")

    # ── 217종 판정표
    v = pd.DataFrame(index=A.columns)
    v.index.name = "디스크립터"
    v["판정"] = ["통과" if c in set(keep) else "제외" for c in v.index]
    v["사유"] = ""
    v.loc[keep, "사유"] = f"Pearson {CORR_THR} 통과"
    v.loc[const, "사유"] = "상수열 — Train 전 구간 같은 값"
    v.loc[huge, "사유"] = "과대값 — float32 범위 초과 (RDKit 알려진 문제)"
    v["짝 디스크립터"] = ""
    v["|r|"] = np.nan
    if len(log):
        li = log.set_index("디스크립터")
        v.loc[li.index, "짝 디스크립터"] = li["짝 디스크립터"]
        v.loc[li.index, "|r|"] = li["|r|"]
        v.loc[li.index, "사유"] = [f"상관 {r:.4f} ≥ {CORR_THR} — {p} 와 중복"
                                  for p, r in zip(li["짝 디스크립터"], li["|r|"])]
    v["전체7039_판정"] = ["통과" if c in set(keep_all) else "제외" for c in v.index]
    v["두 기준 일치"] = v["판정"] == v["전체7039_판정"]
    v["결측(Train)"] = A[is_train].isna().sum()
    v["결측(전체)"] = A.isna().sum()

    # ── 공유용 목록
    lst = v[v["판정"] == "통과"].copy()
    lst["결측대치필요"] = lst["결측(전체)"] > 0
    lst = lst[["결측(Train)", "결측(전체)", "결측대치필요", "두 기준 일치"]].sort_index()

    # ── 계산값 (결측은 NaN 그대로 — 대치는 training fold 에서)
    #    desc_imputed · 184종 중 하나라도 결측인 분자 표시 = 185번째 열
    names = sorted(keep)
    calc = pd.concat([
        d[["mol_id", "smiles_canonical", "label_EDC_overall", "label_confidence"]],
        A[names],
    ], axis=1)
    calc["desc_imputed"] = calc[names].isna().any(axis=1).astype(int)

    out.mkdir(parents=True, exist_ok=True)
    calc.to_parquet(out / FILES[0], index=False)
    lst.to_csv(out / FILES[1], encoding="utf-8-sig")
    v.to_csv(out / FILES[2], encoding="utf-8-sig")

    nimp = int(lst["결측대치필요"].sum())
    print(f"\n{out}")
    print(f"  {FILES[0]}  {calc.shape[0]:,}행 × {calc.shape[1]}열")
    print(f"  {FILES[1]}        {len(lst)}행 · 결측 대치 필요 {nimp}종")
    print(f"  {FILES[2]}     {len(v)}행")
    print(f"\n모델 입력 차원 = {len(keep)} + desc_imputed 1 = {len(keep)+1}"
          f" · desc_imputed=1 {int(calc.desc_imputed.sum())}건")
    if nimp:
        print(f"\n결측이 있는 통과 디스크립터 {nimp}종")
        print(lst[lst["결측대치필요"]][["결측(Train)", "결측(전체)"]].to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(FEAT))
    ap.add_argument("--force", action="store_true", help="있어도 다시 만든다")
    a = ap.parse_args()
    o = Path(a.out)
    have = [f for f in FILES if (o / f).exists()]
    if have and not a.force:
        raise SystemExit(f"이미 있다 · {have}\n다시 만들려면 --force")
    main(o)
